//! AC-3 (Dolby Digital) and E-AC-3 (Dolby Digital Plus) decoder
//! configuration: the `dac3` and `dec3` boxes MP4 sample entries carry
//! (ETSI TS 102 366 Annex F), and the same configuration read from a
//! stream's first sync frames when a container stores none, as Matroska
//! `A_AC3` and `A_EAC3` tracks and MP4 `mp4a` entries with an AC-3 or
//! E-AC-3 `esds` object type do.
//!
//! This crate demuxes these tracks and lists their codec, channels and
//! sample rate; zvidlib's `ac3-decoder` feature decodes them. E-AC-3's
//! reduced sample rates (`fscod` 3, which ETSI TS 102 366 now reserves)
//! report [`ErrorKind::Unsupported`].

use crate::{Codec, Error, ErrorKind, Result};

/// The AC-3 and E-AC-3 sync word every sync frame starts with.
const SYNC_WORD: [u8; 2] = [0x0b, 0x77];

/// The most sync frames [`Eac3Config::from_frames`] walks in one packet:
/// eight independent substreams with eight dependent substreams each.
const MAX_SYNC_FRAMES: usize = 72;

/// Samples an AC-3 sync frame and a six-block E-AC-3 one decode to.
pub const AC3_FRAME_SAMPLES: u32 = 1_536;

/// The delay, in samples, of an AC-3 encoder's transform: each block's
/// 512-sample window starts half a block ahead of the 256 samples it
/// decodes to, so a stream's first 256 decoded samples precede the input.
/// zvidlib's AC-3 encoder primes by exactly this much, as FFmpeg's does,
/// and the Matroska muxer declares it as an `A_AC3` track's `CodecDelay`.
pub const AC3_CODEC_DELAY: u32 = 256;

/// AC-3 bit rates in kbit/s by `frmsizecod >> 1` (ATSC A/52 Table 5.18).
const AC3_BIT_RATES: [u16; 19] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
];

/// Full-bandwidth channels by `acmod` (ATSC A/52 Table 5.8); `acmod` 0 is
/// 1+1 dual mono.
const ACMOD_CHANNELS: [u16; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// The sample rate an AC-3 `fscod` names, or an E-AC-3 one below 3.
fn fscod_sample_rate(fscod: u8) -> Option<u32> {
    match fscod {
        0 => Some(48_000),
        1 => Some(44_100),
        2 => Some(32_000),
        _ => None,
    }
}

/// The channels `acmod` and `lfeon` give.
fn acmod_channels(acmod: u8, lfe: bool) -> u16 {
    ACMOD_CHANNELS[usize::from(acmod & 7)] + u16::from(lfe)
}

/// An AC-3 track's configuration: the fields of a `dac3` box
/// (ETSI TS 102 366 F.4), which mirror the first sync frame's.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Ac3Config {
    pub fscod: u8,
    pub bsid: u8,
    pub bsmod: u8,
    pub acmod: u8,
    pub lfe: bool,
    /// `frmsizecod >> 1`, an index into the AC-3 bit-rate table.
    pub bit_rate_code: u8,
}

impl Ac3Config {
    /// Parses a complete `dac3` box, header included.
    pub fn from_dac3(dac3: &[u8]) -> Result<Self> {
        let payload = box_payload(dac3, b"dac3")?;
        let bits = payload
            .get(..3)
            .ok_or_else(|| malformed("dac3 box is truncated"))?;
        let bits = u32::from_be_bytes([0, bits[0], bits[1], bits[2]]);
        Self {
            fscod: (bits >> 22) as u8 & 3,
            bsid: (bits >> 17) as u8 & 0x1f,
            bsmod: (bits >> 14) as u8 & 7,
            acmod: (bits >> 11) as u8 & 7,
            lfe: bits >> 10 & 1 == 1,
            bit_rate_code: (bits >> 5) as u8 & 0x1f,
        }
        .validated()
    }

    /// Reads the configuration from the AC-3 sync frame `frame` starts with
    /// (ATSC A/52 5.3.1 and 5.3.2).
    pub fn from_sync_frame(frame: &[u8]) -> Result<Self> {
        if frame.get(..2) != Some(&SYNC_WORD) {
            return Err(malformed("AC-3 frame does not start with a sync word"));
        }
        let mut bits = BitReader::new(frame.get(4..).unwrap_or_default());
        let fscod = bits.read(2)? as u8;
        let frmsizecod = bits.read(6)? as u8;
        let bsid = bits.read(5)? as u8;
        if bsid > 10 {
            return Err(malformed("AC-3 frame has an E-AC-3 bitstream ID"));
        }
        let bsmod = bits.read(3)? as u8;
        let acmod = bits.read(3)? as u8;
        if acmod & 1 == 1 && acmod != 1 {
            bits.skip(2)?; // cmixlev
        }
        if acmod & 4 != 0 {
            bits.skip(2)?; // surmixlev
        }
        if acmod == 2 {
            bits.skip(2)?; // dsurmod
        }
        let lfe = bits.read(1)? == 1;
        Self {
            fscod,
            bsid,
            bsmod,
            acmod,
            lfe,
            bit_rate_code: frmsizecod >> 1,
        }
        .validated()
    }

    fn validated(self) -> Result<Self> {
        if fscod_sample_rate(self.fscod).is_none() {
            return Err(malformed(
                "AC-3 configuration has a reserved sample rate code",
            ));
        }
        if usize::from(self.bit_rate_code) >= AC3_BIT_RATES.len() {
            return Err(malformed("AC-3 configuration has a reserved bit rate code"));
        }
        Ok(self)
    }

    /// The `dac3` box, header included, that carries this configuration.
    pub fn to_dac3(&self) -> Vec<u8> {
        let bits = u32::from(self.fscod) << 22
            | u32::from(self.bsid) << 17
            | u32::from(self.bsmod) << 14
            | u32::from(self.acmod) << 11
            | u32::from(self.lfe) << 10
            | u32::from(self.bit_rate_code) << 5;
        let mut dac3 = vec![0, 0, 0, 11];
        dac3.extend_from_slice(b"dac3");
        dac3.extend_from_slice(&bits.to_be_bytes()[1..]);
        dac3
    }

    pub fn sample_rate(&self) -> u32 {
        fscod_sample_rate(self.fscod).expect("validated sample rate code")
    }

    /// Output channels, the LFE channel included.
    pub fn channels(&self) -> u16 {
        acmod_channels(self.acmod, self.lfe)
    }

    /// The nominal bit rate in bits per second.
    pub fn bit_rate(&self) -> u32 {
        u32::from(AC3_BIT_RATES[usize::from(self.bit_rate_code)]) * 1_000
    }
}

/// One independent substream of an E-AC-3 stream, as a `dec3` box
/// describes it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Eac3Substream {
    pub fscod: u8,
    pub bsid: u8,
    pub asvc: bool,
    pub bsmod: u8,
    pub acmod: u8,
    pub lfe: bool,
    /// How many dependent substreams follow this one.
    pub num_dep_sub: u8,
    /// The channel locations its dependent substreams add, as `dec3`'s
    /// 9-bit `chan_loc` (ETSI TS 102 366 Table F.6.1): from the most
    /// significant bit, Lc/Rc, Lrs/Rrs, Cs, Ts, Lsd/Rsd, Lw/Rw, Lvh/Rvh, Cvh
    /// and LFE2.
    pub chan_loc: u16,
}

impl Eac3Substream {
    /// The channels this substream and its dependent substreams carry.
    pub fn channels(&self) -> u16 {
        // Lc/Rc, Lrs/Rrs, Lsd/Rsd, Lw/Rw and Lvh/Rvh are channel pairs.
        const PAIRS: u16 = 0b1_1000_1110;
        let added = (0..9)
            .filter(|bit| self.chan_loc >> (8 - bit) & 1 == 1)
            .map(|bit| if PAIRS >> (8 - bit) & 1 == 1 { 2 } else { 1 })
            .sum::<u16>();
        acmod_channels(self.acmod, self.lfe) + added
    }
}

/// An E-AC-3 track's configuration: the fields of a `dec3` box
/// (ETSI TS 102 366 F.6).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Eac3Config {
    /// The stream's data rate in kbit/s.
    pub data_rate: u16,
    /// The independent substreams, at least one and at most eight. The first
    /// is the main program, which [`Self::channels`] and
    /// [`Self::sample_rate`] describe.
    pub substreams: Vec<Eac3Substream>,
}

impl Eac3Config {
    /// Parses a complete `dec3` box, header included.
    pub fn from_dec3(dec3: &[u8]) -> Result<Self> {
        let payload = box_payload(dec3, b"dec3")?;
        let mut bits = BitReader::new(payload);
        let truncated = |_| malformed("dec3 box is truncated");
        let data_rate = bits.read(13).map_err(truncated)? as u16;
        let count = bits.read(3).map_err(truncated)? as usize + 1;
        let mut substreams = Vec::with_capacity(count);
        for _ in 0..count {
            let fscod = bits.read(2).map_err(truncated)? as u8;
            let bsid = bits.read(5).map_err(truncated)? as u8;
            bits.skip(1).map_err(truncated)?;
            let asvc = bits.read(1).map_err(truncated)? == 1;
            let bsmod = bits.read(3).map_err(truncated)? as u8;
            let acmod = bits.read(3).map_err(truncated)? as u8;
            let lfe = bits.read(1).map_err(truncated)? == 1;
            bits.skip(3).map_err(truncated)?;
            let num_dep_sub = bits.read(4).map_err(truncated)? as u8;
            let chan_loc = if num_dep_sub > 0 {
                bits.read(9).map_err(truncated)? as u16
            } else {
                bits.skip(1).map_err(truncated)?;
                0
            };
            substreams.push(Eac3Substream {
                fscod,
                bsid,
                asvc,
                bsmod,
                acmod,
                lfe,
                num_dep_sub,
                chan_loc,
            });
        }
        if fscod_sample_rate(substreams[0].fscod).is_none() {
            return Err(unsupported(
                "E-AC-3 configuration has a reduced or reserved sample rate code",
            ));
        }
        Ok(Self {
            data_rate,
            substreams,
        })
    }

    /// Reads the configuration from the sync frames of one E-AC-3 packet
    /// (ATSC A/52 E.1.2.1 and E.1.2.2): each independent substream's frame
    /// and the dependent substream frames after it. The data rate is the
    /// packet's size over its duration; the `bsmod` and `asvc` fields, which
    /// a sync frame carries only in its optional metadata, are read as 0.
    pub fn from_frames(packet: &[u8]) -> Result<Self> {
        let frames = sync_frames(packet)?;
        let mut substreams: Vec<Eac3Substream> = Vec::new();
        let mut program_samples = 0_u32;
        // The independent substream the last independent frame belongs to,
        // and which dependent substream IDs follow each: a packet of frames
        // shorter than six blocks repeats every substream's frames.
        let mut parent: Option<usize> = None;
        let mut dependent_ids = [0_u8; 8];
        for frame in &frames {
            if frame.bsid <= 10 {
                return Err(malformed("E-AC-3 packet holds an AC-3 frame"));
            }
            if frame.dependent {
                let index = parent
                    .filter(|&index| index < substreams.len())
                    .ok_or_else(|| malformed("E-AC-3 dependent substream has no parent"))?;
                dependent_ids[index] |= 1 << frame.substream_id;
                let parent: &mut Eac3Substream = &mut substreams[index];
                parent.num_dep_sub = dependent_ids[index].count_ones() as u8;
                parent.chan_loc |= frame.chan_loc;
                continue;
            }
            parent = Some(usize::from(frame.substream_id));
            if frame.substream_id == 0 {
                program_samples += frame.samples;
            }
            if substreams.len() == usize::from(frame.substream_id) && substreams.len() < 8 {
                substreams.push(Eac3Substream {
                    fscod: frame.fscod,
                    bsid: frame.bsid,
                    asvc: false,
                    bsmod: 0,
                    acmod: frame.acmod,
                    lfe: frame.lfe,
                    num_dep_sub: 0,
                    chan_loc: 0,
                });
            }
        }
        let main = substreams
            .first()
            .ok_or_else(|| malformed("E-AC-3 packet has no independent substream"))?;
        let sample_rate = fscod_sample_rate(main.fscod)
            .ok_or_else(|| unsupported("reduced sample rate E-AC-3 is unsupported"))?;
        let bits = packet.len() as u64 * 8 * u64::from(sample_rate);
        let data_rate = bits / u64::from(program_samples.max(1)) / 1_000;
        Ok(Self {
            data_rate: data_rate.min(0x1fff) as u16,
            substreams,
        })
    }

    /// The `dec3` box, header included, that carries this configuration.
    pub fn to_dec3(&self) -> Vec<u8> {
        let mut bits = BitWriter::default();
        bits.write(13, u32::from(self.data_rate));
        bits.write(3, self.substreams.len().saturating_sub(1) as u32);
        for substream in &self.substreams {
            bits.write(2, u32::from(substream.fscod));
            bits.write(5, u32::from(substream.bsid));
            bits.write(1, 0);
            bits.write(1, u32::from(substream.asvc));
            bits.write(3, u32::from(substream.bsmod));
            bits.write(3, u32::from(substream.acmod));
            bits.write(1, u32::from(substream.lfe));
            bits.write(3, 0);
            bits.write(4, u32::from(substream.num_dep_sub));
            if substream.num_dep_sub > 0 {
                bits.write(9, u32::from(substream.chan_loc));
            } else {
                bits.write(1, 0);
            }
        }
        let payload = bits.finish();
        let mut dec3 = ((8 + payload.len()) as u32).to_be_bytes().to_vec();
        dec3.extend_from_slice(b"dec3");
        dec3.extend_from_slice(&payload);
        dec3
    }

    /// The main program's sample rate.
    pub fn sample_rate(&self) -> u32 {
        fscod_sample_rate(self.substreams[0].fscod).expect("validated sample rate code")
    }

    /// The main program's output channels, LFE and dependent substreams'
    /// channels included.
    pub fn channels(&self) -> u16 {
        self.substreams[0].channels()
    }
}

/// The samples one AC-3 or E-AC-3 packet decodes to: the audio blocks of its
/// main program's independent sync frames, 256 samples each.
pub fn ac3_packet_samples(packet: &[u8]) -> Result<u32> {
    let samples = sync_frames(packet)?
        .iter()
        .filter(|frame| !frame.dependent && frame.substream_id == 0)
        .map(|frame| frame.samples)
        .sum::<u32>();
    if samples == 0 {
        return Err(malformed("AC-3 packet has no independent sync frame"));
    }
    Ok(samples)
}

/// The most bytes the demuxers read of an AC-3 or E-AC-3 track's first packet
/// to derive its configuration: eight independent substreams, each with eight
/// dependent ones, at E-AC-3's largest 4096-byte frame.
pub const MAX_AC3_CONFIG_PACKET_BYTES: usize = MAX_SYNC_FRAMES * 4_096;

/// The channels and sample rate an AC-3 track's `dac3` or an E-AC-3 track's
/// `dec3` box gives, or `None` when `decoder_config` is neither box, as an
/// `esds` is not.
pub(crate) fn config_format(codec: Codec, decoder_config: &[u8]) -> Result<Option<(u16, u32)>> {
    match (codec, decoder_config.get(4..8)) {
        (Codec::Ac3, Some(b"dac3")) => {
            let config = Ac3Config::from_dac3(decoder_config)?;
            Ok(Some((config.channels(), config.sample_rate())))
        }
        (Codec::Eac3, Some(b"dec3")) => {
            let config = Eac3Config::from_dec3(decoder_config)?;
            Ok(Some((config.channels(), config.sample_rate())))
        }
        _ => Ok(None),
    }
}

/// The `dac3` or `dec3` box an AC-3 or E-AC-3 track's first packet
/// describes, for a container that stores no configuration of its own.
pub(crate) fn derive_config(codec: Codec, first_packet: &[u8]) -> Result<Vec<u8>> {
    match codec {
        Codec::Ac3 => Ok(Ac3Config::from_sync_frame(first_packet)?.to_dac3()),
        Codec::Eac3 => Ok(Eac3Config::from_frames(first_packet)?.to_dec3()),
        _ => Err(unsupported(
            "AC-3 configuration requires an AC-3 or E-AC-3 track",
        )),
    }
}

/// What [`sync_frames`] reads from each sync frame's header.
struct SyncFrame {
    bsid: u8,
    dependent: bool,
    substream_id: u8,
    fscod: u8,
    acmod: u8,
    lfe: bool,
    samples: u32,
    /// A dependent substream's channel map folded into `dec3`'s `chan_loc`.
    chan_loc: u16,
}

/// Walks the sync frames one packet holds back to back.
fn sync_frames(packet: &[u8]) -> Result<Vec<SyncFrame>> {
    let mut frames = Vec::new();
    let mut at = 0;
    while at < packet.len() {
        if frames.len() == MAX_SYNC_FRAMES {
            return Err(malformed("AC-3 packet holds too many sync frames"));
        }
        let (frame, size) = sync_frame(&packet[at..])?;
        frames.push(frame);
        at += size;
    }
    Ok(frames)
}

/// The size in bytes of the AC-3 or E-AC-3 sync frame whose first six bytes
/// `header` holds, and whether it starts a packet: an AC-3 frame, or an
/// E-AC-3 frame of independent substream 0, which the dependent substreams
/// and other independent substreams of the same program follow. Reads only
/// the header, so a container that carries the frames as a byte stream, as
/// MPEG-TS does, can split them into packets before they are complete.
pub(crate) fn sync_frame_layout(header: &[u8]) -> Result<(usize, bool)> {
    let header = header
        .get(..6)
        .ok_or_else(|| malformed("AC-3 frame header is truncated"))?;
    if header[..2] != SYNC_WORD {
        return Err(malformed("AC-3 frame does not start with a sync word"));
    }
    let bsid = header[5] >> 3;
    if bsid <= 10 {
        let fscod = header[4] >> 6;
        let frmsizecod = usize::from(header[4] & 0x3f);
        if fscod == 3 || frmsizecod >= 2 * AC3_BIT_RATES.len() {
            return Err(malformed("AC-3 frame has a reserved size code"));
        }
        return Ok((ac3_frame_words(fscod, frmsizecod) * 2, true));
    }
    if bsid > 16 {
        return Err(unsupported(format!(
            "AC-3 bitstream ID {bsid} is unsupported"
        )));
    }
    let strmtyp = header[2] >> 6;
    let substream_id = (header[2] >> 3) & 7;
    let words = (usize::from(header[2] & 7) << 8 | usize::from(header[3])) + 1;
    Ok((words * 2, strmtyp != 1 && substream_id == 0))
}

/// Reads the header of the sync frame `bytes` starts with, and its size in
/// bytes.
fn sync_frame(bytes: &[u8]) -> Result<(SyncFrame, usize)> {
    if bytes.get(..2) != Some(&SYNC_WORD) {
        return Err(malformed("AC-3 frame does not start with a sync word"));
    }
    let bsid = *bytes
        .get(5)
        .ok_or_else(|| malformed("AC-3 frame header is truncated"))?
        >> 3;
    if bsid <= 10 {
        let config = Ac3Config::from_sync_frame(bytes)?;
        let frmsizecod = usize::from(bytes[4] & 0x3f);
        let words = ac3_frame_words(config.fscod, frmsizecod);
        let frame = SyncFrame {
            bsid,
            dependent: false,
            substream_id: 0,
            fscod: config.fscod,
            acmod: config.acmod,
            lfe: config.lfe,
            samples: AC3_FRAME_SAMPLES,
            chan_loc: 0,
        };
        if words * 2 > bytes.len() {
            return Err(malformed("AC-3 frame is truncated"));
        }
        return Ok((frame, words * 2));
    }
    if bsid > 16 {
        return Err(unsupported(format!(
            "AC-3 bitstream ID {bsid} is unsupported"
        )));
    }
    let mut bits = BitReader::new(&bytes[2..]);
    let truncated = |_| malformed("E-AC-3 frame header is truncated");
    let strmtyp = bits.read(2).map_err(truncated)? as u8;
    let substream_id = bits.read(3).map_err(truncated)? as u8;
    let size = (bits.read(11).map_err(truncated)? as usize + 1) * 2;
    let fscod = bits.read(2).map_err(truncated)? as u8;
    let blocks = if fscod == 3 {
        bits.skip(2).map_err(truncated)?; // fscod2
        6
    } else {
        [1, 2, 3, 6][bits.read(2).map_err(truncated)? as usize]
    };
    let acmod = bits.read(3).map_err(truncated)? as u8;
    let lfe = bits.read(1).map_err(truncated)? == 1;
    bits.skip(5).map_err(truncated)?; // bsid
    bits.skip(5).map_err(truncated)?; // dialnorm
    if bits.read(1).map_err(truncated)? == 1 {
        bits.skip(8).map_err(truncated)?; // compr
    }
    if acmod == 0 {
        bits.skip(5).map_err(truncated)?; // dialnorm2
        if bits.read(1).map_err(truncated)? == 1 {
            bits.skip(8).map_err(truncated)?; // compr2
        }
    }
    let dependent = match strmtyp {
        0 | 2 => false,
        1 => true,
        _ => return Err(malformed("E-AC-3 frame has a reserved stream type")),
    };
    let mut chan_loc = 0;
    if dependent && bits.read(1).map_err(truncated)? == 1 {
        let chanmap = bits.read(16).map_err(truncated)? as u16;
        chan_loc = chan_loc_from_chanmap(chanmap);
    }
    if size > bytes.len() {
        return Err(malformed("E-AC-3 frame is truncated"));
    }
    let frame = SyncFrame {
        bsid,
        dependent,
        substream_id,
        fscod,
        acmod,
        lfe,
        samples: blocks * 256,
        chan_loc,
    };
    Ok((frame, size))
}

/// The `dec3` `chan_loc` bits a dependent substream's 16-bit `chanmap` (ATSC
/// A/52 Table E.1.4, numbered from the most significant bit) sets: its
/// locations 5 to 12 are `chan_loc`'s first eight, and LFE2, location 14, is
/// its last. The main five channels, Lts/Rts and LFE have no `chan_loc` bit.
fn chan_loc_from_chanmap(chanmap: u16) -> u16 {
    let location = |index: u16| chanmap >> (15 - index) & 1;
    let mut chan_loc = 0;
    for bit in 0..8 {
        chan_loc |= location(5 + bit) << (8 - bit);
    }
    chan_loc | location(14)
}

/// An AC-3 frame's length in 16-bit words (ATSC A/52 Table 5.18).
fn ac3_frame_words(fscod: u8, frmsizecod: usize) -> usize {
    let kbps = usize::from(AC3_BIT_RATES[(frmsizecod >> 1).min(18)]);
    match fscod {
        // 44.1 kHz frames alternate lengths to average the bit rate.
        1 => kbps * 320 / 147 + (frmsizecod & 1),
        // 1536 samples at 48 kHz is 32 ms: kbps * 32 bits / 16.
        0 => kbps * 2,
        _ => kbps * 3,
    }
}

/// The payload of the complete box `bytes`, which must be a `kind` box.
fn box_payload<'a>(bytes: &'a [u8], kind: &[u8; 4]) -> Result<&'a [u8]> {
    let name = String::from_utf8_lossy(kind);
    if bytes.get(4..8) != Some(kind.as_slice()) {
        return Err(malformed(format!("{name} box is missing")));
    }
    let size = u32::from_be_bytes(bytes[..4].try_into().expect("four bytes")) as usize;
    if size < 8 || size > bytes.len() {
        return Err(malformed(format!("{name} box size is invalid")));
    }
    Ok(&bytes[8..size])
}

/// Reads big-endian bit fields.
struct BitReader<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit: 0 }
    }

    fn read(&mut self, count: usize) -> Result<u32> {
        let mut value = 0;
        for _ in 0..count {
            let byte = self
                .bytes
                .get(self.bit / 8)
                .ok_or_else(|| malformed("AC-3 header is truncated"))?;
            value = value << 1 | u32::from(byte >> (7 - self.bit % 8) & 1);
            self.bit += 1;
        }
        Ok(value)
    }

    fn skip(&mut self, count: usize) -> Result<()> {
        self.read(count).map(|_| ())
    }
}

/// Writes big-endian bit fields.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bit: usize,
}

impl BitWriter {
    fn write(&mut self, count: usize, value: u32) {
        for index in (0..count).rev() {
            if self.bit % 8 == 0 {
                self.bytes.push(0);
            }
            let bit = (value >> index & 1) as u8;
            *self.bytes.last_mut().expect("a byte was pushed") |= bit << (7 - self.bit % 8);
            self.bit += 1;
        }
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message.into())
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dac3_round_trips_and_describes_the_stream() {
        // FFmpeg's 96 kbit/s 48 kHz stereo and 192 kbit/s 44.1 kHz 5.1.
        let stereo = [0, 0, 0, 11, b'd', b'a', b'c', b'3', 0x10, 0x10, 0xc0];
        let config = Ac3Config::from_dac3(&stereo).unwrap();
        assert_eq!(
            (config.sample_rate(), config.channels(), config.bit_rate()),
            (48_000, 2, 96_000)
        );
        assert_eq!(config.to_dac3(), stereo);

        let surround = [0, 0, 0, 11, b'd', b'a', b'c', b'3', 0x50, 0x3d, 0x40];
        let config = Ac3Config::from_dac3(&surround).unwrap();
        assert_eq!(
            (config.sample_rate(), config.channels(), config.bit_rate()),
            (44_100, 6, 192_000)
        );
        assert_eq!(config.to_dac3(), surround);
    }

    #[test]
    fn dec3_round_trips_and_counts_dependent_substream_channels() {
        let dec3 = [
            0, 0, 0, 13, b'd', b'e', b'c', b'3', 0x06, 0x00, 0x20, 0x0f, 0x00,
        ];
        let config = Eac3Config::from_dec3(&dec3).unwrap();
        assert_eq!(config.data_rate, 192);
        assert_eq!((config.sample_rate(), config.channels()), (48_000, 6));
        assert_eq!(config.to_dec3(), dec3);

        // 7.1: a 5.1 independent substream with Lrs/Rrs in a dependent one.
        let mut seven_one = config.clone();
        seven_one.substreams[0].num_dep_sub = 1;
        seven_one.substreams[0].chan_loc = 0b0_1000_0000;
        assert_eq!(seven_one.channels(), 8);
        assert_eq!(
            Eac3Config::from_dec3(&seven_one.to_dec3()).unwrap(),
            seven_one
        );
    }

    #[test]
    fn truncated_or_mislabeled_boxes_are_malformed() {
        for bytes in [
            &[0, 0, 0, 10, b'd', b'a', b'c', b'3', 0x10, 0x10][..],
            &[0, 0, 0, 11, b'd', b'e', b'c', b'3', 0x10, 0x10, 0xc0][..],
            &[0, 0, 0, 9, b'd', b'a', b'c', b'3', 0x10, 0x10, 0xc0][..],
        ] {
            let error = Ac3Config::from_dac3(bytes).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::MalformedMedia, "{bytes:?}");
        }
        let error = Eac3Config::from_dec3(&[0, 0, 0, 10, b'd', b'e', b'c', b'3', 6, 0]);
        assert_eq!(error.unwrap_err().kind(), ErrorKind::MalformedMedia);
    }

    #[test]
    fn chanmap_locations_fold_into_chan_loc() {
        // Lrs/Rrs is chanmap location 6 and chan_loc's second bit; LFE2 is
        // location 14 and chan_loc's last.
        assert_eq!(chan_loc_from_chanmap(1 << (15 - 6)), 0b0_1000_0000);
        assert_eq!(chan_loc_from_chanmap(1 << (15 - 14)), 1);
        // L, C, R, Ls, Rs, Lts/Rts and LFE have no chan_loc bit.
        assert_eq!(chan_loc_from_chanmap(0xf805), 0);
    }

    /// A 64-byte E-AC-3 sync frame header of two-block frames at 48 kHz:
    /// a 3/2 with LFE independent frame, or a 2/2 dependent frame whose
    /// channel map carries Ls, Rs and Lrs/Rrs.
    fn two_block_frame(dependent: bool) -> Vec<u8> {
        let mut bits = BitWriter::default();
        bits.write(16, 0x0b77);
        bits.write(2, u32::from(dependent)); // strmtyp
        bits.write(3, 0); // substreamid
        bits.write(11, 31); // frmsiz: 32 words
        bits.write(2, 0); // fscod: 48 kHz
        bits.write(2, 1); // numblkscod: two blocks
        bits.write(3, if dependent { 6 } else { 7 });
        bits.write(1, u32::from(!dependent)); // lfeon
        bits.write(5, 16); // bsid
        bits.write(5, 31); // dialnorm
        bits.write(1, 0); // compre
        if dependent {
            bits.write(1, 1); // chanmape
            bits.write(16, 1 << (15 - 3) | 1 << (15 - 4) | 1 << (15 - 6));
        }
        let mut frame = bits.finish();
        frame.resize(64, 0);
        frame
    }

    #[test]
    fn packets_of_short_frames_count_each_dependent_substream_once() {
        // 1536 samples of 7.1 in two-block frames: three independent frames,
        // each followed by the same dependent substream's frame.
        let packet = [two_block_frame(false), two_block_frame(true)]
            .concat()
            .repeat(3);
        let config = Eac3Config::from_frames(&packet).unwrap();
        assert_eq!(config.substreams.len(), 1);
        let main = config.substreams[0];
        assert_eq!((main.acmod, main.lfe), (7, true));
        assert_eq!((main.num_dep_sub, main.chan_loc), (1, 0b0_1000_0000));
        assert_eq!(config.channels(), 8);
        // 384 bytes over 1536 samples at 48 kHz.
        assert_eq!(config.data_rate, 96);
    }
}
