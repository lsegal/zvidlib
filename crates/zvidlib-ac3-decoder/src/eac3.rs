//! E-AC-3 (Dolby Digital Plus, ETSI TS 102 366 Annex E) sync frames: the
//! `bsi` and `audfrm` headers, decoding one substream's frame, and combining
//! an independent substream with its dependent substreams into one program.

use crate::bits::BitReader;
use crate::block::{BlockState, FrameSyntax, MAX_BLOCKS, MAX_CHANNELS, REUSE, codec, decode_block};
use crate::dither::Dither;
use crate::eac3_tables::FRAME_EXPONENT_STRATEGY;
use crate::frame::{BLOCK_SAMPLES, DecoderState, OUTPUT_CHANNELS, decode_frame};
use crate::header::crc16;
use crate::tables::{FULL_BANDWIDTH_CHANNELS, SAMPLE_RATES};
use crate::transform::ChannelTransform;
use crate::{Error, ErrorKind, Result};

/// The most bytes [`parse_eac3_frame_header`] reads.
pub const EAC3_FRAME_HEADER_BYTES: usize = 13;

/// The most a seeded dither reads of a packet, as FFmpeg's decoder does.
const DITHER_SEED_BYTES: usize = 32_768;

/// Dependent substreams one independent substream can have.
const DEPENDENT_SUBSTREAMS: usize = 8;

/// What an E-AC-3 sync frame's header says about the frame and its
/// substream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Eac3FrameHeader {
    /// `strmtyp`: 0 for an independent substream, 1 for a dependent one, and
    /// 2 for an independent substream converted from AC-3.
    pub stream_type: u8,
    /// `substreamid`: which independent or dependent substream, from 0.
    pub substream_id: u8,
    /// The whole frame's length in bytes, header included.
    pub frame_bytes: usize,
    /// Sample rate in Hz: 48000, 44100 or 32000.
    pub sample_rate: u32,
    /// Audio blocks of 256 samples: 1, 2, 3 or 6.
    pub blocks: usize,
    /// Bit stream identification, 11 to 16.
    pub bsid: u8,
    /// Audio coding mode (A/52 Table 5.8).
    pub acmod: u8,
    /// Whether the frame carries a low-frequency effects channel.
    pub lfe: bool,
    /// The channels the frame codes, the LFE channel included.
    pub channels: u16,
    /// A dependent frame's custom channel map (Table E.1.4), from the
    /// left channel in the most significant bit to LFE in the least.
    pub channel_map: Option<u16>,
}

impl Eac3FrameHeader {
    /// Whether the frame belongs to a dependent substream, which adds
    /// channels to the independent substream before it.
    pub fn is_dependent(&self) -> bool {
        self.stream_type == 1
    }

    /// The samples per channel the frame decodes to.
    pub fn samples(&self) -> u32 {
        (self.blocks * BLOCK_SAMPLES) as u32
    }

    fn full_bandwidth_channels(&self) -> usize {
        FULL_BANDWIDTH_CHANNELS[usize::from(self.acmod)]
    }
}

/// Reads an E-AC-3 sync frame's header from the start of `data`.
///
/// AC-3 frames (`bsid` 10 and below) report [`ErrorKind::Codec`], as does
/// anything that is not an E-AC-3 sync frame. Frames of a later, incompatible
/// syntax (`bsid` above 16) and the reduced sample rates of older drafts of
/// the standard, whose `fscod` 3 ETSI TS 102 366 now reserves, report
/// [`ErrorKind::Unsupported`].
pub fn parse_eac3_frame_header(data: &[u8]) -> Result<Eac3FrameHeader> {
    read_header(&mut BitReader::new(data))
}

fn read_header(bits: &mut BitReader<'_>) -> Result<Eac3FrameHeader> {
    if bits.read(16)? != 0x0b77 {
        return Err(codec("E-AC-3 frame does not start with a sync word"));
    }
    let stream_type = bits.read(2)? as u8;
    let substream_id = bits.read(3)? as u8;
    let frame_bytes = (bits.read(11)? as usize + 1) * 2;
    let fscod = bits.read(2)? as usize;
    let blocks_code = bits.read(2)? as usize;
    let acmod = bits.read(3)? as u8;
    let lfe = bits.flag()?;
    let bsid = bits.read(5)? as u8;
    if bsid <= 10 {
        return Err(codec("E-AC-3 frame has an AC-3 bitstream ID"));
    }
    if bsid > 16 {
        return Err(Error::new(
            ErrorKind::Unsupported,
            format!("E-AC-3 bsid {bsid} is newer than this decoder"),
        ));
    }
    if stream_type == 3 {
        return Err(codec("E-AC-3 frame has the reserved stream type"));
    }
    if fscod == 3 {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "E-AC-3 frame uses the reserved, formerly reduced, sample rate code",
        ));
    }
    let mut header = Eac3FrameHeader {
        stream_type,
        substream_id,
        frame_bytes,
        sample_rate: SAMPLE_RATES[fscod],
        blocks: [1, 2, 3, 6][blocks_code],
        bsid,
        acmod,
        lfe,
        channels: 0,
        channel_map: None,
    };
    header.channels = (header.full_bandwidth_channels() + usize::from(lfe)) as u16;
    let programs = if acmod == 0 { 2 } else { 1 };
    for _ in 0..programs {
        bits.skip(5)?; // dialnorm
        if bits.flag()? {
            bits.skip(8)?; // compr
        }
    }
    if header.is_dependent() && bits.flag()? {
        header.channel_map = Some(bits.read(16)? as u16);
    }
    Ok(header)
}

/// Skips the rest of the `bsi` after [`read_header`]: mixing and
/// informational metadata and additional bit stream information.
fn skip_metadata(bits: &mut BitReader<'_>, header: &Eac3FrameHeader) -> Result<()> {
    let acmod = header.acmod;
    let programs = if acmod == 0 { 2 } else { 1 };
    if bits.flag()? {
        // mixmdate
        if acmod > 2 {
            bits.skip(2)?; // dmixmod
        }
        if acmod & 1 != 0 && acmod > 2 {
            bits.skip(6)?; // ltrtcmixlev, lorocmixlev
        }
        if acmod & 4 != 0 {
            bits.skip(6)?; // ltrtsurmixlev, lorosurmixlev
        }
        if header.lfe && bits.flag()? {
            bits.skip(5)?; // lfemixlevcod
        }
        if header.stream_type == 0 {
            for _ in 0..programs {
                if bits.flag()? {
                    bits.skip(6)?; // pgmscl
                }
            }
            if bits.flag()? {
                bits.skip(6)?; // extpgmscl
            }
            match bits.read(2)? {
                1 => bits.skip(5)?,
                2 => bits.skip(12)?,
                3 => {
                    let length = bits.read(5)? as usize;
                    bits.skip((length + 2) * 8)?;
                }
                _ => {}
            }
            if acmod < 2 {
                for _ in 0..programs {
                    if bits.flag()? {
                        bits.skip(14)?; // panmean, paninfo
                    }
                }
            }
            if bits.flag()? {
                // frmmixcfginfoe
                for _ in 0..header.blocks {
                    if header.blocks == 1 || bits.flag()? {
                        bits.skip(5)?; // blkmixcfginfo
                    }
                }
            }
        }
    }
    if bits.flag()? {
        // infomdate
        bits.skip(5)?; // bsmod, copyrightb, origbs
        if acmod == 2 {
            bits.skip(4)?; // dsurmod, dheadphonmod
        }
        if acmod >= 6 {
            bits.skip(2)?; // dsurexmod
        }
        for _ in 0..programs {
            if bits.flag()? {
                bits.skip(8)?; // mixlevel, roomtyp, adconvtyp
            }
        }
        bits.skip(1)?; // sourcefscod
    }
    if header.stream_type == 0 && header.blocks != 6 {
        bits.skip(1)?; // convsync
    }
    if header.stream_type == 2 && (header.blocks == 6 || bits.flag()?) {
        bits.skip(6)?; // frmsizecod
    }
    if bits.flag()? {
        let length = bits.read(6)? as usize + 1;
        bits.skip(length * 8)?; // addbsi
    }
    Ok(())
}

/// Reads `audfrm` (Annex E section E.1.2.3): the frame's syntax flags and
/// strategies. Transient pre-noise processing data, an optional decoder
/// post-process whose windows the standard leaves open, is read past and not
/// applied, as FFmpeg's decoder does.
fn read_audio_frame(bits: &mut BitReader<'_>, header: &Eac3FrameHeader) -> Result<FrameSyntax> {
    let blocks = header.blocks;
    let full_bandwidth = header.full_bandwidth_channels();
    let lfe_channel = full_bandwidth + 1;
    let mut syntax = FrameSyntax::ac3();
    syntax.eac3 = true;
    syntax.independent = header.stream_type == 0;
    let (exponent_syntax, aht) = if blocks == 6 {
        (bits.flag()?, bits.flag()?)
    } else {
        (true, false)
    };
    syntax.snr_offset_strategy = bits.read(2)? as u8;
    let transient_processing = bits.flag()?;
    syntax.block_switch = bits.flag()?;
    syntax.dither_flags = bits.flag()?;
    syntax.bit_allocation = bits.flag()?;
    syntax.fast_gain = bits.flag()?;
    syntax.delta = bits.flag()?;
    syntax.skip = bits.flag()?;
    let spx_attenuation = bits.flag()?;

    if header.acmod > 1 {
        for index in 0..blocks {
            syntax.coupling_strategy[index] = index == 0 || bits.flag()?;
            syntax.coupling_in_use[index] = if syntax.coupling_strategy[index] {
                bits.flag()?
            } else {
                syntax.coupling_in_use[index - 1]
            };
        }
    }
    let coupled_blocks = syntax.coupling_in_use.iter().filter(|&&used| used).count();

    if exponent_syntax {
        for index in 0..blocks {
            let first = usize::from(!syntax.coupling_in_use[index]);
            for strategy in &mut syntax.exponent_strategy[index][first..=full_bandwidth] {
                *strategy = bits.read(2)? as u8;
            }
        }
    } else {
        let first = usize::from(header.acmod <= 1 || coupled_blocks == 0);
        for channel in first..=full_bandwidth {
            let strategies = FRAME_EXPONENT_STRATEGY[bits.read(5)? as usize];
            for (block, strategy) in syntax.exponent_strategy.iter_mut().zip(strategies) {
                block[channel] = strategy;
            }
        }
    }
    if header.lfe {
        for strategies in &mut syntax.exponent_strategy[..blocks] {
            strategies[lfe_channel] = bits.read(1)? as u8;
        }
    }
    if header.stream_type == 0 && (blocks == 6 || bits.flag()?) {
        bits.skip(5 * full_bandwidth)?; // convexpstr
    }

    if aht {
        // A channel can use the AHT only if its exponents come once, in the
        // first block; the coupling channel only if it is coupled throughout
        // with no new coupling strategy either.
        let once = |channel: usize| {
            (1..MAX_BLOCKS).all(|index| syntax.exponent_strategy[index][channel] == REUSE)
        };
        let coupling_once = (1..MAX_BLOCKS).all(|index| !syntax.coupling_strategy[index]);
        let mut eligible = [false; MAX_CHANNELS];
        eligible[0] = coupled_blocks == MAX_BLOCKS && coupling_once && once(0);
        let last = full_bandwidth + usize::from(header.lfe);
        for (channel, eligible) in eligible.iter_mut().enumerate().take(last + 1).skip(1) {
            *eligible = once(channel);
        }
        for (aht, eligible) in syntax.aht[..=last].iter_mut().zip(eligible) {
            if eligible {
                *aht = bits.flag()?;
            }
        }
    }

    if syntax.snr_offset_strategy == 0 {
        let coarse = (bits.read(6)? as i32 - 15) << 4;
        syntax.frame_snr_offset = (coarse + bits.read(4)? as i32) << 2;
    }
    if transient_processing {
        for _ in 0..full_bandwidth {
            if bits.flag()? {
                bits.skip(18)?; // transprocloc, transproclen
            }
        }
    }
    if spx_attenuation {
        for attenuation in &mut syntax.spx_attenuation[1..=full_bandwidth] {
            if bits.flag()? {
                *attenuation = Some(bits.read(5)? as usize);
            }
        }
    }
    if blocks > 1 && bits.flag()? {
        // blkstrtinfo: (blocks - 1) * (4 + ceil(log2(words per frame))) bits.
        let words = header.frame_bytes / 2;
        let width = 4 + words.next_power_of_two().trailing_zeros() as usize;
        bits.skip((blocks - 1) * width)?;
    }
    Ok(syntax)
}

/// Decodes one E-AC-3 sync frame of one substream into each coded channel's
/// samples, the full-bandwidth channels in `acmod` order and then the LFE
/// channel.
fn decode_substream(
    transforms: &mut [ChannelTransform],
    dither: &mut Dither,
    data: &[u8],
) -> Result<(Eac3FrameHeader, Vec<Vec<f32>>)> {
    let mut bits = BitReader::new(data);
    let header = read_header(&mut bits)?;
    if data.len() < header.frame_bytes {
        return Err(codec("E-AC-3 packet is shorter than its sync frame"));
    }
    // The CRC of everything after the sync word, `crc2` included, is zero.
    if crc16(&data[2..header.frame_bytes]) != 0 {
        return Err(codec("E-AC-3 frame fails its CRC check"));
    }
    skip_metadata(&mut bits, &header)?;
    let syntax = read_audio_frame(&mut bits, &header)?;
    let fscod = SAMPLE_RATES
        .iter()
        .position(|&rate| rate == header.sample_rate)
        .expect("a sample rate from the table");
    let mut block = BlockState::new(header.acmod, header.lfe, fscod, &syntax);
    let channels = usize::from(header.channels);
    let mut output = vec![vec![0.0_f32; header.blocks * BLOCK_SAMPLES]; channels];
    for index in 0..header.blocks {
        decode_block(&mut block, &syntax, dither, &mut bits, index)?;
        for (channel, out) in output.iter_mut().enumerate() {
            let range = index * BLOCK_SAMPLES..(index + 1) * BLOCK_SAMPLES;
            transforms[channel].block(
                &block.coefficients[channel + 1],
                block.short_block[channel + 1],
                &mut out[range],
            );
        }
    }
    Ok((header, output))
}

/// Channel locations by their position in WAVE (`WAVEFORMATEXTENSIBLE`)
/// order, which zvidlib's audio decoders output: front left, right and
/// center, LFE, back left and right, front left and right of center, back
/// center, side left and right, then the top channels.
mod location {
    pub(super) const L: u8 = 0;
    pub(super) const R: u8 = 1;
    pub(super) const C: u8 = 2;
    pub(super) const LFE: u8 = 3;
    pub(super) const LRS: u8 = 4;
    pub(super) const RRS: u8 = 5;
    pub(super) const LC: u8 = 6;
    pub(super) const RC: u8 = 7;
    pub(super) const CS: u8 = 8;
    pub(super) const LS: u8 = 9;
    pub(super) const RS: u8 = 10;
    pub(super) const TS: u8 = 11;
    pub(super) const VHL: u8 = 12;
    pub(super) const VHC: u8 = 13;
    pub(super) const VHR: u8 = 14;
    pub(super) const LTS: u8 = 15;
    pub(super) const RTS: u8 = 17;
}

/// The locations of a frame's coded channels in coding order, from its
/// audio coding mode or a dependent frame's custom channel map (Table E.1.4).
fn locations(header: &Eac3FrameHeader) -> Result<Vec<u8>> {
    use location::*;
    let Some(map) = header.channel_map else {
        let mut locations = match header.acmod {
            0 | 2 => vec![L, R],
            1 => vec![C],
            3 => vec![L, C, R],
            4 => vec![L, R, CS],
            5 => vec![L, C, R, CS],
            6 => vec![L, R, LS, RS],
            _ => vec![L, C, R, LS, RS],
        };
        if header.lfe {
            locations.push(LFE);
        }
        return Ok(locations);
    };
    // Lsd/Rsd, Lw/Rw and LFE2 have no WAVE position.
    const MAP: [&[Option<u8>]; 16] = [
        &[Some(L)],
        &[Some(C)],
        &[Some(R)],
        &[Some(LS)],
        &[Some(RS)],
        &[Some(LC), Some(RC)],
        &[Some(LRS), Some(RRS)],
        &[Some(CS)],
        &[Some(TS)],
        &[None, None],
        &[None, None],
        &[Some(VHL), Some(VHR)],
        &[Some(VHC)],
        &[Some(LTS), Some(RTS)],
        &[None],
        &[Some(LFE)],
    ];
    let mut locations = Vec::new();
    for (bit, entries) in MAP.iter().enumerate() {
        if map >> (15 - bit) & 1 == 0 {
            continue;
        }
        for &entry in *entries {
            locations.push(entry.ok_or_else(|| {
                Error::new(
                    ErrorKind::Unsupported,
                    "E-AC-3 dependent substream carries a channel with no WAVE position",
                )
            })?);
        }
    }
    if locations.len() != usize::from(header.channels) {
        return Err(codec(
            "E-AC-3 channel map does not match the frame's channel count",
        ));
    }
    Ok(locations)
}

/// Decoder state that carries from one frame to the next: each substream's
/// transform overlap.
pub(crate) struct Eac3State {
    independent: DecoderState,
    dependent: Vec<Vec<ChannelTransform>>,
}

impl Eac3State {
    pub(crate) fn new() -> Self {
        Self {
            independent: DecoderState::new(),
            dependent: vec![vec![ChannelTransform::new(); OUTPUT_CHANNELS]; DEPENDENT_SUBSTREAMS],
        }
    }

    pub(crate) fn reset(&mut self) {
        self.independent.reset();
        for transform in self.dependent.iter_mut().flatten() {
            transform.reset();
        }
    }
}

/// One decoded program: its sample rate and, in WAVE order, each channel's
/// samples.
pub(crate) struct Program {
    pub(crate) sample_rate: u32,
    pub(crate) channels: Vec<Vec<f32>>,
}

/// Decodes the main program's independent frame at the start of `data`, an
/// E-AC-3 frame or an AC-3 one, with the dependent frames that follow it.
/// Returns the bytes those frames take, and the program unless the frames
/// belong to another independent substream, which is skipped.
pub(crate) fn decode_program(
    state: &mut Eac3State,
    data: &[u8],
) -> Result<(usize, Option<Program>)> {
    let Some(&bsid_byte) = data.get(5) else {
        return Err(codec("E-AC-3 frame ends before its header does"));
    };
    if bsid_byte >> 3 <= 10 {
        return decode_ac3_program(state, data);
    }
    let header = parse_eac3_frame_header(data)?;
    if header.is_dependent() {
        return Err(codec(
            "E-AC-3 dependent substream has no independent substream before it",
        ));
    }
    // The frame and the dependent frames after it.
    let mut length = header.frame_bytes;
    while length < data.len() {
        let next = parse_eac3_frame_header(&data[length..])?;
        if !next.is_dependent() {
            break;
        }
        length += next.frame_bytes;
    }
    if length > data.len() {
        return Err(codec("E-AC-3 packet is shorter than its sync frames"));
    }
    if header.substream_id != 0 {
        return Ok((length, None));
    }

    let mut dither = Dither::from_frame(&data[..data.len().min(DITHER_SEED_BYTES)]);
    let (header, coded) = decode_substream(&mut state.independent.transforms, &mut dither, data)?;
    // Each channel by location; a dependent substream's channel replaces an
    // independent one at the same location.
    let mut placed: Vec<(u8, Vec<f32>)> = locations(&header)?.into_iter().zip(coded).collect();
    let mut at = header.frame_bytes;
    while at < length {
        let frame = &data[at..length];
        let dependent = parse_eac3_frame_header(frame)?;
        let id = usize::from(dependent.substream_id);
        let (dependent, coded) = decode_substream(&mut state.dependent[id], &mut dither, frame)?;
        if dependent.blocks != header.blocks || dependent.sample_rate != header.sample_rate {
            return Err(codec(
                "E-AC-3 dependent substream differs from its independent substream in rate or \
                 length",
            ));
        }
        for (location, samples) in locations(&dependent)?.into_iter().zip(coded) {
            match placed.iter_mut().find(|(placed, _)| *placed == location) {
                Some(slot) => slot.1 = samples,
                None => placed.push((location, samples)),
            }
        }
        at += dependent.frame_bytes;
    }
    placed.sort_by_key(|&(location, _)| location);
    Ok((
        length,
        Some(Program {
            sample_rate: header.sample_rate,
            channels: placed.into_iter().map(|(_, samples)| samples).collect(),
        }),
    ))
}

/// An AC-3 frame, which an E-AC-3 stream may carry as its independent
/// substream 0.
fn decode_ac3_program(state: &mut Eac3State, data: &[u8]) -> Result<(usize, Option<Program>)> {
    let (header, interleaved) = decode_frame(&mut state.independent, data)?;
    let channels = usize::from(header.channels);
    let mut planar = vec![Vec::with_capacity(interleaved.len() / channels); channels];
    for frame in interleaved.chunks_exact(channels) {
        for (channel, &sample) in planar.iter_mut().zip(frame) {
            channel.push(sample);
        }
    }
    Ok((
        header.frame_bytes,
        Some(Program {
            sample_rate: header.sample_rate,
            channels: planar,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::location::*;
    use super::*;

    fn header(acmod: u8, lfe: bool, channel_map: Option<u16>) -> Eac3FrameHeader {
        let channels = (FULL_BANDWIDTH_CHANNELS[usize::from(acmod)] + usize::from(lfe)) as u16;
        Eac3FrameHeader {
            stream_type: u8::from(channel_map.is_some()),
            substream_id: 0,
            frame_bytes: 0,
            sample_rate: 48_000,
            blocks: 6,
            bsid: 16,
            acmod,
            lfe,
            channels,
            channel_map,
        }
    }

    /// Location bit `index` of Table E.1.4, from the most significant.
    fn bit(index: u16) -> u16 {
        1 << (15 - index)
    }

    #[test]
    fn coded_channels_take_their_coding_mode_locations() {
        assert_eq!(
            locations(&header(7, true, None)).unwrap(),
            [L, C, R, LS, RS, LFE]
        );
        assert_eq!(locations(&header(4, false, None)).unwrap(), [L, R, CS]);
        assert_eq!(locations(&header(1, false, None)).unwrap(), [C]);
    }

    /// A custom channel map places the coded channels in its bit order, pairs
    /// taking two; FFmpeg 9.1 misplaces the side pair of a 5.1 program whose
    /// dependent substream codes only the back pair, so this is the layout's
    /// test.
    #[test]
    fn custom_channel_maps_place_channels_in_bit_order() {
        assert_eq!(
            locations(&header(2, false, Some(bit(6)))).unwrap(),
            [LRS, RRS]
        );
        assert_eq!(
            locations(&header(6, true, Some(bit(3) | bit(4) | bit(6) | bit(15)))).unwrap(),
            [LS, RS, LRS, RRS, LFE]
        );
        assert_eq!(
            locations(&header(3, false, Some(bit(5) | bit(7)))).unwrap(),
            [LC, RC, CS]
        );
        assert_eq!(
            locations(&header(7, true, Some(bit(8) | bit(11) | bit(12) | bit(13)))).unwrap(),
            [TS, VHL, VHR, VHC, LTS, RTS]
        );
    }

    #[test]
    fn channel_maps_without_wave_positions_or_matching_counts_are_refused() {
        // Lw/Rw has no WAVE position.
        let error = locations(&header(2, false, Some(bit(10)))).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        // Three locations for two coded channels.
        let error = locations(&header(2, false, Some(bit(5) | bit(7)))).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec);
    }
}
