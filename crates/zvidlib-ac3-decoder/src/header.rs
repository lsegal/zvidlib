//! The AC-3 sync frame header: `syncinfo` and `bsi` (A/52 sections 5.3.1
//! and 5.3.2).

use crate::bits::BitReader;
use crate::tables::{BIT_RATES, FRAME_SIZE_WORDS, FULL_BANDWIDTH_CHANNELS, SAMPLE_RATES};
use crate::{Error, ErrorKind, Result};

/// The 16-bit word every AC-3 and E-AC-3 sync frame starts with.
pub const AC3_SYNC_WORD: u16 = 0x0B77;

/// How many PCM samples per channel one AC-3 sync frame decodes to: six
/// audio blocks of 256.
pub const AC3_SAMPLES_PER_FRAME: u32 = 1536;

/// The most bytes [`parse_ac3_frame_header`] reads: the sync information and
/// the bit stream information up to and including `lfeon`.
pub const AC3_FRAME_HEADER_BYTES: usize = 8;

/// What an AC-3 sync frame's header says about the frame and its stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Ac3FrameHeader {
    /// Sample rate in Hz: 48000, 44100 or 32000.
    pub sample_rate: u32,
    /// The whole frame's length in bytes, header included.
    pub frame_bytes: usize,
    /// Nominal bit rate in bits per second.
    pub bit_rate: u32,
    /// Bit stream identification; 8 and below is AC-3.
    pub bsid: u8,
    /// Audio coding mode (A/52 Table 5.8): which full-bandwidth channels the
    /// frame carries.
    pub acmod: u8,
    /// Whether the frame carries a low-frequency effects channel.
    pub lfe: bool,
    /// Output channels, the LFE channel included.
    pub channels: u16,
}

impl Ac3FrameHeader {
    /// The number of full-bandwidth channels, the LFE channel excluded.
    pub fn full_bandwidth_channels(&self) -> usize {
        FULL_BANDWIDTH_CHANNELS[usize::from(self.acmod)]
    }
}

/// Reads an AC-3 sync frame's header from the start of `data`.
///
/// E-AC-3 frames (`bsid` 11 to 16) and the reduced-sample-rate AC-3 variants
/// (`bsid` 9 and 10) report [`ErrorKind::Unsupported`]; anything that is not
/// an AC-3 sync frame reports [`ErrorKind::Codec`].
pub fn parse_ac3_frame_header(data: &[u8]) -> Result<Ac3FrameHeader> {
    let mut bits = BitReader::new(data);
    Ok(read_header(data, &mut bits)?.header)
}

pub(crate) struct ParsedHeader {
    pub(crate) header: Ac3FrameHeader,
    pub(crate) fscod: usize,
    /// Whether the dual-mono second channel's `dynrng2` and friends are
    /// present (`acmod == 0`).
    pub(crate) dual_mono: bool,
}

/// Reads the `syncinfo` and the `bsi` up to `lfeon`.
fn read_header(data: &[u8], bits: &mut BitReader<'_>) -> Result<ParsedHeader> {
    if bits.read(16)? != u32::from(AC3_SYNC_WORD) {
        return Err(codec("AC-3 frame does not start with a sync word"));
    }
    // `bsid` sits in the top five bits of the sixth byte in AC-3 and E-AC-3
    // frames alike, after fields whose layout differs between them.
    let Some(&bsid_byte) = data.get(5) else {
        return Err(codec("AC-3 frame ends before its header does"));
    };
    let bsid = bsid_byte >> 3;
    if bsid > 10 {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "E-AC-3 frames are not supported by the pure-Rust AC-3 decoder",
        ));
    }
    if bsid > 8 {
        return Err(Error::new(
            ErrorKind::Unsupported,
            format!("AC-3 bsid {bsid} (reduced sample rate) is not supported"),
        ));
    }
    bits.skip(16)?; // crc1
    let fscod = bits.read(2)? as usize;
    let frmsizecod = bits.read(6)? as usize;
    if fscod == 3 {
        return Err(codec("AC-3 frame uses the reserved sample rate code"));
    }
    if frmsizecod >= FRAME_SIZE_WORDS.len() {
        return Err(codec("AC-3 frame uses a reserved frame size code"));
    }
    bits.skip(5)?; // bsid
    bits.skip(3)?; // bsmod
    let acmod = bits.read(3)? as u8;
    if acmod & 1 != 0 && acmod != 1 {
        bits.skip(2)?; // cmixlev
    }
    if acmod & 4 != 0 {
        bits.skip(2)?; // surmixlev
    }
    if acmod == 2 {
        bits.skip(2)?; // dsurmod
    }
    let lfe = bits.flag()?;
    let full_bandwidth = FULL_BANDWIDTH_CHANNELS[usize::from(acmod)];
    Ok(ParsedHeader {
        header: Ac3FrameHeader {
            sample_rate: SAMPLE_RATES[fscod],
            frame_bytes: usize::from(FRAME_SIZE_WORDS[frmsizecod][fscod]) * 2,
            bit_rate: BIT_RATES[frmsizecod >> 1] * 1000,
            bsid,
            acmod,
            lfe,
            channels: (full_bandwidth + usize::from(lfe)) as u16,
        },
        fscod,
        dual_mono: acmod == 0,
    })
}

/// Reads the header and the rest of the `bsi`, leaving `bits` at the first
/// audio block.
pub(crate) fn read_frame_header(data: &[u8], bits: &mut BitReader<'_>) -> Result<ParsedHeader> {
    let header = read_header(data, bits)?;
    let programs = if header.dual_mono { 2 } else { 1 };
    for _ in 0..programs {
        bits.skip(5)?; // dialnorm
        if bits.flag()? {
            bits.skip(8)?; // compr
        }
        if bits.flag()? {
            bits.skip(8)?; // langcod
        }
        if bits.flag()? {
            bits.skip(7)?; // mixlevel, roomtyp
        }
    }
    bits.skip(2)?; // copyrightb, origbs
    if bits.flag()? {
        bits.skip(14)?; // timecod1
    }
    if bits.flag()? {
        bits.skip(14)?; // timecod2
    }
    if bits.flag()? {
        let length = bits.read(6)? as usize + 1;
        bits.skip(length * 8)?; // addbsi
    }
    Ok(header)
}

/// Checks a whole sync frame's CRCs (A/52 section 7.10.1): `crc2` makes the
/// CRC of everything after the sync word come out zero, and `crc1` the CRC of
/// the first five-eighths of the frame.
pub(crate) fn check_crc(frame: &[u8]) -> Result<()> {
    let five_eighths = ((frame.len() / 2) >> 1) + ((frame.len() / 2) >> 3);
    if crc16(&frame[2..five_eighths * 2]) != 0 || crc16(&frame[2..]) != 0 {
        return Err(codec("AC-3 frame fails its CRC check"));
    }
    Ok(())
}

/// CRC-16 with generator `x^16 + x^15 + x^2 + 1`, initial value zero.
pub(crate) fn crc16(data: &[u8]) -> u16 {
    let mut crc = 0_u16;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn codec(message: &str) -> Error {
    Error::new(ErrorKind::Codec, message)
}
