//! Uncompressed linear PCM audio: its format, how MP4, QuickTime and
//! Matroska describe it, and the conversion between its bytes and zvidlib's
//! interleaved `f32` samples.
//!
//! Every container describes PCM differently:
//!
//! - ISO/IEC 23003-5 MP4 sample entries `ipcm` (integer) and `fpcm`
//!   (floating point), whose `pcmC` box gives the byte order and sample size.
//! - QuickTime sound descriptions: `sowt` (little-endian) and `twos`
//!   (big-endian) 8- and 16-bit integers, `raw ` 8-bit unsigned integers,
//!   `in24`, `in32`, `fl32` and `fl64`, big-endian unless a `wave` box's
//!   `enda` says otherwise, and version 2 `lpcm` entries whose format flags
//!   say everything.
//! - Matroska `A_PCM/INT/LIT`, `A_PCM/INT/BIG` and `A_PCM/FLOAT/IEEE`
//!   tracks, whose `BitDepth` gives the sample size.
//!
//! ITU-T G.711 A-law and μ-law, 8-bit companded PCM, read the same way: from
//! QuickTime `alaw` and `ulaw` sound descriptions, and from Matroska
//! `A_MS/ACM` tracks whose `WAVEFORMATEX` format tag is `0x0006` (A-law) or
//! `0x0007` (μ-law).
//!
//! Each reads into one [`PcmConfig`], which a [`crate::Track`] carries as its
//! decoder configuration in the form [`PcmConfig::to_bytes`] writes. Every
//! packet is a whole number of interleaved frames, so a packet's decoded
//! length is its size over [`PcmConfig::bytes_per_frame`].

use crate::{Error, ErrorKind, Result, SampleRange};

/// The most channels a PCM track may have.
pub const MAX_PCM_CHANNELS: u16 = 8;

/// The most frames of PCM a demuxer puts in one packet, and the most the
/// native PCM encoder emits as one. QuickTime files commonly store PCM as one
/// sample per frame, many thousands to a chunk; the demuxers regroup those
/// into packets of at most this many frames, so a seek reads a few
/// kilobytes rather than a whole chunk.
pub const PCM_PACKET_FRAMES: u32 = 4096;

/// How many packets before the first one a read needs a PCM reader decodes:
/// none, since every frame stands alone.
pub const PCM_PREROLL_PACKETS: usize = 0;

/// The representation of one PCM sample.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PcmSampleFormat {
    /// Two's-complement signed integers.
    Signed,
    /// Unsigned integers offset by half their range. Only 8-bit samples are
    /// stored this way (QuickTime `raw `, Matroska `A_PCM/INT/LIT` at 8 bits).
    Unsigned,
    /// IEEE 754 binary floating point.
    Float,
    /// ITU-T G.711 A-law: 8-bit codes, each expanding to a 13-bit linear
    /// sample (QuickTime `alaw`, `WAVEFORMATEX` tag `0x0006`).
    ALaw,
    /// ITU-T G.711 μ-law: 8-bit codes, each expanding to a 14-bit linear
    /// sample (QuickTime `ulaw`, `WAVEFORMATEX` tag `0x0007`).
    MuLaw,
}

/// The `WAVEFORMATEX` `wFormatTag` of G.711 A-law.
const WAVE_FORMAT_ALAW: u16 = 0x0006;
/// The `WAVEFORMATEX` `wFormatTag` of G.711 μ-law.
const WAVE_FORMAT_MULAW: u16 = 0x0007;

/// The 16-bit linear value of each G.711 A-law code, per ITU-T G.711
/// Table 1a: the code's even bits are inverted, then its sign bit (set for
/// positive), 3-bit segment and 4-bit step give `(2 * step + 33) << (segment
/// - 1)` for segments 1 to 7 and `2 * step + 1` for segment 0, scaled by 8.
const ALAW_TO_LINEAR: [i16; 256] = {
    let mut table = [0_i16; 256];
    let mut code = 0;
    while code < 256 {
        let value = code as u8 ^ 0x55;
        let step = (value & 0x0f) as i16;
        let segment = ((value >> 4) & 0x07) as u32;
        let magnitude = if segment == 0 {
            (2 * step + 1) << 3
        } else {
            (2 * step + 33) << (segment + 2)
        };
        table[code] = if value & 0x80 != 0 {
            magnitude
        } else {
            -magnitude
        };
        code += 1;
    }
    table
};

/// The 16-bit linear value of each G.711 μ-law code, per ITU-T G.711
/// Table 2a: the code is inverted, then its sign bit (set for negative),
/// 3-bit segment and 4-bit step give `((2 * step + 33) << segment) - 33`,
/// scaled by 4.
const MULAW_TO_LINEAR: [i16; 256] = {
    let mut table = [0_i16; 256];
    let mut code = 0;
    while code < 256 {
        let value = !(code as u8);
        let step = (value & 0x0f) as i16;
        let segment = ((value >> 4) & 0x07) as u32;
        let magnitude = (((2 * step + 33) << segment) - 33) << 2;
        table[code] = if value & 0x80 != 0 {
            -magnitude
        } else {
            magnitude
        };
        code += 1;
    }
    table
};

/// The G.711 A-law code of a 16-bit linear sample: the inverse of
/// [`ALAW_TO_LINEAR`], rounding toward zero to the code below as ITU-T
/// G.711's encoder decision levels do.
fn linear_to_alaw(sample: i16) -> u8 {
    // The 13-bit magnitude, and the sign bit, set for positive samples.
    let (sign, magnitude) = if sample >= 0 {
        (0x80, (sample >> 3) as u16)
    } else {
        (0x00, ((-i32::from(sample) - 1) >> 3) as u16)
    };
    let code = if magnitude < 32 {
        magnitude >> 1
    } else {
        // The segment is how far the magnitude's top bit is past bit 4.
        let segment = (15 - magnitude.leading_zeros()) - 4;
        ((segment as u16) << 4) | ((magnitude >> segment) & 0x0f)
    };
    (sign | code as u8) ^ 0x55
}

/// The G.711 μ-law code of a 16-bit linear sample: the inverse of
/// [`MULAW_TO_LINEAR`], rounding toward zero as ITU-T G.711's encoder
/// decision levels do.
fn linear_to_mulaw(sample: i16) -> u8 {
    // The 14-bit magnitude, biased by 33 so each segment starts at a power
    // of two, and the sign bit, set for negative samples.
    let (sign, magnitude) = if sample >= 0 {
        (0x00, (sample >> 2) as u16)
    } else {
        (0x80, (-(i32::from(sample) >> 2)) as u16)
    };
    let biased = magnitude.min(8158) + 33;
    let segment = (15 - biased.leading_zeros()) - 5;
    let code = ((segment as u16) << 4) | ((biased >> (segment + 1)) & 0x0f);
    !(sign | code as u8)
}

/// The format of an uncompressed PCM audio track.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct PcmConfig {
    pub format: PcmSampleFormat,
    /// Bits per sample: 8, 16, 24 or 32 for integers, 32 or 64 for floats.
    pub bits_per_sample: u8,
    /// Whether multi-byte samples are stored least significant byte first.
    /// Irrelevant to 8-bit samples.
    pub little_endian: bool,
    /// Channels per frame, one to [`MAX_PCM_CHANNELS`], interleaved.
    pub channels: u16,
    pub sample_rate: u32,
}

/// The version of the record [`PcmConfig::to_bytes`] writes.
const CONFIG_VERSION: u8 = 0;
/// The length of that record.
const CONFIG_BYTES: usize = 10;

impl PcmConfig {
    /// A configuration, checked as [`Self::validate`] checks it.
    pub fn new(
        format: PcmSampleFormat,
        bits_per_sample: u8,
        little_endian: bool,
        channels: u16,
        sample_rate: u32,
    ) -> Result<Self> {
        let config = Self {
            format,
            bits_per_sample,
            little_endian,
            channels,
            sample_rate,
        };
        config.validate()?;
        Ok(config)
    }

    /// Fails unless the sample size suits the format, there are one to
    /// [`MAX_PCM_CHANNELS`] channels, and the sample rate is nonzero.
    pub fn validate(&self) -> Result<()> {
        let sized = match self.format {
            PcmSampleFormat::Signed => matches!(self.bits_per_sample, 8 | 16 | 24 | 32),
            PcmSampleFormat::Unsigned => self.bits_per_sample == 8,
            PcmSampleFormat::Float => matches!(self.bits_per_sample, 32 | 64),
            PcmSampleFormat::ALaw | PcmSampleFormat::MuLaw => self.bits_per_sample == 8,
        };
        if !sized {
            return Err(unsupported(format!(
                "{}-bit {:?} PCM is unsupported",
                self.bits_per_sample, self.format
            )));
        }
        if !(1..=MAX_PCM_CHANNELS).contains(&self.channels) {
            return Err(unsupported(format!(
                "PCM tracks must have one to {MAX_PCM_CHANNELS} channels"
            )));
        }
        if self.sample_rate == 0 {
            return Err(malformed("PCM sample rate is zero"));
        }
        Ok(())
    }

    pub fn bytes_per_sample(&self) -> usize {
        usize::from(self.bits_per_sample / 8)
    }

    /// The size of one interleaved frame: a sample of every channel.
    pub fn bytes_per_frame(&self) -> usize {
        self.bytes_per_sample() * usize::from(self.channels)
    }

    /// The configuration as a [`crate::Track`]'s `decoder_config` holds it:
    /// a version byte (0), the format (0 signed, 1 unsigned, 2 float, 3
    /// A-law, 4 μ-law), the
    /// bits per sample, a flags byte (bit 0 set for little-endian), and the
    /// channel count and sample rate as big-endian `u16` and `u32`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(CONFIG_BYTES);
        bytes.push(CONFIG_VERSION);
        bytes.push(match self.format {
            PcmSampleFormat::Signed => 0,
            PcmSampleFormat::Unsigned => 1,
            PcmSampleFormat::Float => 2,
            PcmSampleFormat::ALaw => 3,
            PcmSampleFormat::MuLaw => 4,
        });
        bytes.push(self.bits_per_sample);
        bytes.push(u8::from(self.little_endian));
        bytes.extend_from_slice(&self.channels.to_be_bytes());
        bytes.extend_from_slice(&self.sample_rate.to_be_bytes());
        bytes
    }

    /// Reads what [`Self::to_bytes`] writes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != CONFIG_BYTES || bytes[0] != CONFIG_VERSION {
            return Err(malformed("PCM decoder configuration is malformed"));
        }
        let format = match bytes[1] {
            0 => PcmSampleFormat::Signed,
            1 => PcmSampleFormat::Unsigned,
            2 => PcmSampleFormat::Float,
            3 => PcmSampleFormat::ALaw,
            4 => PcmSampleFormat::MuLaw,
            _ => return Err(malformed("PCM decoder configuration names no format")),
        };
        if bytes[3] > 1 {
            return Err(malformed("PCM decoder configuration has unknown flags"));
        }
        Self::new(
            format,
            bytes[2],
            bytes[3] == 1,
            u16::from_be_bytes([bytes[4], bytes[5]]),
            u32::from_be_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]),
        )
    }

    /// The configuration of an ISO/IEC 23003-5 `ipcm` or `fpcm` sample
    /// entry, from its four-character code and its `pcmC` box's payload
    /// (the full-box header, then `format_flags` and `PCM_sample_size`).
    pub fn from_pcmc(
        sample_entry: &[u8; 4],
        pcmc_payload: &[u8],
        channels: u16,
        sample_rate: u32,
    ) -> Result<Self> {
        let format = match sample_entry {
            b"ipcm" => PcmSampleFormat::Signed,
            b"fpcm" => PcmSampleFormat::Float,
            _ => return Err(unsupported("pcmC belongs to an ipcm or fpcm sample entry")),
        };
        if pcmc_payload.len() < 6 || pcmc_payload[0] != 0 {
            return Err(malformed("pcmC box is malformed or of an unknown version"));
        }
        Self::new(
            format,
            pcmc_payload[5],
            pcmc_payload[4] & 1 == 1,
            channels,
            sample_rate,
        )
    }

    /// The MP4 sample entry this configuration is written as, `ipcm` or
    /// `fpcm`, and its complete `pcmC` box. Unsigned and G.711 samples have
    /// no ISO/IEC 23003-5 form.
    pub fn to_mp4(&self) -> Result<([u8; 4], Vec<u8>)> {
        let entry = match self.format {
            PcmSampleFormat::Signed => *b"ipcm",
            PcmSampleFormat::Float => *b"fpcm",
            PcmSampleFormat::Unsigned => {
                return Err(unsupported(
                    "MP4 ipcm samples are signed; unsigned PCM cannot be written to MP4",
                ));
            }
            PcmSampleFormat::ALaw | PcmSampleFormat::MuLaw => {
                return Err(unsupported(
                    "G.711 A-law and μ-law audio cannot be written to MP4",
                ));
            }
        };
        let mut pcmc = Vec::with_capacity(14);
        pcmc.extend_from_slice(&14_u32.to_be_bytes());
        pcmc.extend_from_slice(b"pcmC");
        pcmc.extend_from_slice(&[0; 4]);
        pcmc.push(u8::from(self.little_endian));
        pcmc.push(self.bits_per_sample);
        Ok((entry, pcmc))
    }

    /// The configuration of a Matroska `A_PCM/*` track, or `None` for any
    /// other `CodecID`. Matroska's little-endian integer mapping stores 8-bit
    /// samples unsigned, as WAV does; its big-endian one, signed.
    pub fn from_matroska(
        codec_id: &str,
        bit_depth: u8,
        channels: u16,
        sample_rate: u32,
    ) -> Option<Result<Self>> {
        let (format, little_endian) = match codec_id {
            "A_PCM/INT/LIT" if bit_depth == 8 => (PcmSampleFormat::Unsigned, true),
            "A_PCM/INT/LIT" => (PcmSampleFormat::Signed, true),
            "A_PCM/INT/BIG" => (PcmSampleFormat::Signed, false),
            "A_PCM/FLOAT/IEEE" => (PcmSampleFormat::Float, true),
            _ => return None,
        };
        Some(Self::new(
            format,
            bit_depth,
            little_endian,
            channels,
            sample_rate,
        ))
    }

    /// The configuration of a Matroska `A_MS/ACM` track, from its
    /// `CodecPrivate` `WAVEFORMATEX` record: `None` unless its `wFormatTag`
    /// is G.711 A-law (`0x0006`) or μ-law (`0x0007`), the only ones zvidlib
    /// reads. The record's channel count and sample rate are the track's;
    /// its samples must be 8 bits.
    pub fn from_waveformatex(record: &[u8]) -> Option<Result<Self>> {
        let field = |offset: usize, width: usize| -> Option<u32> {
            let bytes = record.get(offset..offset + width)?;
            Some(
                bytes
                    .iter()
                    .rev()
                    .fold(0, |value, &byte| value << 8 | u32::from(byte)),
            )
        };
        let format = match field(0, 2)? as u16 {
            WAVE_FORMAT_ALAW => PcmSampleFormat::ALaw,
            WAVE_FORMAT_MULAW => PcmSampleFormat::MuLaw,
            _ => return None,
        };
        let (Some(channels), Some(sample_rate), Some(bits)) =
            (field(2, 2), field(4, 4), field(14, 2))
        else {
            return Some(Err(malformed("A_MS/ACM WAVEFORMATEX record is truncated")));
        };
        if bits != 8 {
            return Some(Err(unsupported(format!(
                "{bits}-bit G.711 audio is unsupported"
            ))));
        }
        Some(Self::new(format, 8, true, channels as u16, sample_rate))
    }

    /// The Matroska `CodecID` this configuration is written as. Matroska has
    /// no big-endian float mapping, nor a little-endian signed 8-bit one;
    /// G.711 audio is not written to Matroska.
    pub fn matroska_codec_id(&self) -> Result<&'static str> {
        match (self.format, self.little_endian || self.bits_per_sample == 8) {
            (PcmSampleFormat::ALaw | PcmSampleFormat::MuLaw, _) => Err(unsupported(
                "G.711 A-law and μ-law audio cannot be written to Matroska",
            )),
            (PcmSampleFormat::Unsigned, _) => Ok("A_PCM/INT/LIT"),
            (PcmSampleFormat::Signed, _) if self.bits_per_sample == 8 => Ok("A_PCM/INT/BIG"),
            (PcmSampleFormat::Signed, true) => Ok("A_PCM/INT/LIT"),
            (PcmSampleFormat::Signed, false) => Ok("A_PCM/INT/BIG"),
            (PcmSampleFormat::Float, true) => Ok("A_PCM/FLOAT/IEEE"),
            (PcmSampleFormat::Float, false) => Err(unsupported(
                "Matroska has no big-endian floating-point PCM mapping",
            )),
        }
    }

    /// The WebCodecs codec string for this format, when the registry has
    /// one: little-endian `pcm-u8`, `pcm-s16`, `pcm-s24`, `pcm-s32` and
    /// `pcm-f32`, and `alaw` and `ulaw`.
    pub fn webcodecs_codec(&self) -> Option<&'static str> {
        if !self.little_endian && self.bits_per_sample > 8 {
            return None;
        }
        match (self.format, self.bits_per_sample) {
            (PcmSampleFormat::Unsigned, 8) => Some("pcm-u8"),
            (PcmSampleFormat::Signed, 16) => Some("pcm-s16"),
            (PcmSampleFormat::Signed, 24) => Some("pcm-s24"),
            (PcmSampleFormat::Signed, 32) => Some("pcm-s32"),
            (PcmSampleFormat::Float, 32) => Some("pcm-f32"),
            (PcmSampleFormat::ALaw, 8) => Some("alaw"),
            (PcmSampleFormat::MuLaw, 8) => Some("ulaw"),
            _ => None,
        }
    }

    /// How many frames `bytes` bytes of PCM hold. Fails unless they are a
    /// whole, nonzero number of frames.
    pub fn frames_in(&self, bytes: u64) -> Result<u64> {
        let frame = self.bytes_per_frame() as u64;
        if bytes == 0 || bytes % frame != 0 {
            return Err(malformed(format!(
                "a PCM packet of {bytes} bytes is not a whole number of {frame}-byte frames"
            )));
        }
        Ok(bytes / frame)
    }

    /// The decoded interval of each packet of the given sizes, in order.
    pub fn decoded_ranges(&self, sizes: impl IntoIterator<Item = u32>) -> Result<Vec<SampleRange>> {
        let mut start = 0_u64;
        sizes
            .into_iter()
            .map(|size| {
                let end = start
                    .checked_add(self.frames_in(u64::from(size))?)
                    .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "PCM timing overflow"))?;
                let range = SampleRange::new(start, end)?;
                start = end;
                Ok(range)
            })
            .collect()
    }

    /// Converts a packet of interleaved PCM to `f32` samples, appending them
    /// to `output`.
    ///
    /// An integer sample of `n` bits becomes `value / 2^(n - 1)`, exactly for
    /// up to 24 bits; an unsigned 8-bit sample is first offset by -128. A
    /// 32-bit float is copied, and a 64-bit one rounded to the nearest `f32`.
    /// A G.711 code expands to its 16-bit linear value per ITU-T G.711,
    /// which then becomes `value / 2^15` exactly.
    /// Fails unless `packet` is a whole number of frames.
    pub fn decode_into(&self, packet: &[u8], output: &mut Vec<f32>) -> Result<()> {
        self.frames_in(packet.len() as u64)?;
        let width = self.bytes_per_sample();
        output.reserve(packet.len() / width);
        let le = self.little_endian;
        let samples = packet.chunks_exact(width);
        match (self.format, width) {
            (PcmSampleFormat::Unsigned, 1) => {
                output.extend(samples.map(|s| f32::from(i16::from(s[0]) - 128) / 128.0));
            }
            (PcmSampleFormat::ALaw, 1) => {
                output.extend(
                    packet
                        .iter()
                        .map(|&code| f32::from(ALAW_TO_LINEAR[usize::from(code)]) / 32_768.0),
                );
            }
            (PcmSampleFormat::MuLaw, 1) => {
                output.extend(
                    packet
                        .iter()
                        .map(|&code| f32::from(MULAW_TO_LINEAR[usize::from(code)]) / 32_768.0),
                );
            }
            (PcmSampleFormat::Signed, 1) => {
                output.extend(samples.map(|s| f32::from(s[0] as i8) / 128.0));
            }
            (PcmSampleFormat::Signed, 2) => output.extend(samples.map(|s| {
                let bytes = [s[0], s[1]];
                let value = if le {
                    i16::from_le_bytes(bytes)
                } else {
                    i16::from_be_bytes(bytes)
                };
                f32::from(value) / 32_768.0
            })),
            (PcmSampleFormat::Signed, 3) => output.extend(samples.map(|s| {
                let bytes = if le {
                    [0, s[0], s[1], s[2]]
                } else {
                    [0, s[2], s[1], s[0]]
                };
                // The 24-bit value in the top bytes, sign-extended by the
                // arithmetic shift.
                (i32::from_le_bytes(bytes) >> 8) as f32 / 8_388_608.0
            })),
            (PcmSampleFormat::Signed, 4) => output.extend(samples.map(|s| {
                let bytes = [s[0], s[1], s[2], s[3]];
                let value = if le {
                    i32::from_le_bytes(bytes)
                } else {
                    i32::from_be_bytes(bytes)
                };
                (f64::from(value) / 2_147_483_648.0) as f32
            })),
            (PcmSampleFormat::Float, 4) => output.extend(samples.map(|s| {
                let bytes = [s[0], s[1], s[2], s[3]];
                if le {
                    f32::from_le_bytes(bytes)
                } else {
                    f32::from_be_bytes(bytes)
                }
            })),
            (PcmSampleFormat::Float, 8) => output.extend(samples.map(|s| {
                let bytes: [u8; 8] = s.try_into().expect("8-byte chunk");
                (if le {
                    f64::from_le_bytes(bytes)
                } else {
                    f64::from_be_bytes(bytes)
                }) as f32
            })),
            _ => return Err(unsupported("PCM sample format is unsupported")),
        }
        Ok(())
    }

    /// Converts interleaved `f32` samples to this format's bytes, appending
    /// them to `output`: the inverse of [`Self::decode_into`].
    ///
    /// An integer sample is `round(sample * 2^(n - 1))` clamped to the
    /// format's range (NaN becomes zero), so samples [`Self::decode_into`]
    /// produced convert back to the same integers. A G.711 sample is
    /// quantized to 16 bits that way, then companded to the code whose
    /// decision interval holds it, so decoded G.711 codes encode back to the
    /// same codes.
    pub fn encode_into(&self, samples: &[f32], output: &mut Vec<u8>) -> Result<()> {
        self.validate()?;
        let width = self.bytes_per_sample();
        output.reserve(samples.len() * width);
        let le = self.little_endian;
        let quantize = |sample: f32, bits: u8| -> i64 {
            let scale = (1_i64 << (bits - 1)) as f64;
            // `as` maps NaN to zero.
            (f64::from(sample) * scale)
                .round()
                .clamp(-scale, scale - 1.0) as i64
        };
        for &sample in samples {
            match self.format {
                PcmSampleFormat::Unsigned => output.push((quantize(sample, 8) + 128) as u8),
                PcmSampleFormat::ALaw => output.push(linear_to_alaw(quantize(sample, 16) as i16)),
                PcmSampleFormat::MuLaw => {
                    output.push(linear_to_mulaw(quantize(sample, 16) as i16));
                }
                PcmSampleFormat::Signed => {
                    let value = quantize(sample, self.bits_per_sample);
                    let bytes = (value as i32).to_le_bytes();
                    let bytes = &bytes[..width];
                    if le {
                        output.extend_from_slice(bytes);
                    } else {
                        output.extend(bytes.iter().rev());
                    }
                }
                PcmSampleFormat::Float if width == 4 => output.extend_from_slice(&if le {
                    sample.to_le_bytes()
                } else {
                    sample.to_be_bytes()
                }),
                PcmSampleFormat::Float => output.extend_from_slice(&if le {
                    f64::from(sample).to_le_bytes()
                } else {
                    f64::from(sample).to_be_bytes()
                }),
            }
        }
        Ok(())
    }
}

/// The QuickTime sound description fields that describe PCM: the entry's
/// four-character code, the version 0 `channelcount`, `samplesize` and
/// 16.16 `samplerate`, and for version 2 the `audioSampleRate`,
/// `numAudioChannels`, `constBitsPerChannel` and `formatSpecificFlags`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuickTimeSound {
    pub(crate) entry: [u8; 4],
    pub(crate) channels: u16,
    pub(crate) sample_size: u16,
    pub(crate) sample_rate: u32,
    /// A version 2 entry's fields: rate, channels, bits and flags.
    pub(crate) v2: Option<(f64, u32, u32, u32)>,
    /// The `enda` atom's value in the entry's `wave` box: whether samples
    /// are little-endian.
    pub(crate) little_endian: Option<bool>,
}

/// `kAudioFormatFlagIsFloat`, `kAudioFormatFlagIsBigEndian` and
/// `kAudioFormatFlagIsSignedInteger`.
const LPCM_FLOAT: u32 = 1;
const LPCM_BIG_ENDIAN: u32 = 2;
const LPCM_SIGNED: u32 = 4;

/// Whether `entry` is a QuickTime sound description zvidlib reads as PCM.
pub(crate) fn is_quicktime_pcm(entry: &[u8; 4]) -> bool {
    matches!(
        entry,
        b"sowt"
            | b"twos"
            | b"raw "
            | b"in24"
            | b"in32"
            | b"fl32"
            | b"fl64"
            | b"lpcm"
            | b"alaw"
            | b"ulaw"
    )
}

impl QuickTimeSound {
    pub(crate) fn config(&self) -> Result<PcmConfig> {
        if self.entry == *b"lpcm" {
            let Some((rate, channels, bits, flags)) = self.v2 else {
                return Err(malformed(
                    "a QuickTime lpcm sound description must be version 2",
                ));
            };
            if rate.fract() != 0.0 || !(1.0..=f64::from(u32::MAX)).contains(&rate) {
                return Err(unsupported("fractional PCM sample rates are unsupported"));
            }
            let format = if flags & LPCM_FLOAT != 0 {
                PcmSampleFormat::Float
            } else if flags & LPCM_SIGNED != 0 || bits > 8 {
                PcmSampleFormat::Signed
            } else {
                PcmSampleFormat::Unsigned
            };
            return PcmConfig::new(
                format,
                u8::try_from(bits).map_err(|_| unsupported("PCM sample size is unsupported"))?,
                flags & LPCM_BIG_ENDIAN == 0,
                u16::try_from(channels).map_err(|_| unsupported("too many PCM channels"))?,
                rate as u32,
            );
        }
        let (channels, sample_rate) = match self.v2 {
            Some((rate, channels, _, _)) if rate.fract() == 0.0 && rate >= 1.0 => (
                u16::try_from(channels).map_err(|_| unsupported("too many PCM channels"))?,
                rate as u32,
            ),
            Some(_) => return Err(unsupported("fractional PCM sample rates are unsupported")),
            None => (self.channels, self.sample_rate),
        };
        let big = |default_bits: u8| -> (PcmSampleFormat, u8, bool) {
            (
                PcmSampleFormat::Signed,
                default_bits,
                self.little_endian.unwrap_or(false),
            )
        };
        let (format, bits, little_endian) = match &self.entry {
            b"sowt" => (PcmSampleFormat::Signed, self.integer_size()?, true),
            b"twos" => (PcmSampleFormat::Signed, self.integer_size()?, false),
            b"raw " => (PcmSampleFormat::Unsigned, 8, true),
            // A G.711 entry's `samplesize` is commonly the 16 bits it
            // expands to; every code is one byte whatever it says.
            b"alaw" => (PcmSampleFormat::ALaw, 8, true),
            b"ulaw" => (PcmSampleFormat::MuLaw, 8, true),
            b"in24" => big(24),
            b"in32" => big(32),
            b"fl32" => (
                PcmSampleFormat::Float,
                32,
                self.little_endian.unwrap_or(false),
            ),
            b"fl64" => (
                PcmSampleFormat::Float,
                64,
                self.little_endian.unwrap_or(false),
            ),
            _ => return Err(unsupported("unsupported QuickTime sound description")),
        };
        PcmConfig::new(format, bits, little_endian, channels, sample_rate)
    }

    /// A `sowt` or `twos` entry's sample size: 8 or 16 bits, from its
    /// `samplesize` field, or a version 2 entry's `constBitsPerChannel`.
    fn integer_size(&self) -> Result<u8> {
        let bits = self
            .v2
            .map_or(u32::from(self.sample_size), |(_, _, bits, _)| bits);
        match bits {
            8 => Ok(8),
            16 => Ok(16),
            _ => Err(unsupported(format!(
                "{bits}-bit QuickTime sowt or twos audio is unsupported"
            ))),
        }
    }
}

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_format() -> Vec<PcmConfig> {
        let mut configs = Vec::new();
        for little_endian in [false, true] {
            for bits in [8, 16, 24, 32] {
                configs.push(
                    PcmConfig::new(PcmSampleFormat::Signed, bits, little_endian, 2, 48_000)
                        .unwrap(),
                );
            }
            for bits in [32, 64] {
                configs.push(
                    PcmConfig::new(PcmSampleFormat::Float, bits, little_endian, 3, 96_000).unwrap(),
                );
            }
            configs.push(
                PcmConfig::new(PcmSampleFormat::Unsigned, 8, little_endian, 1, 8_000).unwrap(),
            );
        }
        configs
    }

    #[test]
    fn configurations_round_trip_through_their_bytes() {
        for config in every_format() {
            assert_eq!(PcmConfig::from_bytes(&config.to_bytes()).unwrap(), config);
        }
        assert!(PcmConfig::from_bytes(&[1, 0, 16, 1, 0, 1, 0, 0, 0xbb, 0x80]).is_err());
        assert!(PcmConfig::from_bytes(&[0, 0, 16, 1, 0, 1, 0, 0, 0xbb]).is_err());
        assert!(PcmConfig::from_bytes(&[0, 3, 16, 1, 0, 1, 0, 0, 0xbb, 0x80]).is_err());
    }

    #[test]
    fn invalid_formats_are_refused() {
        assert!(PcmConfig::new(PcmSampleFormat::Signed, 20, true, 2, 48_000).is_err());
        assert!(PcmConfig::new(PcmSampleFormat::Unsigned, 16, true, 2, 48_000).is_err());
        assert!(PcmConfig::new(PcmSampleFormat::Float, 16, true, 2, 48_000).is_err());
        assert!(PcmConfig::new(PcmSampleFormat::Signed, 16, true, 0, 48_000).is_err());
        assert!(PcmConfig::new(PcmSampleFormat::Signed, 16, true, 9, 48_000).is_err());
        assert!(PcmConfig::new(PcmSampleFormat::Signed, 16, true, 2, 0).is_err());
    }

    #[test]
    fn integer_samples_survive_a_round_trip_through_f32() {
        for config in every_format() {
            let width = config.bytes_per_sample();
            let frames = 37;
            let bytes: Vec<u8> = (0..frames * config.bytes_per_frame())
                .map(|index| (index * 151 + 7) as u8)
                .collect();
            let mut samples = Vec::new();
            config.decode_into(&bytes, &mut samples).unwrap();
            assert_eq!(samples.len(), frames * usize::from(config.channels));
            let mut encoded = Vec::new();
            config.encode_into(&samples, &mut encoded).unwrap();
            match (config.format, width) {
                // A 32-bit integer has more precision than an `f32`.
                (PcmSampleFormat::Signed, 4) => {
                    let mut again = Vec::new();
                    config.decode_into(&encoded, &mut again).unwrap();
                    assert_eq!(again, samples, "{config:?}");
                }
                // A 64-bit float rounds to an `f32` and widens back exactly.
                (PcmSampleFormat::Float, 8) => {
                    let mut again = Vec::new();
                    config.decode_into(&encoded, &mut again).unwrap();
                    assert_eq!(
                        again.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
                        samples.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
                        "{config:?}"
                    );
                }
                (PcmSampleFormat::Float, _) => {
                    assert_eq!(encoded, bytes, "{config:?}");
                }
                _ => assert_eq!(encoded, bytes, "{config:?}"),
            }
        }
    }

    #[test]
    fn decoding_scales_integers_to_unit_range() {
        let s16 = PcmConfig::new(PcmSampleFormat::Signed, 16, true, 1, 48_000).unwrap();
        let mut out = Vec::new();
        s16.decode_into(&[0x00, 0x80, 0xff, 0x7f, 0x00, 0x40], &mut out)
            .unwrap();
        assert_eq!(out, [-1.0, 32_767.0 / 32_768.0, 0.5]);
        let s24 = PcmConfig::new(PcmSampleFormat::Signed, 24, false, 1, 48_000).unwrap();
        out.clear();
        s24.decode_into(&[0x80, 0x00, 0x00, 0xff, 0xff, 0xff], &mut out)
            .unwrap();
        assert_eq!(out, [-1.0, -1.0 / 8_388_608.0]);
        let u8 = PcmConfig::new(PcmSampleFormat::Unsigned, 8, true, 1, 8_000).unwrap();
        out.clear();
        u8.decode_into(&[0, 128, 255], &mut out).unwrap();
        assert_eq!(out, [-1.0, 0.0, 127.0 / 128.0]);
    }

    #[test]
    fn encoding_clamps_out_of_range_samples() {
        let s16 = PcmConfig::new(PcmSampleFormat::Signed, 16, false, 1, 48_000).unwrap();
        let mut out = Vec::new();
        s16.encode_into(&[2.0, -2.0, f32::NAN], &mut out).unwrap();
        assert_eq!(out, [0x7f, 0xff, 0x80, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn packets_must_hold_whole_frames() {
        let config = PcmConfig::new(PcmSampleFormat::Signed, 24, true, 2, 48_000).unwrap();
        assert!(config.decode_into(&[0; 7], &mut Vec::new()).is_err());
        assert!(config.decode_into(&[], &mut Vec::new()).is_err());
        let ranges = config.decoded_ranges([12, 6, 600]).unwrap();
        assert_eq!(
            ranges,
            [
                SampleRange::new(0, 2).unwrap(),
                SampleRange::new(2, 3).unwrap(),
                SampleRange::new(3, 103).unwrap()
            ]
        );
        assert!(config.decoded_ranges([12, 5]).is_err());
    }

    #[test]
    fn pcmc_and_matroska_mappings_round_trip() {
        for config in every_format() {
            if let Ok((entry, pcmc)) = config.to_mp4() {
                let parsed =
                    PcmConfig::from_pcmc(&entry, &pcmc[8..], config.channels, config.sample_rate)
                        .unwrap();
                assert_eq!(parsed.format, config.format);
                assert_eq!(parsed.bits_per_sample, config.bits_per_sample);
                if config.bits_per_sample > 8 {
                    assert_eq!(parsed.little_endian, config.little_endian);
                }
            } else {
                assert_eq!(config.format, PcmSampleFormat::Unsigned);
            }
            if let Ok(codec_id) = config.matroska_codec_id() {
                let parsed = PcmConfig::from_matroska(
                    codec_id,
                    config.bits_per_sample,
                    config.channels,
                    config.sample_rate,
                )
                .unwrap()
                .unwrap();
                assert_eq!(parsed.format, config.format, "{config:?}");
                assert_eq!(parsed.bits_per_sample, config.bits_per_sample);
                if config.bits_per_sample > 8 {
                    assert_eq!(parsed.little_endian, config.little_endian);
                }
            } else {
                assert_eq!(config.format, PcmSampleFormat::Float);
                assert!(!config.little_endian);
            }
        }
        assert!(PcmConfig::from_matroska("A_OPUS", 16, 2, 48_000).is_none());
    }

    #[test]
    fn quicktime_sound_descriptions_read_as_pcm() {
        let sound = |entry: &[u8; 4], sample_size, little_endian, v2| QuickTimeSound {
            entry: *entry,
            channels: 2,
            sample_size,
            sample_rate: 44_100,
            v2,
            little_endian,
        };
        let config = sound(b"sowt", 16, None, None).config().unwrap();
        assert_eq!(
            (config.format, config.bits_per_sample, config.little_endian),
            (PcmSampleFormat::Signed, 16, true)
        );
        let config = sound(b"twos", 8, None, None).config().unwrap();
        assert_eq!((config.bits_per_sample, config.little_endian), (8, false));
        let config = sound(b"in24", 16, Some(true), None).config().unwrap();
        assert_eq!((config.bits_per_sample, config.little_endian), (24, true));
        let config = sound(b"fl64", 16, None, None).config().unwrap();
        assert_eq!(
            (config.format, config.bits_per_sample, config.little_endian),
            (PcmSampleFormat::Float, 64, false)
        );
        let config = sound(b"raw ", 8, None, None).config().unwrap();
        assert_eq!(config.format, PcmSampleFormat::Unsigned);
        let config = sound(b"lpcm", 16, None, Some((96_000.0, 6, 32, 9)))
            .config()
            .unwrap();
        assert_eq!(
            (
                config.format,
                config.bits_per_sample,
                config.little_endian,
                config.channels,
                config.sample_rate
            ),
            (PcmSampleFormat::Float, 32, true, 6, 96_000)
        );
        let config = sound(b"lpcm", 16, None, Some((48_000.0, 2, 24, 6)))
            .config()
            .unwrap();
        assert_eq!(
            (config.format, config.bits_per_sample, config.little_endian),
            (PcmSampleFormat::Signed, 24, false)
        );
        assert!(sound(b"lpcm", 16, None, None).config().is_err());
        assert!(
            sound(b"lpcm", 16, None, Some((44_100.5, 2, 16, 4)))
                .config()
                .is_err()
        );
        assert!(sound(b"sowt", 24, None, None).config().is_err());
    }

    fn g711(format: PcmSampleFormat, channels: u16) -> PcmConfig {
        PcmConfig::new(format, 8, true, channels, 8_000).unwrap()
    }

    /// Values from ITU-T G.711 Tables 1a and 2a: the smallest and largest
    /// magnitudes of each law, and a step in segments 0, 1 and 4.
    #[test]
    fn g711_codes_expand_to_the_itu_tables() {
        for (code, value) in [
            (0xd5, 8),
            (0x55, -8),
            (0xd4, 24),
            (0xc5, 264),
            (0x85, 4_224),
            (0xaa, 32_256),
            (0x2a, -32_256),
        ] {
            assert_eq!(ALAW_TO_LINEAR[code], value, "A-law {code:#04x}");
        }
        for (code, value) in [
            (0xff, 0),
            (0x7f, 0),
            (0xfe, 8),
            (0xef, 132),
            (0xbf, 1_980),
            (0x80, 32_124),
            (0x00, -32_124),
        ] {
            assert_eq!(MULAW_TO_LINEAR[code], value, "μ-law {code:#04x}");
        }
        // A-law is odd-symmetric about its sign bit; so is μ-law.
        for code in 0..128 {
            assert_eq!(ALAW_TO_LINEAR[code], -ALAW_TO_LINEAR[code | 0x80]);
            assert_eq!(MULAW_TO_LINEAR[code], -MULAW_TO_LINEAR[code | 0x80]);
        }
    }

    #[test]
    fn g711_samples_decode_and_encode_back_to_the_same_codes() {
        for (format, table) in [
            (PcmSampleFormat::ALaw, &ALAW_TO_LINEAR),
            (PcmSampleFormat::MuLaw, &MULAW_TO_LINEAR),
        ] {
            let config = g711(format, 2);
            assert_eq!(PcmConfig::from_bytes(&config.to_bytes()).unwrap(), config);
            let codes: Vec<u8> = (0..=255).collect();
            let mut decoded = Vec::new();
            config.decode_into(&codes, &mut decoded).unwrap();
            for (&code, &sample) in codes.iter().zip(&decoded) {
                assert_eq!(sample * 32_768.0, f32::from(table[usize::from(code)]));
            }
            let mut encoded = Vec::new();
            config.encode_into(&decoded, &mut encoded).unwrap();
            for (&code, &again) in codes.iter().zip(&encoded) {
                // μ-law's negative zero encodes as its positive zero.
                let code = if format == PcmSampleFormat::MuLaw && code == 0x7f {
                    0xff
                } else {
                    code
                };
                assert_eq!(again, code, "{format:?}");
            }
        }
    }

    /// Every 16-bit sample encodes to the code whose value is nearest at or
    /// toward zero below it, the G.711 decision intervals; the rails clip.
    #[test]
    fn g711_encoding_picks_the_decision_interval() {
        for (format, table) in [
            (PcmSampleFormat::ALaw, &ALAW_TO_LINEAR),
            (PcmSampleFormat::MuLaw, &MULAW_TO_LINEAR),
        ] {
            let config = g711(format, 1);
            let samples: Vec<f32> = (i16::MIN..=i16::MAX)
                .map(|value| f32::from(value) / 32_768.0)
                .collect();
            let mut codes = Vec::new();
            config.encode_into(&samples, &mut codes).unwrap();
            let mut previous = i16::MIN;
            for (value, &code) in (i16::MIN..=i16::MAX).zip(&codes) {
                let decoded = table[usize::from(code)];
                // Monotonic: a larger sample never gets a smaller value.
                assert!(decoded >= previous, "{format:?} {value}");
                previous = decoded;
                // Within one step of the input; the largest step is 1024
                // (A-law) or 1056 (μ-law) beyond the clip level.
                assert!(
                    (i32::from(decoded) - i32::from(value)).abs() <= 1_100,
                    "{format:?} {value} -> {decoded}"
                );
            }
        }
    }

    #[test]
    fn g711_has_no_mp4_or_matroska_mapping_but_has_webcodecs_names() {
        for (format, codec) in [
            (PcmSampleFormat::ALaw, "alaw"),
            (PcmSampleFormat::MuLaw, "ulaw"),
        ] {
            let config = g711(format, 1);
            assert!(config.to_mp4().is_err());
            assert!(config.matroska_codec_id().is_err());
            assert_eq!(config.webcodecs_codec(), Some(codec));
            assert!(PcmConfig::new(format, 16, true, 1, 8_000).is_err());
        }
    }

    /// A `WAVEFORMATEX` record: format tag, channels, rate, average bytes
    /// per second, block alignment, bits per sample and `cbSize`.
    fn waveformatex(tag: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let mut record = Vec::new();
        record.extend_from_slice(&tag.to_le_bytes());
        record.extend_from_slice(&channels.to_le_bytes());
        record.extend_from_slice(&rate.to_le_bytes());
        record.extend_from_slice(&(rate * u32::from(channels)).to_le_bytes());
        record.extend_from_slice(&channels.to_le_bytes());
        record.extend_from_slice(&bits.to_le_bytes());
        record.extend_from_slice(&0_u16.to_le_bytes());
        record
    }

    #[test]
    fn waveformatex_g711_records_read_as_pcm() {
        let config = PcmConfig::from_waveformatex(&waveformatex(6, 2, 8_000, 8))
            .unwrap()
            .unwrap();
        assert_eq!(config, g711(PcmSampleFormat::ALaw, 2));
        let config = PcmConfig::from_waveformatex(&waveformatex(7, 1, 16_000, 8))
            .unwrap()
            .unwrap();
        assert_eq!(
            config,
            PcmConfig::new(PcmSampleFormat::MuLaw, 8, true, 1, 16_000).unwrap()
        );
        // Other formats are not G.711; a short record has no tag.
        assert!(PcmConfig::from_waveformatex(&waveformatex(1, 2, 8_000, 16)).is_none());
        assert!(PcmConfig::from_waveformatex(&[6]).is_none());
        // A G.711 record must be whole, 8-bit and describe a valid format.
        let error = PcmConfig::from_waveformatex(&waveformatex(6, 1, 8_000, 8)[..14])
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
        let error = PcmConfig::from_waveformatex(&waveformatex(7, 1, 8_000, 16))
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(
            PcmConfig::from_waveformatex(&waveformatex(7, 0, 8_000, 8))
                .unwrap()
                .is_err()
        );
    }

    #[test]
    fn quicktime_g711_sound_descriptions_read_as_pcm() {
        for (entry, format) in [
            (b"alaw", PcmSampleFormat::ALaw),
            (b"ulaw", PcmSampleFormat::MuLaw),
        ] {
            assert!(is_quicktime_pcm(entry));
            // QuickTime commonly writes the 16 bits a code expands to.
            let config = QuickTimeSound {
                entry: *entry,
                channels: 2,
                sample_size: 16,
                sample_rate: 8_000,
                v2: None,
                little_endian: None,
            }
            .config()
            .unwrap();
            assert_eq!(config, g711(format, 2));
            assert_eq!(config.bytes_per_frame(), 2);
        }
    }
}
