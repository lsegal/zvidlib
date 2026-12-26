//! Apple Lossless (ALAC) configuration and frame timing.
//!
//! An ALAC stream is described by its magic cookie, the 24-byte
//! `ALACSpecificConfig` of Apple's reference codec, optionally followed by a
//! 24-byte `chan` channel layout. MP4 carries it in the `alac` full box of an
//! `alac` sample entry (inside a `wave` box in QuickTime files), and Matroska
//! as an `A_ALAC` track's `CodecPrivate`. [`AlacConfig`] reads both forms, and
//! [`alac_frame_length`] reads from a frame's first element header the one
//! thing a Matroska block does not record exactly: how many samples it
//! decodes to.

use crate::{Error, ErrorKind, Result, SampleRange};

/// How many packets before the first one a read needs an ALAC decoder has to
/// decode: none, since every ALAC frame decodes on its own.
pub const ALAC_PREROLL_PACKETS: usize = 0;

/// How many bytes of an ALAC frame [`alac_frame_length`] needs at most: the
/// first element's 23-bit header and a partial frame's 32-bit sample count.
pub const ALAC_FRAME_HEADER_BYTES: usize = 7;

/// The longest frame, in samples per channel, [`AlacConfig`] accepts. Apple's
/// encoder writes 4096; this bounds the decoder's buffers.
pub const MAX_ALAC_FRAME_LENGTH: u32 = 1 << 16;

/// The size of an `ALACSpecificConfig`, the part of a magic cookie before
/// its optional channel layout.
pub const ALAC_SPECIFIC_CONFIG_BYTES: usize = 24;
const COOKIE_BYTES: usize = ALAC_SPECIFIC_CONFIG_BYTES;
/// The size of the optional `ALACChannelLayoutInfo` after it.
const CHANNEL_LAYOUT_BYTES: usize = 24;
/// A full box's size, type, version and flags.
const FULL_BOX_HEADER: usize = 12;

/// An ALAC stream's magic cookie: the `ALACSpecificConfig` and, when the
/// stream has one, its channel layout.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AlacConfig {
    /// Samples per channel in every frame but a partial one.
    pub frame_length: u32,
    /// Bits per sample: 16, 20, 24 or 32.
    pub bit_depth: u8,
    /// Rice parameter adaptation: the history multiplier.
    pub pb: u8,
    /// Rice parameter adaptation: the initial history.
    pub mb: u8,
    /// Rice parameter adaptation: the parameter limit.
    pub kb: u8,
    /// One to eight.
    pub channels: u8,
    pub max_run: u16,
    /// The largest frame in bytes, or 0 when unknown.
    pub max_frame_bytes: u32,
    /// The average bit rate, or 0 when unknown.
    pub avg_bit_rate: u32,
    pub sample_rate: u32,
    /// The Core Audio channel layout tag of the `chan` the cookie ends with,
    /// if it has one.
    pub channel_layout_tag: Option<u32>,
    cookie: Vec<u8>,
}

impl AlacConfig {
    /// Parses a magic cookie: an `ALACSpecificConfig`, optionally followed by
    /// its `chan` channel layout. A cookie still wrapped in its `alac` full
    /// box header, which some muxers store as a Matroska `CodecPrivate`, is
    /// accepted too.
    pub fn from_magic_cookie(cookie: &[u8]) -> Result<Self> {
        let cookie = if cookie.len() >= FULL_BOX_HEADER + COOKIE_BYTES && &cookie[4..8] == b"alac" {
            let size = be_u32(cookie, 0) as usize;
            if size < FULL_BOX_HEADER + COOKIE_BYTES || size > cookie.len() {
                return Err(malformed("ALAC magic cookie box has an invalid size"));
            }
            &cookie[FULL_BOX_HEADER..size]
        } else {
            cookie
        };
        if cookie.len() < COOKIE_BYTES {
            return Err(malformed("ALAC magic cookie is truncated"));
        }
        let frame_length = be_u32(cookie, 0);
        let compatible_version = cookie[4];
        let bit_depth = cookie[5];
        let channels = cookie[9];
        if compatible_version != 0 {
            return Err(unsupported(format!(
                "ALAC compatible version {compatible_version} is unsupported"
            )));
        }
        if !matches!(bit_depth, 16 | 20 | 24 | 32) {
            return Err(unsupported(format!(
                "ALAC bit depth {bit_depth} is unsupported"
            )));
        }
        if !(1..=8).contains(&channels) {
            return Err(unsupported("ALAC streams have one to eight channels"));
        }
        if frame_length == 0 || frame_length > MAX_ALAC_FRAME_LENGTH {
            return Err(unsupported(format!(
                "ALAC frame length {frame_length} is unsupported"
            )));
        }
        let sample_rate = be_u32(cookie, 20);
        if sample_rate == 0 {
            return Err(malformed("ALAC sample rate is zero"));
        }
        let channel_layout_tag = match cookie.len() - COOKIE_BYTES {
            0 => None,
            CHANNEL_LAYOUT_BYTES => {
                let layout = &cookie[COOKIE_BYTES..];
                if be_u32(layout, 0) as usize != CHANNEL_LAYOUT_BYTES
                    || &layout[4..8] != b"chan"
                    || be_u32(layout, 8) != 0
                {
                    return Err(malformed("ALAC channel layout info is invalid"));
                }
                let tag = be_u32(layout, 12);
                if tag & 0xffff != u32::from(channels) {
                    return Err(malformed(
                        "ALAC channel layout disagrees with the channel count",
                    ));
                }
                Some(tag)
            }
            _ => return Err(malformed("ALAC magic cookie has an invalid size")),
        };
        Ok(Self {
            frame_length,
            bit_depth,
            pb: cookie[6],
            mb: cookie[7],
            kb: cookie[8],
            channels,
            max_run: u16::from_be_bytes([cookie[10], cookie[11]]),
            max_frame_bytes: be_u32(cookie, 12),
            avg_bit_rate: be_u32(cookie, 16),
            sample_rate,
            channel_layout_tag,
            cookie: cookie.to_vec(),
        })
    }

    /// Parses a complete MP4 `alac` box, size and type included.
    pub fn from_mp4_box(alac: &[u8]) -> Result<Self> {
        if alac.len() < FULL_BOX_HEADER || &alac[4..8] != b"alac" {
            return Err(malformed("ALAC configuration is not an alac box"));
        }
        if be_u32(alac, 0) as usize != alac.len() {
            return Err(malformed("ALAC configuration box size is invalid"));
        }
        if alac[8] != 0 {
            return Err(unsupported("ALAC configuration box version is unsupported"));
        }
        Self::from_magic_cookie(&alac[FULL_BOX_HEADER..])
    }

    /// The magic cookie: the `ALACSpecificConfig`, followed by its channel
    /// layout if the stream has one. This is a Matroska `A_ALAC` track's
    /// `CodecPrivate`.
    pub fn magic_cookie(&self) -> &[u8] {
        &self.cookie
    }

    /// The complete MP4 `alac` box carrying [`Self::magic_cookie`]. This is
    /// also the description FFmpeg-based decoders, and `WebCodecs`, take.
    pub fn to_mp4_box(&self) -> Vec<u8> {
        let size = FULL_BOX_HEADER + self.cookie.len();
        let mut alac = Vec::with_capacity(size);
        alac.extend_from_slice(&(size as u32).to_be_bytes());
        alac.extend_from_slice(b"alac");
        alac.extend_from_slice(&[0; 4]);
        alac.extend_from_slice(&self.cookie);
        alac
    }

    /// The decoded PCM interval of every frame, given each frame's length in
    /// decode order. Every ALAC frame decodes to exactly its length, so the
    /// intervals are back to back from zero.
    pub fn decoded_ranges(lengths: impl IntoIterator<Item = u32>) -> Result<Vec<SampleRange>> {
        let mut end = 0_u64;
        lengths
            .into_iter()
            .map(|length| {
                let start = end;
                end += u64::from(length);
                SampleRange::new(start, end)
            })
            .collect()
    }
}

/// The number of samples per channel the ALAC frame that `frame` starts with
/// decodes to, read from its first element's header: `config`'s frame length,
/// or the explicit count of a partial frame. Needs at most
/// [`ALAC_FRAME_HEADER_BYTES`] bytes of the frame.
pub fn alac_frame_length(frame: &[u8], config: &AlacConfig) -> Result<u32> {
    if frame.len() < 3 {
        return Err(malformed("ALAC frame header is truncated"));
    }
    // Element tag (3 bits), instance (4), 12 unused bits, the partial-frame
    // flag, the shift (2) and the uncompressed flag, then a partial frame's
    // 32-bit sample count.
    let header = u32::from_be_bytes([frame[0], frame[1], frame[2], 0]);
    let tag = header >> 29;
    // Single channel, channel pair and LFE elements carry audio; Apple's
    // encoder writes one of them first.
    if !matches!(tag, 0 | 1 | 3) {
        return Err(malformed(format!(
            "ALAC frame starts with element {tag}, not an audio element"
        )));
    }
    if (header >> 13) & 0xfff != 0 {
        return Err(malformed("ALAC element header's unused bits are not zero"));
    }
    if header & (1 << 12) == 0 {
        return Ok(config.frame_length);
    }
    if frame.len() < ALAC_FRAME_HEADER_BYTES {
        return Err(malformed("ALAC frame header is truncated"));
    }
    // The count starts at bit 23, the last bit of the third byte.
    let bits = u64::from_be_bytes([
        0, frame[0], frame[1], frame[2], frame[3], frame[4], frame[5], frame[6],
    ]);
    let length = ((bits >> 1) & 0xffff_ffff) as u32;
    if length == 0 || length > config.frame_length {
        return Err(malformed(format!(
            "ALAC partial frame of {length} samples exceeds its {}-sample frame length",
            config.frame_length
        )));
    }
    Ok(length)
}

fn be_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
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

    /// FFmpeg's cookie for 16-bit stereo at 44.1 kHz.
    const STEREO: [u8; 24] = [
        0x00, 0x00, 0x10, 0x00, 0x00, 0x10, 0x28, 0x0a, 0x0e, 0x02, 0x00, 0x00, 0x00, 0x00, 0x40,
        0x04, 0x00, 0x15, 0x88, 0x80, 0x00, 0x00, 0xac, 0x44,
    ];

    #[test]
    fn parses_a_magic_cookie() {
        let config = AlacConfig::from_magic_cookie(&STEREO).unwrap();
        assert_eq!(config.frame_length, 4096);
        assert_eq!(config.bit_depth, 16);
        assert_eq!((config.pb, config.mb, config.kb), (40, 10, 14));
        assert_eq!(config.channels, 2);
        assert_eq!(config.max_frame_bytes, 0x4004);
        assert_eq!(config.avg_bit_rate, 0x0015_8880);
        assert_eq!(config.sample_rate, 44_100);
        assert_eq!(config.channel_layout_tag, None);
        assert_eq!(config.magic_cookie(), STEREO);
    }

    #[test]
    fn round_trips_the_mp4_box_and_accepts_a_boxed_cookie() {
        let config = AlacConfig::from_magic_cookie(&STEREO).unwrap();
        let alac = config.to_mp4_box();
        assert_eq!(alac.len(), 36);
        assert_eq!(&alac[..12], b"\0\0\0\x24alac\0\0\0\0");
        assert_eq!(AlacConfig::from_mp4_box(&alac).unwrap(), config);
        assert_eq!(AlacConfig::from_magic_cookie(&alac).unwrap(), config);
    }

    #[test]
    fn reads_a_channel_layout() {
        let mut cookie = STEREO.to_vec();
        cookie[9] = 6;
        cookie.extend_from_slice(&[0, 0, 0, 24]);
        cookie.extend_from_slice(b"chan");
        cookie.extend_from_slice(&[0, 0, 0, 0, 0, 0x7c, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0]);
        let config = AlacConfig::from_magic_cookie(&cookie).unwrap();
        assert_eq!(config.channel_layout_tag, Some(0x007c_0006));
        assert_eq!(config.magic_cookie(), cookie);
        cookie[COOKIE_BYTES + 15] = 2;
        let error = AlacConfig::from_magic_cookie(&cookie).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    }

    #[test]
    fn rejects_malformed_and_unsupported_cookies() {
        let with = |at: usize, value: u8| {
            let mut cookie = STEREO;
            cookie[at] = value;
            AlacConfig::from_magic_cookie(&cookie).unwrap_err().kind()
        };
        assert_eq!(with(4, 1), ErrorKind::Unsupported);
        assert_eq!(with(5, 8), ErrorKind::Unsupported);
        assert_eq!(with(9, 0), ErrorKind::Unsupported);
        assert_eq!(with(9, 9), ErrorKind::Unsupported);
        assert_eq!(with(2, 0), ErrorKind::Unsupported);
        assert_eq!(with(1, 2), ErrorKind::Unsupported);
        let mut silent = STEREO;
        silent[20..].fill(0);
        assert_eq!(
            AlacConfig::from_magic_cookie(&silent).unwrap_err().kind(),
            ErrorKind::MalformedMedia
        );
        for length in [0, 23, 25, 47] {
            let cookie = vec![0; length];
            assert!(AlacConfig::from_magic_cookie(&cookie).is_err(), "{length}");
        }
        let mut alac = AlacConfig::from_magic_cookie(&STEREO).unwrap().to_mp4_box();
        alac[3] += 1;
        assert!(AlacConfig::from_mp4_box(&alac).is_err());
    }

    #[test]
    fn reads_frame_lengths_from_element_headers() {
        let config = AlacConfig::from_magic_cookie(&STEREO).unwrap();
        // A channel pair element of a whole frame.
        assert_eq!(
            alac_frame_length(&[0x20, 0x00, 0x00], &config).unwrap(),
            4096
        );
        // A single channel element of a partial 1808-sample frame: the flag is
        // stream bit 19 and the count starts at bit 23.
        let count: u64 = 1808;
        let bits = (1_u64 << 36) | (count << 1);
        let bytes = bits.to_be_bytes();
        assert_eq!(alac_frame_length(&bytes[1..], &config).unwrap(), 1808);
        // An LFE element is audio too.
        assert_eq!(alac_frame_length(&[0x60, 0, 0], &config).unwrap(), 4096);
        // Too long, zero, truncated, or not an audio element.
        let long = ((1_u64 << 36) | (4097 << 1)).to_be_bytes();
        assert!(alac_frame_length(&long[1..], &config).is_err());
        let zero = (1_u64 << 36).to_be_bytes();
        assert!(alac_frame_length(&zero[1..], &config).is_err());
        assert!(alac_frame_length(&bytes[1..6], &config).is_err());
        assert!(alac_frame_length(&[0x20, 0x00], &config).is_err());
        assert!(alac_frame_length(&[0xe0, 0, 0], &config).is_err());
        assert!(alac_frame_length(&[0x20, 0x10, 0], &config).is_err());
    }

    #[test]
    fn decoded_ranges_are_back_to_back() {
        let ranges = AlacConfig::decoded_ranges([4096, 4096, 1808]).unwrap();
        assert_eq!(
            ranges,
            [
                SampleRange::new(0, 4096).unwrap(),
                SampleRange::new(4096, 8192).unwrap(),
                SampleRange::new(8192, 10_000).unwrap(),
            ]
        );
    }
}
