//! FLAC metadata and frame-header timing, shared by zvidlib's containers and
//! its FLAC codecs.
//!
//! A FLAC stream is described by its metadata blocks, of which the first is
//! always `STREAMINFO`. MP4 carries them in the `dfLa` box of an `fLaC` sample
//! entry ("Encapsulation of FLAC in ISO Base Media File Format"), and
//! Matroska and WebM as an `A_FLAC` track's `CodecPrivate`, behind the `fLaC`
//! stream marker. [`FlacConfig`] reads and writes both forms, and
//! [`flac_frame_block_size`] reads from a frame's header the one thing a
//! Matroska block does not record exactly: how many samples it decodes to.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports its public items under the paths documented there. Depend
//! on `zvidlib` rather than on this crate directly.

#[allow(unused_imports)]
use zvidlib_core::*;

use crate::{Error, ErrorKind, Result, SampleRange};

/// How many packets an [`crate::AudioSampleReader`] decodes ahead of the
/// first one a request needs. Every FLAC frame decodes on its own.
pub const FLAC_PREROLL_PACKETS: usize = 0;

/// The longest a FLAC frame header can be up to and including its block
/// size: the two sync bytes, the block-size and sample-rate byte, the channel
/// and sample-size byte, a coded number of up to seven bytes and a 16-bit
/// block size. [`flac_frame_block_size`] reads no further than this.
pub const FLAC_FRAME_HEADER_BLOCK_SIZE_BYTES: usize = 13;

/// The `fLaC` marker that starts a native FLAC stream and a Matroska
/// `A_FLAC` track's `CodecPrivate`.
const STREAM_MARKER: &[u8; 4] = b"fLaC";
const STREAMINFO: u8 = 0;
const STREAMINFO_LENGTH: usize = 34;
const LAST_BLOCK: u8 = 0x80;

/// A FLAC stream's metadata blocks and what zvidlib reads from `STREAMINFO`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlacConfig {
    /// The smallest and largest block sizes the stream uses, in samples.
    pub min_block_size: u16,
    pub max_block_size: u16,
    /// The smallest and largest frame sizes, in bytes; zero where unknown.
    pub min_frame_size: u32,
    pub max_frame_size: u32,
    pub sample_rate: u32,
    /// One to eight.
    pub channels: u8,
    /// Four to 32.
    pub bits_per_sample: u8,
    /// Samples per channel in the stream; zero where unknown.
    pub total_samples: u64,
    /// The MD5 of the decoded audio; all zero where unknown.
    pub md5: [u8; 16],
    /// Every metadata block, each with its four-byte header, `STREAMINFO`
    /// first and the last one flagged as last.
    metadata_blocks: Vec<u8>,
}

impl FlacConfig {
    /// Parses a sequence of metadata blocks, which must start with
    /// `STREAMINFO`. The last block's last-block flag is set if the sequence
    /// ended without one, as a `dfLa` box may.
    pub fn from_metadata_blocks(blocks: &[u8]) -> Result<Self> {
        let mut metadata_blocks = Vec::with_capacity(blocks.len());
        let mut cursor = 0;
        let mut last_header = None;
        while cursor < blocks.len() {
            let header = blocks
                .get(cursor..cursor + 4)
                .ok_or_else(|| malformed("FLAC metadata block header is truncated"))?;
            let kind = header[0] & !LAST_BLOCK;
            let length =
                usize::from(header[1]) << 16 | usize::from(header[2]) << 8 | usize::from(header[3]);
            let end = cursor + 4 + length;
            if end > blocks.len() {
                return Err(malformed("FLAC metadata block is truncated"));
            }
            if cursor == 0 && (kind != STREAMINFO || length != STREAMINFO_LENGTH) {
                return Err(malformed(
                    "FLAC metadata does not start with a STREAMINFO block",
                ));
            }
            if cursor != 0 && kind == STREAMINFO {
                return Err(malformed(
                    "FLAC metadata has more than one STREAMINFO block",
                ));
            }
            if kind == 127 {
                return Err(malformed("FLAC metadata block type 127 is invalid"));
            }
            last_header = Some(metadata_blocks.len());
            metadata_blocks.extend_from_slice(&blocks[cursor..end]);
            cursor = end;
            if header[0] & LAST_BLOCK != 0 {
                break;
            }
        }
        if cursor != blocks.len() {
            return Err(malformed("FLAC metadata continues past its last block"));
        }
        let last_header =
            last_header.ok_or_else(|| malformed("FLAC metadata has no STREAMINFO block"))?;
        for header in block_headers(&metadata_blocks) {
            metadata_blocks[header] &= !LAST_BLOCK;
        }
        metadata_blocks[last_header] |= LAST_BLOCK;

        let info = &metadata_blocks[4..4 + STREAMINFO_LENGTH];
        let min_block_size = u16::from_be_bytes([info[0], info[1]]);
        let max_block_size = u16::from_be_bytes([info[2], info[3]]);
        let min_frame_size = u32::from_be_bytes([0, info[4], info[5], info[6]]);
        let max_frame_size = u32::from_be_bytes([0, info[7], info[8], info[9]]);
        let packed = u64::from_be_bytes(info[10..18].try_into().expect("fixed"));
        let sample_rate = (packed >> 44) as u32;
        let channels = ((packed >> 41) & 0x7) as u8 + 1;
        let bits_per_sample = ((packed >> 36) & 0x1f) as u8 + 1;
        let total_samples = packed & 0xf_ffff_ffff;
        let md5 = info[18..34].try_into().expect("fixed");
        if sample_rate == 0 {
            return Err(malformed("FLAC STREAMINFO has no sample rate"));
        }
        if min_block_size < 16 || max_block_size < min_block_size {
            return Err(malformed("FLAC STREAMINFO has invalid block sizes"));
        }
        if bits_per_sample < 4 {
            return Err(malformed(
                "FLAC STREAMINFO has fewer than 4 bits per sample",
            ));
        }
        if min_frame_size != 0 && max_frame_size != 0 && max_frame_size < min_frame_size {
            return Err(malformed("FLAC STREAMINFO has invalid frame sizes"));
        }
        Ok(Self {
            min_block_size,
            max_block_size,
            min_frame_size,
            max_frame_size,
            sample_rate,
            channels,
            bits_per_sample,
            total_samples,
            md5,
            metadata_blocks,
        })
    }

    /// Parses a complete `dfLa` box, including its size and fourcc: a full
    /// box of version 0 whose payload is the stream's metadata blocks.
    pub fn from_dfla(dfla: &[u8]) -> Result<Self> {
        if dfla.len() < 12 || &dfla[4..8] != b"dfLa" {
            return Err(malformed("FLAC decoder configuration is not a dfLa box"));
        }
        let size = u32::from_be_bytes(dfla[..4].try_into().expect("fixed"));
        if size as usize != dfla.len() {
            return Err(malformed("FLAC dfLa box size disagrees with its contents"));
        }
        if dfla[8] != 0 {
            return Err(unsupported("only version 0 dfLa boxes are supported"));
        }
        Self::from_metadata_blocks(&dfla[12..])
    }

    /// Parses a Matroska `A_FLAC` track's `CodecPrivate`: the `fLaC` marker
    /// followed by the stream's metadata blocks.
    pub fn from_codec_private(codec_private: &[u8]) -> Result<Self> {
        let blocks = codec_private
            .strip_prefix(STREAM_MARKER)
            .ok_or_else(|| malformed("A_FLAC CodecPrivate does not start with fLaC"))?;
        Self::from_metadata_blocks(blocks)
    }

    /// The `STREAMINFO` block's 34-byte body.
    pub fn streaminfo(&self) -> &[u8] {
        &self.metadata_blocks[4..4 + STREAMINFO_LENGTH]
    }

    /// Every metadata block, `STREAMINFO` first, each with its header.
    pub fn metadata_blocks(&self) -> &[u8] {
        &self.metadata_blocks
    }

    /// The complete `dfLa` box an MP4 `fLaC` sample entry carries.
    pub fn to_dfla(&self) -> Vec<u8> {
        let size = 12 + self.metadata_blocks.len();
        let mut dfla = Vec::with_capacity(size);
        dfla.extend_from_slice(&u32::try_from(size).unwrap_or(u32::MAX).to_be_bytes());
        dfla.extend_from_slice(b"dfLa");
        dfla.extend_from_slice(&[0; 4]);
        dfla.extend_from_slice(&self.metadata_blocks);
        dfla
    }

    /// The `CodecPrivate` a Matroska `A_FLAC` track carries.
    pub fn to_codec_private(&self) -> Vec<u8> {
        let mut private = Vec::with_capacity(4 + self.metadata_blocks.len());
        private.extend_from_slice(STREAM_MARKER);
        private.extend_from_slice(&self.metadata_blocks);
        private
    }

    /// The decoded PCM interval of every frame, given each frame's block
    /// size in decode order. Every FLAC frame decodes to exactly its block
    /// size, so the intervals are back to back from zero.
    pub fn decoded_ranges(block_sizes: impl IntoIterator<Item = u32>) -> Result<Vec<SampleRange>> {
        let mut end = 0_u64;
        block_sizes
            .into_iter()
            .map(|block| {
                let start = end;
                end += u64::from(block);
                SampleRange::new(start, end)
            })
            .collect()
    }
}

/// The offsets of the metadata blocks' headers in a validated sequence.
fn block_headers(blocks: &[u8]) -> Vec<usize> {
    let mut headers = Vec::new();
    let mut cursor = 0;
    while cursor + 4 <= blocks.len() {
        headers.push(cursor);
        let length = usize::from(blocks[cursor + 1]) << 16
            | usize::from(blocks[cursor + 2]) << 8
            | usize::from(blocks[cursor + 3]);
        cursor += 4 + length;
    }
    headers
}

/// The block size, in samples, of the FLAC frame that `frame` starts with,
/// read from its header (FLAC format, RFC 9639 section 9.1). Needs at most
/// [`FLAC_FRAME_HEADER_BLOCK_SIZE_BYTES`] bytes of the frame.
pub fn flac_frame_block_size(frame: &[u8]) -> Result<u32> {
    let byte = |at: usize| {
        frame
            .get(at)
            .copied()
            .ok_or_else(|| malformed("FLAC frame header is truncated"))
    };
    if byte(0)? != 0xff || byte(1)? & 0xfe != 0xf8 {
        return Err(malformed(
            "FLAC frame does not start with a frame sync code",
        ));
    }
    let code = byte(2)? >> 4;
    // The coded frame or sample number is UTF-8-like: its first byte's
    // leading ones count its bytes, and a first byte of 0xxxxxxx is one byte.
    let first = byte(4)?;
    let coded_length = match first.leading_ones() {
        0 => 1,
        ones @ 2..=7 => ones as usize,
        _ => return Err(malformed("FLAC frame header has an invalid coded number")),
    };
    let after = 4 + coded_length;
    let size = match code {
        0 => return Err(malformed("FLAC frame header uses the reserved block size")),
        1 => 192,
        2..=5 => 576 << (code - 2),
        6 => u32::from(byte(after)?) + 1,
        7 => (u32::from(byte(after)?) << 8 | u32::from(byte(after + 1)?)) + 1,
        _ => 256 << (code - 8),
    };
    Ok(size)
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

    /// A STREAMINFO block for 44.1 kHz, `channels`, `bits` per sample, 4096
    /// samples a block and `total` samples.
    fn streaminfo(channels: u8, bits: u8, total: u64, last: bool) -> Vec<u8> {
        let mut block = vec![if last { LAST_BLOCK } else { 0 }, 0, 0, 34];
        block.extend_from_slice(&4096_u16.to_be_bytes());
        block.extend_from_slice(&4096_u16.to_be_bytes());
        block.extend_from_slice(&[0, 0, 14, 0, 0x30, 0]);
        let packed =
            44_100_u64 << 44 | u64::from(channels - 1) << 41 | u64::from(bits - 1) << 36 | total;
        block.extend_from_slice(&packed.to_be_bytes());
        block.extend_from_slice(&[0xab; 16]);
        block
    }

    #[test]
    fn streaminfo_fields_parse_from_every_form() {
        let mut blocks = streaminfo(6, 24, 123_456, false);
        // A VORBIS_COMMENT block flagged last.
        blocks.extend_from_slice(&[LAST_BLOCK | 4, 0, 0, 2, 7, 8]);
        let config = FlacConfig::from_metadata_blocks(&blocks).unwrap();
        assert_eq!(config.min_block_size, 4096);
        assert_eq!(config.max_block_size, 4096);
        assert_eq!(config.min_frame_size, 14);
        assert_eq!(config.max_frame_size, 0x3000);
        assert_eq!(config.sample_rate, 44_100);
        assert_eq!(config.channels, 6);
        assert_eq!(config.bits_per_sample, 24);
        assert_eq!(config.total_samples, 123_456);
        assert_eq!(config.md5, [0xab; 16]);
        assert_eq!(config.streaminfo(), &blocks[4..38]);
        assert_eq!(config.metadata_blocks(), &blocks[..]);

        let dfla = config.to_dfla();
        assert_eq!(&dfla[4..12], b"dfLa\0\0\0\0");
        assert_eq!(FlacConfig::from_dfla(&dfla).unwrap(), config);
        let private = config.to_codec_private();
        assert_eq!(&private[..4], b"fLaC");
        assert_eq!(FlacConfig::from_codec_private(&private).unwrap(), config);
    }

    #[test]
    fn a_sequence_without_a_last_flag_gets_one() {
        let config = FlacConfig::from_metadata_blocks(&streaminfo(2, 16, 0, false)).unwrap();
        assert_eq!(config.metadata_blocks()[0], LAST_BLOCK);
        assert_eq!(config.channels, 2);
        assert_eq!(config.bits_per_sample, 16);
    }

    #[test]
    fn malformed_metadata_is_rejected() {
        let info = streaminfo(2, 16, 0, true);
        let kind = |bytes: &[u8]| FlacConfig::from_metadata_blocks(bytes).unwrap_err().kind();
        assert_eq!(kind(&[]), ErrorKind::MalformedMedia);
        assert_eq!(kind(&info[..20]), ErrorKind::MalformedMedia);
        let mut trailing = info.clone();
        trailing.push(0);
        assert_eq!(kind(&trailing), ErrorKind::MalformedMedia);
        let mut not_first = vec![4, 0, 0, 0];
        not_first.extend_from_slice(&info);
        assert_eq!(kind(&not_first), ErrorKind::MalformedMedia);
        let mut no_rate = info.clone();
        no_rate[14..17].fill(0);
        no_rate[17] &= 0x0f;
        assert_eq!(kind(&no_rate), ErrorKind::MalformedMedia);
        assert_eq!(
            FlacConfig::from_codec_private(&info).unwrap_err().kind(),
            ErrorKind::MalformedMedia
        );
        let mut dfla = FlacConfig::from_metadata_blocks(&info).unwrap().to_dfla();
        dfla[8] = 1;
        assert_eq!(
            FlacConfig::from_dfla(&dfla).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        dfla[3] += 1;
        assert_eq!(
            FlacConfig::from_dfla(&dfla).unwrap_err().kind(),
            ErrorKind::MalformedMedia
        );
    }

    #[test]
    fn frame_headers_give_their_block_size() {
        // Fixed blocking, 4096 samples (code 12), frame number 0.
        assert_eq!(
            flac_frame_block_size(&[0xff, 0xf8, 0xc9, 0x18, 0x00]).unwrap(),
            4096
        );
        // Code 1 is 192 and codes 2 to 5 are 576 doubled.
        assert_eq!(
            flac_frame_block_size(&[0xff, 0xf8, 0x19, 0x18, 0x00]).unwrap(),
            192
        );
        assert_eq!(
            flac_frame_block_size(&[0xff, 0xf8, 0x59, 0x18, 0x00]).unwrap(),
            4608
        );
        // An 8-bit size after a one-byte frame number.
        assert_eq!(
            flac_frame_block_size(&[0xff, 0xf8, 0x69, 0x18, 0x05, 99]).unwrap(),
            100
        );
        // A 16-bit size after a two-byte frame number, as a stream's last,
        // short frame has it.
        assert_eq!(
            flac_frame_block_size(&[0xff, 0xf8, 0x79, 0x18, 0xc2, 0x80, 0x01, 0x02]).unwrap(),
            259
        );
        // A variable-blocking frame with a seven-byte sample number.
        let mut variable = vec![
            0xff, 0xf9, 0x79, 0x18, 0xfe, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
        ];
        variable.extend_from_slice(&[0x0f, 0xff]);
        assert_eq!(variable.len(), FLAC_FRAME_HEADER_BLOCK_SIZE_BYTES);
        assert_eq!(flac_frame_block_size(&variable).unwrap(), 4096);
    }

    #[test]
    fn malformed_frame_headers_are_rejected() {
        for header in [
            &[0xff, 0xf8, 0xc9][..],
            &[0xff, 0xfa, 0xc9, 0x18, 0x00],
            &[0xff, 0xf8, 0x09, 0x18, 0x00],
            &[0xff, 0xf8, 0x79, 0x18, 0x00, 0x01],
            &[0xff, 0xf8, 0xc9, 0x18, 0x80],
            &[0xff, 0xf8, 0xc9, 0x18, 0xff],
        ] {
            assert_eq!(
                flac_frame_block_size(header).unwrap_err().kind(),
                ErrorKind::MalformedMedia,
                "{header:02x?}"
            );
        }
    }

    #[test]
    fn decoded_ranges_are_back_to_back() {
        let ranges = FlacConfig::decoded_ranges([4096, 4096, 100]).unwrap();
        assert_eq!(
            ranges,
            vec![
                SampleRange::new(0, 4096).unwrap(),
                SampleRange::new(4096, 8192).unwrap(),
                SampleRange::new(8192, 8292).unwrap(),
            ]
        );
    }
}
