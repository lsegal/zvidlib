//! MPEG audio (MP3) packet timing: frame headers, the samples each packet
//! decodes to, and how far ahead of a read a decoder has to start.
//!
//! An MPEG audio track's packets are each one frame (ISO/IEC 11172-3 2.4.2.3,
//! ISO/IEC 13818-3 2.4.2.3). A Layer III frame's main data may begin in the
//! frames before it - the bit reservoir, up to 511 bytes back in MPEG-1 and 255
//! in MPEG-2 - and its output overlaps the previous granule's, so a decode that
//! starts at an arbitrary frame has to begin a few frames earlier for its
//! output to match a decode from the start. [`mp3_preroll_packets`] counts how
//! many.

use crate::{Error, ErrorKind, Result};

/// The most bytes a Layer III frame's main data can begin before its own
/// header: MPEG-1's 9-bit `main_data_begin`.
const MAX_RESERVOIR_BYTES: usize = 511;

/// The most a frame's header, CRC and Layer III side information take before
/// its main data: 4 + 2 + 32 bytes for an MPEG-1 stereo frame.
const MAX_FRAME_OVERHEAD: usize = 38;

/// The most preroll [`mp3_preroll_packets`] asks for, however small a track's
/// frames are.
pub const MAX_MP3_PREROLL_PACKETS: usize = 64;

/// The fields of an MPEG audio frame header (ISO/IEC 11172-3 2.4.1.3) that
/// timing and decoder setup need.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Mp3FrameHeader {
    /// 1 for MPEG-1, 2 for MPEG-2 and 25 for MPEG-2.5.
    pub version: u8,
    /// 1, 2 or 3.
    pub layer: u8,
    pub sample_rate: u32,
    pub channels: u16,
}

impl Mp3FrameHeader {
    /// Parses the four-byte header at the start of `frame`.
    pub fn parse(frame: &[u8]) -> Result<Self> {
        let header: [u8; 4] = frame
            .get(..4)
            .and_then(|bytes| bytes.try_into().ok())
            .ok_or_else(|| malformed("MPEG audio frame is shorter than its header"))?;
        if header[0] != 0xff || header[1] & 0xe0 != 0xe0 {
            return Err(malformed(
                "MPEG audio frame does not start with a sync word",
            ));
        }
        let version = match (header[1] >> 3) & 3 {
            0 => 25,
            2 => 2,
            3 => 1,
            _ => return Err(malformed("MPEG audio frame has a reserved version")),
        };
        let layer = match (header[1] >> 1) & 3 {
            1 => 3,
            2 => 2,
            3 => 1,
            _ => return Err(malformed("MPEG audio frame has a reserved layer")),
        };
        let base_rate = match (header[2] >> 2) & 3 {
            0 => 44_100,
            1 => 48_000,
            2 => 32_000,
            _ => return Err(malformed("MPEG audio frame has a reserved sample rate")),
        };
        let sample_rate = match version {
            1 => base_rate,
            2 => base_rate / 2,
            _ => base_rate / 4,
        };
        let channels = if header[3] >> 6 == 3 { 1 } else { 2 };
        Ok(Self {
            version,
            layer,
            sample_rate,
            channels,
        })
    }

    /// The samples per channel the frame decodes to.
    pub const fn samples(&self) -> u32 {
        mp3_frame_samples(self.layer, self.sample_rate)
    }
}

/// The samples per channel a frame of MPEG audio `layer` at `sample_rate`
/// decodes to: 384 for Layer I, 1152 for Layer II and MPEG-1 Layer III, and
/// 576 for MPEG-2 and MPEG-2.5 Layer III, whose rates are all below 32 kHz.
pub const fn mp3_frame_samples(layer: u8, sample_rate: u32) -> u32 {
    match layer {
        1 => 384,
        3 if sample_rate < 32_000 => 576,
        _ => 1152,
    }
}

/// How many packets before the first one a read needs an
/// `AudioSampleReader` decodes after a reset, for an MPEG audio track whose
/// packets are `packet_sizes` bytes long, so the read's samples match a decode
/// from the start of the track.
///
/// The packet before the first one needed has to decode exactly, since its
/// second granule's overlap and synthesis history feed the first; so has that
/// packet's main data, which can begin [`MAX_RESERVOIR_BYTES`] before it, in
/// as many earlier packets as the track's smallest frames take to hold that
/// many bytes of main data. Reads no packet data, and is at most
/// [`MAX_MP3_PREROLL_PACKETS`].
pub fn mp3_preroll_packets(packet_sizes: impl IntoIterator<Item = usize>) -> usize {
    let Some(smallest) = packet_sizes.into_iter().filter(|&size| size > 0).min() else {
        return 2;
    };
    let main_data = smallest
        .saturating_sub(MAX_FRAME_OVERHEAD.min(smallest / 2))
        .max(1);
    (2 + MAX_RESERVOIR_BYTES.div_ceil(main_data)).min(MAX_MP3_PREROLL_PACKETS)
}

fn malformed(message: &str) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_frame_headers_of_every_version_and_layer() {
        // MPEG-1 Layer III, 44.1 kHz, joint stereo.
        let header = Mp3FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x64]).unwrap();
        assert_eq!(
            header,
            Mp3FrameHeader {
                version: 1,
                layer: 3,
                sample_rate: 44_100,
                channels: 2
            }
        );
        assert_eq!(header.samples(), 1152);
        // MPEG-2 Layer III, 24 kHz, mono.
        let header = Mp3FrameHeader::parse(&[0xff, 0xf3, 0x14, 0xc4]).unwrap();
        assert_eq!((header.version, header.layer), (2, 3));
        assert_eq!((header.sample_rate, header.channels), (24_000, 1));
        assert_eq!(header.samples(), 576);
        // MPEG-2.5 Layer III, 8 kHz.
        let header = Mp3FrameHeader::parse(&[0xff, 0xe3, 0x18, 0x00]).unwrap();
        assert_eq!((header.version, header.sample_rate), (25, 8_000));
        assert_eq!(header.samples(), 576);
        // MPEG-1 Layer II, 48 kHz.
        let header = Mp3FrameHeader::parse(&[0xff, 0xfd, 0x84, 0x00]).unwrap();
        assert_eq!((header.layer, header.sample_rate), (2, 48_000));
        assert_eq!(header.samples(), 1152);
        // MPEG-2 Layer II stays at 1152 samples below 32 kHz.
        assert_eq!(mp3_frame_samples(2, 22_050), 1152);
        assert_eq!(mp3_frame_samples(1, 44_100), 384);
    }

    #[test]
    fn rejects_frames_without_a_valid_header() {
        for bytes in [
            &[0xff, 0xfb, 0x90][..],
            &[0x00, 0xfb, 0x90, 0x64],
            &[0xff, 0xeb, 0x90, 0x64], // reserved version
            &[0xff, 0xf9, 0x90, 0x64], // reserved layer
            &[0xff, 0xfb, 0x9c, 0x64], // reserved sample rate
        ] {
            let error = Mp3FrameHeader::parse(bytes).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::MalformedMedia, "{bytes:02x?}");
        }
    }

    #[test]
    fn preroll_covers_the_reservoir_at_the_smallest_frame() {
        // 128 kbit/s at 44.1 kHz: 417-byte frames hold the reservoir in two.
        assert_eq!(mp3_preroll_packets([417, 418, 418]), 4);
        // 32 kbit/s at 48 kHz: 96-byte frames take nine.
        assert_eq!(mp3_preroll_packets([96; 4]), 11);
        // 8 kbit/s MPEG-2 at 24 kHz: 24-byte frames take far more, capped.
        assert_eq!(mp3_preroll_packets([24; 4]), 45);
        assert_eq!(mp3_preroll_packets([2; 4]), MAX_MP3_PREROLL_PACKETS);
        assert_eq!(mp3_preroll_packets([]), 2);
    }
}
