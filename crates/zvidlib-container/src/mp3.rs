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
/// packet's main data, which can begin 511 bytes before it, in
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

/// The decoder delay of an MPEG audio Layer III decoder, in samples: how far
/// its output lags its input, which a LAME tag's encoder delay and padding
/// leave out.
pub const MP3_DECODER_DELAY: u32 = 529;

/// The delay, in samples, from an MP3 encoder's input to a decoder's output
/// that zvidlib's MP3 encoder primes a stream with: LAME's 576-sample
/// encoder delay and the [`MP3_DECODER_DELAY`], which LAME and FFmpeg's
/// `libmp3lame` streams share. The Matroska muxer declares it as every
/// `A_MPEG/L3` track's `CodecDelay`.
pub const MP3_CODEC_DELAY: u32 = 576 + MP3_DECODER_DELAY;

/// The largest Xing/Info frame [`Mp3InfoFrame::parse`] is given: one MPEG-1
/// Layer III frame at 320 kbit/s and 32 kHz, with padding, is 1441 bytes, so
/// no Layer III frame is longer than twice that.
pub const MAX_MP3_INFO_FRAME_BYTES: usize = 2_882;

/// A Xing or Info frame that carries a LAME tag: the frame an MP3 encoder
/// writes ahead of the audio, with no audio of its own, to record the
/// encoder's delay and padding. An `.mp3` file normally starts with one, and
/// a muxer that keeps it when remuxing into MP4 or Matroska leaves it as the
/// track's first packet, where it decodes to one frame of silence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Mp3InfoFrame {
    /// The samples per channel the frame itself decodes to.
    pub frame_samples: u32,
    /// The samples the encoder added before the source audio.
    pub encoder_delay: u32,
    /// The samples the encoder added after the source audio to fill the
    /// last frame.
    pub encoder_padding: u32,
}

impl Mp3InfoFrame {
    /// Reads a Layer III frame's Xing or Info header and its LAME tag (the
    /// LAME tag specification's "Info Tag" revision 0, which FFmpeg's
    /// `Lavc`/`Lavf` tags share). `None` when `frame` is not a Layer III
    /// frame, has no Xing or Info header, or carries no LAME tag after it.
    pub fn parse(frame: &[u8]) -> Option<Self> {
        let header = Mp3FrameHeader::parse(frame).ok()?;
        if header.layer != 3 {
            return None;
        }
        // The Xing header follows the side information, whose length
        // depends on the version and channel mode (ISO/IEC 11172-3 2.4.1.7,
        // ISO/IEC 13818-3 2.4.1.7); LAME places it there with or without a
        // CRC.
        let side_info = match (header.version, header.channels) {
            (1, 1) => 17,
            (1, _) => 32,
            (_, 1) => 9,
            _ => 17,
        };
        let mut cursor = 4 + side_info;
        let tag = frame.get(cursor..cursor + 4)?;
        if tag != b"Xing" && tag != b"Info" {
            return None;
        }
        let flags = u32::from_be_bytes(frame.get(cursor + 4..cursor + 8)?.try_into().ok()?);
        cursor += 8;
        // Frame count, byte count, seek table, quality.
        for (bit, length) in [(1, 4), (2, 4), (4, 100), (8, 4)] {
            if flags & bit != 0 {
                cursor += length;
            }
        }
        let lame = frame.get(cursor..cursor + 24)?;
        if !matches!(&lame[..4], b"LAME" | b"Lavc" | b"Lavf") {
            return None;
        }
        // Version string (9), revision and VBR method, lowpass, peak
        // amplitude (4), two replay gains (2 each), encoding flags and
        // bitrate: the delay and padding follow as two 12-bit fields.
        let timing = &lame[21..24];
        let encoder_delay = (u32::from(timing[0]) << 4) | (u32::from(timing[1]) >> 4);
        let encoder_padding = (u32::from(timing[1] & 0x0f) << 8) | u32::from(timing[2]);
        Some(Self {
            frame_samples: header.samples(),
            encoder_delay,
            encoder_padding,
        })
    }

    /// The decoded samples before the source audio: the Info frame's own,
    /// the encoder delay and the [`MP3_DECODER_DELAY`].
    pub const fn priming(&self) -> u32 {
        self.frame_samples + self.encoder_delay + MP3_DECODER_DELAY
    }

    /// The decoded samples after the source audio: the encoder padding less
    /// the [`MP3_DECODER_DELAY`] the priming already counted.
    pub const fn padding(&self) -> u32 {
        self.encoder_padding.saturating_sub(MP3_DECODER_DELAY)
    }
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
    /// A 128 kbit/s MPEG-1 Layer III frame at 44.1 kHz holding an Info
    /// header with `flags` and a LAME tag naming `encoder`, `delay` and
    /// `padding`, after `side_info` bytes of side information.
    fn info_frame(
        mode: u8,
        side_info: usize,
        encoder: &[u8; 4],
        flags: u32,
        delay: u32,
        padding: u32,
    ) -> Vec<u8> {
        let mut frame = vec![0xff, 0xfb, 0x90, mode];
        frame.resize(4 + side_info, 0);
        frame.extend_from_slice(b"Info");
        frame.extend_from_slice(&flags.to_be_bytes());
        for (bit, length) in [(1, 4), (2, 4), (4, 100), (8, 4)] {
            if flags & bit != 0 {
                frame.extend(std::iter::repeat_n(0x11, length));
            }
        }
        let mut lame = [0_u8; 36];
        lame[..4].copy_from_slice(encoder);
        lame[21] = (delay >> 4) as u8;
        lame[22] = ((delay & 0x0f) << 4) as u8 | (padding >> 8) as u8;
        lame[23] = padding as u8;
        frame.extend_from_slice(&lame);
        frame.resize(417, 0);
        frame
    }

    #[test]
    fn reads_the_lame_tag_of_an_info_frame() {
        let frame = info_frame(0x64, 32, b"LAME", 0x0f, 576, 1_234);
        let info = Mp3InfoFrame::parse(&frame).unwrap();
        assert_eq!(
            info,
            Mp3InfoFrame {
                frame_samples: 1152,
                encoder_delay: 576,
                encoder_padding: 1_234
            }
        );
        assert_eq!(info.priming(), 1152 + 576 + 529);
        assert_eq!(info.padding(), 1_234 - 529);
        // A mono frame's side information is 17 bytes, and FFmpeg's tag
        // works the same way with no optional Xing fields.
        let frame = info_frame(0xc4, 17, b"Lavc", 0, 1_105, 300);
        let info = Mp3InfoFrame::parse(&frame).unwrap();
        assert_eq!((info.encoder_delay, info.encoder_padding), (1_105, 300));
        assert_eq!(info.padding(), 0);
    }

    #[test]
    fn ignores_frames_without_an_info_header_or_lame_tag() {
        // An audio frame.
        let mut frame = vec![0xff, 0xfb, 0x90, 0x64];
        frame.resize(417, 0x55);
        assert_eq!(Mp3InfoFrame::parse(&frame), None);
        // A Xing header with no LAME tag after it.
        let frame = info_frame(0x64, 32, b"\0\0\0\0", 0x03, 576, 1_234);
        assert_eq!(Mp3InfoFrame::parse(&frame), None);
        // A tag cut short.
        let frame = info_frame(0x64, 32, b"LAME", 0x0f, 576, 1_234);
        assert_eq!(Mp3InfoFrame::parse(&frame[..170]), None);
        // A Layer II frame is never an Info frame.
        let mut frame = info_frame(0x64, 32, b"LAME", 0, 576, 1_234);
        frame[1] = 0xfd;
        assert_eq!(Mp3InfoFrame::parse(&frame), None);
    }
}
