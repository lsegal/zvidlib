//! Raw MPEG audio (`.mp3`) writing: the frames back to back, behind a Xing
//! or Info frame.
//!
//! [`Mp3Muxer`] writes each Layer III frame as it arrives, after a frame
//! held for the Xing header (for a variable bit rate stream, whose frames'
//! rates differ) or Info header (for a constant one), which `finish` seeks
//! back to fill in: the frame and byte counts and a 100-entry seek table,
//! and, when [`Mp3Muxer::set_audio_gapless`] declared the encoder's delay
//! and padding, a LAME tag carrying them, so players trim the stream to
//! exactly the samples that were encoded. The Info frame itself has no
//! audio: it decodes to one frame of silence where a player does not know
//! it.

use crate::codec::{AudioGapless, EncodedSample};
use crate::io::ByteSink;
use crate::mp3::{MP3_DECODER_DELAY, Mp3FrameHeader};
use crate::{Error, ErrorKind, Result};

/// Layer III bit rates in kbit/s by `bitrate_index`, MPEG-1 then MPEG-2
/// (and MPEG-2.5).
const BIT_RATES: [[u32; 15]; 2] = [
    [
        0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
    ],
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
];

/// The largest value each of the LAME tag's two 12-bit delay fields holds.
const MAX_TAG_DELAY: u32 = 4095;

/// Writes raw MPEG audio Layer III to a seekable sink.
pub struct Mp3Muxer<S> {
    sink: S,
    /// The first frame's header, which every frame must share the version,
    /// rate and channel mode of.
    first: Option<([u8; 4], Mp3FrameHeader)>,
    info_bytes: usize,
    frame_sizes: Vec<u32>,
    bit_rate_indices: u16,
    music_crc: u16,
    gapless: Option<AudioGapless>,
    samples: u64,
    finished: bool,
}

/// CRC-16 with polynomial 0x8005, reflected (CRC-16/ARC), which the LAME
/// tag uses for its music and tag checksums.
fn crc16(mut crc: u16, bytes: &[u8]) -> u16 {
    for &byte in bytes {
        crc ^= u16::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xa001
            } else {
                crc >> 1
            };
        }
    }
    crc
}

fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

/// The side information's bytes for a Layer III frame of `header`.
fn side_info_bytes(header: &Mp3FrameHeader) -> usize {
    match (header.version, header.channels) {
        (1, 1) => 17,
        (1, _) => 32,
        (_, 1) => 9,
        _ => 17,
    }
}

/// A frame's bytes at `bitrate_index` without padding.
fn frame_bytes(header: &Mp3FrameHeader, bitrate_index: usize) -> usize {
    let (table, coefficient) = if header.version == 1 {
        (0, 144_000)
    } else {
        (1, 72_000)
    };
    (coefficient * BIT_RATES[table][bitrate_index] / header.sample_rate) as usize
}

/// Bytes after the side information in an Info frame: the tag, flags,
/// frame and byte counts, seek table and quality, then the LAME tag.
const INFO_PAYLOAD: usize = 4 + 4 + 4 + 4 + 100 + 4 + 36;

impl<S: ByteSink> Mp3Muxer<S> {
    /// A muxer writing to `sink`, which must be seekable: the Info frame at
    /// its start is written last.
    pub async fn new(sink: S) -> Result<Self> {
        if !sink.is_seekable() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "MP3 output needs a seekable sink to write its Info frame",
            ));
        }
        Ok(Self {
            sink,
            first: None,
            info_bytes: 0,
            frame_sizes: Vec::new(),
            bit_rate_indices: 0,
            music_crc: 0,
            gapless: None,
            samples: 0,
            finished: false,
        })
    }

    /// Writes one sample, which is one Layer III frame.
    pub async fn write_sample(&mut self, sample: EncodedSample) -> Result<()> {
        if self.finished {
            return Err(Error::new(
                ErrorKind::InvalidState,
                "the MP3 muxer has finished",
            ));
        }
        let header = Mp3FrameHeader::parse(&sample.data)?;
        if header.layer != 3 {
            return Err(invalid("MP3 output carries Layer III frames only"));
        }
        let bitrate_index = usize::from(sample.data[2] >> 4);
        if bitrate_index == 0 || bitrate_index == 15 {
            return Err(invalid(
                "MP3 output needs frames with a standard bit rate, not free format",
            ));
        }
        match &self.first {
            None => {
                let raw: [u8; 4] = sample.data[..4].try_into().expect("parsed a header");
                let mut index = bitrate_index;
                let needed = 4 + side_info_bytes(&header) + INFO_PAYLOAD;
                if frame_bytes(&header, index) < needed {
                    index = (1..15)
                        .find(|&index| frame_bytes(&header, index) >= needed)
                        .ok_or_else(|| invalid("no MP3 frame of this rate holds an Info header"))?;
                }
                self.info_bytes = frame_bytes(&header, index);
                let mut info_header = raw;
                info_header[2] = (index as u8) << 4 | (raw[2] & 0x0c);
                // Protection off, no mode extension.
                info_header[1] |= 1;
                info_header[3] &= 0xcf;
                self.first = Some((info_header, header));
                self.sink.write(&vec![0; self.info_bytes]).await?;
            }
            Some((_, first)) => {
                if (first.version, first.sample_rate, first.channels)
                    != (header.version, header.sample_rate, header.channels)
                {
                    return Err(invalid(
                        "every MP3 frame must share the first frame's version, rate and channels",
                    ));
                }
            }
        }
        self.bit_rate_indices |= 1 << bitrate_index;
        self.music_crc = crc16(self.music_crc, &sample.data);
        self.frame_sizes
            .push(u32::try_from(sample.data.len()).map_err(|_| invalid("MP3 frame is too large"))?);
        self.samples += u64::from(header.samples());
        self.sink.write(&sample.data).await
    }

    /// Declares the encoder's delay and padding, which a LAME tag carries.
    /// The priming is the whole delay from input to a decoder's output, so
    /// it includes the [`MP3_DECODER_DELAY`] the tag leaves out.
    pub fn set_audio_gapless(&mut self, gapless: AudioGapless) -> Result<()> {
        if gapless.priming < MP3_DECODER_DELAY
            || gapless.priming - MP3_DECODER_DELAY > MAX_TAG_DELAY
            || gapless.padding + MP3_DECODER_DELAY > MAX_TAG_DELAY
        {
            return Err(invalid(
                "a LAME tag holds an encoder delay and padding of up to 4095 samples, and the \
                 priming must include the decoder's 529",
            ));
        }
        self.gapless = Some(gapless);
        Ok(())
    }

    /// Writes the Info frame and returns the sink.
    pub async fn finish(mut self) -> Result<S> {
        self.finished = true;
        let Some((header_bytes, header)) = self.first else {
            self.sink.flush().await?;
            return Ok(self.sink);
        };
        if let Some(gapless) = self.gapless {
            let trim = u64::from(gapless.priming) + u64::from(gapless.padding);
            if trim >= self.samples {
                return Err(invalid(
                    "MP3 priming and padding exceed the encoded samples",
                ));
            }
        }
        let info = self.info_frame(header_bytes, &header)?;
        let end = self.sink.position();
        self.sink.seek(0).await?;
        self.sink.write(&info).await?;
        self.sink.seek(end).await?;
        self.sink.flush().await?;
        Ok(self.sink)
    }

    fn info_frame(&self, header_bytes: [u8; 4], header: &Mp3FrameHeader) -> Result<Vec<u8>> {
        let audio_bytes: u64 = self.frame_sizes.iter().map(|&size| u64::from(size)).sum();
        let total = self.info_bytes as u64 + audio_bytes;
        let total_u32 = u32::try_from(total)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "MP3 output exceeds 4 GiB"))?;
        let frames = u32::try_from(self.frame_sizes.len())
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "too many MP3 frames"))?;
        let variable = self.bit_rate_indices.count_ones() > 1;

        let mut frame = vec![0_u8; self.info_bytes];
        frame[..4].copy_from_slice(&header_bytes);
        let mut at = 4 + side_info_bytes(header);
        frame[at..at + 4].copy_from_slice(if variable { b"Xing" } else { b"Info" });
        frame[at + 4..at + 8].copy_from_slice(&0x0f_u32.to_be_bytes());
        frame[at + 8..at + 12].copy_from_slice(&frames.to_be_bytes());
        frame[at + 12..at + 16].copy_from_slice(&total_u32.to_be_bytes());
        at += 16;
        // The seek table: each percent of the duration's byte offset, in
        // 256ths of the file.
        let mut offsets = Vec::with_capacity(self.frame_sizes.len());
        let mut offset = self.info_bytes as u64;
        for &size in &self.frame_sizes {
            offsets.push(offset);
            offset += u64::from(size);
        }
        for percent in 0..100 {
            let index = percent * offsets.len() / 100;
            frame[at + percent] = ((offsets[index] * 256 / total).min(255)) as u8;
        }
        at += 100;
        // Quality: unknown.
        at += 4;
        if let Some(gapless) = self.gapless {
            let tag = &mut frame[at..at + 36];
            // The first four bytes mark a LAME tag, which is what decoders
            // look for; the rest of the version string names zvidlib.
            tag[..9].copy_from_slice(b"LAMEzvidl");
            tag[9] = if variable { 4 } else { 1 };
            if !variable {
                let kbps =
                    BIT_RATES[usize::from(header.version != 1)][usize::from(header_bytes[2] >> 4)];
                tag[20] = kbps.min(255) as u8;
            }
            let delay = gapless.priming - MP3_DECODER_DELAY;
            let padding = gapless.padding + MP3_DECODER_DELAY;
            tag[21] = (delay >> 4) as u8;
            tag[22] = ((delay & 0x0f) << 4) as u8 | (padding >> 8) as u8;
            tag[23] = padding as u8;
            tag[24] = match header.sample_rate {
                44_100 => 1 << 6,
                48_000 => 2 << 6,
                rate if rate > 48_000 => 3 << 6,
                _ => 0,
            };
            tag[28..32].copy_from_slice(&total_u32.to_be_bytes());
            tag[32..34].copy_from_slice(&self.music_crc.to_be_bytes());
            let crc_at = at + 34;
            let crc = crc16(0, &frame[..crc_at]);
            frame[crc_at..crc_at + 2].copy_from_slice(&crc.to_be_bytes());
        }
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::SampleDependency;
    use crate::io::MemorySink;
    use crate::mp3::Mp3InfoFrame;

    fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        match std::pin::pin!(future).poll(&mut context) {
            std::task::Poll::Ready(value) => value,
            std::task::Poll::Pending => {
                panic!("MP3 muxer test unexpectedly returned a pending future")
            }
        }
    }

    /// A silent MPEG-1 Layer III frame at 44.1 kHz of `bitrate_index`, with
    /// padding.
    fn frame(bitrate_index: u8, mono: bool) -> EncodedSample {
        let header = Mp3FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x00]).unwrap();
        let bytes = frame_bytes(&header, usize::from(bitrate_index)) + 1;
        let mut data = vec![0; bytes];
        data[..4].copy_from_slice(&[
            0xff,
            0xfb,
            bitrate_index << 4 | 0x02,
            if mono { 0xc0 } else { 0x40 },
        ]);
        EncodedSample {
            data,
            dts: 0,
            pts: 0,
            duration: 1152,
            is_sync: true,
            dependency: SampleDependency::INDEPENDENT,
        }
    }

    #[test]
    fn crc16_is_crc16_arc() {
        assert_eq!(crc16(0, b"123456789"), 0xbb3d);
    }

    #[test]
    fn writes_an_info_frame_with_the_lame_tag() {
        let mut muxer = block_on(Mp3Muxer::new(MemorySink::new())).unwrap();
        for _ in 0..10 {
            block_on(muxer.write_sample(frame(9, false))).unwrap();
        }
        muxer
            .set_audio_gapless(AudioGapless {
                priming: 1105,
                padding: 300,
            })
            .unwrap();
        let bytes = block_on(muxer.finish()).unwrap().into_inner();
        let info_bytes = 417;
        assert_eq!(bytes.len(), info_bytes + 10 * 418);
        let info = Mp3InfoFrame::parse(&bytes[..info_bytes]).unwrap();
        assert_eq!((info.encoder_delay, info.encoder_padding), (576, 829));
        assert_eq!(info.priming(), 1152 + 1105);
        assert_eq!(info.padding(), 300);
        assert_eq!(&bytes[36..40], b"Info");
        assert_eq!(u32::from_be_bytes(bytes[44..48].try_into().unwrap()), 10);
        assert_eq!(
            u32::from_be_bytes(bytes[48..52].try_into().unwrap()) as usize,
            bytes.len()
        );
        // The tag's checksums.
        let tag = 36 + 120;
        assert_eq!(
            u16::from_be_bytes(bytes[tag + 32..tag + 34].try_into().unwrap()),
            crc16(0, &bytes[info_bytes..])
        );
        assert_eq!(
            u16::from_be_bytes(bytes[tag + 34..tag + 36].try_into().unwrap()),
            crc16(0, &bytes[..tag + 34])
        );
    }

    #[test]
    fn marks_a_variable_rate_stream_xing_and_grows_a_small_info_frame() {
        let mut muxer = block_on(Mp3Muxer::new(MemorySink::new())).unwrap();
        // 32 kbit/s mono frames are too small for the header; a larger
        // rate is used for the Info frame.
        block_on(muxer.write_sample(frame(1, true))).unwrap();
        block_on(muxer.write_sample(frame(5, true))).unwrap();
        let bytes = block_on(muxer.finish()).unwrap().into_inner();
        let header = Mp3FrameHeader::parse(&bytes).unwrap();
        assert_eq!(header.channels, 1);
        let info_bytes = bytes.len() - 105 - 209;
        assert!(info_bytes >= 4 + 17 + INFO_PAYLOAD);
        assert_eq!(&bytes[21..25], b"Xing");
        // Without gapless metadata there is no LAME tag.
        assert_eq!(Mp3InfoFrame::parse(&bytes[..info_bytes]), None);
    }

    #[test]
    fn refuses_what_it_cannot_write() {
        let mut muxer = block_on(Mp3Muxer::new(MemorySink::new())).unwrap();
        let mut layer2 = frame(9, false);
        layer2.data[1] = 0xfd;
        assert!(block_on(muxer.write_sample(layer2)).is_err());
        let mut free = frame(9, false);
        free.data[2] &= 0x0f;
        assert!(block_on(muxer.write_sample(free)).is_err());
        block_on(muxer.write_sample(frame(9, false))).unwrap();
        assert!(block_on(muxer.write_sample(frame(9, true))).is_err());
        for gapless in [(100, 0), (5_000, 0), (1105, 4_000)] {
            assert!(
                muxer
                    .set_audio_gapless(AudioGapless {
                        priming: gapless.0,
                        padding: gapless.1
                    })
                    .is_err()
            );
        }
        muxer
            .set_audio_gapless(AudioGapless {
                priming: 1105,
                padding: 100,
            })
            .unwrap();
        // One frame is too short to trim 1205 samples from.
        assert!(block_on(muxer.finish()).is_err());
        // An empty stream writes nothing.
        let empty = block_on(Mp3Muxer::new(MemorySink::new())).unwrap();
        assert!(block_on(empty.finish()).unwrap().into_inner().is_empty());
    }
}
