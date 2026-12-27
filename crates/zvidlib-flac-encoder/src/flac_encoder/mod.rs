//! The FLAC frame encoder: integer PCM in, one FLAC frame per block out.
//!
//! Each frame is coded on its own with a fixed block size. Every channel's
//! subframe is the smallest of a constant, verbatim, fixed polynomial (orders
//! zero to four) or LPC (orders one to eight) coding, and a stereo frame also
//! tries the left/side, side/right and mid/side decorrelations. The output
//! stays within FLAC's streamable subset.

mod crc;
mod subframe;

use crc::{crc8, crc16};
use zvidlib_core::bits::BitWriter;

/// Samples per channel in every frame but a stream's last: libFLAC's default
/// for 44.1 and 48 kHz audio, and within the streamable subset at every rate.
pub const BLOCK_SIZE: u16 = 4096;

/// A frame's channel assignment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Assignment {
    Independent,
    LeftSide,
    SideRight,
    MidSide,
}

/// Encodes blocks of interleaved integer PCM into FLAC frames.
#[derive(Clone, Debug)]
pub struct FlacFrameEncoder {
    sample_rate: u32,
    channels: u8,
    bits_per_sample: u8,
    frame_number: u64,
}

impl FlacFrameEncoder {
    /// An encoder for `channels` (one to eight) channels of
    /// `bits_per_sample`-bit (16 or 24) samples at `sample_rate` Hz (one Hz up
    /// to FLAC's limit of 1,048,575 Hz).
    pub fn new(sample_rate: u32, channels: u16, bits_per_sample: u8) -> Result<Self, String> {
        if !(1..=8).contains(&channels) {
            return Err(format!(
                "FLAC encodes one to eight channels, not {channels}"
            ));
        }
        if !matches!(bits_per_sample, 16 | 24) {
            return Err(format!(
                "the FLAC encoder writes 16- or 24-bit samples, not {bits_per_sample}-bit"
            ));
        }
        if sample_rate == 0 || sample_rate >= 1 << 20 {
            return Err(format!(
                "FLAC cannot carry a sample rate of {sample_rate} Hz"
            ));
        }
        Ok(Self {
            sample_rate,
            channels: channels as u8,
            bits_per_sample,
            frame_number: 0,
        })
    }

    /// The bit depth samples are coded at.
    #[must_use]
    pub fn bits_per_sample(&self) -> u8 {
        self.bits_per_sample
    }

    /// The stream's `STREAMINFO` metadata block, header included and flagged
    /// as the last block. Frame sizes, the sample count and the MD5 are
    /// written as unknown: the encoder knows none of them before it starts.
    #[must_use]
    pub fn streaminfo(&self) -> Vec<u8> {
        let mut block = vec![0x80, 0, 0, 34];
        block.extend_from_slice(&BLOCK_SIZE.to_be_bytes());
        block.extend_from_slice(&BLOCK_SIZE.to_be_bytes());
        // Minimum and maximum frame sizes: unknown.
        block.extend_from_slice(&[0; 6]);
        let packed = u64::from(self.sample_rate) << 44
            | u64::from(self.channels - 1) << 41
            | u64::from(self.bits_per_sample - 1) << 36;
        block.extend_from_slice(&packed.to_be_bytes());
        // The MD5 of the decoded audio: unknown.
        block.extend_from_slice(&[0; 16]);
        block
    }

    /// Encodes one block of interleaved samples, each within the encoder's
    /// bit depth, into a frame. Every block but a stream's last must hold
    /// [`BLOCK_SIZE`] samples per channel.
    pub fn encode(&mut self, interleaved: &[i32]) -> Vec<u8> {
        let channels = usize::from(self.channels);
        let block_size = interleaved.len() / channels;
        debug_assert!(block_size > 0 && block_size <= usize::from(BLOCK_SIZE));
        debug_assert_eq!(block_size * channels, interleaved.len());
        let planes: Vec<Vec<i64>> = (0..channels)
            .map(|channel| {
                interleaved
                    .iter()
                    .skip(channel)
                    .step_by(channels)
                    .map(|&sample| i64::from(sample))
                    .collect()
            })
            .collect();
        let bits = u32::from(self.bits_per_sample);

        let (assignment, coded) = if channels == 2 {
            let (left, right) = (&planes[0], &planes[1]);
            let side: Vec<i64> = left.iter().zip(right).map(|(l, r)| l - r).collect();
            let mid: Vec<i64> = left.iter().zip(right).map(|(l, r)| (l + r) >> 1).collect();
            let [left_sub, right_sub, side_sub, mid_sub] = [
                subframe::choose(left, bits),
                subframe::choose(right, bits),
                subframe::choose(&side, bits + 1),
                subframe::choose(&mid, bits),
            ];
            let options = [
                (Assignment::Independent, left_sub.bits + right_sub.bits),
                (Assignment::LeftSide, left_sub.bits + side_sub.bits),
                (Assignment::SideRight, side_sub.bits + right_sub.bits),
                (Assignment::MidSide, mid_sub.bits + side_sub.bits),
            ];
            let assignment = options
                .iter()
                .min_by_key(|(_, size)| *size)
                .expect("four options")
                .0;
            let coded = match assignment {
                Assignment::Independent => vec![
                    (left_sub, left.clone(), bits),
                    (right_sub, right.clone(), bits),
                ],
                Assignment::LeftSide => {
                    vec![(left_sub, left.clone(), bits), (side_sub, side, bits + 1)]
                }
                Assignment::SideRight => {
                    vec![(side_sub, side, bits + 1), (right_sub, right.clone(), bits)]
                }
                Assignment::MidSide => vec![(mid_sub, mid, bits), (side_sub, side, bits + 1)],
            };
            (assignment, coded)
        } else {
            let coded = planes
                .into_iter()
                .map(|plane| (subframe::choose(&plane, bits), plane, bits))
                .collect();
            (Assignment::Independent, coded)
        };

        let payload_bits: u64 = coded.iter().map(|(subframe, _, _)| subframe.bits).sum();
        let mut writer = BitWriter::with_capacity(24 + (payload_bits / 8) as usize);
        self.write_header(&mut writer, block_size, assignment);
        for (subframe, samples, bits) in &coded {
            subframe.write(&mut writer, samples, *bits);
        }
        writer.align();
        let crc = crc16(writer.bytes());
        writer.write(u32::from(crc), 16);
        self.frame_number += 1;
        writer.into_bytes()
    }

    fn write_header(&self, writer: &mut BitWriter, block_size: usize, assignment: Assignment) {
        // Sync code and a fixed-block-size stream.
        writer.write(0xfff8, 16);
        let (block_code, block_extra) = block_size_code(block_size);
        let (rate_code, rate_extra) = sample_rate_code(self.sample_rate);
        writer.write(block_code, 4);
        writer.write(rate_code, 4);
        let channel_code = match assignment {
            Assignment::Independent => u32::from(self.channels) - 1,
            Assignment::LeftSide => 8,
            Assignment::SideRight => 9,
            Assignment::MidSide => 10,
        };
        writer.write(channel_code, 4);
        let size_code = if self.bits_per_sample == 16 {
            0b100
        } else {
            0b110
        };
        writer.write(size_code, 3);
        writer.write(0, 1);
        write_coded_number(writer, self.frame_number);
        if let Some((value, bits)) = block_extra {
            writer.write(value, bits);
        }
        if let Some((value, bits)) = rate_extra {
            writer.write(value, bits);
        }
        let crc = crc8(writer.bytes());
        writer.write(u32::from(crc), 8);
    }
}

/// The frame header's block-size code and any value written after the coded
/// frame number.
fn block_size_code(block_size: usize) -> (u32, Option<(u32, u32)>) {
    match block_size {
        192 => (1, None),
        576 | 1152 | 2304 | 4608 => (2 + (block_size / 576).trailing_zeros(), None),
        256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 => {
            (8 + (block_size / 256).trailing_zeros(), None)
        }
        1..=256 => (6, Some((block_size as u32 - 1, 8))),
        _ => (7, Some((block_size as u32 - 1, 16))),
    }
}

/// The frame header's sample-rate code and any value written after the block
/// size. Rates outside the table are coded explicitly rather than left to
/// `STREAMINFO`, so every frame is decodable on its own.
fn sample_rate_code(rate: u32) -> (u32, Option<(u32, u32)>) {
    match rate {
        88_200 => (1, None),
        176_400 => (2, None),
        192_000 => (3, None),
        8_000 => (4, None),
        16_000 => (5, None),
        22_050 => (6, None),
        24_000 => (7, None),
        32_000 => (8, None),
        44_100 => (9, None),
        48_000 => (10, None),
        96_000 => (11, None),
        _ if rate % 1000 == 0 && rate / 1000 < 256 => (12, Some((rate / 1000, 8))),
        _ if rate < 65_536 => (13, Some((rate, 16))),
        _ if rate % 10 == 0 && rate / 10 < 65_536 => (14, Some((rate / 10, 16))),
        _ => (0, None),
    }
}

/// Writes the frame number in FLAC's extended UTF-8 coding.
fn write_coded_number(writer: &mut BitWriter, value: u64) {
    if value < 0x80 {
        writer.write(value as u32, 8);
        return;
    }
    // Continuation bytes carry six bits each; the lead byte carries
    // 7 - (bytes + 1) bits.
    let mut bytes = 2;
    while bytes < 7 && value >> (6 * (bytes - 1)) >= 1 << (7 - bytes) {
        bytes += 1;
    }
    let lead_marker = (0xff00u32 >> bytes) & 0xff;
    writer.write(lead_marker | (value >> (6 * (bytes - 1))) as u32, 8);
    for index in (0..bytes - 1).rev() {
        writer.write(0x80 | ((value >> (6 * index)) & 0x3f) as u32, 8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coded(value: u64) -> Vec<u8> {
        let mut writer = BitWriter::default();
        write_coded_number(&mut writer, value);
        writer.into_bytes()
    }

    #[test]
    fn frame_numbers_use_the_extended_utf8_coding() {
        assert_eq!(coded(0x7f), [0x7f]);
        assert_eq!(coded(0x80), [0xc2, 0x80]);
        assert_eq!(coded(0x7ff), [0xdf, 0xbf]);
        assert_eq!(coded(0x800), [0xe0, 0xa0, 0x80]);
        assert_eq!(
            coded(0xf_ffff_ffff),
            [0xfe, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf]
        );
    }

    #[test]
    fn block_sizes_use_the_table_before_explicit_values() {
        assert_eq!(block_size_code(4096), (12, None));
        assert_eq!(block_size_code(1152), (3, None));
        assert_eq!(block_size_code(100), (6, Some((99, 8))));
        assert_eq!(block_size_code(1000), (7, Some((999, 16))));
    }

    #[test]
    fn rejects_formats_outside_flac() {
        assert!(FlacFrameEncoder::new(48_000, 9, 16).is_err());
        assert!(FlacFrameEncoder::new(48_000, 2, 20).is_err());
        assert!(FlacFrameEncoder::new(1 << 20, 2, 16).is_err());
    }
}
