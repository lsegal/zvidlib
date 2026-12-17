// Symphonia
// Copyright (c) 2019-2022 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The ALAC frame decoder of `symphonia-codec-alac` 0.5.5, modified by
//! zvidlib:
//!
//! - It decodes into plain per-channel integer buffers instead of a Symphonia
//!   `AudioBuffer`, leaves the samples at their coded bit depth, and takes its
//!   configuration from [`AlacConfig`].
//! - Channels are placed in FFmpeg's ALAC output order (`L R C LFE Ls Rs`, and
//!   `Ls Rs` before `Lc Rc` for 7.1), so output matches FFmpeg's decoder.
//! - Malformed frames are errors rather than panics: every element's sample
//!   count is checked against the frame length and the frame's first
//!   element, an LPC order at least as long as a short frame is decoded as
//!   FFmpeg does, the prediction bit width and mid/side shift are bounded,
//!   and the arithmetic wraps instead of overflowing.
//! - A frame that ends before every channel was decoded is an error.

use symphonia_core::io::{BitReaderLtr, ReadBitsLtr};

use crate::{AlacConfig, Error, ErrorKind, Result};

const ELEMENT_SCE: u32 = 0;
const ELEMENT_CPE: u32 = 1;
const ELEMENT_CCE: u32 = 2;
const ELEMENT_LFE: u32 = 3;
const ELEMENT_DSE: u32 = 4;
const ELEMENT_PCE: u32 = 5;
const ELEMENT_FIL: u32 = 6;

/// Where each coded channel, in element order, goes in the output: FFmpeg's
/// `ff_alac_channel_layout_offsets`.
const CHANNEL_OFFSETS: [[usize; 8]; 8] = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [2, 0, 1, 0, 0, 0, 0, 0],
    [2, 0, 1, 3, 0, 0, 0, 0],
    [2, 0, 1, 3, 4, 0, 0, 0],
    [2, 0, 1, 4, 5, 3, 0, 0],
    [2, 0, 1, 4, 5, 6, 3, 0],
    [2, 6, 7, 0, 1, 4, 5, 3],
];

/// Decodes ALAC frames into per-channel integer samples.
pub(crate) struct AlacFrameDecoder {
    config: AlacConfig,
    tail_bits: Vec<u16>,
    channels: Vec<Vec<i32>>,
}

impl AlacFrameDecoder {
    pub(crate) fn new(config: AlacConfig) -> Self {
        let frame_length = config.frame_length as usize;
        let tail = usize::from(config.channels.min(2)) * frame_length;
        let channels = vec![vec![0; frame_length]; usize::from(config.channels)];
        Self {
            config,
            tail_bits: vec![0; tail],
            channels,
        }
    }

    /// Decodes one frame, returning its sample count per channel; the samples
    /// are the first that many of each of [`Self::channel`].
    pub(crate) fn decode(&mut self, frame: &[u8]) -> Result<usize> {
        let mut bs = BitReaderLtr::new(frame);
        let offsets = CHANNEL_OFFSETS[usize::from(self.config.channels) - 1];
        let channel_count = usize::from(self.config.channels);
        let mut next_channel = 0;
        let mut frame_samples = None;
        for channel in &mut self.channels {
            channel.fill(0);
        }
        loop {
            let tag = bs.read_bits_leq32(3).map_err(truncated)?;
            match tag {
                ELEMENT_SCE | ELEMENT_LFE => {
                    let out0 = &mut self.channels[offsets[next_channel]];
                    let samples =
                        decode_element(&self.config, &mut bs, &mut self.tail_bits, out0, None)?;
                    check_samples(&mut frame_samples, samples)?;
                    next_channel += 1;
                }
                ELEMENT_CPE => {
                    if next_channel + 2 > channel_count {
                        return Err(malformed(
                            "ALAC frame has more channels than its configuration",
                        ));
                    }
                    let (first, second) = (offsets[next_channel], offsets[next_channel + 1]);
                    let (out0, out1) = pair_mut(&mut self.channels, first, second);
                    let samples = decode_element(
                        &self.config,
                        &mut bs,
                        &mut self.tail_bits,
                        out0,
                        Some(out1),
                    )?;
                    check_samples(&mut frame_samples, samples)?;
                    next_channel += 2;
                }
                ELEMENT_DSE => {
                    let _tag = bs.read_bits_leq32(4).map_err(truncated)?;
                    let align = bs.read_bool().map_err(truncated)?;
                    let mut count = bs.read_bits_leq32(8).map_err(truncated)?;
                    if count == 255 {
                        count += bs.read_bits_leq32(8).map_err(truncated)?;
                    }
                    if align {
                        bs.realign();
                    }
                    bs.ignore_bits(8 * count).map_err(truncated)?;
                }
                ELEMENT_FIL => {
                    let mut count = bs.read_bits_leq32(4).map_err(truncated)?;
                    if count == 15 {
                        count = count + bs.read_bits_leq32(8).map_err(truncated)? - 1;
                    }
                    bs.ignore_bits(8 * count).map_err(truncated)?;
                }
                ELEMENT_CCE | ELEMENT_PCE => {
                    return Err(unsupported(
                        "ALAC coupling and program elements are unsupported",
                    ));
                }
                // The only three-bit tag left is the end element.
                _ => break,
            }
            if next_channel >= channel_count {
                break;
            }
        }
        if next_channel < channel_count {
            return Err(malformed(
                "ALAC frame has fewer channels than its configuration",
            ));
        }
        Ok(frame_samples.expect("at least one channel was decoded"))
    }

    /// The samples of output channel `index` of the last frame, at its coded
    /// bit depth, followed by stale samples past the frame's length.
    pub(crate) fn channel(&self, index: usize) -> &[i32] {
        &self.channels[index]
    }
}

fn check_samples(frame_samples: &mut Option<usize>, samples: usize) -> Result<()> {
    match *frame_samples {
        Some(expected) if expected != samples => Err(malformed(
            "ALAC frame's elements have different sample counts",
        )),
        _ => {
            *frame_samples = Some(samples);
            Ok(())
        }
    }
}

fn pair_mut(channels: &mut [Vec<i32>], first: usize, second: usize) -> (&mut [i32], &mut [i32]) {
    debug_assert_ne!(first, second);
    if first < second {
        let (low, high) = channels.split_at_mut(second);
        (&mut low[first], &mut high[0])
    } else {
        let (low, high) = channels.split_at_mut(first);
        (&mut high[0], &mut low[second])
    }
}

struct ElementChannel {
    pred_bits: u32,
    kb: u32,
    mb: u32,
    mode: u32,
    shift: u32,
    pb_factor: u32,
    lpc_order: u32,
    lpc_coeffs: [i32; 32],
}

impl ElementChannel {
    fn read<B: ReadBitsLtr>(bs: &mut B, config: &AlacConfig, pred_bits: u32) -> Result<Self> {
        let mode = bs.read_bits_leq32(4).map_err(truncated)?;
        let shift = bs.read_bits_leq32(4).map_err(truncated)?;
        let pb_factor = (bs.read_bits_leq32(3).map_err(truncated)? * u32::from(config.pb)) >> 2;
        let lpc_order = bs.read_bits_leq32(5).map_err(truncated)?;
        let mut lpc_coeffs = [0; 32];
        for coeff in &mut lpc_coeffs[..lpc_order as usize] {
            *coeff = bs.read_bits_leq32_signed(16).map_err(truncated)?;
        }
        if mode > 0 && mode < 15 {
            return Err(malformed("ALAC prediction mode is invalid"));
        }
        Ok(Self {
            pred_bits,
            kb: u32::from(config.kb),
            mb: u32::from(config.mb),
            mode,
            shift,
            pb_factor,
            lpc_order,
            lpc_coeffs,
        })
    }

    fn read_residuals<B: ReadBitsLtr>(&mut self, bs: &mut B, out: &mut [i32]) -> Result<()> {
        let out_len = out.len();
        let mut mb = self.mb;
        let mut sign_toggle = 0;
        let mut zero_run_end = 0;
        for (i, sample) in out.iter_mut().enumerate() {
            if i < zero_run_end {
                continue;
            }
            let k = lg3a(mb);
            let value =
                read_rice_code(bs, k.min(self.kb), self.pred_bits)?.wrapping_add(sign_toggle);
            *sample = rice_code_to_signed(value);
            if value > 0xffff {
                mb = 0xffff;
            } else {
                mb = mb.wrapping_sub(self.pb_factor.wrapping_mul(mb) >> 9);
                mb = mb.wrapping_add(self.pb_factor.wrapping_mul(value));
            }
            sign_toggle = 0;
            if mb < 128 && i + 1 < out_len {
                let k = mb.leading_zeros() - 24 + ((mb + 16) >> 6);
                let zeros = read_rice_code(bs, k.min(self.kb), 16)?;
                if zeros < 0xffff {
                    sign_toggle = 1;
                }
                mb = 0;
                zero_run_end = i + 1 + zeros as usize;
            }
        }
        Ok(())
    }

    fn predict(&mut self, out: &mut [i32]) {
        if self.lpc_order == 0 {
            return;
        }
        let clip = 32 - self.pred_bits;
        if self.lpc_order == 31 || self.mode == 15 {
            for i in 1..out.len() {
                out[i] = clip_msbs(out[i].wrapping_add(out[i - 1]), clip);
            }
        }
        let order = self.lpc_order as usize;
        // The warm-up samples, as many as the frame has.
        for i in 1..(1 + order).min(out.len()) {
            out[i] = clip_msbs(out[i].wrapping_add(out[i - 1]), clip);
        }
        for i in 1 + order..out.len() {
            let mut residual = out[i];
            let past0 = out[i - order - 1];
            let sum = self.lpc_coeffs[..order]
                .iter()
                .rev()
                .zip(&out[i - order..i])
                .fold(0_i32, |sum, (&coeff, &sample)| {
                    sum.wrapping_add(coeff.wrapping_mul(sample.wrapping_sub(past0)))
                });
            let value = sum.wrapping_add((1 << self.shift) >> 1) >> self.shift;
            out[i] = clip_msbs(out[i].wrapping_add(past0).wrapping_add(value), clip);
            if residual == 0 {
                continue;
            }
            let shift = self.shift;
            let steps = self.lpc_coeffs[..order]
                .iter_mut()
                .rev()
                .zip(&out[i - order..i])
                .enumerate();
            if residual > 0 {
                for (j, (coeff, &sample)) in steps {
                    let value = past0.wrapping_sub(sample);
                    let sign = value.signum();
                    *coeff = coeff.wrapping_sub(sign);
                    residual = residual.wrapping_sub(
                        (1 + j as i32).wrapping_mul(sign.wrapping_mul(value) >> shift),
                    );
                    if residual <= 0 {
                        break;
                    }
                }
            } else {
                for (j, (coeff, &sample)) in steps {
                    let value = past0.wrapping_sub(sample);
                    let sign = value.signum();
                    *coeff = coeff.wrapping_add(sign);
                    residual = residual.wrapping_sub(
                        (1 + j as i32)
                            .wrapping_mul(sign.wrapping_neg().wrapping_mul(value) >> shift),
                    );
                    if residual >= 0 {
                        break;
                    }
                }
            }
        }
    }
}

/// Decodes a single channel or channel pair element into `out0` (and
/// `out1`), returning its sample count.
fn decode_element<B: ReadBitsLtr>(
    config: &AlacConfig,
    bs: &mut B,
    tail_bits: &mut [u16],
    out0: &mut [i32],
    mut out1: Option<&mut [i32]>,
) -> Result<usize> {
    let is_pair = out1.is_some();
    let _instance = bs.read_bits_leq32(4).map_err(truncated)?;
    if bs.read_bits_leq32(12).map_err(truncated)? != 0 {
        return Err(malformed("ALAC element header's unused bits are not zero"));
    }
    let partial = bs.read_bool().map_err(truncated)?;
    let shift = 8 * bs.read_bits_leq32(2).map_err(truncated)?;
    let uncompressed = bs.read_bool().map_err(truncated)?;
    let bit_depth = u32::from(config.bit_depth);
    if shift >= 24 || shift >= bit_depth {
        return Err(malformed("ALAC element's shift is invalid"));
    }
    let samples = if partial {
        bs.read_bits_leq32(32).map_err(truncated)?
    } else {
        config.frame_length
    };
    if samples == 0 || samples > config.frame_length {
        return Err(malformed(format!(
            "ALAC element of {samples} samples in a {}-sample frame",
            config.frame_length
        )));
    }
    let samples = samples as usize;
    if uncompressed {
        if let Some(out1) = out1.as_mut() {
            for (s0, s1) in out0[..samples].iter_mut().zip(&mut out1[..samples]) {
                *s0 = bs.read_bits_leq32_signed(bit_depth).map_err(truncated)?;
                *s1 = bs.read_bits_leq32_signed(bit_depth).map_err(truncated)?;
            }
        } else {
            for s0 in &mut out0[..samples] {
                *s0 = bs.read_bits_leq32_signed(bit_depth).map_err(truncated)?;
            }
        }
        return Ok(samples);
    }
    let pred_bits = bit_depth - shift + u32::from(is_pair);
    if pred_bits > 32 {
        return Err(malformed("ALAC element's prediction bit width is invalid"));
    }
    let mid_side_shift = bs.read_bits_leq32(8).map_err(truncated)?;
    let mid_side_weight = bs.read_bits_leq32_signed(8).map_err(truncated)?;
    if !is_pair && (mid_side_shift != 0 || mid_side_weight != 0) {
        return Err(malformed("ALAC single channel element has mid/side mixing"));
    }
    if mid_side_shift > 31 {
        return Err(malformed("ALAC mid/side shift is invalid"));
    }
    let mut element0 = ElementChannel::read(bs, config, pred_bits)?;
    let mut element1 = if is_pair {
        Some(ElementChannel::read(bs, config, pred_bits)?)
    } else {
        None
    };
    if shift > 0 {
        let tail = if is_pair { 2 } else { 1 } * samples;
        for value in &mut tail_bits[..tail] {
            *value = bs.read_bits_leq32(shift).map_err(truncated)? as u16;
        }
    }
    element0.read_residuals(bs, &mut out0[..samples])?;
    element0.predict(&mut out0[..samples]);
    if let (Some(out1), Some(element1)) = (out1.as_mut(), element1.as_mut()) {
        element1.read_residuals(bs, &mut out1[..samples])?;
        element1.predict(&mut out1[..samples]);
        if mid_side_weight != 0 {
            decorrelate_mid_side(
                &mut out0[..samples],
                &mut out1[..samples],
                mid_side_weight,
                mid_side_shift,
            );
        }
    }
    if shift > 0 {
        if let Some(out1) = out1.as_mut() {
            let tails = tail_bits[..2 * samples].chunks_exact(2);
            for ((s0, s1), tail) in out0[..samples]
                .iter_mut()
                .zip(&mut out1[..samples])
                .zip(tails)
            {
                *s0 = (*s0 << shift) | i32::from(tail[0]);
                *s1 = (*s1 << shift) | i32::from(tail[1]);
            }
        } else {
            for (s0, &tail) in out0[..samples].iter_mut().zip(&tail_bits[..samples]) {
                *s0 = (*s0 << shift) | i32::from(tail);
            }
        }
    }
    Ok(samples)
}

fn lg3a(value: u32) -> u32 {
    31 - ((value >> 9) + 3).leading_zeros()
}

/// Reads an adaptive Golomb-Rice code.
fn read_rice_code<B: ReadBitsLtr>(bs: &mut B, k: u32, escape_bits: u32) -> Result<u32> {
    let prefix = bs.read_unary_ones_capped(9).map_err(truncated)?;
    // A prefix above 8 escapes to a plain `escape_bits`-bit value.
    let value = if prefix > 8 {
        bs.read_bits_leq32(escape_bits).map_err(truncated)?
    } else if k > 1 {
        // The reference decoder multiplies the prefix by `2^k - 1`. If the
        // top `k - 1` bits of the suffix are zero, only they are consumed.
        let value = (prefix << k).wrapping_sub(prefix);
        let suffix = bs.read_bits_leq32(k - 1).map_err(truncated)?;
        if suffix > 0 {
            let bit = bs.read_bit().map_err(truncated)?;
            value
                .wrapping_add(suffix << 1)
                .wrapping_add(bit)
                .wrapping_sub(1)
        } else {
            value
        }
    } else if k == 1 {
        prefix
    } else {
        0
    };
    Ok(value)
}

/// The rice code's last bit is its sign.
fn rice_code_to_signed(value: u32) -> i32 {
    (value >> 1) as i32 ^ -((value & 1) as i32)
}

/// Sign-extends `value` from its low `32 - clip` bits.
fn clip_msbs(value: i32, clip: u32) -> i32 {
    (value << clip) >> clip
}

fn decorrelate_mid_side(out0: &mut [i32], out1: &mut [i32], weight: i32, shift: u32) {
    for (s0, s1) in out0.iter_mut().zip(out1.iter_mut()) {
        *s0 = s0
            .wrapping_add(*s1)
            .wrapping_sub(s1.wrapping_mul(weight) >> shift);
        *s1 = s0.wrapping_sub(*s1);
    }
}

fn truncated(error: std::io::Error) -> Error {
    malformed(format!("ALAC frame is truncated or malformed: {error}"))
}

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes bits most significant first.
    #[derive(Default)]
    struct Bits {
        bytes: Vec<u8>,
        used: u32,
    }

    impl Bits {
        fn put(&mut self, value: u64, width: u32) {
            for bit in (0..width).rev() {
                if self.used % 8 == 0 {
                    self.bytes.push(0);
                }
                let last = self.bytes.last_mut().unwrap();
                *last |= (((value >> bit) & 1) as u8) << (7 - self.used % 8);
                self.used += 1;
            }
        }

        /// Writes `count` copies of `byte`.
        fn fill(&mut self, byte: u64, count: usize) {
            for _ in 0..count {
                self.put(byte, 8);
            }
        }

        /// Pads to the next byte boundary.
        fn align(&mut self) {
            self.used = 8 * self.bytes.len() as u32;
        }

        /// An element header with tag `tag`, `samples` samples (a full frame
        /// when `None`), shift code `shift` and the uncompressed flag.
        fn header(&mut self, tag: u64, samples: Option<u32>, shift: u64, uncompressed: bool) {
            self.put(tag, 3);
            self.put(0, 4 + 12);
            self.put(u64::from(samples.is_some()), 1);
            self.put(shift, 2);
            self.put(u64::from(uncompressed), 1);
            if let Some(samples) = samples {
                self.put(u64::from(samples), 32);
            }
        }
    }

    fn config(bit_depth: u8, channels: u8) -> AlacConfig {
        config_with_kb(bit_depth, channels, 14)
    }

    fn config_with_kb(bit_depth: u8, channels: u8, kb: u8) -> AlacConfig {
        let mut cookie = [0_u8; 24];
        cookie[..4].copy_from_slice(&4096_u32.to_be_bytes());
        cookie[5] = bit_depth;
        cookie[6..9].copy_from_slice(&[40, 10, kb]);
        cookie[9] = channels;
        cookie[20..].copy_from_slice(&48_000_u32.to_be_bytes());
        AlacConfig::from_magic_cookie(&cookie).unwrap()
    }

    /// An uncompressed partial frame of `samples`, a single channel element
    /// for one channel and a channel pair element for two.
    fn uncompressed(bit_depth: u8, samples: &[Vec<i32>]) -> Vec<u8> {
        let mut bits = Bits::default();
        bits.put(if samples.len() == 2 { 1 } else { 0 }, 3);
        bits.put(0, 4 + 12);
        bits.put(1, 1); // partial frame
        bits.put(0, 2); // no shift
        bits.put(1, 1); // uncompressed
        bits.put(samples[0].len() as u64, 32);
        for index in 0..samples[0].len() {
            for channel in samples {
                let mask = (1_u64 << bit_depth) - 1;
                bits.put(channel[index] as u64 & mask, u32::from(bit_depth));
            }
        }
        bits.put(7, 3);
        bits.bytes
    }

    #[test]
    fn decodes_uncompressed_frames_at_every_bit_depth() {
        for bit_depth in [16_u8, 20, 24, 32] {
            let max = if bit_depth == 32 {
                i32::MAX
            } else {
                (1 << (bit_depth - 1)) - 1
            };
            let min = -max - 1;
            let left = vec![0, 1, -1, max, min, 12_345];
            let right = vec![min, max, 7, -7, 0, -12_345];
            for channels in [vec![left.clone()], vec![left.clone(), right.clone()]] {
                let mut decoder = AlacFrameDecoder::new(config(bit_depth, channels.len() as u8));
                let frame = uncompressed(bit_depth, &channels);
                assert_eq!(decoder.decode(&frame).unwrap(), left.len(), "{bit_depth}");
                for (index, expected) in channels.iter().enumerate() {
                    assert_eq!(
                        &decoder.channel(index)[..left.len()],
                        expected,
                        "{bit_depth}"
                    );
                }
            }
        }
    }

    #[test]
    fn places_channels_in_ffmpeg_order() {
        // 5.1 is coded C, L R, Ls Rs, LFE: one single channel element, two
        // channel pairs and an LFE element.
        let mut bits = Bits::default();
        for (tag, values) in [(0, vec![3]), (1, vec![1, 2]), (1, vec![5, 6]), (3, vec![4])] {
            bits.put(tag, 3);
            bits.put(0, 16);
            bits.put(1, 1);
            bits.put(0, 2);
            bits.put(1, 1);
            bits.put(1, 32);
            for value in values {
                bits.put(value, 16);
            }
        }
        bits.put(7, 3);
        let mut decoder = AlacFrameDecoder::new(config(16, 6));
        assert_eq!(decoder.decode(&bits.bytes).unwrap(), 1);
        let order: Vec<i32> = (0..6).map(|channel| decoder.channel(channel)[0]).collect();
        // L R C LFE Ls Rs.
        assert_eq!(order, [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn malformed_element_headers_are_errors() {
        let mut decoder = AlacFrameDecoder::new(config(16, 2));
        let good = uncompressed(16, &[vec![1, 2], vec![3, 4]]);
        assert_eq!(decoder.decode(&good).unwrap(), 2);
        // More samples than the frame length.
        let mut bits = Bits::default();
        bits.put(1, 3);
        bits.put(0, 16);
        bits.put(1, 1);
        bits.put(0, 2);
        bits.put(1, 1);
        bits.put(4097, 32);
        assert!(decoder.decode(&bits.bytes).is_err());
        // A mono element in a stereo stream that ends early.
        let mono = uncompressed(16, &[vec![1, 2]]);
        assert!(decoder.decode(&mono).is_err());
        // A coupling element.
        assert!(decoder.decode(&[0x40, 0, 0, 0]).is_err());
        // Nothing at all.
        assert!(decoder.decode(&[]).is_err());
    }

    #[test]
    fn channel_pair_beyond_the_configuration_is_an_error() {
        let mut decoder = AlacFrameDecoder::new(config(16, 1));
        let pair = uncompressed(16, &[vec![1], vec![2]]);
        let error = decoder.decode(&pair).unwrap_err();
        assert!(error.to_string().contains("more channels"), "{error}");
    }

    #[test]
    fn skips_data_stream_and_fill_elements() {
        let mut bits = Bits::default();
        // A byte-aligned data stream element of 255 + 1 bytes.
        bits.put(4, 3);
        bits.put(0, 4);
        bits.put(1, 1);
        bits.put(255, 8);
        bits.put(1, 8);
        bits.align();
        bits.fill(0xaa, 256);
        // An unaligned data stream element of one byte.
        bits.put(4, 3);
        bits.put(0, 4);
        bits.put(0, 1);
        bits.put(1, 8);
        bits.put(0xff, 8);
        // A fill element of 15 + 2 - 1 bytes, then one of three bytes.
        bits.put(6, 3);
        bits.put(15, 4);
        bits.put(2, 8);
        bits.fill(0x55, 16);
        bits.put(6, 3);
        bits.put(3, 4);
        bits.fill(0x55, 3);
        bits.header(0, Some(2), 0, true);
        bits.put(7, 16);
        bits.put(0xfff9, 16);
        bits.put(7, 3);
        let mut decoder = AlacFrameDecoder::new(config(16, 1));
        assert_eq!(decoder.decode(&bits.bytes).unwrap(), 2);
        assert_eq!(&decoder.channel(0)[..2], [7, -7]);
        // A data stream element cut off in its extended length.
        let mut bits = Bits::default();
        bits.put(4, 3);
        bits.put(0, 5);
        bits.put(255, 8);
        assert!(decoder.decode(&bits.bytes).is_err());
        // A fill element cut off in its extended count.
        let mut bits = Bits::default();
        bits.put(6, 3);
        bits.put(15, 4);
        bits.align();
        assert!(decoder.decode(&bits.bytes).is_err());
    }

    #[test]
    fn elements_with_different_sample_counts_are_errors() {
        let mut bits = Bits::default();
        bits.header(0, Some(2), 0, true);
        bits.put(1, 16);
        bits.put(2, 16);
        bits.header(0, Some(1), 0, true);
        bits.put(3, 16);
        bits.put(7, 3);
        let mut decoder = AlacFrameDecoder::new(config(16, 2));
        let error = decoder.decode(&bits.bytes).unwrap_err();
        assert!(
            error.to_string().contains("different sample counts"),
            "{error}"
        );
    }

    #[test]
    fn invalid_shift_and_prediction_width_are_errors() {
        // A shift of 24 bits, invalid at every bit depth.
        for bit_depth in [16_u8, 20, 24, 32] {
            let mut bits = Bits::default();
            bits.header(0, None, 3, false);
            let mut decoder = AlacFrameDecoder::new(config(bit_depth, 1));
            let error = decoder.decode(&bits.bytes).unwrap_err();
            assert!(error.to_string().contains("shift is invalid"), "{error}");
        }
        // A 16-bit shift of 16-bit samples.
        let mut bits = Bits::default();
        bits.header(0, None, 2, false);
        let mut decoder = AlacFrameDecoder::new(config(16, 1));
        let error = decoder.decode(&bits.bytes).unwrap_err();
        assert!(error.to_string().contains("shift is invalid"), "{error}");
        // A compressed 32-bit channel pair needs a 33-bit prediction.
        let mut bits = Bits::default();
        bits.header(1, None, 0, false);
        let mut decoder = AlacFrameDecoder::new(config(32, 2));
        let error = decoder.decode(&bits.bytes).unwrap_err();
        assert!(
            error.to_string().contains("prediction bit width"),
            "{error}"
        );
    }

    /// A compressed two-sample single channel element with no prediction
    /// (`lpc_order` 0) and a prediction-mode factor of 0, so the coding
    /// stays in its zero-run mode, followed by `residuals` and the end tag.
    fn compressed_without_prediction(residuals: &[(u64, u32)]) -> Vec<u8> {
        let mut bits = Bits::default();
        bits.header(0, Some(2), 0, false);
        bits.put(0, 8 + 8); // no mid/side mixing
        bits.put(0, 4); // mode
        bits.put(0, 4); // shift
        bits.put(0, 3); // prediction factor
        bits.put(0, 5); // LPC order
        for &(value, width) in residuals {
            bits.put(value, width);
        }
        bits.put(7, 3);
        bits.bytes
    }

    #[test]
    fn decodes_a_short_zero_run_without_prediction() {
        let frame = compressed_without_prediction(&[
            // 4 with k = 1: the sample 2.
            (0b11110, 5),
            // A zero run of 0 samples with k = 4, which toggles the next
            // sample's sign bit.
            (0b0000, 4),
            // 2 with k = 1, plus the toggle: 3, the sample -2.
            (0b110, 3),
        ]);
        let mut decoder = AlacFrameDecoder::new(config(16, 1));
        assert_eq!(decoder.decode(&frame).unwrap(), 2);
        // Without prediction the residuals are the samples.
        assert_eq!(&decoder.channel(0)[..2], [2, -2]);
        // An escaped zero run of 0xffff samples leaves the sign alone and
        // zeroes the rest of the element.
        let frame = compressed_without_prediction(&[(0b11110, 5), (0x1ff, 9), (0xffff, 16)]);
        assert_eq!(decoder.decode(&frame).unwrap(), 2);
        assert_eq!(&decoder.channel(0)[..2], [2, 0]);
    }

    #[test]
    fn a_zero_rice_parameter_limit_codes_only_zeros() {
        // With `kb` 0 every rice code is 0, the zero run included, so the
        // second sample is the toggled sign bit alone.
        let frame = compressed_without_prediction(&[(0, 1), (0, 1), (0, 1)]);
        let mut decoder = AlacFrameDecoder::new(config_with_kb(16, 1, 0));
        assert_eq!(decoder.decode(&frame).unwrap(), 2);
        assert_eq!(&decoder.channel(0)[..2], [0, -1]);
    }
}
