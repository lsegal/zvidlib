//! The ALAC frame encoder: element layout, stereo decorrelation, prediction
//! choice and the verbatim fallback.
//!
//! A frame codes its channels as a sequence of single channel and channel
//! pair elements, in the order Apple's reference encoder uses for each
//! channel count, and ends with an end element. Each element is compressed
//! (adaptive LPC and Rice coding, with mid/side mixing for a pair) unless
//! storing its samples verbatim is no larger.

mod bits;
mod lpc;
mod rice;

use bits::BitWriter;
use lpc::Prediction;
use zvidlib_container::alac::AlacConfig;

/// Samples per channel in every frame but the last: Apple's default.
pub const FRAME_LENGTH: u32 = 4096;

/// The prediction orders the encoder tries for each channel, the first only
/// for frames too short for the rest.
const ORDERS: [usize; 7] = [1, 2, 4, 8, 12, 16, 24];
const MAX_ORDER: usize = 24;

const ELEMENT_SCE: u32 = 0;
const ELEMENT_CPE: u32 = 1;
const ELEMENT_END: u32 = 7;

/// The element types each channel count is coded with, Apple's channel maps
/// (an LFE channel is a single channel element too).
const ELEMENTS: [&[u32]; 8] = [
    &[ELEMENT_SCE],
    &[ELEMENT_CPE],
    &[ELEMENT_SCE, ELEMENT_CPE],
    &[ELEMENT_SCE, ELEMENT_CPE, ELEMENT_SCE],
    &[ELEMENT_SCE, ELEMENT_CPE, ELEMENT_CPE],
    &[ELEMENT_SCE, ELEMENT_CPE, ELEMENT_CPE, ELEMENT_SCE],
    &[
        ELEMENT_SCE,
        ELEMENT_CPE,
        ELEMENT_CPE,
        ELEMENT_SCE,
        ELEMENT_SCE,
    ],
    &[
        ELEMENT_SCE,
        ELEMENT_CPE,
        ELEMENT_CPE,
        ELEMENT_CPE,
        ELEMENT_SCE,
    ],
];

/// Which input channel each coded channel, in element order, is: the
/// inverse of the order zvidlib's and FFmpeg's ALAC decoders output (`L R C
/// LFE Ls Rs` for 5.1, with a 6.1 stream's back center and a 7.1 stream's
/// front left and right of center after them).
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

/// The Core Audio channel layout tag the cookie's `chan` names for each
/// channel count above two: MPEG 3.0 B, 4.0 B, 5.0 D, 5.1 D, AAC 6.1 and
/// MPEG 7.1 B, the layouts Apple's encoder writes.
const CHANNEL_LAYOUT_TAGS: [u32; 8] = [
    0,
    0,
    (113 << 16) | 3,
    (116 << 16) | 4,
    (120 << 16) | 5,
    (124 << 16) | 6,
    (142 << 16) | 7,
    (127 << 16) | 8,
];

/// The longest run of zeros the cookie declares: Apple's default.
const MAX_RUN: u16 = 255;
/// An element header's bits, a partial frame's sample count included.
const ELEMENT_HEADER_BITS: u64 = 3 + 4 + 12 + 1 + 2 + 1 + 32;

/// Encodes interleaved integer PCM into ALAC frames.
pub struct AlacFrameEncoder {
    channels: u8,
    bit_depth: u8,
    config: AlacConfig,
}

impl AlacFrameEncoder {
    /// An encoder for `channels` channels of `bit_depth`-bit samples, 16 or
    /// 24, at `sample_rate`.
    pub fn new(sample_rate: u32, channels: u16, bit_depth: u8) -> Result<Self, String> {
        let channels = u8::try_from(channels)
            .ok()
            .filter(|channels| (1..=8).contains(channels))
            .ok_or("ALAC encodes one to eight channels")?;
        if !matches!(bit_depth, 16 | 24) {
            return Err("the ALAC encoder writes 16- or 24-bit samples".into());
        }
        if sample_rate == 0 {
            return Err("an ALAC sample rate must be nonzero".into());
        }
        let elements = ELEMENTS[usize::from(channels) - 1].len() as u64;
        let max_frame_bits = elements * ELEMENT_HEADER_BITS
            + u64::from(FRAME_LENGTH) * u64::from(channels) * u64::from(bit_depth)
            + 3;
        let mut cookie = Vec::with_capacity(48);
        cookie.extend_from_slice(&FRAME_LENGTH.to_be_bytes());
        cookie.extend_from_slice(&[
            0,
            bit_depth,
            rice::HISTORY_MULTIPLIER as u8,
            rice::INITIAL_HISTORY as u8,
            rice::PARAMETER_LIMIT as u8,
            channels,
        ]);
        cookie.extend_from_slice(&MAX_RUN.to_be_bytes());
        cookie.extend_from_slice(&(max_frame_bits.div_ceil(8) as u32).to_be_bytes());
        // The average bit rate is unknown until the stream ends.
        cookie.extend_from_slice(&0_u32.to_be_bytes());
        cookie.extend_from_slice(&sample_rate.to_be_bytes());
        if channels > 2 {
            cookie.extend_from_slice(&24_u32.to_be_bytes());
            cookie.extend_from_slice(b"chan");
            cookie.extend_from_slice(&0_u32.to_be_bytes());
            cookie.extend_from_slice(&CHANNEL_LAYOUT_TAGS[usize::from(channels) - 1].to_be_bytes());
            // No channel bitmap and no channel descriptions.
            cookie.extend_from_slice(&[0; 8]);
        }
        let config = AlacConfig::from_magic_cookie(&cookie).map_err(|error| error.to_string())?;
        Ok(Self {
            channels,
            bit_depth,
            config,
        })
    }

    /// The stream's magic cookie.
    pub fn config(&self) -> &AlacConfig {
        &self.config
    }

    /// Encodes one frame of one to [`FRAME_LENGTH`] interleaved samples per
    /// channel, each within the encoder's bit depth, in the decoders' output
    /// channel order.
    pub fn encode(&self, interleaved: &[i32]) -> Vec<u8> {
        let channels = usize::from(self.channels);
        let length = interleaved.len() / channels;
        assert!(
            length > 0 && length <= FRAME_LENGTH as usize && length * channels == interleaved.len(),
            "an ALAC frame holds 1 to {FRAME_LENGTH} whole samples per channel"
        );
        let planes: Vec<Vec<i32>> = (0..channels)
            .map(|channel| {
                interleaved
                    .iter()
                    .skip(channel)
                    .step_by(channels)
                    .copied()
                    .collect()
            })
            .collect();
        let offsets = CHANNEL_OFFSETS[channels - 1];
        let mut bits = BitWriter::with_capacity(interleaved.len() * 2 + 16);
        let mut next = 0;
        for (instance, &element) in ELEMENTS[channels - 1].iter().enumerate() {
            let width = if element == ELEMENT_CPE { 2 } else { 1 };
            let element_planes: Vec<&[i32]> = offsets[next..next + width]
                .iter()
                .map(|&channel| planes[channel].as_slice())
                .collect();
            self.encode_element(&mut bits, element, instance as u32, &element_planes);
            next += width;
        }
        bits.write(ELEMENT_END, 3);
        bits.align();
        bits.into_bytes()
    }

    fn encode_element(&self, bits: &mut BitWriter, element: u32, instance: u32, planes: &[&[i32]]) {
        let length = planes[0].len();
        let bit_depth = u32::from(self.bit_depth);
        // Apple's encoder sends a 24-bit sample's low byte uncoded and
        // predicts the rest, which keeps loud audio's prediction within the
        // decoder's 32-bit arithmetic; quiet audio predicts better whole.
        let (shift, compressed) = if self.bit_depth == 24 {
            let shifted = compress(planes, bit_depth, 8);
            let whole = compress(planes, bit_depth, 0);
            if whole.bit_len() < shifted.bit_len() {
                (0, whole)
            } else {
                (8, shifted)
            }
        } else {
            (0, compress(planes, bit_depth, 0))
        };
        let verbatim_bits = (length * planes.len()) as u64 * u64::from(bit_depth);
        let uncompressed = compressed.bit_len() >= verbatim_bits;
        bits.write(element, 3);
        bits.write(instance, 4);
        bits.write(0, 12);
        let partial = length < FRAME_LENGTH as usize;
        bits.write(u32::from(partial), 1);
        bits.write(if uncompressed { 0 } else { shift / 8 }, 2);
        bits.write(u32::from(uncompressed), 1);
        if partial {
            bits.write(length as u32, 32);
        }
        if uncompressed {
            for i in 0..length {
                for plane in planes {
                    bits.write_signed(plane[i], bit_depth);
                }
            }
        } else {
            bits.append(&compressed);
        }
    }
}

/// The mid/side mixing a channel pair is coded with: the decoder takes
/// `(u, v)` back to `L = u + v - (v * weight >> shift)` and `R = L - v`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mixing {
    shift: u32,
    weight: i32,
}

/// Left and right coded as they are.
const INDEPENDENT: Mixing = Mixing {
    shift: 0,
    weight: 0,
};
/// `u = L`, `v = L - R`.
const LEFT_SIDE: Mixing = Mixing {
    shift: 0,
    weight: 1,
};
/// `u = R + (L - R) / 2`, the mid channel, and `v = L - R`.
const MID_SIDE: Mixing = Mixing {
    shift: 1,
    weight: 1,
};

/// Chooses a pair's mixing from second differences, the cheap estimate of
/// each candidate's prediction error.
fn choose_mixing(left: &[i32], right: &[i32]) -> Mixing {
    let (mut l, mut r, mut mid, mut side) = (0_u64, 0_u64, 0_u64, 0_u64);
    for i in 2..left.len() {
        let lt = i64::from(left[i]) - 2 * i64::from(left[i - 1]) + i64::from(left[i - 2]);
        let rt = i64::from(right[i]) - 2 * i64::from(right[i - 1]) + i64::from(right[i - 2]);
        l += lt.unsigned_abs();
        r += rt.unsigned_abs();
        mid += ((lt + rt) >> 1).unsigned_abs();
        side += (lt - rt).unsigned_abs();
    }
    [
        (l + r, INDEPENDENT),
        (l + side, LEFT_SIDE),
        (mid + side, MID_SIDE),
    ]
    .into_iter()
    .min_by_key(|&(score, _)| score)
    .map_or(INDEPENDENT, |(_, mixing)| mixing)
}

fn mix(left: &[i32], right: &[i32], mixing: Mixing) -> (Vec<i32>, Vec<i32>) {
    if mixing.weight == 0 {
        return (left.to_vec(), right.to_vec());
    }
    left.iter()
        .zip(right)
        .map(|(&l, &r)| {
            let v = l - r;
            (r + ((v * mixing.weight) >> mixing.shift), v)
        })
        .unzip()
}

/// The best prediction for one channel: the order whose coefficients and
/// residuals take the fewest bits, or no prediction at all.
fn best_prediction(samples: &[i32], sample_bits: u32) -> (Prediction, BitWriter) {
    let code = |prediction: Prediction| {
        let mut residuals = BitWriter::with_capacity(samples.len());
        rice::write_residuals(&mut residuals, &prediction.residuals, sample_bits);
        let cost = residuals.bit_len() + 16 * prediction.coefficients.len() as u64;
        (cost, prediction, residuals)
    };
    let mut best = code(Prediction {
        shift: 0,
        coefficients: Vec::new(),
        residuals: samples.to_vec(),
    });
    let max_order = MAX_ORDER.min(samples.len().saturating_sub(1));
    let sets = lpc::lpc_coefficients(samples, max_order);
    for order in ORDERS {
        let Some(lpc) = sets.get(order - 1) else {
            break;
        };
        let (shift, coefficients) = lpc::quantize(lpc);
        let Some(prediction) = lpc::predict(samples, &coefficients, shift, sample_bits) else {
            continue;
        };
        let candidate = code(prediction);
        if candidate.0 < best.0 {
            best = candidate;
        }
    }
    (best.1, best.2)
}

/// A compressed element's body: the mixing, each channel's subframe header,
/// the uncoded low bits and each channel's residuals.
fn compress(planes: &[&[i32]], bit_depth: u32, shift: u32) -> BitWriter {
    let length = planes[0].len();
    let high: Vec<Vec<i32>> = planes
        .iter()
        .map(|plane| plane.iter().map(|&sample| sample >> shift).collect())
        .collect();
    let pair = planes.len() == 2;
    let sample_bits = bit_depth - shift + u32::from(pair);
    let (mixing, coded) = if pair {
        let mixing = choose_mixing(&high[0], &high[1]);
        let (u, v) = mix(&high[0], &high[1], mixing);
        (mixing, vec![u, v])
    } else {
        (INDEPENDENT, high)
    };
    let mut bits = BitWriter::with_capacity(length * planes.len() * 2 + 16);
    bits.write(mixing.shift, 8);
    bits.write_signed(mixing.weight, 8);
    let predictions: Vec<(Prediction, BitWriter)> = coded
        .iter()
        .map(|channel| best_prediction(channel, sample_bits))
        .collect();
    for (prediction, _) in &predictions {
        // Prediction mode 0, the coefficient shift, the history modifier and
        // the order, then the coefficients, lag one first.
        bits.write(0, 4);
        bits.write(prediction.shift, 4);
        bits.write(rice::HISTORY_MODIFIER, 3);
        bits.write(prediction.coefficients.len() as u32, 5);
        for &coefficient in &prediction.coefficients {
            bits.write_signed(i32::from(coefficient), 16);
        }
    }
    if shift > 0 {
        let mask = (1 << shift) - 1;
        for i in 0..length {
            for plane in planes {
                bits.write((plane[i] & mask) as u32, shift);
            }
        }
    }
    for (_, residuals) in &predictions {
        bits.append(residuals);
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixing_inverts_as_the_decoder_mixes_back() {
        let left = [100, -32_768, 32_767, 7, 0];
        let right = [-100, 32_767, -32_768, 7, 1];
        for mixing in [INDEPENDENT, LEFT_SIDE, MID_SIDE] {
            let (u, v) = mix(&left, &right, mixing);
            for i in 0..left.len() {
                let (l, r) = if mixing.weight == 0 {
                    (u[i], v[i])
                } else {
                    let l = u[i] + v[i] - ((v[i] * mixing.weight) >> mixing.shift);
                    (l, l - v[i])
                };
                assert_eq!((l, r), (left[i], right[i]), "{mixing:?}");
            }
        }
    }

    #[test]
    fn chooses_mixing_for_correlated_channels() {
        let left: Vec<i32> = (0..256).map(|i| ((i * i * 37) % 2001) - 1000).collect();
        assert_eq!(choose_mixing(&left, &left), LEFT_SIDE);
        let right: Vec<i32> = (0..256).map(|i| ((i * i * 53) % 1777) - 888).collect();
        assert_eq!(choose_mixing(&left, &right), INDEPENDENT);
    }

    #[test]
    fn writes_the_magic_cookie() {
        let stereo = AlacFrameEncoder::new(44_100, 2, 16).unwrap();
        let config = stereo.config();
        assert_eq!(config.frame_length, FRAME_LENGTH);
        assert_eq!((config.bit_depth, config.channels), (16, 2));
        assert_eq!((config.pb, config.mb, config.kb), (40, 10, 14));
        assert_eq!(config.max_run, 255);
        assert_eq!(config.sample_rate, 44_100);
        assert_eq!(config.channel_layout_tag, None);
        assert_eq!(config.max_frame_bytes, (55 + 4096 * 32 + 3_u32).div_ceil(8));
        let surround = AlacFrameEncoder::new(48_000, 6, 24).unwrap();
        assert_eq!(surround.config().channel_layout_tag, Some(0x007c_0006));
        assert_eq!(surround.config().magic_cookie().len(), 48);
    }

    #[test]
    fn refuses_unsupported_formats() {
        assert!(AlacFrameEncoder::new(44_100, 0, 16).is_err());
        assert!(AlacFrameEncoder::new(44_100, 9, 16).is_err());
        assert!(AlacFrameEncoder::new(44_100, 2, 20).is_err());
        assert!(AlacFrameEncoder::new(0, 2, 16).is_err());
    }

    #[test]
    fn noise_falls_back_to_verbatim_elements() {
        let encoder = AlacFrameEncoder::new(44_100, 1, 16).unwrap();
        let mut state = 0x1234_5678_u32;
        let noise: Vec<i32> = (0..4096)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 16) as i16 as i32
            })
            .collect();
        let frame = encoder.encode(&noise);
        // A single channel element, not partial, uncompressed.
        assert_eq!(frame[0] >> 5, ELEMENT_SCE as u8);
        assert_eq!(frame[2] & 0b0001_1110, 0b0000_0010);
        assert_eq!(frame.len(), (23 + 4096 * 16 + 3_usize).div_ceil(8));
    }

    #[test]
    fn silence_compresses_to_a_few_bytes() {
        let encoder = AlacFrameEncoder::new(48_000, 8, 24).unwrap();
        let frame = encoder.encode(&vec![0; 4096 * 8]);
        assert!(frame.len() < 96, "{}", frame.len());
        let partial = encoder.encode(&vec![0; 8 * 3]);
        // The first element is a partial single channel element.
        assert_eq!(partial[2] & 0b1_0000, 0b1_0000);
    }
}
