//! The analysis filter bank and transient detector (A/52 sections 7.9 and
//! 8.2.2).
//!
//! The forward transform is the transpose of the decoder's synthesis: the
//! decoder's inverse transform, windowing and overlap-add map a block's 256
//! coefficients onto 512 output samples, and with the KBD window those
//! synthesis vectors are orthogonal across overlapping blocks, long or
//! short. So the coefficients that reconstruct a signal are its inner
//! products with those vectors, divided by their squared length. Building the
//! analysis from the decoder's own window and kernel this way makes the
//! encoder and the decoder in this workspace agree exactly on polarity,
//! scale and the phase of the short transforms.

use std::f64::consts::PI;
use std::sync::OnceLock;

use zvidlib_ac3_decoder::shared::window;

/// Samples per audio block, and coefficients per block.
pub(crate) const BLOCK: usize = 256;
/// Samples one block's transform window spans.
pub(crate) const WINDOW: usize = 2 * BLOCK;

/// The kernel of the decoder's half inverse transform of `n` coefficients:
/// `kernel[o * n + k] = -cos(pi / n * (o + n + 1/2) * (k + 1/2))`, so the
/// `n` samples it outputs are `kernel * coefficients`.
struct Kernel {
    n: usize,
    values: Vec<f32>,
}

impl Kernel {
    fn new(n: usize) -> Self {
        let mut values = Vec::with_capacity(n * n);
        for o in 0..n {
            for k in 0..n {
                let angle = PI / n as f64 * (o as f64 + n as f64 + 0.5) * (k as f64 + 0.5);
                values.push(-angle.cos() as f32);
            }
        }
        Self { n, values }
    }

    /// `output = kernel^T * input / (n / 2)`: the coefficients whose half
    /// inverse transform is closest to `input`. Every column of the kernel
    /// has squared length `n / 2`.
    fn analyze(&self, input: &[f32], output: &mut [f32]) {
        let n = self.n;
        output[..n].fill(0.0);
        for (o, &sample) in input[..n].iter().enumerate() {
            if sample == 0.0 {
                continue;
            }
            let row = &self.values[o * n..(o + 1) * n];
            for (out, &value) in output[..n].iter_mut().zip(row) {
                *out += value * sample;
            }
        }
        let scale = 2.0 / n as f32;
        for value in &mut output[..n] {
            *value *= scale;
        }
    }
}

fn long_kernel() -> &'static Kernel {
    static KERNEL: OnceLock<Kernel> = OnceLock::new();
    KERNEL.get_or_init(|| Kernel::new(256))
}

fn short_kernel() -> &'static Kernel {
    static KERNEL: OnceLock<Kernel> = OnceLock::new();
    KERNEL.get_or_init(|| Kernel::new(128))
}

/// Transforms one block's 512 input samples, the 256 it decodes to and the
/// 256 after them, into the 256 coefficients the decoder's inverse
/// transform takes, before its `2^-22` scale: a decoder that reads
/// `coefficients[k] / 2` as mantissa times `2^-exponent` reconstructs the
/// input.
pub(crate) fn forward(samples: &[f32], short: bool, coefficients: &mut [f32; BLOCK]) {
    let window = window();
    // The transpose of the decoder's overlap: the head of the half
    // transform feeds the first 256 samples and its tail the next 256.
    let mut head = [0.0_f32; 128];
    let mut tail = [0.0_f32; 128];
    for i in 0..128 {
        head[127 - i] = -samples[i] * window[i] + samples[255 - i] * window[255 - i];
        tail[i] = samples[256 + i] * window[255 - i] + samples[511 - i] * window[i];
    }
    if short {
        let mut even = [0.0_f32; 128];
        let mut odd = [0.0_f32; 128];
        short_kernel().analyze(&head, &mut even);
        short_kernel().analyze(&tail, &mut odd);
        for i in 0..128 {
            coefficients[2 * i] = even[i];
            coefficients[2 * i + 1] = odd[i];
        }
    } else {
        let mut half = [0.0_f32; BLOCK];
        half[..128].copy_from_slice(&head);
        half[128..].copy_from_slice(&tail);
        long_kernel().analyze(&half, coefficients);
    }
}

/// The silence threshold below which a block is never switched: 100 in
/// 16-bit units.
const SILENCE: f32 = 100.0 / 32_768.0;
/// The level 1, 2 and 3 thresholds: a segment whose peak is this fraction
/// of the next one's or less precedes a transient.
const THRESHOLDS: [f32; 3] = [0.1, 0.075, 0.05];

/// One channel's transient detector: a high-pass filter and the peaks of
/// the previous block's last segment at each level.
#[derive(Clone)]
pub(crate) struct TransientDetector {
    filter: Biquad,
    previous: [f32; 3],
}

impl TransientDetector {
    /// A detector whose high-pass filter cuts at 8 kHz.
    pub(crate) fn new(sample_rate: u32) -> Self {
        Self {
            filter: Biquad::high_pass(8_000.0, sample_rate as f32),
            previous: [0.0; 3],
        }
    }

    /// Reads the next 256 samples, in order, and says whether a transient
    /// begins in them: A/52 section 8.2.2's hierarchical peak comparison over
    /// one 256-sample segment, two of 128 and four of 64.
    pub(crate) fn detect(&mut self, samples: &[f32]) -> bool {
        let mut filtered = [0.0_f32; BLOCK];
        for (out, &sample) in filtered.iter_mut().zip(samples) {
            *out = self.filter.process(sample);
        }
        let mut transient = false;
        let mut overall = 0.0_f32;
        for (level, threshold) in THRESHOLDS.iter().enumerate() {
            let segments = 1 << level;
            let length = BLOCK / segments;
            let mut previous = self.previous[level];
            for segment in filtered.chunks(length) {
                let peak = segment.iter().fold(0.0_f32, |peak, x| peak.max(x.abs()));
                if level == 0 {
                    overall = peak;
                }
                if peak * threshold > previous {
                    transient = true;
                }
                previous = peak;
            }
            self.previous[level] = previous;
        }
        transient && overall > SILENCE
    }
}

/// A second-order IIR section in direct form I.
#[derive(Clone)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    x: [f32; 2],
    y: [f32; 2],
}

impl Biquad {
    /// A Butterworth high-pass at `cutoff` Hz by the bilinear transform.
    fn high_pass(cutoff: f32, sample_rate: f32) -> Self {
        let k = (std::f32::consts::PI * cutoff / sample_rate).tan();
        let q = std::f32::consts::FRAC_1_SQRT_2;
        let norm = 1.0 / (1.0 + k / q + k * k);
        Self {
            b: [norm, -2.0 * norm, norm],
            a: [2.0 * (k * k - 1.0) * norm, (1.0 - k / q + k * k) * norm],
            x: [0.0; 2],
            y: [0.0; 2],
        }
    }

    fn process(&mut self, input: f32) -> f32 {
        let output = self.b[0] * input + self.b[1] * self.x[0] + self.b[2] * self.x[1]
            - self.a[0] * self.y[0]
            - self.a[1] * self.y[1];
        self.x = [input, self.x[0]];
        self.y = [output, self.y[0]];
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_columns_have_squared_length_half_n() {
        for n in [128, 256] {
            let kernel = Kernel::new(n);
            for k in [0, 1, n / 3, n - 1] {
                let length: f64 = (0..n)
                    .map(|o| f64::from(kernel.values[o * n + k]).powi(2))
                    .sum();
                assert!((length - n as f64 / 2.0).abs() < 1e-3, "n={n} k={k}");
            }
        }
    }

    #[test]
    fn detector_flags_a_click_after_silence_but_not_a_steady_tone() {
        let mut detector = TransientDetector::new(48_000);
        let tone: Vec<f32> = (0..BLOCK * 8)
            .map(|i| 0.5 * (i as f32 * 0.9).sin())
            .collect();
        // The first block, the tone's onset, may switch; none after it.
        let flagged = tone
            .chunks(BLOCK)
            .map(|block| detector.detect(block))
            .skip(1)
            .filter(|&transient| transient)
            .count();
        assert_eq!(flagged, 0, "a steady tone switched {flagged} blocks");

        let mut detector = TransientDetector::new(48_000);
        let mut click = vec![0.0_f32; BLOCK * 2];
        click[BLOCK + 100] = 0.9;
        assert!(!detector.detect(&click[..BLOCK]));
        assert!(detector.detect(&click[BLOCK..]));
    }
}
