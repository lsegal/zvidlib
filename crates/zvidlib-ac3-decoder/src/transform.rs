//! The inverse transform, windowing and overlap-add (A/52 section 7.9).
//!
//! Each block's 256 coefficients go through one 512-point IMDCT, or, when
//! the block is switched to short transforms, two 256-point IMDCTs of the
//! even and odd coefficients. Only the middle half of an IMDCT's output is
//! computed: the other half mirrors it, and the window-and-overlap step reads
//! it back by symmetry.

use std::f64::consts::PI;
use std::sync::OnceLock;

/// The KBD window with alpha 5 (A/52 Table 7.33): the rising first half of
/// the 512-sample window.
pub fn window() -> &'static [f32; 256] {
    static WINDOW: OnceLock<[f32; 256]> = OnceLock::new();
    WINDOW.get_or_init(|| {
        const N: usize = 256;
        let alpha = 5.0_f64;
        let alpha2 = 4.0 * (alpha * PI / N as f64).powi(2);
        let mut kernel = [0.0_f64; N / 2 + 1];
        let mut scale = 0.0;
        for (i, value) in kernel.iter_mut().enumerate() {
            *value = bessel_i0((i as f64 * (N - i) as f64 * alpha2).sqrt());
            scale += *value * if i != 0 && i < N / 2 { 2.0 } else { 1.0 };
        }
        let scale = 1.0 / (scale + 1.0);
        let mut window = [0.0_f32; N];
        let mut sum = 0.0;
        for (i, value) in window.iter_mut().enumerate() {
            sum += kernel[if i <= N / 2 { i } else { N - i }];
            *value = (sum * scale).sqrt() as f32;
        }
        window
    })
}

/// The zeroth-order modified Bessel function of the first kind.
fn bessel_i0(x: f64) -> f64 {
    let quarter_square = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..64 {
        term *= quarter_square / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// The half IMDCT of `n` coefficients through an `n / 2`-point complex FFT.
///
/// Its output is the middle `n` samples of the `2n`-sample IMDCT
/// `y[m] = -sum(X[k] * cos(pi / n * (m + 1/2 + n/2) * (k + 1/2)))`, the
/// sign that makes the windowed overlap come out with the encoder's
/// polarity. Those samples are the DCT-IV of the coefficients in reverse
/// order, and the DCT-IV is computed from an FFT of half its length with
/// pre- and post-twiddles.
struct HalfImdct {
    n: usize,
    /// `exp(-i * pi * (j + 1/4) / n)`, applied before the FFT.
    pre: Vec<(f32, f32)>,
    /// `exp(-i * pi * j / n)`, applied after it.
    post: Vec<(f32, f32)>,
    /// FFT twiddles `exp(-i * 2pi * j / (n / 2))` for half the FFT length.
    roots: Vec<(f32, f32)>,
    bit_reverse: Vec<usize>,
}

impl HalfImdct {
    fn new(n: usize) -> Self {
        let fft_len = n / 2;
        let unit = |angle: f64| (angle.cos() as f32, angle.sin() as f32);
        let bits = fft_len.trailing_zeros();
        Self {
            n,
            pre: (0..fft_len)
                .map(|j| unit(-PI * (j as f64 + 0.25) / n as f64))
                .collect(),
            post: (0..fft_len)
                .map(|j| unit(-PI * j as f64 / n as f64))
                .collect(),
            roots: (0..fft_len / 2)
                .map(|j| unit(-2.0 * PI * j as f64 / fft_len as f64))
                .collect(),
            bit_reverse: (0..fft_len)
                .map(|i| i.reverse_bits() >> (usize::BITS - bits))
                .collect(),
        }
    }

    /// Writes the half IMDCT of `input` (`n` coefficients) to `output` (`n`
    /// samples).
    fn transform(&self, input: &[f32], output: &mut [f32]) {
        let n = self.n;
        let fft_len = n / 2;
        let mut z = [(0.0_f32, 0.0_f32); 128];
        let z = &mut z[..fft_len];

        // Pair even coefficients with mirrored odd ones, twiddle, and store
        // in bit-reversed order.
        for j in 0..fft_len {
            let (re, im) = (input[2 * j], input[n - 1 - 2 * j]);
            let (c, s) = self.pre[j];
            z[self.bit_reverse[j]] = (re * c - im * s, re * s + im * c);
        }

        let mut size = 2;
        while size <= fft_len {
            let half = size / 2;
            let stride = fft_len / size;
            for block in (0..fft_len).step_by(size) {
                for j in 0..half {
                    let (wr, wi) = self.roots[j * stride];
                    let (br, bi) = z[block + j + half];
                    let t = (br * wr - bi * wi, br * wi + bi * wr);
                    let a = z[block + j];
                    z[block + j] = (a.0 + t.0, a.1 + t.1);
                    z[block + j + half] = (a.0 - t.0, a.1 - t.1);
                }
            }
            size *= 2;
        }

        // The DCT-IV's even outputs are the real parts and its odd outputs,
        // from the top, the negated imaginary parts; the half IMDCT is the
        // DCT-IV reversed.
        for (k, &(re, im)) in z.iter().enumerate() {
            let (c, s) = self.post[k];
            output[n - 1 - 2 * k] = re * c - im * s;
            output[2 * k] = -(re * s + im * c);
        }
    }
}

fn long_transform() -> &'static HalfImdct {
    static TRANSFORM: OnceLock<HalfImdct> = OnceLock::new();
    TRANSFORM.get_or_init(|| HalfImdct::new(256))
}

fn short_transform() -> &'static HalfImdct {
    static TRANSFORM: OnceLock<HalfImdct> = OnceLock::new();
    TRANSFORM.get_or_init(|| HalfImdct::new(128))
}

/// One channel's inverse transform state: the windowed tail of the previous
/// block, which the next block's head overlaps.
#[derive(Clone)]
pub(crate) struct ChannelTransform {
    delay: [f32; 128],
}

impl ChannelTransform {
    pub(crate) fn new() -> Self {
        Self { delay: [0.0; 128] }
    }

    pub(crate) fn reset(&mut self) {
        self.delay = [0.0; 128];
    }

    /// Transforms one block's 256 coefficients into 256 output samples.
    pub(crate) fn block(&mut self, coefficients: &[f32; 256], short: bool, output: &mut [f32]) {
        let mut half = [0.0_f32; 256];
        if short {
            let mut even = [0.0_f32; 128];
            let mut odd = [0.0_f32; 128];
            for i in 0..128 {
                even[i] = coefficients[2 * i];
                odd[i] = coefficients[2 * i + 1];
            }
            short_transform().transform(&even, &mut half[..128]);
            self.overlap(&half[..128], output);
            short_transform().transform(&odd, &mut self.delay);
        } else {
            long_transform().transform(coefficients, &mut half);
            self.overlap(&half[..128], output);
            self.delay.copy_from_slice(&half[128..]);
        }
    }

    /// Windows the stored tail and the new head and overlaps them into 256
    /// output samples.
    fn overlap(&self, head: &[f32], output: &mut [f32]) {
        let window = window();
        for i in 0..128 {
            let previous = self.delay[i];
            let current = head[127 - i];
            let rising = window[i];
            let falling = window[255 - i];
            output[i] = previous * falling - current * rising;
            output[255 - i] = previous * rising + current * falling;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The middle `n` samples of the `2n`-sample IMDCT, summed directly.
    fn direct_half_imdct(input: &[f32]) -> Vec<f32> {
        let n = input.len();
        (0..n)
            .map(|output| {
                let t = (output + n / 2) as f64 + 0.5 + n as f64 / 2.0;
                -input
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| f64::from(x) * (PI / n as f64 * t * (k as f64 + 0.5)).cos())
                    .sum::<f64>() as f32
            })
            .collect()
    }

    #[test]
    fn fast_half_imdct_matches_the_direct_sum() {
        for n in [128, 256] {
            let transform = HalfImdct::new(n);
            let mut seed = 0x1234_5678_u32;
            let input: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
                })
                .collect();
            let mut fast = vec![0.0; n];
            transform.transform(&input, &mut fast);
            let direct = direct_half_imdct(&input);
            for (index, (a, b)) in fast.iter().zip(&direct).enumerate() {
                assert!(
                    (a - b).abs() < 1e-3,
                    "n={n} sample {index}: fast {a} direct {b}"
                );
            }
        }
    }
}
