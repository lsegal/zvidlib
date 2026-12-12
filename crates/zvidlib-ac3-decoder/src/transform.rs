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
fn window() -> &'static [f32; 256] {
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

/// Cosine kernel of the half IMDCT of `n` coefficients: `n` rows of `n`.
struct Kernel {
    n: usize,
    cosines: Vec<f32>,
}

impl Kernel {
    fn new(n: usize) -> Self {
        let mut cosines = Vec::with_capacity(n * n);
        for output in 0..n {
            let t = (output + n / 2) as f64 + 0.5 + n as f64 / 2.0;
            for k in 0..n {
                cosines.push((PI / n as f64 * t * (k as f64 + 0.5)).cos() as f32);
            }
        }
        Self { n, cosines }
    }

    /// The middle `n` samples of the `2n`-sample IMDCT of `input`.
    fn half_imdct(&self, input: &[f32], output: &mut [f32]) {
        for (row, sample) in self.cosines.chunks_exact(self.n).zip(output.iter_mut()) {
            *sample = row.iter().zip(input).map(|(c, x)| c * x).sum();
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
            short_kernel().half_imdct(&even, &mut half[..128]);
            self.overlap(&half[..128], output);
            short_kernel().half_imdct(&odd, &mut self.delay);
        } else {
            long_kernel().half_imdct(coefficients, &mut half);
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
