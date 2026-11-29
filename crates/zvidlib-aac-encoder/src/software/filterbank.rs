//! The AAC-LC analysis filter bank: sine windows, the four window sequences,
//! and a forward MDCT computed through a quarter-length complex FFT.
//!
//! The MDCT is the one ISO/IEC 14496-3 defines (subpart 4, 4.6.11), scaled so
//! that the specification's inverse transform, windowing and overlap-add give
//! back the input exactly:
//! `X[k] = 2 * sum(z[n] * cos(2 * pi / N * (n + n0) * (k + 1/2)))` with
//! `n0 = (N / 2 + 1) / 2`.

use std::f64::consts::PI;

/// The four AAC window sequences, numbered as `window_sequence` codes them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WindowSequence {
    OnlyLong = 0,
    LongStart = 1,
    EightShort = 2,
    LongStop = 3,
}

impl WindowSequence {
    /// Whether the block's right half overlaps a short window, so the next
    /// block has to start with one.
    pub(super) fn ends_short(self) -> bool {
        matches!(self, Self::LongStart | Self::EightShort)
    }

    /// The sequence for a block, given the previous block's, whether this
    /// block holds a transient, and whether the next one does.
    pub(super) fn choose(previous: Self, short: bool, next_short: bool) -> Self {
        if short || (previous.ends_short() && next_short) {
            // A block between two short ones cannot both stop and start a
            // short run, so it stays short itself.
            Self::EightShort
        } else if previous.ends_short() {
            Self::LongStop
        } else if next_short {
            Self::LongStart
        } else {
            Self::OnlyLong
        }
    }
}

/// Long frame length: 1024 coefficients from 2048 windowed samples.
pub(super) const LONG: usize = 1024;
/// Short window length: 128 coefficients from 256 windowed samples.
pub(super) const SHORT: usize = 128;
/// Where the first of the eight short windows starts inside a 2048-sample
/// block (and where a start window's flat top ends).
const SHORT_OFFSET: usize = (LONG - SHORT) / 2;

/// One MDCT size: `n` windowed input samples to `n / 2` coefficients.
struct Mdct {
    n: usize,
    /// Pre-twiddles `exp(-i * pi * (4j + 1) / (4M))`, `M = n / 2`.
    pre: Vec<(f64, f64)>,
    /// Post-twiddles `exp(-i * pi * k / M)`.
    post: Vec<(f64, f64)>,
    fft: Fft,
}

impl Mdct {
    fn new(n: usize) -> Self {
        let m = n / 2;
        let quarter = n / 4;
        let pre = (0..quarter)
            .map(|j| {
                let angle = -PI * (4 * j + 1) as f64 / (4 * m) as f64;
                (angle.cos(), angle.sin())
            })
            .collect();
        let post = (0..quarter)
            .map(|k| {
                let angle = -PI * k as f64 / m as f64;
                (angle.cos(), angle.sin())
            })
            .collect();
        Self {
            n,
            pre,
            post,
            fft: Fft::new(quarter),
        }
    }

    /// Transforms `input` (already windowed, `n` samples) into `output`
    /// (`n / 2` coefficients).
    fn forward(&self, input: &[f32], output: &mut [f32]) {
        let n = self.n;
        let m = n / 2;
        let half = m / 2;
        debug_assert_eq!(input.len(), n);
        debug_assert_eq!(output.len(), m);
        // Fold the four quarters (a, b, c, d) into the DCT-IV input
        // (-c_reversed - d, a - b_reversed).
        let mut folded = vec![0.0_f64; m];
        for j in 0..half {
            folded[j] = -f64::from(input[m + half - 1 - j]) - f64::from(input[m + half + j]);
            folded[half + j] = f64::from(input[j]) - f64::from(input[m - 1 - j]);
        }
        // DCT-IV of length M through an M/2-point complex FFT.
        let mut buffer: Vec<(f64, f64)> = (0..half)
            .map(|j| {
                let (re, im) = (folded[2 * j], folded[m - 1 - 2 * j]);
                let (c, s) = self.pre[j];
                (re * c - im * s, re * s + im * c)
            })
            .collect();
        self.fft.forward(&mut buffer);
        for k in 0..half {
            let (re, im) = buffer[k];
            let (c, s) = self.post[k];
            let (out_re, out_im) = (re * c - im * s, re * s + im * c);
            output[2 * k] = (2.0 * out_re) as f32;
            output[m - 1 - 2 * k] = (-2.0 * out_im) as f32;
        }
    }
}

/// An iterative radix-2 complex FFT of a fixed power-of-two size.
struct Fft {
    size: usize,
    twiddles: Vec<(f64, f64)>,
    bit_reverse: Vec<usize>,
}

impl Fft {
    fn new(size: usize) -> Self {
        assert!(size.is_power_of_two());
        let bits = size.trailing_zeros();
        let bit_reverse = (0..size)
            .map(|index| {
                if bits == 0 {
                    0
                } else {
                    index.reverse_bits() >> (usize::BITS - bits)
                }
            })
            .collect();
        let twiddles = (0..size / 2)
            .map(|k| {
                let angle = -2.0 * PI * k as f64 / size as f64;
                (angle.cos(), angle.sin())
            })
            .collect();
        Self {
            size,
            twiddles,
            bit_reverse,
        }
    }

    fn forward(&self, data: &mut [(f64, f64)]) {
        debug_assert_eq!(data.len(), self.size);
        for index in 0..self.size {
            let target = self.bit_reverse[index];
            if target > index {
                data.swap(index, target);
            }
        }
        let mut length = 2;
        while length <= self.size {
            let stride = self.size / length;
            for start in (0..self.size).step_by(length) {
                for offset in 0..length / 2 {
                    let (c, s) = self.twiddles[offset * stride];
                    let (re, im) = data[start + offset + length / 2];
                    let rotated = (re * c - im * s, re * s + im * c);
                    let even = data[start + offset];
                    data[start + offset] = (even.0 + rotated.0, even.1 + rotated.1);
                    data[start + offset + length / 2] = (even.0 - rotated.0, even.1 - rotated.1);
                }
            }
            length *= 2;
        }
    }
}

/// The analysis filter bank for one channel configuration: both MDCT sizes
/// and both sine windows.
pub(super) struct FilterBank {
    long: Mdct,
    short: Mdct,
    long_window: Vec<f32>,
    short_window: Vec<f32>,
}

impl FilterBank {
    pub(super) fn new() -> Self {
        let sine = |length: usize| -> Vec<f32> {
            (0..length)
                .map(|n| (PI / length as f64 * (n as f64 + 0.5)).sin() as f32)
                .collect()
        };
        Self {
            long: Mdct::new(2 * LONG),
            short: Mdct::new(2 * SHORT),
            long_window: sine(2 * LONG),
            short_window: sine(2 * SHORT),
        }
    }

    /// Windows one 2048-sample block for `sequence` and transforms it into
    /// 1024 coefficients: one long spectrum, or for
    /// [`WindowSequence::EightShort`] eight consecutive 128-coefficient
    /// short spectra.
    pub(super) fn analyze(&self, block: &[f32], sequence: WindowSequence, output: &mut [f32]) {
        debug_assert_eq!(block.len(), 2 * LONG);
        debug_assert_eq!(output.len(), LONG);
        if sequence == WindowSequence::EightShort {
            let mut windowed = [0.0_f32; 2 * SHORT];
            for window in 0..8 {
                let start = SHORT_OFFSET + window * SHORT;
                for (n, sample) in windowed.iter_mut().enumerate() {
                    *sample = block[start + n] * self.short_window[n];
                }
                self.short.forward(
                    &windowed,
                    &mut output[window * SHORT..(window + 1) * SHORT],
                );
            }
            return;
        }
        let mut windowed = vec![0.0_f32; 2 * LONG];
        for n in 0..2 * LONG {
            windowed[n] = block[n] * self.long_window_value(sequence, n);
        }
        self.long.forward(&windowed, output);
    }

    /// The long-block window `sequence` applies at sample `n` of 2048.
    fn long_window_value(&self, sequence: WindowSequence, n: usize) -> f32 {
        let short_start = SHORT_OFFSET;
        let short_end = SHORT_OFFSET + SHORT;
        match (sequence, n < LONG) {
            (WindowSequence::LongStop, true) => {
                if n < short_start {
                    0.0
                } else if n < short_end {
                    self.short_window[n - short_start]
                } else {
                    1.0
                }
            }
            (WindowSequence::LongStart, false) => {
                let m = n - LONG;
                if m < short_start {
                    1.0
                } else if m < short_end {
                    self.short_window[SHORT + m - short_start]
                } else {
                    0.0
                }
            }
            _ => self.long_window[n],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_mdct(input: &[f32]) -> Vec<f64> {
        let n = input.len();
        let n0 = (n as f64 / 2.0 + 1.0) / 2.0;
        (0..n / 2)
            .map(|k| {
                2.0 * input
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        f64::from(x)
                            * (2.0 * PI / n as f64 * (i as f64 + n0) * (k as f64 + 0.5)).cos()
                    })
                    .sum::<f64>()
            })
            .collect()
    }

    #[test]
    fn fast_mdct_matches_the_specification_definition() {
        for n in [16, 256] {
            let input: Vec<f32> = (0..n)
                .map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0)
                .collect();
            let mut fast = vec![0.0; n / 2];
            Mdct::new(n).forward(&input, &mut fast);
            for (fast, direct) in fast.iter().zip(direct_mdct(&input)) {
                assert!(
                    (f64::from(*fast) - direct).abs() < 1e-3,
                    "{fast} vs {direct} at n = {n}"
                );
            }
        }
    }

    #[test]
    fn window_sequences_switch_through_start_and_stop_windows() {
        use WindowSequence::*;
        assert_eq!(WindowSequence::choose(OnlyLong, false, false), OnlyLong);
        assert_eq!(WindowSequence::choose(OnlyLong, false, true), LongStart);
        assert_eq!(WindowSequence::choose(LongStart, true, false), EightShort);
        assert_eq!(WindowSequence::choose(EightShort, false, false), LongStop);
        assert_eq!(WindowSequence::choose(EightShort, false, true), EightShort);
        assert_eq!(WindowSequence::choose(LongStop, false, true), LongStart);
    }

    /// Inverse MDCT as ISO/IEC 14496-3 defines it, for the reconstruction
    /// test only.
    fn inverse_mdct(spectrum: &[f32]) -> Vec<f64> {
        let n = spectrum.len() * 2;
        let n0 = (n as f64 / 2.0 + 1.0) / 2.0;
        (0..n)
            .map(|i| {
                2.0 / n as f64
                    * spectrum
                        .iter()
                        .enumerate()
                        .map(|(k, &x)| {
                            f64::from(x)
                                * (2.0 * PI / n as f64 * (i as f64 + n0) * (k as f64 + 0.5)).cos()
                        })
                        .sum::<f64>()
            })
            .collect()
    }

    #[test]
    fn start_short_stop_blocks_reconstruct_the_input_by_overlap_add() {
        let bank = FilterBank::new();
        let sequences = [
            WindowSequence::OnlyLong,
            WindowSequence::LongStart,
            WindowSequence::EightShort,
            WindowSequence::LongStop,
            WindowSequence::OnlyLong,
        ];
        let total = LONG * (sequences.len() + 1);
        let signal: Vec<f32> = (0..total)
            .map(|i| ((i as f32) * 0.05).sin() * 1000.0 + ((i * 31) % 17) as f32)
            .collect();
        let mut output = vec![0.0_f64; total];
        for (index, &sequence) in sequences.iter().enumerate() {
            let block = &signal[index * LONG..index * LONG + 2 * LONG];
            let mut spectrum = vec![0.0_f32; LONG];
            bank.analyze(block, sequence, &mut spectrum);
            let mut time = vec![0.0_f64; 2 * LONG];
            if sequence == WindowSequence::EightShort {
                for window in 0..8 {
                    let short = inverse_mdct(&spectrum[window * SHORT..(window + 1) * SHORT]);
                    for (n, value) in short.iter().enumerate() {
                        time[SHORT_OFFSET + window * SHORT + n] +=
                            value * f64::from(bank.short_window[n]);
                    }
                }
            } else {
                for (n, value) in inverse_mdct(&spectrum).iter().enumerate() {
                    time[n] = value * f64::from(bank.long_window_value(sequence, n));
                }
            }
            for (n, value) in time.iter().enumerate() {
                output[index * LONG + n] += value;
            }
        }
        // Every sample covered by two blocks reconstructs exactly.
        for i in LONG..LONG * sequences.len() {
            assert!(
                (output[i] - f64::from(signal[i])).abs() < 0.05,
                "sample {i}: {} vs {}",
                output[i],
                signal[i]
            );
        }
    }
}
