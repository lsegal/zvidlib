//! The 2:1 decimator that turns output-rate input into the AAC-LC core's
//! half-rate signal.

/// Taps of the linear-phase low-pass filter: odd, so its delay is a whole
/// [`DELAY`] output-rate samples.
const TAPS: usize = 2 * DELAY as usize + 1;

/// The filter's delay, in output-rate samples: core sample `m` is centered on
/// input sample `2m - DELAY`.
pub(in crate::software) const DELAY: u32 = 48;

/// The filter's cutoff as a fraction of the output rate, just under the
/// core's Nyquist frequency. The core codes nothing above the SBR crossover,
/// which is well below it, so the transition band only has to keep aliases
/// out of the bands the core codes.
const CUTOFF: f64 = 0.235;

/// Kaiser window shape: about 80 dB of stopband attenuation.
const KAISER_BETA: f64 = 8.0;

/// One channel's decimator.
#[derive(Clone)]
pub(super) struct Downsampler {
    taps: Vec<f32>,
    /// The last `TAPS - 1` input samples, oldest first, then any input not
    /// yet consumed.
    pending: Vec<f32>,
    /// Whether the next input sample is an even one, which produces a core
    /// sample.
    even: bool,
}

impl Downsampler {
    pub(super) fn new() -> Self {
        let center = f64::from(DELAY);
        let taps: Vec<f64> = (0..TAPS)
            .map(|n| {
                let t = n as f64 - center;
                let sinc = if t == 0.0 {
                    2.0 * CUTOFF
                } else {
                    (2.0 * std::f64::consts::PI * CUTOFF * t).sin() / (std::f64::consts::PI * t)
                };
                let ratio = t / center;
                sinc * bessel_i0(KAISER_BETA * (1.0 - ratio * ratio).max(0.0).sqrt())
                    / bessel_i0(KAISER_BETA)
            })
            .collect();
        let gain: f64 = taps.iter().sum();
        Self {
            taps: taps.iter().map(|tap| (tap / gain) as f32).collect(),
            pending: vec![0.0; TAPS - 1],
            even: true,
        }
    }

    /// Filters `input` and appends one core sample for every even input
    /// sample to `output`.
    pub(super) fn push(&mut self, input: impl Iterator<Item = f32>, output: &mut Vec<f32>) {
        for sample in input {
            self.pending.push(sample);
            if self.even {
                let window = &self.pending[self.pending.len() - TAPS..];
                // The taps are symmetric, so their order does not matter.
                output.push(window.iter().zip(&self.taps).map(|(x, h)| x * h).sum());
            }
            self.even = !self.even;
        }
        let keep = self.pending.len() - (TAPS - 1);
        self.pending.drain(..keep);
    }
}

/// The zeroth-order modified Bessel function of the first kind.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = x / 2.0;
    for k in 1..50 {
        term *= half / k as f64;
        let squared = term * term;
        sum += squared;
        if squared < sum * 1e-17 {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decimate(input: &[f32]) -> Vec<f32> {
        let mut downsampler = Downsampler::new();
        let mut output = Vec::new();
        // Uneven chunks, so state carries across calls.
        for chunk in input.chunks(37) {
            downsampler.push(chunk.iter().copied(), &mut output);
        }
        output
    }

    #[test]
    fn an_impulse_comes_out_delay_samples_later() {
        let mut input = vec![0.0; 1000];
        input[400] = 1.0;
        let output = decimate(&input);
        assert_eq!(output.len(), 500);
        let peak = (0..output.len())
            .max_by(|a, b| output[*a].total_cmp(&output[*b]))
            .unwrap();
        assert_eq!(2 * peak, 400 + DELAY as usize);
    }

    #[test]
    fn passes_the_core_band_and_stops_its_aliases() {
        let level = |frequency: f32| {
            let input: Vec<f32> = (0..8000)
                .map(|n| (2.0 * std::f32::consts::PI * frequency * n as f32).sin())
                .collect();
            let output = decimate(&input);
            let tail = &output[1000..];
            (tail.iter().map(|x| x * x).sum::<f32>() / tail.len() as f32 * 2.0).sqrt()
        };
        assert!((level(0.05) - 1.0).abs() < 0.001);
        assert!((level(0.2) - 1.0).abs() < 0.001);
        assert!(level(0.3) < 1e-3);
        assert!(level(0.45) < 1e-3);
    }
}
