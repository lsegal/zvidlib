//! The psychoacoustic model: how much quantization noise each scalefactor
//! band of a block can hide.
//!
//! It works on the MDCT lines the encoder quantizes. For a long block, the
//! lines' energies are grouped into partitions about a third of a Bark
//! wide, spread across the Bark scale with Schroeder's spreading function,
//! and lowered by the signal-to-mask ratio Johnston's model asks of a
//! partition as tonal as it is (14.5 + z dB for a tone at z Bark, 5.5 dB for
//! noise), tonality being the spectral flatness of the lines around it. A
//! partition's threshold may not rise more than 3 dB over the previous
//! block's, which keeps a long block's pre-echo at bay. A short block's
//! windows are masked band by band, with a little spreading to the
//! neighboring bands and from the window before. No band's threshold falls
//! below the absolute threshold of hearing, placing a full-scale sine at 96
//! dB SPL.

use crate::tables::{LONG_BANDS, SHORT_BANDS};

/// Bands per block: 22 long bands, or 13 short bands of three windows each
/// (index `3 * band + window`).
pub(crate) const MAX_BANDS: usize = 39;

/// What the model found in a block, per band.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Masking {
    pub(crate) energy: [f32; MAX_BANDS],
    /// The noise energy each band can hide.
    pub(crate) allowed: [f32; MAX_BANDS],
}

impl Default for Masking {
    fn default() -> Self {
        Self {
            energy: [0.0; MAX_BANDS],
            allowed: [0.0; MAX_BANDS],
        }
    }
}

struct Partition {
    start: usize,
    end: usize,
    bark: f32,
    /// The lines around the partition its tonality is measured over.
    tonality_start: usize,
    tonality_end: usize,
}

/// The psychoacoustic model of one sample rate.
pub(crate) struct Model {
    rate_index: usize,
    partitions: Vec<Partition>,
    /// `spreading[p][q]`: how much partition `q` masks partition `p`,
    /// normalized so a flat spectrum masks each partition by its own
    /// energy.
    spreading: Vec<Vec<f32>>,
    /// The absolute threshold per long and short band.
    long_quiet: [f32; 22],
    short_quiet: [f32; 13],
    /// Each short band's center, in Bark.
    short_bark: [f32; 13],
}

/// How far under a tonal partition's energy its noise must stay, and under
/// a noise-like one's (ISO/IEC 11172-3 psychoacoustic model 2).
const TONE_MASKING_NOISE_DB: f64 = 29.0;
const NOISE_MASKING_TONE_DB: f64 = 3.0;

/// How many more decibels under a noise-like partition's energy its noise
/// must stay at `bark`: low frequencies' noise is far more audible than the
/// plain noise-masking offset has it, and the highest's less, as LAME's
/// tuning finds too.
fn low_frequency_tilt(bark: f32) -> f64 {
    (20.0 - f64::from(bark)).clamp(-5.0, 16.0)
}

/// The energy MDCT lines of a full-scale sine add up to in a granule,
/// which the absolute threshold places at 96 dB SPL.
const FULL_SCALE_ENERGY: f64 = 1.0;

/// The absolute threshold of hearing, in dB SPL (Terhardt's approximation).
fn threshold_in_quiet(frequency: f64) -> f64 {
    let khz = (frequency / 1000.0).max(0.02);
    let db = 3.64 * khz.powf(-0.8) - 6.5 * (-0.6 * (khz - 3.3).powi(2)).exp() + 1e-3 * khz.powi(4);
    db.min(96.0)
}

fn bark(frequency: f64) -> f64 {
    13.0 * (0.00076 * frequency).atan() + 3.5 * (frequency / 7500.0).powi(2).atan()
}

/// Schroeder's spreading function: the masking, in dB, of a maskee `dz`
/// Bark above its masker.
fn spreading_db(dz: f64) -> f64 {
    let x = dz + 0.474;
    15.81 + 7.5 * x - 17.5 * (1.0 + x * x).sqrt()
}

/// The quietest band threshold: the absolute threshold at the band's most
/// sensitive frequency, for each of its `width` lines.
fn quiet_band(start: usize, end: usize, line_hz: f64, energy_scale: f64) -> f32 {
    let quietest = (start..end)
        .map(|line| threshold_in_quiet((line as f64 + 0.5) * line_hz))
        .fold(f64::INFINITY, f64::min);
    (energy_scale
        * FULL_SCALE_ENERGY
        * 10_f64.powf((quietest - 96.0) / 10.0)
        * (end - start) as f64) as f32
}

impl Model {
    pub(crate) fn new(sample_rate: u32, rate_index: usize) -> Self {
        let line_hz = f64::from(sample_rate) / 1152.0;
        let line_bark = |line: usize| bark((line as f64 + 0.5) * line_hz);
        let mut partitions = Vec::new();
        let mut start = 0;
        while start < 576 {
            let mut end = start + 1;
            while end < 576 && line_bark(end) - line_bark(start) < 0.33 {
                end += 1;
            }
            let center = (start + end) / 2;
            partitions.push(Partition {
                start,
                end,
                bark: line_bark(center) as f32,
                tonality_start: start.min(center.saturating_sub(4)),
                tonality_end: end.max(center + 4).min(576),
            });
            start = end;
        }
        let mut spreading = vec![vec![0.0; partitions.len()]; partitions.len()];
        for (p, row) in spreading.iter_mut().enumerate() {
            let mut gain = 0.0;
            for (q, value) in row.iter_mut().enumerate() {
                let dz = f64::from(partitions[p].bark - partitions[q].bark);
                let db = spreading_db(dz);
                if (-8.0..=8.0).contains(&dz) && db > -60.0 {
                    let linear = 10_f64.powf(db / 10.0);
                    *value = linear as f32;
                    gain += linear * (partitions[q].end - partitions[q].start) as f64
                        / (partitions[p].end - partitions[p].start) as f64;
                }
            }
            for value in row.iter_mut() {
                *value = (f64::from(*value) / gain) as f32;
            }
        }
        let long_bands = &LONG_BANDS[rate_index];
        let short_bands = &SHORT_BANDS[rate_index];
        let long_quiet = std::array::from_fn(|band| {
            quiet_band(
                usize::from(long_bands[band]),
                usize::from(long_bands[band + 1]),
                line_hz,
                1.0,
            )
        });
        // A short window's line is three long lines wide, and holds a third of
        // a long block's energy.
        let short_quiet = std::array::from_fn(|band| {
            quiet_band(
                usize::from(short_bands[band]),
                usize::from(short_bands[band + 1]),
                line_hz * 3.0,
                1.0 / 3.0,
            )
        });
        let short_bark = std::array::from_fn(|band| {
            let center = f64::from(short_bands[band] + short_bands[band + 1]) / 2.0;
            bark(center * line_hz * 3.0) as f32
        });
        Self {
            rate_index,
            short_bark,
            partitions,
            spreading,
            long_quiet,
            short_quiet,
        }
    }

    /// Masking of a long, start or stop block's `lines`; `previous` holds
    /// the channel's partition thresholds from its last block, for
    /// pre-echo control, and is updated.
    pub(crate) fn long(&self, lines: &[f32; 576], previous: &mut Vec<f32>) -> Masking {
        let energy: Vec<f32> = lines.iter().map(|value| value * value).collect();
        let partition_energy: Vec<f32> = self
            .partitions
            .iter()
            .map(|partition| energy[partition.start..partition.end].iter().sum())
            .collect();
        let mut thresholds = Vec::with_capacity(self.partitions.len());
        for (p, partition) in self.partitions.iter().enumerate() {
            let spread: f32 = self.spreading[p]
                .iter()
                .zip(&partition_energy)
                .map(|(weight, energy)| weight * energy)
                .sum();
            let window = &energy[partition.tonality_start..partition.tonality_end];
            let mean = window.iter().sum::<f32>() / window.len() as f32;
            let tonality = if mean <= 1e-24 {
                0.0
            } else {
                let log_mean = window
                    .iter()
                    .map(|&value| f64::from(value.max(1e-30)).ln())
                    .sum::<f64>()
                    / window.len() as f64;
                let flatness_db = 10.0 * (log_mean.exp() / f64::from(mean)).log10();
                // Gaussian noise's MDCT lines are about 5.5 dB from flat,
                // and a steady tone's 30 or more.
                ((-flatness_db - 6.0) / 20.0).clamp(0.0, 1.0)
            };
            let snr_db = tonality * TONE_MASKING_NOISE_DB
                + (1.0 - tonality) * (NOISE_MASKING_TONE_DB + low_frequency_tilt(partition.bark));
            let mut threshold = spread * 10_f64.powf(-snr_db / 10.0) as f32;
            if let Some(&before) = previous.get(p) {
                threshold = threshold.min(2.0 * before);
            }
            thresholds.push(threshold);
        }
        let mut masking = Masking::default();
        let bands = &LONG_BANDS[self.rate_index];
        let mut per_line = [0.0_f32; 576];
        for (partition, &threshold) in self.partitions.iter().zip(&thresholds) {
            let share = threshold / (partition.end - partition.start) as f32;
            per_line[partition.start..partition.end].fill(share);
        }
        for band in 0..22 {
            let (start, end) = (usize::from(bands[band]), usize::from(bands[band + 1]));
            masking.energy[band] = energy[start..end].iter().sum();
            let masked: f32 = per_line[start..end].iter().sum();
            masking.allowed[band] = masked.max(self.long_quiet[band]);
        }
        *previous = thresholds;
        masking
    }

    /// Masking of a short block's `lines`, in bitstream order; a short
    /// block resets the long blocks' pre-echo history.
    pub(crate) fn short(&self, lines: &[f32; 576], previous: &mut Vec<f32>) -> Masking {
        previous.clear();
        let bands = &SHORT_BANDS[self.rate_index];
        let mut masking = Masking::default();
        for band in 0..13 {
            let (start, end) = (usize::from(bands[band]), usize::from(bands[band + 1]));
            let width = end - start;
            for window in 0..3 {
                let first = 3 * start + window * width;
                masking.energy[3 * band + window] = lines[first..first + width]
                    .iter()
                    .map(|value| value * value)
                    .sum();
            }
        }
        /// Noise 7 dB under a band's energy is masked by it, less the low
        /// frequencies' tilt; a band masks the one above it by 12 dB less
        /// and the one below by 25 dB less, and a window the next by 8 dB
        /// less.
        const OWN_DB: f64 = 7.0;
        const UPWARD: f32 = 0.063 / 0.2;
        const DOWNWARD: f32 = 0.003_2 / 0.2;
        const FORWARD: f32 = 0.16;
        for window in 0..3 {
            for band in 0..13 {
                let energy = |band: usize| masking.energy[3 * band + window];
                let mut spread = energy(band);
                if band > 0 {
                    spread += UPWARD * energy(band - 1);
                }
                if band < 12 {
                    spread += DOWNWARD * energy(band + 1);
                }
                let own = 10_f64.powf(-(OWN_DB + low_frequency_tilt(self.short_bark[band])) / 10.0);
                let mut allowed = own as f32 * spread;
                if window > 0 {
                    allowed = allowed.max(FORWARD * masking.allowed[3 * band + window - 1]);
                }
                masking.allowed[3 * band + window] = allowed;
            }
        }
        for band in 0..13 {
            for window in 0..3 {
                let allowed = &mut masking.allowed[3 * band + window];
                *allowed = allowed.max(self.short_quiet[band]);
            }
        }
        masking
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_threshold_in_quiet_dips_around_three_kilohertz() {
        assert!(threshold_in_quiet(3_300.0) < 0.0);
        assert!(threshold_in_quiet(100.0) > 20.0);
        assert!(threshold_in_quiet(18_000.0) > 60.0);
        assert!(threshold_in_quiet(5.0) <= 96.0);
    }

    #[test]
    fn spreading_reaches_further_up_than_down() {
        assert!(spreading_db(2.0) > spreading_db(-2.0));
        assert!(spreading_db(0.0).abs() < 1.0);
    }

    #[test]
    fn a_tone_masks_less_than_noise_of_the_same_energy() {
        let model = Model::new(44_100, 0);
        let bands = &LONG_BANDS[0];
        // Band 10 (lines 52 to 62) and its neighbors.
        let (start, end) = (usize::from(bands[9]), usize::from(bands[12]));
        let mut tone = [0.0_f32; 576];
        tone[57] = 0.5;
        let mut noise = [0.0_f32; 576];
        let mut seed = 7_u32;
        for value in &mut noise[start..end] {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            *value = (seed >> 16) as f32 / 65_536.0 - 0.5;
        }
        let band = |lines: &[f32; 576]| -> f32 {
            lines[usize::from(bands[10])..usize::from(bands[11])]
                .iter()
                .map(|v| v * v)
                .sum()
        };
        let scale = (band(&tone) / band(&noise)).sqrt();
        for value in &mut noise {
            *value *= scale;
        }
        let tonal = model.long(&tone, &mut Vec::new());
        let noisy = model.long(&noise, &mut Vec::new());
        assert!((tonal.energy[10] - noisy.energy[10]).abs() < 1e-3 * tonal.energy[10]);
        assert!(tonal.allowed[10] * 4.0 < noisy.allowed[10]);
        assert!(tonal.allowed[10] < tonal.energy[10] / 30.0);
        // Silence leaves only the absolute threshold.
        let quiet = model.long(&[0.0; 576], &mut Vec::new());
        assert_eq!(quiet.allowed[..22], model.long_quiet);
    }

    #[test]
    fn pre_echo_control_holds_a_long_blocks_threshold_near_the_last_ones() {
        let model = Model::new(48_000, 1);
        let mut previous = Vec::new();
        let quiet = [0.0_f32; 576];
        model.long(&quiet, &mut previous);
        let loud = [0.3_f32; 576];
        let held = model.long(&loud, &mut previous);
        let free = model.long(&loud, &mut Vec::new());
        assert!(held.allowed[10] < free.allowed[10]);
        // A short block forgets it.
        let short = model.short(&loud, &mut previous);
        assert!(previous.is_empty());
        assert!(short.allowed.iter().all(|&value| value > 0.0));
        assert!(short.allowed[20] < short.energy[20]);
    }
}
