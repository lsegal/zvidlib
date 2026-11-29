//! The psychoacoustic model: per-band masking thresholds from the MDCT
//! spectrum, and transient detection that picks short windows.
//!
//! Thresholds come from a spreading function on the Bark scale applied to
//! band energies, lowered by a signal-to-mask offset that grows with each
//! band's tonality (pure tones mask less than noise), and floored by the
//! absolute threshold of hearing. The rate loop then scales every threshold
//! by one common factor until the frame fits its bit budget.

use super::Layout;

/// Lower spreading slope, toward lower frequencies, in dB per Bark.
const LOWER_SLOPE_DB: f32 = 27.0;
/// Upper spreading slope, toward higher frequencies, in dB per Bark.
const UPPER_SLOPE_DB: f32 = 12.0;
/// Signal-to-mask offset for noise-like bands, in dB.
const NOISE_OFFSET_DB: f32 = 4.0;
/// Extra signal-to-mask offset for fully tonal bands, in dB.
const TONAL_EXTRA_DB: f32 = 30.0;
/// The spectral flatness, in dB below zero, of white noise's MDCT
/// coefficients (each a one-degree-of-freedom chi-square energy, whose
/// geometric mean sits about 5.5 dB under its arithmetic mean): no tonality.
const NOISE_FLATNESS_DB: f32 = 5.0;
/// How much flatter than noise, in dB, a band has to be to count as fully
/// tonal.
const TONAL_FLATNESS_RANGE_DB: f32 = 10.0;
/// The level, in dB SPL, a full-scale sine is assumed to play at.
const FULL_SCALE_SPL: f32 = 96.0;

/// Converts a frequency in hertz to the Bark scale (Zwicker and Terhardt).
pub(super) fn bark(frequency: f32) -> f32 {
    13.0 * (0.000_76 * frequency).atan() + 3.5 * (frequency / 7500.0).powi(2).atan()
}

/// The absolute threshold of hearing in dB SPL (Terhardt's approximation),
/// clamped at the low and high ends where it grows without bound.
fn absolute_threshold_db(frequency: f32) -> f32 {
    let khz = (frequency / 1000.0).clamp(0.02, 20.0);
    3.64 * khz.powf(-0.8) - 6.5 * (-0.6 * (khz - 3.3).powi(2)).exp() + 0.001 * khz.powi(4)
}

/// Per-band constants for one window length: the band centers on the Bark
/// scale and the absolute threshold of hearing as an energy over each band.
pub(super) struct BandModel {
    bark: Vec<f32>,
    absolute: Vec<f32>,
}

impl BandModel {
    /// `offsets` are one window's scalefactor band offsets, `window_len` its
    /// coefficient count, and `full_scale_energy` the energy one MDCT
    /// coefficient holds for a full-scale sine centered on it.
    pub(super) fn new(
        offsets: &[u16],
        window_len: usize,
        sample_rate: u32,
        full_scale_energy: f32,
    ) -> Self {
        let bin_hz = sample_rate as f32 / 2.0 / window_len as f32;
        let mut bark_centers = Vec::with_capacity(offsets.len() - 1);
        let mut absolute = Vec::with_capacity(offsets.len() - 1);
        for pair in offsets.windows(2) {
            let (start, end) = (usize::from(pair[0]), usize::from(pair[1]));
            let center = (start + end) as f32 / 2.0 * bin_hz;
            bark_centers.push(bark(center));
            let quietest_db = (start..end)
                .map(|bin| absolute_threshold_db((bin as f32 + 0.5) * bin_hz))
                .fold(f32::INFINITY, f32::min);
            let per_bin = full_scale_energy * 10_f32.powf((quietest_db - FULL_SCALE_SPL) / 10.0);
            absolute.push(per_bin * (end - start) as f32);
        }
        Self {
            bark: bark_centers,
            absolute,
        }
    }
}

/// Band energies and masking thresholds for one channel's spectrum, both
/// indexed like [`Layout::band`].
pub(super) fn analyze(
    spectrum: &[f32],
    layout: &Layout,
    model: &BandModel,
) -> (Vec<f32>, Vec<f32>) {
    let bands = layout.max_sfb;
    let mut energies = vec![0.0_f32; layout.band_count()];
    let mut thresholds = vec![0.0_f32; layout.band_count()];
    let mut density = vec![0.0_f32; bands];
    let mut offset = vec![0.0_f32; bands];
    for group in 0..layout.groups {
        for band in 0..bands {
            let range = layout.band(group, band);
            let width = range.len() as f32;
            let coefficients = &spectrum[range];
            let energy: f32 = coefficients.iter().map(|x| x * x).sum();
            energies[group * bands + band] = energy;
            density[band] = energy / width;
            offset[band] = signal_to_mask_db(&spectrum[tonality_window(layout, group, band)]);
        }
        for band in 0..bands {
            let mut spread = 0.0_f32;
            for (masker, &masker_density) in density.iter().enumerate() {
                if masker_density == 0.0 {
                    continue;
                }
                let distance = model.bark[band] - model.bark[masker];
                let attenuation_db = if distance >= 0.0 {
                    UPPER_SLOPE_DB * distance
                } else {
                    -LOWER_SLOPE_DB * distance
                };
                spread += masker_density * 10_f32.powf(-(attenuation_db + offset[masker]) / 10.0);
            }
            let width = layout.band(group, band).len() as f32;
            let index = group * bands + band;
            thresholds[index] = (spread * width).max(model.absolute[band]);
        }
    }
    (energies, thresholds)
}

/// Narrow bands hold too few coefficients to tell a tone from noise, so
/// tonality is judged over at least this many coefficients around each band.
const TONALITY_SPAN: usize = 16;

/// The coefficients tonality is judged over for `band`: the band itself,
/// widened symmetrically to [`TONALITY_SPAN`] within its window.
fn tonality_window(layout: &Layout, group: usize, band: usize) -> std::ops::Range<usize> {
    let range = layout.band(group, band);
    let window_start = group * layout.window_len();
    let window_end = window_start + layout.window_len();
    let missing = TONALITY_SPAN.saturating_sub(range.len());
    let start = range.start.saturating_sub(missing / 2).max(window_start);
    let end = (start + range.len().max(TONALITY_SPAN)).min(window_end);
    start..end
}

/// The signal-to-mask offset for one band: larger for tonal bands, judged by
/// spectral flatness (the ratio of the geometric to the arithmetic mean
/// energy, near one for noise and near zero for a single peak).
fn signal_to_mask_db(coefficients: &[f32]) -> f32 {
    let energy: f32 = coefficients.iter().map(|x| x * x).sum();
    if energy <= 0.0 || coefficients.len() < 2 {
        return NOISE_OFFSET_DB;
    }
    let count = coefficients.len() as f32;
    let floor = energy / count * 1e-6;
    let log_mean: f32 = coefficients
        .iter()
        .map(|x| (x * x).max(floor).ln())
        .sum::<f32>()
        / count;
    let flatness_db = 10.0 * (log_mean.exp() / (energy / count)).log10();
    let tonality = ((-flatness_db - NOISE_FLATNESS_DB) / TONAL_FLATNESS_RANGE_DB).clamp(0.0, 1.0);
    NOISE_OFFSET_DB + TONAL_EXTRA_DB * tonality
}

/// Sub-block length for transient detection, matching a short window's hop.
const SUB_BLOCK: usize = 128;
/// An attack is a sub-block this many times louder than the recent average.
const ATTACK_RATIO: f32 = 10.0;
/// High-passed energy per sample below which nothing counts as an attack
/// (about -54 dBFS on the 16-bit scale the encoder works in).
const ATTACK_FLOOR: f32 = 4_000.0;

/// Detects attacks in one channel, block by block, from the high-passed
/// energy of 128-sample sub-blocks.
#[derive(Clone, Debug)]
pub(super) struct TransientDetector {
    previous_sample: f32,
    /// Energies of the most recent sub-blocks, oldest first.
    history: [f32; 8],
}

impl TransientDetector {
    pub(super) fn new() -> Self {
        Self {
            previous_sample: 0.0,
            history: [0.0; 8],
        }
    }

    /// Feeds the 1024 samples a block's short windows are centered on and
    /// reports whether they hold an attack.
    pub(super) fn detect(&mut self, samples: &[f32]) -> bool {
        let mut attack = false;
        for chunk in samples.chunks(SUB_BLOCK) {
            let mut energy = 0.0_f32;
            for &sample in chunk {
                let high_passed = sample - self.previous_sample;
                self.previous_sample = sample;
                energy += high_passed * high_passed;
            }
            let average = self.history.iter().sum::<f32>() / self.history.len() as f32;
            if energy > ATTACK_FLOOR * chunk.len() as f32 && energy > ATTACK_RATIO * average {
                attack = true;
            }
            self.history.rotate_left(1);
            self.history[7] = energy;
        }
        attack
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_a_click_after_silence_but_not_a_steady_tone() {
        let mut detector = TransientDetector::new();
        let tone: Vec<f32> = (0..4096)
            .map(|n| (n as f32 * 0.07).sin() * 10_000.0)
            .collect();
        assert!(
            detector.detect(&tone[..1024]),
            "the tone's onset is an attack"
        );
        for block in tone[1024..].chunks(1024) {
            assert!(!detector.detect(block), "a steady tone holds no attack");
        }

        let mut detector = TransientDetector::new();
        let mut click = vec![0.0_f32; 1024];
        assert!(!detector.detect(&click));
        click[700] = 20_000.0;
        assert!(detector.detect(&click));
    }

    #[test]
    fn tonal_bands_get_a_larger_offset_than_noise() {
        let tone = [0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let noise = [3.0, -4.0, 5.0, -3.0, 4.0, -5.0, 3.0, 4.0];
        assert!(signal_to_mask_db(&tone) > signal_to_mask_db(&noise) + 10.0);
    }
}
