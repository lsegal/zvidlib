//! The 64-band complex QMF analysis bank SBR and parametric stereo estimate
//! their parameters in (ISO/IEC 14496-3 subclause 4.6.18.4.1, at twice the
//! decoder's rate).
//!
//! It runs at the output rate on the original signal, so each of its bands
//! and time slots lines up with the one the decoder's 32-band analysis of the
//! core followed by its 64-band synthesis works in. Without the factor of 2
//! the decoder's 32-band analysis carries, a sine lands at the same subband
//! energy in both, so the encoder's energies are the decoder's scale.

use super::tables::QMF_WINDOW;

/// Subbands, and input samples per time slot.
pub(super) const BANDS: usize = 64;
/// Samples the prototype window spans.
const WINDOW: usize = 640;

/// One complex subband sample.
pub(super) type Complex = [f32; 2];

/// One time slot across every subband.
pub(super) type Slot = [Complex; BANDS];

/// The modulation shared by every analysis bank.
struct Modulation {
    /// `cos` and `sin` of `pi / 128 * (k + 0.5) * (2n - 1)` for subband `k`
    /// and folded sample `n`.
    twiddles: Vec<[Complex; 2 * BANDS]>,
}

fn modulation() -> &'static Modulation {
    static MODULATION: std::sync::OnceLock<Modulation> = std::sync::OnceLock::new();
    MODULATION.get_or_init(|| Modulation {
        twiddles: (0..BANDS)
            .map(|k| {
                let mut row = [[0.0; 2]; 2 * BANDS];
                for (n, entry) in row.iter_mut().enumerate() {
                    let phase = std::f64::consts::PI / 128.0
                        * (k as f64 + 0.5)
                        * (2.0 * n as f64 - 1.0);
                    *entry = [phase.cos() as f32, phase.sin() as f32];
                }
                row
            })
            .collect(),
    })
}

/// One channel's analysis bank.
#[derive(Clone)]
pub(super) struct QmfAnalysis {
    /// The most recent [`WINDOW`] input samples, oldest first.
    history: Vec<f32>,
}

impl QmfAnalysis {
    pub(super) fn new() -> Self {
        Self {
            history: vec![0.0; WINDOW],
        }
    }

    /// Shifts in the next [`BANDS`] samples and returns the time slot whose
    /// window ends with them.
    pub(super) fn analyze(&mut self, input: &[f32]) -> Slot {
        debug_assert_eq!(input.len(), BANDS);
        self.history.drain(..BANDS);
        self.history.extend_from_slice(input);
        // z(n) = x(newest - n) c(n), folded by 128: the prototype's signs
        // already carry the (-1)^j each fold's modulation needs.
        let mut folded = [0.0_f32; 2 * BANDS];
        for (n, value) in folded.iter_mut().enumerate() {
            let mut sum = 0.0;
            for fold in 0..WINDOW / (2 * BANDS) {
                let index = n + 2 * BANDS * fold;
                sum += self.history[WINDOW - 1 - index] * QMF_WINDOW[index];
            }
            *value = sum;
        }
        let twiddles = &modulation().twiddles;
        let mut slot = [[0.0; 2]; BANDS];
        for (k, band) in slot.iter_mut().enumerate() {
            let (mut re, mut im) = (0.0, 0.0);
            for (sample, [cos, sin]) in folded.iter().zip(&twiddles[k]) {
                re += sample * cos;
                im += sample * sin;
            }
            *band = [re, im];
        }
        slot
    }
}

/// The energy of one complex sample.
pub(super) fn power([re, im]: Complex) -> f32 {
    re * re + im * im
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sine lands in the subband its frequency falls in, and its steady
    /// energy there is flat across slots.
    #[test]
    fn a_sine_lands_in_its_own_subband() {
        let mut analysis = QmfAnalysis::new();
        // Subband 20 spans 20/128 to 21/128 of the sample rate.
        let frequency = 20.5 / 128.0;
        let input: Vec<f32> = (0..64 * 40)
            .map(|n| (2.0 * std::f32::consts::PI * frequency * n as f32).cos())
            .collect();
        let slots: Vec<Slot> = input.chunks(64).map(|c| analysis.analyze(c)).collect();
        let last = &slots[39];
        let peak = (0..BANDS)
            .max_by(|a, b| power(last[*a]).total_cmp(&power(last[*b])))
            .unwrap();
        assert_eq!(peak, 20);
        let energy = power(last[20]);
        for slot in &slots[20..] {
            assert!((power(slot[20]) / energy - 1.0).abs() < 0.01);
            assert!(power(slot[30]) < energy * 1e-6);
        }
    }
}
