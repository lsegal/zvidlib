//! ALAC's adaptive linear prediction.
//!
//! An ALAC channel is predicted by an LPC filter whose coefficients the
//! decoder nudges after every sample, toward whatever would have shrunk that
//! sample's residual. The encoder picks the starting coefficients from the
//! frame's autocorrelation and then runs the same adaptation the decoder
//! does, so the residuals it codes reconstruct the samples exactly.

/// The coefficients' fixed-point shift the encoder prefers, Apple's.
const PREFERRED_SHIFT: u32 = 9;
/// Quantized coefficients stay within this magnitude, leaving the 16-bit
/// field room for the decoder's adaptation to move them.
const COEFFICIENT_LIMIT: f64 = 16_383.0;

/// One channel's prediction: the subframe header's quantized coefficients
/// and their shift, and the residuals they leave.
pub(crate) struct Prediction {
    pub(crate) shift: u32,
    pub(crate) coefficients: Vec<i16>,
    pub(crate) residuals: Vec<i32>,
}

/// LPC coefficient sets for every order up to `max_order`, each predicting
/// `x[i]` as `sum(a[k - 1] * x[i - k])`, from a Welch-windowed
/// autocorrelation by Levinson-Durbin recursion. Index `p - 1` holds order
/// `p`'s; the list stops early where the recursion becomes unstable.
pub(crate) fn lpc_coefficients(samples: &[i32], max_order: usize) -> Vec<Vec<f64>> {
    let n = samples.len();
    if n <= max_order {
        return Vec::new();
    }
    let span = (n - 1) as f64 / 2.0;
    let windowed: Vec<f64> = samples
        .iter()
        .enumerate()
        .map(|(i, &sample)| {
            let t = (i as f64 - span) / (span + 1.0);
            f64::from(sample) * (1.0 - t * t)
        })
        .collect();
    let autocorrelation: Vec<f64> = (0..=max_order)
        .map(|lag| {
            windowed[lag..]
                .iter()
                .zip(&windowed)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect();
    let mut sets = Vec::with_capacity(max_order);
    if autocorrelation[0] <= 0.0 {
        return sets;
    }
    // A slight lag window keeps the recursion well conditioned.
    let r: Vec<f64> = autocorrelation
        .iter()
        .enumerate()
        .map(|(lag, &value)| {
            let lag = lag as f64;
            if lag == 0.0 {
                value * (1.0 + 1e-9)
            } else {
                value * (-0.5 * (0.001 * lag).powi(2)).exp()
            }
        })
        .collect();
    let mut a: Vec<f64> = Vec::with_capacity(max_order);
    let mut error = r[0];
    for order in 1..=max_order {
        let reflection = (r[order]
            - a.iter()
                .enumerate()
                .map(|(k, c)| c * r[order - 1 - k])
                .sum::<f64>())
            / error;
        if !reflection.is_finite() || reflection.abs() >= 1.0 {
            break;
        }
        let previous = a.clone();
        a.push(reflection);
        for k in 0..order - 1 {
            a[k] = previous[k] - reflection * previous[order - 2 - k];
        }
        error *= 1.0 - reflection * reflection;
        sets.push(a.clone());
        if error <= 0.0 {
            break;
        }
    }
    sets
}

/// Quantizes `lpc` to 16-bit coefficients with the largest shift up to
/// [`PREFERRED_SHIFT`] that keeps them within [`COEFFICIENT_LIMIT`].
pub(crate) fn quantize(lpc: &[f64]) -> (u32, Vec<i16>) {
    let largest = lpc.iter().fold(0.0_f64, |largest, c| largest.max(c.abs()));
    let mut shift = PREFERRED_SHIFT;
    while shift > 1 && largest * f64::from(1_u32 << shift) > COEFFICIENT_LIMIT {
        shift -= 1;
    }
    let scale = f64::from(1_u32 << shift);
    let coefficients = lpc
        .iter()
        .map(|c| {
            (c * scale)
                .round()
                .clamp(-COEFFICIENT_LIMIT, COEFFICIENT_LIMIT) as i16
        })
        .collect();
    (shift, coefficients)
}

/// Sign-extends `value` from its low `bits` bits.
fn clip(value: i32, bits: u32) -> i32 {
    let unused = 32 - bits;
    (value << unused) >> unused
}

/// The residuals `samples`, each of `sample_bits` signed bits, leave under
/// the adaptive predictor starting from `coefficients` (the first for lag
/// one) at `shift`, or `None` when the decoder's 32-bit arithmetic or 16-bit
/// coefficients would overflow along the way.
pub(crate) fn predict(
    samples: &[i32],
    coefficients: &[i16],
    shift: u32,
    sample_bits: u32,
) -> Option<Prediction> {
    debug_assert!(shift >= 1);
    let order = coefficients.len();
    let n = samples.len();
    let mut residuals = Vec::with_capacity(n);
    if n == 0 || order == 0 || order >= n {
        return None;
    }
    residuals.push(samples[0]);
    for i in 1..=order {
        residuals.push(clip(samples[i].wrapping_sub(samples[i - 1]), sample_bits));
    }
    // The decoder keeps the coefficients farthest lag first.
    let mut taps: Vec<i32> = coefficients.iter().rev().map(|&c| i32::from(c)).collect();
    let half = 1_i64 << (shift - 1);
    for i in order + 1..n {
        let past0 = samples[i - order - 1];
        let history = &samples[i - order..i];
        let mut sum = 0_i64;
        for (&tap, &sample) in taps.iter().zip(history) {
            sum += i64::from(tap) * i64::from(sample - past0);
            i32::try_from(sum).ok()?;
        }
        let value = i32::try_from((sum + half) >> shift).ok()?;
        i32::try_from(sum + half).ok()?;
        let mut residual = clip(
            samples[i].wrapping_sub(past0).wrapping_sub(value),
            sample_bits,
        );
        residuals.push(residual);
        if residual == 0 {
            continue;
        }
        let positive = residual > 0;
        for (j, (tap, &sample)) in taps.iter_mut().zip(history).enumerate() {
            let difference = past0 - sample;
            let sign = difference.signum();
            // Arithmetic shifts round toward negative infinity, so the two
            // directions are not each other's negation.
            if positive {
                *tap -= sign;
                residual -= (1 + j as i32) * ((sign * difference) >> shift);
            } else {
                *tap += sign;
                residual -= (1 + j as i32) * ((-sign * difference) >> shift);
            }
            i16::try_from(*tap).ok()?;
            if (positive && residual <= 0) || (!positive && residual >= 0) {
                break;
            }
        }
    }
    Some(Prediction {
        shift,
        coefficients: coefficients.to_vec(),
        residuals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decoder's reconstruction, after zvidlib's ALAC decoder.
    fn reconstruct(prediction: &Prediction, sample_bits: u32) -> Vec<i32> {
        let mut out = prediction.residuals.clone();
        let order = prediction.coefficients.len();
        let shift = prediction.shift;
        let mut taps: Vec<i32> = prediction
            .coefficients
            .iter()
            .map(|&c| i32::from(c))
            .collect();
        for i in 1..=order {
            out[i] = clip(out[i].wrapping_add(out[i - 1]), sample_bits);
        }
        for i in order + 1..out.len() {
            let mut residual = out[i];
            let past0 = out[i - order - 1];
            let sum = taps
                .iter()
                .rev()
                .zip(&out[i - order..i])
                .fold(0_i32, |sum, (&c, &s)| {
                    sum.wrapping_add(c.wrapping_mul(s - past0))
                });
            let value = sum.wrapping_add((1 << shift) >> 1) >> shift;
            out[i] = clip(out[i].wrapping_add(past0).wrapping_add(value), sample_bits);
            if residual == 0 {
                continue;
            }
            for (j, (c, &s)) in taps.iter_mut().rev().zip(&out[i - order..i]).enumerate() {
                let value = past0 - s;
                let sign = value.signum();
                if residual > 0 {
                    *c -= sign;
                    residual -= (1 + j as i32) * ((sign * value) >> shift);
                    if residual <= 0 {
                        break;
                    }
                } else {
                    *c += sign;
                    residual -= (1 + j as i32) * ((-sign * value) >> shift);
                    if residual >= 0 {
                        break;
                    }
                }
            }
        }
        out
    }

    fn tone(n: usize) -> Vec<i32> {
        (0..n)
            .map(|i| {
                let t = i as f64;
                (9000.0 * (t * 0.031).sin() + 2500.0 * (t * 0.17).sin()) as i32
                    + (i as i32 * 7919 % 61)
                    - 30
            })
            .collect()
    }

    #[test]
    fn residuals_reconstruct_the_samples_exactly() {
        let samples = tone(4096);
        let sets = lpc_coefficients(&samples, 16);
        assert!(sets.len() >= 8);
        for order in [1, 2, 4, 8, 16] {
            let (shift, coefficients) = quantize(&sets[order - 1]);
            let prediction = predict(&samples, &coefficients, shift, 16).unwrap();
            assert_eq!(reconstruct(&prediction, 16), samples, "order {order}");
        }
    }

    #[test]
    fn prediction_shrinks_a_predictable_signal() {
        let samples = tone(4096);
        let sets = lpc_coefficients(&samples, 8);
        let (shift, coefficients) = quantize(&sets[7]);
        let prediction = predict(&samples, &coefficients, shift, 16).unwrap();
        let energy = |values: &[i32]| values.iter().map(|&v| i64::from(v).abs()).sum::<i64>();
        assert!(energy(&prediction.residuals) * 20 < energy(&samples));
    }

    #[test]
    fn wrapping_residuals_still_reconstruct() {
        // Full-scale jumps make residuals wrap at the sample width.
        let samples: Vec<i32> = (0..512)
            .map(|i| if i % 3 == 0 { 32_767 } else { -32_768 })
            .collect();
        let prediction = predict(&samples, &[512, -256], 9, 16).unwrap();
        assert_eq!(reconstruct(&prediction, 16), samples);
    }

    #[test]
    fn quantization_lowers_the_shift_for_large_coefficients() {
        assert_eq!(quantize(&[1.5, -0.5]), (9, vec![768, -256]));
        let (shift, coefficients) = quantize(&[100.0]);
        assert_eq!(shift, 7);
        assert_eq!(coefficients, [12_800]);
    }

    #[test]
    fn refuses_frames_too_short_for_the_order_and_silence() {
        assert!(predict(&[1, 2, 3], &[1, 2, 3], 9, 16).is_none());
        assert!(lpc_coefficients(&[0; 64], 8).is_empty());
        assert!(lpc_coefficients(&[1, 2], 4).is_empty());
    }
}
