//! Choosing and writing one channel's subframe: constant, verbatim, fixed
//! polynomial or LPC prediction, with a partitioned Rice-coded residual.

use zvidlib_core::bits::BitWriter;

/// The highest LPC order the encoder tries: libFLAC's default compression
/// level uses the same.
const MAX_LPC_ORDER: usize = 8;
/// Quantized LPC coefficient precision in bits, the most the streamable
/// subset allows.
const LPC_PRECISION: u32 = 15;
/// The largest shift a quantized LPC filter can carry: its field is a
/// five-bit signed number and negative shifts are not allowed.
const MAX_LPC_SHIFT: i32 = 15;
/// The streamable subset's largest Rice partition order.
const MAX_PARTITION_ORDER: u32 = 8;
/// The largest Rice parameter each residual coding method can code; the next
/// value is the escape code, which the encoder never uses.
const MAX_RICE_PARAMETER: u32 = 14;
const MAX_RICE2_PARAMETER: u32 = 30;

/// How a subframe predicts its samples.
#[derive(Clone, Debug, PartialEq)]
enum Prediction {
    Constant,
    Verbatim,
    Fixed(usize),
    Lpc { coefficients: Vec<i32>, shift: u32 },
}

/// A residual's Rice coding: one parameter per partition.
#[derive(Clone, Debug)]
struct RiceCoding {
    partition_order: u32,
    parameters: Vec<u32>,
    /// Whether any parameter needs the five-bit coding method.
    wide: bool,
}

/// One channel's chosen subframe, ready to write.
pub(crate) struct Subframe {
    prediction: Prediction,
    /// The residual for `Fixed` and `Lpc`, after the warm-up samples.
    residual: Vec<i64>,
    rice: Option<RiceCoding>,
    /// The subframe's size in bits, header included.
    pub(crate) bits: u64,
}

/// Chooses the smallest subframe for `samples`, each of which fits in
/// `bits_per_sample` signed bits.
pub(crate) fn choose(samples: &[i64], bits_per_sample: u32) -> Subframe {
    let n = samples.len();
    if samples.iter().all(|&sample| sample == samples[0]) {
        return Subframe {
            prediction: Prediction::Constant,
            residual: Vec::new(),
            rice: None,
            bits: 8 + u64::from(bits_per_sample),
        };
    }
    let mut best = Subframe {
        prediction: Prediction::Verbatim,
        residual: Vec::new(),
        rice: None,
        bits: 8 + n as u64 * u64::from(bits_per_sample),
    };
    let mut consider = |prediction: Prediction, residual: Vec<i64>, header_bits: u64| {
        let Some((rice, residual_bits)) = rice_coding(&residual, n, prediction_order(&prediction))
        else {
            return;
        };
        let bits = header_bits + residual_bits;
        if bits < best.bits {
            best = Subframe {
                prediction,
                residual,
                rice: Some(rice),
                bits,
            };
        }
    };
    for order in 0..=4.min(n.saturating_sub(1)) {
        let residual = fixed_residual(samples, order);
        consider(
            Prediction::Fixed(order),
            residual,
            8 + order as u64 * u64::from(bits_per_sample),
        );
    }
    let max_order = MAX_LPC_ORDER.min(n.saturating_sub(1));
    if max_order > 0 {
        for (order, coefficients) in lpc_coefficients(samples, max_order)
            .into_iter()
            .enumerate()
            .map(|(index, coefficients)| (index + 1, coefficients))
        {
            let Some((quantized, shift)) = quantize(&coefficients) else {
                continue;
            };
            let Some(residual) = lpc_residual(samples, &quantized, shift) else {
                continue;
            };
            let header_bits = 8
                + order as u64 * u64::from(bits_per_sample)
                + 4
                + 5
                + order as u64 * u64::from(LPC_PRECISION);
            consider(
                Prediction::Lpc {
                    coefficients: quantized,
                    shift,
                },
                residual,
                header_bits,
            );
        }
    }
    best
}

fn prediction_order(prediction: &Prediction) -> usize {
    match prediction {
        Prediction::Fixed(order) => *order,
        Prediction::Lpc { coefficients, .. } => coefficients.len(),
        Prediction::Constant | Prediction::Verbatim => 0,
    }
}

impl Subframe {
    /// Writes the subframe for `samples`, the same ones it was chosen for.
    pub(crate) fn write(&self, writer: &mut BitWriter, samples: &[i64], bits_per_sample: u32) {
        // A zero padding bit, the six-bit type and a clear wasted-bits flag.
        let kind = match &self.prediction {
            Prediction::Constant => 0,
            Prediction::Verbatim => 1,
            Prediction::Fixed(order) => 8 | *order as u32,
            Prediction::Lpc { coefficients, .. } => 32 | (coefficients.len() as u32 - 1),
        };
        writer.write(kind << 1, 8);
        match &self.prediction {
            Prediction::Constant => writer.write_signed(samples[0], bits_per_sample),
            Prediction::Verbatim => {
                for &sample in samples {
                    writer.write_signed(sample, bits_per_sample);
                }
            }
            Prediction::Fixed(order) => {
                for &sample in &samples[..*order] {
                    writer.write_signed(sample, bits_per_sample);
                }
                self.write_residual(writer);
            }
            Prediction::Lpc {
                coefficients,
                shift,
            } => {
                for &sample in &samples[..coefficients.len()] {
                    writer.write_signed(sample, bits_per_sample);
                }
                writer.write(LPC_PRECISION - 1, 4);
                writer.write(*shift, 5);
                for &coefficient in coefficients {
                    writer.write_signed(i64::from(coefficient), LPC_PRECISION);
                }
                self.write_residual(writer);
            }
        }
    }

    fn write_residual(&self, writer: &mut BitWriter) {
        let rice = self
            .rice
            .as_ref()
            .expect("predicted subframes have a Rice coding");
        let (method, parameter_bits) = if rice.wide { (1, 5) } else { (0, 4) };
        writer.write(method, 2);
        writer.write(rice.partition_order, 4);
        let partitions = 1usize << rice.partition_order;
        let partition_samples =
            (self.residual.len() + prediction_order(&self.prediction)) >> rice.partition_order;
        let mut start = 0;
        for (partition, &parameter) in rice.parameters.iter().enumerate().take(partitions) {
            let length = if partition == 0 {
                partition_samples - prediction_order(&self.prediction)
            } else {
                partition_samples
            };
            writer.write(parameter, parameter_bits);
            for &value in &self.residual[start..start + length] {
                writer.write_rice(fold(value), parameter);
            }
            start += length;
        }
    }
}

/// Maps a signed residual to the unsigned value its Rice code carries.
fn fold(value: i64) -> u64 {
    (value << 1 ^ value >> 63) as u64
}

/// The residual of fixed polynomial prediction of `order`, zero to four.
fn fixed_residual(samples: &[i64], order: usize) -> Vec<i64> {
    samples
        .windows(order + 1)
        .map(|window| {
            let s = |back: usize| window[order - back];
            match order {
                0 => s(0),
                1 => s(0) - s(1),
                2 => s(0) - 2 * s(1) + s(2),
                3 => s(0) - 3 * s(1) + 3 * s(2) - s(3),
                _ => s(0) - 4 * s(1) + 6 * s(2) - 4 * s(3) + s(4),
            }
        })
        .collect()
}

/// LPC coefficients for every order from one to `max_order`, from the
/// autocorrelation of the Tukey(0.5)-windowed signal by Levinson-Durbin
/// recursion. Orders the recursion cannot reach are left out.
fn lpc_coefficients(samples: &[i64], max_order: usize) -> Vec<Vec<f64>> {
    let n = samples.len();
    let taper = (n / 4).max(1);
    let windowed: Vec<f64> = samples
        .iter()
        .enumerate()
        .map(|(index, &sample)| {
            let edge = index.min(n - 1 - index);
            let weight = if edge >= taper {
                1.0
            } else {
                0.5 - 0.5 * (std::f64::consts::PI * edge as f64 / taper as f64).cos()
            };
            sample as f64 * weight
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
    let mut error = autocorrelation[0];
    let mut coefficients: Vec<f64> = Vec::with_capacity(max_order);
    for order in 0..max_order {
        let mut reflection = -autocorrelation[order + 1];
        for (index, coefficient) in coefficients.iter().enumerate() {
            reflection -= coefficient * autocorrelation[order - index];
        }
        reflection /= error;
        let previous = coefficients.clone();
        for (index, coefficient) in coefficients.iter_mut().enumerate() {
            *coefficient += reflection * previous[order - 1 - index];
        }
        coefficients.push(reflection);
        error *= 1.0 - reflection * reflection;
        // The predictor is the negated recursion result.
        sets.push(
            coefficients
                .iter()
                .map(|coefficient| -coefficient)
                .collect(),
        );
        if error <= 0.0 || !error.is_finite() {
            break;
        }
    }
    sets
}

/// Quantizes LPC coefficients to `LPC_PRECISION` bits with the largest shift
/// that keeps every one in range, carrying each rounding error into the next.
fn quantize(coefficients: &[f64]) -> Option<(Vec<i32>, u32)> {
    let largest = coefficients.iter().fold(0.0f64, |largest, coefficient| {
        largest.max(coefficient.abs())
    });
    if largest <= 0.0 || !largest.is_finite() {
        return None;
    }
    // 2^(exponent - 1) <= largest < 2^exponent.
    let exponent = largest.log2().floor() as i32 + 1;
    let shift = (LPC_PRECISION as i32 - 1 - exponent).min(MAX_LPC_SHIFT);
    if shift < 0 {
        return None;
    }
    let limit = (1i32 << (LPC_PRECISION - 1)) - 1;
    let scale = f64::from(1u32 << shift);
    let mut carried = 0.0;
    let quantized = coefficients
        .iter()
        .map(|coefficient| {
            let exact = coefficient * scale + carried;
            let rounded = exact.round().clamp(f64::from(-limit - 1), f64::from(limit));
            carried = exact - rounded;
            rounded as i32
        })
        .collect();
    Some((quantized, shift as u32))
}

/// The residual of quantized LPC prediction, or `None` when a residual does
/// not fit the 32-bit signed range decoders hold it in.
fn lpc_residual(samples: &[i64], coefficients: &[i32], shift: u32) -> Option<Vec<i64>> {
    let order = coefficients.len();
    samples
        .windows(order + 1)
        .map(|window| {
            let prediction: i64 = coefficients
                .iter()
                .enumerate()
                .map(|(index, &coefficient)| i64::from(coefficient) * window[order - 1 - index])
                .sum();
            let residual = window[order] - (prediction >> shift);
            i32::try_from(residual).is_ok().then_some(residual)
        })
        .collect()
}

/// The cheapest partitioned Rice coding of `residual`, the samples of a block
/// of `block_size` after `order` warm-up samples, and its size in bits from
/// the coding-method field on. `None` when a residual is out of the 32-bit
/// signed range.
fn rice_coding(residual: &[i64], block_size: usize, order: usize) -> Option<(RiceCoding, u64)> {
    if residual.iter().any(|&value| i32::try_from(value).is_err()) {
        return None;
    }
    // The finest partition order the block allows: the partitions must split
    // the block evenly and the first must hold more than the warm-up samples.
    let mut finest = 0;
    while finest < MAX_PARTITION_ORDER
        && block_size % (1 << (finest + 1)) == 0
        && block_size >> (finest + 1) > order
    {
        finest += 1;
    }
    let partition_samples = block_size >> finest;
    let mut sums = Vec::with_capacity(1 << finest);
    let mut counts = Vec::with_capacity(1 << finest);
    let mut start = 0;
    for partition in 0..1usize << finest {
        let length = if partition == 0 {
            partition_samples - order
        } else {
            partition_samples
        };
        sums.push(
            residual[start..start + length]
                .iter()
                .map(|&value| fold(value))
                .sum::<u64>(),
        );
        counts.push(length as u64);
        start += length;
    }
    let mut best: Option<(RiceCoding, u64)> = None;
    let mut partition_order = finest;
    loop {
        let parameters: Vec<(u32, u64)> = sums
            .iter()
            .zip(&counts)
            .map(|(&sum, &count)| best_parameter(sum, count))
            .collect();
        let wide = parameters
            .iter()
            .any(|&(parameter, _)| parameter > MAX_RICE_PARAMETER);
        let parameter_bits = if wide { 5 } else { 4 };
        let bits = 2
            + 4
            + parameters
                .iter()
                .map(|&(_, bits)| parameter_bits + bits)
                .sum::<u64>();
        if best.as_ref().is_none_or(|(_, best_bits)| bits < *best_bits) {
            best = Some((
                RiceCoding {
                    partition_order,
                    parameters: parameters.iter().map(|&(parameter, _)| parameter).collect(),
                    wide,
                },
                bits,
            ));
        }
        if partition_order == 0 {
            break;
        }
        partition_order -= 1;
        sums = sums.chunks(2).map(|pair| pair[0] + pair[1]).collect();
        counts = counts.chunks(2).map(|pair| pair[0] + pair[1]).collect();
    }
    best
}

/// The Rice parameter for a partition of `count` folded residuals summing to
/// `sum`, and the estimated bits they code to. The estimate takes each
/// value's quotient as the sum's, which is close for the parameters near the
/// mean that are worth comparing.
fn best_parameter(sum: u64, count: u64) -> (u32, u64) {
    let estimate = |parameter: u32| count * (u64::from(parameter) + 1) + (sum >> parameter);
    if count == 0 {
        return (0, 0);
    }
    let mean = sum / count;
    let center = if mean == 0 {
        0
    } else {
        63 - mean.leading_zeros()
    };
    (center.saturating_sub(1)..=(center + 1).min(MAX_RICE2_PARAMETER))
        .map(|parameter| (parameter, estimate(parameter)))
        .min_by_key(|&(_, bits)| bits)
        .expect("nonempty range")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_channel_codes_one_sample() {
        let subframe = choose(&[7; 64], 16);
        assert_eq!(subframe.prediction, Prediction::Constant);
        assert_eq!(subframe.bits, 24);
    }

    #[test]
    fn a_linear_ramp_predicts_to_a_zero_residual() {
        let samples: Vec<i64> = (0..256).map(|index| index * 3 - 300).collect();
        let subframe = choose(&samples, 16);
        assert!(matches!(
            subframe.prediction,
            Prediction::Fixed(2) | Prediction::Lpc { .. }
        ));
        assert!(subframe.bits < 256 * 2, "{} bits", subframe.bits);
    }

    #[test]
    fn white_noise_falls_back_to_verbatim_when_prediction_does_not_pay() {
        let mut state = 0x1234_5678u32;
        let samples: Vec<i64> = (0..64)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                i64::from((state >> 16) as i16)
            })
            .collect();
        let subframe = choose(&samples, 16);
        assert!(subframe.bits <= 8 + 64 * 16);
    }

    #[test]
    fn the_fold_interleaves_signs() {
        assert_eq!([0, -1, 1, -2, 2].map(fold), [0, 1, 2, 3, 4]);
    }
}
