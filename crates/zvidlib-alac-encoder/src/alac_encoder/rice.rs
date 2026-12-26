//! ALAC's adaptive Golomb-Rice residual coding.
//!
//! The parameter for each residual comes from a running mean of the folded
//! residuals before it, and a run of zero residuals after a quiet stretch is
//! coded as one count. The decoder keeps the same mean, so every step here
//! mirrors Apple's reference decoder (and FFmpeg's and zvidlib's) exactly.

use super::bits::BitWriter;

/// The Rice adaptation parameters of the magic cookie the encoder writes:
/// Apple's defaults.
pub(crate) const HISTORY_MULTIPLIER: u32 = 40;
pub(crate) const INITIAL_HISTORY: u32 = 10;
pub(crate) const PARAMETER_LIMIT: u32 = 14;
/// The element subframe header's modifier for [`HISTORY_MULTIPLIER`]: the
/// decoder multiplies the cookie's value by it over four.
pub(crate) const HISTORY_MODIFIER: u32 = 4;

/// A unary prefix this long escapes to a plain binary value.
const ESCAPE_PREFIX: u32 = 9;
/// The longest unary prefix a coded value may have.
const MAX_PREFIX: u32 = 8;
/// The bits an escaped zero-run count takes.
const RUN_ESCAPE_BITS: u32 = 16;
/// The running mean drops below this before zero runs are coded.
const RUN_THRESHOLD: u32 = 128;
/// A folded value above this clamps the running mean.
const MEAN_CLAMP: u32 = 0xffff;

/// Folds a signed residual into the unsigned value the Rice code carries:
/// `0, -1, 1, -2, ...` become `0, 1, 2, 3, ...`.
pub(crate) fn fold(residual: i32) -> u32 {
    ((residual << 1) ^ (residual >> 31)) as u32
}

/// The parameter a value is coded with when the running mean is `mean`.
fn parameter(mean: u32) -> u32 {
    (31 - ((mean >> 9) + 3).leading_zeros()).min(PARAMETER_LIMIT)
}

/// The parameter a zero-run count is coded with when the running mean is
/// `mean`, which is nonzero whenever a run is coded.
fn run_parameter(mean: u32) -> u32 {
    debug_assert!(mean > 0);
    (mean.leading_zeros() - 24 + ((mean + 16) >> 6)).min(PARAMETER_LIMIT)
}

/// Writes `value` with parameter `k`, escaping it to `escape_bits` plain bits
/// when its quotient is too long.
fn write_value(bits: &mut BitWriter, value: u32, k: u32, escape_bits: u32) {
    debug_assert!(k >= 1);
    let divisor = (1 << k) - 1;
    let quotient = value / divisor;
    let remainder = value % divisor;
    if quotient > MAX_PREFIX {
        bits.write((1 << ESCAPE_PREFIX) - 1, ESCAPE_PREFIX);
        bits.write(value, escape_bits);
        return;
    }
    // `quotient` ones and a zero.
    bits.write(((1 << quotient) - 1) << 1, quotient + 1);
    if k == 1 {
        return;
    }
    // A nonzero remainder is written one larger in `k` bits, and a zero one
    // in `k - 1` zero bits: the decoder reads one more bit only when the
    // first `k - 1` are not all zero.
    if remainder > 0 {
        bits.write(remainder + 1, k);
    } else {
        bits.write(0, k - 1);
    }
}

/// Codes `residuals`, each of which fits `sample_bits` signed bits.
pub(crate) fn write_residuals(bits: &mut BitWriter, residuals: &[i32], sample_bits: u32) {
    let mut mean = INITIAL_HISTORY;
    let mut after_run = 0;
    let mut i = 0;
    while i < residuals.len() {
        let value = fold(residuals[i]);
        i += 1;
        // A residual after a zero run is never zero, so the decoder adds the
        // one taken off here back.
        write_value(bits, value - after_run, parameter(mean), sample_bits);
        after_run = 0;
        if value > MEAN_CLAMP {
            mean = MEAN_CLAMP;
        } else {
            mean = mean - ((HISTORY_MULTIPLIER * mean) >> 9) + HISTORY_MULTIPLIER * value;
        }
        if mean < RUN_THRESHOLD && i < residuals.len() {
            let run = residuals[i..]
                .iter()
                .take_while(|&&residual| residual == 0)
                .count() as u32;
            write_value(bits, run, run_parameter(mean), RUN_ESCAPE_BITS);
            i += run as usize;
            after_run = u32::from(run <= MEAN_CLAMP);
            mean = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written(value: u32, k: u32, escape_bits: u32) -> (Vec<u8>, u64) {
        let mut bits = BitWriter::default();
        write_value(&mut bits, value, k, escape_bits);
        let length = bits.bit_len();
        bits.align();
        (bits.into_bytes(), length)
    }

    #[test]
    fn folds_residuals_into_unsigned_values() {
        assert_eq!(
            [0, -1, 1, -2, 2, i32::MIN, i32::MAX].map(fold),
            [0, 1, 2, 3, 4, u32::MAX, u32::MAX - 1]
        );
    }

    #[test]
    fn codes_values_as_the_decoder_reads_them() {
        // k = 1: the value in unary.
        assert_eq!(written(3, 1, 16), (vec![0b1110_0000], 4));
        // k = 3, divisor 7: 9 = 1 * 7 + 2 is "10" then 2 + 1 in three bits.
        assert_eq!(written(9, 3, 16), (vec![0b1001_1000], 5));
        // A zero remainder takes k - 1 zero bits.
        assert_eq!(written(7, 3, 16), (vec![0b1000_0000], 4));
        // A quotient above eight escapes: nine ones and the plain value.
        assert_eq!(
            written(1000, 2, 16),
            (vec![0xff, 0x81, 0xf4, 0x00], 25)
        );
    }

    #[test]
    fn parameters_follow_the_running_mean() {
        assert_eq!(parameter(INITIAL_HISTORY), 1);
        assert_eq!(parameter(512 * 13), 4);
        assert_eq!(parameter(u32::MAX >> 1), PARAMETER_LIMIT);
        assert_eq!(run_parameter(1), 7);
        assert_eq!(run_parameter(127), 3);
    }

    #[test]
    fn codes_a_zero_run_after_a_quiet_stretch() {
        let mut bits = BitWriter::default();
        write_residuals(&mut bits, &[0, 0, 0, 0, 5], 16);
        // 0 with k 1, then the mean (still 10) is quiet: a run of three zeros,
        // then 5's fold (10) less one.
        let mut expected = BitWriter::default();
        write_value(&mut expected, 0, 1, 16);
        write_value(&mut expected, 3, run_parameter(10), 16);
        write_value(&mut expected, 9, parameter(0), 16);
        assert_eq!(bits.bit_len(), expected.bit_len());
        bits.align();
        expected.align();
        assert_eq!(bits.into_bytes(), expected.into_bytes());
    }
}
