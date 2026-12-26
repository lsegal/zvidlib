//! The sample type the encoder codes: `u8` for 8-bit AV1 Main and `u16` for 10-bit Main
//! (`high_bitdepth = 1`).
//!
//! Every coding decision is the same arithmetic at either depth; what changes with `BitDepth` is
//! the range a sample is clipped to, the DC prediction a block without neighbors uses
//! (`1 << (BitDepth - 1)`), the dequantization tables (§7.12.2) and the inverse transform's
//! clamps (§7.12.3, §7.13.3), and the motion compensation's final clip (§7.11.3.4). The 8-bit
//! sample keeps the vector kernels it always used; the 10-bit one runs their scalar equivalents.

use crate::av1_intra::{Av1TxType, get_ac_quant_at, get_dc_quant_at, inverse_transform_at};
use crate::av1_intra_pred::add_residual_row;
use crate::av1_mc::{InterpFilter, McContext, RefPlane};

/// One coded sample.
pub(crate) trait Pixel:
    Copy + Default + Eq + Ord + std::fmt::Debug + Send + Sync + Into<i32> + Into<u32> + 'static
{
    /// `BitDepth`.
    const BIT_DEPTH: u32;
    /// `(1 << BitDepth) - 1`, the largest sample.
    const MAX_SAMPLE: i32 = (1 << Self::BIT_DEPTH) - 1;

    /// `value` clipped to `0..=MAX_SAMPLE`.
    fn clip(value: i64) -> Self;

    /// `1 << (BitDepth - 1)`, the DC prediction of a block with neither neighbor (§7.11.2).
    fn mid() -> Self {
        Self::clip(1 << (Self::BIT_DEPTH - 1))
    }

    /// `get_dc_quant` (§7.12.2) at this bit depth.
    fn dc_quant(qindex: u8) -> i32 {
        get_dc_quant_at(qindex, Self::BIT_DEPTH)
    }

    /// `get_ac_quant` (§7.12.2) at this bit depth.
    fn ac_quant(qindex: u8) -> i32 {
        get_ac_quant_at(qindex, Self::BIT_DEPTH)
    }

    /// Dequantizes and inverse transforms one block at this bit depth.
    fn inverse_transform(
        levels: &[i32],
        size: usize,
        tx_type: Av1TxType,
        dc_quant: i32,
        ac_quant: i32,
    ) -> Vec<i16> {
        inverse_transform_at(levels, size, tx_type, dc_quant, ac_quant, Self::BIT_DEPTH)
    }

    /// Adds `residuals` to `row` in place, clipping to the sample range.
    fn add_residual_row(residuals: &[i16], row: &mut [Self]);

    /// The single-reference inter prediction (§7.11.3.4) of a `size x size` block whose
    /// full-sample position in `reference` (`width x height`, tightly packed) is `(x, y)` and
    /// whose 1/16-sample phases are `(subpel_x, subpel_y)`, through the regular filter.
    #[allow(clippy::too_many_arguments)]
    fn predict(
        mc: &mut McContext,
        reference: &[Self],
        width: usize,
        height: usize,
        x: i32,
        y: i32,
        size: usize,
        subpel_x: usize,
        subpel_y: usize,
    ) -> Vec<Self>;
}

impl Pixel for u8 {
    const BIT_DEPTH: u32 = 8;

    fn clip(value: i64) -> Self {
        value.clamp(0, 255) as u8
    }

    fn add_residual_row(residuals: &[i16], row: &mut [Self]) {
        add_residual_row(residuals, row);
    }

    fn predict(
        mc: &mut McContext,
        reference: &[Self],
        width: usize,
        height: usize,
        x: i32,
        y: i32,
        size: usize,
        subpel_x: usize,
        subpel_y: usize,
    ) -> Vec<Self> {
        let mut prediction = vec![0; size * size];
        mc.predict_single(
            RefPlane::new(reference, width, height),
            x,
            y,
            size,
            size,
            subpel_x,
            subpel_y,
            InterpFilter::Regular,
            &mut prediction,
            size,
        );
        prediction
    }
}

impl Pixel for u16 {
    const BIT_DEPTH: u32 = 10;

    fn clip(value: i64) -> Self {
        value.clamp(0, i64::from(Self::MAX_SAMPLE)) as u16
    }

    fn add_residual_row(residuals: &[i16], row: &mut [Self]) {
        assert_eq!(residuals.len(), row.len());
        for (sample, &residual) in row.iter_mut().zip(residuals) {
            *sample = Self::clip(i64::from(*sample) + i64::from(residual));
        }
    }

    fn predict(
        _mc: &mut McContext,
        reference: &[Self],
        width: usize,
        height: usize,
        x: i32,
        y: i32,
        size: usize,
        subpel_x: usize,
        subpel_y: usize,
    ) -> Vec<Self> {
        predict_scalar(reference, width, height, x, y, size, subpel_x, subpel_y)
    }
}

/// `InterRound0` and `InterRound1` (§7.11.3.2) of a single-reference prediction at 8 and 10 bits.
const INTER_ROUND0: u32 = 3;
const INTER_ROUND1: u32 = 11;

fn round2(value: i64, n: u32) -> i64 {
    (value + (1 << (n - 1))) >> n
}

/// The block inter prediction process (§7.11.3.4) for a single reference and the regular filter,
/// in plain integer arithmetic over any sample type: the horizontal pass over `size + 7`
/// reference rows rounded by `InterRound0`, then the vertical pass rounded by `InterRound1` and
/// clipped. Reference positions outside the plane are clamped to its edge, as the specification
/// reads them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_scalar<P: Pixel>(
    reference: &[P],
    width: usize,
    height: usize,
    x: i32,
    y: i32,
    size: usize,
    subpel_x: usize,
    subpel_y: usize,
) -> Vec<P> {
    let horizontal = InterpFilter::Regular.taps(size, subpel_x);
    let vertical = InterpFilter::Regular.taps(size, subpel_y);
    let sample = |sx: i32, sy: i32| -> i64 {
        let sx = sx.clamp(0, width as i32 - 1) as usize;
        let sy = sy.clamp(0, height as i32 - 1) as usize;
        i64::from(Into::<i32>::into(reference[sy * width + sx]))
    };
    let rows = size + 7;
    let mut intermediate = vec![0i64; rows * size];
    for r in 0..rows {
        let sy = y + r as i32 - 3;
        for c in 0..size {
            let sx = x + c as i32 - 3;
            let sum: i64 = (0..8)
                .map(|t| i64::from(horizontal[t]) * sample(sx + t as i32, sy))
                .sum();
            intermediate[r * size + c] = round2(sum, INTER_ROUND0);
        }
    }
    let mut prediction = Vec::with_capacity(size * size);
    for r in 0..size {
        for c in 0..size {
            let sum: i64 = (0..8)
                .map(|t| i64::from(vertical[t]) * intermediate[(r + t) * size + c])
                .sum();
            prediction.push(P::clip(round2(sum, INTER_ROUND1)));
        }
    }
    prediction
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scalar prediction 10-bit blocks use is the shared motion-compensation kernel 8-bit
    /// blocks use, sample for sample, on 8-bit content at every phase and across every edge.
    #[test]
    fn scalar_prediction_matches_the_shared_kernel() {
        let (width, height) = (23, 19);
        let mut state = 0x1234_5678_u32;
        let plane: Vec<u8> = (0..width * height)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        let mut mc = McContext::new();
        for size in [4usize, 8, 16] {
            for (x, y) in [
                (0, 0),
                (-5, 3),
                (width as i32 - 6, height as i32 - 2),
                (7, -9),
            ] {
                for subpel_x in [0, 3, 8, 15] {
                    for subpel_y in [0, 5, 8, 12] {
                        let shared = u8::predict(
                            &mut mc, &plane, width, height, x, y, size, subpel_x, subpel_y,
                        );
                        let scalar =
                            predict_scalar(&plane, width, height, x, y, size, subpel_x, subpel_y);
                        assert_eq!(shared, scalar, "{size} at ({x}, {y}) {subpel_x}/{subpel_y}");
                    }
                }
            }
        }
    }

    #[test]
    fn ten_bit_samples_clip_to_1023() {
        assert_eq!(u16::clip(2000), 1023);
        assert_eq!(u16::clip(-4), 0);
        assert_eq!(u16::mid(), 512);
        assert_eq!(u8::mid(), 128);
        let mut row = [1000_u16, 3, 512];
        u16::add_residual_row(&[100, -10, 7], &mut row);
        assert_eq!(row, [1023, 0, 519]);
    }
}
