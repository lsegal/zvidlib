//! The spec §8.3.2 luma coefficient contexts AV1's encoder and both bounded
//! reference decoders derive identically, so the coefficient symbols each side
//! codes stay in step. Every function here is a pure function of the
//! neighbor state its caller already holds.

use crate::av1_cdf as cdf;

/// `getTXBSkipCtx` (spec §8.3.2) for a luma transform block, whose `top` and
/// `left` are the maxima of the neighboring cumulative level contexts across
/// the transform block's own width (`above_level`) and height (`left_level`)
/// in 4x4 units.
///
/// The specification's first case returns context 0 outright when the
/// transform covers the whole coding block, without consulting a neighbor at
/// all. Every coding block zvidlib codes is square, so that is exactly
/// `tx_width >= block_width`.
#[inline]
pub fn txb_skip_ctx(
    above_level: &[u8],
    left_level: &[u8],
    block_width: usize,
    tx_width: usize,
) -> usize {
    if tx_width >= block_width {
        return 0;
    }
    let top = above_level.iter().copied().max().map_or(0, i32::from);
    let left = left_level.iter().copied().max().map_or(0, i32::from);
    if top == 0 && left == 0 {
        1
    } else if top == 0 || left == 0 {
        2 + usize::from(top.max(left) > 3)
    } else if top.max(left) <= 3 {
        4
    } else if top.min(left) <= 3 {
        5
    } else {
        6
    }
}

/// `getDcSignCtx` (spec §8.3.2) over the DC sign categories (`0` zero, `1`
/// negative, `2` positive) of the above and left 4x4 units a transform block
/// covers, shared by every plane.
#[inline]
pub fn dc_sign_ctx(above_dc: &[u8], left_dc: &[u8]) -> usize {
    let mut sum = 0i32;
    for &category in above_dc.iter().chain(left_dc.iter()) {
        if category == 1 {
            sum -= 1;
        } else if category == 2 {
            sum += 1;
        }
    }
    if sum < 0 {
        1
    } else if sum > 0 {
        2
    } else {
        0
    }
}

/// `get_lower_levels_ctx_eob` (spec §8.3.2): the last coded coefficient's
/// context is chosen by where it falls in the block's scan, so the thresholds
/// scale with the block's coefficient `count` rather than being fixed at
/// TX_4X4's 2 and 4.
#[inline]
pub fn coeff_base_eob_ctx(coefficient: usize, count: usize) -> usize {
    if coefficient == 0 {
        0
    } else if coefficient <= count / 8 {
        1
    } else if coefficient <= count / 4 {
        2
    } else {
        3
    }
}

/// Sums `min(|level|, cap)` over the in-block neighbors of `(row, column)`
/// at `offsets`, for a `size x size` block of `levels`.
#[inline]
fn neighbor_magnitude(
    row: usize,
    column: usize,
    levels: &[i32],
    size: usize,
    offsets: &[(usize, usize)],
    cap: i32,
) -> i32 {
    let mut magnitude = 0i32;
    for &(delta_row, delta_column) in offsets {
        let (neighbor_row, neighbor_column) = (row + delta_row, column + delta_column);
        if neighbor_row < size && neighbor_column < size {
            magnitude += levels[neighbor_row * size + neighbor_column].abs().min(cap);
        }
    }
    magnitude
}

/// `getCoeffBaseCtx` (spec §8.3.2) for `TX_CLASS_2D`: the scalar reference
/// [`crate::av1_simd::coeff_contexts`] is a lane-by-lane transliteration of.
/// `levels` holds the block's coefficient levels; only their magnitudes are
/// read.
#[inline]
pub fn coeff_base_ctx(position: usize, levels: &[i32], size: usize) -> usize {
    let (row, column) = (position / size, position % size);
    if row == 0 && column == 0 {
        return 0;
    }
    let magnitude = neighbor_magnitude(
        row,
        column,
        levels,
        size,
        &cdf::SIG_REF_DIFF_OFFSET_2D,
        3,
    );
    let context = (((magnitude + 1) >> 1).min(4)) as usize;
    context + cdf::coeff_base_ctx_offset(row, column)
}

/// `getCoeffBrCtx` (spec §8.3.2) for `TX_CLASS_2D`, the other half of the
/// scalar reference described on [`coeff_base_ctx`].
#[inline]
pub fn coeff_br_ctx(position: usize, levels: &[i32], size: usize) -> usize {
    let (row, column) = (position / size, position % size);
    let magnitude = neighbor_magnitude(row, column, levels, size, &cdf::MAG_REF_OFFSET_2D, 15);
    let magnitude = (((magnitude + 1) >> 1).min(6)) as usize;
    if position == 0 {
        magnitude
    } else if row < 2 && column < 2 {
        magnitude + 7
    } else {
        magnitude + 14
    }
}
