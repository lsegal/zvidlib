//! Reconstruction kernels: the two-dimensional inverse transforms (section
//! 8.7.2 of the VP9 specification), the intra predictors (section 8.5.1)
//! and the sub-pixel convolution of inter prediction (section 8.5.2.3).
//!
//! The kernels reproduce libvpx's C implementations, including the
//! shortcuts its decoder takes on the end-of-block position, so that every
//! intermediate value rounds the way the reference decoder's does.

use super::highbd_idct1d;
use super::idct1d::{iadst4, iadst8, iadst16, idct4, idct8, idct16, idct32};
use super::pixel::Pixel;
use crate::vp9_simd;

pub const DCT_DCT: u8 = 0;
pub const ADST_DCT: u8 = 1;
pub const DCT_ADST: u8 = 2;

#[inline]
fn clip_pixel_add(dest: u8, residual: i32) -> u8 {
    (i32::from(dest) + residual).clamp(0, 255) as u8
}

#[inline]
fn round_power_of_two(value: i32, bits: u32) -> i32 {
    (value + (1 << (bits - 1))) >> bits
}

type Transform1d = fn(&[i32], &mut [i32]);

/// Applies a separable inverse transform of size `n` to `input` and adds
/// the result to `dest`. Only the first `rows` rows of `input` are
/// transformed; libvpx skips the rest when the end-of-block position
/// guarantees they are zero.
#[allow(clippy::too_many_arguments)]
fn inverse_2d(
    input: &[i32],
    dest: &mut [u8],
    stride: usize,
    n: usize,
    rows: usize,
    row_transform: Transform1d,
    column_transform: Transform1d,
    shift: u32,
    skip_zero_rows: bool,
) {
    match n {
        4 => inverse_2d_n::<4>(
            input,
            dest,
            stride,
            rows,
            row_transform,
            column_transform,
            shift,
            skip_zero_rows,
        ),
        8 => inverse_2d_n::<8>(
            input,
            dest,
            stride,
            rows,
            row_transform,
            column_transform,
            shift,
            skip_zero_rows,
        ),
        16 => inverse_2d_n::<16>(
            input,
            dest,
            stride,
            rows,
            row_transform,
            column_transform,
            shift,
            skip_zero_rows,
        ),
        _ => inverse_2d_n::<32>(
            input,
            dest,
            stride,
            rows,
            row_transform,
            column_transform,
            shift,
            skip_zero_rows,
        ),
    }
}

/// [`inverse_2d`] for one size, so the intermediate is only as large as the
/// block.
#[allow(clippy::too_many_arguments)]
fn inverse_2d_n<const N: usize>(
    input: &[i32],
    dest: &mut [u8],
    stride: usize,
    rows: usize,
    row_transform: Transform1d,
    column_transform: Transform1d,
    shift: u32,
    skip_zero_rows: bool,
) {
    let mut out = [[0i32; N]; N];
    for (row, output) in out.iter_mut().enumerate().take(rows) {
        let input_row = &input[row * N..row * N + N];
        if skip_zero_rows && input_row.iter().fold(0i16, |acc, &v| acc | v as i16) == 0 {
            continue;
        }
        row_transform(input_row, output);
    }
    let mut column = [0i32; N];
    let mut result = [0i32; N];
    for x in 0..N {
        for y in 0..N {
            column[y] = out[y][x];
        }
        column_transform(&column, &mut result);
        for y in 0..N {
            let pixel = &mut dest[y * stride + x];
            *pixel = clip_pixel_add(*pixel, round_power_of_two(result[y], shift));
        }
    }
}

/// The DC-only shortcut every DCT size takes when `eob == 1`.
fn idct_dc_only(input: &[i32], dest: &mut [u8], stride: usize, n: usize, shift: u32) {
    let round = |x: i64| (x + (1 << 13)) >> 14;
    let out = round(i64::from(input[0] as i16) * 11585) as i32;
    let out = round(i64::from(out) * 11585) as i32;
    let a1 = round_power_of_two(out, shift);
    for y in 0..n {
        for pixel in &mut dest[y * stride..y * stride + n] {
            *pixel = clip_pixel_add(*pixel, a1);
        }
    }
}

/// The 4x4 inverse Walsh-Hadamard transform of lossless frames
/// (`vpx_iwht4x4_16_add` and its DC-only form).
fn iwht4x4_add(input: &[i32], dest: &mut [u8], stride: usize, eob: usize) {
    if eob <= 1 {
        let mut a1 = input[0] >> 2;
        let e1 = a1 >> 1;
        a1 -= e1;
        let tmp = [a1, e1, e1, e1];
        for x in 0..4 {
            let e1 = tmp[x] >> 1;
            let a1 = tmp[x] - e1;
            dest[x] = clip_pixel_add(dest[x], a1);
            for y in 1..4 {
                dest[y * stride + x] = clip_pixel_add(dest[y * stride + x], e1);
            }
        }
        return;
    }
    let mut output = [0i32; 16];
    for row in 0..4 {
        let ip = &input[row * 4..row * 4 + 4];
        let mut a1 = ip[0] >> 2;
        let mut c1 = ip[1] >> 2;
        let mut d1 = ip[2] >> 2;
        let mut b1 = ip[3] >> 2;
        a1 += c1;
        d1 -= b1;
        let e1 = (a1 - d1) >> 1;
        b1 = e1 - b1;
        c1 = e1 - c1;
        a1 -= b1;
        d1 += c1;
        output[row * 4..row * 4 + 4].copy_from_slice(&[a1, b1, c1, d1]);
    }
    for x in 0..4 {
        let mut a1 = output[x];
        let mut c1 = output[4 + x];
        let mut d1 = output[8 + x];
        let mut b1 = output[12 + x];
        a1 += c1;
        d1 -= b1;
        let e1 = (a1 - d1) >> 1;
        b1 = e1 - b1;
        c1 = e1 - c1;
        a1 -= b1;
        d1 += c1;
        for (y, value) in [a1, b1, c1, d1].into_iter().enumerate() {
            dest[y * stride + x] = clip_pixel_add(dest[y * stride + x], value);
        }
    }
}

/// Inverse transforms one transform block's dequantized coefficients and
/// adds them to the prediction in `dest`, choosing the same kernels as
/// libvpx's `inverse_transform_block_inter`/`_intra` for the given
/// end-of-block position.
///
/// Runs the vector kernels of [`crate::vp9_simd`] where the host has them,
/// and [`inverse_transform_add_scalar`], which they reproduce exactly,
/// everywhere else.
#[doc(hidden)]
pub fn inverse_transform_add(
    coefficients: &[i32],
    dest: &mut [u8],
    stride: usize,
    tx_size: u8,
    tx_type: u8,
    eob: usize,
    lossless: bool,
) {
    if !vp9_simd::inverse_transform_add(
        vp9_simd::active_isa(),
        coefficients,
        dest,
        stride,
        tx_size,
        tx_type,
        eob,
        lossless,
    ) {
        inverse_transform_add_scalar(coefficients, dest, stride, tx_size, tx_type, eob, lossless);
    }
}

/// The scalar reference for [`inverse_transform_add`].
pub fn inverse_transform_add_scalar(
    coefficients: &[i32],
    dest: &mut [u8],
    stride: usize,
    tx_size: u8,
    tx_type: u8,
    eob: usize,
    lossless: bool,
) {
    if lossless {
        iwht4x4_add(coefficients, dest, stride, eob);
        return;
    }
    let (n, shift): (usize, u32) = match tx_size {
        0 => (4, 4),
        1 => (8, 5),
        2 => (16, 6),
        _ => (32, 6),
    };
    if tx_type == DCT_DCT || tx_size == 3 {
        if eob == 1 {
            idct_dc_only(coefficients, dest, stride, n, shift);
            return;
        }
        let (transform, rows): (Transform1d, usize) = match tx_size {
            0 => (idct4, 4),
            1 => (idct8, if eob <= 12 { 4 } else { 8 }),
            2 => (
                idct16,
                if eob <= 10 {
                    4
                } else if eob <= 38 {
                    8
                } else {
                    16
                },
            ),
            _ => (
                idct32,
                if eob <= 34 {
                    8
                } else if eob <= 135 {
                    16
                } else {
                    32
                },
            ),
        };
        let skip_zero_rows = tx_size == 3 && rows == 32;
        inverse_2d(
            coefficients,
            dest,
            stride,
            n,
            rows,
            transform,
            transform,
            shift,
            skip_zero_rows,
        );
        return;
    }
    let (dct, adst): (Transform1d, Transform1d) = match tx_size {
        0 => (idct4, iadst4),
        1 => (idct8, iadst8),
        _ => (idct16, iadst16),
    };
    // `tx_type` names the vertical (column) transform first.
    let (column_transform, row_transform) = match tx_type {
        ADST_DCT => (adst, dct),
        DCT_ADST => (dct, adst),
        _ => (adst, adst),
    };
    inverse_2d(
        coefficients,
        dest,
        stride,
        n,
        n,
        row_transform,
        column_transform,
        shift,
        false,
    );
}

/// `highbd_clip_pixel_add`: `HIGHBD_WRAPLOW` then a clip to the bit depth.
#[inline]
fn highbd_clip_pixel_add(dest: u16, residual: i64, max: i64) -> u16 {
    (i64::from(dest) + i64::from(residual as i32)).clamp(0, max) as u16
}

/// `ROUND_POWER_OF_TWO` on a `tran_low_t`, in C's 32-bit arithmetic.
#[inline]
fn round_power_of_two_wrapping(value: i32, bits: u32) -> i32 {
    value.wrapping_add(1 << (bits - 1)) >> bits
}

/// [`inverse_transform_add_scalar`] for samples of `bit_depth` bits: the
/// kernels libvpx's `vp9_highbd_iht*_add` and `vp9_highbd_idct*_add` choose
/// for the end-of-block position, the same choices the 8-bit decoder makes,
/// with the transforms of `vp9_dec::highbd_idct1d`.
#[allow(clippy::too_many_arguments)]
pub fn inverse_transform_add_high(
    coefficients: &[i32],
    dest: &mut [u16],
    stride: usize,
    tx_size: u8,
    tx_type: u8,
    eob: usize,
    lossless: bool,
    bit_depth: u8,
) {
    let max = (1i64 << bit_depth) - 1;
    if lossless {
        highbd_iwht4x4_add(coefficients, dest, stride, eob, max);
        return;
    }
    let (n, shift): (usize, u32) = match tx_size {
        0 => (4, 4),
        1 => (8, 5),
        2 => (16, 6),
        _ => (32, 6),
    };
    if tx_type == DCT_DCT || tx_size == 3 {
        if eob == 1 {
            // `vpx_highbd_idctNxN_1_add_c`.
            let round = |x: i64| (x + (1 << 13)) >> 14;
            let out = round(i64::from(coefficients[0]) * 11585) as i32;
            let out = round(i64::from(out) * 11585) as i32;
            let a1 = i64::from(round_power_of_two_wrapping(out, shift));
            for y in 0..n {
                for pixel in &mut dest[y * stride..y * stride + n] {
                    *pixel = highbd_clip_pixel_add(*pixel, a1, max);
                }
            }
            return;
        }
        let (transform, rows): (Transform1d, usize) = match tx_size {
            0 => (highbd_idct1d::idct4, 4),
            1 => (highbd_idct1d::idct8, if eob <= 12 { 4 } else { 8 }),
            2 => (
                highbd_idct1d::idct16,
                if eob <= 10 {
                    4
                } else if eob <= 38 {
                    8
                } else {
                    16
                },
            ),
            _ => (
                highbd_idct1d::idct32,
                if eob <= 34 {
                    8
                } else if eob <= 135 {
                    16
                } else {
                    32
                },
            ),
        };
        let skip_zero_rows = tx_size == 3 && rows == 32;
        highbd_inverse_2d(
            coefficients,
            dest,
            stride,
            n,
            rows,
            transform,
            transform,
            shift,
            skip_zero_rows,
            max,
        );
        return;
    }
    let (dct, adst): (Transform1d, Transform1d) = match tx_size {
        0 => (highbd_idct1d::idct4, highbd_idct1d::iadst4),
        1 => (highbd_idct1d::idct8, highbd_idct1d::iadst8),
        _ => (highbd_idct1d::idct16, highbd_idct1d::iadst16),
    };
    let (column_transform, row_transform) = match tx_type {
        ADST_DCT => (adst, dct),
        DCT_ADST => (dct, adst),
        _ => (adst, adst),
    };
    highbd_inverse_2d(
        coefficients,
        dest,
        stride,
        n,
        n,
        row_transform,
        column_transform,
        shift,
        false,
        max,
    );
}

/// [`inverse_2d`] at high bit depth.
#[allow(clippy::too_many_arguments)]
fn highbd_inverse_2d(
    input: &[i32],
    dest: &mut [u16],
    stride: usize,
    n: usize,
    rows: usize,
    row_transform: Transform1d,
    column_transform: Transform1d,
    shift: u32,
    skip_zero_rows: bool,
    max: i64,
) {
    let mut out = [0i32; 32 * 32];
    for row in 0..rows {
        let input_row = &input[row * n..row * n + n];
        // `vpx_highbd_idct32x32_1024_add_c` ORs the 32-bit coefficients.
        if skip_zero_rows && input_row.iter().fold(0i32, |acc, &v| acc | v) == 0 {
            continue;
        }
        row_transform(input_row, &mut out[row * n..row * n + n]);
    }
    let mut column = [0i32; 32];
    let mut result = [0i32; 32];
    for x in 0..n {
        for y in 0..n {
            column[y] = out[y * n + x];
        }
        column_transform(&column[..n], &mut result[..n]);
        for y in 0..n {
            let pixel = &mut dest[y * stride + x];
            *pixel = highbd_clip_pixel_add(
                *pixel,
                i64::from(round_power_of_two_wrapping(result[y], shift)),
                max,
            );
        }
    }
}

/// `vpx_highbd_iwht4x4_16_add_c` and its DC-only form.
fn highbd_iwht4x4_add(input: &[i32], dest: &mut [u16], stride: usize, eob: usize, max: i64) {
    let wrap = |x: i64| i64::from(x as i32);
    if eob <= 1 {
        let mut a1 = i64::from(input[0]) >> 2;
        let e1 = a1 >> 1;
        a1 -= e1;
        let tmp = [wrap(a1), wrap(e1), wrap(e1), wrap(e1)];
        for x in 0..4 {
            let e1 = tmp[x] >> 1;
            let a1 = tmp[x] - e1;
            dest[x] = highbd_clip_pixel_add(dest[x], a1, max);
            for y in 1..4 {
                dest[y * stride + x] = highbd_clip_pixel_add(dest[y * stride + x], e1, max);
            }
        }
        return;
    }
    let mut output = [0i64; 16];
    for row in 0..4 {
        let ip = &input[row * 4..row * 4 + 4];
        let mut a1 = i64::from(ip[0]) >> 2;
        let mut c1 = i64::from(ip[1]) >> 2;
        let mut d1 = i64::from(ip[2]) >> 2;
        let mut b1 = i64::from(ip[3]) >> 2;
        a1 += c1;
        d1 -= b1;
        let e1 = (a1 - d1) >> 1;
        b1 = e1 - b1;
        c1 = e1 - c1;
        a1 -= b1;
        d1 += c1;
        output[row * 4..row * 4 + 4].copy_from_slice(&[wrap(a1), wrap(b1), wrap(c1), wrap(d1)]);
    }
    for x in 0..4 {
        let mut a1 = output[x];
        let mut c1 = output[4 + x];
        let mut d1 = output[8 + x];
        let mut b1 = output[12 + x];
        a1 += c1;
        d1 -= b1;
        let e1 = (a1 - d1) >> 1;
        b1 = e1 - b1;
        c1 = e1 - c1;
        a1 -= b1;
        d1 += c1;
        for (y, value) in [a1, b1, c1, d1].into_iter().enumerate() {
            dest[y * stride + x] = highbd_clip_pixel_add(dest[y * stride + x], value, max);
        }
    }
}

/// The prediction mode numbering of the bitstream.
pub const DC_PRED: u8 = 0;
pub const V_PRED: u8 = 1;
pub const H_PRED: u8 = 2;
pub const D45_PRED: u8 = 3;
pub const D135_PRED: u8 = 4;
pub const D117_PRED: u8 = 5;
pub const D207_PRED: u8 = 7;
pub const D63_PRED: u8 = 8;
pub const TM_PRED: u8 = 9;

#[inline]
fn avg2<P: Pixel>(a: P, b: P) -> P {
    P::from_i32((a.to_i32() + b.to_i32() + 1) >> 1)
}

#[inline]
fn avg3<P: Pixel>(a: P, b: P, c: P) -> P {
    P::from_i32((a.to_i32() + 2 * b.to_i32() + c.to_i32() + 2) >> 2)
}

/// Edge pixels for one intra prediction: `above[0]` is the above-left
/// pixel and `above[1..=2 * bs]` the row above, `left[..bs]` the column to
/// the left.
pub struct IntraEdges<P = u8> {
    pub above: [P; 65],
    pub left: [P; 32],
}

/// Fills a `bs`x`bs` block of `dest` with the intra prediction `mode`
/// (libvpx's `vpx_*_predictor_NxN`, with the DC variant chosen by edge
/// availability as `build_intra_predictors` does).
///
/// Runs the vector kernels of [`crate::vp9_simd`] where the host has them,
/// and [`predict_intra_scalar`], which they reproduce exactly, everywhere
/// else.
pub fn predict_intra(
    dest: &mut [u8],
    stride: usize,
    bs: usize,
    mode: u8,
    edges: &IntraEdges,
    have_left: bool,
    have_above: bool,
) {
    if !vp9_simd::predict_intra(
        vp9_simd::active_isa(),
        dest,
        stride,
        bs,
        mode,
        &edges.above,
        &edges.left,
        have_left,
        have_above,
    ) {
        predict_intra_scalar(dest, stride, bs, mode, edges, have_left, have_above);
    }
}

/// The scalar reference for [`predict_intra`].
pub fn predict_intra_scalar(
    dest: &mut [u8],
    stride: usize,
    bs: usize,
    mode: u8,
    edges: &IntraEdges,
    have_left: bool,
    have_above: bool,
) {
    predict_intra_generic(dest, stride, bs, mode, edges, have_left, have_above, 8);
}

/// [`predict_intra_scalar`] for samples of `bit_depth` bits: libvpx's
/// `vpx_highbd_*_predictor` family, which only differs from the 8-bit one in
/// the DC value with no edges (`128 << (bit_depth - 8)`) and the range TM
/// clips to.
#[allow(clippy::too_many_arguments)]
pub fn predict_intra_generic<P: Pixel>(
    dest: &mut [P],
    stride: usize,
    bs: usize,
    mode: u8,
    edges: &IntraEdges<P>,
    have_left: bool,
    have_above: bool,
    bit_depth: u8,
) {
    let max = (1i32 << bit_depth) - 1;
    let above = |i: isize| edges.above[(i + 1) as usize];
    let left = &edges.left;
    match mode {
        DC_PRED => {
            let value = match (have_left, have_above) {
                (false, false) => 128 << (bit_depth - 8),
                (true, false) => {
                    let sum: i32 = left[..bs].iter().map(|&v| v.to_i32()).sum();
                    (sum + (bs as i32 >> 1)) / bs as i32
                }
                (false, true) => {
                    let sum: i32 = edges.above[1..=bs].iter().map(|&v| v.to_i32()).sum();
                    (sum + (bs as i32 >> 1)) / bs as i32
                }
                (true, true) => {
                    let sum: i32 = left[..bs]
                        .iter()
                        .chain(&edges.above[1..=bs])
                        .map(|&v| v.to_i32())
                        .sum();
                    let count = 2 * bs as i32;
                    (sum + (count >> 1)) / count
                }
            };
            let value = P::from_i32(value);
            for y in 0..bs {
                dest[y * stride..y * stride + bs].fill(value);
            }
        }
        V_PRED => {
            for y in 0..bs {
                dest[y * stride..y * stride + bs].copy_from_slice(&edges.above[1..=bs]);
            }
        }
        H_PRED => {
            for y in 0..bs {
                dest[y * stride..y * stride + bs].fill(left[y]);
            }
        }
        TM_PRED => {
            let top_left = above(-1).to_i32();
            for y in 0..bs {
                for x in 0..bs {
                    dest[y * stride + x] = P::from_i32(
                        (left[y].to_i32() + above(x as isize).to_i32() - top_left).clamp(0, max),
                    );
                }
            }
        }
        D45_PRED => {
            // The specification's form, which equals libvpx's 4x4 kernel and,
            // because larger blocks never see the above-right pixels (they
            // are replicated), its generic one.
            for y in 0..bs {
                for x in 0..bs {
                    let i = (x + y) as isize;
                    dest[y * stride + x] = if x + y + 2 < 2 * bs {
                        avg3(above(i), above(i + 1), above(i + 2))
                    } else {
                        above(2 * bs as isize - 1)
                    };
                }
            }
        }
        D63_PRED => {
            for y in 0..bs {
                for x in 0..bs {
                    let i = (y / 2 + x) as isize;
                    dest[y * stride + x] = if y & 1 == 1 {
                        avg3(above(i), above(i + 1), above(i + 2))
                    } else {
                        avg2(above(i), above(i + 1))
                    };
                }
            }
        }
        D207_PRED => {
            // libvpx's `d207_predictor`.
            let mut block = [[P::default(); 32]; 32];
            for r in 0..bs - 1 {
                block[r][0] = avg2(left[r], left[r + 1]);
            }
            block[bs - 1][0] = left[bs - 1];
            for r in 0..bs - 2 {
                block[r][1] = avg3(left[r], left[r + 1], left[r + 2]);
            }
            block[bs - 2][1] = avg3(left[bs - 2], left[bs - 1], left[bs - 1]);
            block[bs - 1][1] = left[bs - 1];
            for c in 2..bs {
                block[bs - 1][c] = left[bs - 1];
            }
            for r in (0..bs - 1).rev() {
                for c in 2..bs {
                    block[r][c] = block[r + 1][c - 2];
                }
            }
            for y in 0..bs {
                dest[y * stride..y * stride + bs].copy_from_slice(&block[y][..bs]);
            }
        }
        D117_PRED => {
            // libvpx's `d117_predictor`.
            let mut block = [[P::default(); 32]; 32];
            for c in 0..bs {
                block[0][c] = avg2(above(c as isize - 1), above(c as isize));
            }
            block[1][0] = avg3(left[0], above(-1), above(0));
            for c in 1..bs {
                block[1][c] = avg3(
                    above(c as isize - 2),
                    above(c as isize - 1),
                    above(c as isize),
                );
            }
            block[2][0] = avg3(above(-1), left[0], left[1]);
            for r in 3..bs {
                block[r][0] = avg3(left[r - 3], left[r - 2], left[r - 1]);
            }
            for r in 2..bs {
                for c in 1..bs {
                    block[r][c] = block[r - 2][c - 1];
                }
            }
            for y in 0..bs {
                dest[y * stride..y * stride + bs].copy_from_slice(&block[y][..bs]);
            }
        }
        D135_PRED => {
            // libvpx's `d135_predictor`.
            let mut border = [P::default(); 63];
            for i in 0..bs - 2 {
                border[i] = avg3(left[bs - 3 - i], left[bs - 2 - i], left[bs - 1 - i]);
            }
            border[bs - 2] = avg3(above(-1), left[0], left[1]);
            border[bs - 1] = avg3(left[0], above(-1), above(0));
            border[bs] = avg3(above(-1), above(0), above(1));
            for i in 0..bs - 2 {
                border[bs + 1 + i] = avg3(
                    above(i as isize),
                    above(i as isize + 1),
                    above(i as isize + 2),
                );
            }
            for y in 0..bs {
                dest[y * stride..y * stride + bs]
                    .copy_from_slice(&border[bs - 1 - y..2 * bs - 1 - y]);
            }
        }
        _ => {
            // D153: libvpx's `d153_predictor`.
            let mut block = [[P::default(); 32]; 32];
            block[0][0] = avg2(above(-1), left[0]);
            for r in 1..bs {
                block[r][0] = avg2(left[r - 1], left[r]);
            }
            block[0][1] = avg3(left[0], above(-1), above(0));
            block[1][1] = avg3(above(-1), left[0], left[1]);
            for r in 2..bs {
                block[r][1] = avg3(left[r - 2], left[r - 1], left[r]);
            }
            for c in 0..bs - 2 {
                block[0][c + 2] = avg3(
                    above(c as isize - 1),
                    above(c as isize),
                    above(c as isize + 1),
                );
            }
            for r in 1..bs {
                for c in 0..bs - 2 {
                    block[r][c + 2] = block[r - 1][c];
                }
            }
            for y in 0..bs {
                dest[y * stride..y * stride + bs].copy_from_slice(&block[y][..bs]);
            }
        }
    }
}

/// One libvpx `InterpKernel` table: 16 sub-pixel phases of 8 taps.
pub type Kernel = [[i16; 8]; 16];

/// The separable 8-tap convolution of `vpx_convolve8_c` and its scaled
/// variants, writing `w`x`h` pixels to `dest`. `src[origin]` is the
/// integer position of the first output pixel, and the window must reach
/// three pixels left of and above it and four right of and below the last
/// tap. The horizontal pass produces `(((h - 1) * y_step + y_frac) >> 4) + 8`
/// rows starting three rows above the origin, the intermediate libvpx clips
/// to 8 bits before the vertical pass. Positions are in 1/16 pixel.
///
/// A phase-zero tap set is the identity, which is why libvpx's copy and
/// one-dimensional convolutions give what this would; whole-pixel
/// directions take those shortcuts here too.
///
/// Runs the vector kernels of [`crate::vp9_simd`] where the host has them,
/// and [`convolve_scalar`], which they reproduce exactly, everywhere else.
#[allow(clippy::too_many_arguments)]
pub fn convolve(
    src: &[u8],
    origin: usize,
    src_stride: usize,
    dest: &mut [u8],
    stride: usize,
    w: usize,
    h: usize,
    filter: ConvolveFilter<'_>,
    temp: &mut [u8; 64 * 135],
) {
    let ConvolveFilter {
        kernel,
        x_frac,
        x_step,
        y_frac,
        y_step,
        average,
    } = filter;
    let vectorized = vp9_simd::convolve(
        vp9_simd::active_isa(),
        src,
        origin,
        src_stride,
        dest,
        stride,
        w,
        h,
        kernel,
        x_frac,
        x_step,
        y_frac,
        y_step,
        average,
        temp,
    );
    if !vectorized {
        convolve_scalar(src, origin, src_stride, dest, stride, w, h, filter, temp);
    }
}

/// The filter, sub-pixel positions and steps of one [`convolve`]: the
/// `InterpKernel`, `x0_q4`/`x_step_q4` and `y0_q4`/`y_step_q4` of libvpx's
/// `vpx_convolve8_c` family, in 1/16 pixel, and whether the result is
/// averaged into `dest` (`vpx_convolve8_avg_c`) rather than stored.
#[derive(Clone, Copy, Debug)]
pub struct ConvolveFilter<'a> {
    pub kernel: &'a Kernel,
    pub x_frac: i32,
    pub x_step: i32,
    pub y_frac: i32,
    pub y_step: i32,
    pub average: bool,
}

/// The scalar reference for [`convolve`].
#[allow(clippy::too_many_arguments)]
pub fn convolve_scalar(
    src: &[u8],
    origin: usize,
    src_stride: usize,
    dest: &mut [u8],
    stride: usize,
    w: usize,
    h: usize,
    filter: ConvolveFilter<'_>,
    temp: &mut [u8; 64 * 135],
) {
    let ConvolveFilter {
        kernel,
        x_frac,
        x_step,
        y_frac,
        y_step,
        average,
    } = filter;
    convolve_generic(
        src, origin, src_stride, dest, stride, w, h, kernel, x_frac, x_step, y_frac, y_step,
        average, temp, 8,
    );
}

/// [`convolve_scalar`] for samples of `bit_depth` bits: libvpx's
/// `vpx_highbd_convolve8_c` family, which clips the intermediate and the
/// output to the bit depth instead of to 8 bits.
#[allow(clippy::too_many_arguments)]
pub fn convolve_generic<P: Pixel>(
    src: &[P],
    origin: usize,
    src_stride: usize,
    dest: &mut [P],
    stride: usize,
    w: usize,
    h: usize,
    kernel: &Kernel,
    x_frac: i32,
    x_step: i32,
    y_frac: i32,
    y_step: i32,
    average: bool,
    temp: &mut [P; 64 * 135],
    bit_depth: u8,
) {
    let max = (1i32 << bit_depth) - 1;
    #[inline]
    fn store<P: Pixel>(pixel: &mut P, value: P, average: bool) {
        *pixel = if average {
            P::from_i32((pixel.to_i32() + value.to_i32() + 1) >> 1)
        } else {
            value
        };
    }
    #[inline]
    fn filter<P: Pixel>(pixels: &[P], taps: &[i16; 8], max: i32) -> P {
        let mut sum = 0i32;
        for k in 0..8 {
            sum += pixels[k].to_i32() * i32::from(taps[k]);
        }
        P::from_i32(((sum + 64) >> 7).clamp(0, max))
    }
    let whole_x = x_frac == 0 && x_step == 16;
    let whole_y = y_frac == 0 && y_step == 16;

    if whole_x && whole_y {
        for y in 0..h {
            let line = &src[origin + y * src_stride..][..w];
            let out = &mut dest[y * stride..][..w];
            if average {
                for (pixel, &value) in out.iter_mut().zip(line) {
                    store(pixel, value, true);
                }
            } else {
                out.copy_from_slice(line);
            }
        }
        return;
    }
    if whole_y {
        for y in 0..h {
            let line = &src[origin + y * src_stride - 3..];
            let out = &mut dest[y * stride..][..w];
            let mut x_q4 = x_frac;
            for pixel in out {
                let base = (x_q4 >> 4) as usize;
                store(
                    pixel,
                    filter(&line[base..base + 8], &kernel[(x_q4 & 15) as usize], max),
                    average,
                );
                x_q4 += x_step;
            }
        }
        return;
    }
    if whole_x {
        let top = origin - 3 * src_stride;
        let mut y_q4 = y_frac;
        for y in 0..h {
            let base = top + (y_q4 >> 4) as usize * src_stride;
            let taps = &kernel[(y_q4 & 15) as usize];
            let out = &mut dest[y * stride..y * stride + w];
            for (x, pixel) in out.iter_mut().enumerate() {
                let mut sum = 0i32;
                for (k, &tap) in taps.iter().enumerate() {
                    sum += src[base + k * src_stride + x].to_i32() * i32::from(tap);
                }
                store(pixel, P::from_i32(((sum + 64) >> 7).clamp(0, max)), average);
            }
            y_q4 += y_step;
        }
        return;
    }

    let intermediate_height = ((((h as i32 - 1) * y_step + y_frac) >> 4) + 8) as usize;
    let top = origin - 3 * src_stride - 3;
    for row in 0..intermediate_height {
        let line = &src[top + row * src_stride..];
        let mut x_q4 = x_frac;
        for x in 0..w {
            let base = (x_q4 >> 4) as usize;
            temp[row * 64 + x] = filter(&line[base..base + 8], &kernel[(x_q4 & 15) as usize], max);
            x_q4 += x_step;
        }
    }
    let mut y_q4 = y_frac;
    for y in 0..h {
        let base = (y_q4 >> 4) as usize;
        let taps = &kernel[(y_q4 & 15) as usize];
        let out = &mut dest[y * stride..y * stride + w];
        for (x, pixel) in out.iter_mut().enumerate() {
            let mut sum = 0i32;
            for (k, &tap) in taps.iter().enumerate() {
                sum += temp[(base + k) * 64 + x].to_i32() * i32::from(tap);
            }
            store(pixel, P::from_i32(((sum + 64) >> 7).clamp(0, max)), average);
        }
        y_q4 += y_step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_matches_the_full_transform() {
        for tx_size in 0..4u8 {
            let n = 4usize << tx_size;
            let mut coefficients = vec![0i32; n * n];
            coefficients[0] = 517;
            let mut shortcut = vec![100u8; n * n];
            inverse_transform_add(&coefficients, &mut shortcut, n, tx_size, DCT_DCT, 1, false);
            let mut full = vec![100u8; n * n];
            inverse_transform_add(&coefficients, &mut full, n, tx_size, DCT_DCT, 1024, false);
            assert_eq!(shortcut, full, "tx size {tx_size}");
        }
    }

    #[test]
    fn lossless_dc_matches_the_full_walsh_hadamard_transform() {
        let mut coefficients = [0i32; 16];
        coefficients[0] = 37;
        let mut shortcut = [50u8; 16];
        iwht4x4_add(&coefficients, &mut shortcut, 4, 1);
        let mut full = [50u8; 16];
        iwht4x4_add(&coefficients, &mut full, 4, 16);
        assert_eq!(shortcut, full);
    }

    /// The high-bit-depth transforms, run at 8 bits on coefficients small
    /// enough that the 8-bit kernels' 16-bit stores never wrap, agree with
    /// the 8-bit kernels for every size, type, end-of-block shortcut and the
    /// lossless transform: the two differ only in those stores and in the
    /// clipping range.
    #[test]
    fn high_bit_depth_transforms_match_the_8_bit_ones_where_neither_wraps() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let cases: [(u8, &[u8], &[usize]); 4] = [
            (0, &[DCT_DCT, ADST_DCT, DCT_ADST, 3], &[1, 2, 16]),
            (1, &[DCT_DCT, ADST_DCT, DCT_ADST, 3], &[1, 12, 13, 64]),
            (2, &[DCT_DCT, ADST_DCT, DCT_ADST, 3], &[1, 10, 38, 39, 256]),
            (3, &[DCT_DCT], &[1, 34, 135, 136, 1024]),
        ];
        for (tx_size, types, eobs) in cases {
            let n = 4usize << tx_size;
            for &tx_type in types {
                for &eob in eobs {
                    for lossless in [false, true] {
                        if lossless && tx_size != 0 {
                            continue;
                        }
                        for _ in 0..20 {
                            let mut coefficients = vec![0i32; n * n];
                            for value in
                                coefficients
                                    .iter_mut()
                                    .take(if eob == 1 { 1 } else { n * n })
                            {
                                *value = (next() % 129) as i32 - 64;
                            }
                            // A row of zeros exercises the 32x32 row skip.
                            if tx_size == 3 {
                                coefficients[5 * n..6 * n].fill(0);
                            }
                            let pixels: Vec<u8> = (0..n * n).map(|_| next() as u8).collect();
                            let mut low = pixels.clone();
                            inverse_transform_add_scalar(
                                &coefficients,
                                &mut low,
                                n,
                                tx_size,
                                tx_type,
                                eob,
                                lossless,
                            );
                            let mut high: Vec<u16> = pixels.iter().map(|&p| u16::from(p)).collect();
                            inverse_transform_add_high(
                                &coefficients,
                                &mut high,
                                n,
                                tx_size,
                                tx_type,
                                eob,
                                lossless,
                                8,
                            );
                            let high: Vec<u8> = high.iter().map(|&p| p as u8).collect();
                            assert_eq!(
                                low, high,
                                "tx size {tx_size} type {tx_type} eob {eob} lossless {lossless}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// At 10 and 12 bits the transforms clip to the deeper range and keep
    /// residuals the 8-bit kernels would narrow: a large DC lifts a block
    /// past 255 without wrapping, and saturates at the bit depth's maximum.
    #[test]
    fn high_bit_depth_transforms_clip_to_the_bit_depth() {
        // An 8x8 DC of 8000 adds 125: 8000 * 11585^2 / 2^28, rounded, over 32.
        for (bit_depth, start, dc, expected) in [(10u8, 500, 8000, 625), (12, 1000, 1 << 20, 4095)]
        {
            let mut coefficients = vec![0i32; 64];
            coefficients[0] = dc;
            let mut dest = vec![start; 64];
            inverse_transform_add_high(
                &coefficients,
                &mut dest,
                8,
                1,
                DCT_DCT,
                1,
                false,
                bit_depth,
            );
            assert!(
                dest.iter().all(|&p| p == expected),
                "{bit_depth}: {:?}",
                &dest[..4]
            );
        }
    }

    #[test]
    fn integer_positions_copy_the_source() {
        let kernel = super::super::tables::FILTER_KERNELS[0];
        let src: Vec<u8> = (0..16 * 16).map(|i| (i * 7 % 256) as u8).collect();
        let origin = 3 * 16 + 3;
        let mut dest = [0u8; 16];
        convolve(
            &src,
            origin,
            16,
            &mut dest,
            4,
            4,
            4,
            ConvolveFilter {
                kernel: &kernel,
                x_frac: 0,
                x_step: 16,
                y_frac: 0,
                y_step: 16,
                average: false,
            },
            &mut [0; 64 * 135],
        );
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(dest[y * 4 + x], src[origin + y * 16 + x]);
            }
        }
    }
}
