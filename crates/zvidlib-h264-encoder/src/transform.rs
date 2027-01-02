//! The 4x4 and 8x8 integer transforms, the 4x4 Hadamard DC transforms,
//! quantization, and the normative scaling and inverse transforms (H.264
//! sections 8.5.12 and 8.5.13) the encoder reconstructs with, so its
//! reference pictures are the decoder's.

use crate::tables::{
    DEQUANT_V, DEQUANT_V8, QUANT_MF, QUANT_MF8, coefficient_class, coefficient_class_8x8,
};

/// The largest magnitude a coefficient level of an 8-bit stream is clamped
/// to: the largest CAVLC can code with `level_prefix` at most 15, as Baseline
/// requires.
pub(crate) const MAX_LEVEL: i32 = 2063;

/// The largest magnitude a coefficient level of a `depth`-bit stream is
/// clamped to: [`MAX_LEVEL`] at 8 bits, and above them, which only High
/// profiles carry, the largest level the standard allows,
/// `2^(7 + BitDepth) - 1` (section 7.4.5.3.2), which the finest quantizers
/// reach.
pub(crate) fn max_level(depth: u32) -> i32 {
    if depth > 8 {
        (1 << (7 + depth)) - 1
    } else {
        MAX_LEVEL
    }
}

/// Forward core transform `Cf X Cf^T` of a 4x4 residual in raster order.
pub(crate) fn forward_4x4(block: &mut [i32; 16]) {
    for row in block.chunks_exact_mut(4) {
        let (s03, d03) = (row[0] + row[3], row[0] - row[3]);
        let (s12, d12) = (row[1] + row[2], row[1] - row[2]);
        row[0] = s03 + s12;
        row[1] = 2 * d03 + d12;
        row[2] = s03 - s12;
        row[3] = d03 - 2 * d12;
    }
    for x in 0..4 {
        let (a, b, c, d) = (block[x], block[4 + x], block[8 + x], block[12 + x]);
        let (s03, d03) = (a + d, a - d);
        let (s12, d12) = (b + c, b - c);
        block[x] = s03 + s12;
        block[4 + x] = 2 * d03 + d12;
        block[8 + x] = s03 - s12;
        block[12 + x] = d03 - 2 * d12;
    }
}

/// The 4x4 Walsh-Hadamard transform, unnormalized; it is its own inverse up
/// to a factor of 16.
pub(crate) fn hadamard_4x4(block: &mut [i32; 16]) {
    for row in block.chunks_exact_mut(4) {
        let (s01, d01) = (row[0] + row[1], row[0] - row[1]);
        let (s23, d23) = (row[2] + row[3], row[2] - row[3]);
        row[0] = s01 + s23;
        row[1] = s01 - s23;
        row[2] = d01 - d23;
        row[3] = d01 + d23;
    }
    for x in 0..4 {
        let (a, b, c, d) = (block[x], block[4 + x], block[8 + x], block[12 + x]);
        let (s01, d01) = (a + b, a - b);
        let (s23, d23) = (c + d, c - d);
        block[x] = s01 + s23;
        block[4 + x] = s01 - s23;
        block[8 + x] = d01 - d23;
        block[12 + x] = d01 + d23;
    }
}

/// The 2x2 Hadamard transform of chroma DC, `[c0 c1; c2 c3]` in raster order.
pub(crate) fn hadamard_2x2(block: &mut [i32; 4]) {
    let [a, b, c, d] = *block;
    *block = [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d];
}

/// The 4:2:2 chroma DC transform `A c B` (section 8.5.11.1), `A` the 4x4
/// and `B` the 2x2 Hadamard matrix, of the 2-wide, 4-high matrix `c` in
/// raster order. Both matrices are symmetric, so the same transform serves
/// the encoder's forward one.
pub(crate) fn hadamard_2x4(block: &mut [i32; 8]) {
    let mut f = [0i32; 8];
    for col in 0..2 {
        let c: [i32; 4] = std::array::from_fn(|row| block[row * 2 + col]);
        let rows = [
            c[0] + c[1] + c[2] + c[3],
            c[0] + c[1] - c[2] - c[3],
            c[0] - c[1] - c[2] + c[3],
            c[0] - c[1] + c[2] - c[3],
        ];
        for (row, value) in rows.into_iter().enumerate() {
            f[row * 2 + col] = value;
        }
    }
    for row in 0..4 {
        let (a, b) = (f[row * 2], f[row * 2 + 1]);
        block[row * 2] = a + b;
        block[row * 2 + 1] = a - b;
    }
}

/// Quantizes one coefficient: `(|w| * mf + offset) >> shift`, signed, with
/// its magnitude at most `max_level`.
fn quantize(value: i32, mf: i32, offset: i64, shift: u32, max_level: i32) -> i32 {
    let magnitude = ((i64::from(value.unsigned_abs()) * i64::from(mf) + offset) >> shift)
        .min(i64::from(max_level)) as i32;
    if value < 0 { -magnitude } else { magnitude }
}

/// The rounding offset as a fraction of the quantizer step: a third for intra
/// blocks, a sixth for inter blocks, as the reference encoder uses. It is
/// 64-bit because an 8x8 block's `qbits` reaches 32 at High 10's coarsest
/// `QP'Y` of 63.
pub(crate) fn rounding(qbits: u32, intra: bool) -> i64 {
    let step = 1i64 << qbits;

    if intra { step / 3 } else { step / 6 }
}

/// Quantizes the coefficients of a transformed 4x4 block in place, skipping
/// the DC coefficient when `skip_dc` (it is coded separately), clamping
/// levels to `max_level`.
pub(crate) fn quantize_4x4(
    block: &mut [i32; 16],
    qp: u8,
    intra: bool,
    skip_dc: bool,
    max_level: i32,
) {
    let qbits = 15 + u32::from(qp / 6);
    let offset = rounding(qbits, intra);
    let mf = &QUANT_MF[usize::from(qp % 6)];
    for (raster, value) in block.iter_mut().enumerate() {
        if skip_dc && raster == 0 {
            continue;
        }
        *value = quantize(
            *value,
            mf[coefficient_class(raster)],
            offset,
            qbits,
            max_level,
        );
    }
}

/// Quantizes a Hadamard-transformed luma or chroma DC array, whose step is
/// twice the AC one, clamping levels to `max_level`.
pub(crate) fn quantize_dc(values: &mut [i32], qp: u8, intra: bool, max_level: i32) {
    let qbits = 15 + u32::from(qp / 6);
    let offset = rounding(qbits, intra) * 2;
    let mf = QUANT_MF[usize::from(qp % 6)][0];
    for value in values {
        *value = quantize(*value, mf, offset, qbits + 1, max_level);
    }
}

/// Scales coefficient levels back (section 8.5.12.1) with flat scaling
/// lists, leaving the DC coefficient untouched when `skip_dc`.
pub(crate) fn dequantize_4x4(block: &mut [i32; 16], qp: u8, skip_dc: bool) {
    let shift = u32::from(qp / 6);
    let v = &DEQUANT_V[usize::from(qp % 6)];
    for (raster, value) in block.iter_mut().enumerate() {
        if skip_dc && raster == 0 {
            continue;
        }
        *value = (*value * v[coefficient_class(raster)]) << shift;
    }
}

/// Inverse transform and scaling of Intra16x16 luma DC levels (section
/// 8.5.10), in spatial raster order of the macroblock's 4x4 blocks.
pub(crate) fn dequantize_luma_dc(levels: &mut [i32; 16], qp: u8) {
    hadamard_4x4(levels);
    let scale = 16 * DEQUANT_V[usize::from(qp % 6)][0];
    let q6 = u32::from(qp / 6);
    for value in levels.iter_mut() {
        *value = if q6 >= 6 {
            (*value * scale) << (q6 - 6)
        } else {
            (*value * scale + (1 << (5 - q6))) >> (6 - q6)
        };
    }
}

/// Inverse transform and scaling of 4:2:0 chroma DC levels (section 8.5.11).
pub(crate) fn dequantize_chroma_dc(levels: &mut [i32; 4], qp: u8) {
    hadamard_2x2(levels);
    let scale = 16 * DEQUANT_V[usize::from(qp % 6)][0];
    let q6 = u32::from(qp / 6);
    for value in levels.iter_mut() {
        *value = ((*value * scale) << q6) >> 5;
    }
}

/// Inverse transform and scaling of 4:2:2 chroma DC levels (section
/// 8.5.11), in raster order of the 2-wide, 4-high matrix of 4x4 blocks, with
/// `qpc` equal to QP'c: the DC is scaled at QP'c + 3.
pub(crate) fn dequantize_chroma_dc422(levels: &mut [i32; 8], qpc: u8) {
    hadamard_2x4(levels);
    let qp = qpc + 3;
    let scale = 16 * DEQUANT_V[usize::from(qp % 6)][0];
    let q6 = u32::from(qp / 6);
    for value in levels.iter_mut() {
        *value = if q6 >= 6 {
            (*value * scale) << (q6 - 6)
        } else {
            (*value * scale + (1 << (5 - q6))) >> (6 - q6)
        };
    }
}

/// The normative inverse transform (section 8.5.12.2), returning the residual
/// `(h + 32) >> 6`.
pub(crate) fn inverse_4x4(block: &mut [i32; 16]) {
    for row in block.chunks_exact_mut(4) {
        let e0 = row[0] + row[2];
        let e1 = row[0] - row[2];
        let e2 = (row[1] >> 1) - row[3];
        let e3 = row[1] + (row[3] >> 1);
        row[0] = e0 + e3;
        row[1] = e1 + e2;
        row[2] = e1 - e2;
        row[3] = e0 - e3;
    }
    for x in 0..4 {
        let (a, b, c, d) = (block[x], block[4 + x], block[8 + x], block[12 + x]);
        let e0 = a + c;
        let e1 = a - c;
        let e2 = (b >> 1) - d;
        let e3 = b + (d >> 1);
        block[x] = (e0 + e3 + 32) >> 6;
        block[4 + x] = (e1 + e2 + 32) >> 6;
        block[8 + x] = (e1 - e2 + 32) >> 6;
        block[12 + x] = (e0 - e3 + 32) >> 6;
    }
}

/// The 8x8 core transform matrix: row `i` is the `i`-th basis function, in
/// eighths, of the inverse transform of section 8.5.13.2.
const CORE_8X8: [[i32; 8]; 8] = [
    [8, 8, 8, 8, 8, 8, 8, 8],
    [12, 10, 6, 3, -3, -6, -10, -12],
    [8, 4, -4, -8, -8, -4, 4, 8],
    [10, -3, -12, -6, 6, 12, 3, -10],
    [8, -8, -8, 8, 8, -8, -8, 8],
    [6, -12, 3, 10, -10, -3, 12, -6],
    [4, -8, 8, -4, -4, 8, -8, 4],
    [3, -6, 10, -12, 12, -10, 6, -3],
];

/// Forward core transform `C X C^T` of an 8x8 residual in raster order,
/// with [`CORE_8X8`] as `C`. Its rows are orthogonal, so
/// [`quantize_8x8`] divides out their norms.
pub(crate) fn forward_8x8(block: &mut [i32; 64]) {
    let mut rows = [0i32; 64];
    for y in 0..8 {
        for (k, basis) in CORE_8X8.iter().enumerate() {
            rows[y * 8 + k] = (0..8).map(|x| basis[x] * block[y * 8 + x]).sum();
        }
    }
    for x in 0..8 {
        for (k, basis) in CORE_8X8.iter().enumerate() {
            block[k * 8 + x] = (0..8).map(|y| basis[y] * rows[y * 8 + x]).sum();
        }
    }
}

/// Quantizes the coefficients of a transformed 8x8 block in place, clamping
/// levels to `max_level`.
pub(crate) fn quantize_8x8(block: &mut [i32; 64], qp: u8, intra: bool, max_level: i32) {
    let qbits = 22 + u32::from(qp / 6);
    let offset = rounding(qbits, intra);
    let mf = &QUANT_MF8[usize::from(qp % 6)];
    for (value, &mf) in block.iter_mut().zip(mf) {
        *value = quantize(*value, mf, offset, qbits, max_level);
    }
}

/// Scales 8x8 coefficient levels back (section 8.5.13.1) with flat scaling
/// lists.
pub(crate) fn dequantize_8x8(block: &mut [i32; 64], qp: u8) {
    let q6 = u32::from(qp / 6);
    let v = &DEQUANT_V8[usize::from(qp % 6)];
    for (raster, value) in block.iter_mut().enumerate() {
        let scale = 16 * v[coefficient_class_8x8(raster)];
        *value = if q6 >= 6 {
            (*value * scale) << (q6 - 6)
        } else {
            (*value * scale + (1 << (5 - q6))) >> (6 - q6)
        };
    }
}

/// The normative 8x8 inverse transform (section 8.5.13.2), returning the
/// residual `(h + 32) >> 6`.
pub(crate) fn inverse_8x8(block: &mut [i32; 64]) {
    *block = zvidlib_core::avc_transform::inverse_8x8(block).map(|value| (value + 32) >> 6);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_round_trips_a_residual_within_the_step() {
        let mut residual = [0i32; 16];
        for (i, value) in residual.iter_mut().enumerate() {
            *value = (i as i32 * 7 % 23) - 11;
        }
        for qp in [0u8, 10, 20, 28] {
            let mut block = residual;
            forward_4x4(&mut block);
            quantize_4x4(&mut block, qp, true, false, MAX_LEVEL);
            dequantize_4x4(&mut block, qp, false);
            inverse_4x4(&mut block);
            let step = 0.625 * 2f64.powf(f64::from(qp) / 6.0);
            for (a, b) in block.iter().zip(&residual) {
                assert!(
                    f64::from((a - b).abs()) <= step.max(1.0) * 1.5,
                    "qp {qp}: {a} vs {b}"
                );
            }
        }
    }

    /// High 10's quantizers run from `QP'Y` 0 (`QPY` -12) to 63 (`QPY` 51),
    /// past the 8-bit range, and its residuals span +-1023.
    #[test]
    fn high10_quantizers_round_trip_at_both_ends_of_their_range() {
        let max = max_level(10);
        for qp in [0u8, 1, 51, 57, 62, 63] {
            let step = 0.625 * 2f64.powf(f64::from(qp) / 6.0);
            for intra in [false, true] {
                let residual: [i32; 16] = std::array::from_fn(|i| (i as i32 * 389 % 2047) - 1023);
                let mut block = residual;
                forward_4x4(&mut block);
                quantize_4x4(&mut block, qp, intra, false, max);
                dequantize_4x4(&mut block, qp, false);
                inverse_4x4(&mut block);
                for (a, b) in block.iter().zip(&residual) {
                    assert!(
                        f64::from((a - b).abs()) <= step.max(1.0) * 1.5,
                        "4x4 qp {qp}: {a} vs {b}"
                    );
                }
                let residual: [i32; 64] = std::array::from_fn(|i| (i as i32 * 733 % 2047) - 1023);
                let mut block = residual;
                forward_8x8(&mut block);
                quantize_8x8(&mut block, qp, intra, max);
                dequantize_8x8(&mut block, qp);
                inverse_8x8(&mut block);
                let error = block
                    .iter()
                    .zip(&residual)
                    .map(|(a, b)| f64::from((a - b).pow(2)))
                    .sum::<f64>()
                    / 64.0;
                assert!(
                    error.sqrt() <= step.max(1.0),
                    "8x8 qp {qp}: RMS error {:.2} against step {step:.2}",
                    error.sqrt()
                );
                // The DC arrays' steps are twice the AC ones; their levels
                // stay within the 10-bit limit at the finest quantizer.
                let mut dc = [16 * 1023; 16];
                hadamard_4x4(&mut dc);
                quantize_dc(&mut dc, qp, intra, max);
                assert!(dc.iter().all(|v| v.abs() <= max), "DC qp {qp}: {dc:?}");
            }
        }
    }

    #[test]
    fn hadamard_is_its_own_inverse_up_to_sixteen() {
        let original: [i32; 16] = std::array::from_fn(|i| i as i32 * 3 - 20);
        let mut block = original;
        hadamard_4x4(&mut block);
        hadamard_4x4(&mut block);
        for (a, b) in block.iter().zip(&original) {
            assert_eq!(*a, b * 16);
        }
    }

    #[test]
    fn levels_are_clamped_to_what_cavlc_can_code() {
        let mut block = [0i32; 16];
        block[0] = 1 << 24;
        block[1] = -(1 << 24);
        quantize_4x4(&mut block, 0, true, false, max_level(8));
        assert_eq!(block[0], MAX_LEVEL);
        assert_eq!(block[1], -MAX_LEVEL);
        // A 10-bit stream's levels reach the standard's limit instead.
        let mut block = [0i32; 16];
        block[0] = 1 << 24;
        block[1] = -(1 << 24);
        quantize_4x4(&mut block, 0, true, false, max_level(10));
        assert_eq!(block[..2], [131_071, -131_071]);
    }

    #[test]
    fn quantization_round_trips_an_8x8_residual_within_the_step() {
        let mut residual = [0i32; 64];
        for (i, value) in residual.iter_mut().enumerate() {
            *value = (i as i32 * 37 % 61) - 30;
        }
        for qp in [0u8, 6, 12, 20, 28, 36, 40] {
            let mut block = residual;
            forward_8x8(&mut block);
            quantize_8x8(&mut block, qp, true, MAX_LEVEL);
            dequantize_8x8(&mut block, qp);
            inverse_8x8(&mut block);
            let step = 0.625 * 2f64.powf(f64::from(qp) / 6.0);
            let error = block
                .iter()
                .zip(&residual)
                .map(|(a, b)| f64::from((a - b).pow(2)))
                .sum::<f64>()
                / 64.0;
            assert!(
                error.sqrt() <= step.max(1.0),
                "qp {qp}: RMS error {:.2} against step {step:.2}",
                error.sqrt()
            );
        }
    }

    #[test]
    fn a_flat_8x8_residual_quantizes_to_dc_only_and_back() {
        for qp in [0u8, 10, 24, 36, 45] {
            let mut block = [9i32; 64];
            forward_8x8(&mut block);
            assert!(block[1..].iter().all(|&v| v == 0), "only DC survives");
            quantize_8x8(&mut block, qp, false, MAX_LEVEL);

            dequantize_8x8(&mut block, qp);
            inverse_8x8(&mut block);
            let level = block[0];
            assert!(block.iter().all(|&v| v == level), "qp {qp}: not flat");
            let step = 0.625 * 2f64.powf(f64::from(qp) / 6.0);
            assert!(
                f64::from((level - 9).abs()) <= step.max(1.0),
                "qp {qp}: {level}"
            );
        }
    }
}
