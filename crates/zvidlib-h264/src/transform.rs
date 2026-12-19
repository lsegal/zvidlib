//! Scaling and inverse transforms (clause 8.5.12 to 8.5.14).

use crate::picture::Pixel;
use crate::tables::{norm_adjust4, norm_adjust8};

/// `LevelScale4x4` for one weight list: `[qP % 6][raster position]`.
pub(crate) type LevelScale4 = [[i32; 16]; 6];
/// `LevelScale8x8`: `[qP % 6][raster position]`.
pub(crate) type LevelScale8 = [[i32; 64]; 6];

pub(crate) fn level_scale4(weights: &[u8; 16]) -> LevelScale4 {
    let mut scale = [[0; 16]; 6];
    for (m, row) in scale.iter_mut().enumerate() {
        for (pos, value) in row.iter_mut().enumerate() {
            *value = i32::from(weights[pos]) * norm_adjust4(m, pos);
        }
    }
    scale
}

pub(crate) fn level_scale8(weights: &[u8; 64]) -> LevelScale8 {
    let mut scale = [[0; 64]; 6];
    for (m, row) in scale.iter_mut().enumerate() {
        for (pos, value) in row.iter_mut().enumerate() {
            *value = i32::from(weights[pos]) * norm_adjust8(m, pos);
        }
    }
    scale
}

/// Scales a 4x4 block's levels in place (8-336/8-337). `skip_dc` leaves the
/// DC coefficient, which Intra_16x16 and chroma blocks scale separately.
pub(crate) fn scale4(coeffs: &mut [i32; 16], scale: &LevelScale4, qp: i32, skip_dc: bool) {
    let m = (qp % 6) as usize;
    let shift = qp / 6;
    let start = usize::from(skip_dc);
    if shift >= 4 {
        for pos in start..16 {
            coeffs[pos] = (coeffs[pos] * scale[m][pos]) << (shift - 4);
        }
    } else {
        let round = 1 << (3 - shift);
        for pos in start..16 {
            coeffs[pos] = (coeffs[pos] * scale[m][pos] + round) >> (4 - shift);
        }
    }
}

/// Scales an 8x8 block's levels in place (8-338/8-339).
pub(crate) fn scale8(coeffs: &mut [i32; 64], scale: &LevelScale8, qp: i32) {
    let m = (qp % 6) as usize;
    let shift = qp / 6;
    if shift >= 6 {
        for pos in 0..64 {
            coeffs[pos] = (coeffs[pos] * scale[m][pos]) << (shift - 6);
        }
    } else {
        let round = 1 << (5 - shift);
        for pos in 0..64 {
            coeffs[pos] = (coeffs[pos] * scale[m][pos] + round) >> (6 - shift);
        }
    }
}

/// The Intra_16x16 luma DC transform and scaling (8.5.10): `dc` holds the 16
/// DC levels in raster order of the 4x4 blocks.
pub(crate) fn luma_dc(dc: &mut [i32; 16], scale: &LevelScale4, qp: i32) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let (a, b, c, d) = (dc[i * 4], dc[i * 4 + 1], dc[i * 4 + 2], dc[i * 4 + 3]);
        tmp[i * 4] = a + b + c + d;
        tmp[i * 4 + 1] = a + b - c - d;
        tmp[i * 4 + 2] = a - b - c + d;
        tmp[i * 4 + 3] = a - b + c - d;
    }
    let m = (qp % 6) as usize;
    let shift = qp / 6;
    let level = scale[m][0];
    for j in 0..4 {
        let (a, b, c, d) = (tmp[j], tmp[4 + j], tmp[8 + j], tmp[12 + j]);
        let f = [a + b + c + d, a + b - c - d, a - b - c + d, a - b + c - d];
        for (i, value) in f.into_iter().enumerate() {
            dc[i * 4 + j] = if qp >= 36 {
                (value * level) << (shift - 6)
            } else {
                (value * level + (1 << (5 - shift))) >> (6 - shift)
            };
        }
    }
}

/// The 4:2:0 chroma DC transform and scaling (8.5.11.1 and 8.5.11.2).
pub(crate) fn chroma_dc(dc: &mut [i32; 4], scale: &LevelScale4, qp: i32) {
    let (a, b, c, d) = (dc[0], dc[1], dc[2], dc[3]);
    let f = [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d];
    let level = scale[(qp % 6) as usize][0];
    for (out, value) in dc.iter_mut().zip(f) {
        *out = ((value * level) << (qp / 6)) >> 5;
    }
}

/// Inverse-transforms and scales the 2x4 4:2:2 chroma DC levels (raster
/// order of the 2-wide, 4-high matrix `c`) in place (8.5.11.1, 8.5.11.2),
/// with `qp` equal to QP'C; the DC uses QP'C + 3.
pub(crate) fn chroma_dc422(dc: &mut [i32; 8], scale: &LevelScale4, qp: i32) {
    // f = A * c * B, A the 4x4 and B the 2x2 Hadamard matrices.
    let mut f = [0i32; 8];
    for col in 0..2 {
        let c: [i32; 4] = std::array::from_fn(|row| dc[row * 2 + col]);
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
    let qp_dc = qp + 3;
    let level = scale[(qp_dc % 6) as usize][0];
    for row in 0..4 {
        let (a, b) = (f[row * 2], f[row * 2 + 1]);
        for (col, value) in [a + b, a - b].into_iter().enumerate() {
            dc[row * 2 + col] = if qp_dc >= 36 {
                (value * level) << (qp_dc / 6 - 6)
            } else {
                (value * level + (1 << (5 - qp_dc / 6))) >> (6 - qp_dc / 6)
            };
        }
    }
}

/// `Clip1` of a sample at `depth` bits.
#[inline]
fn clip_pixel<T: Pixel>(value: i32, depth: u32) -> T {
    T::clip(value, depth)
}

/// Inverse-transforms a scaled 4x4 block and adds it to `dst` (8.5.12.2).
pub(crate) fn idct4_add<T: Pixel>(coeffs: &[i32; 16], dst: &mut [T], stride: usize, depth: u32) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let row = &coeffs[i * 4..i * 4 + 4];
        let e = row[0] + row[2];
        let f = row[0] - row[2];
        let g = (row[1] >> 1) - row[3];
        let h = row[1] + (row[3] >> 1);
        tmp[i * 4] = e + h;
        tmp[i * 4 + 1] = f + g;
        tmp[i * 4 + 2] = f - g;
        tmp[i * 4 + 3] = e - h;
    }
    for j in 0..4 {
        let e = tmp[j] + tmp[8 + j];
        let f = tmp[j] - tmp[8 + j];
        let g = (tmp[4 + j] >> 1) - tmp[12 + j];
        let h = tmp[4 + j] + (tmp[12 + j] >> 1);
        let column = [e + h, f + g, f - g, e - h];
        for (i, value) in column.into_iter().enumerate() {
            let sample = &mut dst[i * stride + j];
            *sample = clip_pixel(sample.get() + ((value + 32) >> 6), depth);
        }
    }
}

/// Inverse-transforms a scaled 8x8 block and adds it to `dst` (8.5.13.2).
pub(crate) fn idct8_add<T: Pixel>(coeffs: &[i32; 64], dst: &mut [T], stride: usize, depth: u32) {
    fn transform(input: [i32; 8]) -> [i32; 8] {
        let [d0, d1, d2, d3, d4, d5, d6, d7] = input;
        let e0 = d0 + d4;
        let e1 = -d3 + d5 - d7 - (d7 >> 1);
        let e2 = d0 - d4;
        let e3 = d1 + d7 - d3 - (d3 >> 1);
        let e4 = (d2 >> 1) - d6;
        let e5 = -d1 + d7 + d5 + (d5 >> 1);
        let e6 = d2 + (d6 >> 1);
        let e7 = d3 + d5 + d1 + (d1 >> 1);
        let f0 = e0 + e6;
        let f1 = e1 + (e7 >> 2);
        let f2 = e2 + e4;
        let f3 = e3 + (e5 >> 2);
        let f4 = e2 - e4;
        let f5 = (e3 >> 2) - e5;
        let f6 = e0 - e6;
        let f7 = e7 - (e1 >> 2);
        [
            f0 + f7,
            f2 + f5,
            f4 + f3,
            f6 + f1,
            f6 - f1,
            f4 - f3,
            f2 - f5,
            f0 - f7,
        ]
    }
    let mut tmp = [0i32; 64];
    for i in 0..8 {
        let row: [i32; 8] = std::array::from_fn(|j| coeffs[i * 8 + j]);
        tmp[i * 8..i * 8 + 8].copy_from_slice(&transform(row));
    }
    for j in 0..8 {
        let column: [i32; 8] = std::array::from_fn(|i| tmp[i * 8 + j]);
        for (i, value) in transform(column).into_iter().enumerate() {
            let sample = &mut dst[i * stride + j];
            *sample = clip_pixel(sample.get() + ((value + 32) >> 6), depth);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_block_adds_a_constant() {
        let mut coeffs = [0i32; 16];
        coeffs[0] = 64 * 3;
        let mut dst = [100u8; 16];
        idct4_add(&coeffs, &mut dst, 4, 8);
        assert!(dst.iter().all(|&s| s == 103));
        let mut coeffs8 = [0i32; 64];
        coeffs8[0] = 64 * 5;
        let mut dst8 = [10u8; 64];
        idct8_add(&coeffs8, &mut dst8, 8, 8);
        assert!(dst8.iter().all(|&s| s == 15));
    }

    #[test]
    fn high_bit_depth_blocks_clip_to_their_depth() {
        let mut coeffs = [0i32; 16];
        coeffs[0] = 64 * 200;
        let mut dst = [900u16; 16];
        idct4_add(&coeffs, &mut dst, 4, 10);
        assert!(dst.iter().all(|&s| s == 1023));
        let mut dst8 = [100u8; 16];
        idct4_add(&coeffs, &mut dst8, 4, 8);
        assert!(dst8.iter().all(|&s| s == 255));
    }
}
