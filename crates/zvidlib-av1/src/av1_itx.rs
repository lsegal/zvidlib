//! The non-lossless inverse transform exactly as AV1 specifies it (§7.13.2,
//! §7.13.3), for the 8-bit square blocks the encoder reconstructs.
//!
//! The encoder predicts every block from its own reconstruction, so that
//! reconstruction has to be the one a decoder rebuilds from the same
//! coefficients, sample for sample. That rules out an approximation of the
//! transform, however close: these are the specification's own butterflies,
//! in its 12-bit `cos128`/`sin128` fixed point, with its rounding after the
//! row pass, its intermediate clamps, and its final `Round2(.., 4)` (issue
//! #738). The arithmetic is the same as the software decoder's
//! (`zvidlib-av1-decoder`), which matches libdav1d's output.

/// `Round2(x, n)` (§4.7).
#[inline(always)]
fn round2(x: i64, n: u32) -> i64 {
    if n == 0 { x } else { (x + (1 << (n - 1))) >> n }
}

/// `brev(numBits, x)` (§7.13.2.1): `x` with its low `num_bits` bits reversed.
pub(crate) fn brev(num_bits: u32, x: usize) -> usize {
    (0..num_bits).fold(0, |reversed, bit| {
        reversed | (((x >> bit) & 1) << (num_bits - 1 - bit))
    })
}

/// `Cos128_Lookup` (§7.13.2.1): `round(4096 * cos(angle * pi / 128))` for
/// `angle` in `0..=64`.
const COS128_LOOKUP: [i64; 65] = [
    4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822,
    3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967,
    2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660,
    1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401, 301, 201, 101, 0,
];

/// `cos128(angle)` (§7.13.2.1).
#[inline(always)]
pub(crate) fn cos128(angle: i32) -> i64 {
    let angle = (angle & 255) as usize;
    match angle {
        0..=64 => COS128_LOOKUP[angle],
        65..=128 => -COS128_LOOKUP[128 - angle],
        129..=192 => -COS128_LOOKUP[angle - 128],
        _ => COS128_LOOKUP[256 - angle],
    }
}

/// `sin128(angle)` (§7.13.2.1).
#[inline(always)]
pub(crate) fn sin128(angle: i32) -> i64 {
    cos128(angle - 64)
}

/// The 1-D working array `T` of §7.13.2 with its butterfly helpers. The
/// software decoder (`zvidlib-av1-decoder`) runs the same kernels.
#[doc(hidden)]
pub struct Tx<'a> {
    /// The working array, at least `2^n` entries for an `n`-point process.
    pub t: &'a mut [i64],
}

impl Tx<'_> {
    /// `B(a, b, angle, flip)`: the rotation butterfly.
    #[inline(always)]
    fn b(&mut self, a: usize, b: usize, angle: i32, flip: bool) {
        let x = self.t[a] * cos128(angle) - self.t[b] * sin128(angle);
        let y = self.t[a] * sin128(angle) + self.t[b] * cos128(angle);
        self.t[a] = round2(x, 12);
        self.t[b] = round2(y, 12);
        if flip {
            self.t.swap(a, b);
        }
    }

    /// `H(a, b, flip, r)`: the Hadamard butterfly, clamped to `r` bits.
    #[inline(always)]
    fn h(&mut self, a: usize, b: usize, flip: bool, r: u32) {
        let (a, b) = if flip { (b, a) } else { (a, b) };
        let x = self.t[a];
        let y = self.t[b];
        let lo = -(1i64 << (r - 1));
        let hi = (1i64 << (r - 1)) - 1;
        self.t[a] = (x + y).clamp(lo, hi);
        self.t[b] = (x - y).clamp(lo, hi);
    }

    fn dct_permutation(&mut self, n: u32) {
        let len = 1usize << n;
        let mut copy = [0i64; 64];
        copy[..len].copy_from_slice(&self.t[..len]);
        for i in 0..len {
            self.t[i] = copy[brev(n, i)];
        }
    }

    /// The inverse DCT process (§7.13.2.3) for `2^n` points.
    #[allow(clippy::too_many_lines)]
    pub fn inverse_dct(&mut self, n: u32, r: u32) {
        self.dct_permutation(n);
        if n == 6 {
            for i in 0..16 {
                self.b(32 + i, 63 - i, 63 - 4 * brev(4, i) as i32, false);
            }
        }
        if n >= 5 {
            for i in 0..8 {
                self.b(16 + i, 31 - i, 6 + ((brev(3, 7 - i) as i32) << 3), false);
            }
        }
        if n == 6 {
            for i in 0..16 {
                self.h(32 + i * 2, 33 + i * 2, i & 1 != 0, r);
            }
        }
        if n >= 4 {
            for i in 0..4 {
                self.b(8 + i, 15 - i, 12 + ((brev(2, 3 - i) as i32) << 4), false);
            }
        }
        if n >= 5 {
            for i in 0..8 {
                self.h(16 + 2 * i, 17 + 2 * i, i & 1 != 0, r);
            }
        }
        if n == 6 {
            for i in 0..4 {
                for j in 0..2 {
                    self.b(
                        62 - i * 4 - j,
                        33 + i * 4 + j,
                        60 - 16 * brev(2, i) as i32 + 64 * j as i32,
                        true,
                    );
                }
            }
        }
        if n >= 3 {
            for i in 0..2 {
                self.b(4 + i, 7 - i, 56 - 32 * i as i32, false);
            }
        }
        if n >= 4 {
            for i in 0..4 {
                self.h(8 + 2 * i, 9 + 2 * i, i & 1 != 0, r);
            }
        }
        if n >= 5 {
            for i in 0..2 {
                for j in 0..2 {
                    self.b(
                        30 - 4 * i - j,
                        17 + 4 * i + j,
                        24 + ((j as i32) << 6) + ((1 - i as i32) << 5),
                        true,
                    );
                }
            }
        }
        if n == 6 {
            for i in 0..8 {
                for j in 0..2 {
                    self.h(32 + i * 4 + j, 35 + i * 4 - j, i & 1 != 0, r);
                }
            }
        }
        for i in 0..2 {
            self.b(2 * i, 2 * i + 1, 32 + 16 * i as i32, i == 0);
        }
        if n >= 3 {
            for i in 0..2 {
                self.h(4 + 2 * i, 5 + 2 * i, i != 0, r);
            }
        }
        if n >= 4 {
            for i in 0..2 {
                self.b(14 - i, 9 + i, 48 + 64 * i as i32, true);
            }
        }
        if n >= 5 {
            for i in 0..4 {
                for j in 0..2 {
                    self.h(16 + 4 * i + j, 19 + 4 * i - j, i & 1 != 0, r);
                }
            }
        }
        if n == 6 {
            for i in 0..2 {
                for j in 0..4 {
                    self.b(
                        61 - i * 8 - j,
                        34 + i * 8 + j,
                        56 - i as i32 * 32 + (j as i32 >> 1) * 64,
                        true,
                    );
                }
            }
        }
        for i in 0..2 {
            self.h(i, 3 - i, false, r);
        }
        if n >= 3 {
            self.b(6, 5, 32, true);
        }
        if n >= 4 {
            for i in 0..2 {
                for j in 0..2 {
                    self.h(8 + 4 * i + j, 11 + 4 * i - j, i != 0, r);
                }
            }
        }
        if n >= 5 {
            for i in 0..4 {
                self.b(29 - i, 18 + i, 48 + (i as i32 >> 1) * 64, true);
            }
        }
        if n == 6 {
            for i in 0..4 {
                for j in 0..4 {
                    self.h(32 + 8 * i + j, 39 + 8 * i - j, i & 1 != 0, r);
                }
            }
        }
        if n >= 3 {
            for i in 0..4 {
                self.h(i, 7 - i, false, r);
            }
        }
        if n >= 4 {
            for i in 0..2 {
                self.b(13 - i, 10 + i, 32, true);
            }
        }
        if n >= 5 {
            for i in 0..2 {
                for j in 0..4 {
                    self.h(16 + i * 8 + j, 23 + i * 8 - j, i != 0, r);
                }
            }
        }
        if n == 6 {
            for i in 0..8 {
                self.b(59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
            }
        }
        if n >= 4 {
            for i in 0..8 {
                self.h(i, 15 - i, false, r);
            }
        }
        if n >= 5 {
            for i in 0..4 {
                self.b(27 - i, 20 + i, 32, true);
            }
        }
        if n == 6 {
            for i in 0..8 {
                self.h(32 + i, 47 - i, false, r);
                self.h(48 + i, 63 - i, true, r);
            }
        }
        if n >= 5 {
            for i in 0..16 {
                self.h(i, 31 - i, false, r);
            }
        }
        if n == 6 {
            for i in 0..8 {
                self.b(55 - i, 40 + i, 32, true);
            }
        }
        if n == 6 {
            for i in 0..32 {
                self.h(i, 63 - i, false, r);
            }
        }
    }

    fn adst_input_permutation(&mut self, n: u32) {
        let len = 1usize << n;
        let mut copy = [0i64; 16];
        copy[..len].copy_from_slice(&self.t[..len]);
        for (i, value) in self.t[..len].iter_mut().enumerate() {
            let index = if i & 1 != 0 { i - 1 } else { len - i - 1 };
            *value = copy[index];
        }
    }

    fn adst_output_permutation(&mut self, n: u32) {
        let len = 1usize << n;
        let mut copy = [0i64; 16];
        copy[..len].copy_from_slice(&self.t[..len]);
        for (i, value) in self.t[..len].iter_mut().enumerate() {
            let a = (i >> 3) & 1;
            let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
            let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
            let d = (i & 1) ^ ((i >> 1) & 1);
            let index = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n);
            *value = if i & 1 != 0 {
                -copy[index]
            } else {
                copy[index]
            };
        }
    }

    /// The inverse ADST4 process (§7.13.2.6).
    pub fn inverse_adst4(&mut self) {
        const SINPI_1_9: i64 = 1321;
        const SINPI_2_9: i64 = 2482;
        const SINPI_3_9: i64 = 3344;
        const SINPI_4_9: i64 = 3803;
        let t = &mut self.t;
        let mut s0 = SINPI_1_9 * t[0];
        let mut s1 = SINPI_2_9 * t[0];
        let mut s2 = SINPI_3_9 * t[1];
        let mut s3 = SINPI_4_9 * t[2];
        let s4 = SINPI_1_9 * t[2];
        let s5 = SINPI_2_9 * t[3];
        let s6 = SINPI_4_9 * t[3];
        let b7 = t[0] - t[2] + t[3];
        s0 += s3;
        s1 -= s4;
        s3 = s2;
        s2 = SINPI_3_9 * b7;
        s0 += s5;
        s1 -= s6;
        let x0 = s0 + s3;
        let x1 = s1 + s3;
        let x2 = s2;
        let x3 = s0 + s1 - s3;
        t[0] = round2(x0, 12);
        t[1] = round2(x1, 12);
        t[2] = round2(x2, 12);
        t[3] = round2(x3, 12);
    }

    /// The inverse ADST8 process (§7.13.2.7).
    pub fn inverse_adst8(&mut self, r: u32) {
        self.adst_input_permutation(3);
        for i in 0..4 {
            self.b(2 * i, 2 * i + 1, 60 - 16 * i as i32, true);
        }
        for i in 0..4 {
            self.h(i, 4 + i, false, r);
        }
        for i in 0..2 {
            self.b(4 + 3 * i, 5 + i, 48 - 32 * i as i32, true);
        }
        for i in 0..2 {
            for j in 0..2 {
                self.h(4 * j + i, 2 + 4 * j + i, false, r);
            }
        }
        for i in 0..2 {
            self.b(2 + 4 * i, 3 + 4 * i, 32, true);
        }
        self.adst_output_permutation(3);
    }

    /// The inverse ADST16 process (§7.13.2.8).
    pub fn inverse_adst16(&mut self, r: u32) {
        self.adst_input_permutation(4);
        for i in 0..8 {
            self.b(2 * i, 2 * i + 1, 62 - 8 * i as i32, true);
        }
        for i in 0..8 {
            self.h(i, 8 + i, false, r);
        }
        for i in 0..2 {
            self.b(8 + 2 * i, 9 + 2 * i, 56 - 32 * i as i32, true);
            self.b(13 + 2 * i, 12 + 2 * i, 8 + 32 * i as i32, true);
        }
        for i in 0..4 {
            for j in 0..2 {
                self.h(8 * j + i, 4 + 8 * j + i, false, r);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                self.b(4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * i as i32, true);
            }
        }
        for i in 0..2 {
            for j in 0..4 {
                self.h(4 * j + i, 2 + 4 * j + i, false, r);
            }
        }
        for i in 0..4 {
            self.b(2 + 4 * i, 3 + 4 * i, 32, true);
        }
        self.adst_output_permutation(4);
    }

    /// The inverse identity transform process (§7.13.2.15).
    pub fn inverse_identity(&mut self, n: u32) {
        let len = 1usize << n;
        for value in &mut self.t[..len] {
            *value = match n {
                2 => round2(*value * 5793, 12),
                3 => *value * 2,
                4 => round2(*value * 11586, 12),
                _ => *value * 4,
            };
        }
    }

    /// The inverse ADST process for `2^n` points, `n` in `2..=4`.
    pub fn inverse_adst(&mut self, n: u32, r: u32) {
        match n {
            2 => self.inverse_adst4(),
            3 => self.inverse_adst8(r),
            _ => self.inverse_adst16(r),
        }
    }

    /// The inverse Walsh-Hadamard transform process (§7.13.2.10), with its
    /// input `shift` (2 for the row pass, 0 for the column pass).
    pub fn inverse_wht(&mut self, shift: u32) {
        let t = &mut self.t;
        let mut a = t[0] >> shift;
        let mut c = t[1] >> shift;
        let mut d = t[2] >> shift;
        let mut b = t[3] >> shift;
        a += c;
        d -= b;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= b;
        d += c;
        t[0] = a;
        t[1] = b;
        t[2] = c;
        t[3] = d;
    }
}

use crate::av1_intra::Tx1d;

/// The 1-D kernel the 2-D process runs for `kind` at `2^n` points: there is no
/// 32- or 64-point ADST, so those sizes only ever reach the DCT or identity.
fn run(kind: Tx1d, values: &mut [i64], n: u32, r: u32) {
    let mut tx = Tx { t: values };
    match kind {
        Tx1d::Dct => tx.inverse_dct(n, r),
        Tx1d::Adst if n == 2 => tx.inverse_adst4(),
        Tx1d::Adst if n == 3 => tx.inverse_adst8(r),
        Tx1d::Adst if n == 4 => tx.inverse_adst16(r),
        Tx1d::Adst => tx.inverse_dct(n, r),
        Tx1d::Identity => tx.inverse_identity(n),
    }
}

/// One unclamped 1-D inverse pass of `values.len()` points (4 to 64).
///
/// The butterflies' `r`-bit clamp is set wide enough never to bind, so this is
/// the kernel's plain linear response; the 2-D process below applies the real
/// clamps.
#[cfg(test)]
pub(crate) fn inverse_1d(kind: Tx1d, values: &[i64]) -> Vec<i64> {
    let n = values.len().trailing_zeros();
    let mut t = [0i64; 64];
    t[..values.len()].copy_from_slice(values);
    run(kind, &mut t, n, 48);
    t[..values.len()].to_vec()
}

/// `Transform_Row_Shift` (§7.13.3) for the square sizes.
pub(crate) fn row_shift(size: usize) -> u32 {
    match size {
        4 => 0,
        8 => 1,
        _ => 2,
    }
}

/// The 2-D inverse transform process (§7.13.3) of one `size x size` block of
/// 8-bit dequantized coefficients, row-major, into `residual`, before any
/// flip. Only the top-left 32x32 of a 64-point block can be coded; the rest of
/// `dequantized` is treated as zero, as the specification does.
pub(crate) fn inverse_2d(
    dequantized: &[i64],
    size: usize,
    column: Tx1d,
    row: Tx1d,
    residual: &mut [i64],
) {
    inverse_2d_at(dequantized, size, column, row, residual, 8);
}

/// [`inverse_2d`] for `bit_depth`-bit dequantized coefficients, whose row and
/// column clamps (§7.13.3) widen with the bit depth.
pub(crate) fn inverse_2d_at(
    dequantized: &[i64],
    size: usize,
    column: Tx1d,
    row: Tx1d,
    residual: &mut [i64],
    bit_depth: u32,
) {
    let n = size.trailing_zeros();
    let row_clamp = bit_depth + 8;
    let column_clamp = (bit_depth + 6).max(16);
    let lo = -(1i64 << (column_clamp - 1));
    let hi = (1i64 << (column_clamp - 1)) - 1;
    let shift = row_shift(size);
    let mut t = [0i64; 64];
    for i in 0..size {
        for (j, value) in t[..size].iter_mut().enumerate() {
            *value = if i < 32 && j < 32 {
                dequantized[i * size + j]
            } else {
                0
            };
        }
        run(row, &mut t, n, row_clamp);
        for j in 0..size {
            residual[i * size + j] = round2(t[j], shift).clamp(lo, hi);
        }
    }
    for j in 0..size {
        for i in 0..size {
            t[i] = residual[i * size + j];
        }
        run(column, &mut t, n, column_clamp);
        for i in 0..size {
            residual[i * size + j] = round2(t[i], 4);
        }
    }
}
