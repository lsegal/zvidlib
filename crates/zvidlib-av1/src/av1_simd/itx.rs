//! Vectorized form of the specification-exact non-lossless inverse transform
//! in `crate::av1_itx` (§7.13.2, §7.13.3, issue #740).
//!
//! Each lane carries one independent 1-D transform: one row of the block in
//! the row pass and one column in the column pass. The butterflies are a
//! lane-by-lane transliteration of `av1_itx`'s `B()`/`H()`, permutations,
//! ADST4 and identity scalings, in the same order and with the same
//! `Round2(.., 12)` after every rotation and the same `r`-bit clamp after
//! every Hadamard step, so the output equals `av1_itx::inverse_2d` bit for
//! bit. That scalar transcription stays the reference.
//!
//! # Lane width
//!
//! The scalar reference computes in `i64`; this computes in `i32` lanes,
//! which is exact because no intermediate leaves 32 bits for any input the
//! dequantizer can produce. Every pass input is clamped to 16 bits (the
//! dequantizer clamps to `BitDepth + 8 = 16` bits and the row output is
//! clamped to `max(BitDepth + 6, 16) = 16` bits before the column pass), and
//! every `H()` clamps its outputs back to 16 bits. A rotation grows a value by
//! at most `(|cos| + |sin|) / 4096 <= sqrt(2)`, and its products are formed
//! from operands of at most a few times `2^15` against 12-bit constants, so a
//! product sum stays near `2^29`. The ADST4 sums (at most `10950 * 2^15`) and
//! the identity scalings (at most `11586 * 2^15`) are smaller still. The
//! bit-exactness tests drive every size and type with coefficients at the
//! dequantizer's `±2^15` clamp in the sign patterns that maximize each pass.

use super::vector::I32x;
use crate::av1_intra::Tx1d;
use crate::av1_itx::{brev, cos128, row_shift, sin128};

/// The 1-D working array `T` of §7.13.2, one transform per lane, with the
/// current pass's `H()` clamp bounds.
struct Tx<V> {
    t: [V; 64],
    lo: V,
    hi: V,
}

/// `Round2(x, 12)`.
#[inline(always)]
unsafe fn round2_12<V: I32x>(x: V) -> V {
    unsafe { x.add(V::splat(1 << 11)).sra::<12>() }
}

impl<V: I32x> Tx<V> {
    /// `B(a, b, angle, flip)`: the rotation butterfly.
    #[inline(always)]
    unsafe fn b(&mut self, a: usize, b: usize, angle: i32, flip: bool) {
        unsafe {
            let cos = V::splat(cos128(angle) as i32);
            let sin = V::splat(sin128(angle) as i32);
            let (ta, tb) = (self.t[a], self.t[b]);
            let x = ta.mul(cos).sub(tb.mul(sin));
            let y = ta.mul(sin).add(tb.mul(cos));
            let (x, y) = (round2_12(x), round2_12(y));
            if flip {
                self.t[a] = y;
                self.t[b] = x;
            } else {
                self.t[a] = x;
                self.t[b] = y;
            }
        }
    }

    /// `H(a, b, flip, r)`: the Hadamard butterfly, clamped to the pass's
    /// `r` bits.
    #[inline(always)]
    unsafe fn h(&mut self, a: usize, b: usize, flip: bool) {
        unsafe {
            let (a, b) = if flip { (b, a) } else { (a, b) };
            let (x, y) = (self.t[a], self.t[b]);
            self.t[a] = x.add(y).clamp(self.lo, self.hi);
            self.t[b] = x.sub(y).clamp(self.lo, self.hi);
        }
    }

    #[inline(always)]
    fn dct_permutation(&mut self, n: u32) {
        let len = 1usize << n;
        let copy = self.t;
        for (i, value) in self.t[..len].iter_mut().enumerate() {
            *value = copy[brev(n, i)];
        }
    }

    /// The inverse DCT process (§7.13.2.3) for `2^n` points.
    #[inline(always)]
    #[allow(clippy::too_many_lines)]
    unsafe fn inverse_dct(&mut self, n: u32) {
        unsafe {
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
                    self.h(32 + i * 2, 33 + i * 2, i & 1 != 0);
                }
            }
            if n >= 4 {
                for i in 0..4 {
                    self.b(8 + i, 15 - i, 12 + ((brev(2, 3 - i) as i32) << 4), false);
                }
            }
            if n >= 5 {
                for i in 0..8 {
                    self.h(16 + 2 * i, 17 + 2 * i, i & 1 != 0);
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
                    self.h(8 + 2 * i, 9 + 2 * i, i & 1 != 0);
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
                        self.h(32 + i * 4 + j, 35 + i * 4 - j, i & 1 != 0);
                    }
                }
            }
            for i in 0..2 {
                self.b(2 * i, 2 * i + 1, 32 + 16 * i as i32, i == 0);
            }
            if n >= 3 {
                for i in 0..2 {
                    self.h(4 + 2 * i, 5 + 2 * i, i != 0);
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
                        self.h(16 + 4 * i + j, 19 + 4 * i - j, i & 1 != 0);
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
                self.h(i, 3 - i, false);
            }
            if n >= 3 {
                self.b(6, 5, 32, true);
            }
            if n >= 4 {
                for i in 0..2 {
                    for j in 0..2 {
                        self.h(8 + 4 * i + j, 11 + 4 * i - j, i != 0);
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
                        self.h(32 + 8 * i + j, 39 + 8 * i - j, i & 1 != 0);
                    }
                }
            }
            if n >= 3 {
                for i in 0..4 {
                    self.h(i, 7 - i, false);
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
                        self.h(16 + i * 8 + j, 23 + i * 8 - j, i != 0);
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
                    self.h(i, 15 - i, false);
                }
            }
            if n >= 5 {
                for i in 0..4 {
                    self.b(27 - i, 20 + i, 32, true);
                }
            }
            if n == 6 {
                for i in 0..8 {
                    self.h(32 + i, 47 - i, false);
                    self.h(48 + i, 63 - i, true);
                }
            }
            if n >= 5 {
                for i in 0..16 {
                    self.h(i, 31 - i, false);
                }
            }
            if n == 6 {
                for i in 0..8 {
                    self.b(55 - i, 40 + i, 32, true);
                }
            }
            if n == 6 {
                for i in 0..32 {
                    self.h(i, 63 - i, false);
                }
            }
        }
    }

    #[inline(always)]
    fn adst_input_permutation(&mut self, n: u32) {
        let len = 1usize << n;
        let copy = self.t;
        for (i, value) in self.t[..len].iter_mut().enumerate() {
            let index = if i & 1 != 0 { i - 1 } else { len - i - 1 };
            *value = copy[index];
        }
    }

    #[inline(always)]
    unsafe fn adst_output_permutation(&mut self, n: u32) {
        unsafe {
            let len = 1usize << n;
            let copy = self.t;
            for (i, value) in self.t[..len].iter_mut().enumerate() {
                let a = (i >> 3) & 1;
                let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
                let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
                let d = (i & 1) ^ ((i >> 1) & 1);
                let index = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n);
                *value = if i & 1 != 0 {
                    V::zero().sub(copy[index])
                } else {
                    copy[index]
                };
            }
        }
    }

    /// The inverse ADST4 process (§7.13.2.6).
    #[inline(always)]
    unsafe fn inverse_adst4(&mut self) {
        unsafe {
            let sinpi_1_9 = V::splat(1321);
            let sinpi_2_9 = V::splat(2482);
            let sinpi_3_9 = V::splat(3344);
            let sinpi_4_9 = V::splat(3803);
            let t = &mut self.t;
            let mut s0 = t[0].mul(sinpi_1_9);
            let mut s1 = t[0].mul(sinpi_2_9);
            let mut s2 = t[1].mul(sinpi_3_9);
            let mut s3 = t[2].mul(sinpi_4_9);
            let s4 = t[2].mul(sinpi_1_9);
            let s5 = t[3].mul(sinpi_2_9);
            let s6 = t[3].mul(sinpi_4_9);
            let b7 = t[0].sub(t[2]).add(t[3]);
            s0 = s0.add(s3);
            s1 = s1.sub(s4);
            s3 = s2;
            s2 = b7.mul(sinpi_3_9);
            s0 = s0.add(s5);
            s1 = s1.sub(s6);
            t[0] = round2_12(s0.add(s3));
            t[1] = round2_12(s1.add(s3));
            t[2] = round2_12(s2);
            t[3] = round2_12(s0.add(s1).sub(s3));
        }
    }

    /// The inverse ADST8 process (§7.13.2.7).
    #[inline(always)]
    unsafe fn inverse_adst8(&mut self) {
        unsafe {
            self.adst_input_permutation(3);
            for i in 0..4 {
                self.b(2 * i, 2 * i + 1, 60 - 16 * i as i32, true);
            }
            for i in 0..4 {
                self.h(i, 4 + i, false);
            }
            for i in 0..2 {
                self.b(4 + 3 * i, 5 + i, 48 - 32 * i as i32, true);
            }
            for i in 0..2 {
                for j in 0..2 {
                    self.h(4 * j + i, 2 + 4 * j + i, false);
                }
            }
            for i in 0..2 {
                self.b(2 + 4 * i, 3 + 4 * i, 32, true);
            }
            self.adst_output_permutation(3);
        }
    }

    /// The inverse ADST16 process (§7.13.2.8).
    #[inline(always)]
    unsafe fn inverse_adst16(&mut self) {
        unsafe {
            self.adst_input_permutation(4);
            for i in 0..8 {
                self.b(2 * i, 2 * i + 1, 62 - 8 * i as i32, true);
            }
            for i in 0..8 {
                self.h(i, 8 + i, false);
            }
            for i in 0..2 {
                self.b(8 + 2 * i, 9 + 2 * i, 56 - 32 * i as i32, true);
                self.b(13 + 2 * i, 12 + 2 * i, 8 + 32 * i as i32, true);
            }
            for i in 0..4 {
                for j in 0..2 {
                    self.h(8 * j + i, 4 + 8 * j + i, false);
                }
            }
            for i in 0..2 {
                for j in 0..2 {
                    self.b(4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * i as i32, true);
                }
            }
            for i in 0..2 {
                for j in 0..4 {
                    self.h(4 * j + i, 2 + 4 * j + i, false);
                }
            }
            for i in 0..4 {
                self.b(2 + 4 * i, 3 + 4 * i, 32, true);
            }
            self.adst_output_permutation(4);
        }
    }

    /// The inverse identity transform process (§7.13.2.15).
    #[inline(always)]
    unsafe fn inverse_identity(&mut self, n: u32) {
        unsafe {
            let len = 1usize << n;
            for value in &mut self.t[..len] {
                *value = match n {
                    2 => round2_12(value.mul(V::splat(5793))),
                    3 => value.sll::<1>(),
                    4 => round2_12(value.mul(V::splat(11586))),
                    _ => value.sll::<2>(),
                };
            }
        }
    }

    /// The 1-D kernel for `kind` at `2^n` points, as `av1_itx::run` picks it:
    /// a 32- or 64-point ADST runs the DCT.
    #[inline(always)]
    unsafe fn run(&mut self, kind: Tx1d, n: u32, r: u32) {
        unsafe {
            self.lo = V::splat(-(1 << (r - 1)));
            self.hi = V::splat((1 << (r - 1)) - 1);
            match kind {
                Tx1d::Dct => self.inverse_dct(n),
                Tx1d::Adst if n == 2 => self.inverse_adst4(),
                Tx1d::Adst if n == 3 => self.inverse_adst8(),
                Tx1d::Adst if n == 4 => self.inverse_adst16(),
                Tx1d::Adst => self.inverse_dct(n),
                Tx1d::Identity => self.inverse_identity(n),
            }
        }
    }
}

/// The 2-D inverse transform process (§7.13.3) of one `size x size` block of
/// 8-bit dequantized coefficients, row-major, into `residual`, before any
/// flip: the vector form of `av1_itx::inverse_2d`.
///
/// `dequantized` must already be clamped to the dequantizer's 16-bit range,
/// and `size` must be a multiple of `V::LANES`. Only the top-left 32x32 of a
/// 64-point block is read, as the specification does. Always returns `true`,
/// which is what the dispatcher reports.
#[inline(always)]
pub(crate) unsafe fn inverse_2d<V: I32x>(
    dequantized: &[i32],
    size: usize,
    column: Tx1d,
    row: Tx1d,
    residual: &mut [i32],
) -> bool {
    const BIT_DEPTH: u32 = 8;
    unsafe {
        let lanes = V::LANES;
        debug_assert_eq!(size % lanes, 0);
        debug_assert_eq!(dequantized.len(), size * size);
        debug_assert_eq!(residual.len(), size * size);
        let n = size.trailing_zeros();
        let row_clamp = BIT_DEPTH + 8;
        let column_clamp = (BIT_DEPTH + 6).max(16);
        let lo = V::splat(-(1 << (column_clamp - 1)));
        let hi = V::splat((1 << (column_clamp - 1)) - 1);
        let shift = row_shift(size);
        let row_rounding = V::splat((1 << shift) >> 1);
        // Only the first 32 rows and columns of a 64-point block can be
        // nonzero, and a row of zeros transforms to zeros.
        let coded = size.min(32);
        let mut tx = Tx {
            t: [V::zero(); 64],
            lo: V::zero(),
            hi: V::zero(),
        };

        // Row pass: lane `l` of `t[k]` is coefficient `k` of row `i0 + l`, so
        // the coded block is gathered column by column into `columns`.
        let mut columns = [0i32; 32 * 32];
        for i in 0..coded {
            for k in 0..coded {
                columns[k * coded + i] = dequantized[i * size + k];
            }
        }
        let mut lane = [0i32; super::MAX_LANES];
        for i0 in (0..coded).step_by(lanes) {
            for (k, value) in tx.t[..size].iter_mut().enumerate() {
                *value = if k < coded {
                    V::load(&columns[k * coded + i0..])
                } else {
                    V::zero()
                };
            }
            tx.run(row, n, row_clamp);
            for j in 0..size {
                let value = tx.t[j]
                    .add(row_rounding)
                    .sra_var(shift as i32)
                    .clamp(lo, hi);
                value.store(&mut lane);
                for (l, &sample) in lane[..lanes].iter().enumerate() {
                    residual[(i0 + l) * size + j] = sample;
                }
            }
        }
        residual[coded * size..].fill(0);

        // Column pass, in place: lane `l` of `t[i]` is row `i` of column
        // `j0 + l`, a contiguous load from the row-major intermediate.
        let rounding = V::splat(1 << 3);
        for j0 in (0..size).step_by(lanes) {
            for (i, value) in tx.t[..size].iter_mut().enumerate() {
                *value = V::load(&residual[i * size + j0..]);
            }
            tx.run(column, n, column_clamp);
            for (i, value) in tx.t[..size].iter().enumerate() {
                value
                    .add(rounding)
                    .sra::<4>()
                    .store(&mut residual[i * size + j0..]);
            }
        }
        true
    }
}
