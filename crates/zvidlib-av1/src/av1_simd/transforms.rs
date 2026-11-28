//! Vectorized AV1 transform butterfly passes.
//!
//! Covers the lossless 4x4 Walsh-Hadamard transform in both directions
//! ([`crate::av1_encoder`]) and the encoder's non-lossless forward transform
//! set, in every vertical/horizontal combination including the flipped-ADST
//! input reversals. The non-lossless *inverse* transform, which has to be
//! bit-exact to the specification (issue #738), is vectorized separately in
//! `super::itx` against the scalar transcription in `crate::av1_itx`.
//!
//! The scalar references compute in `i64`. These kernels compute in `i32`
//! lanes, which is only bit-exact while no intermediate overflows, so each
//! dispatcher first checks its input against a magnitude bound (see
//! [`WHT_INPUT_LIMIT`] and `av1_encoder::transform::input_limit`) and falls
//! back to the scalar path otherwise.
//!
//! # Accumulator width
//!
//! The obvious `i32` transcription of `round_shift14(a * K + b * L)` needs
//! the *products* to fit a lane. Instead, [`dot_rs14`] and `basis_row_rs14`
//! split each operand as `x = (x >> 14) * 2^14 + (x & 0x3fff)` and accumulate
//! the two halves separately, so
//!
//! ```text
//! (sum(x_i * k_i) + 2^13) >> 14  ==  sum((x_i >> 14) * k_i)
//!                                    + ((sum((x_i & 0x3fff) * k_i) + 2^13) >> 14)
//! ```
//!
//! holds exactly with no product ever leaving 32 bits.
//!
//! Data flow is the standard separable shape: each pass gathers four rows
//! into one lane apiece with 4x4 transposes, runs the butterfly, and writes
//! its output transposed, so two passes return the block to row-major order
//! with no separate transpose step.

use super::vector::{I32x, Transpose4};
use crate::av1_encoder::transform::{
    FADST4, FADST8, FADST16, FDCT4, FDCT8, FDCT16, FDCT32, staged_limit as forward_staged_limit,
};
use crate::av1_intra::{Tx1d, identity_scale};

/// Largest input magnitude for which the `i32` Walsh-Hadamard butterflies
/// cannot overflow. The transform grows a value by at most a factor of 4 per
/// pass over two passes plus the `* 4` dequant, so `2^18` leaves 2^26 headroom.
pub(crate) const WHT_INPUT_LIMIT: i32 = 1 << 18;

/// True when every value is small enough for the `i32` kernels to stay exact.
pub(crate) fn within_limit(values: &[i32], limit: i32) -> bool {
    let limit = limit as u32;
    values.iter().all(|&v| v.unsigned_abs() <= limit)
}

// ---------------------------------------------------------------------
// Butterflies (one lane per independent row/column)
// ---------------------------------------------------------------------

#[inline(always)]
unsafe fn round_shift14<V: I32x>(value: V) -> V {
    unsafe { value.add(V::splat(1 << 13)).sra::<14>() }
}

/// Bit-exact vector form of `av1_intra::dct_round_shift(sum(x_i * k_i))`.
///
/// See the accumulator-width note in the module docs: splitting each operand
/// around bit 14 keeps every product inside a lane no matter how large the
/// operands are, so only the result has to fit. At most seven terms ever
/// reach here, bounding the low half by `7 * 2^28` and leaving it in range.
#[inline(always)]
unsafe fn dot_rs14<V: I32x, const N: usize>(terms: [(V, i32); N]) -> V {
    unsafe {
        let mask = V::splat(0x3fff);
        let mut high = V::zero();
        let mut low = V::zero();
        for (value, coefficient) in terms {
            let scale = V::splat(coefficient);
            high = high.add(value.sra::<14>().mul(scale));
            low = low.add(value.and(mask).mul(scale));
        }
        high.add(round_shift14(low))
    }
}

/// Vector form of `av1_encoder::wht::iwht_1d`.
#[inline(always)]
unsafe fn iwht<V: I32x, const SHIFT: i32>(t: [V; 4]) -> [V; 4] {
    unsafe {
        let mut a = t[0].sra::<SHIFT>();
        let mut c = t[1].sra::<SHIFT>();
        let mut d = t[2].sra::<SHIFT>();
        let mut b = t[3].sra::<SHIFT>();
        a = a.add(c);
        d = d.sub(b);
        let e = a.sub(d).sra::<1>();
        b = e.sub(b);
        c = e.sub(c);
        a = a.sub(b);
        d = d.add(c);
        [a, b, c, d]
    }
}

/// Vector form of `av1_encoder::wht::iwht_1d_inverse`.
#[inline(always)]
unsafe fn iwht_inverse<V: I32x>(o: [V; 4]) -> [V; 4] {
    unsafe {
        let a1 = o[0].add(o[1]);
        let d1 = o[3].sub(o[2]);
        let e = a1.sub(d1).sra::<1>();
        let in3 = e.sub(o[1]);
        let in1 = e.sub(o[2]);
        let in0 = a1.sub(in1);
        let in2 = d1.add(in3);
        [in0, in1, in2, in3]
    }
}

// ---------------------------------------------------------------------
// Block drivers
// ---------------------------------------------------------------------

#[inline(always)]
unsafe fn load_rows4<V: I32x + Transpose4>(block: &[i32]) -> [V; 4] {
    unsafe {
        [
            V::load(&block[0..]),
            V::load(&block[4..]),
            V::load(&block[8..]),
            V::load(&block[12..]),
        ]
    }
}

#[inline(always)]
unsafe fn store_rows4<V: I32x>(rows: [V; 4], block: &mut [i32]) {
    unsafe {
        for (index, row) in rows.into_iter().enumerate() {
            row.store(&mut block[index * 4..]);
        }
    }
}

/// Bit-exact vector form of `av1_encoder::wht::iwht4x4`.
///
/// # Safety
/// The caller must have verified `V`'s instruction set is available, and every
/// entry of `quant` must satisfy `|q| <= WHT_INPUT_LIMIT`.
// `#[inline(always)]`, not a hint: this kernel is only ever reached
// through a `#[target_feature]` wrapper in [`super`], and it is only
// compiled *with* that feature when it is inlined into the wrapper. A
// copy LLVM declined to inline is built at the target's baseline
// instead, where every intrinsic it uses is an out-of-line call - see
// the codegen note in [`super`].
#[inline(always)]
pub(crate) unsafe fn iwht4x4<V: I32x + Transpose4>(quant: &[i32; 16]) -> [i32; 16] {
    unsafe {
        let rows = load_rows4::<V>(quant);
        // Lane j of `columns[k]` is element k of row j: one lane per row, so the
        // row pass below transforms all four rows at once.
        let columns = V::transpose4(rows);
        let four = V::splat(4);
        let scaled = [
            columns[0].mul(four),
            columns[1].mul(four),
            columns[2].mul(four),
            columns[3].mul(four),
        ];
        let row_pass = iwht::<V, 2>(scaled);
        // Transposing back leaves one lane per column, which is what the column
        // pass needs.
        let staged = V::transpose4(row_pass);
        let column_pass = iwht::<V, 0>(staged);
        let mut out = [0i32; 16];
        store_rows4(column_pass, &mut out);
        out
    }
}

/// Bit-exact vector form of `av1_encoder::wht::fwht4x4`.
///
/// # Safety
/// The caller must have verified `V`'s instruction set is available, and every
/// entry of `residual` must satisfy `|r| <= WHT_INPUT_LIMIT`.
// `#[inline(always)]`, not a hint: this kernel is only ever reached
// through a `#[target_feature]` wrapper in [`super`], and it is only
// compiled *with* that feature when it is inlined into the wrapper. A
// copy LLVM declined to inline is built at the target's baseline
// instead, where every intrinsic it uses is an out-of-line call - see
// the codegen note in [`super`].
#[inline(always)]
pub(crate) unsafe fn fwht4x4<V: I32x + Transpose4>(residual: &[i32; 16]) -> [i32; 16] {
    unsafe {
        // The forward transform undoes the decoder's column pass first, and the
        // loaded rows already carry one lane per column.
        let rows = load_rows4::<V>(residual);
        let column_pass = iwht_inverse(rows);
        let staged = V::transpose4(column_pass);
        let row_pass = iwht_inverse(staged);
        let out_rows = V::transpose4(row_pass);
        let mut out = [0i32; 16];
        store_rows4(out_rows, &mut out);
        out
    }
}

/// Runs one separable pass of an `N x N` block.
///
/// Reads `$src` row-major, transforms each row with the kernel `$kind`
/// selects, and writes the result *transposed* into `$dst`. Two passes
/// therefore leave the block back in row-major order without a separate
/// transpose step: pass one turns rows into columns, pass two turns them
/// back.
macro_rules! separable_pass {
    ($v:ty, $n:literal, $kind:expr, $src:expr, $dst:expr, $dct:ident, $adst:ident) => {{
        for group in 0..$n / 4 {
            // Lane j of `lanes[k]` is element k of row `4 * group + j`, so the
            // butterfly below transforms four rows at once.
            let mut lanes = [<$v>::zero(); $n];
            for quad in 0..$n / 4 {
                let tile = <$v>::transpose4([
                    <$v>::load(&$src[(4 * group) * $n + 4 * quad..]),
                    <$v>::load(&$src[(4 * group + 1) * $n + 4 * quad..]),
                    <$v>::load(&$src[(4 * group + 2) * $n + 4 * quad..]),
                    <$v>::load(&$src[(4 * group + 3) * $n + 4 * quad..]),
                ]);
                lanes[4 * quad..4 * quad + 4].copy_from_slice(&tile);
            }
            let transformed = match $kind {
                Tx1d::Dct => $dct(lanes),
                Tx1d::Adst => $adst(lanes),
                Tx1d::Identity => identity_pass::<V, $n>(lanes),
            };
            // `transformed[k]` lane j is element k of row `4 * group + j`,
            // which is exactly column `4 * group + j` of output row k.
            for (k, value) in transformed.into_iter().enumerate() {
                value.store(&mut $dst[k * $n + 4 * group..]);
            }
        }
    }};
}

/// Vector form of the identity 1-D pass both `av1_intra::inverse_transform_1d`
/// and `av1_encoder::transform::forward_1d` apply for a half-identity type:
/// every element scaled by `av1_intra::identity_scale` at its size, in the
/// same 14-bit fixed point the butterflies use, and in the same
/// split-accumulator form so a wide input cannot overflow a lane.
#[inline(always)]
unsafe fn identity_pass<V: I32x, const N: usize>(input: [V; N]) -> [V; N] {
    unsafe {
        let scale = identity_scale(N) as i32;
        let mut output = [V::zero(); N];
        for (slot, value) in output.iter_mut().zip(input) {
            *slot = dot_rs14([(value, scale)]);
        }
        output
    }
}

// ---------------------------------------------------------------------
// Forward transforms (issue #140)
// ---------------------------------------------------------------------

/// Bit-exact vector form of one row of `av1_encoder::transform::forward_1d`:
/// `dct_round_shift(sum_n basis[n] * input[n])`.
///
/// Same split-around-bit-14 accumulator as [`dot_rs14`], but a forward basis
/// row has up to 32 terms rather than the butterflies' seven, which would
/// overflow the low half. Folding the low accumulator's completed high bits
/// into `high` every four terms is exact - `x == (x >> 14) * 2^14 + (x &
/// 0x3fff)` holds for negative `x` too - and keeps the low half under `2^30`.
///
/// # Why the fold is a chunk boundary rather than a condition (#403)
///
/// The fold used to sit inside the term loop as `if index % 4 == 3`. That is
/// the same arithmetic, and at 4, 8 and 16 points it costs nothing: LLVM fully
/// unrolls a loop that short, so the condition folds away at compile time and
/// every fourth unrolled term simply carries the two extra operations. At 32
/// points it stops unrolling, and the condition survives into a real branch
/// taken once per term - inside the innermost loop of an `O(N^2)` basis
/// multiply, run `N / 4` groups times `N` outputs times two passes per block.
///
/// The cost of that was not subtle and it was not the host. Measured per
/// vector operation, the 4-, 8- and 16-point kernels all ran at roughly the
/// same rate and the 32-point kernel ran about 2.9x slower - a cliff in cost
/// per instruction at exactly the size that stopped unrolling, with no change
/// in the instruction mix. `av1_forward_dct_32x32` was the only forward
/// transform below parity anywhere as a result, at 0.85x-0.91x `neon` against
/// 3.4x-5.9x for its 4-, 8- and 16-point siblings.
///
/// Writing the fold as the tail of a `chunks_exact(4)` group removes the
/// branch without changing the arithmetic or its order - `N` is 4, 8, 16 or
/// 32, always a multiple of four, so the last group is never partial. On an
/// Apple M1, `av1_forward_dct_32x32` moves from 0.91x to 2.18x `neon`
/// (61.982 ms to 28.563 ms against a 56.681 ms scalar arm), and the other
/// sizes are unchanged because they were already unrolled. `benches/README.md`
/// carries the round.
#[inline(always)]
unsafe fn basis_row_rs14<V: I32x, const N: usize>(input: &[V; N], basis: &[i32]) -> V {
    unsafe {
        let mask = V::splat(0x3fff);
        let mut high = V::zero();
        let mut low = V::zero();
        // `N` is always a multiple of four, so the every-fourth-term fold is
        // the tail of a four-term chunk rather than a condition inside the
        // term loop. Same arithmetic in the same order; see the codegen note
        // below for why the shape rather than the arithmetic is what matters.
        for (values, coefficients) in input.chunks_exact(4).zip(basis.chunks_exact(4)) {
            for (&value, &coefficient) in values.iter().zip(coefficients.iter()) {
                let scale = V::splat(coefficient);
                high = high.add(value.sra::<14>().mul(scale));
                low = low.add(value.and(mask).mul(scale));
            }
            high = high.add(low.sra::<14>());
            low = low.and(mask);
        }
        high.add(round_shift14(low))
    }
}

/// Defines the vector form of one forward 1-D kernel from its basis table.
macro_rules! forward_kernel {
    ($name:ident, $n:literal, $basis:ident) => {
        /// Vector form of the matching `av1_encoder::transform` forward pass.
        #[inline(always)]
        unsafe fn $name<V: I32x>(input: [V; $n]) -> [V; $n] {
            unsafe {
                let mut output = [V::zero(); $n];
                for (k, slot) in output.iter_mut().enumerate() {
                    *slot = basis_row_rs14(&input, &$basis[k * $n..(k + 1) * $n]);
                }
                output
            }
        }
    };
}

forward_kernel!(fdct4, 4, FDCT4);
forward_kernel!(fdct8, 8, FDCT8);
forward_kernel!(fdct16, 16, FDCT16);
forward_kernel!(fdct32, 32, FDCT32);
forward_kernel!(fadst4, 4, FADST4);
forward_kernel!(fadst8, 8, FADST8);
forward_kernel!(fadst16, 16, FADST16);

/// Defines the `N x N` forward transform driver for one block size.
///
/// `$pre` and `$mid` are that size's input left shift and inter-pass rounding
/// right shift (see `av1_encoder::transform`); `$adst` is the DCT kernel again
/// at 32 points, where AV1 defines no ADST and the dispatcher has already
/// normalized the request.
macro_rules! forward_transform_driver {
    ($name:ident, $n:literal, $pre:literal, $mid:literal, $dct:ident, $adst:ident) => {
        /// Bit-exact vector form of `av1_encoder::transform::forward_transform`
        /// for one
        #[doc = concat!(stringify!($n), "x", stringify!($n), " block.")]
        ///
        /// # Safety
        /// The caller must have verified `V`'s instruction set is available
        /// and that `residual` is within `input_limit`.
        // Inlined into its `#[target_feature]` wrapper unconditionally; see
        // the codegen note in [`super`].
        #[inline(always)]
        pub(crate) unsafe fn $name<V: I32x + Transpose4>(
            residual: &[i32],
            column: Tx1d,
            row: Tx1d,
            lr_flip: bool,
            ud_flip: bool,
            out: &mut [i32],
        ) -> bool {
            unsafe {
                // `FLIPADST` reverses the inverse transform's output along an
                // axis, so the forward transform reverses its input instead.
                let mut source = [0i32; $n * $n];
                for target_row in 0..$n {
                    let source_row = if ud_flip {
                        $n - 1 - target_row
                    } else {
                        target_row
                    };
                    for target_column in 0..$n {
                        let source_column = if lr_flip {
                            $n - 1 - target_column
                        } else {
                            target_column
                        };
                        source[target_row * $n + target_column] =
                            residual[source_row * $n + source_column] << $pre;
                    }
                }

                let mut staged = [0i32; $n * $n];
                separable_pass!(V, $n, row, source, staged, $dct, $adst);
                if !within_limit(&staged, forward_staged_limit($n)) {
                    return false;
                }
                for value in &mut staged {
                    *value = (*value + ((1 << $mid) >> 1)) >> $mid;
                }
                separable_pass!(V, $n, column, staged, out, $dct, $adst);
                true
            }
        }
    };
}

forward_transform_driver!(forward_transform4, 4, 2, 0, fdct4, fadst4);
forward_transform_driver!(forward_transform8, 8, 1, 0, fdct8, fadst8);
forward_transform_driver!(forward_transform16, 16, 0, 0, fdct16, fadst16);
forward_transform_driver!(forward_transform32, 32, 0, 2, fdct32, fdct32);
