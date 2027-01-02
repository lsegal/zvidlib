//! The CABAC arithmetic encoder (H.264 section 9.3.4), its context
//! initialization (section 9.3.1.1), and the binarizations of the syntax
//! elements the encoder writes (section 9.3.2) that do not depend on
//! neighboring macroblocks.

use crate::bitstream::BitWriter;
use crate::tables::{CABAC_CONTEXTS, CABAC_INIT_I, CABAC_INIT_P, RANGE_TAB_LPS, TRANS_IDX_LPS};

/// `ctxBlockCat` of the residual blocks the encoder writes (table 9-42).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BlockCat {
    LumaDc = 0,
    LumaAc = 1,
    Luma4x4 = 2,
    ChromaDc = 3,
    ChromaAc = 4,
    Luma8x8 = 5,
}

/// The `ctxIdxOffset`s of the syntax elements the encoder writes (table
/// 9-34).
pub(crate) mod ctx {
    pub(crate) const MB_TYPE_I: usize = 3;
    pub(crate) const MB_SKIP_P: usize = 11;
    pub(crate) const MB_TYPE_P: usize = 14;
    pub(crate) const MB_TYPE_P_INTRA: usize = 17;
    pub(crate) const SUB_MB_TYPE_P: usize = 21;
    pub(crate) const MB_SKIP_B: usize = 24;
    pub(crate) const MB_TYPE_B: usize = 27;
    pub(crate) const MB_TYPE_B_INTRA: usize = 32;
    pub(crate) const SUB_MB_TYPE_B: usize = 36;
    pub(crate) const MVD_X: usize = 40;
    pub(crate) const MVD_Y: usize = 47;
    pub(crate) const MB_QP_DELTA: usize = 60;
    pub(crate) const INTRA_CHROMA_PRED_MODE: usize = 64;
    pub(crate) const PREV_INTRA4X4_PRED_MODE: usize = 68;
    pub(crate) const REM_INTRA4X4_PRED_MODE: usize = 69;
    pub(crate) const CBP_LUMA: usize = 73;
    pub(crate) const CBP_CHROMA: usize = 77;
    pub(crate) const CODED_BLOCK_FLAG: usize = 85;
    pub(crate) const TRANSFORM_SIZE_8X8: usize = 399;
}

/// Per `ctxBlockCat`: `ctxIdxBlockCatOffset` of `coded_block_flag` (table
/// 9-40; 8x8 blocks of 4:2:0 streams code none), and the first `ctxIdx` of
/// frame coded `significant_coeff_flag`, `last_significant_coeff_flag` and
/// `coeff_abs_level_minus1` (tables 9-34 and 9-40): 8x8 blocks have contexts
/// of their own from ctxIdx 402.
const CODED_BLOCK_FLAG_CAT: [usize; 5] = [0, 4, 8, 12, 16];
const SIGNIFICANT: [usize; 6] = [105, 120, 134, 149, 152, 402];
const LAST_SIGNIFICANT: [usize; 6] = [166, 181, 195, 210, 213, 417];
const ABS_LEVEL: [usize; 6] = [227, 237, 247, 257, 266, 426];

/// `ctxIdxInc` of `significant_coeff_flag` and of
/// `last_significant_coeff_flag` in a frame coded 8x8 block by scan position
/// (table 9-43).
const SIGNIFICANT_8X8: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8,
    7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12,
    13, 11, 14, 10, 12,
];
const LAST_SIGNIFICANT_8X8: [u8; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
];

/// The context variables of a slice: `pStateIdx << 1 | valMPS`.
fn init_contexts(slice_qp: u8, intra: bool) -> [u8; CABAC_CONTEXTS] {
    let table = if intra { &CABAC_INIT_I } else { &CABAC_INIT_P };
    let qp = i32::from(slice_qp.min(51));
    std::array::from_fn(|i| {
        let (m, n) = table[i];
        let pre = (((i32::from(m) * qp) >> 4) + i32::from(n)).clamp(1, 126);
        if pre <= 63 {
            ((63 - pre) << 1) as u8
        } else {
            (((pre - 64) << 1) | 1) as u8
        }
    })
}

/// Where an Intra16x16 `mb_type`'s suffix is coded (table 9-34): in an I
/// slice, with the first bin's increment, or after the intra prefix of a P
/// or B slice.
#[derive(Clone, Copy, Debug)]
pub(crate) enum MbTypeSuffix {
    I(usize),
    P,
    B,
}

/// The arithmetic encoder of one slice's data.
pub(crate) struct CabacWriter {
    contexts: [u8; CABAC_CONTEXTS],
    low: u32,
    range: u32,
    outstanding: u32,
    first_bit: bool,
    out: BitWriter,
    /// Bins coded so far, which bound the slice's size from below (section
    /// 7.4.2.10).
    bins: u64,
}

impl CabacWriter {
    /// Starts the slice data of an I slice (`intra`) or a P or B slice coded
    /// with `cabac_init_idc` 0 at `slice_qp`.
    pub(crate) fn new(slice_qp: u8, intra: bool) -> Self {
        Self {
            contexts: init_contexts(slice_qp, intra),
            low: 0,
            range: 510,
            outstanding: 0,
            first_bit: true,
            out: BitWriter::new(),
            bins: 0,
        }
    }

    fn put_bit(&mut self, bit: u32) {
        if self.first_bit {
            self.first_bit = false;
        } else {
            self.out.bits(1, bit);
        }
        while self.outstanding > 0 {
            self.out.bits(1, 1 - bit);
            self.outstanding -= 1;
        }
    }

    fn renormalize(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(1);
            } else {
                self.low -= 256;
                self.outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    /// Codes `bin` with the context `ctx_idx` (section 9.3.4.2).
    pub(crate) fn decision(&mut self, ctx_idx: usize, bin: bool) {
        self.bins += 1;
        let state = self.contexts[ctx_idx];
        let p_state = usize::from(state >> 1);
        let mps = state & 1 == 1;
        let lps = u32::from(RANGE_TAB_LPS[p_state][((self.range >> 6) & 3) as usize]);
        self.range -= lps;
        if bin != mps {
            self.low += self.range;
            self.range = lps;
        }
        self.contexts[ctx_idx] = next_state(state, bin);
        self.renormalize();
    }

    /// Codes `bin` with equal probabilities (section 9.3.4.4).
    pub(crate) fn bypass(&mut self, bin: bool) {
        self.bins += 1;
        self.low <<= 1;
        if bin {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put_bit(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put_bit(0);
        } else {
            self.low -= 512;
            self.outstanding += 1;
        }
    }

    /// Codes a terminating bin (section 9.3.4.5): `end_of_slice_flag`, or
    /// the bin of an intra `mb_type` that selects I_PCM. A set bin flushes
    /// the engine, writing the `rbsp_stop_one_bit` last.
    pub(crate) fn terminate(&mut self, bin: bool) {
        self.bins += 1;
        self.range -= 2;
        if bin {
            self.low += self.range;
            self.range = 2;
            self.renormalize();
            self.put_bit((self.low >> 9) & 1);
            self.out.bits(2, ((self.low >> 7) & 3) | 1);
        } else {
            self.renormalize();
        }
    }

    /// The slice data after the final `end_of_slice_flag`, padded to a byte
    /// boundary, and the number of bins it codes.
    pub(crate) fn finish(self) -> (Vec<u8>, u64) {
        (self.out.finish_aligned(), self.bins)
    }

    /// The `k`-th order Exp-Golomb bypass suffix of `value` (section
    /// 9.3.2.3).
    fn exp_golomb(&mut self, value: u32, k: u32) {
        exp_golomb(self, value, k);
    }

    /// A snapshot of the context states, to estimate what coding choices
    /// would cost from here.
    pub(crate) fn cost(&self) -> CabacCost {
        CabacCost {
            contexts: self.contexts,
            bits: 0.0,
        }
    }

    /// The suffix of an Intra16x16 `mb_type` after its prefix (table 9-36):
    /// in an I slice at offset 3 with the first bin's increment, or in a P or
    /// B slice at offset 17 or 32 after the intra prefix.
    pub(crate) fn intra16_mb_type(
        &mut self,
        suffix: MbTypeSuffix,
        mode: u8,
        chroma_cbp: u8,
        luma_coded: bool,
    ) {
        // Bins 0, 2 and 3 onwards, and whether the chroma bins shift the
        // prediction mode bins' contexts.
        let (first, state, s) = match suffix {
            MbTypeSuffix::I(inc) => (ctx::MB_TYPE_I + inc, ctx::MB_TYPE_I + 2, 1),
            MbTypeSuffix::P => (ctx::MB_TYPE_P_INTRA, ctx::MB_TYPE_P_INTRA, 0),
            MbTypeSuffix::B => (ctx::MB_TYPE_B_INTRA, ctx::MB_TYPE_B_INTRA, 0),
        };
        self.decision(first, true); // not I_NxN
        self.terminate(false); // not I_PCM
        self.decision(state + 1, luma_coded);
        self.decision(state + 2, chroma_cbp != 0);
        if chroma_cbp != 0 {
            self.decision(state + 2 + s, chroma_cbp == 2);
        }
        self.decision(state + 3 + s, mode & 2 != 0);
        self.decision(state + 3 + 2 * s, mode & 1 != 0);
    }

    /// The bins of a B slice `mb_type`, or of the prefix of an intra one
    /// (section 9.3.3.1.2): the first bin's increment `inc` counts the left
    /// and top neighbors that are neither B_Skip nor B_Direct_16x16, the
    /// second takes increment 3, the third 4 after a set second bin and 5
    /// otherwise (the bin that picks B_L0_16x16 or B_L1_16x16), and the rest
    /// 5.
    pub(crate) fn b_mb_type(&mut self, inc: usize, bins: &[bool]) {
        for (index, &bin) in bins.iter().enumerate() {
            let ctx_inc = match index {
                0 => inc,
                1 => 3,
                2 if bins[1] => 4,
                2 => 5,
                _ => 5,
            };
            self.decision(ctx::MB_TYPE_B + ctx_inc, bin);
        }
    }

    /// `mvd_lX[][][comp]`: `offset` is [`ctx::MVD_X`] or [`ctx::MVD_Y`] and
    /// `inc` the first bin's increment.
    pub(crate) fn mvd(&mut self, offset: usize, inc: usize, value: i32) {
        let magnitude = value.unsigned_abs();
        self.decision(offset + inc, magnitude != 0);
        if magnitude == 0 {
            return;
        }
        let prefix = magnitude.min(9);
        let mut ctx_inc = 3;
        for _ in 1..prefix {
            self.decision(offset + ctx_inc, true);
            ctx_inc = (ctx_inc + 1).min(6);
        }
        if prefix < 9 {
            self.decision(offset + ctx_inc, false);
        } else {
            self.exp_golomb(magnitude - 9, 3);
        }
        self.bypass(value < 0);
    }

    /// `intra_chroma_pred_mode` (truncated unary, cMax 3).
    pub(crate) fn intra_chroma_pred_mode(&mut self, inc: usize, mode: u8) {
        self.decision(ctx::INTRA_CHROMA_PRED_MODE + inc, mode != 0);
        for bin in 1..3 {
            if mode < bin {
                return;
            }
            self.decision(ctx::INTRA_CHROMA_PRED_MODE + 3, mode > bin);
        }
    }

    /// A zero `mb_qp_delta`. The encoder codes every macroblock at the slice
    /// QP, so the previous macroblock's delta is zero too and the increment
    /// is 0.
    pub(crate) fn zero_mb_qp_delta(&mut self) {
        self.decision(ctx::MB_QP_DELTA, false);
    }

    /// One residual block (section 7.3.5.3.3): its `coded_block_flag`
    /// with the increment `inc`, then, for a block with nonzero levels, the
    /// significance map and the levels. `coefficients` are in scan order.
    /// An 8x8 block codes no `coded_block_flag`, so it must have a nonzero
    /// level. Returns the number of nonzero coefficients.
    pub(crate) fn residual_block(&mut self, cat: BlockCat, inc: usize, coefficients: &[i32]) -> u8 {
        residual_block(self, cat, inc, coefficients)
    }
}

/// Where bins go: the arithmetic encoder, or an estimate of its rate.
pub(crate) trait Bins {
    fn decision(&mut self, ctx_idx: usize, bin: bool);
    fn bypass(&mut self, bin: bool);
}

impl Bins for CabacWriter {
    fn decision(&mut self, ctx_idx: usize, bin: bool) {
        CabacWriter::decision(self, ctx_idx, bin);
    }

    fn bypass(&mut self, bin: bool) {
        CabacWriter::bypass(self, bin);
    }
}

/// The context state after coding `bin` in `state`, `pStateIdx << 1 |
/// valMPS` (section 9.3.4.2).
fn next_state(state: u8, bin: bool) -> u8 {
    let p_state = usize::from(state >> 1);
    let mps = state & 1 == 1;
    if bin == mps {
        (((p_state + 1).min(62) as u8) << 1) | u8::from(mps)
    } else {
        let mps = if p_state == 0 { !mps } else { mps };
        (TRANS_IDX_LPS[p_state] << 1) | u8::from(mps)
    }
}

/// The `k`-th order Exp-Golomb bypass suffix of `value` (section 9.3.2.3).
fn exp_golomb(bins: &mut impl Bins, mut value: u32, mut k: u32) {
    while value >= 1 << k {
        bins.bypass(true);
        value -= 1 << k;
        k += 1;
    }
    bins.bypass(false);
    while k > 0 {
        k -= 1;
        bins.bypass((value >> k) & 1 == 1);
    }
}

/// See [`CabacWriter::residual_block`].
fn residual_block(bins: &mut impl Bins, cat: BlockCat, inc: usize, coefficients: &[i32]) -> u8 {
    let cat_index = cat as usize;
    let coded = coefficients.iter().filter(|&&v| v != 0).count();
    if cat == BlockCat::Luma8x8 {
        debug_assert!(coded != 0, "a coded 8x8 block has a nonzero level");
    } else {
        bins.decision(
            ctx::CODED_BLOCK_FLAG + CODED_BLOCK_FLAG_CAT[cat_index] + inc,
            coded != 0,
        );
    }
    if coded == 0 {
        return 0;
    }
    let last_index = coefficients.len() - 1;
    let last = coefficients
        .iter()
        .rposition(|&v| v != 0)
        .expect("the block has a nonzero level");
    let significant = SIGNIFICANT[cat_index];
    let last_significant = LAST_SIGNIFICANT[cat_index];
    for (i, &value) in coefficients[..last_index].iter().enumerate() {
        // Chroma DC contexts step every `NumC8x8` coefficients, one for
        // 4:2:0's four and two for 4:2:2's eight, up to the third (section
        // 9.3.3.1.3), and 8x8 blocks map positions to contexts.
        let (inc, last_inc) = match cat {
            BlockCat::ChromaDc => {
                let inc = (i / (coefficients.len() / 4)).min(2);
                (inc, inc)
            }
            BlockCat::Luma8x8 => (
                usize::from(SIGNIFICANT_8X8[i]),
                usize::from(LAST_SIGNIFICANT_8X8[i]),
            ),
            _ => (i, i),
        };
        bins.decision(significant + inc, value != 0);
        if value != 0 {
            bins.decision(last_significant + last_inc, i == last);
            if i == last {
                break;
            }
        }
    }
    let abs_level = ABS_LEVEL[cat_index];
    let greater_cap = if cat == BlockCat::ChromaDc { 3 } else { 4 };
    let (mut equal_one, mut greater_one) = (0usize, 0usize);
    for &value in coefficients[..=last].iter().rev().filter(|&&v| v != 0) {
        let minus1 = value.unsigned_abs() - 1;
        let first = if greater_one != 0 {
            0
        } else {
            (1 + equal_one).min(4)
        };
        bins.decision(abs_level + first, minus1 != 0);
        if minus1 != 0 {
            let ctx = abs_level + 5 + greater_one.min(greater_cap);
            let prefix = minus1.min(14);
            for _ in 1..prefix {
                bins.decision(ctx, true);
            }
            if prefix < 14 {
                bins.decision(ctx, false);
            } else {
                exp_golomb(bins, minus1 - 14, 0);
            }
            greater_one += 1;
        } else {
            equal_one += 1;
        }
        bins.bypass(value < 0);
    }
    coded as u8
}

/// The bits CABAC would spend on bins, estimated from a snapshot of the
/// context states that it updates as the encoder would: each decision costs
/// `-log2` of the probability its context gives the bin, and each bypass
/// bin one bit.
#[derive(Clone)]
pub(crate) struct CabacCost {
    contexts: [u8; CABAC_CONTEXTS],
    bits: f64,
}

impl CabacCost {
    /// The bits of the bins so far.
    pub(crate) fn bits(&self) -> f64 {
        self.bits
    }

    /// See [`CabacWriter::residual_block`].
    pub(crate) fn residual_block(&mut self, cat: BlockCat, inc: usize, coefficients: &[i32]) -> u8 {
        residual_block(self, cat, inc, coefficients)
    }
}

impl Bins for CabacCost {
    fn decision(&mut self, ctx_idx: usize, bin: bool) {
        let state = self.contexts[ctx_idx];
        let mps = state & 1 == 1;
        self.bits += STATE_BITS[usize::from(state >> 1)][usize::from(bin == mps)];
        self.contexts[ctx_idx] = next_state(state, bin);
    }

    fn bypass(&mut self, _bin: bool) {
        self.bits += 1.0;
    }
}

/// By `pStateIdx`, the bits of a least and a most probable bin: the
/// probability of the least probable symbol is `0.5 * alpha^pStateIdx` with
/// `alpha = (0.01875 / 0.5)^(1/63)` (section 9.3.1.1, note).
static STATE_BITS: std::sync::LazyLock<[[f64; 2]; 64]> = std::sync::LazyLock::new(|| {
    let alpha = (0.01875f64 / 0.5).powf(1.0 / 63.0);
    std::array::from_fn(|state| {
        let lps = 0.5 * alpha.powi(state as i32);
        [-lps.log2(), -(1.0 - lps).log2()]
    })
});

/// The `cabac_zero_word`s to append to a slice NAL unit of `nal_bytes`
/// holding `bins` bins in a picture of `macroblocks` macroblocks, so the bin
/// count stays within section 7.4.2.10's bound: at most 32/3 bins per byte
/// plus 96 per macroblock. Each word adds three
/// bytes once emulation prevention escapes it.
pub(crate) fn cabac_zero_words(bins: u64, nal_bytes: u64, macroblocks: u64) -> u64 {
    let allowed = |bytes: u64| 32 * bytes / 3 + 96 * macroblocks;
    if bins <= allowed(nal_bytes) {
        return 0;
    }
    let needed_bytes = ((bins - 96 * macroblocks) * 3).div_ceil(32);
    (needed_bytes - nal_bytes).div_ceil(3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contexts_initialize_by_the_formula() {
        // ctxIdx 0 in an I slice is (20, -15): at QP 26, preCtxState is
        // ((20 * 26) >> 4) - 15 = 17, so pStateIdx 46 with valMPS 0.
        assert_eq!(init_contexts(26, true)[0], 46 << 1);
        // ctxIdx 11 (mb_skip_flag) in a P slice is (23, 33): at QP 26,
        // 37 + 33 = 70, so pStateIdx 6 with valMPS 1.
        assert_eq!(init_contexts(26, false)[11], (6 << 1) | 1);
    }

    #[test]
    fn a_flushed_empty_slice_ends_with_the_stop_bit() {
        let mut writer = CabacWriter::new(26, true);
        writer.terminate(true);
        let (bytes, bins) = writer.finish();
        assert_eq!(bins, 1);
        // A decoder's first nine bits, 509, reach past codIRange - 2 = 508,
        // so it reads the flag as set; the stop bit and zero padding follow.
        assert_eq!(bytes, [0b1111_1110, 0b1000_0000]);
    }

    #[test]
    fn exp_golomb_suffix_codes_by_order() {
        // EG0 of 0 is one bin, of 1 is three (1, 0, 0), of 5 is five.
        for (value, k, expected) in [(0, 0, 1), (1, 0, 3), (5, 0, 5), (0, 3, 4), (8, 3, 6)] {
            let mut writer = CabacWriter::new(26, true);
            writer.exp_golomb(value, k);
            assert_eq!(writer.bins, expected, "EG{k} of {value}");
        }
    }

    #[test]
    fn zero_words_restore_the_bin_bound() {
        assert_eq!(cabac_zero_words(1000, 100, 4), 0);
        // 4000 bins in 4 macroblocks need 3616 * 3 / 32 = 339 bytes.
        let words = cabac_zero_words(4000, 100, 4);
        let bytes = 100 + 3 * words;
        assert!(4000 <= 32 * bytes / 3 + 384, "{words} words");
        assert!(
            4000 > 32 * (bytes - 3) / 3 + 384,
            "{words} words is not the fewest"
        );
    }
}
