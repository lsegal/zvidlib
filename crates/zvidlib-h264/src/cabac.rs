//! The CABAC arithmetic decoding engine (clause 9.3.1.2 and 9.3.3.2), its
//! context initialization (clause 9.3.1.1) and the binarizations that do not
//! depend on neighboring macroblocks.

use crate::bitreader::BitReader;
use crate::error::{Res, malformed};
use crate::tables::{CABAC_INIT_I, CABAC_INIT_PB, RANGE_TAB_LPS};

/// `transIdxLPS` of Table 9-45.
const TRANS_IDX_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21,
    21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34,
    34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// The number of contexts 4:2:0 streams use (ctxIdx 0 to 459).
pub(crate) const NUM_CONTEXTS: usize = 460;

/// One context variable: `pStateIdx << 1 | valMPS`.
pub(crate) type Context = u8;

pub(crate) fn init_contexts(slice_qp: i32, cabac_init_idc: Option<u32>) -> [Context; NUM_CONTEXTS] {
    let table = match cabac_init_idc {
        None => &CABAC_INIT_I,
        Some(idc) => &CABAC_INIT_PB[idc as usize],
    };
    let qp = slice_qp.clamp(0, 51);
    let mut contexts = [0u8; NUM_CONTEXTS];
    for (context, &[m, n]) in contexts.iter_mut().zip(table.iter()) {
        let pre = (((i32::from(m) * qp) >> 4) + i32::from(n)).clamp(1, 126);
        *context = if pre <= 63 {
            ((63 - pre) << 1) as u8
        } else {
            (((pre - 64) << 1) | 1) as u8
        };
    }
    contexts
}

/// The arithmetic decoder over a slice's data, reading from a bit position in
/// its RBSP.
pub(crate) struct CabacDecoder<'a> {
    data: &'a [u8],
    /// The next byte to load into `cache`.
    next_byte: usize,
    /// Unread bits, left-aligned.
    cache: u64,
    cache_bits: u32,
    range: u32,
    offset: u32,
    pub(crate) contexts: [Context; NUM_CONTEXTS],
}

impl<'a> CabacDecoder<'a> {
    /// Starts decoding at `bit_pos`, which must be byte aligned (after the
    /// `cabac_alignment_one_bit`s).
    pub(crate) fn new(
        data: &'a [u8],
        byte_pos: usize,
        contexts: [Context; NUM_CONTEXTS],
    ) -> Res<Self> {
        let mut decoder = Self {
            data,
            next_byte: byte_pos,
            cache: 0,
            cache_bits: 0,
            range: 510,
            offset: 0,
            contexts,
        };
        decoder.start()?;
        Ok(decoder)
    }

    fn start(&mut self) -> Res<()> {
        self.range = 510;
        self.offset = self.read_bits(9);
        if self.offset >= 510 {
            return Err(malformed("CABAC codIOffset starts out of range"));
        }
        Ok(())
    }

    #[inline]
    fn refill(&mut self) {
        while self.cache_bits <= 56 {
            let byte = self.data.get(self.next_byte).copied().unwrap_or(0);
            self.next_byte += 1;
            self.cache |= u64::from(byte) << (56 - self.cache_bits);
            self.cache_bits += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.cache_bits < n {
            self.refill();
        }
        let value = (self.cache >> (64 - n)) as u32;
        self.cache <<= n;
        self.cache_bits -= n;
        value
    }

    /// Whether decoding has run past the end of the slice data, which only a
    /// damaged stream does.
    pub(crate) fn overran(&self) -> bool {
        let consumed_bytes = self
            .next_byte
            .saturating_sub((self.cache_bits / 8) as usize);
        consumed_bytes > self.data.len() + 2
    }

    /// The bit position just after the last bit the engine has read.
    fn bit_pos(&self) -> usize {
        self.next_byte * 8 - self.cache_bits as usize
    }

    #[inline]
    pub(crate) fn decision(&mut self, ctx_idx: usize) -> u32 {
        let state = self.contexts[ctx_idx];
        let p_state = usize::from(state >> 1);
        let mps = u32::from(state & 1);
        let lps = u32::from(RANGE_TAB_LPS[p_state][((self.range >> 6) & 3) as usize]);
        self.range -= lps;
        let bin;
        if self.offset >= self.range {
            bin = 1 - mps;
            self.offset -= self.range;
            self.range = lps;
            let next = TRANS_IDX_LPS[p_state];
            let next_mps = if p_state == 0 { 1 - mps } else { mps };
            self.contexts[ctx_idx] = (next << 1) | next_mps as u8;
        } else {
            bin = mps;
            let next = (p_state + 1).min(62) as u8;
            self.contexts[ctx_idx] = (next << 1) | mps as u8;
        }
        if self.range < 256 {
            let shift = self.range.leading_zeros() - 23;
            self.range <<= shift;
            self.offset = (self.offset << shift) | self.read_bits(shift);
        }
        bin
    }

    #[inline]
    pub(crate) fn bypass(&mut self) -> u32 {
        self.offset = (self.offset << 1) | self.read_bits(1);
        if self.offset >= self.range {
            self.offset -= self.range;
            1
        } else {
            0
        }
    }

    pub(crate) fn terminate(&mut self) -> u32 {
        self.range -= 2;
        if self.offset >= self.range {
            1
        } else {
            if self.range < 256 {
                let shift = self.range.leading_zeros() - 23;
                self.range <<= shift;
                self.offset = (self.offset << shift) | self.read_bits(shift);
            }
            0
        }
    }

    /// Reads the `pcm_sample`s of an I_PCM macroblock that follow a
    /// terminating bin, then restarts the engine after them (clause
    /// 9.3.1.2).
    /// `out` holds 256 luma samples, then none (4:0:0), 128 (4:2:0) or 256
    /// (4:2:2) chroma samples.
    pub(crate) fn read_pcm(&mut self, out: &mut [u16], depth: [u32; 2]) -> Res<()> {
        let byte = self.bit_pos().div_ceil(8);
        // 256 luma samples and every chroma format's chroma samples always
        // fill whole bytes.
        let chroma = out.len().saturating_sub(256);
        let end = byte + (256 * depth[0] as usize + chroma * depth[1] as usize) / 8;
        if end > self.data.len() {
            return Err(malformed("I_PCM samples run past the end of the slice"));
        }
        read_pcm_samples(&mut BitReader::new(&self.data[byte..end]), out, depth)?;
        self.next_byte = end;
        self.cache = 0;
        self.cache_bits = 0;
        self.start()
    }

    /// Exp-Golomb bypass suffix of order `k` (clause 9.3.2.3).
    fn exp_golomb_bypass(&mut self, mut k: u32) -> Res<u32> {
        let mut value = 0u32;
        while self.bypass() == 1 {
            value = value
                .checked_add(1 << k)
                .ok_or_else(|| malformed("CABAC Exp-Golomb suffix overflows"))?;
            k += 1;
            if k >= 31 {
                return Err(malformed("CABAC Exp-Golomb suffix is too long"));
            }
        }
        let mut suffix = 0u32;
        for _ in 0..k {
            suffix = (suffix << 1) | self.bypass();
        }
        value
            .checked_add(suffix)
            .ok_or_else(|| malformed("CABAC Exp-Golomb suffix overflows"))
    }

    /// One `mvd_lX` component: `ctx_offset` is 40 (x) or 47 (y) and
    /// `ctx_inc0` the first bin's increment from the neighbors' |mvd| sum.
    pub(crate) fn mvd(&mut self, ctx_offset: usize, ctx_inc0: usize) -> Res<i32> {
        if self.decision(ctx_offset + ctx_inc0) == 0 {
            return Ok(0);
        }
        let mut prefix = 1u32;
        let mut ctx_inc = 3;
        while prefix < 9 && self.decision(ctx_offset + ctx_inc) == 1 {
            prefix += 1;
            if ctx_inc < 6 {
                ctx_inc += 1;
            }
        }
        let magnitude = if prefix >= 9 {
            prefix + self.exp_golomb_bypass(3)?
        } else {
            prefix
        };
        let magnitude = i32::try_from(magnitude).map_err(|_| malformed("mvd overflows"))?;
        Ok(if self.bypass() == 1 {
            -magnitude
        } else {
            magnitude
        })
    }

    /// `ref_idx_lX` (unary), with the first bin's increment.
    pub(crate) fn ref_idx(&mut self, ctx_inc0: usize, max: u32) -> Res<u32> {
        let mut value = 0;
        let mut ctx = 54 + ctx_inc0;
        while self.decision(ctx) == 1 {
            value += 1;
            ctx = if value == 1 { 54 + 4 } else { 54 + 5 };
            if value > max {
                return Err(malformed("ref_idx is out of range"));
            }
        }
        Ok(value)
    }

    /// `mb_qp_delta`, with the first bin's increment.
    pub(crate) fn mb_qp_delta(&mut self, ctx_inc0: usize) -> Res<i32> {
        if self.decision(60 + ctx_inc0) == 0 {
            return Ok(0);
        }
        let mut k = 1u32;
        let mut ctx = 60 + 2;
        while self.decision(ctx) == 1 {
            k += 1;
            ctx = 60 + 3;
            if k > 104 {
                return Err(malformed("mb_qp_delta is out of range"));
            }
        }
        let magnitude = k.div_ceil(2) as i32;
        Ok(if k % 2 == 1 { magnitude } else { -magnitude })
    }

    /// `intra_chroma_pred_mode` (truncated unary, cMax 3).
    pub(crate) fn intra_chroma_pred_mode(&mut self, ctx_inc0: usize) -> u8 {
        if self.decision(64 + ctx_inc0) == 0 {
            return 0;
        }
        if self.decision(64 + 3) == 0 {
            return 1;
        }
        if self.decision(64 + 3) == 0 { 2 } else { 3 }
    }

    /// `prev_intra4x4_pred_mode_flag` / `rem_intra4x4_pred_mode` (the 8x8
    /// forms share the contexts): `None` for "use the predicted mode".
    pub(crate) fn intra_pred_mode(&mut self) -> Option<u8> {
        if self.decision(68) == 1 {
            return None;
        }
        let mut rem = 0u8;
        for bit in 0..3 {
            rem |= (self.decision(69) as u8) << bit;
        }
        Some(rem)
    }

    /// `coded_block_pattern`: `luma_inc(b8, cbp_so_far)` gives each luma
    /// bin's increment and `chroma_inc(bin)` each chroma prefix bin's. A
    /// 4:0:0 stream (`chroma` false) codes no chroma prefix.
    pub(crate) fn coded_block_pattern(
        &mut self,
        mut luma_inc: impl FnMut(usize, u8) -> usize,
        chroma_inc: impl Fn(usize) -> usize,
        chroma: bool,
    ) -> u8 {
        let mut cbp = 0u8;
        for b8 in 0..4 {
            let inc = luma_inc(b8, cbp);
            cbp |= (self.decision(73 + inc) as u8) << b8;
        }
        if chroma && self.decision(77 + chroma_inc(0)) == 1 {
            let chroma = 1 + self.decision(77 + 4 + chroma_inc(1)) as u8;
            cbp |= chroma << 4;
        }
        cbp
    }

    /// The intra `mb_type` binarization (Table 9-36) after its prefix in a P
    /// or B slice (`base` 17 or 32) or in an I slice (`base` 3, with the first
    /// bin's increment `ctx_inc0`). Returns the I-slice `mb_type` (0 to 25).
    pub(crate) fn intra_mb_type(&mut self, base: usize, intra_slice: bool, ctx_inc0: usize) -> u32 {
        let state = if intra_slice {
            if self.decision(base + ctx_inc0) == 0 {
                return 0;
            }
            base + 2
        } else {
            if self.decision(base) == 0 {
                return 0;
            }
            base
        };
        if self.terminate() == 1 {
            return 25;
        }
        let s = usize::from(intra_slice);
        let mut mb_type = 1;
        mb_type += 12 * self.decision(state + 1);
        if self.decision(state + 2) == 1 {
            mb_type += 4 + 4 * self.decision(state + 2 + s);
        }
        mb_type += 2 * self.decision(state + 3 + s);
        mb_type += self.decision(state + 3 + 2 * s);
        mb_type
    }

    /// `mb_type` in a P slice: 0 to 4, or 5 + an intra type.
    pub(crate) fn p_mb_type(&mut self) -> u32 {
        if self.decision(14) == 0 {
            if self.decision(15) == 0 {
                3 * self.decision(16)
            } else {
                2 - self.decision(17)
            }
        } else {
            5 + self.intra_mb_type(17, false, 0)
        }
    }

    /// `mb_type` in a B slice: 0 to 22, or 23 + an intra type.
    pub(crate) fn b_mb_type(&mut self, ctx_inc0: usize) -> u32 {
        if self.decision(27 + ctx_inc0) == 0 {
            return 0;
        }
        if self.decision(27 + 3) == 0 {
            return 1 + self.decision(27 + 5);
        }
        let mut bits = self.decision(27 + 4) << 3;
        bits |= self.decision(27 + 5) << 2;
        bits |= self.decision(27 + 5) << 1;
        bits |= self.decision(27 + 5);
        match bits {
            0..=7 => bits + 3,
            13 => 23 + self.intra_mb_type(32, false, 0),
            14 => 11,
            15 => 22,
            _ => ((bits << 1) | self.decision(27 + 5)) - 4,
        }
    }

    pub(crate) fn p_sub_mb_type(&mut self) -> u32 {
        if self.decision(21) == 1 {
            return 0;
        }
        if self.decision(22) == 0 {
            return 1;
        }
        if self.decision(23) == 1 { 2 } else { 3 }
    }

    pub(crate) fn b_sub_mb_type(&mut self) -> u32 {
        if self.decision(36) == 0 {
            return 0;
        }
        if self.decision(37) == 0 {
            return 1 + self.decision(39);
        }
        let mut sub_type = 3;
        if self.decision(38) == 1 {
            if self.decision(39) == 1 {
                return 11 + self.decision(39);
            }
            sub_type += 4;
        }
        sub_type += 2 * self.decision(39);
        sub_type += self.decision(39);
        sub_type
    }

    /// Decodes one residual block's coefficients into `coeffs` (indexed by
    /// scan position from 0), after its `coded_block_flag` was found set.
    /// `cat` is the `ctxBlockCat` (0 to 5) and `max_coeff` the number of
    /// coefficients the block codes. Returns the number of non-zero
    /// coefficients.
    /// `field` selects the contexts of field-coded blocks (field pictures and
    /// field macroblocks).
    pub(crate) fn residual_block(
        &mut self,
        cat: usize,
        max_coeff: usize,
        field: bool,
        coeffs: &mut [i32],
    ) -> Res<u32> {
        const SIG_OFFSET: [[usize; 6]; 2] = [
            [105, 120, 134, 149, 152, 402],
            [277, 292, 306, 321, 324, 436],
        ];
        const LAST_OFFSET: [[usize; 6]; 2] = [
            [166, 181, 195, 210, 213, 417],
            [338, 353, 367, 382, 385, 451],
        ];
        const ABS_OFFSET: [usize; 6] = [227, 237, 247, 257, 266, 426];
        let sig_offset = SIG_OFFSET[usize::from(field)][cat];
        let last_offset = LAST_OFFSET[usize::from(field)][cat];
        let sig_8x8 = if field {
            &SIG_8X8_FIELD
        } else {
            &SIG_8X8_FRAME
        };
        let mut significant = [0usize; 64];
        let mut count = 0usize;
        let last_index = max_coeff - 1;
        let mut i = 0;
        while i < last_index {
            let (sig_inc, last_inc) = match cat {
                3 => {
                    // Min(numDecodAbsLevel / NumC8x8, 2), with NumC8x8 1 for
                    // 4:2:0 (4 levels) and 2 for 4:2:2 (8 levels).
                    let inc = (i / (max_coeff / 4)).min(2);
                    (inc, inc)
                }
                5 => (usize::from(sig_8x8[i]), usize::from(LAST_8X8[i])),
                _ => (i, i),
            };
            if self.decision(sig_offset + sig_inc) == 1 {
                significant[count] = i;
                count += 1;
                if self.decision(last_offset + last_inc) == 1 {
                    break;
                }
            }
            i += 1;
        }
        if i == last_index {
            significant[count] = last_index;
            count += 1;
        }
        let mut num_gt1 = 0usize;
        let mut num_eq1 = 0usize;
        let gt1_cap = if cat == 3 { 3 } else { 4 };
        for k in (0..count).rev() {
            let inc0 = if num_gt1 != 0 {
                0
            } else {
                (1 + num_eq1).min(4)
            };
            let mut abs_minus1 = 0u32;
            if self.decision(ABS_OFFSET[cat] + inc0) == 1 {
                let ctx = ABS_OFFSET[cat] + 5 + num_gt1.min(gt1_cap);
                abs_minus1 = 1;
                while abs_minus1 < 14 && self.decision(ctx) == 1 {
                    abs_minus1 += 1;
                }
                if abs_minus1 >= 14 {
                    abs_minus1 += self.exp_golomb_bypass(0)?;
                }
            }
            if abs_minus1 == 0 {
                num_eq1 += 1;
            } else {
                num_gt1 += 1;
            }
            let magnitude =
                i32::try_from(abs_minus1 + 1).map_err(|_| malformed("coefficient overflows"))?;
            coeffs[significant[k]] = if self.bypass() == 1 {
                -magnitude
            } else {
                magnitude
            };
        }
        Ok(count as u32)
    }
}

/// `ctxIdxInc` of `significant_coeff_flag` for 8x8 frame blocks (Table 9-43).
const SIG_8X8_FRAME: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8,
    7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12,
    13, 11, 14, 10, 12,
];

/// `ctxIdxInc` of `significant_coeff_flag` for 8x8 field blocks (Table 9-43).
const SIG_8X8_FIELD: [u8; 63] = [
    0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 7, 8, 4, 5, 6, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8,
    11, 12, 11, 9, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8, 13, 13, 9, 9, 10, 10, 8, 13, 13, 9,
    9, 10, 10, 14, 14, 14, 14, 14,
];

/// `ctxIdxInc` of `last_significant_coeff_flag` for 8x8 blocks (Table 9-43).
const LAST_8X8: [u8; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
];

/// Reads the `pcm_sample_luma` and `pcm_sample_chroma` of an I_PCM
/// macroblock, each `BitDepthY` or `BitDepthC` bits: 256 luma samples, then
/// whatever chroma samples `out` has room for (none for 4:0:0).
pub(crate) fn read_pcm_samples(
    reader: &mut BitReader<'_>,
    out: &mut [u16],
    depth: [u32; 2],
) -> Res<()> {
    for (index, sample) in out.iter_mut().enumerate() {
        *sample = reader.u(depth[usize::from(index >= 256)])? as u16;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_initialization_matches_the_formula() {
        // ctxIdx 0 in I slices is (m, n) = (20, -15); at QP 26:
        // ((20 * 26) >> 4) - 15 = 17, so pStateIdx = 46 with valMPS 0.
        let contexts = init_contexts(26, None);
        assert_eq!(contexts[0], 46 << 1);
    }
}
