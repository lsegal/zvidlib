//! Spec §5.11.39 `coeffs` for one luma transform block of a [`LumaTile`]:
//! `all_zero`, `transform_type()` (§5.11.48), `eob_pt`, the base and range
//! levels and their signs, under the §8.3.2 contexts in
//! [`crate::av1_coeff_ctx`].

use super::{LumaTile, TxPrediction, malformed, resource, unsupported};
use crate::Result;
use crate::av1_cdf as cdf;
use crate::av1_coeff_ctx::{
    coeff_base_ctx, coeff_base_eob_ctx, coeff_br_ctx, dc_sign_ctx, txb_skip_ctx,
};
use crate::av1_intra::{Av1TxType, intra_dir_index};

const NUM_BASE_LEVELS: i32 = 2;
const COEFF_BASE_PLUS_RANGE: i32 = 14;
/// AV1 codes coefficients only inside a transform block's upper-left
/// 32x32 quadrant (spec §5.11.39 clamps the coded extent to 32 samples);
/// every position outside it reconstructs as zero.
const MAX_CODED_TX_WIDTH: usize = 32;
/// The coefficient CDFs are only ever read for luma.
const PLANE_TYPE: usize = 0;

/// One transform block's position (in 4x4 units), its coding block's width,
/// and its own square size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CoeffBlock {
    pub(crate) x4: usize,
    pub(crate) y4: usize,
    pub(crate) block_width: usize,
    pub(crate) size: usize,
}

impl CoeffBlock {
    /// The transform block's extent in 4x4 units.
    #[inline]
    fn units(self) -> usize {
        (self.size / 4).max(1)
    }
}

/// The quantizer and transform-size contexts that select every coefficient
/// CDF of one transform block.
#[derive(Clone, Copy)]
struct CoeffCdfContext {
    qctx: usize,
    tx_size_ctx: usize,
}

impl LumaTile<'_> {
    pub(super) fn decode_coefficients_4x4(
        &mut self,
        x4: usize,
        y4: usize,
        block_width: usize,
    ) -> Result<[i32; 16]> {
        let block = CoeffBlock {
            x4,
            y4,
            block_width,
            size: 4,
        };
        let (coefficients, _skipped, _tx_type) =
            self.decode_coefficient_levels(block, &cdf::DEFAULT_SCAN_4X4, None)?;
        let mut levels = [0i32; 16];
        levels.copy_from_slice(&coefficients);
        Ok(levels)
    }

    /// Spec §5.11.48 `read_tx_type`: decodes the `tx_type` symbol for the
    /// set [`cdf::get_tx_set`] derives from the transform size, whether the
    /// block is inter-predicted, and the frame's `reduced_tx_set`. Intra
    /// blocks additionally select the CDF by their `YMode`.
    ///
    /// `TX_SET_DCTONLY` (every intra transform of 32x32 or larger) codes no
    /// symbol. Every other entry of every set has a kernel, so a symbol only
    /// fails here if a future set entry is added ahead of its kernel.
    fn read_tx_type(&mut self, tx_width: usize, prediction: TxPrediction) -> Result<Av1TxType> {
        let set = cdf::get_tx_set(tx_width, prediction.is_inter(), self.reduced_tx_set);
        let direction = intra_dir_index(prediction.intra_mode());
        let Some(tx_cdf) = cdf::tx_type_cdf(set, tx_width, direction) else {
            return Ok(Av1TxType::DctDct);
        };
        let index = self.symbols.symbol(tx_cdf)?;
        let (name, tx_type) = cdf::tx_type_inverse_set(set)[index];
        tx_type.ok_or_else(|| {
            unsupported(format!(
                "AV1 {} decoder does not implement the {name} transform type",
                self.decoder
            ))
        })
    }

    /// Decodes one non-lossless transform block's `tx_type` (spec §5.11.48
    /// [`read_tx_type`](Self::read_tx_type)) and dequantized-domain
    /// coefficient levels, returning coefficients in row-major order ready
    /// for [`crate::av1_intra::inverse_transform`].
    pub(super) fn decode_coefficients_nonlossless(
        &mut self,
        block: CoeffBlock,
        prediction: TxPrediction,
    ) -> Result<(Vec<i32>, Av1TxType)> {
        let scan = cdf::up_right_diagonal_scan(block.size.min(MAX_CODED_TX_WIDTH));
        // §5.11.39 `coeffs` reads `transform_type()` immediately after `all_zero` and before
        // `eob_pt`, so the read happens inside the coefficient loop rather than after it. It is
        // only signaled for a transform block that actually has nonzero coefficients; a fully
        // skipped block is implicitly DCT_DCT, and its value is irrelevant anyway because the
        // inverse transform of an all-zero input is zero for every type.
        let (coefficients, _skipped, tx_type) =
            self.decode_coefficient_levels(block, &scan, Some(prediction))?;
        Ok((coefficients, tx_type.unwrap_or(Av1TxType::DctDct)))
    }

    /// Spec §5.11.39 `coeffs` for one luma transform block: `all_zero`, the
    /// optional `transform_type()`, `eob_pt`, the base and range levels in
    /// reverse scan order, then the signs and Golomb remainders in scan
    /// order. Returns the row-major coefficients, whether the block was
    /// skipped, and the transform type when `tx_type_block` asked for it.
    pub(crate) fn decode_coefficient_levels(
        &mut self,
        block: CoeffBlock,
        scan: &[usize],
        tx_type_block: Option<TxPrediction>,
    ) -> Result<(Vec<i32>, bool, Option<Av1TxType>)> {
        let size = block.size;
        // The specification selects every coefficient CDF below by a
        // quantizer context derived from `base_q_idx` and (except for
        // `dc_sign`) by a transform-size context. A lossless TX_4X4 stream
        // lands on `qctx = 0`, `txSzCtx = 0`.
        let cdfs = CoeffCdfContext {
            qctx: cdf::coeff_qctx(self.base_q_idx),
            tx_size_ctx: cdf::coeff_tx_size_ctx(size),
        };
        // Coefficients are coded only in the transform block's upper-left
        // 32x32 quadrant, so a 64x64 transform reads a 32x32 coefficient
        // block (with 32x32 scan order and contexts) and zeroes the rest.
        let coded = size.min(MAX_CODED_TX_WIDTH);
        debug_assert_eq!(scan.len(), coded * coded);
        let skip_context = self.txb_skip_context(block);
        if self
            .symbols
            .symbol(cdf::txb_skip_cdf(cdfs.qctx, cdfs.tx_size_ctx, skip_context))?
            == 1
        {
            self.set_coefficient_context(block.x4, block.y4, block.units(), 0, 0);
            return Ok((vec![0; size * size], true, None));
        }
        // §5.11.39 reads `transform_type()` here: after `all_zero`, before `eob_pt`.
        let tx_type = match tx_type_block {
            Some(prediction) => Some(self.read_tx_type(size, prediction)?),
            None => None,
        };
        let eob = self.read_eob(cdfs, coded)?;
        let mut levels = self.read_base_levels(cdfs, scan, eob, coded)?;
        self.read_signs(block, cdfs.qctx, &scan[..eob], &mut levels)?;
        Ok((self.finish_levels(block, levels, coded), false, tx_type))
    }

    /// `eob_pt` and its `eob_extra` refinement (spec §5.11.39), validated
    /// against the coded block's coefficient count.
    fn read_eob(&mut self, cdfs: CoeffCdfContext, coded: usize) -> Result<usize> {
        let eob_point = self
            .symbols
            .symbol(cdf::eob_pt_cdf(cdfs.qctx, coded, PLANE_TYPE))?
            + 1;
        let eob = if eob_point < 2 {
            eob_point
        } else {
            let bit_count = eob_point - 2;
            let mut extra = 0usize;
            if eob_point >= 3 {
                extra = self.symbols.symbol(cdf::eob_extra_cdf(
                    cdfs.qctx,
                    cdfs.tx_size_ctx,
                    PLANE_TYPE,
                    eob_point - 3,
                ))? << (bit_count - 1);
                if bit_count > 1 {
                    extra |= usize::try_from(self.symbols.literal((bit_count - 1) as u8)?)
                        .expect("literal is representable as usize");
                }
            }
            (1usize << (eob_point - 2)) + 1 + extra
        };
        if eob == 0 || eob > coded * coded {
            return Err(malformed(
                "AV1 coefficient EOB is outside the transform block",
            ));
        }
        Ok(eob)
    }

    /// The base (`coeff_base_eob`/`coeff_base`) and range (`coeff_br`)
    /// levels of the first `eob` scan positions, in reverse scan order.
    fn read_base_levels(
        &mut self,
        cdfs: CoeffCdfContext,
        scan: &[usize],
        eob: usize,
        coded: usize,
    ) -> Result<Vec<i32>> {
        let coded_count = coded * coded;
        let mut levels = vec![0i32; coded_count];
        for coefficient in (0..eob).rev() {
            let position = scan[coefficient];
            let symbol = if coefficient == eob - 1 {
                self.symbols.symbol(cdf::coeff_base_eob_cdf(
                    cdfs.qctx,
                    cdfs.tx_size_ctx,
                    PLANE_TYPE,
                    coeff_base_eob_ctx(coefficient, coded_count),
                ))? + 1
            } else {
                self.symbols.symbol(cdf::coeff_base_cdf(
                    cdfs.qctx,
                    cdfs.tx_size_ctx,
                    PLANE_TYPE,
                    coeff_base_ctx(position, &levels, coded),
                ))?
            };
            let mut level = i32::try_from(symbol).expect("coefficient base level fits i32");
            if level > NUM_BASE_LEVELS {
                let context = coeff_br_ctx(position, &levels, coded);
                level += self.read_range_level(cdfs, context)?;
            }
            levels[position] = level;
        }
        Ok(levels)
    }

    /// Up to four `coeff_br` symbols, summed, stopping after the first
    /// value below 3.
    fn read_range_level(&mut self, cdfs: CoeffCdfContext, context: usize) -> Result<i32> {
        let mut total = 0;
        for _ in 0..4 {
            let value = i32::try_from(self.symbols.symbol(cdf::coeff_br_cdf(
                cdfs.qctx,
                cdfs.tx_size_ctx,
                PLANE_TYPE,
                context,
            ))?)
            .expect("coefficient range value fits i32");
            total += value;
            if value < 3 {
                break;
            }
        }
        Ok(total)
    }

    /// The `dc_sign`/`sign_bit` and Golomb remainder of every nonzero level
    /// at the coded `scan` positions, in scan order.
    fn read_signs(
        &mut self,
        block: CoeffBlock,
        qctx: usize,
        scan: &[usize],
        levels: &mut [i32],
    ) -> Result<()> {
        for (coefficient, &position) in scan.iter().enumerate() {
            if levels[position] == 0 {
                continue;
            }
            let negative = if coefficient == 0 {
                let context = self.dc_sign_context(block.x4, block.y4, block.units());
                self.symbols
                    .symbol(cdf::dc_sign_cdf(qctx, PLANE_TYPE, context))?
                    != 0
            } else {
                self.symbols.literal(1)? != 0
            };
            if levels[position] > COEFF_BASE_PLUS_RANGE {
                levels[position] = COEFF_BASE_PLUS_RANGE
                    + i32::try_from(self.decode_golomb()?)
                        .map_err(|_| resource("AV1 coefficient magnitude overflows"))?;
            }
            if negative {
                levels[position] = -levels[position];
            }
        }
        Ok(())
    }

    /// Leaves the block's cumulative level and DC sign category behind as
    /// coefficient context, then scatters the coded quadrant into the full
    /// transform block.
    fn finish_levels(&mut self, block: CoeffBlock, levels: Vec<i32>, coded: usize) -> Vec<i32> {
        let size = block.size;
        let cumulative = levels.iter().map(|value| value.abs()).sum::<i32>().min(63) as u8;
        let dc = match levels[0].signum() {
            0 => 0,
            -1 => 1,
            _ => 2,
        };
        self.set_coefficient_context(block.x4, block.y4, block.units(), cumulative, dc);
        if coded == size {
            return levels;
        }
        let mut coefficients = vec![0i32; size * size];
        for row in 0..coded {
            coefficients[row * size..row * size + coded]
                .copy_from_slice(&levels[row * coded..(row + 1) * coded]);
        }
        coefficients
    }

    fn decode_golomb(&mut self) -> Result<u32> {
        let mut leading = 0u8;
        while self.symbols.literal(1)? == 0 {
            leading = leading
                .checked_add(1)
                .ok_or_else(|| resource("AV1 Golomb prefix overflows"))?;
            if leading >= 31 {
                return Err(resource("AV1 Golomb coefficient exceeds 31 bits"));
            }
        }
        let suffix = if leading == 0 {
            0
        } else {
            self.symbols.literal(leading)?
        };
        Ok((1u32 << leading) | suffix)
    }

    /// Spec §5.11.39's trailing context update: a transform block leaves
    /// its cumulative level and DC sign category behind on *every* 4x4
    /// column and row it covers, not just its first.
    #[inline]
    fn set_coefficient_context(&mut self, x4: usize, y4: usize, units: usize, level: u8, dc: u8) {
        for column in x4..(x4 + units).min(self.mi_cols) {
            self.above_level[column] = level;
            self.above_dc[column] = dc;
        }
        for row in y4..(y4 + units).min(self.mi_rows) {
            self.left_level[row] = level;
            self.left_dc[row] = dc;
        }
    }

    /// `getTXBSkipCtx` (spec §8.3.2) over the transform block's own width
    /// and height in 4x4 units. Its whole-block case cannot fire on a
    /// lossless stream, whose transforms are all 4x4 while partitions never
    /// split below an 8x8 coding block, but it fires constantly once
    /// `TX_MODE_LARGEST` gives a block a single block-sized transform.
    #[inline]
    fn txb_skip_context(&self, block: CoeffBlock) -> usize {
        let (x4, y4, units) = (block.x4, block.y4, block.units());
        txb_skip_ctx(
            &self.above_level[x4..(x4 + units).min(self.mi_cols)],
            &self.left_level[y4..(y4 + units).min(self.mi_rows)],
            block.block_width,
            block.size,
        )
    }

    /// `getDcSignCtx` (spec §8.3.2), summed over every 4x4 column and row
    /// the transform block covers.
    #[inline]
    fn dc_sign_context(&self, x4: usize, y4: usize, units: usize) -> usize {
        dc_sign_ctx(
            &self.above_dc[x4..(x4 + units).min(self.mi_cols)],
            &self.left_dc[y4..(y4 + units).min(self.mi_rows)],
        )
    }
}
