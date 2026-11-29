//! The single-tile, 8-bit monochrome luma reconstruction both bounded AV1
//! reference decoders share: [`crate::av1_intra_decoder`] (reduced-still key
//! frames) and [`crate::av1_inter_decoder`] (key and inter frames).
//!
//! [`LumaTile`] owns the reconstructed plane, the per-4x4 coefficient and
//! transform-size contexts, and the symbol decoder, and implements every
//! syntax element both decoders read identically: partitions (spec §5.11.4),
//! `read_tx_size` (§5.11.16), `read_tx_type` (§5.11.48), coefficients
//! (§5.11.39) with their §8.3.2 contexts, intra prediction (§7.11.2) and
//! residual reconstruction. [`SuperblockDecoder`] walks the superblock grid
//! and its partition tree, leaving each decoder only its own `decode_block`.

use crate::av1_cdf as cdf;
use crate::av1_coeff_ctx::{
    coeff_base_ctx, coeff_base_eob_ctx, coeff_br_ctx, dc_sign_ctx, txb_skip_ctx,
};
use crate::av1_filters::TxSizeGrid;
use crate::av1_intra::{
    Av1IntraMode, Av1TxType, get_ac_quant, get_dc_quant, intra_dir_index, inverse_transform,
};
use crate::av1_intra_pred::{
    SmoothMode, add_residual_row, directional_row, paeth_row, smooth_row, sum_samples,
};
use crate::{Av1SymbolDecoder, Error, ErrorKind, Limits, Result, inverse_wht_4x4};

const NUM_BASE_LEVELS: i32 = 2;
const COEFF_BASE_PLUS_RANGE: i32 = 14;
/// The widest square transform this crate's kernels implement
/// (`TX_64X64`), which is also AV1's largest transform.
const MAX_TX_WIDTH: usize = 64;
/// AV1 codes coefficients only inside a transform block's upper-left
/// 32x32 quadrant (spec §5.11.39 clamps the coded extent to 32 samples);
/// every position outside it reconstructs as zero.
const MAX_CODED_TX_WIDTH: usize = 32;
/// A 64x64 superblock spans 16 MI units.
const SUPERBLOCK_MI: usize = 16;
/// The coefficient CDFs are only ever read for luma.
const PLANE_TYPE: usize = 0;

/// The frame geometry and header fields a [`LumaTile`] reconstructs under.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LumaTileParams {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) mi_cols: usize,
    pub(crate) mi_rows: usize,
    pub(crate) base_q_idx: u8,
    pub(crate) tx_mode_select: bool,
    pub(crate) reduced_tx_set: bool,
    /// `"intra"` or `"inter"`, naming the decoder in error messages.
    pub(crate) decoder: &'static str,
}

/// How a transform block's prediction is formed: by an already-applied
/// inter prediction the residual is added onto, or by the intra `YMode`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TxPrediction {
    Inter,
    Intra(Av1IntraMode),
}

impl TxPrediction {
    #[inline]
    fn is_inter(self) -> bool {
        self == Self::Inter
    }

    /// The `YMode` that selects an intra transform-type CDF. Inter transform
    /// sets ignore it, so inter blocks report DC.
    #[inline]
    fn intra_mode(self) -> Av1IntraMode {
        match self {
            Self::Inter => Av1IntraMode::Dc,
            Self::Intra(mode) => mode,
        }
    }
}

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

pub(crate) struct LumaTile<'a> {
    pub(crate) symbols: Av1SymbolDecoder<'a>,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) mi_cols: usize,
    pub(crate) mi_rows: usize,
    pub(crate) coded_width: usize,
    pub(crate) coded_height: usize,
    pub(crate) base_q_idx: u8,
    tx_mode_select: bool,
    reduced_tx_set: bool,
    decoder: &'static str,
    pub(crate) pixels: Vec<u8>,
    above_level: Vec<u8>,
    above_dc: Vec<u8>,
    left_level: Vec<u8>,
    left_dc: Vec<u8>,
    /// `AboveTxWidth`/`LeftTxHeight` (§9.3's `tx_depth` context).
    above_tx_width: Vec<u8>,
    left_tx_height: Vec<u8>,
    mi_bsl: Vec<u8>,
    pub(crate) tx_sizes: TxSizeGrid,
    decoded_blocks: u32,
    max_blocks: u32,
}

impl<'a> LumaTile<'a> {
    pub(crate) fn new(tile: &'a [u8], params: LumaTileParams, limits: &Limits) -> Result<Self> {
        let LumaTileParams {
            width,
            height,
            mi_cols,
            mi_rows,
            ..
        } = params;
        let coded_width = mi_cols
            .checked_mul(4)
            .ok_or_else(|| resource("AV1 coded width overflows"))?;
        let coded_height = mi_rows
            .checked_mul(4)
            .ok_or_else(|| resource("AV1 coded height overflows"))?;
        let pixels = coded_width
            .checked_mul(coded_height)
            .ok_or_else(|| resource("AV1 coded plane size overflows"))?;
        let contexts = mi_cols
            .checked_mul(mi_rows)
            .ok_or_else(|| resource("AV1 partition context size overflows"))?;
        let allocation = pixels
            .checked_add(contexts)
            .and_then(|value| value.checked_add(mi_cols.saturating_mul(2)))
            .and_then(|value| value.checked_add(mi_rows.saturating_mul(2)))
            .ok_or_else(|| resource("AV1 reconstruction allocation overflows"))?;
        if u64::try_from(allocation).map_err(|_| resource("AV1 allocation is not representable"))?
            > limits.max_allocation_bytes
        {
            return Err(resource("AV1 reconstruction exceeds the allocation limit"));
        }
        Ok(Self {
            symbols: Av1SymbolDecoder::new(tile)?,
            width,
            height,
            mi_cols,
            mi_rows,
            coded_width,
            coded_height,
            base_q_idx: params.base_q_idx,
            tx_mode_select: params.tx_mode_select,
            reduced_tx_set: params.reduced_tx_set,
            decoder: params.decoder,
            pixels: vec![0; pixels],
            above_level: vec![0; mi_cols],
            above_dc: vec![0; mi_cols],
            left_level: vec![0; mi_rows],
            left_dc: vec![0; mi_rows],
            above_tx_width: vec![0; mi_cols],
            left_tx_height: vec![0; mi_rows],
            mi_bsl: vec![0; contexts],
            tx_sizes: TxSizeGrid::new(width, height),
            decoded_blocks: 0,
            max_blocks: limits.max_av1_blocks_per_frame,
        })
    }

    /// Clears the left coefficient and transform-size contexts at the start
    /// of every superblock row.
    fn reset_left_context(&mut self) {
        self.left_level.fill(0);
        self.left_dc.fill(0);
        self.left_tx_height.fill(0);
    }

    /// Crops the MI-aligned reconstruction to the frame's own dimensions.
    fn cropped_luma(&self) -> Result<Vec<u8>> {
        let mut cropped = Vec::with_capacity(
            self.width
                .checked_mul(self.height)
                .ok_or_else(|| resource("AV1 cropped plane size overflows"))?,
        );
        for row in 0..self.height {
            let start = row * self.coded_width;
            cropped.extend_from_slice(&self.pixels[start..start + self.width]);
        }
        Ok(cropped)
    }

    /// Reads a `block_width` block's partition (spec §5.11.4) at MI
    /// `(row, column)`: `None` when the block lies outside the frame,
    /// otherwise whether it splits. Only `PARTITION_NONE` and
    /// `PARTITION_SPLIT` are supported, and edge blocks must split.
    fn read_partition(
        &mut self,
        row: usize,
        column: usize,
        block_width: usize,
    ) -> Result<Option<bool>> {
        if row >= self.mi_rows || column >= self.mi_cols {
            return Ok(None);
        }
        let units = block_width / 4;
        let half = units >> 1;
        let has_rows = row + half < self.mi_rows;
        let has_columns = column + half < self.mi_cols;
        let bsl = units.trailing_zeros() as usize;
        if block_width < 8 {
            return Ok(Some(false));
        }
        if !has_rows && !has_columns {
            return Ok(Some(true));
        }
        let partition = partition_cdf(bsl, self.partition_context(row, column, bsl));
        if has_rows && has_columns {
            return match self.symbols.symbol(partition)? {
                0 => Ok(Some(false)),
                3 => Ok(Some(true)),
                _ => Err(unsupported(format!(
                    "AV1 {} decoder supports NONE and SPLIT partitions",
                    self.decoder
                ))),
            };
        }
        if has_columns {
            if self.symbols.symbol(&split_or_horz_cdf(partition))? != 1 {
                return Err(unsupported(
                    "AV1 horizontal edge partitions are not supported",
                ));
            }
        } else if self.symbols.symbol(&split_or_vert_cdf(partition))? != 1 {
            return Err(unsupported(
                "AV1 vertical edge partitions are not supported",
            ));
        }
        Ok(Some(true))
    }

    fn partition_context(&self, row: usize, column: usize, bsl: usize) -> usize {
        let above = row > 0 && usize::from(self.mi_bsl[(row - 1) * self.mi_cols + column]) < bsl;
        let left = column > 0 && usize::from(self.mi_bsl[row * self.mi_cols + column - 1]) < bsl;
        usize::from(left) * 2 + usize::from(above)
    }

    /// Records a `units x units` coding block's size on every MI unit it
    /// covers inside the frame, for later partition contexts.
    pub(crate) fn set_block_size(&mut self, row: usize, column: usize, units: usize) {
        let bsl = units.trailing_zeros() as u8;
        let columns = column.min(self.mi_cols)..(column + units).min(self.mi_cols);
        for mi_row in row..(row + units).min(self.mi_rows) {
            let start = mi_row * self.mi_cols;
            self.mi_bsl[start + columns.start..start + columns.end].fill(bsl);
        }
    }

    /// The `tx_depth` context (§9.3): how many of the above and left
    /// neighbors already carry a transform (or, for an inter neighbor, a
    /// block) at least as large as this block's `Max_Tx_Size_Rect`.
    fn tx_depth_context(&self, row: usize, column: usize, max_tx: usize) -> usize {
        let above = row > 0 && usize::from(self.above_tx_width[column]) >= max_tx;
        let left = column > 0 && usize::from(self.left_tx_height[row]) >= max_tx;
        usize::from(above) + usize::from(left)
    }

    /// `set_txfm_ctxs`: a coding block leaves its transform extent (an inter
    /// block, its block extent) on every MI column and row it covers, for
    /// the next block's [`Self::tx_depth_context`].
    pub(crate) fn set_tx_context(
        &mut self,
        row: usize,
        column: usize,
        units: usize,
        extent: usize,
    ) {
        let extent = u8::try_from(extent).unwrap_or(u8::MAX);
        for mi_column in column..(column + units).min(self.mi_cols) {
            self.above_tx_width[mi_column] = extent;
        }
        for mi_row in row..(row + units).min(self.mi_rows) {
            self.left_tx_height[mi_row] = extent;
        }
    }

    /// `read_tx_size` (spec §5.11.16) for a square `block_width` coding
    /// block, over the square transform sizes this crate's inverse
    /// transform kernels implement (`TX_4X4` through `TX_64X64`).
    ///
    /// Lossless frames use `TX_MODE_ONLY_4X4` (§5.9.20) and read nothing.
    /// Otherwise the block's largest transform is `Max_Tx_Size_Rect[MiSize]`,
    /// which for the square block sizes these decoders code is the block
    /// width capped at `TX_64X64`. Under `TX_MODE_LARGEST` that is the
    /// answer with no symbol read; under `TX_MODE_SELECT` a `tx_depth`
    /// symbol halves it once (8x8 blocks, whose `Max_Tx_Depth` is 1) or up
    /// to twice (larger blocks, where the spec caps the coded depth at 2).
    pub(crate) fn read_tx_size(
        &mut self,
        row: usize,
        column: usize,
        block_width: usize,
    ) -> Result<usize> {
        if self.base_q_idx == 0 {
            return Ok(4);
        }
        let largest = block_width.min(MAX_TX_WIDTH);
        if largest <= 4 || !self.tx_mode_select {
            return Ok(largest);
        }
        let ctx = self.tx_depth_context(row, column, largest);
        let (depth_cdf, max_depth) = cdf::tx_depth_cdf(block_width, ctx);
        let depth = self.symbols.symbol(depth_cdf)?;
        if depth > max_depth {
            return Err(malformed("AV1 tx_depth exceeds the block maximum"));
        }
        Ok((largest >> depth).max(4))
    }

    /// Decodes and reconstructs every `tx_width` transform block of the
    /// `block_width` coding block at MI `(row, column)`.
    ///
    /// Reconstruction writes the whole transform block, and the frame buffer
    /// is only MI-aligned rather than superblock-aligned, so a transform that
    /// would hang off the coded frame is rejected instead of clipped. Forced
    /// edge splits (§5.11.4) keep every conformant stream these decoders
    /// accept inside the buffer for transforms up to the coded dimensions.
    pub(crate) fn decode_transform_blocks(
        &mut self,
        row: usize,
        column: usize,
        block_width: usize,
        tx_width: usize,
        prediction: TxPrediction,
    ) -> Result<()> {
        let units = block_width / 4;
        let step = tx_width / 4;
        for transform_y in (0..units).step_by(step) {
            for transform_x in (0..units).step_by(step) {
                let x = column * 4 + transform_x * 4;
                let y = row * 4 + transform_y * 4;
                if x >= self.coded_width || y >= self.coded_height {
                    continue;
                }
                if x + tx_width > self.coded_width || y + tx_width > self.coded_height {
                    return Err(unsupported(
                        "AV1 transform block extends past the coded frame",
                    ));
                }
                self.decode_transform_block(x, y, block_width, tx_width, prediction)?;
            }
        }
        Ok(())
    }

    fn count_block(&mut self) -> Result<()> {
        self.decoded_blocks = self
            .decoded_blocks
            .checked_add(1)
            .ok_or_else(|| resource("AV1 reconstruction work counter overflows"))?;
        if self.decoded_blocks > self.max_blocks {
            return Err(resource(
                "AV1 reconstruction exceeds the configured block limit",
            ));
        }
        Ok(())
    }

    fn decode_transform_block(
        &mut self,
        x: usize,
        y: usize,
        block_width: usize,
        tx_width: usize,
        prediction: TxPrediction,
    ) -> Result<()> {
        self.count_block()?;
        if self.base_q_idx == 0 {
            let coefficients = self.decode_coefficients_4x4(x >> 2, y >> 2, block_width)?;
            let residuals = inverse_wht_4x4(&coefficients);
            self.reconstruct(x, y, 4, prediction, &residuals);
            self.tx_sizes.set_block(x, y, 4, 4);
            return Ok(());
        }
        let block = CoeffBlock {
            x4: x >> 2,
            y4: y >> 2,
            block_width,
            size: tx_width,
        };
        let (coefficients, tx_type) = self.decode_coefficients_nonlossless(block, prediction)?;
        let dc_quant = get_dc_quant(self.base_q_idx);
        let ac_quant = get_ac_quant(self.base_q_idx);
        let residuals = inverse_transform(&coefficients, tx_width, tx_type, dc_quant, ac_quant);
        self.reconstruct(x, y, tx_width, prediction, &residuals);
        self.tx_sizes.set_block(x, y, tx_width, tx_width);
        Ok(())
    }

    #[inline]
    fn reconstruct(
        &mut self,
        x: usize,
        y: usize,
        size: usize,
        prediction: TxPrediction,
        residuals: &[i16],
    ) {
        match prediction {
            TxPrediction::Inter => self.add_residuals(x, y, size, residuals),
            TxPrediction::Intra(mode) => self.apply_intra_prediction(x, y, size, mode, residuals),
        }
    }

    /// Writes a uniform intra `prediction` over a `size x size` block and
    /// adds the inverse-transformed residual through the SIMD kernels.
    fn apply_prediction(
        &mut self,
        x: usize,
        y: usize,
        size: usize,
        prediction: u8,
        residuals: &[i16],
    ) {
        for row in 0..size {
            let start = (y + row) * self.coded_width + x;
            let destination = &mut self.pixels[start..start + size];
            destination.fill(prediction);
            add_residual_row(&residuals[row * size..row * size + size], destination);
        }
    }

    fn apply_intra_prediction(
        &mut self,
        x: usize,
        y: usize,
        size: usize,
        mode: Av1IntraMode,
        residuals: &[i16],
    ) {
        if mode == Av1IntraMode::Dc {
            self.apply_prediction(x, y, size, self.dc_prediction_sized(x, y, size), residuals);
            return;
        }
        let top_left = if x > 0 && y > 0 {
            self.pixels[(y - 1) * self.coded_width + x - 1]
        } else {
            128
        };
        let mut top = vec![128; size];
        let mut left = vec![128; size];
        if y > 0 {
            top.copy_from_slice(&self.pixels[(y - 1) * self.coded_width + x..][..size]);
        }
        if x > 0 {
            for (row, sample) in left.iter_mut().enumerate() {
                *sample = self.pixels[(y + row) * self.coded_width + x - 1];
            }
        }
        let edges = IntraEdges {
            top_left,
            top: &top,
            left: &left,
        };
        let mut prediction = vec![0u8; size];
        for row in 0..size {
            edges.predict_row(mode, row, &mut prediction);
            let start = (y + row) * self.coded_width + x;
            let destination = &mut self.pixels[start..start + size];
            destination.copy_from_slice(&prediction);
            add_residual_row(&residuals[row * size..row * size + size], destination);
        }
    }

    /// Adds the inverse-transformed residual of a `size x size` block on top
    /// of the samples already reconstructed into the plane.
    #[inline]
    fn add_residuals(&mut self, x: usize, y: usize, size: usize, residuals: &[i16]) {
        for row in 0..size {
            let start = (y + row) * self.coded_width + x;
            add_residual_row(
                &residuals[row * size..row * size + size],
                &mut self.pixels[start..start + size],
            );
        }
    }

    /// Spec §7.11.2 DC intra prediction for any `size x size` transform
    /// block: the prediction is the rounded average of the `size` samples
    /// immediately above and/or to the left, or 128 when neither neighbor is
    /// available.
    fn dc_prediction_sized(&self, x: usize, y: usize, size: usize) -> u8 {
        match (y > 0, x > 0) {
            (true, true) => {
                let above = (y - 1) * self.coded_width + x;
                let mut sum = sum_samples(&self.pixels[above..above + size]);
                for offset in 0..size {
                    sum += u32::from(self.pixels[(y + offset) * self.coded_width + x - 1]);
                }
                let count = 2 * size as u32;
                ((sum + count / 2) / count) as u8
            }
            (false, true) => {
                let sum = (0..size)
                    .map(|offset| u32::from(self.pixels[(y + offset) * self.coded_width + x - 1]))
                    .sum::<u32>();
                let count = size as u32;
                ((sum + count / 2) / count) as u8
            }
            (true, false) => {
                let above = (y - 1) * self.coded_width + x;
                let sum = sum_samples(&self.pixels[above..above + size]);
                let count = size as u32;
                ((sum + count / 2) / count) as u8
            }
            (false, false) => 128,
        }
    }

    fn decode_coefficients_4x4(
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
    /// for [`inverse_transform`].
    fn decode_coefficients_nonlossless(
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

/// A decoder built on a [`LumaTile`]: it supplies the per-block syntax
/// (`decode_block`), and the superblock raster and partition-tree walk are
/// shared.
pub(crate) trait SuperblockDecoder<'a> {
    fn tile_mut(&mut self) -> &mut LumaTile<'a>;

    /// Decodes and reconstructs one unsplit `block_width` coding block at MI
    /// `(row, column)`.
    fn decode_block(&mut self, row: usize, column: usize, block_width: usize) -> Result<()>;

    /// Decodes every 64x64 superblock in raster order and returns the
    /// cropped luma plane.
    fn decode_superblocks(&mut self) -> Result<Vec<u8>> {
        let (mi_rows, mi_cols) = {
            let tile = self.tile_mut();
            (tile.mi_rows, tile.mi_cols)
        };
        for row in (0..mi_rows).step_by(SUPERBLOCK_MI) {
            self.tile_mut().reset_left_context();
            for column in (0..mi_cols).step_by(SUPERBLOCK_MI) {
                self.decode_partition(row, column, 64)?;
            }
        }
        self.tile_mut().cropped_luma()
    }

    /// Spec §5.11.4 `decode_partition`, recursing into the four quadrants of
    /// every split block.
    fn decode_partition(&mut self, row: usize, column: usize, block_width: usize) -> Result<()> {
        match self.tile_mut().read_partition(row, column, block_width)? {
            None => Ok(()),
            Some(false) => self.decode_block(row, column, block_width),
            Some(true) => {
                let next = block_width / 2;
                let half = next / 4;
                self.decode_partition(row, column, next)?;
                self.decode_partition(row, column + half, next)?;
                self.decode_partition(row + half, column, next)?;
                self.decode_partition(row + half, column + half, next)
            }
        }
    }
}

/// The reconstructed edge samples a non-DC intra prediction reads.
struct IntraEdges<'e> {
    top_left: u8,
    top: &'e [u8],
    left: &'e [u8],
}

impl IntraEdges<'_> {
    /// Predicts row `row` of a `mode` block into `prediction`.
    #[inline]
    fn predict_row(&self, mode: Av1IntraMode, row: usize, prediction: &mut [u8]) {
        let (top, left) = (self.top, self.left);
        match mode {
            Av1IntraMode::Dc => unreachable!(),
            Av1IntraMode::Vertical => prediction.copy_from_slice(top),
            Av1IntraMode::Horizontal => prediction.fill(left[row]),
            Av1IntraMode::Paeth => paeth_row(self.top_left, top, left[row], prediction),
            Av1IntraMode::Smooth => smooth_row(SmoothMode::Smooth, top, left, row, prediction),
            Av1IntraMode::SmoothVertical => {
                smooth_row(SmoothMode::SmoothVertical, top, left, row, prediction)
            }
            Av1IntraMode::SmoothHorizontal => {
                smooth_row(SmoothMode::SmoothHorizontal, top, left, row, prediction)
            }
            Av1IntraMode::D45 => directional_row(45, top, left, row, true, prediction),
            Av1IntraMode::D63 => directional_row(63, top, left, row, true, prediction),
            Av1IntraMode::D67 => directional_row(67, top, left, row, true, prediction),
            Av1IntraMode::D113 => directional_row(113, top, left, row, true, prediction),
            Av1IntraMode::D135 => directional_row(135, top, left, row, true, prediction),
            Av1IntraMode::D157 => directional_row(157, top, left, row, true, prediction),
            Av1IntraMode::D203 => directional_row(203, top, left, row, true, prediction),
            Av1IntraMode::Directional {
                angle,
                filter_edges,
            } => directional_row(angle, top, left, row, filter_edges, prediction),
        }
    }
}

fn partition_cdf(bsl: usize, context: usize) -> &'static [u16] {
    match bsl {
        1 => &cdf::PARTITION_W8[context],
        2 => &cdf::PARTITION_W16[context],
        3 => &cdf::PARTITION_W32[context],
        _ => &cdf::PARTITION_W64[context],
    }
}

fn split_or_horz_cdf(cdf: &[u16]) -> [u16; 2] {
    let probability = (cdf[2] - cdf[1])
        + (cdf[3] - cdf[2])
        + (cdf[4] - cdf[3])
        + (cdf[6] - cdf[5])
        + (cdf[7] - cdf[6])
        + (cdf[9] - cdf[8]);
    [32_768 - probability, 32_768]
}

fn split_or_vert_cdf(cdf: &[u16]) -> [u16; 2] {
    let probability = (cdf[1] - cdf[0])
        + (cdf[3] - cdf[2])
        + (cdf[4] - cdf[3])
        + (cdf[5] - cdf[4])
        + (cdf[6] - cdf[5])
        + (cdf[8] - cdf[7]);
    [32_768 - probability, 32_768]
}

/// The intra `y_mode` symbol (spec §5.11.22) as the mode it names.
pub(crate) fn read_intra_y_mode(symbol: usize, decoder: &str) -> Result<Av1IntraMode> {
    match symbol {
        0 => Ok(Av1IntraMode::Dc),
        1 => Ok(Av1IntraMode::Vertical),
        2 => Ok(Av1IntraMode::Horizontal),
        3 => Ok(Av1IntraMode::D45),
        4 => Ok(Av1IntraMode::D135),
        5 => Ok(Av1IntraMode::D113),
        6 => Ok(Av1IntraMode::D157),
        7 => Ok(Av1IntraMode::D203),
        8 => Ok(Av1IntraMode::D67),
        9 => Ok(Av1IntraMode::Smooth),
        10 => Ok(Av1IntraMode::SmoothVertical),
        11 => Ok(Av1IntraMode::SmoothHorizontal),
        12 => Ok(Av1IntraMode::Paeth),
        _ => Err(unsupported(format!(
            "AV1 {decoder} decoder read an invalid y mode"
        ))),
    }
}

/// Reads one header bit and rejects any value but `expected`.
pub(crate) fn require_bit(bits: &mut HeaderBits<'_>, expected: bool, name: &str) -> Result<()> {
    let value = bits.read(1, name)? != 0;
    if value != expected {
        Err(unsupported(format!("unsupported AV1 {name} value")))
    } else {
        Ok(())
    }
}

/// `tile_log2` (spec §5.9.15): the smallest `k` with `blocks << k >= target`.
pub(crate) fn tile_log2(blocks: usize, target: usize) -> usize {
    let mut value = blocks;
    let mut log2 = 0;
    while value < target {
        value <<= 1;
        log2 += 1;
    }
    log2
}

/// An MSB-first frame-header bit reader.
pub(crate) struct HeaderBits<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> HeaderBits<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    pub(crate) fn position(&self) -> usize {
        self.bit
    }

    pub(crate) fn read(&mut self, count: usize, name: &str) -> Result<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            let byte = self
                .data
                .get(self.bit >> 3)
                .ok_or_else(|| malformed(format!("AV1 {name} is truncated")))?;
            value = (value << 1) | u32::from((byte >> (7 - (self.bit & 7))) & 1);
            self.bit = self
                .bit
                .checked_add(1)
                .ok_or_else(|| resource("AV1 frame header offset overflows"))?;
        }
        Ok(value)
    }
}

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

fn resource(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}
