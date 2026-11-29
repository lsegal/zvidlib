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
use crate::av1_filters::TxSizeGrid;
use crate::av1_intra::{Av1IntraMode, get_ac_quant, get_dc_quant, inverse_transform};
use crate::{Av1SymbolDecoder, Error, ErrorKind, Limits, Result, inverse_wht_4x4};

mod coeffs;
mod header_bits;
mod predict;
pub(crate) use coeffs::CoeffBlock;
pub(crate) use header_bits::{HeaderBits, require_bit, tile_log2};

/// The widest square transform this crate's kernels implement
/// (`TX_64X64`), which is also AV1's largest transform.
const MAX_TX_WIDTH: usize = 64;
/// A 64x64 superblock spans 16 MI units.
const SUPERBLOCK_MI: usize = 16;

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
        let split = if block_width < 8 {
            false
        } else if has_rows || has_columns {
            let partition = partition_cdf(bsl, self.partition_context(row, column, bsl));
            self.read_split(partition, has_rows, has_columns)?
        } else {
            true
        };
        Ok(Some(split))
    }

    /// Reads whether a block with at least one in-frame half splits: the
    /// full `partition` symbol when both halves are in the frame, otherwise
    /// the `split_or_horz` / `split_or_vert` bit that must select a split.
    fn read_split(&mut self, partition: &[u16], has_rows: bool, has_columns: bool) -> Result<bool> {
        if has_rows && has_columns {
            match self.symbols.symbol(partition)? {
                0 => Ok(false),
                3 => Ok(true),
                _ => Err(unsupported(format!(
                    "AV1 {} decoder supports NONE and SPLIT partitions",
                    self.decoder
                ))),
            }
        } else if has_columns {
            match self.symbols.symbol(&split_or_horz_cdf(partition))? {
                1 => Ok(true),
                _ => Err(unsupported(
                    "AV1 horizontal edge partitions are not supported",
                )),
            }
        } else {
            match self.symbols.symbol(&split_or_vert_cdf(partition))? {
                1 => Ok(true),
                _ => Err(unsupported(
                    "AV1 vertical edge partitions are not supported",
                )),
            }
        }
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

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

fn resource(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}
