//! The two 4:2:0 chroma planes of a color frame.
//!
//! Every coding block on a color frame signals `uv_mode = UV_DC_PRED` and codes its U and then
//! its V residual after its luma residual (§5.11.34 `residual`). Chroma uses the specification's
//! derived transform rather than a searched one: the 4x4 WHT on a lossless frame, and otherwise a
//! single `DCT_DCT` transform the size of the block's chroma extent, capped at 32x32
//! (`get_tx_size`), which is what an intra `UV_DC_PRED` block's `compute_tx_type` yields. The
//! partition, transform-size and luma transform-type searches stay luma-only; chroma is coded on
//! the emitting pass once the block's luma decisions are final, so no speculative trial ever
//! touches chroma state.

use super::{
    FrameEncoder, MIN_CODED_BLOCK_BITS, ZERO_BLOCK_BITS, cdf, dc_prediction_in, dc_sign_ctx_of,
    estimate_rate, forward_transform, fwht4x4, lossless_dc_of,
};
use crate::av1_intra::{Av1TxType, inverse_transform};
use crate::av1_intra_pred::add_residual_row;

/// The source U and V planes of a 4:2:0 frame, each `ceil(width / 2) x ceil(height / 2)` and
/// tightly packed.
#[derive(Clone, Copy)]
pub(crate) struct ChromaSource<'a> {
    pub(crate) u: &'a [u8],
    pub(crate) v: &'a [u8],
}

/// Chroma source samples, reconstruction and per-plane coefficient contexts. Index 0 is U and
/// index 1 is V.
pub(super) struct Chroma<'a> {
    planes: [&'a [u8]; 2],
    /// Source chroma dimensions.
    width: usize,
    height: usize,
    /// The chroma extent of the coded (MI-aligned) frame.
    coded_w: usize,
    coded_h: usize,
    /// 4x4 chroma columns and rows the coded frame spans, `MiCols >> 1` and `MiRows >> 1`.
    cols4: usize,
    rows4: usize,
    above_level: [Vec<u8>; 2],
    above_dc: [Vec<u8>; 2],
    left_level: [Vec<u8>; 2],
    left_dc: [Vec<u8>; 2],
    /// Non-lossless reconstruction (`coded_w x coded_h`) each prediction reads; empty on a
    /// lossless frame, whose prediction reads the source.
    recon: [Vec<u8>; 2],
}

impl<'a> Chroma<'a> {
    /// Hands over the U and V reconstruction, for [`FrameEncoder::encode_with_report`].
    #[cfg(test)]
    pub(super) fn take_recon(&mut self) -> [Vec<u8>; 2] {
        std::mem::take(&mut self.recon)
    }

    fn new(source: ChromaSource<'a>, luma: &FrameEncoder<'_>) -> Self {
        let width = luma.width.div_ceil(2);
        let height = luma.height.div_ceil(2);
        assert!(
            source.u.len() >= width * height && source.v.len() >= width * height,
            "each chroma plane holds ceil(width / 2) x ceil(height / 2) samples"
        );
        let coded_w = luma.coded_w / 2;
        let coded_h = luma.coded_h / 2;
        let cols4 = luma.mi_cols / 2;
        let rows4 = luma.mi_rows / 2;
        let recon = if luma.qindex == 0 {
            Vec::new()
        } else {
            vec![0; coded_w * coded_h]
        };
        Self {
            planes: [source.u, source.v],
            width,
            height,
            coded_w,
            coded_h,
            cols4,
            rows4,
            above_level: [vec![0; cols4], vec![0; cols4]],
            above_dc: [vec![0; cols4], vec![0; cols4]],
            left_level: [vec![0; rows4], vec![0; rows4]],
            left_dc: [vec![0; rows4], vec![0; rows4]],
            recon: [recon.clone(), recon],
        }
    }

    /// The source U and V planes, tightly packed.
    pub(super) fn source_planes(&self) -> [Vec<u8>; 2] {
        let len = self.width * self.height;
        [
            self.planes[0][..len].to_vec(),
            self.planes[1][..len].to_vec(),
        ]
    }

    /// The non-lossless U and V reconstruction, `coded_w x coded_h` each.
    pub(super) fn take_reconstruction(&mut self) -> [Vec<u8>; 2] {
        std::mem::take(&mut self.recon)
    }

    /// `clear_left_context` for both chroma planes, at the start of every superblock row.
    pub(super) fn clear_left_context(&mut self) {
        for plane in 0..2 {
            self.left_level[plane].fill(0);
            self.left_dc[plane].fill(0);
        }
    }

    /// Padded (edge-replicated) source sample of chroma `plane` at coded-grid position `(x, y)`.
    fn sample(&self, plane: usize, x: usize, y: usize) -> i32 {
        let xx = x.min(self.width - 1);
        let yy = y.min(self.height - 1);
        i32::from(self.planes[plane][yy * self.width + xx])
    }

    /// `getTXBSkipCtx` (§8.3.2) for a chroma plane: whether either neighbor carried any
    /// coefficient or DC sign, offset by 7, plus 3 when the transform is smaller than the
    /// block's chroma extent.
    pub(super) fn txb_skip_ctx(
        &self,
        plane: usize,
        x4: usize,
        y4: usize,
        units: usize,
        block_width: usize,
        tx_width: usize,
    ) -> usize {
        let columns = x4..(x4 + units).min(self.cols4);
        let rows = y4..(y4 + units).min(self.rows4);
        let above = columns
            .clone()
            .any(|column| self.above_level[plane][column] | self.above_dc[plane][column] != 0);
        let left = rows
            .clone()
            .any(|row| self.left_level[plane][row] | self.left_dc[plane][row] != 0);
        let mut ctx = 7 + usize::from(above) + usize::from(left);
        if block_width > tx_width {
            ctx += 3;
        }
        ctx
    }

    /// `getDcSignCtx` (§8.3.2) for a chroma plane.
    pub(super) fn dc_sign_ctx(&self, plane: usize, x4: usize, y4: usize, units: usize) -> usize {
        dc_sign_ctx_of(
            &self.above_dc[plane][x4..(x4 + units).min(self.cols4)],
            &self.left_dc[plane][y4..(y4 + units).min(self.rows4)],
        )
    }

    /// §5.11.39's trailing context update for a chroma plane.
    pub(super) fn set_ctx(
        &mut self,
        plane: usize,
        x4: usize,
        y4: usize,
        units: usize,
        cul: u8,
        dc: u8,
    ) {
        for column in x4..(x4 + units).min(self.cols4) {
            self.above_level[plane][column] = cul;
            self.above_dc[plane][column] = dc;
        }
        for row in y4..(y4 + units).min(self.rows4) {
            self.left_level[plane][row] = cul;
            self.left_dc[plane][row] = dc;
        }
    }
}

impl<'a> FrameEncoder<'a> {
    /// Codes a 4:2:0 color frame: `source` carries the U and V planes that go with the luma plane
    /// [`FrameEncoder::new`] was given.
    pub(crate) fn with_chroma(mut self, source: ChromaSource<'a>) -> Self {
        self.chroma = Some(Box::new(Chroma::new(source, &self)));
        self
    }

    /// The `uv_mode` CDF a `bw x bw` coding block signals `UV_DC_PRED` under, or `None` on a
    /// monochrome frame. `read_uv_mode` allows CfL for a lossless block whose chroma extent is
    /// 4x4 and for a non-lossless block no larger than 32x32, and the two cases code under
    /// different alphabets.
    pub(super) fn uv_mode_cdf(&self, bw: usize) -> Option<&'static [u16]> {
        self.chroma.as_ref()?;
        let cfl_allowed = if self.qindex == 0 { bw == 8 } else { bw <= 32 };
        Some(if cfl_allowed {
            &cdf::UV_MODE_CFL_ALLOWED_DC
        } else {
            &cdf::UV_MODE_CFL_NOT_ALLOWED_DC
        })
    }

    /// Codes the U and then the V residual of the `bw x bw` coding block at MI position
    /// `(r, c)`. Only the emitting pass codes chroma, and a monochrome frame has none.
    pub(super) fn encode_chroma(&mut self, r: usize, c: usize, bw: usize, emit: bool) {
        let Some((coded_w, coded_h)) = self.chroma.as_ref().map(|ch| (ch.coded_w, ch.coded_h))
        else {
            return;
        };
        if !emit {
            return;
        }
        let block_width = bw / 2;
        let size = if self.qindex == 0 {
            4
        } else {
            block_width.min(32)
        };
        // The block's chroma origin: `(MiCol >> 1) * 4`, which is `MiCol * 2` for the even MI
        // positions every coding block of at least 8x8 starts on.
        let (x0, y0) = (c * 2, r * 2);
        for plane in 1..3 {
            for ty in (0..block_width).step_by(size) {
                for tx in (0..block_width).step_by(size) {
                    let (x, y) = (x0 + tx, y0 + ty);
                    if x >= coded_w || y >= coded_h {
                        continue; // transform block entirely outside the frame
                    }
                    if self.qindex == 0 {
                        self.chroma_lossless_block(plane, x, y, block_width);
                    } else {
                        self.chroma_transform_block(plane, x, y, block_width, size);
                    }
                }
            }
        }
    }

    /// A lossless 4x4 chroma transform block: the WHT of the source residual against a DC
    /// prediction from the padded source.
    fn chroma_lossless_block(&mut self, plane: usize, x: usize, y: usize, block_width: usize) {
        let chroma = self.chroma.as_ref().expect("a color frame");
        let index = plane - 1;
        let average = lossless_dc_of(|sx, sy| chroma.sample(index, sx, sy), x, y);
        let mut residual = [0i32; 16];
        for row in 0..4 {
            for column in 0..4 {
                residual[row * 4 + column] = chroma.sample(index, x + column, y + row) - average;
            }
        }
        let levels = fwht4x4(&residual);
        self.code_coefficients(
            plane,
            x >> 2,
            y >> 2,
            block_width,
            4,
            &levels,
            &cdf::DEFAULT_SCAN_4X4,
            None,
            true,
        );
    }

    /// A non-lossless chroma transform block: DC prediction from the chroma reconstruction, then
    /// a `DCT_DCT` transform, or nothing at all when coding no coefficient is the cheaper of the
    /// two under the frame's rate-distortion cost.
    fn chroma_transform_block(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        block_width: usize,
        size: usize,
    ) {
        let index = plane - 1;
        let chroma = self.chroma.as_ref().expect("a color frame");
        let prediction = dc_prediction_in(&chroma.recon[index], chroma.coded_w, x, y, size);
        let mut residual = vec![0i32; size * size];
        for row in 0..size {
            for column in 0..size {
                residual[row * size + column] =
                    chroma.sample(index, x + column, y + row) - i32::from(prediction);
            }
        }
        let scan = cdf::up_right_diagonal_scan(size);
        let coefficients = forward_transform(&residual, size, Av1TxType::DctDct);
        let mut levels = self.quantize(&coefficients, size);
        let mut reconstructed = inverse_transform(
            &levels,
            size,
            Av1TxType::DctDct,
            self.dc_quant,
            self.ac_quant,
        );
        let distortion: i64 = residual
            .iter()
            .zip(&reconstructed)
            .map(|(&sample, &value)| {
                let error = i64::from(sample) - i64::from(value);
                error * error
            })
            .sum();
        let energy: i64 = residual
            .iter()
            .map(|&sample| i64::from(sample) * i64::from(sample))
            .sum();
        let coded =
            distortion + self.lambda * estimate_rate(&levels, &scan).max(MIN_CODED_BLOCK_BITS);
        if energy + self.lambda * ZERO_BLOCK_BITS <= coded {
            levels.fill(0);
            reconstructed.fill(0);
        }

        let chroma = self.chroma.as_mut().expect("a color frame");
        let stride = chroma.coded_w;
        for row in 0..size {
            let start = (y + row) * stride + x;
            let destination = &mut chroma.recon[index][start..start + size];
            destination.fill(prediction);
            add_residual_row(&reconstructed[row * size..(row + 1) * size], destination);
        }
        // An intra chroma block's transform type is derived, never signaled.
        self.code_coefficients(
            plane,
            x >> 2,
            y >> 2,
            block_width,
            size,
            &levels,
            &scan,
            None,
            true,
        );
    }
}
