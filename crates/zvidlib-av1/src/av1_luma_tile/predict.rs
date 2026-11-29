//! Luma reconstruction for a [`LumaTile`]: spec §7.11.2 intra prediction
//! (DC, directional, smooth and Paeth) plus the inverse-transformed residual,
//! or the residual alone on top of an already-applied inter prediction.

use super::{LumaTile, TxPrediction};
use crate::av1_intra::Av1IntraMode;
use crate::av1_intra_pred::{
    SmoothMode, add_residual_row, directional_row, paeth_row, smooth_row, sum_samples,
};

impl LumaTile<'_> {
    #[inline]
    pub(super) fn reconstruct(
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
