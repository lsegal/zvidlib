//! The two 4:2:0 chroma planes of a color frame.
//!
//! Every coding block on a color frame codes its U and then its V residual after its luma
//! residual (§5.11.34 `residual`). Chroma uses the specification's derived transform rather than
//! a searched one: the 4x4 WHT on a lossless frame, and otherwise a single `DCT_DCT` transform
//! the size of the block's chroma extent, capped at 32x32 (`get_tx_size`), which is what an intra
//! `UV_DC_PRED` or `UV_CFL_PRED` block's `compute_tx_type` yields.
//!
//! A non-lossless block that `read_uv_mode` allows chroma-from-luma for (no larger than 32x32)
//! chooses between `UV_DC_PRED` and `UV_CFL_PRED` with searched `cfl_alpha_u`/`cfl_alpha_v` by
//! rate-distortion cost, once its luma reconstruction is final. `uv_mode` and the alphas precede
//! the luma residual in the bitstream, so the emitting pass holds the block's luma symbols back
//! ([`super::SymbolEncoder::defer`]) until the chroma decision is made. Every other block signals
//! `UV_DC_PRED`.
//!
//! Chroma is coded on the speculative passes too, and its rate-distortion cost is part of the
//! cost every partition and transform-size trial ranks on, so the trials snapshot and restore the
//! chroma reconstruction and contexts along with luma's ([`ChromaSnapshot`]).

use super::{
    FrameEncoder, MIN_CODED_BLOCK_BITS, ZERO_BLOCK_BITS, cdf, dc_prediction_in, dc_sign_ctx_of,
    estimate_rate, forward_transform, fwht4x4, lossless_dc_of,
};
use crate::av1_intra::Av1TxType;
use crate::pixel::Pixel;

/// The source U and V planes of a 4:2:0 frame, each `ceil(width / 2) x ceil(height / 2)` and
/// tightly packed.
#[derive(Clone, Copy)]
pub(crate) struct ChromaSource<'a, P = u8> {
    pub(crate) u: &'a [P],
    pub(crate) v: &'a [P],
}

/// Chroma source samples, reconstruction and per-plane coefficient contexts. Index 0 is U and
/// index 1 is V.
pub(super) struct Chroma<'a, P> {
    planes: [&'a [P]; 2],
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
    recon: [Vec<P>; 2],
    /// Whether chroma takes part in the rate-distortion decisions: the CfL search, and chroma's
    /// cost in the partition and transform-size trials. Only tests turn it off, to measure what
    /// it buys against the luma-only, `UV_DC_PRED`-only coding it replaced.
    rd: bool,
}

/// The chroma state a speculative trial of one coding block mutates: both planes'
/// reconstruction under the block and their coefficient contexts along its edges.
pub(super) struct ChromaSnapshot<P> {
    x0: usize,
    y0: usize,
    width: usize,
    recon: [Vec<P>; 2],
    above_start: usize,
    above: [(Vec<u8>, Vec<u8>); 2],
    left_start: usize,
    left: [(Vec<u8>, Vec<u8>); 2],
}

/// One chroma plane's transform block coded against a prediction, measured without touching
/// any encoder state: its rate-distortion cost, quantized levels, and reconstructed residual.
struct PlaneTrial {
    cost: i64,
    levels: Vec<i32>,
    residual: Vec<i16>,
}

/// How much a chroma sample's squared error counts against luma's in every rate-distortion cost.
/// A 4:2:0 chroma sample covers four pixels, so its error reaches four times as many displayed
/// pixels as one luma sample's. Weighing it like luma's let the CfL search trade away several dB
/// of chroma for a few bytes on small, saturated frames, because the cost undercounted what the
/// viewer sees.
const CHROMA_DISTORTION_WEIGHT: i64 = 4;

/// `CFL_SIGN_ZERO`, `CFL_SIGN_NEG` or `CFL_SIGN_POS` for an alpha.
fn cfl_sign(alpha: i32) -> usize {
    match alpha.signum() {
        0 => 0,
        -1 => 1,
        _ => 2,
    }
}

/// Whole bits a symbol coded under the static `cdf` costs, `-log2(p)` rounded.
fn symbol_bits(symbol: usize, cdf: &[u16]) -> i64 {
    let low = if symbol == 0 { 0 } else { cdf[symbol - 1] };
    let p = f64::from(cdf[symbol] - low) / 32768.0;
    (-p.log2()).round() as i64
}

/// Bits of `uv_mode = UV_CFL_PRED` and its `read_cfl_alphas` (§5.11.45) for `(alpha_u,
/// alpha_v)`, which are not both zero.
fn cfl_header_bits(alpha_u: i32, alpha_v: i32) -> i64 {
    let (sign_u, sign_v) = (cfl_sign(alpha_u), cfl_sign(alpha_v));
    let mut bits = symbol_bits(cdf::UV_CFL_PRED, &cdf::UV_MODE_CFL_ALLOWED_DC)
        + symbol_bits(sign_u * 3 + sign_v - 1, &cdf::CFL_SIGN);
    if sign_u != 0 {
        bits += symbol_bits(
            alpha_u.unsigned_abs() as usize - 1,
            &cdf::CFL_ALPHA[(sign_u - 1) * 3 + sign_v],
        );
    }
    if sign_v != 0 {
        bits += symbol_bits(
            alpha_v.unsigned_abs() as usize - 1,
            &cdf::CFL_ALPHA[(sign_v - 1) * 3 + sign_u],
        );
    }
    bits
}

/// `Round2Signed(x, n)` (§4.7).
fn round2signed(x: i64, n: u32) -> i64 {
    let half = 1i64 << (n - 1);
    if x >= 0 {
        (x + half) >> n
    } else {
        -((-x + half) >> n)
    }
}

/// The CfL prediction (§7.11.5): `dc` plus `alpha` times the luma AC contribution, in 1/64ths.
fn cfl_prediction<P: Pixel>(dc: P, alpha: i32, luma_ac: &[i32]) -> Vec<P> {
    luma_ac
        .iter()
        .map(|&ac| {
            let scaled = round2signed(i64::from(alpha) * i64::from(ac), 6);
            P::clip(i64::from(Into::<i32>::into(dc)) + scaled)
        })
        .collect()
}

/// The nonzero alpha whose CfL prediction is closest to `source` in squared error: the
/// least-squares fit of the source's offset from `dc` onto the luma AC, then the exact error of
/// the alphas around it. `None` when the luma carries no AC to scale.
fn best_alpha<P: Pixel>(source: &[i32], dc: P, luma_ac: &[i32]) -> Option<i32> {
    let (mut cross, mut energy) = (0i64, 0i64);
    for (&sample, &ac) in source.iter().zip(luma_ac) {
        cross += (i64::from(sample) - i64::from(Into::<i32>::into(dc))) * i64::from(ac);
        energy += i64::from(ac) * i64::from(ac);
    }
    if energy == 0 {
        return None;
    }
    let fit = ((cross * 64) as f64 / energy as f64).round() as i64;
    let center = fit.clamp(-16, 16) as i32;
    let sse = |alpha: i32| -> i64 {
        cfl_prediction(dc, alpha, luma_ac)
            .iter()
            .zip(source)
            .map(|(&p, &s)| {
                let e = i64::from(s) - i64::from(Into::<i32>::into(p));
                e * e
            })
            .sum()
    };
    (center - 1..=center + 1)
        .filter(|&alpha| alpha != 0 && (-16..=16).contains(&alpha))
        .map(|alpha| (sse(alpha), alpha.unsigned_abs(), alpha))
        .min()
        .map(|(_, _, alpha)| alpha)
}

impl<'a, P: Pixel> Chroma<'a, P> {
    fn new(source: ChromaSource<'a, P>, luma: &FrameEncoder<'_, P>) -> Self {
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
            vec![P::default(); coded_w * coded_h]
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
            rd: true,
        }
    }

    /// Saves the chroma state a trial of the `bw x bw` coding block at MI `(r, c)` can change.
    pub(super) fn snapshot(&self, r: usize, c: usize, bw: usize) -> ChromaSnapshot<P> {
        let (x0, y0) = (c * 2, r * 2);
        let width = (bw / 2).min(self.coded_w.saturating_sub(x0));
        let height = (bw / 2).min(self.coded_h.saturating_sub(y0));
        let recon = std::array::from_fn(|plane| {
            let mut saved = Vec::new();
            if !self.recon[plane].is_empty() {
                saved.reserve(width * height);
                for row in 0..height {
                    let start = (y0 + row) * self.coded_w + x0;
                    saved.extend_from_slice(&self.recon[plane][start..start + width]);
                }
            }
            saved
        });
        let units = (bw / 8).max(1);
        let (above_start, left_start) = (c / 2, r / 2);
        let above_end = (above_start + units).min(self.cols4);
        let left_end = (left_start + units).min(self.rows4);
        ChromaSnapshot {
            x0,
            y0,
            width,
            recon,
            above_start,
            above: std::array::from_fn(|plane| {
                (
                    self.above_level[plane][above_start..above_end].to_vec(),
                    self.above_dc[plane][above_start..above_end].to_vec(),
                )
            }),
            left_start,
            left: std::array::from_fn(|plane| {
                (
                    self.left_level[plane][left_start..left_end].to_vec(),
                    self.left_dc[plane][left_start..left_end].to_vec(),
                )
            }),
        }
    }

    /// Rolls the chroma state back to `snapshot`.
    pub(super) fn restore(&mut self, snapshot: ChromaSnapshot<P>) {
        for plane in 0..2 {
            for (row, chunk) in snapshot.recon[plane]
                .chunks(snapshot.width.max(1))
                .enumerate()
            {
                let start = (snapshot.y0 + row) * self.coded_w + snapshot.x0;
                self.recon[plane][start..start + chunk.len()].copy_from_slice(chunk);
            }
            let (level, dc) = &snapshot.above[plane];
            let above = snapshot.above_start..snapshot.above_start + level.len();
            self.above_level[plane][above.clone()].copy_from_slice(level);
            self.above_dc[plane][above].copy_from_slice(dc);
            let (level, dc) = &snapshot.left[plane];
            let left = snapshot.left_start..snapshot.left_start + level.len();
            self.left_level[plane][left.clone()].copy_from_slice(level);
            self.left_dc[plane][left].copy_from_slice(dc);
        }
    }

    /// The source U and V planes, tightly packed.
    pub(super) fn source_planes(&self) -> [Vec<P>; 2] {
        let len = self.width * self.height;
        [
            self.planes[0][..len].to_vec(),
            self.planes[1][..len].to_vec(),
        ]
    }

    /// The non-lossless U and V reconstruction, `coded_w x coded_h` each.
    pub(super) fn take_reconstruction(&mut self) -> [Vec<P>; 2] {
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
        self.planes[plane][yy * self.width + xx].into()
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

impl<'a, P: Pixel> FrameEncoder<'a, P> {
    /// Codes a 4:2:0 color frame: `source` carries the U and V planes that go with the luma plane
    /// [`FrameEncoder::new`] was given.
    pub(crate) fn with_chroma(mut self, source: ChromaSource<'a, P>) -> Self {
        self.chroma = Some(Box::new(Chroma::new(source, &self)));
        self
    }

    /// Codes chroma the way the encoder did before it searched CfL or priced chroma in its
    /// trials: `UV_DC_PRED` everywhere, chosen by luma alone. The baseline the chroma
    /// rate-distortion tests measure against.
    #[cfg(test)]
    pub(crate) fn without_chroma_rd(mut self) -> Self {
        if let Some(chroma) = self.chroma.as_mut() {
            chroma.rd = false;
        }
        self
    }

    /// Whether the `bw x bw` coding block chooses between `UV_DC_PRED` and `UV_CFL_PRED`. Only
    /// non-lossless blocks no larger than 32x32 do: `read_uv_mode` allows CfL there, and a
    /// lossless frame codes CfL-sized blocks only where the frame edge forces a split.
    pub(super) fn searches_cfl(&self, bw: usize) -> bool {
        self.qindex != 0 && bw <= 32 && self.chroma.as_ref().is_some_and(|chroma| chroma.rd)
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

    /// Codes (or, when `emit` is false, only measures and reconstructs) the U and then the V
    /// residual of the `bw x bw` coding block at MI position `(r, c)`, returning their
    /// rate-distortion cost including `uv_mode`'s. A monochrome frame has no chroma and a
    /// lossless frame's cost is unused.
    pub(super) fn encode_chroma(&mut self, r: usize, c: usize, bw: usize, emit: bool) -> i64 {
        let Some((coded_w, coded_h, rd)) = self
            .chroma
            .as_ref()
            .map(|ch| (ch.coded_w, ch.coded_h, ch.rd))
        else {
            return 0;
        };
        if !emit && (self.qindex == 0 || !rd) {
            return 0;
        }
        // The block's chroma origin: `(MiCol >> 1) * 4`, which is `MiCol * 2` for the even MI
        // positions every coding block of at least 8x8 starts on.
        let (x0, y0) = (c * 2, r * 2);
        let block_width = bw / 2;
        if self.searches_cfl(bw) {
            return self.chroma_mode_block((c * 4, r * 4), x0, y0, bw, emit);
        }
        let size = if self.qindex == 0 {
            4
        } else {
            block_width.min(32)
        };
        let mut cost = 0;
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
                        cost += self.chroma_transform_block(plane, x, y, block_width, size, emit);
                    }
                }
            }
        }
        if let Some(uv_mode_cdf) = self.uv_mode_cdf(bw) {
            cost += self.lambda * symbol_bits(0, uv_mode_cdf);
        }
        cost
    }

    /// A lossless 4x4 chroma transform block: the WHT of the source residual against a DC
    /// prediction from the padded source.
    fn chroma_lossless_block(&mut self, plane: usize, x: usize, y: usize, block_width: usize) {
        let chroma = self.chroma.as_ref().expect("a color frame");
        let index = plane - 1;
        let average = lossless_dc_of::<P>(|sx, sy| chroma.sample(index, sx, sy), x, y);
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

    /// The source samples of the `size x size` chroma transform block of `plane` at `(x, y)`.
    fn chroma_source(&self, plane: usize, x: usize, y: usize, size: usize) -> Vec<i32> {
        let chroma = self.chroma.as_ref().expect("a color frame");
        let index = plane - 1;
        (0..size * size)
            .map(|i| chroma.sample(index, x + i % size, y + i / size))
            .collect()
    }

    /// Codes `source` against `prediction` with a `DCT_DCT` transform, or with no coefficient at
    /// all when that is the cheaper of the two under the frame's rate-distortion cost, without
    /// changing any state.
    fn chroma_plane_trial(&self, size: usize, source: &[i32], prediction: &[P]) -> PlaneTrial {
        let residual: Vec<i32> = source
            .iter()
            .zip(prediction)
            .map(|(&sample, &predicted)| sample - Into::<i32>::into(predicted))
            .collect();
        let scan = cdf::up_right_diagonal_scan(size);
        let coefficients = forward_transform(&residual, size, Av1TxType::DctDct);
        let mut levels = self.quantize(&coefficients, size);
        let mut reconstructed = P::inverse_transform(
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
        // The luma-only, DC-only baseline weighed chroma error like luma's.
        let weight = if self.chroma.as_ref().is_some_and(|chroma| chroma.rd) {
            CHROMA_DISTORTION_WEIGHT
        } else {
            1
        };
        let coded = weight * distortion
            + self.lambda * estimate_rate(&levels, &scan).max(MIN_CODED_BLOCK_BITS);
        let zero = weight * energy + self.lambda * ZERO_BLOCK_BITS;
        let cost = if zero <= coded {
            levels.fill(0);
            reconstructed.fill(0);
            zero
        } else {
            coded
        };
        PlaneTrial {
            cost,
            levels,
            residual: reconstructed,
        }
    }

    /// Writes `trial`'s reconstruction over `prediction` into `plane` and codes its
    /// coefficients (only updating the contexts when `emit` is false).
    #[allow(clippy::too_many_arguments)]
    fn commit_chroma_plane(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        block_width: usize,
        size: usize,
        prediction: &[P],
        trial: &PlaneTrial,
        emit: bool,
    ) {
        let chroma = self.chroma.as_mut().expect("a color frame");
        let stride = chroma.coded_w;
        for row in 0..size {
            let start = (y + row) * stride + x;
            let destination = &mut chroma.recon[plane - 1][start..start + size];
            destination.copy_from_slice(&prediction[row * size..(row + 1) * size]);
            P::add_residual_row(&trial.residual[row * size..(row + 1) * size], destination);
        }
        // An intra chroma block's transform type is derived, never signaled.
        let scan = cdf::up_right_diagonal_scan(size);
        self.code_coefficients(
            plane,
            x >> 2,
            y >> 2,
            block_width,
            size,
            &trial.levels,
            &scan,
            None,
            emit,
        );
    }

    /// A non-lossless chroma transform block under `UV_DC_PRED`: DC prediction from the chroma
    /// reconstruction, then a `DCT_DCT` transform or nothing. Returns its cost.
    fn chroma_transform_block(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        block_width: usize,
        size: usize,
        emit: bool,
    ) -> i64 {
        let chroma = self.chroma.as_ref().expect("a color frame");
        let dc = dc_prediction_in(&chroma.recon[plane - 1], chroma.coded_w, x, y, size);
        let prediction = vec![dc; size * size];
        let source = self.chroma_source(plane, x, y, size);
        let trial = self.chroma_plane_trial(size, &source, &prediction);
        self.commit_chroma_plane(plane, x, y, block_width, size, &prediction, &trial, emit);
        trial.cost
    }

    /// CfL's luma contribution (§7.11.5) for the `size x size` chroma transform block at chroma
    /// `(x, y)` of a `bw x bw` coding block whose luma starts at `(luma_x0, luma_y0)`: each
    /// chroma position's 2x2 luma reconstruction sum, in eighths, less its block average.
    fn cfl_luma_ac(
        &self,
        (luma_x0, luma_y0): (usize, usize),
        x: usize,
        y: usize,
        bw: usize,
    ) -> Vec<i32> {
        let size = bw / 2;
        // `MaxLumaW`/`MaxLumaH`: the end of the block's last luma transform block. Every
        // non-lossless coding block lies inside the coded frame, so that is the block's edge.
        let max_x = (luma_x0 + bw).min(self.coded_w) - 2;
        let max_y = (luma_y0 + bw).min(self.coded_h) - 2;
        let stride = self.coded_w;
        let mut values = Vec::with_capacity(size * size);
        let mut sum = 0i64;
        for i in 0..size {
            let ly = ((y + i) * 2).min(max_y);
            for j in 0..size {
                let lx = ((x + j) * 2).min(max_x);
                let top = &self.recon[ly * stride + lx..ly * stride + lx + 2];
                let bottom = &self.recon[(ly + 1) * stride + lx..(ly + 1) * stride + lx + 2];
                let value = (Into::<i32>::into(top[0])
                    + Into::<i32>::into(top[1])
                    + Into::<i32>::into(bottom[0])
                    + Into::<i32>::into(bottom[1]))
                    << 1;
                sum += i64::from(value);
                values.push(value);
            }
        }
        let shift = 2 * size.trailing_zeros();
        let average = ((sum + (1 << (shift - 1))) >> shift) as i32;
        values.iter_mut().for_each(|value| *value -= average);
        values
    }

    /// A non-lossless coding block small enough for CfL, whose chroma is a single transform
    /// block per plane: codes it under whichever of `UV_DC_PRED` and `UV_CFL_PRED` (with each
    /// plane's best alpha, or zero) costs least, and returns that cost. On the emitting pass this
    /// writes `uv_mode` and the alphas and then the luma symbols [`Self::encode_block`] held back.
    fn chroma_mode_block(
        &mut self,
        luma_origin: (usize, usize),
        x: usize,
        y: usize,
        bw: usize,
        emit: bool,
    ) -> i64 {
        let size = bw / 2;
        let chroma = self.chroma.as_ref().expect("a color frame");
        let stride = chroma.coded_w;
        let dc = [
            dc_prediction_in(&chroma.recon[0], stride, x, y, size),
            dc_prediction_in(&chroma.recon[1], stride, x, y, size),
        ];
        let source = [
            self.chroma_source(1, x, y, size),
            self.chroma_source(2, x, y, size),
        ];
        let luma_ac = self.cfl_luma_ac(luma_origin, x, y, bw);
        let dc_prediction = dc.map(|value| vec![value; size * size]);
        let dc_trial: [PlaneTrial; 2] = std::array::from_fn(|index| {
            self.chroma_plane_trial(size, &source[index], &dc_prediction[index])
        });
        let cfl: [Option<(i32, Vec<P>, PlaneTrial)>; 2] = std::array::from_fn(|index| {
            let alpha = best_alpha(&source[index], dc[index], &luma_ac)?;
            let prediction = cfl_prediction(dc[index], alpha, &luma_ac);
            let trial = self.chroma_plane_trial(size, &source[index], &prediction);
            Some((alpha, prediction, trial))
        });

        // `(alpha_u, alpha_v)` and cost; `(0, 0)` is `UV_DC_PRED`.
        let mut best = (
            (0, 0),
            dc_trial[0].cost
                + dc_trial[1].cost
                + self.lambda * symbol_bits(0, &cdf::UV_MODE_CFL_ALLOWED_DC),
        );
        let alpha_of = |index: usize| cfl[index].as_ref().map_or(0, |(alpha, _, _)| *alpha);
        let plane_cost = |index: usize, use_cfl: bool| {
            if use_cfl {
                cfl[index]
                    .as_ref()
                    .map_or(i64::MAX / 4, |(_, _, trial)| trial.cost)
            } else {
                dc_trial[index].cost
            }
        };
        for (use_u, use_v) in [(true, false), (false, true), (true, true)] {
            let alpha_u = if use_u { alpha_of(0) } else { 0 };
            let alpha_v = if use_v { alpha_of(1) } else { 0 };
            if (use_u && alpha_u == 0) || (use_v && alpha_v == 0) {
                continue;
            }
            let cost = plane_cost(0, use_u)
                + plane_cost(1, use_v)
                + self.lambda * cfl_header_bits(alpha_u, alpha_v);
            if cost < best.1 {
                best = ((alpha_u, alpha_v), cost);
            }
        }
        let (alpha_u, alpha_v) = best.0;

        if emit {
            let luma = self.sym.take_deferred();
            if (alpha_u, alpha_v) == (0, 0) {
                self.sym.encode_symbol(0, &cdf::UV_MODE_CFL_ALLOWED_DC);
            } else {
                self.write_cfl_alphas(alpha_u, alpha_v);
            }
            self.sym.replay(&luma);
        }
        let [dc_u, dc_v] = dc_trial;
        let [cfl_u, cfl_v] = cfl;
        for (plane, alpha, dc_plane, dc_pred, cfl_plane) in [
            (1, alpha_u, dc_u, &dc_prediction[0], cfl_u),
            (2, alpha_v, dc_v, &dc_prediction[1], cfl_v),
        ] {
            match (alpha, cfl_plane) {
                (0, _) | (_, None) => {
                    self.commit_chroma_plane(plane, x, y, size, size, dc_pred, &dc_plane, emit);
                }
                (_, Some((_, prediction, trial))) => {
                    self.commit_chroma_plane(plane, x, y, size, size, &prediction, &trial, emit);
                }
            }
        }
        best.1
    }

    /// Writes `uv_mode = UV_CFL_PRED` and `read_cfl_alphas` (§5.11.45) for `(alpha_u,
    /// alpha_v)`, which are not both zero.
    fn write_cfl_alphas(&mut self, alpha_u: i32, alpha_v: i32) {
        let (sign_u, sign_v) = (cfl_sign(alpha_u), cfl_sign(alpha_v));
        self.sym
            .encode_symbol(cdf::UV_CFL_PRED, &cdf::UV_MODE_CFL_ALLOWED_DC);
        self.sym
            .encode_symbol(sign_u * 3 + sign_v - 1, &cdf::CFL_SIGN);
        if sign_u != 0 {
            self.sym.encode_symbol(
                alpha_u.unsigned_abs() as usize - 1,
                &cdf::CFL_ALPHA[(sign_u - 1) * 3 + sign_v],
            );
        }
        if sign_v != 0 {
            self.sym.encode_symbol(
                alpha_v.unsigned_abs() as usize - 1,
                &cdf::CFL_ALPHA[(sign_v - 1) * 3 + sign_u],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::FrameEncoder;
    use super::ChromaSource;
    use crate::input::rgb_to_yuv420;

    /// A colorful RGB card whose chroma follows its luma, as natural images' does: hue ramps,
    /// a diagonal blue triangle wave, and saturated hard-edged blocks.
    fn card(width: usize, height: usize) -> Vec<u8> {
        let mut pixels = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let inside = x % 24 < 10 && y % 16 < 8;
                let (r, g, b) = if inside {
                    (230, 40, 60)
                } else {
                    let phase = (x + y) % 64;
                    let blue = if phase < 32 { phase } else { 63 - phase } * 8;
                    (x * 255 / width, y * 255 / height, blue)
                };
                pixels.extend_from_slice(&[r as u8, g as u8, b as u8, 255]);
            }
        }
        pixels
    }

    /// PSNR of `reconstruction` (`stride` samples per row) against the `width x height` `source`.
    fn psnr(source: &[u8], reconstruction: &[u8], stride: usize, width: usize) -> f64 {
        let mut sse = 0.0;
        for (index, &sample) in source.iter().enumerate() {
            let decoded = reconstruction[(index / width) * stride + index % width];
            let error = f64::from(sample) - f64::from(decoded);
            sse += error * error;
        }
        10.0 * (255.0 * 255.0 / (sse / source.len() as f64).max(1e-9)).log10()
    }

    /// `(bytes, luma PSNR, chroma PSNR)` of one encode.
    fn measure(width: usize, height: usize, qindex: u8, chroma_rd: bool) -> (usize, f64, f64) {
        let pixels = card(width, height);
        let rows: Vec<&[u8]> = pixels.chunks(width * 4).collect();
        let planes = rgb_to_yuv420(&rows, width, false, true);
        let [u, v] = planes.chroma.as_ref().expect("a color card");
        let mut encoder = FrameEncoder::new(&planes.luma, width, height, qindex)
            .with_chroma(ChromaSource { u, v });
        if !chroma_rd {
            encoder = encoder.without_chroma_rd();
        }
        let report = encoder.encode_with_report();
        let luma = psnr(
            &planes.luma,
            &report.reconstruction,
            report.coded_width,
            width,
        );
        let [recon_u, recon_v] = report.chroma_reconstruction.expect("a color frame");
        let chroma_width = width.div_ceil(2);
        let stride = report.coded_width / 2;
        let chroma = (psnr(u, &recon_u, stride, chroma_width)
            + psnr(v, &recon_v, stride, chroma_width))
            / 2.0;
        (report.tile.len(), luma, chroma)
    }

    /// The point of #735: with CfL and chroma's cost in the partition and transform-size
    /// trials, a colorful frame at the same `base_q_idx` costs fewer bytes for at least the same
    /// chroma quality than the luma-only, `UV_DC_PRED`-only coding it replaced.
    #[test]
    fn chroma_rate_distortion_beats_luma_only_dc_chroma() {
        for (width, height) in [(96, 64), (160, 96)] {
            for qindex in [40_u8, 100, 160, 220] {
                let (old_bytes, old_luma, old_chroma) = measure(width, height, qindex, false);
                let (new_bytes, new_luma, new_chroma) = measure(width, height, qindex, true);
                let measured = format!(
                    "{width}x{height} q{qindex}: {old_bytes} -> {new_bytes} bytes, luma \
                     {old_luma:.2} -> {new_luma:.2} dB, chroma {old_chroma:.2} -> \
                     {new_chroma:.2} dB"
                );
                assert!(new_chroma > old_chroma, "chroma got worse: {measured}");
                // At the coarsest quantizer the search spends a few more bytes on chroma that
                // the DC-only coding all but dropped (+2 dB and more), which is still the
                // cheaper rate-distortion trade; everywhere else it is smaller outright.
                if qindex <= 160 {
                    assert!(new_bytes < old_bytes, "the frame got larger: {measured}");
                }
            }
        }
    }
}
