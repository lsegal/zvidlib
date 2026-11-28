//! Inter frames: every block predicts from the previous reconstructed frame (`LAST_FRAME`).
//!
//! An inter frame's header (see [`crate::headers::inter_frame_header_payload`]) points every
//! reference at the slot the previous frame refreshed, codes with the default CDFs
//! (`primary_ref_frame = PRIMARY_REF_NONE`, `disable_cdf_update = 1`), uses
//! `TX_MODE_LARGEST`, the reduced transform set, the regular eight-tap filter, quarter-sample
//! motion vectors and identity global motion, and turns every other inter tool off. Under that
//! header every coding block here is square, between 8x8 and 64x64, and inter: single reference
//! `LAST_FRAME`, mode `NEARESTMV`, `NEARMV`, `GLOBALMV` or `NEWMV`, with its motion vectors
//! predicted by the specification's reference stack ([`mvstack`]).
//!
//! Partitions and motion vectors are chosen by a search that costs each candidate block as
//! `sse + lambda * bits` with its coefficients actually quantized, but with the mode's bits only
//! estimated, which keeps the search independent of the coding state. The emitting pass then
//! picks each block's mode against the real reference stack, from the searched motion vector and
//! the stack's own candidates, and codes it. Luma is transformed by one `DCT_DCT` or `IDTX`
//! transform the size of the block (the two types `TX_SET_INTER_3` offers), which chroma follows
//! as `compute_tx_type` requires; a 64x64 block is only ever coded skipped, so no transform
//! larger than 32x32 is needed. Lossless frames code the 4x4 WHT of the residual everywhere and
//! skip only a block whose prediction is exact.

mod mvstack;
mod tables;

use mvstack::{Grid, MvStack, find_mv_stack};

use crate::av1_intra::{Av1TxType, dq_denom, get_ac_quant, get_dc_quant, inverse_transform};
use crate::av1_intra_pred::add_residual_row;
use crate::av1_mc::{InterpFilter, McContext, RefPlane};
use crate::cdf;
use crate::symbol::SymbolEncoder;
use crate::tile::{
    CoeffScratch, CoefficientBlock, dc_sign_ctx_of, estimate_rate, partition_cdf,
    split_or_horz_cdf, split_or_vert_cdf, write_coefficients,
};
use crate::transform::forward_transform;
use crate::wht::fwht4x4;

/// Superblock width in 4x4 units.
const SB4: usize = 16;
/// The smallest coding block width the partition search considers.
const MIN_BLOCK: usize = 8;
/// The largest coding block that codes a residual: `TX_MODE_LARGEST` gives a 64x64 block a
/// 64x64 transform, which this encoder has no forward kernel for.
const MAX_CODED_BLOCK: usize = 32;
/// Partition search levels, 8x8 through 64x64.
const LEVELS: usize = 4;
/// The furthest a searched motion vector reaches, in whole samples. It keeps every motion vector
/// difference inside `MV_CLASS_10` and every block's reference window near the frame.
const MAX_MV: i32 = 256;
/// How far outside the reference frame a searched block may sit, in whole samples.
const MV_MARGIN: i32 = 16;
/// The divisor of the `lambda ~ q^2` multiplier inter frames decide with, four times the key-frame
/// encoder's. With the key frame's own multiplier, the skip and zero-block decisions dropped the
/// inter frames of a 96x64 panning texture 6 to 7 dB below the key frame at `base_q_idx` 160,
/// and the loss compounds from frame to frame; at a quarter of it they stay within about 1 dB
/// while the stream still shrinks by a third or more.
const INTER_LAMBDA_DIVISOR: i64 = 1024;
/// The bits one symbol is assumed to cost wherever the search cannot read its real context.
const SYMBOL_BITS8: i64 = 16;
/// The flat bits a split is charged for the extra partition, skip and mode symbols of its four
/// sub-blocks, in eighth bits, so the search does not split for a negligible gain.
const SPLIT_HEADER_BITS8: i64 = 8 * 24;
/// The bits the zero-block shortcut charges an all-zero transform block, and the least a coded
/// one can cost, both in whole bits as [`estimate_rate`] counts them.
const ZERO_BLOCK_BITS: i64 = 2;
const MIN_CODED_BLOCK_BITS: i64 = 7;

/// A reconstructed frame as a later inter frame references it: the visible luma plane and, on a
/// color stream, the two 4:2:0 chroma planes, each tightly packed.
#[derive(Clone, Debug)]
pub(crate) struct Picture {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) planes: Vec<Vec<u8>>,
}

impl Picture {
    /// Width and height of `plane`: chroma planes are `ceil(width / 2) x ceil(height / 2)`.
    pub(crate) fn plane_size(&self, plane: usize) -> (usize, usize) {
        plane_size(self.width, self.height, plane)
    }

    /// The visible `width x height` window of planes stored `stride` samples wide (the coded
    /// frame), cropped per plane.
    pub(crate) fn crop(width: usize, height: usize, coded: &[Vec<u8>], coded_w: usize) -> Self {
        let planes = coded
            .iter()
            .enumerate()
            .map(|(plane, samples)| {
                let (pw, ph) = plane_size(width, height, plane);
                let stride = coded_w >> usize::from(plane > 0);
                (0..ph)
                    .flat_map(|row| &samples[row * stride..row * stride + pw])
                    .copied()
                    .collect()
            })
            .collect();
        Self {
            width,
            height,
            planes,
        }
    }
}

fn plane_size(width: usize, height: usize, plane: usize) -> (usize, usize) {
    if plane == 0 {
        (width, height)
    } else {
        (width.div_ceil(2), height.div_ceil(2))
    }
}

/// What the frame's mode info grid records for each 4x4 unit a coded block covers.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BlockInfo {
    /// `Mi_Width_Log2` of the block (for the partition context and the stack's scan steps).
    pub(super) bsl: u8,
    pub(super) skip: bool,
    /// Whether the block's mode is `NEWMV` (`NewMvCount` in `find_mv_stack`).
    pub(super) newmv: bool,
    /// `Mvs[..][0]`, `[row, col]` in 1/8 samples.
    pub(super) mv: [i32; 2],
    /// Whether the block has been coded in this frame (`scan_point`'s "has been written").
    pub(super) written: bool,
}

/// The inter modes a block of this encoder signals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Nearest,
    Near,
    Global,
    New,
}

/// One transform block's coding decision.
#[derive(Clone, Debug)]
struct TxBlock {
    /// Position in the plane, in samples.
    x: usize,
    y: usize,
    levels: Vec<i32>,
    residual: Vec<i16>,
}

/// One plane of a block's coding decision.
#[derive(Clone, Debug)]
struct PlaneCoding {
    /// Plane origin and width of the block, in samples.
    x0: usize,
    y0: usize,
    width: usize,
    tx_size: usize,
    prediction: Vec<u8>,
    blocks: Vec<TxBlock>,
}

/// A block's prediction and residual, with what it costs skipped and coded.
#[derive(Clone, Debug)]
struct BlockCoding {
    planes: Vec<PlaneCoding>,
    /// The luma transform type, which chroma follows when luma codes any coefficient.
    luma_type: Av1TxType,
    /// `8 * sse` of the prediction alone, or `None` when skipping is not allowed (a lossless
    /// block whose prediction is not exact).
    skip_cost: Option<i64>,
    /// `8 * sse + lambda * bits8` of the coded residual, or `None` for a 64x64 block, which can
    /// only be coded skipped.
    coded_cost: Option<i64>,
    /// Whether any transform block of the coded residual carries a coefficient.
    any_coefficient: bool,
}

/// A partition search decision for one block position and size.
#[derive(Clone, Copy, Debug)]
struct Decision {
    split: bool,
    mv: [i32; 2],
    cost: i64,
}

/// Encodes one inter frame's tile against a reference picture.
pub(crate) struct InterFrameEncoder<'a> {
    source: Vec<&'a [u8]>,
    reference: &'a Picture,
    width: usize,
    height: usize,
    mi_cols: usize,
    mi_rows: usize,
    coded_w: usize,
    coded_h: usize,
    qindex: u8,
    dc_quant: i32,
    ac_quant: i32,
    /// The multiplier of `sse + lambda * bits` (see [`INTER_LAMBDA_DIVISOR`]).
    lambda: i64,
    /// The multiplier of the motion search's `sad + lambda * bits`.
    search_lambda: i64,
    sym: SymbolEncoder,
    above_level: [Vec<u8>; 3],
    above_dc: [Vec<u8>; 3],
    left_level: [Vec<u8>; 3],
    left_dc: [Vec<u8>; 3],
    grid: Vec<BlockInfo>,
    /// The reconstruction, the coded (MI-aligned) extent of each plane.
    recon: Vec<Vec<u8>>,
    mc: McContext,
    scratch: CoeffScratch,
    decisions: Vec<Option<Decision>>,
}

impl<'a> InterFrameEncoder<'a> {
    /// An encoder for the frame whose tightly packed source planes are `source` (luma, then U
    /// and V on a color stream), predicting from `reference` at `qindex` (`0` is lossless).
    pub(crate) fn new(source: Vec<&'a [u8]>, reference: &'a Picture, qindex: u8) -> Self {
        let (width, height) = (reference.width, reference.height);
        let mi_cols = 2 * width.div_ceil(8);
        let mi_rows = 2 * height.div_ceil(8);
        let coded_w = mi_cols * 4;
        let coded_h = mi_rows * 4;
        let ac_quant = get_ac_quant(qindex);
        let lambda = (i64::from(ac_quant) * i64::from(ac_quant) / INTER_LAMBDA_DIVISOR).max(1);
        let planes = source.len();
        let cols4 = |plane: usize| mi_cols >> usize::from(plane > 0);
        let rows4 = |plane: usize| mi_rows >> usize::from(plane > 0);
        let per_plane =
            |len: &dyn Fn(usize) -> usize| [vec![0; len(0)], vec![0; len(1)], vec![0; len(2)]];
        Self {
            source,
            reference,
            width,
            height,
            mi_cols,
            mi_rows,
            coded_w,
            coded_h,
            qindex,
            dc_quant: get_dc_quant(qindex),
            ac_quant,
            lambda,
            search_lambda: isqrt(lambda).max(1),
            sym: SymbolEncoder::new(),
            above_level: per_plane(&cols4),
            above_dc: per_plane(&cols4),
            left_level: per_plane(&rows4),
            left_dc: per_plane(&rows4),
            grid: vec![BlockInfo::default(); mi_cols * mi_rows],
            recon: (0..planes)
                .map(|plane| {
                    vec![
                        0;
                        (coded_w >> usize::from(plane > 0)) * (coded_h >> usize::from(plane > 0))
                    ]
                })
                .collect(),
            mc: McContext::new(),
            scratch: CoeffScratch::default(),
            decisions: vec![None; LEVELS * mi_cols * mi_rows],
        }
    }

    /// Codes the frame, returning the tile's bytes and the reconstructed picture the next inter
    /// frame predicts from.
    pub(crate) fn encode(mut self) -> (Vec<u8>, Picture) {
        let mut r = 0;
        while r < self.mi_rows {
            for plane in 0..self.source.len() {
                self.left_level[plane].fill(0);
                self.left_dc[plane].fill(0);
            }
            let mut c = 0;
            while c < self.mi_cols {
                self.encode_partition(r, c, 64);
                c += SB4;
            }
            r += SB4;
        }
        let picture = Picture::crop(self.width, self.height, &self.recon, self.coded_w);
        (self.sym.finish(), picture)
    }

    fn lossless(&self) -> bool {
        self.qindex == 0
    }

    fn fits(&self, r: usize, c: usize, bw: usize) -> bool {
        c * 4 + bw <= self.coded_w && r * 4 + bw <= self.coded_h
    }

    fn partition_ctx(&self, r: usize, c: usize, bsl: usize) -> usize {
        let above = r > 0 && usize::from(self.grid[(r - 1) * self.mi_cols + c].bsl) < bsl;
        let left = c > 0 && usize::from(self.grid[r * self.mi_cols + c - 1].bsl) < bsl;
        usize::from(left) * 2 + usize::from(above)
    }

    /// Codes the partition subtree rooted at MI position `(r, c)` for a `bw x bw` block, with
    /// the same partition syntax and frame-edge rules as the key-frame encoder.
    fn encode_partition(&mut self, r: usize, c: usize, bw: usize) {
        if r >= self.mi_rows || c >= self.mi_cols {
            return;
        }
        let num4x4 = bw / 4;
        let half = num4x4 >> 1;
        let has_rows = r + half < self.mi_rows;
        let has_cols = c + half < self.mi_cols;
        let bsl = num4x4.trailing_zeros() as usize;
        let split = if has_rows && has_cols {
            let chosen = self.decide_split(r, c, bw);
            let ctx = self.partition_ctx(r, c, bsl);
            // PARTITION_NONE is 0 and PARTITION_SPLIT is 3 in every partition alphabet.
            self.sym
                .encode_symbol(usize::from(chosen) * 3, partition_cdf(bsl, ctx));
            chosen
        } else if has_cols {
            let ctx = self.partition_ctx(r, c, bsl);
            self.sym
                .encode_symbol(1, &split_or_horz_cdf(partition_cdf(bsl, ctx)));
            true
        } else if has_rows {
            let ctx = self.partition_ctx(r, c, bsl);
            self.sym
                .encode_symbol(1, &split_or_vert_cdf(partition_cdf(bsl, ctx)));
            true
        } else {
            true
        };
        if !split {
            self.encode_block(r, c, bw);
            return;
        }
        let h = bw / 2;
        self.encode_partition(r, c, h);
        self.encode_partition(r, c + half, h);
        self.encode_partition(r + half, c, h);
        self.encode_partition(r + half, c + half, h);
    }

    fn decide_split(&mut self, r: usize, c: usize, bw: usize) -> bool {
        if !self.fits(r, c, bw) {
            return true;
        }
        if bw <= MIN_BLOCK {
            return false;
        }
        let hint = self.neighbor_mv(r, c);
        self.search(r, c, bw, hint);
        self.decisions[self.slot(r, c, bw)].is_some_and(|decision| decision.split)
    }

    fn slot(&self, r: usize, c: usize, bw: usize) -> usize {
        let level = (bw / MIN_BLOCK).trailing_zeros() as usize;
        (level * self.mi_rows + r) * self.mi_cols + c
    }

    /// The motion vector of the coded block to the left, or above, as the search's prediction
    /// for a block whose own stack it cannot know yet.
    fn neighbor_mv(&self, r: usize, c: usize) -> [i32; 2] {
        if c > 0 && self.grid[r * self.mi_cols + c - 1].written {
            self.grid[r * self.mi_cols + c - 1].mv
        } else if r > 0 && self.grid[(r - 1) * self.mi_cols + c].written {
            self.grid[(r - 1) * self.mi_cols + c].mv
        } else {
            [0, 0]
        }
    }

    /// The partition search: the cheaper of coding the `bw x bw` block at `(r, c)` whole and
    /// splitting it, memoized per position and size. `hint` is the motion vector the block's
    /// own is costed against.
    fn search(&mut self, r: usize, c: usize, bw: usize, hint: [i32; 2]) -> i64 {
        if r >= self.mi_rows || c >= self.mi_cols {
            return 0;
        }
        let slot = self.slot(r, c, bw);
        if let Some(decision) = self.decisions[slot] {
            return decision.cost;
        }
        let half = bw / 8;
        let h = bw / 2;
        let decision = if self.fits(r, c, bw) {
            let mv = self.motion_search(r, c, bw, hint);
            let coding = self.analyze(r, c, bw, mv, false);
            let whole = [coding.skip_cost, coding.coded_cost]
                .into_iter()
                .flatten()
                .min()
                .map_or(i64::MAX, |cost| {
                    cost + self.lambda * (mv_cost8(sub_mv(mv, hint)) + 4 * SYMBOL_BITS8)
                });
            let split = if bw > MIN_BLOCK {
                self.search(r, c, h, mv)
                    .saturating_add(self.search(r, c + half, h, mv))
                    .saturating_add(self.search(r + half, c, h, mv))
                    .saturating_add(self.search(r + half, c + half, h, mv))
                    .saturating_add(self.lambda * SPLIT_HEADER_BITS8)
            } else {
                i64::MAX
            };
            Decision {
                split: split < whole,
                mv,
                cost: whole.min(split),
            }
        } else {
            let cost = self
                .search(r, c, h, hint)
                .saturating_add(self.search(r, c + half, h, hint))
                .saturating_add(self.search(r + half, c, h, hint))
                .saturating_add(self.search(r + half, c + half, h, hint));
            Decision {
                split: true,
                mv: hint,
                cost,
            }
        };
        self.decisions[slot] = Some(decision);
        decision.cost
    }

    /// Edge-replicated source sample of `plane` at `(x, y)`.
    fn source_sample(&self, plane: usize, x: usize, y: usize) -> i32 {
        let (pw, ph) = plane_size(self.width, self.height, plane);
        i32::from(self.source[plane][y.min(ph - 1) * pw + x.min(pw - 1)])
    }

    /// The inter prediction (§7.11.3) of the `size x size` block of `plane` at `(x0, y0)` with
    /// motion vector `mv`, through the specification's eight-tap regular filter.
    fn predict(
        &mut self,
        plane: usize,
        x0: usize,
        y0: usize,
        size: usize,
        mv: [i32; 2],
    ) -> Vec<u8> {
        let reference = self.reference;
        let (pw, ph) = reference.plane_size(plane);
        // A luma vector is in 1/8 luma samples and positions are in 1/16 samples, so luma doubles
        // it; 4:2:0 chroma halves the doubled vector again (§7.11.3.3).
        let scale = if plane == 0 { 2 } else { 1 };
        let x = x0 as i32 * 16 + mv[1] * scale;
        let y = y0 as i32 * 16 + mv[0] * scale;
        let mut prediction = vec![0; size * size];
        self.mc.predict_single(
            RefPlane::new(&reference.planes[plane], pw, ph),
            x >> 4,
            y >> 4,
            size,
            size,
            (x & 15) as usize,
            (y & 15) as usize,
            InterpFilter::Regular,
            &mut prediction,
            size,
        );
        prediction
    }

    /// Sum of absolute luma differences of the `bw x bw` block at sample `(x0, y0)` against the
    /// reference displaced by the whole-sample vector `(dx, dy)`, stopping once it passes `limit`.
    fn sad_whole(&self, x0: usize, y0: usize, bw: usize, dx: i32, dy: i32, limit: i64) -> i64 {
        let reference = &self.reference.planes[0];
        let (rw, rh) = (self.width as i32, self.height as i32);
        let mut sad = 0i64;
        for row in 0..bw {
            let ry = (y0 as i32 + row as i32 + dy).clamp(0, rh - 1) as usize;
            let reference_row = &reference[ry * self.width..(ry + 1) * self.width];
            for column in 0..bw {
                let rx = (x0 as i32 + column as i32 + dx).clamp(0, rw - 1) as usize;
                let source = self.source_sample(0, x0 + column, y0 + row);
                sad += i64::from((source - i32::from(reference_row[rx])).abs());
            }
            if sad > limit {
                break;
            }
        }
        sad
    }

    /// [`Self::sad_whole`] over every `step`-th row and column only.
    #[allow(clippy::too_many_arguments)]
    fn sad_sampled(
        &self,
        x0: usize,
        y0: usize,
        bw: usize,
        dx: i32,
        dy: i32,
        step: usize,
        limit: i64,
    ) -> i64 {
        let reference = &self.reference.planes[0];
        let (rw, rh) = (self.width as i32, self.height as i32);
        let mut sad = 0i64;
        for row in (0..bw).step_by(step) {
            let ry = (y0 as i32 + row as i32 + dy).clamp(0, rh - 1) as usize;
            let reference_row = &reference[ry * self.width..(ry + 1) * self.width];
            for column in (0..bw).step_by(step) {
                let rx = (x0 as i32 + column as i32 + dx).clamp(0, rw - 1) as usize;
                let source = self.source_sample(0, x0 + column, y0 + row);
                sad += i64::from((source - i32::from(reference_row[rx])).abs());
            }
            if sad >= limit {
                break;
            }
        }
        sad
    }

    fn sad_prediction(&self, x0: usize, y0: usize, bw: usize, prediction: &[u8]) -> i64 {
        let mut sad = 0i64;
        for row in 0..bw {
            for column in 0..bw {
                let source = self.source_sample(0, x0 + column, y0 + row);
                sad += i64::from((source - i32::from(prediction[row * bw + column])).abs());
            }
        }
        sad
    }

    /// The luma motion search for the `bw x bw` block at `(r, c)`: whole-sample candidates from
    /// the zero vector, `hint` and the coded neighbors, refined by a shrinking diamond, then a
    /// half-sample and a quarter-sample refinement through the real interpolation filter. Costs
    /// are `8 * sad + search_lambda * bits8` with the vector costed against `hint`.
    fn motion_search(&mut self, r: usize, c: usize, bw: usize, hint: [i32; 2]) -> [i32; 2] {
        let (x0, y0) = (c * 4, r * 4);
        let (min_dx, max_dx) = (
            (-(x0 as i32) - bw as i32 - MV_MARGIN).max(-MAX_MV),
            (self.width as i32 - x0 as i32 + MV_MARGIN).min(MAX_MV),
        );
        let (min_dy, max_dy) = (
            (-(y0 as i32) - bw as i32 - MV_MARGIN).max(-MAX_MV),
            (self.height as i32 - y0 as i32 + MV_MARGIN).min(MAX_MV),
        );
        let lambda = self.search_lambda;
        let whole_cost = |encoder: &Self, dx: i32, dy: i32, limit: i64| -> i64 {
            let rate = lambda * mv_cost8(sub_mv([dy * 8, dx * 8], hint));
            if rate >= limit {
                return i64::MAX;
            }
            let sad = encoder.sad_whole(x0, y0, bw, dx, dy, (limit - rate) / 8 + 1);
            8 * sad + rate
        };

        let mut seeds = vec![[0, 0], hint];
        for (row, col) in [
            (r as isize, c as isize - 1),
            (r as isize - 1, c as isize),
            (r as isize - 1, (c + bw / 4) as isize),
        ] {
            if row >= 0
                && col >= 0
                && (row as usize) < self.mi_rows
                && (col as usize) < self.mi_cols
            {
                let info = self.grid[row as usize * self.mi_cols + col as usize];
                if info.written {
                    seeds.push(info.mv);
                }
            }
        }
        // A coarse exhaustive search over a window around the zero vector on a subsampled grid,
        // so periodic content cannot trap the diamond below in an aliased local minimum. Only
        // the larger blocks run it; smaller ones start from their parent's vector.
        if bw >= 32 {
            let range = if bw == 64 { 16 } else { 8 };
            let step = bw / 16;
            let mut coarse = (i64::MAX, (0, 0));
            for dy in (-range).max(min_dy)..=range.min(max_dy) {
                for dx in (-range).max(min_dx)..=range.min(max_dx) {
                    let sad = self.sad_sampled(x0, y0, bw, dx, dy, step, coarse.0);
                    if sad < coarse.0 {
                        coarse = (sad, (dx, dy));
                    }
                }
            }
            seeds.push([coarse.1.1 * 8, coarse.1.0 * 8]);
        }
        let mut best = (0, 0);
        let mut best_cost = i64::MAX;
        for seed in seeds {
            let (dx, dy) = (
                (seed[1] / 8).clamp(min_dx, max_dx),
                (seed[0] / 8).clamp(min_dy, max_dy),
            );
            let cost = whole_cost(self, dx, dy, best_cost);
            if cost < best_cost {
                best_cost = cost;
                best = (dx, dy);
            }
        }
        let mut step = 16;
        while step >= 1 {
            let mut moved = true;
            let mut rounds = 0;
            while moved && rounds < 16 {
                moved = false;
                rounds += 1;
                let center = best;
                for (sx, sy) in [(step, 0), (-step, 0), (0, step), (0, -step)] {
                    let (dx, dy) = (center.0 + sx, center.1 + sy);
                    if dx < min_dx || dx > max_dx || dy < min_dy || dy > max_dy {
                        continue;
                    }
                    let cost = whole_cost(self, dx, dy, best_cost);
                    if cost < best_cost {
                        best_cost = cost;
                        best = (dx, dy);
                        moved = true;
                    }
                }
            }
            step /= 2;
        }

        // Sub-sample refinement in 1/8 samples: half-sample steps, then quarter-sample steps.
        let mut best_mv = [best.1 * 8, best.0 * 8];
        for delta in [4, 2] {
            let center = best_mv;
            for (dr, dc) in [
                (-delta, -delta),
                (-delta, 0),
                (-delta, delta),
                (0, -delta),
                (0, delta),
                (delta, -delta),
                (delta, 0),
                (delta, delta),
            ] {
                let mv = [center[0] + dr, center[1] + dc];
                let rate = lambda * mv_cost8(sub_mv(mv, hint));
                if rate >= best_cost {
                    continue;
                }
                let prediction = self.predict(0, x0, y0, bw, mv);
                let cost = 8 * self.sad_prediction(x0, y0, bw, &prediction) + rate;
                if cost < best_cost {
                    best_cost = cost;
                    best_mv = mv;
                }
            }
        }
        best_mv
    }

    fn quantize(&self, coefficients: &[i32], size: usize) -> Vec<i32> {
        let denominator = i64::from(dq_denom(size));
        coefficients
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                let step = i64::from(if index == 0 {
                    self.dc_quant
                } else {
                    self.ac_quant
                });
                let level = (i64::from(value).abs() * denominator + step / 2) / step;
                let level = i32::try_from(level).unwrap_or(i32::MAX);
                if value < 0 { -level } else { level }
            })
            .collect()
    }

    /// Transforms and quantizes one `size x size` residual with `tx_type`, returning its levels,
    /// reconstructed residual and `8 * sse + lambda * bits8` cost, or the all-zero block when
    /// coding nothing is no more expensive.
    fn code_residual(
        &self,
        residual: &[i32],
        size: usize,
        tx_type: Av1TxType,
        scan: &[usize],
    ) -> (Vec<i32>, Vec<i16>, i64) {
        let energy: i64 = residual.iter().map(|&v| i64::from(v) * i64::from(v)).sum();
        let zero_cost = 8 * energy + self.lambda * 8 * ZERO_BLOCK_BITS;
        let levels = self.quantize(&forward_transform(residual, size, tx_type), size);
        if levels.iter().all(|&level| level == 0) {
            return (levels, vec![0; size * size], zero_cost);
        }
        let reconstructed = inverse_transform(&levels, size, tx_type, self.dc_quant, self.ac_quant);
        let distortion: i64 = residual
            .iter()
            .zip(&reconstructed)
            .map(|(&sample, &value)| {
                let error = i64::from(sample) - i64::from(value);
                error * error
            })
            .sum();
        let coded = 8 * distortion
            + self.lambda * 8 * estimate_rate(&levels, scan).max(MIN_CODED_BLOCK_BITS);
        if zero_cost <= coded {
            (vec![0; size * size], vec![0; size * size], zero_cost)
        } else {
            (levels, reconstructed, coded)
        }
    }

    /// Predicts the `bw x bw` block at `(r, c)` with `mv` in every plane and decides its residual,
    /// without touching any coding state. `search_types` also tries `IDTX` for luma.
    fn analyze(
        &mut self,
        r: usize,
        c: usize,
        bw: usize,
        mv: [i32; 2],
        search_types: bool,
    ) -> BlockCoding {
        let lossless = self.lossless();
        let mut planes = Vec::with_capacity(self.source.len());
        let mut skip_cost = Some(0i64);
        let mut coded_cost = (bw <= MAX_CODED_BLOCK || lossless).then_some(0i64);
        let mut any_coefficient = false;
        let mut luma_type = Av1TxType::DctDct;
        for plane in 0..self.source.len() {
            let sub = usize::from(plane > 0);
            let (x0, y0, width) = ((c * 4) >> sub, (r * 4) >> sub, bw >> sub);
            let prediction = self.predict(plane, x0, y0, width, mv);
            let residual: Vec<i32> = (0..width * width)
                .map(|index| {
                    let (row, column) = (index / width, index % width);
                    self.source_sample(plane, x0 + column, y0 + row) - i32::from(prediction[index])
                })
                .collect();
            let sse: i64 = residual.iter().map(|&v| i64::from(v) * i64::from(v)).sum();
            if lossless {
                if sse != 0 {
                    skip_cost = None;
                }
            } else if let Some(cost) = skip_cost.as_mut() {
                *cost += 8 * sse;
            }
            let tx_size = if lossless {
                4
            } else {
                width.min(MAX_CODED_BLOCK)
            };
            let mut blocks = Vec::new();
            if coded_cost.is_some() {
                for ty in (0..width).step_by(tx_size) {
                    for tx in (0..width).step_by(tx_size) {
                        let mut block_residual = vec![0i32; tx_size * tx_size];
                        for row in 0..tx_size {
                            for column in 0..tx_size {
                                block_residual[row * tx_size + column] =
                                    residual[(ty + row) * width + tx + column];
                            }
                        }
                        let (levels, reconstructed, cost) = if lossless {
                            let block: [i32; 16] = block_residual
                                .as_slice()
                                .try_into()
                                .expect("a lossless transform block is 4x4");
                            let levels = fwht4x4(&block).to_vec();
                            let rate = estimate_rate(&levels, &cdf::DEFAULT_SCAN_4X4);
                            let reconstructed: Vec<i16> =
                                block_residual.iter().map(|&v| v as i16).collect();
                            (levels, reconstructed, self.lambda * 8 * rate)
                        } else {
                            let scan = cdf::up_right_diagonal_scan(tx_size);
                            let types: &[Av1TxType] = if plane == 0 && search_types {
                                &[Av1TxType::DctDct, Av1TxType::Idtx]
                            } else if plane == 0 {
                                &[Av1TxType::DctDct]
                            } else {
                                &[luma_type]
                            };
                            let mut best: Option<(Vec<i32>, Vec<i16>, i64, Av1TxType)> = None;
                            for &tx_type in types {
                                let (levels, reconstructed, cost) =
                                    self.code_residual(&block_residual, tx_size, tx_type, &scan);
                                if best.as_ref().is_none_or(|best| cost < best.2) {
                                    best = Some((levels, reconstructed, cost, tx_type));
                                }
                            }
                            let (levels, reconstructed, cost, tx_type) =
                                best.expect("at least one transform type");
                            if plane == 0 {
                                luma_type = if levels.iter().any(|&level| level != 0) {
                                    tx_type
                                } else {
                                    // An all-zero luma block leaves `TxTypes` at `DCT_DCT`.
                                    Av1TxType::DctDct
                                };
                            }
                            (levels, reconstructed, cost)
                        };
                        any_coefficient |= levels.iter().any(|&level| level != 0);
                        if let Some(total) = coded_cost.as_mut() {
                            *total += cost;
                        }
                        blocks.push(TxBlock {
                            x: x0 + tx,
                            y: y0 + ty,
                            levels,
                            residual: reconstructed,
                        });
                    }
                }
            }
            planes.push(PlaneCoding {
                x0,
                y0,
                width,
                tx_size,
                prediction,
                blocks,
            });
        }
        BlockCoding {
            planes,
            luma_type,
            skip_cost,
            coded_cost,
            any_coefficient,
        }
    }

    /// Codes one `PARTITION_NONE` block: picks its mode against the real reference stack, then
    /// writes its mode info and residual and updates the reconstruction and every context.
    fn encode_block(&mut self, r: usize, c: usize, bw: usize) {
        let bw4 = bw / 4;
        let searched = self.decisions[self.slot(r, c, bw)].map_or_else(
            || {
                let hint = self.neighbor_mv(r, c);
                self.motion_search(r, c, bw, hint)
            },
            |decision| decision.mv,
        );
        let stack = find_mv_stack(
            &Grid {
                info: &self.grid,
                mi_cols: self.mi_cols,
                mi_rows: self.mi_rows,
            },
            r,
            c,
            bw4,
        );
        let skip_ctx = usize::from(r > 0 && self.grid[(r - 1) * self.mi_cols + c].skip)
            + usize::from(c > 0 && self.grid[r * self.mi_cols + c - 1].skip);

        // Candidates in the order a tie goes to them: the stack's own vectors first, since they
        // cost no motion vector bits.
        let mut candidates = vec![
            (Mode::Nearest, stack.mvs[0]),
            (Mode::Global, [0, 0]),
            (Mode::Near, stack.mvs[1]),
        ];
        let diff = sub_mv(searched, stack.mvs[0]);
        if diff.iter().all(|component| component.abs() < MAX_MV_DIFF) {
            candidates.push((Mode::New, searched));
        }
        let mut best: Option<(Mode, [i32; 2], BlockCoding, bool, i64)> = None;
        for (mode, mv) in candidates {
            if best.as_ref().is_some_and(|best| best.1 == mv) {
                continue;
            }
            let coding = self.analyze(r, c, bw, mv, true);
            let mode_bits = mode_cost8(&stack, mode, mv);
            let skip = coding
                .skip_cost
                .map(|cost| cost + self.lambda * cost8(&cdf::SKIP[skip_ctx], 1));
            let coded = coding
                .coded_cost
                .filter(|_| coding.any_coefficient)
                .map(|cost| cost + self.lambda * cost8(&cdf::SKIP[skip_ctx], 0));
            let (use_skip, cost) = match (skip, coded) {
                (Some(skip), Some(coded)) if coded < skip => (false, coded),
                (Some(skip), _) => (true, skip),
                (None, Some(coded)) => (false, coded),
                // A lossless block whose residual codes no coefficient is exact, so it can skip;
                // otherwise the coded cost is present.
                (None, None) => (false, coding.coded_cost.unwrap_or(i64::MAX / 2)),
            };
            let cost = cost.saturating_add(self.lambda * mode_bits);
            if best.as_ref().is_none_or(|best| cost < best.4) {
                best = Some((mode, mv, coding, use_skip, cost));
            }
        }
        let (mode, mv, coding, skip, _) = best.expect("at least one candidate mode");
        self.write_mode_info(r, c, &stack, skip_ctx, skip, mode, mv);

        // Reconstruct, and code the residual.
        let luma_type = coding.luma_type;
        for (plane, plane_coding) in coding.planes.iter().enumerate() {
            let stride = self.coded_w >> usize::from(plane > 0);
            let width = plane_coding.width;
            for row in 0..width {
                let start = (plane_coding.y0 + row) * stride + plane_coding.x0;
                self.recon[plane][start..start + width]
                    .copy_from_slice(&plane_coding.prediction[row * width..(row + 1) * width]);
            }
            if skip {
                self.reset_contexts(
                    plane,
                    plane_coding.x0 >> 2,
                    plane_coding.y0 >> 2,
                    width >> 2,
                );
                continue;
            }
            let size = plane_coding.tx_size;
            for block in &plane_coding.blocks {
                if !self.lossless() {
                    for row in 0..size {
                        let start = (block.y + row) * stride + block.x;
                        add_residual_row(
                            &block.residual[row * size..(row + 1) * size],
                            &mut self.recon[plane][start..start + size],
                        );
                    }
                } else {
                    for row in 0..size {
                        for column in 0..size {
                            let index = (block.y + row) * stride + block.x + column;
                            self.recon[plane][index] = (i32::from(self.recon[plane][index])
                                + i32::from(block.residual[row * size + column]))
                                as u8;
                        }
                    }
                }
                self.write_transform_block(plane, block, size, width, luma_type);
            }
        }

        let bsl = bw4.trailing_zeros() as u8;
        for row in r..(r + bw4).min(self.mi_rows) {
            for col in c..(c + bw4).min(self.mi_cols) {
                self.grid[row * self.mi_cols + col] = BlockInfo {
                    bsl,
                    skip,
                    newmv: mode == Mode::New,
                    mv,
                    written: true,
                };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_mode_info(
        &mut self,
        r: usize,
        c: usize,
        stack: &MvStack,
        skip_ctx: usize,
        skip: bool,
        mode: Mode,
        mv: [i32; 2],
    ) {
        // inter_frame_mode_info: skip, then (no segmentation, CDEF or delta-Q syntax) is_inter.
        // Every block of an inter frame is inter, so is_inter's context is always 0.
        self.sym
            .encode_symbol(usize::from(skip), &cdf::SKIP[skip_ctx]);
        self.sym.encode_symbol(1, &tables::IS_INTER[0]);
        // read_ref_frames: single_ref_p1 = 0, single_ref_p3 = 0, single_ref_p4 = 0 selects
        // LAST_FRAME. Each context compares neighbor reference counts in which every available
        // neighbor counts once for LAST_FRAME, so all three are 1 with no neighbor and 2 with any.
        let ref_ctx = if r > 0 || c > 0 { 2 } else { 1 };
        for p in [0, 2, 3] {
            self.sym.encode_symbol(0, &tables::SINGLE_REF[ref_ctx][p]);
        }
        for (symbol, cdf) in mode_symbols(stack, mode) {
            self.sym.encode_symbol(symbol, cdf);
        }
        if mode == Mode::New {
            write_mv(&mut self.sym, sub_mv(mv, stack.mvs[0]));
        }
    }

    fn write_transform_block(
        &mut self,
        plane: usize,
        block: &TxBlock,
        size: usize,
        block_width: usize,
        luma_type: Av1TxType,
    ) {
        let units = size / 4;
        let (x4, y4) = (block.x >> 2, block.y >> 2);
        let cols4 = self.above_level[plane].len();
        let rows4 = self.left_level[plane].len();
        let above_level = &self.above_level[plane][x4..(x4 + units).min(cols4)];
        let left_level = &self.left_level[plane][y4..(y4 + units).min(rows4)];
        let above_dc = &self.above_dc[plane][x4..(x4 + units).min(cols4)];
        let left_dc = &self.left_dc[plane][y4..(y4 + units).min(rows4)];
        let txb_ctx = if plane == 0 {
            luma_txb_ctx(above_level, left_level, block_width, size)
        } else {
            chroma_txb_ctx(
                above_level,
                above_dc,
                left_level,
                left_dc,
                block_width,
                size,
            )
        };
        let dc_ctx = dc_sign_ctx_of(above_dc, left_dc);
        let scan = if self.lossless() {
            cdf::DEFAULT_SCAN_4X4.to_vec()
        } else {
            cdf::up_right_diagonal_scan(size)
        };
        // read_tx_type: luma signals its type in TX_SET_INTER_3 ({IDTX, DCT_DCT}); chroma derives
        // its type from luma's, and a lossless block has no type syntax.
        let tx_type_symbol = (plane == 0 && !self.lossless()).then(|| {
            let set = cdf::get_tx_set(size, true, true);
            let symbol = usize::from(luma_type == Av1TxType::DctDct);
            (
                symbol,
                cdf::tx_type_cdf(set, size, 0).expect("TX_SET_INTER_3 codes a type"),
            )
        });
        let written = write_coefficients(
            &mut self.sym,
            &mut self.scratch,
            CoefficientBlock {
                qindex: self.qindex,
                plane_type: usize::from(plane > 0),
                size,
                quant: &block.levels,
                scan: &scan,
                txb_ctx,
                dc_ctx,
                tx_type_symbol,
            },
            true,
        );
        let (cul, dc) = written.unwrap_or((0, 0));
        self.set_contexts(plane, x4, y4, units, cul, dc);
    }

    fn set_contexts(&mut self, plane: usize, x4: usize, y4: usize, units: usize, cul: u8, dc: u8) {
        let cols4 = self.above_level[plane].len();
        let rows4 = self.left_level[plane].len();
        for column in x4..(x4 + units).min(cols4) {
            self.above_level[plane][column] = cul;
            self.above_dc[plane][column] = dc;
        }
        for row in y4..(y4 + units).min(rows4) {
            self.left_level[plane][row] = cul;
            self.left_dc[plane][row] = dc;
        }
    }

    /// `reset_block_context` for one plane of a skipped block.
    fn reset_contexts(&mut self, plane: usize, x4: usize, y4: usize, units: usize) {
        self.set_contexts(plane, x4, y4, units.max(1), 0, 0);
    }
}

/// The largest motion vector difference component `read_mv_component` can code (`MV_CLASS_10`).
const MAX_MV_DIFF: i32 = 1 << 14;

fn sub_mv(a: [i32; 2], b: [i32; 2]) -> [i32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn isqrt(value: i64) -> i64 {
    let mut root = (value as f64).sqrt() as i64;
    while root * root > value {
        root -= 1;
    }
    while (root + 1) * (root + 1) <= value {
        root += 1;
    }
    root
}

/// The cost of coding `symbol` against `cdf`, in eighth bits, from an integer `log2`.
fn cost8(cdf: &[u16], symbol: usize) -> i64 {
    let high = u32::from(cdf[symbol]);
    let low = if symbol == 0 {
        0
    } else {
        u32::from(cdf[symbol - 1])
    };
    let probability = (high - low).max(1);
    let msb = 31 - probability.leading_zeros();
    // `8 * log2(p)`, linear between powers of two.
    let fraction = ((probability << 3) >> msb) & 7;
    8 * 15 - (8 * i64::from(msb) + i64::from(fraction))
}

/// The symbols that signal `mode` (§5.11.23 `inter_block_mode_info`), in coding order: the
/// `new_mv` / `zero_mv` / `ref_mv` cascade and the `drl_mode` that selects reference stack entry
/// 0 for `NEWMV` and entry 1 for `NEARMV`.
fn mode_symbols(stack: &MvStack, mode: Mode) -> Vec<(usize, &'static [u16])> {
    let new_mv = &tables::NEW_MV[stack.new_mv_ctx][..];
    let zero_mv = &tables::ZERO_MV[stack.zero_mv_ctx][..];
    let ref_mv = &tables::REF_MV[stack.ref_mv_ctx][..];
    match mode {
        Mode::New => {
            let mut symbols = vec![(0, new_mv)];
            if stack.num_found > 1 {
                symbols.push((0, &tables::DRL_MODE[stack.drl_ctx[0]][..]));
            }
            symbols
        }
        Mode::Global => vec![(1, new_mv), (0, zero_mv)],
        Mode::Nearest => vec![(1, new_mv), (1, zero_mv), (0, ref_mv)],
        Mode::Near => {
            let mut symbols = vec![(1, new_mv), (1, zero_mv), (1, ref_mv)];
            if stack.num_found > 2 {
                symbols.push((0, &tables::DRL_MODE[stack.drl_ctx[1]][..]));
            }
            symbols
        }
    }
}

/// What signaling `mode` with motion vector `mv` costs, in eighth bits.
fn mode_cost8(stack: &MvStack, mode: Mode, mv: [i32; 2]) -> i64 {
    let symbols: i64 = mode_symbols(stack, mode)
        .into_iter()
        .map(|(symbol, cdf)| cost8(cdf, symbol))
        .sum();
    let vector = if mode == Mode::New {
        mv_cost8(sub_mv(mv, stack.mvs[0]))
    } else {
        0
    };
    symbols + vector
}

/// One nonzero motion vector difference component, as `read_mv_component` reads it with
/// `allow_high_precision_mv = 0` (so `mv_class0_hp` / `mv_hp` are implied 1).
struct MvComponent {
    negative: bool,
    class: usize,
    /// `mv_class0_bit` for class 0, otherwise the `mv_bit` integer bits.
    integer: u32,
    fraction: usize,
}

fn mv_component(value: i32) -> MvComponent {
    debug_assert!(value != 0 && value % 2 == 0);
    let offset = value.unsigned_abs() - 1;
    let class = if offset < 16 {
        0
    } else {
        (31 - offset.leading_zeros()) as usize - 3
    };
    let within = if class == 0 {
        offset
    } else {
        offset - (1 << (class + 3))
    };
    MvComponent {
        negative: value < 0,
        class,
        integer: within >> 3,
        fraction: ((within >> 1) & 3) as usize,
    }
}

fn mv_symbols(diff: [i32; 2]) -> Vec<(usize, &'static [u16])> {
    let joint = usize::from(diff[0] != 0) * 2 + usize::from(diff[1] != 0);
    let mut symbols = vec![(joint, &tables::MV_JOINT[..])];
    for &value in &diff {
        if value == 0 {
            continue;
        }
        let component = mv_component(value);
        symbols.push((usize::from(component.negative), &tables::MV_SIGN[..]));
        symbols.push((component.class, &tables::MV_CLASS[..]));
        if component.class == 0 {
            symbols.push((component.integer as usize, &tables::MV_CLASS0_BIT[..]));
            symbols.push((
                component.fraction,
                &tables::MV_CLASS0_FR[component.integer as usize][..],
            ));
        } else {
            for bit in 0..component.class {
                symbols.push((
                    ((component.integer >> bit) & 1) as usize,
                    &tables::MV_BIT[bit][..],
                ));
            }
            symbols.push((component.fraction, &tables::MV_FR[..]));
        }
    }
    symbols
}

/// `read_mv` (§5.11.32) for a motion vector difference in 1/8 samples, both components even.
fn write_mv(sym: &mut SymbolEncoder, diff: [i32; 2]) {
    for (symbol, cdf) in mv_symbols(diff) {
        sym.encode_symbol(symbol, cdf);
    }
}

/// What [`write_mv`] would spend on `diff`, in eighth bits; a difference no class can code costs
/// effectively infinitely much.
fn mv_cost8(diff: [i32; 2]) -> i64 {
    if diff.iter().any(|component| component.abs() >= MAX_MV_DIFF) {
        return i64::MAX / 4;
    }
    mv_symbols(diff)
        .into_iter()
        .map(|(symbol, cdf)| cost8(cdf, symbol))
        .sum()
}

/// `getTXBSkipCtx` (§8.3.2) for luma over a square transform in a square block.
fn luma_txb_ctx(above: &[u8], left: &[u8], block_width: usize, tx_width: usize) -> usize {
    if tx_width >= block_width {
        return 0;
    }
    let top = above.iter().copied().max().map_or(0, i32::from);
    let left = left.iter().copied().max().map_or(0, i32::from);
    if top == 0 && left == 0 {
        1
    } else if top == 0 || left == 0 {
        2 + usize::from(top.max(left) > 3)
    } else if top.max(left) <= 3 {
        4
    } else if top.min(left) <= 3 {
        5
    } else {
        6
    }
}

/// `getTXBSkipCtx` (§8.3.2) for a chroma plane.
fn chroma_txb_ctx(
    above_level: &[u8],
    above_dc: &[u8],
    left_level: &[u8],
    left_dc: &[u8],
    block_width: usize,
    tx_width: usize,
) -> usize {
    let above = above_level.iter().zip(above_dc).any(|(&l, &d)| l | d != 0);
    let left = left_level.iter().zip(left_dc).any(|(&l, &d)| l | d != 0);
    let mut ctx = 7 + usize::from(above) + usize::from(left);
    if block_width > tx_width {
        ctx += 3;
    }
    ctx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn motion_vector_components_decompose_as_read_mv_component_reads_them() {
        // mag = ((class0_bit << 3) | (fr << 1) | 1) + 1 for class 0.
        let c = mv_component(2);
        assert_eq!(
            (c.class, c.integer, c.fraction, c.negative),
            (0, 0, 0, false)
        );
        let c = mv_component(-16);
        assert_eq!(
            (c.class, c.integer, c.fraction, c.negative),
            (0, 1, 3, true)
        );
        // mag = (2 << (class + 2)) + ((d << 3) | (fr << 1) | 1) + 1 above class 0.
        for value in (2..4000).step_by(2) {
            let c = mv_component(value);
            let base = if c.class == 0 { 0 } else { 2 << (c.class + 2) };
            let magnitude = base + ((c.integer << 3) | ((c.fraction as u32) << 1) | 1) + 1;
            assert_eq!(magnitude, value as u32, "{value}");
            assert!(c.class == 0 || c.integer < (1 << c.class));
            assert!(c.class == 0 || c.integer < 1 << 10);
        }
    }

    #[test]
    fn symbol_costs_follow_the_probabilities() {
        // A symbol with probability one half costs one bit; rarer symbols cost more.
        assert_eq!(cost8(&[16384, 32768], 0), 8);
        assert!(cost8(&tables::IS_INTER[0], 0) > cost8(&tables::IS_INTER[0], 1));
    }
}
