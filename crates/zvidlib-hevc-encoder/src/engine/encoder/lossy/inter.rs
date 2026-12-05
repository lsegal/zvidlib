//! Inter prediction for the residual writer's P pictures.
//!
//! A P picture codes every CTB as one 16x16 coding unit, as the I picture
//! does, but each coding unit may be a skip CU, an inter CU split
//! `PART_2Nx2N`, `PART_2NxN` or `PART_Nx2N`, or the intra CU the I picture
//! writer codes. Every inter prediction unit uses the one reference picture
//! the slice's short-term reference picture set names: the previous picture,
//! as a decoder holds it after the in-loop filters.
//!
//! ## Why the decoder's own motion derivation is used
//!
//! A prediction unit does not carry its motion vector, only the syntax a
//! decoder rebuilds it from: a `merge_idx` into the §8.5.3.2.2 merge list, or
//! an `mvp_l0_flag` into the §8.5.3.2.6 AMVP list plus a difference. Both
//! lists come from the motion of neighboring prediction units, with
//! availability, pruning and partition-exclusion rules a reimplementation
//! could get subtly wrong. So the candidates are read from
//! [`crate::engine::pu_mv::resolve_pu_motion`], the function the decoder
//! resolves every prediction unit with, over a [`MotionField`] this module
//! builds the way the decoder builds its own. The prediction samples come
//! from [`predict_inter_pu`], the decoder's §8.5.3.3 interpolation. What the
//! encoder reconstructs is therefore what a decoder reconstructs, by
//! construction rather than by matching two implementations.
//!
//! ## The motion search
//!
//! Integer motion is searched on luma SAD around the AMVP predictors, the
//! merge candidates and the zero vector, with a shrinking square pattern
//! (steps 8, 4, 2, 1), and then refined to half and quarter samples on SATD
//! of the exact interpolated prediction. Each candidate is charged for the
//! motion-vector difference it would code against the cheaper of the two
//! AMVP predictors. The integer stage reads a padded copy of the reference so
//! it can index blocks that overhang the picture, which is the same edge
//! replication §8.5.3.3.3.1 applies.

use crate::engine::binarization::PartMode;
use crate::engine::ctx_init::SliceContexts;
use crate::engine::encoder::bitwriter::BitWriter;
use crate::engine::encoder::cabac::CabacEncoder;
use crate::engine::encoder::rdcost::{sad, satd};
use crate::engine::encoder::recon::ReconstructedPicture;
use crate::engine::inter_pred::{
    InterPredGeometry, InterPrediction, ListPrediction, RefPlane, interp_luma_block,
    predict_inter_pu,
};
use crate::engine::motion::{MotionCell, MotionField, Mv, derive_chroma_mv};
use crate::engine::pu_mv::{
    PartMode as PuPartMode, PuGeometry, PuMotion, PuMvContext, pu_partitions, resolve_pu_motion,
};
use crate::engine::slice_data::PredictionUnit;

/// `MaxNumMergeCand`, signaled as `five_minus_max_num_merge_cand == 0`.
pub(super) const MAX_NUM_MERGE_CAND: usize = 5;
/// `CtbSizeY`, which is also the coding-unit size.
const CTB: usize = 16;
/// The furthest the integer search moves a block, in luma samples.
const SEARCH_RANGE: i32 = 64;
/// The padding around the integer-search copy of the reference: enough for a
/// block displaced by the whole search range past either edge.
const PAD: usize = SEARCH_RANGE as usize + CTB;
/// The shift and rounding offset of the §8.5.3.3.4.2 uni-prediction path at
/// 8-bit depth (`shift1 = 14 - bitDepth`).
const UNI_SHIFT: i32 = 6;

/// The reference picture one P picture predicts from, in the forms the search
/// and the decoder's interpolation read it in.
pub(crate) struct InterReference {
    width: usize,
    height: usize,
    luma: Vec<i32>,
    cb: Vec<i32>,
    cr: Vec<i32>,
    /// Luma with `PAD` replicated samples on every side.
    padded: Vec<u8>,
    stride: usize,
    /// `PicOrderCntVal` of the picture being coded.
    poc: i32,
    /// `PicOrderCntVal` of the reference picture.
    ref_poc: i32,
}

impl InterReference {
    /// Wrap `reference`, the previous picture after the in-loop filters, for
    /// the picture at `poc`, whose reference picture set names it at
    /// `ref_poc`.
    pub(crate) fn new(reference: &ReconstructedPicture, poc: i32, ref_poc: i32) -> Self {
        let (width, height) = (reference.width, reference.height);
        let widen = |plane: &[u8]| plane.iter().map(|&v| i32::from(v)).collect::<Vec<i32>>();
        let stride = width + 2 * PAD;
        let mut padded = vec![0u8; stride * (height + 2 * PAD)];
        for (row, line) in padded.chunks_exact_mut(stride).enumerate() {
            let sy = row.saturating_sub(PAD).min(height - 1);
            let src = &reference.y[sy * width..(sy + 1) * width];
            line[..PAD].fill(src[0]);
            line[PAD..PAD + width].copy_from_slice(src);
            line[PAD + width..].fill(src[width - 1]);
        }
        Self {
            width,
            height,
            luma: widen(&reference.y),
            cb: widen(&reference.cb),
            cr: widen(&reference.cr),
            padded,
            stride,
            poc,
            ref_poc,
        }
    }

    /// `PicOrderCntVal` of the reference picture, the identity the
    /// [`MotionField`] stores for every inter block.
    pub(crate) fn ref_poc(&self) -> i32 {
        self.ref_poc
    }

    fn planes(&self) -> (RefPlane<'_>, RefPlane<'_>, RefPlane<'_>) {
        let (cw, ch) = (self.width / 2, self.height / 2);
        (
            RefPlane::new(&self.luma, self.width, self.height).expect("reference luma"),
            RefPlane::new(&self.cb, cw, ch).expect("reference Cb"),
            RefPlane::new(&self.cr, cw, ch).expect("reference Cr"),
        )
    }

    /// The decoder's §8.5.3.3 prediction of one block from motion `mv`.
    pub(super) fn predict(
        &self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        mv: Mv,
    ) -> InterPrediction {
        let (luma, cb, cr) = self.planes();
        let l0 = ListPrediction {
            pred_flag: true,
            luma,
            cb: Some(cb),
            cr: Some(cr),
            mv_l: mv,
            mv_c: derive_chroma_mv(mv, 2, 2),
        };
        let l1 = ListPrediction {
            pred_flag: false,
            mv_l: [0, 0],
            mv_c: [0, 0],
            ..l0
        };
        predict_inter_pu(
            &l0,
            &l1,
            &InterPredGeometry {
                x_pb: x as i32,
                y_pb: y as i32,
                n_pb_w: w,
                n_pb_h: h,
                chroma_array_type: 1,
                bit_depth_luma: 8,
                bit_depth_chroma: 8,
            },
        )
        .expect("encoder-sized prediction block")
    }

    /// Luma prediction only, as 8-bit samples, for the sub-sample search.
    fn predict_luma(&self, x: usize, y: usize, w: usize, h: usize, mv: Mv) -> Vec<u8> {
        let (luma, _, _) = self.planes();
        let samples = interp_luma_block(
            &luma,
            x as i32 + (mv[0] >> 2),
            y as i32 + (mv[1] >> 2),
            mv[0] & 3,
            mv[1] & 3,
            w,
            h,
            8,
        )
        .expect("encoder-sized prediction block");
        let offset = 1 << (UNI_SHIFT - 1);
        samples
            .iter()
            .map(|&v| ((v + offset) >> UNI_SHIFT).clamp(0, 255) as u8)
            .collect()
    }

    /// Luma SAD of the block at integer displacement `(dx, dy)`, read from
    /// the padded copy. The displacement must keep the block inside it.
    fn integer_sad(&self, src: &[u8], src_stride: usize, rect: Rect, dx: i32, dy: i32) -> u32 {
        let px = (rect.x as i32 + dx + PAD as i32) as usize;
        let py = (rect.y as i32 + dy + PAD as i32) as usize;
        sad(
            src,
            src_stride,
            &self.padded[py * self.stride + px..],
            self.stride,
            rect.w,
            rect.h,
        )
    }

    /// Clamp an integer displacement so the block stays within the padding.
    fn clamp_integer(&self, rect: Rect, d: [i32; 2]) -> [i32; 2] {
        let lo_x = -(rect.x as i32) - PAD as i32;
        let hi_x = (self.width - rect.x - rect.w + PAD) as i32;
        let lo_y = -(rect.y as i32) - PAD as i32;
        let hi_y = (self.height - rect.y - rect.h + PAD) as i32;
        [
            d[0].clamp(lo_x.max(-SEARCH_RANGE * 2), hi_x.min(SEARCH_RANGE * 2)),
            d[1].clamp(lo_y.max(-SEARCH_RANGE * 2), hi_y.min(SEARCH_RANGE * 2)),
        ]
    }
}

/// A prediction block, in luma samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

/// How one prediction unit's motion is signaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PuSyntax {
    /// `merge_flag == 1` (or a skip CU) with this `merge_idx`.
    Merge(u8),
    /// AMVP: `mvp_l0_flag` and the motion-vector difference.
    Amvp { mvp_flag: u8, mvd: Mv },
}

/// One inter coding unit's committed decisions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct InterCu {
    /// `cu_skip_flag`.
    pub skip: bool,
    /// `PartMode`: `PART_2Nx2N`, `PART_2NxN` or `PART_Nx2N`.
    pub part_mode: PartMode,
    /// The prediction units' syntax, in `partIdx` order.
    pub pus: Vec<PuSyntax>,
    /// The motion each prediction unit resolves to, in quarter samples.
    pub motion: Vec<Mv>,
}

impl InterCu {
    /// Whether §7.3.8.5 codes `rqt_root_cbf` for this coding unit; when it
    /// does not, it is inferred 1.
    pub fn codes_rqt_root_cbf(&self) -> bool {
        !(self.part_mode == PartMode::Part2Nx2N && matches!(self.pus[0], PuSyntax::Merge(_)))
    }
}

fn pu_part_mode(part_mode: PartMode) -> PuPartMode {
    PuPartMode::from(part_mode)
}

/// The motion state of the P picture being coded: its [`MotionField`] and the
/// per-CTB modes the §6.4.2 availability and `cu_skip_flag` contexts read.
pub(super) struct InterPicture<'a> {
    pub reference: &'a InterReference,
    pub field: MotionField,
    ctbs_x: usize,
    intra: Vec<bool>,
}

impl<'a> InterPicture<'a> {
    pub fn new(reference: &'a InterReference) -> Self {
        let ctbs_x = reference.width / CTB;
        let total = ctbs_x * (reference.height / CTB);
        Self {
            reference,
            field: MotionField::new(reference.width, reference.height),
            ctbs_x,
            intra: vec![true; total],
        }
    }

    /// §6.4.2 for this writer's geometry: one 16x16 coding unit per CTB,
    /// CTBs in raster order, one slice and no tiles. A location inside the
    /// current coding block is available (the decoder resolves the earlier
    /// prediction unit there); one outside it is available when its CTB was
    /// coded earlier and is not intra.
    fn available(&self, addr: usize, x_nb: i32, y_nb: i32) -> bool {
        let r = self.reference;
        if x_nb < 0 || y_nb < 0 || x_nb as usize >= r.width || y_nb as usize >= r.height {
            return false;
        }
        let (x, y) = (x_nb as usize, y_nb as usize);
        let nb = (y / CTB) * self.ctbs_x + x / CTB;
        if nb == addr {
            return true;
        }
        nb < addr && !self.intra[nb]
    }

    fn resolve(
        &self,
        addr: usize,
        part_mode: PartMode,
        part_idx: usize,
        pu: &PredictionUnit,
    ) -> Mv {
        let x0 = (addr % self.ctbs_x) * CTB;
        let y0 = (addr / self.ctbs_x) * CTB;
        let pm = pu_part_mode(part_mode);
        let rect = pu_partitions(x0, y0, CTB, pm)[part_idx];
        let geom = PuGeometry {
            x_cb: x0,
            y_cb: y0,
            n_cb_s: CTB,
            x_pb: rect.x_pb,
            y_pb: rect.y_pb,
            n_pb_w: rect.n_pb_w,
            n_pb_h: rect.n_pb_h,
            part_mode: pm,
            part_idx: part_idx as u32,
        };
        let r = self.reference;
        let ref_poc = |_: usize, _: i32| r.ref_poc;
        let no = |_: usize, _: i32| false;
        let yes = |_: usize, _: i32| true;
        let no_col = |_: i32| false;
        let ctx = PuMvContext {
            curr_poc: r.poc,
            slice_is_b: false,
            ctb_log2_size_y: 4,
            pic_width_luma: r.width as u32,
            pic_height_luma: r.height as u32,
            max_num_merge_cand: MAX_NUM_MERGE_CAND,
            num_ref_idx_l0_active: 1,
            num_ref_idx_l1_active: 1,
            log2_par_mrg_level: 2,
            temporal_mvp_enabled: false,
            collocated_from_l0_flag: true,
            col_poc: 0,
            no_backward_pred: true,
            ref_poc: &ref_poc,
            ref_long_term: &no,
            ref_short_term: &yes,
            col_field: None,
            col_ref_long_term: &no_col,
            use_integer_mv: false,
            two_versions_curr_pic: false,
            is_curr_pic: &no,
        };
        let available = |x: i32, y: i32| self.available(addr, x, y);
        let motion: PuMotion = resolve_pu_motion(&self.field, &geom, pu, &ctx, &available);
        debug_assert!(motion.pred_flag_l0 && !motion.pred_flag_l1);
        motion.mv_l0
    }

    /// The motion `merge_idx` resolves to for one prediction unit.
    pub fn merge_candidate(
        &self,
        addr: usize,
        part_mode: PartMode,
        part_idx: usize,
        idx: u8,
    ) -> Mv {
        let pu = PredictionUnit {
            merge_flag: true,
            merge_idx: Some(idx),
            inter_pred_idc: None,
            ref_idx_l0: None,
            mvd_l0: None,
            mvp_l0_flag: None,
            ref_idx_l1: None,
            mvd_l1: None,
            mvp_l1_flag: None,
        };
        self.resolve(addr, part_mode, part_idx, &pu)
    }

    /// The two AMVP predictors of one prediction unit.
    pub fn amvp_candidates(&self, addr: usize, part_mode: PartMode, part_idx: usize) -> [Mv; 2] {
        let zero = crate::engine::binarization::MvdComponent {
            greater0_flag: 0,
            greater1_flag: None,
            minus2: None,
            sign_flag: None,
            value: 0,
        };
        let pu = |flag: u8| PredictionUnit {
            merge_flag: false,
            merge_idx: None,
            inter_pred_idc: None,
            ref_idx_l0: Some(0),
            mvd_l0: Some([zero, zero]),
            mvp_l0_flag: Some(flag),
            ref_idx_l1: None,
            mvd_l1: None,
            mvp_l1_flag: None,
        };
        [
            self.resolve(addr, part_mode, part_idx, &pu(0)),
            self.resolve(addr, part_mode, part_idx, &pu(1)),
        ]
    }

    fn inter_cell(&self, mv: Mv) -> MotionCell {
        PuMotion {
            pred_flag_l0: true,
            pred_flag_l1: false,
            ref_idx_l0: 0,
            ref_idx_l1: -1,
            mv_l0: mv,
            mv_l1: [0, 0],
        }
        .to_cell(self.reference.ref_poc, i32::MIN)
    }

    /// Store one prediction unit's motion where the next prediction unit's
    /// candidates read it (eqs 8-80..8-85).
    pub fn store_pu(&mut self, rect: Rect, mv: Mv) {
        let cell = self.inter_cell(mv);
        self.field.fill_rect(rect.x, rect.y, rect.w, rect.h, cell);
    }

    /// Commit a CTB's coding unit as inter, with the luma transform block
    /// marked for §8.7.2.4 when it carries levels.
    pub fn commit_inter(&mut self, addr: usize, cu: &InterCu, luma_cbf: bool) {
        let (x0, y0) = self.origin(addr);
        for (rect, &mv) in partitions(x0, y0, cu.part_mode).iter().zip(&cu.motion) {
            self.store_pu(*rect, mv);
        }
        if luma_cbf {
            self.field.mark_nonzero_coeff(x0, y0, CTB, CTB);
        }
        self.intra[addr] = false;
    }

    /// Commit a CTB's coding unit as intra.
    pub fn commit_intra(&mut self, addr: usize, luma_cbf: bool) {
        let (x0, y0) = self.origin(addr);
        let cell = MotionCell {
            is_intra: true,
            ref_poc_l0: i32::MIN,
            ref_poc_l1: i32::MIN,
            ..MotionCell::default()
        };
        self.field.fill_rect(x0, y0, CTB, CTB, cell);
        if luma_cbf {
            self.field.mark_nonzero_coeff(x0, y0, CTB, CTB);
        }
        self.intra[addr] = true;
    }

    fn origin(&self, addr: usize) -> (usize, usize) {
        ((addr % self.ctbs_x) * CTB, (addr / self.ctbs_x) * CTB)
    }
}

/// The prediction blocks of a 16x16 coding unit at `(x0, y0)`.
pub(super) fn partitions(x0: usize, y0: usize, part_mode: PartMode) -> Vec<Rect> {
    pu_partitions(x0, y0, CTB, pu_part_mode(part_mode))
        .into_iter()
        .map(|r| Rect {
            x: r.x_pb,
            y: r.y_pb,
            w: r.n_pb_w,
            h: r.n_pb_h,
        })
        .collect()
}

/// Bins of one §7.3.8.9 `mvd_coding( )` component.
fn mvd_component_bins(v: i32) -> u32 {
    let a = v.unsigned_abs();
    match a {
        0 => 1,
        1 => 3,
        _ => 3 + eg1_bins(a - 2),
    }
}

/// Bins of an order-1 Exp-Golomb (§9.3.3.3) value.
fn eg1_bins(mut v: u32) -> u32 {
    let mut k = 1;
    let mut bins = 0;
    while v >= (1 << k) {
        v -= 1 << k;
        k += 1;
        bins += 1;
    }
    bins + 1 + k
}

/// Bins of a whole motion-vector difference.
pub(super) fn mvd_bins(mvd: Mv) -> u32 {
    mvd_component_bins(mvd[0]) + mvd_component_bins(mvd[1])
}

/// Bins of `merge_idx` (TR, `cMax = MaxNumMergeCand - 1`).
pub(super) fn merge_idx_bins(idx: u8) -> u32 {
    let c_max = MAX_NUM_MERGE_CAND as u32 - 1;
    (u32::from(idx) + 1).min(c_max)
}

/// The bins one prediction unit's motion signaling costs, `merge_flag`
/// included.
pub(super) fn pu_bins(pu: PuSyntax) -> u32 {
    match pu {
        PuSyntax::Merge(idx) => 1 + merge_idx_bins(idx),
        PuSyntax::Amvp { mvd, .. } => 2 + mvd_bins(mvd),
    }
}

/// The bins `part_mode` costs for an inter 16x16 coding unit at
/// `MinCbSizeY` with AMP off.
pub(super) fn part_mode_bins(part_mode: PartMode) -> u32 {
    match part_mode {
        PartMode::Part2Nx2N => 1,
        PartMode::Part2NxN => 2,
        _ => 3,
    }
}

/// Search one prediction unit and return its cheapest signaling with the
/// motion it resolves to. `lambda_satd_q8` is the SATD-domain multiplier.
#[allow(clippy::too_many_arguments)]
pub(super) fn search_pu(
    pic: &InterPicture<'_>,
    src_y: &[u8],
    addr: usize,
    part_mode: PartMode,
    part_idx: usize,
    rect: Rect,
    lambda_satd_q8: u32,
) -> (PuSyntax, Mv) {
    let reference = pic.reference;
    let stride = reference.width;
    let src = &src_y[rect.y * stride + rect.x..];
    let lambda = u64::from(lambda_satd_q8);
    let rate = |bins: u32| u64::from(bins) * lambda / 256;
    let satd_of = |mv: Mv| {
        let pred = reference.predict_luma(rect.x, rect.y, rect.w, rect.h, mv);
        u64::from(satd(src, stride, &pred, rect.w, rect.w, rect.h))
    };

    let mvps = pic.amvp_candidates(addr, part_mode, part_idx);
    let amvp_bins = |mv: Mv| -> (u8, u32) {
        let costs = mvps.map(|p| mvd_bins([mv[0] - p[0], mv[1] - p[1]]));
        if costs[1] < costs[0] {
            (1, costs[1])
        } else {
            (0, costs[0])
        }
    };

    let merges: Vec<Mv> = (0..MAX_NUM_MERGE_CAND as u8)
        .map(|idx| pic.merge_candidate(addr, part_mode, part_idx, idx))
        .collect();

    // ---- integer search ----
    let int_cost = |d: [i32; 2]| -> u64 {
        u64::from(reference.integer_sad(src, stride, rect, d[0], d[1]))
            + rate(amvp_bins([d[0] * 4, d[1] * 4]).1)
    };
    let round = |mv: Mv| [(mv[0] + 2) >> 2, (mv[1] + 2) >> 2];
    let mut best = [0, 0];
    let mut best_cost = int_cost(best);
    for start in mvps.iter().chain(merges.iter()) {
        let d = reference.clamp_integer(rect, round(*start));
        let cost = int_cost(d);
        if cost < best_cost {
            best = d;
            best_cost = cost;
        }
    }
    for step in [8, 4, 2, 1] {
        loop {
            let center = best;
            for (sx, sy) in [
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ] {
                let d =
                    reference.clamp_integer(rect, [center[0] + sx * step, center[1] + sy * step]);
                let cost = int_cost(d);
                if cost < best_cost {
                    best = d;
                    best_cost = cost;
                }
            }
            if best == center {
                break;
            }
        }
    }

    // ---- half- and quarter-sample refinement ----
    let full_cost = |mv: Mv| satd_of(mv) + rate(amvp_bins(mv).1);
    let mut mv = [best[0] * 4, best[1] * 4];
    let mut cost = full_cost(mv);
    for step in [2, 1] {
        let center = mv;
        for (sx, sy) in [
            (-1, -1),
            (0, -1),
            (1, -1),
            (-1, 0),
            (1, 0),
            (-1, 1),
            (0, 1),
            (1, 1),
        ] {
            let candidate = [center[0] + sx * step, center[1] + sy * step];
            let c = full_cost(candidate);
            if c < cost {
                mv = candidate;
                cost = c;
            }
        }
    }
    let (mvp_flag, _) = amvp_bins(mv);
    let mvp = mvps[usize::from(mvp_flag)];
    let mut chosen = (
        PuSyntax::Amvp {
            mvp_flag,
            mvd: [mv[0] - mvp[0], mv[1] - mvp[1]],
        },
        mv,
    );
    let mut chosen_cost = cost + rate(2);

    // ---- merge candidates ----
    for (idx, &candidate) in merges.iter().enumerate() {
        if merges[..idx].contains(&candidate) {
            continue;
        }
        let syntax = PuSyntax::Merge(idx as u8);
        let c = satd_of(candidate) + rate(pu_bins(syntax));
        if c < chosen_cost {
            chosen = (syntax, candidate);
            chosen_cost = c;
        }
    }
    chosen
}

/// §7.3.8.6 + §7.3.8.9 — write one prediction unit's motion signaling. A
/// skip CU's prediction unit writes only `merge_idx`.
pub(super) fn write_prediction_unit(
    w: &mut BitWriter,
    cabac: &mut CabacEncoder,
    ctxs: &mut SliceContexts,
    pu: PuSyntax,
    skip: bool,
) {
    match pu {
        PuSyntax::Merge(idx) => {
            if !skip {
                cabac.encode_decision(w, &mut ctxs.merge_flag[0], 1);
            }
            write_merge_idx(w, cabac, ctxs, idx);
        }
        PuSyntax::Amvp { mvp_flag, mvd } => {
            debug_assert!(!skip, "a skip CU is always merged");
            cabac.encode_decision(w, &mut ctxs.merge_flag[0], 0);
            // P slice, one active reference: no inter_pred_idc, no ref_idx_l0.
            write_mvd(w, cabac, ctxs, mvd);
            cabac.encode_decision(w, &mut ctxs.mvp_flag[0], mvp_flag);
        }
    }
}

/// `merge_idx`: TR with `cMax = MaxNumMergeCand - 1`, the first bin
/// context-coded and the rest bypass.
fn write_merge_idx(w: &mut BitWriter, cabac: &mut CabacEncoder, ctxs: &mut SliceContexts, idx: u8) {
    let c_max = MAX_NUM_MERGE_CAND as u8 - 1;
    cabac.encode_decision(w, &mut ctxs.merge_idx[0], u8::from(idx > 0));
    if idx == 0 {
        return;
    }
    for _ in 1..idx {
        cabac.encode_bypass(w, 1);
    }
    if idx < c_max {
        cabac.encode_bypass(w, 0);
    }
}

/// §7.3.8.9 `mvd_coding( )`.
fn write_mvd(w: &mut BitWriter, cabac: &mut CabacEncoder, ctxs: &mut SliceContexts, mvd: Mv) {
    let abs = [mvd[0].unsigned_abs(), mvd[1].unsigned_abs()];
    for a in abs {
        cabac.encode_decision(w, &mut ctxs.abs_mvd_greater0_flag[0], u8::from(a > 0));
    }
    for a in abs {
        if a > 0 {
            cabac.encode_decision(w, &mut ctxs.abs_mvd_greater1_flag[0], u8::from(a > 1));
        }
    }
    for (a, v) in abs.into_iter().zip(mvd) {
        if a == 0 {
            continue;
        }
        if a > 1 {
            write_eg_k(w, cabac, a - 2, 1);
        }
        cabac.encode_bypass(w, u8::from(v < 0));
    }
}

/// §9.3.3.3 k-th order Exp-Golomb, all bypass bins.
fn write_eg_k(w: &mut BitWriter, cabac: &mut CabacEncoder, mut value: u32, mut k: u32) {
    while value >= (1 << k) {
        cabac.encode_bypass(w, 1);
        value -= 1 << k;
        k += 1;
    }
    cabac.encode_bypass(w, 0);
    while k > 0 {
        k -= 1;
        cabac.encode_bypass(w, ((value >> k) & 1) as u8);
    }
}

/// `part_mode` of an inter coding unit at `MinCbSizeY` (16, so the third bin
/// exists) with AMP off: `1`, `01`, `001`.
pub(super) fn write_inter_part_mode(
    w: &mut BitWriter,
    cabac: &mut CabacEncoder,
    ctxs: &mut SliceContexts,
    part_mode: PartMode,
) {
    match part_mode {
        PartMode::Part2Nx2N => cabac.encode_decision(w, &mut ctxs.part_mode[0], 1),
        PartMode::Part2NxN => {
            cabac.encode_decision(w, &mut ctxs.part_mode[0], 0);
            cabac.encode_decision(w, &mut ctxs.part_mode[1], 1);
        }
        PartMode::PartNx2N => {
            cabac.encode_decision(w, &mut ctxs.part_mode[0], 0);
            cabac.encode_decision(w, &mut ctxs.part_mode[1], 0);
            cabac.encode_decision(w, &mut ctxs.part_mode[2], 1);
        }
        other => unreachable!("the writer never codes {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        ReconstructedPicture, encode_idr_residual_au, encode_idr_residual_au_rate_constrained,
        encode_p_residual_au, encode_p_residual_au_rate_constrained,
    };
    use super::*;
    use std::io::Write;
    use std::process::{Command, Stdio};

    type Planes = (Vec<u8>, Vec<u8>, Vec<u8>);

    /// A textured frame whose content drifts by a fractional amount on each
    /// axis every frame, with a bright square moving against it, so motion
    /// lands on quarter-sample positions and some blocks need two motions.
    fn moving_frame(width: usize, height: usize, index: usize) -> Planes {
        let t = index as f64;
        let texture = |x: f64, y: f64| {
            let fx = x + t * 1.25;
            let fy = y + t * 0.75;
            128.0
                + 55.0 * (fx * 0.23).sin() * (fy * 0.17).cos()
                + 20.0 * (fx * 0.71 + fy * 0.4).sin()
        };
        let (sx, sy) = (8.0 + t * 2.5, 6.0 + t * 1.5);
        let y = (0..width * height)
            .map(|i| {
                let (x, r) = ((i % width) as f64, (i / width) as f64);
                let inside = x >= sx && x < sx + 13.0 && r >= sy && r < sy + 11.0;
                let v = if inside { 235.0 } else { texture(x, r) };
                v.round().clamp(0.0, 255.0) as u8
            })
            .collect();
        let chroma = |phase: f64| -> Vec<u8> {
            (0..(width / 2) * (height / 2))
                .map(|i| {
                    let (x, r) = (
                        (i % (width / 2)) as f64 * 2.0,
                        (i / (width / 2)) as f64 * 2.0,
                    );
                    let v = 128.0 + 30.0 * ((x + t * 1.25) * 0.09 + phase).sin()
                        - 20.0 * ((r + t * 0.75) * 0.11).cos();
                    v.round().clamp(0.0, 255.0) as u8
                })
                .collect()
        };
        (y, chroma(0.0), chroma(1.7))
    }

    /// Encode `frames` as an IDR picture followed by P pictures, returning the
    /// whole Annex B stream and each picture's reconstruction.
    fn encode_sequence(
        frames: &[Planes],
        width: usize,
        height: usize,
        qp: i32,
        rate_constrained: bool,
    ) -> (Vec<u8>, Vec<ReconstructedPicture>, Vec<usize>) {
        let mut stream = Vec::new();
        let mut recons: Vec<ReconstructedPicture> = Vec::new();
        let mut sizes = Vec::new();
        for (index, (y, cb, cr)) in frames.iter().enumerate() {
            let (au, recon) = match (index, rate_constrained) {
                (0, false) => encode_idr_residual_au(y, cb, cr, width, height, qp),
                (0, true) => encode_idr_residual_au_rate_constrained(y, cb, cr, width, height, qp),
                (_, false) => {
                    let reference = &recons[index - 1];
                    encode_p_residual_au(y, cb, cr, width, height, qp, reference, index as i32)
                }
                (_, true) => {
                    let reference = &recons[index - 1];
                    encode_p_residual_au_rate_constrained(
                        y,
                        cb,
                        cr,
                        width,
                        height,
                        qp,
                        reference,
                        index as i32,
                    )
                }
            }
            .unwrap();
            sizes.push(au.len());
            stream.extend_from_slice(&au);
            recons.push(recon);
        }
        (stream, recons, sizes)
    }

    fn planar(recon: &ReconstructedPicture) -> Vec<u8> {
        [recon.y.as_slice(), &recon.cb, &recon.cr].concat()
    }

    fn psnr(frames: &[Planes], recons: &[ReconstructedPicture]) -> f64 {
        let mut sse = 0f64;
        let mut count = 0usize;
        for ((y, cb, cr), recon) in frames.iter().zip(recons) {
            for (a, b) in [(y, &recon.y), (cb, &recon.cb), (cr, &recon.cr)] {
                for (&p, &q) in a.iter().zip(b.iter()) {
                    let d = f64::from(p) - f64::from(q);
                    sse += d * d;
                }
                count += a.len();
            }
        }
        10.0 * (255.0f64 * 255.0 / (sse / count as f64).max(1e-9)).log10()
    }

    fn ffmpeg_available() -> bool {
        Command::new("ffmpeg")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }

    fn ffmpeg_decode(stream: &[u8], width: usize, height: usize) -> Vec<Vec<u8>> {
        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "hevc",
                "-i",
                "-",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("ffmpeg starts");
        let mut stdin = child.stdin.take().expect("ffmpeg stdin");
        let input = stream.to_vec();
        let feeder = std::thread::spawn(move || {
            let _ = stdin.write_all(&input);
        });
        let output = child.wait_with_output().expect("ffmpeg finishes");
        feeder.join().expect("feeder");
        assert!(
            output.status.success() && output.stderr.is_empty(),
            "ffmpeg reported: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let frame = width * height * 3 / 2;
        assert_eq!(
            output.stdout.len() % frame,
            0,
            "ffmpeg returned a partial frame"
        );
        output.stdout.chunks(frame).map(<[u8]>::to_vec).collect()
    }

    #[test]
    fn p_pictures_decode_to_the_encoders_reconstruction() {
        // The encoder predicts every P picture from its own reconstruction of
        // the previous one, so the crate's decoder has to rebuild exactly
        // that, picture after picture, or the two drift apart.
        let (width, height) = (64, 48);
        let frames: Vec<Planes> = (0..6).map(|i| moving_frame(width, height, i)).collect();
        for rate_constrained in [false, true] {
            for qp in [0, 18, 30, 45, 51] {
                let (stream, recons, _) =
                    encode_sequence(&frames, width, height, qp, rate_constrained);
                let decoded =
                    crate::engine::sequence::decode_annexb_sequence(&stream).expect("decode");
                assert_eq!(decoded.len(), frames.len(), "qp {qp}: frame count");
                for (index, (frame, recon)) in decoded.iter().zip(&recons).enumerate() {
                    let samples = frame.picture.to_planar_u8().expect("8-bit");
                    assert!(
                        samples == planar(recon),
                        "qp {qp} rate_constrained {rate_constrained}: picture {index} diverged"
                    );
                }
            }
        }
    }

    #[test]
    fn ffmpeg_reproduces_p_pictures_exactly() {
        if !ffmpeg_available() {
            eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
            return;
        }
        let (width, height) = (96, 64);
        let frames: Vec<Planes> = (0..8).map(|i| moving_frame(width, height, i)).collect();
        for qp in [4, 22, 34, 48] {
            let (stream, recons, _) = encode_sequence(&frames, width, height, qp, qp > 30);
            let decoded = ffmpeg_decode(&stream, width, height);
            assert_eq!(decoded.len(), frames.len(), "qp {qp}: frame count");
            for (index, (samples, recon)) in decoded.iter().zip(&recons).enumerate() {
                assert!(
                    *samples == planar(recon),
                    "qp {qp}: FFmpeg diverged at picture {index}"
                );
            }
        }
    }

    #[test]
    fn p_pictures_are_smaller_than_intra_pictures_at_equal_or_better_quality() {
        // The same moving sequence as an IDR picture followed by P pictures,
        // and as all-intra pictures. At the same QP the P pictures have to
        // cost well under half as much for nearly the same PSNR; and taking
        // the P stream a step or two finer, until it matches or beats the
        // intra stream's PSNR, it still has to cost well under the intra
        // stream. Measured (bytes after the IDR picture, PSNR over all ten):
        //
        // | QP | P, same QP          | intra               | P, equal PSNR        |
        // |----|---------------------|---------------------|----------------------|
        // | 12 | 12830 B, 51.09 dB   | 31431 B, 51.94 dB   | QP 10: 16706 B, 52.25 dB |
        // | 22 |  4680 B, 45.50 dB   | 15261 B, 45.76 dB   | QP 21:  5207 B, 46.16 dB |
        // | 32 |  1918 B, 38.96 dB   |  8272 B, 38.93 dB   | QP 32                |
        // | 42 |   879 B, 32.07 dB   |  4542 B, 32.12 dB   | QP 41:   965 B, 32.64 dB |
        let (width, height) = (128, 96);
        let frames: Vec<Planes> = (0..10).map(|i| moving_frame(width, height, i)).collect();
        for qp in [12, 22, 32, 42] {
            let mut i_recons = Vec::new();
            let mut i_bytes = 0;
            for (index, (y, cb, cr)) in frames.iter().enumerate() {
                let (au, recon) = encode_idr_residual_au(y, cb, cr, width, height, qp).unwrap();
                // The parameter sets travel with the IDR picture either way;
                // compare what the pictures after it cost.
                if index > 0 {
                    i_bytes += au.len();
                }
                i_recons.push(recon);
            }
            let i_psnr = psnr(&frames, &i_recons);
            let p_point = |qp: i32| {
                let (_, recons, sizes) = encode_sequence(&frames, width, height, qp, false);
                (sizes[1..].iter().sum::<usize>(), psnr(&frames, &recons))
            };

            let (p_bytes, p_psnr) = p_point(qp);
            eprintln!("qp {qp}: P {p_bytes} B {p_psnr:.2} dB, intra {i_bytes} B {i_psnr:.2} dB");
            assert!(
                p_bytes * 2 < i_bytes,
                "qp {qp}: P pictures cost {p_bytes} bytes against {i_bytes} intra"
            );
            assert!(
                p_psnr + 1.0 >= i_psnr,
                "qp {qp}: P pictures reach {p_psnr:.2} dB against {i_psnr:.2} dB intra"
            );

            let (equal_qp, (bytes, quality)) = (qp - 3..=qp)
                .rev()
                .map(|q| (q, p_point(q)))
                .find(|&(_, (_, quality))| quality >= i_psnr)
                .expect("a P stream at most three QPs finer matches the intra PSNR");
            eprintln!("qp {qp}: P at qp {equal_qp}: {bytes} B {quality:.2} dB");
            assert!(
                bytes * 3 < i_bytes * 2,
                "qp {qp}: at equal PSNR the P pictures cost {bytes} bytes against {i_bytes} intra"
            );
        }
    }

    #[test]
    fn every_inter_tool_is_exercised() {
        // Skip, merge and AMVP prediction units, and all three partitionings,
        // are each chosen somewhere in a moving sequence; the decode tests
        // above therefore cover each of them.
        let (width, height) = (128, 96);
        let frames: Vec<Planes> = (0..6).map(|i| moving_frame(width, height, i)).collect();
        let reference_planes = encode_sequence(&frames[..1], width, height, 26, false).1;
        let mut reference = reference_planes.into_iter().next().unwrap();
        let (mut skip, mut merge, mut amvp) = (false, false, false);
        let mut parts = std::collections::HashSet::new();
        for (index, (y, cb, cr)) in frames.iter().enumerate().skip(1) {
            let inter = InterReference::new(&reference, index as i32, index as i32 - 1);
            let (records, recon, _) = super::super::run_decision_pass(
                y,
                cb,
                cr,
                width,
                height,
                26,
                super::super::ModeSearch::Rdo,
                Some(&inter),
            );
            for cu in records.iter().filter_map(|r| r.inter.as_ref()) {
                skip |= cu.skip;
                parts.insert(format!("{:?}", cu.part_mode));
                for pu in &cu.pus {
                    match pu {
                        PuSyntax::Merge(_) if !cu.skip => merge = true,
                        PuSyntax::Amvp { .. } => amvp = true,
                        _ => {}
                    }
                }
            }
            reference = recon;
        }
        assert!(
            skip && merge && amvp,
            "skip {skip} merge {merge} amvp {amvp}"
        );
        assert_eq!(parts.len(), 3, "partitionings chosen: {parts:?}");
    }

    #[test]
    fn eg1_bin_counts_match_the_binarization() {
        // EG1: 0..=1 -> "0x" (2 bins), 2..=5 -> "10xx" (4), 6..=13 -> 6.
        assert_eq!(eg1_bins(0), 2);
        assert_eq!(eg1_bins(1), 2);
        assert_eq!(eg1_bins(2), 4);
        assert_eq!(eg1_bins(5), 4);
        assert_eq!(eg1_bins(6), 6);
        assert_eq!(eg1_bins(13), 6);
        assert_eq!(eg1_bins(14), 8);
    }
}
