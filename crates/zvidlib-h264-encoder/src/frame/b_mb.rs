//! B slice macroblocks: spatial direct motion per 8x8 quarter (section
//! 8.4.1.2.2), the choice between B_Skip, B_Direct_16x16, 16x16, 16x8, 8x16
//! and B_8x8 partitions (tables 7-14 and 7-18), and their CAVLC and CABAC
//! syntax.
//!
//! B_8x8 sub-macroblocks are B_Direct_8x8 or one 8x8 partition: levels 3.1
//! and up allow no bi-predicted partition smaller than 8x8
//! (`MinLumaBiPredSize`, table A-1), and with `direct_8x8_inference_flag`
//! direct motion is uniform over each 8x8 quarter, so every B macroblock's
//! motion is too.

use super::{
    Field, MbChoice, MbState, NOT_DECODED, PictureCoder, code_chroma, field_mvs, field_uses, satd,
    se_bits,
};
use crate::cabac::ctx;
use crate::inter::{
    MotionSearch, Mv, Neighbor, Partition, Shape, SubMbType, sub_partitions, ue_bits,
};
use crate::tables::INTER_CBP_TO_CODE;

/// Which lists a B partition predicts from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Pred {
    L0,
    L1,
    Bi,
}

impl Pred {
    const ALL: [Self; 3] = [Self::L0, Self::L1, Self::Bi];

    fn uses(self) -> [bool; 2] {
        match self {
            Self::L0 => [true, false],
            Self::L1 => [false, true],
            Self::Bi => [true, true],
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The predictions of the two partitions of the 16x8 and 8x16 `mb_type`s
/// in table 7-14 order, from 4 (B_L0_L0_16x8) on in steps of two.
const HALVES: [[Pred; 2]; 9] = [
    [Pred::L0, Pred::L0],
    [Pred::L1, Pred::L1],
    [Pred::L0, Pred::L1],
    [Pred::L1, Pred::L0],
    [Pred::L0, Pred::Bi],
    [Pred::L1, Pred::Bi],
    [Pred::Bi, Pred::L0],
    [Pred::Bi, Pred::L1],
    [Pred::Bi, Pred::Bi],
];

/// The type of a B slice inter macroblock with residual.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BType {
    /// B_Direct_16x16.
    Direct,
    /// One 16x16 partition.
    Whole(Pred),
    /// Two 16x8 partitions when `across`, otherwise two 8x16.
    Halves { across: bool, preds: [Pred; 2] },
    /// B_8x8: each sub-macroblock one 8x8 partition, or B_Direct_8x8 where
    /// `None`.
    Eighths([Option<Pred>; 4]),
}

impl BType {
    /// `mb_type` in a B slice (table 7-14).
    pub(crate) fn mb_type(self) -> u32 {
        match self {
            Self::Direct => 0,
            Self::Whole(pred) => 1 + pred.index() as u32,
            Self::Halves { across, preds } => {
                let pair = HALVES
                    .iter()
                    .position(|&p| p == preds)
                    .expect("a listed pair");
                4 + 2 * pair as u32 + u32::from(!across)
            }
            Self::Eighths(_) => 22,
        }
    }

    /// The type of B slice `mb_type` 0 to 21, with `subs` for B_8x8.
    #[cfg(test)]
    fn from_mb_type(mb_type: u32, subs: [Option<Pred>; 4]) -> Self {
        match mb_type {
            0 => Self::Direct,
            1..=3 => Self::Whole(Pred::ALL[mb_type as usize - 1]),
            4..=21 => Self::Halves {
                across: mb_type % 2 == 0,
                preds: HALVES[(mb_type as usize - 4) / 2],
            },
            _ => Self::Eighths(subs),
        }
    }

    /// The partitions in decoding order with how each predicts, `None` for
    /// a direct sub-macroblock. B_Direct_16x16 has none.
    fn partitions(self) -> Vec<(Partition, Option<Pred>)> {
        match self {
            Self::Direct => Vec::new(),
            Self::Whole(pred) => vec![(Shape::P16x16.partitions()[0], Some(pred))],
            Self::Halves { across, preds } => halves_shape(across)
                .partitions()
                .into_iter()
                .zip(preds.map(Some))
                .collect(),
            Self::Eighths(subs) => (0..4).map(|index| (quarter(index), subs[index])).collect(),
        }
    }
}

/// The partitioning of 16x8 (`across`) or 8x16 macroblocks.
fn halves_shape(across: bool) -> Shape {
    if across { Shape::P16x8 } else { Shape::P8x16 }
}

/// The 8x8 quarter `index` as a partition.
fn quarter(index: usize) -> Partition {
    sub_partitions(index, SubMbType::P8x8)
        .next()
        .expect("one partition")
}

/// `sub_mb_type` in a B slice (table 7-18).
fn sub_mb_type(sub: Option<Pred>) -> u32 {
    sub.map_or(0, |pred| 1 + pred.index() as u32)
}

/// The bins of B slice `mb_type` 0 to 22 (table 9-37).
fn mb_type_bins(mb_type: u32) -> Vec<bool> {
    let bits = |value: u32, count: u32| (0..count).rev().map(move |i| (value >> i) & 1 != 0);
    let prefix = [true, true].into_iter();
    match mb_type {
        0 => vec![false],
        1 | 2 => vec![true, false, mb_type == 2],
        3..=10 => prefix.chain(bits(mb_type - 3, 4)).collect(),
        11 => prefix.chain(bits(0b1110, 4)).collect(),
        12..=21 => prefix.chain(bits(mb_type + 4, 5)).collect(),
        _ => prefix.chain(bits(0b1111, 4)).collect(),
    }
}

/// The bins of a B slice `sub_mb_type` the encoder writes (table 9-38).
fn sub_mb_type_bins(sub: Option<Pred>) -> &'static [bool] {
    match sub {
        None => &[false],
        Some(Pred::L0) => &[true, false, false],
        Some(Pred::L1) => &[true, false, true],
        Some(Pred::Bi) => &[true, true, false, false, false],
    }
}

/// A candidate coding of a B macroblock and its cost.
struct Candidate {
    cost: u32,
    kind: BType,
    field: Field,
}

/// The neighbor a block of `field` makes for later partitions' prediction.
fn decoded(mv: Option<Mv>) -> Neighbor {
    mv.map_or(Neighbor::Intra, Neighbor::Inter)
}

impl PictureCoder<'_> {
    /// The motion of B_Skip, B_Direct_16x16 and B_Direct_8x8 under spatial
    /// direct prediction (section 8.4.1.2.2). The reference indices and
    /// predictors come from the neighbors of the whole macroblock, so they
    /// are the same for every quarter; a quarter's vectors are zeroed when
    /// the colocated macroblock's corner 4x4 block in that quarter barely
    /// moves (`direct_8x8_inference_flag`), which a partitioned anchor
    /// macroblock can decide differently per quarter.
    pub(super) fn direct_field(&self, mbx: usize, mby: usize) -> Field {
        let mb = (mbx, mby);
        let mut c = (4, -1);
        if self.neighbor(mb, 0, &NOT_DECODED, 4, -1) == Neighbor::Unavailable {
            c = (-1, -1);
        }
        // With one reference a list, the smallest nonnegative reference
        // index among the neighbors is 0 whenever any of them uses the list.
        let refers = |list: usize| {
            [(-1, 0), (0, -1), c].into_iter().any(|(bx, by)| {
                matches!(
                    self.neighbor(mb, list, &NOT_DECODED, bx, by),
                    Neighbor::Inter(_)
                )
            })
        };
        let uses = [refers(0), refers(1)];
        if !uses[0] && !uses[1] {
            return [[Some((0, 0)); 16]; 2];
        }
        let predictors = [0, 1].map(|list| uses[list].then(|| self.mv_predictor(mbx, mby, list)));
        // colZeroFlag of each quarter: the colocated corner block of list
        // 1's picture, an anchor whose inter macroblocks use list 0 at index
        // 0, barely moves.
        let colocated =
            self.colocated.expect("B pictures have a colocated picture")[mby * self.mb_width + mbx];
        let col_zero = |block: usize| {
            let (cx, cy) = colocated.mvs[0][block];
            !colocated.intra
                && colocated.uses[0][block]
                && (-1..=1).contains(&cx)
                && (-1..=1).contains(&cy)
        };
        let mut field = [[None; 16]; 2];
        for (index, corner) in [0, 3, 12, 15].into_iter().enumerate() {
            let zero = col_zero(corner);
            for block in quarter(index).blocks() {
                for list in 0..2 {
                    field[list][block] = predictors[list].map(|mv| if zero { (0, 0) } else { mv });
                }
            }
        }
        field
    }

    /// Chooses between B_Skip, B_Direct_16x16, the 16x16, 16x8 and 8x16
    /// partitions, B_8x8 and intra by SATD plus the bits of the macroblock
    /// and sub-macroblock types and motion vector differences.
    pub(super) fn choose_b(&self, mbx: usize, mby: usize) -> MbChoice {
        let source = self.source_luma(mbx, mby);
        let direct = self.direct_field(mbx, mby);
        #[cfg(test)]
        if let Some(cycle) = self.cycle_b_types {
            return self.cycled_b(
                mbx,
                mby,
                &source,
                &direct,
                cycle + mby * self.mb_width + mbx,
            );
        }
        if self.predicts_without_residual(mbx, mby, &direct) {
            return MbChoice::Skip(direct);
        }
        let lambda = self.lambda;
        let (direct_luma, _) = self.field_prediction(mbx, mby, &direct);
        let mut best = Candidate {
            cost: satd(&source, &direct_luma, 16) + lambda * ue_bits(0),
            kind: BType::Direct,
            field: direct,
        };
        let mut consider = |candidate: Candidate| {
            if candidate.cost < best.cost {
                best = candidate;
            }
        };
        let (whole, mv16) = self.b_whole(mbx, mby, &source, &direct, None);
        consider(whole);
        if self.partitions {
            let (eighths, searched) =
                self.b_eighths(mbx, mby, &source, &direct, &direct_luma, mv16, None);
            consider(eighths);
            for across in [true, false] {
                consider(self.b_halves(mbx, mby, &source, across, &searched, mv16, None));
            }
        }
        let (luma, intra_cost) = self.best_intra(mbx, mby, &source);
        if intra_cost + lambda * 10 >= best.cost {
            MbChoice::B {
                kind: best.kind,
                field: best.field,
            }
        } else {
            MbChoice::Intra(luma)
        }
    }

    /// Codes macroblock `index` of the cycle as `mb_type` `index % 23`, with
    /// its motion searched as usual and B_8x8 sub-macroblock types rotating,
    /// so that tests reach every type.
    #[cfg(test)]
    fn cycled_b(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u16; 256],
        direct: &Field,
        index: usize,
    ) -> MbChoice {
        const SUBS: [Option<Pred>; 4] = [None, Some(Pred::L0), Some(Pred::L1), Some(Pred::Bi)];
        let rotation = index / 23;
        let subs = std::array::from_fn(|q| SUBS[(q + rotation) % 4]);
        let kind = BType::from_mb_type((index % 23) as u32, subs);
        let forced = match kind {
            BType::Whole(pred) => Some(pred),
            _ => None,
        };
        let (whole, mv16) = self.b_whole(mbx, mby, source, direct, forced);
        let candidate = match kind {
            BType::Direct => Candidate {
                cost: 0,
                kind,
                field: *direct,
            },
            BType::Whole(_) => whole,
            BType::Halves { across, preds } => {
                let searched = mv16.map(|mv| [mv; 4]);
                self.b_halves(mbx, mby, source, across, &searched, mv16, Some(preds))
            }
            BType::Eighths(subs) => {
                let (direct_luma, _) = self.field_prediction(mbx, mby, direct);
                self.b_eighths(mbx, mby, source, direct, &direct_luma, mv16, Some(subs))
                    .0
            }
        };
        MbChoice::B {
            kind: candidate.kind,
            field: candidate.field,
        }
    }

    /// The best 16x16 partition, or the one predicting as `forced`, and the
    /// 16x16 vector found into each list.
    fn b_whole(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u16; 256],
        direct: &Field,
        forced: Option<Pred>,
    ) -> (Candidate, [Mv; 2]) {
        let lambda = self.lambda;
        let hint = |list: usize| direct[list][0].unwrap_or((0, 0));
        // Each search's cost includes one bit of macroblock type; B_L0_16x16
        // and B_L1_16x16 take three, B_Bi_16x16 five.
        let (mv0, cost0) = self.motion_search(mbx, mby, source, 0, hint(0));
        let (mv1, cost1) = self.motion_search(mbx, mby, source, 1, hint(1));
        let predictors = [0, 1].map(|list| self.mv_predictor(mbx, mby, list));
        let whole = Shape::P16x16.partitions()[0];
        let (bi, bi_cost) = self.bi_pair((mbx, mby), source, whole, [mv0, mv1], predictors);
        let costs = [cost0 + lambda * 2, cost1 + lambda * 2, bi_cost + lambda * 5];
        let pred = forced.unwrap_or_else(|| {
            *Pred::ALL
                .iter()
                .min_by_key(|pred| costs[pred.index()])
                .expect("three predictions")
        });
        let uses = pred.uses();
        let mvs = if pred == Pred::Bi { bi } else { [mv0, mv1] };
        let field = uniform([uses[0].then_some(mvs[0]), uses[1].then_some(mvs[1])]);
        let candidate = Candidate {
            cost: costs[pred.index()],
            kind: BType::Whole(pred),
            field,
        };
        (candidate, [mv0, mv1])
    }

    /// The cheapest prediction of partition `p`, or the `forced` one, given
    /// the current macroblock's blocks decoded so far in `current`: its cost
    /// (SATD, the vector differences' rates and `pred_bits` of the
    /// prediction's type) and the vectors searched into each list.
    #[allow(clippy::too_many_arguments)]
    fn best_pred(
        &self,
        (mbx, mby): (usize, usize),
        source: &[u16; 256],
        current: &[[Neighbor; 16]; 2],
        p: Partition,
        seeds: [&[Mv]; 2],
        steps: &[i32],
        pred_bits: [u32; 3],
        forced: Option<Pred>,
    ) -> (u32, Pred, [Mv; 2]) {
        let lambda = self.lambda;
        let predictors = [0, 1].map(|list| self.predictor((mbx, mby), list, &current[list], p));
        let searched = [0, 1].map(|list| {
            self.search_block(
                mbx,
                mby,
                source,
                list,
                p,
                predictors[list],
                seeds[list],
                steps,
            )
        });
        let mvs = searched.map(|(mv, _)| mv);
        let (bi, bi_cost) = self.bi_pair((mbx, mby), source, p, mvs, predictors);
        let costs = [searched[0].1, searched[1].1, bi_cost];
        let cost = |pred: Pred| costs[pred.index()] + lambda * pred_bits[pred.index()];
        let pred = forced.unwrap_or_else(|| {
            *Pred::ALL
                .iter()
                .min_by_key(|&&pred| cost(pred))
                .expect("three predictions")
        });
        let mvs = if pred == Pred::Bi { bi } else { mvs };
        (cost(pred), pred, mvs)
    }

    /// Refines the vectors `mvs` searched separately into each list for a
    /// bi-predicted partition `p`: with one list's prediction fixed, the
    /// average matches the source best where the other list's prediction
    /// matches twice the source minus the fixed one. Returns the pair with
    /// the SATD of its average plus the vector differences' rates.
    fn bi_pair(
        &self,
        (mbx, mby): (usize, usize),
        source: &[u16; 256],
        p: Partition,
        mut mvs: [Mv; 2],
        predictors: [Mv; 2],
    ) -> ([Mv; 2], u32) {
        let lambda = self.lambda;
        let (w, h, x, y) = (p.w * 4, p.h * 4, p.x * 4, p.y * 4);
        let origin = (mbx * 16 + x, mby * 16 + y);
        let mut block = [0u16; 256];
        for row in 0..h {
            block[row * w..][..w].copy_from_slice(&source[(y + row) * 16 + x..][..w]);
        }
        let block = &block[..w * h];
        let predict = |list: usize, mv: Mv| {
            let mut prediction = [0u16; 256];
            self.luma_references[list]
                .expect("a reference has interpolated luma")
                .predict_block(origin, (w, h), mv, &mut prediction);
            prediction
        };
        let max = self.qp.max();
        for list in [1, 0] {
            let fixed = predict(1 - list, mvs[1 - list]);
            let target: Vec<u16> = block
                .iter()
                .zip(&fixed)
                .map(|(&s, &f)| (2 * i32::from(s) - i32::from(f)).clamp(0, max) as u16)
                .collect();

            // Errors against the target are twice those of the average.
            let search = MotionSearch {
                reference: self.luma_references[list].expect("motion search needs a reference"),
                lambda: lambda * 2,
            };
            mvs[list] = search
                .search(
                    origin,
                    (w, h),
                    &target,
                    predictors[list],
                    &[mvs[list]],
                    &[4],
                )
                .0;
        }
        let mut bi = predict(0, mvs[0]);
        super::average(&mut bi[..w * h], &predict(1, mvs[1])[..w * h]);
        let rate = |list: usize| {
            let (mv, predictor) = (mvs[list], predictors[list]);
            lambda * (se_bits(mv.0 - predictor.0) + se_bits(mv.1 - predictor.1))
        };
        (mvs, satd(block, &bi[..w * h], w) + rate(0) + rate(1))
    }

    /// B_8x8, each sub-macroblock B_Direct_8x8 or the cheapest 8x8
    /// partition, or the `forced` types, and the vectors searched into each
    /// list for each quarter.
    #[allow(clippy::too_many_arguments)]
    fn b_eighths(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u16; 256],
        direct: &Field,
        direct_luma: &[u16; 256],
        mv16: [Mv; 2],
        forced: Option<[Option<Pred>; 4]>,
    ) -> (Candidate, [[Mv; 4]; 2]) {
        let lambda = self.lambda;
        let mut current = [NOT_DECODED; 2];
        let mut field = [[None; 16]; 2];
        let mut subs = [None; 4];
        let mut searched = mv16.map(|mv| [mv; 4]);
        let mut cost = lambda * ue_bits(22);
        for index in 0..4 {
            let p = quarter(index);
            let corner = p.y * 4 + p.x;
            let direct_cost = || {
                let (x, y) = (p.x * 4, p.y * 4);
                let mut a = [0u16; 64];
                let mut b = [0u16; 64];
                for row in 0..8 {
                    a[row * 8..][..8].copy_from_slice(&source[(y + row) * 16 + x..][..8]);
                    b[row * 8..][..8].copy_from_slice(&direct_luma[(y + row) * 16 + x..][..8]);
                }
                satd(&a, &b, 8) + lambda * ue_bits(sub_mb_type(None))
            };
            let seeds = [0, 1].map(|list| {
                let mut seeds = vec![mv16[list], (0, 0)];
                seeds.extend(direct[list][corner]);
                seeds
            });
            let pred_bits = Pred::ALL.map(|pred| ue_bits(sub_mb_type(Some(pred))));
            let mut search = |forced: Option<Pred>| {
                let (c, pred, mvs) = self.best_pred(
                    (mbx, mby),
                    source,
                    &current,
                    p,
                    [&seeds[0], &seeds[1]],
                    &[8, 4],
                    pred_bits,
                    forced,
                );
                for list in 0..2 {
                    searched[list][index] = mvs[list];
                }
                (c, pred, mvs)
            };
            let (sub_cost, sub, mvs) = match forced.map(|f| f[index]) {
                Some(None) => (direct_cost(), None, mv16),
                Some(Some(pred)) => {
                    let (c, pred, mvs) = search(Some(pred));
                    (c, Some(pred), mvs)
                }
                None => {
                    let (c, pred, mvs) = search(None);
                    let d = direct_cost();
                    if d <= c {
                        (d, None, mvs)
                    } else {
                        (c, Some(pred), mvs)
                    }
                }
            };
            subs[index] = sub;
            cost += sub_cost;
            for block in p.blocks() {
                for list in 0..2 {
                    field[list][block] = match sub {
                        None => direct[list][block],
                        Some(pred) => pred.uses()[list].then_some(mvs[list]),
                    };
                    current[list][block] = decoded(field[list][block]);
                }
            }
        }
        let candidate = Candidate {
            cost,
            kind: BType::Eighths(subs),
            field,
        };
        (candidate, searched)
    }

    /// The best 16x8 (`across`) or 8x16 macroblock, or the one predicting as
    /// `forced`, its searches seeded by the vectors `searched` for each
    /// quarter and the 16x16 ones.
    #[allow(clippy::too_many_arguments)]
    fn b_halves(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u16; 256],
        across: bool,
        searched: &[[Mv; 4]; 2],
        mv16: [Mv; 2],
        forced: Option<[Pred; 2]>,
    ) -> Candidate {
        let quarters = if across {
            [[0, 1], [2, 3]]
        } else {
            [[0, 2], [1, 3]]
        };
        let mut current = [NOT_DECODED; 2];
        let mut field = [[None; 16]; 2];
        let mut preds = [Pred::L0; 2];
        let mut cost = 0;
        for (index, p) in halves_shape(across).partitions().into_iter().enumerate() {
            let seeds = [0, 1].map(|list| {
                let [a, b] = quarters[index];
                [searched[list][a], searched[list][b], mv16[list]]
            });
            // B_Bi pairs' types take about two bits more.
            let (c, pred, mvs) = self.best_pred(
                (mbx, mby),
                source,
                &current,
                p,
                [&seeds[0], &seeds[1]],
                &[4],
                [0, 0, 2],
                forced.map(|f| f[index]),
            );
            preds[index] = pred;
            cost += c;
            for block in p.blocks() {
                for list in 0..2 {
                    field[list][block] = pred.uses()[list].then_some(mvs[list]);
                    current[list][block] = decoded(field[list][block]);
                }
            }
        }
        let kind = BType::Halves { across, preds };
        Candidate {
            cost: cost + self.lambda * ue_bits(kind.mb_type()),
            kind,
            field,
        }
    }

    /// Codes a B slice inter macroblock with residual of type `kind` and
    /// motion `field`.
    pub(super) fn code_b_mb(&mut self, mbx: usize, mby: usize, kind: BType, field: &Field) {
        let source = self.source_luma(mbx, mby);
        let source_chroma = self.source_chroma(mbx, mby);
        let (prediction, chroma_prediction) = self.field_prediction(mbx, mby, field);
        // Every B partition is at least 8x8, and direct motion is uniform
        // over each 8x8 quarter, so any macroblock may use 8x8 transforms.
        let luma = self.inter_luma(mbx, mby, &source, &prediction, true);
        let chroma = code_chroma(
            [&source_chroma[0], &source_chroma[1]],
            [&chroma_prediction[0], &chroma_prediction[1]],
            self.qp,
            false,
        );
        // With one reference picture a list there are no `ref_idx`
        // elements. Each list's vector differences follow in decoding order,
        // list 0's first; a vector is predicted from the partitions decoded
        // before it, direct sub-macroblocks included.
        let mut current = [NOT_DECODED; 2];
        let mut mvds: [Vec<(Partition, Mv)>; 2] = [Vec::new(), Vec::new()];
        for (p, pred) in kind.partitions() {
            for list in 0..2 {
                if pred.is_some_and(|pred| pred.uses()[list]) {
                    let predictor = self.predictor((mbx, mby), list, &current[list], p);
                    let mv = field[list][p.y * 4 + p.x].expect("the partition uses the list");
                    mvds[list].push((p, (mv.0 - predictor.0, mv.1 - predictor.1)));
                }
                for block in p.blocks() {
                    current[list][block] = decoded(field[list][block]);
                }
            }
        }
        #[cfg(test)]
        {
            let counts = &mut self.shape_counts;
            counts.b_mb_types[kind.mb_type() as usize] += 1;
            if let BType::Eighths(subs) = kind {
                for sub in subs {
                    counts.b_sub_mb_types[sub_mb_type(sub) as usize] += 1;
                }
            }
            if kind == BType::Direct && field_is_split(field) {
                counts.split_direct += 1;
            }
        }
        let cbp = luma.cbp | (chroma.cbp << 4);
        let transform_flag = (self.transform_8x8 && luma.cbp != 0).then_some(luma.transform_8x8);
        if luma.transform_8x8 {
            self.transform_8x8_macroblocks[1] += 1;
        }
        let mut state = MbState {
            direct: kind == BType::Direct,
            uses: field_uses(field),
            mvs: field_mvs(field),
            cbp,
            transform_8x8: luma.transform_8x8,
            ..MbState::default()
        };
        for (list, mvds) in mvds.iter().enumerate() {
            for &(p, (x, y)) in mvds {
                for block in p.blocks() {
                    state.mvds[list][block] = (x.unsigned_abs(), y.unsigned_abs());
                }
            }
        }
        if self.cabac.is_some() {
            self.write_cabac_b_header(mbx, mby, kind, &mvds, &state, transform_flag);
        } else {
            self.writer.ue(kind.mb_type());
            if let BType::Eighths(subs) = kind {
                for sub in subs {
                    self.writer.ue(sub_mb_type(sub));
                }
            }
            for &(_, (x, y)) in mvds.iter().flatten() {
                self.writer.se(x);
                self.writer.se(y);
            }
            self.writer
                .ue(u32::from(INTER_CBP_TO_CODE[usize::from(cbp)]));
            if let Some(flag) = transform_flag {
                self.write_transform_flag(mbx, mby, flag);
            }
            if cbp != 0 {
                self.writer.se(0); // mb_qp_delta
            }
        }
        self.write_luma(&luma, &mut state, mbx, mby);
        self.write_chroma(&chroma, &mut state, mbx, mby);
        self.store(mbx, mby, &luma.recon, &chroma.recon, state);
    }

    /// The CABAC `mb_type`, `sub_mb_type`, `mvd_l0`, `mvd_l1` and
    /// `coded_block_pattern` of a B slice inter macroblock, its
    /// `transform_size_8x8_flag` when `transform_flag` holds one, and its
    /// `mb_qp_delta` when it has residual (sections 9.3.2.5, 9.3.3.1.1.3,
    /// 9.3.3.1.1.4, 9.3.3.1.1.7 and 9.3.3.1.2). `state` holds the vector
    /// difference magnitudes of every block of the macroblock; a partition's
    /// left and above neighbors inside it always precede it.
    fn write_cabac_b_header(
        &mut self,
        mbx: usize,
        mby: usize,
        kind: BType,
        mvds: &[Vec<(Partition, Mv)>; 2],
        state: &MbState,
        transform_flag: Option<bool>,
    ) {
        let (x, y) = (mbx as isize, mby as isize);
        let (left, top) = (self.state(x - 1, y).copied(), self.state(x, y - 1).copied());
        let type_inc = self.neighbor_count(mbx, mby, |s| !s.skip && !s.direct);
        let cabac = self.cabac_writer();
        cabac.b_mb_type(type_inc, &mb_type_bins(kind.mb_type()));
        if let BType::Eighths(subs) = kind {
            for sub in subs {
                let bins = sub_mb_type_bins(sub);
                for (index, &bin) in bins.iter().enumerate() {
                    let inc = match index {
                        0 => 0,
                        1 => 1,
                        2 if bins[1] => 2,
                        _ => 3,
                    };
                    cabac.decision(ctx::SUB_MB_TYPE_B + inc, bin);
                }
            }
        }
        for (list, mvds) in mvds.iter().enumerate() {
            for &(p, mvd) in mvds {
                // The context of each component's first bin sums the vector
                // difference magnitudes for the same list of the blocks left
                // of and above the partition; skipped, direct and intra
                // blocks, and those not using the list, count zero.
                let magnitude = |bx: isize, by: isize| -> (u32, u32) {
                    if bx >= 0 && by >= 0 {
                        return state.mvds[list][by as usize * 4 + bx as usize];
                    }
                    let neighbor = if bx < 0 { left } else { top };
                    neighbor.map_or((0, 0), |s| {
                        s.mvds[list][by.rem_euclid(4) as usize * 4 + bx.rem_euclid(4) as usize]
                    })
                };
                let (a, b) = (
                    magnitude(p.x as isize - 1, p.y as isize),
                    magnitude(p.x as isize, p.y as isize - 1),
                );
                let inc = |sum: u32| match sum {
                    0..3 => 0,
                    3..=32 => 1,
                    _ => 2,
                };
                cabac.mvd(ctx::MVD_X, inc(a.0 + b.0), mvd.0);
                cabac.mvd(ctx::MVD_Y, inc(a.1 + b.1), mvd.1);
            }
        }
        let cbp = state.cbp;
        self.write_cabac_cbp(mbx, mby, cbp);
        if let Some(flag) = transform_flag {
            self.write_transform_flag(mbx, mby, flag);
        }
        if cbp != 0 {
            self.cabac_writer().zero_mb_qp_delta();
        }
    }
}

/// The field of one motion for the whole macroblock.
fn uniform(mvs: [Option<Mv>; 2]) -> Field {
    super::uniform_field(mvs)
}

/// Whether `field`'s quarters move differently.
#[cfg(test)]
pub(super) fn field_is_split(field: &Field) -> bool {
    field
        .iter()
        .any(|list| list.iter().any(|&mv| mv != list[0]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mb_types_follow_table_7_14() {
        let all = [
            BType::Direct,
            BType::Whole(Pred::L0),
            BType::Whole(Pred::L1),
            BType::Whole(Pred::Bi),
        ];
        for (mb_type, kind) in all.into_iter().enumerate() {
            assert_eq!(kind.mb_type(), mb_type as u32);
        }
        let halves = |across, preds| BType::Halves { across, preds };
        assert_eq!(halves(true, [Pred::L0, Pred::L0]).mb_type(), 4);
        assert_eq!(halves(false, [Pred::L1, Pred::L0]).mb_type(), 11);
        assert_eq!(halves(true, [Pred::L0, Pred::Bi]).mb_type(), 12);
        assert_eq!(halves(false, [Pred::Bi, Pred::Bi]).mb_type(), 21);
        assert_eq!(BType::Eighths([None; 4]).mb_type(), 22);
        for mb_type in 0..=22 {
            let kind = BType::from_mb_type(mb_type, [None; 4]);
            assert_eq!(kind.mb_type(), mb_type);
        }
    }

    #[test]
    fn mb_type_bins_follow_table_9_37() {
        let bins = |s: &str| s.bytes().map(|b| b == b'1').collect::<Vec<_>>();
        for (mb_type, expected) in [
            (0, "0"),
            (1, "100"),
            (2, "101"),
            (3, "110000"),
            (4, "110001"),
            (10, "110111"),
            (11, "111110"),
            (12, "1110000"),
            (15, "1110011"),
            (16, "1110100"),
            (21, "1111001"),
            (22, "111111"),
        ] {
            assert_eq!(mb_type_bins(mb_type), bins(expected), "mb_type {mb_type}");
        }
    }

    #[test]
    fn partitions_cover_the_macroblock_once() {
        for mb_type in 1..=22 {
            let kind = BType::from_mb_type(mb_type, [None, Some(Pred::L0), None, Some(Pred::Bi)]);
            let mut covered = [0; 16];
            for (p, _) in kind.partitions() {
                for block in p.blocks() {
                    covered[block] += 1;
                }
            }
            assert_eq!(covered, [1; 16], "mb_type {mb_type}");
        }
        assert!(BType::Direct.partitions().is_empty());
    }
}
