//! Inter macroblock partitions (H.264 tables 7-13 and 7-17), motion vector
//! prediction (section 8.4.1.3) and the per-partition motion search.

use crate::frame::satd;
use crate::predict::LumaReference;

/// A quarter-sample luma motion vector.
pub(crate) type Mv = (i32, i32);

/// The largest motion vector component searched, in quarter samples: 64
/// samples either way, inside every level's vertical range.
pub(crate) const MV_LIMIT: i32 = 255;

/// `sub_mb_type` of a P_8x8 sub-macroblock.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SubMbType {
    P8x8 = 0,
    P8x4 = 1,
    P4x8 = 2,
    P4x4 = 3,
}

impl SubMbType {
    pub(crate) const ALL: [Self; 4] = [Self::P8x8, Self::P8x4, Self::P4x8, Self::P4x4];

    /// Width and height of each sub-macroblock partition, in 4x4 blocks.
    fn size(self) -> (usize, usize) {
        match self {
            Self::P8x8 => (2, 2),
            Self::P8x4 => (2, 1),
            Self::P4x8 => (1, 2),
            Self::P4x4 => (1, 1),
        }
    }

    /// The number of sub-macroblock partitions, each with a motion vector.
    pub(crate) fn count(self) -> usize {
        let (w, h) = self.size();
        4 / (w * h)
    }
}

/// The partitioning of a coded inter macroblock. P_8x8ref0 is never chosen:
/// with a single reference picture it codes the same as P_8x8 in more bits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Shape {
    P16x16,
    P16x8,
    P8x16,
    P8x8([SubMbType; 4]),
}

impl Shape {
    /// `mb_type` in a P slice.
    pub(crate) fn mb_type(self) -> u32 {
        match self {
            Self::P16x16 => 0,
            Self::P16x8 => 1,
            Self::P8x16 => 2,
            Self::P8x8(_) => 3,
        }
    }

    /// The number of motion vectors the macroblock carries.
    pub(crate) fn mv_count(self) -> usize {
        match self {
            Self::P16x16 => 1,
            Self::P16x8 | Self::P8x16 => 2,
            Self::P8x8(sub) => sub.iter().map(|s| s.count()).sum(),
        }
    }

    /// The partitions in decoding order.
    pub(crate) fn partitions(self) -> Vec<Partition> {
        let part = |x, y, w, h, direction| Partition {
            x,
            y,
            w,
            h,
            direction,
        };
        match self {
            Self::P16x16 => vec![part(0, 0, 4, 4, Direction::Median)],
            Self::P16x8 => vec![
                part(0, 0, 4, 2, Direction::Above),
                part(0, 2, 4, 2, Direction::Left),
            ],
            Self::P8x16 => vec![
                part(0, 0, 2, 4, Direction::Left),
                part(2, 0, 2, 4, Direction::AboveRight),
            ],
            Self::P8x8(sub) => (0..4).flat_map(|i| sub_partitions(i, sub[i])).collect(),
        }
    }
}

/// The partitions of sub-macroblock `index` of type `sub`, in decoding order.
pub(crate) fn sub_partitions(index: usize, sub: SubMbType) -> impl Iterator<Item = Partition> {
    let (x0, y0) = ((index % 2) * 2, (index / 2) * 2);
    let (w, h) = sub.size();
    let across = 2 / w;
    (0..sub.count()).map(move |j| Partition {
        x: x0 + (j % across) * w,
        y: y0 + (j / across) * h,
        w,
        h,
        direction: Direction::Median,
    })
}

/// Which neighbor a partition's motion vector is predicted from directly
/// when it uses the same reference (section 8.4.1.3, 16x8 and 8x16).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Direction {
    Median,
    Above,
    Left,
    AboveRight,
}

/// A macroblock partition: position and size in 4x4 luma blocks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Partition {
    pub(crate) x: usize,
    pub(crate) y: usize,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) direction: Direction,
}

impl Partition {
    /// The raster indices of the 4x4 blocks the partition covers.
    pub(crate) fn blocks(self) -> impl Iterator<Item = usize> {
        (self.y..self.y + self.h)
            .flat_map(move |by| (self.x..self.x + self.w).map(move |bx| by * 4 + bx))
    }
}

/// What a neighboring 4x4 block contributes to motion vector prediction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Neighbor {
    /// Outside the picture, or not decoded yet.
    Unavailable,
    /// Available but with no reference: intra coded.
    Intra,
    Inter(Mv),
}

/// The motion vector predictor of `partition` (section 8.4.1.3), with
/// `lookup` giving the 4x4 block at a position in 4x4 units relative to the
/// macroblock's top-left block.
pub(crate) fn mv_predictor(partition: Partition, lookup: impl Fn(isize, isize) -> Neighbor) -> Mv {
    let (x, y) = (partition.x as isize, partition.y as isize);
    let a = lookup(x - 1, y);
    let mut b = lookup(x, y - 1);
    let mut c = lookup(x + partition.w as isize, y - 1);
    if c == Neighbor::Unavailable {
        c = lookup(x - 1, y - 1);
    }
    let direct = match partition.direction {
        Direction::Median => None,
        Direction::Above => Some(b),
        Direction::Left => Some(a),
        Direction::AboveRight => Some(c),
    };
    if let Some(Neighbor::Inter(mv)) = direct {
        return mv;
    }
    if b == Neighbor::Unavailable && c == Neighbor::Unavailable && a != Neighbor::Unavailable {
        b = a;
        c = a;
    }
    let candidates = [a, b, c];
    let mut inter = candidates.iter().filter_map(|n| match n {
        Neighbor::Inter(mv) => Some(*mv),
        _ => None,
    });
    if candidates
        .iter()
        .filter(|n| matches!(n, Neighbor::Inter(_)))
        .count()
        == 1
    {
        return inter.next().expect("one inter neighbor");
    }
    let mv = |n: Neighbor| match n {
        Neighbor::Inter(mv) => mv,
        _ => (0, 0),
    };
    let median = |p: i32, q: i32, r: i32| p.max(q).min(p.min(q).max(r));
    let (a, b, c) = (mv(a), mv(b), mv(c));
    (median(a.0, b.0, c.0), median(a.1, b.1, c.1))
}

/// The motion vector of a P_Skip macroblock (section 8.4.1.1).
pub(crate) fn skip_mv(lookup: impl Fn(isize, isize) -> Neighbor) -> Mv {
    let (a, b) = (lookup(-1, 0), lookup(0, -1));
    if a == Neighbor::Unavailable
        || b == Neighbor::Unavailable
        || a == Neighbor::Inter((0, 0))
        || b == Neighbor::Inter((0, 0))
    {
        return (0, 0);
    }
    mv_predictor(Shape::P16x16.partitions()[0], lookup)
}

/// Bits of `se(v)` for `value`.
pub(crate) fn se_bits(value: i32) -> u32 {
    let code = if value > 0 {
        value as u32 * 2 - 1
    } else {
        value.unsigned_abs() * 2
    };
    ue_bits(code)
}

/// Bits of `ue(v)` for `value`.
pub(crate) fn ue_bits(value: u32) -> u32 {
    2 * (31 - (value + 1).leading_zeros()) + 1
}

/// Motion search over one reference picture.
pub(crate) struct MotionSearch<'a> {
    pub(crate) reference: &'a LumaReference,
    pub(crate) lambda: u32,
}

impl MotionSearch<'_> {
    /// Finds the motion vector of the `size` block at luma position
    /// `origin` minimizing SATD against `source` (a block with a row stride
    /// of its width) plus the cost of the vector's difference from
    /// `predictor`. The search starts from the best of `seeds` rounded to
    /// whole samples, walks a diamond at each of the quarter-sample `steps`,
    /// then refines to half and quarter samples.
    pub(crate) fn search(
        &self,
        origin: (usize, usize),
        size: (usize, usize),
        source: &[u16],
        predictor: Mv,
        seeds: &[Mv],
        steps: &[i32],
    ) -> (Mv, u32) {
        let reference = self.reference;
        let lambda = self.lambda;
        let rate = |mv: Mv| lambda * (se_bits(mv.0 - predictor.0) + se_bits(mv.1 - predictor.1));
        let clamp = |mv: Mv| {
            (
                mv.0.clamp(-MV_LIMIT, MV_LIMIT),
                mv.1.clamp(-MV_LIMIT, MV_LIMIT),
            )
        };
        let integer = |mv: Mv| {
            let mv = clamp(mv);
            (mv.0 & !3, mv.1 & !3)
        };
        let integer_cost = |mv: Mv| reference.integer_sad(origin, size, mv, source) + rate(mv);
        let round = |v: i32| ((v + 2) >> 2) << 2;
        let mut best = ((0, 0), u32::MAX);
        for &seed in seeds.iter().chain(&[predictor]) {
            let mv = integer((round(seed.0), round(seed.1)));
            let cost = integer_cost(mv);
            if cost < best.1 {
                best = (mv, cost);
            }
        }
        for &step in steps {
            for _ in 0..16 {
                let center = best.0;
                for (dx, dy) in [(step, 0), (-step, 0), (0, step), (0, -step)] {
                    let mv = integer((center.0 + dx, center.1 + dy));
                    let cost = integer_cost(mv);
                    if cost < best.1 {
                        best = (mv, cost);
                    }
                }
                if best.0 == center {
                    break;
                }
            }
        }
        let mut prediction = vec![0u16; size.0 * size.1];
        let mut subpel_cost = |mv: Mv| {
            reference.predict_block(origin, size, mv, &mut prediction);
            satd(source, &prediction, size.0) + rate(mv)
        };
        let mut best = (best.0, subpel_cost(best.0));
        for step in [2, 1] {
            let center = best.0;
            for dy in [-step, 0, step] {
                for dx in [-step, 0, step] {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let mv = clamp((center.0 + dx, center.1 + dy));
                    let cost = subpel_cost(mv);
                    if cost < best.1 {
                        best = (mv, cost);
                    }
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rects(shape: Shape) -> Vec<(usize, usize, usize, usize)> {
        shape
            .partitions()
            .iter()
            .map(|p| (p.x, p.y, p.w, p.h))
            .collect()
    }

    #[test]
    fn partitions_tile_the_macroblock_in_decoding_order() {
        use SubMbType::*;
        assert_eq!(rects(Shape::P16x8), [(0, 0, 4, 2), (0, 2, 4, 2)]);
        assert_eq!(rects(Shape::P8x16), [(0, 0, 2, 4), (2, 0, 2, 4)]);
        assert_eq!(
            rects(Shape::P8x8([P8x4, P4x8, P4x4, P8x8])),
            [
                (0, 0, 2, 1),
                (0, 1, 2, 1),
                (2, 0, 1, 2),
                (3, 0, 1, 2),
                (0, 2, 1, 1),
                (1, 2, 1, 1),
                (0, 3, 1, 1),
                (1, 3, 1, 1),
                (2, 2, 2, 2),
            ]
        );
        for shape in [
            Shape::P16x16,
            Shape::P16x8,
            Shape::P8x16,
            Shape::P8x8([P4x4; 4]),
        ] {
            let mut covered = [0; 16];
            for p in shape.partitions() {
                for block in p.blocks() {
                    covered[block] += 1;
                }
            }
            assert_eq!(covered, [1; 16], "{shape:?}");
            assert_eq!(shape.partitions().len(), shape.mv_count());
        }
    }

    /// A lookup over a 3x2 macroblock neighborhood of 4x4 blocks: the row
    /// above (left, above, above-right macroblocks) and the current row
    /// (left and current macroblocks), each block given by `field`.
    fn neighborhood(field: impl Fn(isize, isize) -> Neighbor) -> impl Fn(isize, isize) -> Neighbor {
        move |x, y| {
            if y >= 0 && x >= 4 {
                Neighbor::Unavailable
            } else {
                field(x, y)
            }
        }
    }

    #[test]
    fn directional_prediction_takes_the_matching_neighbor() {
        let lookup = neighborhood(|x, y| match (x, y) {
            (-1, _) if y >= 0 => Neighbor::Inter((y as i32 * 4, 0)),
            (_, -1) => Neighbor::Inter((0, x as i32 * 4 + 100)),
            _ => Neighbor::Unavailable,
        });
        let parts = Shape::P16x8.partitions();
        // The top 16x8 takes the block above, the bottom one the block left.
        assert_eq!(mv_predictor(parts[0], &lookup), (0, 100));
        assert_eq!(mv_predictor(parts[1], &lookup), (8, 0));
        let parts = Shape::P8x16.partitions();
        assert_eq!(mv_predictor(parts[0], &lookup), (0, 0));
        // The right 8x16 takes the block above-right of it.
        assert_eq!(mv_predictor(parts[1], &lookup), (0, 116));
    }

    #[test]
    fn directional_prediction_falls_back_to_the_median() {
        // The bottom 16x8's left neighbor A is intra, so it takes the median
        // of A (zero), the decoded top partition above it, and D (its C is
        // in the undecoded macroblock to the right).
        let lookup = neighborhood(|x, y| match (x, y) {
            (-1, 1) => Neighbor::Inter((2, 10)),
            (-1, _) => Neighbor::Intra,
            (0..4, 0..2) => Neighbor::Inter((6, 6)),
            (_, -1) => Neighbor::Inter((8, 8)),
            _ => Neighbor::Unavailable,
        });
        let parts = Shape::P16x8.partitions();
        assert_eq!(mv_predictor(parts[1], &lookup), (2, 6));
        assert_eq!(mv_predictor(parts[0], &lookup), (8, 8));
    }

    #[test]
    fn a_single_inter_neighbor_is_taken_as_is() {
        let lookup = neighborhood(|x, y| match (x, y) {
            (-1, _) => Neighbor::Intra,
            (4, -1) => Neighbor::Inter((40, -8)),
            (_, -1) => Neighbor::Intra,
            _ => Neighbor::Unavailable,
        });
        assert_eq!(
            mv_predictor(Shape::P16x16.partitions()[0], &lookup),
            (40, -8)
        );
    }

    #[test]
    fn only_the_left_neighbor_stands_in_for_the_others() {
        // In the top row only A is available, so B and C take its vector.
        let lookup = |x: isize, y: isize| {
            if x == -1 && y >= 0 {
                Neighbor::Inter((12, -4))
            } else {
                Neighbor::Unavailable
            }
        };
        let sub = sub_partitions(0, SubMbType::P4x4).next().unwrap();
        assert_eq!(mv_predictor(sub, lookup), (12, -4));
    }

    #[test]
    fn unavailable_above_right_uses_above_left() {
        // Of the first 8x8's 4x4 partitions, the second takes C from the
        // macroblock above, and the fourth has C inside the second 8x8, not
        // yet decoded, so D stands in for it.
        let lookup = neighborhood(|x, y| match (x, y) {
            (0, -1) => Neighbor::Inter((4, 4)),
            (1, -1) => Neighbor::Inter((8, 8)),
            (2, -1) => Neighbor::Inter((100, 100)),
            (0, 0) => Neighbor::Inter((-20, 0)),
            _ => Neighbor::Unavailable,
        });
        let part = sub_partitions(0, SubMbType::P4x4).nth(1).unwrap();
        assert_eq!((part.x, part.y), (1, 0));
        // A (0, 0) = (-20, 0), B (1, -1) = (8, 8), C (2, -1) = (100, 100).
        assert_eq!(mv_predictor(part, &lookup), (8, 8));
        let part = sub_partitions(0, SubMbType::P4x4).nth(3).unwrap();
        // A (0, 1) unavailable here, B (1, 0) unavailable, C (2, 0)
        // unavailable, so D (0, 0) = (-20, 0) is the only inter candidate.
        assert_eq!(mv_predictor(part, &lookup), (-20, 0));
    }

    #[test]
    fn skip_vector_is_zero_next_to_a_still_neighbor() {
        let lookup = |x: isize, y: isize| match (x, y) {
            (-1, 0) => Neighbor::Inter((0, 0)),
            _ => Neighbor::Inter((8, 4)),
        };
        assert_eq!(skip_mv(lookup), (0, 0));
        let lookup = |_: isize, _: isize| Neighbor::Inter((8, 4));
        assert_eq!(skip_mv(lookup), (8, 4));
    }

    #[test]
    fn exp_golomb_lengths() {
        assert_eq!([0, 1, 2, 3, 6, 7].map(ue_bits), [1, 3, 3, 5, 5, 7]);
        assert_eq!([0, 1, -1, 2, -2, 4].map(se_bits), [1, 3, 3, 5, 5, 7]);
    }
}
