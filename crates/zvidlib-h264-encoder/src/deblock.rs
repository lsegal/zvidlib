//! The in-loop deblocking filter (H.264 section 8.7) for frame pictures of
//! one slice whose macroblocks share one quantizer, with the slice's alpha
//! and beta offsets at zero, at a bit depth of 8 to 10.
//!
//! The encoder runs it over the whole reconstruction once every macroblock is
//! coded, because intra prediction reads unfiltered neighbors, and the result
//! becomes the next picture's reference, exactly as the decoder outputs it.

use crate::frame::Picture;
use crate::predict::Plane;
use crate::tables::chroma_qp;

/// `alpha'` by `indexA` (table 8-16).
const ALPHA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20,
    22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226,
    255, 255,
];

/// `beta'` by `indexB` (table 8-16).
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
];

/// `tC0'` by `indexA` from 17 up for `bS` 1, 2 and 3 (table 8-17); below 17
/// it is zero.
const TC0: [[u8; 3]; 35] = [
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 1, 1],
    [0, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 2],
    [1, 1, 2],
    [1, 1, 2],
    [1, 1, 2],
    [1, 2, 3],
    [1, 2, 3],
    [2, 2, 3],
    [2, 2, 4],
    [2, 3, 4],
    [2, 3, 4],
    [3, 3, 5],
    [3, 4, 6],
    [3, 4, 6],
    [4, 5, 7],
    [4, 5, 8],
    [4, 6, 9],
    [5, 7, 10],
    [6, 8, 11],
    [6, 8, 13],
    [7, 10, 14],
    [8, 11, 16],
    [9, 12, 18],
    [10, 13, 20],
    [11, 15, 23],
    [13, 17, 25],
];

/// What the boundary strength derivation needs to know about a macroblock.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MbEdgeInfo {
    pub(crate) intra: bool,
    /// Which lists each 4x4 block of an inter macroblock, in raster order,
    /// predicts from. Each list holds one reference picture, and in a B
    /// picture the two lists' pictures differ.
    pub(crate) uses: [[bool; 16]; 2],
    /// Quarter-sample luma motion vector of each 4x4 block, in raster
    /// order, for each list used.
    pub(crate) mvs: [[(i32, i32); 16]; 2],
    /// Whether each 4x4 luma block, in raster order, has nonzero
    /// coefficients, or lies in an 8x8 transform block that has.
    pub(crate) coded: [bool; 16],
    /// `transform_size_8x8_flag`: the luma edges inside each 8x8 block are
    /// not transform block edges, so they are not filtered.
    pub(crate) transform_8x8: bool,
}

/// The thresholds of one plane at one quantizer and bit depth.
#[derive(Clone, Copy)]
struct Thresholds {
    alpha: i32,
    beta: i32,
    tc0: [i32; 3],
    /// The largest sample value.
    max: i32,
}

impl Thresholds {
    /// The thresholds at `qp` (`QPY`, or `QPC` for chroma, never below zero
    /// here) for `depth`-bit samples, which scale `alpha`, `beta` and `tC0`
    /// by `1 << (depth - 8)` (equations 8-460, 8-461 and 8-463).
    fn new(qp: u8, depth: u32) -> Self {
        // Both offsets are zero, so indexA and indexB equal qPav.
        let index = usize::from(qp.min(51));
        let scale = 1 << (depth - 8);
        let tc0 = if index >= 17 {
            TC0[index - 17].map(|tc0| i32::from(tc0) * scale)
        } else {
            [0; 3]
        };
        Self {
            alpha: i32::from(ALPHA[index]) * scale,
            beta: i32::from(BETA[index]) * scale,
            tc0,
            max: (1 << depth) - 1,
        }
    }
}

/// The boundary strength between 4x4 luma blocks `p` and `q` (section
/// 8.7.2.1) of macroblocks `mb_p` and `mb_q`, across a macroblock edge when
/// `mb_edge`.
fn strength(mb_p: &MbEdgeInfo, p: usize, mb_q: &MbEdgeInfo, q: usize, mb_edge: bool) -> u8 {
    if mb_p.intra || mb_q.intra {
        return if mb_edge { 4 } else { 3 };
    }
    if mb_p.coded[p] || mb_q.coded[q] {
        return 2;
    }
    // Different reference pictures, or a different number of motion
    // vectors, filter at 1. Otherwise each list's picture is distinct, so
    // the vectors for the same picture are those of the same list, and any
    // pair a sample or more apart filters at 1 too.
    let uses = |mb: &MbEdgeInfo, block: usize| [mb.uses[0][block], mb.uses[1][block]];
    if uses(mb_p, p) != uses(mb_q, q) {
        return 1;
    }
    let apart = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs() >= 4 || (a.1 - b.1).abs() >= 4;
    u8::from((0..2).any(|list| mb_p.uses[list][p] && apart(mb_p.mvs[list][p], mb_q.mvs[list][q])))
}

/// Filters one line of samples across an edge (section 8.7.2.3 and 8.7.2.4):
/// `q0` is at `at`, and `step` moves from `q0` towards `q1`.
fn filter_line(data: &mut [u16], at: usize, step: usize, bs: u8, t: &Thresholds, chroma: bool) {
    let s = |i: usize| i32::from(data[i]);
    let (p0, p1, q0, q1) = (s(at - step), s(at - 2 * step), s(at), s(at + step));
    if (p0 - q0).abs() >= t.alpha || (p1 - p0).abs() >= t.beta || (q1 - q0).abs() >= t.beta {
        return;
    }
    let clip = |v: i32| v.clamp(0, t.max) as u16;
    if chroma {
        if bs < 4 {
            let tc = t.tc0[usize::from(bs) - 1] + 1;
            let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
            data[at - step] = clip(p0 + delta);
            data[at] = clip(q0 - delta);
        } else {
            data[at - step] = ((2 * p1 + p0 + q1 + 2) >> 2) as u16;
            data[at] = ((2 * q1 + q0 + p1 + 2) >> 2) as u16;
        }
        return;
    }
    let (p2, q2) = (s(at - 3 * step), s(at + 2 * step));
    let (p3, q3) = (s(at - 4 * step), s(at + 3 * step));
    let ap = (p2 - p0).abs() < t.beta;
    let aq = (q2 - q0).abs() < t.beta;
    if bs < 4 {
        let tc0 = t.tc0[usize::from(bs) - 1];
        let tc = tc0 + i32::from(ap) + i32::from(aq);
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        data[at - step] = clip(p0 + delta);
        data[at] = clip(q0 - delta);
        if ap {
            data[at - 2 * step] =
                (p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0)) as u16;
        }
        if aq {
            data[at + step] =
                (q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0)) as u16;
        }
        return;
    }
    let strong = (p0 - q0).abs() < (t.alpha >> 2) + 2;
    if ap && strong {
        data[at - step] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u16;
        data[at - 2 * step] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u16;
        data[at - 3 * step] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u16;
    } else {
        data[at - step] = ((2 * p1 + p0 + q1 + 2) >> 2) as u16;
    }
    if aq && strong {
        data[at] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u16;
        data[at + step] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u16;
        data[at + 2 * step] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u16;
    } else {
        data[at] = ((2 * q1 + q0 + p1 + 2) >> 2) as u16;
    }
}

/// The strengths of the 16 luma lines of one edge of the macroblock at
/// `(mbx, mby)`: vertical edge `edge` (0 to 3, left to right) when
/// `vertical`, otherwise horizontal edge `edge` (top to bottom). Returns
/// `None` for a macroblock edge on the picture boundary.
fn edge_strengths(
    infos: &[MbEdgeInfo],
    mb_width: usize,
    mbx: usize,
    mby: usize,
    vertical: bool,
    edge: usize,
) -> Option<[u8; 4]> {
    let current = &infos[mby * mb_width + mbx];
    let block = |along: usize, across: usize| {
        if vertical {
            along * 4 + across
        } else {
            across * 4 + along
        }
    };
    let neighbor = if edge > 0 {
        current
    } else if vertical {
        &infos[mby * mb_width + mbx.checked_sub(1)?]
    } else {
        &infos[mby.checked_sub(1)? * mb_width + mbx]
    };
    Some(std::array::from_fn(|along| {
        let p = block(along, if edge > 0 { edge - 1 } else { 3 });
        strength(neighbor, p, current, block(along, edge), edge == 0)
    }))
}

/// Filters the vertical or horizontal edge at `offset` samples into the
/// macroblock block whose top-left sample is `(x0, y0)`, `size` samples long,
/// with line `i` using strength `strengths[i * 4 / size]`.
#[allow(clippy::too_many_arguments)]
fn filter_edge(
    plane: &mut Plane,
    x0: usize,
    y0: usize,
    size: usize,
    vertical: bool,
    offset: usize,
    strengths: &[u8; 4],
    t: &Thresholds,
    chroma: bool,
) {
    let width = plane.width;
    for line in 0..size {
        let bs = strengths[line * 4 / size];
        if bs == 0 {
            continue;
        }
        let (at, step) = if vertical {
            ((y0 + line) * width + x0 + offset, 1)
        } else {
            ((y0 + offset) * width + x0 + line, width)
        };
        filter_line(&mut plane.data, at, step, bs, t, chroma);
    }
}

/// Deblocks `picture` in place, macroblock by macroblock in raster order,
/// from each macroblock's edge information, the picture's quantizer `QPY`
/// (which filters as zero when it is negative) and its bit depth.
pub(crate) fn deblock_picture(
    picture: &mut Picture,
    infos: &[MbEdgeInfo],
    (mb_width, mb_height): (usize, usize),
    qp: u8,
    depth: u32,
) {
    let luma = Thresholds::new(qp, depth);
    let chroma = Thresholds::new(chroma_qp(qp), depth);

    for mby in 0..mb_height {
        for mbx in 0..mb_width {
            for vertical in [true, false] {
                let mut strengths = [None; 4];
                for (edge, slot) in strengths.iter_mut().enumerate() {
                    *slot = edge_strengths(infos, mb_width, mbx, mby, vertical, edge);
                }
                let transform_8x8 = infos[mby * mb_width + mbx].transform_8x8;
                for (edge, edge_strengths) in strengths.iter().enumerate() {
                    if transform_8x8 && edge % 2 == 1 {
                        continue;
                    }
                    if let Some(s) = edge_strengths {
                        let (x, y) = (mbx * 16, mby * 16);
                        filter_edge(
                            &mut picture.y,
                            x,
                            y,
                            16,
                            vertical,
                            edge * 4,
                            s,
                            &luma,
                            false,
                        );
                    }
                }
                // 4:2:0 chroma edges 0 and 1 lie on luma edges 0 and 2, and
                // so do 4:2:2's vertical ones; 4:2:2 chroma is as tall as the
                // luma, so each horizontal luma edge has a chroma edge 4
                // chroma rows apart, filtered even inside an 8x8 luma
                // transform block, with the luma edge's strengths.
                let rows = picture.chroma_rows();
                let (x, y) = (mbx * 8, mby * rows);
                let lines = if vertical { rows } else { 8 };
                for (edge, edge_strengths) in strengths.iter().enumerate() {
                    let position = if rows == 16 && !vertical {
                        edge * 4
                    } else if edge % 2 == 0 {
                        edge * 2
                    } else {
                        continue;
                    };
                    if let Some(s) = edge_strengths {
                        for plane in [&mut picture.cb, &mut picture.cr] {
                            filter_edge(plane, x, y, lines, vertical, position, s, &chroma, true);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inter(mv: (i32, i32), coded: &[usize]) -> MbEdgeInfo {
        let mut info = MbEdgeInfo {
            uses: [[true; 16], [false; 16]],
            mvs: [[mv; 16], [(0, 0); 16]],
            ..MbEdgeInfo::default()
        };
        for &block in coded {
            info.coded[block] = true;
        }
        info
    }

    #[test]
    fn boundary_strength_follows_intra_coefficients_and_motion() {
        let intra = MbEdgeInfo {
            intra: true,
            ..MbEdgeInfo::default()
        };
        let still = inter((0, 0), &[]);
        assert_eq!(strength(&intra, 3, &still, 0, true), 4);
        assert_eq!(strength(&intra, 0, &intra, 1, false), 3);
        assert_eq!(strength(&inter((0, 0), &[3]), 3, &still, 0, true), 2);
        assert_eq!(strength(&inter((4, 0), &[]), 3, &still, 0, true), 1);
        // Inside a partitioned macroblock, blocks on either side of an edge
        // compare their own vectors.
        let mut split = still;
        split.mvs[0][1] = (0, 4);
        assert_eq!(strength(&split, 0, &split, 1, false), 1);
        assert_eq!(strength(&split, 2, &split, 3, false), 0);
        assert_eq!(strength(&inter((3, -3), &[]), 3, &still, 0, true), 0);
    }

    #[test]
    fn b_picture_strength_compares_reference_pictures_then_vectors() {
        let motion = |uses: [bool; 2], mv0: (i32, i32), mv1: (i32, i32)| MbEdgeInfo {
            uses: uses.map(|used| [used; 16]),
            mvs: [[mv0; 16], [mv1; 16]],
            ..MbEdgeInfo::default()
        };
        let bi = motion([true, true], (8, 0), (-8, 0));
        // Different pictures, or one vector against two, filter at 1 even
        // with equal vectors.
        let backward = motion([false, true], (8, 0), (-8, 0));
        let forward = motion([true, false], (8, 0), (-8, 0));
        assert_eq!(strength(&forward, 3, &backward, 0, true), 1);
        assert_eq!(strength(&bi, 3, &forward, 0, true), 1);
        // The same pictures compare each list's vectors, ignoring a list
        // neither uses.
        assert_eq!(
            strength(&bi, 3, &motion([true, true], (11, 3), (-5, -3)), 0, true),
            0
        );
        assert_eq!(
            strength(&bi, 3, &motion([true, true], (8, 0), (-8, 4)), 0, true),
            1
        );
        assert_eq!(
            strength(
                &backward,
                3,
                &motion([false, true], (90, 9), (-8, 0)),
                0,
                true
            ),
            0
        );
        // Blocks of one B macroblock whose partitions predict from
        // different lists filter at 1.
        let mut mixed = bi;
        mixed.uses[1][1] = false;
        assert_eq!(strength(&mixed, 0, &mixed, 1, false), 1);
        assert_eq!(strength(&mixed, 2, &mixed, 3, false), 0);
    }

    #[test]
    fn filtering_smooths_a_step_and_keeps_real_edges() {
        let t = Thresholds::new(36, 8);
        // A small step across the edge is softened.
        let mut line = [60, 60, 60, 60, 70, 70, 70, 70];
        filter_line(&mut line, 4, 1, 2, &t, false);
        assert!(line[3] > 60 && line[4] < 70, "{line:?}");
        // A step larger than alpha is an image edge and is left alone.
        let mut line = [20, 20, 20, 20, 200, 200, 200, 200];
        filter_line(&mut line, 4, 1, 4, &t, false);
        assert_eq!(line, [20, 20, 20, 20, 200, 200, 200, 200]);
        // Below indexA 16 nothing is filtered.
        let mut line = [60, 60, 60, 60, 62, 62, 62, 62];
        filter_line(&mut line, 4, 1, 4, &Thresholds::new(15, 8), false);
        assert_eq!(line, [60, 60, 60, 60, 62, 62, 62, 62]);
    }

    #[test]
    fn ten_bit_thresholds_scale_by_four_and_clip_to_ten_bits() {
        let (eight, ten) = (Thresholds::new(40, 8), Thresholds::new(40, 10));
        assert_eq!(ten.alpha, eight.alpha * 4);
        assert_eq!(ten.beta, eight.beta * 4);
        assert_eq!(ten.tc0, eight.tc0.map(|tc0| tc0 * 4));
        assert_eq!((eight.max, ten.max), (255, 1023));
        // The step of the 8-bit test at four times the scale is softened
        // too, and a step beyond the scaled alpha is still an edge.
        let mut line = [240, 240, 240, 240, 280, 280, 280, 280];
        filter_line(&mut line, 4, 1, 2, &ten, false);
        assert!(line[3] > 240 && line[4] < 280, "{line:?}");
        let mut line = [80, 80, 80, 80, 800, 800, 800, 800];
        filter_line(&mut line, 4, 1, 4, &ten, false);
        assert_eq!(line, [80, 80, 80, 80, 800, 800, 800, 800]);
        // Near the top of the range, the filter stays within ten bits.
        let mut line = [1023, 1023, 1023, 1020, 1000, 1000, 1000, 1000];
        filter_line(&mut line, 4, 1, 4, &ten, false);
        assert!(line.iter().all(|&s| s <= 1023), "{line:?}");
    }
}
