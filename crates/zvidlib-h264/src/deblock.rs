//! The deblocking filter process (clause 8.7), run over a whole decoded
//! frame in macroblock order.

use crate::picture::{Frame, MbInfo, MbMotion, SliceParams, Structure};
use crate::picture::{Pixel, with_planes};
use crate::tables::{ALPHA, BETA, TC0, chroma_qp as qpc};

/// Whether the motion of two blocks differs enough to filter (bS 1). Field
/// macroblocks compare vertical components in field units, where
/// `mvy_limit` is 2 rather than 4.
fn motion_differs(p: &MbMotion, p_blk: usize, q: &MbMotion, q_blk: usize, mvy_limit: i32) -> bool {
    let b8 = |blk: usize| (blk / 8) * 2 + (blk % 4) / 2;
    let refs = |m: &MbMotion, blk: usize| -> [Option<(i32, [i16; 2])>; 2] {
        std::array::from_fn(|list| {
            (m.ref_idx[list][b8(blk)] >= 0).then(|| (m.ref_id[list][b8(blk)], m.mv[list][blk]))
        })
    };
    let far = |a: [i16; 2], b: [i16; 2]| {
        (i32::from(a[0]) - i32::from(b[0])).abs() >= 4
            || (i32::from(a[1]) - i32::from(b[1])).abs() >= mvy_limit
    };
    let pr = refs(p, p_blk);
    let qr = refs(q, q_blk);
    let pc = pr.iter().flatten().count();
    let qc = qr.iter().flatten().count();
    if pc != qc {
        return true;
    }
    if pc == 1 {
        let (pid, pmv) = pr.iter().flatten().next().copied().unwrap();
        let (qid, qmv) = qr.iter().flatten().next().copied().unwrap();
        return pid != qid || far(pmv, qmv);
    }
    let (Some((p0, pm0)), Some((p1, pm1))) = (pr[0], pr[1]) else {
        return false;
    };
    let (Some((q0, qm0)), Some((q1, qm1))) = (qr[0], qr[1]) else {
        return false;
    };
    let same_set = (p0 == q0 && p1 == q1) || (p0 == q1 && p1 == q0);
    if !same_set {
        return true;
    }
    if p0 != p1 {
        if p0 == q0 {
            far(pm0, qm0) || far(pm1, qm1)
        } else {
            far(pm0, qm1) || far(pm1, qm0)
        }
    } else {
        (far(pm0, qm0) || far(pm1, qm1)) && (far(pm0, qm1) || far(pm1, qm0))
    }
}

struct EdgeParams {
    alpha: i32,
    beta: i32,
    /// `tC0` for bS 1 to 3.
    tc0: [i32; 3],
    /// The sample bit depth.
    depth: u32,
}

/// The thresholds of an edge between macroblocks with QPs `qp_p` and `qp_q`
/// in a plane of `depth`-bit samples, scaled from the 8-bit tables
/// (clause 8.7.2.2).
fn edge_params(qp_p: i32, qp_q: i32, params: &SliceParams, depth: u32) -> EdgeParams {
    let qp_av = (qp_p + qp_q + 1) >> 1;
    let index_a = (qp_av + params.alpha_offset).clamp(0, 51) as usize;
    let index_b = (qp_av + params.beta_offset).clamp(0, 51) as usize;
    let scale = depth - 8;
    EdgeParams {
        alpha: i32::from(ALPHA[index_a]) << scale,
        beta: i32::from(BETA[index_b]) << scale,
        tc0: TC0[index_a].map(|tc0| i32::from(tc0) << scale),
        depth,
    }
}

/// Filters one line of samples across an edge: `base` is the index of q0 and
/// `step` the distance between successive samples across the edge.
#[inline]
fn filter_line<T: Pixel>(
    plane: &mut [T],
    base: usize,
    step: usize,
    bs: u8,
    e: &EdgeParams,
    chroma: bool,
) {
    let at = |plane: &[T], k: isize| plane[(base as isize + k * step as isize) as usize].get();
    let p0 = at(plane, -1);
    let q0 = at(plane, 0);
    let p1 = at(plane, -2);
    let q1 = at(plane, 1);
    if !((p0 - q0).abs() < e.alpha && (p1 - p0).abs() < e.beta && (q1 - q0).abs() < e.beta) {
        return;
    }
    let (p2, q2, p3, q3) = if chroma {
        (0, 0, 0, 0)
    } else {
        (at(plane, -3), at(plane, 2), at(plane, -4), at(plane, 3))
    };
    let mut set = |k: isize, value: i32| {
        plane[(base as isize + k * step as isize) as usize] = T::clip(value, e.depth);
    };
    if chroma {
        if bs < 4 {
            let tc = e.tc0[usize::from(bs) - 1] + 1;
            let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
            set(-1, p0 + delta);
            set(0, q0 - delta);
        } else {
            set(-1, (2 * p1 + p0 + q1 + 2) >> 2);
            set(0, (2 * q1 + q0 + p1 + 2) >> 2);
        }
        return;
    }
    let ap = (p2 - p0).abs();
    let aq = (q2 - q0).abs();
    if bs < 4 {
        let tc0 = e.tc0[usize::from(bs) - 1];
        let tc = tc0 + i32::from(ap < e.beta) + i32::from(aq < e.beta);
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        set(-1, p0 + delta);
        set(0, q0 - delta);
        if ap < e.beta {
            set(
                -2,
                p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0),
            );
        }
        if aq < e.beta {
            set(
                1,
                q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0),
            );
        }
    } else {
        let strong = (p0 - q0).abs() < ((e.alpha >> 2) + 2);
        if ap < e.beta && strong {
            set(-1, (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            set(-2, (p2 + p1 + p0 + q0 + 2) >> 2);
            set(-3, (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
        } else {
            set(-1, (2 * p1 + p0 + q1 + 2) >> 2);
        }
        if aq < e.beta && strong {
            set(0, (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
            set(1, (p0 + q0 + q1 + q2 + 2) >> 2);
            set(2, (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
        } else {
            set(0, (2 * q1 + q0 + p1 + 2) >> 2);
        }
    }
}

/// `QPC` of a macroblock with `QPY` `qp` in a plane of `depth`-bit samples.
fn chroma_qp(qp: i8, offset: i32, depth: u32) -> i32 {
    qpc(i32::from(qp) + offset, 6 * (depth as i32 - 8))
}

/// Where a macroblock's samples are in a plane: offset, stride and the
/// top-left sample (x, y) in that view.
#[derive(Clone, Copy)]
struct View {
    offset: usize,
    stride: usize,
    x: usize,
    y: usize,
}

impl View {
    /// The chroma view, `shift_y` being log2 of `SubHeightC`.
    fn chroma(self, shift_y: usize) -> Self {
        Self {
            offset: self.offset / 2,
            stride: self.stride / 2,
            x: self.x / 2,
            y: self.y >> shift_y,
        }
    }

    fn at(self, x: usize, y: usize) -> usize {
        self.offset + (self.y + y) * self.stride + self.x + x
    }
}

/// The boundary strength of a macroblock edge or internal edge between 4x4
/// blocks `p_blk` of `p` and `q_blk` of `q` that are not intra coded.
fn inter_bs(
    p: &MbInfo,
    p_motion: &MbMotion,
    p_blk: usize,
    q: &MbInfo,
    q_motion: &MbMotion,
    q_blk: usize,
    mixed: bool,
    mvy_limit: i32,
) -> u8 {
    if (p.nonzero >> p_blk) & 1 != 0 || (q.nonzero >> q_blk) & 1 != 0 {
        2
    } else if mixed || motion_differs(p_motion, p_blk, q_motion, q_blk, mvy_limit) {
        1
    } else {
        0
    }
}

/// Filters the luma and chroma of one edge of macroblock `q` (at `view`):
/// `vertical` edge `edge` (0 to 3, 0 the macroblock edge) with strengths
/// `bs` per 4-sample segment and the neighbor's QP `qp_p` (its own for
/// internal edges).
fn filter_edge(
    frame: &mut Frame,
    view: View,
    vertical: bool,
    edge: usize,
    bs: [u8; 4],
    qp_p: i8,
    q: &MbInfo,
    params: &SliceParams,
) {
    let luma_edge = !(q.transform8x8 && edge % 2 == 1);
    // 4:2:2 chroma is as high as the luma, so every horizontal luma edge
    // has a chroma edge, 4 chroma rows apart, with the luma edge's bS.
    let shift_y = frame.chroma_shift_y;
    let all_rows = shift_y == 0 && !vertical;
    let chroma_edge = edge % 2 == 0 || all_rows;
    if luma_edge {
        let e = edge_params(i32::from(qp_p), i32::from(q.qp), params, frame.depth[0]);
        for line in 0..16 {
            let segment_bs = bs[line / 4];
            if segment_bs == 0 {
                continue;
            }
            let (base, step) = if vertical {
                (view.at(edge * 4, line), 1)
            } else {
                (view.at(line, edge * 4), view.stride)
            };
            with_planes!(&mut frame.planes, planes => filter_line(&mut planes[0], base, step, segment_bs, &e, false));
        }
    }
    if chroma_edge {
        let cview = view.chroma(shift_y);
        // Chroma lines along the edge: 8, or 16 down a 4:2:2 vertical edge.
        let lines = if vertical { 16 >> shift_y } else { 8 };
        let position = if all_rows { edge * 4 } else { edge * 2 };
        for comp in 0..params.chroma_planes {
            let offset = params.chroma_qp_offset[comp];
            let e = edge_params(
                chroma_qp(qp_p, offset, frame.depth[1]),
                chroma_qp(q.qp, offset, frame.depth[1]),
                params,
                frame.depth[1],
            );
            for line in 0..lines {
                let segment_bs = bs[line * 4 / lines];
                if segment_bs == 0 {
                    continue;
                }
                let (base, step) = if vertical {
                    (cview.at(position, line), 1)
                } else {
                    (cview.at(line, position), cview.stride)
                };
                with_planes!(&mut frame.planes, planes => filter_line(
                    &mut planes[1 + comp],
                    base,
                    step,
                    segment_bs,
                    &e,
                    true,
                ));
            }
        }
    }
}

/// The internal edges of macroblock `addr`, in one direction.
fn filter_internal(
    frame: &mut Frame,
    view: View,
    vertical: bool,
    q: &MbInfo,
    q_motion: &MbMotion,
    params: &SliceParams,
    mvy_limit: i32,
) {
    // 4:2:2 chroma has horizontal edges between 4x4 blocks even where an
    // 8x8 luma transform has none.
    let chroma_rows = frame.chroma_shift_y == 0 && !vertical;
    for edge in 1..4 {
        if q.transform8x8 && edge % 2 == 1 && !chroma_rows {
            continue;
        }
        let mut bs = [0u8; 4];
        for (k, value) in bs.iter_mut().enumerate() {
            let (q_blk, p_blk) = if vertical {
                (k * 4 + edge, k * 4 + edge - 1)
            } else {
                (edge * 4 + k, (edge - 1) * 4 + k)
            };
            *value = if q.kind.is_intra() {
                3
            } else {
                inter_bs(q, q_motion, p_blk, q, q_motion, q_blk, false, mvy_limit)
            };
        }
        if bs != [0; 4] {
            filter_edge(frame, view, vertical, edge, bs, q.qp, q, params);
        }
    }
}

/// The macroblock edge between `q` and the macroblock `p` left of it
/// (`vertical`) or above it, of the same frame/field kind.
#[allow(clippy::too_many_arguments)]
fn filter_mb_edge(
    frame: &mut Frame,
    view: View,
    vertical: bool,
    p: &MbInfo,
    p_motion: &MbMotion,
    q: &MbInfo,
    q_motion: &MbMotion,
    params: &SliceParams,
    mvy_limit: i32,
) {
    let mixed = p.field != q.field;
    let mut bs = [0u8; 4];
    for (k, value) in bs.iter_mut().enumerate() {
        let (q_blk, p_blk) = if vertical {
            (k * 4, k * 4 + 3)
        } else {
            (k, 12 + k)
        };
        *value = if p.kind.is_intra() || q.kind.is_intra() {
            // Horizontal edges with a field macroblock filter as internal
            // ones (8.7.2.1).
            if vertical || (!p.field && !q.field) {
                4
            } else {
                3
            }
        } else {
            inter_bs(p, p_motion, p_blk, q, q_motion, q_blk, mixed, mvy_limit)
        };
    }
    if bs != [0; 4] {
        filter_edge(frame, view, vertical, 0, bs, p.qp, q, params);
    }
}

/// Deblocks the current picture in place (8.7): a frame, one field of
/// `frame`, or an MBAFF frame.
#[allow(clippy::too_many_arguments)]
pub(crate) fn deblock(
    frame: &mut Frame,
    mbs: &[MbInfo],
    motion: &[MbMotion],
    slices: &[SliceParams],
    width_mbs: usize,
    height_mbs: usize,
    structure: Structure,
    mbaff: bool,
) {
    if mbaff {
        deblock_mbaff(frame, mbs, motion, slices, width_mbs, height_mbs);
        return;
    }
    let width = frame.width;
    // A field's macroblock rows are every other storage row, its samples
    // every other line.
    let (first_row, step) = if structure.is_field() {
        (structure.parity(), 2)
    } else {
        (0, 1)
    };
    let mvy_limit = if structure.is_field() { 2 } else { 4 };
    for row in (first_row..height_mbs).step_by(step) {
        for mb_x in 0..width_mbs {
            let addr = row * width_mbs + mb_x;
            let q = &mbs[addr];
            if q.slice == 0 {
                continue;
            }
            let params = &slices[(q.slice - 1) as usize];
            if params.disable_deblocking_filter_idc == 1 {
                continue;
            }
            let cross = |nb: usize| {
                mbs[nb].slice != 0
                    && (params.disable_deblocking_filter_idc != 2 || mbs[nb].slice == q.slice)
            };
            let view = View {
                offset: first_row * width,
                stride: width * step,
                x: mb_x * 16,
                y: (row / step) * 16,
            };
            if mb_x > 0 && cross(addr - 1) {
                filter_mb_edge(
                    frame,
                    view,
                    true,
                    &mbs[addr - 1],
                    &motion[addr - 1],
                    q,
                    &motion[addr],
                    params,
                    mvy_limit,
                );
            }
            filter_internal(frame, view, true, q, &motion[addr], params, mvy_limit);
            if row >= step && cross(addr - step * width_mbs) {
                let top = addr - step * width_mbs;
                filter_mb_edge(
                    frame,
                    view,
                    false,
                    &mbs[top],
                    &motion[top],
                    q,
                    &motion[addr],
                    params,
                    mvy_limit,
                );
            }
            filter_internal(frame, view, false, q, &motion[addr], params, mvy_limit);
        }
    }
}

/// Deblocks an MBAFF frame, pair by pair, where edges between frame and
/// field macroblocks filter the lines each side has in common.
fn deblock_mbaff(
    frame: &mut Frame,
    mbs: &[MbInfo],
    motion: &[MbMotion],
    slices: &[SliceParams],
    width_mbs: usize,
    height_mbs: usize,
) {
    let width = frame.width;
    for pair in 0..height_mbs / 2 {
        for mb_x in 0..width_mbs {
            for bottom in 0..2 {
                let addr = (2 * pair + bottom) * width_mbs + mb_x;
                let q = &mbs[addr];
                if q.slice == 0 {
                    continue;
                }
                let params = &slices[(q.slice - 1) as usize];
                if params.disable_deblocking_filter_idc == 1 {
                    continue;
                }
                let cross = |nb: usize| {
                    mbs[nb].slice != 0
                        && (params.disable_deblocking_filter_idc != 2 || mbs[nb].slice == q.slice)
                };
                let view = if q.field {
                    View {
                        offset: bottom * width,
                        stride: width * 2,
                        x: mb_x * 16,
                        y: pair * 16,
                    }
                } else {
                    View {
                        offset: 0,
                        stride: width,
                        x: mb_x * 16,
                        y: pair * 32 + bottom * 16,
                    }
                };
                let mvy_limit = if q.field { 2 } else { 4 };
                // Left edge.
                let left_top = 2 * pair * width_mbs + mb_x;
                if mb_x > 0 && cross(left_top - 1) {
                    let left_top = left_top - 1;
                    if mbs[left_top].field == q.field {
                        let p = addr - 1;
                        filter_mb_edge(
                            frame,
                            view,
                            true,
                            &mbs[p],
                            &motion[p],
                            q,
                            &motion[addr],
                            params,
                            mvy_limit,
                        );
                    } else {
                        filter_mixed_left(
                            frame, view, mbs, left_top, width_mbs, addr, bottom, params,
                        );
                    }
                }
                filter_internal(frame, view, true, q, &motion[addr], params, mvy_limit);
                // Top edge.
                if pair > 0 || bottom == 1 {
                    let above_top = if pair > 0 {
                        Some((2 * pair - 2) * width_mbs + mb_x)
                    } else {
                        None
                    };
                    if !q.field
                        && bottom == 0
                        && above_top.is_some_and(|top| mbs[top].field && cross(top))
                    {
                        // A frame macroblock under a field pair filters each
                        // field's lines against that field's macroblock.
                        let above_top = above_top.unwrap();
                        for parity in 0..2 {
                            let p = above_top + parity * width_mbs;
                            filter_frame_under_field(frame, view, &mbs[p], q, parity, params);
                        }
                    } else {
                        let p = match (q.field, bottom) {
                            (false, _) => Some(addr - width_mbs),
                            (true, 0) => above_top
                                .map(|top| if mbs[top].field { top } else { top + width_mbs }),
                            (true, _) => above_top.map(|top| top + width_mbs),
                        };
                        if let Some(p) = p.filter(|&p| cross(p)) {
                            filter_mb_edge(
                                frame,
                                view,
                                false,
                                &mbs[p],
                                &motion[p],
                                q,
                                &motion[addr],
                                params,
                                mvy_limit,
                            );
                        }
                    }
                }
                filter_internal(frame, view, false, q, &motion[addr], params, mvy_limit);
            }
        }
    }
}

/// The left edge of macroblock `addr` when the pair left of it is of the
/// other frame/field kind: each line meets one of the two left macroblocks.
#[allow(clippy::too_many_arguments)]
fn filter_mixed_left(
    frame: &mut Frame,
    view: View,
    mbs: &[MbInfo],
    left_top: usize,
    width_mbs: usize,
    addr: usize,
    bottom: usize,
    params: &SliceParams,
) {
    let q = &mbs[addr];
    let left = [&mbs[left_top], &mbs[left_top + width_mbs]];
    // Eight strengths, each for two luma lines and one chroma line.
    let bs: [u8; 8] = std::array::from_fn(|i| {
        let (j, row) = if q.field {
            (i >> 2, i & 3)
        } else {
            (i & 1, bottom * 2 + (i >> 2))
        };
        if q.kind.is_intra() || left[j].kind.is_intra() {
            4
        } else {
            let q_nz = (q.nonzero >> ((i >> 1) * 4)) & 1;
            let p_nz = (left[j].nonzero >> (row * 4 + 3)) & 1;
            1 + (q_nz | p_nz) as u8
        }
    });
    // Which strength and left macroblock a line of the current macroblock
    // uses.
    let luma = |y: usize| -> (usize, usize) {
        if q.field {
            (y >> 1, y >> 3)
        } else {
            (((y >> 2) << 1) | (y & 1), y & 1)
        }
    };
    // 4:2:0 chroma lines each have their own strength; 4:2:2 chroma lines
    // pair with luma lines.
    let shift_y = frame.chroma_shift_y;
    let chroma = |y: usize| -> (usize, usize) {
        if shift_y == 0 {
            luma(y)
        } else {
            (y, if q.field { y >> 2 } else { y & 1 })
        }
    };
    for y in 0..16 {
        let (i, j) = luma(y);
        let e = edge_params(
            i32::from(left[j].qp),
            i32::from(q.qp),
            params,
            frame.depth[0],
        );
        with_planes!(&mut frame.planes, planes => filter_line(&mut planes[0], view.at(0, y), 1, bs[i], &e, false));
    }
    let cview = view.chroma(shift_y);
    for comp in 0..params.chroma_planes {
        let offset = params.chroma_qp_offset[comp];
        for y in 0..16 >> shift_y {
            let (i, j) = chroma(y);
            let e = edge_params(
                chroma_qp(left[j].qp, offset, frame.depth[1]),
                chroma_qp(q.qp, offset, frame.depth[1]),
                params,
                frame.depth[1],
            );
            with_planes!(&mut frame.planes, planes => filter_line(
                &mut planes[1 + comp],
                cview.at(0, y),
                1,
                bs[i],
                &e,
                true,
            ));
        }
    }
}

/// The top edge of a top frame macroblock under a field pair, for the lines
/// of field `parity` against that field's macroblock `p`.
fn filter_frame_under_field(
    frame: &mut Frame,
    view: View,
    p: &MbInfo,
    q: &MbInfo,
    parity: usize,
    params: &SliceParams,
) {
    let bs: [u8; 4] = std::array::from_fn(|k| {
        if p.kind.is_intra() || q.kind.is_intra() {
            3
        } else {
            1 + (((q.nonzero >> k) | (p.nonzero >> (12 + k))) & 1) as u8
        }
    });
    let field_view = View {
        offset: view.offset + parity * view.stride,
        stride: view.stride * 2,
        x: view.x,
        y: view.y / 2,
    };
    let e = edge_params(i32::from(p.qp), i32::from(q.qp), params, frame.depth[0]);
    for line in 0..16 {
        let base = field_view.at(line, 0);
        with_planes!(&mut frame.planes, planes => filter_line(
            &mut planes[0],
            base,
            field_view.stride,
            bs[line / 4],
            &e,
            false,
        ));
    }
    let cview = field_view.chroma(frame.chroma_shift_y);
    for comp in 0..params.chroma_planes {
        let offset = params.chroma_qp_offset[comp];
        let e = edge_params(
            chroma_qp(p.qp, offset, frame.depth[1]),
            chroma_qp(q.qp, offset, frame.depth[1]),
            params,
            frame.depth[1],
        );
        for line in 0..8 {
            let base = cview.at(line, 0);
            with_planes!(&mut frame.planes, planes => filter_line(
                &mut planes[1 + comp],
                base,
                cview.stride,
                bs[line / 2],
                &e,
                true,
            ));
        }
    }
}
