//! Motion vector prediction (clause 8.4.1), direct and skip motion, and the
//! reconstruction of a macroblock's samples from its prediction and residual.

use crate::error::{Res, malformed};
use crate::inter::{self, RefPlane, Weighting};
use crate::intra::{self, Neighbors};
use crate::picture::{MbKind, MbMotion, Structure, with_planes};
use crate::slice::SliceType;
use crate::slice_data::{MbType, SliceDecoder};
use crate::tables::{BLK_INDEX, BLK_XY, chroma_qp};
use crate::transform::{chroma_dc, chroma_dc422, idct4_add, idct8_add, luma_dc, scale4, scale8};

/// A neighbor partition's motion for one list: `ref_idx` is -2 when the
/// partition is not available and -1 when it does not use the list.
#[derive(Clone, Copy, Debug)]
struct NbMotion {
    ref_idx: i32,
    mv: [i32; 2],
}

const UNAVAILABLE: NbMotion = NbMotion {
    ref_idx: -2,
    mv: [0, 0],
};

/// How a co-located vector's vertical component converts to the current
/// macroblock's units (`vertMvScale`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VertScale {
    One,
    FrameToField,
    FieldToFrame,
}

/// The co-located block of direct prediction: its vector, reference index
/// (-1 for intra) and the picture that index referenced.
struct Colocated {
    mv: [i32; 2],
    ref_idx: i32,
    ref_id: i32,
    scale: VertScale,
}

fn median(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(a.min(b).max(c))
}

fn min_positive(x: i32, y: i32) -> i32 {
    if x >= 0 && y >= 0 { x.min(y) } else { x.max(y) }
}

impl SliceDecoder<'_> {
    fn nb_motion(&self, list: usize, x: isize, y: isize) -> NbMotion {
        self.nb_motion_at(list, self.nb4(x, y))
    }

    fn nb_motion_at(&self, list: usize, nb: Option<(usize, usize)>) -> NbMotion {
        let Some((addr, blk)) = nb else {
            return UNAVAILABLE;
        };
        let motion = &self.motion[addr];
        if addr != self.mb_addr && motion.intra {
            return NbMotion {
                ref_idx: -1,
                mv: [0, 0],
            };
        }
        let b8 = (blk / 8) * 2 + (blk % 4) / 2;
        let ref_idx = i32::from(motion.ref_idx[list][b8]);
        if ref_idx < 0 {
            return NbMotion {
                ref_idx: -1,
                mv: [0, 0],
            };
        }
        let mv = motion.mv[list][blk];
        let mut nb = NbMotion {
            ref_idx,
            mv: [i32::from(mv[0]), i32::from(mv[1])],
        };
        // In an MBAFF frame a neighbor of the other kind is converted to the
        // current macroblock's frame or field units (8.4.1.3.1).
        if self.field_mismatch(addr) {
            if self.mb_field {
                nb.ref_idx *= 2;
                nb.mv[1] /= 2;
            } else {
                nb.ref_idx >>= 1;
                nb.mv[1] *= 2;
            }
        }
        nb
    }

    /// Neighbor C of a partition at (x, y) of width w, replaced by D when it
    /// is not available (8.4.1.3.2).
    fn nb_motion_c(&self, list: usize, x: usize, y: usize, w: usize) -> NbMotion {
        let cx = x + w;
        let inside_unavailable =
            y >= 1 && cx < 4 && BLK_INDEX[(y - 1) * 4 + cx] > BLK_INDEX[y * 4 + x];
        let c = if inside_unavailable {
            UNAVAILABLE
        } else {
            self.nb_motion(list, cx as isize, y as isize - 1)
        };
        if c.ref_idx == -2 {
            self.nb_motion_at(list, self.nb4_d(x as isize, y as isize))
        } else {
            c
        }
    }

    /// `mvpLX` for the partition at (x, y), w x h (4x4 units). `shape` 1
    /// (16x8) and 2 (8x16) select the directional predictions for
    /// macroblock partition `part`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_mv(
        &self,
        list: usize,
        x: usize,
        y: usize,
        w: usize,
        _h: usize,
        ref_idx: i8,
        shape: u8,
        part: usize,
    ) -> [i32; 2] {
        let ref_idx = i32::from(ref_idx);
        let a = self.nb_motion(list, x as isize - 1, y as isize);
        let mut b = self.nb_motion(list, x as isize, y as isize - 1);
        let mut c = self.nb_motion_c(list, x, y, w);
        match (shape, part) {
            (1, 0) if b.ref_idx == ref_idx => return b.mv,
            (1, 1) if a.ref_idx == ref_idx => return a.mv,
            (2, 0) if a.ref_idx == ref_idx => return a.mv,
            (2, 1) if c.ref_idx == ref_idx => return c.mv,
            _ => {}
        }
        if b.ref_idx == -2 && c.ref_idx == -2 && a.ref_idx != -2 {
            b = a;
            c = a;
        }
        let matches = [a, b, c].iter().filter(|n| n.ref_idx == ref_idx).count();
        if matches == 1 {
            for n in [a, b, c] {
                if n.ref_idx == ref_idx {
                    return n.mv;
                }
            }
        }
        [
            median(a.mv[0], b.mv[0], c.mv[0]),
            median(a.mv[1], b.mv[1], c.mv[1]),
        ]
    }

    fn ref_id(&self, list: usize, ref_idx: i32) -> Res<i32> {
        self.ref_list(list)
            .get(ref_idx as usize)
            .map(|r| r.id)
            .ok_or_else(|| malformed("prediction references a missing reference picture"))
    }

    pub(crate) fn p_skip_motion(&mut self) -> Res<()> {
        let a = self.nb_motion(0, -1, 0);
        let b = self.nb_motion(0, 0, -1);
        let zero = a.ref_idx == -2
            || b.ref_idx == -2
            || (a.ref_idx == 0 && a.mv == [0, 0])
            || (b.ref_idx == 0 && b.mv == [0, 0]);
        let mv = if zero {
            [0, 0]
        } else {
            self.predict_mv(0, 0, 0, 4, 4, 0, 0, 0)
        };
        let id = self.ref_id(0, 0)?;
        let motion = &mut self.motion[self.mb_addr];
        motion.ref_idx[0] = [0; 4];
        motion.ref_id[0] = [id; 4];
        motion.mv[0] = [[mv[0] as i16, mv[1] as i16]; 16];
        Ok(())
    }

    /// The co-located motion of 8x8 block `b8` (8.4.1.2.1), for the
    /// 4x4 block `blk` (raster) of the current macroblock.
    fn colocated(&self, b8: usize, blk: usize) -> Res<Colocated> {
        let col_pic = self.refs[1]
            .first()
            .ok_or_else(|| malformed("direct prediction without a list 1 reference"))?;
        let width = self.width_mbs;
        let (x8, y8) = (b8 % 2, b8 / 2);
        let col_field =
            col_pic.field_picture || col_pic.motion.get(self.mb_addr).is_some_and(|m| m.field);
        let corner = |row: usize| row * 4 + x8 * 3;
        let (addr, col_b8, col_blk, scale) = if col_field && !self.mb_field {
            // A frame macroblock from a field: the field whose POC is
            // closest, its rows covering the current macroblock's.
            let poc = self.tools.poc;
            let [top, bottom] = col_pic.field_poc;
            let parity = usize::from(
                (i64::from(top) - i64::from(poc)).abs()
                    >= (i64::from(bottom) - i64::from(poc)).abs(),
            );
            let half = self.mb_y & 1;
            (
                ((self.mb_y & !1) + parity) * width + self.mb_x,
                half * 2 + x8,
                corner(half * 2 + y8),
                VertScale::FieldToFrame,
            )
        } else if col_field {
            // Field to field: the same macroblock of the co-located field,
            // which a field picture finds in its own rows unless the field
            // is of the other parity.
            let mut row = self.mb_y;
            if self.structure.is_field()
                && col_pic.field_picture
                && col_pic.structure.parity() != self.structure.parity()
            {
                row = (row & !1) + col_pic.structure.parity();
            }
            let col_blk = if self.sps.direct_8x8_inference {
                corner(y8 * 3)
            } else {
                blk
            };
            (row * width + self.mb_x, b8, col_blk, VertScale::One)
        } else if self.mb_field {
            // A field macroblock from a frame: the two frame macroblocks
            // covering its rows.
            (
                ((self.mb_y & !1) + y8) * width + self.mb_x,
                y8 * 2 + x8,
                corner(y8 * 2),
                VertScale::FrameToField,
            )
        } else {
            let col_blk = if self.sps.direct_8x8_inference {
                corner(y8 * 3)
            } else {
                blk
            };
            (self.mb_addr, b8, col_blk, VertScale::One)
        };
        let col = col_pic
            .motion
            .get(addr)
            .copied()
            .unwrap_or_else(MbMotion::default);
        if col.intra {
            return Ok(Colocated {
                mv: [0, 0],
                ref_idx: -1,
                ref_id: -1,
                scale,
            });
        }
        let list = if col.ref_idx[0][col_b8] >= 0 { 0 } else { 1 };
        let mv = col.mv[list][col_blk];
        Ok(Colocated {
            mv: [i32::from(mv[0]), i32::from(mv[1])],
            ref_idx: i32::from(col.ref_idx[list][col_b8]),
            ref_id: col.ref_id[list][col_b8],
            scale,
        })
    }

    /// The 4x4 blocks (raster) of 8x8 block `b8`.
    fn blocks_of(b8: usize) -> [usize; 4] {
        let bx = (b8 % 2) * 2;
        let by = (b8 / 2) * 2;
        std::array::from_fn(|k| (by + k / 2) * 4 + bx + k % 2)
    }

    /// Direct-mode motion for the 8x8 blocks in `mask` (8.4.1.2).
    pub(crate) fn direct_motion(&mut self, mask: u8) -> Res<()> {
        if self.hdr.direct_spatial_mv_pred {
            self.spatial_direct(mask)
        } else {
            self.temporal_direct(mask)
        }
    }

    fn spatial_direct(&mut self, mask: u8) -> Res<()> {
        let mut refs = [0i32; 2];
        for (list, value) in refs.iter_mut().enumerate() {
            let a = self.nb_motion(list, -1, 0);
            let b = self.nb_motion(list, 0, -1);
            let c = self.nb_motion_c(list, 0, 0, 4);
            *value = min_positive(a.ref_idx, min_positive(b.ref_idx, c.ref_idx));
        }
        let direct_zero = refs[0] < 0 && refs[1] < 0;
        if direct_zero {
            refs = [0, 0];
        }
        let mut mvp = [[0i32; 2]; 2];
        for list in 0..2 {
            if refs[list] >= 0 && !direct_zero {
                mvp[list] = self.predict_mv(list, 0, 0, 4, 4, refs[list] as i8, 0, 0);
            }
        }
        let col_short_term = self.refs[1].first().is_some_and(|r| !r.long_term);
        let ids = [
            if refs[0] >= 0 {
                self.ref_id(0, refs[0])?
            } else {
                -1
            },
            if refs[1] >= 0 {
                self.ref_id(1, refs[1])?
            } else {
                -1
            },
        ];
        for b8 in 0..4 {
            if mask & (1 << b8) == 0 {
                continue;
            }
            for blk in Self::blocks_of(b8) {
                let col = self.colocated(b8, blk)?;
                let col_zero = col_short_term
                    && col.ref_idx == 0
                    && (-1..=1).contains(&col.mv[0])
                    && (-1..=1).contains(&col.mv[1]);
                for list in 0..2 {
                    let mv = if direct_zero || refs[list] < 0 || (refs[list] == 0 && col_zero) {
                        [0, 0]
                    } else {
                        mvp[list]
                    };
                    self.motion[self.mb_addr].mv[list][blk] = [mv[0] as i16, mv[1] as i16];
                }
            }
            let motion = &mut self.motion[self.mb_addr];
            for list in 0..2 {
                motion.ref_idx[list][b8] = refs[list].max(-1) as i8;
                motion.ref_id[list][b8] = ids[list];
            }
        }
        Ok(())
    }

    /// `refIdxL0` of temporal direct prediction: the lowest index in the
    /// current list 0 of the picture the co-located block referenced, as a
    /// frame for frame macroblocks and as a field for field macroblocks.
    fn map_col_to_list0(&self, col: &Colocated) -> i32 {
        if col.ref_idx < 0 {
            return 0;
        }
        let target = if self.mb_field {
            if col.ref_id & 3 == Structure::Frame as i32 {
                (col.ref_id & !3) | Structure::field(self.parity()) as i32
            } else {
                col.ref_id
            }
        } else {
            col.ref_id | 3
        };
        self.ref_list(0)
            .iter()
            .position(|r| r.id == target)
            .unwrap_or(0) as i32
    }

    fn temporal_direct(&mut self, mask: u8) -> Res<()> {
        let id1 = self.ref_id(1, 0)?;
        let mbaff_field = self.mb_field && self.structure == Structure::Frame;
        for b8 in 0..4 {
            if mask & (1 << b8) == 0 {
                continue;
            }
            let mut ref0 = 0i32;
            for blk in Self::blocks_of(b8) {
                let col = self.colocated(b8, blk)?;
                ref0 = self.map_col_to_list0(&col);
                let mut mv_col = col.mv;
                match col.scale {
                    VertScale::One => {}
                    VertScale::FrameToField => mv_col[1] /= 2,
                    VertScale::FieldToFrame => mv_col[1] *= 2,
                }
                let dist_scale = if mbaff_field {
                    &self.tools.dist_scale_field[self.mb_y & 1]
                } else {
                    &self.tools.dist_scale
                };
                let (mv0, mv1) = match dist_scale.get(ref0 as usize).copied().flatten() {
                    Some(dsf) => {
                        let mv0 = [(dsf * mv_col[0] + 128) >> 8, (dsf * mv_col[1] + 128) >> 8];
                        (mv0, [mv0[0] - mv_col[0], mv0[1] - mv_col[1]])
                    }
                    None => (mv_col, [0, 0]),
                };
                let motion = &mut self.motion[self.mb_addr];
                motion.mv[0][blk] = [mv0[0] as i16, mv0[1] as i16];
                motion.mv[1][blk] = [mv1[0] as i16, mv1[1] as i16];
            }
            let id0 = self.ref_id(0, ref0)?;
            let motion = &mut self.motion[self.mb_addr];
            motion.ref_idx[0][b8] = ref0 as i8;
            motion.ref_idx[1][b8] = 0;
            motion.ref_id[0][b8] = id0;
            motion.ref_id[1][b8] = id1;
        }
        Ok(())
    }

    /// The weighting of a prediction from `ref_idx` = (L0, L1), each -1 when
    /// unused, for component `comp`.
    fn weighting(&self, ref_idx: [i32; 2], comp: usize) -> Weighting {
        let mbaff_field = self.mb_field && self.structure == Structure::Frame;
        let explicit = match self.hdr.slice_type {
            SliceType::P => self.pps.weighted_pred,
            SliceType::B => self.pps.weighted_bipred_idc == 1,
            SliceType::I => false,
        };
        if explicit {
            let Some(table) = &self.hdr.weights else {
                return Weighting::Default;
            };
            let log_wd = if comp == 0 {
                table.luma_log2_denom
            } else {
                table.chroma_log2_denom
            };
            let mut w = [0; 2];
            let mut o = [0; 2];
            for list in 0..2 {
                if ref_idx[list] < 0 {
                    continue;
                }
                // MBAFF field macroblocks share their frame's weights.
                let index = ref_idx[list] >> i32::from(mbaff_field);
                let Some(entry) = table.lists[list].get(index as usize) else {
                    return Weighting::Default;
                };
                let (weight, offset) = if comp == 0 {
                    entry.luma
                } else {
                    entry.chroma[comp - 1]
                };
                w[list] = weight;
                // Offsets are in 8-bit units (clause 8.4.2.3.2).
                o[list] = offset << (self.frame.depth(comp) - 8);
            }
            return Weighting::Weighted { log_wd, w, o };
        }
        if self.hdr.slice_type == SliceType::B
            && self.pps.weighted_bipred_idc == 2
            && ref_idx[0] >= 0
            && ref_idx[1] >= 0
        {
            let implicit = if mbaff_field {
                &self.tools.implicit_field[self.mb_y & 1]
            } else {
                &self.tools.implicit
            };
            let (w0, w1) = implicit[ref_idx[0] as usize][ref_idx[1] as usize];
            return Weighting::Weighted {
                log_wd: 5,
                w: [w0, w1],
                o: [0, 0],
            };
        }
        Weighting::Default
    }

    /// Motion-compensates one block (4x4 units) of the current macroblock.
    fn mc_block(&mut self, x4: usize, y4: usize, w4: usize, h4: usize) -> Res<()> {
        let motion = self.motion[self.mb_addr];
        let b8 = (y4 / 2) * 2 + x4 / 2;
        let blk = y4 * 4 + x4;
        let ref_idx = [
            i32::from(motion.ref_idx[0][b8]),
            i32::from(motion.ref_idx[1][b8]),
        ];
        let (offset, stride, x0, y0) = self.luma_view();
        let (coffset, cstride, cx0, cy0) = self.chroma_view();
        let px = x0 + x4 * 4;
        let py = y0 + y4 * 4;
        let (w, h) = (w4 * 4, h4 * 4);
        // Chroma is half the luma width, and half (4:2:0) or all (4:2:2)
        // of its height.
        let shift_y = self.frame.chroma_shift_y;
        let (cw, ch) = (w / 2, h >> shift_y);
        let mut luma = [[0i32; 256]; 2];
        let mut chroma = [[[0i32; 128]; 2]; 2];
        let mut used = [false; 2];
        let parity = self.parity();
        // A 4:0:0 picture keeps its neutral chroma planes untouched.
        let chroma_planes = if self.sps.monochrome { 0 } else { 2 };
        for list in 0..2 {
            if ref_idx[list] < 0 {
                continue;
            }
            let reference = self
                .ref_list(list)
                .get(ref_idx[list] as usize)
                .ok_or_else(|| malformed("prediction references a missing reference picture"))?;
            used[list] = true;
            let mv = [
                i32::from(motion.mv[list][blk][0]),
                i32::from(motion.mv[list][blk][1]),
            ];
            let frame = &reference.frame;
            if frame.depth != self.frame.depth || frame.chroma_shift_y != shift_y {
                return Err(malformed(
                    "inter prediction references a picture of another bit depth or chroma format",
                ));
            }
            // A field reference is every other line of its frame.
            let (field, ref_parity) = match reference.structure {
                Structure::Frame => (false, 0),
                structure => (true, structure.parity()),
            };
            // Where plane `index` of the reference is: offset, stride, width
            // and height.
            let geometry = |index: usize| {
                let (width, height) = (frame.stride(index), frame.plane_height(index));
                if field {
                    (ref_parity * width, width * 2, width, height / 2)
                } else {
                    (0, width, width, height)
                }
            };
            // The chroma vector in eighth chroma samples. A 4:2:0 field
            // predicting from the field of the other parity shifts it by a
            // quarter chroma line (Table 8-9); 4:2:2 chroma has the luma's
            // vertical resolution, so its vertical quarter samples double.
            let chroma_mv = if shift_y == 0 {
                [mv[0], mv[1] * 2]
            } else if field {
                [mv[0], mv[1] + 2 * (parity as i32 - ref_parity as i32)]
            } else {
                mv
            };
            with_planes!(&frame.planes, planes => {
                let plane = |index: usize| {
                    let (offset, stride, width, height) = geometry(index);
                    RefPlane {
                        samples: &planes[index][..],
                        offset,
                        stride,
                        width,
                        height,
                        depth: frame.depth(index),
                    }
                };
                inter::luma(
                    plane(0),
                    px as isize,
                    py as isize,
                    mv,
                    w,
                    h,
                    &mut luma[list],
                );
                for c in 0..chroma_planes {
                    inter::chroma(
                        plane(1 + c),
                        (cx0 + x4 * 2) as isize,
                        (cy0 + ((y4 * 4) >> shift_y)) as isize,
                        chroma_mv,
                        cw,
                        ch,
                        &mut chroma[list][c],
                    );
                }
            });
        }
        if !used[0] && !used[1] {
            return Err(malformed("inter block predicts from neither list"));
        }
        let luma_weighting = self.weighting(ref_idx, 0);
        with_planes!(&mut self.frame.planes, planes => inter::combine(
            used[0].then_some(&luma[0][..]),
            used[1].then_some(&luma[1][..]),
            luma_weighting,
            w,
            h,
            16,
            &mut planes[0][offset + py * stride + px..],
            stride,
            self.frame.depth[0],
        ));
        let (cpx, cpy) = (cx0 + x4 * 2, cy0 + ((y4 * 4) >> shift_y));
        for c in 0..chroma_planes {
            let weighting = self.weighting(ref_idx, 1 + c);
            with_planes!(&mut self.frame.planes, planes => inter::combine(
                used[0].then_some(&chroma[0][c][..]),
                used[1].then_some(&chroma[1][c][..]),
                weighting,
                cw,
                ch,
                8,
                &mut planes[1 + c][coffset + cpy * cstride + cpx..],
                cstride,
                self.frame.depth[1],
            ));
        }
        Ok(())
    }

    fn same_motion(&self, a: usize, b: usize) -> bool {
        let motion = &self.motion[self.mb_addr];
        let b8 = |blk: usize| (blk / 8) * 2 + (blk % 4) / 2;
        (0..2).all(|list| {
            motion.ref_idx[list][b8(a)] == motion.ref_idx[list][b8(b)]
                && (motion.ref_idx[list][b8(a)] < 0 || motion.mv[list][a] == motion.mv[list][b])
        })
    }

    pub(crate) fn reconstruct_inter(&mut self, _mb_type: &MbType) -> Res<()> {
        // Partitions with equal motion predict identically block by block, so
        // the largest uniform blocks are predicted at once.
        let uniform8: [bool; 4] = std::array::from_fn(|b8| {
            let base = (b8 / 2) * 8 + (b8 % 2) * 2;
            [base + 1, base + 4, base + 5]
                .iter()
                .all(|&blk| self.same_motion(base, blk))
        });
        if uniform8.iter().all(|&u| u) && [2, 8, 10].iter().all(|&blk| self.same_motion(0, blk)) {
            self.mc_block(0, 0, 4, 4)?;
        } else {
            for b8 in 0..4 {
                let (x, y) = ((b8 % 2) * 2, (b8 / 2) * 2);
                if uniform8[b8] {
                    self.mc_block(x, y, 2, 2)?;
                } else {
                    for k in 0..4 {
                        self.mc_block(x + k % 2, y + k / 2, 1, 1)?;
                    }
                }
            }
        }
        self.add_luma_residual(false)?;
        self.add_chroma_residual(false);
        Ok(())
    }

    /// `QP'Y` of the current macroblock, which dequantizes its luma.
    fn luma_qp(&self) -> i32 {
        i32::from(self.mbs[self.mb_addr].qp) + self.qp_bd_offset()
    }

    fn add_luma_residual(&mut self, intra: bool) -> Res<()> {
        let qp = self.luma_qp();
        let depth = self.frame.depth[0];
        let (offset, stride, x0, y0) = self.luma_view();
        if self.mbs[self.mb_addr].transform8x8 {
            let scale = &self.scale8[usize::from(!intra)];
            for b8 in 0..4 {
                if self.coeffs.luma8_nz & (1 << b8) != 0 {
                    scale8(&mut self.coeffs.luma8[b8], scale, qp);
                    let (x, y) = (x0 + (b8 % 2) * 8, y0 + (b8 / 2) * 8);
                    with_planes!(&mut self.frame.planes, planes => idct8_add(
                        &self.coeffs.luma8[b8],
                        &mut planes[0][offset + y * stride + x..],
                        stride,
                        depth,
                    ));
                }
            }
        } else {
            let scale = &self.scale4[if intra { 0 } else { 3 }];
            for blk in 0..16 {
                if self.coeffs.luma_nz & (1 << blk) != 0 {
                    scale4(&mut self.coeffs.luma[blk], scale, qp, false);
                    let (x, y) = (x0 + (blk % 4) * 4, y0 + (blk / 4) * 4);
                    with_planes!(&mut self.frame.planes, planes => idct4_add(
                        &self.coeffs.luma[blk],
                        &mut planes[0][offset + y * stride + x..],
                        stride,
                        depth,
                    ));
                }
            }
        }
        Ok(())
    }

    /// `QP'C` of chroma component `comp` (clause 8.5.8).
    fn chroma_qp(&self, comp: usize) -> i32 {
        let offset = if comp == 0 {
            self.pps.chroma_qp_index_offset
        } else {
            self.pps.second_chroma_qp_index_offset
        };
        let bd = self.qp_bd_offset();
        chroma_qp(i32::from(self.mbs[self.mb_addr].qp) + offset, bd) + bd
    }

    fn add_chroma_residual(&mut self, intra: bool) {
        let (offset, cstride, x0, y0) = self.chroma_view();
        let depth = self.frame.depth[1];
        for comp in 0..2 {
            let dc_nz = self.coeffs.chroma_dc_nz[comp];
            let ac_nz = self.coeffs.chroma_ac_nz[comp];
            if !dc_nz && ac_nz == 0 {
                continue;
            }
            let qp = self.chroma_qp(comp);
            let scale = &self.scale4[if intra { 1 + comp } else { 4 + comp }];
            let blocks = self.mb_height_c() / 2;
            let mut dc = self.coeffs.chroma_dc[comp];
            if dc_nz {
                if blocks == 8 {
                    chroma_dc422(&mut dc, scale, qp);
                } else {
                    let mut dc4 = [dc[0], dc[1], dc[2], dc[3]];
                    chroma_dc(&mut dc4, scale, qp);
                    dc[..4].copy_from_slice(&dc4);
                }
            }
            for blk in 0..blocks {
                if dc[blk] == 0 && ac_nz & (1 << blk) == 0 {
                    continue;
                }
                let block = &mut self.coeffs.chroma_ac[comp][blk];
                if ac_nz & (1 << blk) != 0 {
                    scale4(block, scale, qp, true);
                }
                block[0] = dc[blk];
                let (x, y) = (x0 + (blk % 2) * 4, y0 + (blk / 2) * 4);
                with_planes!(&mut self.frame.planes, planes => idct4_add(
                    block,
                    &mut planes[1 + comp][offset + y * cstride + x..],
                    cstride,
                    depth,
                ));
                // Mark the block so `Coeffs::clear` zeroes it.
                self.coeffs.chroma_ac_nz[comp] |= 1 << blk;
            }
        }
    }

    /// Whether the sample at (`xn`, `yn`) relative to the current
    /// macroblock may be used for intra prediction.
    fn intra_sample(&self, xn: isize, yn: isize, chroma: bool) -> bool {
        self.intra_avail(self.locate(xn, yn, chroma).map(|(addr, _, _)| addr))
    }

    /// Whether the `n` samples left of rows `y`.. may be used for intra
    /// prediction; in an MBAFF frame they can come from two macroblocks.
    fn intra_left(&self, y: isize, n: isize, chroma: bool) -> bool {
        if !self.hdr.mbaff {
            return self.intra_sample(-1, y, chroma);
        }
        (y..y + n).all(|row| self.intra_sample(-1, row, chroma))
    }

    /// The neighbors an `n`x`n` luma block at (`x`, `y`) (4x4 units) of the
    /// current macroblock predicts from.
    fn block_neighbors(&self, x: usize, y: usize, n: usize) -> Neighbors {
        let (xs, ys) = (x as isize * 4, y as isize * 4);
        let size = n as isize * 4;
        let top_right = if y > 0 && x + n < 4 {
            // Inside the macroblock: decoded only if earlier in block order.
            BLK_INDEX[(y - 1) * 4 + x + n] < BLK_INDEX[y * 4 + x]
        } else if y > 0 {
            false
        } else {
            self.intra_sample(xs + size, -1, false)
        };
        let left = x > 0 || self.intra_left(ys, size, false);
        Neighbors {
            left,
            left_lower: left,
            top: y > 0 || self.intra_sample(xs, -1, false),
            top_right,
            top_left: match (x > 0, y > 0) {
                (true, true) => true,
                _ => self.intra_sample(xs - 1, ys - 1, false),
            },
        }
    }

    pub(crate) fn reconstruct_intra(&mut self, mb_type: &MbType) -> Res<()> {
        let a = self.intra_left(0, 16, false);
        let b = self.intra_sample(0, -1, false);
        let d = self.intra_sample(-1, -1, false);
        let (offset, stride, x0, y0) = self.luma_view();
        let qp = self.luma_qp();
        let depth = self.frame.depth[0];
        match (mb_type, self.mbs[self.mb_addr].kind) {
            (MbType::I16x16 { mode, .. }, _) => {
                let avail = Neighbors {
                    left: a,
                    left_lower: a,
                    top: b,
                    top_right: false,
                    top_left: d,
                };
                if !intra16x16_mode_available(*mode, a, b, d) {
                    return Err(malformed("Intra_16x16 prediction uses unavailable samples"));
                }
                with_planes!(&mut self.frame.planes, planes => intra::predict16x16(&mut planes[0][offset..], stride, x0, y0, *mode, avail, depth));
                let mut dc = self.coeffs.luma_dc;
                if self.coeffs.luma_dc_nz {
                    luma_dc(&mut dc, &self.scale4[0], qp);
                }
                let scale = &self.scale4[0];
                for blk in 0..16 {
                    let ac = self.coeffs.luma_nz & (1 << blk) != 0;
                    if dc[blk] == 0 && !ac {
                        continue;
                    }
                    let block = &mut self.coeffs.luma[blk];
                    if ac {
                        scale4(block, scale, qp, true);
                    }
                    block[0] = dc[blk];
                    let (x, y) = (x0 + (blk % 4) * 4, y0 + (blk / 4) * 4);
                    with_planes!(&mut self.frame.planes, planes => idct4_add(block, &mut planes[0][offset + y * stride + x..], stride, depth));
                    self.coeffs.luma_nz |= 1 << blk;
                }
            }
            (_, MbKind::I8x8) => {
                let scale = &self.scale8[0];
                for b8 in 0..4 {
                    let (bx, by) = ((b8 % 2) * 2, (b8 / 2) * 2);
                    let avail = self.block_neighbors(bx, by, 2);
                    let mode = self.mbs[self.mb_addr].intra_modes[by * 4 + bx];
                    check_directional(mode, avail)?;
                    let (x, y) = (x0 + bx * 4, y0 + by * 4);
                    with_planes!(&mut self.frame.planes, planes => intra::predict8x8(&mut planes[0][offset..], stride, x, y, mode, avail, depth));
                    if self.coeffs.luma8_nz & (1 << b8) != 0 {
                        scale8(&mut self.coeffs.luma8[b8], scale, qp);
                        with_planes!(&mut self.frame.planes, planes => idct8_add(
                            &self.coeffs.luma8[b8],
                            &mut planes[0][offset + y * stride + x..],
                            stride,
                            depth,
                        ));
                    }
                }
            }
            _ => {
                let scale = &self.scale4[0];
                for k in 0..16 {
                    let (bx, by) = (usize::from(BLK_XY[k].0), usize::from(BLK_XY[k].1));
                    let avail = self.block_neighbors(bx, by, 1);
                    let raster = by * 4 + bx;
                    let mode = self.mbs[self.mb_addr].intra_modes[raster];
                    check_directional(mode, avail)?;
                    let (x, y) = (x0 + bx * 4, y0 + by * 4);
                    with_planes!(&mut self.frame.planes, planes => intra::predict4x4(&mut planes[0][offset..], stride, x, y, mode, avail, depth));
                    if self.coeffs.luma_nz & (1 << raster) != 0 {
                        scale4(&mut self.coeffs.luma[raster], scale, qp, false);
                        with_planes!(&mut self.frame.planes, planes => idct4_add(
                            &self.coeffs.luma[raster],
                            &mut planes[0][offset + y * stride + x..],
                            stride,
                            depth,
                        ));
                    }
                }
            }
        }
        if self.sps.monochrome {
            return Ok(());
        }
        let mode = self.mbs[self.mb_addr].chroma_pred_mode;
        // Chroma DC predicts each 4x4 block from its own rows, so an MBAFF
        // frame can use half of the left column.
        let half = (self.mb_height_c() / 2) as isize;
        let left_upper = self.intra_left(0, half, true);
        let left_lower = self.intra_left(half, half, true);
        let left = left_upper && left_lower;
        let top = self.intra_sample(0, -1, true);
        let top_left = self.intra_sample(-1, -1, true);
        if !intra_chroma_mode_available(mode, left, top, top_left) {
            return Err(malformed(
                "chroma intra prediction uses unavailable samples",
            ));
        }
        let avail = Neighbors {
            left: if mode == 0 { left_upper } else { left },
            left_lower: if mode == 0 { left_lower } else { left },
            top,
            top_right: false,
            top_left,
        };
        let (offset, cstride, cx0, cy0) = self.chroma_view();
        let height_c = self.mb_height_c();
        for comp in 0..2 {
            with_planes!(&mut self.frame.planes, planes => intra::predict_chroma(
                &mut planes[1 + comp][offset..],
                cstride,
                cx0,
                cy0,
                height_c,
                mode,
                avail,
                self.frame.depth[1],
            ));
        }
        self.add_chroma_residual(true);
        Ok(())
    }
}

/// Rejects a 4x4 or 8x8 mode whose reference samples are not available.
fn check_directional(mode: u8, avail: Neighbors) -> Res<()> {
    let ok = match mode {
        0 | 3 | 7 => avail.top,
        1 | 8 => avail.left,
        2 => true,
        _ => avail.top && avail.left && avail.top_left,
    };
    if ok {
        Ok(())
    } else {
        Err(malformed("intra prediction mode uses unavailable samples"))
    }
}

/// Whether an Intra_16x16 prediction mode (clause 8.3.3) has the neighbouring
/// samples it reads: vertical needs the top, horizontal the left, and plane
/// all three of left, top and top-left. DC works with any neighbours.
#[inline]
fn intra16x16_mode_available(mode: u8, left: bool, top: bool, top_left: bool) -> bool {
    match mode {
        0 => top,
        1 => left,
        3 => left && top && top_left,
        _ => true,
    }
}

/// Whether an intra chroma prediction mode (clause 8.3.4) has the neighbouring
/// samples it reads: horizontal needs the left, vertical the top, and plane all
/// three of left, top and top-left. DC works with any neighbours.
#[inline]
fn intra_chroma_mode_available(mode: u8, left: bool, top: bool, top_left: bool) -> bool {
    match mode {
        1 => left,
        2 => top,
        3 => left && top && top_left,
        _ => true,
    }
}
