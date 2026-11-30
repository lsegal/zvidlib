//! Motion vector prediction (clause 8.4.1), direct and skip motion, and the
//! reconstruction of a macroblock's samples from its prediction and residual.

use crate::error::{Res, malformed};
use crate::inter::{self, RefPlane, Weighting};
use crate::intra::{self, Neighbors};
use crate::picture::MbKind;
use crate::slice::SliceType;
use crate::slice_data::{MbType, SliceDecoder};
use crate::tables::{BLK_INDEX, BLK_XY, CHROMA_QP};
use crate::transform::{chroma_dc, idct4_add, idct8_add, luma_dc, scale4, scale8};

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

fn median(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(a.min(b).max(c))
}

fn min_positive(x: i32, y: i32) -> i32 {
    if x >= 0 && y >= 0 { x.min(y) } else { x.max(y) }
}

impl SliceDecoder<'_> {
    fn nb_motion(&self, list: usize, x: isize, y: isize) -> NbMotion {
        let Some((addr, blk)) = self.nb4(x, y) else {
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
        NbMotion {
            ref_idx,
            mv: [i32::from(mv[0]), i32::from(mv[1])],
        }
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
            self.nb_motion(list, x as isize - 1, y as isize - 1)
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
        self.refs[list]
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

    /// The co-located motion for 4x4 block `blk` (raster): (mvCol,
    /// refIdxCol, the picture refIdxCol references).
    fn colocated(&self, blk: usize) -> Res<([i32; 2], i32, i32)> {
        let col_pic = self.refs[1]
            .first()
            .ok_or_else(|| malformed("direct prediction without a list 1 reference"))?;
        let col = &col_pic.motion[self.mb_addr];
        if col.intra {
            return Ok(([0, 0], -1, -1));
        }
        let b8 = (blk / 8) * 2 + (blk % 4) / 2;
        let list = if col.ref_idx[0][b8] >= 0 { 0 } else { 1 };
        let mv = col.mv[list][blk];
        Ok((
            [i32::from(mv[0]), i32::from(mv[1])],
            i32::from(col.ref_idx[list][b8]),
            col.ref_id[list][b8],
        ))
    }

    /// The 4x4 blocks of 8x8 block `b8` and the co-located block each takes
    /// its motion from.
    fn direct_blocks(&self, b8: usize) -> [(usize, usize); 4] {
        let bx = (b8 % 2) * 2;
        let by = (b8 / 2) * 2;
        let corner = (by / 2) * 3 * 4 + (bx / 2) * 3;
        std::array::from_fn(|k| {
            let blk = (by + k / 2) * 4 + bx + k % 2;
            (
                blk,
                if self.sps.direct_8x8_inference {
                    corner
                } else {
                    blk
                },
            )
        })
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
            for (blk, col_blk) in self.direct_blocks(b8) {
                let (mv_col, ref_col, _) = self.colocated(col_blk)?;
                let col_zero = col_short_term
                    && ref_col == 0
                    && (-1..=1).contains(&mv_col[0])
                    && (-1..=1).contains(&mv_col[1]);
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

    fn temporal_direct(&mut self, mask: u8) -> Res<()> {
        let id1 = self.ref_id(1, 0)?;
        for b8 in 0..4 {
            if mask & (1 << b8) == 0 {
                continue;
            }
            let mut ref0 = 0i32;
            for (blk, col_blk) in self.direct_blocks(b8) {
                let (mv_col, ref_col, col_id) = self.colocated(col_blk)?;
                ref0 = if ref_col < 0 {
                    0
                } else {
                    self.refs[0]
                        .iter()
                        .position(|r| r.id == col_id)
                        .unwrap_or(0) as i32
                };
                let (mv0, mv1) = match self.tools.dist_scale.get(ref0 as usize).copied().flatten() {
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
                let Some(entry) = table.lists[list].get(ref_idx[list] as usize) else {
                    return Weighting::Default;
                };
                let (weight, offset) = if comp == 0 {
                    entry.luma
                } else {
                    entry.chroma[comp - 1]
                };
                w[list] = weight;
                o[list] = offset;
            }
            return Weighting::Weighted { log_wd, w, o };
        }
        if self.hdr.slice_type == SliceType::B
            && self.pps.weighted_bipred_idc == 2
            && ref_idx[0] >= 0
            && ref_idx[1] >= 0
        {
            let (w0, w1) = self.tools.implicit[ref_idx[0] as usize][ref_idx[1] as usize];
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
        let px = self.mb_x * 16 + x4 * 4;
        let py = self.mb_y * 16 + y4 * 4;
        let (w, h) = (w4 * 4, h4 * 4);
        let mut luma = [[0i32; 256]; 2];
        let mut chroma = [[[0i32; 64]; 2]; 2];
        let mut used = [false; 2];
        for list in 0..2 {
            if ref_idx[list] < 0 {
                continue;
            }
            let reference = self.refs[list]
                .get(ref_idx[list] as usize)
                .ok_or_else(|| malformed("prediction references a missing reference picture"))?;
            used[list] = true;
            let mv = [
                i32::from(motion.mv[list][blk][0]),
                i32::from(motion.mv[list][blk][1]),
            ];
            let frame = &reference.frame;
            inter::luma(
                RefPlane {
                    samples: &frame.planes[0],
                    width: frame.width,
                    height: frame.height,
                },
                px as isize,
                py as isize,
                mv,
                w,
                h,
                &mut luma[list],
            );
            for c in 0..2 {
                inter::chroma(
                    RefPlane {
                        samples: &frame.planes[1 + c],
                        width: frame.width / 2,
                        height: frame.height / 2,
                    },
                    (px / 2) as isize,
                    (py / 2) as isize,
                    mv,
                    w / 2,
                    h / 2,
                    &mut chroma[list][c],
                );
            }
        }
        if !used[0] && !used[1] {
            return Err(malformed("inter block predicts from neither list"));
        }
        let stride = self.frame.width;
        let luma_weighting = self.weighting(ref_idx, 0);
        inter::combine(
            used[0].then_some(&luma[0][..]),
            used[1].then_some(&luma[1][..]),
            luma_weighting,
            w,
            h,
            16,
            &mut self.frame.planes[0][py * stride + px..],
            stride,
        );
        let cstride = stride / 2;
        for c in 0..2 {
            let weighting = self.weighting(ref_idx, 1 + c);
            inter::combine(
                used[0].then_some(&chroma[0][c][..]),
                used[1].then_some(&chroma[1][c][..]),
                weighting,
                w / 2,
                h / 2,
                8,
                &mut self.frame.planes[1 + c][(py / 2) * cstride + px / 2..],
                cstride,
            );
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

    fn add_luma_residual(&mut self, intra: bool) -> Res<()> {
        let qp = i32::from(self.mbs[self.mb_addr].qp);
        let stride = self.frame.width;
        let (x0, y0) = (self.mb_x * 16, self.mb_y * 16);
        if self.mbs[self.mb_addr].transform8x8 {
            let scale = &self.scale8[usize::from(!intra)];
            for b8 in 0..4 {
                if self.coeffs.luma8_nz & (1 << b8) != 0 {
                    scale8(&mut self.coeffs.luma8[b8], scale, qp);
                    let (x, y) = (x0 + (b8 % 2) * 8, y0 + (b8 / 2) * 8);
                    idct8_add(
                        &self.coeffs.luma8[b8],
                        &mut self.frame.planes[0][y * stride + x..],
                        stride,
                    );
                }
            }
        } else {
            let scale = &self.scale4[if intra { 0 } else { 3 }];
            for blk in 0..16 {
                if self.coeffs.luma_nz & (1 << blk) != 0 {
                    scale4(&mut self.coeffs.luma[blk], scale, qp, false);
                    let (x, y) = (x0 + (blk % 4) * 4, y0 + (blk / 4) * 4);
                    idct4_add(
                        &self.coeffs.luma[blk],
                        &mut self.frame.planes[0][y * stride + x..],
                        stride,
                    );
                }
            }
        }
        Ok(())
    }

    fn chroma_qp(&self, comp: usize) -> i32 {
        let offset = if comp == 0 {
            self.pps.chroma_qp_index_offset
        } else {
            self.pps.second_chroma_qp_index_offset
        };
        let qpi = (i32::from(self.mbs[self.mb_addr].qp) + offset).clamp(0, 51);
        i32::from(CHROMA_QP[qpi as usize])
    }

    fn add_chroma_residual(&mut self, intra: bool) {
        let cstride = self.frame.width / 2;
        let (x0, y0) = (self.mb_x * 8, self.mb_y * 8);
        for comp in 0..2 {
            let dc_nz = self.coeffs.chroma_dc_nz[comp];
            let ac_nz = self.coeffs.chroma_ac_nz[comp];
            if !dc_nz && ac_nz == 0 {
                continue;
            }
            let qp = self.chroma_qp(comp);
            let scale = &self.scale4[if intra { 1 + comp } else { 4 + comp }];
            let mut dc = self.coeffs.chroma_dc[comp];
            if dc_nz {
                chroma_dc(&mut dc, scale, qp);
            }
            for blk in 0..4 {
                if dc[blk] == 0 && ac_nz & (1 << blk) == 0 {
                    continue;
                }
                let block = &mut self.coeffs.chroma_ac[comp][blk];
                if ac_nz & (1 << blk) != 0 {
                    scale4(block, scale, qp, true);
                }
                block[0] = dc[blk];
                let (x, y) = (x0 + (blk % 2) * 4, y0 + (blk / 2) * 4);
                idct4_add(
                    block,
                    &mut self.frame.planes[1 + comp][y * cstride + x..],
                    cstride,
                );
                // Mark the block so `Coeffs::clear` zeroes it.
                self.coeffs.chroma_ac_nz[comp] |= 1 << blk;
            }
        }
    }

    pub(crate) fn reconstruct_intra(&mut self, mb_type: &MbType) -> Res<()> {
        let a = self.intra_avail(self.mb_a());
        let b = self.intra_avail(self.mb_b());
        let c = self.intra_avail(self.mb_c());
        let d = self.intra_avail(self.mb_d());
        let stride = self.frame.width;
        let (x0, y0) = (self.mb_x * 16, self.mb_y * 16);
        let qp = i32::from(self.mbs[self.mb_addr].qp);
        match (mb_type, self.mbs[self.mb_addr].kind) {
            (MbType::I16x16 { mode, .. }, _) => {
                let avail = Neighbors {
                    left: a,
                    top: b,
                    top_right: false,
                    top_left: d,
                };
                if !intra16x16_mode_available(*mode, a, b, d) {
                    return Err(malformed("Intra_16x16 prediction uses unavailable samples"));
                }
                intra::predict16x16(&mut self.frame.planes[0], stride, x0, y0, *mode, avail);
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
                    idct4_add(block, &mut self.frame.planes[0][y * stride + x..], stride);
                    self.coeffs.luma_nz |= 1 << blk;
                }
            }
            (_, MbKind::I8x8) => {
                let scale = &self.scale8[0];
                for b8 in 0..4 {
                    let avail = Neighbors {
                        left: b8 % 2 == 1 || a,
                        top: b8 >= 2 || b,
                        top_right: match b8 {
                            0 => b,
                            1 => c,
                            2 => true,
                            _ => false,
                        },
                        top_left: match b8 {
                            0 => d,
                            1 => b,
                            2 => a,
                            _ => true,
                        },
                    };
                    let (bx, by) = ((b8 % 2) * 2, (b8 / 2) * 2);
                    let mode = self.mbs[self.mb_addr].intra_modes[by * 4 + bx];
                    check_directional(mode, avail)?;
                    let (x, y) = (x0 + bx * 4, y0 + by * 4);
                    intra::predict8x8(&mut self.frame.planes[0], stride, x, y, mode, avail);
                    if self.coeffs.luma8_nz & (1 << b8) != 0 {
                        scale8(&mut self.coeffs.luma8[b8], scale, qp);
                        idct8_add(
                            &self.coeffs.luma8[b8],
                            &mut self.frame.planes[0][y * stride + x..],
                            stride,
                        );
                    }
                }
            }
            _ => {
                let scale = &self.scale4[0];
                for k in 0..16 {
                    let (bx, by) = (usize::from(BLK_XY[k].0), usize::from(BLK_XY[k].1));
                    let top_right = if by == 0 {
                        if bx < 3 { b } else { c }
                    } else {
                        bx < 3 && BLK_INDEX[(by - 1) * 4 + bx + 1] < BLK_INDEX[by * 4 + bx]
                    };
                    let avail = Neighbors {
                        left: bx > 0 || a,
                        top: by > 0 || b,
                        top_right,
                        top_left: match (bx > 0, by > 0) {
                            (true, true) => true,
                            (false, true) => a,
                            (true, false) => b,
                            (false, false) => d,
                        },
                    };
                    let raster = by * 4 + bx;
                    let mode = self.mbs[self.mb_addr].intra_modes[raster];
                    check_directional(mode, avail)?;
                    let (x, y) = (x0 + bx * 4, y0 + by * 4);
                    intra::predict4x4(&mut self.frame.planes[0], stride, x, y, mode, avail);
                    if self.coeffs.luma_nz & (1 << raster) != 0 {
                        scale4(&mut self.coeffs.luma[raster], scale, qp, false);
                        idct4_add(
                            &self.coeffs.luma[raster],
                            &mut self.frame.planes[0][y * stride + x..],
                            stride,
                        );
                    }
                }
            }
        }
        let mode = self.mbs[self.mb_addr].chroma_pred_mode;
        if !intra_chroma_mode_available(mode, a, b, d) {
            return Err(malformed(
                "chroma intra prediction uses unavailable samples",
            ));
        }
        let avail = Neighbors {
            left: a,
            top: b,
            top_right: false,
            top_left: d,
        };
        let cstride = stride / 2;
        for comp in 0..2 {
            intra::predict_chroma(
                &mut self.frame.planes[1 + comp],
                cstride,
                x0 / 2,
                y0 / 2,
                mode,
                avail,
            );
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
