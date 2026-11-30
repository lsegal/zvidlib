//! Dequantization, the inverse transforms and reconstruction (specification
//! sections 7.12 and 7.13).

use super::consts::*;
use super::tables::*;
use super::tile::TileDecoder;
use zvidlib_av1::av1_itx::Tx;

#[inline(always)]
fn round2(x: i64, n: u32) -> i64 {
    if n == 0 { x } else { (x + (1 << (n - 1))) >> n }
}

fn row_uses_dct(tx_type: u8) -> bool {
    matches!(tx_type, DCT_DCT | ADST_DCT | FLIPADST_DCT | H_DCT)
}

fn row_uses_adst(tx_type: u8) -> bool {
    matches!(
        tx_type,
        DCT_ADST
            | ADST_ADST
            | DCT_FLIPADST
            | FLIPADST_FLIPADST
            | ADST_FLIPADST
            | FLIPADST_ADST
            | H_ADST
            | H_FLIPADST
    )
}

fn col_uses_dct(tx_type: u8) -> bool {
    matches!(tx_type, DCT_DCT | DCT_ADST | DCT_FLIPADST | V_DCT)
}

fn col_uses_adst(tx_type: u8) -> bool {
    matches!(
        tx_type,
        ADST_DCT
            | ADST_ADST
            | FLIPADST_DCT
            | FLIPADST_FLIPADST
            | ADST_FLIPADST
            | FLIPADST_ADST
            | V_ADST
            | V_FLIPADST
    )
}

/// Scratch buffers for one transform block.
pub(crate) struct ReconScratch {
    dequant: Vec<i64>,
    residual: Vec<i64>,
}

impl ReconScratch {
    pub(crate) fn new() -> Self {
        Self {
            dequant: vec![0; 64 * 64],
            residual: vec![0; 64 * 64],
        }
    }
}

/// The 2D inverse transform (section 7.13.3) of `dequant` into `residual`.
fn inverse_transform_2d(
    dequant: &[i64],
    residual: &mut [i64],
    tx_sz: usize,
    tx_type: u8,
    lossless: bool,
    bit_depth: u32,
) {
    let log2w = TX_WIDTH_LOG2[tx_sz] as u32;
    let log2h = TX_HEIGHT_LOG2[tx_sz] as u32;
    let w = 1usize << log2w;
    let h = 1usize << log2h;
    let row_shift = if lossless {
        0
    } else {
        TRANSFORM_ROW_SHIFT[tx_sz] as u32
    };
    let col_shift = if lossless { 0 } else { 4 };
    let row_clamp_range = bit_depth + 8;
    let col_clamp_range = (bit_depth + 6).max(16);
    let mut t = [0i64; 64];
    for i in 0..h {
        for j in 0..w {
            t[j] = if i < 32 && j < 32 {
                dequant[i * 64 + j]
            } else {
                0
            };
        }
        if log2w.abs_diff(log2h) == 1 {
            for v in t[..w].iter_mut() {
                *v = round2(*v * 2896, 12);
            }
        }
        let mut tx = Tx { t: &mut t };
        if lossless {
            tx.inverse_wht(2);
        } else if row_uses_dct(tx_type) {
            tx.inverse_dct(log2w, row_clamp_range);
        } else if row_uses_adst(tx_type) {
            tx.inverse_adst(log2w, row_clamp_range);
        } else {
            tx.inverse_identity(log2w);
        }
        let lo = -(1i64 << (col_clamp_range - 1));
        let hi = (1i64 << (col_clamp_range - 1)) - 1;
        for j in 0..w {
            residual[i * 64 + j] = round2(t[j], row_shift).clamp(lo, hi);
        }
    }
    for j in 0..w {
        for i in 0..h {
            t[i] = residual[i * 64 + j];
        }
        let mut tx = Tx { t: &mut t };
        if lossless {
            tx.inverse_wht(0);
        } else if col_uses_dct(tx_type) {
            tx.inverse_dct(log2h, col_clamp_range);
        } else if col_uses_adst(tx_type) {
            tx.inverse_adst(log2h, col_clamp_range);
        } else {
            tx.inverse_identity(log2h);
        }
        for i in 0..h {
            residual[i * 64 + j] = round2(t[i], col_shift);
        }
    }
}

impl TileDecoder<'_> {
    fn dc_q(&self, b: i32) -> i64 {
        DC_QLOOKUP[((self.seq.bit_depth as usize) - 8) >> 1][b.clamp(0, 255) as usize] as i64
    }

    fn ac_q(&self, b: i32) -> i64 {
        AC_QLOOKUP[((self.seq.bit_depth as usize) - 8) >> 1][b.clamp(0, 255) as usize] as i64
    }

    fn get_dc_quant(&self, plane: usize) -> i64 {
        let q = self
            .fh
            .get_qindex(false, self.segment_id, self.current_q_index);
        match plane {
            0 => self.dc_q(q + self.fh.delta_q_y_dc),
            1 => self.dc_q(q + self.fh.delta_q_u_dc),
            _ => self.dc_q(q + self.fh.delta_q_v_dc),
        }
    }

    fn get_ac_quant(&self, plane: usize) -> i64 {
        let q = self
            .fh
            .get_qindex(false, self.segment_id, self.current_q_index);
        match plane {
            0 => self.ac_q(q),
            1 => self.ac_q(q + self.fh.delta_q_u_ac),
            _ => self.ac_q(q + self.fh.delta_q_v_ac),
        }
    }

    /// The reconstruct process (section 7.12.3).
    pub(crate) fn reconstruct(&mut self, plane: usize, x: usize, y: usize, tx_sz: usize) {
        let dq_denom: i64 = match tx_sz {
            3 | 9 | 10 | 17 | 18 => 2,
            4 | 11 | 12 => 4,
            _ => 1,
        };
        let log2w = TX_WIDTH_LOG2[tx_sz] as usize;
        let log2h = TX_HEIGHT_LOG2[tx_sz] as usize;
        let w = 1usize << log2w;
        let h = 1usize << log2h;
        let tw = w.min(32);
        let th = h.min(32);
        let tx_type = self.plane_tx_type;
        let flip_ud = matches!(
            tx_type,
            FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST
        );
        let flip_lr = matches!(
            tx_type,
            DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST
        );
        let bit_depth = u32::from(self.seq.bit_depth);
        let dc_quant = self.get_dc_quant(plane);
        let ac_quant = self.get_ac_quant(plane);
        let qm_level = if self.fh.using_qmatrix && tx_type < IDTX {
            let level = self.fh.seg_qm_level[plane][self.segment_id];
            if level < 15 {
                Some(level as usize)
            } else {
                None
            }
        } else {
            None
        };
        let max = (1i64 << (7 + bit_depth)) - 1;
        let min = -(1i64 << (7 + bit_depth));
        let scratch = &mut self.scratch.recon;
        for i in 0..th {
            for j in 0..tw {
                let q = if i == 0 && j == 0 { dc_quant } else { ac_quant };
                let q2 = match qm_level {
                    Some(level) => round2(
                        q * i64::from(super::qm::weight(
                            level,
                            usize::from(plane > 0),
                            QM_OFFSET[tx_sz] as usize + i * tw + j,
                        )),
                        5,
                    ),
                    None => q,
                };
                let dq = i64::from(self.quant[i * tw + j]) * q2;
                let sign = if dq < 0 { -1 } else { 1 };
                let dq2 = sign * ((dq.abs() & 0xFFFFFF) / dq_denom);
                scratch.dequant[i * 64 + j] = dq2.clamp(min, max);
            }
        }
        // Positions outside the coded 32x32 quadrant are zero.
        for i in 0..h.min(64) {
            for j in 0..w.min(64) {
                if i >= th || j >= tw {
                    scratch.dequant[i * 64 + j] = 0;
                }
            }
        }
        inverse_transform_2d(
            &scratch.dequant,
            &mut scratch.residual,
            tx_sz,
            tx_type,
            self.lossless,
            bit_depth,
        );
        let max_value = (1i64 << bit_depth) - 1;
        let frame = &mut self.f.curr.planes[plane];
        for i in 0..h {
            let yy = if flip_ud { h - i - 1 } else { i };
            if y + yy >= frame.height {
                continue;
            }
            for j in 0..w {
                let xx = if flip_lr { w - j - 1 } else { j };
                if x + xx >= frame.stride {
                    continue;
                }
                let current = i64::from(frame.get(x + xx, y + yy));
                let v = (current + scratch.residual[i * 64 + j]).clamp(0, max_value);
                frame.set(x + xx, y + yy, v as u16);
            }
        }
    }
}
