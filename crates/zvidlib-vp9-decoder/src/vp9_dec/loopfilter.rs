//! The loop filter (section 8.8 of the VP9 specification), in the form of
//! libvpx's implementation: per-superblock edge masks built as each block
//! is decoded (`vp9_build_mask`), adjusted at the frame edges
//! (`vp9_adjust_mask`), then applied a superblock at a time, vertical
//! edges before horizontal ones and luma before chroma
//! (`vp9_filter_block_plane_ss00`/`_ss11`). 4:4:4 chroma planes reuse the
//! luma masks, and 4:2:2 and 4:4:0 ones build theirs from each block's mode
//! info as they are filtered (`vp9_filter_block_plane_non420`). The order
//! matters because neighboring edges' filters overlap, so it is kept
//! exactly.

use super::pixel::{FilterTaps, Pixel};
use super::tables::{
    NUM_4X4_BLOCKS_HIGH_LOOKUP, NUM_4X4_BLOCKS_WIDE_LOOKUP, NUM_8X8_BLOCKS_HIGH_LOOKUP,
    NUM_8X8_BLOCKS_WIDE_LOOKUP, UV_TXSIZE_LOOKUP,
};
use crate::vp9_simd::{self, SimdIsa};

/// The edge masks of one 64x64 superblock (`LOOP_FILTER_MASK`): one bit per
/// 8x8 luma block (row-major, low bit first) or per 8x8 chroma block.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct LoopFilterMask {
    left_y: [u64; 4],
    above_y: [u64; 4],
    int_4x4_y: u64,
    left_uv: [u16; 4],
    above_uv: [u16; 4],
    int_4x4_uv: u16,
    lfl_y: [u8; 64],
}

impl Default for LoopFilterMask {
    fn default() -> Self {
        Self {
            left_y: [0; 4],
            above_y: [0; 4],
            int_4x4_y: 0,
            left_uv: [0; 4],
            above_uv: [0; 4],
            int_4x4_uv: 0,
            lfl_y: [0; 64],
        }
    }
}

const LEFT_64X64_TXFORM_MASK: [u64; 4] = [
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0x5555_5555_5555_5555,
    0x1111_1111_1111_1111,
];
const ABOVE_64X64_TXFORM_MASK: [u64; 4] = [
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0x00ff_00ff_00ff_00ff,
    0x0000_00ff_0000_00ff,
];
const LEFT_PREDICTION_MASK: [u64; 13] = [
    0x1,
    0x1,
    0x1,
    0x1,
    0x101,
    0x1,
    0x101,
    0x0101_0101,
    0x101,
    0x0101_0101,
    0x0101_0101_0101_0101,
    0x0101_0101,
    0x0101_0101_0101_0101,
];
const ABOVE_PREDICTION_MASK: [u64; 13] = [
    0x1, 0x1, 0x1, 0x1, 0x1, 0x3, 0x3, 0x3, 0xf, 0xf, 0xf, 0xff, 0xff,
];
const SIZE_MASK: [u64; 13] = [
    0x1,
    0x1,
    0x1,
    0x1,
    0x101,
    0x3,
    0x303,
    0x0303_0303,
    0x0f0f,
    0x0f0f_0f0f,
    0x0f0f_0f0f_0f0f_0f0f,
    0xffff_ffff,
    0xffff_ffff_ffff_ffff,
];
const LEFT_BORDER: u64 = 0x1111_1111_1111_1111;
const ABOVE_BORDER: u64 = 0x0000_00ff_0000_00ff;
const LEFT_64X64_TXFORM_MASK_UV: [u16; 4] = [0xffff, 0xffff, 0x5555, 0x1111];
const ABOVE_64X64_TXFORM_MASK_UV: [u16; 4] = [0xffff, 0xffff, 0x0f0f, 0x000f];
const LEFT_PREDICTION_MASK_UV: [u16; 13] = [
    0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x11, 0x1, 0x11, 0x1111, 0x11, 0x1111,
];
const ABOVE_PREDICTION_MASK_UV: [u16; 13] = [
    0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x3, 0x3, 0x3, 0xf, 0xf,
];
const SIZE_MASK_UV: [u16; 13] = [
    0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x1, 0x11, 0x3, 0x33, 0x3333, 0xff, 0xffff,
];
const LEFT_BORDER_UV: u16 = 0x1111;
const ABOVE_BORDER_UV: u16 = 0x000f;

/// The facts about one decoded block the masks are built from.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MaskBlock {
    pub sb_type: u8,
    pub tx_size: u8,
    pub skip_inter: bool,
    pub filter_level: u8,
}

/// `vp9_build_mask`: adds one block, of `bw`x`bh` 8x8 units at
/// (`mi_row`, `mi_col`), to its superblock's masks.
#[doc(hidden)]
pub fn build_mask(
    lfm: &mut LoopFilterMask,
    block: &MaskBlock,
    mi_row: usize,
    mi_col: usize,
    bw: usize,
    bh: usize,
) {
    let block_size = usize::from(block.sb_type);
    let tx_size_y = usize::from(block.tx_size);
    let tx_size_uv = usize::from(UV_TXSIZE_LOOKUP[block_size][tx_size_y][1][1]);
    let row_in_sb = mi_row & 7;
    let col_in_sb = mi_col & 7;
    let shift_y = col_in_sb + (row_in_sb << 3);
    let shift_uv = (col_in_sb >> 1) + ((row_in_sb >> 1) << 2);
    let build_uv = row_in_sb & 1 == 0 && col_in_sb & 1 == 0;

    if block.filter_level == 0 {
        return;
    }
    for row in 0..bh {
        let index = shift_y + row * 8;
        lfm.lfl_y[index..index + bw].fill(block.filter_level);
    }

    lfm.above_y[tx_size_y] |= ABOVE_PREDICTION_MASK[block_size] << shift_y;
    lfm.left_y[tx_size_y] |= LEFT_PREDICTION_MASK[block_size] << shift_y;
    if build_uv {
        lfm.above_uv[tx_size_uv] |= ABOVE_PREDICTION_MASK_UV[block_size] << shift_uv;
        lfm.left_uv[tx_size_uv] |= LEFT_PREDICTION_MASK_UV[block_size] << shift_uv;
    }

    // A block with no coefficients and no intra prediction filters only
    // its outer edges.
    if block.skip_inter {
        return;
    }

    lfm.above_y[tx_size_y] |=
        (SIZE_MASK[block_size] & ABOVE_64X64_TXFORM_MASK[tx_size_y]) << shift_y;
    lfm.left_y[tx_size_y] |= (SIZE_MASK[block_size] & LEFT_64X64_TXFORM_MASK[tx_size_y]) << shift_y;
    if build_uv {
        lfm.above_uv[tx_size_uv] |=
            (SIZE_MASK_UV[block_size] & ABOVE_64X64_TXFORM_MASK_UV[tx_size_uv]) << shift_uv;
        lfm.left_uv[tx_size_uv] |=
            (SIZE_MASK_UV[block_size] & LEFT_64X64_TXFORM_MASK_UV[tx_size_uv]) << shift_uv;
    }
    if tx_size_y == 0 {
        lfm.int_4x4_y |= SIZE_MASK[block_size] << shift_y;
    }
    if build_uv && tx_size_uv == 0 {
        lfm.int_4x4_uv |= SIZE_MASK_UV[block_size] << shift_uv;
    }
}

/// `vp9_adjust_mask`.
fn adjust_mask(
    lfm: &mut LoopFilterMask,
    mi_row: usize,
    mi_col: usize,
    mi_rows: usize,
    mi_cols: usize,
) {
    lfm.left_y[2] |= lfm.left_y[3];
    lfm.above_y[2] |= lfm.above_y[3];
    lfm.left_uv[2] |= lfm.left_uv[3];
    lfm.above_uv[2] |= lfm.above_uv[3];

    lfm.left_y[1] |= lfm.left_y[0] & LEFT_BORDER;
    lfm.left_y[0] &= !LEFT_BORDER;
    lfm.above_y[1] |= lfm.above_y[0] & ABOVE_BORDER;
    lfm.above_y[0] &= !ABOVE_BORDER;
    lfm.left_uv[1] |= lfm.left_uv[0] & LEFT_BORDER_UV;
    lfm.left_uv[0] &= !LEFT_BORDER_UV;
    lfm.above_uv[1] |= lfm.above_uv[0] & ABOVE_BORDER_UV;
    lfm.above_uv[0] &= !ABOVE_BORDER_UV;

    if mi_row + 8 > mi_rows {
        let rows = (mi_rows - mi_row) as u64;
        let mask_y = (1u64 << (rows << 3)) - 1;
        let mask_uv = ((1u32 << (((rows + 1) >> 1) << 2)) - 1) as u16;
        for i in 0..3 {
            lfm.left_y[i] &= mask_y;
            lfm.above_y[i] &= mask_y;
            lfm.left_uv[i] &= mask_uv;
            lfm.above_uv[i] &= mask_uv;
        }
        lfm.int_4x4_y &= mask_y;
        lfm.int_4x4_uv &= mask_uv;
        if rows == 1 {
            lfm.above_uv[1] |= lfm.above_uv[2];
            lfm.above_uv[2] = 0;
        }
        if rows == 5 {
            lfm.above_uv[1] |= lfm.above_uv[2] & 0xff00;
            lfm.above_uv[2] &= !(lfm.above_uv[2] & 0xff00);
        }
    }

    if mi_col + 8 > mi_cols {
        let columns = (mi_cols - mi_col) as u64;
        let mask_y = ((1u64 << columns) - 1) * 0x0101_0101_0101_0101;
        let mask_uv = (((1u32 << ((columns + 1) >> 1)) - 1) * 0x1111) as u16;
        let mask_uv_int = (((1u32 << (columns >> 1)) - 1) * 0x1111) as u16;
        for i in 0..3 {
            lfm.left_y[i] &= mask_y;
            lfm.above_y[i] &= mask_y;
            lfm.left_uv[i] &= mask_uv;
            lfm.above_uv[i] &= mask_uv;
        }
        lfm.int_4x4_y &= mask_y;
        lfm.int_4x4_uv &= mask_uv_int;
        if columns == 1 {
            lfm.left_uv[1] |= lfm.left_uv[2];
            lfm.left_uv[2] = 0;
        }
        if columns == 5 {
            lfm.left_uv[1] |= lfm.left_uv[2] & 0xcccc;
            lfm.left_uv[2] &= !(lfm.left_uv[2] & 0xcccc);
        }
    }

    if mi_col == 0 {
        for i in 0..3 {
            lfm.left_y[i] &= 0xfefe_fefe_fefe_fefe;
            lfm.left_uv[i] &= 0xeeee;
        }
    }
}

/// The thresholds of one filter level (`loop_filter_thresh`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Thresholds {
    pub mblim: u8,
    pub lim: u8,
    pub hev_thr: u8,
}

/// `update_sharpness` and the `hev_thr` setup of `vp9_loop_filter_init`.
pub fn thresholds(sharpness: u8) -> [Thresholds; 64] {
    let mut table = [Thresholds::default(); 64];
    for (level, entry) in table.iter_mut().enumerate() {
        let level = level as i32;
        let sharpness = i32::from(sharpness);
        let mut inside = level >> ((sharpness > 0) as i32 + (sharpness > 4) as i32);
        if sharpness > 0 && inside > 9 - sharpness {
            inside = 9 - sharpness;
        }
        inside = inside.max(1);
        *entry = Thresholds {
            mblim: (2 * (level + 2) + inside) as u8,
            lim: inside as u8,
            hev_thr: (level >> 4) as u8,
        };
    }
    table
}

/// A view of one plane for the filters: `data[offset]` is the pixel the
/// current edge starts at.
pub struct Pixels<'a, P = u8> {
    pub data: &'a mut [P],
    pub stride: usize,
    /// The instruction set the filters run on, resolved once per frame.
    pub isa: SimdIsa,
    /// The sample bit depth: 8, or 10 or 12 for profile 2. libvpx's
    /// `vpx_highbd_lpf_*` filters are the 8-bit ones with every threshold
    /// and the signed range scaled by `1 << (bit_depth - 8)`.
    pub bit_depth: u8,
}

/// `signed_char_clamp_high`, which at 8 bits is `signed_char_clamp`.
#[inline]
fn signed_clamp(value: i32, shift: u32) -> i32 {
    value.clamp(-(128 << shift), (128 << shift) - 1)
}

/// `filter_mask` and `highbd_filter_mask`.
#[inline]
fn filter_mask(limit: u8, blimit: u8, p: [i32; 4], q: [i32; 4], shift: u32) -> bool {
    let limit = i32::from(limit) << shift;
    let blimit = i32::from(blimit) << shift;
    let d = |a: i32, b: i32| (a - b).abs();
    let interior = (0..3).all(|i| d(p[i + 1], p[i]) <= limit && d(q[i + 1], q[i]) <= limit);
    interior && d(p[0], q[0]) * 2 + d(p[1], q[1]) / 2 <= blimit
}

/// `flat_mask4(1, ...)` and `highbd_flat_mask4(1, ...)`.
#[inline]
fn flat_mask4(p: [i32; 4], q: [i32; 4], shift: u32) -> bool {
    let flat = 1 << shift;
    let d = |a: i32, b: i32| (a - b).abs();
    (1..4).all(|i| d(p[i], p[0]) <= flat && d(q[i], q[0]) <= flat)
}

impl<P: Pixel> Pixels<'_, P> {
    #[inline]
    fn get(&self, index: isize) -> i32 {
        self.data[index as usize].to_i32()
    }

    #[inline]
    fn set(&mut self, index: isize, value: i32) {
        self.data[index as usize] = P::from_i32(value);
    }

    #[inline]
    fn shift(&self) -> u32 {
        u32::from(self.bit_depth - 8)
    }

    /// `filter4`, on the four pixels at `base + k * step` for k in -2..2.
    #[inline]
    fn filter4(&mut self, base: isize, step: isize, mask: bool, thresh: u8) {
        let shift = self.shift();
        let offset = 0x80 << shift;
        let p1 = self.get(base - 2 * step);
        let p0 = self.get(base - step);
        let q0 = self.get(base);
        let q1 = self.get(base + step);
        let ps1 = p1 - offset;
        let ps0 = p0 - offset;
        let qs0 = q0 - offset;
        let qs1 = q1 - offset;
        let thresh = i32::from(thresh) << shift;
        let hev = (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh;
        let mut filter = if hev {
            signed_clamp(ps1 - qs1, shift)
        } else {
            0
        };
        filter = if mask {
            signed_clamp(filter + 3 * (qs0 - ps0), shift)
        } else {
            0
        };
        let filter1 = signed_clamp(filter + 4, shift) >> 3;
        let filter2 = signed_clamp(filter + 3, shift) >> 3;
        self.set(base, signed_clamp(qs0 - filter1, shift) + offset);
        self.set(base - step, signed_clamp(ps0 + filter2, shift) + offset);
        let outer = if hev { 0 } else { (filter1 + 1) >> 1 };
        self.set(base + step, signed_clamp(qs1 - outer, shift) + offset);
        self.set(base - 2 * step, signed_clamp(ps1 + outer, shift) + offset);
    }

    fn taps4(&self, base: isize, step: isize) -> ([i32; 4], [i32; 4]) {
        let p = [
            self.get(base - step),
            self.get(base - 2 * step),
            self.get(base - 3 * step),
            self.get(base - 4 * step),
        ];
        let q = [
            self.get(base),
            self.get(base + step),
            self.get(base + 2 * step),
            self.get(base + 3 * step),
        ];
        (p, q)
    }

    /// The 4-tap filter along `count` pixels of an edge. `step` crosses
    /// the edge and `along` moves along it.
    pub fn lpf4(&mut self, start: isize, step: isize, along: isize, count: usize, t: Thresholds) {
        if P::filter_edge_vector(self, start, step, along, count, t, FilterTaps::Four) {
            return;
        }
        let shift = self.shift();
        for i in 0..count as isize {
            let base = start + i * along;
            let (p, q) = self.taps4(base, step);
            let mask = filter_mask(t.lim, t.mblim, p, q, shift);
            self.filter4(base, step, mask, t.hev_thr);
        }
    }

    /// `filter8` along `count` pixels of an edge.
    pub fn lpf8(&mut self, start: isize, step: isize, along: isize, count: usize, t: Thresholds) {
        if P::filter_edge_vector(self, start, step, along, count, t, FilterTaps::Eight) {
            return;
        }
        let shift = self.shift();
        for i in 0..count as isize {
            let base = start + i * along;
            let (p, q) = self.taps4(base, step);
            let mask = filter_mask(t.lim, t.mblim, p, q, shift);
            if mask && flat_mask4(p, q, shift) {
                self.filter7(base, step, p, q);
            } else {
                self.filter4(base, step, mask, t.hev_thr);
            }
        }
    }

    fn filter7(&mut self, base: isize, step: isize, p: [i32; 4], q: [i32; 4]) {
        let [p0, p1, p2, p3] = p;
        let [q0, q1, q2, q3] = q;
        let r = |sum: i32| (sum + 4) >> 3;
        self.set(base - 3 * step, r(p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0));
        self.set(base - 2 * step, r(p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1));
        self.set(base - step, r(p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2));
        self.set(base, r(p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3));
        self.set(base + step, r(p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3));
        self.set(base + 2 * step, r(p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3));
    }

    /// `filter16` along `count` pixels of an edge.
    pub fn lpf16(&mut self, start: isize, step: isize, along: isize, count: usize, t: Thresholds) {
        if P::filter_edge_vector(self, start, step, along, count, t, FilterTaps::Sixteen) {
            return;
        }
        let shift = self.shift();
        let flat_threshold = 1 << shift;
        for i in 0..count as isize {
            let base = start + i * along;
            let (p, q) = self.taps4(base, step);
            let mask = filter_mask(t.lim, t.mblim, p, q, shift);
            let flat = flat_mask4(p, q, shift);
            if !(mask && flat) {
                self.filter4(base, step, mask, t.hev_thr);
                continue;
            }
            // p7..p0 then q0..q7.
            let mut wide = [0i32; 16];
            for k in 0..8isize {
                wide[(7 - k) as usize] = self.get(base - (k + 1) * step);
                wide[(8 + k) as usize] = self.get(base + k * step);
            }
            let d = |a: i32, b: i32| (a - b).abs();
            // flat_mask5: p4..p7 against p0 and q4..q7 against q0.
            let flat2 = (4..8).all(|k| {
                d(wide[7 - k], wide[7]) <= flat_threshold
                    && d(wide[8 + k], wide[8]) <= flat_threshold
            });
            if !flat2 {
                self.filter7(base, step, p, q);
                continue;
            }
            // The 15-tap filter [1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1],
            // with taps past either end repeating p7 or q7.
            for out in 1..15isize {
                let mut sum = wide[out as usize];
                for k in -7..=7isize {
                    sum += wide[(out + k).clamp(0, 15) as usize];
                }
                self.set(base + (out - 8) * step, (sum + 8) >> 4);
            }
        }
    }
}

/// `filter_selectively_vert_row2`: the vertical edges of two rows of 8x8
/// blocks (`lfl_forward` apart in the level array).
#[allow(clippy::too_many_arguments)]
fn filter_selectively_vert_row2<P: Pixel>(
    pixels: &mut Pixels<'_, P>,
    start: isize,
    subsampled: bool,
    mut mask_16x16: u32,
    mut mask_8x8: u32,
    mut mask_4x4: u32,
    mut mask_4x4_int: u32,
    thresholds: &[Thresholds; 64],
    lfl: &[u8],
) {
    let dual_mask_cutoff = if subsampled { 0xff } else { 0xffff };
    let lfl_forward = if subsampled { 4 } else { 8 };
    let dual_one = 1 | (1 << lfl_forward);
    let pitch = pixels.stride as isize;
    let mut s0 = start;
    let mut lfl_index = 0;
    let mut mask = (mask_16x16 | mask_8x8 | mask_4x4 | mask_4x4_int) & dual_mask_cutoff;
    while mask != 0 {
        if mask & dual_one != 0 {
            let lfis = [
                thresholds[usize::from(lfl[lfl_index])],
                thresholds[usize::from(lfl[lfl_index + lfl_forward])],
            ];
            let s = [s0, s0 + 8 * pitch];
            if mask_16x16 & dual_one != 0 {
                if mask_16x16 & dual_one == dual_one {
                    pixels.lpf16(s[0], 1, pitch, 16, lfis[0]);
                } else {
                    let which = usize::from(mask_16x16 & 1 == 0);
                    pixels.lpf16(s[which], 1, pitch, 8, lfis[which]);
                }
            }
            if mask_8x8 & dual_one != 0 {
                if mask_8x8 & dual_one == dual_one {
                    pixels.lpf8(s[0], 1, pitch, 8, lfis[0]);
                    pixels.lpf8(s[1], 1, pitch, 8, lfis[1]);
                } else {
                    let which = usize::from(mask_8x8 & 1 == 0);
                    pixels.lpf8(s[which], 1, pitch, 8, lfis[which]);
                }
            }
            if mask_4x4 & dual_one != 0 {
                if mask_4x4 & dual_one == dual_one {
                    pixels.lpf4(s[0], 1, pitch, 8, lfis[0]);
                    pixels.lpf4(s[1], 1, pitch, 8, lfis[1]);
                } else {
                    let which = usize::from(mask_4x4 & 1 == 0);
                    pixels.lpf4(s[which], 1, pitch, 8, lfis[which]);
                }
            }
            if mask_4x4_int & dual_one != 0 {
                if mask_4x4_int & dual_one == dual_one {
                    pixels.lpf4(s[0] + 4, 1, pitch, 8, lfis[0]);
                    pixels.lpf4(s[1] + 4, 1, pitch, 8, lfis[1]);
                } else {
                    let which = usize::from(mask_4x4_int & 1 == 0);
                    pixels.lpf4(s[which] + 4, 1, pitch, 8, lfis[which]);
                }
            }
        }
        s0 += 8;
        lfl_index += 1;
        mask_16x16 >>= 1;
        mask_8x8 >>= 1;
        mask_4x4 >>= 1;
        mask_4x4_int >>= 1;
        mask = (mask & !dual_one) >> 1;
    }
}

/// `filter_selectively_horiz`: the horizontal edges of one row of 8x8
/// blocks.
#[allow(clippy::too_many_arguments)]
fn filter_selectively_horiz<P: Pixel>(
    pixels: &mut Pixels<'_, P>,
    start: isize,
    mut mask_16x16: u32,
    mut mask_8x8: u32,
    mut mask_4x4: u32,
    mut mask_4x4_int: u32,
    thresholds: &[Thresholds; 64],
    lfl: &[u8],
) {
    let pitch = pixels.stride as isize;
    let mut s = start;
    let mut lfl_index = 0;
    let mut mask = mask_16x16 | mask_8x8 | mask_4x4 | mask_4x4_int;
    while mask != 0 {
        let mut count = 1;
        if mask & 1 != 0 {
            let lfi = thresholds[usize::from(lfl[lfl_index])];
            if mask_16x16 & 1 != 0 {
                if mask_16x16 & 3 == 3 {
                    pixels.lpf16(s, pitch, 1, 16, lfi);
                    count = 2;
                } else {
                    pixels.lpf16(s, pitch, 1, 8, lfi);
                }
            } else if mask_8x8 & 1 != 0 || mask_4x4 & 1 != 0 {
                let eight = mask_8x8 & 1 != 0;
                let pair = if eight {
                    mask_8x8 & 3 == 3
                } else {
                    mask_4x4 & 3 == 3
                };
                if pair {
                    let lfin = thresholds[usize::from(lfl[lfl_index + 1])];
                    if eight {
                        pixels.lpf8(s, pitch, 1, 8, lfi);
                        pixels.lpf8(s + 8, pitch, 1, 8, lfin);
                    } else {
                        pixels.lpf4(s, pitch, 1, 8, lfi);
                        pixels.lpf4(s + 8, pitch, 1, 8, lfin);
                    }
                    if mask_4x4_int & 3 == 3 {
                        pixels.lpf4(s + 4 * pitch, pitch, 1, 8, lfi);
                        pixels.lpf4(s + 8 + 4 * pitch, pitch, 1, 8, lfin);
                    } else if mask_4x4_int & 1 != 0 {
                        pixels.lpf4(s + 4 * pitch, pitch, 1, 8, lfi);
                    } else if mask_4x4_int & 2 != 0 {
                        pixels.lpf4(s + 8 + 4 * pitch, pitch, 1, 8, lfin);
                    }
                    count = 2;
                } else {
                    if eight {
                        pixels.lpf8(s, pitch, 1, 8, lfi);
                    } else {
                        pixels.lpf4(s, pitch, 1, 8, lfi);
                    }
                    if mask_4x4_int & 1 != 0 {
                        pixels.lpf4(s + 4 * pitch, pitch, 1, 8, lfi);
                    }
                }
            } else {
                pixels.lpf4(s + 4 * pitch, pitch, 1, 8, lfi);
            }
        }
        s += 8 * count;
        lfl_index += count as usize;
        mask_16x16 >>= count;
        mask_8x8 >>= count;
        mask_4x4 >>= count;
        mask_4x4_int >>= count;
        mask >>= count;
    }
}

/// One plane of the frame being filtered.
#[doc(hidden)]
pub struct FilterPlane<'a, P = u8> {
    pub data: &'a mut [P],
    pub stride: usize,
    /// The index of the plane's top-left pixel in `data`.
    pub origin: usize,
}

/// Filters the whole frame (`loop_filter_rows` over every superblock row
/// with the 4:2:0 path).
#[doc(hidden)]
pub fn filter_frame(
    planes: &mut [FilterPlane; 3],
    masks: &mut [LoopFilterMask],
    mi_rows: usize,
    mi_cols: usize,
    sharpness: u8,
) {
    filter_frame_at_depth(
        planes,
        masks,
        FrameLayout {
            mi_rows,
            mi_cols,
            subsampling: (1, 1),
            blocks: &[],
        },
        sharpness,
        8,
    );
}

/// The shape of the frame being filtered.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct FrameLayout<'a> {
    pub mi_rows: usize,
    pub mi_cols: usize,
    /// The chroma subsampling, 1 or 0 for each direction.
    pub subsampling: (usize, usize),
    /// For 4:2:2 and 4:4:0 frames, every 8x8 position's block, row by row
    /// (`mi_cols` to a row); the other layouts filter from the masks alone
    /// and leave it empty.
    pub blocks: &'a [MaskBlock],
}

impl FrameLayout<'_> {
    /// Whether the chroma planes take the slow path,
    /// `vp9_filter_block_plane_non420`.
    pub fn needs_blocks(subsampling: (usize, usize)) -> bool {
        subsampling.0 != subsampling.1
    }
}

/// [`filter_frame`] for samples of `bit_depth` bits and any chroma
/// subsampling.
#[doc(hidden)]
pub fn filter_frame_at_depth<P: Pixel>(
    planes: &mut [FilterPlane<'_, P>; 3],
    masks: &mut [LoopFilterMask],
    layout: FrameLayout<'_>,
    sharpness: u8,
    bit_depth: u8,
) {
    let FrameLayout {
        mi_rows, mi_cols, ..
    } = layout;
    let (ss_x, ss_y) = layout.subsampling;
    let thresholds = thresholds(sharpness);
    let isa = vp9_simd::active_isa();
    let sb_cols = mi_cols.div_ceil(8);
    for mi_row in (0..mi_rows).step_by(8) {
        for mi_col in (0..mi_cols).step_by(8) {
            let lfm = &mut masks[(mi_row / 8) * sb_cols + mi_col / 8];
            adjust_mask(lfm, mi_row, mi_col, mi_rows, mi_cols);
            let lfm = *lfm;
            for (index, plane) in planes.iter_mut().enumerate() {
                let (plane_ss_x, plane_ss_y) = if index > 0 { (ss_x, ss_y) } else { (0, 0) };
                let x = (mi_col * 8) >> plane_ss_x;
                let y = (mi_row * 8) >> plane_ss_y;
                let start = (plane.origin + y * plane.stride + x) as isize;
                let mut pixels = Pixels {
                    data: &mut *plane.data,
                    stride: plane.stride,
                    isa,
                    bit_depth,
                };
                match (plane_ss_x, plane_ss_y) {
                    (0, 0) => {
                        filter_plane_ss00(&mut pixels, start, &lfm, mi_row, mi_rows, &thresholds)
                    }
                    (1, 1) => {
                        filter_plane_ss11(&mut pixels, start, &lfm, mi_row, mi_rows, &thresholds)
                    }
                    subsampling => filter_plane_non420(
                        &mut pixels,
                        start,
                        &layout,
                        subsampling,
                        mi_row,
                        mi_col,
                        &thresholds,
                    ),
                }
            }
        }
    }
}

/// `filter_selectively_vert`: the vertical edges of one row of 8x8 blocks.
#[allow(clippy::too_many_arguments)]
fn filter_selectively_vert<P: Pixel>(
    pixels: &mut Pixels<'_, P>,
    start: isize,
    mut mask_16x16: u32,
    mut mask_8x8: u32,
    mut mask_4x4: u32,
    mut mask_4x4_int: u32,
    thresholds: &[Thresholds; 64],
    lfl: &[u8],
) {
    let pitch = pixels.stride as isize;
    let mut s = start;
    let mut lfl_index = 0;
    let mut mask = mask_16x16 | mask_8x8 | mask_4x4 | mask_4x4_int;
    while mask != 0 {
        let lfi = thresholds[usize::from(lfl[lfl_index])];
        if mask & 1 != 0 {
            if mask_16x16 & 1 != 0 {
                pixels.lpf16(s, 1, pitch, 8, lfi);
            } else if mask_8x8 & 1 != 0 {
                pixels.lpf8(s, 1, pitch, 8, lfi);
            } else if mask_4x4 & 1 != 0 {
                pixels.lpf4(s, 1, pitch, 8, lfi);
            }
        }
        if mask_4x4_int & 1 != 0 {
            pixels.lpf4(s + 4, 1, pitch, 8, lfi);
        }
        s += 8;
        lfl_index += 1;
        mask_16x16 >>= 1;
        mask_8x8 >>= 1;
        mask_4x4 >>= 1;
        mask_4x4_int >>= 1;
        mask >>= 1;
    }
}

/// `vp9_filter_block_plane_non420`: a 4:2:2 or 4:4:0 chroma plane of one
/// superblock, its edge masks built from the blocks' mode info.
#[allow(clippy::too_many_arguments)]
fn filter_plane_non420<P: Pixel>(
    pixels: &mut Pixels<'_, P>,
    start: isize,
    layout: &FrameLayout<'_>,
    (ss_x, ss_y): (usize, usize),
    mi_row: usize,
    mi_col: usize,
    thresholds: &[Thresholds; 64],
) {
    let FrameLayout {
        mi_rows,
        mi_cols,
        blocks,
        ..
    } = *layout;
    let pitch = pixels.stride as isize;
    let row_step = 1 << ss_y;
    let col_step = 1 << ss_x;
    let mut mask_16x16 = [0u32; 8];
    let mut mask_8x8 = [0u32; 8];
    let mut mask_4x4 = [0u32; 8];
    let mut mask_4x4_int = [0u32; 8];
    let mut lfl = [0u8; 64];

    let mut row_start = start;
    let mut r = 0;
    while r < 8 && mi_row + r < mi_rows {
        let mut mask_16x16_c = 0u32;
        let mut mask_8x8_c = 0u32;
        let mut mask_4x4_c = 0u32;
        let mut c = 0;
        while c < 8 && mi_col + c < mi_cols {
            let block = &blocks[(mi_row + r) * mi_cols + mi_col + c];
            let sb_type = usize::from(block.sb_type);
            let skip_this = block.skip_inter;
            // A unit's left or top edge on a block or partition edge is
            // filtered even when the block is skipped.
            let block_edge_left = NUM_4X4_BLOCKS_WIDE_LOOKUP[sb_type] <= 1
                || c & (usize::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[sb_type]) - 1) == 0;
            let skip_this_c = skip_this && !block_edge_left;
            let block_edge_above = NUM_4X4_BLOCKS_HIGH_LOOKUP[sb_type] <= 1
                || r & (usize::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[sb_type]) - 1) == 0;
            let skip_this_r = skip_this && !block_edge_above;
            // get_uv_tx_size
            let tx_size = if block.sb_type < 3 {
                0
            } else {
                UV_TXSIZE_LOOKUP[sb_type][usize::from(block.tx_size)][ss_x][ss_y]
            };
            let skip_border_4x4_c = ss_x == 1 && mi_col + c == mi_cols - 1;
            let skip_border_4x4_r = ss_y == 1 && mi_row + r == mi_rows - 1;

            lfl[(r << 3) + (c >> ss_x)] = block.filter_level;
            if block.filter_level == 0 {
                c += col_step;
                continue;
            }
            let bit = 1u32 << (c >> ss_x);
            match tx_size {
                3 | 2 => {
                    // TX_32X32 and TX_16X16: an edge every 32 or 16 pixels.
                    let period = if tx_size == 3 { 3 } else { 1 };
                    if !skip_this_c && (c >> ss_x) & period == 0 {
                        if skip_border_4x4_c {
                            mask_8x8_c |= bit;
                        } else {
                            mask_16x16_c |= bit;
                        }
                    }
                    if !skip_this_r && (r >> ss_y) & period == 0 {
                        if skip_border_4x4_r {
                            mask_8x8[r] |= bit;
                        } else {
                            mask_16x16[r] |= bit;
                        }
                    }
                }
                _ => {
                    // 8x8 filtering is forced on 32x32 boundaries.
                    if !skip_this_c {
                        if tx_size == 1 || (c >> ss_x) & 3 == 0 {
                            mask_8x8_c |= bit;
                        } else {
                            mask_4x4_c |= bit;
                        }
                    }
                    if !skip_this_r {
                        if tx_size == 1 || (r >> ss_y) & 3 == 0 {
                            mask_8x8[r] |= bit;
                        } else {
                            mask_4x4[r] |= bit;
                        }
                    }
                    if !skip_this && tx_size < 1 && !skip_border_4x4_c {
                        mask_4x4_int[r] |= bit;
                    }
                }
            }
            c += col_step;
        }
        // The leftmost column of the frame is not filtered.
        let border_mask = if mi_col == 0 { !1u32 } else { !0u32 };
        filter_selectively_vert(
            pixels,
            row_start,
            mask_16x16_c & border_mask,
            mask_8x8_c & border_mask,
            mask_4x4_c & border_mask,
            mask_4x4_int[r],
            thresholds,
            &lfl[r << 3..],
        );
        row_start += 8 * pitch;
        r += row_step;
    }

    let mut row_start = start;
    let mut r = 0;
    while r < 8 && mi_row + r < mi_rows {
        let skip_border_4x4_r = ss_y == 1 && mi_row + r == mi_rows - 1;
        let mask_4x4_int_r = if skip_border_4x4_r {
            0
        } else {
            mask_4x4_int[r]
        };
        let (m16, m8, m4) = if mi_row + r == 0 {
            (0, 0, 0)
        } else {
            (mask_16x16[r], mask_8x8[r], mask_4x4[r])
        };
        filter_selectively_horiz(
            pixels,
            row_start,
            m16,
            m8,
            m4,
            mask_4x4_int_r,
            thresholds,
            &lfl[r << 3..],
        );
        row_start += 8 * pitch;
        r += row_step;
    }
}

/// `vp9_filter_block_plane_ss00`.
fn filter_plane_ss00<P: Pixel>(
    pixels: &mut Pixels<'_, P>,
    start: isize,
    lfm: &LoopFilterMask,
    mi_row: usize,
    mi_rows: usize,
    thresholds: &[Thresholds; 64],
) {
    let pitch = pixels.stride as isize;
    let mut mask_16x16 = lfm.left_y[2];
    let mut mask_8x8 = lfm.left_y[1];
    let mut mask_4x4 = lfm.left_y[0];
    let mut mask_4x4_int = lfm.int_4x4_y;
    let mut row_start = start;
    let mut r = 0;
    while r < 8 && mi_row + r < mi_rows {
        filter_selectively_vert_row2(
            pixels,
            row_start,
            false,
            mask_16x16 as u32,
            mask_8x8 as u32,
            mask_4x4 as u32,
            mask_4x4_int as u32,
            thresholds,
            &lfm.lfl_y[r << 3..],
        );
        row_start += 16 * pitch;
        mask_16x16 >>= 16;
        mask_8x8 >>= 16;
        mask_4x4 >>= 16;
        mask_4x4_int >>= 16;
        r += 2;
    }

    let mut mask_16x16 = lfm.above_y[2];
    let mut mask_8x8 = lfm.above_y[1];
    let mut mask_4x4 = lfm.above_y[0];
    let mut mask_4x4_int = lfm.int_4x4_y;
    let mut row_start = start;
    let mut r = 0;
    while r < 8 && mi_row + r < mi_rows {
        let (m16, m8, m4) = if mi_row + r == 0 {
            (0, 0, 0)
        } else {
            (mask_16x16 & 0xff, mask_8x8 & 0xff, mask_4x4 & 0xff)
        };
        filter_selectively_horiz(
            pixels,
            row_start,
            m16 as u32,
            m8 as u32,
            m4 as u32,
            (mask_4x4_int & 0xff) as u32,
            thresholds,
            &lfm.lfl_y[r << 3..],
        );
        row_start += 8 * pitch;
        mask_16x16 >>= 8;
        mask_8x8 >>= 8;
        mask_4x4 >>= 8;
        mask_4x4_int >>= 8;
        r += 1;
    }
}

/// `vp9_filter_block_plane_ss11`.
fn filter_plane_ss11<P: Pixel>(
    pixels: &mut Pixels<'_, P>,
    start: isize,
    lfm: &LoopFilterMask,
    mi_row: usize,
    mi_rows: usize,
    thresholds: &[Thresholds; 64],
) {
    let pitch = pixels.stride as isize;
    let mut lfl_uv = [0u8; 16];
    let mut mask_16x16 = lfm.left_uv[2];
    let mut mask_8x8 = lfm.left_uv[1];
    let mut mask_4x4 = lfm.left_uv[0];
    let mut mask_4x4_int = lfm.int_4x4_uv;
    let mut row_start = start;
    let mut r = 0;
    while r < 8 && mi_row + r < mi_rows {
        for c in 0..4 {
            lfl_uv[(r << 1) + c] = lfm.lfl_y[(r << 3) + (c << 1)];
            lfl_uv[((r + 2) << 1) + c] = lfm.lfl_y[((r + 2) << 3) + (c << 1)];
        }
        filter_selectively_vert_row2(
            pixels,
            row_start,
            true,
            u32::from(mask_16x16),
            u32::from(mask_8x8),
            u32::from(mask_4x4),
            u32::from(mask_4x4_int),
            thresholds,
            &lfl_uv[r << 1..],
        );
        row_start += 16 * pitch;
        mask_16x16 >>= 8;
        mask_8x8 >>= 8;
        mask_4x4 >>= 8;
        mask_4x4_int >>= 8;
        r += 4;
    }

    let mut mask_16x16 = lfm.above_uv[2];
    let mut mask_8x8 = lfm.above_uv[1];
    let mut mask_4x4 = lfm.above_uv[0];
    let mut mask_4x4_int = lfm.int_4x4_uv;
    let mut row_start = start;
    let mut r = 0;
    while r < 8 && mi_row + r < mi_rows {
        let skip_border_4x4_r = mi_row + r == mi_rows - 1;
        let mask_4x4_int_r = if skip_border_4x4_r {
            0
        } else {
            mask_4x4_int & 0xf
        };
        let (m16, m8, m4) = if mi_row + r == 0 {
            (0, 0, 0)
        } else {
            (mask_16x16 & 0xf, mask_8x8 & 0xf, mask_4x4 & 0xf)
        };
        filter_selectively_horiz(
            pixels,
            row_start,
            u32::from(m16),
            u32::from(m8),
            u32::from(m4),
            u32::from(mask_4x4_int_r),
            thresholds,
            &lfl_uv[r << 1..],
        );
        row_start += 8 * pitch;
        mask_16x16 >>= 4;
        mask_8x8 >>= 4;
        mask_4x4 >>= 4;
        mask_4x4_int >>= 4;
        r += 2;
    }
}

/// The filter level of every segment, reference frame and mode class
/// (`vp9_loop_filter_frame_init`'s `lfi->lvl`), indexed
/// `[segment][reference frame][mode is not ZEROMV]`.
pub fn filter_levels(
    default_level: u8,
    segment_levels: [Option<(bool, i32)>; 8],
    mode_ref_delta_enabled: bool,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
) -> [[[u8; 2]; 4]; 8] {
    let scale = 1 << (default_level >> 5);
    let mut levels = [[[0u8; 2]; 4]; 8];
    for (segment, entry) in levels.iter_mut().enumerate() {
        let mut level = i32::from(default_level);
        if let Some((absolute, data)) = segment_levels[segment] {
            level = if absolute { data } else { level + data }.clamp(0, 63);
        }
        if !mode_ref_delta_enabled {
            *entry = [[level as u8; 2]; 4];
            continue;
        }
        let intra = level + i32::from(ref_deltas[0]) * scale;
        entry[0][0] = intra.clamp(0, 63) as u8;
        for reference in 1..4 {
            for mode in 0..2 {
                let inter = level
                    + i32::from(ref_deltas[reference]) * scale
                    + i32::from(mode_deltas[mode]) * scale;
                entry[reference][mode] = inter.clamp(0, 63) as u8;
            }
        }
    }
    levels
}
