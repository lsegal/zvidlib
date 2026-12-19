//! Slice data and macroblock layer parsing (clauses 7.3.4 and 7.3.5) for both
//! entropy coders, with the context derivations of clause 9.3.3.1.1.

use crate::bitreader::BitReader;
use crate::cabac::{CabacDecoder, init_contexts, read_pcm_samples};
use crate::cavlc;
use crate::error::{Res, malformed};
use crate::params::{Pps, Sps};
use crate::picture::{Frame, MbInfo, MbKind, MbMotion, Pixel, RefPic, Structure, with_planes};
use crate::slice::{SliceHeader, SliceType};
use crate::tables::{
    BLK_XY, CHROMA_DC422_SCAN, FIELD_SCAN4, FIELD_SCAN8, GOLOMB_TO_INTER_CBP,
    GOLOMB_TO_INTER_CBP_GRAY, GOLOMB_TO_INTRA_CBP, GOLOMB_TO_INTRA_CBP_GRAY, ZIGZAG4, ZIGZAG8,
};
use crate::transform::{LevelScale4, LevelScale8};

// The CABAC decoder carries its contexts inline; one lives per slice.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Entropy<'a> {
    Cavlc(BitReader<'a>),
    Cabac(CabacDecoder<'a>),
}

/// Prediction list use of a partition: bit 0 L0, bit 1 L1.
pub(crate) const PRED_L0: u8 = 1;
pub(crate) const PRED_L1: u8 = 2;

/// One B `mb_type` 1..=21: (16x8 if true else 8x16 or 16x16, pred of each
/// partition). Index 0 is unused.
const B_MB_TYPES: [(u8, [u8; 2]); 22] = [
    (0, [0, 0]),
    (0, [1, 0]),
    (0, [2, 0]),
    (0, [3, 0]),
    (1, [1, 1]),
    (2, [1, 1]),
    (1, [2, 2]),
    (2, [2, 2]),
    (1, [1, 2]),
    (2, [1, 2]),
    (1, [2, 1]),
    (2, [2, 1]),
    (1, [1, 3]),
    (2, [1, 3]),
    (1, [2, 3]),
    (2, [2, 3]),
    (1, [3, 1]),
    (2, [3, 1]),
    (1, [3, 2]),
    (2, [3, 2]),
    (1, [3, 3]),
    (2, [3, 3]),
];

/// B `sub_mb_type` 1..=12: (shape, pred). Shape 0 8x8, 1 8x4, 2 4x8, 3 4x4.
const B_SUB_TYPES: [(u8, u8); 13] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 1),
    (2, 1),
    (1, 2),
    (2, 2),
    (1, 3),
    (2, 3),
    (3, 1),
    (3, 2),
    (3, 3),
];

/// The partition layout of an inter macroblock.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct InterLayout {
    /// 0 16x16, 1 16x8, 2 8x16, 3 8x8.
    pub(crate) shape: u8,
    /// The prediction of each macroblock partition (for 8x8, of each
    /// sub-macroblock); 0 for direct sub-macroblocks.
    pub(crate) pred: [u8; 4],
    /// Sub-macroblock shapes for 8x8 (0 8x8, 1 8x4, 2 4x8, 3 4x4).
    pub(crate) sub_shape: [u8; 4],
    /// P_8x8ref0: every reference index is 0 and none is coded.
    pub(crate) ref0: bool,
}

impl InterLayout {
    pub(crate) fn num_parts(&self) -> usize {
        match self.shape {
            0 => 1,
            1 | 2 => 2,
            _ => 4,
        }
    }

    /// The macroblock partition's rectangle in 4x4 units: (x, y, w, h).
    pub(crate) fn part_rect(&self, part: usize) -> (usize, usize, usize, usize) {
        match self.shape {
            0 => (0, 0, 4, 4),
            1 => (0, part * 2, 4, 2),
            2 => (part * 2, 0, 2, 4),
            _ => ((part % 2) * 2, (part / 2) * 2, 2, 2),
        }
    }

    pub(crate) fn num_sub_parts(&self, part: usize) -> usize {
        if self.shape != 3 {
            return 1;
        }
        match self.sub_shape[part] {
            0 => 1,
            1 | 2 => 2,
            _ => 4,
        }
    }

    /// A (sub-)partition's rectangle in 4x4 units.
    pub(crate) fn sub_rect(&self, part: usize, sub: usize) -> (usize, usize, usize, usize) {
        let (x, y, w, h) = self.part_rect(part);
        if self.shape != 3 {
            return (x, y, w, h);
        }
        match self.sub_shape[part] {
            0 => (x, y, 2, 2),
            1 => (x, y + sub, 2, 1),
            2 => (x + sub, y, 1, 2),
            _ => (x + sub % 2, y + sub / 2, 1, 1),
        }
    }

    /// The macroblock partition containing 8x8 block `b8`.
    pub(crate) fn part_of_8x8(&self, b8: usize) -> usize {
        match self.shape {
            0 => 0,
            1 => b8 / 2,
            2 => b8 % 2,
            _ => b8,
        }
    }
}

/// What a macroblock's `mb_type` says.
#[derive(Clone, Copy, Debug)]
pub(crate) enum MbType {
    I4x4,
    I16x16 { mode: u8, cbp: u8 },
    IPcm,
    PSkip,
    BDirect,
    Inter(InterLayout),
}

/// The residual levels of one macroblock, in raster coefficient order.
pub(crate) struct Coeffs {
    pub(crate) luma: [[i32; 16]; 16],
    pub(crate) luma8: [[i32; 64]; 4],
    pub(crate) luma_dc: [i32; 16],
    /// The chroma DC levels of each component in raster order of its
    /// `c` matrix: 2x2 for 4:2:0, 2 wide by 4 high for 4:2:2.
    pub(crate) chroma_dc: [[i32; 8]; 2],
    /// The chroma AC levels of each 4x4 block, 4 (4:2:0) or 8 (4:2:2) per
    /// component in raster order of their 2-wide grid.
    pub(crate) chroma_ac: [[[i32; 16]; 8]; 2],
    /// Raster 4x4 luma blocks with levels (AC levels for Intra_16x16).
    pub(crate) luma_nz: u16,
    pub(crate) luma8_nz: u8,
    pub(crate) luma_dc_nz: bool,
    pub(crate) chroma_dc_nz: [bool; 2],
    pub(crate) chroma_ac_nz: [u8; 2],
}

impl Coeffs {
    pub(crate) fn new() -> Self {
        Self {
            luma: [[0; 16]; 16],
            luma8: [[0; 64]; 4],
            luma_dc: [0; 16],
            chroma_dc: [[0; 8]; 2],
            chroma_ac: [[[0; 16]; 8]; 2],
            luma_nz: 0,
            luma8_nz: 0,
            luma_dc_nz: false,
            chroma_dc_nz: [false; 2],
            chroma_ac_nz: [0; 2],
        }
    }

    pub(crate) fn clear(&mut self) {
        for b in 0..16 {
            if self.luma_nz & (1 << b) != 0 {
                self.luma[b] = [0; 16];
            }
        }
        for b in 0..4 {
            if self.luma8_nz & (1 << b) != 0 {
                self.luma8[b] = [0; 64];
            }
        }
        if self.luma_dc_nz {
            self.luma_dc = [0; 16];
        }
        for c in 0..2 {
            if self.chroma_dc_nz[c] {
                self.chroma_dc[c] = [0; 8];
            }
            for b in 0..8 {
                if self.chroma_ac_nz[c] & (1 << b) != 0 {
                    self.chroma_ac[c][b] = [0; 16];
                }
            }
        }
        self.luma_nz = 0;
        self.luma8_nz = 0;
        self.luma_dc_nz = false;
        self.chroma_dc_nz = [false; 2];
        self.chroma_ac_nz = [0; 2];
    }
}

/// Per-reference-pair weights and the temporal direct scale factors of one
/// slice.
pub(crate) struct SliceTools {
    /// Implicit bi-prediction weights `(w0, w1)` per `[refIdxL0][refIdxL1]`.
    pub(crate) implicit: Vec<Vec<(i32, i32)>>,
    /// Temporal direct: per `refIdxL0`, `Some(DistScaleFactor)` or `None`
    /// when the direct vector is copied (long-term or equal POCs).
    pub(crate) dist_scale: Vec<Option<i32>>,
    /// The same for the top and bottom field macroblocks of an MBAFF frame,
    /// over their field reference lists.
    pub(crate) implicit_field: [Vec<Vec<(i32, i32)>>; 2],
    pub(crate) dist_scale_field: [Vec<Option<i32>>; 2],
    /// `PicOrderCnt` of the current frame or field.
    pub(crate) poc: i32,
}

/// Decodes the macroblocks of one slice into the current picture.
///
/// Macroblock state lives in frame-sized arrays indexed by "storage" address
/// `row * width_mbs + x`, where the rows are frame macroblock rows: a field
/// picture's macroblock row `r` of parity `p` is stored in row `2r + p`, and
/// an MBAFF pair in row `r` stores its top macroblock in row `2r` and its
/// bottom macroblock in row `2r + 1`. `mb_addr` and `mb_y` are storage
/// addresses; [`SliceDecoder::luma_view`] maps them to samples.
pub(crate) struct SliceDecoder<'a> {
    pub(crate) sps: &'a Sps,
    pub(crate) pps: &'a Pps,
    pub(crate) hdr: &'a SliceHeader,
    pub(crate) slice_num: u32,
    pub(crate) width_mbs: usize,
    pub(crate) height_mbs: usize,
    pub(crate) frame: &'a mut Frame,
    pub(crate) mbs: &'a mut [MbInfo],
    pub(crate) motion: &'a mut [MbMotion],
    pub(crate) refs: &'a [Vec<RefPic>; 2],
    /// The field reference lists of an MBAFF frame's field macroblocks:
    /// `[parity][list]`, each frame entry split into the field of the same
    /// parity then the other one.
    pub(crate) field_refs: &'a [[Vec<RefPic>; 2]; 2],
    pub(crate) structure: Structure,
    pub(crate) scale4: &'a [LevelScale4; 6],
    pub(crate) scale8: &'a [LevelScale8; 2],
    pub(crate) tools: SliceTools,
    pub(crate) mb_addr: usize,
    pub(crate) mb_x: usize,
    pub(crate) mb_y: usize,
    /// The current macroblock is a field macroblock.
    pub(crate) mb_field: bool,
    pub(crate) qp: i32,
    pub(crate) prev_qp_delta_nonzero: bool,
    pub(crate) coeffs: Coeffs,
    /// I_PCM samples: 256 luma, then up to 128 per chroma component.
    pub(crate) pcm: [u16; 512],
}

/// A neighboring macroblock: `None` when not available.
pub(crate) type Nb = Option<usize>;

impl<'a> SliceDecoder<'a> {
    pub(crate) fn available(&self, addr: usize) -> bool {
        self.mbs[addr].slice == self.slice_num
    }

    /// `QpBdOffsetY`.
    pub(crate) fn qp_bd_offset(&self) -> i32 {
        6 * (self.frame.depth[0] as i32 - 8)
    }

    /// The parity of the current field picture or field macroblock.
    pub(crate) fn parity(&self) -> usize {
        if self.structure.is_field() {
            self.structure.parity()
        } else {
            self.mb_y & 1
        }
    }

    /// Where the current macroblock's luma samples are: (plane offset,
    /// stride, x, y), with (x, y) its top-left sample in the frame or field
    /// the stride and offset select.
    pub(crate) fn luma_view(&self) -> (usize, usize, usize, usize) {
        let width = self.frame.width;
        if self.mb_field {
            (
                (self.mb_y & 1) * width,
                width * 2,
                self.mb_x * 16,
                (self.mb_y >> 1) * 16,
            )
        } else {
            (0, width, self.mb_x * 16, self.mb_y * 16)
        }
    }

    /// The same for the chroma planes.
    pub(crate) fn chroma_view(&self) -> (usize, usize, usize, usize) {
        let (offset, stride, x, y) = self.luma_view();
        (
            offset / 2,
            stride / 2,
            x / 2,
            y >> self.frame.chroma_shift_y,
        )
    }

    /// `MbHeightC`: 8 for 4:2:0, 16 for 4:2:2.
    pub(crate) fn mb_height_c(&self) -> usize {
        self.sps.mb_height_c()
    }

    /// The reference list `list` as the current macroblock indexes it: an
    /// MBAFF field macroblock indexes the fields of the frame list.
    pub(crate) fn ref_list(&self, list: usize) -> &'a [RefPic] {
        if self.mb_field && self.structure == Structure::Frame {
            &self.field_refs[self.mb_y & 1][list]
        } else {
            &self.refs[list]
        }
    }

    /// The neighboring location process (clauses 6.4.12): the macroblock
    /// and the location within it of the luma (or, with `chroma`, chroma)
    /// sample at (`xn`, `yn`) relative to the current macroblock's top-left
    /// sample, when that macroblock is available. In an MBAFF frame the
    /// location is the physically adjacent sample: a field macroblock's rows
    /// are every other line of its pair, and the row above its first is the
    /// previous line of the same parity.
    pub(crate) fn locate(
        &self,
        xn: isize,
        yn: isize,
        chroma: bool,
    ) -> Option<(usize, usize, usize)> {
        let width_c: isize = if chroma { 8 } else { 16 };
        let size: isize = if chroma {
            self.mb_height_c() as isize
        } else {
            16
        };
        let width = self.width_mbs as isize;
        let (dx, xw) = if xn < 0 {
            (-1, xn + width_c)
        } else if xn >= width_c {
            (1, xn - width_c)
        } else {
            (0, xn)
        };
        let x = self.mb_x as isize + dx;
        if x < 0 || x >= width {
            return None;
        }
        if !self.hdr.mbaff {
            let (dy, yw) = if yn < 0 { (-1, yn + size) } else { (0, yn) };
            let step = if self.structure.is_field() { 2 } else { 1 };
            let row = self.mb_y as isize + dy * step;
            if row < 0 {
                return None;
            }
            let addr = (row * width + x) as usize;
            return self
                .available(addr)
                .then_some((addr, xw as usize, yw as usize));
        }
        let pair = (self.mb_y / 2) as isize;
        let bottom = (self.mb_y & 1) as isize;
        let line = if self.mb_field {
            2 * size * pair + bottom + 2 * yn
        } else {
            2 * size * pair + size * bottom + yn
        };
        if line < 0 {
            return None;
        }
        let target_pair = line / (2 * size);
        let within = line - target_pair * 2 * size;
        let top = (2 * target_pair * width + x) as usize;
        let field = if target_pair == pair && x == self.mb_x as isize {
            self.mb_field
        } else if self.available(top) {
            self.mbs[top].field
        } else {
            return None;
        };
        let (sub, yw) = if field {
            (within & 1, within >> 1)
        } else {
            (within / size, within % size)
        };
        let addr = top + (sub * width) as usize;
        self.available(addr)
            .then_some((addr, xw as usize, yw as usize))
    }

    pub(crate) fn mb_a(&self) -> Nb {
        self.locate(-1, 0, false).map(|(addr, _, _)| addr)
    }

    pub(crate) fn mb_b(&self) -> Nb {
        self.locate(0, -1, false).map(|(addr, _, _)| addr)
    }

    /// The macroblock and raster 4x4 block containing the 4x4 block at
    /// (`x`, `y`) relative to the current macroblock, in 4x4 units, with x
    /// and y in -1..=4. Blocks to the right of the current macroblock's
    /// rows are not available.
    pub(crate) fn nb4(&self, x: isize, y: isize) -> Option<(usize, usize)> {
        if (0..4).contains(&x) && (0..4).contains(&y) {
            return Some((self.mb_addr, (y * 4 + x) as usize));
        }
        if x >= 4 && y >= 0 {
            return None;
        }
        let xn = if x < 0 { -1 } else { x * 4 };
        let yn = if y < 0 { -1 } else { y * 4 };
        self.locate(xn, yn, false)
            .map(|(addr, xw, yw)| (addr, (yw / 4) * 4 + xw / 4))
    }

    /// The block above and left of the 4x4 block at (`x`, `y`): the one
    /// containing the sample diagonally before its top-left sample, which
    /// in an MBAFF frame need not be the block left of the one above.
    pub(crate) fn nb4_d(&self, x: isize, y: isize) -> Option<(usize, usize)> {
        if x >= 1 && y >= 1 {
            return Some((self.mb_addr, ((y - 1) * 4 + x - 1) as usize));
        }
        self.locate(x * 4 - 1, y * 4 - 1, false)
            .map(|(addr, xw, yw)| (addr, (yw / 4) * 4 + xw / 4))
    }

    /// The same for the chroma 4x4 blocks, 2 wide and 2 (4:2:0) or 4
    /// (4:2:2) high (x in -1..=1, y in -1 to the last row).
    fn nb_chroma(&self, x: isize, y: isize) -> Option<(usize, usize)> {
        let rows = (self.mb_height_c() / 4) as isize;
        if (0..2).contains(&x) && (0..rows).contains(&y) {
            return Some((self.mb_addr, (y * 2 + x) as usize));
        }
        if x >= 2 || (x < 0 && y < 0) {
            return None;
        }
        let xn = if x < 0 { -1 } else { x * 4 };
        let yn = if y < 0 { -1 } else { y * 4 };
        self.locate(xn, yn, true)
            .map(|(addr, xw, yw)| (addr, (yw / 4) * 2 + xw / 4))
    }

    /// Whether neighbor `nb`, a field macroblock or not, differs from the
    /// current macroblock in an MBAFF frame: its vertical vectors and
    /// reference indices are then in other units.
    pub(crate) fn field_mismatch(&self, addr: usize) -> bool {
        self.hdr.mbaff && self.mbs[addr].field != self.mb_field
    }

    pub(crate) fn cur(&mut self) -> &mut MbInfo {
        &mut self.mbs[self.mb_addr]
    }

    /// Decodes the slice's macroblocks from `entropy`.
    pub(crate) fn decode(&mut self, rbsp: &'a [u8]) -> Res<()> {
        let mbaff = self.hdr.mbaff;
        let total = if self.structure.is_field() {
            self.width_mbs * (self.height_mbs / 2)
        } else {
            self.width_mbs * self.height_mbs
        };
        let mut addr = self.hdr.first_mb as usize * (1 + usize::from(mbaff));
        if addr >= total {
            return Err(malformed("first_mb_in_slice is outside the picture"));
        }
        let mut reader = BitReader::new(rbsp);
        reader.skip(self.hdr.data_bit_offset)?;
        let mut entropy = if self.pps.entropy_coding_mode {
            while !reader.byte_aligned() {
                reader.skip(1)?;
            }
            let idc = (self.hdr.slice_type != SliceType::I).then_some(self.hdr.cabac_init_idc);
            Entropy::Cabac(CabacDecoder::new(
                rbsp,
                reader.byte_pos(),
                init_contexts(self.hdr.slice_qp, idc),
            )?)
        } else {
            Entropy::Cavlc(reader)
        };
        self.qp = self.hdr.slice_qp;
        self.prev_qp_delta_nonzero = false;
        self.mb_field = self.structure.is_field();
        let inter = self.hdr.slice_type != SliceType::I;
        let mut skip_run: Option<u32> = None;
        // MBAFF: whether the top macroblock of the pair was skipped, and the
        // bottom one's mb_skip_flag when CABAC read it early.
        let mut top_skipped = false;
        let mut bottom_skip = false;
        loop {
            if addr >= total {
                return Err(malformed("slice runs past the end of the picture"));
            }
            let top_of_pair = mbaff && addr % 2 == 0;
            if top_of_pair {
                self.infer_field_flag(addr);
            }
            self.start_mb(addr);
            let mut skipped = false;
            if inter {
                match &mut entropy {
                    Entropy::Cavlc(r) => {
                        let run = match skip_run {
                            Some(run) => run,
                            None => r.ue_max(total as u32, "mb_skip_run")?,
                        };
                        if run > 0 {
                            skipped = true;
                            skip_run = Some(run - 1);
                            // The bottom macroblock is coded: its
                            // mb_field_decoding_flag, which the skipped top
                            // one shares, follows the run.
                            if top_of_pair && run == 1 && r.more_rbsp_data() {
                                let field = r.flag()?;
                                self.set_mb_field(field);
                            }
                        } else {
                            skip_run = None;
                        }
                    }
                    Entropy::Cabac(c) => {
                        skipped = if mbaff && !top_of_pair && top_skipped {
                            bottom_skip
                        } else {
                            let inc = self.skip_ctx_inc();
                            c.decision(self.skip_ctx_offset() + inc) == 1
                        };
                        if skipped && top_of_pair {
                            // The skipped top macroblock needs the pair's
                            // field decoding flag, which comes after the
                            // bottom macroblock's mb_skip_flag.
                            self.mbs[self.mb_addr].kind = if self.hdr.slice_type == SliceType::B {
                                MbKind::BSkip
                            } else {
                                MbKind::PSkip
                            };
                            let top = self.mb_addr;
                            self.mb_addr += self.width_mbs;
                            self.mb_y += 1;
                            let inc = self.skip_ctx_inc();
                            self.mb_addr = top;
                            self.mb_y -= 1;
                            bottom_skip = c.decision(self.skip_ctx_offset() + inc) == 1;
                            if !bottom_skip {
                                let inc = self.field_flag_ctx_inc();
                                let field = c.decision(70 + inc) == 1;
                                self.set_mb_field(field);
                            }
                        }
                    }
                }
            }
            if top_of_pair {
                top_skipped = skipped;
            }
            if skipped {
                self.decode_skip()?;
            } else {
                if top_of_pair {
                    let field = match &mut entropy {
                        Entropy::Cavlc(r) => r.flag()?,
                        Entropy::Cabac(c) => {
                            let inc = self.field_flag_ctx_inc();
                            c.decision(70 + inc) == 1
                        }
                    };
                    self.set_mb_field(field);
                }
                self.macroblock(&mut entropy)?;
            }
            let more = match &mut entropy {
                Entropy::Cavlc(r) => {
                    if skipped && skip_run != Some(0) {
                        true
                    } else {
                        // After the last macroblock of a run the slice ends
                        // unless a coded macroblock follows, which reads no
                        // run of its own (`skip_run` stays `Some(0)`).
                        r.more_rbsp_data()
                    }
                }
                Entropy::Cabac(c) => {
                    if c.overran() {
                        return Err(malformed("CABAC slice data ended early"));
                    }
                    // An MBAFF slice ends only after a pair's bottom
                    // macroblock.
                    top_of_pair || c.terminate() == 0
                }
            };
            if !more {
                break;
            }
            addr += 1;
        }
        Ok(())
    }

    /// The storage address (see [`SliceDecoder`]) of the macroblock with
    /// address `addr` in decoding order.
    fn storage_addr(&self, addr: usize) -> usize {
        let width = self.width_mbs;
        if self.hdr.mbaff {
            let pair = addr / 2;
            (2 * (pair / width) + addr % 2) * width + pair % width
        } else if self.structure.is_field() {
            (2 * (addr / width) + self.structure.parity()) * width + addr % width
        } else {
            addr
        }
    }

    fn start_mb(&mut self, addr: usize) {
        let storage = self.storage_addr(addr);
        self.mb_addr = storage;
        self.mb_x = storage % self.width_mbs;
        self.mb_y = storage / self.width_mbs;
        let slice = self.slice_num;
        self.mbs[storage] = MbInfo {
            slice,
            field: self.mb_field,
            ..MbInfo::default()
        };
        self.motion[storage] = MbMotion {
            field: self.mb_field,
            ..MbMotion::default()
        };
        self.coeffs.clear();
    }

    /// Sets the field decoding flag of the current macroblock pair.
    fn set_mb_field(&mut self, field: bool) {
        self.mb_field = field;
        self.mbs[self.mb_addr].field = field;
        self.motion[self.mb_addr].field = field;
        if self.mb_y & 1 == 1 {
            // The skipped top macroblock of the pair shares the flag.
            let top = self.mb_addr - self.width_mbs;
            self.mbs[top].field = field;
            self.motion[top].field = field;
        }
    }

    /// The inferred mb_field_decoding_flag of an MBAFF pair whose flag is
    /// not (yet) read: the left pair's, else the pair above's, else frame.
    fn infer_field_flag(&mut self, addr: usize) {
        let storage = self.storage_addr(addr);
        let x = storage % self.width_mbs;
        let row = storage / self.width_mbs;
        let left = (x > 0 && self.available(storage - 1)).then(|| storage - 1);
        let above = (row > 0 && self.available(storage - 2 * self.width_mbs))
            .then(|| storage - 2 * self.width_mbs);
        self.mb_field = left.or(above).is_some_and(|nb| self.mbs[nb].field);
    }

    fn field_flag_ctx_inc(&self) -> usize {
        let width = self.width_mbs;
        let top = self.mb_addr - (self.mb_y & 1) * width;
        let cond =
            |nb: Option<usize>| nb.is_some_and(|nb| self.available(nb) && self.mbs[nb].field);
        let left = (self.mb_x > 0).then(|| top - 1);
        let above = (self.mb_y >= 2).then(|| top - 2 * width);
        usize::from(cond(left)) + usize::from(cond(above))
    }

    fn skip_ctx_offset(&self) -> usize {
        if self.hdr.slice_type == SliceType::B {
            24
        } else {
            11
        }
    }

    fn skip_ctx_inc(&self) -> usize {
        let cond = |nb: Nb| nb.is_some_and(|a| !self.mbs[a].kind.is_skip()) as usize;
        cond(self.mb_a()) + cond(self.mb_b())
    }

    fn decode_skip(&mut self) -> Res<()> {
        let qp = self.qp as i8;
        let b_slice = self.hdr.slice_type == SliceType::B;
        let cur = self.cur();
        cur.qp = qp;
        cur.kind = if b_slice {
            MbKind::BSkip
        } else {
            MbKind::PSkip
        };
        if b_slice {
            cur.direct = 0xF;
        }
        self.prev_qp_delta_nonzero = false;
        if b_slice {
            self.direct_motion(0xF)?;
        } else {
            self.p_skip_motion()?;
        }
        self.motion[self.mb_addr].intra = false;
        self.reconstruct_inter(&MbType::PSkip)?;
        Ok(())
    }

    fn read_mb_type(&mut self, entropy: &mut Entropy<'_>) -> Res<MbType> {
        let slice_type = self.hdr.slice_type;
        let raw = match entropy {
            Entropy::Cavlc(r) => r.ue_max(48, "mb_type")?,
            Entropy::Cabac(c) => match slice_type {
                SliceType::I => {
                    let cond = |nb: Nb| {
                        nb.is_some_and(|a| {
                            self.mbs[a].kind != MbKind::I4x4 && self.mbs[a].kind != MbKind::I8x8
                        }) as usize
                    };
                    let inc = cond(self.mb_a()) + cond(self.mb_b());
                    c.intra_mb_type(3, true, inc)
                }
                SliceType::P => c.p_mb_type(),
                SliceType::B => {
                    let cond = |nb: Nb| {
                        nb.is_some_and(|a| {
                            !matches!(self.mbs[a].kind, MbKind::BSkip | MbKind::BDirect)
                        }) as usize
                    };
                    let inc = cond(self.mb_a()) + cond(self.mb_b());
                    c.b_mb_type(inc)
                }
            },
        };
        let intra_type = |t: u32| -> Res<MbType> {
            Ok(match t {
                0 => MbType::I4x4,
                1..=24 => {
                    let t = t - 1;
                    let mode = (t % 4) as u8;
                    let chroma = ((t / 4) % 3) as u8;
                    if chroma != 0 && self.sps.monochrome {
                        return Err(malformed("4:0:0 mb_type codes chroma residual"));
                    }
                    let luma = if t >= 12 { 15 } else { 0 };
                    MbType::I16x16 {
                        mode,
                        cbp: luma | (chroma << 4),
                    }
                }
                25 => MbType::IPcm,
                _ => return Err(malformed("mb_type is out of range")),
            })
        };
        match slice_type {
            SliceType::I => intra_type(raw),
            SliceType::P => match raw {
                0..=4 => {
                    let mut layout = InterLayout {
                        shape: raw.min(3) as u8,
                        pred: [PRED_L0; 4],
                        ..InterLayout::default()
                    };
                    layout.ref0 = raw == 4;
                    Ok(MbType::Inter(layout))
                }
                _ => intra_type(raw - 5),
            },
            SliceType::B => match raw {
                0 => Ok(MbType::BDirect),
                1..=21 => {
                    let (shape, pred) = B_MB_TYPES[raw as usize];
                    Ok(MbType::Inter(InterLayout {
                        shape,
                        pred: [pred[0], pred[1], 0, 0],
                        ..InterLayout::default()
                    }))
                }
                22 => Ok(MbType::Inter(InterLayout {
                    shape: 3,
                    ..InterLayout::default()
                })),
                _ => intra_type(raw - 23),
            },
        }
    }

    fn macroblock(&mut self, entropy: &mut Entropy<'_>) -> Res<()> {
        let mut mb_type = self.read_mb_type(entropy)?;
        if let MbType::IPcm = mb_type {
            return self.pcm(entropy);
        }
        let mut transform8x8 = false;
        let mut no_sub_less_than_8x8 = true;
        match &mut mb_type {
            MbType::Inter(layout) if layout.shape == 3 => {
                self.cur().kind = MbKind::Inter;
                self.motion[self.mb_addr].intra = false;
                let b_slice = self.hdr.slice_type == SliceType::B;
                let mut direct_mask = 0u8;
                for part in 0..4 {
                    let sub = match entropy {
                        Entropy::Cavlc(r) => {
                            r.ue_max(if b_slice { 12 } else { 3 }, "sub_mb_type")?
                        }
                        Entropy::Cabac(c) => {
                            if b_slice {
                                c.b_sub_mb_type()
                            } else {
                                c.p_sub_mb_type()
                            }
                        }
                    } as usize;
                    if b_slice {
                        if sub == 0 {
                            direct_mask |= 1 << part;
                            layout.pred[part] = 0;
                            layout.sub_shape[part] = 0;
                            if !self.sps.direct_8x8_inference {
                                no_sub_less_than_8x8 = false;
                            }
                        } else {
                            let (shape, pred) = B_SUB_TYPES[sub];
                            layout.sub_shape[part] = shape;
                            layout.pred[part] = pred;
                            if shape != 0 {
                                no_sub_less_than_8x8 = false;
                            }
                        }
                    } else {
                        layout.sub_shape[part] = sub as u8;
                        layout.pred[part] = PRED_L0;
                        if sub != 0 {
                            no_sub_less_than_8x8 = false;
                        }
                    }
                }
                self.cur().direct = direct_mask;
                if direct_mask != 0 {
                    self.direct_motion(direct_mask)?;
                }
                self.inter_pred(entropy, *layout)?;
            }
            MbType::Inter(layout) => {
                self.cur().kind = MbKind::Inter;
                self.motion[self.mb_addr].intra = false;
                self.inter_pred(entropy, *layout)?;
            }
            MbType::BDirect => {
                self.cur().kind = MbKind::BDirect;
                self.cur().direct = 0xF;
                self.motion[self.mb_addr].intra = false;
                self.direct_motion(0xF)?;
            }
            MbType::I4x4 => {
                if self.pps.transform_8x8_mode {
                    transform8x8 = self.read_transform_flag(entropy)?;
                }
                self.cur().kind = if transform8x8 {
                    MbKind::I8x8
                } else {
                    MbKind::I4x4
                };
                self.intra_modes(entropy, transform8x8)?;
                self.chroma_pred_mode(entropy)?;
            }
            MbType::I16x16 { .. } => {
                self.cur().kind = MbKind::I16x16;
                self.chroma_pred_mode(entropy)?;
            }
            MbType::IPcm | MbType::PSkip => unreachable!(),
        }
        let cbp = match mb_type {
            MbType::I16x16 { cbp, .. } => cbp,
            _ => {
                let intra = matches!(mb_type, MbType::I4x4);
                let cbp = self.read_cbp(entropy, intra)?;
                let direct16 = matches!(mb_type, MbType::BDirect);
                // Clause 7.3.5: transform_size_8x8_flag after coded_block_pattern.
                let has_luma_residual = cbp & 15 != 0;
                let inter_8x8_partitions =
                    !intra && no_sub_less_than_8x8 && (!direct16 || self.sps.direct_8x8_inference);
                if has_luma_residual && self.pps.transform_8x8_mode && inter_8x8_partitions {
                    transform8x8 = self.read_transform_flag(entropy)?;
                }
                cbp
            }
        };
        self.cur().cbp = cbp;
        self.cur().transform8x8 = transform8x8;
        let i16 = matches!(mb_type, MbType::I16x16 { .. });
        if cbp != 0 || i16 {
            // Clause 7.4.5: mb_qp_delta is in -(26 + QpBdOffsetY / 2) to
            // 25 + QpBdOffsetY / 2, and QPY wraps within -QpBdOffsetY to 51.
            let bd = self.qp_bd_offset();
            let (min, max) = (-(26 + bd / 2), 25 + bd / 2);
            let delta = match entropy {
                Entropy::Cavlc(r) => r.se_range(min, max, "mb_qp_delta")?,
                Entropy::Cabac(c) => {
                    let inc = usize::from(self.prev_qp_delta_nonzero);
                    c.mb_qp_delta(inc)?
                }
            };
            if !(min..=max).contains(&delta) {
                return Err(malformed("mb_qp_delta is out of range"));
            }
            self.prev_qp_delta_nonzero = delta != 0;
            self.qp = (self.qp + delta + 52 + 2 * bd) % (52 + bd) - bd;
            let qp = self.qp as i8;
            self.cur().qp = qp;
            self.residual(entropy, i16, cbp, transform8x8)?;
        } else {
            self.prev_qp_delta_nonzero = false;
            let qp = self.qp as i8;
            self.cur().qp = qp;
        }

        match mb_type {
            MbType::I4x4 | MbType::I16x16 { .. } => self.reconstruct_intra(&mb_type),
            _ => self.reconstruct_inter(&mb_type),
        }
    }

    fn pcm(&mut self, entropy: &mut Entropy<'_>) -> Res<()> {
        // A 4:0:0 macroblock codes only its 256 luma samples.
        let monochrome = self.sps.monochrome;
        let height_c = self.mb_height_c();
        let samples = if monochrome {
            256
        } else {
            256 + 2 * 8 * height_c
        };
        match entropy {
            Entropy::Cavlc(r) => {
                while !r.byte_aligned() {
                    r.skip(1)?;
                }
                read_pcm_samples(r, &mut self.pcm[..samples], self.frame.depth)?;
            }
            Entropy::Cabac(c) => c.read_pcm(&mut self.pcm[..samples], self.frame.depth)?,
        }
        let pcm_qp = -self.qp_bd_offset();
        let cur = &mut self.mbs[self.mb_addr];
        cur.kind = MbKind::IPcm;
        // QP'Y is 0: QPY is -QpBdOffsetY.
        cur.qp = pcm_qp as i8;
        cur.cbp = 0x2F;
        cur.total_coeff = [16; 32];
        cur.cbf_dc = 7;
        cur.nonzero = 0xFFFF;
        // The QP prediction continues from the previous macroblock's QP:
        // I_PCM has no mb_qp_delta and its own QP'Y is 0 for deblocking.
        self.prev_qp_delta_nonzero = false;
        let luma = self.luma_view();
        let chroma = self.chroma_view();
        let pcm = &self.pcm;
        with_planes!(&mut self.frame.planes, planes => {
            let (offset, stride, x, y) = luma;
            for row in 0..16 {
                let start = offset + (y + row) * stride + x;
                let src = &pcm[row * 16..row * 16 + 16];
                for (sample, &value) in planes[0][start..start + 16].iter_mut().zip(src) {
                    *sample = Pixel::from_clipped(i32::from(value));
                }
            }
            // A 4:0:0 picture keeps its neutral chroma planes.
            let (offset, cstride, x, y) = chroma;
            for c in 0..if monochrome { 0 } else { 2 } {
                for row in 0..height_c {
                    let start = offset + (y + row) * cstride + x;
                    let src = &pcm[256 + c * 8 * height_c + row * 8..][..8];
                    for (sample, &value) in planes[1 + c][start..start + 8].iter_mut().zip(src) {
                        *sample = Pixel::from_clipped(i32::from(value));
                    }
                }
            }
        });
        Ok(())
    }

    fn read_transform_flag(&mut self, entropy: &mut Entropy<'_>) -> Res<bool> {
        Ok(match entropy {
            Entropy::Cavlc(r) => r.flag()?,
            Entropy::Cabac(c) => {
                let cond = |nb: Nb| nb.is_some_and(|a| self.mbs[a].transform8x8) as usize;
                let inc = cond(self.mb_a()) + cond(self.mb_b());
                c.decision(399 + inc) == 1
            }
        })
    }

    /// Whether neighbor `nb` may be used for intra prediction of the current
    /// (intra) macroblock.
    pub(crate) fn intra_avail(&self, nb: Nb) -> bool {
        nb.is_some_and(|a| !self.pps.constrained_intra_pred || self.mbs[a].kind.is_intra())
    }

    fn predicted_intra_mode(&self, x: usize, y: usize) -> u8 {
        let a = self.nb4(x as isize - 1, y as isize);
        let b = self.nb4(x as isize, y as isize - 1);
        let mode_of = |nb: Option<(usize, usize)>| -> Option<u8> {
            let (addr, blk) = nb?;
            let mb = &self.mbs[addr];
            if mb.kind != MbKind::IPcm && !mb.kind.is_intra() && self.pps.constrained_intra_pred {
                return None;
            }
            Some(match mb.kind {
                MbKind::I4x4 | MbKind::I8x8 => mb.intra_modes[blk],
                _ => 2,
            })
        };
        match (mode_of(a), mode_of(b)) {
            (Some(ma), Some(mb)) => ma.min(mb),
            _ => 2,
        }
    }

    fn intra_modes(&mut self, entropy: &mut Entropy<'_>, transform8x8: bool) -> Res<()> {
        let count = if transform8x8 { 4 } else { 16 };
        for k in 0..count {
            let (x, y) = if transform8x8 {
                ((k % 2) * 2, (k / 2) * 2)
            } else {
                (usize::from(BLK_XY[k].0), usize::from(BLK_XY[k].1))
            };
            let rem = match entropy {
                Entropy::Cavlc(r) => {
                    if r.flag()? {
                        None
                    } else {
                        Some(r.u(3)? as u8)
                    }
                }
                Entropy::Cabac(c) => c.intra_pred_mode(),
            };
            let predicted = self.predicted_intra_mode(x, y);
            let mode = match rem {
                None => predicted,
                Some(rem) if rem < predicted => rem,
                Some(rem) => rem + 1,
            };
            let cur = &mut self.mbs[self.mb_addr];
            if transform8x8 {
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    cur.intra_modes[(y + dy) * 4 + x + dx] = mode;
                }
            } else {
                cur.intra_modes[y * 4 + x] = mode;
            }
        }
        Ok(())
    }

    fn chroma_pred_mode(&mut self, entropy: &mut Entropy<'_>) -> Res<()> {
        if self.sps.monochrome {
            // 4:0:0 codes no intra_chroma_pred_mode.
            return Ok(());
        }
        let mode = match entropy {
            Entropy::Cavlc(r) => r.ue_max(3, "intra_chroma_pred_mode")? as u8,
            Entropy::Cabac(c) => {
                let cond = |nb: Nb| {
                    nb.is_some_and(|a| {
                        let mb = &self.mbs[a];
                        mb.kind.is_intra() && mb.kind != MbKind::IPcm && mb.chroma_pred_mode != 0
                    }) as usize
                };
                let inc = cond(self.mb_a()) + cond(self.mb_b());
                c.intra_chroma_pred_mode(inc)
            }
        };
        self.cur().chroma_pred_mode = mode;
        Ok(())
    }

    fn read_cbp(&mut self, entropy: &mut Entropy<'_>, intra: bool) -> Res<u8> {
        match entropy {
            Entropy::Cavlc(r) if self.sps.monochrome => {
                let code = r.ue_max(15, "coded_block_pattern")? as usize;
                Ok(if intra {
                    GOLOMB_TO_INTRA_CBP_GRAY[code]
                } else {
                    GOLOMB_TO_INTER_CBP_GRAY[code]
                })
            }
            Entropy::Cavlc(r) => {
                let code = r.ue_max(47, "coded_block_pattern")? as usize;
                Ok(if intra {
                    GOLOMB_TO_INTRA_CBP[code]
                } else {
                    GOLOMB_TO_INTER_CBP[code]
                })
            }
            Entropy::Cabac(c) => {
                let a = self.mb_a();
                let b = self.mb_b();
                // The 8x8 blocks left of the two rows and above the two
                // columns of the current macroblock.
                let block8 = |xn: isize, yn: isize| {
                    self.locate(xn, yn, false)
                        .map(|(addr, xw, yw)| (addr, (yw / 8) * 2 + xw / 8))
                };
                let left = [block8(-1, 0), block8(-1, 8)];
                let above = [block8(0, -1), block8(8, -1)];
                let mbs = &*self.mbs;
                // condTermFlagN for a luma 8x8 block of a neighbor: 0 when
                // unavailable, I_PCM or its bit is set; 1 otherwise.
                let luma_cond = |nb: Option<(usize, usize)>| -> usize {
                    match nb {
                        None => 0,
                        Some((addr, b8)) => {
                            let mb = &mbs[addr];
                            let coded = !mb.kind.is_skip() && (mb.cbp >> b8) & 1 != 0;
                            usize::from(mb.kind != MbKind::IPcm && !coded)
                        }
                    }
                };
                let luma_inc = |b8: usize, cbp: u8| -> usize {
                    let cond_a = if b8 % 2 == 1 {
                        usize::from((cbp >> (b8 - 1)) & 1 == 0)
                    } else {
                        luma_cond(left[b8 / 2])
                    };
                    let cond_b = if b8 >= 2 {
                        usize::from((cbp >> (b8 - 2)) & 1 == 0)
                    } else {
                        luma_cond(above[b8])
                    };
                    cond_a + 2 * cond_b
                };
                let chroma_cond = |nb: Nb, bin: usize| -> usize {
                    nb.is_some_and(|addr| {
                        let mb = &mbs[addr];
                        if mb.kind == MbKind::IPcm {
                            return true;
                        }
                        if mb.kind.is_skip() {
                            return false;
                        }
                        let chroma = mb.cbp >> 4;
                        if bin == 0 { chroma != 0 } else { chroma == 2 }
                    }) as usize
                };
                let chroma_inc = |bin: usize| chroma_cond(a, bin) + 2 * chroma_cond(b, bin);
                Ok(c.coded_block_pattern(luma_inc, chroma_inc, !self.sps.monochrome))
            }
        }
    }

    /// `nC` for a luma (component 0) or chroma AC (1, 2) 4x4 block.
    fn n_c(&self, comp: usize, x: isize, y: isize) -> i32 {
        let lookup = |nb: Option<(usize, usize)>| -> Option<i32> {
            let (addr, blk) = nb?;
            let index = if comp == 0 {
                blk
            } else {
                16 + (comp - 1) * 8 + blk
            };
            Some(i32::from(self.mbs[addr].total_coeff[index]))
        };
        let (a, b) = if comp == 0 {
            (self.nb4(x - 1, y), self.nb4(x, y - 1))
        } else {
            (self.nb_chroma(x - 1, y), self.nb_chroma(x, y - 1))
        };
        match (lookup(a), lookup(b)) {
            (Some(na), Some(nb)) => (na + nb + 1) >> 1,
            (Some(na), None) => na,
            (None, Some(nb)) => nb,
            (None, None) => 0,
        }
    }

    /// `coded_block_flag`'s ctxIdxInc for a 4x4 block (`cat` 1, 2 luma at
    /// raster (x, y); 4 chroma AC of component `comp` at (x, y)) or a DC
    /// block (`cat` 0 luma, 3 chroma of `comp`).
    fn cbf_inc(&self, cat: usize, comp: usize, x: isize, y: isize) -> usize {
        let intra = self.mbs[self.mb_addr].kind.is_intra();
        let flag = |nb: Option<(usize, usize)>| -> usize {
            let Some((addr, blk)) = nb else {
                return usize::from(intra);
            };
            let mb = &self.mbs[addr];
            if mb.kind == MbKind::IPcm {
                return 1;
            }
            let set = match cat {
                0 => mb.cbf_dc & 1 != 0,
                3 => mb.cbf_dc & (2 << (comp - 1)) != 0,
                4 => mb.total_coeff[16 + (comp - 1) * 8 + blk] != 0,
                _ => mb.total_coeff[blk] != 0,
            };
            usize::from(set)
        };
        let (a, b) = match cat {
            0 | 3 => (
                self.mb_a().map(|addr| (addr, 0)),
                self.mb_b().map(|addr| (addr, 0)),
            ),
            4 => (self.nb_chroma(x - 1, y), self.nb_chroma(x, y - 1)),
            _ => (self.nb4(x - 1, y), self.nb4(x, y - 1)),
        };
        let offset = [0, 4, 8, 12, 16][cat];
        offset + flag(a) + 2 * flag(b)
    }

    /// Reads one 4x4-or-smaller residual block into `scan` (indexed by scan
    /// position from 0 of the coded range). Returns `TotalCoeff`.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &mut self,
        entropy: &mut Entropy<'_>,
        cat: usize,
        comp: usize,
        x: isize,
        y: isize,
        max_coeff: usize,
        scan: &mut [i32],
    ) -> Res<u32> {
        match entropy {
            Entropy::Cavlc(r) => {
                let n_c = match cat {
                    // Chroma DC: -1 for 4:2:0 (four levels), -2 for 4:2:2.
                    3 if max_coeff == 8 => -2,
                    3 => -1,
                    0..=2 => self.n_c(0, x, y),
                    _ => self.n_c(comp, x, y),
                };
                cavlc::residual_block(r, n_c, 0, max_coeff - 1, max_coeff, scan)
            }
            Entropy::Cabac(c) => {
                let inc = self.cbf_inc(cat, comp, x, y);
                if c.decision(85 + inc) == 0 {
                    return Ok(0);
                }
                c.residual_block(cat, max_coeff, self.mb_field, scan)
            }
        }
    }

    fn residual(
        &mut self,
        entropy: &mut Entropy<'_>,
        i16: bool,
        cbp: u8,
        transform8x8: bool,
    ) -> Res<()> {
        let mut scan = [0i32; 64];
        let (scan4, scan8) = if self.mb_field {
            (&FIELD_SCAN4, &FIELD_SCAN8)
        } else {
            (&ZIGZAG4, &ZIGZAG8)
        };
        if i16 {
            scan[..16].fill(0);
            let count = self.block(entropy, 0, 0, 0, 0, 16, &mut scan[..16])?;
            if count > 0 {
                self.coeffs.luma_dc_nz = true;
                self.cur().cbf_dc |= 1;
                for k in 0..16 {
                    self.coeffs.luma_dc[usize::from(scan4[k])] = scan[k];
                }
            }
        }
        let cabac = matches!(entropy, Entropy::Cabac(_));
        for b8 in 0..4 {
            let b8x = (b8 % 2) * 2;
            let b8y = (b8 / 2) * 2;
            if cbp & (1 << b8) == 0 {
                continue;
            }
            if transform8x8 && cabac {
                scan.fill(0);
                let Entropy::Cabac(c) = entropy else {
                    unreachable!()
                };
                let count = c.residual_block(5, 64, self.mb_field, &mut scan)?;
                let block = &mut self.coeffs.luma8[b8];
                for k in 0..64 {
                    block[usize::from(scan8[k])] = scan[k];
                }
                self.coeffs.luma8_nz |= 1 << b8;
                let cur = &mut self.mbs[self.mb_addr];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    cur.total_coeff[(b8y + dy) * 4 + b8x + dx] = count as u8;
                }
                cur.nonzero |= 0x33 << (b8y * 4 + b8x);
                continue;
            }
            let mut any8 = false;
            for sub in 0..4 {
                let x = b8x + sub % 2;
                let y = b8y + sub / 2;
                let raster = y * 4 + x;
                scan[..16].fill(0);
                let (cat, max_coeff) = if i16 { (1, 15) } else { (2, 16) };
                let count = self.block(
                    entropy,
                    cat,
                    0,
                    x as isize,
                    y as isize,
                    max_coeff,
                    &mut scan[..16],
                )?;
                self.mbs[self.mb_addr].total_coeff[raster] = count as u8;
                if count == 0 {
                    continue;
                }
                if transform8x8 {
                    any8 = true;
                    let block = &mut self.coeffs.luma8[b8];
                    for k in 0..16 {
                        block[usize::from(scan8[4 * k + sub])] = scan[k];
                    }
                } else {
                    let block = &mut self.coeffs.luma[raster];
                    let first = usize::from(i16);
                    for k in 0..max_coeff {
                        block[usize::from(scan4[k + first])] = scan[k];
                    }
                    self.coeffs.luma_nz |= 1 << raster;
                    self.mbs[self.mb_addr].nonzero |= 1 << raster;
                }
            }
            if any8 {
                self.coeffs.luma8_nz |= 1 << b8;
                self.mbs[self.mb_addr].nonzero |= 0x33 << (b8y * 4 + b8x);
            }
        }
        let chroma = cbp >> 4;
        // NumC8x8 4x4 blocks of chroma DC per 8x8 chroma block: one 8x8
        // block for 4:2:0, two stacked for 4:2:2.
        let blocks = self.mb_height_c() / 2;
        if chroma != 0 {
            for comp in 1..3 {
                scan[..blocks].fill(0);
                let count = self.block(entropy, 3, comp, 0, 0, blocks, &mut scan[..blocks])?;
                if count > 0 {
                    self.coeffs.chroma_dc_nz[comp - 1] = true;
                    let dc = &mut self.coeffs.chroma_dc[comp - 1];
                    if blocks == 8 {
                        // The 4:2:2 chroma DC scan (8-330), into raster order
                        // of the 2x4 matrix `c`.
                        for (raster, &k) in CHROMA_DC422_SCAN.iter().enumerate() {
                            dc[raster] = scan[usize::from(k)];
                        }
                    } else {
                        dc[..4].copy_from_slice(&scan[..4]);
                    }
                    self.cur().cbf_dc |= 2 << (comp - 1);
                }
            }
        }
        if chroma == 2 {
            for comp in 1..3 {
                for blk in 0..blocks {
                    let x = (blk % 2) as isize;
                    let y = (blk / 2) as isize;
                    scan[..15].fill(0);
                    let count = self.block(entropy, 4, comp, x, y, 15, &mut scan[..15])?;
                    self.mbs[self.mb_addr].total_coeff[16 + (comp - 1) * 8 + blk] = count as u8;
                    if count > 0 {
                        let block = &mut self.coeffs.chroma_ac[comp - 1][blk];
                        for k in 0..15 {
                            block[usize::from(scan4[k + 1])] = scan[k];
                        }
                        self.coeffs.chroma_ac_nz[comp - 1] |= 1 << blk;
                    }
                }
            }
        }
        Ok(())
    }

    /// `ref_idx_lX` and `mvd_lX` of an inter macroblock, computing its
    /// motion vectors as they are read.
    fn inter_pred(&mut self, entropy: &mut Entropy<'_>, layout: InterLayout) -> Res<()> {
        let parts = layout.num_parts();
        // An MBAFF field macroblock indexes the fields of the frame lists.
        let field_refs = self.mb_field && self.structure == Structure::Frame;
        for list in 0..2 {
            let num_ref = self.hdr.num_ref_idx_active[list] << u32::from(field_refs);
            let flag = if list == 0 { PRED_L0 } else { PRED_L1 };
            for part in 0..parts {
                if layout.pred[part] & flag == 0 {
                    continue;
                }
                let ref_idx = if num_ref > 1 && !layout.ref0 {
                    match entropy {
                        Entropy::Cavlc(r) => {
                            if num_ref == 2 {
                                1 - r.u(1)?
                            } else {
                                r.ue_max(num_ref - 1, "ref_idx")?
                            }
                        }
                        Entropy::Cabac(c) => {
                            let inc = self.ref_idx_inc(list, &layout, part);
                            c.ref_idx(inc, num_ref - 1)?
                        }
                    }
                } else {
                    0
                };
                if ref_idx >= num_ref {
                    return Err(malformed("ref_idx is out of range"));
                }
                self.set_ref(list, &layout, part, ref_idx as i8)?;
            }
        }
        for list in 0..2 {
            let flag = if list == 0 { PRED_L0 } else { PRED_L1 };
            for part in 0..parts {
                if layout.pred[part] & flag == 0 {
                    continue;
                }
                for sub in 0..layout.num_sub_parts(part) {
                    let (x, y, w, h) = layout.sub_rect(part, sub);
                    let mut mvd = [0i32; 2];
                    for (comp, value) in mvd.iter_mut().enumerate() {
                        *value = match entropy {
                            Entropy::Cavlc(r) => r.se()?,
                            Entropy::Cabac(c) => {
                                let inc = self.mvd_inc(list, comp, x, y);
                                c.mvd(if comp == 0 { 40 } else { 47 }, inc)?
                            }
                        };
                    }
                    let saturated = [
                        mvd[0].unsigned_abs().min(255) as u8,
                        mvd[1].unsigned_abs().min(255) as u8,
                    ];
                    let cur = &mut self.mbs[self.mb_addr];
                    for dy in 0..h {
                        for dx in 0..w {
                            cur.mvd[list][(y + dy) * 4 + x + dx] = saturated;
                        }
                    }
                    let shape = if layout.shape == 3 { 3 } else { layout.shape };
                    let ref_idx = self.motion[self.mb_addr].ref_idx[list][(y / 2) * 2 + x / 2];
                    let mvp = self.predict_mv(list, x, y, w, h, ref_idx, shape, part);
                    let mv = [
                        (mvp[0] + mvd[0]).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                        (mvp[1] + mvd[1]).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    ];
                    let motion = &mut self.motion[self.mb_addr];
                    for dy in 0..h {
                        for dx in 0..w {
                            motion.mv[list][(y + dy) * 4 + x + dx] = mv;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn set_ref(&mut self, list: usize, layout: &InterLayout, part: usize, ref_idx: i8) -> Res<()> {
        let id = self
            .ref_list(list)
            .get(ref_idx as usize)
            .map(|r| r.id)
            .ok_or_else(|| malformed("ref_idx names a missing reference picture"))?;
        let motion = &mut self.motion[self.mb_addr];
        for b8 in 0..4 {
            if layout.part_of_8x8(b8) == part {
                motion.ref_idx[list][b8] = ref_idx;
                motion.ref_id[list][b8] = id;
            }
        }
        Ok(())
    }

    fn ref_idx_inc(&self, list: usize, layout: &InterLayout, part: usize) -> usize {
        let (x, y, _, _) = layout.part_rect(part);
        let cond = |nb: Option<(usize, usize)>| -> usize {
            let Some((addr, blk)) = nb else { return 0 };
            let mb = &self.mbs[addr];
            if mb.kind.is_skip() || mb.kind.is_intra() || mb.kind == MbKind::BDirect {
                return 0;
            }
            let b8 = (blk / 8) * 2 + (blk % 4) / 2;
            if mb.direct & (1 << b8) != 0 {
                return 0;
            }
            // A field neighbor's indices count fields: a frame macroblock
            // sees index 1 as its frame 0.
            let threshold = if self.field_mismatch(addr) && !self.mb_field {
                1
            } else {
                0
            };
            usize::from(self.motion[addr].ref_idx[list][b8] > threshold)
        };
        cond(self.nb4(x as isize - 1, y as isize)) + 2 * cond(self.nb4(x as isize, y as isize - 1))
    }

    fn mvd_inc(&self, list: usize, comp: usize, x: usize, y: usize) -> usize {
        let value = |nb: Option<(usize, usize)>| -> u32 {
            nb.map_or(0, |(addr, blk)| {
                let value = u32::from(self.mbs[addr].mvd[list][blk][comp]);
                // Vertical differences scale between frame and field units.
                if comp == 1 && self.field_mismatch(addr) {
                    if self.mb_field {
                        value >> 1
                    } else {
                        value << 1
                    }
                } else {
                    value
                }
            })
        };
        let sum = value(self.nb4(x as isize - 1, y as isize))
            + value(self.nb4(x as isize, y as isize - 1));
        if sum < 3 {
            0
        } else if sum > 32 {
            2
        } else {
            1
        }
    }
}
