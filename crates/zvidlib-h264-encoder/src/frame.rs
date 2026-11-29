//! Macroblock decisions, reconstruction and slice coding for one picture.
//!
//! Every picture is one slice. Key frames are IDR pictures of intra
//! macroblocks, each predicted as one 16x16 block or as sixteen 4x4 blocks,
//! whichever costs less; anchor pictures after them are P pictures predicted from the
//! previous anchor, whose macroblocks are skipped, coded as one 16x16
//! partition with a quarter-sample motion vector, or intra coded where that is
//! cheaper. With B pictures, those between two anchors predict from both:
//! their macroblocks are skipped or coded with spatial direct prediction, as
//! one 16x16 partition from either anchor or the average of both, or intra.
//! B pictures are not references. Once every macroblock is coded, the in-loop
//! deblocking filter runs over the reconstruction, which is then exactly the
//! decoder's output and what later pictures predict from. The slice data is
//! entropy coded with CAVLC or, for Main profile streams, CABAC.

use crate::bitstream::{BitWriter, NalType, nal_unit};
use crate::cabac::{BlockCat, CabacWriter, MbTypeSuffix, cabac_zero_words, ctx};
use crate::cavlc::write_block;
use crate::deblock::{MbEdgeInfo, deblock_picture};
use crate::params::{LOG2_MAX_FRAME_NUM, LOG2_MAX_POC_LSB};
use crate::predict::{
    ChromaMode, Intra4Mode, Intra16Mode, LumaReference, Neighbors, Neighbors4, Plane, chroma_mc,
    intra_chroma, intra4, intra16,
};
use crate::tables::{INTER_CBP_TO_CODE, INTRA_CBP_TO_CODE, LUMA_BLOCK_XY, ZIGZAG_4X4, chroma_qp};
use crate::transform::{
    dequantize_4x4, dequantize_chroma_dc, dequantize_luma_dc, forward_4x4, hadamard_2x2,
    hadamard_4x4, inverse_4x4, quantize_4x4, quantize_dc,
};

/// A 4:2:0 picture whose dimensions are whole macroblocks.
#[derive(Clone, Debug)]
pub(crate) struct Picture {
    pub(crate) y: Plane,
    pub(crate) cb: Plane,
    pub(crate) cr: Plane,
}

impl Picture {
    pub(crate) fn new(mb_width: usize, mb_height: usize) -> Self {
        Self {
            y: Plane::new(mb_width * 16, mb_height * 16),
            cb: Plane::new(mb_width * 8, mb_height * 8),
            cr: Plane::new(mb_width * 8, mb_height * 8),
        }
    }
}

/// The largest motion vector component searched, in quarter samples: 64
/// samples either way, inside every level's vertical range.
const MV_LIMIT: i32 = 255;

/// What later macroblocks, and the B pictures that take this picture as
/// their colocated one, need to know about a coded macroblock.
#[derive(Clone, Copy, Debug, Default)]
struct MbState {
    intra: bool,
    skip: bool,
    /// B_Direct_16x16, which a B slice's first `mb_type` bin counts like a
    /// skipped macroblock.
    direct: bool,
    /// The inter prediction of a macroblock that is not intra.
    motion: Motion,
    /// Magnitudes of each list's coded motion vector difference, zero for
    /// skipped, direct and intra macroblocks and for a list not used.
    mvd: [(u32, u32); 2],
    /// `coded_block_pattern`: luma 8x8 bits, then the chroma value << 4.
    cbp: u8,
    /// `intra_chroma_pred_mode` of an intra macroblock.
    chroma_mode: u8,
    /// Which DC blocks have nonzero levels: luma (bit 0), Cb (bit 1) and Cr
    /// (bit 2).
    coded_dc: u8,
    /// `Intra4x4PredMode` of each 4x4 luma block of an Intra4x4 macroblock,
    /// in raster order of the blocks.
    intra4: Option<[u8; 16]>,
    /// `TotalCoeff` of each 4x4 luma block, in raster order of the blocks.
    luma: [u8; 16],
    /// `TotalCoeff` of each chroma AC block, Cb then Cr, raster order.
    chroma: [[u8; 4]; 2],
}

/// Quantized luma residual of a macroblock and its reconstruction.
struct LumaResidual {
    /// Levels of each 4x4 block in raster order of the blocks, coefficients
    /// in raster order. Intra16x16 blocks leave their DC at zero.
    blocks: [[i32; 16]; 16],
    /// Intra16x16 DC levels in raster order of the blocks.
    dc: [i32; 16],
    /// Coded block pattern: one bit per 8x8 for inter macroblocks, 0 or 15
    /// for Intra16x16.
    cbp: u8,
    recon: [u8; 256],
}

/// The Intra4x4 coding of a macroblock's luma: each block's mode, the mode
/// it was predicted to have, its levels, and the reconstruction.
#[derive(Clone)]
struct Intra4Luma {
    /// `Intra4x4PredMode` of each block, raster order.
    modes: [u8; 16],
    /// `predIntra4x4PredMode` of each block, raster order.
    predicted: [u8; 16],
    /// Levels of each block in raster order, coefficients in raster order.
    blocks: [[i32; 16]; 16],
    /// One bit per 8x8.
    cbp: u8,
    recon: [u8; 256],
    /// Summed SATD of each block's prediction plus the mode's rate, the
    /// measure inter macroblocks are compared by.
    cost: u32,
    /// Squared error of the reconstruction plus the rate of the modes and
    /// levels, the measure Intra16x16 is compared by.
    rd_cost: f64,
}

/// How an intra macroblock predicts its luma.
enum IntraLuma {
    Intra16(Intra16Mode),
    Intra4(Box<Intra4Luma>),
}

/// Quantized chroma residual of a macroblock and its reconstruction.
struct ChromaResidual {
    dc: [[i32; 4]; 2],
    ac: [[[i32; 16]; 4]; 2],
    cbp: u8,
    recon: [[u8; 64]; 2],
}

/// A residual block of the current macroblock, for its neighbor-dependent
/// entropy coding.
#[derive(Clone, Copy)]
enum Block {
    LumaDc,
    /// The 4x4 luma block at `(bx, by)`, Intra16x16 AC when `ac`.
    Luma {
        bx: usize,
        by: usize,
        ac: bool,
    },
    ChromaDc {
        component: usize,
    },
    ChromaAc {
        component: usize,
        bx: usize,
        by: usize,
    },
}

/// Which lists an inter macroblock predicts from, list 0 (the previous
/// anchor) and list 1 (the next anchor, in B pictures only), and the
/// quarter-sample luma motion vector for each.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Motion {
    uses: [bool; 2],
    mv: [(i32, i32); 2],
}

impl Motion {
    fn list0(mv: (i32, i32)) -> Self {
        Self {
            uses: [true, false],
            mv: [mv, (0, 0)],
        }
    }
}

/// How a macroblock is coded.
enum MbChoice {
    /// P_Skip or B_Skip, with the motion the decoder infers.
    Skip(Motion),
    /// An inter macroblock with residual: `mb_type` 0 is P_L0_16x16 in a P
    /// slice; in a B slice 0 is B_Direct_16x16 and 1 to 3 are B_L0_16x16,
    /// B_L1_16x16 and B_Bi_16x16.
    Inter {
        mb_type: u32,
        motion: Motion,
    },
    Intra(IntraLuma),
}

/// How a picture is coded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PictureType {
    Idr,
    /// An anchor predicted from the previous anchor.
    P,
    /// A non-reference picture predicted from the anchors either side of it.
    B,
}

/// A coded reference picture: its reconstruction, interpolated luma, and
/// the macroblock states a B picture's direct prediction reads.
struct Anchor {
    picture: Picture,
    luma: LumaReference,
    states: Vec<MbState>,
}

/// Encodes a sequence of pictures, holding the references between them.
pub(crate) struct FrameEncoder {
    mb_width: usize,
    mb_height: usize,
    /// Whether the stream has B pictures, whose slices carry their output
    /// order and predict from the two latest anchors.
    b_pictures: bool,
    /// The anchor before `latest`, kept for B pictures.
    previous: Option<Anchor>,
    latest: Option<Anchor>,
    frame_num: u32,
    idr_pic_id: u32,
    /// The input index of the last IDR picture, where output order restarts.
    idr_index: u64,
    /// Whether slices are CABAC coded, as the picture parameter set signals.
    cabac: bool,
    /// Whether the in-loop deblocking filter is on; tests compare against
    /// pictures coded without it.
    deblocking: bool,
    /// Whether intra macroblocks may use Intra4x4 prediction.
    intra4x4: bool,
    /// Intra4x4 macroblocks in the last picture.
    #[cfg(test)]
    intra4x4_macroblocks: usize,
    #[cfg(test)]
    reconstruction: Option<Picture>,
}

impl FrameEncoder {
    pub(crate) fn new(mb_width: usize, mb_height: usize, cabac: bool, b_pictures: bool) -> Self {
        Self {
            mb_width,
            mb_height,
            b_pictures,
            previous: None,
            latest: None,
            frame_num: 0,
            idr_pic_id: 0,
            idr_index: 0,
            cabac,
            deblocking: true,
            intra4x4: true,
            #[cfg(test)]
            intra4x4_macroblocks: 0,
            #[cfg(test)]
            reconstruction: None,
        }
    }

    /// Turns Intra4x4 prediction off, so intra macroblocks are Intra16x16.
    #[cfg(test)]
    pub(crate) fn without_intra4x4(mut self) -> Self {
        self.intra4x4 = false;
        self
    }

    /// How many macroblocks of the last picture were Intra4x4.
    #[cfg(test)]
    pub(crate) fn intra4x4_macroblocks(&self) -> usize {
        self.intra4x4_macroblocks
    }

    /// Turns the in-loop deblocking filter off, signaling that in every slice.
    #[cfg(test)]
    pub(crate) fn without_deblocking(mut self) -> Self {
        self.deblocking = false;
        self
    }

    /// The last coded picture as the decoder reconstructs it.
    #[cfg(test)]
    pub(crate) fn reconstruction(&self) -> Option<&Picture> {
        self.reconstruction.as_ref()
    }

    /// Codes `source`, input frame `index`, as one slice NAL unit at quantizer
    /// `qp`, returning the unit and the type it was coded as: `kind`, except
    /// that a picture with no anchor to predict from is an IDR picture, and a
    /// B picture with only one anchor, or in a stream without B pictures, a P
    /// picture.
    pub(crate) fn encode(
        &mut self,
        source: &Picture,
        kind: PictureType,
        index: u64,
        qp: u8,
    ) -> (Vec<u8>, PictureType) {
        let kind = match kind {
            _ if self.latest.is_none() => PictureType::Idr,
            PictureType::B if self.previous.is_none() || !self.b_pictures => PictureType::P,
            kind => kind,
        };
        let idr = kind == PictureType::Idr;
        if idr {
            self.frame_num = 0;
            self.idr_index = index;
            self.previous = None;
            self.latest = None;
        }
        let (list0, list1) = match kind {
            PictureType::Idr => (None, None),
            PictureType::P => (self.latest.as_ref(), None),
            PictureType::B => (self.previous.as_ref(), self.latest.as_ref()),
        };
        let mut picture = PictureCoder {
            source,
            kind,
            references: [list0.map(|a| &a.picture), list1.map(|a| &a.picture)],
            luma_references: [list0.map(|a| &a.luma), list1.map(|a| &a.luma)],
            colocated: list1.map(|a| a.states.as_slice()),
            recon: Picture::new(self.mb_width, self.mb_height),
            states: vec![MbState::default(); self.mb_width * self.mb_height],
            mb_width: self.mb_width,
            mb_height: self.mb_height,
            qp,
            lambda: lambda(qp),
            rd_lambda: rd_lambda(qp),
            intra4x4: self.intra4x4,
            intra4x4_macroblocks: 0,
            writer: BitWriter::new(),
            cabac: self.cabac.then(|| CabacWriter::new(qp, idr)),
        };
        let poc_lsb = self.b_pictures.then(|| {
            let order = 2 * (index - self.idr_index);
            (order % (1 << LOG2_MAX_POC_LSB)) as u32
        });
        picture.slice_header(self.frame_num, self.idr_pic_id, poc_lsb, self.deblocking);
        picture.slice_data();
        #[cfg(test)]
        {
            self.intra4x4_macroblocks = picture.intra4x4_macroblocks;
        }
        let PictureCoder {
            mut recon,
            mut writer,
            cabac,
            states,
            ..
        } = picture;
        if self.deblocking {
            let infos: Vec<MbEdgeInfo> = states
                .iter()
                .map(|state| MbEdgeInfo {
                    intra: state.intra,
                    uses: state.motion.uses,
                    mv: state.motion.mv,
                    coded: state.luma.map(|count| count != 0),
                })
                .collect();
            deblock_picture(&mut recon, &infos, self.mb_width, self.mb_height, qp);
        }
        let (nal_type, ref_idc) = match kind {
            PictureType::Idr => (NalType::IdrSlice, 3),
            PictureType::P => (NalType::NonIdrSlice, 3),
            PictureType::B => (NalType::NonIdrSlice, 0),
        };
        let nal = match cabac {
            None => nal_unit(nal_type, ref_idc, &writer.finish_rbsp()),
            Some(cabac) => {
                writer.align_with_ones();
                let mut rbsp = writer.finish_aligned();
                let (data, bins) = cabac.finish();
                rbsp.extend_from_slice(&data);
                let mut nal = nal_unit(nal_type, ref_idc, &rbsp);
                let macroblocks = (self.mb_width * self.mb_height) as u64;
                let words = cabac_zero_words(bins, nal.len() as u64, macroblocks);
                if words > 0 {
                    rbsp.resize(rbsp.len() + 2 * words as usize, 0);
                    nal = nal_unit(nal_type, ref_idc, &rbsp);
                    // A NAL unit never ends in a zero byte (section 7.4.1).
                    nal.push(3);
                }
                nal
            }
        };
        #[cfg(test)]
        {
            self.reconstruction = Some(recon.clone());
        }
        if idr {
            self.idr_pic_id = (self.idr_pic_id + 1) % 2;
        }
        if kind != PictureType::B {
            // Reference pictures advance frame_num; B pictures share the
            // value of the anchor after them.
            self.frame_num = (self.frame_num + 1) % (1 << LOG2_MAX_FRAME_NUM);
            let anchor = Anchor {
                luma: LumaReference::new(&recon.y),
                picture: recon,
                states,
            };
            let latest = self.latest.replace(anchor);
            self.previous = if self.b_pictures { latest } else { None };
        }
        (nal, kind)
    }
}

/// The rate-distortion multiplier for SATD costs at `qp`.
fn lambda(qp: u8) -> u32 {
    (2f64.powf((f64::from(qp) - 12.0) / 6.0)).round().max(1.0) as u32
}

/// Bits of `se(v)` for `value`.
fn se_bits(value: i32) -> u32 {
    let code = if value > 0 {
        value as u32 * 2 - 1
    } else {
        value.unsigned_abs() * 2
    };
    2 * (32 - (code + 1).leading_zeros() - 1) + 1
}

/// The rate-distortion multiplier for squared-error costs at `qp`.
fn rd_lambda(qp: u8) -> f64 {
    0.85 * 2f64.powf((f64::from(qp) - 12.0) / 3.0)
}

/// Bits of `ue(v)` for `value`.
fn ue_bits(value: u32) -> u32 {
    2 * (32 - (value + 1).leading_zeros() - 1) + 1
}

/// Sum of squared differences.
fn ssd(source: &[u8], recon: &[u8]) -> u64 {
    source
        .iter()
        .zip(recon)
        .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
        .sum()
}

/// The CAVLC bits and `TotalCoeff` of a 16-coefficient luma block's levels,
/// in raster order, at `nC`.
fn block_bits(levels: &[i32; 16], nc: u32) -> (u32, u8) {
    let scan: [i32; 16] = std::array::from_fn(|k| levels[ZIGZAG_4X4[k]]);
    let mut writer = BitWriter::new();
    let total = write_block(&mut writer, &scan, Some(nc));
    (writer.bit_len() as u32, total)
}

/// One Intra4x4 mode tried on a block.
struct Intra4Trial {
    mode: Intra4Mode,
    satd: u32,
    rd_cost: f64,
    levels: [i32; 16],
    total: u8,
    recon: [u8; 16],
}

/// Sum of absolute Hadamard-transformed differences over 4x4 blocks.
fn satd(source: &[u8], prediction: &[u8], width: usize) -> u32 {
    let height = source.len() / width;
    let mut total = 0;
    for by in (0..height).step_by(4) {
        for bx in (0..width).step_by(4) {
            let mut block = [0i32; 16];
            for y in 0..4 {
                for x in 0..4 {
                    let at = (by + y) * width + bx + x;
                    block[y * 4 + x] = i32::from(source[at]) - i32::from(prediction[at]);
                }
            }
            hadamard_4x4(&mut block);
            total += block.iter().map(|v| v.unsigned_abs()).sum::<u32>() / 2;
        }
    }
    total
}

fn read_block<const N: usize, const S: usize>(plane: &Plane, x0: usize, y0: usize) -> [u8; S] {
    let mut out = [0u8; S];
    for y in 0..N {
        let start = (y0 + y) * plane.width + x0;
        out[y * N..y * N + N].copy_from_slice(&plane.data[start..start + N]);
    }
    out
}

fn write_block_samples<const N: usize>(plane: &mut Plane, x0: usize, y0: usize, block: &[u8]) {
    write_samples(&mut plane.data, plane.width, x0, y0, block, N);
}

/// Copies the `size`-wide square `block` into `out`, `width` samples a row,
/// at `(x0, y0)`.
fn write_samples(out: &mut [u8], width: usize, x0: usize, y0: usize, block: &[u8], size: usize) {
    for y in 0..size {
        let start = (y0 + y) * width + x0;
        out[start..start + size].copy_from_slice(&block[y * size..y * size + size]);
    }
}

/// The residual of the 4x4 block at `(bx, by)` (in 4-sample units) of an
/// `N`-wide block.
fn residual_4x4(source: &[u8], prediction: &[u8], width: usize, bx: usize, by: usize) -> [i32; 16] {
    std::array::from_fn(|i| {
        let at = (by * 4 + i / 4) * width + bx * 4 + i % 4;
        i32::from(source[at]) - i32::from(prediction[at])
    })
}

/// Adds the inverse-transformed `block` to the prediction of the 4x4 block at
/// `(bx, by)`, storing the clipped result in `recon`.
fn reconstruct_4x4(
    block: &mut [i32; 16],
    prediction: &[u8],
    recon: &mut [u8],
    width: usize,
    bx: usize,
    by: usize,
) {
    inverse_4x4(block);
    for (i, residual) in block.iter().enumerate() {
        let at = (by * 4 + i / 4) * width + bx * 4 + i % 4;
        recon[at] = (i32::from(prediction[at]) + residual).clamp(0, 255) as u8;
    }
}

fn code_luma_inter(source: &[u8; 256], prediction: &[u8; 256], qp: u8) -> LumaResidual {
    let mut result = LumaResidual {
        blocks: [[0; 16]; 16],
        dc: [0; 16],
        cbp: 0,
        recon: [0; 256],
    };
    for (raster, levels) in result.blocks.iter_mut().enumerate() {
        let (bx, by) = (raster % 4, raster / 4);
        let mut block = residual_4x4(source, prediction, 16, bx, by);
        forward_4x4(&mut block);
        quantize_4x4(&mut block, qp, false, false);
        if block.iter().any(|&v| v != 0) {
            result.cbp |= 1 << ((by / 2) * 2 + bx / 2);
        }
        *levels = block;
    }
    for (raster, levels) in result.blocks.iter().enumerate() {
        let (bx, by) = (raster % 4, raster / 4);
        let mut block = *levels;
        dequantize_4x4(&mut block, qp, false);
        reconstruct_4x4(&mut block, prediction, &mut result.recon, 16, bx, by);
    }
    result
}

fn code_luma_intra16(source: &[u8; 256], prediction: &[u8; 256], qp: u8) -> LumaResidual {
    let mut result = LumaResidual {
        blocks: [[0; 16]; 16],
        dc: [0; 16],
        cbp: 0,
        recon: [0; 256],
    };
    let mut dc = [0i32; 16];
    for (raster, levels) in result.blocks.iter_mut().enumerate() {
        let (bx, by) = (raster % 4, raster / 4);
        let mut block = residual_4x4(source, prediction, 16, bx, by);
        forward_4x4(&mut block);
        dc[raster] = block[0];
        quantize_4x4(&mut block, qp, true, true);
        block[0] = 0;
        if block.iter().any(|&v| v != 0) {
            result.cbp = 15;
        }
        *levels = block;
    }
    hadamard_4x4(&mut dc);
    for value in &mut dc {
        *value >>= 1;
    }
    quantize_dc(&mut dc, qp, true);
    result.dc = dc;
    let mut scaled_dc = dc;
    dequantize_luma_dc(&mut scaled_dc, qp);
    for (raster, levels) in result.blocks.iter().enumerate() {
        let (bx, by) = (raster % 4, raster / 4);
        let mut block = *levels;
        dequantize_4x4(&mut block, qp, true);
        block[0] = scaled_dc[raster];
        reconstruct_4x4(&mut block, prediction, &mut result.recon, 16, bx, by);
    }
    result
}

fn code_chroma(
    source: [&[u8; 64]; 2],
    prediction: [&[u8; 64]; 2],
    qp: u8,
    intra: bool,
) -> ChromaResidual {
    let qpc = chroma_qp(qp);
    let mut result = ChromaResidual {
        dc: [[0; 4]; 2],
        ac: [[[0; 16]; 4]; 2],
        cbp: 0,
        recon: [[0; 64]; 2],
    };
    for component in 0..2 {
        let mut dc = [0i32; 4];
        for (index, levels) in result.ac[component].iter_mut().enumerate() {
            let mut block = residual_4x4(
                source[component],
                prediction[component],
                8,
                index % 2,
                index / 2,
            );
            forward_4x4(&mut block);
            dc[index] = block[0];
            quantize_4x4(&mut block, qpc, intra, true);
            block[0] = 0;
            if block.iter().any(|&v| v != 0) {
                result.cbp = 2;
            }
            *levels = block;
        }
        hadamard_2x2(&mut dc);
        quantize_dc(&mut dc, qpc, intra);
        if result.cbp == 0 && dc.iter().any(|&v| v != 0) {
            result.cbp = 1;
        }
        result.dc[component] = dc;
    }
    for component in 0..2 {
        let mut scaled_dc = result.dc[component];
        dequantize_chroma_dc(&mut scaled_dc, qpc);
        for index in 0..4 {
            let mut block = result.ac[component][index];
            dequantize_4x4(&mut block, qpc, true);
            block[0] = scaled_dc[index];
            reconstruct_4x4(
                &mut block,
                prediction[component],
                &mut result.recon[component],
                8,
                index % 2,
                index / 2,
            );
        }
    }
    result
}

/// The coding state of one picture.
struct PictureCoder<'a> {
    source: &'a Picture,
    kind: PictureType,
    /// The reference of list 0 and of list 1.
    references: [Option<&'a Picture>; 2],
    /// The references' interpolated luma, for motion search and compensation.
    luma_references: [Option<&'a LumaReference>; 2],
    /// The macroblocks of list 1's picture, for direct prediction.
    colocated: Option<&'a [MbState]>,
    recon: Picture,
    states: Vec<MbState>,
    mb_width: usize,
    mb_height: usize,
    qp: u8,
    lambda: u32,
    rd_lambda: f64,
    intra4x4: bool,
    intra4x4_macroblocks: usize,
    /// The slice header, and the slice data when it is CAVLC coded.
    writer: BitWriter,
    /// The slice data when it is CABAC coded.
    cabac: Option<CabacWriter>,
}

impl PictureCoder<'_> {
    /// Writes the slice header; `poc_lsb` is `pic_order_cnt_lsb` in a stream
    /// with B pictures and `None` in one without.
    fn slice_header(
        &mut self,
        frame_num: u32,
        idr_pic_id: u32,
        poc_lsb: Option<u32>,
        deblocking: bool,
    ) {
        let kind = self.kind;
        let cabac = self.cabac.is_some();
        let w = &mut self.writer;
        w.ue(0); // first_mb_in_slice
        // slice_type: I, P or B, every slice alike.
        w.ue(match kind {
            PictureType::Idr => 7,
            PictureType::P => 5,
            PictureType::B => 6,
        });
        w.ue(0); // pic_parameter_set_id
        w.bits(LOG2_MAX_FRAME_NUM, frame_num);
        if kind == PictureType::Idr {
            w.ue(idr_pic_id);
        }
        if let Some(lsb) = poc_lsb {
            w.bits(LOG2_MAX_POC_LSB, lsb);
        }
        if kind == PictureType::B {
            w.flag(true); // direct_spatial_mv_pred_flag
        }
        if kind != PictureType::Idr {
            w.flag(false); // num_ref_idx_active_override_flag
            w.flag(false); // ref_pic_list_modification_flag_l0
        }
        if kind == PictureType::B {
            w.flag(false); // ref_pic_list_modification_flag_l1
        }
        match kind {
            PictureType::Idr => {
                w.flag(false); // no_output_of_prior_pics_flag
                w.flag(false); // long_term_reference_flag
            }
            PictureType::P => {
                w.flag(false); // adaptive_ref_pic_marking_mode_flag: sliding window
            }
            // A non-reference picture has no dec_ref_pic_marking.
            PictureType::B => {}
        }
        if cabac && kind != PictureType::Idr {
            w.ue(0); // cabac_init_idc
        }
        w.se(i32::from(self.qp) - 26); // slice_qp_delta
        if deblocking {
            w.ue(0); // disable_deblocking_filter_idc: filter every edge
            w.se(0); // slice_alpha_c0_offset_div2
            w.se(0); // slice_beta_offset_div2
        } else {
            w.ue(1); // disable_deblocking_filter_idc: filter off
        }
    }

    fn state(&self, mbx: isize, mby: isize) -> Option<&MbState> {
        if mbx < 0 || mby < 0 || mbx >= self.mb_width as isize || mby >= self.mb_height as isize {
            return None;
        }
        // Only macroblocks before the current one in raster order are
        // reached, and all of those are coded.
        Some(&self.states[mby as usize * self.mb_width + mbx as usize])
    }

    /// The motion vector predictor of a 16x16 partition predicting from
    /// `list` (section 8.4.1.3). Every list holds one reference, so a
    /// neighbor refers to the same picture whenever it uses the list.
    fn mv_predictor(&self, mbx: usize, mby: usize, list: usize) -> (i32, i32) {
        let (x, y) = (mbx as isize, mby as isize);
        let a = self.state(x - 1, y);
        let b = self.state(x, y - 1);
        let c = self
            .state(x + 1, y - 1)
            .or_else(|| self.state(x - 1, y - 1));
        let info = |n: Option<&MbState>| match n {
            Some(s) if !s.intra && s.motion.uses[list] => (true, s.motion.mv[list]),
            _ => (false, (0, 0)),
        };
        let (mut ia, mut ib, mut ic) = (info(a), info(b), info(c));
        if b.is_none() && c.is_none() && a.is_some() {
            ib = ia;
            ic = ia;
        }
        let matching = [ia, ib, ic].iter().filter(|(refers, _)| *refers).count();
        if matching == 1 {
            for candidate in [&mut ia, &mut ib, &mut ic] {
                if candidate.0 {
                    return candidate.1;
                }
            }
        }
        let median = |p: i32, q: i32, r: i32| p.max(q).min(p.min(q).max(r));
        (
            median(ia.1.0, ib.1.0, ic.1.0),
            median(ia.1.1, ib.1.1, ic.1.1),
        )
    }

    /// The motion vector of a P_Skip macroblock (section 8.4.1.1).
    fn skip_mv(&self, mbx: usize, mby: usize) -> (i32, i32) {
        let (x, y) = (mbx as isize, mby as isize);
        let (Some(a), Some(b)) = (self.state(x - 1, y), self.state(x, y - 1)) else {
            return (0, 0);
        };
        let zero = |s: &MbState| !s.intra && s.motion.mv[0] == (0, 0);
        if zero(a) || zero(b) {
            return (0, 0);
        }
        self.mv_predictor(mbx, mby, 0)
    }

    /// The motion of a B_Skip or B_Direct_16x16 macroblock under spatial
    /// direct prediction (section 8.4.1.2.2). Every macroblock of both
    /// pictures moves as one 16x16 block, so the prediction is the same for
    /// each 8x8 quarter and is one 16x16 motion.
    fn direct_motion(&self, mbx: usize, mby: usize) -> Motion {
        let (x, y) = (mbx as isize, mby as isize);
        let a = self.state(x - 1, y);
        let b = self.state(x, y - 1);
        let c = self
            .state(x + 1, y - 1)
            .or_else(|| self.state(x - 1, y - 1));
        // With one reference a list, the smallest nonnegative reference
        // index among the neighbors is 0 whenever any of them uses the list.
        let refers = |list: usize| {
            [a, b, c]
                .into_iter()
                .flatten()
                .any(|s| !s.intra && s.motion.uses[list])
        };
        let uses = [refers(0), refers(1)];
        if !uses[0] && !uses[1] {
            return Motion {
                uses: [true, true],
                mv: [(0, 0); 2],
            };
        }
        // colZeroFlag: the colocated macroblock of list 1's picture, an
        // anchor whose inter macroblocks use list 0 at index 0, barely moves.
        let colocated =
            self.colocated.expect("B pictures have a colocated picture")[mby * self.mb_width + mbx];
        let (cx, cy) = colocated.motion.mv[0];
        let col_zero = !colocated.intra
            && colocated.motion.uses[0]
            && (-1..=1).contains(&cx)
            && (-1..=1).contains(&cy);
        let mv = |list: usize| {
            if uses[list] && !col_zero {
                self.mv_predictor(mbx, mby, list)
            } else {
                (0, 0)
            }
        };
        Motion {
            uses,
            mv: [mv(0), mv(1)],
        }
    }

    fn slice_data(&mut self) {
        let mut skip_run = 0;
        for mby in 0..self.mb_height {
            for mbx in 0..self.mb_width {
                if self.kind != PictureType::Idr {
                    let choice = self.choose(mbx, mby);
                    let skip = matches!(choice, MbChoice::Skip(_));
                    if self.cabac.is_some() {
                        let inc = self.neighbor_count(mbx, mby, |s| !s.skip);
                        let offset = if self.kind == PictureType::B {
                            ctx::MB_SKIP_B
                        } else {
                            ctx::MB_SKIP_P
                        };
                        self.cabac_writer().decision(offset + inc, skip);
                    } else if skip {
                        skip_run += 1;
                    } else {
                        self.writer.ue(skip_run);
                        skip_run = 0;
                    }
                    match choice {
                        MbChoice::Skip(motion) => self.code_skip_mb(mbx, mby, motion),
                        MbChoice::Inter { mb_type, motion } => {
                            self.code_inter_mb(mbx, mby, mb_type, motion);
                        }
                        MbChoice::Intra(luma) => self.code_intra_mb(mbx, mby, luma),
                    }
                } else {
                    let source = self.source_luma(mbx, mby);
                    let (luma, _) = self.best_intra(mbx, mby, &source);
                    self.code_intra_mb(mbx, mby, luma);
                }
                if let Some(cabac) = &mut self.cabac {
                    let last = mby + 1 == self.mb_height && mbx + 1 == self.mb_width;
                    cabac.terminate(last); // end_of_slice_flag
                }
            }
        }
        if skip_run > 0 {
            self.writer.ue(skip_run);
        }
    }

    fn cabac_writer(&mut self) -> &mut CabacWriter {
        self.cabac.as_mut().expect("the slice is CABAC coded")
    }

    /// How many of the left and top neighbors are available and satisfy
    /// `condition`: the `ctxIdxInc` of several macroblock-level flags.
    fn neighbor_count(
        &self,
        mbx: usize,
        mby: usize,
        condition: impl Fn(&MbState) -> bool,
    ) -> usize {
        let (x, y) = (mbx as isize, mby as isize);
        [self.state(x - 1, y), self.state(x, y - 1)]
            .into_iter()
            .flatten()
            .filter(|s| condition(s))
            .count()
    }

    fn source_luma(&self, mbx: usize, mby: usize) -> [u8; 256] {
        read_block::<16, 256>(&self.source.y, mbx * 16, mby * 16)
    }

    fn source_chroma(&self, mbx: usize, mby: usize) -> [[u8; 64]; 2] {
        [
            read_block::<8, 64>(&self.source.cb, mbx * 8, mby * 8),
            read_block::<8, 64>(&self.source.cr, mbx * 8, mby * 8),
        ]
    }

    /// The prediction from one list's reference.
    fn list_prediction(
        &self,
        mbx: usize,
        mby: usize,
        list: usize,
        mv: (i32, i32),
    ) -> ([u8; 256], [[u8; 64]; 2]) {
        let reference = self.references[list].expect("inter prediction needs a reference");
        let mut luma = [0u8; 256];
        self.luma_references[list]
            .expect("a reference has interpolated luma")
            .predict(mbx * 16, mby * 16, mv, &mut luma);
        let mut chroma = [[0u8; 64]; 2];
        chroma_mc(&reference.cb, mbx * 8, mby * 8, mv, &mut chroma[0]);
        chroma_mc(&reference.cr, mbx * 8, mby * 8, mv, &mut chroma[1]);
        (luma, chroma)
    }

    /// The prediction of `motion`: one list's, or the rounded average of both
    /// (default weighted prediction, section 8.4.2.3.1).
    fn inter_prediction(
        &self,
        mbx: usize,
        mby: usize,
        motion: Motion,
    ) -> ([u8; 256], [[u8; 64]; 2]) {
        match motion.uses {
            [true, true] => {
                let (mut luma, mut chroma) = self.list_prediction(mbx, mby, 0, motion.mv[0]);
                let (luma1, chroma1) = self.list_prediction(mbx, mby, 1, motion.mv[1]);
                average(&mut luma, &luma1);
                average(&mut chroma[0], &chroma1[0]);
                average(&mut chroma[1], &chroma1[1]);
                (luma, chroma)
            }
            [false, true] => self.list_prediction(mbx, mby, 1, motion.mv[1]),
            _ => self.list_prediction(mbx, mby, 0, motion.mv[0]),
        }
    }

    /// Whether `motion` predicts the macroblock well enough that neither its
    /// luma nor its chroma residual has a nonzero level.
    fn predicts_without_residual(&self, mbx: usize, mby: usize, motion: Motion) -> bool {
        let source = self.source_luma(mbx, mby);
        let (luma, chroma) = self.inter_prediction(mbx, mby, motion);
        if code_luma_inter(&source, &luma, self.qp).cbp != 0 {
            return false;
        }
        let source_chroma = self.source_chroma(mbx, mby);
        code_chroma(
            [&source_chroma[0], &source_chroma[1]],
            [&chroma[0], &chroma[1]],
            self.qp,
            false,
        )
        .cbp == 0
    }

    /// The cheapest available Intra16x16 mode and its SATD.
    fn best_intra16(&self, mbx: usize, mby: usize, source: &[u8; 256]) -> (Intra16Mode, u32) {
        let neighbors = Neighbors::<16>::gather(&self.recon.y, mbx * 16, mby * 16);
        let mut best = (Intra16Mode::Dc, u32::MAX);
        let mut prediction = [0u8; 256];
        for mode in Intra16Mode::ALL {
            if !mode.available(&neighbors) {
                continue;
            }
            intra16(mode, &neighbors, &mut prediction);
            let cost = satd(source, &prediction, 16);
            if cost < best.1 {
                best = (mode, cost);
            }
        }
        best
    }

    /// `predIntra4x4PredMode` of the block at `(bx, by)` of the macroblock at
    /// `(mbx, mby)`, given the modes chosen so far in it (section 8.3.1.1).
    fn predicted_intra4_mode(
        &self,
        modes: &[u8; 16],
        mbx: usize,
        mby: usize,
        bx: usize,
        by: usize,
    ) -> u8 {
        let (x, y) = (mbx as isize, mby as isize);
        // A neighbor's mode, or `None` when it is outside the picture; blocks
        // of macroblocks that are not Intra4x4 count as DC.
        let mode_of = |state: Option<&MbState>, index: usize| {
            state.map(|s| s.intra4.map_or(Intra4Mode::Dc as u8, |m| m[index]))
        };
        let left = if bx > 0 {
            Some(modes[by * 4 + bx - 1])
        } else {
            mode_of(self.state(x - 1, y), by * 4 + 3)
        };
        let top = if by > 0 {
            Some(modes[(by - 1) * 4 + bx])
        } else {
            mode_of(self.state(x, y - 1), 12 + bx)
        };
        match (left, top) {
            (Some(a), Some(b)) => a.min(b),
            _ => Intra4Mode::Dc as u8,
        }
    }

    /// Chooses each 4x4 block's mode by SATD plus the mode's rate and codes
    /// the blocks in decoding order, each predicted from the reconstruction
    /// of the ones before it.
    fn intra4_luma(&self, mbx: usize, mby: usize, source: &[u8; 256]) -> Intra4Luma {
        let mut result = Intra4Luma {
            modes: [Intra4Mode::Dc as u8; 16],
            predicted: [Intra4Mode::Dc as u8; 16],
            blocks: [[0; 16]; 16],
            cbp: 0,
            recon: [0; 256],
            cost: 0,
            rd_cost: 0.0,
        };
        // Coefficient counts of the blocks coded so far, for `nC`.
        let mut totals = MbState::default();
        let plane = &self.recon.y;
        let (x0, y0) = (mbx * 16, mby * 16);
        // Decoding order of each block, raster order.
        let mut order = [0usize; 16];
        for (index, &(bx, by)) in LUMA_BLOCK_XY.iter().enumerate() {
            order[by * 4 + bx] = index;
        }
        for (index, &(bx, by)) in LUMA_BLOCK_XY.iter().enumerate() {
            let raster = by * 4 + bx;
            // A sample at offset `(dx, dy)` from the macroblock's corner,
            // from this macroblock's reconstruction when inside it.
            let sample = |dx: isize, dy: isize, recon: &[u8; 256]| {
                if dx >= 0 && dy >= 0 {
                    recon[dy as usize * 16 + dx as usize]
                } else {
                    plane.at((x0 as isize + dx) as usize, (y0 as isize + dy) as usize)
                }
            };
            let (bx0, by0) = (bx as isize * 4, by as isize * 4);
            let has_top = by > 0 || mby > 0;
            let has_left = bx > 0 || mbx > 0;
            let has_top_right = if by == 0 {
                mby > 0 && (bx < 3 || mbx + 1 < self.mb_width)
            } else {
                bx < 3 && order[(by - 1) * 4 + bx + 1] < index
            };
            let recon = &result.recon;
            let row = |dx: isize| -> [u8; 4] {
                std::array::from_fn(|i| sample(bx0 + dx + i as isize, by0 - 1, recon))
            };
            let neighbors = Neighbors4::new(
                has_top.then(|| row(0)),
                has_top_right.then(|| row(4)),
                has_left.then(|| std::array::from_fn(|i| sample(bx0 - 1, by0 + i as isize, recon))),
                (has_top && has_left).then(|| sample(bx0 - 1, by0 - 1, recon)),
            );
            let predicted = self.predicted_intra4_mode(&result.modes, mbx, mby, bx, by);
            let source_block: [u8; 16] =
                std::array::from_fn(|i| source[(by * 4 + i / 4) * 16 + bx * 4 + i % 4]);
            let (left, top) = self.luma_neighbors(&totals, mbx, mby, bx, by);
            let nc = combine_nc(left, top);
            // Each mode coded in full, judged by squared error plus the rate
            // of its mode and levels.
            let mut best: Option<Intra4Trial> = None;
            let mut prediction = [0u8; 16];
            for mode in Intra4Mode::ALL {
                if !mode.available(&neighbors) {
                    continue;
                }
                intra4(mode, &neighbors, &mut prediction);
                let mode_bits = if mode as u8 == predicted { 1 } else { 4 };
                let mut levels = residual_4x4(&source_block, &prediction, 4, 0, 0);
                forward_4x4(&mut levels);
                quantize_4x4(&mut levels, self.qp, true, false);
                let (level_bits, total) = block_bits(&levels, nc);
                let mut block = levels;
                dequantize_4x4(&mut block, self.qp, false);
                let mut recon = [0u8; 16];
                reconstruct_4x4(&mut block, &prediction, &mut recon, 4, 0, 0);
                let rd_cost = ssd(&source_block, &recon) as f64
                    + self.rd_lambda * f64::from(mode_bits + level_bits);
                if best.as_ref().is_none_or(|b| rd_cost < b.rd_cost) {
                    best = Some(Intra4Trial {
                        mode,
                        satd: satd(&source_block, &prediction, 4) + self.lambda * mode_bits,
                        rd_cost,
                        levels,
                        total,
                        recon,
                    });
                }
            }
            let best = best.expect("DC prediction is always available");
            result.modes[raster] = best.mode as u8;
            result.predicted[raster] = predicted;
            result.cost += best.satd;
            result.rd_cost += best.rd_cost;
            if best.total != 0 {
                result.cbp |= 1 << ((by / 2) * 2 + bx / 2);
            }
            totals.luma[raster] = best.total;
            result.blocks[raster] = best.levels;
            let recon = best.recon;
            write_samples(&mut result.recon, 16, bx * 4, by * 4, &recon, 4);
        }
        result
    }

    /// The cheaper of the best Intra16x16 mode and Intra4x4 coding, with its
    /// cost.
    fn best_intra(&self, mbx: usize, mby: usize, source: &[u8; 256]) -> (IntraLuma, u32) {
        let (mode, satd) = self.best_intra16(mbx, mby, source);
        let intra16_cost = satd + self.lambda * 4;
        if !self.intra4x4 {
            return (IntraLuma::Intra16(mode), intra16_cost);
        }
        let intra4 = self.intra4_luma(mbx, mby, source);
        // Both codings judged by squared error plus rate. Intra16x16's
        // `mb_type` carries its coded block pattern, which Intra4x4 codes
        // separately; the chroma costs both the same.
        let intra16_rd = self.intra16_rd_cost(mbx, mby, mode, source);
        let cbp_bits = ue_bits(u32::from(INTRA_CBP_TO_CODE[usize::from(intra4.cbp)]));
        let intra4_rd = intra4.rd_cost + self.rd_lambda * f64::from(1 + cbp_bits);
        if intra4_rd < intra16_rd {
            let cost = intra4.cost;
            (IntraLuma::Intra4(Box::new(intra4)), cost)
        } else {
            (IntraLuma::Intra16(mode), intra16_cost)
        }
    }

    /// Squared error plus rate of coding the luma as Intra16x16 in `mode`.
    fn intra16_rd_cost(
        &self,
        mbx: usize,
        mby: usize,
        mode: Intra16Mode,
        source: &[u8; 256],
    ) -> f64 {
        let neighbors = Neighbors::<16>::gather(&self.recon.y, mbx * 16, mby * 16);
        let mut prediction = [0u8; 256];
        intra16(mode, &neighbors, &mut prediction);
        let luma = code_luma_intra16(source, &prediction, self.qp);
        let mut totals = MbState::default();
        let (left, top) = self.luma_neighbors(&totals, mbx, mby, 0, 0);
        let nc = combine_nc(left, top);
        let scan: [i32; 16] = std::array::from_fn(|k| luma.dc[ZIGZAG_4X4[k]]);
        let mut writer = BitWriter::new();
        write_block(&mut writer, &scan, Some(nc));
        if luma.cbp != 0 {
            for &(bx, by) in &LUMA_BLOCK_XY {
                let (left, top) = self.luma_neighbors(&totals, mbx, mby, bx, by);
                let nc = combine_nc(left, top);
                let block = &luma.blocks[by * 4 + bx];
                let scan: [i32; 15] = std::array::from_fn(|k| block[ZIGZAG_4X4[k + 1]]);
                totals.luma[by * 4 + bx] = write_block(&mut writer, &scan, Some(nc));
            }
        }
        // `mb_type`, a few bits for the mode and the pattern.
        let bits = writer.bit_len() as f64 + 5.0;
        ssd(source, &luma.recon) as f64 + self.rd_lambda * bits
    }

    fn choose(&self, mbx: usize, mby: usize) -> MbChoice {
        if self.kind == PictureType::B {
            return self.choose_b(mbx, mby);
        }
        let source = self.source_luma(mbx, mby);
        let skip_mv = self.skip_mv(mbx, mby);
        if self.predicts_without_residual(mbx, mby, Motion::list0(skip_mv)) {
            return MbChoice::Skip(Motion::list0(skip_mv));
        }
        let (mv, inter_cost) = self.motion_search(mbx, mby, &source, 0, skip_mv);
        let (luma, intra_cost) = self.best_intra(mbx, mby, &source);
        let intra_cost = intra_cost + self.lambda * 8;
        if intra_cost < inter_cost {
            MbChoice::Intra(luma)
        } else {
            MbChoice::Inter {
                mb_type: 0,
                motion: Motion::list0(mv),
            }
        }
    }

    /// Chooses between B_Skip, B_Direct_16x16, the three 16x16 partitions and
    /// intra by SATD plus the bits of the macroblock type and motion vector
    /// differences.
    fn choose_b(&self, mbx: usize, mby: usize) -> MbChoice {
        let source = self.source_luma(mbx, mby);
        let direct = self.direct_motion(mbx, mby);
        if self.predicts_without_residual(mbx, mby, direct) {
            return MbChoice::Skip(direct);
        }
        let lambda = self.lambda;
        let (direct_luma, _) = self.inter_prediction(mbx, mby, direct);
        let mut best = (
            satd(&source, &direct_luma, 16) + lambda,
            MbChoice::Inter {
                mb_type: 0,
                motion: direct,
            },
        );
        // Each search's cost includes one bit of macroblock type; B_L0_16x16
        // and B_L1_16x16 take three, B_Bi_16x16 five.
        let (mv0, cost0) = self.motion_search(mbx, mby, &source, 0, direct.mv[0]);
        let (mv1, cost1) = self.motion_search(mbx, mby, &source, 1, direct.mv[1]);
        let bi = Motion {
            uses: [true, true],
            mv: [mv0, mv1],
        };
        let (bi_luma, _) = self.inter_prediction(mbx, mby, bi);
        let rate = |list: usize, mv: (i32, i32)| {
            let predictor = self.mv_predictor(mbx, mby, list);
            lambda * (se_bits(mv.0 - predictor.0) + se_bits(mv.1 - predictor.1))
        };
        let bi_cost = satd(&source, &bi_luma, 16) + rate(0, mv0) + rate(1, mv1) + lambda * 5;
        let uni = |list: usize, mv: (i32, i32)| {
            let mut motion = Motion::default();
            motion.uses[list] = true;
            motion.mv[list] = mv;
            motion
        };
        for (cost, choice) in [
            (
                cost0 + lambda * 2,
                MbChoice::Inter {
                    mb_type: 1,
                    motion: uni(0, mv0),
                },
            ),
            (
                cost1 + lambda * 2,
                MbChoice::Inter {
                    mb_type: 2,
                    motion: uni(1, mv1),
                },
            ),
            (
                bi_cost,
                MbChoice::Inter {
                    mb_type: 3,
                    motion: bi,
                },
            ),
        ] {
            if cost < best.0 {
                best = (cost, choice);
            }
        }
        let (luma, intra_cost) = self.best_intra(mbx, mby, &source);
        if intra_cost + lambda * 10 < best.0 {
            return MbChoice::Intra(luma);
        }
        best.1
    }

    /// Finds the motion vector into `list`'s reference minimizing SATD plus
    /// the predicted cost of its difference from the predictor, starting from
    /// the neighbors' vectors and `hint`, returning it with that cost.
    fn motion_search(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u8; 256],
        list: usize,
        hint: (i32, i32),
    ) -> ((i32, i32), u32) {
        let predictor = self.mv_predictor(mbx, mby, list);
        let reference = self.luma_references[list].expect("motion search needs a reference");
        let lambda = self.lambda;
        let mut prediction = [0u8; 256];
        let rate =
            |mv: (i32, i32)| lambda * (se_bits(mv.0 - predictor.0) + se_bits(mv.1 - predictor.1));
        let clamp = |mv: (i32, i32)| {
            (
                mv.0.clamp(-MV_LIMIT, MV_LIMIT),
                mv.1.clamp(-MV_LIMIT, MV_LIMIT),
            )
        };
        let integer_cost =
            |mv: (i32, i32)| reference.integer_sad(mbx * 16, mby * 16, mv, source) + rate(mv);
        let round = |v: i32| ((v + 2) >> 2) << 2;
        let (x, y) = (mbx as isize, mby as isize);
        let mut candidates = vec![(0, 0), hint, predictor];
        for neighbor in [
            self.state(x - 1, y),
            self.state(x, y - 1),
            self.state(x + 1, y - 1),
        ]
        .into_iter()
        .flatten()
        {
            if !neighbor.intra && neighbor.motion.uses[list] {
                candidates.push(neighbor.motion.mv[list]);
            }
        }
        let mut best = ((0, 0), u32::MAX);
        for candidate in candidates {
            let mv = clamp((round(candidate.0), round(candidate.1)));
            let mv = (mv.0 & !3, mv.1 & !3);
            let cost = integer_cost(mv);
            if cost < best.1 {
                best = (mv, cost);
            }
        }
        // A diamond search at shrinking integer steps.
        for step in [32, 16, 8, 4] {
            for _ in 0..16 {
                let center = best.0;
                for (dx, dy) in [(step, 0), (-step, 0), (0, step), (0, -step)] {
                    let mv = clamp((center.0 + dx, center.1 + dy));
                    let mv = (mv.0 & !3, mv.1 & !3);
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
        // Half- then quarter-sample refinement, judged by SATD.
        let subpel_cost = |mv: (i32, i32), prediction: &mut [u8; 256]| {
            reference.predict(mbx * 16, mby * 16, mv, prediction);
            satd(source, prediction, 16) + rate(mv)
        };
        let mut best = (best.0, subpel_cost(best.0, &mut prediction));
        for step in [2, 1] {
            let center = best.0;
            for dy in [-step, 0, step] {
                for dx in [-step, 0, step] {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let mv = clamp((center.0 + dx, center.1 + dy));
                    let cost = subpel_cost(mv, &mut prediction);
                    if cost < best.1 {
                        best = (mv, cost);
                    }
                }
            }
        }
        (best.0, best.1 + lambda)
    }

    fn store(
        &mut self,
        mbx: usize,
        mby: usize,
        luma: &[u8; 256],
        chroma: &[[u8; 64]; 2],
        state: MbState,
    ) {
        write_block_samples::<16>(&mut self.recon.y, mbx * 16, mby * 16, luma);
        write_block_samples::<8>(&mut self.recon.cb, mbx * 8, mby * 8, &chroma[0]);
        write_block_samples::<8>(&mut self.recon.cr, mbx * 8, mby * 8, &chroma[1]);
        self.states[mby * self.mb_width + mbx] = state;
    }

    fn code_skip_mb(&mut self, mbx: usize, mby: usize, motion: Motion) {
        let (luma, chroma) = self.inter_prediction(mbx, mby, motion);
        let state = MbState {
            skip: true,
            motion,
            ..MbState::default()
        };
        self.store(mbx, mby, &luma, &chroma, state);
    }

    /// The coefficient counts of the left and top neighbors of the luma
    /// block at `(bx, by)`, `None` where they are outside the picture.
    fn luma_neighbors(
        &self,
        current: &MbState,
        mbx: usize,
        mby: usize,
        bx: usize,
        by: usize,
    ) -> (Option<u8>, Option<u8>) {
        let (x, y) = (mbx as isize, mby as isize);
        let left = if bx > 0 {
            Some(current.luma[by * 4 + bx - 1])
        } else {
            self.state(x - 1, y).map(|s| s.luma[by * 4 + 3])
        };
        let top = if by > 0 {
            Some(current.luma[(by - 1) * 4 + bx])
        } else {
            self.state(x, y - 1).map(|s| s.luma[12 + bx])
        };
        (left, top)
    }

    /// The same for the chroma AC block at `(bx, by)` of `component`.
    fn chroma_neighbors(
        &self,
        current: &MbState,
        component: usize,
        mbx: usize,
        mby: usize,
        bx: usize,
        by: usize,
    ) -> (Option<u8>, Option<u8>) {
        let (x, y) = (mbx as isize, mby as isize);
        let left = if bx > 0 {
            Some(current.chroma[component][by * 2])
        } else {
            self.state(x - 1, y)
                .map(|s| s.chroma[component][by * 2 + 1])
        };
        let top = if by > 0 {
            Some(current.chroma[component][bx])
        } else {
            self.state(x, y - 1).map(|s| s.chroma[component][2 + bx])
        };
        (left, top)
    }

    /// Writes `block`'s levels `scan`, in scan order, returning its number of
    /// nonzero levels. CAVLC predicts the coefficient token from the
    /// neighbors' counts (section 9.2.1); CABAC selects `coded_block_flag`'s
    /// context from whether they have nonzero levels (section 9.3.3.1.1.9).
    fn write_residual(
        &mut self,
        block: Block,
        current: &MbState,
        mbx: usize,
        mby: usize,
        scan: &[i32],
    ) -> u8 {
        let (x, y) = (mbx as isize, mby as isize);
        let dc_neighbors = |bit: u8| {
            let flag = |s: &MbState| u8::from(s.coded_dc & bit != 0);
            (
                self.state(x - 1, y).map(flag),
                self.state(x, y - 1).map(flag),
            )
        };
        let (cat, (left, top)) = match block {
            Block::LumaDc if self.cabac.is_some() => (BlockCat::LumaDc, dc_neighbors(1)),
            // CAVLC predicts the DC block from block 0's neighbors.
            Block::LumaDc => (
                BlockCat::LumaDc,
                self.luma_neighbors(current, mbx, mby, 0, 0),
            ),
            Block::Luma { bx, by, ac } => (
                if ac {
                    BlockCat::LumaAc
                } else {
                    BlockCat::Luma4x4
                },
                self.luma_neighbors(current, mbx, mby, bx, by),
            ),
            Block::ChromaDc { component } => (BlockCat::ChromaDc, dc_neighbors(2 << component)),
            Block::ChromaAc { component, bx, by } => (
                BlockCat::ChromaAc,
                self.chroma_neighbors(current, component, mbx, mby, bx, by),
            ),
        };
        let intra = current.intra;
        match &mut self.cabac {
            None => {
                let nc = (cat != BlockCat::ChromaDc).then(|| combine_nc(left, top));
                write_block(&mut self.writer, scan, nc)
            }
            Some(cabac) => {
                // A neighbor outside the picture counts as coded for an intra
                // macroblock and as empty for an inter one.
                let flag = |n: Option<u8>| usize::from(n.map_or(intra, |count| count != 0));
                cabac.residual_block(cat, flag(left) + 2 * flag(top), scan)
            }
        }
    }

    fn write_chroma(
        &mut self,
        residual: &ChromaResidual,
        state: &mut MbState,
        mbx: usize,
        mby: usize,
    ) {
        if residual.cbp == 0 {
            return;
        }
        for (component, dc) in residual.dc.iter().enumerate() {
            if self.write_residual(Block::ChromaDc { component }, state, mbx, mby, dc) != 0 {
                state.coded_dc |= 2 << component;
            }
        }
        if residual.cbp == 2 {
            for component in 0..2 {
                for index in 0..4 {
                    let (bx, by) = (index % 2, index / 2);
                    let block = &residual.ac[component][index];
                    let scan: [i32; 15] = std::array::from_fn(|k| block[ZIGZAG_4X4[k + 1]]);
                    let block = Block::ChromaAc { component, bx, by };
                    state.chroma[component][index] =
                        self.write_residual(block, state, mbx, mby, &scan);
                }
            }
        }
    }

    fn code_intra_mb(&mut self, mbx: usize, mby: usize, luma: IntraLuma) {
        let source_chroma = self.source_chroma(mbx, mby);
        let cb_neighbors = Neighbors::<8>::gather(&self.recon.cb, mbx * 8, mby * 8);
        let cr_neighbors = Neighbors::<8>::gather(&self.recon.cr, mbx * 8, mby * 8);
        let mut best = (ChromaMode::Dc, u32::MAX, [[0u8; 64]; 2]);
        for chroma_mode in ChromaMode::ALL {
            if !chroma_mode.available(&cb_neighbors) {
                continue;
            }
            let mut predictions = [[0u8; 64]; 2];
            intra_chroma(chroma_mode, &cb_neighbors, &mut predictions[0]);
            intra_chroma(chroma_mode, &cr_neighbors, &mut predictions[1]);
            let cost = satd(&source_chroma[0], &predictions[0], 8)
                + satd(&source_chroma[1], &predictions[1], 8);
            if cost < best.1 {
                best = (chroma_mode, cost, predictions);
            }
        }
        let (chroma_mode, _, chroma_prediction) = best;
        let chroma = code_chroma(
            [&source_chroma[0], &source_chroma[1]],
            [&chroma_prediction[0], &chroma_prediction[1]],
            self.qp,
            true,
        );

        let kind = self.kind;
        // Intra types follow the 5 inter types of a P slice and the 23 of a
        // B slice.
        let type_offset = match kind {
            PictureType::Idr => 0,
            PictureType::P => 5,
            PictureType::B => 23,
        };
        let mut state = MbState {
            intra: true,
            chroma_mode: chroma_mode as u8,
            ..MbState::default()
        };
        let recon = match luma {
            IntraLuma::Intra16(mode) => {
                let source = self.source_luma(mbx, mby);
                let neighbors = Neighbors::<16>::gather(&self.recon.y, mbx * 16, mby * 16);
                let mut prediction = [0u8; 256];
                intra16(mode, &neighbors, &mut prediction);
                let luma = code_luma_intra16(&source, &prediction, self.qp);
                if self.cabac.is_some() {
                    let type_inc = self.intra_mb_type_inc(mbx, mby);
                    let chroma_inc = self.chroma_mode_inc(mbx, mby);
                    let cabac = self.cabac_writer();
                    let suffix = match kind {
                        PictureType::Idr => MbTypeSuffix::I(type_inc),
                        PictureType::P => {
                            cabac.decision(ctx::MB_TYPE_P, true); // the intra prefix
                            MbTypeSuffix::P
                        }
                        PictureType::B => {
                            cabac.b_mb_type(type_inc, &B_INTRA_PREFIX);
                            MbTypeSuffix::B
                        }
                    };
                    cabac.intra16_mb_type(suffix, mode as u8, chroma.cbp, luma.cbp != 0);
                    cabac.intra_chroma_pred_mode(chroma_inc, chroma_mode as u8);
                    cabac.zero_mb_qp_delta();
                } else {
                    let mb_type = 1
                        + mode as u32
                        + 4 * u32::from(chroma.cbp)
                        + if luma.cbp != 0 { 12 } else { 0 };
                    self.writer.ue(mb_type + type_offset);
                    self.writer.ue(chroma_mode as u32);
                    self.writer.se(0); // mb_qp_delta
                }
                state.cbp = luma.cbp | (chroma.cbp << 4);
                // The DC block's own count is not one any neighbor predicts
                // from.
                let scan: [i32; 16] = std::array::from_fn(|k| luma.dc[ZIGZAG_4X4[k]]);
                if self.write_residual(Block::LumaDc, &state, mbx, mby, &scan) != 0 {
                    state.coded_dc |= 1;
                }
                if luma.cbp != 0 {
                    for &(bx, by) in &LUMA_BLOCK_XY {
                        let block = &luma.blocks[by * 4 + bx];
                        let scan: [i32; 15] = std::array::from_fn(|k| block[ZIGZAG_4X4[k + 1]]);
                        let block = Block::Luma { bx, by, ac: true };
                        state.luma[by * 4 + bx] =
                            self.write_residual(block, &state, mbx, mby, &scan);
                    }
                }
                luma.recon
            }
            IntraLuma::Intra4(luma) => {
                self.intra4x4_macroblocks += 1;
                let cbp = luma.cbp | (chroma.cbp << 4);
                if self.cabac.is_some() {
                    self.write_cabac_intra4_header(mbx, mby, &luma, chroma_mode as u8, cbp);
                } else {
                    self.writer.ue(type_offset); // mb_type: I_NxN
                    for &(bx, by) in &LUMA_BLOCK_XY {
                        let raster = by * 4 + bx;
                        let (mode, predicted) = (luma.modes[raster], luma.predicted[raster]);
                        self.writer.flag(mode == predicted); // prev_intra4x4_pred_mode_flag
                        if mode != predicted {
                            // rem_intra4x4_pred_mode
                            self.writer
                                .bits(3, u32::from(if mode < predicted { mode } else { mode - 1 }));
                        }
                    }
                    self.writer.ue(chroma_mode as u32);
                    self.writer
                        .ue(u32::from(INTRA_CBP_TO_CODE[usize::from(cbp)]));
                    if cbp != 0 {
                        self.writer.se(0); // mb_qp_delta
                    }
                }
                state.cbp = cbp;
                state.intra4 = Some(luma.modes);
                self.write_luma_4x4(&luma.blocks, luma.cbp, &mut state, mbx, mby);
                luma.recon
            }
        };
        self.write_chroma(&chroma, &mut state, mbx, mby);
        self.store(mbx, mby, &recon, &chroma.recon, state);
    }

    /// Writes the 16-coefficient luma blocks of the 8x8s `cbp` marks coded.
    fn write_luma_4x4(
        &mut self,
        blocks: &[[i32; 16]; 16],
        cbp: u8,
        state: &mut MbState,
        mbx: usize,
        mby: usize,
    ) {
        for &(bx, by) in &LUMA_BLOCK_XY {
            if cbp & (1 << ((by / 2) * 2 + bx / 2)) == 0 {
                continue;
            }
            let block = &blocks[by * 4 + bx];
            let scan: [i32; 16] = std::array::from_fn(|k| block[ZIGZAG_4X4[k]]);
            let block = Block::Luma { bx, by, ac: false };
            state.luma[by * 4 + bx] = self.write_residual(block, state, mbx, mby, &scan);
        }
    }

    fn code_inter_mb(&mut self, mbx: usize, mby: usize, mb_type: u32, motion: Motion) {
        let source = self.source_luma(mbx, mby);
        let source_chroma = self.source_chroma(mbx, mby);
        let (prediction, chroma_prediction) = self.inter_prediction(mbx, mby, motion);
        let luma = code_luma_inter(&source, &prediction, self.qp);
        let chroma = code_chroma(
            [&source_chroma[0], &source_chroma[1]],
            [&chroma_prediction[0], &chroma_prediction[1]],
            self.qp,
            false,
        );
        // B_Direct_16x16 infers its motion; the others send each used list's
        // vector difference, list 0 first.
        let direct = self.kind == PictureType::B && mb_type == 0;
        let mut mvds: [Option<(i32, i32)>; 2] = [None; 2];
        if !direct {
            for (list, mvd) in mvds.iter_mut().enumerate() {
                if motion.uses[list] {
                    let predictor = self.mv_predictor(mbx, mby, list);
                    let mv = motion.mv[list];
                    *mvd = Some((mv.0 - predictor.0, mv.1 - predictor.1));
                }
            }
        }
        let cbp = luma.cbp | (chroma.cbp << 4);
        if self.cabac.is_some() {
            self.write_cabac_inter_header(mbx, mby, mb_type, mvds, cbp);
        } else {
            self.writer.ue(mb_type);
            for (x, y) in mvds.into_iter().flatten() {
                self.writer.se(x);
                self.writer.se(y);
            }
            self.writer
                .ue(u32::from(INTER_CBP_TO_CODE[usize::from(cbp)]));
            if cbp != 0 {
                self.writer.se(0); // mb_qp_delta
            }
        }
        let magnitude = |mvd: Option<(i32, i32)>| {
            mvd.map_or((0, 0), |(x, y)| (x.unsigned_abs(), y.unsigned_abs()))
        };
        let mut state = MbState {
            direct,
            motion,
            mvd: [magnitude(mvds[0]), magnitude(mvds[1])],
            cbp,
            ..MbState::default()
        };
        self.write_luma_4x4(&luma.blocks, luma.cbp, &mut state, mbx, mby);
        self.write_chroma(&chroma, &mut state, mbx, mby);
        self.store(mbx, mby, &luma.recon, &chroma.recon, state);
    }
}

impl PictureCoder<'_> {
    /// The CABAC `mb_type`, `mvd_l0`, `mvd_l1` and `coded_block_pattern` of
    /// an inter macroblock with residual, and its `mb_qp_delta` when it has
    /// residual (sections 9.3.2.5, 9.3.3.1.1.3, 9.3.3.1.1.4 and 9.3.3.1.1.7).
    /// `mvds` holds each list's vector difference, `None` for a list not
    /// used or for B_Direct_16x16.
    fn write_cabac_inter_header(
        &mut self,
        mbx: usize,
        mby: usize,
        mb_type: u32,
        mvds: [Option<(i32, i32)>; 2],
        cbp: u8,
    ) {
        let (x, y) = (mbx as isize, mby as isize);
        let (left, top) = (self.state(x - 1, y).copied(), self.state(x, y - 1).copied());
        // A neighbor's vector difference for the same list counts; skipped,
        // direct and intra neighbors, and those not using the list, store 0.
        let mvd_inc = |component: &dyn Fn(&MbState) -> u32| {
            let sum: u32 = [left, top].iter().flatten().map(component).sum();
            match sum {
                0..3 => 0,
                3..=32 => 1,
                _ => 2,
            }
        };
        let b_type_inc = self.neighbor_count(mbx, mby, |s| !s.skip && !s.direct);
        let kind = self.kind;
        let incs: [(usize, usize); 2] = std::array::from_fn(|list| {
            (
                mvd_inc(&|s: &MbState| s.mvd[list].0),
                mvd_inc(&|s: &MbState| s.mvd[list].1),
            )
        });
        let cabac = self.cabac_writer();
        if kind == PictureType::B {
            cabac.b_mb_type(b_type_inc, B_MB_TYPE_BINS[mb_type as usize]);
        } else {
            for (bin, offset) in [(false, 0), (false, 1), (false, 2)] {
                cabac.decision(ctx::MB_TYPE_P + offset, bin); // P_L0_16x16
            }
        }
        for (list, mvd) in mvds.iter().enumerate() {
            if let Some((mx, my)) = *mvd {
                cabac.mvd(ctx::MVD_X, incs[list].0, mx);
                cabac.mvd(ctx::MVD_Y, incs[list].1, my);
            }
        }
        self.write_cabac_cbp(mbx, mby, cbp);
        if cbp != 0 {
            self.cabac_writer().zero_mb_qp_delta();
        }
    }

    /// The CABAC `mb_type`, prediction modes, `intra_chroma_pred_mode` and
    /// `coded_block_pattern` of an I_NxN macroblock, and its `mb_qp_delta`
    /// when it has residual (sections 9.3.2.5 and 9.3.3.1.1.3).
    fn write_cabac_intra4_header(
        &mut self,
        mbx: usize,
        mby: usize,
        luma: &Intra4Luma,
        chroma_mode: u8,
        cbp: u8,
    ) {
        let type_inc = self.intra_mb_type_inc(mbx, mby);
        let chroma_inc = self.chroma_mode_inc(mbx, mby);
        let kind = self.kind;
        let cabac = self.cabac_writer();
        match kind {
            PictureType::Idr => cabac.decision(ctx::MB_TYPE_I + type_inc, false), // I_NxN
            PictureType::P => {
                cabac.decision(ctx::MB_TYPE_P, true); // the intra prefix
                cabac.decision(ctx::MB_TYPE_P_INTRA, false); // I_NxN
            }
            PictureType::B => {
                cabac.b_mb_type(type_inc, &B_INTRA_PREFIX);
                cabac.decision(ctx::MB_TYPE_B_INTRA, false); // I_NxN
            }
        }
        for &(bx, by) in &LUMA_BLOCK_XY {
            let raster = by * 4 + bx;
            let (mode, predicted) = (luma.modes[raster], luma.predicted[raster]);
            cabac.decision(ctx::PREV_INTRA4X4_PRED_MODE, mode == predicted);
            if mode != predicted {
                // rem_intra4x4_pred_mode: three fixed-length bins, least
                // significant first.
                let rem = if mode < predicted { mode } else { mode - 1 };
                for bit in 0..3 {
                    cabac.decision(ctx::REM_INTRA4X4_PRED_MODE, (rem >> bit) & 1 != 0);
                }
            }
        }
        cabac.intra_chroma_pred_mode(chroma_inc, chroma_mode);
        self.write_cabac_cbp(mbx, mby, cbp);
        if cbp != 0 {
            self.cabac_writer().zero_mb_qp_delta();
        }
    }

    /// The increment of the first bin of an intra `mb_type` (section
    /// 9.3.3.1.1.3): in an I slice the available neighbors that are not
    /// I_NxN, in a B slice those that are neither B_Skip nor B_Direct_16x16.
    /// P slices code intra types with fixed contexts.
    fn intra_mb_type_inc(&self, mbx: usize, mby: usize) -> usize {
        match self.kind {
            PictureType::B => self.neighbor_count(mbx, mby, |s| !s.skip && !s.direct),
            _ => self.neighbor_count(mbx, mby, |s| s.intra4.is_none()),
        }
    }

    /// The increment of `intra_chroma_pred_mode`'s first bin: the intra
    /// neighbors with a nonzero chroma mode (section 9.3.3.1.1.8).
    fn chroma_mode_inc(&self, mbx: usize, mby: usize) -> usize {
        self.neighbor_count(mbx, mby, |s| s.intra && s.chroma_mode != 0)
    }

    /// The CABAC `coded_block_pattern` (section 9.3.3.1.1.4).
    fn write_cabac_cbp(&mut self, mbx: usize, mby: usize, cbp: u8) {
        let (x, y) = (mbx as isize, mby as isize);
        let (left, top) = (self.state(x - 1, y).copied(), self.state(x, y - 1).copied());
        // A luma 8x8 block's bin counts a neighboring 8x8 block that is
        // available, not skipped and has no residual.
        let luma_empty = |neighbor: Option<MbState>, b8: usize| {
            neighbor.is_some_and(|s| s.skip || (s.cbp >> b8) & 1 == 0)
        };
        let chroma_coded = |neighbor: Option<MbState>, minimum: u8| {
            neighbor.is_some_and(|s| !s.skip && s.cbp >> 4 >= minimum)
        };
        let cabac = self.cabac_writer();
        for b8 in 0..4 {
            let empty_left = if b8 % 2 == 1 {
                (cbp >> (b8 - 1)) & 1 == 0
            } else {
                luma_empty(left, b8 + 1)
            };
            let empty_top = if b8 >= 2 {
                (cbp >> (b8 - 2)) & 1 == 0
            } else {
                luma_empty(top, b8 + 2)
            };
            let inc = usize::from(empty_left) + 2 * usize::from(empty_top);
            cabac.decision(ctx::CBP_LUMA + inc, (cbp >> b8) & 1 != 0);
        }
        let chroma = cbp >> 4;
        let inc = usize::from(chroma_coded(left, 1)) + 2 * usize::from(chroma_coded(top, 1));
        cabac.decision(ctx::CBP_CHROMA + inc, chroma != 0);
        if chroma != 0 {
            let inc = usize::from(chroma_coded(left, 2)) + 2 * usize::from(chroma_coded(top, 2));
            cabac.decision(ctx::CBP_CHROMA + 4 + inc, chroma == 2);
        }
    }
}

/// The bins of the B slice `mb_type`s the encoder writes (table 9-37):
/// B_Direct_16x16, B_L0_16x16, B_L1_16x16 and B_Bi_16x16.
const B_MB_TYPE_BINS: [&[bool]; 4] = [
    &[false],
    &[true, false, false],
    &[true, false, true],
    &[true, true, false, false, false, false],
];

/// The prefix of an intra `mb_type` in a B slice (table 9-37).
const B_INTRA_PREFIX: [bool; 6] = [true, true, true, true, false, true];

/// Replaces each sample of `a` with its rounded average with `b`'s.
fn average(a: &mut [u8], b: &[u8]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a = ((u16::from(*a) + u16::from(*b) + 1) >> 1) as u8;
    }
}

/// `nC` from the counts of the left and top neighbors (section 9.2.1).
fn combine_nc(left: Option<u8>, top: Option<u8>) -> u32 {
    match (left, top) {
        (Some(a), Some(b)) => (u32::from(a) + u32::from(b) + 1) >> 1,
        (Some(n), None) | (None, Some(n)) => u32::from(n),
        (None, None) => 0,
    }
}
