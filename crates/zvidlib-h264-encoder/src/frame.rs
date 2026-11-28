//! Macroblock decisions, reconstruction and slice coding for one picture.
//!
//! Every picture is one slice. Key frames are IDR pictures of Intra16x16
//! macroblocks; other frames are P pictures predicted from the previous
//! picture, whose macroblocks are skipped, split into 16x16, 16x8, 8x16 or
//! 8x8 partitions (each 8x8 further into 8x4, 4x8 or 4x4) with a
//! quarter-sample motion vector each, or intra coded where that is cheaper. Once
//! every macroblock is coded, the in-loop deblocking filter runs over the
//! reconstruction, which is then exactly the decoder's output and the next
//! picture's reference.
//! The slice data is entropy coded with CAVLC or, for Main profile streams,
//! CABAC.

use crate::bitstream::{BitWriter, NalType, nal_unit};
use crate::cabac::{BlockCat, CabacWriter, cabac_zero_words, ctx};
use crate::cavlc::write_block;
use crate::deblock::{MbEdgeInfo, deblock_picture};
use crate::inter::{
    MotionSearch, Mv, Neighbor, Partition, Shape, SubMbType, mv_predictor, skip_mv, sub_partitions,
    ue_bits,
};
use crate::params::LOG2_MAX_FRAME_NUM;
use crate::predict::{
    ChromaMode, Intra16Mode, LumaReference, Neighbors, Plane, chroma_mc, intra_chroma, intra16,
};
use crate::tables::{INTER_CBP_TO_CODE, LUMA_BLOCK_XY, ZIGZAG_4X4, chroma_qp};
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

/// What later macroblocks need to know about a coded one.
#[derive(Clone, Copy, Debug, Default)]
struct MbState {
    intra: bool,
    skip: bool,
    /// Quarter-sample luma motion vector of each 4x4 block of an inter
    /// macroblock, in raster order of the blocks.
    mvs: [Mv; 16],
    /// Magnitudes of the coded motion vector difference of each 4x4 block,
    /// in raster order, zero for skipped and intra macroblocks.
    mvds: [(u32, u32); 16],
    /// `coded_block_pattern`: luma 8x8 bits, then the chroma value << 4.
    cbp: u8,
    /// `intra_chroma_pred_mode` of an intra macroblock.
    chroma_mode: u8,
    /// Which DC blocks have nonzero levels: luma (bit 0), Cb (bit 1) and Cr
    /// (bit 2).
    coded_dc: u8,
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

/// How a macroblock is coded.
enum MbChoice {
    Skip,
    Inter { shape: Shape, mvs: [Mv; 16] },
    Intra { mode: Intra16Mode },
}

/// Encodes a sequence of pictures, holding the reference between them.
pub(crate) struct FrameEncoder {
    mb_width: usize,
    mb_height: usize,
    reference: Option<Picture>,
    frame_num: u32,
    idr_pic_id: u32,
    /// Whether slices are CABAC coded, as the picture parameter set signals.
    cabac: bool,
    /// Whether the in-loop deblocking filter is on; tests compare against
    /// pictures coded without it.
    deblocking: bool,
    /// The most motion vectors two consecutive macroblocks may carry
    /// (`MaxMvsPer2Mb`, table A-1), or `None` when the level sets no limit
    /// that partitioning can reach.
    max_mvs_per_2mb: Option<usize>,
    /// Whether P macroblocks may use partitions smaller than 16x16.
    partitions: bool,
    /// How many inter macroblocks used each `mb_type` (16x16, 16x8, 8x16,
    /// 8x8) and each `sub_mb_type`, for tests.
    #[cfg(test)]
    pub(crate) shape_counts: ShapeCounts,
}

/// Inter macroblock shape statistics.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ShapeCounts {
    pub(crate) mb_types: [usize; 4],
    pub(crate) sub_mb_types: [usize; 4],
}

impl FrameEncoder {
    pub(crate) fn new(mb_width: usize, mb_height: usize, cabac: bool, level_idc: u8) -> Self {
        Self {
            mb_width,
            mb_height,
            reference: None,
            frame_num: 0,
            idr_pic_id: 0,
            cabac,
            deblocking: true,
            // Levels 1 to 3 allow 32 or more, which no pair of macroblocks
            // reaches.
            max_mvs_per_2mb: (level_idc >= 31).then_some(16),
            partitions: true,
            #[cfg(test)]
            shape_counts: ShapeCounts::default(),
        }
    }

    /// Restricts P macroblocks to 16x16 partitions, for comparisons.
    #[cfg(test)]
    pub(crate) fn set_partitions(&mut self, enabled: bool) {
        self.partitions = enabled;
    }

    /// Turns the in-loop deblocking filter off, signaling that in every slice.
    #[cfg(test)]
    pub(crate) fn without_deblocking(mut self) -> Self {
        self.deblocking = false;
        self
    }

    /// The last reconstructed picture, which the next P picture predicts from.
    #[cfg(test)]
    pub(crate) fn reference(&self) -> Option<&Picture> {
        self.reference.as_ref()
    }

    /// Codes `source` as one slice NAL unit at quantizer `qp`: an IDR picture
    /// when `idr` or when there is no reference yet, otherwise a P picture.
    pub(crate) fn encode(&mut self, source: &Picture, idr: bool, qp: u8) -> (Vec<u8>, bool) {
        let idr = idr || self.reference.is_none();
        if idr {
            self.frame_num = 0;
        }
        let reference = if idr { None } else { self.reference.as_ref() };
        let luma_reference = reference.map(|picture| LumaReference::new(&picture.y));
        let mut picture = PictureCoder {
            source,
            reference,
            luma_reference: luma_reference.as_ref(),
            recon: Picture::new(self.mb_width, self.mb_height),
            states: vec![MbState::default(); self.mb_width * self.mb_height],
            mb_width: self.mb_width,
            mb_height: self.mb_height,
            qp,
            lambda: lambda(qp),
            writer: BitWriter::new(),
            cabac: self.cabac.then(|| CabacWriter::new(qp, idr)),
            max_mvs_per_2mb: self.max_mvs_per_2mb,
            partitions: self.partitions,
            #[cfg(test)]
            shape_counts: self.shape_counts,
        };
        picture.slice_header(idr, self.frame_num, self.idr_pic_id, self.deblocking);
        picture.slice_data();
        #[cfg(test)]
        {
            self.shape_counts = picture.shape_counts;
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
                    mvs: state.mvs,
                    coded: state.luma.map(|count| count != 0),
                })
                .collect();
            deblock_picture(&mut recon, &infos, self.mb_width, self.mb_height, qp);
        }
        let nal_type = if idr {
            NalType::IdrSlice
        } else {
            NalType::NonIdrSlice
        };
        let nal = match cabac {
            None => nal_unit(nal_type, 3, &writer.finish_rbsp()),
            Some(cabac) => {
                writer.align_with_ones();
                let mut rbsp = writer.finish_aligned();
                let (data, bins) = cabac.finish();
                rbsp.extend_from_slice(&data);
                let mut nal = nal_unit(nal_type, 3, &rbsp);
                let macroblocks = (self.mb_width * self.mb_height) as u64;
                let words = cabac_zero_words(bins, nal.len() as u64, macroblocks);
                if words > 0 {
                    rbsp.resize(rbsp.len() + 2 * words as usize, 0);
                    nal = nal_unit(nal_type, 3, &rbsp);
                    // A NAL unit never ends in a zero byte (section 7.4.1).
                    nal.push(3);
                }
                nal
            }
        };
        if idr {
            self.idr_pic_id = (self.idr_pic_id + 1) % 2;
        }
        self.frame_num = (self.frame_num + 1) % (1 << LOG2_MAX_FRAME_NUM);
        self.reference = Some(recon);
        (nal, idr)
    }
}

/// The rate-distortion multiplier for SATD costs at `qp`.
fn lambda(qp: u8) -> u32 {
    (2f64.powf((f64::from(qp) - 12.0) / 6.0)).round().max(1.0) as u32
}

/// Sum of absolute Hadamard-transformed differences over 4x4 blocks.
pub(crate) fn satd(source: &[u8], prediction: &[u8], width: usize) -> u32 {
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
    for y in 0..N {
        let start = (y0 + y) * plane.width + x0;
        plane.data[start..start + N].copy_from_slice(&block[y * N..y * N + N]);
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
    reference: Option<&'a Picture>,
    /// The reference's interpolated luma, for motion search and compensation.
    luma_reference: Option<&'a LumaReference>,
    recon: Picture,
    states: Vec<MbState>,
    mb_width: usize,
    mb_height: usize,
    qp: u8,
    lambda: u32,
    /// The slice header, and the slice data when it is CAVLC coded.
    writer: BitWriter,
    /// The slice data when it is CABAC coded.
    cabac: Option<CabacWriter>,
    max_mvs_per_2mb: Option<usize>,
    partitions: bool,
    #[cfg(test)]
    shape_counts: ShapeCounts,
}

impl PictureCoder<'_> {
    fn slice_header(&mut self, idr: bool, frame_num: u32, idr_pic_id: u32, deblocking: bool) {
        let w = &mut self.writer;
        w.ue(0); // first_mb_in_slice
        w.ue(if idr { 7 } else { 5 }); // slice_type: I or P, every slice alike
        w.ue(0); // pic_parameter_set_id
        w.bits(LOG2_MAX_FRAME_NUM, frame_num);
        if idr {
            w.ue(idr_pic_id);
        } else {
            w.flag(false); // num_ref_idx_active_override_flag
            w.flag(false); // ref_pic_list_modification_flag_l0
        }
        if idr {
            w.flag(false); // no_output_of_prior_pics_flag
            w.flag(false); // long_term_reference_flag
        } else {
            w.flag(false); // adaptive_ref_pic_marking_mode_flag: sliding window
            if self.cabac.is_some() {
                w.ue(0); // cabac_init_idc
            }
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

    /// The 4x4 block at `(bx, by)`, in 4x4 units relative to the top-left
    /// block of macroblock `(mbx, mby)`, for motion vector prediction.
    /// Blocks of the current macroblock come from `current`, where `None`
    /// marks a block not decoded yet.
    fn neighbor(
        &self,
        mbx: usize,
        mby: usize,
        current: &[Option<Mv>; 16],
        bx: isize,
        by: isize,
    ) -> Neighbor {
        if (0..4).contains(&bx) && (0..4).contains(&by) {
            return current[by as usize * 4 + bx as usize]
                .map_or(Neighbor::Unavailable, Neighbor::Inter);
        }
        if by >= 0 && bx >= 4 {
            // The macroblock to the right is not decoded yet.
            return Neighbor::Unavailable;
        }
        let dx = bx.div_euclid(4);
        let dy = by.div_euclid(4);
        match self.state(mbx as isize + dx, mby as isize + dy) {
            None => Neighbor::Unavailable,
            Some(s) if s.intra => Neighbor::Intra,
            Some(s) => {
                Neighbor::Inter(s.mvs[by.rem_euclid(4) as usize * 4 + bx.rem_euclid(4) as usize])
            }
        }
    }

    /// The motion vector predictor of `partition` with the current
    /// macroblock's decoded blocks in `current`.
    fn predictor(
        &self,
        mbx: usize,
        mby: usize,
        current: &[Option<Mv>; 16],
        partition: Partition,
    ) -> Mv {
        mv_predictor(partition, |bx, by| self.neighbor(mbx, mby, current, bx, by))
    }

    /// The motion vector of a P_Skip macroblock.
    fn skip_mv(&self, mbx: usize, mby: usize) -> Mv {
        skip_mv(|bx, by| self.neighbor(mbx, mby, &[None; 16], bx, by))
    }

    fn slice_data(&mut self) {
        let mut skip_run = 0;
        // Motion vectors of the previous macroblock in decoding order.
        let mut previous_mvs = 0;
        for mby in 0..self.mb_height {
            for mbx in 0..self.mb_width {
                if self.reference.is_some() {
                    // Every macroblock keeps at least one vector free for the
                    // next, so a skipped or 16x16 macroblock always fits.
                    let budget = match (self.partitions, self.max_mvs_per_2mb) {
                        (false, _) => 1,
                        (true, None) => 16,
                        (true, Some(limit)) => (limit - previous_mvs).min(limit - 1),
                    };
                    let choice = self.choose(mbx, mby, budget);
                    previous_mvs = match &choice {
                        MbChoice::Skip => 1,
                        MbChoice::Inter { shape, .. } => shape.mv_count(),
                        MbChoice::Intra { .. } => 0,
                    };
                    let skip = matches!(choice, MbChoice::Skip);
                    if self.cabac.is_some() {
                        let inc = self.neighbor_count(mbx, mby, |s| !s.skip);
                        self.cabac_writer().decision(ctx::MB_SKIP_P + inc, skip);
                    } else if skip {
                        skip_run += 1;
                    } else {
                        self.writer.ue(skip_run);
                        skip_run = 0;
                    }
                    match choice {
                        MbChoice::Skip => self.code_skip_mb(mbx, mby),
                        MbChoice::Inter { shape, mvs } => self.code_inter_mb(mbx, mby, shape, &mvs),
                        MbChoice::Intra { mode } => self.code_intra_mb_with(mbx, mby, mode, true),
                    }
                } else {
                    self.code_intra_mb(mbx, mby, false);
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

    /// The inter prediction of macroblock `(mbx, mby)` with the motion vector
    /// of each 4x4 block in `mvs`, partitioned as `shape`.
    fn inter_prediction(
        &self,
        mbx: usize,
        mby: usize,
        shape: Shape,
        mvs: &[Mv; 16],
    ) -> ([u8; 256], [[u8; 64]; 2]) {
        let reference = self.reference.expect("inter prediction needs a reference");
        let luma_reference = self
            .luma_reference
            .expect("a reference has interpolated luma");
        let mut luma = [0u8; 256];
        let mut chroma = [[0u8; 64]; 2];
        let mut block = [0u8; 256];
        for p in shape.partitions() {
            let mv = mvs[p.y * 4 + p.x];
            let (w, h) = (p.w * 4, p.h * 4);
            let (x, y) = (p.x * 4, p.y * 4);
            luma_reference.predict_block((mbx * 16 + x, mby * 16 + y), (w, h), mv, &mut block);
            for row in 0..h {
                luma[(y + row) * 16 + x..][..w].copy_from_slice(&block[row * w..][..w]);
            }
            let (cw, ch, cx, cy) = (w / 2, h / 2, x / 2, y / 2);
            for (plane, out) in [&reference.cb, &reference.cr].into_iter().zip(&mut chroma) {
                chroma_mc(
                    plane,
                    (mbx * 8 + cx, mby * 8 + cy),
                    (cw, ch),
                    mv,
                    &mut block,
                );
                for row in 0..ch {
                    out[(cy + row) * 8 + cx..][..cw].copy_from_slice(&block[row * cw..][..cw]);
                }
            }
        }
        (luma, chroma)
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

    /// Decides how to code macroblock `(mbx, mby)` of a P picture, with at
    /// most `budget` motion vectors.
    fn choose(&self, mbx: usize, mby: usize, budget: usize) -> MbChoice {
        let source = self.source_luma(mbx, mby);
        let source_chroma = self.source_chroma(mbx, mby);
        let skip_mv = self.skip_mv(mbx, mby);
        let (luma, chroma) = self.inter_prediction(mbx, mby, Shape::P16x16, &[skip_mv; 16]);
        let skip_luma = code_luma_inter(&source, &luma, self.qp);
        if skip_luma.cbp == 0 {
            let skip_chroma = code_chroma(
                [&source_chroma[0], &source_chroma[1]],
                [&chroma[0], &chroma[1]],
                self.qp,
                false,
            );
            if skip_chroma.cbp == 0 {
                return MbChoice::Skip;
            }
        }
        let (shape, mvs, inter_cost) = self.best_inter(mbx, mby, &source, skip_mv, budget);
        let (mode, intra_satd) = self.best_intra16(mbx, mby, &source);
        let intra_cost = intra_satd + self.lambda * 8;
        if intra_cost < inter_cost {
            MbChoice::Intra { mode }
        } else {
            MbChoice::Inter { shape, mvs }
        }
    }

    /// The cheapest inter partitioning of a macroblock with at most `budget`
    /// motion vectors, its vectors, and its cost: SATD plus the predicted
    /// bits of `mb_type`, `sub_mb_type` and the vector differences.
    fn best_inter(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u8; 256],
        skip_mv: Mv,
        budget: usize,
    ) -> (Shape, [Mv; 16], u32) {
        let lambda = self.lambda;
        let type_cost = |shape: Shape| lambda * ue_bits(shape.mb_type());
        let mut current = [None; 16];
        // The 16x16 search starts from the vectors around the macroblock.
        let (x, y) = (mbx as isize, mby as isize);
        let mut seeds = vec![(0, 0), skip_mv];
        for neighbor in [
            self.state(x - 1, y).map(|s| (s, 3)),
            self.state(x, y - 1).map(|s| (s, 12)),
            self.state(x + 1, y - 1).map(|s| (s, 12)),
        ]
        .into_iter()
        .flatten()
        {
            if !neighbor.0.intra {
                seeds.push(neighbor.0.mvs[neighbor.1]);
            }
        }
        let whole = Shape::P16x16.partitions()[0];
        let cost = self.search_partition(
            mbx,
            mby,
            source,
            &mut current,
            whole,
            &seeds,
            &[32, 16, 8, 4],
        );
        let mv16 = current[0].expect("searched");
        let mut best = (Shape::P16x16, [mv16; 16], cost + type_cost(Shape::P16x16));
        let finish =
            |current: &[Option<Mv>; 16]| current.map(|mv| mv.expect("every block searched"));
        if budget < 2 {
            return best;
        }
        let seeds = [mv16, skip_mv, (0, 0)];
        // Four 8x8 sub-macroblocks first. Where they do not beat 16x16 the
        // motion is uniform enough that no other split is tried; where they
        // do, their vectors seed the 16x8, 8x16 and sub-8x8 searches.
        let eighths = if budget >= 4 {
            let mut current = [None; 16];
            let mut cost = type_cost(Shape::P8x8([SubMbType::P8x8; 4]));
            for index in 0..4 {
                let p = sub_partitions(index, SubMbType::P8x8)
                    .next()
                    .expect("one partition");
                cost += lambda * ue_bits(SubMbType::P8x8 as u32);
                cost += self.search_partition(mbx, mby, source, &mut current, p, &seeds, &[8, 4]);
            }
            if cost >= best.2 {
                return best;
            }
            best = (Shape::P8x8([SubMbType::P8x8; 4]), finish(&current), cost);
            Some(best.1)
        } else {
            None
        };
        let eighth = |index: usize| eighths.map(|e| e[(index / 2) * 8 + (index % 2) * 2]);
        for (shape, halves) in [
            (Shape::P16x8, [[0, 1], [2, 3]]),
            (Shape::P8x16, [[0, 2], [1, 3]]),
        ] {
            let mut current = [None; 16];
            let mut cost = type_cost(shape);
            for (p, half) in shape.partitions().into_iter().zip(halves) {
                let (seeds, steps): (Vec<Mv>, &[i32]) = match (eighth(half[0]), eighth(half[1])) {
                    (Some(first), Some(second)) => (vec![first, second, mv16], &[4]),
                    _ => (seeds.to_vec(), &[16, 8, 4]),
                };
                cost += self.search_partition(mbx, mby, source, &mut current, p, &seeds, steps);
            }
            if cost < best.2 {
                best = (shape, finish(&current), cost);
            }
        }
        let Some(eighths) = eighths else {
            return best;
        };
        if budget == 4 {
            return best;
        }
        // Smaller sub-macroblock partitions, one sub-macroblock at a time.
        // 4x4 is tried only where 8x4 or 4x8 beats 8x8.
        let mut current = [None; 16];
        let mut types = [SubMbType::P8x8; 4];
        let mut cost = type_cost(Shape::P8x8(types));
        let mut used = 0;
        for index in 0..4 {
            // Leave one vector for each remaining sub-macroblock.
            let room = budget - used - (3 - index);
            let mut choice: Option<(SubMbType, [Option<Mv>; 16], u32)> = None;
            let seeds = [eighths[(index / 2) * 8 + (index % 2) * 2], mv16];
            for sub in SubMbType::ALL {
                if sub.count() > room
                    || (sub == SubMbType::P4x4 && choice.is_some_and(|c| c.0 == SubMbType::P8x8))
                {
                    continue;
                }
                let mut trial = current;
                let mut sub_cost = lambda * ue_bits(sub as u32);
                for p in sub_partitions(index, sub) {
                    sub_cost +=
                        self.search_partition(mbx, mby, source, &mut trial, p, &seeds, &[4]);
                }
                if choice.is_none_or(|c| sub_cost < c.2) {
                    choice = Some((sub, trial, sub_cost));
                }
            }
            let (sub, trial, sub_cost) = choice.expect("8x8 always fits");
            types[index] = sub;
            current = trial;
            cost += sub_cost;
            used += sub.count();
        }
        if cost < best.2 {
            best = (Shape::P8x8(types), finish(&current), cost);
        }
        best
    }

    /// Searches the motion vector of `partition`, predicted from the blocks
    /// decoded so far in `current`, records it there and returns its cost.
    #[allow(clippy::too_many_arguments)]
    fn search_partition(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u8; 256],
        current: &mut [Option<Mv>; 16],
        partition: Partition,
        seeds: &[Mv],
        steps: &[i32],
    ) -> u32 {
        let search = MotionSearch {
            reference: self
                .luma_reference
                .expect("motion search needs a reference"),
            lambda: self.lambda,
        };
        let predictor = self.predictor(mbx, mby, current, partition);
        let (w, h) = (partition.w * 4, partition.h * 4);
        let (x, y) = (partition.x * 4, partition.y * 4);
        let mut block = [0u8; 256];
        for row in 0..h {
            block[row * w..][..w].copy_from_slice(&source[(y + row) * 16 + x..][..w]);
        }
        let (mv, cost) = search.search(
            (mbx * 16 + x, mby * 16 + y),
            (w, h),
            &block[..w * h],
            predictor,
            seeds,
            steps,
        );
        for index in partition.blocks() {
            current[index] = Some(mv);
        }
        cost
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

    fn code_skip_mb(&mut self, mbx: usize, mby: usize) {
        let mv = self.skip_mv(mbx, mby);
        let (luma, chroma) = self.inter_prediction(mbx, mby, Shape::P16x16, &[mv; 16]);
        let state = MbState {
            skip: true,
            mvs: [mv; 16],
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

    fn code_intra_mb(&mut self, mbx: usize, mby: usize, in_p_slice: bool) {
        let source = self.source_luma(mbx, mby);
        let (mode, _) = self.best_intra16(mbx, mby, &source);
        self.code_intra_mb_with(mbx, mby, mode, in_p_slice);
    }

    fn code_intra_mb_with(&mut self, mbx: usize, mby: usize, mode: Intra16Mode, in_p_slice: bool) {
        let source = self.source_luma(mbx, mby);
        let source_chroma = self.source_chroma(mbx, mby);
        let neighbors = Neighbors::<16>::gather(&self.recon.y, mbx * 16, mby * 16);
        let mut prediction = [0u8; 256];
        intra16(mode, &neighbors, &mut prediction);
        let luma = code_luma_intra16(&source, &prediction, self.qp);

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

        if self.cabac.is_some() {
            // Every macroblock is Intra16x16, so every available neighbor
            // counts towards an I slice's first mb_type bin, and coded intra
            // neighbors with a nonzero chroma mode towards the chroma mode's.
            let type_inc = self.neighbor_count(mbx, mby, |_| true);
            let chroma_inc = self.neighbor_count(mbx, mby, |s| s.intra && s.chroma_mode != 0);
            let cabac = self.cabac_writer();
            if in_p_slice {
                cabac.decision(ctx::MB_TYPE_P, true); // the intra prefix
            }
            cabac.intra16_mb_type(!in_p_slice, type_inc, mode as u8, chroma.cbp, luma.cbp != 0);
            cabac.intra_chroma_pred_mode(chroma_inc, chroma_mode as u8);
            cabac.zero_mb_qp_delta();
        } else {
            let mb_type =
                1 + mode as u32 + 4 * u32::from(chroma.cbp) + if luma.cbp != 0 { 12 } else { 0 };
            self.writer.ue(mb_type + if in_p_slice { 5 } else { 0 });
            self.writer.ue(chroma_mode as u32);
            self.writer.se(0); // mb_qp_delta
        }
        let mut state = MbState {
            intra: true,
            cbp: luma.cbp | (chroma.cbp << 4),
            chroma_mode: chroma_mode as u8,
            ..MbState::default()
        };
        // The DC block's own count is not one any neighbor predicts from.
        let scan: [i32; 16] = std::array::from_fn(|k| luma.dc[ZIGZAG_4X4[k]]);
        if self.write_residual(Block::LumaDc, &state, mbx, mby, &scan) != 0 {
            state.coded_dc |= 1;
        }
        if luma.cbp != 0 {
            for &(bx, by) in &LUMA_BLOCK_XY {
                let block = &luma.blocks[by * 4 + bx];
                let scan: [i32; 15] = std::array::from_fn(|k| block[ZIGZAG_4X4[k + 1]]);
                let block = Block::Luma { bx, by, ac: true };
                state.luma[by * 4 + bx] = self.write_residual(block, &state, mbx, mby, &scan);
            }
        }
        self.write_chroma(&chroma, &mut state, mbx, mby);
        self.store(mbx, mby, &luma.recon, &chroma.recon, state);
    }

    fn code_inter_mb(&mut self, mbx: usize, mby: usize, shape: Shape, mvs: &[Mv; 16]) {
        let source = self.source_luma(mbx, mby);
        let source_chroma = self.source_chroma(mbx, mby);
        let (prediction, chroma_prediction) = self.inter_prediction(mbx, mby, shape, mvs);
        let luma = code_luma_inter(&source, &prediction, self.qp);
        let chroma = code_chroma(
            [&source_chroma[0], &source_chroma[1]],
            [&chroma_prediction[0], &chroma_prediction[1]],
            self.qp,
            false,
        );
        // With one reference picture there are no `ref_idx_l0` elements;
        // the vector differences follow in decoding order.
        let mut current = [None; 16];
        let mut mvds = Vec::new();
        for p in shape.partitions() {
            let predictor = self.predictor(mbx, mby, &current, p);
            let mv = mvs[p.y * 4 + p.x];
            mvds.push((p, (mv.0 - predictor.0, mv.1 - predictor.1)));
            for index in p.blocks() {
                current[index] = Some(mv);
            }
        }
        #[cfg(test)]
        {
            self.shape_counts.mb_types[shape.mb_type() as usize] += 1;
            if let Shape::P8x8(sub) = shape {
                for sub in sub {
                    self.shape_counts.sub_mb_types[sub as usize] += 1;
                }
            }
        }
        let cbp = luma.cbp | (chroma.cbp << 4);
        let mut state = MbState {
            mvs: *mvs,
            cbp,
            ..MbState::default()
        };
        if self.cabac.is_some() {
            self.write_cabac_inter_header(mbx, mby, shape, &mvds, &mut state);
        } else {
            self.writer.ue(shape.mb_type());
            if let Shape::P8x8(sub) = shape {
                for sub in sub {
                    self.writer.ue(sub as u32);
                }
            }
            for &(_, mvd) in &mvds {
                self.writer.se(mvd.0);
                self.writer.se(mvd.1);
            }
            self.writer
                .ue(u32::from(INTER_CBP_TO_CODE[usize::from(cbp)]));
            if cbp != 0 {
                self.writer.se(0); // mb_qp_delta
            }
        }
        for &(bx, by) in &LUMA_BLOCK_XY {
            if luma.cbp & (1 << ((by / 2) * 2 + bx / 2)) == 0 {
                continue;
            }
            let block = &luma.blocks[by * 4 + bx];
            let scan: [i32; 16] = std::array::from_fn(|k| block[ZIGZAG_4X4[k]]);
            let block = Block::Luma { bx, by, ac: false };
            state.luma[by * 4 + bx] = self.write_residual(block, &state, mbx, mby, &scan);
        }
        self.write_chroma(&chroma, &mut state, mbx, mby);
        self.store(mbx, mby, &luma.recon, &chroma.recon, state);
    }
}

impl PictureCoder<'_> {
    /// The CABAC `mb_type`, `sub_mb_type`, `mvd_l0` and `coded_block_pattern`
    /// of an inter macroblock, and its `mb_qp_delta` when it has residual
    /// (sections 9.3.2.5, 9.3.3.1.1.4, 9.3.3.1.1.7 and 9.3.3.1.2), recording
    /// each 4x4 block's vector difference in `state`.
    fn write_cabac_inter_header(
        &mut self,
        mbx: usize,
        mby: usize,
        shape: Shape,
        mvds: &[(Partition, Mv)],
        state: &mut MbState,
    ) {
        let cbp = state.cbp;
        let (x, y) = (mbx as isize, mby as isize);
        let (left, top) = (self.state(x - 1, y).copied(), self.state(x, y - 1).copied());
        // P mb_type bins (table 9-37), the third bin's context chosen by the
        // second (section 9.3.3.1.2).
        let bins: [bool; 3] = match shape {
            Shape::P16x16 => [false, false, false],
            Shape::P16x8 => [false, true, true],
            Shape::P8x16 => [false, true, false],
            Shape::P8x8(_) => [false, false, true],
        };
        {
            let cabac = self.cabac_writer();
            cabac.decision(ctx::MB_TYPE_P, bins[0]);
            cabac.decision(ctx::MB_TYPE_P + 1, bins[1]);
            cabac.decision(ctx::MB_TYPE_P + if bins[1] { 3 } else { 2 }, bins[2]);
            if let Shape::P8x8(sub) = shape {
                // P sub_mb_type bins (table 9-38).
                for sub in sub {
                    let bins: &[bool] = match sub {
                        SubMbType::P8x8 => &[true],
                        SubMbType::P8x4 => &[false, false],
                        SubMbType::P4x8 => &[false, true, true],
                        SubMbType::P4x4 => &[false, true, false],
                    };
                    for (inc, &bin) in bins.iter().enumerate() {
                        cabac.decision(ctx::SUB_MB_TYPE_P + inc, bin);
                    }
                }
            }
        }
        for &(p, mvd) in mvds {
            // The context of each component's first bin sums the vector
            // difference magnitudes of the blocks left of and above the
            // partition; skipped, intra and missing neighbors count zero.
            let magnitude = |bx: isize, by: isize| -> (u32, u32) {
                if bx >= 0 && by >= 0 {
                    return state.mvds[by as usize * 4 + bx as usize];
                }
                let neighbor = if bx < 0 { left } else { top };
                neighbor.map_or((0, 0), |s| {
                    s.mvds[by.rem_euclid(4) as usize * 4 + bx.rem_euclid(4) as usize]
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
            let cabac = self.cabac_writer();
            cabac.mvd(ctx::MVD_X, inc(a.0 + b.0), mvd.0);
            cabac.mvd(ctx::MVD_Y, inc(a.1 + b.1), mvd.1);
            for index in p.blocks() {
                state.mvds[index] = (mvd.0.unsigned_abs(), mvd.1.unsigned_abs());
            }
        }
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
        if cbp != 0 {
            cabac.zero_mb_qp_delta();
        }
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
