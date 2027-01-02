//! Macroblock decisions, reconstruction and slice coding for one picture.
//!
//! Every picture is one slice. Key frames are IDR pictures of intra
//! macroblocks, each predicted as one 16x16 block or as sixteen 4x4 blocks,
//! whichever costs less; anchor pictures after them are P pictures predicted
//! from the previous anchor, whose macroblocks are skipped, split into 16x16,
//! 16x8, 8x16 or 8x8 partitions (each 8x8 further into 8x4, 4x8 or 4x4) with
//! a quarter-sample motion vector each, or intra coded where that is cheaper.
//! With B pictures, those between two anchors predict from both:
//! their macroblocks are skipped or coded with spatial direct prediction, or
//! split into 16x16, 16x8, 8x16 or 8x8 partitions, each predicted from either
//! anchor or the average of both (an 8x8 one may also be direct), or intra
//! coded. B pictures are not references. Once every macroblock is coded, the in-loop
//! deblocking filter runs over the reconstruction, which is then exactly the
//! decoder's output and what later pictures predict from. The slice data is
//! entropy coded with CAVLC or, for Main and High profile streams, CABAC.
//! High profile streams may also code intra macroblocks as four Intra8x8
//! blocks, and the luma residual of inter macroblocks without partitions
//! smaller than 8x8 with 8x8 transforms, wherever that costs less in rate
//! and distortion than 4x4 ones.

use crate::bitstream::{BitWriter, NalType, nal_unit};
use crate::cabac::{Bins, BlockCat, CabacWriter, MbTypeSuffix, cabac_zero_words, ctx};
use crate::cavlc::write_block;
use crate::deblock::{MbEdgeInfo, deblock_picture};
use crate::inter::{
    MotionSearch, Mv, Neighbor, Partition, Shape, SubMbType, mv_predictor, skip_mv, sub_partitions,
    ue_bits,
};
use crate::params::{LOG2_MAX_FRAME_NUM, LOG2_MAX_POC_LSB};
use crate::predict::{
    ChromaMode, ChromaNeighbors, Intra4Mode, Intra16Mode, LumaReference, Neighbors, Neighbors4,
    Neighbors8, Plane, chroma_mc, intra_chroma, intra4, intra8, intra16, max_sample,
};
mod b_mb;

use crate::tables::{
    INTER_CBP_TO_CODE, INTRA_CBP_TO_CODE, LUMA_BLOCK_XY, ZIGZAG_4X4, ZIGZAG_8X8, chroma_qp,
};
use crate::transform::{
    dequantize_4x4, dequantize_8x8, dequantize_chroma_dc, dequantize_chroma_dc422,
    dequantize_luma_dc, forward_4x4, forward_8x8, hadamard_2x2, hadamard_2x4, hadamard_4x4,
    inverse_4x4, inverse_8x8, max_level, quantize_4x4, quantize_8x8, quantize_dc,
};

use b_mb::BType;

/// A picture's quantizers at its bit depth (sections 7.4.2.1.1 and 8.5.8):
/// `QPY`, which the slice header signals, and the `QP'Y` and `QP'C` that
/// scale luma and chroma, offset by `QpBdOffset`, six for each bit past 8.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Quantizer {
    /// `QPY`, from `-QpBdOffsetY` to 51.
    y: i32,
    /// `QP'Y`, `QPY + QpBdOffsetY`.
    luma: u8,
    /// `QP'C` with `chroma_qp_index_offset` zero.
    chroma: u8,
    /// The bit depth of luma and chroma samples, 8 to 10.
    depth: u32,
}

impl Quantizer {
    /// The quantizers of `QPY` `qp` at `depth` bits.
    pub(crate) fn new(qp: i32, depth: u32) -> Self {
        let offset = qp_bd_offset(depth);
        debug_assert!((-offset..=51).contains(&qp), "QPY {qp} at {depth} bits");
        let qp = qp.clamp(-offset, 51);
        // qPI is QPY clipped to -QpBdOffsetC..51, and QPC equals it below 30
        // (equation 8-313 and table 8-15).
        let qpc = if qp < 0 {
            qp
        } else {
            i32::from(chroma_qp(qp as u8))
        };
        Self {
            y: qp,
            luma: (qp + offset) as u8,
            chroma: (qpc + offset) as u8,
            depth,
        }
    }

    /// `QPY` clipped at zero, as CABAC initialization (equation 9-5) and the
    /// deblocking filter's indexes read it.
    fn clipped(self) -> u8 {
        self.y.max(0) as u8
    }

    /// The largest sample value.
    fn max(self) -> i32 {
        max_sample(self.depth)
    }

    /// The largest coefficient level magnitude.
    fn max_level(self) -> i32 {
        max_level(self.depth)
    }
}

/// `QpBdOffset`: six for each bit of sample depth past 8.
pub(crate) fn qp_bd_offset(depth: u32) -> i32 {
    6 * (depth as i32 - 8)
}

/// A 4:2:0 or 4:2:2 picture whose dimensions are whole macroblocks.
#[derive(Clone, Debug)]
pub(crate) struct Picture {
    pub(crate) y: Plane,
    pub(crate) cb: Plane,
    pub(crate) cr: Plane,
}

impl Picture {
    /// A 4:2:0 picture.
    #[cfg(test)]
    pub(crate) fn new(mb_width: usize, mb_height: usize) -> Self {
        Self::with_chroma_rows(mb_width, mb_height, 8)
    }

    /// A picture whose macroblocks have `chroma_rows` rows of chroma: 8 for
    /// 4:2:0, 16 for 4:2:2.
    pub(crate) fn with_chroma_rows(mb_width: usize, mb_height: usize, chroma_rows: usize) -> Self {
        Self {
            y: Plane::new(mb_width * 16, mb_height * 16),
            cb: Plane::new(mb_width * 8, mb_height * chroma_rows),
            cr: Plane::new(mb_width * 8, mb_height * chroma_rows),
        }
    }

    /// The rows of chroma in each macroblock: 8 for 4:2:0, 16 for 4:2:2.
    pub(crate) fn chroma_rows(&self) -> usize {
        8 * self.cb.height / (self.y.height / 2)
    }
}

/// The Cb and Cr samples of one macroblock, 8 wide and 8 (4:2:0) or 16
/// (4:2:2) high, row by row; 4:2:0 leaves the second half unused.
pub(crate) type Chroma = [[u16; 128]; 2];

/// The 4:2:2 chroma DC scan (equation 8-330): the scan position of each DC
/// level, in raster order of the 2-wide, 4-high matrix of 4x4 blocks.
const CHROMA_DC422_SCAN: [usize; 8] = [0, 2, 1, 5, 3, 6, 4, 7];

/// What later macroblocks, and the B pictures that take this picture as
/// their colocated one, need to know about a coded macroblock.
#[derive(Clone, Copy, Debug, Default)]
struct MbState {
    intra: bool,
    skip: bool,
    /// B_Direct_16x16, which a B slice's first `mb_type` bin counts like a
    /// skipped macroblock.
    direct: bool,
    /// Whether each 4x4 block of an inter macroblock predicts from each
    /// list, in raster order of the blocks.
    uses: [[bool; 16]; 2],
    /// Each list's quarter-sample luma motion vector of each 4x4 block, in
    /// raster order of the blocks, zero for a list the block does not use.
    mvs: [[Mv; 16]; 2],
    /// Magnitudes of each list's coded motion vector difference of each 4x4
    /// block, zero for skipped, direct and intra macroblocks and for a list
    /// not used.
    mvds: [[(u32, u32); 16]; 2],
    /// `coded_block_pattern`: luma 8x8 bits, then the chroma value << 4.
    cbp: u8,
    /// `transform_size_8x8_flag`: the luma residual is coded in 8x8 blocks.
    transform_8x8: bool,
    /// `intra_chroma_pred_mode` of an intra macroblock.
    chroma_mode: u8,
    /// Which DC blocks have nonzero levels: luma (bit 0), Cb (bit 1) and Cr
    /// (bit 2).
    coded_dc: u8,
    /// `Intra4x4PredMode` of each 4x4 luma block of an Intra4x4 macroblock,
    /// in raster order of the blocks; for an Intra8x8 macroblock, each
    /// block's `Intra8x8PredMode`, which is what neighbors predict their
    /// modes from (sections 8.3.1.1 and 8.3.2.1).
    intra4: Option<[u8; 16]>,
    /// `TotalCoeff` of each 4x4 luma block, in raster order of the blocks.
    /// The four 4x4 blocks of an 8x8 transform block hold their own
    /// interleaved counts under CAVLC and the 8x8 block's count under
    /// CABAC, as the neighbors' `nC` and `coded_block_flag` contexts read.
    luma: [u8; 16],
    /// `TotalCoeff` of each chroma AC block, Cb then Cr, raster order: four
    /// blocks for 4:2:0, eight for 4:2:2.
    chroma: [[u8; 8]; 2],
}

/// Quantized luma residual of a macroblock and its reconstruction.
struct LumaResidual {
    /// Whether the residual is coded with 8x8 transforms, in `blocks8`, or
    /// 4x4 ones, in `blocks`. Never set without a coded luma block.
    transform_8x8: bool,
    /// Levels of each 4x4 block in raster order of the blocks, coefficients
    /// in raster order. Intra16x16 blocks leave their DC at zero.
    blocks: [[i32; 16]; 16],
    /// Levels of each 8x8 block in raster order of the blocks, coefficients
    /// in raster order.
    blocks8: [[i32; 64]; 4],
    /// Intra16x16 DC levels in raster order of the blocks.
    dc: [i32; 16],
    /// Coded block pattern: one bit per 8x8 for inter macroblocks, 0 or 15
    /// for Intra16x16.
    cbp: u8,
    recon: [u16; 256],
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
    recon: [u16; 256],
    /// Summed SATD of each block's prediction plus the mode's rate, the
    /// measure inter macroblocks are compared by.
    cost: u32,
    /// Squared error of the reconstruction plus the rate of the modes and
    /// levels, the measure Intra16x16 is compared by.
    rd_cost: f64,
}

/// The Intra8x8 coding of a macroblock's luma, like [`Intra4Luma`] with
/// four 8x8 blocks, in raster order (which is their decoding order).
#[derive(Clone)]
struct Intra8Luma {
    modes: [u8; 4],
    predicted: [u8; 4],
    /// Levels of each block, coefficients in raster order.
    blocks: [[i32; 64]; 4],
    cbp: u8,
    recon: [u16; 256],
    cost: u32,
    rd_cost: f64,
}

/// How an intra macroblock predicts its luma.
enum IntraLuma {
    Intra16(Intra16Mode),
    Intra4(Box<Intra4Luma>),
    Intra8(Box<Intra8Luma>),
}

/// Quantized chroma residual of a macroblock and its reconstruction.
struct ChromaResidual {
    /// The DC levels of each component, in raster order of its 4x4 blocks:
    /// four for 4:2:0, eight for 4:2:2.
    dc: [[i32; 8]; 2],
    ac: [[[i32; 16]; 8]; 2],
    /// The 4x4 blocks of each component: 4 for 4:2:0, 8 for 4:2:2.
    blocks: usize,
    cbp: u8,
    recon: Chroma,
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

/// The motion of each 4x4 block of an inter macroblock, in raster order of
/// the blocks: for list 0 (the previous anchor) and list 1 (the next anchor,
/// in B pictures only), the quarter-sample luma motion vector, or `None`
/// where the block does not predict from that list.
type Field = [[Option<Mv>; 16]; 2];

/// The field of one motion for the whole macroblock.
fn uniform_field(mvs: [Option<Mv>; 2]) -> Field {
    mvs.map(|mv| [mv; 16])
}

/// How a macroblock is coded.
enum MbChoice {
    /// P_Skip or B_Skip, with the motion the decoder infers.
    Skip(Field),
    /// A B slice inter macroblock with residual, its type and motion.
    B {
        kind: BType,
        field: Field,
    },
    /// A P slice inter macroblock with its partitioning and the list 0
    /// motion vector of each 4x4 block.
    Partitioned {
        shape: Shape,
        mvs: [Mv; 16],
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
    /// The most motion vectors two consecutive macroblocks may carry
    /// (`MaxMvsPer2Mb`, table A-1), or `None` when the level sets no limit
    /// that partitioning can reach.
    max_mvs_per_2mb: Option<usize>,
    /// Whether P macroblocks may use partitions smaller than 16x16.
    partitions: bool,
    /// Whether intra macroblocks may use Intra4x4 prediction.
    intra4x4: bool,
    /// Whether macroblocks may use 8x8 transforms and Intra8x8 prediction,
    /// as a High profile picture parameter set's `transform_8x8_mode_flag`
    /// allows.
    transform_8x8: bool,
    /// The bit depth of luma and chroma samples, 8 or (High 10) 10.
    depth: u32,
    /// Intra4x4 macroblocks in the last picture.
    #[cfg(test)]
    intra4x4_macroblocks: usize,
    /// Intra8x8 macroblocks, and inter macroblocks with 8x8 transforms, in
    /// the last picture.
    #[cfg(test)]
    transform_8x8_macroblocks: [usize; 2],
    #[cfg(test)]
    reconstruction: Option<Picture>,
    /// How many P slice inter macroblocks used each `mb_type` (16x16, 16x8,
    /// 8x16, 8x8) and each `sub_mb_type`, for tests.
    #[cfg(test)]
    pub(crate) shape_counts: ShapeCounts,
    /// When set, B macroblocks cycle through every `mb_type`, starting at
    /// this index, instead of being chosen by cost.
    #[cfg(test)]
    cycle_b_types: Option<usize>,
}

/// Inter macroblock shape statistics.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ShapeCounts {
    pub(crate) mb_types: [usize; 4],
    pub(crate) sub_mb_types: [usize; 4],
    /// B slice inter macroblocks with residual by `mb_type`, and B_8x8
    /// sub-macroblocks by `sub_mb_type`.
    pub(crate) b_mb_types: [usize; 23],
    pub(crate) b_sub_mb_types: [usize; 4],
    /// B_Skip and B_Direct_16x16 macroblocks whose quarters' direct motion
    /// differs.
    pub(crate) split_direct: usize,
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
            // Until a level says otherwise, the strictest limit.
            max_mvs_per_2mb: Some(16),
            partitions: true,
            intra4x4: true,
            transform_8x8: false,
            depth: 8,
            #[cfg(test)]
            intra4x4_macroblocks: 0,
            #[cfg(test)]
            transform_8x8_macroblocks: [0; 2],
            #[cfg(test)]
            reconstruction: None,
            #[cfg(test)]
            shape_counts: ShapeCounts::default(),
            #[cfg(test)]
            cycle_b_types: None,
        }
    }

    /// Codes B macroblocks with every `mb_type` in turn, so tests reach each.
    #[cfg(test)]
    pub(crate) fn cycle_b_types(mut self) -> Self {
        self.cycle_b_types = Some(0);
        self
    }

    /// Applies the motion vector limits of `level_idc`: levels 1 to 3 allow
    /// 32 or more for two consecutive macroblocks, which no pair reaches;
    /// higher levels allow 16.
    pub(crate) fn with_level(mut self, level_idc: u8) -> Self {
        self.max_mvs_per_2mb = (level_idc >= 31).then_some(16);
        self
    }

    /// Lets macroblocks use 8x8 transforms and Intra8x8 prediction, as a
    /// High profile stream's picture parameter set signals.
    pub(crate) fn with_transform_8x8(mut self, enabled: bool) -> Self {
        self.transform_8x8 = enabled;
        self
    }

    /// Codes pictures of `depth`-bit samples (8 to 10), as a High 10
    /// stream's sequence parameter set declares.
    pub(crate) fn with_bit_depth(mut self, depth: u32) -> Self {
        debug_assert!((8..=10).contains(&depth));
        self.depth = depth;
        self
    }

    /// How many macroblocks of the last picture were Intra8x8, and how many
    /// inter macroblocks used 8x8 transforms.
    #[cfg(test)]
    pub(crate) fn transform_8x8_macroblocks(&self) -> [usize; 2] {
        self.transform_8x8_macroblocks
    }

    /// Restricts P macroblocks to 16x16 partitions, for comparisons.
    #[cfg(test)]
    pub(crate) fn set_partitions(&mut self, enabled: bool) {
        self.partitions = enabled;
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
    /// `qp` (`QPY`, from `-QpBdOffsetY` to 51), returning the unit and the
    /// type it was coded as: `kind`, except
    /// that a picture with no anchor to predict from is an IDR picture, and a
    /// B picture with only one anchor, or in a stream without B pictures, a P
    /// picture.
    pub(crate) fn encode(
        &mut self,
        source: &Picture,
        kind: PictureType,
        index: u64,
        qp: i32,
    ) -> (Vec<u8>, PictureType) {
        let qp = Quantizer::new(qp, self.depth);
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
            recon: Picture::with_chroma_rows(self.mb_width, self.mb_height, source.chroma_rows()),
            chroma_rows: source.chroma_rows(),
            states: vec![MbState::default(); self.mb_width * self.mb_height],
            mb_width: self.mb_width,
            mb_height: self.mb_height,
            qp,
            // Sample errors grow with the bit depth as the quantizer steps do
            // with QP'Y, so the multipliers follow QP'Y.
            lambda: lambda(qp.luma),
            rd_lambda: rd_lambda(qp.luma),
            intra4x4: self.intra4x4,
            intra4x4_macroblocks: 0,
            transform_8x8: self.transform_8x8,
            transform_8x8_macroblocks: [0; 2],
            writer: BitWriter::new(),
            cabac: self.cabac.then(|| CabacWriter::new(qp.clipped(), idr)),
            max_mvs_per_2mb: self.max_mvs_per_2mb,
            partitions: self.partitions,
            #[cfg(test)]
            shape_counts: self.shape_counts,
            #[cfg(test)]
            cycle_b_types: self.cycle_b_types.filter(|_| kind == PictureType::B),
        };
        let poc_lsb = self.b_pictures.then(|| {
            let order = 2 * (index - self.idr_index);
            (order % (1 << LOG2_MAX_POC_LSB)) as u32
        });
        picture.slice_header(self.frame_num, self.idr_pic_id, poc_lsb, self.deblocking);
        picture.slice_data();
        #[cfg(test)]
        {
            self.shape_counts = picture.shape_counts;
            self.intra4x4_macroblocks = picture.intra4x4_macroblocks;
            self.transform_8x8_macroblocks = picture.transform_8x8_macroblocks;
            if kind == PictureType::B
                && let Some(cycle) = &mut self.cycle_b_types
            {
                // Start the next B picture one type on, so that each type
                // lands on different macroblocks.
                *cycle += self.mb_width * self.mb_height + 1;
            }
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
                    uses: state.uses,
                    mvs: state.mvs,
                    // An 8x8 transform block's samples all count as coded
                    // when any of its levels is nonzero, as its coded block
                    // pattern bit says.
                    coded: std::array::from_fn(|raster| {
                        if state.transform_8x8 {
                            (state.cbp >> ((raster / 8) * 2 + raster % 4 / 2)) & 1 != 0
                        } else {
                            state.luma[raster] != 0
                        }
                    }),
                    transform_8x8: state.transform_8x8,
                })
                .collect();
            deblock_picture(
                &mut recon,
                &infos,
                (self.mb_width, self.mb_height),
                qp.clipped(),
                self.depth,
            );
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
                luma: LumaReference::new(&recon.y, self.depth),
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

/// Sum of squared differences.
fn ssd(source: &[u16], recon: &[u16]) -> u64 {
    source
        .iter()
        .zip(recon)
        .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
        .sum()
}

/// The CAVLC bits and `TotalCoeff` of a 16-coefficient luma block's levels,
/// in raster order, at `nC`.
fn block_bits(levels: &[i32; 16], nc: u32) -> (u32, u8) {
    scan_bits(&std::array::from_fn(|k| levels[ZIGZAG_4X4[k]]), nc)
}

/// The CAVLC bits and `TotalCoeff` of a 16-coefficient block's levels, in
/// scan order, at `nC`.
fn scan_bits(scan: &[i32; 16], nc: u32) -> (u32, u8) {
    let mut writer = BitWriter::new();
    let total = write_block(&mut writer, scan, Some(nc));
    (writer.bit_len() as u32, total)
}

/// One Intra8x8 mode tried on a block.
struct Intra8Trial {
    mode: Intra4Mode,
    satd: u32,
    rd_cost: f64,
    levels: [i32; 64],
    /// The `TotalCoeff` of each interleaved 4x4 block CAVLC codes.
    totals: [u8; 4],
    recon: [u16; 64],
}

/// One Intra4x4 mode tried on a block.
struct Intra4Trial {
    mode: Intra4Mode,
    satd: u32,
    rd_cost: f64,
    levels: [i32; 16],
    total: u8,
    recon: [u16; 16],
}

/// Sum of absolute Hadamard-transformed differences over 4x4 blocks.
pub(crate) fn satd(source: &[u16], prediction: &[u16], width: usize) -> u32 {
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

fn read_block<const N: usize, const S: usize>(plane: &Plane, x0: usize, y0: usize) -> [u16; S] {
    let mut out = [0u16; S];
    for y in 0..N {
        let start = (y0 + y) * plane.width + x0;
        out[y * N..y * N + N].copy_from_slice(&plane.data[start..start + N]);
    }
    out
}

fn write_block_samples<const N: usize>(plane: &mut Plane, x0: usize, y0: usize, block: &[u16]) {
    write_samples(&mut plane.data, plane.width, x0, y0, block, N);
}

/// Copies the `size`-wide square `block` into `out`, `width` samples a row,
/// at `(x0, y0)`.
fn write_samples(out: &mut [u16], width: usize, x0: usize, y0: usize, block: &[u16], size: usize) {
    for y in 0..size {
        let start = (y0 + y) * width + x0;
        out[start..start + size].copy_from_slice(&block[y * size..y * size + size]);
    }
}

/// The residual of the 4x4 block at `(bx, by)` (in 4-sample units) of an
/// `N`-wide block.
fn residual_4x4(
    source: &[u16],
    prediction: &[u16],
    width: usize,
    bx: usize,
    by: usize,
) -> [i32; 16] {
    std::array::from_fn(|i| {
        let at = (by * 4 + i / 4) * width + bx * 4 + i % 4;
        i32::from(source[at]) - i32::from(prediction[at])
    })
}

/// Adds the inverse-transformed `block` to the prediction of the 4x4 block at
/// `(bx, by)`, storing the result clipped to `max` in `recon`.
fn reconstruct_4x4(
    block: &mut [i32; 16],
    prediction: &[u16],
    recon: &mut [u16],
    width: usize,
    (bx, by): (usize, usize),
    max: i32,
) {
    inverse_4x4(block);
    for (i, residual) in block.iter().enumerate() {
        let at = (by * 4 + i / 4) * width + bx * 4 + i % 4;
        recon[at] = (i32::from(prediction[at]) + residual).clamp(0, max) as u16;
    }
}

fn code_luma_inter(
    source: &[u16; 256],
    prediction: &[u16; 256],
    quantizer: Quantizer,
) -> LumaResidual {
    let qp = quantizer.luma;
    let mut result = LumaResidual {
        transform_8x8: false,
        blocks: [[0; 16]; 16],
        blocks8: [[0; 64]; 4],
        dc: [0; 16],
        cbp: 0,
        recon: [0; 256],
    };
    for (raster, levels) in result.blocks.iter_mut().enumerate() {
        let (bx, by) = (raster % 4, raster / 4);
        let mut block = residual_4x4(source, prediction, 16, bx, by);
        forward_4x4(&mut block);
        quantize_4x4(&mut block, qp, false, false, quantizer.max_level());
        if block.iter().any(|&v| v != 0) {
            result.cbp |= 1 << ((by / 2) * 2 + bx / 2);
        }
        *levels = block;
    }
    for (raster, levels) in result.blocks.iter().enumerate() {
        let (bx, by) = (raster % 4, raster / 4);
        let mut block = *levels;
        dequantize_4x4(&mut block, qp, false);
        reconstruct_4x4(
            &mut block,
            prediction,
            &mut result.recon,
            16,
            (bx, by),
            quantizer.max(),
        );
    }
    result
}

/// The residual of the 8x8 block at `(bx, by)` (in 8-sample units) of a
/// `width`-wide block.
fn residual_8x8(
    source: &[u16],
    prediction: &[u16],
    width: usize,
    bx: usize,
    by: usize,
) -> [i32; 64] {
    std::array::from_fn(|i| {
        let at = (by * 8 + i / 8) * width + bx * 8 + i % 8;
        i32::from(source[at]) - i32::from(prediction[at])
    })
}

/// Scales `levels` back, inverse transforms them and adds them to the
/// prediction of the 8x8 block at `(bx, by)`, storing the result clipped to
/// the sample range in `recon`.
fn reconstruct_8x8(
    levels: &[i32; 64],
    quantizer: Quantizer,
    prediction: &[u16],
    recon: &mut [u16],
    width: usize,
    bx: usize,
    by: usize,
) {
    let mut block = *levels;
    dequantize_8x8(&mut block, quantizer.luma);
    inverse_8x8(&mut block);
    let max = quantizer.max();
    for (i, residual) in block.iter().enumerate() {
        let at = (by * 8 + i / 8) * width + bx * 8 + i % 8;
        recon[at] = (i32::from(prediction[at]) + residual).clamp(0, max) as u16;
    }
}

/// Codes an inter macroblock's luma residual with four 8x8 transforms.
fn code_luma_inter8(
    source: &[u16; 256],
    prediction: &[u16; 256],
    quantizer: Quantizer,
) -> LumaResidual {
    let qp = quantizer.luma;
    let mut result = LumaResidual {
        transform_8x8: true,
        blocks: [[0; 16]; 16],
        blocks8: [[0; 64]; 4],
        dc: [0; 16],
        cbp: 0,
        recon: [0; 256],
    };
    for (index, levels) in result.blocks8.iter_mut().enumerate() {
        let (bx, by) = (index % 2, index / 2);
        let mut block = residual_8x8(source, prediction, 16, bx, by);
        forward_8x8(&mut block);
        quantize_8x8(&mut block, qp, false, quantizer.max_level());
        if block.iter().any(|&v| v != 0) {
            result.cbp |= 1 << index;
        }
        *levels = block;
        reconstruct_8x8(levels, quantizer, prediction, &mut result.recon, 16, bx, by);
    }
    // Without a coded luma block `transform_size_8x8_flag` is not coded and
    // the macroblock decodes with 4x4 transforms, of nothing.
    result.transform_8x8 = result.cbp != 0;
    result
}

/// The four 4x4 blocks CAVLC codes an 8x8 block's `levels` (raster order)
/// as, each in scan order: the `k`-th coefficient of block `i` is the 8x8
/// block's `4k + i`-th in scan order (section 7.3.5.3.2).
fn interleave_8x8(levels: &[i32; 64]) -> [[i32; 16]; 4] {
    std::array::from_fn(|i| std::array::from_fn(|k| levels[ZIGZAG_8X8[4 * k + i]]))
}

/// An 8x8 block's `levels` (raster order) in scan order.
fn scan_8x8(levels: &[i32; 64]) -> [i32; 64] {
    std::array::from_fn(|k| levels[ZIGZAG_8X8[k]])
}

fn code_luma_intra16(
    source: &[u16; 256],
    prediction: &[u16; 256],
    quantizer: Quantizer,
) -> LumaResidual {
    let qp = quantizer.luma;
    let mut result = LumaResidual {
        transform_8x8: false,
        blocks: [[0; 16]; 16],
        blocks8: [[0; 64]; 4],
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
        quantize_4x4(&mut block, qp, true, true, quantizer.max_level());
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
    quantize_dc(&mut dc, qp, true, quantizer.max_level());
    result.dc = dc;
    let mut scaled_dc = dc;
    dequantize_luma_dc(&mut scaled_dc, qp);
    for (raster, levels) in result.blocks.iter().enumerate() {
        let (bx, by) = (raster % 4, raster / 4);
        let mut block = *levels;
        dequantize_4x4(&mut block, qp, true);
        block[0] = scaled_dc[raster];
        reconstruct_4x4(
            &mut block,
            prediction,
            &mut result.recon,
            16,
            (bx, by),
            quantizer.max(),
        );
    }
    result
}

/// Codes the chroma residual of a macroblock with `rows` rows of chroma (8
/// for 4:2:0, 16 for 4:2:2).
fn code_chroma(
    source: &Chroma,
    prediction: &Chroma,
    quantizer: Quantizer,
    intra: bool,
    rows: usize,
) -> ChromaResidual {
    let qpc = quantizer.chroma;
    let blocks = rows / 2;
    let mut result = ChromaResidual {
        dc: [[0; 8]; 2],
        ac: [[[0; 16]; 8]; 2],
        blocks,
        cbp: 0,
        recon: [[0; 128]; 2],
    };
    for component in 0..2 {
        let mut dc = [0i32; 8];
        for (index, levels) in result.ac[component][..blocks].iter_mut().enumerate() {
            let mut block = residual_4x4(
                &source[component],
                &prediction[component],
                8,
                index % 2,
                index / 2,
            );
            forward_4x4(&mut block);
            dc[index] = block[0];
            quantize_4x4(&mut block, qpc, intra, true, quantizer.max_level());
            block[0] = 0;
            if block.iter().any(|&v| v != 0) {
                result.cbp = 2;
            }
            *levels = block;
        }
        if blocks == 8 {
            // The 4:2:2 DC is quantized at QP'c + 3 (section 8.5.11.2).
            hadamard_2x4(&mut dc);
            quantize_dc(&mut dc, qpc + 3, intra, quantizer.max_level());
        } else {
            let mut dc4 = [dc[0], dc[1], dc[2], dc[3]];
            hadamard_2x2(&mut dc4);
            quantize_dc(&mut dc4, qpc, intra, quantizer.max_level());
            dc = [dc4[0], dc4[1], dc4[2], dc4[3], 0, 0, 0, 0];
        }
        if result.cbp == 0 && dc.iter().any(|&v| v != 0) {
            result.cbp = 1;
        }
        result.dc[component] = dc;
    }
    for component in 0..2 {
        let mut scaled_dc = result.dc[component];
        if blocks == 8 {
            dequantize_chroma_dc422(&mut scaled_dc, qpc);
        } else {
            let mut dc4 = [scaled_dc[0], scaled_dc[1], scaled_dc[2], scaled_dc[3]];
            dequantize_chroma_dc(&mut dc4, qpc);
            scaled_dc[..4].copy_from_slice(&dc4);
        }
        for index in 0..blocks {
            let mut block = result.ac[component][index];
            dequantize_4x4(&mut block, qpc, true);
            block[0] = scaled_dc[index];
            reconstruct_4x4(
                &mut block,
                &prediction[component],
                &mut result.recon[component],
                8,
                (index % 2, index / 2),
                quantizer.max(),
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
    /// The rows of chroma in each macroblock: 8 for 4:2:0, 16 for 4:2:2.
    chroma_rows: usize,
    states: Vec<MbState>,
    mb_width: usize,
    mb_height: usize,
    qp: Quantizer,
    lambda: u32,

    rd_lambda: f64,
    intra4x4: bool,
    intra4x4_macroblocks: usize,
    transform_8x8: bool,
    transform_8x8_macroblocks: [usize; 2],
    /// The slice header, and the slice data when it is CAVLC coded.
    writer: BitWriter,
    /// The slice data when it is CABAC coded.
    cabac: Option<CabacWriter>,
    max_mvs_per_2mb: Option<usize>,
    partitions: bool,
    #[cfg(test)]
    shape_counts: ShapeCounts,
    #[cfg(test)]
    cycle_b_types: Option<usize>,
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
        w.se(self.qp.y - 26); // slice_qp_delta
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
    /// block of macroblock `(mbx, mby)`, for motion vector prediction from
    /// `list`. Blocks of the current macroblock come from `current`, which
    /// marks those not decoded yet unavailable. Every list holds one
    /// reference, so a neighbor refers to the same picture whenever it uses
    /// the list.
    fn neighbor(
        &self,
        (mbx, mby): (usize, usize),
        list: usize,
        current: &[Neighbor; 16],
        bx: isize,
        by: isize,
    ) -> Neighbor {
        if (0..4).contains(&bx) && (0..4).contains(&by) {
            return current[by as usize * 4 + bx as usize];
        }
        if by >= 0 && bx >= 4 {
            // The macroblock to the right is not decoded yet.
            return Neighbor::Unavailable;
        }
        let (dx, dy) = (bx.div_euclid(4), by.div_euclid(4));
        match self.state(mbx as isize + dx, mby as isize + dy) {
            None => Neighbor::Unavailable,
            Some(s) => {
                let block = by.rem_euclid(4) as usize * 4 + bx.rem_euclid(4) as usize;
                if s.intra || !s.uses[list][block] {
                    Neighbor::Intra
                } else {
                    Neighbor::Inter(s.mvs[list][block])
                }
            }
        }
    }

    /// The motion vector predictor from `list` of `partition`, with the
    /// current macroblock's decoded blocks in `current` (section 8.4.1.3).
    fn predictor(
        &self,
        mb: (usize, usize),
        list: usize,
        current: &[Neighbor; 16],
        partition: Partition,
    ) -> Mv {
        mv_predictor(partition, |bx, by| self.neighbor(mb, list, current, bx, by))
    }

    /// The motion vector predictor of a 16x16 partition predicting from
    /// `list`.
    fn mv_predictor(&self, mbx: usize, mby: usize, list: usize) -> Mv {
        let whole = Shape::P16x16.partitions()[0];
        self.predictor((mbx, mby), list, &NOT_DECODED, whole)
    }

    /// The motion vector of a P_Skip macroblock (section 8.4.1.1).
    fn skip_mv(&self, mbx: usize, mby: usize) -> Mv {
        skip_mv(|bx, by| self.neighbor((mbx, mby), 0, &NOT_DECODED, bx, by))
    }

    fn slice_data(&mut self) {
        let mut skip_run = 0;
        // Motion vectors of the previous macroblock in decoding order.
        let mut previous_mvs = 0;
        for mby in 0..self.mb_height {
            for mbx in 0..self.mb_width {
                if self.kind != PictureType::Idr {
                    // Every P macroblock keeps at least one vector free for
                    // the next, so a skipped or 16x16 macroblock always fits.
                    // B macroblocks carry at most eight.
                    let budget = match (self.partitions, self.max_mvs_per_2mb) {
                        (false, _) => 1,
                        (true, None) => 16,
                        (true, Some(limit)) => (limit - previous_mvs).min(limit - 1),
                    };
                    let choice = self.choose(mbx, mby, budget);
                    // Only P pictures, whose skipped macroblocks carry one
                    // vector, read this.
                    previous_mvs = match &choice {
                        MbChoice::Partitioned { shape, .. } => shape.mv_count(),
                        MbChoice::Intra(_) => 0,
                        _ => 1,
                    };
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
                        MbChoice::Skip(field) => self.code_skip_mb(mbx, mby, &field),
                        MbChoice::B { kind, field } => self.code_b_mb(mbx, mby, kind, &field),
                        MbChoice::Partitioned { shape, mvs } => {
                            self.code_partitioned_mb(mbx, mby, shape, &mvs);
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

    fn source_luma(&self, mbx: usize, mby: usize) -> [u16; 256] {
        read_block::<16, 256>(&self.source.y, mbx * 16, mby * 16)
    }

    fn source_chroma(&self, mbx: usize, mby: usize) -> Chroma {
        let rows = self.chroma_rows;
        [&self.source.cb, &self.source.cr].map(|plane| {
            let mut out = [0u16; 128];
            for y in 0..rows {
                let start = (mby * rows + y) * plane.width + mbx * 8;
                out[y * 8..][..8].copy_from_slice(&plane.data[start..start + 8]);
            }
            out
        })
    }

    /// Writes the prediction from `list`'s reference with `mv` of the luma
    /// partition `p` of macroblock `(mbx, mby)`, and of its chroma, into the
    /// macroblock's `luma` and `chroma` samples.
    #[allow(clippy::too_many_arguments)]
    fn predict_partition(
        &self,
        mbx: usize,
        mby: usize,
        p: Partition,
        list: usize,
        mv: Mv,
        luma: &mut [u16; 256],
        chroma: &mut Chroma,
    ) {
        let reference = self.references[list].expect("inter prediction needs a reference");
        let luma_reference = self.luma_references[list].expect("a reference has interpolated luma");
        let mut block = [0u16; 256];
        let (w, h) = (p.w * 4, p.h * 4);
        let (x, y) = (p.x * 4, p.y * 4);
        luma_reference.predict_block((mbx * 16 + x, mby * 16 + y), (w, h), mv, &mut block);
        for row in 0..h {
            luma[(y + row) * 16 + x..][..w].copy_from_slice(&block[row * w..][..w]);
        }
        // 4:2:2 chroma is as tall as the luma, so its vertical vector is in
        // quarter chroma samples: twice the value in eighths (section
        // 8.4.1.4).
        let rows = self.chroma_rows;
        let (shift, chroma_mv) = if rows == 16 {
            (0, (mv.0, mv.1 * 2))
        } else {
            (1, mv)
        };
        let (cw, ch, cx, cy) = (w / 2, h >> shift, x / 2, y >> shift);
        for (plane, out) in [&reference.cb, &reference.cr].into_iter().zip(chroma) {
            chroma_mc(
                plane,
                (mbx * 8 + cx, mby * rows + cy),
                (cw, ch),
                chroma_mv,
                &mut block,
            );
            for row in 0..ch {
                out[(cy + row) * 8 + cx..][..cw].copy_from_slice(&block[row * cw..][..cw]);
            }
        }
    }

    /// The list 0 prediction of macroblock `(mbx, mby)` with the motion
    /// vector of each 4x4 block in `mvs`, partitioned as `shape`.
    fn partition_prediction(
        &self,
        mbx: usize,
        mby: usize,
        shape: Shape,
        mvs: &[Mv; 16],
    ) -> ([u16; 256], Chroma) {
        let mut luma = [0u16; 256];
        let mut chroma = [[0u16; 128]; 2];
        for p in shape.partitions() {
            let mv = mvs[p.y * 4 + p.x];
            self.predict_partition(mbx, mby, p, 0, mv, &mut luma, &mut chroma);
        }
        (luma, chroma)
    }

    /// The prediction of `field`, whose motion is uniform over each 8x8
    /// quarter: each quarter predicted from one list's reference, or the
    /// rounded average of both (default weighted prediction, section
    /// 8.4.2.3.1). Samples are interpolated one at a time, so predicting a
    /// uniform field whole gives the same samples.
    fn field_prediction(&self, mbx: usize, mby: usize, field: &Field) -> ([u16; 256], Chroma) {
        let uniform = field
            .iter()
            .all(|list| list.iter().all(|&mv| mv == list[0]));
        let parts: Vec<Partition> = if uniform {
            Shape::P16x16.partitions()
        } else {
            (0..4)
                .flat_map(|index| sub_partitions(index, SubMbType::P8x8))
                .collect()
        };
        let mut luma = [0u16; 256];
        let mut chroma = [[0u16; 128]; 2];
        let mut luma1 = [0u16; 256];
        let mut chroma1 = [[0u16; 128]; 2];
        let shift = usize::from(self.chroma_rows == 8);
        for p in parts {
            let block = p.y * 4 + p.x;
            debug_assert!(
                p.blocks()
                    .all(|b| field[0][b] == field[0][block] && field[1][b] == field[1][block])
            );
            match (field[0][block], field[1][block]) {
                (Some(mv0), Some(mv1)) => {
                    self.predict_partition(mbx, mby, p, 0, mv0, &mut luma, &mut chroma);
                    self.predict_partition(mbx, mby, p, 1, mv1, &mut luma1, &mut chroma1);
                    let (w, h, x, y) = (p.w * 4, p.h * 4, p.x * 4, p.y * 4);
                    for row in y..y + h {
                        average(&mut luma[row * 16 + x..][..w], &luma1[row * 16 + x..][..w]);
                    }
                    for (out, other) in chroma.iter_mut().zip(&chroma1) {
                        for row in y >> shift..(y + h) >> shift {
                            let at = row * 8 + x / 2;
                            average(&mut out[at..][..w / 2], &other[at..][..w / 2]);
                        }
                    }
                }
                (Some(mv), None) => {
                    self.predict_partition(mbx, mby, p, 0, mv, &mut luma, &mut chroma);
                }
                (None, Some(mv)) => {
                    self.predict_partition(mbx, mby, p, 1, mv, &mut luma, &mut chroma);
                }
                (None, None) => unreachable!("an inter block predicts from a list"),
            }
        }
        (luma, chroma)
    }

    /// Whether `field` predicts the macroblock well enough that neither its
    /// luma nor its chroma residual has a nonzero level.
    fn predicts_without_residual(&self, mbx: usize, mby: usize, field: &Field) -> bool {
        let source = self.source_luma(mbx, mby);
        let (luma, chroma) = self.field_prediction(mbx, mby, field);
        if code_luma_inter(&source, &luma, self.qp).cbp != 0 {
            return false;
        }
        let source_chroma = self.source_chroma(mbx, mby);
        code_chroma(&source_chroma, &chroma, self.qp, false, self.chroma_rows).cbp == 0
    }

    /// The cheapest available Intra16x16 mode and its SATD.
    fn best_intra16(&self, mbx: usize, mby: usize, source: &[u16; 256]) -> (Intra16Mode, u32) {
        let neighbors = Neighbors::<16>::gather(&self.recon.y, mbx * 16, mby * 16);
        let mut best = (Intra16Mode::Dc, u32::MAX);
        let mut prediction = [0u16; 256];
        for mode in Intra16Mode::ALL {
            if !mode.available(&neighbors) {
                continue;
            }
            intra16(mode, &neighbors, self.qp.depth, &mut prediction);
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
    fn intra4_luma(&self, mbx: usize, mby: usize, source: &[u16; 256]) -> Intra4Luma {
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
            let sample = |dx: isize, dy: isize, recon: &[u16; 256]| {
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
            let row = |dx: isize| -> [u16; 4] {
                std::array::from_fn(|i| sample(bx0 + dx + i as isize, by0 - 1, recon))
            };
            let neighbors = Neighbors4::new(
                has_top.then(|| row(0)),
                has_top_right.then(|| row(4)),
                has_left.then(|| std::array::from_fn(|i| sample(bx0 - 1, by0 + i as isize, recon))),
                (has_top && has_left).then(|| sample(bx0 - 1, by0 - 1, recon)),
            );
            let predicted = self.predicted_intra4_mode(&result.modes, mbx, mby, bx, by);
            let source_block: [u16; 16] =
                std::array::from_fn(|i| source[(by * 4 + i / 4) * 16 + bx * 4 + i % 4]);
            let (left, top) = self.luma_neighbors(&totals, mbx, mby, bx, by);
            let nc = combine_nc(left, top);
            // Each mode coded in full, judged by squared error plus the rate
            // of its mode and levels.
            let mut best: Option<Intra4Trial> = None;
            let mut prediction = [0u16; 16];
            for mode in Intra4Mode::ALL {
                if !mode.available(&neighbors) {
                    continue;
                }
                intra4(mode, &neighbors, self.qp.depth, &mut prediction);
                let mode_bits = if mode as u8 == predicted { 1 } else { 4 };
                let mut levels = residual_4x4(&source_block, &prediction, 4, 0, 0);
                forward_4x4(&mut levels);
                quantize_4x4(&mut levels, self.qp.luma, true, false, self.qp.max_level());
                let (level_bits, total) = block_bits(&levels, nc);
                let mut block = levels;
                dequantize_4x4(&mut block, self.qp.luma, false);
                let mut recon = [0u16; 16];
                reconstruct_4x4(
                    &mut block,
                    &prediction,
                    &mut recon,
                    4,
                    (0, 0),
                    self.qp.max(),
                );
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

    /// Chooses each 8x8 block's Intra8x8 mode by squared error plus the rate
    /// of its mode and levels, and codes the blocks in decoding order, each
    /// predicted from the reconstruction of the ones before it.
    fn intra8_luma(&self, mbx: usize, mby: usize, source: &[u16; 256]) -> Intra8Luma {
        let mut result = Intra8Luma {
            modes: [Intra4Mode::Dc as u8; 4],
            predicted: [Intra4Mode::Dc as u8; 4],
            blocks: [[0; 64]; 4],
            cbp: 0,
            recon: [0; 256],
            cost: 0,
            rd_cost: 0.0,
        };
        // Each 4x4 block's mode, for the modes predicted from them, and
        // coefficient counts of the blocks coded so far, for `nC`.
        let mut modes = [Intra4Mode::Dc as u8; 16];
        let mut totals = MbState::default();
        let plane = &self.recon.y;
        let (x0, y0) = (mbx * 16, mby * 16);
        for index in 0..4 {
            let (bx, by) = (index % 2, index / 2);
            // A sample at offset `(dx, dy)` from the macroblock's corner,
            // from this macroblock's reconstruction when inside it.
            let sample = |dx: isize, dy: isize, recon: &[u16; 256]| {
                if dx >= 0 && dy >= 0 {
                    recon[dy as usize * 16 + dx as usize]
                } else {
                    plane.at((x0 as isize + dx) as usize, (y0 as isize + dy) as usize)
                }
            };
            let (bx0, by0) = (bx as isize * 8, by as isize * 8);
            let has_top = by > 0 || mby > 0;
            let has_left = bx > 0 || mbx > 0;
            // The top right of the bottom-right block is not decoded yet.
            let has_top_right = match index {
                0 => mby > 0,
                1 => mby > 0 && mbx + 1 < self.mb_width,
                2 => true,
                _ => false,
            };
            let recon = &result.recon;
            let row = |dx: isize| -> [u16; 8] {
                std::array::from_fn(|i| sample(bx0 + dx + i as isize, by0 - 1, recon))
            };
            let neighbors = Neighbors8::new(
                has_top.then(|| row(0)),
                has_top_right.then(|| row(8)),
                has_left.then(|| std::array::from_fn(|i| sample(bx0 - 1, by0 + i as isize, recon))),
                (has_top && has_left).then(|| sample(bx0 - 1, by0 - 1, recon)),
            );
            let predicted = self.predicted_intra4_mode(&modes, mbx, mby, bx * 2, by * 2);
            let source_block: [u16; 64] =
                std::array::from_fn(|i| source[(by * 8 + i / 8) * 16 + bx * 8 + i % 8]);
            let mut best: Option<Intra8Trial> = None;
            let mut prediction = [0u16; 64];
            for mode in Intra4Mode::ALL {
                if !mode.available_8x8(&neighbors) {
                    continue;
                }
                intra8(mode, &neighbors, self.qp.depth, &mut prediction);
                let mode_bits = if mode as u8 == predicted { 1 } else { 4 };
                let mut levels = residual_8x8(&source_block, &prediction, 8, 0, 0);
                forward_8x8(&mut levels);
                quantize_8x8(&mut levels, self.qp.luma, true, self.qp.max_level());
                let (level_bits, block_totals) = self.bits_8x8(&totals, mbx, mby, index, &levels);
                // Under CABAC, the rate of its 64-coefficient block instead.
                let level_bits = match &self.cabac {
                    Some(cabac) if levels.iter().any(|&v| v != 0) => {
                        let mut cost = cabac.cost();
                        cost.residual_block(BlockCat::Luma8x8, 0, &scan_8x8(&levels));
                        cost.bits()
                    }
                    Some(_) => 0.0,
                    None => f64::from(level_bits),
                };
                let mut recon = [0u16; 64];
                reconstruct_8x8(&levels, self.qp, &prediction, &mut recon, 8, 0, 0);
                let rd_cost = ssd(&source_block, &recon) as f64
                    + self.rd_lambda * (f64::from(mode_bits) + level_bits);
                if best.as_ref().is_none_or(|b| rd_cost < b.rd_cost) {
                    best = Some(Intra8Trial {
                        mode,
                        satd: satd(&source_block, &prediction, 8) + self.lambda * mode_bits,
                        rd_cost,
                        levels,
                        totals: block_totals,
                        recon,
                    });
                }
            }
            let best = best.expect("DC prediction is always available");
            result.modes[index] = best.mode as u8;
            result.predicted[index] = predicted;
            result.cost += best.satd;
            result.rd_cost += best.rd_cost;
            if best.levels.iter().any(|&v| v != 0) {
                result.cbp |= 1 << index;
            }
            for (sub, &total) in best.totals.iter().enumerate() {
                let raster = (by * 2 + sub / 2) * 4 + bx * 2 + sub % 2;
                totals.luma[raster] = total;
                modes[raster] = best.mode as u8;
            }
            result.blocks[index] = best.levels;
            write_samples(&mut result.recon, 16, bx * 8, by * 8, &best.recon, 8);
        }
        result
    }

    /// The CAVLC bits of 8x8 block `index` (raster order) of the macroblock
    /// at `(mbx, mby)` with `levels`, coded as four interleaved 4x4 blocks,
    /// and their `TotalCoeff`s, given the counts of the blocks before it in
    /// `totals`.
    fn bits_8x8(
        &self,
        totals: &MbState,
        mbx: usize,
        mby: usize,
        index: usize,
        levels: &[i32; 64],
    ) -> (u32, [u8; 4]) {
        let mut totals = *totals;
        let mut bits = 0;
        let mut counts = [0u8; 4];
        for (sub, scan) in interleave_8x8(levels).iter().enumerate() {
            let (bx, by) = ((index % 2) * 2 + sub % 2, (index / 2) * 2 + sub / 2);
            let (left, top) = self.luma_neighbors(&totals, mbx, mby, bx, by);
            let (block_bits, total) = scan_bits(scan, combine_nc(left, top));
            bits += block_bits;
            counts[sub] = total;
            totals.luma[by * 4 + bx] = total;
        }
        (bits, counts)
    }

    /// The CAVLC bits of the coded blocks of `luma` in the macroblock at
    /// `(mbx, mby)`, each block's `nC` from its neighbors': the rate the
    /// choice between 4x4 and 8x8 transforms weighs.
    fn luma_bits(&self, mbx: usize, mby: usize, luma: &LumaResidual) -> u32 {
        let mut totals = MbState::default();
        let mut bits = 0;
        for index in 0..4 {
            if luma.cbp & (1 << index) == 0 {
                continue;
            }
            if luma.transform_8x8 {
                let (block_bits, counts) =
                    self.bits_8x8(&totals, mbx, mby, index, &luma.blocks8[index]);
                bits += block_bits;
                for (sub, &count) in counts.iter().enumerate() {
                    totals.luma[((index / 2) * 2 + sub / 2) * 4 + (index % 2) * 2 + sub % 2] =
                        count;
                }
                continue;
            }
            for &(bx, by) in &LUMA_BLOCK_XY[index * 4..index * 4 + 4] {
                let (left, top) = self.luma_neighbors(&totals, mbx, mby, bx, by);
                let (block_bits, total) =
                    block_bits(&luma.blocks[by * 4 + bx], combine_nc(left, top));
                bits += block_bits;
                totals.luma[by * 4 + bx] = total;
            }
        }
        bits
    }

    /// The rate of the coded blocks of `luma` in an intra or inter
    /// macroblock: their CABAC bins as the slice's contexts stand, or their
    /// CAVLC bits.
    fn luma_rate(&self, mbx: usize, mby: usize, luma: &LumaResidual, intra: bool) -> f64 {
        let Some(cabac) = &self.cabac else {
            return f64::from(self.luma_bits(mbx, mby, luma));
        };
        let mut cost = cabac.cost();
        // The luma bins of `coded_block_pattern`, and the transform flag of
        // an inter macroblock with coded luma.
        for (b8, inc) in self
            .cbp_luma_incs(mbx, mby, luma.cbp)
            .into_iter()
            .enumerate()
        {
            cost.decision(ctx::CBP_LUMA + inc, (luma.cbp >> b8) & 1 != 0);
        }
        if !intra && luma.cbp != 0 {
            let inc = self.transform_8x8_inc(mbx, mby);
            cost.decision(ctx::TRANSFORM_SIZE_8X8 + inc, luma.transform_8x8);
        }
        let mut current = MbState::default();
        for index in 0..4 {
            if luma.cbp & (1 << index) == 0 {
                continue;
            }
            if luma.transform_8x8 {
                cost.residual_block(BlockCat::Luma8x8, 0, &scan_8x8(&luma.blocks8[index]));
                continue;
            }
            for &(bx, by) in &LUMA_BLOCK_XY[index * 4..index * 4 + 4] {
                // As `write_residual` selects `coded_block_flag`'s context.
                let (left, top) = self.luma_neighbors(&current, mbx, mby, bx, by);
                let flag = |n: Option<u8>| usize::from(n.map_or(intra, |count| count != 0));
                let block = &luma.blocks[by * 4 + bx];
                let scan: [i32; 16] = std::array::from_fn(|k| block[ZIGZAG_4X4[k]]);
                current.luma[by * 4 + bx] =
                    cost.residual_block(BlockCat::Luma4x4, flag(left) + 2 * flag(top), &scan);
            }
        }
        cost.bits()
    }

    /// The luma residual of an inter macroblock: with 4x4 transforms, or,
    /// where `allow_8x8` and the stream allows them, with 8x8 ones when they
    /// cost less in squared error plus rate.
    fn inter_luma(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u16; 256],
        prediction: &[u16; 256],
        allow_8x8: bool,
    ) -> LumaResidual {
        let luma4 = code_luma_inter(source, prediction, self.qp);
        if !self.transform_8x8 || !allow_8x8 {
            return luma4;
        }
        let luma8 = code_luma_inter8(source, prediction, self.qp);
        let cost = |luma: &LumaResidual| {
            ssd(source, &luma.recon) as f64 + self.rd_lambda * self.luma_rate(mbx, mby, luma, false)
        };
        if cost(&luma8) < cost(&luma4) {
            luma8
        } else {
            luma4
        }
    }

    /// The cheapest of the best Intra16x16 mode, Intra4x4 coding and, in a
    /// stream with 8x8 transforms, Intra8x8 coding, with its cost.
    fn best_intra(&self, mbx: usize, mby: usize, source: &[u16; 256]) -> (IntraLuma, u32) {
        let (mode, satd) = self.best_intra16(mbx, mby, source);
        let intra16_cost = satd + self.lambda * 4;
        if !self.intra4x4 {
            return (IntraLuma::Intra16(mode), intra16_cost);
        }
        let intra4 = self.intra4_luma(mbx, mby, source);
        // Every coding judged by squared error plus rate. Intra16x16's
        // `mb_type` carries its coded block pattern, which I_NxN codes
        // separately, with `transform_size_8x8_flag` where 8x8 transforms
        // are allowed; the chroma costs them all the same.
        let intra16_rd = self.intra16_rd_cost(mbx, mby, mode, source);
        let nxn_bits = |cbp: u8| {
            1 + u32::from(self.transform_8x8)
                + ue_bits(u32::from(INTRA_CBP_TO_CODE[usize::from(cbp)]))
        };
        let intra4_rd = intra4.rd_cost + self.rd_lambda * f64::from(nxn_bits(intra4.cbp));
        let mut nxn = (intra4.cost, intra4_rd);
        let mut luma = IntraLuma::Intra4(Box::new(intra4));
        if self.transform_8x8 {
            let intra8 = IntraLuma::Intra8(Box::new(self.intra8_luma(mbx, mby, source)));
            let IntraLuma::Intra8(eight) = &intra8 else {
                unreachable!()
            };
            let intra8_rd = eight.rd_cost + self.rd_lambda * f64::from(nxn_bits(eight.cbp));
            let better = if self.cabac.is_some() {
                // CABAC codes an 8x8 block far better than CAVLC's four
                // interleaved 4x4 ones, so the two are compared by CABAC's
                // rate.
                self.nxn_cabac_rd(mbx, mby, source, &intra8)
                    < self.nxn_cabac_rd(mbx, mby, source, &luma)
            } else {
                intra8_rd < intra4_rd
            };
            if better {
                nxn = (eight.cost, intra8_rd);
                luma = intra8;
            }
        }
        if nxn.1 < intra16_rd {
            (luma, nxn.0)
        } else {
            (IntraLuma::Intra16(mode), intra16_cost)
        }
    }

    /// Squared error plus CABAC rate of an Intra4x4 or Intra8x8 coding of the
    /// macroblock's luma: its levels' bins and roughly its modes' (one bin
    /// for a predicted mode, four for another).
    fn nxn_cabac_rd(&self, mbx: usize, mby: usize, source: &[u16; 256], luma: &IntraLuma) -> f64 {
        let mut residual = LumaResidual {
            transform_8x8: false,
            blocks: [[0; 16]; 16],
            blocks8: [[0; 64]; 4],
            dc: [0; 16],
            cbp: 0,
            recon: [0; 256],
        };
        let mode_bits = |modes: &[u8], predicted: &[u8]| -> u32 {
            modes
                .iter()
                .zip(predicted)
                .map(|(mode, predicted)| if mode == predicted { 1 } else { 4 })
                .sum()
        };
        let modes = match luma {
            IntraLuma::Intra4(luma) => {
                (residual.blocks, residual.cbp, residual.recon) =
                    (luma.blocks, luma.cbp, luma.recon);
                mode_bits(&luma.modes, &luma.predicted)
            }
            IntraLuma::Intra8(luma) => {
                residual.transform_8x8 = true;
                (residual.blocks8, residual.cbp, residual.recon) =
                    (luma.blocks, luma.cbp, luma.recon);
                mode_bits(&luma.modes, &luma.predicted)
            }
            IntraLuma::Intra16(_) => unreachable!("Intra16x16 is not I_NxN"),
        };
        ssd(source, &residual.recon) as f64
            + self.rd_lambda * (f64::from(modes) + self.luma_rate(mbx, mby, &residual, true))
    }

    /// Squared error plus rate of coding the luma as Intra16x16 in `mode`.
    fn intra16_rd_cost(
        &self,
        mbx: usize,
        mby: usize,
        mode: Intra16Mode,
        source: &[u16; 256],
    ) -> f64 {
        let neighbors = Neighbors::<16>::gather(&self.recon.y, mbx * 16, mby * 16);
        let mut prediction = [0u16; 256];
        intra16(mode, &neighbors, self.qp.depth, &mut prediction);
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

    /// Decides how to code macroblock `(mbx, mby)`; a P macroblock carries
    /// at most `budget` motion vectors.
    fn choose(&self, mbx: usize, mby: usize, budget: usize) -> MbChoice {
        if self.kind == PictureType::B {
            return self.choose_b(mbx, mby);
        }
        let source = self.source_luma(mbx, mby);
        let skip_mv = self.skip_mv(mbx, mby);
        let skip = uniform_field([Some(skip_mv), None]);
        if self.predicts_without_residual(mbx, mby, &skip) {
            return MbChoice::Skip(skip);
        }
        let (shape, mvs, inter_cost) = self.best_inter(mbx, mby, &source, skip_mv, budget);
        let (luma, intra_cost) = self.best_intra(mbx, mby, &source);
        let intra_cost = intra_cost + self.lambda * 8;
        if intra_cost < inter_cost {
            MbChoice::Intra(luma)
        } else {
            MbChoice::Partitioned { shape, mvs }
        }
    }

    /// Finds the 16x16 motion vector into `list`'s reference minimizing SATD
    /// plus the predicted cost of its difference from the predictor, starting
    /// from the neighbors' vectors and `hint`, returning it with that cost
    /// and one bit of macroblock type.
    fn motion_search(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u16; 256],
        list: usize,
        hint: (i32, i32),
    ) -> ((i32, i32), u32) {
        let predictor = self.mv_predictor(mbx, mby, list);
        let search = MotionSearch {
            reference: self.luma_references[list].expect("motion search needs a reference"),
            lambda: self.lambda,
        };
        let mb = (mbx, mby);
        let mut seeds = vec![(0, 0), hint];
        for (bx, by) in [(-1, 0), (0, -1), (4, -1)] {
            if let Neighbor::Inter(mv) = self.neighbor(mb, list, &NOT_DECODED, bx, by) {
                seeds.push(mv);
            }
        }
        let (mv, cost) = search.search(
            (mbx * 16, mby * 16),
            (16, 16),
            source,
            predictor,
            &seeds,
            &[32, 16, 8, 4],
        );
        (mv, cost + self.lambda)
    }

    fn best_inter(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u16; 256],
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
                seeds.push(neighbor.0.mvs[0][neighbor.1]);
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
        source: &[u16; 256],
        current: &mut [Option<Mv>; 16],
        partition: Partition,
        seeds: &[Mv],
        steps: &[i32],
    ) -> u32 {
        let decoded = current.map(|mv| mv.map_or(Neighbor::Unavailable, Neighbor::Inter));
        let predictor = self.predictor((mbx, mby), 0, &decoded, partition);
        let (mv, cost) = self.search_block(mbx, mby, source, 0, partition, predictor, seeds, steps);
        for index in partition.blocks() {
            current[index] = Some(mv);
        }
        cost
    }

    /// Searches `list`'s reference for the motion vector of `partition`
    /// predicted by `predictor`, returning it with its SATD plus the cost of
    /// its difference from the predictor.
    #[allow(clippy::too_many_arguments)]
    fn search_block(
        &self,
        mbx: usize,
        mby: usize,
        source: &[u16; 256],
        list: usize,
        partition: Partition,
        predictor: Mv,
        seeds: &[Mv],
        steps: &[i32],
    ) -> (Mv, u32) {
        let search = MotionSearch {
            reference: self.luma_references[list].expect("motion search needs a reference"),
            lambda: self.lambda,
        };
        let (w, h) = (partition.w * 4, partition.h * 4);
        let (x, y) = (partition.x * 4, partition.y * 4);
        let mut block = [0u16; 256];
        for row in 0..h {
            block[row * w..][..w].copy_from_slice(&source[(y + row) * 16 + x..][..w]);
        }
        search.search(
            (mbx * 16 + x, mby * 16 + y),
            (w, h),
            &block[..w * h],
            predictor,
            seeds,
            steps,
        )
    }

    fn store(
        &mut self,
        mbx: usize,
        mby: usize,
        luma: &[u16; 256],
        chroma: &Chroma,
        state: MbState,
    ) {
        write_block_samples::<16>(&mut self.recon.y, mbx * 16, mby * 16, luma);
        let rows = self.chroma_rows;
        for (plane, block) in [&mut self.recon.cb, &mut self.recon.cr]
            .into_iter()
            .zip(chroma)
        {
            for y in 0..rows {
                let start = (mby * rows + y) * plane.width + mbx * 8;
                plane.data[start..start + 8].copy_from_slice(&block[y * 8..][..8]);
            }
        }
        self.states[mby * self.mb_width + mbx] = state;
    }

    fn code_skip_mb(&mut self, mbx: usize, mby: usize, field: &Field) {
        #[cfg(test)]
        if b_mb::field_is_split(field) {
            self.shape_counts.split_direct += 1;
        }
        let (luma, chroma) = self.field_prediction(mbx, mby, field);
        let state = MbState {
            skip: true,
            uses: field_uses(field),
            mvs: field_mvs(field),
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
            Some(current.chroma[component][(by - 1) * 2 + bx])
        } else {
            // The bottom row of the macroblock above: block 2 + bx of
            // 4:2:0, 6 + bx of 4:2:2.
            let bottom = self.chroma_rows / 2 - 2;
            self.state(x, y - 1)
                .map(|s| s.chroma[component][bottom + bx])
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
        let blocks = residual.blocks;
        for (component, dc) in residual.dc.iter().enumerate() {
            let mut scan = [0i32; 8];
            if blocks == 8 {
                for (raster, &k) in CHROMA_DC422_SCAN.iter().enumerate() {
                    scan[k] = dc[raster];
                }
            } else {
                scan[..4].copy_from_slice(&dc[..4]);
            }
            let block = Block::ChromaDc { component };
            if self.write_residual(block, state, mbx, mby, &scan[..blocks]) != 0 {
                state.coded_dc |= 2 << component;
            }
        }
        if residual.cbp == 2 {
            for component in 0..2 {
                for index in 0..blocks {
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
        let rows = self.chroma_rows;
        let (x, y) = (mbx * 8, mby * rows);
        let cb_neighbors = ChromaNeighbors::gather(&self.recon.cb, x, y, rows);
        let cr_neighbors = ChromaNeighbors::gather(&self.recon.cr, x, y, rows);
        let mut best = (ChromaMode::Dc, u32::MAX, [[0u16; 128]; 2]);
        for chroma_mode in ChromaMode::ALL {
            if !chroma_mode.available(&cb_neighbors) {
                continue;
            }
            let mut predictions = [[0u16; 128]; 2];
            intra_chroma(
                chroma_mode,
                &cb_neighbors,
                self.qp.depth,
                &mut predictions[0],
            );
            intra_chroma(
                chroma_mode,
                &cr_neighbors,
                self.qp.depth,
                &mut predictions[1],
            );
            let samples = 8 * rows;
            let cost = satd(&source_chroma[0][..samples], &predictions[0][..samples], 8)
                + satd(&source_chroma[1][..samples], &predictions[1][..samples], 8);
            if cost < best.1 {
                best = (chroma_mode, cost, predictions);
            }
        }
        let (chroma_mode, _, chroma_prediction) = best;
        let chroma = code_chroma(
            &source_chroma,
            &chroma_prediction,
            self.qp,
            true,
            self.chroma_rows,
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
                let mut prediction = [0u16; 256];
                intra16(mode, &neighbors, self.qp.depth, &mut prediction);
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
                let modes: Vec<(u8, u8)> = LUMA_BLOCK_XY
                    .iter()
                    .map(|&(bx, by)| (luma.modes[by * 4 + bx], luma.predicted[by * 4 + bx]))
                    .collect();
                self.write_nxn_header(mbx, mby, &modes, false, chroma_mode as u8, cbp);
                state.cbp = cbp;
                state.intra4 = Some(luma.modes);
                self.write_luma_4x4(&luma.blocks, luma.cbp, &mut state, mbx, mby);
                luma.recon
            }
            IntraLuma::Intra8(luma) => {
                self.transform_8x8_macroblocks[0] += 1;
                let cbp = luma.cbp | (chroma.cbp << 4);
                let modes: Vec<(u8, u8)> = luma.modes.into_iter().zip(luma.predicted).collect();
                self.write_nxn_header(mbx, mby, &modes, true, chroma_mode as u8, cbp);
                state.cbp = cbp;
                state.transform_8x8 = true;
                state.intra4 = Some(std::array::from_fn(|raster| {
                    luma.modes[(raster / 8) * 2 + raster % 4 / 2]
                }));
                self.write_luma_8x8(&luma.blocks, luma.cbp, &mut state, mbx, mby);
                luma.recon
            }
        };
        self.write_chroma(&chroma, &mut state, mbx, mby);
        self.store(mbx, mby, &recon, &chroma.recon, state);
    }

    /// Writes the luma blocks of `luma` that its coded block pattern marks
    /// coded, with whichever transform it uses.
    fn write_luma(&mut self, luma: &LumaResidual, state: &mut MbState, mbx: usize, mby: usize) {
        if luma.transform_8x8 {
            self.write_luma_8x8(&luma.blocks8, luma.cbp, state, mbx, mby);
        } else {
            self.write_luma_4x4(&luma.blocks, luma.cbp, state, mbx, mby);
        }
    }

    /// Writes the 8x8 luma blocks `cbp` marks coded: under CABAC each as one
    /// 64-coefficient block, whose `coded_block_flag` 4:2:0 streams do not
    /// code, and under CAVLC as four interleaved 4x4 blocks (section
    /// 7.3.5.3).
    fn write_luma_8x8(
        &mut self,
        blocks: &[[i32; 64]; 4],
        cbp: u8,
        state: &mut MbState,
        mbx: usize,
        mby: usize,
    ) {
        for (index, levels) in blocks.iter().enumerate() {
            if cbp & (1 << index) == 0 {
                continue;
            }
            let (bx, by) = ((index % 2) * 2, (index / 2) * 2);
            if let Some(cabac) = &mut self.cabac {
                let count = cabac.residual_block(BlockCat::Luma8x8, 0, &scan_8x8(levels));
                for sub in 0..4 {
                    state.luma[(by + sub / 2) * 4 + bx + sub % 2] = count;
                }
                continue;
            }
            for (sub, scan) in interleave_8x8(levels).iter().enumerate() {
                let (bx, by) = (bx + sub % 2, by + sub / 2);
                let block = Block::Luma { bx, by, ac: false };
                state.luma[by * 4 + bx] = self.write_residual(block, state, mbx, mby, scan);
            }
        }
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
}

impl PictureCoder<'_> {
    /// Codes a P slice inter macroblock partitioned as `shape`.
    fn code_partitioned_mb(&mut self, mbx: usize, mby: usize, shape: Shape, mvs: &[Mv; 16]) {
        let source = self.source_luma(mbx, mby);
        let source_chroma = self.source_chroma(mbx, mby);
        let (prediction, chroma_prediction) = self.partition_prediction(mbx, mby, shape, mvs);
        // 8x8 transforms need partitions no smaller than 8x8.
        let allow_8x8 =
            !matches!(shape, Shape::P8x8(sub) if sub.iter().any(|&s| s != SubMbType::P8x8));
        let luma = self.inter_luma(mbx, mby, &source, &prediction, allow_8x8);
        let chroma = code_chroma(
            &source_chroma,
            &chroma_prediction,
            self.qp,
            false,
            self.chroma_rows,
        );
        // With one reference picture there are no `ref_idx_l0` elements;
        // the vector differences follow in decoding order.
        let mut current = NOT_DECODED;
        let mut mvds = Vec::new();
        for p in shape.partitions() {
            let predictor = self.predictor((mbx, mby), 0, &current, p);
            let mv = mvs[p.y * 4 + p.x];
            mvds.push((p, (mv.0 - predictor.0, mv.1 - predictor.1)));
            for index in p.blocks() {
                current[index] = Neighbor::Inter(mv);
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
        let transform_flag =
            (self.transform_8x8 && allow_8x8 && luma.cbp != 0).then_some(luma.transform_8x8);
        if luma.transform_8x8 {
            self.transform_8x8_macroblocks[1] += 1;
        }
        let mut state = MbState {
            uses: [[true; 16], [false; 16]],
            mvs: [*mvs, [(0, 0); 16]],
            cbp,
            transform_8x8: luma.transform_8x8,
            ..MbState::default()
        };
        if self.cabac.is_some() {
            self.write_cabac_p_header(mbx, mby, shape, &mvds, &mut state, transform_flag);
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
            if let Some(flag) = transform_flag {
                self.write_transform_flag(mbx, mby, flag);
            }
            if cbp != 0 {
                self.writer.se(0); // mb_qp_delta
            }
        }
        self.write_luma(&luma, &mut state, mbx, mby);
        self.write_chroma(&chroma, &mut state, mbx, mby);
        self.store(mbx, mby, &luma.recon, &chroma.recon, state);
    }

    /// The CABAC `mb_type`, `sub_mb_type`, `mvd_l0` and `coded_block_pattern`
    /// of a P slice inter macroblock, its `transform_size_8x8_flag` when
    /// `transform_flag` holds one, and its `mb_qp_delta` when it has residual
    /// (sections 9.3.2.5, 9.3.3.1.1.4, 9.3.3.1.1.7 and 9.3.3.1.2), recording
    /// each 4x4 block's vector difference in `state`.
    fn write_cabac_p_header(
        &mut self,
        mbx: usize,
        mby: usize,
        shape: Shape,
        mvds: &[(Partition, Mv)],
        state: &mut MbState,
        transform_flag: Option<bool>,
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
                    return state.mvds[0][by as usize * 4 + bx as usize];
                }
                let neighbor = if bx < 0 { left } else { top };
                neighbor.map_or((0, 0), |s| {
                    s.mvds[0][by.rem_euclid(4) as usize * 4 + bx.rem_euclid(4) as usize]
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
                state.mvds[0][index] = (mvd.0.unsigned_abs(), mvd.1.unsigned_abs());
            }
        }
        let chroma_coded = |neighbor: Option<MbState>, minimum: u8| {
            neighbor.is_some_and(|s| !s.skip && s.cbp >> 4 >= minimum)
        };
        let luma_incs = self.cbp_luma_incs(mbx, mby, cbp);
        let cabac = self.cabac_writer();
        for (b8, inc) in luma_incs.into_iter().enumerate() {
            cabac.decision(ctx::CBP_LUMA + inc, (cbp >> b8) & 1 != 0);
        }
        let chroma = cbp >> 4;
        let inc = usize::from(chroma_coded(left, 1)) + 2 * usize::from(chroma_coded(top, 1));
        cabac.decision(ctx::CBP_CHROMA + inc, chroma != 0);
        if chroma != 0 {
            let inc = usize::from(chroma_coded(left, 2)) + 2 * usize::from(chroma_coded(top, 2));
            cabac.decision(ctx::CBP_CHROMA + 4 + inc, chroma == 2);
        }
        if let Some(flag) = transform_flag {
            self.write_transform_flag(mbx, mby, flag);
        }
        if cbp != 0 {
            self.cabac_writer().zero_mb_qp_delta();
        }
    }

    /// The `mb_type`, `transform_size_8x8_flag` (in a stream with 8x8
    /// transforms), prediction modes, `intra_chroma_pred_mode` and
    /// `coded_block_pattern` of an I_NxN macroblock, and its `mb_qp_delta`
    /// when it has residual (sections 7.3.5, 9.3.2.5 and 9.3.3.1.1.3).
    /// `modes` holds each block's mode and predicted mode in decoding
    /// order: sixteen Intra4x4 blocks, or four Intra8x8 ones when
    /// `transform_8x8`.
    fn write_nxn_header(
        &mut self,
        mbx: usize,
        mby: usize,
        modes: &[(u8, u8)],
        transform_8x8: bool,
        chroma_mode: u8,
        cbp: u8,
    ) {
        let kind = self.kind;
        if self.cabac.is_none() {
            // Intra types follow the 5 inter types of a P slice and the 23 of
            // a B slice.
            let type_offset = match kind {
                PictureType::Idr => 0,
                PictureType::P => 5,
                PictureType::B => 23,
            };
            self.writer.ue(type_offset); // mb_type: I_NxN
            if self.transform_8x8 {
                self.writer.flag(transform_8x8); // transform_size_8x8_flag
            }
            for &(mode, predicted) in modes {
                // prev_intra4x4_pred_mode_flag or prev_intra8x8_pred_mode_flag
                self.writer.flag(mode == predicted);
                if mode != predicted {
                    // rem_intra4x4_pred_mode or rem_intra8x8_pred_mode
                    self.writer
                        .bits(3, u32::from(if mode < predicted { mode } else { mode - 1 }));
                }
            }
            self.writer.ue(u32::from(chroma_mode));
            self.writer
                .ue(u32::from(INTRA_CBP_TO_CODE[usize::from(cbp)]));
            if cbp != 0 {
                self.writer.se(0); // mb_qp_delta
            }
            return;
        }
        let type_inc = self.intra_mb_type_inc(mbx, mby);
        let chroma_inc = self.chroma_mode_inc(mbx, mby);
        let transform_inc = self.transform_8x8_inc(mbx, mby);
        let allowed = self.transform_8x8;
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
        if allowed {
            cabac.decision(ctx::TRANSFORM_SIZE_8X8 + transform_inc, transform_8x8);
        }
        for &(mode, predicted) in modes {
            // Intra4x4 and Intra8x8 modes share their contexts.
            cabac.decision(ctx::PREV_INTRA4X4_PRED_MODE, mode == predicted);
            if mode != predicted {
                // The remaining mode: three fixed-length bins, least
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

    /// The increment of `transform_size_8x8_flag`: the available left and
    /// top neighbors with 8x8 transforms (section 9.3.3.1.1.10).
    fn transform_8x8_inc(&self, mbx: usize, mby: usize) -> usize {
        self.neighbor_count(mbx, mby, |s| s.transform_8x8)
    }

    /// Writes an inter macroblock's `transform_size_8x8_flag`, which follows
    /// its `coded_block_pattern` when that has coded luma and the
    /// macroblock's partitions are no smaller than 8x8.
    fn write_transform_flag(&mut self, mbx: usize, mby: usize, transform_8x8: bool) {
        let inc = self.transform_8x8_inc(mbx, mby);
        match &mut self.cabac {
            Some(cabac) => cabac.decision(ctx::TRANSFORM_SIZE_8X8 + inc, transform_8x8),
            None => self.writer.flag(transform_8x8),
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

    /// The increments of the luma bins of the CABAC `coded_block_pattern`
    /// `cbp` (section 9.3.3.1.1.4): each bin counts a neighboring 8x8 block
    /// that is available, not skipped and has no residual.
    fn cbp_luma_incs(&self, mbx: usize, mby: usize, cbp: u8) -> [usize; 4] {
        let (x, y) = (mbx as isize, mby as isize);
        let (left, top) = (self.state(x - 1, y), self.state(x, y - 1));
        let luma_empty = |neighbor: Option<&MbState>, b8: usize| {
            neighbor.is_some_and(|s| s.skip || (s.cbp >> b8) & 1 == 0)
        };
        std::array::from_fn(|b8| {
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
            usize::from(empty_left) + 2 * usize::from(empty_top)
        })
    }

    /// The CABAC `coded_block_pattern` (section 9.3.3.1.1.4).
    fn write_cabac_cbp(&mut self, mbx: usize, mby: usize, cbp: u8) {
        let (x, y) = (mbx as isize, mby as isize);
        let (left, top) = (self.state(x - 1, y).copied(), self.state(x, y - 1).copied());
        let chroma_coded = |neighbor: Option<MbState>, minimum: u8| {
            neighbor.is_some_and(|s| !s.skip && s.cbp >> 4 >= minimum)
        };
        let luma_incs = self.cbp_luma_incs(mbx, mby, cbp);
        let cabac = self.cabac_writer();
        for (b8, inc) in luma_incs.into_iter().enumerate() {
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

/// The prefix of an intra `mb_type` in a B slice (table 9-37).
const B_INTRA_PREFIX: [bool; 6] = [true, true, true, true, false, true];

/// The current macroblock's blocks before any is decoded, for motion vector
/// prediction.
const NOT_DECODED: [Neighbor; 16] = [Neighbor::Unavailable; 16];

/// Which lists each block of `field` predicts from.
fn field_uses(field: &Field) -> [[bool; 16]; 2] {
    field.map(|list| list.map(|mv| mv.is_some()))
}

/// Each list's vector of each block of `field`, zero where it is not used.
fn field_mvs(field: &Field) -> [[Mv; 16]; 2] {
    field.map(|list| list.map(|mv| mv.unwrap_or((0, 0))))
}

/// Replaces each sample of `a` with its rounded average with `b`'s.
fn average(a: &mut [u16], b: &[u16]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a = (*a + *b + 1) >> 1;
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
