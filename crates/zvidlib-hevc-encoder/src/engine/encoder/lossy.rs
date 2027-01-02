//! The residual-coding writer — the encoder's lossy access-unit path, for IDR
//! pictures and, through [`encode_inter_residual_au`], P and B pictures.
//!
//! What follows describes the I picture. A P or B picture keeps the same
//! geometry and the same two passes and in-loop filters, and lets each coding
//! unit be inter-predicted from its reference pictures instead; the `inter`
//! submodule describes that half.
//!
//! [`crate::engine::encoder::pcm`] writes every coding unit as a
//! `pcm_flag == 1` PCM block, so its output is exactly the source picture and
//! nothing in the encoder ever quantizes. This module is the other writer: the
//! same fixed geometry (`CtbSizeY == MinCbSizeY == 16`, one unsplit
//! `PART_2Nx2N` intra coding unit per CTB, one 16x16 luma transform block and
//! the unsplit chroma ones: 8x8 at 4:2:0, two stacked 8x8 at 4:2:2 and 16x16
//! at 4:4:4), but with `pcm_flag == 0` and a §7.3.8.11
//! `residual_coding( )` body carrying quantized levels.
//!
//! ## Why the reconstruction is produced here
//!
//! A lossy writer cannot reconstruct a picture from its source: the samples a
//! decoder holds are the prediction plus the *dequantized* residual, and the
//! next block's intra prediction reads those samples, not the source's. So
//! this writer reconstructs as it codes, block by block in coding order, and
//! returns the reconstructed picture alongside the access unit. That
//! reconstruction is the decoder's own output by construction: the prediction
//! comes from [`crate::engine::intra_pred`] and the residual from
//! `crate::engine::encoder::quant::reconstruct_residual`, which is the
//! decoder's §8.6.2 process run on the levels that were actually written.
//!
//! ## What is coded
//!
//! Every coding unit carries the intra luma mode
//! `crate::engine::encoder::rdo::decide_intra_luma_mode` picked for it
//! out of all 35 Table 8-1 directions, searched against the same reference
//! samples the block is then coded from, and signaled per §7.3.8.5: a
//! `prev_intra_luma_pred_flag == 1` plus `mpm_idx` when the mode is in the
//! §8.4.2 candidate list, and `rem_intra_luma_pred_mode` otherwise. The
//! candidate list is derived from the left coding unit's mode, since the above
//! neighbor of a CU that fills its CTB always lies in the CTB row above and
//! §8.4.2 reduces it to `INTRA_DC`. Chroma stays at
//! `intra_chroma_pred_mode == 4`, so it is predicted with the luma mode too.
//!
//! ## In-loop filtering
//!
//! The §8.7.2 deblocking filter runs: the PPS carries
//! `pps_deblocking_filter_disabled_flag == 0` and the writer runs the
//! decoder's own §8.7.2 driver over its reconstruction, so what
//! `write_idr_residual_slice` returns is still exactly what a decoder holds.
//! It runs as a whole-picture pass after the last coding unit is coded rather
//! than interleaved into coding order, because §8.4.4.2.2 intra prediction
//! reads its neighboring samples *prior to* the in-loop filter process — the
//! filtered samples are the picture's output and the next picture's reference,
//! never this picture's own prediction input. See
//! `crate::engine::encoder::recon::deblock_reconstruction`.
//!
//! §8.7.3 SAO runs behind it, in the §8.7.1 order: the SPS carries
//! `sample_adaptive_offset_enabled_flag == 1`, the writer searches both
//! §8.7.3.2 types per CTB over the *deblocked* reconstruction
//! (`crate::engine::encoder::recon::sao_reconstruction`) and codes the
//! §7.3.8.3 `sao( )` structure it found at the head of each CTB's slice data.
//! Both types, because they reach different error: the four edge-offset
//! classes shape the error around a local edge, while band offset shapes it
//! over a *value range*, which is what a CTB whose reconstruction is uniformly
//! biased across some part of the sample range needs and no edge class can
//! deliver. They are searched together and scored against each other under one
//! `D + lambda * R` comparison, so the type is chosen by what it buys net of
//! what it costs — band offset pays four `sao_offset_sign` bins and five
//! `sao_band_position` bins where edge offset pays two class bins and infers
//! its signs.
//!
//! ## Why SAO is on, and when the writer turns it off again
//!
//! SAO is not free the way deblocking is: deblocking is signaled once in the
//! PPS, while SAO costs a `sao( )` structure on *every* CTB, including every
//! CTB it does nothing to. So the decision is taken twice. Per CTB, a class
//! is signaled only when the squared error it removes clears the §9.3.3 bins
//! it would be coded with, under the same `D + lambda * R` and the same
//! closed-form `rdo::lambda_q8` the mode search uses — inside a picture
//! already committed to the syntax, that is a choice between two codings of
//! one CTB at one QP, which is the trade that multiplier is derived for.
//!
//! Per slice, the whole pass is kept only when the error it actually removed
//! clears the bits the whole grid actually costs — and that one is not the
//! same trade. It is a choice between spending bits on SAO and spending the
//! same bits on a finer quantizer, so what those bits are worth is a property
//! of the picture rather than of the QP, and the closed form misses this
//! picture's own slope by 0.4x to 2.5x over the sweep. So it is measured:
//! `curve_point` codes the same picture one QP finer, and
//! `calibrated_sao_lambda_q8` reads off the curve through those two points
//! what `sao_bits` more of it is worth. When SAO does not clear that, the
//! reconstruction reverts to the deblocked one and `slice_sao_luma_flag` /
//! `slice_sao_chroma_flag` go out as 0, which §7.3.8.3 reads as "code
//! nothing", leaving the cost at the two header bits.
//!
//! The probe is a second decision pass, so `keeps_sao` takes it only where
//! it can still change the answer — outside the band the calibrated
//! multiplier is clamped to, the closed form settles the decision on its own,
//! which over the sweep is half the pictures. Where the probe does run it
//! costs the writer 127% to 148% of a picture; where it does not, the whole
//! SAO stage costs 19% to 25%.
//!
//! Measured against the same writer with SAO off, same QP, same mode
//! decisions, whole-picture PSNR and slice size over the QP 12 to 51 sweep on
//! both test pictures at 64x48 and 128x96, the pass is taken at 36 of those
//! points and buys +0.07 to +0.89 dB for +0.4% to +13.4% of the slice. On
//! smooth content at QP 12 it buys +0.73 dB for +11.4% at 64x48 and +0.89 dB
//! for +13.4% at 128x96. Every accepted point, including those two, sits on
//! or above the SAO-off writer's own rate-distortion curve interpolated in
//! log-rate at the same slice size — from +0.001 dB at the closest to
//! +0.55 dB at the two clear wins — which is what the fixed multiplier could
//! not hold: it declined 30 of these points and accepted two others that sat
//! 0.08 and 0.14 dB below that curve.
//!
//! Band offset is what the finest end of the noise picture's sweep is. With
//! only the edge classes searched the slice-level test declines the pass on
//! that picture at QP 12 at 64x48 outright; searching both types it is taken
//! and buys +0.100 dB for +0.5% of slice. At 128x96 it improves five points
//! the edge-only search already took, each for one to eight bytes more:
//! +0.106 to +0.120 dB at QP 12, +0.184 to +0.190 at QP 13, +0.156 to +0.167
//! at QP 14, +0.110 to +0.118 at QP 17, and +0.100 to +0.127 at QP 19. Every
//! other point of the sweep is byte-identical to the edge-only search, no
//! point regresses, and every accepted point still sits on or above the
//! SAO-off writer's own curve. It is never selected on the smooth picture at
//! any QP — that content's error is edge-shaped, which is what §8.7.3.2 is
//! for — nor at any QP coarse enough that the four signs and five position
//! bins outweigh what a value-range bias is worth.
//!
//! Those band-only bins carry no charge of their own any more. The per-CTB
//! search is given `coding_bins` itself, so
//! every candidate is scored at what `code_sao` will really write for it —
//! one §7.3.8.3 merge flag when the cell equals a decided neighbor, and the
//! declined flags plus the whole structure when it does not — and the two
//! merges are candidates of the search in their own right rather than
//! something it discovers by accident.
//! What the fitted 2.5x used to stand in for was exactly that merge: edge
//! offset picks one of four classes with §7.4.9.3 inferring its signs, so
//! neighbors agree often, while band offset picks one of 32 positions and
//! four signed offsets per component, so they essentially never do and taking
//! one costs whole structures at CTBs that were about to cost a flag.
//! Counting the merge is strictly better than a constant priced in its place,
//! because how much merge a band component destroys is a property of how much
//! its neighbors agreed with each other, which is content and not rate — the
//! per-QP ratio the constant averaged ran 0.50x to 4.00x.
//!
//! Pricing SAO correctly makes it cheaper, and #400 is where the slice-level
//! rule then had to answer for grids it used to decline. What it was getting
//! wrong is not `SAO_ACCEPTANCE_RESOLUTION_NUM`: it is that the two-point
//! model was being *extrapolated* past the one quantizer step the probe
//! measures, on a curve that is steeper further out. See
//! `bracketed_reachable_sse`, which walks further rungs of the picture's own
//! ladder until the rate being judged is bracketed, and
//! `sao_search_lambda_q8` and `sao_spent_lambda_q8`, which are the
//! search's own price and the re-read of it at the rate the grid it produced
//! actually spends.
//!
//! ## Why the writer runs two passes
//!
//! §7.3.8.3 puts a CTB's SAO parameters at the head of that CTB's slice data,
//! but §8.7.1 only lets them be searched once the whole picture is coded and
//! deblocked. So the coding loop is split: a decision pass that searches every
//! coding unit and builds the reconstruction, then the filters, then a
//! bitstream pass that codes the recorded decisions with the `sao( )` syntax
//! in front of each. Nothing a decision depends on changes in between —
//! §8.4.4.2.2 intra prediction reads the unfiltered reconstruction, which the
//! decision pass has already built — so the picture that is coded is exactly
//! the picture that was searched.
//!
//! The bitstream pass is also where the slice-level SAO decision is settled
//! without coding anything twice: the slice data is coded once with the grid
//! and once without, the decision compares their sizes, and the one it keeps
//! is appended to the slice header verbatim.

mod inter;
#[cfg(test)]
mod main10_tests;
#[cfg(test)]
mod rext_tests;

use inter::{InterCu, InterPicture, PuSyntax};
pub(crate) use inter::{InterReference, References};

use crate::engine::binarization::{PartMode, derive_intra_pred_mode_c, intra_luma_cand_mode_list};
use crate::engine::cabac::init_type;
use crate::engine::ctx_init::SliceContexts;
use crate::engine::encoder::bitwriter::BitWriter;
use crate::engine::encoder::cabac::CabacEncoder;
use crate::engine::encoder::nal::{annexb, nal_unit};
use crate::engine::encoder::pcm::{
    PcmEncodeError, level_idc_for, write_pps, write_sps_with_dpb_at, write_vps_cfg_at,
};
use crate::engine::encoder::rdo::{
    DistortionBackend, intra_mode_bit_cost, lambda_q8, lambda_q8_at, lambda_satd_q8_at,
    residual_rate_bits, shortlist_intra_luma_modes,
};
use crate::engine::encoder::recon::{
    ReconstructedPicture, SAO_LAMBDA_BAND, SourcePlanes, deblock_reconstruction,
    deblock_reconstruction_with_motion, grid_bins, sao_offset_max, sao_reconstruction,
};
use crate::engine::encoder::residual::{
    EngineResidualBinSink, ResidualWriteParams, has_coded_levels, write_residual_coding,
};
use crate::engine::encoder::sample::Sample;
use crate::engine::encoder::transform::{
    ForwardBlockParams, chroma_qp, luma_qp, transform_and_quantize,
};
use crate::engine::intra_pred::{
    Component as IpComponent, IntraPredParams, MarkedReferenceSamples, ReferenceSamples,
    intra_predict, substitute_reference_samples,
};
use crate::engine::motion::MotionField;
use crate::engine::picture::clip1;
use crate::engine::pu_mv::PuMotion;
use crate::engine::sao::ResolvedSao;
use crate::engine::scan::ScanIdx;
use crate::engine::transform::{BlockParams, Component as TfComponent, PredMode, residual_block};

/// `CtbLog2SizeY` of the writer's fixed geometry, matching the PCM writer's.
const CTB_LOG2: u32 = 4;
/// The coarsest `SliceQpY` §7.4.7.1 allows at this bit depth.
const MAX_QP: i32 = 51;
/// `CtbSizeY`.
const CTB: usize = 1 << CTB_LOG2;
/// A CTB's chroma coding block, in chroma samples: `CtbSizeY / SubWidthC`
/// by `CtbSizeY / SubHeightC` — 8x8 at 4:2:0, 8x16 at 4:2:2 and 16x16 at
/// 4:4:4.
const fn chroma_block<S: Sample>() -> (usize, usize) {
    (CTB >> S::CHROMA_SHIFT_X, CTB >> S::CHROMA_SHIFT_Y)
}

/// `log2TrafoSizeC` of the coding unit's unsplit transform tree: the chroma
/// block's width, since §7.3.8.10 codes a 4:2:2 chroma block that is twice as
/// tall as it is wide as two square transform blocks, one above the other.
const fn chroma_tb_log2<S: Sample>() -> u32 {
    CTB_LOG2 - S::CHROMA_SHIFT_X
}

/// How many chroma transform blocks of each component one coding unit codes:
/// two at 4:2:2 (the §7.3.8.8 `cbf_cb[ x0 ][ y0 + ( 1 << log2TrafoSizeC ) ]`
/// pair), one otherwise.
const fn chroma_tbs<S: Sample>() -> usize {
    1 << (S::CHROMA_SHIFT_X - S::CHROMA_SHIFT_Y)
}

/// Whether any of one component's chroma transform blocks carries levels —
/// the chroma blocks' levels concatenated in coding order.
fn chroma_cbfs<S: Sample>(levels: &[i32]) -> impl Iterator<Item = bool> + '_ {
    let tb = 1usize << (2 * chroma_tb_log2::<S>());
    levels.chunks_exact(tb).map(has_coded_levels)
}
/// `INTRA_DC` (Table 8-1 mode 1) — the §8.4.2 substitute for an unavailable
/// neighbor's mode.
const INTRA_DC: u8 = 1;
/// How many of the rough-mode-decision's ranked modes are re-scored on their
/// actual quantized reconstruction. Four covers the planar / DC / horizontal /
/// vertical spread the rough pass confuses most often without paying for 35
/// transforms per coding unit.
const MODE_SHORTLIST: usize = 4;
/// Table 9-46 value 4 — `intra_chroma_pred_mode` deriving chroma from the
/// coding unit's own luma mode.
const CHROMA_MODE_DERIVED: u8 = 4;

/// Which intra modes the writer is allowed to code, and what the decision that
/// picks between them optimizes — the operating point.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ModeSearch {
    /// The fixed-QP operating point: [`shortlist_intra_luma_modes`] over all
    /// 35 luma modes, re-scored on the quantized reconstruction against the
    /// mode's own signaling only, and the §8.4.3 chroma mode picked the same
    /// way. With no bitrate to hit, the writer's job at a given QP is the
    /// closest picture, so the residual's own rate is left out of the cost.
    Rdo,
    /// The rate-constrained operating point: the same search, with the
    /// residual's estimated rate ([`residual_rate_bits`]) added to each
    /// candidate's rate term, so the decision minimizes the full
    /// `D + lambda * R` rather than distortion against signaling alone.
    ///
    /// This is what a rate-controlled encoder needs, and what the public
    /// factory's target-bitrate operating point codes at: with a bitrate to
    /// hit, the bits this decision saves are bits the next picture's QP can
    /// spend somewhere they buy more.
    RateDistortion,
    /// Every coding unit pinned to `INTRA_DC` with chroma derived from it —
    /// the writer's behavior before the mode search, kept as the baseline the
    /// search is measured against.
    #[cfg(test)]
    DcOnly,
}

impl ModeSearch {
    /// Whether the second-pass cost charges each candidate for the bins its
    /// own residual would code, on top of the mode signaling.
    fn charges_residual_rate(self) -> bool {
        self == ModeSearch::RateDistortion
    }
}

/// Which in-loop filters the writer's reconstruction carries, matching the
/// `pps_deblocking_filter_disabled_flag` and
/// `sample_adaptive_offset_enabled_flag` of the parameter sets and the
/// `slice_sao_*_flag` pair of the slice header the slice is emitted with.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LoopFilter {
    /// §8.7.2 only: `pps_deblocking_filter_disabled_flag == 0` with
    /// `sample_adaptive_offset_enabled_flag == 0`. Kept as the baseline SAO's
    /// gain is measured against.
    Deblock,
    /// §8.7.2 followed by §8.7.3 — what the writer emits at both operating
    /// points.
    DeblockSao,
    /// Both filters neutralized, as the writer emitted before deblocking
    /// landed. Kept as the baseline deblocking's gain is measured against.
    #[cfg(test)]
    Off,
}

impl LoopFilter {
    /// Whether §8.7.2 runs, and the PPS asks a decoder for it.
    fn deblocking(self) -> bool {
        matches!(self, LoopFilter::Deblock | LoopFilter::DeblockSao)
    }

    /// Whether §8.7.3 runs, and the SPS and slice header ask a decoder for it.
    fn sao(self) -> bool {
        matches!(self, LoopFilter::DeblockSao)
    }
}

/// One color component's geometry inside the picture being coded.
#[derive(Clone, Copy)]
struct Plane<'a, S = u8> {
    source: &'a [S],
    width: usize,
    height: usize,
}

/// Encode one frame as a self-contained IDR access unit whose
/// coding units carry quantized residual, and return it together with the
/// picture a conforming decoder reconstructs from it.
///
/// The sample type `S` sets the depth and chroma format: `u8` codes an 8-bit
/// 4:2:0 HEVC Main picture, `u16` a 10-bit Main 10 one, and a
/// [`crate::engine::encoder::sample::RextSample`] a Range Extensions one,
/// with the parameter sets to match.
///
/// `qp` is `SliceQpY`, in `-QpBdOffsetY..=51`: 0..=51 at 8 bits and -12..=51
/// at 10. At the bottom of that range the quantizer is at its finest
/// step and the reconstruction is close to — but, unlike the PCM writer's,
/// not identical to — the source.
///
/// # Errors
/// [`PcmEncodeError::BadDimensions`] when the dimensions are not nonzero
/// multiples of 16 or `qp` is out of range, and [`PcmEncodeError::PlaneSize`]
/// when a plane buffer has the wrong length.
pub fn encode_idr_residual_au<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
) -> Result<(Vec<u8>, ReconstructedPicture<S>), PcmEncodeError> {
    encode_idr_residual_au_at(y, cb, cr, width, height, qp, ModeSearch::Rdo)
}

/// [`encode_idr_residual_au`] at the rate-constrained operating point: the
/// intra decision minimizes the full `D + lambda * R`, residual bits included,
/// so the same QP buys fewer bits and slightly more distortion than the
/// fixed-QP writer above — a better trade at equal rate, and the one a bitrate
/// target needs.
///
/// This is the writer the public factory's target-bitrate operating point
/// codes every picture through, with `qp` chosen per picture by
/// [`crate::engine::encoder::ratecontrol`]. The fixed-QP configuration
/// stays on [`encode_idr_residual_au`]: a caller that names a QP is asking for
/// a picture, not a rate.
///
/// # Errors
/// As [`encode_idr_residual_au`].
pub fn encode_idr_residual_au_rate_constrained<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
) -> Result<(Vec<u8>, ReconstructedPicture<S>), PcmEncodeError> {
    encode_idr_residual_au_at(y, cb, cr, width, height, qp, ModeSearch::RateDistortion)
}

/// Encode one frame as a P picture predicted from `reference`,
/// and return the access unit (its one `TRAIL_R` slice NAL unit, since the
/// parameter sets travel with the IDR picture that opened the sequence)
/// together with the picture a conforming decoder reconstructs from it.
///
/// `reference` is the previous picture's reconstruction as a decoder holds it,
/// in-loop filters applied: what [`encode_idr_residual_au`] or this function
/// returned for it. `poc` is this picture's `PicOrderCntVal`, counted from the
/// IDR picture at 0, and the reference is always the picture at `poc - 1`.
/// Every coding unit chooses between skip, merge and AMVP inter prediction
/// over `PART_2Nx2N`, `PART_2NxN` and `PART_Nx2N`, and intra prediction, by
/// rate-distortion cost. [`encode_inter_residual_au`] codes P pictures with a
/// reference further back, and B pictures.
///
/// # Errors
/// As [`encode_idr_residual_au`], and [`PcmEncodeError::BadDimensions`] when
/// `reference` is not the same size as the frame or `poc` is not positive.
#[allow(clippy::too_many_arguments)]
pub fn encode_p_residual_au<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
    reference: &ReconstructedPicture<S>,
    poc: i32,
) -> Result<(Vec<u8>, ReconstructedPicture<S>), PcmEncodeError> {
    let prediction = Prediction::previous(reference, poc);
    encode_inter_residual_au(y, cb, cr, width, height, qp, false, poc, prediction)
}

/// [`encode_p_residual_au`] at the rate-constrained operating point, as
/// [`encode_idr_residual_au_rate_constrained`] is to
/// [`encode_idr_residual_au`].
///
/// # Errors
/// As [`encode_p_residual_au`].
#[allow(clippy::too_many_arguments)]
pub fn encode_p_residual_au_rate_constrained<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
    reference: &ReconstructedPicture<S>,
    poc: i32,
) -> Result<(Vec<u8>, ReconstructedPicture<S>), PcmEncodeError> {
    let prediction = Prediction::previous(reference, poc);
    encode_inter_residual_au(y, cb, cr, width, height, qp, true, poc, prediction)
}

/// A picture an inter picture predicts from: its reconstruction as a decoder
/// holds it, in-loop filters applied, and its `PicOrderCntVal`.
#[derive(Clone, Copy, Debug)]
pub struct ReferencePicture<'a, S = u8> {
    /// What [`encode_idr_residual_au`], [`encode_inter_residual_au`] or one of
    /// their siblings returned for the picture.
    pub picture: &'a ReconstructedPicture<S>,
    /// `PicOrderCntVal` of the picture, counted from its IDR picture at 0.
    pub poc: i32,
}

/// What an inter picture is predicted from.
#[derive(Clone, Copy, Debug)]
pub enum Prediction<'a, S = u8> {
    /// A P picture: list 0 holds one picture before it in output order.
    P(ReferencePicture<'a, S>),
    /// A B picture: list 0 holds `past`, before it in output order, and
    /// list 1 holds `future`, after it. The picture is coded as a sub-layer
    /// non-reference `TRAIL_N` picture: nothing may predict from it.
    B {
        /// `RefPicList0[ 0 ]`.
        past: ReferencePicture<'a, S>,
        /// `RefPicList1[ 0 ]`.
        future: ReferencePicture<'a, S>,
    },
}

impl<'a, S: Sample> Prediction<'a, S> {
    /// The P picture at `poc` predicted from the picture right before it.
    fn previous(reference: &'a ReconstructedPicture<S>, poc: i32) -> Self {
        Self::P(ReferencePicture {
            picture: reference,
            poc: poc - 1,
        })
    }
}

/// Encode one frame as an inter picture at `PicOrderCntVal`
/// `poc`, predicted as `prediction` says, and return its access unit (one
/// slice NAL unit: `TRAIL_R` for a P picture, `TRAIL_N` for a B picture)
/// with the picture a conforming decoder reconstructs from it.
///
/// The slice's short-term reference picture set names exactly the
/// references, so every picture a later picture predicts from has to be one
/// of them. That holds for the IDR-anchored structure this writer is used
/// in: each anchor (I or P) picture predicts from the anchor before it, and
/// the B pictures between two anchors, coded after the second, predict from
/// both. The IDR picture that opens such a stream has to be written by
/// [`encode_idr_residual_au_reordered`] with the most B pictures that sit
/// between two anchors, so its parameter sets size the decoded picture buffer
/// and the output reordering for them.
///
/// `rate_constrained` selects the operating point, as
/// [`encode_idr_residual_au_rate_constrained`] does.
///
/// # Errors
/// As [`encode_idr_residual_au`], and [`PcmEncodeError::BadDimensions`] when a
/// reference is not the same size as the frame, `poc` is not positive, a P
/// picture's reference does not precede it, or a B picture is not between
/// its references in output order.
#[allow(clippy::too_many_arguments)]
pub fn encode_inter_residual_au<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
    rate_constrained: bool,
    poc: i32,
    prediction: Prediction<'_, S>,
) -> Result<(Vec<u8>, ReconstructedPicture<S>), PcmEncodeError> {
    let search = if rate_constrained {
        ModeSearch::RateDistortion
    } else {
        ModeSearch::Rdo
    };
    encode_residual_au_at(
        y,
        cb,
        cr,
        width,
        height,
        qp,
        search,
        PictureKind::Inter { poc, prediction },
    )
}

/// [`encode_idr_residual_au`] (or, when `rate_constrained`, its
/// rate-constrained sibling) for a stream with up to `b_pictures` B pictures
/// between consecutive anchor pictures: the parameter sets declare the
/// output reordering (`sps_max_num_reorder_pics == b_pictures`) and decoded
/// picture buffer (`sps_max_dec_pic_buffering_minus1 == b_pictures + 1`)
/// those B pictures need. Zero is the stream of I and P pictures
/// [`encode_idr_residual_au`] opens.
///
/// # Errors
/// As [`encode_idr_residual_au`], and [`PcmEncodeError::BadDimensions`] when
/// `b_pictures` exceeds [`MAX_B_PICTURES`].
#[allow(clippy::too_many_arguments)]
pub fn encode_idr_residual_au_reordered<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
    rate_constrained: bool,
    b_pictures: u32,
) -> Result<(Vec<u8>, ReconstructedPicture<S>), PcmEncodeError> {
    let search = if rate_constrained {
        ModeSearch::RateDistortion
    } else {
        ModeSearch::Rdo
    };
    encode_residual_au_at(
        y,
        cb,
        cr,
        width,
        height,
        qp,
        search,
        PictureKind::Idr { b_pictures },
    )
}

/// The most B pictures [`encode_idr_residual_au_reordered`] sizes a stream
/// for: two references and the current picture plus the B pictures waiting
/// for output stay within the smallest `MaxDpbSize` (6) of §A.4.2.
pub const MAX_B_PICTURES: u32 = 3;

/// Which picture [`encode_residual_au_at`] codes.
#[derive(Clone, Copy)]
enum PictureKind<'a, S = u8> {
    /// An IDR picture opening a stream with up to `b_pictures` B pictures
    /// between anchors.
    Idr { b_pictures: u32 },
    /// An inter picture at `PicOrderCntVal` `poc`.
    Inter {
        poc: i32,
        prediction: Prediction<'a, S>,
    },
}

/// The `slice_type` of a slice the writer codes, by its §7.4.7.1 value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SliceType {
    B = 0,
    P = 1,
    I = 2,
}

impl SliceType {
    /// The slice type an inter picture with `refs` (or an I picture, with
    /// none) is coded as.
    fn of<S: Sample>(refs: Option<References<'_, S>>) -> Self {
        match refs {
            None => Self::I,
            Some(refs) if refs.is_b() => Self::B,
            Some(_) => Self::P,
        }
    }
}

/// The `PicOrderCntVal` modulus, `MaxPicOrderCntLsb`, of the SPS this writer
/// emits (`log2_max_pic_order_cnt_lsb_minus4 == 4`).
const MAX_POC_LSB: i32 = 256;

fn encode_idr_residual_au_at<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
    search: ModeSearch,
) -> Result<(Vec<u8>, ReconstructedPicture<S>), PcmEncodeError> {
    encode_residual_au_at(
        y,
        cb,
        cr,
        width,
        height,
        qp,
        search,
        PictureKind::Idr { b_pictures: 0 },
    )
}

/// The body every operating point shares: validate the request, run the coding
/// loop under `search`, and wrap an IDR slice in the parameter sets.
#[allow(clippy::too_many_arguments)]
fn encode_residual_au_at<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
    search: ModeSearch,
    picture: PictureKind<'_, S>,
) -> Result<(Vec<u8>, ReconstructedPicture<S>), PcmEncodeError> {
    let bad = PcmEncodeError::BadDimensions { width, height };
    if width == 0 || height == 0 || width % CTB != 0 || height % CTB != 0 {
        return Err(bad);
    }
    if !(S::MIN_QP..=MAX_QP).contains(&qp) {
        return Err(bad);
    }
    let check = |plane: &'static str, buf: &[S], expected: usize| {
        if buf.len() == expected {
            Ok(())
        } else {
            Err(PcmEncodeError::PlaneSize {
                plane,
                expected,
                got: buf.len(),
            })
        }
    };
    let (cw, ch) = S::chroma_dims(width, height);
    check("y", y, width * height)?;
    check("cb", cb, cw * ch)?;
    check("cr", cr, cw * ch)?;

    let filter = LoopFilter::DeblockSao;
    let b_pictures = match picture {
        PictureKind::Idr { b_pictures } => b_pictures,
        PictureKind::Inter { poc, prediction } => {
            let fits = |r: &ReferencePicture<'_, S>| {
                r.picture.width == width && r.picture.height == height && r.poc >= 0
            };
            let valid = poc > 0
                && match prediction {
                    Prediction::P(r) => fits(&r) && r.poc < poc,
                    Prediction::B { past, future } => {
                        let between = past.poc < poc && poc < future.poc;
                        between && fits(&past) && fits(&future)
                    }
                };
            if !valid {
                return Err(bad);
            }
            let (l0, l1, nal_type) = match prediction {
                Prediction::P(r) => (InterReference::new(r.picture, r.poc), None, 1), // TRAIL_R
                Prediction::B { past, future } => (
                    InterReference::new(past.picture, past.poc),
                    Some(InterReference::new(future.picture, future.poc)),
                    0, // TRAIL_N
                ),
            };
            let refs = match &l1 {
                None => References::p(poc, &l0),
                Some(l1) => References::b(poc, &l0, l1),
            };
            let (rbsp, recon, _modes) = write_residual_slice(
                y,
                cb,
                cr,
                width,
                height,
                qp,
                search,
                filter,
                Some((refs, poc.rem_euclid(MAX_POC_LSB))),
            );
            return Ok((annexb(&[nal_unit(nal_type, 0, 0, &rbsp)]), recon));
        }
    };
    if b_pictures > MAX_B_PICTURES {
        return Err(bad);
    }
    let (rbsp, recon, _modes) =
        write_idr_residual_slice(y, cb, cr, width, height, qp, search, filter);
    let level_idc = level_idc_for(width * height);
    // §C.5.2.2: the B pictures between two anchors are output before the
    // second, which is decoded first, so that many pictures can precede a
    // picture in decoding order and follow it in output order; and while the
    // last of them is decoded, both anchors and the B pictures still waiting
    // for output are held beside it.
    let (dpb_minus1, reorder) = (b_pictures + 1, b_pictures);
    let units = vec![
        nal_unit(
            32,
            0,
            0,
            &write_vps_cfg_at::<S>(level_idc, dpb_minus1, reorder),
        ), // VPS_NUT
        nal_unit(
            33,
            0,
            0,
            &write_sps_with_dpb_at::<S>(
                width,
                height,
                level_idc,
                filter.sao(),
                true,
                1,
                dpb_minus1,
                reorder,
            ),
        ), // SPS_NUT
        nal_unit(34, 0, 0, &write_pps(false, true, None)), // PPS_NUT
        nal_unit(20, 0, 0, &rbsp),                         // IDR_N_LP
    ];
    Ok((annexb(&units), recon))
}

/// One coding unit's committed decisions, as the decision pass leaves them for
/// the bitstream pass to code.
///
/// The two passes exist because §7.3.8.3 puts each CTB's SAO parameters at the
/// *head* of that CTB's slice data, while §8.7.1 only lets those parameters be
/// searched once the whole picture is coded and deblocked. Nothing a decision
/// depends on changes in between — §8.4.4.2.2 intra prediction reads the
/// unfiltered reconstruction, which the decision pass has already built — so
/// replaying the recorded decisions codes exactly the picture that was
/// searched, at the cost of carrying its levels rather than re-searching it.
struct CtbRecord {
    /// `IntraPredModeY`.
    mode: u8,
    /// The §8.4.2 `candModeList` the mode is signaled against.
    candidates: [u8; 3],
    /// `intra_chroma_pred_mode`, a Table 9-46 value.
    chroma_mode: u8,
    /// The transform blocks' quantized levels: luma, then Cb, then Cr, each
    /// chroma component's blocks concatenated in coding order.
    levels: [Vec<i32>; 3],
    /// `Some` when the coding unit is inter-predicted, in which case the
    /// intra fields above are unused.
    inter: Option<InterCu>,
}

/// The decision pass: search every coding unit, reconstruct it, and return
/// the committed decisions with the unfiltered reconstruction they built.
///
/// Split out of [`write_idr_residual_slice`] because it is also what a curve
/// point costs: [`curve_point`] runs it at a neighboring QP to measure the
/// slope the SAO decision is taken against, and the bitstream pass and the
/// in-loop filters are no part of that measurement.
#[allow(clippy::too_many_arguments)]
fn run_decision_pass<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
    search: ModeSearch,
    inter: Option<References<'_, S>>,
) -> (Vec<CtbRecord>, ReconstructedPicture<S>, Option<MotionField>) {
    let (cw, ch) = S::chroma_dims(width, height);
    let (cbw, cbh) = chroma_block::<S>();
    let mut recon = ReconstructedPicture {
        y: vec![S::default(); width * height],
        cb: vec![S::default(); cw * ch],
        cr: vec![S::default(); cw * ch],
        width,
        height,
    };

    // §8.6.1: the luma and Table 8-10 chroma `qP` derivations, with the PPS
    // and slice chroma QP offsets this writer emits (both 0).
    let qp_luma = luma_qp(qp, S::BIT_DEPTH);
    let qp_chroma = chroma_qp(qp, 0, S::BIT_DEPTH, S::CHROMA_FORMAT_IDC);

    let ctbs_x = width / CTB;
    let ctbs_y = height / CTB;
    let total = ctbs_x * ctbs_y;
    let src = SourcePlanes {
        y,
        cb,
        cr,
        width,
        height,
    };
    // An inter picture's motion state; `None` for an I picture.
    let mut motion = inter.map(InterPicture::new);

    // ---- the decision pass: search every coding unit and reconstruct it ----
    // `IntraPredModeY` of the coding unit coded immediately before this one,
    // which is the left neighbor whenever there is one — `INTRA_DC` when that
    // coding unit is inter, as §8.4.2 step 2 substitutes for a non-intra one.
    let mut left_mode = INTRA_DC;
    let mut records: Vec<CtbRecord> = Vec::with_capacity(total);
    for addr in 0..total {
        let x0 = (addr % ctbs_x) * CTB;
        let y0 = (addr / ctbs_x) * CTB;

        // §8.4.2 step 2: candIntraPredModeB is INTRA_DC for every coding unit
        // here, because one CU fills the CTB and so the above neighbor always
        // lies in the CTB row above. candIntraPredModeA is the left CU's mode,
        // reduced to INTRA_DC at the left picture edge where it is unavailable.
        let cand_a = if x0 > 0 { left_mode } else { INTRA_DC };
        let candidates = intra_luma_cand_mode_list(cand_a, INTRA_DC);

        // The mode search reads the same partially reconstructed neighbors
        // the block is then coded from, so the winning mode's prediction is
        // exactly the one the reconstruction below is built on.
        let luma_plane = Plane {
            source: y,
            width,
            height,
        };
        let (mode, luma_coded) = decide_luma_mode(
            luma_plane, &recon.y, x0, y0, qp, qp_luma, candidates, search,
        );

        let (cx, cy) = (x0 >> S::CHROMA_SHIFT_X, y0 >> S::CHROMA_SHIFT_Y);
        let chroma_planes = [
            (
                Plane {
                    source: cb,
                    width: cw,
                    height: ch,
                },
                TfComponent::Cb,
            ),
            (
                Plane {
                    source: cr,
                    width: cw,
                    height: ch,
                },
                TfComponent::Cr,
            ),
        ];
        let (chroma_mode, chroma_coded) = decide_chroma_mode(
            chroma_planes,
            [&recon.cb, &recon.cr],
            cx,
            cy,
            qp,
            qp_chroma,
            mode,
            search,
        );
        let [coded_cb, coded_cr] = chroma_coded;
        let mut blocks = [luma_coded, coded_cb, coded_cr];
        let mut inter_cu = None;

        if let Some(pic) = motion.as_mut() {
            // A P picture weighs the intra coding unit against the best inter
            // one under the full `D + lambda * R`, residual bins included at
            // both operating points: the residual is most of what separates
            // an intra block from a well-predicted inter one, so a comparison
            // without it would pick intra wherever its signaling is cheaper.
            let bins = 3 // cu_skip_flag, pred_mode_flag, part_mode
                + u64::from(intra_mode_bit_cost(mode, candidates))
                + u64::from(chroma_mode_bit_cost(chroma_mode))
                + 2 * chroma_tbs::<S>() as u64 // cbf_cb, cbf_cr
                + 1 // cbf_luma
                + coded_rate(&blocks);
            let intra_cost = blocks_sse(src, x0, y0, &blocks)
                .saturating_add(bins * u64::from(lambda_q8_at(qp, S::BIT_DEPTH)) / 256);
            let (inter_cost, cu, inter_blocks) =
                decide_inter_cu(pic, src, addr, x0, y0, qp, qp_luma, qp_chroma, search);
            if inter_cost < intra_cost {
                pic.commit_inter(addr, &cu, has_coded_levels(&inter_blocks[0].levels));
                blocks = inter_blocks;
                inter_cu = Some(cu);
            } else {
                pic.commit_intra(addr, has_coded_levels(&blocks[0].levels));
            }
        }
        left_mode = if inter_cu.is_some() { INTRA_DC } else { mode };

        let [coded_y, coded_cb, coded_cr] = blocks;
        write_back(&mut recon.y, width, x0, y0, CTB, CTB, &coded_y.samples);
        write_back(&mut recon.cb, cw, cx, cy, cbw, cbh, &coded_cb.samples);
        write_back(&mut recon.cr, cw, cx, cy, cbw, cbh, &coded_cr.samples);
        records.push(CtbRecord {
            mode,
            candidates,
            chroma_mode,
            levels: [coded_y.levels, coded_cb.levels, coded_cr.levels],
            inter: inter_cu,
        });
    }

    (records, recon, motion.map(|pic| pic.field))
}

/// The bins the three blocks' residual codes.
fn coded_rate<S: Sample>(blocks: &[CodedBlock<S>; 3]) -> u64 {
    blocks
        .iter()
        .enumerate()
        .map(|(i, block)| {
            let (log2, is_chroma) = if i == 0 {
                (CTB_LOG2, false)
            } else {
                (chroma_tb_log2::<S>(), true)
            };
            block
                .levels
                .chunks_exact(1 << (2 * log2))
                .map(|levels| residual_rate(ModeSearch::RateDistortion, levels, log2, is_chroma))
                .sum::<u64>()
        })
        .sum()
}

/// Squared error of one coding unit's three reconstructed blocks.
fn blocks_sse<S: Sample>(
    src: SourcePlanes<'_, S>,
    x0: usize,
    y0: usize,
    blocks: &[CodedBlock<S>; 3],
) -> u64 {
    let (cw, ch) = S::chroma_dims(src.width, src.height);
    let (cbw, cbh) = chroma_block::<S>();
    let (cx, cy) = (x0 >> S::CHROMA_SHIFT_X, y0 >> S::CHROMA_SHIFT_Y);
    let planes = [
        (src.y, src.width, src.height, x0, y0, (CTB, CTB)),
        (src.cb, cw, ch, cx, cy, (cbw, cbh)),
        (src.cr, cw, ch, cx, cy, (cbw, cbh)),
    ];
    planes
        .iter()
        .zip(blocks)
        .map(|(&(source, width, height, x, y, (w, h)), block)| {
            sum_squared_error(
                Plane {
                    source,
                    width,
                    height,
                },
                x,
                y,
                w,
                h,
                &block.samples,
            )
        })
        .sum()
}

/// Search one P-picture coding unit's inter codings and return the cheapest
/// under `D + lambda * R`, with the blocks it codes to.
///
/// The candidates are every distinct skip candidate, and for each of
/// `PART_2Nx2N`, `PART_2NxN` and `PART_Nx2N` the prediction units
/// [`inter::search_pu`] picks, coded both with their quantized residual and,
/// where §7.3.8.5 lets `rqt_root_cbf` say so, without any. The prediction
/// units of a partition are searched in order and each is stored in the
/// motion field before the next, so the second one's candidates are derived
/// from the first one's motion exactly as the decoder derives them.
///
/// Every candidate is priced with its residual's bins. What `search` decides
/// is whether a candidate may *drop* its residual — a skip CU, or
/// `rqt_root_cbf == 0` — when the quantizer would have kept some. At the
/// rate-constrained operating point it may, wherever the bits saved are worth
/// the distortion. At the fixed-QP one it may not, as the intra decision
/// never trades residual away there either: a caller naming a QP is asking
/// for the picture that QP gives, so inter prediction is allowed to make that
/// picture cheaper but not worse.
#[allow(clippy::too_many_arguments)]
fn decide_inter_cu<S: Sample>(
    pic: &mut InterPicture<'_, S>,
    src: SourcePlanes<'_, S>,
    addr: usize,
    x0: usize,
    y0: usize,
    qp: i32,
    qp_luma: u32,
    qp_chroma: u32,
    search: ModeSearch,
) -> (u64, InterCu, [CodedBlock<S>; 3]) {
    let lambda = u64::from(lambda_q8_at(qp, S::BIT_DEPTH));
    let lambda_satd = lambda_satd_q8_at(qp, S::BIT_DEPTH);
    let rd = |sse: u64, bins: u64| sse.saturating_add(bins * lambda / 256);
    let (cw, ch) = S::chroma_dims(src.width, src.height);
    let (cx, cy) = (x0 >> S::CHROMA_SHIFT_X, y0 >> S::CHROMA_SHIFT_Y);
    let (cbw, cbh) = chroma_block::<S>();
    let chroma_cbf_bins = 2 * chroma_tbs::<S>() as u64;
    let mut best: Option<(u64, InterCu, [CodedBlock<S>; 3])> = None;
    let mut consider = |cost: u64, cu: InterCu, blocks: [CodedBlock<S>; 3]| {
        if best.as_ref().is_none_or(|(c, ..)| cost < *c) {
            best = Some((cost, cu, blocks));
        }
    };
    let uncoded = |samples: Vec<S>| CodedBlock {
        levels: vec![0; samples.len()],
        samples,
    };
    let narrow = |v: &[i32]| v.iter().map(|&s| S::clip(s)).collect::<Vec<S>>();

    let plane_y = Plane {
        source: src.y,
        width: src.width,
        height: src.height,
    };
    let plane_c = |source| Plane {
        source,
        width: cw,
        height: ch,
    };
    // The quantizer's rounding offset follows the operating point rather than
    // the prediction: the inter deadzone (`transform::INTER_ROUND`, half the
    // intra one) is a rate-for-distortion trade, which the rate-constrained
    // point makes and the fixed-QP point, asking for the closest picture at
    // its QP, does not. The offset is the encoder's alone, and no block size
    // here takes the §8.6.4.2 DST, so the reconstruction is the decoder's
    // either way.
    let inter_mode = if search.charges_residual_rate() {
        PredMode::Inter
    } else {
        PredMode::Intra
    };
    let code = |pred_y: &[i32], pred_cb: &[i32], pred_cr: &[i32]| {
        [
            code_block(
                plane_y,
                x0,
                y0,
                CTB,
                qp_luma,
                TfComponent::Luma,
                pred_y,
                inter_mode,
            ),
            code_chroma_block(
                plane_c(src.cb),
                cx,
                cy,
                qp_chroma,
                TfComponent::Cb,
                pred_cb,
                inter_mode,
            ),
            code_chroma_block(
                plane_c(src.cr),
                cx,
                cy,
                qp_chroma,
                TfComponent::Cr,
                pred_cr,
                inter_mode,
            ),
        ]
    };
    let drops_residual = search.charges_residual_rate();

    // ---- 2Nx2N merge: skip when there is no residual, merge otherwise ----
    let is_b = pic.refs.is_b();
    let mut seen: Vec<PuMotion> = Vec::new();
    for idx in 0..inter::MAX_NUM_MERGE_CAND as u8 {
        let mv = pic.merge_candidate(addr, PartMode::Part2Nx2N, 0, idx);
        if seen.contains(&mv) {
            continue;
        }
        seen.push(mv);
        let pred = pic.refs.predict(x0, y0, CTB, CTB, mv);
        let coded = code(&pred.luma, &pred.cb, &pred.cr);
        let has_residual = coded.iter().any(|b| has_coded_levels(&b.levels));
        if has_residual {
            let cu = InterCu {
                skip: false,
                part_mode: PartMode::Part2Nx2N,
                pus: vec![PuSyntax::Merge(idx)],
                motion: vec![mv],
            };
            let cbf = coded.each_ref().map(|b| has_coded_levels(&b.levels));
            let bins = 3 // cu_skip_flag, pred_mode_flag, part_mode
                + u64::from(inter::pu_bins(PuSyntax::Merge(idx), is_b))
                + 1 // split_transform_flag
                + chroma_cbf_bins // cbf_cb, cbf_cr
                + u64::from(cbf[1] || cbf[2])
                + coded_rate(&coded);
            let cost = rd(blocks_sse(src, x0, y0, &coded), bins);
            consider(cost, cu, coded);
        }
        if has_residual && !drops_residual {
            continue;
        }
        let blocks = [
            uncoded(narrow(&pred.luma)),
            uncoded(narrow(&pred.cb)),
            uncoded(narrow(&pred.cr)),
        ];
        let bins = 1 + u64::from(inter::merge_idx_bins(idx));
        let cost = rd(blocks_sse(src, x0, y0, &blocks), bins);
        let cu = InterCu {
            skip: true,
            part_mode: PartMode::Part2Nx2N,
            pus: vec![PuSyntax::Merge(idx)],
            motion: vec![mv],
        };
        consider(cost, cu, blocks);
    }

    // ---- the searched partitions ----
    for part_mode in [PartMode::Part2Nx2N, PartMode::Part2NxN, PartMode::PartNx2N] {
        let rects = inter::partitions(x0, y0, part_mode);
        let mut pus = Vec::with_capacity(rects.len());
        let mut motion = Vec::with_capacity(rects.len());
        let mut pred_y = vec![0i32; CTB * CTB];
        let mut pred_cb = vec![0i32; cbw * cbh];
        let mut pred_cr = vec![0i32; cbw * cbh];
        for (part_idx, &rect) in rects.iter().enumerate() {
            let (syntax, mv) =
                inter::search_pu(pic, src.y, addr, part_mode, part_idx, rect, lambda_satd);
            pic.store_pu(rect, mv);
            pus.push(syntax);
            motion.push(mv);
            let pred = pic.refs.predict(rect.x, rect.y, rect.w, rect.h, mv);
            let (ox, oy) = (rect.x - x0, rect.y - y0);
            for row in 0..rect.h {
                let dst = (oy + row) * CTB + ox;
                pred_y[dst..dst + rect.w].copy_from_slice(&pred.luma[row * rect.w..][..rect.w]);
            }
            let (cwb, chb) = (rect.w >> S::CHROMA_SHIFT_X, rect.h >> S::CHROMA_SHIFT_Y);
            let (cox, coy) = (ox >> S::CHROMA_SHIFT_X, oy >> S::CHROMA_SHIFT_Y);
            for row in 0..chb {
                let dst = (coy + row) * cbw + cox;
                pred_cb[dst..dst + cwb].copy_from_slice(&pred.cb[row * cwb..][..cwb]);
                pred_cr[dst..dst + cwb].copy_from_slice(&pred.cr[row * cwb..][..cwb]);
            }
        }
        let cu = InterCu {
            skip: false,
            part_mode,
            pus,
            motion,
        };
        let header = 2 // cu_skip_flag, pred_mode_flag
            + u64::from(inter::part_mode_bins(part_mode))
            + cu.pus.iter().map(|&pu| u64::from(inter::pu_bins(pu, is_b))).sum::<u64>();

        // With the quantized residual.
        let blocks = code(&pred_y, &pred_cb, &pred_cr);
        let cbf = blocks.each_ref().map(|b| has_coded_levels(&b.levels));
        let has_residual = cbf.iter().any(|&c| c);
        if has_residual {
            let tree = u64::from(cu.codes_rqt_root_cbf())
                + 1 // split_transform_flag
                + chroma_cbf_bins // cbf_cb, cbf_cr
                + u64::from(cbf[1] || cbf[2]); // cbf_luma, inferred 1 otherwise
            let cost = rd(
                blocks_sse(src, x0, y0, &blocks),
                header + tree + coded_rate(&blocks),
            );
            consider(cost, cu.clone(), blocks);
        }
        // Without any residual, which `rqt_root_cbf == 0` signals — except for
        // a 2Nx2N merge, which infers it 1 and is the skip CU above instead.
        if cu.codes_rqt_root_cbf() && (drops_residual || !has_residual) {
            let blocks = [
                uncoded(narrow(&pred_y)),
                uncoded(narrow(&pred_cb)),
                uncoded(narrow(&pred_cr)),
            ];
            let cost = rd(blocks_sse(src, x0, y0, &blocks), header + 1);
            consider(cost, cu, blocks);
        }
    }
    best.expect("the skip candidates are never empty")
}

/// §7.3.6.1 + §7.3.8.1 — the picture's single I slice segment, every CTB one
/// residual-coded intra coding unit. Returns the slice RBSP, the picture
/// reconstructed alongside it, and the luma intra mode coded for each CTB in
/// coding order.
#[allow(clippy::too_many_arguments)]
fn write_idr_residual_slice<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
    search: ModeSearch,
    filter: LoopFilter,
) -> (Vec<u8>, ReconstructedPicture<S>, Vec<u8>) {
    write_residual_slice(y, cb, cr, width, height, qp, search, filter, None)
}

/// [`write_idr_residual_slice`] for any slice type: an I slice when `inter`
/// is `None`, and otherwise a P or B slice predicted from the references it
/// carries, with the picture's `slice_pic_order_cnt_lsb` beside them.
#[allow(clippy::too_many_arguments)]
fn write_residual_slice<S: Sample>(
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    qp: i32,
    search: ModeSearch,
    filter: LoopFilter,
    inter: Option<(References<'_, S>, i32)>,
) -> (Vec<u8>, ReconstructedPicture<S>, Vec<u8>) {
    let ctbs_x = width / CTB;
    let reference = inter.map(|(refs, _)| refs);
    let slice_type = SliceType::of(reference);
    let (records, mut recon, field) =
        run_decision_pass(y, cb, cr, width, height, qp, search, reference);

    // §8.7.1 — the in-loop filter stage, after the whole picture is coded.
    // Nothing above may read the filtered samples: every block predicted from
    // the unfiltered reconstruction, which is what §8.4.4.2.2 specifies.
    if filter.deblocking() {
        deblock_coded(&mut recon, qp, &records, field.as_ref());
    }
    // §8.7.3 runs behind §8.7.2 and returns the per-CTB parameters the slice
    // data below codes, so the decoder resolves the same grid this
    // reconstruction was filtered with.
    //
    // Then the slice-level half of the decision. Every CTB the search leaves
    // unfiltered still costs its `sao( )` structure — one merge flag, in the
    // best case — so a picture SAO finds nothing in pays for the search's
    // silence on every CTB of it. `slice_sao_luma_flag` /
    // `slice_sao_chroma_flag` are what make that optional: with both 0,
    // §7.3.8.3 codes nothing at all and the whole cost is the two header
    // bits. So the pass is kept only when the error it actually removed
    // clears the bits it actually costs, at what a bit is worth on this
    // picture's own rate-distortion curve; otherwise the reconstruction
    // reverts to the deblocked one and the slice says so.
    //
    // The slice data as it stands without SAO. If the decision keeps the
    // pass, the coded grid's own replaces it — either way what the decision
    // measured is what the access unit carries, byte for byte.
    let mut slice_data = code_slice_data::<S>(&records, None, qp, ctbs_x, slice_type);
    let mut sao_kept = false;
    if filter.sao() {
        let deblocked = recon.clone();
        let planes = SourcePlanes {
            y,
            cb,
            cr,
            width,
            height,
        };
        let base = CurvePoint {
            sse: picture_sse(&deblocked, y, cb, cr),
            bits: slice_data.len() as u64 * 8,
        };
        let (fine, coarse) =
            sao_curve_probe_with(planes, qp, search, filter.deblocking(), base, reference);
        // Further rungs of this picture's own curve, walked only where a
        // grid costs more than the one step the probe measured.
        let finer = |probe_qp| {
            Some(curve_point_with(
                planes,
                probe_qp,
                search,
                filter.deblocking(),
                reference,
            ))
        };
        // The price the search prices its candidates at, and then the same
        // price re-read at the rate the grid it produced actually spends.
        //
        // [`sao_search_lambda_q8`] is the curve's slope at the coded point,
        // which is the right price for a candidate and is read before there
        // is a grid to read anything else at. It is a *local* slope, though,
        // and a grid that spends more than the step the probe measured has
        // been bought outside the stretch of curve the slope describes: at
        // smooth 128x96 QP 21 the tangent is 0.27x the closed form, the
        // search spends 1.57 quantizer steps at it, and the curve is steeper
        // out there than at the anchor. So the price is re-read as what the
        // rate actually spent is worth per bit, and the search runs again
        // whenever that is dearer than what it charged. Only dearer: a
        // re-read that would let the search buy *more* is the same
        // extrapolation being trusted further out, which is what put the
        // point under the curve to begin with.
        let mut search_lambda = sao_search_lambda_q8(fine, coarse, qp);
        let (mut grid, mut gain, mut coded, mut sao_bits);
        loop {
            recon = deblocked.clone();
            grid = sao_reconstruction(
                &mut recon,
                planes,
                search_lambda.saturating_mul(1 << S::DISTORTION_SHIFT),
            );
            gain = base.sse.saturating_sub(picture_sse(&recon, y, cb, cr));
            // What the grid costs, read off the coded slice rather than
            // counted beside it: the same slice data with the `sao( )`
            // structures in front of each CTB, against the same slice data
            // without them.
            coded = code_slice_data::<S>(&records, Some(&grid), qp, ctbs_x, slice_type);
            sao_bits = (coded.len() as u64 * 8).saturating_sub(base.bits);
            let spent = sao_spent_lambda_q8(fine, coarse, qp, sao_bits, finer);
            if spent <= search_lambda {
                break;
            }
            search_lambda = spent;
        }
        if keeps_sao(gain, sao_bits, qp, fine, coarse, finer) {
            slice_data = coded;
            sao_kept = true;
        } else {
            recon = deblocked;
        }
    }

    // ---- the bitstream pass: code the recorded decisions ----
    let mut w = BitWriter::new();
    // ---- slice_segment_header() ----
    w.put_bit(1); // first_slice_segment_in_pic_flag
    if let Some((refs, poc_lsb)) = inter {
        // A TRAIL_R or TRAIL_N picture: not IRAP, so no
        // no_output_of_prior_pics_flag.
        w.ue(0); // slice_pic_parameter_set_id
        w.ue(slice_type as u32); // slice_type
        w.put_bits(poc_lsb as u32, 8); // slice_pic_order_cnt_lsb
        // The SPS carries no reference picture sets, so the slice codes its
        // own st_ref_pic_set( num_short_term_ref_pic_sets == 0 ), and with
        // stRpsIdx == 0 no inter_ref_pic_set_prediction_flag: the list-0
        // reference before this picture and, for a B picture, the list-1
        // reference after it, both used by this one. Nothing else is kept,
        // so every other picture is marked unused for reference.
        w.put_bit(0); // short_term_ref_pic_set_sps_flag
        w.ue(1); // num_negative_pics
        w.ue(u32::from(refs.is_b())); // num_positive_pics
        w.ue((refs.poc - refs.l0.poc() - 1) as u32); // delta_poc_s0_minus1
        w.put_bit(1); // used_by_curr_pic_s0_flag
        if let Some(l1) = refs.l1 {
            w.ue((l1.poc() - refs.poc - 1) as u32); // delta_poc_s1_minus1
            w.put_bit(1); // used_by_curr_pic_s1_flag
        }
    // long_term_ref_pics_present_flag and sps_temporal_mvp_enabled_flag
    // are both 0, so nothing follows until the SAO flags.
    } else {
        w.put_bit(0); // no_output_of_prior_pics_flag (IRAP NAL)
        w.ue(0); // slice_pic_parameter_set_id
        w.ue(2); // slice_type = I
    }
    if filter.sao() {
        // §7.3.6.1, present because the SPS carries
        // sample_adaptive_offset_enabled_flag == 1. Both passes are decided
        // together, so the pair is 1/1 when the picture kept SAO and 0/0 when
        // it did not — and 0/0 suppresses every CTB's sao( ) structure.
        let on = u8::from(sao_kept);
        w.put_bit(on); // slice_sao_luma_flag
        w.put_bit(on); // slice_sao_chroma_flag (ChromaArrayType != 0)
    }
    if slice_type != SliceType::I {
        // One active reference per list, the PPS default; no list
        // modification, cabac_init_flag, collocated or weighted-prediction
        // syntax is enabled by the parameter sets.
        w.put_bit(0); // num_ref_idx_active_override_flag
        if slice_type == SliceType::B {
            w.put_bit(0); // mvd_l1_zero_flag
        }
        w.ue(5 - inter::MAX_NUM_MERGE_CAND as u32); // five_minus_max_num_merge_cand
    }
    w.se(qp - 26); // slice_qp_delta over init_qp_minus26 == 0
    if filter.deblocking() || sao_kept {
        // §7.3.6.1: present because pps_loop_filter_across_slices_enabled_flag
        // is 1 and at least one in-loop filter runs on this slice. One slice
        // fills the picture, so the value only has to be legal, not
        // restrictive.
        w.put_bit(1); // slice_loop_filter_across_slices_enabled_flag
    }
    w.rbsp_trailing_bits(); // byte_alignment() before slice data

    let mut rbsp = w.finish();
    rbsp.extend_from_slice(&slice_data);
    let modes = records.iter().map(|record| record.mode).collect();
    (rbsp, recon, modes)
}

/// `cMax` of the Table 9-43 truncated-Rice `sao_offset_abs` binarization —
/// the same §7.4.9.3 bound [`estimate_sao`] clamps its offsets to, so the
/// writer can never be handed a magnitude the binarization cannot carry:
/// `( 1 << ( Min( bitDepth, 10 ) - 5 ) ) - 1`.
fn sao_offset_abs_cmax<S: Sample>() -> u32 {
    sao_offset_max(S::BIT_DEPTH) as u32
}

/// Which Table 9-48 context a context-coded §7.3.8.3 bin uses.
#[derive(Clone, Copy)]
enum SaoCtx {
    /// `sao_merge_left_flag` / `sao_merge_up_flag` (Table 9-5, one context).
    MergeFlag,
    /// `sao_type_idx_luma` / `sao_type_idx_chroma` bin 0 (Table 9-6, shared).
    TypeIdx,
}

/// The coder [`code_sao`] puts the bins it derives into.
///
/// There is only one: the §7.3.8.3 structure is walked for the bitstream, and
/// what it costs is read back off the coded slice by [`slice_data_bits`]
/// rather than counted alongside it, so a cost model and the writer have no
/// way to disagree in the first place.
struct SaoWriter<'a> {
    /// `cMax` of `sao_offset_abs` at the picture's bit depth.
    offset_cmax: u32,
    writer: &'a mut BitWriter,
    cabac: &'a mut CabacEncoder,
    contexts: &'a mut SliceContexts,
}

impl SaoWriter<'_> {
    /// One context-coded bin.
    fn ctx(&mut self, ctx: SaoCtx, bin: u8) {
        let model = match ctx {
            SaoCtx::MergeFlag => &mut self.contexts.sao_merge_flag[0],
            SaoCtx::TypeIdx => &mut self.contexts.sao_type_idx[0],
        };
        self.cabac.encode_decision(self.writer, model, bin);
    }

    /// One bypass bin.
    fn bypass(&mut self, bin: u8) {
        self.cabac.encode_bypass(self.writer, bin);
    }
}

/// §7.3.8.3 `sao( rx, ry )` for one CTB, derived from the resolved grid the
/// §8.7.3 pass filtered the reconstruction with.
///
/// A CTB whose resolved parameters are exactly its left (or above)
/// neighbor's codes one merge flag in place of the whole structure. Merging
/// is taken only on exact equality of all three components, so what a decoder
/// resolves out of the bitstream is the grid the encoder filtered with, CTB
/// for CTB — and that covers the common case of two neighboring CTBs which
/// both left SAO off, which is the whole of what an unfiltered CTB pays.
fn code_sao(sink: &mut SaoWriter<'_>, grid: &[ResolvedSao], addr: usize, ctbs_x: usize) {
    let (rx, ry) = (addr % ctbs_x, addr / ctbs_x);
    let here = grid[addr];
    // The §7.3.8.3 presence conditions: one slice and one tile fill the
    // picture, so a neighbor inside the picture is always a legal merge
    // source.
    let left = (rx > 0).then(|| grid[addr - 1]);
    let above = (ry > 0).then(|| grid[addr - ctbs_x]);
    let merge_left = left == Some(here);
    if left.is_some() {
        sink.ctx(SaoCtx::MergeFlag, u8::from(merge_left));
    }
    let merge_up = !merge_left && above == Some(here);
    if above.is_some() && !merge_left {
        sink.ctx(SaoCtx::MergeFlag, u8::from(merge_up));
    }
    if merge_left || merge_up {
        return;
    }

    for c_idx in 0..3 {
        let component = here.components[c_idx];
        if c_idx < 2 {
            // sao_type_idx_luma / sao_type_idx_chroma, Table 9-43 TR
            // (cMax 2): bin 0 context-coded, bin 1 bypass.
            let applied = u8::from(component.sao_type_idx != 0);
            sink.ctx(SaoCtx::TypeIdx, applied);
            if applied == 1 {
                sink.bypass(u8::from(component.sao_type_idx == 2));
            }
        } else {
            // §7.4.9.3 infers SaoTypeIdx[2] from cIdx 1, so the estimation is
            // not free to give Cr a type of its own.
            debug_assert_eq!(component.sao_type_idx, here.components[1].sao_type_idx);
        }
        if component.sao_type_idx == 0 {
            continue;
        }
        for offset in &component.offset_val[1..5] {
            code_sao_offset_abs(sink, offset.unsigned_abs());
        }
        if component.sao_type_idx == 1 {
            // Band offset: the sign of every nonzero offset, then the band.
            for offset in &component.offset_val[1..5] {
                if *offset != 0 {
                    sink.bypass(u8::from(*offset < 0));
                }
            }
            // sao_band_position, Table 9-43 FL (cMax 31): five bypass bins,
            // MSB first.
            for shift in (0..5).rev() {
                sink.bypass((component.band_position >> shift) & 1);
            }
        } else if c_idx < 2 {
            // sao_eo_class_luma / sao_eo_class_chroma, Table 9-43 FL
            // (cMax 3): two bypass bins, MSB first.
            for shift in (0..2).rev() {
                sink.bypass((component.eo_class >> shift) & 1);
            }
        } else {
            debug_assert_eq!(component.eo_class, here.components[1].eo_class);
        }
    }
}

/// `sao_offset_abs`, Table 9-43 TR with the depth's `cMax` (7 at 8 bits, 31
/// at 10) and `cRiceParam == 0` —
/// truncated unary, every bin bypass (Table 9-48).
fn code_sao_offset_abs(sink: &mut SaoWriter<'_>, value: u32) {
    let c_max = sink.offset_cmax;
    let value = value.min(c_max);
    for _ in 0..value {
        sink.bypass(1);
    }
    if value < c_max {
        sink.bypass(0);
    }
}

/// §7.3.8.5 + §7.3.8.8 + §7.3.8.11 — one CTB's coding unit, from the recorded
/// decisions the decision pass left for it.
///
/// Shared by the bitstream pass and by [`slice_data_bits`], so the rate a
/// decision is measured against is the rate the same coder would emit.
fn code_coding_unit<S: Sample>(
    w: &mut BitWriter,
    cabac: &mut CabacEncoder,
    ctxs: &mut SliceContexts,
    record: &CtbRecord,
) {
    // ---- coding_unit(): PART_2Nx2N, pcm_flag == 0 ----
    cabac.encode_decision(w, &mut ctxs.part_mode[0], 1);
    cabac.encode_terminate(w, 0); // pcm_flag = 0
    write_luma_intra_mode(w, cabac, ctxs, record.mode, record.candidates);

    // §9.3.3.8 / Table 9-46: value 4 (chroma derived from luma) is the
    // single context-coded 0 bin; 0..=3 is a 1 bin plus two FL bypass bins.
    if record.chroma_mode == CHROMA_MODE_DERIVED {
        cabac.encode_decision(w, &mut ctxs.intra_chroma_pred_mode[0], 0);
    } else {
        cabac.encode_decision(w, &mut ctxs.intra_chroma_pred_mode[0], 1);
        cabac.encode_bypass(w, (record.chroma_mode >> 1) & 1);
        cabac.encode_bypass(w, record.chroma_mode & 1);
    }

    // ---- transform_tree(): split_transform_flag is absent because
    // max_transform_hierarchy_depth_intra == 0, so MaxTrafoDepth == 0
    // and the flag is inferred 0 (one 16x16 luma TB, and per chroma
    // component one 8x8 block at 4:2:0, two at 4:2:2 and one 16x16 at
    // 4:4:4).
    let luma = &record.levels[0];

    // §7.3.8.8 order: each chroma block's cbf_cb, then each one's cbf_cr
    // (ctxInc = trafoDepth = 0), then cbf_luma (ctxInc = 1 at trafoDepth 0).
    write_chroma_cbfs::<S>(w, cabac, ctxs, &record.levels);
    let cbf_luma = u8::from(has_coded_levels(luma));
    cabac.encode_decision(w, &mut ctxs.cbf_luma[1], cbf_luma);

    write_transform_unit::<S>(w, cabac, ctxs, &record.levels);
}

/// §7.3.8.8 — the depth-0 `cbf_cb` flags of the coding unit's chroma blocks,
/// then its `cbf_cr` flags, all at `ctxInc == trafoDepth == 0`.
fn write_chroma_cbfs<S: Sample>(
    w: &mut BitWriter,
    cabac: &mut CabacEncoder,
    ctxs: &mut SliceContexts,
    levels: &[Vec<i32>; 3],
) {
    for chroma in &levels[1..] {
        for cbf in chroma_cbfs::<S>(chroma) {
            cabac.encode_decision(w, &mut ctxs.cbf_chroma[0], u8::from(cbf));
        }
    }
}

/// §7.3.8.5 — an inter coding unit's syntax after its `cu_skip_flag`: the
/// `merge_idx` of a skip CU, or `pred_mode_flag`, `part_mode`, the prediction
/// units and the transform tree.
fn code_inter_coding_unit<S: Sample>(
    w: &mut BitWriter,
    cabac: &mut CabacEncoder,
    ctxs: &mut SliceContexts,
    record: &CtbRecord,
    cu: &InterCu,
    is_b: bool,
) {
    if cu.skip {
        inter::write_prediction_unit(w, cabac, ctxs, cu.pus[0], true, is_b);
        return;
    }
    cabac.encode_decision(w, &mut ctxs.pred_mode_flag[0], 0); // MODE_INTER
    inter::write_inter_part_mode(w, cabac, ctxs, cu.part_mode);
    for &pu in &cu.pus {
        inter::write_prediction_unit(w, cabac, ctxs, pu, false, is_b);
    }
    let [luma, chroma_cb, chroma_cr] = &record.levels;
    let cbf_cb = has_coded_levels(chroma_cb);
    let cbf_cr = has_coded_levels(chroma_cr);
    let cbf_luma = has_coded_levels(luma);
    let rqt_root_cbf = cbf_luma || cbf_cb || cbf_cr;
    if cu.codes_rqt_root_cbf() {
        cabac.encode_decision(w, &mut ctxs.rqt_root_cbf[0], u8::from(rqt_root_cbf));
    } else {
        debug_assert!(rqt_root_cbf, "a 2Nx2N merge without residual is a skip CU");
    }
    if !rqt_root_cbf {
        return;
    }
    // ---- transform_tree(): max_transform_hierarchy_depth_inter == 1, so
    // split_transform_flag is coded at depth 0 (ctxInc 5 - log2TrafoSize)
    // and is 0: one 16x16 luma block and the unsplit chroma blocks.
    cabac.encode_decision(w, &mut ctxs.split_transform_flag[5 - CTB_LOG2 as usize], 0);
    write_chroma_cbfs::<S>(w, cabac, ctxs, &record.levels);
    // §7.3.8.8: an inter CU's depth-0 cbf_luma is coded only when a chroma
    // cbf is set — either 4:2:2 block's counts — and otherwise inferred 1:
    // rqt_root_cbf already said so.
    if cbf_cb || cbf_cr {
        cabac.encode_decision(w, &mut ctxs.cbf_luma[1], u8::from(cbf_luma));
    } else {
        debug_assert!(cbf_luma);
    }
    write_transform_unit::<S>(w, cabac, ctxs, &record.levels);
}

/// §7.3.8.10 — one transform unit's coded blocks: luma, then each Cb block,
/// then each Cr block (the upper 4:2:2 block before the lower one).
fn write_transform_unit<S: Sample>(
    w: &mut BitWriter,
    cabac: &mut CabacEncoder,
    ctxs: &mut SliceContexts,
    levels: &[Vec<i32>; 3],
) {
    let [luma, chroma_cb, chroma_cr] = levels;
    let log2_c = chroma_tb_log2::<S>();
    let chroma = chroma_cb
        .chunks_exact(1 << (2 * log2_c))
        .chain(chroma_cr.chunks_exact(1 << (2 * log2_c)))
        .map(|levels| (levels, log2_c, true));
    let blocks = std::iter::once((luma.as_slice(), CTB_LOG2, false)).chain(chroma);
    for (levels, log2, is_chroma) in blocks {
        if !has_coded_levels(levels) {
            continue;
        }
        write_residual_coding(
            &mut EngineResidualBinSink {
                writer: w,
                cabac,
                contexts: &mut ctxs.residual,
            },
            &ResidualWriteParams {
                log2_trafo_size: log2,
                is_chroma,
                // §7.4.9.11: the mode-dependent scans need
                // log2TrafoSize == 2 (or 3 for luma / 4:4:4), so every
                // block size here (16 luma; 8, or 16 at 4:4:4, chroma)
                // takes the up-right diagonal scan.
                scan_idx: ScanIdx::Diagonal,
            },
            levels,
        );
    }
}

/// §7.3.8.1 `slice_segment_data( )`: every recorded coding unit, each
/// optionally behind the §7.3.8.3 `sao( )` structure of its CTB.
///
/// The slice header ends on `byte_alignment( )` and §9.3.2.2 initializes the
/// CABAC engine from `SliceQpY` and the init type alone, so this stands on
/// its own: what it returns is appended to the header verbatim. It is also
/// what every rate in the SAO decision is measured on — the two curve points
/// [`calibrated_sao_lambda_q8`] interpolates between, and the grid's own cost
/// as the difference between coding it and not — so all of them are the
/// arithmetic coder's own output rather than a bin count standing in for it.
/// A bin count would suit neither: the residual's bins are context-coded and
/// far cheaper than a bit each, while the `sao( )` structure's are nearly all
/// bypass, so a slope measured in bins and spent in bins compares two
/// different currencies.
fn code_slice_data<S: Sample>(
    records: &[CtbRecord],
    sao: Option<&[ResolvedSao]>,
    qp: i32,
    ctbs_x: usize,
    slice_type: SliceType,
) -> Vec<u8> {
    let mut w = BitWriter::new();
    let inter_slice = slice_type != SliceType::I;
    let is_b = slice_type == SliceType::B;
    let slice_type = slice_type as u8;
    let mut ctxs = SliceContexts::init(init_type(slice_type, false), qp);
    let mut cabac = CabacEncoder::new();
    for (addr, record) in records.iter().enumerate() {
        if let Some(grid) = sao {
            code_sao(
                &mut SaoWriter {
                    offset_cmax: sao_offset_abs_cmax::<S>(),
                    writer: &mut w,
                    cabac: &mut cabac,
                    contexts: &mut ctxs,
                },
                grid,
                addr,
                ctbs_x,
            );
        }
        if inter_slice {
            // §9.3.4.2.2: cu_skip_flag's ctxInc counts the available left and
            // above coding units that are skipped. One slice and no tiles, so
            // a neighbor is available whenever it is inside the picture.
            let skipped = |a: usize| records[a].inter.as_ref().is_some_and(|cu| cu.skip);
            let left = addr % ctbs_x > 0 && skipped(addr - 1);
            let above = addr >= ctbs_x && skipped(addr - ctbs_x);
            let inc = usize::from(left) + usize::from(above);
            let skip = record.inter.as_ref().is_some_and(|cu| cu.skip);
            cabac.encode_decision(&mut w, &mut ctxs.cu_skip_flag[inc], u8::from(skip));
            if let Some(cu) = &record.inter {
                code_inter_coding_unit::<S>(&mut w, &mut cabac, &mut ctxs, record, cu, is_b);
            } else {
                cabac.encode_decision(&mut w, &mut ctxs.pred_mode_flag[0], 1); // MODE_INTRA
                code_coding_unit::<S>(&mut w, &mut cabac, &mut ctxs, record);
            }
        } else {
            code_coding_unit::<S>(&mut w, &mut cabac, &mut ctxs, record);
        }
        cabac.encode_terminate(&mut w, u8::from(addr == records.len() - 1));
    }
    w.align_zero();
    w.finish()
}

/// One point on this picture's own rate-distortion curve: the whole-picture
/// squared error of the deblocked reconstruction, and the bins the slice's
/// coding units cost, both at one QP.
#[derive(Clone, Copy)]
struct CurvePoint {
    /// Whole-picture SSE over all three planes, after §8.7.2 and before
    /// §8.7.3 — the distortion the SAO decision is about to move.
    sse: u64,
    /// What the slice's coding units cost the CABAC coder, SAO syntax
    /// excluded — [`slice_data_bits`] at this point's own QP, so two points'
    /// rates are subtractable.
    bits: u64,
}

/// The curve point this writer lands on at `qp`: run the decision pass, run
/// the in-loop filter the base point carries, and measure both coordinates.
///
/// This is the probe [`calibrated_sao_lambda_q8`] takes its slope against. It
/// is the decision pass and the deblocking filter only — no bitstream pass
/// and no §8.7.3 — so it is not a second encode of the picture, and the
/// recursion a probe of a probe would be cannot arise.
fn curve_point<S: Sample>(
    src: SourcePlanes<'_, S>,
    qp: i32,
    search: ModeSearch,
    deblocking: bool,
) -> CurvePoint {
    curve_point_with(src, qp, search, deblocking, None)
}

/// [`curve_point`] for either slice type, as [`write_residual_slice`] takes
/// it: a P picture's curve is measured on P pictures.
fn curve_point_with<S: Sample>(
    src: SourcePlanes<'_, S>,
    qp: i32,
    search: ModeSearch,
    deblocking: bool,
    inter: Option<References<'_, S>>,
) -> CurvePoint {
    let (records, mut recon, field) = run_decision_pass(
        src.y, src.cb, src.cr, src.width, src.height, qp, search, inter,
    );
    if deblocking {
        deblock_coded(&mut recon, qp, &records, field.as_ref());
    }
    CurvePoint {
        sse: picture_sse(&recon, src.y, src.cb, src.cr),
        bits: code_slice_data::<S>(&records, None, qp, src.width / CTB, SliceType::of(inter)).len()
            as u64
            * 8,
    }
}

/// §8.7.2 over a finished reconstruction: the intra-only filter for an I
/// picture, and for a P picture the same driver over the picture's motion
/// field and each coding unit's partitioning, so prediction-block edges and
/// the §8.7.2.4 motion boundary strengths are what the decoder derives.
fn deblock_coded<S: Sample>(
    recon: &mut ReconstructedPicture<S>,
    qp: i32,
    records: &[CtbRecord],
    field: Option<&MotionField>,
) {
    match field {
        None => deblock_reconstruction(recon, qp),
        Some(field) => {
            let part_modes: Vec<PartMode> = records
                .iter()
                .map(|r| {
                    r.inter
                        .as_ref()
                        .map_or(PartMode::Part2Nx2N, |cu| cu.part_mode)
                })
                .collect();
            deblock_reconstruction_with_motion(recon, qp, field, &part_modes);
        }
    }
}

/// The slice-level half of the SAO decision: whether a grid that removed
/// `gain` of squared error is worth the `sao_bits` it would be coded with.
///
/// ## What is being decided
///
/// Not `D + lambda * R` against a price, whatever the shape of the arithmetic
/// suggests. The decision is a comparison of two rate-distortion points at
/// the *same* rate: SAO removed `gain` for `sao_bits`, and
/// [`sao_threshold_sse`] says what those same bits would have removed spent
/// on a finer quantizer instead, read off this picture's own curve through
/// the two points `probe` measures. SAO is kept when it is the better of the
/// two, which is exactly the property
/// `every_accepted_sao_point_sits_on_the_writers_own_curve` measures.
///
/// It is stated as a threshold in squared error rather than as a multiplier
/// on the rate because only the threshold form is monotone. The multiplier
/// [`calibrated_sao_lambda_q8`] returns is the threshold divided by the rate
/// being judged, and the threshold is concave, so the multiplier falls as the
/// rate rises and a smaller grid appears to be charged a higher price per
/// bit. #287 read that as the rule not being monotone in the grid: at noise
/// 64x48 QP 12 a full grid gaining 75 for 104 bits was declined at a
/// threshold of 77, while the subset grid gaining 54 for 72 bits was accepted
/// at a threshold of about 54.
///
/// It is not. Those two decisions are consistent, and the threshold form is
/// what makes that visible: the extra 32 bits raised the threshold by 23 and
/// bought 21, so the extra components did *not* pay for themselves against
/// the curve — they paid only against the constant multiplier the per-CTB
/// search prices them with, which is a different instrument measuring a
/// different trade. What a superset grid has to beat is the curve's marginal
/// distortion at the rate being judged, not its average out to that rate, and
/// a superset whose extra components clear that margin is accepted wherever
/// its subset is, because [`sao_threshold_sse`] is nondecreasing in
/// `sao_bits`. `the_slice_level_threshold_is_monotone_in_the_grid_it_judges`
/// asserts that, and it is the only monotonicity the rule can have: the two
/// grids sit at different rates, so no rule that compares a picture against
/// its own curve can accept both a grid and a costlier one that buys less per
/// bit than the curve does there.
///
/// ## What the rule cannot decide
///
/// Monotone is not the same as precise, and the rule is only the first. The
/// comparison is between one measured quantity and one extrapolated one, and
/// [`SAO_ACCEPTANCE_RESOLUTION_NUM`] is how far the extrapolated one is
/// measured to be wrong: tens of percent of the distortion it predicts, which
/// is wider than every margin this writer's operating points are decided on.
/// So the rule is left to decide them - a tolerance wide enough to refuse the
/// decisions #287 found sitting under the curve refuses the wins beside them
/// too - and none is applied.
///
/// What #400 established is that the failures it was blamed for were not
/// resolution at all. A rule reading its two points *inside* the interval
/// they measure is a measurement; one reading them outside it is a
/// prediction, and that is where the grids landing under the curve were being
/// decided. [`bracketed_reachable_sse`] keeps the read inside the interval by
/// walking `finer` rungs of the same ladder until the rate being judged is
/// bracketed, which is why this takes a `finer` callback rather than two
/// points alone.
///
/// ## What the band settles without reading the curve
///
/// The threshold is never outside the band [`SAO_LAMBDA_BAND`] draws either
/// side of the closed-form line, so a gain clearing the band's coarse end
/// already clears whatever the curve would have returned, and one that misses
/// its fine end already misses it. Over the QP 12-51 sweep on the two test
/// pictures that settles half the pictures on the band alone, where SAO
/// either found nothing the quantizer had left behind or found far more than
/// a step of it recovers.
fn keeps_sao(
    gain: u64,
    sao_bits: u64,
    qp: i32,
    fine: CurvePoint,
    coarse: CurvePoint,
    finer: impl FnMut(i32) -> Option<CurvePoint>,
) -> bool {
    if sao_bits == 0 {
        return gain > 0;
    }
    // The band's two ends bound the threshold, so they settle every decision
    // that falls outside them without the probe. They are compared against
    // bare, without the precision margin: what the margin is about is the
    // extrapolation, and neither end of the band is extrapolated.
    let clears = |lambda: u64| gain > sao_bits.saturating_mul(lambda) / 256;
    let fixed = u64::from(lambda_q8(qp));
    if clears(fixed.saturating_mul(SAO_LAMBDA_BAND)) {
        return true;
    }
    if !clears((fixed / SAO_LAMBDA_BAND).max(1)) {
        return false;
    }
    gain as f64 > sao_threshold_sse(fine, coarse, qp, sao_bits, finer)
}

/// The price the per-CTB SAO search prices its candidates at: what one more
/// bit of *this picture's* rate is worth at the point the writer coded it.
///
/// # Why not the closed form
///
/// `lambda_q8` is the right instrument for choosing between two codings of
/// one CTB at one QP, where the picture cancels out of the comparison, and
/// that is what choosing an edge class or a band position is. It is the wrong
/// one for §7.3.8.3's merge, which is not a choice between two codings of a
/// CTB at all: taking a neighbor's parameters gives up distortion to spend
/// fewer bits on the *slice*, which is the same trade [`keeps_sao`] makes and
/// the one #287 measured the closed form wrong for by 0.4x to 2.5x. Priced at
/// the closed form the search takes merges that cost #274's operating points
/// a tenth of a dB apiece for a few bytes the picture's own curve says are
/// not worth that.
///
/// # Why the tangent rather than [`calibrated_sao_lambda_q8`]
///
/// The slice-level rule prices a *total*: it asks what `sao_bits` of curve
/// are worth all together, so it interpolates out to that rate and takes the
/// average. The search prices a *candidate*, one CTB's worth of syntax at a
/// time, and the quantity for that is the curve's slope at the coded point —
/// the tangent [`reachable_sse`] leaves at `sao_bits = 0`:
///
/// ```text
/// d reachable / d bits |_0  =  sse * ln( 1 / sse_ratio )
///                             / ( bits * ln( rate_ratio ) )
/// ```
///
/// Reading the average instead needs a rate to read it at, and the only rate
/// available before the search is the search's own answer, which makes the
/// price chase the grid it is meant to judge: measured, a picture whose
/// structure search finds nothing is read at the rate of an all-off grid —
/// 13 bins over 12 CTBs — where the average is clamped to the trust band's
/// fine end, and the search then buys SAO at a quarter of the closed form and
/// lands 0.015 dB under the curve. The tangent needs no rate and has none of
/// that; it is the same two points read where they are anchored.
///
/// Clamped to [`SAO_LAMBDA_BAND`] either way, and falling back to the closed
/// form where the two points describe no curve, exactly as
/// [`calibrated_sao_lambda_q8`] does.
fn sao_search_lambda_q8(fine: CurvePoint, coarse: CurvePoint, qp: i32) -> u32 {
    let fixed = lambda_q8(qp);
    // The coded point is `coarse` at every QP but 0, where there is no finer
    // point to probe and the writer's own point is `fine` instead.
    let (coded, other) = if qp > 0 {
        (coarse, fine)
    } else {
        (fine, coarse)
    };
    if coded.sse == 0 || coded.bits == 0 || other.sse == 0 {
        return fixed;
    }
    let rate_ratio = other.bits as f64 / coded.bits as f64;
    let sse_ratio = other.sse as f64 / coded.sse as f64;
    if (rate_ratio - 1.0).abs() < 1e-9 || (sse_ratio - 1.0).abs() < 1e-9 {
        return fixed;
    }
    if (rate_ratio > 1.0) != (sse_ratio < 1.0) {
        return fixed;
    }
    let slope = coded.sse as f64 * (1.0 / sse_ratio).ln() / (coded.bits as f64 * rate_ratio.ln());
    if !slope.is_finite() || slope <= 0.0 {
        return fixed;
    }
    let fixed = u64::from(fixed);
    let measured = (slope * 256.0).round() as u64;
    measured.clamp((fixed / SAO_LAMBDA_BAND).max(1), fixed * SAO_LAMBDA_BAND) as u32
}

/// What the rate a grid actually spends is worth per bit on this picture's
/// own curve, in the Q8 units [`lambda_q8`] returns.
///
/// The same quantity [`sao_threshold_sse`] decides on, divided by the rate it
/// was read at, and clamped to the same [`SAO_LAMBDA_BAND`] every other price
/// here is. This is what [`sao_search_lambda_q8`]'s tangent is checked
/// against once there is a grid to check it at.
fn sao_spent_lambda_q8(
    fine: CurvePoint,
    coarse: CurvePoint,
    qp: i32,
    sao_bits: u64,
    finer: impl FnMut(i32) -> Option<CurvePoint>,
) -> u32 {
    let fixed = u64::from(lambda_q8(qp));
    if sao_bits == 0 {
        return fixed as u32;
    }
    let threshold = sao_threshold_sse(fine, coarse, qp, sao_bits, finer);
    let measured = (threshold * 256.0 / sao_bits as f64).round().max(0.0) as u64;
    measured.clamp((fixed / SAO_LAMBDA_BAND).max(1), fixed * SAO_LAMBDA_BAND) as u32
}

/// The two points of this picture's own curve the SAO decisions are taken
/// against: the writer's own coded point and [`curve_point`] one QP away.
fn sao_curve_probe<S: Sample>(
    planes: SourcePlanes<'_, S>,
    qp: i32,
    search: ModeSearch,
    deblocking: bool,
    base: CurvePoint,
) -> (CurvePoint, CurvePoint) {
    sao_curve_probe_with(planes, qp, search, deblocking, base, None)
}

/// [`sao_curve_probe`] for either slice type.
fn sao_curve_probe_with<S: Sample>(
    planes: SourcePlanes<'_, S>,
    qp: i32,
    search: ModeSearch,
    deblocking: bool,
    base: CurvePoint,
    inter: Option<References<'_, S>>,
) -> (CurvePoint, CurvePoint) {
    let point = |probe_qp| curve_point_with(planes, probe_qp, search, deblocking, inter);
    if qp > 0 {
        (point(qp - 1), base)
    } else {
        (base, point(qp + 1))
    }
}

/// The multiplier the slice-level SAO decision trades distortion against rate
/// with, in the Q8 units [`lambda_q8`] returns: what `sao_bits` more of this
/// picture's own rate-distortion curve is worth, per bit.
///
/// `lambda_q8` is `0.57 * 2 ^ ( ( QP - 12 ) / 3 )`, a closed-form function of
/// the quantizer alone. That is the right instrument for choosing between two
/// codings of the same block at the same QP, where the picture cancels out of
/// the comparison. It is the wrong one here, because this decision is not
/// between two codings of a block but between spending bits on SAO and
/// spending the same bits on a finer quantizer — and what those bits buy that
/// way is a property of the content, not of the QP. Over the QP 12-51 sweep
/// on the two test pictures the closed-form value misses the picture's own
/// slope by 0.4x to 2.5x, in neither direction consistently, which is how
/// #268's decision came to accept two points that sat below the curve.
///
/// So it is read off the curve. `fine` and `coarse` are two points on it —
/// the writer's own coded point and [`curve_point`] one QP away — and the
/// curve between them is taken as a straight line in log-rate against
/// log-distortion, which is the interpolation the acceptance measurement uses
/// and is very nearly straight over a single quantizer step. The distortion
/// that line reaches `sao_bits` above the coded point is what SAO has to
/// beat; what this returns is the per-bit form of it, so the caller's test
/// stays the `D + lambda * R` one.
///
/// Interpolating rather than taking the secant's own slope is what makes the
/// difference: SAO's rate is a fraction of a quantizer step's, the secant is
/// the average slope over the whole step, and a curve this convex is steeper
/// than its average at the near end. Charging SAO the average leaves points
/// just under the curve — measured, four of them over the sweep, the worst
/// 0.08 dB below.
fn calibrated_sao_lambda_q8(fine: CurvePoint, coarse: CurvePoint, qp: i32, sao_bits: u64) -> u32 {
    let fixed = lambda_q8(qp);
    let Some(reachable) = reachable_sse(fine, coarse, qp, sao_bits) else {
        return fixed;
    };
    let fixed = u64::from(fixed);
    let measured = (reachable * 256.0 / sao_bits as f64).round().max(0.0) as u64;
    measured.clamp((fixed / SAO_LAMBDA_BAND).max(1), fixed * SAO_LAMBDA_BAND) as u32
}

/// The squared error this picture's own rate-distortion curve reaches
/// `sao_bits` above the coded point — what those bits would remove if they
/// were spent on a finer quantizer instead of on SAO.
///
/// This is the quantity the slice-level decision is actually about, and
/// [`sao_threshold_sse`] is the decision. `fine` and `coarse` are the two
/// measured points; the curve between them is taken as a straight line in
/// log-rate against log-distortion, which is very nearly straight over a
/// single quantizer step and is the same interpolation
/// [`super::tests::sao_curve_offsets`] measures the accepted points against.
///
/// Returns `None` where the two points describe no curve — the same rate, the
/// same distortion, both moving the same way, or an empty slice — leaving the
/// caller to fall back to the closed form.
fn reachable_sse(fine: CurvePoint, coarse: CurvePoint, qp: i32, sao_bits: u64) -> Option<f64> {
    // The coded point is `coarse` at every QP but 0, where there is no finer
    // point to probe and the writer's own point is `fine` instead. Either way
    // the interpolation runs from the coded point towards the other one.
    let (coded, other) = if qp > 0 {
        (coarse, fine)
    } else {
        (fine, coarse)
    };
    if coded.sse == 0 || coded.bits == 0 || other.sse == 0 || sao_bits == 0 {
        return None;
    }
    let rate_ratio = other.bits as f64 / coded.bits as f64;
    let sse_ratio = other.sse as f64 / coded.sse as f64;
    // A probe that coded the same bits as the writer, or that did not move
    // the reconstruction the way a quantizer step must, describes no curve.
    if (rate_ratio - 1.0).abs() < 1e-9 || (sse_ratio - 1.0).abs() < 1e-9 {
        return None;
    }
    if (rate_ratio > 1.0) != (sse_ratio < 1.0) {
        return None;
    }
    let t = (1.0 + sao_bits as f64 / coded.bits as f64).ln() / rate_ratio.ln();
    let reachable = coded.sse as f64 * (1.0 - sse_ratio.powf(t));
    (reachable.is_finite() && reachable > 0.0).then_some(reachable)
}

/// What the slice-level acceptance model can resolve, as a fraction of the
/// distortion [`reachable_sse`] predicts, and the reason the writer does not
/// chase the margins it decides these operating points on.
///
/// The acceptance test compares two estimates of the same quantity: the
/// squared error SAO removed, measured exactly, against the squared error a
/// finer quantizer would remove, *extrapolated* from a two-point probe.
/// Only the first is measured. `measure_sao_acceptance_precision` quantifies
/// the second by holding a rung of the ladder
/// [`super::tests::sao_curve_offsets`] interpolates out and predicting it from
/// its neighbors, and the answer is that the extrapolation is wrong by tens
/// of percent of the distortion it predicts: worst 50% on noise 128x96, 20%
/// on both smooth pictures, and 196% on noise 64x48, where one quantizer step
/// is only tens of bits wide and byte rounding is most of the step. In the
/// currency the invariant is stated in that is 0.006 dB to 0.34 dB, and it is
/// an *upper* bound on the shipped model's error twice over - the chord spans
/// two quantizer steps where the shipped one spans one, and it is read a whole
/// step from its anchor where SAO spends a fraction of one.
///
/// What that measurement settles is not a tolerance to apply but a question
/// to stop asking. #287 found the writer accepting a slice at noise 128x96
/// QP 32 by 0.25% of its own gain that
/// `every_accepted_sao_point_sits_on_the_writers_own_curve` then measured
/// 0.003 dB *below* the curve, and it reads as a decision that wants a
/// tolerance around it. It cannot have one that helps. The model's resolution
/// at that picture and QP is 0.13 dB, which is forty times the 0.003 dB
/// failure - and also larger than the 0.100 dB win the same rule buys at
/// noise 64x48 QP 12, which a margin wide enough to decline the failure
/// declines as well. Measured rather than assumed, every operating point this
/// writer has, win and failure alike, sits inside the acceptance model's own
/// resolution, so no threshold on that model separates them and none is
/// applied. `the_acceptance_model_cannot_resolve_the_margins_it_decides_on`
/// holds this, and no threshold on the model stands in its place: what
/// #400 found under the curve was the model being read outside the interval
/// its two points measure, which [`bracketed_reachable_sse`] repairs without
/// asking the model for precision it does not have.
const SAO_ACCEPTANCE_RESOLUTION_NUM: u64 = 3;
/// Denominator of [`SAO_ACCEPTANCE_RESOLUTION_NUM`] — 3/5 is 60%, the round
/// figure above the worst 50.5% the full-picture measurement reached. Held by
/// `the_acceptance_model_cannot_resolve_the_margins_it_decides_on` rather
/// than read by the decision, which is the whole point of it.
const SAO_ACCEPTANCE_RESOLUTION_DEN: u64 = 5;

/// The squared error the slice-level SAO decision has to beat, in the picture
/// SSE units `gain` is measured in.
///
/// This is [`reachable_sse`] clamped to the same trust band
/// [`calibrated_sao_lambda_q8`] clamps the per-bit form to, expressed as the
/// two rate lines the band's ends draw rather than as multipliers. Stating it
/// this way is what makes it a threshold rather than a price: `reachable_sse`
/// is increasing in `sao_bits` and both lines are increasing in `sao_bits`,
/// so a clamp between them is increasing too, and a grid can only ever be
/// asked for more distortion by asking for more bits.
///
/// The per-bit form is not, and cannot be. The curve is convex, so the
/// distortion reachable by `sao_bits` grows slower than `sao_bits` does, and
/// dividing an increasing concave threshold by the rate gives a *decreasing*
/// price — which is the sense in which a smaller grid is "charged more per
/// bit". That is what a concave threshold looks like in per-bit units and not
/// a defect in it; see [`keeps_sao`] for what it does and does not imply
/// about supersets.
fn sao_threshold_sse(
    fine: CurvePoint,
    coarse: CurvePoint,
    qp: i32,
    sao_bits: u64,
    finer: impl FnMut(i32) -> Option<CurvePoint>,
) -> f64 {
    let fixed = u64::from(lambda_q8(qp));
    let line = |lambda: u64| (sao_bits.saturating_mul(lambda) / 256) as f64;
    let (lo, hi) = (
        line((fixed / SAO_LAMBDA_BAND).max(1)),
        line(fixed.saturating_mul(SAO_LAMBDA_BAND)),
    );
    let b = bracketed_reachable_sse(fine, coarse, qp, sao_bits, finer);
    b.or_else(|| reachable_sse(fine, coarse, qp, sao_bits))
        .unwrap_or_else(|| line(fixed))
        .clamp(lo, hi)
}

/// [`reachable_sse`], read between the two rungs of this picture's curve that
/// actually bracket the rate being judged instead of extrapolated past the
/// one rung the probe measured.
///
/// The probe codes one quantizer step, and SAO almost always spends a
/// fraction of one, so the coded point and that rung bracket the rate and
/// this returns exactly what [`reachable_sse`] does. Almost always is not
/// always. Measured on smooth 128x96 at QP 21, a grid worth 0.525 dB costs
/// 344 bits against a step of 216, which puts the rate being judged
/// **1.57 steps** out — and the log-log line, read that far past its own
/// anchor on a curve that is steeper further out, predicted 389 of squared
/// error where the writer's own ladder removes 957. The rule accepted the
/// grid by a factor of 2.4 and it landed 0.015 dB *under* the curve.
///
/// That is not [`SAO_ACCEPTANCE_RESOLUTION_NUM`]: the model was not short of
/// precision, it was being read outside the interval its two points measure,
/// where it is not a measurement at all. So the walk continues towards finer
/// quantizers until a rung codes at least the rate being judged, and the
/// interpolation runs between the last two rungs. Each extra rung is a
/// [`curve_point`], so `finer` returns `None` when the caller will not pay
/// for another and the caller falls back to the single-chord form.
///
/// At QP 0 there is no finer quantizer to walk to and the coded point is the
/// finer of the two, so that case keeps the single-chord form.
fn bracketed_reachable_sse(
    fine: CurvePoint,
    coarse: CurvePoint,
    qp: i32,
    sao_bits: u64,
    mut finer: impl FnMut(i32) -> Option<CurvePoint>,
) -> Option<f64> {
    if qp <= 0 {
        return None;
    }
    let (coded, probed) = (coarse, fine);
    let target = coded.bits.checked_add(sao_bits)?;
    if coded.sse == 0 || coded.bits == 0 || sao_bits == 0 || probed.bits >= target {
        // Bracketed already: this is `reachable_sse`'s own case.
        return None;
    }
    let mut lower = probed;
    let mut probe_qp = qp - 1;
    let upper = loop {
        probe_qp -= 1;
        if probe_qp < 0 {
            return None;
        }
        let rung = finer(probe_qp)?;
        // A rung that does not sit above the last one in rate and below it in
        // distortion describes no step, so it is walked past rather than
        // interpolated through.
        if rung.bits > lower.bits && rung.sse < lower.sse {
            if rung.bits >= target {
                break rung;
            }
            lower = rung;
        }
    };
    // The same log-rate against log-distortion line `reachable_sse` takes,
    // between the bracketing rungs rather than from the coded point, and read
    // back as a reduction against the coded point so the caller's units are
    // unchanged.
    let t = (target as f64 / lower.bits as f64).ln() / (upper.bits as f64 / lower.bits as f64).ln();
    let predicted = lower.sse as f64 * (upper.sse as f64 / lower.sse as f64).powf(t);
    let reachable = coded.sse as f64 - predicted;
    (reachable.is_finite() && reachable > 0.0).then_some(reachable)
}

/// The sum of squared errors between a reconstruction and the source it was
/// coded from, over all three planes.
fn picture_sse<S: Sample>(recon: &ReconstructedPicture<S>, y: &[S], cb: &[S], cr: &[S]) -> u64 {
    let plane = |a: &[S], b: &[S]| -> u64 {
        a.iter()
            .zip(b)
            .map(|(&p, &q)| {
                let d = i64::from(p.to_i32()) - i64::from(q.to_i32());
                (d * d) as u64
            })
            .sum()
    };
    let sse = plane(&recon.y, y) + plane(&recon.cb, cb) + plane(&recon.cr, cr);
    // In 8-bit units, which is the scale the closed-form `lambda_q8` and the
    // curve the SAO decision reads are both on: a deeper sample's squared
    // error is `4 ^ ( BitDepth - 8 )` times its 8-bit one.
    match S::DISTORTION_SHIFT {
        0 => sse,
        shift => (sse + (1 << (shift - 1))) >> shift,
    }
}

/// Pick the luma intra mode for one coding unit and return it with the block
/// it codes to.
///
/// Two passes. [`shortlist_intra_luma_modes`] ranks all 35 Table 8-1 modes on
/// the prediction's SATD, which costs no transform; the shortlist is then
/// re-scored on what each mode actually costs after quantization: the
/// reconstruction's squared error against the source, traded against the rate
/// the operating point charges. At [`ModeSearch::Rdo`] that rate is the mode's
/// own §7.3.8.5 signaling only — this writer has no bitrate target, so its
/// job at a given QP is the closest picture, and a better prediction shrinks
/// the residual on its own. At [`ModeSearch::RateDistortion`] the residual's
/// own estimated bins join it, which is the cost a rate-controlled encoder
/// has to minimize. The winner's `CodedBlock<S>` is the one the caller commits,
/// so the mode that is coded is the mode that was measured.
#[allow(clippy::too_many_arguments)]
fn decide_luma_mode<S: Sample>(
    plane: Plane<'_, S>,
    recon: &[S],
    x0: usize,
    y0: usize,
    qp: i32,
    qp_luma: u32,
    candidates: [u8; 3],
    search: ModeSearch,
) -> (u8, CodedBlock<S>) {
    let refs = reference_samples::<S>(
        |x, y| recon[y * plane.width + x].to_i32(),
        plane.width,
        plane.height,
        x0,
        y0,
        CTB,
        y0 + CTB,
        true,
    );
    let code = |mode: u8| {
        code_block(
            plane,
            x0,
            y0,
            CTB,
            qp_luma,
            TfComponent::Luma,
            &predict::<S>(&refs, mode, TfComponent::Luma),
            PredMode::Intra,
        )
    };
    #[cfg(test)]
    if search == ModeSearch::DcOnly {
        return (INTRA_DC, code(INTRA_DC));
    }
    let _ = search;

    let shortlist = shortlist_intra_luma_modes(
        &plane.source[y0 * plane.width + x0..],
        plane.width,
        CTB,
        candidates,
        qp,
        DistortionBackend::Dispatched,
        MODE_SHORTLIST,
        |mode| predict::<S>(&refs, mode, TfComponent::Luma),
    );
    let lambda = u64::from(lambda_q8_at(qp, S::BIT_DEPTH));
    let mut best: Option<(u64, u8, CodedBlock<S>)> = None;
    for candidate in &shortlist {
        let coded = code(candidate.mode);
        let bits = u64::from(intra_mode_bit_cost(candidate.mode, candidates))
            + residual_rate(search, &coded.levels, CTB_LOG2, false);
        let cost = sum_squared_error(plane, x0, y0, CTB, CTB, &coded.samples)
            .saturating_add(bits * lambda / 256);
        if best
            .as_ref()
            .is_none_or(|(best_cost, ..)| cost < *best_cost)
        {
            best = Some((cost, candidate.mode, coded));
        }
    }
    let (_, mode, coded) = best.expect("the shortlist is never empty");
    (mode, coded)
}

/// Pick the `intra_chroma_pred_mode` for one coding unit and return it with
/// the Cb and Cr blocks it codes to.
///
/// One syntax element covers both chroma blocks, so the five Table 9-46 values
/// are scored on the pair's joint squared error, against the same rate term
/// [`decide_luma_mode`] uses at this operating point — the mode signaling
/// alone, or that plus both blocks' residual bins. Value 4 (`IntraPredModeC == IntraPredModeY`) is one of them, so this
/// can only improve on deriving chroma from luma unconditionally — which
/// matters here because the luma mode is chosen on luma alone and the chroma
/// planes need not share its orientation.
#[allow(clippy::too_many_arguments)]
fn decide_chroma_mode<S: Sample>(
    planes: [(Plane<'_, S>, TfComponent); 2],
    recon: [&[S]; 2],
    cx: usize,
    cy: usize,
    qp: i32,
    qp_chroma: u32,
    luma_mode: u8,
    search: ModeSearch,
) -> (u8, [CodedBlock<S>; 2]) {
    let (cbw, cbh) = chroma_block::<S>();
    let code = |signaled: u8| {
        let mode = derive_intra_pred_mode_c(signaled, luma_mode, S::CHROMA_FORMAT_IDC == 2);
        let coded: Vec<CodedBlock<S>> = planes
            .iter()
            .zip(recon)
            .map(|(&(plane, component), recon)| {
                code_intra_chroma_block(plane, recon, cx, cy, qp_chroma, component, mode)
            })
            .collect();
        let [cb, cr]: [CodedBlock<S>; 2] = coded.try_into().ok().expect("two chroma blocks");
        [cb, cr]
    };
    #[cfg(test)]
    if search == ModeSearch::DcOnly {
        return (CHROMA_MODE_DERIVED, code(CHROMA_MODE_DERIVED));
    }
    let _ = search;

    let lambda = u64::from(lambda_q8_at(qp, S::BIT_DEPTH));
    let mut best: Option<(u64, u8, [CodedBlock<S>; 2])> = None;
    for signaled in 0..=CHROMA_MODE_DERIVED {
        let coded = code(signaled);
        let log2_c = chroma_tb_log2::<S>();
        let bits = u64::from(chroma_mode_bit_cost(signaled))
            + coded
                .iter()
                .flat_map(|block| block.levels.chunks_exact(1 << (2 * log2_c)))
                .map(|levels| residual_rate(search, levels, log2_c, true))
                .sum::<u64>();
        let distortion = coded
            .iter()
            .zip(&planes)
            .map(|(block, &(plane, _))| sum_squared_error(plane, cx, cy, cbw, cbh, &block.samples))
            .sum::<u64>();
        let cost = distortion.saturating_add(bits * lambda / 256);
        if best
            .as_ref()
            .is_none_or(|(best_cost, ..)| cost < *best_cost)
        {
            best = Some((cost, signaled, coded));
        }
    }
    let (_, signaled, coded) = best.expect("value 4 is always evaluated");
    (signaled, coded)
}

/// §9.3.3.8 bin count for one `intra_chroma_pred_mode`: the single bin for
/// value 4, or that bin plus the two FL bypass bins for 0..=3.
fn chroma_mode_bit_cost(signaled: u8) -> u32 {
    if signaled == CHROMA_MODE_DERIVED {
        1
    } else {
        3
    }
}

/// The rate this operating point charges a candidate for its own residual: the
/// bins §7.3.8.11 `residual_coding( )` would emit for `levels`, or nothing at
/// the fixed-QP operating point that does not model residual rate at all.
///
/// The scan is the one [`write_idr_residual_slice`] codes with — §7.4.9.11's
/// mode-dependent scans need a smaller block than either of the two sizes here.
fn residual_rate(search: ModeSearch, levels: &[i32], log2_trafo_size: u32, is_chroma: bool) -> u64 {
    if !search.charges_residual_rate() {
        return 0;
    }
    u64::from(residual_rate_bits(
        levels,
        &ResidualWriteParams {
            log2_trafo_size,
            is_chroma,
            scan_idx: ScanIdx::Diagonal,
        },
    ))
}

/// One coding block of a component coded against a candidate prediction:
/// the levels the bitstream would carry and the samples a decoder would
/// reconstruct.
///
/// A luma block, and a chroma block at 4:2:0 or 4:4:4, is one square
/// transform block. A 4:2:2 chroma block is two, the upper then the lower,
/// whose levels are concatenated in that order; being as wide as a transform
/// block, its samples are the two blocks' samples concatenated as well.
struct CodedBlock<S = u8> {
    levels: Vec<i32>,
    /// The coding block's reconstructed samples, row-major.
    samples: Vec<S>,
}

/// Code one transform block from the `prediction` the caller derived for a
/// candidate mode: transform and quantize the residual and reconstruct from
/// the quantized levels, without touching the picture. The caller commits the
/// winning candidate with [`write_back`].
///
/// The reconstruction step deliberately runs the decoder's own §8.6.2 process
/// on the quantized levels rather than the encoder's un-quantized residual, so
/// the committed samples are what a decoder will hold and the next block
/// predicts from the same samples the decoder will.
#[allow(clippy::too_many_arguments)]
fn code_block<S: Sample>(
    plane: Plane<'_, S>,
    x0: usize,
    y0: usize,
    n_tbs: usize,
    q_p: u32,
    component: TfComponent,
    prediction: &[i32],
    pred_mode: PredMode,
) -> CodedBlock<S> {
    let mut residual = vec![0i32; n_tbs * n_tbs];
    for row in 0..n_tbs {
        for col in 0..n_tbs {
            let source = plane.source[(y0 + row) * plane.width + x0 + col].to_i32();
            residual[row * n_tbs + col] = source - prediction[row * n_tbs + col];
        }
    }
    let levels = transform_and_quantize(
        &residual,
        None,
        ForwardBlockParams {
            n_tbs,
            q_p,
            component,
            pred_mode,
            bit_depth: S::BIT_DEPTH,
            extended_precision: false,
        },
    )
    .expect("encoder-sized transform block");

    // §8.6.6: recSamples = Clip1( predSamples + resSamples ), with the
    // residual reconstructed exactly as the decoder will — and skipped
    // entirely when `cbf == 0`, which is what the decoder infers.
    let reconstructed = if has_coded_levels(&levels) {
        residual_block(
            &levels,
            None,
            BlockParams {
                n_tbs,
                q_p,
                component,
                pred_mode,
                bit_depth: S::BIT_DEPTH,
                extended_precision: false,
                transquant_bypass: false,
                transform_skip: false,
                transform_skip_rotation_enabled: false,
            },
        )
        .expect("encoder-sized transform block")
    } else {
        vec![0i32; n_tbs * n_tbs]
    };
    let samples = (0..n_tbs * n_tbs)
        .map(|i| S::clip(prediction[i] + reconstructed[i]))
        .collect();
    CodedBlock { levels, samples }
}

/// [`code_block`] over a coding unit's whole chroma block of one component,
/// whose `prediction` (the chroma block, row-major) the caller has derived
/// in full, as an inter prediction is: each of its transform blocks is coded
/// from its own rows of it.
#[allow(clippy::too_many_arguments)]
fn code_chroma_block<S: Sample>(
    plane: Plane<'_, S>,
    cx: usize,
    cy: usize,
    q_p: u32,
    component: TfComponent,
    prediction: &[i32],
    pred_mode: PredMode,
) -> CodedBlock<S> {
    let n_tbs = chroma_block::<S>().0;
    let mut block = CodedBlock {
        levels: Vec::with_capacity(prediction.len()),
        samples: Vec::with_capacity(prediction.len()),
    };
    for (t, prediction) in prediction.chunks_exact(n_tbs * n_tbs).enumerate() {
        let coded = code_block(
            plane,
            cx,
            cy + t * n_tbs,
            n_tbs,
            q_p,
            component,
            prediction,
            pred_mode,
        );
        block.levels.extend(coded.levels);
        block.samples.extend(coded.samples);
    }
    block
}

/// Code one component's chroma block intra-predicted with `IntraPredModeC`
/// `mode`, reading its neighbors out of the partially reconstructed `recon`.
///
/// A 4:2:2 block's two transform blocks are predicted one after the other
/// (§8.4.4.1), so the lower one's top neighbors are the upper one's
/// reconstruction, which is not yet in `recon` while candidates are scored.
fn code_intra_chroma_block<S: Sample>(
    plane: Plane<'_, S>,
    recon: &[S],
    cx: usize,
    cy: usize,
    q_p: u32,
    component: TfComponent,
    mode: u8,
) -> CodedBlock<S> {
    let (n_tbs, cbh) = chroma_block::<S>();
    let mut block = CodedBlock::<S> {
        levels: Vec::with_capacity(n_tbs * cbh),
        samples: Vec::with_capacity(n_tbs * cbh),
    };
    for t in 0..chroma_tbs::<S>() {
        let y0 = cy + t * n_tbs;
        let coded_rows = &block.samples;
        let sample = |x: usize, y: usize| {
            if y >= cy && x >= cx {
                coded_rows[(y - cy) * n_tbs + (x - cx)].to_i32()
            } else {
                recon[y * plane.width + x].to_i32()
            }
        };
        let refs = reference_samples::<S>(
            sample,
            plane.width,
            plane.height,
            cx,
            y0,
            n_tbs,
            cy + cbh,
            t == 0,
        );
        let coded = code_block(
            plane,
            cx,
            y0,
            n_tbs,
            q_p,
            component,
            &predict::<S>(&refs, mode, component),
            PredMode::Intra,
        );
        block.levels.extend(coded.levels);
        block.samples.extend(coded.samples);
    }
    block
}

/// Commit a coded `w` by `h` block's reconstructed samples into the picture
/// the next block predicts from.
fn write_back<S: Sample>(
    recon: &mut [S],
    width: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    samples: &[S],
) {
    for row in 0..h {
        let start = (y0 + row) * width + x0;
        recon[start..start + w].copy_from_slice(&samples[row * w..(row + 1) * w]);
    }
}

/// Squared error between a coded block's reconstruction and the source it was
/// coded from — the distortion half of the second RDO pass.
fn sum_squared_error<S: Sample>(
    plane: Plane<'_, S>,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    samples: &[S],
) -> u64 {
    let mut sse = 0u64;
    for row in 0..h {
        for col in 0..w {
            let source = i64::from(plane.source[(y0 + row) * plane.width + x0 + col].to_i32());
            let d = source - i64::from(samples[row * w + col].to_i32());
            sse += (d * d) as u64;
        }
    }
    sse
}

/// §8.4.4.2.2 — the substituted reference-sample array for one transform
/// block, read through `sample` out of the partially reconstructed plane.
///
/// The §6.4.1 z-scan availability for this geometry — one unsplit coding unit
/// per CTB, coded in raster order, one slice, no tiles — is: the left column
/// exists, when the block is not at the left picture edge, for as many rows
/// as stay inside the coding unit's own CTB row, which ends at row `cu_end`
/// (the rest belongs to the not-yet-coded CTB below-left); the top row exists
/// when the block is not at the top edge, and extends `nTbS` samples to the
/// right, as long as those stay inside the picture, only for a block at the
/// top of its coding unit (`cu_top`), whose above-right neighbor was coded on
/// the previous CTB row. The lower of a 4:2:2 chroma block's two transform
/// blocks has its above-right neighbor in the next, uncoded CTB, and the
/// upper one has the left CTB's samples below it.
#[allow(clippy::too_many_arguments)]
fn reference_samples<S: Sample>(
    sample: impl Fn(usize, usize) -> i32,
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    n_tbs: usize,
    cu_end: usize,
    cu_top: bool,
) -> ReferenceSamples {
    let has_left = x0 > 0;
    let has_top = y0 > 0;
    let left: Vec<(i32, bool)> = (0..2 * n_tbs)
        .map(|i| {
            let available = has_left && y0 + i < cu_end.min(height);
            if available {
                (sample(x0 - 1, y0 + i), true)
            } else {
                (0, false)
            }
        })
        .collect();
    let top: Vec<(i32, bool)> = (0..2 * n_tbs)
        .map(|i| {
            let available = has_top && x0 + i < width && (i < n_tbs || cu_top);
            if available {
                (sample(x0 + i, y0 - 1), true)
            } else {
                (0, false)
            }
        })
        .collect();
    let corner = if has_left && has_top {
        (sample(x0 - 1, y0 - 1), true)
    } else {
        (0, false)
    };
    let marked = MarkedReferenceSamples::new(n_tbs, corner, left, top)
        .expect("encoder-sized reference array");
    substitute_reference_samples(&marked, S::BIT_DEPTH).expect("encoder-sized reference array")
}

/// §8.4.4.2.1 steps 1 and 2 — the prediction one mode produces from an
/// already-substituted reference array. The SPS this writer emits leaves
/// `intra_smoothing_disabled_flag` and `strong_intra_smoothing_enabled_flag`
/// both 0, which is what these parameters mirror.
fn predict<S: Sample>(p: &ReferenceSamples, mode: u8, component: TfComponent) -> Vec<i32> {
    let bit_depth = S::BIT_DEPTH;
    intra_predict(
        p,
        &IntraPredParams {
            pred_mode_intra: mode,
            cidx: match component {
                TfComponent::Luma => IpComponent::Luma,
                TfComponent::Cb => IpComponent::Cb,
                TfComponent::Cr => IpComponent::Cr,
            },
            bit_depth,
            bit_depth_luma: bit_depth,
            intra_smoothing_disabled: false,
            strong_intra_smoothing_enabled: false,
            // §8.4.4.2.3: at 4:4:4 the chroma neighbors are filtered as
            // luma's are.
            chroma_array_type_3: S::CHROMA_FORMAT_IDC == 3,
            disable_boundary_filter: false,
        },
    )
    .expect("Table 8-1 intra mode")
}

/// §7.3.8.5 — write one coding unit's luma intra mode against the §8.4.2
/// `candModeList` the decoder will derive for it.
///
/// A mode in the list costs `prev_intra_luma_pred_flag == 1` plus the TR
/// (`cMax` 2) `mpm_idx` bins; any other costs the flag plus the five FL
/// `rem_intra_luma_pred_mode` bins, whose value is the §8.4.2 step-4
/// re-injection run backwards: the three most-probable modes are removed from
/// the 35-mode space by decrementing past each sorted candidate the mode
/// exceeds, high candidate first.
fn write_luma_intra_mode(
    w: &mut BitWriter,
    cabac: &mut CabacEncoder,
    ctxs: &mut SliceContexts,
    mode: u8,
    candidates: [u8; 3],
) {
    if let Some(mpm_idx) = candidates.iter().position(|&c| c == mode) {
        cabac.encode_decision(w, &mut ctxs.prev_intra_luma_pred_flag[0], 1);
        // mpm_idx, TR(cMax 2, cRiceParam 0): "0", "10", "11".
        if mpm_idx == 0 {
            cabac.encode_bypass(w, 0);
        } else {
            cabac.encode_bypass(w, 1);
            cabac.encode_bypass(w, u8::from(mpm_idx == 2));
        }
        return;
    }
    cabac.encode_decision(w, &mut ctxs.prev_intra_luma_pred_flag[0], 0);
    let mut sorted = candidates;
    sorted.sort_unstable();
    let mut rem = mode;
    for candidate in sorted.iter().rev() {
        if rem > *candidate {
            rem -= 1;
        }
    }
    debug_assert_eq!(
        crate::engine::binarization::derive_intra_pred_mode_y(
            candidates,
            crate::engine::binarization::LumaIntraModeSource::Remaining,
            rem,
        ),
        mode,
        "rem_intra_luma_pred_mode does not decode back to the coded mode"
    );
    // rem_intra_luma_pred_mode, FL(cMax 31): five bypass bins, MSB first.
    for shift in (0..5).rev() {
        cabac.encode_bypass(w, (rem >> shift) & 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture with real structure at every scale: a diagonal gradient, a
    /// couple of hard edges, and low-amplitude noise, so the quantizer has
    /// something to throw away at every block size.
    fn picture(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut noise = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 59) as i32) - 8
        };
        let y = (0..width * height)
            .map(|i| {
                let (x, r) = (i % width, i / width);
                let base = (x * 3 + r * 2) % 200 + 20;
                let edge = if x > width / 2 { 40 } else { 0 };
                (base as i32 + edge + noise()).clamp(0, 255) as u8
            })
            .collect();
        let chroma = |offset: i32| -> Vec<u8> {
            (0..(width / 2) * (height / 2))
                .map(|i| {
                    let (x, r) = ((i % (width / 2)) as i32, (i / (width / 2)) as i32);
                    (128 + ((x - r + offset) % 40) - 20).clamp(0, 255) as u8
                })
                .collect()
        };
        (y, chroma(0), chroma(13))
    }

    /// Decode an access unit through the crate's own end-to-end HEVC driver
    /// and return its 4:2:0 planes.
    fn decode(au: &[u8], width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let frames = crate::engine::sequence::decode_annexb_sequence(au).expect("decode");
        assert_eq!(frames.len(), 1, "one IDR frame");
        let planar = frames[0].picture.to_planar_u8().expect("8-bit");
        let luma = width * height;
        let chroma = luma / 4;
        (
            planar[..luma].to_vec(),
            planar[luma..luma + chroma].to_vec(),
            planar[luma + chroma..].to_vec(),
        )
    }

    #[test]
    fn the_decoded_stream_matches_the_encoders_own_reconstruction() {
        // The property the whole lossy path rests on: whatever the quantizer
        // rounded away, the encoder's reference picture and the decoder's
        // output agree on it sample for sample. A mismatch here means the
        // next picture would predict from something no decoder holds.
        //
        // Both pictures, because the two in-loop filters engage on opposite
        // content: the smooth one is where §8.7.3 actually codes offsets at a
        // fine QP, and a `sao( )` structure the decoder resolves differently
        // than the encoder filtered with would show up here and nowhere else.
        let (width, height) = (64, 48);
        for (name, (y, cb, cr)) in [
            ("noise", picture(width, height)),
            ("smooth", smooth_picture(width, height)),
        ] {
            for qp in [0i32, 12, 26, 37, 51] {
                let (au, recon) = encode_idr_residual_au(&y, &cb, &cr, width, height, qp).unwrap();
                let (dy, dcb, dcr) = decode(&au, width, height);
                assert_eq!(dy, recon.y, "{name} qp {qp}: luma diverged");
                assert_eq!(dcb, recon.cb, "{name} qp {qp}: Cb diverged");
                assert_eq!(dcr, recon.cr, "{name} qp {qp}: Cr diverged");
            }
        }
    }

    #[test]
    fn the_reconstruction_is_lossy_and_gets_lossier_with_qp() {
        let (width, height) = (64, 48);
        let (y, cb, cr) = picture(width, height);
        let sse = |a: &[u8], b: &[u8]| -> u64 {
            a.iter()
                .zip(b)
                .map(|(&p, &q)| {
                    let d = i64::from(p) - i64::from(q);
                    (d * d) as u64
                })
                .sum()
        };
        let mut previous = 0u64;
        for qp in [12i32, 26, 37, 51] {
            let (_, recon) = encode_idr_residual_au(&y, &cb, &cr, width, height, qp).unwrap();
            let error = sse(&recon.y, &y);
            assert!(
                error > previous,
                "qp {qp} did not cost more distortion than the finer step"
            );
            previous = error;
        }
        assert!(
            previous > 0,
            "the residual writer reproduced the source exactly — it is not lossy"
        );
    }

    #[test]
    fn a_coarser_qp_produces_a_smaller_access_unit_than_the_pcm_writer() {
        // The point of coding residual instead of PCM: at a working QP the
        // access unit must be a fraction of the raw sample payload.
        let (width, height) = (64, 48);
        let (y, cb, cr) = picture(width, height);
        let pcm =
            crate::engine::encoder::pcm::encode_idr_pcm_au(&y, &cb, &cr, width, height).unwrap();
        let (lossy, _) = encode_idr_residual_au(&y, &cb, &cr, width, height, 32).unwrap();
        assert!(
            lossy.len() * 2 < pcm.len(),
            "residual AU {} bytes vs PCM {} bytes",
            lossy.len(),
            pcm.len()
        );
    }

    #[test]
    fn a_flat_picture_codes_no_residual_at_all() {
        // Every block predicts exactly, so every cbf is 0 and the access unit
        // carries syntax only — the cbf == 0 inference path.
        let (width, height) = (32, 32);
        let y = vec![120u8; width * height];
        let c = vec![128u8; width * height / 4];
        let (au, recon) = encode_idr_residual_au(&y, &c, &c, width, height, 26).unwrap();
        let (dy, dcb, dcr) = decode(&au, width, height);
        assert_eq!(dy, recon.y);
        assert_eq!(dcb, recon.cb);
        assert_eq!(dcr, recon.cr);
        // The first block has no neighbors, so it predicts 128 and codes the
        // difference; every later block predicts its neighbor exactly.
        assert!(recon.y[width * height - 1].abs_diff(120) <= 1);
    }

    /// The writer's pre-RDO behavior: the same coding loop with every mode
    /// pinned to `INTRA_DC` and chroma derived from it.
    fn dc_only(
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        width: usize,
        height: usize,
        qp: i32,
    ) -> (Vec<u8>, ReconstructedPicture) {
        let (rbsp, recon, _) = write_idr_residual_slice(
            y,
            cb,
            cr,
            width,
            height,
            qp,
            ModeSearch::DcOnly,
            LoopFilter::Deblock,
        );
        (rbsp, recon)
    }

    fn psnr_db(source: &[u8], recon: &[u8]) -> f64 {
        let sse: f64 = source
            .iter()
            .zip(recon)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum();
        if sse == 0.0 {
            return f64::INFINITY;
        }
        10.0 * (255.0f64.powi(2) * source.len() as f64 / sse).log10()
    }

    #[test]
    fn the_writer_codes_more_than_one_intra_mode() {
        // The whole point of the mode search: a picture with structure at
        // several orientations must not come out uniformly DC.
        let (width, height) = (64, 48);
        let (y, cb, cr) = picture(width, height);
        let (_, _, modes) = write_idr_residual_slice(
            &y,
            &cb,
            &cr,
            width,
            height,
            26,
            ModeSearch::Rdo,
            LoopFilter::Deblock,
        );
        assert_eq!(modes.len(), (width / CTB) * (height / CTB));
        let distinct: std::collections::BTreeSet<u8> = modes.iter().copied().collect();
        assert!(
            distinct.len() > 1,
            "the writer coded a single mode {distinct:?} — the search is not reaching the \
             bitstream"
        );
        assert!(
            modes.iter().any(|&m| m != INTRA_DC),
            "every coding unit is still DC"
        );
    }

    #[test]
    fn the_mode_search_beats_the_dc_only_writer_on_quality_and_rate() {
        // The gain the changelog records. Both slices come out of the same
        // coding loop at the same QP, so the difference is the mode decision
        // and nothing else: the picture is closer to the source *and* costs
        // fewer bits, which is what a rate-distortion decision is for.
        let (width, height) = (64, 48);
        let (y, cb, cr) = picture(width, height);
        for qp in [12i32, 26, 37] {
            let (searched_slice, searched, _) = write_idr_residual_slice(
                &y,
                &cb,
                &cr,
                width,
                height,
                qp,
                ModeSearch::Rdo,
                LoopFilter::Deblock,
            );
            let (baseline_slice, baseline, _) = write_idr_residual_slice(
                &y,
                &cb,
                &cr,
                width,
                height,
                qp,
                ModeSearch::DcOnly,
                LoopFilter::Deblock,
            );
            let luma = (psnr_db(&y, &searched.y), psnr_db(&y, &baseline.y));
            assert!(
                luma.0 > luma.1,
                "qp {qp}: mode search gave {:.2} dB luma, DC-only gave {:.2} dB",
                luma.0,
                luma.1
            );
            let picture_psnr = |recon: &ReconstructedPicture| {
                psnr_db(
                    &[y.clone(), cb.clone(), cr.clone()].concat(),
                    &[recon.y.clone(), recon.cb.clone(), recon.cr.clone()].concat(),
                )
            };
            assert!(
                picture_psnr(&searched) > picture_psnr(&baseline),
                "qp {qp}: whole-picture PSNR {:.2} dB did not beat the DC-only {:.2} dB",
                picture_psnr(&searched),
                picture_psnr(&baseline)
            );
            assert!(
                searched_slice.len() < baseline_slice.len(),
                "qp {qp}: the searched slice is {} bytes against the DC-only {}",
                searched_slice.len(),
                baseline_slice.len()
            );
        }
    }

    /// The rate-constrained operating point has to buy its bits back: at the
    /// same QP it must code a smaller slice than the fixed-QP decision, and the
    /// point it lands on must sit above the fixed-QP writer's own
    /// rate-distortion curve rather than merely further down it.
    ///
    /// The curve is interpolated in log-rate against PSNR between the two
    /// fixed-QP points that bracket the rate-constrained slice's size, which is
    /// the Bjontegaard construction reduced to the one point being tested.
    #[test]
    fn the_rate_distortion_cost_beats_the_fixed_qp_decision_at_equal_rate() {
        let (width, height) = (64, 48);
        let (y, cb, cr) = picture(width, height);
        let full = |recon: &ReconstructedPicture| {
            psnr_db(
                &[y.clone(), cb.clone(), cr.clone()].concat(),
                &[recon.y.clone(), recon.cb.clone(), recon.cr.clone()].concat(),
            )
        };
        let encode = |qp: i32, search: ModeSearch| {
            let (slice, recon, _) = write_idr_residual_slice(
                &y,
                &cb,
                &cr,
                width,
                height,
                qp,
                search,
                LoopFilter::Deblock,
            );
            (slice.len() as f64, full(&recon))
        };

        // The fixed-QP writer's curve, finest first, to interpolate against.
        let ladder: Vec<(f64, f64)> = [8i32, 12, 18, 22, 26, 32, 37, 42, 47]
            .iter()
            .map(|&qp| encode(qp, ModeSearch::Rdo))
            .collect();

        for qp in [12i32, 18, 26, 32, 37] {
            let (bytes, psnr) = encode(qp, ModeSearch::RateDistortion);
            let (fixed_bytes, _) = encode(qp, ModeSearch::Rdo);
            assert!(
                bytes < fixed_bytes,
                "qp {qp}: charging the residual's rate did not shrink the slice: {bytes} against \
                 {fixed_bytes} bytes"
            );
            // Where the fixed-QP curve is at this slice size.
            let upper = ladder
                .windows(2)
                .find(|pair| pair[1].0 <= bytes && bytes <= pair[0].0)
                .unwrap_or_else(|| panic!("qp {qp}: {bytes} bytes is off the measured ladder"));
            let (bigger, smaller) = (upper[0], upper[1]);
            let t = (bigger.0.ln() - bytes.ln()) / (bigger.0.ln() - smaller.0.ln());
            let interpolated = bigger.1 + t * (smaller.1 - bigger.1);
            assert!(
                psnr > interpolated,
                "qp {qp}: the rate-constrained point ({bytes} bytes, {psnr:.3} dB) is below the \
                 fixed-QP curve's {interpolated:.3} dB at the same rate"
            );
        }
    }

    /// Charging the residual's rate must not cost the fixed-QP operating point
    /// anything: the public writer still takes the closest-picture decision.
    #[test]
    fn the_fixed_qp_operating_point_is_still_the_one_the_public_writer_codes() {
        let (width, height) = (64, 48);
        let (y, cb, cr) = picture(width, height);
        for qp in [12i32, 26, 37] {
            let (au, _) = encode_idr_residual_au(&y, &cb, &cr, width, height, qp).unwrap();
            let (rbsp, _, _) = write_idr_residual_slice(
                &y,
                &cb,
                &cr,
                width,
                height,
                qp,
                ModeSearch::Rdo,
                LoopFilter::DeblockSao,
            );
            assert!(
                au.windows(rbsp.len()).any(|window| window == rbsp),
                "qp {qp}: the public entry point no longer codes the fixed-QP slice"
            );
        }
    }

    /// The rate-constrained writer is still a conforming encoder: whatever its
    /// decision gave up in distortion, the decoder's picture and the encoder's
    /// reference still agree sample for sample.
    #[test]
    fn the_rate_constrained_stream_decodes_to_the_encoders_own_reconstruction() {
        let (width, height) = (64, 48);
        let (y, cb, cr) = picture(width, height);
        for qp in [0i32, 12, 26, 37, 51] {
            let (au, recon) =
                encode_idr_residual_au_rate_constrained(&y, &cb, &cr, width, height, qp).unwrap();
            let (dy, dcb, dcr) = decode(&au, width, height);
            assert_eq!(dy, recon.y, "qp {qp}: luma diverged");
            assert_eq!(dcb, recon.cb, "qp {qp}: Cb diverged");
            assert_eq!(dcr, recon.cr, "qp {qp}: Cr diverged");
        }
    }

    /// Smooth, band-limited content: the case blocking artifacts are visible
    /// in and the §8.7.2.5.3 `d < β` decision actually filters. The noisy
    /// [`picture`] above is deliberately the opposite case.
    fn smooth_picture(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y = (0..width * height)
            .map(|i| {
                let (x, r) = ((i % width) as f64, (i / width) as f64);
                (110.0 + 60.0 * ((x / 37.0).sin() + (r / 23.0).cos())).clamp(0.0, 255.0) as u8
            })
            .collect();
        let c = |offset: f64| {
            (0..(width / 2) * (height / 2))
                .map(|i| {
                    let (x, r) = ((i % (width / 2)) as f64, (i / (width / 2)) as f64);
                    (128.0 + 25.0 * ((x + r + offset) / 19.0).sin()).clamp(0.0, 255.0) as u8
                })
                .collect()
        };
        (y, c(0.0), c(7.0))
    }

    #[test]
    fn the_deblocking_filter_improves_round_trip_psnr() {
        // The gain the changelog records. Both reconstructions come out of the
        // same coding loop at the same QP with the same mode decisions, so the
        // only difference between them is the §8.7.2 pass over the finished
        // picture.
        let (width, height) = (64, 48);
        let (y, cb, cr) = smooth_picture(width, height);
        for qp in [20i32, 26, 32, 37, 44, 51] {
            let (_, filtered, _) = write_idr_residual_slice(
                &y,
                &cb,
                &cr,
                width,
                height,
                qp,
                ModeSearch::Rdo,
                LoopFilter::Deblock,
            );
            let (_, unfiltered, _) = write_idr_residual_slice(
                &y,
                &cb,
                &cr,
                width,
                height,
                qp,
                ModeSearch::Rdo,
                LoopFilter::Off,
            );
            assert_ne!(
                filtered.y, unfiltered.y,
                "qp {qp}: the filter left every luma sample alone"
            );
            let gain = psnr_db(&y, &filtered.y) - psnr_db(&y, &unfiltered.y);
            assert!(
                gain > 0.3,
                "qp {qp}: deblocking moved luma PSNR by only {gain:+.3} dB"
            );
        }
    }

    #[test]
    fn the_deblocking_filter_does_not_cost_quality_on_noisy_content() {
        // The §8.7.2.5.3 decision declines to filter an edge whose two sides
        // are not flat, so on the noise-carrying picture the filter has almost
        // nothing to do. What it must not do is smear the noise: the gain is
        // allowed to be negligible, not negative.
        let (width, height) = (64, 48);
        let (y, cb, cr) = picture(width, height);
        let source = [y.clone(), cb.clone(), cr.clone()].concat();
        for qp in [12i32, 26, 37, 51] {
            let (_, filtered, _) = write_idr_residual_slice(
                &y,
                &cb,
                &cr,
                width,
                height,
                qp,
                ModeSearch::Rdo,
                LoopFilter::Deblock,
            );
            let (_, unfiltered, _) = write_idr_residual_slice(
                &y,
                &cb,
                &cr,
                width,
                height,
                qp,
                ModeSearch::Rdo,
                LoopFilter::Off,
            );
            let whole = |r: &ReconstructedPicture| {
                psnr_db(&source, &[r.y.clone(), r.cb.clone(), r.cr.clone()].concat())
            };
            let gain = whole(&filtered) - whole(&unfiltered);
            assert!(
                gain > -0.05,
                "qp {qp}: deblocking cost {gain:+.3} dB of whole-picture PSNR"
            );
        }
    }

    #[test]
    fn the_access_unit_signals_the_deblocking_filter_as_enabled() {
        // The reconstruction is only the decoder's if the parameter sets ask
        // the decoder for the same filter, so read the flag back off the
        // emitted PPS rather than trusting the writer.
        let (width, height) = (32, 32);
        let (y, cb, cr) = picture(width, height);
        let (au, _) = encode_idr_residual_au(&y, &cb, &cr, width, height, 32).unwrap();
        let pps = crate::engine::nal::collect_nal_units(&au)
            .expect("the access unit parses")
            .into_iter()
            .find(|nal| nal.header.nal_unit_type == 34)
            .expect("the access unit carries a PPS");
        let parsed = crate::engine::pps::PicParameterSet::parse(&pps.rbsp).expect("PPS parses");
        assert!(parsed.deblocking_filter_control_present_flag);
        assert!(
            !parsed.deblocking.disabled_flag,
            "the writer's PPS still disables deblocking"
        );
    }

    /// Whole-picture PSNR and slice size at one QP with SAO on and off, from
    /// the same coding loop and the same mode decisions — the measurement the
    /// module documentation and the changelog record.
    fn sao_on_off(
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        width: usize,
        height: usize,
        qp: i32,
    ) -> ((usize, f64), (usize, f64)) {
        let source = [y.to_vec(), cb.to_vec(), cr.to_vec()].concat();
        let encode = |filter| {
            let (slice, recon, _) =
                write_idr_residual_slice(y, cb, cr, width, height, qp, ModeSearch::Rdo, filter);
            let psnr = psnr_db(
                &source,
                &[recon.y.clone(), recon.cb.clone(), recon.cr.clone()].concat(),
            );
            (slice.len(), psnr)
        };
        (encode(LoopFilter::Deblock), encode(LoopFilter::DeblockSao))
    }

    /// The §7.3.8.3 grid the writer would code for one picture at one QP —
    /// the same [`sao_reconstruction`] call the coding loop makes, on the same
    /// deblocked reconstruction and with the same lambda, so what it returns
    /// is what the slice carries.
    fn sao_grid(
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        width: usize,
        height: usize,
        qp: i32,
    ) -> Vec<ResolvedSao> {
        let (slice, mut deblocked, _) = write_idr_residual_slice(
            y,
            cb,
            cr,
            width,
            height,
            qp,
            ModeSearch::Rdo,
            LoopFilter::Deblock,
        );
        let planes = SourcePlanes {
            y,
            cb,
            cr,
            width,
            height,
        };
        let base = CurvePoint {
            sse: picture_sse(&deblocked, y, cb, cr),
            bits: slice.len() as u64 * 8,
        };
        let (fine, coarse) = sao_curve_probe(planes, qp, ModeSearch::Rdo, true, base);
        let lambda = sao_search_lambda_q8(fine, coarse, qp);
        sao_reconstruction(&mut deblocked, planes, lambda)
    }

    #[test]
    fn the_coded_rate_model_agrees_with_what_the_writer_spends() {
        // `grid_bins` is the instrument the band-syntax charge is now derived
        // on, so what it says has to be what `code_sao` actually writes.
        // Both sides here come from the writer: the model walks the same grid
        // the slice carries, and the truth is the difference between the
        // slice coded with the `sao( )` structures and the same slice coded
        // without them.
        //
        // They are not the same currency to the bit — the merge and type-idx
        // bins are context-coded and cost less than one each, while every
        // other bin in the structure is bypass and costs exactly one — so the
        // model is held to a margin rather than to equality. The worst
        // measured over these six points is 9.5%.
        for (name, width, height, smooth, qp) in [
            ("smooth 64x48", 64usize, 48usize, true, 12i32),
            ("smooth 128x96", 128, 96, true, 12),
            ("noise 64x48", 64, 48, false, 12),
            ("noise 64x48", 64, 48, false, 37),
            ("noise 128x96", 128, 96, false, 12),
            ("noise 128x96", 128, 96, false, 37),
        ] {
            let (y, cb, cr) = if smooth {
                smooth_picture(width, height)
            } else {
                picture(width, height)
            };
            let grid = sao_grid(&y, &cb, &cr, width, height, qp);
            let (mode, band) = grid_bins(&grid, width.div_ceil(CTB));
            let ((off_bytes, _), (on_bytes, _)) = sao_on_off(&y, &cb, &cr, width, height, qp);
            let bits = (on_bytes as i64 - off_bytes as i64) * 8;
            assert!(
                bits > 0,
                "{name} qp {qp}: the slice-level test declined the pass"
            );
            let ratio = (mode + band) as f64 / bits as f64;
            assert!(
                (0.85..=1.15).contains(&ratio),
                "{name} qp {qp}: the model says {} bins where the writer spent {bits} bits                  ({ratio:.3}x)",
                mode + band
            );
        }
    }

    #[test]
    fn the_search_picks_band_offset_where_it_beats_every_edge_class() {
        // The band path of §7.3.8.3 — four `sao_offset_sign` bins and a
        // five-bin `sao_band_position` — is only ever written when the search
        // picks `SaoTypeIdx == 1`, so pin a picture and a QP where it does.
        // The noise-carrying picture at a fine QP is the case: its error is
        // spread over a value range rather than shaped around a local edge,
        // which is exactly what edge offset cannot reach.
        let (width, height) = (64, 48);
        let (y, cb, cr) = picture(width, height);
        let grid = sao_grid(&y, &cb, &cr, width, height, 12);
        let band = grid
            .iter()
            .flat_map(|cell| cell.components.iter())
            .filter(|c| c.sao_type_idx == 1)
            .count();
        assert!(
            band > 0,
            "the search never chose band offset, so the writer's band path is still dead code"
        );

        // And it is the writer's own decision, not just the search's: the
        // slice-level test kept the pass, so those `sao( )` structures reached
        // the bitstream and a decoder resolved them back into the same
        // picture.
        let ((off_bytes, off_psnr), (on_bytes, on_psnr)) =
            sao_on_off(&y, &cb, &cr, width, height, 12);
        assert!(
            on_bytes > off_bytes && on_psnr > off_psnr,
            "the slice-level test declined the pass band offset was chosen in: \
             {off_bytes} -> {on_bytes} bytes, {off_psnr:.3} -> {on_psnr:.3} dB"
        );
        let (au, recon) = encode_idr_residual_au(&y, &cb, &cr, width, height, 12).unwrap();
        let (dy, dcb, dcr) = decode(&au, width, height);
        assert_eq!(dy, recon.y, "luma diverged over a band-offset slice");
        assert_eq!(dcb, recon.cb, "Cb diverged over a band-offset slice");
        assert_eq!(dcr, recon.cr, "Cr diverged over a band-offset slice");
    }

    #[test]
    fn band_offset_earns_its_rate_where_the_search_takes_it() {
        // The measurement the changelog records: band offset is worth more
        // than the four signs and five position bins it costs beyond edge
        // offset. Both numbers come from the same coding loop at the same QP,
        // so the only difference is which types the search was allowed to
        // consider — here, that the noise picture at QP 12 gains 0.10 dB of
        // whole-picture PSNR for half a percent of slice.
        let (width, height) = (64, 48);
        let (y, cb, cr) = picture(width, height);
        let (_, (on_bytes, on_psnr)) = sao_on_off(&y, &cb, &cr, width, height, 12);
        assert!(
            on_psnr > 51.10,
            "the noise picture at QP 12 reconstructed at {on_psnr:.3} dB, below what band offset \
             was measured to buy"
        );
        assert!(
            on_bytes < 1960,
            "the band-offset slice cost {on_bytes} bytes, above what it was measured to cost"
        );
    }

    /// Where every SAO point the writer accepts sits relative to the SAO-off
    /// writer's own rate-distortion curve, interpolated in log-rate at the
    /// same slice size — the same construction
    /// [`the_rate_distortion_cost_beats_the_fixed_qp_decision_at_equal_rate`]
    /// uses, applied to the other decision.
    ///
    /// Returns one entry per QP at which the slice-level test accepted SAO:
    /// the QP, the accepted slice size, and how far above the curve it landed
    /// in dB.
    fn sao_curve_offsets(
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        width: usize,
        height: usize,
        sweep: &[i32],
    ) -> Vec<(i32, usize, f64)> {
        let source = [y.to_vec(), cb.to_vec(), cr.to_vec()].concat();
        let encode = |qp: i32, filter| {
            let (slice, recon, _) =
                write_idr_residual_slice(y, cb, cr, width, height, qp, ModeSearch::Rdo, filter);
            let psnr = psnr_db(
                &source,
                &[recon.y.clone(), recon.cb.clone(), recon.cr.clone()].concat(),
            );
            (slice.len() as f64, psnr)
        };
        // The SAO-off writer's curve, finest first — the ladder
        // [`the_rate_distortion_cost_beats_the_fixed_qp_decision_at_equal_rate`]
        // interpolates against, widened at both ends to bracket the whole
        // sweep. Its rungs are spaced widely on purpose: adjacent QPs differ
        // by a handful of bytes on pictures this size, so a chord between
        // them measures the byte rounding rather than the curve.
        let ladder: Vec<(f64, f64)> = (0..=51).map(|qp| encode(qp, LoopFilter::Deblock)).collect();
        let mut out = Vec::new();
        for &qp in sweep {
            let (_, off_psnr) = encode(qp, LoopFilter::Deblock);
            let (bytes, psnr) = encode(qp, LoopFilter::DeblockSao);
            if psnr <= off_psnr {
                // The slice-level test declined the pass: the reconstruction
                // reverted, and the slice is the deblocked one plus the two
                // `slice_sao_*_flag` bits of header.
                continue;
            }
            let pair = ladder
                .windows(2)
                .find(|pair| pair[1].0 <= bytes && bytes <= pair[0].0)
                .unwrap_or_else(|| panic!("qp {qp}: {bytes} bytes is off the measured ladder"));
            let (bigger, smaller) = (pair[0], pair[1]);
            let t = (bigger.0.ln() - bytes.ln()) / (bigger.0.ln() - smaller.0.ln());
            let interpolated = bigger.1 + t * (smaller.1 - bigger.1);
            out.push((qp, bytes as usize, psnr - interpolated));
        }
        out
    }

    #[test]
    #[ignore = "measurement: what the SAO stage costs the writer in wall clock"]
    fn sao_decision_cost() {
        // Interleaved rounds, elementwise minimum, because a shared host
        // makes any single timed round an upper bound on somebody else's
        // load rather than a measurement of this code.
        let (width, height) = (128usize, 96usize);
        for (name, (y, cb, cr)) in [
            ("noise", picture(width, height)),
            ("smooth", smooth_picture(width, height)),
        ] {
            for qp in [12i32, 26, 37] {
                let run = |filter| {
                    let start = std::time::Instant::now();
                    let out = write_idr_residual_slice(
                        &y,
                        &cb,
                        &cr,
                        width,
                        height,
                        qp,
                        ModeSearch::Rdo,
                        filter,
                    );
                    std::hint::black_box(&out);
                    start.elapsed()
                };
                let mut off = std::time::Duration::MAX;
                let mut on = std::time::Duration::MAX;
                for _ in 0..7 {
                    off = off.min(run(LoopFilter::Deblock));
                    on = on.min(run(LoopFilter::DeblockSao));
                }
                println!(
                    "COST {name} qp {qp}: SAO off {:.2} ms, on {:.2} ms ({:+.0}%)",
                    off.as_secs_f64() * 1e3,
                    on.as_secs_f64() * 1e3,
                    (on.as_secs_f64() / off.as_secs_f64() - 1.0) * 100.0
                );
            }
        }
    }

    /// The QP 12-51 sweep on both test pictures at both sizes, which is what
    /// #287's three numbers were read off: where each accepted SAO point sits
    /// against the SAO-off writer's own curve, how many components the search
    /// gave band offset, and what the pass bought.
    ///
    /// Before #400 this was re-run against a candidate band-syntax charge to
    /// see the bracket that constant sat in: below 1.5x `lambda_q8` the
    /// `CURVE` line for noise 128x96 QP 32 went to -0.003 dB, and at 4x the
    /// `SWEEP` lines lost their band components entirely. There is no such
    /// constant now — the search prices the exact model
    /// [`coding_bins`](super::super::recon::coding_bins) counts — so what
    /// the sweep records is the shipped decision rather than one point of a
    /// bracket.
    ///
    /// #344 re-took it at 1.4x and 1.1x — the two ends of what the probe
    /// measures a marginal bit at — against the repaired slice-level rule and
    /// against the one before it. All four runs agree to the byte: that same
    /// slice lands 2079 bytes and -0.003 dB, so the floor of the bracket is
    /// not something the rule's own restatement moves. At 1.5x the invariant
    /// holds and the QPs carrying band components go from 13 to 27, which is
    /// the whole of what lowering the charge would buy and is refused for
    /// sitting on the boundary the measurement puts the failure just beyond.
    ///
    /// #384 re-took it once more, at the 2.47x
    /// `the_band_syntax_charge_is_the_merge_a_band_component_forfeits`
    /// derives from the merge a band component forfeits. Every `SWEEP` and
    /// `CURVE` line is identical to the shipped 5/2's, so the derivation
    /// changes what the constant is rather than what it is worth: the
    /// invariant holds, the noise 128x96 QP 32 excursion does not appear, and
    /// the QPs carrying band components are the same ones.
    #[test]
    #[ignore = "measurement: the QP 12-51 SAO sweep on both pictures at both sizes"]
    fn sao_sweep() {
        for (name, width, height, smooth) in [
            ("smooth 64x48", 64usize, 48usize, true),
            ("smooth 128x96", 128, 96, true),
            ("noise 64x48", 64, 48, false),
            ("noise 128x96", 128, 96, false),
        ] {
            let (y, cb, cr) = if smooth {
                smooth_picture(width, height)
            } else {
                picture(width, height)
            };
            for qp in 12..=51 {
                let ((off_bytes, off_psnr), (on_bytes, on_psnr)) =
                    sao_on_off(&y, &cb, &cr, width, height, qp);
                let grid = sao_grid(&y, &cb, &cr, width, height, qp);
                let band = grid
                    .iter()
                    .flat_map(|cell| cell.components.iter())
                    .filter(|c| c.sao_type_idx == 1)
                    .count();
                let ctbs_x = width.div_ceil(CTB);
                let merges = (0..grid.len())
                    .filter(|&addr| {
                        let (rx, ry) = (addr % ctbs_x, addr / ctbs_x);
                        (rx > 0 && grid[addr - 1] == grid[addr])
                            || (ry > 0 && grid[addr - ctbs_x] == grid[addr])
                    })
                    .count();
                println!(
                    "SWEEP {name} qp {qp}: {off_bytes} -> {on_bytes} bytes, \
                     {off_psnr:.3} -> {on_psnr:.3} dB ({:+.3}), band components {band}, \
                     merges {merges}/{}",
                    on_psnr - off_psnr,
                    grid.len()
                );
            }
            let sweep: Vec<i32> = (12..=51).collect();
            for (qp, bytes, delta) in sao_curve_offsets(&y, &cb, &cr, width, height, &sweep) {
                println!("CURVE {name} qp {qp}: {bytes} bytes, {delta:+.3} dB off the curve");
            }
        }
    }

    /// This writer's own SAO-off rate-distortion curve at every QP from 0 to
    /// 51, in the coordinates [`reachable_sse`] extrapolates in — the ladder
    /// [`sao_curve_offsets`] interpolates against, measured in slice-data
    /// bits and whole-picture SSE rather than in slice bytes and dB.
    fn curve_ladder(
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        width: usize,
        height: usize,
    ) -> Vec<CurvePoint> {
        (0..=51)
            .map(|qp| {
                curve_point(
                    SourcePlanes {
                        y,
                        cb,
                        cr,
                        width,
                        height,
                    },
                    qp,
                    ModeSearch::Rdo,
                    true,
                )
            })
            .collect()
    }

    /// What the slice-level acceptance model can and cannot resolve, which is
    /// the measurement [`SAO_ACCEPTANCE_PRECISION_NUM`] is set from.
    ///
    /// The model's threshold is `D(coded) - D(coded_rate + sao_bits)` with the
    /// second term read off a straight line in log-rate against log-distortion
    /// through two measured points. Only the first term is measured; the
    /// second is where the model can be wrong, and this holds one rung of the
    /// ladder out to say by how much.
    ///
    /// For each QP the chord is taken through the ladder's `qp - 1` and
    /// `qp + 1` rungs and used to predict the held-out `qp` rung, at the rate
    /// that rung actually coded. The error is reported the way the decision
    /// would feel it: against the distortion the coarser rung's own step
    /// removes, which is the `reachable` the threshold is built out of, and
    /// again in dB. Both choices make this an upper bound on the shipped
    /// model's error - it spans two quantizer steps where the shipped chord
    /// spans one, and it is evaluated a whole step away from its anchor where
    /// SAO spends a fraction of one, and a log-log chord tracks a convex curve
    /// better on both counts.
    #[test]
    #[ignore = "measurement: the SAO acceptance model's own precision against the ladder"]
    fn measure_sao_acceptance_precision() {
        for (name, width, height, smooth) in [
            ("smooth 64x48", 64usize, 48usize, true),
            ("smooth 128x96", 128, 96, true),
            ("noise 64x48", 64, 48, false),
            ("noise 128x96", 128, 96, false),
        ] {
            let (y, cb, cr) = if smooth {
                smooth_picture(width, height)
            } else {
                picture(width, height)
            };
            let ladder = curve_ladder(&y, &cb, &cr, width, height);
            let mut worst = 0.0f64;
            let mut worst_at = 0;
            for qp in 12..=50usize {
                let (fine, held, coded) = (ladder[qp - 1], ladder[qp], ladder[qp + 1]);
                // The held-out rung has to sit above the coarser one in rate
                // and below it in distortion, or there is no step to predict.
                if held.bits <= coded.bits || held.sse >= coded.sse {
                    continue;
                }
                let sao_bits = held.bits - coded.bits;
                let truth = (coded.sse - held.sse) as f64;
                let Some(predicted) = reachable_sse(fine, coded, qp as i32 + 1, sao_bits) else {
                    continue;
                };
                let relative = (predicted - truth).abs() / truth;
                // The same error where the invariant measures it: how far the
                // predicted reconstruction sits from the measured one.
                let db = 10.0
                    * ((coded.sse as f64 - predicted).max(1.0) / held.sse as f64)
                        .log10()
                        .abs();
                println!(
                    "PRECISION {name} qp {qp}: {sao_bits} bits, reachable {truth:.0} measured, \
                     {predicted:.0} predicted ({:+.2}%, {db:.4} dB)",
                    (predicted / truth - 1.0) * 100.0
                );
                if relative > worst {
                    worst = relative;
                    worst_at = qp;
                }
            }
            println!(
                "PRECISION {name}: worst {:.2}% at qp {worst_at}",
                worst * 100.0
            );
        }
    }

    /// A point on a picture's curve, for the calibration's own unit tests.
    fn curve(bits: u64, sse: u64) -> CurvePoint {
        CurvePoint { sse, bits }
    }

    #[test]
    fn the_slice_level_threshold_is_monotone_in_the_grid_it_judges() {
        // What #287 could not get out of the rule, stated where it is true.
        // The threshold is the distortion the picture's own curve reaches at
        // the rate being judged, and a grid can only be asked for more of it
        // by asking for more bits - so over every probe shape the calibration
        // accepts, and across the whole trust band including both clamps,
        // `sao_threshold_sse` never falls as `sao_bits` rises.
        let coded = curve(8_000, 100_000);
        for (name, fine) in [
            ("a step that buys a little", curve(10_000, 97_000)),
            ("a step that buys a lot", curve(10_000, 40_000)),
            ("a step that buys nearly everything", curve(10_000, 200)),
            ("a wide step", curve(40_000, 30_000)),
            ("a narrow step", curve(8_050, 99_000)),
        ] {
            for qp in [0i32, 12, 26, 37, 51] {
                let mut previous = 0.0f64;
                for sao_bits in 1..=8_000u64 {
                    let threshold = sao_threshold_sse(fine, coded, qp, sao_bits, |_| None);
                    assert!(
                        threshold >= previous,
                        "{name} at qp {qp}: {sao_bits} bits are asked for {threshold:.3} of \
                         squared error, less than the {previous:.3} one fewer bit was asked for"
                    );
                    previous = threshold;
                }
            }
        }

        // And the consequence for a superset grid, which is the form #287
        // wanted: a grid whose extra components cover what the curve charges
        // for their extra bits is accepted wherever its subset is. The
        // multiplier form hides this because it divides an increasing concave
        // threshold by the rate, so check the two against each other on the
        // very numbers #287 read as a contradiction.
        let (qp, fine) = (12, curve(10_000, 60_000));
        let subset = sao_threshold_sse(fine, coded, qp, 72, |_| None);
        let superset = sao_threshold_sse(fine, coded, qp, 104, |_| None);
        assert!(
            superset >= subset,
            "the larger grid was asked for less squared error ({superset:.3}) than the smaller \
             one ({subset:.3})"
        );
        // A subset accepted at 54, and a superset that buys the marginal
        // distortion the extra bits are charged: both accepted.
        let subset_gain = subset.ceil() as u64 + 1;
        let superset_gain = subset_gain + (superset - subset).ceil() as u64 + 1;
        let never = || panic!("the probe ran outside the band");
        for (name, gain, bits) in [
            ("the subset", subset_gain, 72u64),
            ("the superset", superset_gain, 104),
        ] {
            assert!(
                keeps_sao(gain, bits, qp, fine, coded, |_| None),
                "{name} grid ({gain} for {bits} bits) was declined"
            );
        }
        let _ = never;
    }

    #[test]
    fn the_acceptance_model_cannot_resolve_the_margins_it_decides_on() {
        // The measurement `measure_sao_acceptance_precision` prints, pinned on
        // the picture and size #287 read its 0.003 dB failure off, and stated
        // as what it means rather than as a number: the two-point model this
        // rule extrapolates with is wrong by a larger fraction of the
        // distortion it predicts than any margin the rule decides on, so
        // nothing is gained by putting a tolerance around the comparison.
        //
        // Predicting a held-out rung from its neighbors is the model doing
        // its own job with a known answer, and it is an easier job than the
        // shipped one on both counts - a chord over two quantizer steps read
        // one step from its anchor, where the writer's is over one step read a
        // fraction of one from its anchor - so the error here is an upper
        // bound the shipped model is not measured to beat.
        let (width, height) = (128usize, 96usize);
        let (y, cb, cr) = picture(width, height);
        let ladder = curve_ladder(&y, &cb, &cr, width, height);
        let mut worst = 0.0f64;
        let mut worst_at = 0;
        let mut measured = 0;
        for qp in 12..=50usize {
            let (fine, held, coded) = (ladder[qp - 1], ladder[qp], ladder[qp + 1]);
            if held.bits <= coded.bits || held.sse >= coded.sse {
                continue;
            }
            let truth = (coded.sse - held.sse) as f64;
            let Some(predicted) = reachable_sse(fine, coded, qp as i32 + 1, held.bits - coded.bits)
            else {
                continue;
            };
            measured += 1;
            let relative = (predicted - truth).abs() / truth;
            if relative > worst {
                worst = relative;
                worst_at = qp;
            }
        }
        assert!(
            measured > 30,
            "only {measured} rungs of the ladder described a curve, too few to say anything \
             about the model's resolution"
        );
        let bound = SAO_ACCEPTANCE_RESOLUTION_NUM as f64 / SAO_ACCEPTANCE_RESOLUTION_DEN as f64;
        assert!(
            worst > 0.10,
            "the acceptance model predicted every held-out rung to within {:.1}%, so it is far \
             sharper than SAO_ACCEPTANCE_RESOLUTION_NUM records and the constant, the reasoning \
             about the acceptance rule that rests on it, and this test all need re-deriving \
             rather than relaxing",
            worst * 100.0
        );
        assert!(
            worst <= bound,
            "the acceptance model missed the held-out rung at qp {worst_at} by {:.1}%, beyond \
             the {:.0}% SAO_ACCEPTANCE_RESOLUTION_NUM records; re-measure it from \
             measure_sao_acceptance_precision rather than widening the constant to fit",
            worst * 100.0,
            bound * 100.0
        );
    }

    #[test]
    fn the_calibrated_multiplier_charges_more_than_the_secant_it_is_read_off() {
        // The whole reason the calibration interpolates instead of taking the
        // secant's slope: SAO spends a fraction of a quantizer step's rate,
        // and a convex curve is steeper near the coded point than the step's
        // average. Charging the average is what left points under the curve.
        let coded = curve(8_000, 100_000);
        let finer = curve(10_000, 80_000);
        let sao_bits = 400;
        let secant = 256 * (coded.sse - finer.sse) / (finer.bits - coded.bits);
        let calibrated = u64::from(calibrated_sao_lambda_q8(finer, coded, 26, sao_bits));
        assert!(
            calibrated > secant,
            "the interpolated multiplier {calibrated} does not charge more than the secant's \
             {secant}"
        );
        // ...and the closer to the coded point SAO stays, the steeper the
        // stretch of curve it is charged for.
        let nearer = u64::from(calibrated_sao_lambda_q8(finer, coded, 26, sao_bits / 4));
        assert!(
            nearer > calibrated,
            "a smaller SAO rate was charged {nearer}, no more than the larger one's {calibrated}"
        );
    }

    #[test]
    fn a_probe_that_describes_no_curve_falls_back_to_the_closed_form() {
        // Every degenerate two-point measurement: a probe that coded the same
        // bits, one that reconstructed the same picture, one that moved both
        // the wrong way, and an empty slice.
        let coded = curve(8_000, 100_000);
        let fixed = lambda_q8(26);
        for (name, probe) in [
            ("same rate", curve(8_000, 80_000)),
            ("same distortion", curve(10_000, 100_000)),
            ("more bits and more error", curve(10_000, 120_000)),
            ("no slice at all", curve(0, 0)),
        ] {
            assert_eq!(
                calibrated_sao_lambda_q8(probe, coded, 26, 400),
                fixed,
                "{name}: the calibration invented a slope out of it"
            );
        }
        assert_eq!(
            calibrated_sao_lambda_q8(curve(10_000, 80_000), coded, 26, 0),
            fixed,
            "a grid that costs nothing has no per-bit worth to calibrate"
        );
    }

    #[test]
    fn the_calibrated_multiplier_stays_inside_its_band() {
        let fixed = u64::from(lambda_q8(26));
        // A picture whose probe says one step of the quantizer buys almost
        // nothing, and one whose probe says it buys nearly everything.
        let flat = calibrated_sao_lambda_q8(curve(10_000, 99_999), curve(8_000, 100_000), 26, 400);
        let steep = calibrated_sao_lambda_q8(curve(10_000, 1), curve(8_000, 100_000), 26, 400);
        assert_eq!(u64::from(flat), (fixed / SAO_LAMBDA_BAND).max(1));
        assert_eq!(u64::from(steep), fixed * SAO_LAMBDA_BAND);
    }

    #[test]
    fn the_band_settles_the_decisions_that_fall_outside_it() {
        // The band's two ends bound the threshold, so a gain clearing the
        // coarse end is kept and one missing the fine end is declined
        // whatever the probe says. That is what let the probe be skipped
        // before the search started needing it, and it is still the property:
        // both are checked against a probe that would decide the other way,
        // so only the band can be answering.
        let qp = 26;
        let fixed = u64::from(lambda_q8(qp));
        let sao_bits = 256;
        // A curve so steep that a step of the quantizer removes nearly
        // everything, which puts `reachable_sse` far above any gain here...
        let steep = (curve(10_000, 1), curve(8_000, 100_000));
        // ...and one so flat that it removes almost nothing.
        let flat = (curve(10_000, 99_999), curve(8_000, 100_000));
        assert!(
            keeps_sao(
                sao_bits * fixed * SAO_LAMBDA_BAND / 256 + 1,
                sao_bits,
                qp,
                steep.0,
                steep.1,
                |_| None
            ),
            "a gain clearing the band's coarse end was not kept"
        );
        assert!(
            !keeps_sao(
                sao_bits * (fixed / SAO_LAMBDA_BAND) / 256,
                sao_bits,
                qp,
                flat.0,
                flat.1,
                |_| None
            ),
            "a gain missing the band's fine end was not declined"
        );
        // Between them the probe decides, and its answer is used: the same
        // gain is kept against the flat curve and declined against the steep
        // one.
        let inside = sao_bits * fixed / 256;
        assert!(
            keeps_sao(inside, sao_bits, qp, flat.0, flat.1, |_| None),
            "a gain inside the band was declined against a curve a step of the quantizer \
             barely moves"
        );
        assert!(
            !keeps_sao(inside, sao_bits, qp, steep.0, steep.1, |_| None),
            "a gain inside the band was kept against a curve a step of the quantizer \
             clears outright"
        );
    }

    #[test]
    fn every_accepted_sao_point_sits_on_the_writers_own_curve() {
        // The property the calibrated multiplier exists for, and the one the
        // fixed lambda could not hold: wherever the writer decides SAO is
        // worth its syntax, the point it lands on is at least as good as
        // spending the same bits on a finer quantizer instead. Both pictures
        // at both sizes over the whole sweep, because the fixed lambda's two
        // failures were on one picture at one QP and a decision that is only
        // right where it was measured is not a decision.
        for (name, width, height, smooth) in [
            ("smooth 64x48", 64usize, 48usize, true),
            ("smooth 128x96", 128, 96, true),
            ("noise 64x48", 64, 48, false),
            ("noise 128x96", 128, 96, false),
        ] {
            let (y, cb, cr) = if smooth {
                smooth_picture(width, height)
            } else {
                picture(width, height)
            };
            let sweep: Vec<i32> = (12..=51).collect();
            let accepted = sao_curve_offsets(&y, &cb, &cr, width, height, &sweep);
            assert!(
                !accepted.is_empty(),
                "{name}: the writer accepted SAO nowhere in the sweep, so the \
                 measurement asserts nothing"
            );
            for (qp, bytes, delta) in accepted {
                assert!(
                    delta >= 0.0,
                    "{name} qp {qp}: the accepted SAO point ({bytes} bytes) sits {delta:+.3} dB \
                     below the SAO-off writer's own curve at the same rate"
                );
            }
        }
    }

    #[test]
    fn the_sao_pass_is_worth_taking_where_the_writer_takes_it() {
        // The gain the changelog records, at the two operating points the
        // decision actually accepts: a fine QP on smooth content, where the
        // quantizer leaves ringing along every edge for edge offset to pull
        // back, and a coarse one on the noise-carrying picture, where §8.7.2
        // declined most edges and left the error for §8.7.3.
        for (name, (y, cb, cr), qp, floor) in [
            ("smooth 64x48", smooth_picture(64, 48), 12i32, 0.7f64),
            ("smooth 128x96", smooth_picture(128, 96), 12, 0.85),
            ("noise 64x48", picture(64, 48), 37, 0.2),
            ("noise 128x96", picture(128, 96), 37, 0.3),
        ] {
            let (width, height) = if name.ends_with("128x96") {
                (128, 96)
            } else {
                (64, 48)
            };
            let ((off_bytes, off_psnr), (on_bytes, on_psnr)) =
                sao_on_off(&y, &cb, &cr, width, height, qp);
            let gain = on_psnr - off_psnr;
            assert!(
                gain > floor,
                "{name} qp {qp}: SAO moved whole-picture PSNR by only {gain:+.3} dB"
            );
            assert!(
                on_bytes > off_bytes,
                "{name} qp {qp}: SAO coded {on_bytes} bytes against {off_bytes} without paying \
                 for its own syntax — the sao( ) structures are not reaching the slice"
            );
        }
    }

    #[test]
    fn the_sao_pass_is_declined_when_it_would_not_clear_its_own_syntax() {
        // The other half of the decision, and the reason SAO can be left on
        // unconditionally. Every CTB pays a sao( ) structure whether or not
        // the search found anything for it, so a picture the search finds
        // nothing in must come out as the deblocked one did, to the byte:
        // `slice_sao_luma_flag == 0` suppresses §7.3.8.3 entirely.
        let (width, height) = (64, 48);
        let (y, cb, cr) = smooth_picture(width, height);
        let mut declined = 0;
        for qp in [26i32, 37, 44, 51] {
            let ((off_bytes, off_psnr), (on_bytes, on_psnr)) =
                sao_on_off(&y, &cb, &cr, width, height, qp);
            if on_bytes == off_bytes {
                declined += 1;
                assert_eq!(
                    on_psnr, off_psnr,
                    "qp {qp}: the slice is the deblocked one's size but not its picture"
                );
            }
        }
        assert!(
            declined > 0,
            "the slice-level decision never declined SAO — the rate test is not reached"
        );
    }

    #[test]
    fn the_sao_pass_never_costs_the_writer_quality() {
        // Whatever the decision does, it may not make the picture worse: the
        // per-CTB search only signals offsets that reduce that CTB's squared
        // error, and the slice-level test reverts the whole pass when the
        // total does not clear its rate.
        for (name, (y, cb, cr)) in [
            ("noise", picture(64, 48)),
            ("smooth", smooth_picture(64, 48)),
        ] {
            for qp in [12i32, 20, 26, 32, 37, 44, 51] {
                let ((off_bytes, off_psnr), (on_bytes, on_psnr)) =
                    sao_on_off(&y, &cb, &cr, 64, 48, qp);
                assert!(
                    on_psnr >= off_psnr,
                    "{name} qp {qp}: SAO cost {:+.3} dB of whole-picture PSNR",
                    on_psnr - off_psnr
                );
                assert!(
                    on_bytes as f64 <= off_bytes as f64 * 1.15,
                    "{name} qp {qp}: SAO cost {on_bytes} bytes against {off_bytes}, more than the \
                     measured worst case"
                );
            }
        }
    }

    #[test]
    fn the_access_unit_signals_sao_as_enabled() {
        // The reconstruction is only the decoder's if the parameter sets ask
        // the decoder for the same filter, so read the flag back off the
        // emitted SPS rather than trusting the writer.
        let (width, height) = (64, 48);
        let (y, cb, cr) = smooth_picture(width, height);
        let (au, _) = encode_idr_residual_au(&y, &cb, &cr, width, height, 12).unwrap();
        let sps = crate::engine::nal::collect_nal_units(&au)
            .expect("the access unit parses")
            .into_iter()
            .find(|nal| nal.header.nal_unit_type == 33)
            .expect("the access unit carries an SPS");
        let parsed = crate::engine::sps::SeqParameterSet::parse(&sps.rbsp).expect("SPS parses");
        assert!(
            parsed.sample_adaptive_offset_enabled_flag,
            "the writer's SPS still disables SAO"
        );
    }

    #[test]
    fn rejects_bad_geometry_and_out_of_range_qp() {
        let (y, cb, cr) = picture(32, 32);
        assert!(encode_idr_residual_au(&y, &cb, &cr, 30, 32, 26).is_err());
        assert!(encode_idr_residual_au(&y, &cb, &cr, 32, 32, -1).is_err());
        assert!(encode_idr_residual_au(&y, &cb, &cr, 32, 32, 52).is_err());
        assert!(encode_idr_residual_au(&y, &cb, &y, 32, 32, 26).is_err());
    }

    #[test]
    fn rejects_references_out_of_output_order() {
        let (y, cb, cr) = picture(32, 32);
        let (_, recon) = encode_idr_residual_au(&y, &cb, &cr, 32, 32, 26).unwrap();
        let at = |poc| ReferencePicture {
            picture: &recon,
            poc,
        };
        let inter = |poc, prediction| {
            encode_inter_residual_au(&y, &cb, &cr, 32, 32, 26, false, poc, prediction)
        };
        // A P picture after its reference, and a B picture between its two.
        assert!(inter(2, Prediction::P(at(0))).is_ok());
        assert!(
            inter(
                1,
                Prediction::B {
                    past: at(0),
                    future: at(2)
                }
            )
            .is_ok()
        );
        // Anything else names a reference the slice cannot.
        assert!(inter(2, Prediction::P(at(2))).is_err());
        assert!(inter(1, Prediction::P(at(3))).is_err());
        assert!(inter(0, Prediction::P(at(0))).is_err());
        assert!(
            inter(
                3,
                Prediction::B {
                    past: at(0),
                    future: at(2)
                }
            )
            .is_err()
        );
        assert!(
            inter(
                1,
                Prediction::B {
                    past: at(2),
                    future: at(0)
                }
            )
            .is_err()
        );
        assert!(inter(1, Prediction::P(at(-1))).is_err());
        // A stream sized for more B pictures than the smallest DPB holds.
        assert!(
            encode_idr_residual_au_reordered(&y, &cb, &cr, 32, 32, 26, false, MAX_B_PICTURES)
                .is_ok()
        );
        assert!(
            encode_idr_residual_au_reordered(&y, &cb, &cr, 32, 32, 26, false, MAX_B_PICTURES + 1)
                .is_err()
        );
    }
}
