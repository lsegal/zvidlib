//! SIMD kernels for the two scalar stages of encoder-side reconstruction.
//!
//! [`crate::engine::encoder::recon`] spends nearly all of its time in two
//! per-sample loops, neither of which is one of the decoder's already-vectorized
//! in-loop filter kernels:
//!
//! - the §8.6.6 reconstruction loop `recSamples = Clip1( predSamples +
//!   resSamples )`, run over every plane of every prediction partition, and
//! - the encoder-side §8.7.3 SAO parameter search, which classifies every
//!   sample of every CTB into a §8.7.3.2 edge category once per candidate
//!   edge-offset class — four full passes over the picture before the filter
//!   itself runs.
//!
//! The search's band-offset half (`band_offset_row`) is a dispatch site here
//! too, and the answer there depends on the instruction set: its 32-way scatter
//! is not something SSE4.1, AVX2 or NEON can express, so only the
//! classification in front of it vectorizes. That is enough on x86_64, where
//! the SSE4.1 and AVX2 kernels measured ahead of the reference, and not enough
//! on NEON, where both shapes measured below parity and the arm stays scalar.
//! That kernel's documentation carries the numbers for both.
//!
//! Both are dispatched here through cached runtime CPU feature detection
//! ([`isa`]) to an SSE4.1 or AVX2 implementation on `x86_64`, a NEON
//! implementation on `aarch64`, or the portable scalar reference everywhere
//! else, exactly as [`crate::engine::encoder::rdcost`] does for the
//! distortion metrics. The crate-wide [`crate::simd::set_override`] is
//! consulted ahead of the cached probe, so this module appears in
//! `crate::simd::active_by_site` as `hevc_recon` and the benchmark harness's
//! override guard covers it.
//!
//! Every vectorized path is bit-identical to the scalar one: the reconstruction
//! kernel's intermediates all fit in 16 bits at 8-bit depth, and the SAO search
//! accumulates in 32-bit lanes over runs no longer than one CTB row, so no
//! vector path can round or saturate where the scalar one does not. Enabling
//! SIMD therefore changes only how fast a picture reconstructs, never the
//! reconstruction itself or which SAO parameters the encoder signals.

/// The bit depth the reconstruction kernel clips to, matching the encoder's
/// fixed 8-bit geometry.
const BIT_DEPTH_MAX: i32 = 255;

// The instruction set the reconstruction kernels run on, and its cached, override-aware
// detection, are the distortion metrics' in `rdcost`: both modules vectorize over the same
// backends.
#[cfg(target_arch = "aarch64")]
use super::rdcost::ISA_NEON;
use super::rdcost::isa_code;
#[cfg(target_arch = "x86_64")]
use super::rdcost::{ISA_AVX2, ISA_SSE41};
pub use super::rdcost::{Isa, isa};

/// One row kernel per instruction set [`dispatch_row`] can route a row to: each writes
/// `dst` from two operand rows of the same length.
struct RowKernels<T> {
    #[cfg(target_arch = "x86_64")]
    avx2: unsafe fn(&mut [i32], &[T], &[T]),
    #[cfg(target_arch = "x86_64")]
    sse41: unsafe fn(&mut [i32], &[T], &[T]),
    #[cfg(target_arch = "aarch64")]
    neon: unsafe fn(&mut [i32], &[T], &[T]),
    scalar: fn(&mut [i32], &[T], &[T]),
}

/// Runs `kernels` on the cached instruction set.
///
/// Callers must have checked that `a` and `b` are as long as `dst`. Always inlined, so with a
/// `const` kernel table every arm is a direct call, exactly as a hand-written match would be.
#[inline(always)]
fn dispatch_row<T>(kernels: &RowKernels<T>, dst: &mut [i32], a: &[T], b: &[T]) {
    match isa_code() {
        #[cfg(target_arch = "x86_64")]
        ISA_AVX2 => {
            // SAFETY: the lengths agree, and this arm is only reachable after
            // `is_x86_feature_detected!("avx2")` or an override clamped to an
            // available instruction set.
            unsafe { (kernels.avx2)(dst, a, b) }
        }
        #[cfg(target_arch = "x86_64")]
        ISA_SSE41 => {
            // SAFETY: as above, with SSE4.1 detected.
            unsafe { (kernels.sse41)(dst, a, b) }
        }
        #[cfg(target_arch = "aarch64")]
        ISA_NEON => {
            // SAFETY: the lengths agree, and NEON is part of the aarch64
            // baseline this code is compiled for.
            unsafe { (kernels.neon)(dst, a, b) }
        }
        _ => (kernels.scalar)(dst, a, b),
    }
}

const RECONSTRUCT_ROW_KERNELS: RowKernels<u8> = RowKernels {
    #[cfg(target_arch = "x86_64")]
    avx2: x86::reconstruct_row_avx2,
    #[cfg(target_arch = "x86_64")]
    sse41: x86::reconstruct_row_sse41,
    #[cfg(target_arch = "aarch64")]
    neon: neon::reconstruct_row,
    scalar: reconstruct_row_scalar,
};

const ADD_CLIP_ROW_KERNELS: RowKernels<i32> = RowKernels {
    #[cfg(target_arch = "x86_64")]
    avx2: x86::add_clip_row_avx2,
    #[cfg(target_arch = "x86_64")]
    sse41: x86::add_clip_row_sse41,
    #[cfg(target_arch = "aarch64")]
    neon: neon::add_clip_row,
    scalar: add_clip_row_scalar,
};

/// One row of §8.6.6 reconstruction: `dst = Clip1( pred + (src − pred) )`.
///
/// `pred` is the prediction the encoder formed for this run of samples and
/// `src` the co-located source run, so `src − pred` is the residual this
/// lossless writer codes. The subtraction and the add back are kept as written
/// rather than folded away, because a quantizing writer would round-trip the
/// residual between them and only the middle of this expression would change.
///
/// # Panics
/// Panics unless all three slices have the same length.
pub(crate) fn reconstruct_row(dst: &mut [i32], src: &[u8], pred: &[u8]) {
    assert_eq!(dst.len(), src.len(), "destination and source rows differ");
    assert_eq!(
        dst.len(),
        pred.len(),
        "destination and prediction rows differ"
    );
    dispatch_row(&RECONSTRUCT_ROW_KERNELS, dst, src, pred);
}

/// The portable reference for [`reconstruct_row`].
pub(crate) fn reconstruct_row_scalar(dst: &mut [i32], src: &[u8], pred: &[u8]) {
    for ((d, &s), &p) in dst.iter_mut().zip(src.iter()).zip(pred.iter()) {
        let predicted = i32::from(p);
        let residual = i32::from(s) - predicted;
        *d = (predicted + residual).clamp(0, BIT_DEPTH_MAX);
    }
}

/// One row of §8.6.6 reconstruction from an already-coded residual:
/// `dst = Clip1( pred + coded )`.
///
/// This is the quantizing writer's half of the same §8.6.6 loop
/// [`reconstruct_row`] runs for the lossless one. There the residual is the
/// exact `src − pred` and can be recovered from two byte runs; here it has
/// already been round-tripped through the §8.6.4 forward transform, §8.6.3
/// quantization and the decoder's own §8.6.2 reconstruction, so both operands
/// arrive as `i32` runs and the sum no longer fits the 16-bit lanes
/// [`reconstruct_row`] uses. The kernels below therefore stay in 32-bit lanes,
/// which is exact for any `coded` a decoder can produce.
///
/// # Panics
/// Panics unless all three slices have the same length.
pub(crate) fn add_clip_row(dst: &mut [i32], pred: &[i32], coded: &[i32]) {
    assert_eq!(
        dst.len(),
        pred.len(),
        "destination and prediction rows differ"
    );
    assert_eq!(
        dst.len(),
        coded.len(),
        "destination and residual rows differ"
    );
    dispatch_row(&ADD_CLIP_ROW_KERNELS, dst, pred, coded);
}

/// The portable reference for [`add_clip_row`].
pub(crate) fn add_clip_row_scalar(dst: &mut [i32], pred: &[i32], coded: &[i32]) {
    for ((d, &p), &c) in dst.iter_mut().zip(pred.iter()).zip(coded.iter()) {
        *d = (p + c).clamp(0, BIT_DEPTH_MAX);
    }
}

/// Per-category error sums and sample counts for one run of the §8.7.3.2
/// edge-offset classification, indexed by `SaoOffsetVal` category `1..=4`.
///
/// Index 0 is unused and always zero, matching the `SaoOffsetVal` layout the
/// caller signals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EdgeStats {
    /// Summed `source − reconstruction` error per category.
    pub sums: [i64; 5],
    /// Number of samples per category.
    pub counts: [i64; 5],
}

/// Classifies one horizontal run of samples into §8.7.3.2 edge categories and
/// accumulates the source-versus-reconstruction error of each into `stats`.
///
/// `here` is the run of reconstructed samples, `a` and `b` the two co-located
/// neighbor runs the edge-offset class selects, and `src` the co-located
/// source samples. The caller is responsible for trimming the run to the
/// samples whose neighbors lie inside the plane, which is why no bounds
/// handling appears here: `edgeIdx == 2` (category 0) contributes nothing and
/// is the only sample class this kernel drops.
///
/// # Panics
/// Panics unless all four slices have the same length.
pub(crate) fn edge_offset_row(
    here: &[i32],
    a: &[i32],
    b: &[i32],
    src: &[u8],
    stats: &mut EdgeStats,
) {
    assert_eq!(here.len(), a.len(), "run and first neighbor differ");
    assert_eq!(here.len(), b.len(), "run and second neighbor differ");
    assert_eq!(here.len(), src.len(), "run and source differ");
    match isa_code() {
        #[cfg(target_arch = "x86_64")]
        ISA_AVX2 => {
            // SAFETY: the lengths agree, and this arm is only reachable with
            // AVX2 available.
            unsafe { x86::edge_offset_row_avx2(here, a, b, src, stats) }
        }
        #[cfg(target_arch = "x86_64")]
        ISA_SSE41 => {
            // SAFETY: as above, with SSE4.1 detected.
            unsafe { x86::edge_offset_row_sse41(here, a, b, src, stats) }
        }
        #[cfg(target_arch = "aarch64")]
        ISA_NEON => {
            // SAFETY: the lengths agree, and NEON is part of the aarch64
            // baseline this code is compiled for.
            unsafe { neon::edge_offset_row(here, a, b, src, stats) }
        }
        _ => edge_offset_row_scalar(here, a, b, src, stats),
    }
}

/// §8.7.3.2 `edgeIdx` for one sample, remapped to its `SaoOffsetVal` category
/// index (1..=4), or `None` for category 0.
#[inline]
fn category(here: i32, a: i32, b: i32) -> Option<usize> {
    let edge_idx = 2 + (here - a).signum() + (here - b).signum();
    // §8.7.3.2: edgeIdx 0/1/2/3/4 maps to categories 1, 2, 0, 3, 4.
    match edge_idx {
        0 => Some(1),
        1 => Some(2),
        3 => Some(3),
        4 => Some(4),
        _ => None,
    }
}

/// The portable reference for [`edge_offset_row`].
pub(crate) fn edge_offset_row_scalar(
    here: &[i32],
    a: &[i32],
    b: &[i32],
    src: &[u8],
    stats: &mut EdgeStats,
) {
    for i in 0..here.len() {
        let Some(category) = category(here[i], a[i], b[i]) else {
            continue;
        };
        stats.sums[category] += i64::from(src[i]) - i64::from(here[i]);
        stats.counts[category] += 1;
    }
}

/// Per-band error sums and sample counts for one run of the §8.7.3.2
/// band-offset classification, indexed by the band index
/// `sample >> (bitDepth − 5)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BandStats {
    /// Summed `source − reconstruction` error per band.
    pub sums: [i64; 32],
    /// Number of samples per band.
    pub counts: [i64; 32],
}

/// §8.7.3.2 `bandShift`: the reconstruction's top five bits index the 32 bands,
/// which at this module's fixed 8-bit geometry is a shift of three.
const BAND_SHIFT: i32 = 3;

/// Classifies one horizontal run of reconstructed samples into §8.7.3.2 bands
/// and accumulates the source-versus-reconstruction error of each into `stats`.
///
/// `here` is the run of reconstructed samples and `src` the co-located source
/// samples. Every sample lands in exactly one of the 32 bands, so unlike
/// [`edge_offset_row`] nothing is dropped and the counts sum to the run length.
///
/// The band index clamps the reconstruction into the 8-bit range before
/// shifting, but the error is taken against the unclamped sample.
///
/// # This is a dispatch site with no vector arm, and that is the measured result
///
/// Unlike [`edge_offset_row`], every arm below resolves to the scalar
/// reference. The band search is not a 5-way classification like the edge
/// search is — it is a 32-way *scatter*, and none of the instruction sets this
/// module targets can express one. SSE4.1, AVX2 and NEON have no scatter, and
/// masking 32 accumulators per vector costs far more than the four to eight
/// dependent read-modify-writes it would replace. What is left to vectorize is
/// only the classification in front of the scatter — the clamp, the shift and
/// the widened subtraction — which is a minority of the work.
///
/// Both shapes that leaves were written and measured on an Apple Silicon host,
/// against this scalar reference over L1-resident runs of 16, 64, 256 and 1024
/// samples, best of interleaved rounds, and measured a second time from a
/// standalone harness to check the first:
///
/// | NEON shape | ratio to scalar |
/// |---|---|
/// | classify into staging buffers, then scatter the buffers | 0.42-1.30x |
/// | classify and scatter straight out of the vector lanes | 0.44-1.24x |
///
/// Neither shape separates from the scalar reference. Both straddle 1.00x by
/// less than the spread between repeats of the same measurement on this
/// contended host — the ranges above are run-to-run noise around parity, not a
/// speedup at one run length and a slowdown at another, and repeating the
/// 64-sample point alone moved each shape across most of its range. That is
/// the same answer the whole-picture `hevc_encode_640x352_reconstruct` group
/// gave, where the NEON arm did not improve.
///
/// The staging round trip in particular costs more than the classification it
/// vectorizes, and extracting the lanes only replaces four stores with four
/// lane reads in front of the same four dependent read-modify-writes. Neither
/// was worth landing on NEON, so `aarch64` still resolves to the scalar
/// reference here, the way
/// [`crate::engine::simd::combine_weighted`] does on the instruction sets
/// where its kernel measured below parity.
///
/// # x86_64 separates in isolation and not in the encoder
///
/// The site was kept rather than the call inlined into
/// [`crate::engine::encoder::recon`] so the band search stayed a named
/// `hevc_recon` dispatch point with a bit-exactness harness pointed at it, on
/// the argument that the NEON result was measured rather than universal. The
/// same two shapes were therefore timed on x86_64, and the answer depends on
/// which benchmark is asked.
///
/// **In isolation the classification does pay.** Timed by
/// `bench_band_offset_row` across five CPU models, nine `ubuntu-latest` draws
/// plus two `macos-15-intel` ones, best of nine interleaved rounds per draw and
/// grouped by CPU model - the pool draws several models and they disagree by
/// more than the effect, so an average across it answers nothing. Ratio of the
/// lane-scatter shape to this scalar reference, at the run lengths #305 used:
///
/// | CPU model | 16 | 64 | 256 | 1024 |
/// |---|---|---|---|---|
/// | Intel Xeon 6973P-C (AVX2) | 1.16x | 1.53x | 1.53x | 1.51x |
/// | Intel Xeon Platinum 8573C (AVX2) | 1.16x | 1.28x | 1.44x | 1.39x |
/// | Intel Core i7-8700B (AVX2) | 1.11x | 1.25x | 1.28x | 1.30x |
/// | AMD EPYC 7763 (AVX2) | 1.24x | 1.13x | 1.10x | 1.10x |
/// | AMD EPYC 9V74 (AVX2) | 1.23x | 0.97-1.02x | 1.01x | 0.97x |
///
/// Each row reproduces to about ±0.02 across that model's independent draws.
/// Four of the five models separate at every length, by 1.10x to 1.53x, and the
/// SSE4.1 shape is ahead of scalar on every model at every length (1.02-1.45x).
/// On that measurement alone the kernel is worth landing.
///
/// **In the encoder it does not.** The whole-picture
/// `hevc_encode_640x352_reconstruct` group was then run as a paired
/// branch-against-base comparison - both trees built and timed on the same
/// host, interleaved within a round, five rounds per draw, twelve draws across
/// five models - with the group's own scalar arm as the control, since that arm
/// resolves to this reference in both trees and so has to read 1.00x. It does,
/// to within ±0.02 everywhere. The kernel arms do not improve:
///
/// | CPU model | draws | `avx2` | `sse4.1` | `scalar` (control) |
/// |---|---|---|---|---|
/// | Intel Xeon Platinum 8573C | 1 | 1.00x | 1.01x | 1.01x |
/// | Intel Xeon Platinum 8370C | 2 | 1.01x | 1.00-1.02x | 1.00x |
/// | Intel Core i7-8700B | 1 | 0.99-1.00x | 1.01-1.02x | 1.00-1.02x |
/// | AMD EPYC 7763 | 5 | 0.97-0.99x | 0.95-0.98x | 0.99-1.00x |
/// | AMD EPYC 9V74 | 3 | 0.94-0.95x | 0.95x | 1.00x |
///
/// On the Intel parts the kernel is invisible against its own control; on both
/// AMD parts it is a 2% to 6% *regression*, reproducing across independent
/// draws with every round signed the same way, and well outside what the
/// control moves by. So the shape that reads 1.10-1.53x in a loop of its own
/// buys nothing where the encoder calls it, and on Zen costs more than it
/// saves.
///
/// The two benchmarks measure different things, and the encoder's is the one
/// that decides. `bench_band_offset_row` calls the kernel back-to-back over one
/// L1-resident run of up to 1024 samples with `stats` hot and the call fully
/// predicted; the encoder calls it once per CTB row, so 16 to 64 samples, in
/// between the rest of reconstruction. The leading explanation for the
/// remaining gap - that a `#[target_feature]` kernel cannot be inlined into the
/// caller the way this reference can, so the per-call overhead lands on a run
/// too short to amortize it - is consistent with the isolated win being
/// smallest at 16 samples, but it was not itself measured and is not the reason
/// the kernel is unlanded. The measured whole-picture result is.
///
/// **#382 has since measured both of those candidate causes, and neither is the
/// reason.** The band search is 23-29% of this group's `avx2` arm rather than a
/// negligible share, and calling the kernel once per CTB instead of once per
/// row is a *larger* regression than calling it per row. See
/// [`band_offset_rect`] for both figures and for where a future attempt should
/// start instead.
///
/// **No x86_64 kernel is dispatched to**, the same call
/// [`crate::engine::simd::combine_weighted`] got at four lanes and the
/// same one #305 made for NEON. Both x86 shapes stay behind `#[cfg(test)]` as
/// the measurement apparatus, asserted bit-exact so the figures above are
/// figures for kernels that would be correct to land.
///
/// AVX-512 was timed too, since `ubuntu-latest` turned out to draw AVX-512CD
/// hosts, and it does not separate even in isolation. Resolving the scatter's
/// duplicate indices with `vpconflictd` reads **0.42-0.56x** on every host that
/// can run it: the conflict-resolving pointer chase costs more than the
/// read-modify-writes it removes, at 32 bands over 16 lanes where duplicates
/// are rare. Merely widening the classification to 512 bits reads 1.14-1.52x on
/// the Intel parts but **0.21-0.30x** on Zen 5, whose double-pumped AVX-512
/// makes the wider classification a large loss.
///
/// # Panics
/// Panics unless the run and the source are the same length.
pub(crate) fn band_offset_row(here: &[i32], src: &[u8], stats: &mut BandStats) {
    assert_eq!(here.len(), src.len(), "run and source differ");
    // Every arm resolves here: NEON measured below parity in isolation, and the
    // x86 kernels that do separate in isolation do not separate in the encoder.
    // See above for both measurements.
    band_offset_row_scalar(here, src, stats);
}

/// One CTB of the §8.7.3.2 band classification, dispatched once for the whole
/// rectangle rather than once per row.
///
/// # The call shape #382 measured
///
/// [`band_offset_row`] records that the lane-scatter kernel reads 1.10-1.53x
/// against the scalar reference in `bench_band_offset_row` and 1.00x (Intel) to
/// 0.94-0.99x (AMD) in `hevc_encode_640x352_reconstruct`, and names two
/// candidate causes it could not separate: a `#[target_feature]` call the
/// compiler cannot inline, landing on a 16-to-64-sample run too short to
/// amortize it, or a band search too small a share of a reconstruction for any
/// ratio on it to show.
///
/// #382 measured both, and **neither survives.**
///
/// The share was taken by timing the reconstruction group with the band half of
/// the search skipped - that is what `hevc_encode_*_reconstruct_no_band_search`
/// exists for - on six `ubuntu-latest` draws and one `macos-15-intel`, five
/// interleaved rounds each. The band search is **23-29% of this group's `avx2`
/// arm** on every CPU model timed, against a 1-6% round-to-round spread. A
/// 1.10-1.53x on work that large is several percent end to end, which the
/// harness resolves; it did not appear, so the denominator is not the problem.
///
/// The call shape was then tested by *being* this entry: the rows of a CTB are
/// walked inside one `#[target_feature]` entry, so a 16x16 luma CTB pays one
/// non-inlinable call rather than sixteen and an 8x8 chroma CTB one rather than
/// eight, over the same lane-scatter body. Paired branch-against-base, both
/// trees built and timed on one host, interleaved within a round:
///
/// | CPU model | draws | `avx2` | `sse4.1` | `scalar` (control) |
/// |---|---|---|---|---|
/// | Intel Xeon Platinum 8573C | 1 | 1.023x | 1.015x | 1.010x |
/// | AMD EPYC 7763 | 6 | 0.966-1.003x | 0.993-1.007x | 1.001-1.015x |
/// | AMD EPYC 9V74 | 5 | 0.872-0.891x | 0.974-0.992x | 1.006-1.008x |
///
/// **It is worse, not better.** On Zen 5 the once-per-CTB shape reads
/// 0.872-0.891x across five draws where the once-per-row shape read
/// 0.94-0.95x: removing fifteen of every sixteen calls made the kernel *more*
/// expensive, which is the opposite of what a call-overhead account predicts.
/// On Intel it does not separate from its own control, the same answer the
/// per-row shape gave.
///
/// So the site is not what is costing the kernel its isolated win. What the two
/// measurements together say is that `bench_band_offset_row` does not measure
/// the encoder's work - it runs one L1-resident run of up to 1024 samples back
/// to back with `stats` hot and the branch fully predicted, where this loop
/// classifies CTB windows of a picture-sized plane interleaved with prediction,
/// the transform round trip and two in-loop filters, reloading `stats` per CTB.
/// **A third call shape is not what would make that transfer**; the untested
/// idea is a different decomposition, one keeping the 32-band accumulators in
/// registers across a whole CTB rather than in 32 memory slots re-read per row,
/// and that is a different kernel rather than this one re-shaped.
///
/// # That decomposition has now been written and measured, and it is a null
/// result. This site is closed.
///
/// #406 built it. Three shapes, all asserted bit-exact against
/// [`band_offset_row_scalar`] under every `simd::set_override` pin over strided
/// rectangles by `the_x86_narrow_band_rect_kernels_match_the_row_reference`:
///
/// - [`band_offset_rect_narrow_scalar`], the portable control, which narrows and
///   splits the accumulators and vectorizes nothing, so the measurement can
///   attribute a result to the accumulator rather than to the classification;
/// - [`x86::band_offset_rect_avx2_narrow`] and its SSE4.1 twin, which are
///   [`x86::band_offset_row_avx2_lanes`]'s classification and lane scatter over
///   [`NarrowBandStats`] instead of two `[i64; 32]` arrays;
/// - [`x86::band_offset_rect_avx2_transposed`], which is the register-resident
///   shape proper — a masked pass per band with the histogram in `ymm`
///   registers, no memory histogram and no scatter at all.
///
/// **The occupancy the transposed shape needs was measured first**, in
/// `crates/zvidlib-hevc-encoder/tests/sao_band_occupancy.rs`, because that
/// shape's cost is proportional to the bands it visits and only the band
/// *range* is derivable at a price it can pay. Real video is sparse: over
/// 168,840 CTBs of the bundled 1080p sample the mean range is 6.4 and 38.4% of
/// CTBs occupy 4 bands or fewer. The synthetic content
/// `hevc_encode_640x352_reconstruct` searches is not, because its luma wraps a
/// gradient at `& 0xff` — mean range 15.5, nothing at all at 8 or below, while
/// its chroma is 3.4 everywhere. So the one shape with a sparse-CTB advantage
/// has no sparse luma CTB to take it on in the group that decides.
///
/// **Narrowing the accumulators is a loss on its own, which is the opposite of
/// the premise.** `bench_band_offset_rect` times the two rectangles this entry
/// is actually called with, a 16x16 luma CTB and an 8x8 chroma CTB, including
/// the per-CTB zeroing and fold a whole-CTB accumulator has to pay and a
/// per-row one does not. Intel Core i9-10850K, minimum of 15 interleaved
/// rounds, reproducing to ±0.03 across independent runs:
///
/// | arm | luma 16x16 | chroma 8x8 |
/// |---|---|---|
/// | rows (reference) | 1.00x | 1.00x |
/// | lane scatter into `BandStats` (#340's kernel) | 1.07-1.09x | 0.98-1.02x |
/// | narrow scalar control | 0.80-0.81x | 0.66-0.70x |
/// | avx2 narrow | 0.99-1.03x | 0.77-0.80x |
/// | avx2 narrow, fold deleted | 1.06-1.11x | 0.94-0.99x |
/// | avx2 transposed | 0.84-0.86x | 0.61-0.65x |
/// | avx2 transposed, 4-band range | 1.05-1.13x | 0.62-0.65x |
///
/// Read the control row first. Narrowing and splitting the accumulators, with
/// no vector unit involved at all, reads **0.66-0.81x** — the narrow histogram
/// costs more than the width it saves, and `u16` counts were worse again than
/// the `u32` the table was taken at. The `fold deleted` row is the ceiling: it
/// prices away the one cost this shape adds that a per-row `BandStats` does not,
/// so no rewiring of [`crate::engine::encoder::recon::band_stats`] to
/// consume [`NarrowBandStats`] directly could beat it. Even there the narrow
/// kernel reads 1.06-1.11x on luma and 0.94-0.99x on chroma, against a
/// wide-scatter kernel already at 1.07-1.09x and 0.98-1.02x in the same rounds.
/// **It is not distinguishable from the kernel #340 measured and #382 showed
/// does not transfer**, and the transposed shape is behind both except on a
/// 4-band luma CTB the deciding content does not contain.
///
/// **And it does not separate in the encoder either**, which is the criterion
/// the last two attempts failed. Paired branch-against-base, both trees built
/// and timed on one host and interleaved within a round, five rounds per draw,
/// with this entry dispatching to the narrow kernels in the branch and to the
/// row reference in the base. The `scalar` arm is the control: it resolves to
/// the same row reference in both trees, so it has to read 1.00x.
///
/// | CPU model | draws | `avx2` | `sse4.1` | `scalar` (control) |
/// |---|---|---|---|---|
/// | Intel Xeon Platinum 8573C | 2 | 1.006-1.012x | 1.000-1.006x | 1.000-1.001x |
/// | AMD EPYC 7763 64-Core | 2 | 0.991-1.005x | 0.977-0.998x | 0.999-1.001x |
/// | AMD EPYC 9V74 80-Core (Zen 5) | 3 | **0.959-0.965x** | 0.967-0.980x | 1.002-1.005x |
/// | Intel Core i9-10850K (local) | 1 | 0.978x | 1.003x | 1.000x |
///
/// **Nothing separates, and on Zen 5 it is a reproducible regression.** On both
/// Intel parts and on EPYC 7763 every arm sits inside a band its own control is
/// already inside. On EPYC 9V74 the `avx2` arm reads 0.959-0.965x across three
/// independent draws, every round signed the same way, against controls of
/// 1.002-1.005x — the same signature #340's per-row shape (0.94-0.95x on Zen 5)
/// and #382's per-CTB shape (0.872-0.891x) both produced. A ninth leg on an
/// Intel Xeon 6973P-C is discarded rather than reported: its control read
/// 0.975x. See `benches/README.md` for the full record.
///
/// **Do not spend a fourth attempt on this dispatch site.** Three shapes across
/// three issues now agree, and the reason is not any of the three causes that
/// were guessed: it is not the denominator (#382 measured the band search at
/// 23-29% of this group's `avx2` arm), not the call shape (#382 measured
/// once-per-CTB as worse than once-per-row), and not the accumulator width
/// (#406 measured narrowing as a loss before any vector unit is involved). What
/// is left is that a 32-way scatter over a CTB is already near what this
/// classification costs, and the isolated harness's 1.10-1.53x is a figure for a
/// loop the encoder does not run.
///
/// This entry is therefore kept, resolving to the scalar reference on every
/// instruction set, so the site keeps a named dispatch point with a
/// bit-exactness harness pointed at it. All five x86 rect kernels stay
/// `#[cfg(test)]` beside the six once-per-row candidates, asserted bit-exact, as
/// the apparatus these figures were taken with.
///
/// `here_stride` and `src_stride` are the two planes' own row pitches; `here`
/// and `src` start at the rectangle's first sample.
///
/// # Panics
/// Panics unless both planes hold `height` rows of at least `width` samples
/// from the given origins.
pub(crate) fn band_offset_rect(
    here: &[i32],
    here_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
    stats: &mut BandStats,
) {
    if width == 0 || height == 0 {
        return;
    }
    assert!(
        here.len() >= (height - 1) * here_stride + width,
        "reconstruction rectangle runs past the plane"
    );
    assert!(
        src.len() >= (height - 1) * src_stride + width,
        "source rectangle runs past the plane"
    );
    // Every instruction set resolves to the scalar reference. #382 measured the
    // once-per-CTB lane-scatter shape against it as a regression, and #406
    // measured all three narrow and register-resident shapes as a null result -
    // in isolation and, the criterion that decides, in
    // `hevc_encode_640x352_reconstruct`. See above.
    for_each_rect_row(
        here,
        here_stride,
        src,
        src_stride,
        width,
        height,
        |recon, source| band_offset_row_scalar(recon, source, stats),
    );
}

/// Calls `row` with each of the `height` co-located `width`-sample rows of a reconstruction
/// rectangle and its source rectangle, top to bottom.
#[inline(always)]
fn for_each_rect_row<'a>(
    here: &'a [i32],
    here_stride: usize,
    src: &'a [u8],
    src_stride: usize,
    width: usize,
    height: usize,
    mut row: impl FnMut(&'a [i32], &'a [u8]),
) {
    for y in 0..height {
        row(
            &here[y * here_stride..y * here_stride + width],
            &src[y * src_stride..y * src_stride + width],
        );
    }
}

/// The portable reference for [`band_offset_row`], and the implementation it
/// dispatches to on every instruction set without a kernel of its own.
pub(crate) fn band_offset_row_scalar(here: &[i32], src: &[u8], stats: &mut BandStats) {
    for i in 0..here.len() {
        let recon = here[i];
        let band = (recon.clamp(0, BIT_DEPTH_MAX) >> BAND_SHIFT) as usize;
        stats.sums[band] += i64::from(src[i]) - i64::from(recon);
        stats.counts[band] += 1;
    }
}

/// The 32-band histogram of one CTB at the width a CTB actually needs, split
/// across [`NARROW_SETS`] partial accumulator sets.
///
/// # Why this is narrower than [`BandStats`]
///
/// [`BandStats`] is two `[i64; 32]` arrays — 512 bytes, zeroed once per CTB per
/// component, written by every classified sample and re-read by all 32 candidate
/// band positions. None of that width is reachable. A CTB here is 16x16 luma or
/// 8x8 chroma, so at most 256 samples; §8.7.3.2 takes the error against the
/// unclamped reconstruction, and the reconstruction the encoder hands this
/// module is a clipped sample, so a band's sum is bounded by `256 · 255` and its
/// count by 256. `i32` sums and `u32` counts hold that with four orders of
/// magnitude to spare, at 256 bytes per set rather than 512.
///
/// The counts are `u32` and not the `u16` a 256-sample CTB would allow, because
/// `u16` was measured and is *worse*: a 16-bit read-modify-write into the
/// histogram costs more on this dispatch's hosts than the halved traffic saves,
/// and it read 0.67x against 0.77-0.80x for the same kernel at `u32` on the
/// chroma shape. That is the first of several places this decomposition turned
/// out to be paying for its own narrowness.
///
/// # Why it is split
///
/// The scatter's cost is not the arithmetic, it is that consecutive samples
/// landing in the same band form a dependent read-modify-write chain through
/// one accumulator, and a CTB's samples are spatially coherent so they *do*
/// land in the same band — the occupancy measurement in
/// `crates/zvidlib-hevc-encoder/tests/sao_band_occupancy.rs` reads a mean of
/// 6.4 distinct bands per 256-sample CTB on real video. Two interleaved sets
/// let two such chains run at once and are folded together at the end of the
/// CTB, which costs 32 pairs of adds once rather than per row.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NarrowBandStats {
    /// Summed `source − reconstruction` error per band, per partial set.
    pub sums: [[i32; 32]; NARROW_SETS],
    /// Number of samples per band, per partial set.
    pub counts: [[u32; 32]; NARROW_SETS],
}

/// How many partial accumulator sets [`NarrowBandStats`] splits its histogram
/// across.
///
/// Two, not four: the fold is 32 pairs of adds per set per CTB, which a
/// 64-sample chroma CTB pays over a quarter of the samples a luma one does, so a
/// third and fourth set cost more fold than they buy chain.
///
/// Note what two `u32`-counted sets actually cost. 256 bytes each is 512 bytes
/// for the pair — *exactly* what [`BandStats`] costs, and paid on top of it
/// rather than instead of it, since the caller still wants a `BandStats` back.
/// The premise that a narrow histogram halves the traffic holds only for a
/// single set, and a single set is the one that keeps the dependency chain the
/// split exists to break. The two halves of the idea are in direct tension, and
/// the measurement recorded at [`band_offset_rect`] is what that tension is
/// worth.
#[cfg(test)]
pub(crate) const NARROW_SETS: usize = 2;

#[cfg(test)]
impl Default for NarrowBandStats {
    fn default() -> Self {
        Self {
            sums: [[0; 32]; NARROW_SETS],
            counts: [[0; 32]; NARROW_SETS],
        }
    }
}

#[cfg(test)]
impl NarrowBandStats {
    /// Folds the partial sets together and widens them into `stats`, adding to
    /// whatever it already holds the way the row kernels do.
    ///
    /// Called once per CTB per component, so the 32 widening adds are amortized
    /// over the rectangle rather than paid per row.
    pub(crate) fn fold_into(&self, stats: &mut BandStats) {
        for band in 0..32 {
            let mut sum = 0i64;
            let mut count = 0i64;
            for set in 0..NARROW_SETS {
                sum += i64::from(self.sums[set][band]);
                count += i64::from(self.counts[set][band]);
            }
            stats.sums[band] += sum;
            stats.counts[band] += count;
        }
    }
}

/// The portable narrow control: [`band_offset_rect`]'s classification and
/// scatter with nothing vectorized, accumulating into [`NarrowBandStats`].
///
/// This exists so the measurement can separate *narrowing and splitting the
/// accumulators* from *classifying in the vector unit*. The x86 narrow kernels
/// below do both at once, and #340 and #382 between them have already shown that
/// attributing a band-search result to the wrong half of a kernel costs an issue
/// to undo.
#[cfg(test)]
pub(crate) fn band_offset_rect_narrow_scalar(
    here: &[i32],
    here_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
    narrow: &mut NarrowBandStats,
) {
    for y in 0..height {
        let recon_row = &here[y * here_stride..y * here_stride + width];
        let src_row = &src[y * src_stride..y * src_stride + width];
        let mut i = 0;
        // Two samples at a time into two accumulator sets, so neighbors that
        // share a band do not serialize on one slot.
        while i + 2 <= width {
            for set in 0..2 {
                let recon = recon_row[i + set];
                let band = (recon.clamp(0, BIT_DEPTH_MAX) >> BAND_SHIFT) as usize;
                narrow.sums[set][band] += i32::from(src_row[i + set]) - recon;
                narrow.counts[set][band] += 1;
            }
            i += 2;
        }
        for j in i..width {
            let recon = recon_row[j];
            let band = (recon.clamp(0, BIT_DEPTH_MAX) >> BAND_SHIFT) as usize;
            narrow.sums[0][band] += i32::from(src_row[j]) - recon;
            narrow.counts[0][band] += 1;
        }
    }
}

/// The `edgeIdx` values that map to categories 1, 2, 3 and 4, in that order.
const EDGE_IDX_BY_CATEGORY: [i32; 4] = [0, 1, 3, 4];

#[cfg(target_arch = "x86_64")]
mod x86 {
    #[cfg(test)]
    use super::NarrowBandStats;
    use super::{BAND_SHIFT, BIT_DEPTH_MAX, BandStats, EDGE_IDX_BY_CATEGORY, EdgeStats};
    use std::arch::x86_64::*;

    /// Candidate A's shape at `N` lanes: `classify` stores the bands and errors of the `N`
    /// samples it is pointed at to the staging buffers, and a scalar loop scatters them.
    ///
    /// Always inlined, so `classify` compiles with the calling kernel's target features.
    ///
    /// # Safety
    /// `src` must hold at least `here.len()` samples.
    #[cfg(test)]
    #[inline(always)]
    unsafe fn band_offset_row_staged<const N: usize>(
        here: &[i32],
        src: &[u8],
        stats: &mut BandStats,
        mut classify: impl FnMut(*const i32, *const u8, &mut [i32; N], &mut [i32; N]),
    ) {
        let n = here.len();
        let mut bands = [0i32; N];
        let mut errs = [0i32; N];
        let mut i = 0;
        while i + N <= n {
            // SAFETY: `i + N <= n`, and the caller guarantees `src` is at least as long.
            let (h, s) = unsafe { (here.as_ptr().add(i), src.as_ptr().add(i)) };
            classify(h, s, &mut bands, &mut errs);
            for k in 0..N {
                let b = bands[k] as usize;
                stats.sums[b] += i64::from(errs[k]);
                stats.counts[b] += 1;
            }
            i += N;
        }
        super::band_offset_row_scalar(&here[i..], &src[i..], stats);
    }

    /// Finishes a row from sample `start`: `kernel` handles every whole run of `N` samples,
    /// given pointers to the run in `dst`, `a` and `b`, and `tail` the remainder.
    ///
    /// Always inlined, so `kernel` compiles with the calling kernel's target features.
    ///
    /// # Safety
    /// `a` and `b` must each hold at least `dst.len()` elements.
    #[inline(always)]
    unsafe fn chunked_row<const N: usize, T>(
        dst: &mut [i32],
        a: &[T],
        b: &[T],
        start: usize,
        mut kernel: impl FnMut(*mut i32, *const T, *const T),
        tail: fn(&mut [i32], &[T], &[T]),
    ) {
        let n = dst.len();
        let mut i = start;
        while i + N <= n {
            // SAFETY: `i + N <= n`, and the caller guarantees `a` and `b` are at least as long.
            unsafe {
                kernel(
                    dst.as_mut_ptr().add(i),
                    a.as_ptr().add(i),
                    b.as_ptr().add(i),
                )
            };
            i += N;
        }
        tail(&mut dst[i..], &a[i..], &b[i..]);
    }

    /// Sum of the four `i32` lanes.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn hsum_epi32(v: __m128i) -> i32 {
        let hi = _mm_unpackhi_epi64(v, v);
        let s = _mm_add_epi32(v, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_01_01_01));
        _mm_cvtsi128_si32(s)
    }

    /// `Clip1(pred + (src − pred))` over eight samples held as `i16` lanes.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn reconstruct8_sse41(dst: *mut i32, src: *const u8, pred: *const u8) {
        unsafe {
            let p = _mm_cvtepu8_epi16(_mm_loadl_epi64(pred.cast()));
            let s = _mm_cvtepu8_epi16(_mm_loadl_epi64(src.cast()));
            let residual = _mm_sub_epi16(s, p);
            let sum = _mm_add_epi16(p, residual);
            let clipped = _mm_min_epi16(
                _mm_max_epi16(sum, _mm_setzero_si128()),
                _mm_set1_epi16(BIT_DEPTH_MAX as i16),
            );
            _mm_storeu_si128(dst.cast(), _mm_cvtepi16_epi32(clipped));
            _mm_storeu_si128(
                dst.add(4).cast(),
                _mm_cvtepi16_epi32(_mm_srli_si128(clipped, 8)),
            );
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn reconstruct_row_sse41(dst: &mut [i32], src: &[u8], pred: &[u8]) {
        // SAFETY: the caller passes rows of equal length, and SSE4.1 is enabled here.
        unsafe {
            chunked_row::<8, _>(
                dst,
                src,
                pred,
                0,
                |d, x, y| reconstruct8_sse41(d, x, y),
                super::reconstruct_row_scalar,
            )
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn reconstruct_row_avx2(dst: &mut [i32], src: &[u8], pred: &[u8]) {
        unsafe {
            let n = dst.len();
            let zero = _mm256_setzero_si256();
            let max = _mm256_set1_epi16(BIT_DEPTH_MAX as i16);
            let mut i = 0;
            while i + 16 <= n {
                let p = _mm256_cvtepu8_epi16(_mm_loadu_si128(pred.as_ptr().add(i).cast()));
                let s = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.as_ptr().add(i).cast()));
                let residual = _mm256_sub_epi16(s, p);
                let sum = _mm256_add_epi16(p, residual);
                let clipped = _mm256_min_epi16(_mm256_max_epi16(sum, zero), max);
                let out = dst.as_mut_ptr().add(i);
                _mm256_storeu_si256(
                    out.cast(),
                    _mm256_cvtepi16_epi32(_mm256_castsi256_si128(clipped)),
                );
                _mm256_storeu_si256(
                    out.add(8).cast(),
                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256(clipped, 1)),
                );
                i += 16;
            }
            chunked_row::<8, _>(
                dst,
                src,
                pred,
                i,
                |d, x, y| reconstruct8_sse41(d, x, y),
                super::reconstruct_row_scalar,
            );
        }
    }

    /// `Clip1(pred + coded)` over four `i32` lanes.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn add_clip4_sse41(dst: *mut i32, pred: *const i32, coded: *const i32) {
        unsafe {
            let p = _mm_loadu_si128(pred.cast());
            let c = _mm_loadu_si128(coded.cast());
            let sum = _mm_add_epi32(p, c);
            let clipped = _mm_min_epi32(
                _mm_max_epi32(sum, _mm_setzero_si128()),
                _mm_set1_epi32(BIT_DEPTH_MAX),
            );
            _mm_storeu_si128(dst.cast(), clipped);
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn add_clip_row_sse41(dst: &mut [i32], pred: &[i32], coded: &[i32]) {
        // SAFETY: the caller passes rows of equal length, and SSE4.1 is enabled here.
        unsafe {
            chunked_row::<4, _>(
                dst,
                pred,
                coded,
                0,
                |d, x, y| add_clip4_sse41(d, x, y),
                super::add_clip_row_scalar,
            )
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_clip_row_avx2(dst: &mut [i32], pred: &[i32], coded: &[i32]) {
        unsafe {
            let n = dst.len();
            let zero = _mm256_setzero_si256();
            let max = _mm256_set1_epi32(BIT_DEPTH_MAX);
            let mut i = 0;
            while i + 8 <= n {
                let p = _mm256_loadu_si256(pred.as_ptr().add(i).cast());
                let c = _mm256_loadu_si256(coded.as_ptr().add(i).cast());
                let sum = _mm256_add_epi32(p, c);
                let clipped = _mm256_min_epi32(_mm256_max_epi32(sum, zero), max);
                _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), clipped);
                i += 8;
            }
            chunked_row::<4, _>(
                dst,
                pred,
                coded,
                i,
                |d, x, y| add_clip4_sse41(d, x, y),
                super::add_clip_row_scalar,
            );
        }
    }

    /// `(here − other).signum()` over four `i32` lanes.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn signum_sse41(here: __m128i, other: __m128i) -> __m128i {
        // A comparison yields all-ones (−1) where it holds, so `lt − gt` is
        // −1, 0 or +1 exactly as `i32::signum` is.
        _mm_sub_epi32(_mm_cmplt_epi32(here, other), _mm_cmpgt_epi32(here, other))
    }

    /// Loads four `u8` samples as `i32` lanes.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn load4_u8_epi32(src: *const u8) -> __m128i {
        unsafe {
            let packed = src.cast::<u32>().read_unaligned();
            _mm_cvtepu8_epi32(_mm_cvtsi32_si128(packed as i32))
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn edge_offset_row_sse41(
        here: &[i32],
        a: &[i32],
        b: &[i32],
        src: &[u8],
        stats: &mut EdgeStats,
    ) {
        unsafe {
            let n = here.len();
            let two = _mm_set1_epi32(2);
            let mut sums = [_mm_setzero_si128(); 4];
            let mut counts = [_mm_setzero_si128(); 4];
            let mut i = 0;
            while i + 4 <= n {
                let vh = _mm_loadu_si128(here.as_ptr().add(i).cast());
                let va = _mm_loadu_si128(a.as_ptr().add(i).cast());
                let vb = _mm_loadu_si128(b.as_ptr().add(i).cast());
                let edge = _mm_add_epi32(
                    two,
                    _mm_add_epi32(signum_sse41(vh, va), signum_sse41(vh, vb)),
                );
                let error = _mm_sub_epi32(load4_u8_epi32(src.as_ptr().add(i)), vh);
                for c in 0..4 {
                    let hit = _mm_cmpeq_epi32(edge, _mm_set1_epi32(EDGE_IDX_BY_CATEGORY[c]));
                    sums[c] = _mm_add_epi32(sums[c], _mm_and_si128(error, hit));
                    // `hit` is −1 where it matched, so subtracting counts it.
                    counts[c] = _mm_sub_epi32(counts[c], hit);
                }
                i += 4;
            }
            for c in 0..4 {
                stats.sums[c + 1] += i64::from(hsum_epi32(sums[c]));
                stats.counts[c + 1] += i64::from(hsum_epi32(counts[c]));
            }
            super::edge_offset_row_scalar(&here[i..], &a[i..], &b[i..], &src[i..], stats);
        }
    }

    /// `(here − other).signum()` over eight `i32` lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn signum_avx2(here: __m256i, other: __m256i) -> __m256i {
        _mm256_sub_epi32(
            _mm256_cmpgt_epi32(other, here),
            _mm256_cmpgt_epi32(here, other),
        )
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn edge_offset_row_avx2(
        here: &[i32],
        a: &[i32],
        b: &[i32],
        src: &[u8],
        stats: &mut EdgeStats,
    ) {
        unsafe {
            let n = here.len();
            let two = _mm256_set1_epi32(2);
            let mut sums = [_mm256_setzero_si256(); 4];
            let mut counts = [_mm256_setzero_si256(); 4];
            let mut i = 0;
            while i + 8 <= n {
                let vh = _mm256_loadu_si256(here.as_ptr().add(i).cast());
                let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
                let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
                let edge = _mm256_add_epi32(
                    two,
                    _mm256_add_epi32(signum_avx2(vh, va), signum_avx2(vh, vb)),
                );
                let packed = src.as_ptr().add(i).cast::<u64>().read_unaligned();
                let vsrc = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(packed as i64));
                let error = _mm256_sub_epi32(vsrc, vh);
                for c in 0..4 {
                    let hit = _mm256_cmpeq_epi32(edge, _mm256_set1_epi32(EDGE_IDX_BY_CATEGORY[c]));
                    sums[c] = _mm256_add_epi32(sums[c], _mm256_and_si256(error, hit));
                    counts[c] = _mm256_sub_epi32(counts[c], hit);
                }
                i += 8;
            }
            for c in 0..4 {
                let sum = _mm_add_epi32(
                    _mm256_castsi256_si128(sums[c]),
                    _mm256_extracti128_si256(sums[c], 1),
                );
                let count = _mm_add_epi32(
                    _mm256_castsi256_si128(counts[c]),
                    _mm256_extracti128_si256(counts[c], 1),
                );
                stats.sums[c + 1] += i64::from(hsum_epi32(sum));
                stats.counts[c + 1] += i64::from(hsum_epi32(count));
            }
            super::edge_offset_row_scalar(&here[i..], &a[i..], &b[i..], &src[i..], stats);
        }
    }

    /// §8.7.3.2 band classification for eight samples: the eight band indices
    /// `Clip3(0, 255, recon) >> bandShift`, and the eight `src − recon` errors
    /// taken against the *unclamped* reconstruction the way the scalar
    /// reference does.
    ///
    /// This is the whole of what a vector unit without a scatter can do for the
    /// band search, and it is shared by both candidate shapes below so that the
    /// measurement separates the scatter from the classification rather than
    /// from two different classifications.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn band_classify8_avx2(here: *const i32, src: *const u8) -> (__m256i, __m256i) {
        unsafe {
            let recon = _mm256_loadu_si256(here.cast());
            let clamped = _mm256_min_epi32(
                _mm256_max_epi32(recon, _mm256_setzero_si256()),
                _mm256_set1_epi32(BIT_DEPTH_MAX),
            );
            let band = _mm256_srli_epi32::<BAND_SHIFT>(clamped);
            let s = _mm256_cvtepu8_epi32(_mm_loadl_epi64(src.cast()));
            (band, _mm256_sub_epi32(s, recon))
        }
    }

    #[cfg(test)]
    /// Candidate A on AVX2: classify eight samples in the vector unit, store
    /// the indices and errors to staging buffers, then scatter the buffers with
    /// a scalar loop.
    ///
    /// Not dispatched to: it is the control the dispatched
    /// [`band_offset_row_avx2_lanes`] was chosen against, kept because the
    /// choice between the two shapes is what the measurement below decides. It
    /// is compiled and asserted bit-exact against the scalar reference so the
    /// number it produces is a number for a kernel that would be correct to
    /// land.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn band_offset_row_avx2_staged(
        here: &[i32],
        src: &[u8],
        stats: &mut BandStats,
    ) {
        // SAFETY: the caller passes runs of equal length, and the lane width is enabled on
        // this function.
        unsafe {
            band_offset_row_staged::<8>(here, src, stats, |here, src, bands, errs| {
                let (band, err) = band_classify8_avx2(here, src);
                _mm256_storeu_si256(bands.as_mut_ptr().cast(), band);
                _mm256_storeu_si256(errs.as_mut_ptr().cast(), err);
            });
        }
    }

    /// Candidate B on AVX2: classify eight samples in the vector unit, then
    /// scatter them straight out of the lanes with `vpextrd` rather than
    /// through the staging buffers [`band_offset_row_avx2_staged`] uses.
    ///
    /// The better of the two x86 shapes - at or ahead of the staged one at
    /// every run length on every CPU model timed - and still not dispatched to:
    /// its isolated 1.10-1.53x does not reach the whole-picture group, which
    /// reads 1.00x on Intel and 0.94-0.99x on AMD. See
    /// [`super::band_offset_row`].
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn band_offset_row_avx2_lanes(
        here: &[i32],
        src: &[u8],
        stats: &mut BandStats,
    ) {
        unsafe {
            let n = here.len();
            let mut i = 0;
            while i + 8 <= n {
                let (band, err) = band_classify8_avx2(here.as_ptr().add(i), src.as_ptr().add(i));
                let lo_b = _mm256_castsi256_si128(band);
                let hi_b = _mm256_extracti128_si256(band, 1);
                let lo_e = _mm256_castsi256_si128(err);
                let hi_e = _mm256_extracti128_si256(err, 1);
                macro_rules! scatter {
                    ($b:expr, $e:expr, $k:literal) => {{
                        let idx = _mm_extract_epi32::<$k>($b) as usize;
                        stats.sums[idx] += i64::from(_mm_extract_epi32::<$k>($e));
                        stats.counts[idx] += 1;
                    }};
                }
                scatter!(lo_b, lo_e, 0);
                scatter!(lo_b, lo_e, 1);
                scatter!(lo_b, lo_e, 2);
                scatter!(lo_b, lo_e, 3);
                scatter!(hi_b, hi_e, 0);
                scatter!(hi_b, hi_e, 1);
                scatter!(hi_b, hi_e, 2);
                scatter!(hi_b, hi_e, 3);
                i += 8;
            }
            super::band_offset_row_scalar(&here[i..], &src[i..], stats);
        }
    }

    #[cfg(test)]
    /// One CTB of [`band_offset_row_avx2_lanes`] under a single
    /// `#[target_feature]` entry.
    ///
    /// This is the once-per-CTB call shape #382 tested the call-overhead
    /// explanation with: the rows are walked inside the vector entry, so a
    /// 16x16 luma CTB pays one non-inlinable call instead of sixteen. See
    /// [`super::band_offset_rect`] for what that bought.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn band_offset_rect_avx2(
        here: &[i32],
        here_stride: usize,
        src: &[u8],
        src_stride: usize,
        width: usize,
        height: usize,
        stats: &mut BandStats,
    ) {
        super::for_each_rect_row(
            here,
            here_stride,
            src,
            src_stride,
            width,
            height,
            // SAFETY: both rows are `width` samples long, and the kernel's instruction set is
            // enabled on this function.
            |recon, source| unsafe { band_offset_row_avx2_lanes(recon, source, stats) },
        );
    }

    #[cfg(test)]
    /// [`band_offset_rect_avx2`] at four lanes.
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn band_offset_rect_sse41(
        here: &[i32],
        here_stride: usize,
        src: &[u8],
        src_stride: usize,
        width: usize,
        height: usize,
        stats: &mut BandStats,
    ) {
        super::for_each_rect_row(
            here,
            here_stride,
            src,
            src_stride,
            width,
            height,
            // SAFETY: both rows are `width` samples long, and the kernel's instruction set is
            // enabled on this function.
            |recon, source| unsafe { band_offset_row_sse41_lanes(recon, source, stats) },
        );
    }

    /// Candidate C on AVX2: one CTB classified in the vector unit and scattered
    /// into [`NarrowBandStats`] rather than into two `[i64; 32]` arrays.
    ///
    /// This is the decomposition #382 named as untested and #406 asked for. The
    /// body is [`band_offset_row_avx2_lanes`]'s classification and lane scatter
    /// unchanged — that is deliberate, so the measurement separates the
    /// accumulator from the kernel rather than from a second kernel. What
    /// changes is everything the scatter touches: `i32` sums and `u16` counts
    /// instead of `i64` pairs, two interleaved partial sets instead of one, and
    /// a fold paid once for the rectangle instead of a reload per row.
    ///
    /// The eight lanes alternate between the two sets in pairs, which is what
    /// splits the dependency chain: lanes 0,1,4,5 into set 0 and 2,3,6,7 into
    /// set 1, so two runs of same-band neighbors accumulate independently.
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn band_offset_rect_avx2_narrow(
        here: &[i32],
        here_stride: usize,
        src: &[u8],
        src_stride: usize,
        width: usize,
        height: usize,
        narrow: &mut NarrowBandStats,
    ) {
        unsafe {
            for y in 0..height {
                let recon = &here[y * here_stride..y * here_stride + width];
                let source = &src[y * src_stride..y * src_stride + width];
                let mut i = 0;
                while i + 8 <= width {
                    let (band, err) =
                        band_classify8_avx2(recon.as_ptr().add(i), source.as_ptr().add(i));
                    let lo_b = _mm256_castsi256_si128(band);
                    let hi_b = _mm256_extracti128_si256(band, 1);
                    let lo_e = _mm256_castsi256_si128(err);
                    let hi_e = _mm256_extracti128_si256(err, 1);
                    macro_rules! scatter {
                        ($b:expr, $e:expr, $k:literal, $set:literal) => {{
                            let idx = _mm_extract_epi32::<$k>($b) as usize;
                            narrow.sums[$set][idx] += _mm_extract_epi32::<$k>($e);
                            narrow.counts[$set][idx] += 1;
                        }};
                    }
                    scatter!(lo_b, lo_e, 0, 0);
                    scatter!(lo_b, lo_e, 1, 0);
                    scatter!(lo_b, lo_e, 2, 1);
                    scatter!(lo_b, lo_e, 3, 1);
                    scatter!(hi_b, hi_e, 0, 0);
                    scatter!(hi_b, hi_e, 1, 0);
                    scatter!(hi_b, hi_e, 2, 1);
                    scatter!(hi_b, hi_e, 3, 1);
                    i += 8;
                }
                for j in i..width {
                    let r = recon[j];
                    let b = (r.clamp(0, BIT_DEPTH_MAX) >> BAND_SHIFT) as usize;
                    narrow.sums[0][b] += i32::from(source[j]) - r;
                    narrow.counts[0][b] += 1;
                }
            }
        }
    }

    /// [`band_offset_rect_avx2_narrow`] at four lanes.
    ///
    /// Four lanes split two-and-two across the same two accumulator sets, so a
    /// CTB row narrower than eight samples — every chroma row of an 8x8 chroma
    /// CTB is exactly eight, but a picture edge can be narrower — still reaches
    /// a vector arm rather than dropping to the tail loop.
    #[cfg(test)]
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn band_offset_rect_sse41_narrow(
        here: &[i32],
        here_stride: usize,
        src: &[u8],
        src_stride: usize,
        width: usize,
        height: usize,
        narrow: &mut NarrowBandStats,
    ) {
        unsafe {
            for y in 0..height {
                let recon = &here[y * here_stride..y * here_stride + width];
                let source = &src[y * src_stride..y * src_stride + width];
                let mut i = 0;
                while i + 4 <= width {
                    let (band, err) =
                        band_classify4_sse41(recon.as_ptr().add(i), source.as_ptr().add(i));
                    macro_rules! scatter {
                        ($k:literal, $set:literal) => {{
                            let idx = _mm_extract_epi32::<$k>(band) as usize;
                            narrow.sums[$set][idx] += _mm_extract_epi32::<$k>(err);
                            narrow.counts[$set][idx] += 1;
                        }};
                    }
                    scatter!(0, 0);
                    scatter!(1, 0);
                    scatter!(2, 1);
                    scatter!(3, 1);
                    i += 4;
                }
                for j in i..width {
                    let r = recon[j];
                    let b = (r.clamp(0, BIT_DEPTH_MAX) >> BAND_SHIFT) as usize;
                    narrow.sums[0][b] += i32::from(source[j]) - r;
                    narrow.counts[0][b] += 1;
                }
            }
        }
    }

    /// Repeats a block once per transposed accumulator slot with `$j` bound to
    /// each index in turn.
    ///
    /// The unroll is what keeps the eight accumulators eight separate values
    /// rather than an addressable array: a loop over `0..TRANSPOSED_BANDS` would
    /// force `acc` and `cnt` to the stack, which is the memory histogram this
    /// whole shape exists to avoid.
    #[cfg(test)]
    macro_rules! seq_bands {
        ($j:ident => $body:block) => {{
            {
                let $j = 0usize;
                $body
            }
            {
                let $j = 1usize;
                $body
            }
            {
                let $j = 2usize;
                $body
            }
            {
                let $j = 3usize;
                $body
            }
            {
                let $j = 4usize;
                $body
            }
            {
                let $j = 5usize;
                $body
            }
            {
                let $j = 6usize;
                $body
            }
            {
                let $j = 7usize;
                $body
            }
        }};
    }

    /// How many consecutive bands [`band_offset_rect_avx2_transposed`] will
    /// handle without touching a memory histogram at all.
    ///
    /// Eight, because eight `i32` sum accumulators and eight `i32` count
    /// accumulators are sixteen `ymm` registers — the whole AVX2 register file —
    /// and the classification needs three more, so eight is already the width at
    /// which the "register-resident" claim starts costing spills. A CTB whose
    /// band range is wider falls back to [`band_offset_rect_avx2_narrow`].
    const TRANSPOSED_BANDS: usize = 8;

    /// Candidate D on AVX2: the transposed formulation, with the histogram in
    /// registers and no scatter at all.
    ///
    /// Instead of one pass that scatters each sample into its band, this makes
    /// one masked pass *per band*: for band `b`, `acc_b += err & (band == b)` and
    /// `cnt_b -= (band == b)`, with `acc_b` and `cnt_b` living in `ymm`
    /// registers across the whole CTB and reduced horizontally once at the end.
    /// There is no read-modify-write chain and no memory histogram — which is
    /// exactly the thing every previous candidate kept.
    ///
    /// # It is only affordable over the bands a CTB actually occupies
    ///
    /// A pass per band over all 32 bands costs four vector operations per band
    /// per eight samples — 16 operations per sample against the scalar
    /// reference's four — so it can only win by visiting far fewer than 32. What
    /// bounds that cheaply is the *range* `max − min + 1` of the CTB's band
    /// indices, since a vector min/max over the clamped reconstruction is two
    /// operations per sample, where the set of distinct occupied bands is not
    /// derivable at any price the pass can pay.
    ///
    /// `crates/zvidlib-hevc-encoder/tests/sao_band_occupancy.rs` measured that
    /// range before this kernel was written. It is small on video — 38.4% of
    /// 168,840 CTBs of the bundled 1080p sample occupy 4 bands or fewer and
    /// 68.6% occupy 8 or fewer — and it is *not* small on the synthetic content
    /// the encoder groups search, whose luma wraps a gradient at `& 0xff` and
    /// so spans a mean range of 15.5 with nothing at all below 8. Its chroma is
    /// the opposite, at a range of 3.4 everywhere. See
    /// [`super::band_offset_rect`] for what that asymmetry did to the result.
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn band_offset_rect_avx2_transposed(
        here: &[i32],
        here_stride: usize,
        src: &[u8],
        src_stride: usize,
        width: usize,
        height: usize,
        narrow: &mut NarrowBandStats,
    ) {
        unsafe {
            // The min/max pre-pass. Two operations per sample, and the only
            // thing that can make the per-band passes below affordable.
            let (mut lo, mut hi) = (BIT_DEPTH_MAX, 0i32);
            for y in 0..height {
                let recon = &here[y * here_stride..y * here_stride + width];
                let mut i = 0;
                let mut vlo = _mm256_set1_epi32(BIT_DEPTH_MAX);
                let mut vhi = _mm256_setzero_si256();
                while i + 8 <= width {
                    let r = _mm256_loadu_si256(recon.as_ptr().add(i).cast());
                    let c = _mm256_min_epi32(
                        _mm256_max_epi32(r, _mm256_setzero_si256()),
                        _mm256_set1_epi32(BIT_DEPTH_MAX),
                    );
                    vlo = _mm256_min_epi32(vlo, c);
                    vhi = _mm256_max_epi32(vhi, c);
                    i += 8;
                }
                let mut lanes = [0i32; 8];
                _mm256_storeu_si256(lanes.as_mut_ptr().cast(), vlo);
                lo = lo.min(lanes.iter().copied().min().unwrap_or(BIT_DEPTH_MAX));
                _mm256_storeu_si256(lanes.as_mut_ptr().cast(), vhi);
                hi = hi.max(lanes.iter().copied().max().unwrap_or(0));
                for &r in &recon[i..] {
                    let c = r.clamp(0, BIT_DEPTH_MAX);
                    lo = lo.min(c);
                    hi = hi.max(c);
                }
            }
            let (first, last) = ((lo >> BAND_SHIFT) as usize, (hi >> BAND_SHIFT) as usize);
            if last + 1 - first > TRANSPOSED_BANDS || width < 8 {
                // Wider than the register file, or too narrow for a full vector:
                // the scatter is the cheaper shape and this pre-pass is what it
                // cost to find that out.
                band_offset_rect_avx2_narrow(
                    here,
                    here_stride,
                    src,
                    src_stride,
                    width,
                    height,
                    narrow,
                );
                return;
            }

            // Eight sum and eight count accumulators, held across the whole
            // rectangle. Band `first + j` accumulates into slot `j`.
            let mut acc = [_mm256_setzero_si256(); TRANSPOSED_BANDS];
            let mut cnt = [_mm256_setzero_si256(); TRANSPOSED_BANDS];
            for y in 0..height {
                let recon = &here[y * here_stride..y * here_stride + width];
                let source = &src[y * src_stride..y * src_stride + width];
                let mut i = 0;
                while i + 8 <= width {
                    let (band, err) =
                        band_classify8_avx2(recon.as_ptr().add(i), source.as_ptr().add(i));
                    // Unrolled over the fixed accumulator count so the indices
                    // stay compile-time constants and the arrays stay in
                    // registers rather than becoming an addressable histogram.
                    seq_bands!(j => {
                        let mask =
                            _mm256_cmpeq_epi32(band, _mm256_set1_epi32((first + j) as i32));
                        acc[j] = _mm256_add_epi32(acc[j], _mm256_and_si256(err, mask));
                        cnt[j] = _mm256_sub_epi32(cnt[j], mask);
                    });
                    i += 8;
                }
                // The row remainder is the one thing this shape still scatters,
                // and it is at most seven samples of a CTB row.
                for j in i..width {
                    let r = recon[j];
                    let b = (r.clamp(0, BIT_DEPTH_MAX) >> BAND_SHIFT) as usize;
                    narrow.sums[0][b] += i32::from(source[j]) - r;
                    narrow.counts[0][b] += 1;
                }
            }
            // One horizontal reduction per occupied band, once for the CTB.
            seq_bands!(j => {
                if first + j <= last {
                    narrow.sums[1][first + j] += hsum_epi32(_mm_add_epi32(
                        _mm256_castsi256_si128(acc[j]),
                        _mm256_extracti128_si256(acc[j], 1),
                    ));
                    narrow.counts[1][first + j] += hsum_epi32(_mm_add_epi32(
                        _mm256_castsi256_si128(cnt[j]),
                        _mm256_extracti128_si256(cnt[j], 1),
                    )) as u32;
                }
            });
        }
    }

    #[cfg(test)]
    /// §8.7.3.2 band classification for sixteen samples, the AVX-512 form of
    /// [`band_classify8_avx2`].
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn band_classify16_avx512(here: *const i32, src: *const u8) -> (__m512i, __m512i) {
        unsafe {
            let recon = _mm512_loadu_si512(here.cast());
            let clamped = _mm512_min_epi32(
                _mm512_max_epi32(recon, _mm512_setzero_si512()),
                _mm512_set1_epi32(BIT_DEPTH_MAX),
            );
            let band = _mm512_srli_epi32::<{ BAND_SHIFT as u32 }>(clamped);
            let s = _mm512_cvtepu8_epi32(_mm_loadu_si128(src.cast()));
            (band, _mm512_sub_epi32(s, recon))
        }
    }

    #[cfg(test)]
    /// Candidate A at sixteen lanes: AVX-512 classification into staging
    /// buffers, then the same scalar scatter the narrower staged candidates
    /// use. Not dispatched to.
    ///
    /// This is the control for [`band_offset_row_avx512_conflict`]: it widens
    /// the classification without touching the scatter, so the difference
    /// between the two is the conflict resolution rather than the vector
    /// width.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn band_offset_row_avx512_staged(
        here: &[i32],
        src: &[u8],
        stats: &mut BandStats,
    ) {
        // SAFETY: the caller passes runs of equal length, and the lane width is enabled on
        // this function.
        unsafe {
            band_offset_row_staged::<16>(here, src, stats, |here, src, bands, errs| {
                let (band, err) = band_classify16_avx512(here, src);
                _mm512_storeu_si512(bands.as_mut_ptr().cast(), band);
                _mm512_storeu_si512(errs.as_mut_ptr().cast(), err);
            });
        }
    }

    #[cfg(test)]
    /// Candidate C, the shape only AVX-512 can express: resolve the scatter's
    /// duplicate indices *inside* the vector unit with `vpconflictd`, so the
    /// scalar loop that follows performs one read-modify-write per **distinct**
    /// band in the sixteen samples rather than one per sample.
    ///
    /// `vpconflictd` gives each lane the bitmask of earlier lanes that classify
    /// into the same band. Pointer-jumping over that mask — four rounds, since
    /// a conflict group is at most sixteen lanes — accumulates each group's
    /// error sum and sample count into the group's *last* lane, and a lane is
    /// last exactly when no other lane's conflict mask names it. Compressing
    /// those lanes leaves one `(band, sum, count)` triple per distinct band,
    /// which is what the scalar tail scatters.
    ///
    /// Not dispatched to; see [`band_offset_row_avx2_staged`]. Requires
    /// AVX-512CD for `vpconflictd`/`vplzcntd`; the classification itself is
    /// AVX-512F.
    #[target_feature(enable = "avx512f,avx512cd")]
    pub(super) unsafe fn band_offset_row_avx512_conflict(
        here: &[i32],
        src: &[u8],
        stats: &mut BandStats,
    ) {
        unsafe {
            let n = here.len();
            let mut bands = [0i32; 16];
            let mut group_sums = [0i32; 16];
            let mut group_counts = [0i32; 16];
            let mut i = 0;
            while i + 16 <= n {
                let (band, err) = band_classify16_avx512(here.as_ptr().add(i), src.as_ptr().add(i));

                // Lane `j` of `conflicts` holds the bitmask of lanes before it
                // that landed in the same band.
                let conflicts = _mm512_conflict_epi32(band);
                // A lane is the last of its group when no lane names it, so the
                // union of every mask is exactly the set of non-last lanes.
                let named = _mm512_reduce_or_epi32(conflicts) as u16;
                let last = !named;

                // `ptr` starts at the closest earlier lane in the same group —
                // the highest set bit of that lane's mask — and doubles its
                // reach each round; `valid` says whether such a lane exists.
                let mut ptr = _mm512_and_si512(
                    _mm512_sub_epi32(_mm512_set1_epi32(31), _mm512_lzcnt_epi32(conflicts)),
                    _mm512_set1_epi32(15),
                );
                let mut valid =
                    _mm512_maskz_set1_epi32(_mm512_test_epi32_mask(conflicts, conflicts), -1);
                let mut sum = err;
                let mut count = _mm512_set1_epi32(1);
                // Four rounds reach sixteen lanes, the largest a group can be.
                for _ in 0..4 {
                    let live = _mm512_test_epi32_mask(valid, valid);
                    if live == 0 {
                        break;
                    }
                    sum = _mm512_mask_add_epi32(sum, live, sum, _mm512_permutexvar_epi32(ptr, sum));
                    count = _mm512_mask_add_epi32(
                        count,
                        live,
                        count,
                        _mm512_permutexvar_epi32(ptr, count),
                    );
                    valid = _mm512_and_si512(valid, _mm512_permutexvar_epi32(ptr, valid));
                    ptr = _mm512_permutexvar_epi32(ptr, ptr);
                }

                _mm512_storeu_si512(
                    bands.as_mut_ptr().cast(),
                    _mm512_maskz_compress_epi32(last, band),
                );
                _mm512_storeu_si512(
                    group_sums.as_mut_ptr().cast(),
                    _mm512_maskz_compress_epi32(last, sum),
                );
                _mm512_storeu_si512(
                    group_counts.as_mut_ptr().cast(),
                    _mm512_maskz_compress_epi32(last, count),
                );
                for k in 0..last.count_ones() as usize {
                    let b = bands[k] as usize;
                    stats.sums[b] += i64::from(group_sums[k]);
                    stats.counts[b] += i64::from(group_counts[k]);
                }
                i += 16;
            }
            super::band_offset_row_scalar(&here[i..], &src[i..], stats);
        }
    }

    /// The four-lane classification behind the two SSE4.1 candidates.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn band_classify4_sse41(here: *const i32, src: *const u8) -> (__m128i, __m128i) {
        unsafe {
            let recon = _mm_loadu_si128(here.cast());
            let clamped = _mm_min_epi32(
                _mm_max_epi32(recon, _mm_setzero_si128()),
                _mm_set1_epi32(BIT_DEPTH_MAX),
            );
            let band = _mm_srli_epi32::<BAND_SHIFT>(clamped);
            let s = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(src.cast::<u32>().read_unaligned() as i32));
            (band, _mm_sub_epi32(s, recon))
        }
    }

    #[cfg(test)]
    /// Candidate A at four lanes: SSE4.1 classification into staging buffers,
    /// then a scalar scatter. Not dispatched to.
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn band_offset_row_sse41_staged(
        here: &[i32],
        src: &[u8],
        stats: &mut BandStats,
    ) {
        // SAFETY: the caller passes runs of equal length, and the lane width is enabled on
        // this function.
        unsafe {
            band_offset_row_staged::<4>(here, src, stats, |here, src, bands, errs| {
                let (band, err) = band_classify4_sse41(here, src);
                _mm_storeu_si128(bands.as_mut_ptr().cast(), band);
                _mm_storeu_si128(errs.as_mut_ptr().cast(), err);
            });
        }
    }

    /// Candidate B at four lanes: the SSE4.1 classification scattered straight
    /// out of the lanes, the narrower form of [`band_offset_row_avx2_lanes`].
    /// Not dispatched to, for the same measured reason.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn band_offset_row_sse41_lanes(
        here: &[i32],
        src: &[u8],
        stats: &mut BandStats,
    ) {
        unsafe {
            let n = here.len();
            let mut i = 0;
            while i + 4 <= n {
                let (band, err) = band_classify4_sse41(here.as_ptr().add(i), src.as_ptr().add(i));
                macro_rules! scatter {
                    ($k:literal) => {{
                        let idx = _mm_extract_epi32::<$k>(band) as usize;
                        stats.sums[idx] += i64::from(_mm_extract_epi32::<$k>(err));
                        stats.counts[idx] += 1;
                    }};
                }
                scatter!(0);
                scatter!(1);
                scatter!(2);
                scatter!(3);
                i += 4;
            }
            super::band_offset_row_scalar(&here[i..], &src[i..], stats);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{BIT_DEPTH_MAX, EDGE_IDX_BY_CATEGORY, EdgeStats};
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn reconstruct_row(dst: &mut [i32], src: &[u8], pred: &[u8]) {
        unsafe {
            let n = dst.len();
            let zero = vdupq_n_s16(0);
            let max = vdupq_n_s16(BIT_DEPTH_MAX as i16);
            let mut i = 0;
            while i + 16 <= n {
                let p = vld1q_u8(pred.as_ptr().add(i));
                let s = vld1q_u8(src.as_ptr().add(i));
                let out = dst.as_mut_ptr().add(i);
                let halves = [
                    (vget_low_u8(p), vget_low_u8(s)),
                    (vget_high_u8(p), vget_high_u8(s)),
                ];
                for (half, (p8, s8)) in halves.into_iter().enumerate() {
                    let pv = vreinterpretq_s16_u16(vmovl_u8(p8));
                    let sv = vreinterpretq_s16_u16(vmovl_u8(s8));
                    let residual = vsubq_s16(sv, pv);
                    let sum = vaddq_s16(pv, residual);
                    let clipped = vminq_s16(vmaxq_s16(sum, zero), max);
                    let base = out.add(half * 8);
                    vst1q_s32(base, vmovl_s16(vget_low_s16(clipped)));
                    vst1q_s32(base.add(4), vmovl_high_s16(clipped));
                }
                i += 16;
            }
            super::reconstruct_row_scalar(&mut dst[i..], &src[i..], &pred[i..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn add_clip_row(dst: &mut [i32], pred: &[i32], coded: &[i32]) {
        unsafe {
            let n = dst.len();
            let zero = vdupq_n_s32(0);
            let max = vdupq_n_s32(BIT_DEPTH_MAX);
            let mut i = 0;
            while i + 4 <= n {
                let p = vld1q_s32(pred.as_ptr().add(i));
                let c = vld1q_s32(coded.as_ptr().add(i));
                let sum = vaddq_s32(p, c);
                let clipped = vminq_s32(vmaxq_s32(sum, zero), max);
                vst1q_s32(dst.as_mut_ptr().add(i), clipped);
                i += 4;
            }
            super::add_clip_row_scalar(&mut dst[i..], &pred[i..], &coded[i..]);
        }
    }

    /// `(here − other).signum()` over four `i32` lanes.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn signum(here: int32x4_t, other: int32x4_t) -> int32x4_t {
        // A comparison yields all-ones (−1) where it holds, so `lt − gt` is
        // −1, 0 or +1 exactly as `i32::signum` is.
        vsubq_s32(
            vreinterpretq_s32_u32(vcltq_s32(here, other)),
            vreinterpretq_s32_u32(vcgtq_s32(here, other)),
        )
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn edge_offset_row(
        here: &[i32],
        a: &[i32],
        b: &[i32],
        src: &[u8],
        stats: &mut EdgeStats,
    ) {
        unsafe {
            let n = here.len();
            let two = vdupq_n_s32(2);
            let mut sums = [vdupq_n_s32(0); 4];
            let mut counts = [vdupq_n_s32(0); 4];
            let mut i = 0;
            while i + 4 <= n {
                let vh = vld1q_s32(here.as_ptr().add(i));
                let va = vld1q_s32(a.as_ptr().add(i));
                let vb = vld1q_s32(b.as_ptr().add(i));
                let edge = vaddq_s32(two, vaddq_s32(signum(vh, va), signum(vh, vb)));
                let packed = src.as_ptr().add(i).cast::<u32>().read_unaligned();
                let bytes = vreinterpret_u8_u32(vdup_n_u32(packed));
                let vsrc = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(bytes))));
                let error = vsubq_s32(vsrc, vh);
                for c in 0..4 {
                    let hit = vceqq_s32(edge, vdupq_n_s32(EDGE_IDX_BY_CATEGORY[c]));
                    let mask = vreinterpretq_s32_u32(hit);
                    sums[c] = vaddq_s32(sums[c], vandq_s32(error, mask));
                    // `mask` is −1 where it matched, so subtracting counts it.
                    counts[c] = vsubq_s32(counts[c], mask);
                }
                i += 4;
            }
            for c in 0..4 {
                stats.sums[c + 1] += i64::from(vaddvq_s32(sums[c]));
                stats.counts[c + 1] += i64::from(vaddvq_s32(counts[c]));
            }
            super::edge_offset_row_scalar(&here[i..], &a[i..], &b[i..], &src[i..], stats);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{self, SimdIsa};

    /// A small xorshift so the fixtures are deterministic without a dependency.
    struct Rng(u64);

    impl Rng {
        fn next_u8(&mut self) -> u8 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 33) as u8
        }
    }

    fn bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut rng = Rng(seed);
        (0..n).map(|_| rng.next_u8()).collect()
    }

    /// Reconstruction inputs are 8-bit samples, but the SAO search reads the
    /// reconstruction as `i32`, so the fixture keeps that width while staying
    /// in the range a reconstructed picture can actually hold.
    fn samples(seed: u64, n: usize) -> Vec<i32> {
        bytes(seed, n).into_iter().map(i32::from).collect()
    }

    /// Coded-residual fixtures for the quantized path: signed values wide
    /// enough that `pred + coded` leaves the 8-bit range in both directions,
    /// so every run exercises the clip at 0 and at 255 as well as the samples
    /// that pass through untouched.
    fn residuals(seed: u64, n: usize) -> Vec<i32> {
        bytes(seed, n)
            .into_iter()
            .map(|b| i32::from(b) * 4 - 480)
            .collect()
    }

    /// Every run length that exercises a full vector body, a partial one, and
    /// the scalar tail of each backend, plus lengths shorter than one vector.
    const RUNS: &[usize] = &[0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65];

    #[test]
    fn reconstruction_matches_the_scalar_reference_on_every_instruction_set() {
        let _guard = simd::test_lock();
        for &n in RUNS {
            let src = bytes(0xdead_beef_cafe_f00d, n);
            let pred = bytes(0x0123_4567_89ab_cdef, n);
            let mut expected = vec![0i32; n];
            reconstruct_row_scalar(&mut expected, &src, &pred);
            for isa in simd::available() {
                simd::set_override(Some(isa));
                let mut got = vec![0i32; n];
                reconstruct_row(&mut got, &src, &pred);
                assert_eq!(
                    got,
                    expected,
                    "{} reconstruction of {n} samples",
                    isa.name()
                );
            }
        }
        simd::set_override(None);
    }

    #[test]
    fn the_reconstruction_of_an_8_bit_source_is_the_source() {
        // `pred + (src − pred)` is `src`, and `src` is already inside the
        // 8-bit range, so the clip never fires. This is the property the
        // lossless PCM writer's reconstruction depends on, and it is checked
        // here against the dispatched kernel rather than the reference.
        let _guard = simd::test_lock();
        let src = bytes(0x5151_2626_3737_4848, 67);
        let pred = bytes(0x9999_1111_2222_3333, 67);
        for isa in simd::available() {
            simd::set_override(Some(isa));
            let mut got = vec![0i32; src.len()];
            reconstruct_row(&mut got, &src, &pred);
            let expected: Vec<i32> = src.iter().map(|&s| i32::from(s)).collect();
            assert_eq!(got, expected, "{}", isa.name());
        }
        simd::set_override(None);
    }

    #[test]
    fn the_edge_offset_search_matches_the_scalar_reference_on_every_instruction_set() {
        let _guard = simd::test_lock();
        for &n in RUNS {
            let here = samples(0x1111_2222_3333_4444, n);
            // Neighbors drawn from an overlapping window of the same fixture
            // so that all five `edgeIdx` values, including the skipped
            // category 0, occur rather than only the extremes.
            let a = samples(0x1111_2222_3333_4445, n);
            let b = samples(0x1111_2222_3333_4446, n);
            let src = bytes(0xfeed_face_dead_10cc, n);
            let mut expected = EdgeStats::default();
            edge_offset_row_scalar(&here, &a, &b, &src, &mut expected);
            for isa in simd::available() {
                simd::set_override(Some(isa));
                let mut got = EdgeStats::default();
                edge_offset_row(&here, &a, &b, &src, &mut got);
                assert_eq!(got, expected, "{} edge search over {n} samples", isa.name());
            }
        }
        simd::set_override(None);
    }

    /// The strided rectangles the #382 call-shape measurement was taken over,
    /// and the row-by-row scalar answer every arm has to reproduce.
    ///
    /// Strides wider than the rectangle are the case that matters: a CTB is a
    /// window into a plane, so the rows a rect call walks are not contiguous,
    /// and a kernel that ignored the pitch would still pass on a full-width
    /// rectangle. The widths straddle both vector steps and the heights cover
    /// luma and chroma CTBs.
    fn band_rect_fixture(width: usize, height: usize) -> (Vec<i32>, Vec<u8>, BandStats) {
        const STRIDE: usize = BAND_RECT_STRIDE;
        let mut here = samples(0x7777_8888_9999_aaaa, STRIDE * height);
        for (i, value) in here.iter_mut().enumerate() {
            *value = (i as i32 * 7) % 300 - 12;
        }
        let src = bytes(0x0123_4567_89ab_cdef, STRIDE * height);
        let mut expected = BandStats::default();
        for y in 0..height {
            band_offset_row_scalar(
                &here[y * STRIDE..y * STRIDE + width],
                &src[y * STRIDE..y * STRIDE + width],
                &mut expected,
            );
        }
        (here, src, expected)
    }

    /// The pitch [`band_rect_fixture`] lays its rows out at, wider than every
    /// rectangle measured against it.
    const BAND_RECT_STRIDE: usize = 71;

    /// The rectangles both the dispatch test and the x86 kernel test cover.
    const BAND_RECTS: &[(usize, usize)] = &[
        (1, 1),
        (3, 2),
        (4, 4),
        (7, 3),
        (8, 8),
        (16, 16),
        (17, 5),
        (64, 4),
    ];

    /// The once-per-CTB entry has to give the row-by-row answer under every
    /// pin, the same way the once-per-row entry does.
    #[test]
    fn the_band_offset_rect_matches_the_row_reference_on_every_instruction_set() {
        let _guard = simd::test_lock();
        const STRIDE: usize = BAND_RECT_STRIDE;
        for &(width, height) in BAND_RECTS {
            let (here, src, expected) = band_rect_fixture(width, height);
            for isa in simd::available() {
                simd::set_override(Some(isa));
                let mut got = BandStats::default();
                band_offset_rect(&here, STRIDE, &src, STRIDE, width, height, &mut got);
                assert_eq!(
                    got,
                    expected,
                    "{} band rect {width}x{height} at stride {STRIDE}",
                    isa.name()
                );
            }
        }
        simd::set_override(None);
    }

    /// The once-per-CTB x86 kernels are not dispatched to - #382 measured them
    /// as a regression - so nothing else reaches them. They are still asserted
    /// bit-exact here, for the same reason the once-per-row candidates are:
    /// the figures recorded for them have to be figures for kernels that would
    /// have been correct to land.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_x86_band_offset_rect_kernels_match_the_row_reference() {
        const STRIDE: usize = BAND_RECT_STRIDE;
        for &(width, height) in BAND_RECTS {
            let (here, src, expected) = band_rect_fixture(width, height);
            if is_x86_feature_detected!("sse4.1") {
                let mut got = BandStats::default();
                // SAFETY: SSE4.1 is detected, and the rectangle lies inside
                // both planes.
                unsafe {
                    x86::band_offset_rect_sse41(
                        &here, STRIDE, &src, STRIDE, width, height, &mut got,
                    );
                }
                assert_eq!(got, expected, "sse4.1 rect {width}x{height}");
            }
            if is_x86_feature_detected!("avx2") {
                let mut got = BandStats::default();
                // SAFETY: AVX2 is detected, and the rectangle lies inside both
                // planes.
                unsafe {
                    x86::band_offset_rect_avx2(
                        &here, STRIDE, &src, STRIDE, width, height, &mut got,
                    );
                }
                assert_eq!(got, expected, "avx2 rect {width}x{height}");
            }
        }
    }

    /// The same fixture as [`band_rect_fixture`] over a deliberately narrow band
    /// range, so [`x86::band_offset_rect_avx2_transposed`]'s register-resident
    /// path is actually taken rather than falling straight back to the scatter.
    ///
    /// `span` is how many consecutive bands the reconstruction occupies. The
    /// fixture above spans all 32, which is a fallback every time and would
    /// leave the transposed body untested.
    fn narrow_band_rect_fixture(
        width: usize,
        height: usize,
        span: i32,
    ) -> (Vec<i32>, Vec<u8>, BandStats) {
        const STRIDE: usize = BAND_RECT_STRIDE;
        let mut here = samples(0x4242_9999_1111_7777, STRIDE * height);
        for (i, value) in here.iter_mut().enumerate() {
            // Bands `10..10 + span`, which is neither at the bottom of the range
            // nor wrapping it.
            *value = 80 + (i as i32 * 5) % (span * 8);
        }
        let src = bytes(0xfeed_face_dead_beef, STRIDE * height);
        let mut expected = BandStats::default();
        for y in 0..height {
            band_offset_row_scalar(
                &here[y * STRIDE..y * STRIDE + width],
                &src[y * STRIDE..y * STRIDE + width],
                &mut expected,
            );
        }
        (here, src, expected)
    }

    /// The narrow-accumulator candidates #406 asked for have to give the
    /// row-by-row answer over every rectangle, on every instruction set the host
    /// offers, at both ends of the band-range switch the transposed one makes.
    ///
    /// This is the guard the acceptance criterion names. It covers three things
    /// the dispatch test alone would not: the transposed kernel, which is not
    /// dispatched to; the register-resident path of it, which only a narrow band
    /// range reaches; and the fold out of [`NarrowBandStats`], which is where a
    /// too-narrow accumulator would show up as a wrong total rather than as a
    /// crash.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_x86_narrow_band_rect_kernels_match_the_row_reference() {
        const STRIDE: usize = BAND_RECT_STRIDE;
        // `None` is the full-range fixture; `Some(span)` occupies `span`
        // consecutive bands, which is what selects the transposed kernel's
        // register-resident path over its fallback.
        let fixtures: &[Option<i32>] = &[None, Some(1), Some(2), Some(4), Some(8), Some(9)];
        for &(width, height) in BAND_RECTS {
            for &span in fixtures {
                let (here, src, expected) = match span {
                    None => band_rect_fixture(width, height),
                    Some(span) => narrow_band_rect_fixture(width, height, span),
                };
                let label = match span {
                    None => "full range".to_string(),
                    Some(span) => format!("{span}-band range"),
                };

                // The portable narrow control, which every host runs.
                let mut narrow = NarrowBandStats::default();
                band_offset_rect_narrow_scalar(
                    &here,
                    STRIDE,
                    &src,
                    STRIDE,
                    width,
                    height,
                    &mut narrow,
                );
                let mut got = BandStats::default();
                narrow.fold_into(&mut got);
                assert_eq!(got, expected, "narrow scalar {width}x{height}, {label}");

                if is_x86_feature_detected!("sse4.1") {
                    let mut narrow = NarrowBandStats::default();
                    // SAFETY: SSE4.1 is detected, and the rectangle lies inside
                    // both planes.
                    unsafe {
                        x86::band_offset_rect_sse41_narrow(
                            &here,
                            STRIDE,
                            &src,
                            STRIDE,
                            width,
                            height,
                            &mut narrow,
                        );
                    }
                    let mut got = BandStats::default();
                    narrow.fold_into(&mut got);
                    assert_eq!(got, expected, "sse4.1 narrow {width}x{height}, {label}");
                }
                if is_x86_feature_detected!("avx2") {
                    for (name, kernel) in [
                        (
                            "avx2 narrow",
                            x86::band_offset_rect_avx2_narrow as NarrowRectKernel,
                        ),
                        (
                            "avx2 transposed",
                            x86::band_offset_rect_avx2_transposed as NarrowRectKernel,
                        ),
                    ] {
                        let mut narrow = NarrowBandStats::default();
                        // SAFETY: AVX2 is detected, and the rectangle lies
                        // inside both planes.
                        unsafe {
                            kernel(&here, STRIDE, &src, STRIDE, width, height, &mut narrow);
                        }
                        let mut got = BandStats::default();
                        narrow.fold_into(&mut got);
                        assert_eq!(got, expected, "{name} {width}x{height}, {label}");
                    }
                }
            }
        }
    }

    /// The narrow once-per-CTB kernels, as a function pointer so the candidates
    /// can be held in one list.
    #[cfg(target_arch = "x86_64")]
    type NarrowRectKernel =
        unsafe fn(&[i32], usize, &[u8], usize, usize, usize, &mut NarrowBandStats);

    /// One named arm of [`bench_band_offset_rect`], boxed so shapes with
    /// different accumulator types can be held in one interleaved list.
    #[cfg(target_arch = "x86_64")]
    type BenchArm = (&'static str, Box<dyn Fn(&mut BandStats)>);

    /// What the §8.7.3 band search costs *per CTB*, over the two CTB shapes the
    /// encoder actually asks for and over the band ranges
    /// `crates/zvidlib-hevc-encoder/tests/sao_band_occupancy.rs` measured real content to have.
    ///
    /// Ignored by default because it measures rather than asserts; run it with
    /// `cargo test -p zvidlib-hevc-encoder --release --lib
    /// recon_simd::tests::bench_band_offset_rect -- --ignored --nocapture`.
    ///
    /// This is deliberately not `bench_band_offset_row`. That benchmark times
    /// one L1-resident run of up to 1024 samples back to back with `stats` hot,
    /// and #340 and #382 between them established that its answer does not
    /// transfer to the encoder. This one times a 16x16 luma CTB and an 8x8
    /// chroma CTB — the only two rectangles [`super::band_offset_rect`] is ever
    /// called with — including the per-CTB zeroing and fold that a whole-CTB
    /// accumulator has to pay for and a per-row one does not. It is still an
    /// isolated benchmark and still does not decide anything on its own; it
    /// exists so a shape that cannot even win here is not carried as far as a
    /// paired whole-encoder draw.
    ///
    /// The arms are interleaved within each round and the reported time is the
    /// minimum across rounds; the spread column is how far an arm's worst round
    /// sat above its own best, and a ratio nearer 1.00x than that spread has not
    /// separated.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "benchmark; run explicitly with --ignored --nocapture"]
    fn bench_band_offset_rect() {
        use std::hint::black_box;

        const ROUNDS: usize = 15;
        /// CTBs classified per timed call, held constant across the shapes so a
        /// chroma CTB is not measured over a sixteenth of a luma one's work.
        const SAMPLES_PER_CALL: usize = 1 << 20;
        /// The two rectangles `recon::band_stats` asks for, at the pitch a
        /// picture-sized plane has rather than a packed one.
        const SHAPES: &[(&str, usize, usize)] = &[("luma 16x16", 16, 16), ("chroma 8x8", 8, 8)];
        /// Band ranges to time each shape over.
        ///
        /// `None` spans all 32 bands, which is the synthetic encoder content's
        /// luma; the numbered spans are what the occupancy measurement found in
        /// video, where 38.4% of CTBs occupy 4 bands or fewer.
        const SPANS: &[Option<i32>] = &[None, Some(12), Some(4)];

        if !is_x86_feature_detected!("avx2") {
            println!("# host has no AVX2; nothing to measure");
            return;
        }
        println!(
            "# per-CTB band search, host dispatch site hevc_recon: {:?}",
            isa()
        );

        for &(shape, width, height) in SHAPES {
            for &span in SPANS {
                const STRIDE: usize = BAND_RECT_STRIDE;
                let (here, src, expected) = match span {
                    None => band_rect_fixture(width, height),
                    Some(span) => narrow_band_rect_fixture(width, height, span),
                };
                let calls = SAMPLES_PER_CALL / (width * height);

                // Every arm produces a `BandStats`, including the narrow ones,
                // so each pays the fold and the widening its shape implies and
                // none is credited with work it skipped.
                let mut arms: Vec<BenchArm> = Vec::new();
                let (h, s) = (here.clone(), src.clone());
                arms.push((
                    "rows (reference)",
                    Box::new(move |stats: &mut BandStats| {
                        for y in 0..height {
                            band_offset_row_scalar(
                                &h[y * STRIDE..y * STRIDE + width],
                                &s[y * STRIDE..y * STRIDE + width],
                                stats,
                            );
                        }
                    }),
                ));
                let (h, s) = (here.clone(), src.clone());
                arms.push((
                    "narrow scalar",
                    Box::new(move |stats: &mut BandStats| {
                        let mut narrow = NarrowBandStats::default();
                        band_offset_rect_narrow_scalar(
                            &h,
                            STRIDE,
                            &s,
                            STRIDE,
                            width,
                            height,
                            &mut narrow,
                        );
                        narrow.fold_into(stats);
                    }),
                ));
                let (h, s) = (here.clone(), src.clone());
                arms.push((
                    "avx2 wide scatter",
                    Box::new(move |stats: &mut BandStats| {
                        // SAFETY: AVX2 was detected above.
                        unsafe {
                            x86::band_offset_rect_avx2(
                                &h, STRIDE, &s, STRIDE, width, height, stats,
                            );
                        }
                    }),
                ));
                for (name, kernel) in [
                    (
                        "avx2 narrow",
                        x86::band_offset_rect_avx2_narrow as NarrowRectKernel,
                    ),
                    (
                        "avx2 transposed",
                        x86::band_offset_rect_avx2_transposed as NarrowRectKernel,
                    ),
                ] {
                    let (h, s) = (here.clone(), src.clone());
                    arms.push((
                        name,
                        Box::new(move |stats: &mut BandStats| {
                            let mut narrow = NarrowBandStats::default();
                            // SAFETY: AVX2 was detected above.
                            unsafe {
                                kernel(&h, STRIDE, &s, STRIDE, width, height, &mut narrow);
                            }
                            narrow.fold_into(stats);
                        }),
                    ));
                }

                // The same two narrow kernels with the fold dropped. Their
                // answer is wrong on purpose — they are not asserted against
                // `expected` below — and they exist only to price the fold,
                // which is the one cost a narrow whole-CTB accumulator adds and
                // a per-row `BandStats` does not. If a narrow arm is still not
                // ahead of the reference with its fold removed, no rewiring of
                // the caller to consume `NarrowBandStats` directly could rescue
                // it, and the decomposition is answered rather than deferred.
                let (h, s) = (here.clone(), src.clone());
                arms.push((
                    "narrow scalar, no fold",
                    Box::new(move |_stats: &mut BandStats| {
                        let mut narrow = NarrowBandStats::default();
                        band_offset_rect_narrow_scalar(
                            &h,
                            STRIDE,
                            &s,
                            STRIDE,
                            width,
                            height,
                            &mut narrow,
                        );
                        black_box(&narrow);
                    }),
                ));
                let (h, s) = (here.clone(), src.clone());
                arms.push((
                    "avx2 narrow, no fold",
                    Box::new(move |_stats: &mut BandStats| {
                        let mut narrow = NarrowBandStats::default();
                        // SAFETY: AVX2 was detected above.
                        unsafe {
                            x86::band_offset_rect_avx2_narrow(
                                &h,
                                STRIDE,
                                &s,
                                STRIDE,
                                width,
                                height,
                                &mut narrow,
                            );
                        }
                        black_box(&narrow);
                    }),
                ));
                /// How many leading arms produce the reference answer and are
                /// asserted against it. The trailing fold-priced arms do not.
                const ASSERTED_ARMS: usize = 5;

                let mut best = vec![f64::INFINITY; arms.len()];
                let mut worst = vec![0f64; arms.len()];
                for _ in 0..ROUNDS {
                    for (arm, (name, run)) in arms.iter().enumerate() {
                        let mut stats = BandStats::default();
                        let start = std::time::Instant::now();
                        for _ in 0..calls {
                            // A fresh `BandStats` per call, because the encoder
                            // takes one per CTB and zeroing it is part of what
                            // narrowing the accumulator is supposed to save.
                            let mut per_ctb = BandStats::default();
                            run(black_box(&mut per_ctb));
                            stats.sums[0] += black_box(per_ctb.sums[0]);
                        }
                        let secs = start.elapsed().as_secs_f64();
                        if arm < ASSERTED_ARMS {
                            let mut once = BandStats::default();
                            run(&mut once);
                            assert_eq!(once, expected, "{name} diverged");
                        }
                        black_box(&stats);
                        best[arm] = best[arm].min(secs);
                        worst[arm] = worst[arm].max(secs);
                    }
                }

                let label = match span {
                    None => "all 32 bands".to_string(),
                    Some(span) => format!("{span}-band range"),
                };
                println!();
                println!("{shape}, {label}, {calls} CTBs per round, best of {ROUNDS} rounds");
                println!(
                    "{:<24}{:>12}{:>12}{:>12}",
                    "arm", "MCTB/s", "ratio", "spread"
                );
                for (arm, (name, _)) in arms.iter().enumerate() {
                    println!(
                        "{:<24}{:>12.2}{:>11.2}x{:>11.1}%",
                        name,
                        calls as f64 / best[arm] / 1e6,
                        best[0] / best[arm],
                        100.0 * (worst[arm] / best[arm] - 1.0),
                    );
                }
            }
        }
    }

    #[test]
    fn the_band_offset_search_matches_the_scalar_reference_on_every_instruction_set() {
        let _guard = simd::test_lock();
        for &n in RUNS {
            // A reconstruction spanning the full 8-bit range so every one of
            // the 32 bands is reachable, plus samples outside it so the
            // kernel's clamp is exercised alongside the unclamped error.
            let mut here = samples(0x7777_8888_9999_aaaa, n);
            for (i, h) in here.iter_mut().enumerate() {
                match i % 8 {
                    0 => *h = -7,
                    1 => *h = 262,
                    _ => {}
                }
            }
            let src = bytes(0xc0ff_ee00_1234_5678, n);
            let mut expected = BandStats::default();
            band_offset_row_scalar(&here, &src, &mut expected);
            assert_eq!(
                expected.counts.iter().sum::<i64>(),
                n as i64,
                "every sample lands in exactly one band"
            );
            for isa in simd::available() {
                simd::set_override(Some(isa));
                let mut got = BandStats::default();
                band_offset_row(&here, &src, &mut got);
                assert_eq!(got, expected, "{} band search over {n} samples", isa.name());
            }
        }
        simd::set_override(None);
    }

    #[test]
    fn the_band_search_accumulates_into_existing_stats() {
        // `band_stats` gathers a whole CTB by calling the kernel once per row,
        // so a second call has to add to the first rather than replace it.
        let _guard = simd::test_lock();
        let here = samples(0x3131_4141_5151_6161, 37);
        let src = bytes(0x2020_3030_4040_5050, 37);
        let mut expected = BandStats::default();
        band_offset_row_scalar(&here, &src, &mut expected);
        band_offset_row_scalar(&here, &src, &mut expected);
        for isa in simd::available() {
            simd::set_override(Some(isa));
            let mut got = BandStats::default();
            band_offset_row(&here, &src, &mut got);
            band_offset_row(&here, &src, &mut got);
            assert_eq!(got, expected, "{}", isa.name());
        }
        simd::set_override(None);
    }

    #[test]
    fn every_band_is_reachable_and_counted_once() {
        // One sample per band, at the low edge of each, so the §8.7.3.2
        // `sample >> (bitDepth - 5)` mapping is exercised end to end.
        let here: Vec<i32> = (0..32).map(|b| b * 8).collect();
        let src = vec![0u8; 32];
        let mut stats = BandStats::default();
        band_offset_row_scalar(&here, &src, &mut stats);
        assert_eq!(stats.counts, [1i64; 32]);
        let expected: Vec<i64> = (0..32).map(|b| -(b as i64) * 8).collect();
        assert_eq!(stats.sums.to_vec(), expected);
    }

    #[test]
    fn a_sample_outside_the_8_bit_range_still_lands_in_an_end_band() {
        // The reconstruction is clipped before it reaches the search, but the
        // kernel clamps anyway so an out-of-range sample cannot index past the
        // 32-band table. The error stays unclamped, matching the reference.
        let here = [-9i32, 300];
        let src = [4u8, 4];
        let mut stats = BandStats::default();
        band_offset_row_scalar(&here, &src, &mut stats);
        assert_eq!(stats.counts[0], 1);
        assert_eq!(stats.counts[31], 1);
        assert_eq!(stats.sums[0], 13);
        assert_eq!(stats.sums[31], -296);
    }

    #[test]
    fn every_edge_category_is_reachable_and_counted_once() {
        // One sample per `edgeIdx` 0..=4, in order, so every arm of the
        // §8.7.3.2 mapping is exercised including the dropped category 0.
        let here = [10, 10, 10, 10, 10];
        let a = [20, 20, 10, 10, 5];
        let b = [20, 10, 10, 5, 5];
        let src = [12u8, 13, 14, 15, 16];
        let mut stats = EdgeStats::default();
        edge_offset_row_scalar(&here, &a, &b, &src, &mut stats);
        // edgeIdx 0, 1, 2, 3, 4 => categories 1, 2, (dropped), 3, 4.
        assert_eq!(stats.counts, [0, 1, 1, 1, 1]);
        assert_eq!(stats.sums, [0, 2, 3, 5, 6]);
    }

    #[test]
    fn the_coded_add_and_clip_matches_the_scalar_reference_on_every_instruction_set() {
        let _guard = simd::test_lock();
        for &n in RUNS {
            let pred = samples(0x1a2b_3c4d_5e6f_7081, n);
            let coded = residuals(0x7fff_0001_2345_6789, n);
            let mut expected = vec![0i32; n];
            add_clip_row_scalar(&mut expected, &pred, &coded);
            for isa in simd::available() {
                simd::set_override(Some(isa));
                let mut got = vec![0i32; n];
                add_clip_row(&mut got, &pred, &coded);
                assert_eq!(got, expected, "{} add-and-clip of {n} samples", isa.name());
            }
        }
        simd::set_override(None);
    }

    #[test]
    fn the_coded_add_and_clip_saturates_at_both_ends_of_the_8_bit_range() {
        // The fixture above is only a bit-exactness check against the scalar
        // reference; this pins the §8.6.6 clip itself, including a residual
        // far outside the range any single sample could reach unclipped.
        let _guard = simd::test_lock();
        let pred = [0i32, 128, 255, 200, 40, 128, 128];
        let coded = [-1i32, -200, 1, 100, -100, 32_767, -32_768];
        let expected = [0i32, 0, 255, 255, 0, 255, 0];
        for isa in simd::available() {
            simd::set_override(Some(isa));
            let mut got = [0i32; 7];
            add_clip_row(&mut got, &pred, &coded);
            assert_eq!(got, expected, "{}", isa.name());
        }
        simd::set_override(None);
    }

    #[test]
    fn the_detected_instruction_set_is_the_best_one_this_machine_supports() {
        let _guard = simd::test_lock();
        simd::set_override(None);
        let expected = match simd::detected() {
            SimdIsa::Scalar => Isa::Scalar,
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Sse41 => Isa::Sse41,
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 => Isa::Avx2,
            #[cfg(target_arch = "aarch64")]
            SimdIsa::Neon => Isa::Neon,
            #[allow(unreachable_patterns)]
            _ => Isa::Scalar,
        };
        assert_eq!(isa(), expected);
    }

    /// Each vectorized implementation is checked directly rather than only
    /// through dispatch, so a machine that selects AVX2 still validates the
    /// SSE4.1 code as well.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn every_supported_x86_implementation_matches_the_scalar_reference() {
        for &n in RUNS {
            let src = bytes(0xabcd_ef01_2345_6789, n);
            let pred = bytes(0x1357_9bdf_0246_8ace, n);
            let here = samples(0x2222_3333_4444_5555, n);
            let a = samples(0x2222_3333_4444_5556, n);
            let b = samples(0x2222_3333_4444_5557, n);
            let mut recon_expected = vec![0i32; n];
            reconstruct_row_scalar(&mut recon_expected, &src, &pred);
            let coded = residuals(0x0f1e_2d3c_4b5a_6978, n);
            let mut add_clip_expected = vec![0i32; n];
            add_clip_row_scalar(&mut add_clip_expected, &here, &coded);
            let mut sao_expected = EdgeStats::default();
            edge_offset_row_scalar(&here, &a, &b, &src, &mut sao_expected);
            if is_x86_feature_detected!("sse4.1") {
                let mut got = vec![0i32; n];
                let mut stats = EdgeStats::default();
                // SAFETY: the feature was just detected and every slice is `n` long.
                unsafe {
                    x86::reconstruct_row_sse41(&mut got, &src, &pred);
                    x86::edge_offset_row_sse41(&here, &a, &b, &src, &mut stats);
                }
                let mut got_add_clip = vec![0i32; n];
                // SAFETY: as above.
                unsafe { x86::add_clip_row_sse41(&mut got_add_clip, &here, &coded) }
                assert_eq!(got, recon_expected, "SSE4.1 reconstruction of {n}");
                assert_eq!(
                    got_add_clip, add_clip_expected,
                    "SSE4.1 add-and-clip of {n}"
                );
                assert_eq!(stats, sao_expected, "SSE4.1 edge search over {n}");
            }
            if is_x86_feature_detected!("avx2") {
                let mut got = vec![0i32; n];
                let mut stats = EdgeStats::default();
                // SAFETY: the feature was just detected and every slice is `n` long.
                unsafe {
                    x86::reconstruct_row_avx2(&mut got, &src, &pred);
                    x86::edge_offset_row_avx2(&here, &a, &b, &src, &mut stats);
                }
                let mut got_add_clip = vec![0i32; n];
                // SAFETY: as above.
                unsafe { x86::add_clip_row_avx2(&mut got_add_clip, &here, &coded) }
                assert_eq!(got, recon_expected, "AVX2 reconstruction of {n}");
                assert_eq!(got_add_clip, add_clip_expected, "AVX2 add-and-clip of {n}");
                assert_eq!(stats, sao_expected, "AVX2 edge search over {n}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "destination and prediction rows differ")]
    fn a_prediction_row_of_the_wrong_length_is_rejected() {
        let mut dst = [0i32; 8];
        reconstruct_row(&mut dst, &[0u8; 8], &[0u8; 7]);
    }

    #[test]
    #[should_panic(expected = "run and source differ")]
    fn a_band_source_run_of_the_wrong_length_is_rejected() {
        let mut stats = BandStats::default();
        band_offset_row(&[0i32; 8], &[0u8; 7], &mut stats);
    }

    #[test]
    #[should_panic(expected = "destination and residual rows differ")]
    fn a_coded_residual_row_of_the_wrong_length_is_rejected() {
        let mut dst = [0i32; 8];
        add_clip_row(&mut dst, &[0i32; 8], &[0i32; 7]);
    }

    #[test]
    #[should_panic(expected = "run and second neighbor differ")]
    fn a_neighbor_run_of_the_wrong_length_is_rejected() {
        let mut stats = EdgeStats::default();
        edge_offset_row(&[0i32; 8], &[0i32; 8], &[0i32; 7], &[0u8; 8], &mut stats);
    }

    /// Both x86_64 candidate shapes for the band search, at both vector
    /// widths, against the scalar reference. They are not dispatched to, so
    /// this is what says the measurement below is a measurement of a kernel
    /// that would be correct to land rather than of a faster wrong answer.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_x86_band_offset_candidates_match_the_scalar_reference() {
        for &n in RUNS {
            let mut here = samples(0x7777_8888_9999_aaaa, n);
            for (i, h) in here.iter_mut().enumerate() {
                match i % 8 {
                    0 => *h = -7,
                    1 => *h = 262,
                    _ => {}
                }
            }
            let src = bytes(0xc0ff_ee00_1234_5678, n);
            let mut expected = BandStats::default();
            band_offset_row_scalar(&here, &src, &mut expected);

            if is_x86_feature_detected!("sse4.1") {
                for (name, f) in x86_band_candidates_sse41() {
                    let mut got = BandStats::default();
                    // SAFETY: SSE4.1 is detected, and the runs are equal length.
                    unsafe { f(&here, &src, &mut got) };
                    assert_eq!(got, expected, "{name} over {n} samples");
                }
            }
            if is_x86_feature_detected!("avx2") {
                for (name, f) in x86_band_candidates_avx2() {
                    let mut got = BandStats::default();
                    // SAFETY: AVX2 is detected, and the runs are equal length.
                    unsafe { f(&here, &src, &mut got) };
                    assert_eq!(got, expected, "{name} over {n} samples");
                }
            }
            if host_has_avx512_conflict() {
                for (name, f) in x86_band_candidates_avx512() {
                    let mut got = BandStats::default();
                    // SAFETY: AVX-512F and AVX-512CD are detected, and the runs
                    // are equal length.
                    unsafe { f(&here, &src, &mut got) };
                    assert_eq!(got, expected, "{name} over {n} samples");
                }
            }
        }
    }

    /// The type every band-offset arm the measurement times shares.
    #[cfg(target_arch = "x86_64")]
    type BandKernel = unsafe fn(&[i32], &[u8], &mut BandStats);

    #[cfg(target_arch = "x86_64")]
    fn x86_band_candidates_sse41() -> [(&'static str, BandKernel); 2] {
        [
            ("sse41 staged", x86::band_offset_row_sse41_staged),
            ("sse41 lanes", x86::band_offset_row_sse41_lanes),
        ]
    }

    #[cfg(target_arch = "x86_64")]
    fn x86_band_candidates_avx2() -> [(&'static str, BandKernel); 2] {
        [
            ("avx2 staged", x86::band_offset_row_avx2_staged),
            ("avx2 lanes", x86::band_offset_row_avx2_lanes),
        ]
    }

    /// The AVX-512 candidates, which need AVX-512CD for `vpconflictd` as well
    /// as AVX-512F for the classification.
    #[cfg(target_arch = "x86_64")]
    fn x86_band_candidates_avx512() -> [(&'static str, BandKernel); 2] {
        [
            ("avx512 staged", x86::band_offset_row_avx512_staged),
            ("avx512 conflict", x86::band_offset_row_avx512_conflict),
        ]
    }

    /// Whether this host can run the AVX-512 candidates at all.
    #[cfg(target_arch = "x86_64")]
    fn host_has_avx512_conflict() -> bool {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512cd")
    }

    /// What the §8.7.3 band-offset search costs on x86_64, scalar reference
    /// against every candidate shape, at the run lengths #305's NEON
    /// measurement used.
    ///
    /// Ignored by default because it measures rather than asserts; run it with
    /// `cargo test -p zvidlib-hevc-encoder --release --lib
    /// recon_simd::tests::bench_band_offset_row -- --ignored --nocapture`.
    ///
    /// The runs are L1-resident and the arms are interleaved within each round
    /// — every arm is timed once per round, and the reported time is the
    /// minimum across rounds — so a scheduling artifact has to hit the same arm
    /// in every round to survive. The spread column is what separates a result
    /// from noise: it is how far the *worst* round of an arm sat above its own
    /// best, and a ratio nearer 1.00x than that spread has not separated from
    /// the reference.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "benchmark; run explicitly with --ignored --nocapture"]
    fn bench_band_offset_row() {
        use std::hint::black_box;

        /// The run lengths #305 timed on NEON.
        const LENGTHS: &[usize] = &[16, 64, 256, 1024];
        const ROUNDS: usize = 15;
        /// Samples classified per timed call, held constant across the run
        /// lengths so a short run is not measured over less work than a long
        /// one.
        const SAMPLES_PER_CALL: usize = 1 << 20;

        println!("# host instruction sets (band-offset measurement)");
        for (name, present) in [
            ("sse4.1", is_x86_feature_detected!("sse4.1")),
            ("avx2", is_x86_feature_detected!("avx2")),
            ("avx512f", is_x86_feature_detected!("avx512f")),
            ("avx512cd", is_x86_feature_detected!("avx512cd")),
            ("avx512bw", is_x86_feature_detected!("avx512bw")),
            ("avx512vl", is_x86_feature_detected!("avx512vl")),
        ] {
            println!("#   {name}: {present}");
        }
        println!("# dispatch site hevc_recon detected: {:?}", isa());

        for &n in LENGTHS {
            let here = {
                let mut v = samples(0x7777_8888_9999_aaaa, n);
                for (i, h) in v.iter_mut().enumerate() {
                    if i % 37 == 0 {
                        *h = 262;
                    }
                }
                v
            };
            let src = bytes(0xc0ff_ee00_1234_5678, n);
            let calls = SAMPLES_PER_CALL / n;

            let mut arms: Vec<(&'static str, BandKernel)> =
                vec![("scalar", band_offset_row_scalar as BandKernel)];
            if is_x86_feature_detected!("sse4.1") {
                arms.extend(x86_band_candidates_sse41());
            }
            if is_x86_feature_detected!("avx2") {
                arms.extend(x86_band_candidates_avx2());
            }
            if host_has_avx512_conflict() {
                arms.extend(x86_band_candidates_avx512());
            }

            let mut best = vec![f64::INFINITY; arms.len()];
            let mut worst = vec![0f64; arms.len()];
            let reference = {
                let mut stats = BandStats::default();
                band_offset_row_scalar(&here, &src, &mut stats);
                stats
            };
            for _ in 0..ROUNDS {
                for (arm, (name, f)) in arms.iter().enumerate() {
                    let mut stats = BandStats::default();
                    let start = std::time::Instant::now();
                    for _ in 0..calls {
                        // SAFETY: every candidate's feature was detected above.
                        unsafe { f(black_box(&here), black_box(&src), &mut stats) };
                    }
                    let secs = start.elapsed().as_secs_f64();
                    black_box(&stats);
                    assert_eq!(
                        stats.counts.iter().sum::<i64>(),
                        (n * calls) as i64,
                        "{name} lost samples"
                    );
                    assert_eq!(stats.sums[0] / calls as i64, reference.sums[0], "{name}");
                    best[arm] = best[arm].min(secs);
                    worst[arm] = worst[arm].max(secs);
                }
            }

            println!();
            println!("run of {n} samples, {calls} calls per round, best of {ROUNDS} rounds");
            println!(
                "{:<14}{:>12}{:>12}{:>12}",
                "arm", "Msamp/s", "ratio", "spread"
            );
            let samples_done = (n * calls) as f64;
            for (arm, (name, _)) in arms.iter().enumerate() {
                println!(
                    "{:<14}{:>12.1}{:>11.2}x{:>11.1}%",
                    name,
                    samples_done / best[arm] / 1e6,
                    best[0] / best[arm],
                    100.0 * (worst[arm] / best[arm] - 1.0),
                );
            }
        }
    }
}
