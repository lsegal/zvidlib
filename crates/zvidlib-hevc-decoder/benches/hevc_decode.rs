//! Scalar-versus-SIMD benchmarks for zvidlib's pure-Rust HEVC software decoder.
//!
//! The companion to `crates/zvidlib-av1-decoder/benches/av1_decode.rs`, for the
//! other software decoder. It answers three questions separately: how fast a
//! whole 1080p HEVC frame decodes, how much of that is the decoder's own work
//! rather than the RGBA output conversion every application pays on the way
//! out, and where the time inside a decode goes. Every group runs once per
//! instruction set `zvidlib_core::simd::available()` reports, through the
//! crate-wide override in [`zvidlib_core::simd`], and `benches/support/isa.rs`
//! asserts both that each arm is bit-exact with scalar before timing it and
//! that the override really landed in every dispatch family — so a reported
//! speedup cannot come from a kernel that quietly diverged or a switch that
//! never took effect.
//!
//! # Groups
//!
//! | Group | Stage | Vectorized |
//! | --- | --- | --- |
//! | `hevc_decode_1080p` | whole-frame decode through `ExactFrameReader` | n/a |
//! | `hevc_decode` | whole-frame `submit`-to-RGBA round trip, one arm per instruction set | n/a |
//! | `hevc_decode_to_picture` | the same decode stopping at the decoded `Picture` | n/a |
//! | `hevc_inter_pred` | §8.5.3.3 interpolation + weighted combine, over the measured prediction-unit mix | yes |
//! | `hevc_intra_pred` | §8.4.4.2 reference smoothing, planar / DC / angular | yes |
//! | `hevc_deblock` | §8.7.2 luma block-edge deblocking | yes |
//! | `hevc_sao` | §8.7.3 sample adaptive offset, band and edge | yes |
//! | `hevc_inverse_transform` | §8.6 dequantization + inverse DCT/DST | yes |
//! | `hevc_color_convert` | decoder output YUV420-to-RGBA conversion | yes |
//! | `hevc_cabac` | §9.3.4 arithmetic bin decoding | no, by design |
//!
//! The three whole-frame groups need the bundled sample and so sit behind
//! `ZVIDLIB_BENCH_LARGE=1`; the per-stage groups do not and always run.
//!
//! # Decode is not the round trip
//!
//! `hevc_decode` measures `submit` to RGBA, which is what an application pays
//! per frame and so is worth keeping. It is not, however, a decode: the
//! `picture_to_rgba` pass at the end of it was a third of the interval (issue
//! #189's stage attribution, recorded in `benches/README.md`) with no vector
//! kernel behind it until issue #219 gave it one, so a ratio taken off that
//! group used to have a third of its denominator pinned no matter how fast the
//! decoding kernels got.
//! `hevc_decode_to_picture` is the same decode over the same access units,
//! collecting the decoded pictures instead of converting them, and is the group
//! to read a decode ratio off. `hevc_color_convert` times the conversion
//! itself, so the stage is measured directly rather than inferred by
//! subtracting one whole-frame group from another.
//!
//! A whole-frame group makes a regression *observable*; the per-stage groups
//! make it *attributable*. `hevc_cabac` is here precisely because it has no
//! vector path and is not expected to grow one — the arithmetic decoder is
//! inherently serial, so whatever fraction of a decode it owns is the ceiling on
//! what vectorizing everything else can buy, and that is only readable next to
//! the other stages in the same report.
//!
//! The per-stage inputs come from `zvidlib_hevc_decoder::decode_bench`, a narrow public
//! surface over the otherwise crate-private HEVC engine, which is what lets an
//! external benchmark crate reach the individual stages at all.
//!
//! See `benches/README.md` for how to run and filter the suite.

mod support;

use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use zvidlib_core::{
    CancellationToken, EncodedVideoSample, ExactFrameReader, FrameIndex, Limits, VideoDecoderConfig,
};
use zvidlib_hevc_decoder::decode_bench::{HevcStageInputs, decode_frames, decode_pictures};
use zvidlib_hevc_decoder::native_hevc_video_decoder_factory;

use support::isa::{IsaWorkload, bench_across_isas, log_host_isas};
use support::{FrameWork, group_name, report_throughput};

/// Environment variable that opts into the long-running 1080p groups.
///
/// The bundled sample is 768 frames of 1920x1080 through a pure-Rust decoder, so
/// a default `cargo bench` would take minutes. Keeping the whole-frame groups
/// opt-in leaves the per-stage ones fast enough for an ordinary edit loop.
const LARGE_GROUP_ENV: &str = "ZVIDLIB_BENCH_LARGE";

/// The number of 1080p frames the long-running group decodes per iteration.
const LARGE_GROUP_FRAMES: u64 = 4;

/// Luma dimensions the per-stage groups run over.
const ISA_WIDTH: usize = 1920;
const ISA_HEIGHT: usize = 1080;

/// Frames of the bundled sample one whole-frame scalar-vs-SIMD iteration
/// decodes.
///
/// Enough to cover a key frame plus a run of inter frames, so inter prediction,
/// the in-loop filters, and the inverse transforms all run.
const ISA_HEVC_FRAMES: u64 = 8;

/// The bundled 1080p HEVC sample, decoded both ways. Opt-in; see
/// [`LARGE_GROUP_ENV`].
///
/// `sequential_from_keyframe` is the round trip an application pays, through
/// the public reader and out to RGBA. `sequential_from_keyframe_to_picture`
/// decodes the same leading frames and stops at the decoded picture, so the
/// decoder's own work is visible without the output conversion on top of it.
/// The two are not a subtraction — the reader arm carries seek and index
/// bookkeeping the direct arm does not, and each carries its own output fold —
/// but they bracket the decode, and `hevc_color_convert` measures the
/// conversion itself.
fn hevc_decode_1080p(criterion: &mut Criterion) {
    if std::env::var_os(LARGE_GROUP_ENV).is_none() {
        println!("# skipping the 1080p HEVC group; set {LARGE_GROUP_ENV}=1 to run it",);
        return;
    }

    let sample = support::bundled_hevc_sample();
    let name = group_name("hevc_decode_1080p");
    let mut group = criterion.benchmark_group(&name);
    group.sample_size(10);
    report_throughput(
        &mut group,
        "sequential_from_keyframe",
        FrameWork::new(LARGE_GROUP_FRAMES, sample.width, sample.height),
    );
    group.bench_function("sequential_from_keyframe", |bencher| {
        bencher.iter(|| {
            let mut reader = ExactFrameReader::new(
                &native_hevc_video_decoder_factory(),
                sample.configuration.clone(),
                sample.samples.clone(),
                Limits::default(),
            )
            .unwrap();
            let cancellation = CancellationToken::new();
            for index in 0..LARGE_GROUP_FRAMES {
                black_box(reader.get(FrameIndex(index), &cancellation).unwrap());
            }
        });
    });
    report_throughput(
        &mut group,
        "sequential_from_keyframe_to_picture",
        FrameWork::new(LARGE_GROUP_FRAMES, sample.width, sample.height),
    );
    group.bench_function("sequential_from_keyframe_to_picture", |bencher| {
        bencher.iter(|| {
            black_box(decode_pictures(
                &sample.configuration,
                &sample.samples,
                &Limits::default(),
                LARGE_GROUP_FRAMES,
            ))
        });
    });
    group.finish();
}

/// The bundled 1080p HEVC sample decoded through zvidlib's own software
/// decoder, once per instruction set.
///
/// This is the round trip an application pays per frame: decode plus the
/// `picture_to_rgba` output conversion, which issue #189's attribution put at a
/// third of it. [`hevc_decode_to_picture_by_isa`] is the same decode without
/// that tail, and is the group to read a decode ratio off; this one is kept
/// because the round-trip cost is real.
///
/// It is also the group the issue's "the switch actually reaches the HEVC
/// kernels" requirement rides on. Whether it shows a *timing* difference is host- and
/// kernel-dependent — it comes out near parity on Apple Silicon, where LLVM
/// auto-vectorizes the scalar reference well under `lto = "fat"` — so
/// `bench_across_isas` asserts the override landed rather than inferring it
/// from the clock. Opt-in behind the same environment variable as the other
/// 1080p group.
fn hevc_decode_by_isa(criterion: &mut Criterion) {
    bench_bundled_decode_across_isas(criterion, "hevc_decode", "per-ISA", decode_frames);
}

/// The bundled 1080p sample decoded to the `Picture` — no output conversion —
/// once per instruction set.
///
/// Issue #220: this is the group a decode ratio is read off. [`hevc_decode`]
/// includes `picture_to_rgba`, which issue #189's attribution put at a third of
/// that interval, so its ratio mixes decoding with an output stage — one that
/// is vectorized as of issue #219 but is still not decoding. Same
/// sample, same access units, same frame count as that group; the only
/// difference is what happens to the decoded picture.
///
/// [`hevc_decode`]: hevc_decode_by_isa
fn hevc_decode_to_picture_by_isa(criterion: &mut Criterion) {
    bench_bundled_decode_across_isas(
        criterion,
        "hevc_decode_to_picture",
        "picture-only",
        decode_pictures,
    );
}

/// The signature `decode_frames` and `decode_pictures` share: decode the leading `frames`
/// access units and return a digest of what was produced.
type BundledDecode = fn(&VideoDecoderConfig, &[EncodedVideoSample], &Limits, u64) -> Vec<u8>;

/// Runs `decode` over the bundled 1080p sample's first [`ISA_HEVC_FRAMES`] frames once per
/// instruction set, as the `group` criterion group. Opt-in behind [`LARGE_GROUP_ENV`]; `kind`
/// names the group in the message printed when it is skipped.
fn bench_bundled_decode_across_isas(
    criterion: &mut Criterion,
    group: &str,
    kind: &str,
    decode: BundledDecode,
) {
    if std::env::var_os(LARGE_GROUP_ENV).is_none() {
        println!("# skipping the {kind} 1080p HEVC group; set {LARGE_GROUP_ENV}=1 to run it");
        return;
    }
    let sample = support::bundled_hevc_sample();
    let workload = IsaWorkload {
        measurement_time: std::time::Duration::from_secs(10),
        ..IsaWorkload::new(
            group,
            FrameWork::new(ISA_HEVC_FRAMES, sample.width, sample.height),
        )
    };
    bench_across_isas(criterion, &workload, || {
        decode(
            &sample.configuration,
            &sample.samples,
            &Limits::default(),
            ISA_HEVC_FRAMES,
        )
    });
}

/// The prepared per-stage HEVC inputs, built once per process.
///
/// Construction allocates a 1080p luma plane, a full 4:2:0 picture, several
/// thousand intra reference arrays and coefficient blocks, and the CABAC
/// buffer. That is setup, not measurement, so it is cached here rather than
/// repeated per group — and it is deliberately outside every timed loop.
fn hevc_stage_inputs() -> &'static HevcStageInputs {
    static INPUTS: std::sync::OnceLock<HevcStageInputs> = std::sync::OnceLock::new();
    INPUTS.get_or_init(|| HevcStageInputs::new(ISA_WIDTH, ISA_HEIGHT))
}

/// A per-stage HEVC group: one arm per available instruction set, sized by the
/// samples that stage actually touches.
///
/// The stages are timed separately from the whole-frame group so a regression
/// can be attributed to a kernel rather than only observed at the frame level,
/// and so the ratio between a stage's vector speedup and the whole-frame
/// speedup is readable directly off one report.
fn hevc_stage_group<F>(criterion: &mut Criterion, name: &str, samples: u64, run: F)
where
    F: Fn(&'static HevcStageInputs) -> Vec<u8>,
{
    let inputs = hevc_stage_inputs();
    let workload = IsaWorkload {
        sample_size: 20,
        measurement_time: std::time::Duration::from_secs(5),
        ..IsaWorkload::new(name, FrameWork::new(1, samples, 1))
    };
    bench_across_isas(criterion, &workload, || run(inputs));
}

/// §8.5.3.3 inter prediction: the 8-tap luma and 4-tap chroma interpolation and
/// the weighted combine, the two `engine::simd` primitives.
///
/// The workload is the prediction-unit mix issue #280 measured off a real
/// 1080p decode — sizes, the uni/bi split and chroma — rather than the uniform
/// 16x16 bi-predicted luma-only grid it used to be. See
/// `crate::hevc::decode_bench::INTER_PU_MIX` for what that grid was missing.
fn hevc_inter_pred_by_isa(criterion: &mut Criterion) {
    let samples = hevc_stage_inputs().inter_pred_samples();
    hevc_stage_group(criterion, "hevc_inter_pred", samples, |inputs| {
        inputs.run_inter_pred()
    });
}

/// §8.4.4.2 intra prediction: reference smoothing plus the planar, DC and
/// angular predictors, over all 35 modes at 4x4 through 32x32.
fn hevc_intra_pred_by_isa(criterion: &mut Criterion) {
    let samples = hevc_stage_inputs().intra_pred_samples();
    hevc_stage_group(criterion, "hevc_intra_pred", samples, |inputs| {
        inputs.run_intra_pred()
    });
}

/// §8.7.2 deblocking: every vertical luma edge segment of a 1080p frame.
///
/// The plane alternates textured and flat bands, because the wide filter is
/// gated on the §8.7.2.5.3 flatness check — a purely textured input would time
/// only the narrow path and silently under-report the kernel.
fn hevc_deblock_by_isa(criterion: &mut Criterion) {
    let samples = hevc_stage_inputs().deblock_samples();
    hevc_stage_group(criterion, "hevc_deblock", samples, |inputs| {
        inputs.run_deblock()
    });
}

/// §8.7.3 SAO over a full 4:2:0 picture, with both the band and the edge
/// classifier (all four edge classes) present in the CTB grid.
fn hevc_sao_by_isa(criterion: &mut Criterion) {
    let samples = hevc_stage_inputs().sao_samples();
    hevc_stage_group(criterion, "hevc_sao", samples, |inputs| inputs.run_sao());
}

/// §8.6 dequantization and the inverse transform at every block size.
fn hevc_inverse_transform_by_isa(criterion: &mut Criterion) {
    let samples = hevc_stage_inputs().inverse_transform_samples();
    hevc_stage_group(criterion, "hevc_inverse_transform", samples, |inputs| {
        inputs.run_inverse_transform()
    });
}

/// The decoder's 8-bit 4:2:0 YUV-to-RGBA output conversion over a full 1080p
/// picture.
///
/// Not a decoding stage, but the largest single item in a whole-frame decode —
/// the issue #189 attribution in `benches/README.md` measured it at a third of
/// everything the two whole-frame groups time — and it is on the path of both
/// of them, so its arms are what say how much of the diluted whole-frame ratio
/// the kernel recovers.
fn hevc_color_convert_by_isa(criterion: &mut Criterion) {
    let samples = hevc_stage_inputs().color_convert_samples();
    hevc_stage_group(criterion, "hevc_color_convert", samples, |inputs| {
        inputs.run_color_convert()
    });
}

/// §9.3.4 CABAC bin decoding — the serial stage, measured for the ceiling it
/// puts on everything else.
///
/// It has no vector path and is not expected to grow one, so its arms should
/// come out equal. That is the point: whatever fraction of a whole-frame decode
/// this stage owns is the fraction no amount of SIMD elsewhere can remove, and
/// the number is only meaningful next to the other stages in the same report.
/// The "samples" axis here is bins, so its Mpx/s line reads as megabins/sec.
fn hevc_cabac_by_isa(criterion: &mut Criterion) {
    let bins = hevc_stage_inputs().cabac_bins();
    hevc_stage_group(criterion, "hevc_cabac", bins, |inputs| inputs.run_cabac());
}

criterion_group!(
    benches,
    log_host_isas,
    hevc_decode_1080p,
    hevc_decode_by_isa,
    hevc_decode_to_picture_by_isa,
    hevc_inter_pred_by_isa,
    hevc_intra_pred_by_isa,
    hevc_deblock_by_isa,
    hevc_sao_by_isa,
    hevc_inverse_transform_by_isa,
    hevc_color_convert_by_isa,
    hevc_cabac_by_isa
);
criterion_main!(benches);
