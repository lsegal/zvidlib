//! The platform hardware HEVC decoders measured against the software decoder.
//!
//! Its own `[[bench]]` target, like the other per-codec targets: it shares
//! `benches/support/` with them but none of their decoded-frame fixtures, and
//! `cargo bench -p zvidlib-hevc-decoder --bench hevc_hardware` is its entry point.
//!
//! zvidlib ships three fixed-function HEVC backends behind
//! `native_hevc_video_decoder_factory` — NVDEC (`crates/zvidlib-hardware/src/nvdec.rs`), Windows
//! Media Foundation (`crates/zvidlib-hardware/src/windows_mf.rs`), and VideoToolbox
//! (`crates/zvidlib-hardware/src/videotoolbox.rs`) — with the pure-Rust software decoder as the
//! fallback. This group quantifies what that fallback costs on whichever
//! backend the host actually provides.
//!
//! # No scalar-vs-SIMD axis
//!
//! Unlike every other group in this suite, the arms here are *not* built
//! through [`support::isa`]. These decoders are opaque drivers and OS
//! frameworks; `zvidlib_core::simd`'s process-wide override does not reach a single
//! instruction they execute. Emitting `scalar` and `neon` arms for them would
//! produce a pair of numbers that differ only by measurement noise and read as
//! a result. The meaningful comparison is hardware against software on the same
//! input, and that is the only comparison this module makes.
//!
//! The group name likewise carries no `simd=on`/`simd=off` build tag. That tag
//! exists to keep two *builds* of the crate's own kernels separately recorded;
//! the hardware arms are identical in both builds, so tagging them would split
//! one measurement across two names for no reason. The software comparison arm
//! is the crate's own decoder and does vary by build, so it keeps the tag.
//!
//! # Setup latency versus steady state
//!
//! A hardware backend pays a real one-time cost before it decodes anything: a
//! CUDA context and parser, an MFT plus its D3D11 device, or a VideoToolbox
//! decompression session. Folding that into a throughput average misrepresents
//! both numbers — it makes the throughput look worse than a playback pipeline
//! ever sees, and hides a latency a seek-heavy caller pays on every reset. So
//! the two are measured as separate benchmarks, both through
//! `Bencher::iter_custom`: [`session_setup`] times construction through the
//! first delivered frame, and [`steady_state`] starts its clock only after that
//! first frame is already out.
//!
//! # Frame readback
//!
//! The issue this module closes asks for the surface-copy cost as its own arm
//! "where the backend exposes one". No backend exposed one, because the whole
//! readback happens inside `submit`: `VideoDecoder` hands back a host-side
//! [`zvidlib_core::VideoFrame`], the decoder configuration only accepts
//! `PixelFormat::Rgba8` (`crates/zvidlib-hevc-decoder/src/lib.rs`), and each backend maps its own
//! surface and converts to RGBA before returning. Issue #283 settled what to do
//! about that: not a public zero-copy output path — three platform handle types
//! and an NV12 output family the crate cannot keep stable across drivers it
//! does not own — but a measurement seam, `zvidlib_hardware::readback`,
//! which times the copy that actually runs rather than a reimplemented
//! stand-in.
//!
//! [`readback`] is that group. It reports the two halves separately, because
//! they answer different questions and scale differently by host:
//! `surface_copy` is the map plus the device-to-host transfer (a PCIe copy on a
//! discrete GPU, closer to a lock on unified memory), and `color_convert` is
//! the NV12-to-RGBA pass over the host bytes. Both are charged per frame by the
//! backend itself, so the group measures attribution rather than wall clock:
//! one criterion iteration decodes the same [`COMPARISON_FRAMES`] window
//! [`steady_state`] does and reports only the nanoseconds that window spent in
//! the phase under test. Its wall time is therefore longer than the number it
//! prints, by exactly the decode it had to run to produce it.
//!
//! There is no readback arm for the software comparison arm. The seam covers
//! the fixed-function backends; the software decoder's own conversion cost is
//! already attributed by `zvidlib_hevc_decoder::decode_profile`'s `color_convert`
//! stage and measured directly by `hevc_color_convert` in
//! `crates/zvidlib-hevc-decoder/benches/hevc_decode.rs`.
//!
//! # Hardware encode
//!
//! [`hevc_hardware_encode`] is the encode direction (issues #487 and #486):
//! whichever hardware encoder `native_hevc_video_encoder_factory` selects for
//! `Require` (a Media Foundation MFT on Windows - NVENC, Quick Sync or AMF -
//! or VideoToolbox on macOS, whose setup includes the priming frame it encodes
//! to learn its parameter sets), fed synthetic 1080p RGBA at 30 fps. Session
//! setup and encode throughput are again separate benchmarks, and the untimed
//! pass prints the real-time factor the issues' acceptance criterion is
//! stated in.

use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, criterion_group, criterion_main};
use zvidlib_core::{
    CancellationToken, Codec, CodecProfile, CodecSupport, ColorRange, CpuFrameSource,
    EncodedVideoSample, FrameIndex, FrameSource, HardwarePreference, Limits, Orientation,
    PixelFormat, VideoDecoderConfig, VideoDecoderFactory, VideoDimensions, VideoEncoderConfig,
    VideoEncoderFactory, VideoFrame,
};
use zvidlib_hardware::readback;
use zvidlib_hevc_decoder::native_hevc_video_decoder_factory;
use zvidlib_hevc_encoder::native_hevc_video_encoder_factory;

mod support;

use support::{FrameWork, group_name};

/// Frames one steady-state iteration decodes past the first.
///
/// Both arms decode the *same* window, which is what makes the ratio they
/// produce a ratio and not an estimate: the bundled sample's frames are not
/// equally expensive to decode (a key frame costs far more than the hierarchical
/// B-frames that follow it, and the clip opens on near-static content), so two
/// arms measured over different frame counts would be comparing different work.
/// Thirty-two frames is long enough that the excluded first frame and the
/// `iter_custom` bookkeeping are both negligible, and short enough that even the
/// software decoder finishes an iteration in a few seconds.
const COMPARISON_FRAMES: u64 = 32;

/// Environment variable that opts into the slow software comparison arm.
///
/// Shared with the other groups that decode the bundled 1080p sample through
/// the software decoder; see `crates/zvidlib-hevc-decoder/benches/hevc_decode.rs`.
const LARGE_GROUP_ENV: &str = "ZVIDLIB_BENCH_LARGE";

/// The backends compiled in for this target, for the group's log lines.
///
/// `native_hevc_video_decoder_factory` tries NVDEC, then Media Foundation, then
/// VideoToolbox, and does not report which one it settled on, so on Windows
/// this names both candidates rather than guessing.
const fn compiled_backends() -> &'static str {
    if cfg!(target_os = "macos") {
        "VideoToolbox"
    } else if cfg!(windows) {
        "NVDEC or Media Foundation, whichever initialized first"
    } else if cfg!(target_os = "linux") {
        "NVDEC"
    } else {
        "none for this target"
    }
}

/// The bundled sample's decoder configuration at a given hardware preference.
fn configuration(hardware: HardwarePreference) -> VideoDecoderConfig {
    let mut configuration = support::bundled_hevc_sample().configuration.clone();
    configuration.hardware = hardware;
    configuration
}

/// Decodes until `frames` have been delivered, returning the wall time spent
/// after the first one.
///
/// The split is the whole point of this module: `setup` covers decoder
/// construction and everything up to the first delivered frame, `steady` covers
/// only the frames after it. Both are measured in one pass so the two numbers
/// describe the same session rather than two differently warmed ones.
fn timed_decode(
    factory: &dyn VideoDecoderFactory,
    configuration: &VideoDecoderConfig,
    samples: &[EncodedVideoSample],
    frames: u64,
) -> (Duration, Duration) {
    let cancellation = CancellationToken::new();
    let started = Instant::now();
    let mut decoder = factory
        .create(configuration, &Limits::default())
        .expect("the decoder is constructible after its capability was checked");
    let mut delivered = 0_u64;
    let mut first_frame_at = None;
    for sample in samples {
        for decoded in decoder
            .submit(sample, &cancellation)
            .expect("the bundled sample decodes")
        {
            black_box(&decoded.frame);
            delivered += 1;
            if first_frame_at.is_none() {
                first_frame_at = Some(started.elapsed());
            }
            if delivered > frames {
                let setup = first_frame_at.unwrap_or_default();
                return (setup, started.elapsed() - setup);
            }
        }
    }
    panic!("the bundled sample yields at least {frames} frames past the first");
}

/// Registers one arm and prints its setup and steady-state numbers.
///
/// Criterion measures the two as separate benchmarks; the single untimed pass
/// here is what puts both halves, and the megapixel scale they convert to, on
/// one line in the run's output so a reader does not have to correlate two
/// criterion reports to get the ratio the issue asks for.
fn bench_arm(
    group: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    configuration: &VideoDecoderConfig,
    frames: u64,
) -> f64 {
    let factory = native_hevc_video_decoder_factory();
    let sample = support::bundled_hevc_sample();
    let samples = &sample.samples;
    let work = FrameWork::new(frames, sample.width, sample.height);
    let setup_work = FrameWork::new(1, sample.width, sample.height);

    let (setup, steady) = timed_decode(&factory, configuration, samples, frames);
    let rate = work.megapixels_per_second(steady);
    // This pass is the process's first session on this backend, so its setup
    // number carries one-time framework/driver initialization that the criterion
    // benchmark below - which builds a session per iteration, after that
    // initialization has already happened - does not. Both are real: a caller
    // pays the cold one once and the warm one on every seek-driven reset.
    println!(
        "# {label}: cold session setup to first frame {:.1} ms; {frames} further frame(s) in \
         {:.4}s => {:.1} fps, {rate:.1} Mpx/s",
        setup.as_secs_f64() * 1e3,
        steady.as_secs_f64(),
        frames as f64 / steady.as_secs_f64(),
    );

    group.throughput(setup_work.elements());
    group.bench_function(format!("{label}/session_setup_to_first_frame"), |bencher| {
        bencher.iter_custom(|iterations| {
            // Zero further frames: this arm times construction through the
            // first delivered frame and nothing after it, so it does not pay
            // for a full steady-state window it would then discard.
            (0..iterations)
                .map(|_| timed_decode(&factory, configuration, samples, 0).0)
                .sum()
        });
    });

    group.throughput(work.elements());
    group.bench_function(format!("{label}/steady_state"), |bencher| {
        bencher.iter_custom(|iterations| {
            (0..iterations)
                .map(|_| timed_decode(&factory, configuration, samples, frames).1)
                .sum()
        });
    });

    rate
}

/// Decodes the same window [`timed_decode`] does, returning what the backend
/// charged to readback over it and the wall time that window took.
///
/// The accumulators are reset *after* the first frame is delivered, for the
/// same reason [`steady_state`] starts its clock there: the first frame's
/// readback is paid on a cold session, alongside the driver allocations the
/// setup arm already reports. What is left covers exactly `frames` frames, so
/// the report divides by a known count.
fn readback_decode(
    factory: &dyn VideoDecoderFactory,
    configuration: &VideoDecoderConfig,
    samples: &[EncodedVideoSample],
    frames: u64,
) -> (readback::Report, Duration) {
    let cancellation = CancellationToken::new();
    let mut decoder = factory
        .create(configuration, &Limits::default())
        .expect("the decoder is constructible after its capability was checked");
    let mut delivered = 0_u64;
    let mut started = Instant::now();
    for sample in samples {
        for decoded in decoder
            .submit(sample, &cancellation)
            .expect("the bundled sample decodes")
        {
            black_box(&decoded.frame);
            if delivered == 0 {
                readback::reset();
                started = Instant::now();
            }
            delivered += 1;
            if delivered > frames {
                return (readback::report(), started.elapsed());
            }
        }
    }
    panic!("the bundled sample yields at least {frames} frames past the first");
}

/// Registers the readback group: the surface copy and the color conversion
/// the hardware arm pays inside its decode number.
fn bench_readback(criterion: &mut Criterion, configuration: &VideoDecoderConfig, frames: u64) {
    let factory = native_hevc_video_decoder_factory();
    let sample = support::bundled_hevc_sample();
    let samples = &sample.samples;
    let work = FrameWork::new(frames, sample.width, sample.height);

    let (report, steady) = readback_decode(&factory, configuration, samples, frames);
    assert_eq!(
        report.frames, frames,
        "the readback seam attributed a different frame count than the window decoded"
    );
    // The share is what the issue asks for: how much of a hardware decode is
    // the host round trip rather than the fixed-function block.
    println!(
        "# hardware readback over {frames} frame(s): surface copy {:.2} ms/frame, color convert \
         {:.2} ms/frame, {:.2} ms/frame total = {:.1}% of the {:.2} ms/frame decode",
        report.surface_copy.as_secs_f64() * 1e3 / frames as f64,
        report.color_convert.as_secs_f64() * 1e3 / frames as f64,
        report.total_per_frame().as_secs_f64() * 1e3,
        100.0 * report.total().as_secs_f64() / steady.as_secs_f64().max(f64::MIN_POSITIVE),
        steady.as_secs_f64() * 1e3 / frames as f64,
    );

    let mut group = criterion.benchmark_group("hevc_hardware_readback");
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(5));
    group.throughput(work.elements());
    for (phase, select) in [
        (
            readback::Phase::SurfaceCopy,
            (|report| report.surface_copy) as fn(readback::Report) -> Duration,
        ),
        (
            readback::Phase::ColorConvert,
            (|report| report.color_convert) as fn(readback::Report) -> Duration,
        ),
    ] {
        group.bench_function(format!("hardware/{}", phase.name()), |bencher| {
            bencher.iter_custom(|iterations| {
                (0..iterations)
                    .map(|_| select(readback_decode(&factory, configuration, samples, frames).0))
                    .sum()
            });
        });
    }
    group.finish();
}

/// Hardware HEVC decode against the software decoder on the bundled 1080p
/// sample.
///
/// Skips with a message rather than failing when the host has no hardware
/// decoder, the way `crates/zvidlib-hevc-encoder/tests/native_hevc_hardware.rs`
/// does: a dev box without NVDEC must still be able to run `cargo bench`.
fn hevc_hardware(criterion: &mut Criterion) {
    let factory = native_hevc_video_decoder_factory();
    let hardware = configuration(HardwarePreference::Require);
    if factory.capability(&hardware)
        != (CodecSupport::Supported {
            implementation: zvidlib_core::CodecImplementation::Hardware,
        })
    {
        let reason = factory
            .create(&hardware, &Limits::default())
            .err()
            .map_or_else(|| "unknown reason".into(), |error| error.to_string());
        println!(
            "# skipping the hardware HEVC group: no hardware decoder on this host ({reason}); \
             compiled backends: {}",
            compiled_backends()
        );
        return;
    }

    println!(
        "# hardware HEVC group: {} decoding examples/media/BigBuckBunny.mp4",
        compiled_backends()
    );
    println!(
        "# frame readback is a separate group: the backend charges each frame's surface copy and \
         RGBA conversion to `zvidlib_hardware::readback`, so both are reported out of the \
         decode number they are part of"
    );

    let mut group = criterion.benchmark_group("hevc_hardware");
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(5));
    let hardware_rate = bench_arm(&mut group, "hardware", &hardware, COMPARISON_FRAMES);
    group.finish();

    bench_readback(criterion, &hardware, COMPARISON_FRAMES);

    if std::env::var_os(LARGE_GROUP_ENV).is_none() {
        println!(
            "# skipping the software comparison arm; set {LARGE_GROUP_ENV}=1 to run it and get \
             the hardware-vs-software ratio"
        );
        return;
    }

    let software = configuration(HardwarePreference::Avoid);
    let mut group = criterion.benchmark_group(group_name("hevc_hardware_software_baseline"));
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(60));
    let software_rate = bench_arm(&mut group, "software", &software, COMPARISON_FRAMES);
    group.finish();

    if software_rate > 0.0 {
        println!(
            "# hardware-vs-software: {:.1} Mpx/s vs {:.1} Mpx/s = {:.1}x on {}",
            hardware_rate,
            software_rate,
            hardware_rate / software_rate,
            compiled_backends()
        );
    }
}

/// Frames one hardware encode iteration submits: two seconds at 30 fps, so the
/// real-time factor it prints spans a keyframe interval.
const ENCODE_FRAMES: usize = 60;

/// A 1080p30 target-bitrate encode through whichever hardware encoder
/// `native_hevc_video_encoder_factory` selects for `Require` (issue #487).
fn encode_configuration() -> VideoEncoderConfig {
    let limits = Limits::default();
    VideoEncoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain,
        coded_dimensions: VideoDimensions::new(1920, 1080, &limits)
            .expect("1080p is within the default limits"),
        input_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Require,
        timescale: 30,
        frame_duration: 1,
        configuration: 8_000_000_u32.to_be_bytes().to_vec(),
        color_description: None,
    }
}

/// Creates an encoder and encodes `frames` through `finish`, returning the
/// session setup and the encode time separately, for the same reason
/// [`timed_decode`] splits them.
fn timed_encode(configuration: &VideoEncoderConfig, frames: &[VideoFrame]) -> (Duration, Duration) {
    let started = Instant::now();
    let mut encoder = native_hevc_video_encoder_factory()
        .create(configuration, &Limits::default())
        .expect("the encoder is constructible after its capability was checked");
    let setup = started.elapsed();
    let mut bytes = 0;
    for (index, frame) in frames.iter().enumerate() {
        let source = FrameSource::Cpu(CpuFrameSource {
            frame,
            orientation: Orientation::TopLeft,
        });
        for sample in support::block_on(encoder.encode(FrameIndex(index as u64), source))
            .expect("the synthetic sequence encodes")
        {
            bytes += sample.data.len();
        }
    }
    for sample in support::block_on(encoder.finish()).expect("the encoder drains") {
        bytes += sample.data.len();
    }
    black_box(bytes);
    (setup, started.elapsed() - setup)
}

/// Hardware HEVC encode of synthetic 1080p RGBA at 30 fps, as encoder session
/// setup and as encode throughput through `finish`.
///
/// The native encoder is not a comparison arm: at 1080p it spends seconds on a
/// frame, and `crates/zvidlib-hevc-encoder/benches/hevc_encode.rs` already
/// measures it. Skips with a message when the host has no hardware encoder, as
/// the decode group does.
fn hevc_hardware_encode(criterion: &mut Criterion) {
    let configuration = encode_configuration();
    let factory = native_hevc_video_encoder_factory();
    if factory.capability(&configuration)
        != (CodecSupport::Supported {
            implementation: zvidlib_core::CodecImplementation::Hardware,
        })
    {
        let reason = factory
            .create(&configuration, &Limits::default())
            .err()
            .map_or_else(|| "unknown reason".into(), |error| error.to_string());
        println!("# skipping the hardware HEVC encode group: {reason}");
        return;
    }
    let backend = factory
        .create(&configuration, &Limits::default())
        .map(|encoder| encoder.backend_name().to_owned())
        .unwrap_or_default();
    let frames = support::synthetic_rgba8_sequence(1920, 1080, ENCODE_FRAMES);
    let work = FrameWork::new(ENCODE_FRAMES as u64, 1920, 1080);

    let (setup, encode) = timed_encode(&configuration, &frames);
    let seconds_of_video = ENCODE_FRAMES as f64 / 30.0;
    println!(
        "# hardware HEVC encode through {backend}: session setup {:.1} ms; {ENCODE_FRAMES} \
         1080p frames in {:.3}s => {:.1} fps, {:.1}x real time at 30 fps, {:.1} Mpx/s",
        setup.as_secs_f64() * 1e3,
        encode.as_secs_f64(),
        ENCODE_FRAMES as f64 / encode.as_secs_f64(),
        seconds_of_video / encode.as_secs_f64(),
        work.megapixels_per_second(encode),
    );

    let mut group = criterion.benchmark_group("hevc_hardware_encode");
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(10));
    group.throughput(FrameWork::new(1, 1920, 1080).elements());
    group.bench_function("hardware/session_setup", |bencher| {
        bencher.iter_custom(|iterations| {
            (0..iterations)
                .map(|_| timed_encode(&configuration, &frames[..1]).0)
                .sum()
        });
    });
    group.throughput(work.elements());
    group.bench_function("hardware/rgba8_1080p30", |bencher| {
        bencher.iter_custom(|iterations| {
            (0..iterations)
                .map(|_| timed_encode(&configuration, &frames).1)
                .sum()
        });
    });
    group.finish();
}

criterion_group!(benches, hevc_hardware, hevc_hardware_encode);
criterion_main!(benches);
