//! Issue #487: HEVC encoding through the platform encoder `Prefer` and
//! `Require` select, measured from the public factory. On a host with no
//! hardware HEVC encoder - every CI runner, today - `Require` must report
//! that plainly and the hardware cases skip; the Media Foundation backend's
//! own unit tests still exercise Microsoft's software encoder wherever it is
//! installed.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::path::PathBuf;
use std::pin::pin;
use std::process::{Command, Stdio};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use zvidlib_aac_encoder::native_aac_audio_encoder_factory;
use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    AudioBuffer, AudioEncoderConfig, AudioEncoderFactory, CancellationToken, Codec,
    CodecImplementation, CodecProfile, CodecSupport, ColorRange, CpuFrameSource, EncodedSample,
    ExactFrameReader, FrameIndex, FrameSource, HardwarePreference, Limits, Orientation,
    PixelFormat, Plane, SampleRange, VideoDecoderConfig, VideoDimensions, VideoEncoder,
    VideoEncoderConfig, VideoEncoderFactory, VideoFrame,
};
use zvidlib_hevc_decoder::native_hevc_video_decoder_factory;
use zvidlib_hevc_encoder::native_hevc_video_encoder_factory;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}

/// Holds the other tests in this file off while one runs. They encode 1080p
/// through the same hardware encoder, which on the `macos-latest` runner, a
/// virtual Mac, is shared: the 1080p30 timing below measured about 180 fps
/// alone and as little as 15 fps beside the other tests' encodes, which timed
/// them rather than the encoder (#565).
fn serial() -> MutexGuard<'static, ()> {
    static HARDWARE: Mutex<()> = Mutex::new(());
    HARDWARE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A 30 fps target-bitrate configuration, with a one-second keyframe interval
/// written out rather than left to the default.
fn configuration(
    width: u32,
    height: u32,
    input_format: PixelFormat,
    hardware: HardwarePreference,
) -> VideoEncoderConfig {
    let limits = Limits::default();
    let mut rate = 8_000_000_u32.to_be_bytes().to_vec();
    rate.extend_from_slice(&30_u32.to_be_bytes());
    VideoEncoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain,
        coded_dimensions: VideoDimensions::new(width, height, &limits).unwrap(),
        input_format,
        color_range: ColorRange::Limited,
        hardware,
        timescale: 30,
        frame_duration: 1,
        configuration: rate,
        color_description: None,
    }
}

/// The hardware encoder `Require` selects, or `None` with the reason logged.
fn hardware_encoder(configuration: &VideoEncoderConfig) -> Option<Box<dyn VideoEncoder>> {
    let factory = native_hevc_video_encoder_factory();
    if factory.capability(configuration) == CodecSupport::HardwareUnavailable {
        let reason = factory
            .create(configuration, &Limits::default())
            .err()
            .map_or_else(|| "unknown reason".into(), |error| error.to_string());
        eprintln!("skipping: hardware HEVC encoding unavailable: {reason}");
        return None;
    }
    let encoder = factory
        .create(configuration, &Limits::default())
        .expect("capability reported hardware HEVC encoding");
    assert_eq!(encoder.implementation(), CodecImplementation::Hardware);
    eprintln!("hardware HEVC encoder: {}", encoder.backend_name());
    Some(encoder)
}

/// Frame `index` of a moving RGBA gradient.
fn rgba_frame(width: u32, height: u32, index: u64) -> VideoFrame {
    let limits = Limits::default();
    let (w, h) = (width as usize, height as usize);
    let shift = index as usize * 8;
    let mut data = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            data.extend([
                ((x + shift) * 255 / w) as u8,
                (y * 255 / h) as u8,
                ((x + y + shift) % 256) as u8,
                255,
            ]);
        }
    }
    VideoFrame::new(
        VideoDimensions::new(width, height, &limits).unwrap(),
        PixelFormat::Rgba8,
        ColorRange::Limited,
        vec![Plane {
            data,
            stride: w * 4,
        }],
        &limits,
    )
    .unwrap()
}

fn encode_all(encoder: &mut dyn VideoEncoder, frames: &[VideoFrame]) -> Vec<EncodedSample> {
    let mut samples = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        samples.extend(
            block_on(encoder.encode(
                FrameIndex(index as u64),
                FrameSource::Cpu(CpuFrameSource {
                    frame,
                    orientation: Orientation::TopLeft,
                }),
            ))
            .unwrap(),
        );
    }
    samples.extend(block_on(encoder.finish()).unwrap());
    samples
}

/// `samples` from `encoder` muxed by `Mp4Muxer` into a single-track MP4.
fn mux(
    encoder: &dyn VideoEncoder,
    dimensions: VideoDimensions,
    samples: Vec<EncodedSample>,
) -> Vec<u8> {
    block_on(async {
        let mut muxer = Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: encoder.config().clone(),
                format: Mp4TrackFormat::Video(dimensions),
            }],
            1_000,
        )
        .await
        .unwrap();
        for sample in samples {
            muxer.write_sample(0, sample).await.unwrap();
        }
        muxer.finish().await.unwrap().into_inner()
    })
}

/// `seconds` of a 440 Hz stereo tone, AAC encoded by the native encoder,
/// with the encoder's priming and padding.
fn aac_track(
    seconds: u64,
) -> (
    Mp4TrackConfig,
    Vec<EncodedSample>,
    zvidlib_core::AudioGapless,
) {
    const RATE: u32 = 48_000;
    let limits = Limits::default();
    let mut encoder = native_aac_audio_encoder_factory()
        .create(
            &AudioEncoderConfig {
                codec: Codec::Aac,
                profile: CodecProfile::AacLowComplexity,
                sample_rate: RATE,
                channels: 2,
                timescale: RATE,
                configuration: Vec::new(),
            },
            &limits,
        )
        .unwrap();
    let frames = u64::from(RATE) * seconds;
    let pcm = (0..frames)
        .flat_map(|i| {
            let v = 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / RATE as f32).sin();
            [v, v]
        })
        .collect();
    let buffer =
        AudioBuffer::new(SampleRange::new(0, frames).unwrap(), RATE, 2, pcm, &limits).unwrap();
    let mut samples = block_on(encoder.encode(FrameIndex(0), buffer)).unwrap();
    let drain = block_on(encoder.finish()).unwrap();
    samples.extend(drain.samples);
    let track = Mp4TrackConfig {
        encoder: encoder.config().clone(),
        format: Mp4TrackFormat::Audio { channels: 2 },
    };
    (track, samples, drain.gapless)
}

/// Video `samples` from `encoder` and an AAC tone as long as they are, muxed
/// by `Mp4Muxer` into one MP4.
fn mux_with_audio(
    encoder: &dyn VideoEncoder,
    dimensions: VideoDimensions,
    samples: Vec<EncodedSample>,
    seconds: u64,
) -> Vec<u8> {
    let (audio, audio_samples, gapless) = aac_track(seconds);
    block_on(async {
        let mut muxer = Mp4Muxer::new(
            MemorySink::new(),
            vec![
                Mp4TrackConfig {
                    encoder: encoder.config().clone(),
                    format: Mp4TrackFormat::Video(dimensions),
                },
                audio,
            ],
            1_000,
        )
        .await
        .unwrap();
        for sample in samples {
            muxer.write_sample(0, sample).await.unwrap();
        }
        for sample in audio_samples {
            muxer.write_sample(1, sample).await.unwrap();
        }
        muxer.set_audio_gapless(1, gapless).unwrap();
        muxer.finish().await.unwrap().into_inner()
    })
}

/// RGB PSNR, in decibels, of two RGBA frames of the same size.
fn rgb_psnr(a: &[u8], b: &[u8]) -> f64 {
    let squared: f64 = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(byte, _)| byte % 4 != 3)
        .map(|(_, (&x, &y))| (f64::from(x) - f64::from(y)).powi(2))
        .sum();
    let mse = squared / (a.len() as f64 * 0.75);
    10.0 * (255.0_f64.powi(2) / mse.max(1e-9)).log10()
}

/// Asserts that `decoded`, the picture a decoder presented at `index`, is
/// the source frame at `index`: close to it, and closer to it than to the
/// frames either side, which a picture presented out of order is not.
fn assert_presented_in_order(frames: &[VideoFrame], index: usize, decoded: &[u8], decoder: &str) {
    let psnr = |i: usize| rgb_psnr(&frames[i].planes[0].data, decoded);
    let own = psnr(index);
    assert!(own > 30.0, "{decoder}: frame {index} at {own:.1} dB");
    for neighbor in [index.wrapping_sub(1), index + 1] {
        if neighbor < frames.len() {
            let other = psnr(neighbor);
            assert!(
                own > other + 1.0,
                "{decoder}: frame {index} is {own:.1} dB from its source but {other:.1} dB \
                 from frame {neighbor}"
            );
        }
    }
}

fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

#[test]
fn the_factory_honors_hardware_preference_and_reports_the_implementation() {
    let _serial = serial();
    let factory = native_hevc_video_encoder_factory();
    let limits = Limits::default();

    let avoid = configuration(64, 64, PixelFormat::Rgba8, HardwarePreference::Avoid);
    assert_eq!(
        factory.capability(&avoid),
        CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        }
    );
    let encoder = factory.create(&avoid, &limits).unwrap();
    assert_eq!(encoder.implementation(), CodecImplementation::Software);
    assert_eq!(encoder.backend_name(), "zvidlib");

    let require = configuration(64, 64, PixelFormat::Rgba8, HardwarePreference::Require);
    let required = factory.capability(&require);
    let prefer = configuration(64, 64, PixelFormat::Rgba8, HardwarePreference::Prefer);
    let preferred = factory.capability(&prefer);
    assert!(preferred.is_supported(), "{preferred:?}");
    match required {
        CodecSupport::Supported {
            implementation: CodecImplementation::Hardware,
        } => {
            assert_eq!(preferred, required, "Prefer takes hardware when it exists");
            let encoder = factory.create(&require, &limits).unwrap();
            assert_eq!(encoder.implementation(), CodecImplementation::Hardware);
            assert_ne!(encoder.backend_name(), "zvidlib");
        }
        CodecSupport::HardwareUnavailable => {
            let error = factory.create(&require, &limits).err().unwrap();
            assert_eq!(
                error.kind(),
                zvidlib_core::ErrorKind::Unsupported,
                "{error}"
            );
            // Prefer still produces an encoder: Media Foundation's software
            // one where it is installed, else the native one.
            let encoder = factory.create(&prefer, &limits).unwrap();
            assert_eq!(encoder.implementation(), CodecImplementation::Software);
        }
        other => panic!("Require answered {other:?}"),
    }

    // A lossless PCM configuration has no hardware form. `Require` cannot be
    // met, and `Prefer` quietly keeps the native encoder that can.
    let mut pcm = require.clone();
    pcm.configuration.clear();
    assert!(!factory.capability(&pcm).is_supported());
    assert!(factory.create(&pcm, &limits).is_err());
    pcm.hardware = HardwarePreference::Prefer;
    let encoder = factory.create(&pcm, &limits).unwrap();
    assert_eq!(encoder.implementation(), CodecImplementation::Software);
    assert_eq!(encoder.backend_name(), "zvidlib");
}

/// The acceptance path end to end: 1080p hardware HEVC muxed by `Mp4Muxer`
/// into an MP4 that zvidlib demuxes and decodes, and that an independent
/// ffprobe and ffmpeg read as HEVC Main with every frame intact.
#[test]
fn hardware_output_muxes_to_an_mp4_that_zvidlib_and_ffmpeg_both_decode() {
    let _serial = serial();
    const FRAMES: u64 = 45;
    let configuration = configuration(1920, 1080, PixelFormat::Rgba8, HardwarePreference::Require);
    let Some(mut encoder) = hardware_encoder(&configuration) else {
        return;
    };
    let limits = Limits::default();
    let frames: Vec<_> = (0..FRAMES)
        .map(|index| rgba_frame(1920, 1080, index))
        .collect();
    let samples = encode_all(encoder.as_mut(), &frames);
    assert_eq!(samples.len() as u64, FRAMES);
    let sync: Vec<_> = samples
        .iter()
        .enumerate()
        .filter(|(_, sample)| sample.is_sync)
        .map(|(index, _)| index)
        .collect();
    assert_eq!(sync, [0, 30], "a keyframe every 30 frames");

    // The `hvcC` describes an 8-bit 4:2:0 Main stream with four-byte lengths
    // and carries one VPS, SPS and PPS.
    let hvcc = &encoder.config().decoder_config;
    assert_eq!(&hvcc[4..8], b"hvcC");
    assert_eq!(hvcc[8], 1, "configurationVersion");
    assert_eq!(hvcc[9] & 0x1f, 1, "general_profile_idc Main");
    assert_eq!(hvcc[8 + 16] & 3, 1, "chroma_format_idc 4:2:0");
    assert_eq!(hvcc[8 + 17] & 7, 0, "8-bit luma");
    assert_eq!(hvcc[8 + 18] & 7, 0, "8-bit chroma");
    assert_eq!(hvcc[8 + 21] & 3, 3, "four-byte NAL lengths");
    assert_eq!(hvcc[8 + 22], 3, "VPS, SPS and PPS arrays");

    let dimensions = configuration.coded_dimensions;
    let bytes = mux(encoder.as_ref(), dimensions, samples);

    // zvidlib reads its own file back: the demuxed track is the stream that
    // was written, and the decoder reproduces the source at either end of
    // the second group of pictures.
    let source = MemorySource::new(bytes.clone());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = &demuxer.tracks[0];
    assert_eq!(track.codec, Codec::Hevc);
    assert_eq!(track.samples.len() as u64, FRAMES);
    assert_eq!(&track.decoder_config, &encoder.config().decoder_config);
    let encoded = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
    let mut reader = ExactFrameReader::new(
        &native_hevc_video_decoder_factory(),
        VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: dimensions,
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: track.decoder_config.clone(),
        },
        encoded,
        limits,
    )
    .unwrap();
    for index in [0, 31, FRAMES - 1] {
        let decoded = reader
            .get(FrameIndex(index), &CancellationToken::new())
            .unwrap();
        let reference = &frames[index as usize].planes[0].data;
        let decoded = &decoded.planes[0].data;
        let squared: f64 = reference
            .iter()
            .zip(decoded)
            .enumerate()
            .filter(|(byte, _)| byte % 4 != 3)
            .map(|(_, (&a, &b))| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        let mse = squared / (reference.len() as f64 * 0.75);
        let psnr = 10.0 * (255.0_f64.powi(2) / mse.max(1e-9)).log10();
        assert!(psnr > 30.0, "frame {index}: PSNR {psnr:.1} dB");
    }

    if !tool_available("ffmpeg") || !tool_available("ffprobe") {
        eprintln!("skipping the independent decode because ffmpeg/ffprobe is unavailable");
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "zvidlib-hevc-encoder-{}-{:?}.mp4",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let _cleanup = RemoveOnDrop(path.clone());
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,codec_tag_string,profile,width,height,pix_fmt,nb_read_frames",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&path)
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&probe.stdout);
    assert!(probe.status.success(), "ffprobe failed: {report}");
    for expected in [
        "codec_name=hevc",
        "codec_tag_string=hvc1",
        "profile=Main",
        "width=1920",
        "height=1080",
        "pix_fmt=yuv420p",
        "nb_read_frames=45",
    ] {
        assert!(
            report.lines().any(|line| line == expected),
            "{expected} not in:\n{report}"
        );
    }
    let decode = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror", "-i"])
        .arg(&path)
        .args(["-f", "null", "-"])
        .output()
        .unwrap();
    let errors = String::from_utf8_lossy(&decode.stderr);
    assert!(
        decode.status.success() && errors.trim().is_empty(),
        "ffmpeg: {errors}"
    );
}

/// Issue #495: the same 1080p `Mp4Muxer` file opened by AVFoundation, which
/// QuickTime plays with and which is stricter about `hvc1` sample entries,
/// `hvcC` contents and edit lists than ffmpeg is. The asset and its video track
/// have to report playable, and `AVAssetReader` has to decode every frame
/// through VideoToolbox's decoder over the one and a half seconds the track was
/// written to cover.
/// `crates/zvidlib-hevc-encoder/tests/support/avfoundation_decode.swift` does
/// the reading; this test decides whether what it read is right.
#[cfg(target_os = "macos")]
#[test]
fn hardware_output_muxes_to_an_mp4_that_avfoundation_plays_and_decodes() {
    let _serial = serial();
    const FRAMES: u64 = 45;
    let configuration = configuration(1920, 1080, PixelFormat::Rgba8, HardwarePreference::Require);
    let Some(mut encoder) = hardware_encoder(&configuration) else {
        return;
    };
    let frames: Vec<_> = (0..FRAMES)
        .map(|index| rgba_frame(1920, 1080, index))
        .collect();
    let samples = encode_all(encoder.as_mut(), &frames);
    assert_eq!(samples.len() as u64, FRAMES);
    let bytes = mux(encoder.as_ref(), configuration.coded_dimensions, samples);

    let path = std::env::temp_dir().join(format!(
        "zvidlib-hevc-avfoundation-{}-{:?}.mp4",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let _cleanup = RemoveOnDrop(path.clone());
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/support/avfoundation_decode.swift");
    // The Swift toolchain comes with the Xcode command line tools this crate
    // already needs to build its Swift bridge on macOS, so a missing `swift`
    // is a broken host rather than a reason to skip.
    let check = Command::new("xcrun")
        .arg("swift")
        .arg(&script)
        .arg(&path)
        .output()
        .expect("xcrun swift runs the AVFoundation check");
    let report = String::from_utf8_lossy(&check.stdout);
    let errors = String::from_utf8_lossy(&check.stderr);
    eprintln!("AVFoundation read:\n{report}");
    assert!(
        check.status.success(),
        "AVFoundation could not read the file:\n{report}{errors}"
    );
    for expected in [
        "asset_playable=true",
        "video_tracks=1",
        "track_playable=true",
        "track_decodable=true",
        "codec=hvc1",
        "width=1920",
        "height=1080",
        "track_start=0.000",
        "track_duration=1.500",
        "asset_duration=1.500",
        "decoded_frames=45",
    ] {
        assert!(
            report.lines().any(|line| line == expected),
            "{expected} not in:\n{report}"
        );
    }
}

/// Issues #772 and #786: the software encoder's P and B pictures, muxed by
/// `Mp4Muxer` beside an AAC track, are a stream every decoder this crate is
/// checked against plays in presentation order: zvidlib's own (including
/// from a sync sample into the middle of a keyframe interval), FFmpeg, and
/// on macOS AVFoundation through VideoToolbox's decoder. The samples are in
/// decoding order with composition offsets, and the video track starts at
/// time zero, as the audio does.
#[test]
fn software_p_and_b_pictures_mux_to_an_mp4_that_decodes_in_presentation_order() {
    const FRAMES: u64 = 45;
    let (width, height) = (320, 192);
    let limits = Limits::default();
    let mut configuration =
        configuration(width, height, PixelFormat::Rgba8, HardwarePreference::Avoid);
    // QP 28 with a 30-picture keyframe interval.
    configuration.configuration = [&[28][..], &30_u32.to_be_bytes()].concat();
    let mut encoder = native_hevc_video_encoder_factory()
        .create(&configuration, &limits)
        .unwrap();
    assert_eq!(encoder.implementation(), CodecImplementation::Software);
    let frames: Vec<_> = (0..FRAMES)
        .map(|index| rgba_frame(width, height, index))
        .collect();
    let samples = encode_all(encoder.as_mut(), &frames);
    assert_eq!(samples.len() as u64, FRAMES);
    let sync: Vec<_> = (0..samples.len()).filter(|&i| samples[i].is_sync).collect();
    assert_eq!(sync, [0, 30], "an IDR picture every 30 pictures");
    // Decoding order: every anchor ahead of the two B pictures shown before
    // it, decode times counting samples from zero.
    for (position, sample) in samples.iter().enumerate() {
        assert_eq!(sample.dts, position as i64);
    }
    let shown: Vec<i64> = samples.iter().map(|s| s.pts).collect();
    assert_eq!(&shown[..7], [0, 3, 1, 2, 6, 4, 5]);
    let mut sorted = shown.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..FRAMES as i64).collect::<Vec<_>>());
    let dimensions = configuration.coded_dimensions;
    let bytes = mux_with_audio(encoder.as_ref(), dimensions, samples, 2);

    let source = MemorySource::new(bytes.clone());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = &demuxer.tracks[0];
    assert_eq!(track.samples.len() as u64, FRAMES);
    let encoded = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
    let mut reader = ExactFrameReader::new(
        &native_hevc_video_decoder_factory(),
        VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: dimensions,
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: track.decoder_config.clone(),
        },
        encoded,
        limits,
    )
    .unwrap();
    for index in (0..FRAMES).chain([29, 0, 31, FRAMES - 1, 12, 34]) {
        let decoded = reader
            .get(FrameIndex(index), &CancellationToken::new())
            .unwrap();
        assert_presented_in_order(&frames, index as usize, &decoded.planes[0].data, "zvidlib");
    }

    let path = std::env::temp_dir().join(format!(
        "zvidlib-hevc-software-b-{}-{:?}.mp4",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let _cleanup = RemoveOnDrop(path.clone());

    if tool_available("ffmpeg") && tool_available("ffprobe") {
        let probe = |stream: &str, entries: &str| {
            let probe = Command::new("ffprobe")
                .args(["-v", "error", "-select_streams", stream, "-count_frames"])
                .arg("-show_entries")
                .arg(format!("stream={entries}"))
                .args(["-of", "default=noprint_wrappers=1"])
                .arg(&path)
                .output()
                .unwrap();
            let report = String::from_utf8_lossy(&probe.stdout).into_owned();
            assert!(probe.status.success(), "ffprobe failed: {report}");
            report
        };
        let video = probe(
            "v:0",
            "codec_name,profile,width,height,pix_fmt,nb_read_frames,has_b_frames,start_time",
        );
        for expected in [
            "codec_name=hevc",
            "profile=Main",
            "width=320",
            "height=192",
            "nb_read_frames=45",
            "has_b_frames=2",
            "start_time=0.000000",
        ] {
            assert!(
                video.lines().any(|line| line == expected),
                "{expected} not in:\n{video}"
            );
        }
        let audio = probe("a:0", "codec_name,start_time");
        for expected in ["codec_name=aac", "start_time=0.000000"] {
            assert!(
                audio.lines().any(|line| line == expected),
                "{expected} not in:\n{audio}"
            );
        }
        let decode = Command::new("ffmpeg")
            .args(["-v", "error", "-xerror", "-i"])
            .arg(&path)
            .args(["-map", "0:v", "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .output()
            .unwrap();
        let errors = String::from_utf8_lossy(&decode.stderr);
        assert!(
            decode.status.success() && errors.trim().is_empty(),
            "ffmpeg: {errors}"
        );
        let frame_bytes = (width * height * 4) as usize;
        assert_eq!(decode.stdout.len(), frame_bytes * FRAMES as usize);
        for (index, decoded) in decode.stdout.chunks(frame_bytes).enumerate() {
            assert_presented_in_order(&frames, index, decoded, "FFmpeg");
        }
    } else {
        eprintln!("skipping the FFmpeg decode because ffmpeg/ffprobe is unavailable");
    }

    #[cfg(target_os = "macos")]
    {
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/support/avfoundation_decode.swift");
        let check = Command::new("xcrun")
            .arg("swift")
            .arg(&script)
            .arg(&path)
            .output()
            .expect("xcrun swift runs the AVFoundation check");
        let report = String::from_utf8_lossy(&check.stdout);
        let errors = String::from_utf8_lossy(&check.stderr);
        assert!(
            check.status.success(),
            "AVFoundation could not read the file:\n{report}{errors}"
        );
        let times = (0..FRAMES)
            .map(|index| format!("{index}/30"))
            .collect::<Vec<_>>()
            .join(",");
        for expected in [
            "asset_playable=true".to_owned(),
            "track_decodable=true".to_owned(),
            "codec=hvc1".to_owned(),
            "track_start=0.000".to_owned(),
            "track_duration=1.500".to_owned(),
            "audio_start=0.000".to_owned(),
            "decoded_frames=45".to_owned(),
            format!("presentation_times={times}"),
        ] {
            assert!(
                report.lines().any(|line| *line == expected),
                "{expected} not in:\n{report}"
            );
        }
    }
}

struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The acceptance criterion the platform encoders exist for: 1080p30 HEVC
/// Main encodes faster than real time through hardware. Three seconds of
/// video, frames prepared ahead so only the encode is timed.
#[test]
fn hardware_encodes_1080p30_faster_than_real_time() {
    let _serial = serial();
    const FRAMES: u64 = 90;
    let configuration = configuration(1920, 1080, PixelFormat::Rgba8, HardwarePreference::Require);
    let Some(mut encoder) = hardware_encoder(&configuration) else {
        return;
    };
    let pictures: Vec<_> = (0..4).map(|index| rgba_frame(1920, 1080, index)).collect();
    let frames: Vec<_> = (0..FRAMES)
        .map(|index| pictures[index as usize % pictures.len()].clone())
        .collect();
    let started = Instant::now();
    let samples = encode_all(encoder.as_mut(), &frames);
    let elapsed = started.elapsed();
    assert_eq!(samples.len() as u64, FRAMES);
    let fps = FRAMES as f64 / elapsed.as_secs_f64();
    eprintln!(
        "{}: {FRAMES} frames of 1080p in {elapsed:?} ({fps:.0} fps)",
        encoder.backend_name()
    );
    assert!(
        elapsed < Duration::from_secs(FRAMES / 30),
        "1080p30 took {elapsed:?} for {} s of video",
        FRAMES / 30
    );
}
