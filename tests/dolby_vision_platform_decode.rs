//! Dolby Vision decode-path selection (#983).
//!
//! `dolby_vision_video_decoder_factory` opens a profile 8 HEVC track on the
//! platform's Dolby Vision decoder where the platform reports one
//! (VideoToolbox on macOS, a Media Foundation Dolby Vision MFT on Windows)
//! and falls back to the pure-Rust decoder otherwise. On a host with a
//! platform path, the fixtures below decode through it and must match the
//! pure-Rust decode, and FFmpeg's, bit for bit: HEVC decoding is exact and the
//! platform decoder returns the base layer. On a host without one they decode
//! in pure Rust, which `Require` refuses. Profiles 5 and 7 stay on the
//! pure-Rust path everywhere. The selection itself, against fake platforms
//! that report, refuse or fail to open, is covered by the unit tests in
//! `src/dolby_vision/platform.rs`.

#![cfg(all(feature = "hevc-decoder", not(target_arch = "wasm32")))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib::codec::{
    CancellationToken, CodecImplementation, CodecProfile, CodecSupport, HardwarePreference,
    VideoDecoder, VideoDecoderConfig, VideoDecoderFactory,
};
use zvidlib::dolby_vision::{DolbyVisionDecodePath, dolby_vision_video_decoder_factory};
use zvidlib::io::MemorySource;
use zvidlib::media::{ColorRange, PixelFormat, VideoFrame};

use zvidlib::{ErrorKind, Limits, Mp4Demuxer, Mp4DemuxerOptions, Track};

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    loop {
        match Pin::new(&mut future).poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn track(bytes: &'static [u8]) -> (MemorySource, Track) {
    let source = MemorySource::new(bytes.to_vec());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = demuxer.tracks[0].clone();
    (source, track)
}

/// The profile 8 fixtures, and whether their samples carry RPUs. A platform
/// Dolby Vision decoder may refuse the signaling-only fixtures, which carry
/// none, and the decoder then falls back to pure Rust.
const PROFILE_8: [(&str, &[u8], bool); 3] = [
    (
        "dv_p81_hevc",
        include_bytes!("fixtures/dolby_vision/dv_p81_hevc.mp4"),
        true,
    ),
    (
        "dv_p8_1_hvc1",
        include_bytes!("fixtures/dolby_vision/dv_p8_1_hvc1.mp4"),
        false,
    ),
    (
        "dv_p8_4_dvh1",
        include_bytes!("fixtures/dolby_vision/dv_p8_4_dvh1.mp4"),
        false,
    ),
];

fn configuration(
    track: &Track,
    output_format: PixelFormat,
    hardware: HardwarePreference,
) -> VideoDecoderConfig {
    VideoDecoderConfig {
        codec: track.codec,
        profile: CodecProfile::HevcMain10,
        coded_dimensions: track.dimensions.unwrap(),
        output_format,
        color_range: ColorRange::Limited,
        hardware,
        configuration: track.decoder_config.clone(),
    }
}

fn decode(
    source: &MemorySource,
    track: &Track,
    configuration: VideoDecoderConfig,
) -> (DolbyVisionDecodePath, Vec<VideoFrame>) {
    let limits = Limits::default();
    let factory = dolby_vision_video_decoder_factory(track.dolby_vision.unwrap());

    let samples = block_on(track.to_encoded_video_samples(source, &limits)).unwrap();
    let count = track.presentation_order.len();
    // Submitted directly, in decode order, so the decoder whose path is read
    // is the one that produced the pictures.
    let mut decoder = factory.open(&configuration, &limits).unwrap();
    let cancellation = CancellationToken::new();
    let mut frames = Vec::new();
    for sample in &samples {
        frames.extend(decoder.submit(sample, &cancellation).unwrap());
    }
    frames.extend(decoder.drain(&cancellation).unwrap());
    frames.sort_by_key(|decoded| decoded.presentation_index);
    assert_eq!(frames.len(), count);
    (
        decoder.path(),
        frames.into_iter().map(|decoded| decoded.frame).collect(),
    )
}

#[test]
fn profile_8_takes_the_platform_path_where_reported_and_matches_pure_rust() {
    for (name, bytes, has_rpus) in PROFILE_8 {
        let (source, track) = track(bytes);
        let factory = dolby_vision_video_decoder_factory(track.dolby_vision.unwrap());
        for output_format in [PixelFormat::Yuv420p10, PixelFormat::Rgba8] {
            let prefer = configuration(&track, output_format, HardwarePreference::Prefer);
            let expected_path = factory.decode_path(&prefer);
            let (path, frames) = decode(&source, &track, prefer.clone());
            let (software_path, software) = decode(
                &source,
                &track,
                configuration(&track, output_format, HardwarePreference::Avoid),
            );
            assert_eq!(software_path, DolbyVisionDecodePath::PureRust, "{name}");
            // A platform path that reports support decodes a stream with RPUs; one that
            // fails on a stream without them falls back.
            if has_rpus {
                assert_eq!(path, expected_path, "{name}");
            } else {
                assert!(
                    path == expected_path || path == DolbyVisionDecodePath::PureRust,
                    "{name}: decoded through {path}, reported {expected_path}"
                );
            }
            eprintln!("{name} {output_format:?}: decoded through {path}");
            assert_eq!(frames.len(), software.len(), "{name}");
            for (index, (frame, reference)) in frames.iter().zip(&software).enumerate() {
                assert_eq!(frame.pixel_format, output_format, "{name} {index}");
                assert_eq!(frame.dimensions, reference.dimensions, "{name} {index}");
                for (plane, reference) in frame.planes.iter().zip(&reference.planes) {
                    let rows = plane.data.len() / plane.stride;
                    let columns = reference.stride.min(plane.stride);
                    for (row, reference_row) in plane
                        .data
                        .chunks(plane.stride)
                        .zip(reference.data.chunks(reference.stride))
                        .take(rows)
                    {
                        assert_eq!(
                            &row[..columns],
                            &reference_row[..columns],
                            "{name} frame {index} through {path} differs from pure Rust"
                        );
                    }
                }
            }

            let support = factory.capability(&prefer);
            let require = configuration(&track, output_format, HardwarePreference::Require);
            let required = factory.open(&require, &Limits::default());
            if expected_path.is_platform() {
                assert_eq!(
                    support,
                    CodecSupport::Supported {
                        implementation: CodecImplementation::Hardware
                    },
                    "{name}"
                );
                if has_rpus {
                    let (required_path, _) = decode(&source, &track, require);
                    assert_eq!(required_path, expected_path, "{name}");
                }
            } else {
                assert!(matches!(support, CodecSupport::Supported { .. }), "{name}");
                assert_eq!(
                    factory.capability(&require),
                    CodecSupport::HardwareUnavailable,
                    "{name}"
                );
                assert_eq!(
                    required.err().map(|error| error.kind()),
                    Some(ErrorKind::Unsupported),
                    "{name}"
                );
            }
        }
    }
}

#[test]
fn profiles_5_and_7_always_decode_in_pure_rust() {
    for bytes in [
        &include_bytes!("fixtures/dolby_vision/dv_p5_dvh1.mp4")[..],
        &include_bytes!("fixtures/dolby_vision/dv_p7_dvhe.mp4")[..],
    ] {
        let (_, track) = track(bytes);
        let config = track.dolby_vision.unwrap();
        let factory = dolby_vision_video_decoder_factory(config);
        let prefer = configuration(&track, PixelFormat::Yuv420p10, HardwarePreference::Prefer);
        assert_eq!(
            factory.decode_path(&prefer),
            DolbyVisionDecodePath::PureRust
        );
        let decoder = factory.open(&prefer, &Limits::default()).unwrap();
        assert_eq!(decoder.path(), DolbyVisionDecodePath::PureRust);
        let require = configuration(&track, PixelFormat::Yuv420p10, HardwarePreference::Require);
        let error = factory.open(&require, &Limits::default()).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert_eq!(factory.config(), config);
    }
}
