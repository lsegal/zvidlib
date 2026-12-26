//! High 10 and High 4:2:2 tracks opened through the factory, and through each hardware backend
//! this host has, return exactly the pure-Rust decoder's frames.

use super::*;
use crate::{CancellationToken, EncodedVideoSample, VideoDimensions, VideoFrame};
use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions};
use zvidlib_core::io::MemorySource;

/// A High 10 or High 4:2:2 track: its name, MP4, profile and size, and the planar output format
/// its samples can be read back as unchanged, if any.
struct Track {
    name: &'static str,
    mp4: &'static [u8],
    profile: CodecProfile,
    size: (u32, u32),
    planar: Option<PixelFormat>,
}

const TRACKS: [Track; 3] = [
    Track {
        name: "10-bit 4:2:0 (High 10)",
        mp4: include_bytes!("../../zvidlib-h264/tests/fixtures/long_gop_high10_160x96.mp4"),
        profile: CodecProfile::H264High10,
        size: (160, 96),
        planar: Some(PixelFormat::Yuv420p10),
    },
    Track {
        name: "10-bit 4:2:2 (High 4:2:2)",
        mp4: include_bytes!("../../zvidlib-h264/tests/fixtures/long_gop_high422p10_160x96.mp4"),
        profile: CodecProfile::H264High422,
        size: (160, 96),
        planar: Some(PixelFormat::Yuv422p10),
    },
    Track {
        name: "8-bit 4:2:2 (High 4:2:2)",
        mp4: include_bytes!("../tests/fixtures/bbb_h264_high422_256x140.mp4"),
        profile: CodecProfile::H264High422,
        size: (256, 140),
        planar: None,
    },
];

fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
    use std::task::{Context, Poll, Waker};
    let mut context = Context::from_waker(Waker::noop());
    let mut future = std::pin::pin!(future);
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
    }
}

/// `track`'s configuration for `output_format` and `hardware`, and its samples in decode order.
fn open_track(
    track: &Track,
    output_format: PixelFormat,
    hardware: HardwarePreference,
) -> (VideoDecoderConfig, Vec<EncodedVideoSample>) {
    let limits = Limits::default();
    let source = MemorySource::new(track.mp4.to_vec());
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let mp4_track = movie.track(1).unwrap();
    let samples = block_on(mp4_track.to_encoded_video_samples(&source, &limits)).unwrap();
    let configuration = VideoDecoderConfig {
        codec: Codec::H264,
        profile: track.profile,
        coded_dimensions: VideoDimensions::new(track.size.0, track.size.1, &limits).unwrap(),
        output_format,
        color_range: ColorRange::Limited,
        hardware,
        configuration: mp4_track.decoder_config.clone(),
    };
    (configuration, samples)
}

/// Every output format `track` decodes to.
fn output_formats(track: &Track) -> impl Iterator<Item = PixelFormat> {
    std::iter::once(PixelFormat::Rgba8).chain(track.planar)
}

/// Decodes every sample with `decoder`, returning the frames in presentation order.
fn decode(mut decoder: Box<dyn VideoDecoder>, samples: &[EncodedVideoSample]) -> Vec<VideoFrame> {
    let cancellation = CancellationToken::new();
    let mut frames = Vec::new();
    for sample in samples {
        frames.extend(decoder.submit(sample, &cancellation).unwrap());
    }
    frames.extend(decoder.drain(&cancellation).unwrap());
    frames.sort_by_key(|frame| frame.presentation_index);
    assert_eq!(frames.len(), samples.len());
    frames.into_iter().map(|frame| frame.frame).collect()
}

/// The pure-Rust decoder's frames of `track` in `output_format`.
fn pure_rust_frames(track: &Track, output_format: PixelFormat) -> Vec<VideoFrame> {
    let (configuration, samples) = open_track(track, output_format, HardwarePreference::Avoid);
    let decoder = native_h264_video_decoder_factory()
        .create(&configuration, &Limits::default())
        .unwrap();
    decode(decoder, &samples)
}

fn assert_same_frames(actual: &[VideoFrame], expected: &[VideoFrame], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.pixel_format, expected.pixel_format,
            "{context} frame {index}"
        );
        assert!(
            actual == expected,
            "{context} frame {index} differs from the pure-Rust decoder's"
        );
    }
}

/// The factory reports, opens and decodes each track on hardware exactly where a backend this
/// host has reports the track's format, and in pure Rust everywhere else, with `Require` failing
/// rather than falling back.
#[test]
fn high_10_and_high_4_2_2_route_by_what_the_host_reports() {
    let factory = native_h264_video_decoder_factory();
    let limits = Limits::default();
    for track in &TRACKS {
        for output_format in output_formats(track) {
            let (prefer, _) = open_track(track, output_format, HardwarePreference::Prefer);
            let record = AvcConfigurationRecord::parse(&prefer.configuration).unwrap();
            let hardware = hardware_available(&prefer, &record);
            eprintln!(
                "{} as {output_format:?}: {}",
                track.name,
                if hardware { "hardware" } else { "pure Rust" }
            );
            let implementation = if hardware {
                CodecImplementation::Hardware
            } else {
                CodecImplementation::Software
            };
            assert_eq!(
                factory.capability(&prefer),
                CodecSupport::Supported { implementation },
                "{}",
                track.name
            );
            let mut require = prefer.clone();
            require.hardware = HardwarePreference::Require;
            match factory.create(&require, &limits) {
                Ok(_) => assert!(hardware, "{}", track.name),
                Err(error) => {
                    assert!(!hardware, "{}: {error}", track.name);
                    assert_eq!(error.kind(), ErrorKind::Unsupported);
                    assert_eq!(
                        factory.capability(&require),
                        CodecSupport::HardwareUnavailable
                    );
                }
            }
        }
    }
}

/// Opening each track through the factory with hardware preferred, as native playback does,
/// returns the pure-Rust decoder's frames exactly, whichever backend takes it: H.264 decoding is
/// bit-exact, and a hardware picture goes through the pure-Rust decoder's own conversion.
#[test]
fn high_10_and_high_4_2_2_open_to_the_pure_rust_decoders_frames() {
    let factory = native_h264_video_decoder_factory();
    for track in &TRACKS {
        for output_format in output_formats(track) {
            let expected = pure_rust_frames(track, output_format);
            let (configuration, samples) =
                open_track(track, output_format, HardwarePreference::Prefer);
            let decoder = factory.create(&configuration, &Limits::default()).unwrap();
            let context = format!("{} as {output_format:?}", track.name);
            assert_same_frames(&decode(decoder, &samples), &expected, &context);
        }
    }
}

/// Each hardware backend this host has that takes a High 10 or High 4:2:2 track returns the
/// pure-Rust decoder's frames exactly; a backend that refuses the format is skipped with its
/// reason, as the factory would fall back past it.
#[cfg(all(
    feature = "hardware",
    any(
        windows,
        all(target_os = "linux", target_pointer_width = "64"),
        target_os = "macos"
    )
))]
#[test]
fn each_hardware_backend_decodes_high_10_and_high_4_2_2_like_the_pure_rust_decoder() {
    type Create =
        fn(&VideoDecoderConfig, &Limits, &AvcConfigurationRecord) -> Result<Box<dyn VideoDecoder>>;
    let backends: [(&str, Create); _] = [
        #[cfg(any(windows, target_os = "linux"))]
        ("NVDEC", |configuration, limits, record| {
            zvidlib_hardware::nvdec::create_h264(configuration, limits, record, convert_picture)
        }),
        #[cfg(windows)]
        (
            "Media Foundation",
            zvidlib_hardware::windows_mf::create_h264,
        ),
        #[cfg(target_os = "macos")]
        ("VideoToolbox", |configuration, limits, record| {
            zvidlib_hardware::videotoolbox::create_h264(
                configuration,
                limits,
                record,
                convert_picture,
            )
        }),
    ];
    let limits = Limits::default();
    for track in &TRACKS {
        for output_format in output_formats(track) {
            let expected = pure_rust_frames(track, output_format);
            let (configuration, samples) =
                open_track(track, output_format, HardwarePreference::Require);
            let record = AvcConfigurationRecord::parse(&configuration.configuration).unwrap();
            for (name, create) in backends {
                let context = format!("{name}: {} as {output_format:?}", track.name);
                match create(&configuration, &limits, &record) {
                    Ok(decoder) => {
                        assert_same_frames(&decode(decoder, &samples), &expected, &context);
                        eprintln!("{context}: every frame matches the pure-Rust decoder");
                    }
                    Err(error) => {
                        assert_eq!(error.kind(), ErrorKind::Unsupported, "{context}");
                        eprintln!("{context}: skipped ({error})");
                    }
                }
            }
        }
    }
}

/// Media Foundation is never handed a High 10 or High 4:2:2 stream, whatever the host: its H.264
/// decoder outputs 8-bit 4:2:0 only.
#[cfg(all(feature = "hardware", windows))]
#[test]
fn media_foundation_refuses_high_10_and_high_4_2_2() {
    for track in &TRACKS {
        let (configuration, _) = open_track(track, PixelFormat::Rgba8, HardwarePreference::Require);
        let record = AvcConfigurationRecord::parse(&configuration.configuration).unwrap();
        let error =
            zvidlib_hardware::windows_mf::create_h264(&configuration, &Limits::default(), &record)
                .err()
                .unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{}", track.name);
    }
}
