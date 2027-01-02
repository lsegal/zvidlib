//! Dolby Vision base-layer decoding with its color (#979).
//!
//! The 8.1, 8.4 and 10.1 fixtures of `tests/fixtures/dolby_vision` (see
//! `tests/dolby_vision.rs`) decode through their base layer on the native
//! HEVC and AV1 decoders, and every frame is tagged BT.2020 with the PQ or
//! HLG transfer their compatibility ID names. The fixtures' own bitstreams
//! signal only the BT.2020 matrix, with unspecified primaries and transfer,
//! so the transfer can only have come from the Dolby Vision record.
//!
//! Each decoded frame is also held to an independent decoder: the
//! `yuv420p10le` SHA-256 FFmpeg 9.1 reports for it with
//! `ffmpeg -i <fixture> -map 0:v -f framehash -hash sha256 -pix_fmt yuv420p10le -`.
//! The tolerance is zero: HEVC and AV1 decoding is exact, so the Y, U and V
//! samples must match FFmpeg's bit for bit.

#![cfg(all(
    feature = "hevc-decoder",
    feature = "av1-decoder",
    not(target_arch = "wasm32")
))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib::codec::{
    CancellationToken, CodecProfile, ExactFrameReader, HardwarePreference, VideoDecoderConfig,
    VideoDecoderFactory,
};
use zvidlib::conformance::sha256;
use zvidlib::io::MemorySource;
use zvidlib::media::{Codec, ColorDescription, ColorRange, PixelFormat, VideoFrame};
use zvidlib::timeline::FrameIndex;
use zvidlib::{
    Limits, Mp4Demuxer, Mp4DemuxerOptions, Track, WebmDemuxer, WebmDemuxerOptions,
    native_av1_video_decoder_factory, native_hevc_video_decoder_factory,
};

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

struct Fixture {
    name: &'static str,
    mp4: &'static [u8],
    matroska: &'static [u8],
    color: Option<ColorDescription>,
    /// FFmpeg's `yuv420p10le` SHA-256 of each frame, in presentation order.
    reference: [&'static str; 2],
}

macro_rules! fixture {
    ($name:literal, $color:expr, $reference:expr) => {
        Fixture {
            name: $name,
            mp4: include_bytes!(concat!("fixtures/dolby_vision/", $name, ".mp4")),
            matroska: include_bytes!(concat!("fixtures/dolby_vision/", $name, ".mkv")),
            color: $color,
            reference: $reference,
        }
    };
}

const HEVC_REFERENCE: [&str; 2] = [
    "fe30a4b1dcd9df7f13c0bafaa98ad0e3deac9334c10d00ec81d1b800950f5226",
    "c43e8c8aa810499d677ae3481672f2f22c075a1f5568c7315dfc3547d9ff37f5",
];
const AV1_REFERENCE: [&str; 2] = [
    "085a1228f5d77fe7644238db90b9fca6ca408eff1e833e21986ce4c1549ca1d2",
    "e844a41468053f28a55809a109a67c76c26e45347fc53ced1015a7255ff98dd2",
];

const FIXTURES: [Fixture; 4] = [
    fixture!(
        "dv_p8_1_hvc1",
        Some(ColorDescription::HDR10),
        HEVC_REFERENCE
    ),
    fixture!("dv_p8_4_dvh1", Some(ColorDescription::HLG), HEVC_REFERENCE),
    fixture!(
        "dv_p10_1_av01",
        Some(ColorDescription::HDR10),
        AV1_REFERENCE
    ),
    // Profile 10.0's base layer is IPT-PQ-c2, which no H.273 code point
    // names, whatever its bitstream signals.
    fixture!("dv_p10_dav1", None, AV1_REFERENCE),
];

fn tracks(fixture: &Fixture) -> [(&'static str, MemorySource, Track); 2] {
    let mp4 = MemorySource::new(fixture.mp4.to_vec());
    let demuxer = block_on(Mp4Demuxer::open(&mp4, Mp4DemuxerOptions::default())).unwrap();
    let mp4_track = demuxer.tracks[0].clone();
    let matroska = MemorySource::new(fixture.matroska.to_vec());
    let demuxer = block_on(WebmDemuxer::open(&matroska, WebmDemuxerOptions::default())).unwrap();
    let matroska_track = demuxer.tracks[0].clone();
    [("mp4", mp4, mp4_track), ("mkv", matroska, matroska_track)]
}

fn factory(codec: Codec) -> Box<dyn VideoDecoderFactory> {
    match codec {
        Codec::Hevc => Box::new(native_hevc_video_decoder_factory()),
        Codec::Av1 => Box::new(native_av1_video_decoder_factory()),
        other => panic!("no base-layer decoder for {other:?}"),
    }
}

/// The SHA-256 of a `Yuv420p10` frame's active samples in FFmpeg's packed
/// `yuv420p10le` layout: each plane's rows with no stride padding.
fn yuv420p10le_sha256(frame: &VideoFrame) -> String {
    let width = frame.dimensions.width as usize;
    let height = frame.dimensions.height as usize;
    let mut packed = Vec::new();
    for (index, plane) in frame.planes.iter().enumerate() {
        let (columns, rows) = if index == 0 {
            (width, height)
        } else {
            (width.div_ceil(2), height.div_ceil(2))
        };
        for row in plane.data.chunks(plane.stride).take(rows) {
            packed.extend_from_slice(&row[..columns * 2]);
        }
    }
    sha256(&packed)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
fn base_layer_frames_carry_the_compatibility_id_color_and_match_ffmpeg() {
    let limits = Limits::default();
    for fixture in &FIXTURES {
        for (container, source, track) in tracks(fixture) {
            let name = format!("{}.{container}", fixture.name);
            assert!(track.dolby_vision.is_some(), "{name}");
            assert_eq!(track.coded_color_description(), fixture.color, "{name}");

            let profile = match track.codec {
                Codec::Hevc => CodecProfile::HevcMain10,
                _ => CodecProfile::Av1Main,
            };
            let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
            let mut reader = ExactFrameReader::new(
                factory(track.codec).as_ref(),
                VideoDecoderConfig {
                    codec: track.codec,
                    profile,
                    coded_dimensions: track.dimensions.unwrap(),
                    output_format: PixelFormat::Yuv420p10,
                    color_range: ColorRange::Limited,
                    hardware: HardwarePreference::Avoid,
                    configuration: track.decoder_config.clone(),
                },
                samples,
                limits,
            )
            .unwrap()
            .with_color_description(track.coded_color_description());
            for (index, expected) in fixture.reference.iter().enumerate() {
                let frame = reader
                    .get(FrameIndex(index as u64), &CancellationToken::new())
                    .unwrap();
                assert_eq!(frame.color_description, fixture.color, "{name} {index}");
                assert_eq!(
                    yuv420p10le_sha256(&frame),
                    *expected,
                    "{name} frame {index} differs from FFmpeg's decode"
                );
            }
        }
    }
}

/// Without its Dolby Vision record a track is tagged with what its bitstream
/// signals, which for these fixtures is no full color description at all:
/// the PQ or HLG transfer really does come from the record.
#[test]
fn the_same_stream_without_its_record_is_not_tagged_pq_or_hlg() {
    for fixture in &FIXTURES {
        for (container, _, mut track) in tracks(fixture) {
            track.dolby_vision = None;
            let color = track.coded_color_description();
            assert!(
                color.is_none_or(|color| !matches!(
                    color.transfer_characteristics,
                    ColorDescription::TRANSFER_PQ | ColorDescription::TRANSFER_HLG
                )),
                "{}.{container}: {color:?}",
                fixture.name
            );
        }
    }
}
