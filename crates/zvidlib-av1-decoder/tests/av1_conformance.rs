//! The registered AV1 decoder against reference RGBA digests (#508, #509),
//! through sequential, reverse and alternating seeks and an in-order walk of
//! the bundled color sample. Moved here from the root package's
//! `codec_conformance` (#612), so it runs with the crate it covers.
#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use zvidlib_av1_decoder::native_av1_video_decoder_factory;
use zvidlib_container::conformance::sha256;
use zvidlib_container::{
    ExpectedVideoFrame, FrameDigest, Mp4DemuxerOptions, VideoDecoderConformanceVector,
    verify_video_decoder_conformance,
};
use zvidlib_core::io::MemorySource;
use zvidlib_core::{
    CancellationToken, Codec, CodecProfile, ColorRange, EncodedVideoSample, ErrorKind,
    ExactFrameReader, FrameIndex, HardwarePreference, Limits, PixelFormat, VideoDecoderConfig,
    VideoDecoderFactory, VideoDimensions,
};

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = Box::pin(future);
    loop {
        match Pin::new(&mut future).poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

// The same splitter `crates/zvidlib-av1/tests/av1_inter_decoder.rs` uses for
// this fixture.
#[path = "../../zvidlib-av1/tests/support/obu.rs"]
mod obu;
use obu::temporal_units as av1_temporal_units;

/// A minimal `av1C` box declaring an 8-bit monochrome Main-profile stream
/// with no `configOBUs` (AV1 spec §5.9.16 does not require the sequence
/// header to be repeated there; this decoder validates coded dimensions
/// against each decoded frame instead, see `crates/zvidlib-av1-decoder/src/lib.rs`).
fn av1c_monochrome_main() -> Vec<u8> {
    let payload = [0x81_u8, 0x00, 0x1C, 0x00];
    let mut bytes = (8_u32 + payload.len() as u32).to_be_bytes().to_vec();
    bytes.extend_from_slice(b"av1C");
    bytes.extend_from_slice(&payload);
    bytes
}

#[test]
fn native_av1_decoder_conforms_for_sequential_reverse_and_alternating_seeks() {
    // This low-overhead OBU sequence (also exercised directly against
    // `Av1InterDecoder` in `crates/zvidlib-av1/tests/av1_inter_decoder.rs`) is generated from
    // the normative AV1 syntax tables and independently decoded by
    // FFmpeg/libdav1d; see `crates/zvidlib-av1/tests/fixtures/README.md`. It
    // contains a
    // key frame, two refreshed inter references, LAST/LAST2 average
    // compound prediction, and a show-existing-frame header for the
    // retained compound frame. The RGBA digests below are the canonical
    // output of this crate's own spec-documented, independently
    // unit-tested `convert_to_rgba8` BT.601 conversion (see
    // `crates/zvidlib-av1/src/av1_filters.rs`) applied to that hermetically decoded YUV420
    // output.
    let stream_hex =
        include_str!("../../zvidlib-av1/tests/fixtures/av1_inter_show_existing_16x16.hex").trim();
    let stream: Vec<u8> = stream_hex
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect();
    let units = av1_temporal_units(&stream);
    assert_eq!(units.len(), 5);

    let expected: Vec<FrameDigest> =
        include_str!("../../zvidlib-av1/tests/fixtures/av1_inter_show_existing_16x16_rgba.sha256")
            .lines()
            .map(|line| {
                let (_, digest) = line.split_once(' ').unwrap();
                FrameDigest::from_hex(digest).unwrap()
            })
            .collect();
    assert_eq!(expected.len(), units.len());

    let limits = Limits::default();
    let configuration = VideoDecoderConfig {
        codec: Codec::Av1,
        profile: CodecProfile::Av1Main,
        coded_dimensions: VideoDimensions::new(16, 16, &limits).unwrap(),
        output_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: av1c_monochrome_main(),
    };
    let samples: Vec<EncodedVideoSample> = units
        .iter()
        .enumerate()
        .map(|(index, unit)| EncodedVideoSample {
            presentation_index: FrameIndex(index as u64),
            random_access: index == 0,
            data: unit.to_vec(),
        })
        .collect();
    let expected_frames: Vec<ExpectedVideoFrame> = expected
        .iter()
        .enumerate()
        .map(|(index, &digest)| ExpectedVideoFrame {
            presentation_index: FrameIndex(index as u64),
            digest,
        })
        .collect();
    let vector = VideoDecoderConformanceVector {
        name: "AV1 Main lossless monochrome inter + show_existing_frame".into(),
        configuration,
        samples,
        expected_frames,
    };

    let report =
        verify_video_decoder_conformance(&native_av1_video_decoder_factory(), &vector, limits)
            .unwrap();
    assert_eq!(report.frames_verified, 15);
    assert_eq!(report.access_patterns_verified, 3);

    let factory = native_av1_video_decoder_factory();
    let mut decoder = factory.create(&vector.configuration, &limits).unwrap();
    let malformed = EncodedVideoSample {
        presentation_index: FrameIndex(0),
        random_access: true,
        data: vec![0, 0, 0, 10, 1],
    };
    let error = decoder
        .submit(&malformed, &CancellationToken::new())
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);

    let constrained = Limits {
        max_allocation_bytes: 1,
        ..limits
    };
    let error = factory
        .create(&vector.configuration, &constrained)
        .err()
        .expect("the AV1 decoder must enforce its allocation limit");
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}

#[test]
fn native_av1_decoder_matches_an_independent_decode_of_the_color_sample() {
    // Issue #509: the bundled SVT-AV1 8-bit 4:2:0 Main sample, decoded through
    // the registered factory. The digests are FFmpeg/libdav1d's decode of the
    // same track converted to RGBA by this crate's BT.601 `convert_to_rgba8`,
    // the conversion the factory itself applies; see
    // `tests/fixtures/README.md`. The track has a single random-access
    // point, so `verify_video_decoder_conformance`'s reverse pattern would
    // re-decode it from the start for nearly every frame; every frame is
    // checked in order instead, followed by backward and forward seeks.
    let expected = include_str!("fixtures/big_buck_bunny_av1_rgba.sha256")
        .lines()
        .map(|line| {
            let (_, digest) = line.split_once(' ').unwrap();
            FrameDigest::from_hex(digest).unwrap()
        })
        .collect::<Vec<_>>();
    let limits = Limits::default();
    let source =
        MemorySource::new(include_bytes!("../../../examples/media/BigBuckBunny.av1.mp4").to_vec());
    let vector = block_on(VideoDecoderConformanceVector::from_mp4(
        "bundled AV1 Main 4:2:0 sample",
        &source,
        Mp4DemuxerOptions::default(),
        1,
        VideoDecoderConfig {
            codec: Codec::Av1,
            profile: CodecProfile::Av1Main,
            coded_dimensions: VideoDimensions::new(960, 540, &limits).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: Vec::new(),
        },
        &expected,
    ))
    .unwrap();
    assert_eq!(vector.samples.len(), 768);
    let factory = native_av1_video_decoder_factory();
    assert!(factory.capability(&vector.configuration).is_supported());

    let mut reader = ExactFrameReader::new(
        &factory,
        vector.configuration.clone(),
        vector.samples.clone(),
        limits,
    )
    .unwrap();
    let cancellation = CancellationToken::new();
    let order = (0..768).chain([5, 400, 401, 3]);
    for index in order {
        let frame = reader.get(FrameIndex(index), &cancellation).unwrap();
        assert_eq!(
            FrameDigest::from_frame(&frame).unwrap(),
            expected[index as usize],
            "frame {index}"
        );
    }
}

/// Issue #731: 10-bit AV1 decoded with `Yuv420p10` output carries the
/// decoder's samples unchanged, so every frame of each 10-bit fixture matches
/// FFmpeg/libdav1d's `yuv420p10le` output byte for byte. Those digests are the
/// SHA-256 of each frame's raw Y, U and V words, which is exactly a
/// tightly packed `Yuv420p10` frame's planes laid end to end.
#[test]
fn native_av1_decoder_outputs_10_bit_samples_matching_libdav1d() {
    let fixtures: [(&str, &[u8], &str); 4] = [
        (
            "av1_main10_tools",
            include_bytes!("fixtures/av1_main10_tools.mp4"),
            include_str!("fixtures/av1_main10_tools_yuv420p10le.sha256"),
        ),
        (
            "av1_main10_film_grain",
            include_bytes!("fixtures/av1_main10_film_grain.mp4"),
            include_str!("fixtures/av1_main10_film_grain_yuv420p10le.sha256"),
        ),
        (
            "av1_main10_palette_intrabc",
            include_bytes!("fixtures/av1_main10_palette_intrabc.mp4"),
            include_str!("fixtures/av1_main10_palette_intrabc_yuv420p10le.sha256"),
        ),
        (
            "av1_main10_superres",
            include_bytes!("fixtures/av1_main10_superres.mp4"),
            include_str!("fixtures/av1_main10_superres_yuv420p10le.sha256"),
        ),
    ];
    let limits = Limits::default();
    let factory = native_av1_video_decoder_factory();
    let cancellation = CancellationToken::new();
    for (name, mp4, digests) in fixtures {
        let expected = digests
            .lines()
            .map(|line| FrameDigest::from_hex(line.split_once(' ').unwrap().1).unwrap())
            .collect::<Vec<_>>();
        let source = MemorySource::new(mp4.to_vec());
        let movie = block_on(zvidlib_container::Mp4Demuxer::open(
            &source,
            Mp4DemuxerOptions::default(),
        ))
        .unwrap();
        let track = movie.track(1).unwrap();
        let configuration = VideoDecoderConfig {
            codec: Codec::Av1,
            profile: CodecProfile::Av1Main,
            coded_dimensions: VideoDimensions::new(256, 144, &limits).unwrap(),
            output_format: PixelFormat::Yuv420p10,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: track.decoder_config.clone(),
        };
        assert!(factory.capability(&configuration).is_supported(), "{name}");
        let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
        let mut reader = ExactFrameReader::new(&factory, configuration, samples, limits).unwrap();
        for (index, digest) in expected.iter().enumerate() {
            let frame = reader.get(FrameIndex(index as u64), &cancellation).unwrap();
            assert_eq!(frame.pixel_format, PixelFormat::Yuv420p10, "{name}");
            assert_eq!(frame.color_range, ColorRange::Limited, "{name}");
            let mut bytes = Vec::new();
            for plane in &frame.planes {
                assert_eq!(plane.data.len() % plane.stride, 0, "{name}");
                bytes.extend_from_slice(&plane.data);
            }
            assert_eq!(FrameDigest(sha256(&bytes)), *digest, "{name} frame {index}");
        }
    }
}

/// Issue #885: 10- and 12-bit High-profile (4:4:4) and Professional-profile
/// (4:2:2, 12-bit) tracks decode through the factory and `ExactFrameReader`
/// to the 16-bit planar format of their bit depth and subsampling, matching
/// libdav1d's raw output byte for byte.
#[test]
fn native_av1_decoder_outputs_high_and_professional_samples_matching_libdav1d() {
    let fixtures: [(&str, &[u8], &str, CodecProfile, PixelFormat); 5] = [
        (
            "av1_high444_10_tools",
            include_bytes!("fixtures/av1_high444_10_tools.mp4"),
            include_str!("fixtures/av1_high444_10_tools_yuv444p10le.sha256"),
            CodecProfile::Av1High,
            PixelFormat::Yuv444p10,
        ),
        (
            "av1_professional422_10_film_grain",
            include_bytes!("fixtures/av1_professional422_10_film_grain.mp4"),
            include_str!("fixtures/av1_professional422_10_film_grain_yuv422p10le.sha256"),
            CodecProfile::Av1Professional,
            PixelFormat::Yuv422p10,
        ),
        (
            "av1_professional420_12_tools",
            include_bytes!("fixtures/av1_professional420_12_tools.mp4"),
            include_str!("fixtures/av1_professional420_12_tools_yuv420p12le.sha256"),
            CodecProfile::Av1Professional,
            PixelFormat::Yuv420p12,
        ),
        (
            "av1_professional422_12",
            include_bytes!("fixtures/av1_professional422_12.mp4"),
            include_str!("fixtures/av1_professional422_12_yuv422p12le.sha256"),
            CodecProfile::Av1Professional,
            PixelFormat::Yuv422p12,
        ),
        (
            "av1_professional444_12_film_grain",
            include_bytes!("fixtures/av1_professional444_12_film_grain.mp4"),
            include_str!("fixtures/av1_professional444_12_film_grain_yuv444p12le.sha256"),
            CodecProfile::Av1Professional,
            PixelFormat::Yuv444p12,
        ),
    ];
    let limits = Limits::default();
    let factory = native_av1_video_decoder_factory();
    let cancellation = CancellationToken::new();
    for (name, mp4, digests, profile, output_format) in fixtures {
        let expected = digests
            .lines()
            .map(|line| FrameDigest::from_hex(line.split_once(' ').unwrap().1).unwrap())
            .collect::<Vec<_>>();
        let source = MemorySource::new(mp4.to_vec());
        let movie = block_on(zvidlib_container::Mp4Demuxer::open(
            &source,
            Mp4DemuxerOptions::default(),
        ))
        .unwrap();
        let track = movie.track(1).unwrap();
        let configuration = VideoDecoderConfig {
            codec: Codec::Av1,
            profile,
            coded_dimensions: VideoDimensions::new(256, 144, &limits).unwrap(),
            output_format,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Prefer,
            configuration: track.decoder_config.clone(),
        };
        assert!(
            factory.capability(&configuration).is_supported(),
            "{name} {:?}",
            factory.capability(&configuration)
        );
        let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
        let mut reader = ExactFrameReader::new(&factory, configuration, samples, limits).unwrap();
        // Backwards, so every frame is reached by a seek.
        for (index, digest) in expected.iter().enumerate().rev() {
            let frame = reader.get(FrameIndex(index as u64), &cancellation).unwrap();
            assert_eq!(frame.pixel_format, output_format, "{name}");
            let mut bytes = Vec::new();
            for plane in &frame.planes {
                assert_eq!(plane.data.len() % plane.stride, 0, "{name}");
                bytes.extend_from_slice(&plane.data);
            }
            assert_eq!(FrameDigest(sha256(&bytes)), *digest, "{name} frame {index}");
        }
    }
}
