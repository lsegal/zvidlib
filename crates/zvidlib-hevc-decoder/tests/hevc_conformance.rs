//! The registered HEVC decoder against reference RGBA digests (#508): HEVC
//! Main on the bundled 1080p sample, HEVC Main 10 and the Range Extensions
//! profiles (#887), through sequential,
//! reverse and alternating seeks, and a seek that skips pictures still
//! returning the fixture's frames. Moved here from the root package's
//! `codec_conformance` (#612), so it runs with the crate it covers.
#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use zvidlib_container::conformance::sha256;
use zvidlib_container::{
    FrameDigest, Mp4DemuxerOptions, VideoDecoderConformanceVector, verify_video_decoder_conformance,
};
use zvidlib_core::io::MemorySource;
use zvidlib_core::{
    CancellationToken, Codec, CodecProfile, ColorRange, EncodedVideoSample, ErrorKind,
    ExactFrameReader, FrameIndex, HardwarePreference, Limits, PixelFormat, VideoDecoderConfig,
    VideoDecoderFactory, VideoDimensions,
};
use zvidlib_hevc_decoder::native_hevc_video_decoder_factory;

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

#[test]
fn native_hevc_decoder_matches_an_independent_decode_of_the_bundled_sample() {
    // The bundled 1080p sample has a single random-access point, so
    // `verify_video_decoder_conformance`'s reverse and alternating patterns
    // would re-decode it from the start for nearly every frame - close to
    // 300,000 1080p pictures, which never finished on a CI runner once this
    // file was run (#599). As the AV1 color sample below does, every frame is
    // checked in order instead, followed by backward and forward seeks. The
    // three patterns still run for HEVC Main on the 32-frame groups of
    // `bbb_hevc_512x288_gop32.mp4`, in `crates/zvidlib-hevc-decoder/src/lib.rs`.
    let expected = include_str!("fixtures/big_buck_bunny_hevc_rgba.sha256")
        .lines()
        .map(|line| {
            let (_, digest) = line.split_once(' ').unwrap();
            FrameDigest::from_hex(digest).unwrap()
        })
        .collect::<Vec<_>>();
    let limits = Limits::default();
    let source =
        MemorySource::new(include_bytes!("../../../examples/media/BigBuckBunny.mp4").to_vec());
    let vector = block_on(VideoDecoderConformanceVector::from_mp4(
        "bundled HEVC Main sample",
        &source,
        Mp4DemuxerOptions::default(),
        1,
        VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: VideoDimensions::new(1920, 1080, &limits).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: Vec::new(),
        },
        &expected,
    ))
    .unwrap();
    assert_eq!(vector.samples.len(), 768);
    assert_eq!(vector.expected_frames.len(), 768);
    assert_eq!(vector.samples[0].presentation_index.0, 0);
    assert!(vector.samples[0].random_access);
    assert!(!vector.configuration.configuration.is_empty());

    let factory = native_hevc_video_decoder_factory();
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
        .expect("the HEVC decoder must enforce its allocation limit");
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}

/// Issue #508: an HEVC Main 10 track decodes in software, and asking for hardware does not route it
/// to an 8-bit-only accelerated backend first.
#[test]
fn native_hevc_decoder_conforms_for_main10() {
    let expected = include_str!("fixtures/bbb_hevc_main10_128x72_rgba.sha256")
        .lines()
        .map(|line| {
            let (_, digest) = line.split_once(' ').unwrap();
            FrameDigest::from_hex(digest).unwrap()
        })
        .collect::<Vec<_>>();
    let limits = Limits::default();
    let source = MemorySource::new(include_bytes!("fixtures/bbb_hevc_main10_128x72.mp4").to_vec());
    let vector = block_on(VideoDecoderConformanceVector::from_mp4(
        "HEVC Main 10 sample",
        &source,
        Mp4DemuxerOptions::default(),
        1,
        VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain10,
            coded_dimensions: VideoDimensions::new(128, 72, &limits).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Prefer,
            configuration: Vec::new(),
        },
        &expected,
    ))
    .unwrap();
    assert_eq!(vector.samples.len(), 12);

    let report =
        verify_video_decoder_conformance(&native_hevc_video_decoder_factory(), &vector, limits)
            .unwrap();
    assert_eq!(report.frames_verified, 36);
    assert_eq!(report.access_patterns_verified, 3);
}

/// Issue #756: HEVC Main 10 decoded with `Yuv420p10` output carries the decoder's 10-bit samples
/// unchanged, so every frame matches FFmpeg's `yuv420p10le` decode byte for byte, in order and
/// after seeks. Those digests are the SHA-256 of each frame's raw Y, U and V words, which is
/// exactly a tightly packed `Yuv420p10` frame's planes laid end to end.
#[test]
fn native_hevc_decoder_outputs_10_bit_samples_matching_ffmpeg() {
    let expected = include_str!("fixtures/bbb_hevc_main10_128x72_yuv420p10le.sha256")
        .lines()
        .map(|line| FrameDigest::from_hex(line.split_once(' ').unwrap().1).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(expected.len(), 12);
    let limits = Limits::default();
    let source = MemorySource::new(include_bytes!("fixtures/bbb_hevc_main10_128x72.mp4").to_vec());
    let movie = block_on(zvidlib_container::Mp4Demuxer::open(
        &source,
        Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    let track = movie.track(1).unwrap();
    let configuration = VideoDecoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain10,
        coded_dimensions: VideoDimensions::new(128, 72, &limits).unwrap(),
        output_format: PixelFormat::Yuv420p10,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Prefer,
        configuration: track.decoder_config.clone(),
    };
    let factory = native_hevc_video_decoder_factory();
    assert!(factory.capability(&configuration).is_supported());
    let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
    let mut reader = ExactFrameReader::new(&factory, configuration, samples, limits).unwrap();
    let cancellation = CancellationToken::new();
    for index in (0..12).chain([7, 2, 11, 0]) {
        let frame = reader.get(FrameIndex(index), &cancellation).unwrap();
        assert_eq!(frame.pixel_format, PixelFormat::Yuv420p10);
        assert_eq!(frame.color_range, ColorRange::Limited);
        let mut bytes = Vec::new();
        for plane in &frame.planes {
            assert_eq!(plane.data.len() % plane.stride, 0);
            bytes.extend_from_slice(&plane.data);
        }
        assert_eq!(
            FrameDigest(sha256(&bytes)),
            expected[index as usize],
            "frame {index}"
        );
    }
}

/// A frame in the middle of the bundled sample's single group of pictures can only be reached by
/// decoding everything before it, and issue #354 is what that used to cost: every one of those
/// pictures was converted to RGBA for nobody. The reader now tells the decoder they are wanted
/// for reference only, and this is what that must not change - the frame the seek asks for, the
/// tail it keeps behind it, and a frame it passed are all still the fixture's frames.
#[test]
fn a_seek_that_skips_the_pictures_it_passes_still_decodes_the_frames_it_returns() {
    let expected = include_str!("fixtures/big_buck_bunny_hevc_rgba.sha256")
        .lines()
        .map(|line| {
            let (_, digest) = line.split_once(' ').unwrap();
            FrameDigest::from_hex(digest).unwrap()
        })
        .collect::<Vec<_>>();
    let limits = Limits::default();
    let source =
        MemorySource::new(include_bytes!("../../../examples/media/BigBuckBunny.mp4").to_vec());
    let vector = block_on(VideoDecoderConformanceVector::from_mp4(
        "bundled HEVC Main sample",
        &source,
        Mp4DemuxerOptions::default(),
        1,
        VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: VideoDimensions::new(1920, 1080, &limits).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: Vec::new(),
        },
        &expected,
    ))
    .unwrap();

    // A cache smaller than the seek: the reader keeps the frames within `max_cached_frames` of
    // its target, so the default 32 would cover most of this one and skip almost nothing.
    let seek_limits = Limits {
        max_cached_frames: 4,
        ..limits
    };
    let mut reader = ExactFrameReader::new(
        &native_hevc_video_decoder_factory(),
        vector.configuration.clone(),
        vector.samples.clone(),
        seek_limits,
    )
    .unwrap();
    let cancellation = CancellationToken::new();

    // A click part-way along a timeline: one request, every frame before it decoded to reach it.
    let target = 48_u64;
    let frame = reader.get(FrameIndex(target), &cancellation).unwrap();
    assert_eq!(
        FrameDigest::from_frame(&frame).unwrap(),
        vector.expected_frames[target as usize].digest,
        "the frame the seek asked for is not the fixture's frame"
    );
    let statistics = reader.statistics();
    assert_eq!(
        statistics.resets, 1,
        "one decode, from the random-access point"
    );
    assert!(
        statistics.samples_skipped >= target / 2,
        "the frames on the way are decoded without being converted: {statistics:?}"
    );

    // The frames immediately behind it are kept, which is what makes stepping backwards from
    // where a seek lands a cache hit rather than another decode from the random-access point.
    for index in [target - 1, target - 2] {
        let frame = reader.get(FrameIndex(index), &cancellation).unwrap();
        assert_eq!(
            FrameDigest::from_frame(&frame).unwrap(),
            vector.expected_frames[index as usize].digest,
            "frame {index}, just behind the seek, does not match the fixture"
        );
    }
    assert_eq!(
        reader.statistics().resets,
        statistics.resets,
        "stepping back into the tail the seek kept decodes nothing again"
    );

    // A frame further back was skipped, so it costs a reset and a decode from the random-access
    // point - and comes back exactly, which is the part that matters.
    let passed = 12_u64;
    let frame = reader.get(FrameIndex(passed), &cancellation).unwrap();
    assert_eq!(
        FrameDigest::from_frame(&frame).unwrap(),
        vector.expected_frames[passed as usize].digest,
        "a frame the seek passed does not match the fixture when it is asked for"
    );
    assert_eq!(reader.statistics().resets, statistics.resets + 1);
}

/// One Range Extensions fixture (#887): its file and the RGBA digests of FFmpeg's decode put
/// through the decoder's documented matrix.
struct RextFixture {
    name: &'static str,
    mp4: &'static [u8],
    rgba: &'static str,
    frames: usize,
}

const REXT_FIXTURES: [RextFixture; 4] = [
    RextFixture {
        name: "HEVC Main 4:2:2 10",
        mp4: include_bytes!("fixtures/bbb_hevc_main422_10_128x72.mp4"),
        rgba: include_str!("fixtures/bbb_hevc_main422_10_128x72_rgba.sha256"),
        frames: 36,
    },
    RextFixture {
        name: "HEVC Main 4:4:4",
        mp4: include_bytes!("fixtures/bbb_hevc_main444_128x72.mp4"),
        rgba: include_str!("fixtures/bbb_hevc_main444_128x72_rgba.sha256"),
        frames: 12,
    },
    RextFixture {
        name: "HEVC Main 4:4:4 12",
        mp4: include_bytes!("fixtures/bbb_hevc_main444_12_128x72.mp4"),
        rgba: include_str!("fixtures/bbb_hevc_main444_12_128x72_rgba.sha256"),
        frames: 12,
    },
    RextFixture {
        name: "HEVC Monochrome",
        mp4: include_bytes!("fixtures/bbb_hevc_monochrome_128x72.mp4"),
        rgba: include_str!("fixtures/bbb_hevc_monochrome_128x72_rgba.sha256"),
        frames: 12,
    },
];

fn digests(fixture: &str) -> Vec<FrameDigest> {
    fixture
        .lines()
        .map(|line| FrameDigest::from_hex(line.split_once(' ').unwrap().1).unwrap())
        .collect()
}

/// A Range Extensions fixture's configuration, with the profile its `hvcC` names, and its samples
/// in decode order.
fn rext_track(
    fixture: &RextFixture,
    hardware: HardwarePreference,
) -> (VideoDecoderConfig, Vec<EncodedVideoSample>) {
    let limits = Limits::default();
    let source = MemorySource::new(fixture.mp4.to_vec());
    let movie = block_on(zvidlib_container::Mp4Demuxer::open(
        &source,
        Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    let track = movie.track(1).unwrap();
    let profile = zvidlib_container::derive_codec_string(Codec::Hevc, &track.decoder_config)
        .unwrap()
        .profile;
    assert_eq!(profile, CodecProfile::HevcRext, "{}", fixture.name);
    let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
    let configuration = VideoDecoderConfig {
        codec: Codec::Hevc,
        profile,
        coded_dimensions: VideoDimensions::new(128, 72, &limits).unwrap(),
        output_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware,
        configuration: track.decoder_config.clone(),
    };
    (configuration, samples)
}

/// Issue #887: 4:2:2 10-bit, 4:4:4 8- and 12-bit and monochrome tracks decode in software, even when
/// hardware is preferred, to the fixtures' frames in order, in reverse and alternating.
#[test]
fn native_hevc_decoder_conforms_for_range_extensions() {
    let factory = native_hevc_video_decoder_factory();
    let limits = Limits::default();
    for fixture in &REXT_FIXTURES {
        let expected = digests(fixture.rgba);
        assert_eq!(expected.len(), fixture.frames, "{}", fixture.name);
        let (configuration, _) = rext_track(fixture, HardwarePreference::Prefer);
        assert_eq!(
            factory.capability(&configuration),
            zvidlib_core::CodecSupport::Supported {
                implementation: zvidlib_core::CodecImplementation::Software
            },
            "{}",
            fixture.name
        );
        let source = MemorySource::new(fixture.mp4.to_vec());
        let vector = block_on(VideoDecoderConformanceVector::from_mp4(
            fixture.name,
            &source,
            Mp4DemuxerOptions::default(),
            1,
            configuration,
            &expected,
        ))
        .unwrap();
        let report = verify_video_decoder_conformance(&factory, &vector, limits)
            .unwrap_or_else(|error| panic!("{}: {error}", fixture.name));
        assert_eq!(
            report.frames_verified,
            3 * fixture.frames as u64,
            "{}",
            fixture.name
        );
    }
}

/// Issue #887: a camera-style 10-bit 4:2:2 Long-GOP track, with B-frames and a key frame every 12
/// frames, returns exactly frame `n` from `get(n)`, whether a fresh reader starts there or a
/// reader that has already moved elsewhere seeks to it.
#[test]
fn main_422_10_long_gop_get_returns_the_exact_frame() {
    let fixture = &REXT_FIXTURES[0];
    let expected = digests(fixture.rgba);
    let limits = Limits::default();
    let factory = native_hevc_video_decoder_factory();
    let (configuration, samples) = rext_track(fixture, HardwarePreference::Avoid);
    let cancellation = CancellationToken::new();
    for index in [0_u64, 5, 11, 12, 13, 23, 30, 35] {
        let mut reader =
            ExactFrameReader::new(&factory, configuration.clone(), samples.clone(), limits)
                .unwrap();
        let frame = reader.get(FrameIndex(index), &cancellation).unwrap();
        assert_eq!(
            FrameDigest::from_frame(&frame).unwrap(),
            expected[index as usize],
            "frame {index} from a fresh reader"
        );
    }
    let mut reader = ExactFrameReader::new(&factory, configuration, samples, limits).unwrap();
    for index in [35_u64, 2, 24, 17, 0, 29, 12, 34] {
        let frame = reader.get(FrameIndex(index), &cancellation).unwrap();
        assert_eq!(
            FrameDigest::from_frame(&frame).unwrap(),
            expected[index as usize],
            "frame {index} after a seek"
        );
    }
}

/// Issue #887: a Range Extensions track is refused under the Main and Main 10 profiles, is never
/// routed to an accelerated backend, and has no `Yuv420p10` output, since that format is 4:2:0.
#[test]
fn range_extensions_tracks_need_their_own_profile_and_software() {
    let factory = native_hevc_video_decoder_factory();
    let limits = Limits::default();
    for fixture in &REXT_FIXTURES {
        for profile in [CodecProfile::HevcMain, CodecProfile::HevcMain10] {
            let (mut configuration, _) = rext_track(fixture, HardwarePreference::Avoid);
            configuration.profile = profile;
            assert!(
                matches!(
                    factory.capability(&configuration),
                    zvidlib_core::CodecSupport::InvalidConfiguration { .. }
                ),
                "{} under {profile:?}",
                fixture.name
            );
            let error = factory.create(&configuration, &limits).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{}", fixture.name);
        }

        let (configuration, _) = rext_track(fixture, HardwarePreference::Require);
        assert_eq!(
            factory.capability(&configuration),
            zvidlib_core::CodecSupport::HardwareUnavailable,
            "{}",
            fixture.name
        );
        let error = factory.create(&configuration, &limits).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{}", fixture.name);

        let (mut configuration, _) = rext_track(fixture, HardwarePreference::Avoid);
        configuration.output_format = PixelFormat::Yuv420p10;
        assert!(
            matches!(
                factory.capability(&configuration),
                zvidlib_core::CodecSupport::InvalidConfiguration { .. }
            ),
            "{}",
            fixture.name
        );
        let error = factory.create(&configuration, &limits).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::InvalidInput, "{}", fixture.name);
    }
}

#[test]
fn pictures_mixing_i_and_p_slices_decode_each_slice_with_its_own_header() {
    // #930: every slice of a picture carries its own slice type, reference
    // lists and SliceQpY. The fixture's second picture codes a P slice over
    // an I slice coded at another QP, and its third an I slice over a P
    // slice; the decoder used to reconstruct a whole picture with its first
    // slice's header, so the third picture had no reference lists at all.
    let frames = zvidlib_hevc::engine::sequence::decode_annexb_sequence(include_bytes!(
        "fixtures/bbb_hevc_mixed_slice_types_128x64.265"
    ))
    .unwrap();
    let expected = digests(include_str!(
        "fixtures/bbb_hevc_mixed_slice_types_128x64_yuv420p.sha256"
    ));
    let actual = frames
        .iter()
        .filter(|frame| frame.output)
        .map(|frame| FrameDigest(sha256(&frame.picture.to_planar_u8().unwrap())))
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}
