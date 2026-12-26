use super::*;
use zvidlib_container::{FrameDigest, Mp4DemuxerOptions, VideoDecoderConformanceVector};
use zvidlib_core::io::MemorySource;

const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/bbb_h264_high_256x140.mp4");
const FIXTURE_DIGESTS: &str = include_str!("../tests/fixtures/bbb_h264_high_256x140_rgba.sha256");
const INTERLACED_FIXTURE: &[u8] =
    include_bytes!("../tests/fixtures/interlaced_h264_high_176x144.mp4");
const INTERLACED_DIGESTS: &str =
    include_str!("../tests/fixtures/interlaced_h264_high_176x144_rgba.sha256");
const HIGH422_FIXTURE: &[u8] = include_bytes!("../tests/fixtures/bbb_h264_high422_256x140.mp4");
const HIGH422_DIGESTS: &str =
    include_str!("../tests/fixtures/bbb_h264_high422_256x140_rgba.sha256");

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

/// The 48-frame High-profile fixture (two 24-frame GOPs with B-frames and B-pyramid) and the
/// RGBA digest of each of its frames as FFmpeg decodes it.
fn fixture_vector(hardware: HardwarePreference) -> VideoDecoderConformanceVector {
    vector(
        "H.264 High 256x140 with B-frames",
        FIXTURE,
        FIXTURE_DIGESTS,
        (256, 140),
        CodecProfile::H264High,
        hardware,
    )
}

/// An MP4 track and the RGBA digest of each of its frames as FFmpeg decodes it.
fn vector(
    name: &str,
    fixture: &[u8],
    digests: &str,
    (width, height): (u32, u32),
    profile: CodecProfile,
    hardware: HardwarePreference,
) -> VideoDecoderConformanceVector {
    let expected = digests
        .lines()
        .map(|line| FrameDigest::from_hex(line.split_once(' ').unwrap().1).unwrap())
        .collect::<Vec<_>>();
    let limits = Limits::default();
    block_on(VideoDecoderConformanceVector::from_mp4(
        name,
        &MemorySource::new(fixture.to_vec()),
        Mp4DemuxerOptions::default(),
        1,
        VideoDecoderConfig {
            codec: Codec::H264,
            profile,
            coded_dimensions: VideoDimensions::new(width, height, &limits).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware,
            configuration: Vec::new(),
        },
        &expected,
    ))
    .unwrap()
}

#[test]
fn the_fixture_reorders_its_b_frames() {
    let vector = fixture_vector(HardwarePreference::Prefer);
    assert_eq!(vector.samples.len(), 48);
    assert_eq!(vector.expected_frames.len(), 48);
    // Decode order differs from presentation order, which is what makes `get(n)` on this track
    // a test of the backends' reordering rather than of a straight walk.
    assert!(
        vector
            .samples
            .iter()
            .enumerate()
            .any(|(index, sample)| sample.presentation_index.0 != index as u64)
    );
    let random_access = vector
        .samples
        .iter()
        .filter(|sample| sample.random_access)
        .count();
    assert_eq!(random_access, 2);
}

#[test]
fn capability_classifies_codec_profile_and_configuration() {
    let factory = native_h264_video_decoder_factory();
    let base = fixture_vector(HardwarePreference::Prefer).configuration;

    let mut other = base.clone();
    other.codec = Codec::Hevc;
    other.profile = CodecProfile::HevcMain;
    assert_eq!(factory.capability(&other), CodecSupport::UnsupportedCodec);

    let mut other = base.clone();
    other.profile = CodecProfile::HevcMain;
    assert_eq!(factory.capability(&other), CodecSupport::UnsupportedProfile);

    let invalid = |configuration: &VideoDecoderConfig| {
        matches!(
            factory.capability(configuration),
            CodecSupport::InvalidConfiguration { .. }
        )
    };
    let mut other = base.clone();
    other.output_format = PixelFormat::Gray8;
    assert!(invalid(&other));
    let mut other = base.clone();
    other.color_range = ColorRange::Full;
    assert!(invalid(&other));
    let mut other = base.clone();
    other.configuration = vec![0, 0, 0, 8, b'a', b'v', b'c', b'C'];
    assert!(invalid(&other));
    // A High stream is not decodable by a decoder opened for Main.
    let mut other = base.clone();
    other.profile = CodecProfile::H264Main;
    assert!(invalid(&other));

    // Avoiding hardware selects the pure-Rust decoder.
    let mut avoid = base.clone();
    avoid.hardware = HardwarePreference::Avoid;
    assert_eq!(
        factory.capability(&avoid),
        CodecSupport::Supported {
            implementation: CodecImplementation::Software
        }
    );
    assert!(factory.create(&avoid, &Limits::default()).is_ok());

    // Whatever the host, `Prefer` and `Require` agree with what `create` does.
    for hardware in [HardwarePreference::Prefer, HardwarePreference::Require] {
        let mut configuration = base.clone();
        configuration.hardware = hardware;
        let created = factory.create(&configuration, &Limits::default());
        match factory.capability(&configuration) {
            CodecSupport::Supported {
                implementation: CodecImplementation::Hardware,
            } => assert!(created.is_ok(), "{hardware:?}: {:?}", created.err()),
            CodecSupport::Supported {
                implementation: CodecImplementation::Software,
            } => {
                assert_eq!(hardware, HardwarePreference::Prefer);
                assert!(created.is_ok(), "{hardware:?}: {:?}", created.err());
            }
            CodecSupport::HardwareUnavailable => {
                assert_eq!(hardware, HardwarePreference::Require);
                assert_eq!(
                    created.err().expect("no backend").kind(),
                    ErrorKind::Unsupported
                );
            }
            other => panic!("{hardware:?}: unexpected {other:?}"),
        }
    }
}

#[test]
fn create_refuses_what_capability_refuses() {
    let factory = native_h264_video_decoder_factory();
    let base = fixture_vector(HardwarePreference::Prefer).configuration;
    let limits = Limits::default();

    let mut other = base.clone();
    other.codec = Codec::Vp9;
    assert_eq!(
        factory.create(&other, &limits).err().unwrap().kind(),
        ErrorKind::Unsupported
    );
    let mut other = base.clone();
    other.profile = CodecProfile::Av1Main;
    assert_eq!(
        factory.create(&other, &limits).err().unwrap().kind(),
        ErrorKind::Unsupported
    );
    let mut other = base.clone();
    other.color_range = ColorRange::Full;
    assert_eq!(
        factory.create(&other, &limits).err().unwrap().kind(),
        ErrorKind::InvalidInput
    );
    let mut other = base.clone();
    other.configuration.truncate(12);
    assert_eq!(
        factory.create(&other, &limits).err().unwrap().kind(),
        ErrorKind::MalformedMedia
    );
    let tight = Limits {
        max_allocation_bytes: 8,
        ..Limits::default()
    };
    assert_eq!(
        factory.create(&base, &tight).err().unwrap().kind(),
        ErrorKind::ResourceLimit
    );
}

/// Every hardware backend this host has must return FFmpeg's pictures for every frame of the
/// fixture, through `ExactFrameReader`'s sequential, reverse and alternating walks, and from a
/// fresh reader for each frame. The reference digests are FFmpeg's bit-exact `yuv420p` decode,
/// converted with the fixed BT.601 integer conversion every backend uses, so a backend must
/// match them exactly. A backend the host lacks is skipped with the reason.
#[cfg(any(
    windows,
    all(target_os = "linux", target_pointer_width = "64"),
    target_os = "macos"
))]
#[test]
fn each_hardware_backend_matches_ffmpeg_and_seeks_exactly() {
    use crate::{CancellationToken, ExactFrameReader, FrameIndex};
    use zvidlib_container::verify_video_decoder_conformance;

    type Create =
        fn(&VideoDecoderConfig, &Limits, &AvcConfigurationRecord) -> Result<Box<dyn VideoDecoder>>;

    struct Backend(Create);

    impl VideoDecoderFactory for Backend {
        fn capability(&self, _configuration: &VideoDecoderConfig) -> CodecSupport {
            CodecSupport::Supported {
                implementation: CodecImplementation::Hardware,
            }
        }

        fn create(
            &self,
            configuration: &VideoDecoderConfig,
            limits: &Limits,
        ) -> Result<Box<dyn VideoDecoder>> {
            let record = AvcConfigurationRecord::parse(&configuration.configuration)?;
            (self.0)(configuration, limits, &record)
        }
    }

    let backends: [(&str, Create); _] = [
        #[cfg(all(
            feature = "hardware",
            any(windows, target_os = "linux"),
            target_pointer_width = "64"
        ))]
        ("NVDEC", |configuration, limits, record| {
            zvidlib_hardware::nvdec::create_h264(configuration, limits, record, convert_picture)
        }),
        #[cfg(all(feature = "hardware", windows))]
        (
            "Media Foundation",
            zvidlib_hardware::windows_mf::create_h264,
        ),
        #[cfg(all(feature = "hardware", target_os = "macos"))]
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
    let vector = fixture_vector(HardwarePreference::Require);
    let cancellation = CancellationToken::new();
    for (name, create) in backends {
        let factory = Backend(create);
        if let Err(error) = factory.create(&vector.configuration, &limits) {
            eprintln!("skipping {name}: hardware H.264 decoding unavailable: {error}");
            continue;
        }
        let report = verify_video_decoder_conformance(&factory, &vector, limits)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(report.frames_verified, 3 * 48, "{name}");
        for expected in &vector.expected_frames {
            let mut reader = ExactFrameReader::new(
                &factory,
                vector.configuration.clone(),
                vector.samples.clone(),
                limits,
            )
            .unwrap();
            let index = expected.presentation_index;
            let frame = reader
                .get(FrameIndex(index.0), &cancellation)
                .unwrap_or_else(|error| panic!("{name} frame {}: {error}", index.0));
            assert_eq!(
                FrameDigest::from_frame(&frame).unwrap(),
                expected.digest,
                "{name} frame {} from a fresh reader",
                index.0
            );
        }
        eprintln!("{name}: every H.264 frame matches FFmpeg");
    }
}

/// The pure-Rust decoder, reached through the factory with hardware avoided,
/// returns the fixture's FFmpeg-derived frames under every access pattern.
#[test]
fn software_decoder_matches_ffmpeg_and_seeks_exactly() {
    use zvidlib_container::verify_video_decoder_conformance;

    let limits = Limits::default();
    let vector = fixture_vector(HardwarePreference::Avoid);
    let factory = native_h264_video_decoder_factory();
    assert_eq!(
        factory.capability(&vector.configuration),
        CodecSupport::Supported {
            implementation: CodecImplementation::Software
        }
    );
    let report = verify_video_decoder_conformance(&factory, &vector, limits).unwrap();
    assert_eq!(report.frames_verified, 3 * 48);
}

/// An interlaced (MBAFF, top field first) x264 track decodes in pure Rust when
/// hardware is avoided, frame for frame as FFmpeg decodes it.
#[test]
fn software_decoder_decodes_interlaced_streams_like_ffmpeg() {
    use zvidlib_container::verify_video_decoder_conformance;

    let limits = Limits::default();
    let vector = vector(
        "H.264 High 176x144 interlaced",
        INTERLACED_FIXTURE,
        INTERLACED_DIGESTS,
        (176, 144),
        CodecProfile::H264High,
        HardwarePreference::Avoid,
    );
    let factory = native_h264_video_decoder_factory();
    assert_eq!(
        factory.capability(&vector.configuration),
        CodecSupport::Supported {
            implementation: CodecImplementation::Software
        }
    );
    let report = verify_video_decoder_conformance(&factory, &vector, limits).unwrap();
    assert_eq!(report.frames_verified, 3 * 24);
}

/// The 10-bit High 10 long-GOP track of the software decoder's own tests.
const HIGH10_FIXTURE: &[u8] =
    include_bytes!("../../zvidlib-h264/tests/fixtures/long_gop_high10_160x96.mp4");

fn high10_configuration(hardware: HardwarePreference) -> VideoDecoderConfig {
    let limits = Limits::default();
    let source = MemorySource::new(HIGH10_FIXTURE.to_vec());
    let movie = block_on(zvidlib_container::Mp4Demuxer::open(
        &source,
        Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    VideoDecoderConfig {
        codec: Codec::H264,
        profile: CodecProfile::H264High10,
        coded_dimensions: VideoDimensions::new(160, 96, &limits).unwrap(),
        output_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware,
        configuration: movie.track(1).unwrap().decoder_config.clone(),
    }
}

/// High 10 decodes in hardware only where a backend reports the format, and in pure Rust
/// everywhere else; `Require` follows what the host reports.
#[test]
fn high10_streams_decode_where_the_host_reports_them() {
    let factory = native_h264_video_decoder_factory();
    let limits = Limits::default();
    let record = AvcConfigurationRecord::parse(
        &high10_configuration(HardwarePreference::Avoid).configuration,
    )
    .unwrap();
    let hardware = hardware_available(&high10_configuration(HardwarePreference::Prefer), &record);
    let expected = |preference| {
        if hardware && preference != HardwarePreference::Avoid {
            CodecImplementation::Hardware
        } else {
            CodecImplementation::Software
        }
    };
    for preference in [HardwarePreference::Avoid, HardwarePreference::Prefer] {
        let configuration = high10_configuration(preference);
        let supported = CodecSupport::Supported {
            implementation: expected(preference),
        };
        assert_eq!(factory.capability(&configuration), supported);
        assert!(factory.create(&configuration, &limits).is_ok());
        let mut yuv = configuration.clone();
        yuv.output_format = PixelFormat::Yuv420p10;
        assert_eq!(factory.capability(&yuv), supported);
        assert!(factory.create(&yuv, &limits).is_ok());
    }
    let require = high10_configuration(HardwarePreference::Require);
    if hardware {
        assert!(factory.create(&require, &limits).is_ok());
    } else {
        assert_eq!(
            factory.capability(&require),
            CodecSupport::HardwareUnavailable
        );
        assert_eq!(
            factory.create(&require, &limits).err().unwrap().kind(),
            ErrorKind::Unsupported
        );
    }
}

#[test]
fn high10_profile_and_output_format_are_checked() {
    let factory = native_h264_video_decoder_factory();
    let invalid = |configuration: &VideoDecoderConfig| {
        matches!(
            factory.capability(configuration),
            CodecSupport::InvalidConfiguration { .. }
        )
    };
    // A 10-bit stream is refused by a decoder opened for High.
    let mut high = high10_configuration(HardwarePreference::Avoid);
    high.profile = CodecProfile::H264High;
    assert!(invalid(&high));
    // `Yuv420p10` is only for 10-bit High 10 streams, not 8-bit ones.
    let mut eight_bit = fixture_vector(HardwarePreference::Avoid).configuration;
    eight_bit.output_format = PixelFormat::Yuv420p10;
    assert!(invalid(&eight_bit));
    eight_bit.profile = CodecProfile::H264High10;
    assert!(invalid(&eight_bit));
    // An 8-bit High stream may be opened as High 10, which it is a subset of.
    let mut subset = fixture_vector(HardwarePreference::Avoid).configuration;
    subset.profile = CodecProfile::H264High10;
    assert_eq!(
        factory.capability(&subset),
        CodecSupport::Supported {
            implementation: CodecImplementation::Software
        }
    );
    // `Yuv420p10` carries samples unchanged, so it accepts any range.
    let mut full = high10_configuration(HardwarePreference::Avoid);
    full.output_format = PixelFormat::Yuv420p10;
    full.color_range = ColorRange::Full;
    assert!(!invalid(&full));
}

/// An 8-bit High 4:2:2 track (two 24-frame groups of pictures with
/// B-frames, B-pyramid and CABAC) decodes in pure Rust whatever the hardware
/// preference allows, frame for frame as FFmpeg decodes it, under every
/// access pattern of `get(n)`.
#[test]
fn software_decoder_decodes_high_4_2_2_streams_like_ffmpeg() {
    use zvidlib_container::verify_video_decoder_conformance;

    let limits = Limits::default();
    let factory = native_h264_video_decoder_factory();
    let vector = vector(
        "H.264 High 4:2:2 256x140 with B-frames",
        HIGH422_FIXTURE,
        HIGH422_DIGESTS,
        (256, 140),
        CodecProfile::H264High422,
        HardwarePreference::Prefer,
    );
    // `Prefer` decodes on a backend that reports 8-bit 4:2:2 and in software
    // elsewhere; `Require` follows what the host reports.
    let record = AvcConfigurationRecord::parse(&vector.configuration.configuration).unwrap();
    let hardware = hardware_available(&vector.configuration, &record);
    assert_eq!(
        factory.capability(&vector.configuration),
        CodecSupport::Supported {
            implementation: if hardware {
                CodecImplementation::Hardware
            } else {
                CodecImplementation::Software
            }
        }
    );
    let mut require = vector.configuration.clone();
    require.hardware = HardwarePreference::Require;
    if !hardware {
        assert_eq!(
            factory.capability(&require),
            CodecSupport::HardwareUnavailable
        );
        assert_eq!(
            factory.create(&require, &limits).err().unwrap().kind(),
            ErrorKind::Unsupported
        );
    }
    // Decoders opened for High or High 10 do not take a 4:2:2 stream.
    for profile in [CodecProfile::H264High, CodecProfile::H264High10] {
        let mut other = vector.configuration.clone();
        other.profile = profile;
        assert!(matches!(
            factory.capability(&other),
            CodecSupport::InvalidConfiguration { .. }
        ));
    }
    // `Yuv422p10` needs a 10-bit stream.
    let mut planar = vector.configuration.clone();
    planar.output_format = PixelFormat::Yuv422p10;
    assert!(matches!(
        factory.capability(&planar),
        CodecSupport::InvalidConfiguration { .. }
    ));
    let report = verify_video_decoder_conformance(&factory, &vector, limits).unwrap();
    assert_eq!(report.frames_verified, 3 * 48);
}
