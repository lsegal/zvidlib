//! Dolby Vision detection in MP4 and Matroska (#976).
//!
//! The signaling fixtures in `tests/fixtures/dolby_vision` are written by
//! `tools/dolby_vision_fixtures/make_fixtures.py`: a tiny HEVC or AV1 stream
//! in the sample entry and with the `dvcC`/`dvvC` record of one profile, and
//! its FFmpeg remux to Matroska, where the record is a `BlockAdditionMapping`.
//! Each must report the record's profile, level, layer flags and
//! compatibility ID in both containers, while its base layer still indexes
//! as an ordinary track of its codec.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib::io::MemorySource;
use zvidlib::{
    Codec, DolbyVisionConfig, DolbyVisionProfile, Limits, Mp4Demuxer, Mp4DemuxerOptions, Track,
    TrackKind, WebmDemuxer, WebmDemuxerOptions, derive_codec_string,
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
    codec: Codec,
    profile: DolbyVisionProfile,
    level: u8,
    /// `rpu_present`, `el_present` and `bl_present`.
    layers: (bool, bool, bool),
    compatibility_id: u8,
}

macro_rules! fixture {
    ($name:literal, $codec:expr, $profile:expr, $level:expr, $layers:expr, $compatibility:expr) => {
        Fixture {
            name: $name,
            mp4: include_bytes!(concat!("fixtures/dolby_vision/", $name, ".mp4")),
            matroska: include_bytes!(concat!("fixtures/dolby_vision/", $name, ".mkv")),
            codec: $codec,
            profile: $profile,
            level: $level,
            layers: $layers,
            compatibility_id: $compatibility,
        }
    };
}

const FIXTURES: [Fixture; 6] = [
    fixture!(
        "dv_p5_dvh1",
        Codec::Hevc,
        DolbyVisionProfile::Profile5,
        1,
        (true, false, true),
        0
    ),
    fixture!(
        "dv_p7_dvhe",
        Codec::Hevc,
        DolbyVisionProfile::Profile7,
        2,
        (true, true, true),
        6
    ),
    fixture!(
        "dv_p8_1_hvc1",
        Codec::Hevc,
        DolbyVisionProfile::Profile8_1,
        3,
        (true, false, true),
        1
    ),
    fixture!(
        "dv_p8_4_dvh1",
        Codec::Hevc,
        DolbyVisionProfile::Profile8_4,
        4,
        (true, false, true),
        4
    ),
    fixture!(
        "dv_p10_dav1",
        Codec::Av1,
        DolbyVisionProfile::Profile10,
        5,
        (true, false, true),
        0
    ),
    fixture!(
        "dv_p10_1_av01",
        Codec::Av1,
        DolbyVisionProfile::Profile10_1,
        6,
        (true, false, true),
        1
    ),
];

fn mp4_video_track(bytes: &[u8]) -> Track {
    let demuxer = block_on(Mp4Demuxer::open(
        &MemorySource::new(bytes.to_vec()),
        Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    demuxer
        .tracks
        .into_iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap()
}

fn matroska_video_track(bytes: &[u8]) -> Track {
    let demuxer = block_on(WebmDemuxer::open(
        &MemorySource::new(bytes.to_vec()),
        WebmDemuxerOptions::default(),
    ))
    .unwrap();
    demuxer
        .tracks
        .into_iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap()
}

fn check(fixture: &Fixture, container: &str, track: &Track, bytes: &[u8]) {
    let context = format!("{} ({container})", fixture.name);
    assert_eq!(track.codec, fixture.codec, "{context}");
    let config: DolbyVisionConfig = track
        .dolby_vision
        .unwrap_or_else(|| panic!("{context}: no Dolby Vision configuration"));
    assert_eq!(config.profile_kind(), fixture.profile, "{context}");
    assert_eq!(config.level, fixture.level, "{context}");
    assert_eq!(
        (config.rpu_present, config.el_present, config.bl_present),
        fixture.layers,
        "{context}"
    );
    assert_eq!(
        config.bl_signal_compatibility_id, fixture.compatibility_id,
        "{context}"
    );
    assert_eq!((config.version_major, config.version_minor), (1, 0));
    // The base layer still indexes and configures as its codec does.
    assert_eq!(track.samples.len(), 2, "{context}");
    derive_codec_string(track.codec, &track.decoder_config)
        .unwrap_or_else(|error| panic!("{context}: {error}"));
    let samples = block_on(
        track.to_encoded_video_samples(&MemorySource::new(bytes.to_vec()), &Limits::default()),
    )
    .unwrap();
    assert_eq!(samples.len(), 2, "{context}");
}

#[test]
fn mp4_fixtures_report_their_dolby_vision_configuration() {
    for fixture in &FIXTURES {
        check(fixture, "MP4", &mp4_video_track(fixture.mp4), fixture.mp4);
    }
}

#[test]
fn matroska_fixtures_report_their_dolby_vision_configuration() {
    for fixture in &FIXTURES {
        check(
            fixture,
            "Matroska",
            &matroska_video_track(fixture.matroska),
            fixture.matroska,
        );
    }
}

#[test]
fn both_containers_report_the_same_configuration() {
    for fixture in &FIXTURES {
        let mp4 = mp4_video_track(fixture.mp4);
        let matroska = matroska_video_track(fixture.matroska);
        assert_eq!(mp4.dolby_vision, matroska.dolby_vision, "{}", fixture.name);
        assert_eq!(mp4.codec, matroska.codec, "{}", fixture.name);
        assert_eq!(mp4.dimensions, matroska.dimensions, "{}", fixture.name);
    }
}

#[test]
fn files_without_dolby_vision_report_none() {
    let mp4s: [&[u8]; 3] = [
        include_bytes!("../examples/media/BigBuckBunny.mp4"),
        include_bytes!("../crates/zvidlib-vp9-decoder/tests/fixtures/vp9_bbb_160x90_10bit.mp4"),
        include_bytes!("../crates/zvidlib-h264-decoder/tests/fixtures/bbb_h264_high_256x140.mp4"),
    ];
    for bytes in mp4s {
        assert_eq!(mp4_video_track(bytes).dolby_vision, None);
    }
    let matroska: [&[u8]; 2] = [
        include_bytes!("fixtures/codec/aac_lc_h264_48k.mkv"),
        include_bytes!("../crates/zvidlib-vp9-decoder/tests/fixtures/vp9_bbb_256x144.webm"),
    ];
    for bytes in matroska {
        assert_eq!(matroska_video_track(bytes).dolby_vision, None);
    }
}

/// The RPU fixtures #977 added were muxed by FFmpeg's own Dolby Vision
/// writer, so their records come from another implementation: an `hev1`
/// entry with profile 8.1 and an `av01` entry with profile 10.1, both at
/// level 1, as `ffprobe` reads them.
#[test]
fn ffmpeg_written_records_are_read() {
    let cases: [(&[u8], Codec, DolbyVisionProfile); 2] = [
        (
            include_bytes!("fixtures/dolby_vision/dv_p81_hevc.mp4"),
            Codec::Hevc,
            DolbyVisionProfile::Profile8_1,
        ),
        (
            include_bytes!("fixtures/dolby_vision/dv_p10_av1.mp4"),
            Codec::Av1,
            DolbyVisionProfile::Profile10_1,
        ),
    ];
    for (bytes, codec, profile) in cases {
        let track = mp4_video_track(bytes);
        assert_eq!(track.codec, codec);
        let config = track.dolby_vision.expect("a Dolby Vision record");
        assert_eq!(config.profile_kind(), profile);
        assert_eq!(config.level, 1);
        assert!(config.rpu_present && !config.el_present && config.bl_present);
    }
}

fn copy_video(input: &[u8], track: &Track, mkv: bool, start: usize, strip: bool) {
    use zvidlib::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
    use zvidlib::{
        EncodedSample, EncoderConfig, WebmMuxer, dolby_vision::base_layer_sample, io::MemorySink,
    };

    let config = Mp4TrackConfig {
        encoder: EncoderConfig {
            codec: track.codec,
            timescale: track.timescale,
            decoder_config: track.decoder_config.clone(),
        },
        format: Mp4TrackFormat::Video(track.dimensions.unwrap()),
    };
    let mut mappings = Vec::new();
    if !strip {
        mappings.push((0, track.dolby_vision.unwrap()));
    }
    let mut expected = Vec::new();
    let origin = track.samples[start].dts;
    for sample in &track.samples[start..] {
        let data = &input[sample.offset as usize..][..sample.size as usize];
        expected.push(EncodedSample {
            data: if strip {
                base_layer_sample(track, data).unwrap()
            } else {
                data.to_vec()
            },
            dts: (sample.dts - origin).try_into().unwrap(),
            pts: sample.pts - origin as i64,
            duration: sample.duration,
            is_sync: sample.is_sync,
            dependency: sample.dependency,
        });
    }
    macro_rules! write_video {
        ($mux:ident) => {{
            let mut muxer = $mux::new_for_remux(MemorySink::new(), vec![config], 10000, &mappings)
                .await
                .unwrap();
            for sample in &expected {
                muxer.write_sample(0, sample.clone()).await.unwrap();
            }
            muxer.finish().await.unwrap().into_inner()
        }};
    }
    let bytes = block_on(async {
        if mkv {
            write_video!(WebmMuxer)
        } else {
            write_video!(Mp4Muxer)
        }
    });
    let output = if mkv {
        matroska_video_track(&bytes)
    } else {
        mp4_video_track(&bytes)
    };
    assert_eq!(output.dolby_vision, mappings.first().map(|m| m.1));
    assert_eq!(output.samples.len(), expected.len());
    #[cfg(all(feature = "hevc-decoder", feature = "av1-decoder"))]
    if strip {
        decode_base(&output, &bytes);
    }
    for (sample, want) in output.samples.iter().zip(expected) {
        let data = &bytes[sample.offset as usize..][..sample.size as usize];
        assert_eq!(data, want.data);
        if strip {
            use zvidlib::dolby_vision::{av1_temporal_unit_rpu, hevc_sample_rpu};
            let rpu = match output.codec {
                Codec::Hevc => {
                    hevc_sample_rpu(data, usize::from(output.decoder_config[29] & 3) + 1)
                }
                Codec::Av1 => av1_temporal_unit_rpu(data),
                _ => unreachable!(),
            };
            assert!(rpu.unwrap().is_none());
            assert!(!data.is_empty());
        }
    }
}

#[test]
fn copy_and_strip_vision() {
    for input in FIXTURES.iter().flat_map(|f| [f.mp4, f.matroska]).chain([
        include_bytes!("fixtures/dolby_vision/dv_p81_hevc.mp4").as_slice(),
        include_bytes!("fixtures/dolby_vision/dv_p10_av1.mp4").as_slice(),
    ]) {
        let track = if input.starts_with(&[0x1a]) {
            matroska_video_track(input)
        } else {
            mp4_video_track(input)
        };
        for mkv in [false, true] {
            copy_video(input, &track, mkv, 0, false);
            copy_video(input, &track, mkv, 0, true);
            if track.samples.len() > 1 {
                copy_video(input, &track, mkv, 1, false);
            }
        }
    }
}

#[cfg(all(feature = "hevc-decoder", feature = "av1-decoder"))]
fn decode_base(track: &Track, bytes: &[u8]) {
    use zvidlib::codec::{
        CancellationToken, CodecProfile, HardwarePreference, VideoDecoderConfig,
        VideoDecoderFactory,
    };
    use zvidlib::media::{ColorRange, PixelFormat};
    use zvidlib::{native_av1_video_decoder_factory, native_hevc_video_decoder_factory};
    let limits = Limits::default();
    let source = MemorySource::new(bytes.to_vec());
    fn factory(codec: Codec) -> Box<dyn VideoDecoderFactory> {
        match codec {
            Codec::Hevc => Box::new(native_hevc_video_decoder_factory()),
            Codec::Av1 => Box::new(native_av1_video_decoder_factory()),
            other => panic!("no base-layer decoder for {other:?}"),
        }
    }
    let profile = match track.codec {
        Codec::Hevc => CodecProfile::HevcMain10,
        _ => CodecProfile::Av1Main,
    };
    let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();

    let config = VideoDecoderConfig {
        codec: track.codec,
        profile,
        coded_dimensions: track.dimensions.unwrap(),
        output_format: PixelFormat::Yuv420p10,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: track.decoder_config.clone(),
    };
    let mut decoder = factory(track.codec).create(&config, &limits).unwrap();
    let cancel = CancellationToken::new();
    let mut count = 0;
    for sample in &samples {
        count += decoder.submit(sample, &cancel).unwrap().len();
    }
    count += decoder.drain(&cancel).unwrap().len();
    assert_eq!(count, track.samples.len());
}
