//! WebM round trips through `WebmMuxer` and `WebmDemuxer` (issue #526).
//!
//! The bundled AV1 sample is remuxed from MP4 into WebM, and the WebM index
//! must hand a decoder exactly the samples the MP4 index does, so any frame
//! decodes to the same picture from either container. The ffprobe and ffmpeg
//! checks skip themselves where those tools are not installed.

use std::future::Future;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};
use zvidlib_av1_decoder::native_av1_video_decoder_factory;
use zvidlib_container::esds::{self, AacProfile};
use zvidlib_container::mp4::{Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{
    Mp4Demuxer, Mp4DemuxerOptions, Track, WebmDemuxer, WebmDemuxerOptions, WebmMuxer,
    container_capabilities, probe_container,
};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    AudioGapless, CancellationToken, Codec, CodecProfile, ColorRange, Container, EncodedSample,
    EncoderConfig, ErrorKind, ExactFrameReader, FrameIndex, HardwarePreference, Limits,
    PixelFormat, SampleDependency, TrackKind, VideoDecoderConfig, VideoDimensions, Vp9CodecConfig,
};

const AV1_MP4: &[u8] = include_bytes!("../../../examples/media/BigBuckBunny.av1.mp4");

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = std::pin::pin!(future);
    loop {
        if let Poll::Ready(value) = Pin::new(&mut future).poll(&mut context) {
            return value;
        }
    }
}

fn mp4_video_track() -> (MemorySource, Track) {
    let source = MemorySource::new(AV1_MP4.to_vec());
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = movie
        .tracks
        .into_iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap();
    (source, track)
}

/// The bundled sample's video track, remuxed sample for sample into WebM.
fn remux_to_webm() -> Vec<u8> {
    let (source, track) = mp4_video_track();
    let config = Mp4TrackConfig {
        encoder: EncoderConfig {
            codec: track.codec,
            timescale: track.timescale,
            decoder_config: track.decoder_config.clone(),
        },
        format: Mp4TrackFormat::Video(track.dimensions.unwrap()),
    };
    block_on(async {
        let mut muxer = WebmMuxer::new(MemorySink::new(), vec![config], 1_000_000)
            .await
            .unwrap();
        for (index, sample) in track.samples.iter().enumerate() {
            let mut data = vec![0; sample.size as usize];
            track
                .read_sample_into(&source, index, &mut data)
                .await
                .unwrap();
            muxer
                .write_sample(
                    0,
                    EncodedSample {
                        data,
                        dts: i64::try_from(sample.dts).unwrap(),
                        pts: sample.pts,
                        duration: sample.duration,
                        is_sync: sample.is_sync,
                        dependency: sample.dependency,
                    },
                )
                .await
                .unwrap();
        }
        muxer.finish().await.unwrap().into_inner()
    })
}

fn demux(bytes: Vec<u8>) -> (MemorySource, WebmDemuxer) {
    let source = MemorySource::new(bytes);
    let demuxer = block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default())).unwrap();
    (source, demuxer)
}

fn decoder_config(track: &Track) -> VideoDecoderConfig {
    VideoDecoderConfig {
        codec: Codec::Av1,
        profile: CodecProfile::Av1Main,
        coded_dimensions: track.dimensions.unwrap(),
        output_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: track.decoder_config.clone(),
    }
}

#[test]
fn a_remuxed_webm_indexes_exactly_the_mp4_samples() {
    let (mp4_source, mp4_track) = mp4_video_track();
    let (webm_source, demuxer) = demux(remux_to_webm());
    assert_eq!(demuxer.doc_type, "webm");
    assert_eq!(demuxer.tracks.len(), 1);
    let track = &demuxer.tracks[0];
    assert_eq!(track.id, 1);
    assert_eq!(track.kind, TrackKind::Video);
    assert_eq!(track.codec, Codec::Av1);
    assert_eq!(track.dimensions, mp4_track.dimensions);
    assert_eq!(track.decoder_config, mp4_track.decoder_config);
    assert_eq!(track.timescale, 1_000);

    let limits = Limits::default();
    let expected = block_on(mp4_track.to_encoded_video_samples(&mp4_source, &limits)).unwrap();
    let actual = block_on(track.to_encoded_video_samples(&webm_source, &limits)).unwrap();
    assert_eq!(actual, expected);

    // Presentation times survive at the millisecond WebM stores them in.
    for (webm, mp4) in track.samples.iter().zip(&mp4_track.samples) {
        let expected_ms = (mp4.pts as f64 * 1_000.0 / f64::from(mp4_track.timescale)).round();
        assert_eq!(webm.pts as f64, expected_ms);
    }
    let duration = demuxer.duration_seconds.unwrap();
    let expected_duration = mp4_track.duration as f64 / f64::from(mp4_track.timescale);
    assert!((duration - expected_duration).abs() < 1e-3);
}

#[test]
fn any_frame_of_a_webm_decodes_to_the_mp4_picture() {
    let (mp4_source, mp4_track) = mp4_video_track();
    let (webm_source, demuxer) = demux(remux_to_webm());
    let track = &demuxer.tracks[0];
    let limits = Limits::default();
    let factory = native_av1_video_decoder_factory();
    let mut from_mp4 = ExactFrameReader::new(
        &factory,
        decoder_config(&mp4_track),
        block_on(mp4_track.to_encoded_video_samples(&mp4_source, &limits)).unwrap(),
        limits,
    )
    .unwrap();
    let mut from_webm = ExactFrameReader::new(
        &factory,
        decoder_config(track),
        block_on(track.to_encoded_video_samples(&webm_source, &limits)).unwrap(),
        limits,
    )
    .unwrap();
    let cancellation = CancellationToken::new();
    // Out of order on purpose: a backward request restarts the decode. Frames
    // near the start keep the software decode short; the sample equality
    // above is what covers the rest of the track.
    for index in [3, 0, 5] {
        let index = FrameIndex(index);
        assert_eq!(
            from_webm.get(index, &cancellation).unwrap(),
            from_mp4.get(index, &cancellation).unwrap(),
            "frame {} differs between containers",
            index.0
        );
    }
}

#[test]
fn the_written_cues_are_seekable_cluster_starts() {
    let bytes = remux_to_webm();
    let (_, demuxer) = demux(bytes.clone());
    let track = &demuxer.tracks[0];
    let sync: Vec<_> = track
        .samples
        .iter()
        .filter(|sample| sample.is_sync)
        .collect();
    assert!(!sync.is_empty());
    assert_eq!(demuxer.cues.len(), sync.len());
    for (cue, sample) in demuxer.cues.iter().zip(&sync) {
        assert_eq!(cue.track, track.id);
        assert_eq!(cue.time, sample.pts);
        let offset = cue.cluster_offset as usize;
        assert_eq!(&bytes[offset..offset + 4], &[0x1F, 0x43, 0xB6, 0x75]);
    }
    let last = track.samples.last().unwrap();
    let seek = demuxer.seek_point(track.id, last.pts).unwrap();
    assert!(seek.from_cues);
    assert_eq!(seek.time, sync.last().unwrap().pts);
    assert_eq!(seek.offset, demuxer.cues.last().unwrap().cluster_offset);
}

#[test]
fn containers_are_detected_by_signature_and_reported() {
    let webm = MemorySource::new(remux_to_webm());
    let mp4 = MemorySource::new(AV1_MP4.to_vec());
    let neither = MemorySource::new(b"not a media file".to_vec());
    assert_eq!(
        block_on(probe_container(&webm)).unwrap(),
        Some(Container::WebM)
    );
    assert_eq!(
        block_on(probe_container(&mp4)).unwrap(),
        Some(Container::Mp4)
    );
    assert_eq!(block_on(probe_container(&neither)).unwrap(), None);
    // Issue #1035: a `matroska` DocType is Matroska, not WebM.
    let mut matroska = remux_to_webm();
    let doc_type = matroska
        .windows(4)
        .position(|window| window == b"webm")
        .unwrap();
    matroska.splice(doc_type - 1..doc_type + 4, *b"\x88matroska");
    let header_size = matroska[4];
    assert_eq!(header_size & 0x80, 0x80, "a one-byte EBML header size");
    matroska[4] = header_size + 4;
    assert_eq!(
        block_on(probe_container(&MemorySource::new(matroska))).unwrap(),
        Some(Container::Matroska)
    );

    let names: Vec<_> = container_capabilities()
        .into_iter()
        .map(|capability| {
            assert!(capability.support.is_available());
            capability.name
        })
        .collect();
    assert_eq!(names, ["mp4", "webm", "matroska"]);
    assert_eq!(Container::WebM.mime_type(), "video/webm");
    assert_eq!(Container::from_name("WebM"), Some(Container::WebM));
    assert_eq!(Container::Matroska.mime_type(), "video/x-matroska");
    assert_eq!(Container::from_name("Matroska"), Some(Container::Matroska));
}

fn aac_track(profile: AacProfile, timescale: u32, channels: u16) -> Mp4TrackConfig {
    let asc = esds::audio_specific_config(profile, 48_000, 2).unwrap();
    Mp4TrackConfig {
        encoder: EncoderConfig {
            codec: Codec::Aac,
            timescale,
            decoder_config: esds::esds_box(&asc),
        },
        format: Mp4TrackFormat::Audio { channels },
    }
}

/// Issue #1035: AAC-LC, HE-AAC and HE-AAC v2 are written to Matroska - never
/// WebM, which does not list AAC - as `A_AAC` with the `AudioSpecificConfig`
/// as `CodecPrivate`, and read back with their profile, output rate, channels
/// and the encoder's gapless trim.
#[test]
fn aac_tracks_are_written_to_matroska_with_their_audio_specific_config() {
    for (profile, object_type, frame) in [
        (AacProfile::LowComplexity, 2, 1_024),
        (AacProfile::HighEfficiency, 5, 2_048),
        (AacProfile::HighEfficiencyV2, 29, 2_048),
    ] {
        let config = aac_track(profile, 48_000, 2);
        let esds = config.encoder.decoder_config.clone();
        let mut muxer = block_on(WebmMuxer::new(MemorySink::new(), vec![config], 16)).unwrap();
        for index in 0..8_u32 {
            let sample = EncodedSample {
                data: vec![0x21, 0x10, index as u8],
                dts: i64::from(index * frame),
                pts: i64::from(index * frame),
                duration: frame,
                is_sync: true,
                dependency: SampleDependency::INDEPENDENT,
            };
            block_on(muxer.write_sample(0, sample)).unwrap();
        }
        muxer
            .set_audio_gapless(
                0,
                AudioGapless {
                    priming: 5_185,
                    padding: 700,
                },
            )
            .unwrap();
        let bytes = block_on(muxer.finish()).unwrap().into_inner();

        let (_source, demuxer) = demux(bytes);
        assert_eq!(demuxer.doc_type, "matroska", "{profile:?}");
        let track = &demuxer.tracks[0];
        assert_eq!(track.codec, Codec::Aac, "{profile:?}");
        assert_eq!(track.decoder_config, esds, "{profile:?}");
        let aac = track.aac_config().unwrap();
        assert_eq!(aac.audio_object_type, object_type, "{profile:?}");
        assert_eq!(aac.sample_rate, 48_000, "{profile:?}");
        assert_eq!(aac.channels, 2, "{profile:?}");
        let timing = demuxer.audio_timing(track.id).unwrap();
        assert_eq!(timing.priming, 5_185, "{profile:?}");
        assert_eq!(timing.padding, 700, "{profile:?}");
    }
}

#[test]
fn an_aac_track_must_agree_with_its_audio_specific_config() {
    for (config, message) in [
        (
            aac_track(AacProfile::HighEfficiency, 24_000, 2),
            "output sample rate",
        ),
        (aac_track(AacProfile::LowComplexity, 48_000, 1), "channel"),
        (
            aac_track(AacProfile::HighEfficiencyV2, 48_000, 1),
            "channel",
        ),
    ] {
        let error = block_on(WebmMuxer::new(MemorySink::new(), vec![config], 16))
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::InvalidInput, "{}", error.message());
        assert!(error.message().contains(message), "{}", error.message());
    }
    let mut truncated = aac_track(AacProfile::LowComplexity, 48_000, 2);
    truncated.encoder.decoder_config = vec![0, 0, 0, 8, b'e', b's', b'd', b's'];
    assert!(block_on(WebmMuxer::new(MemorySink::new(), vec![truncated], 16)).is_err());
}

#[test]
fn webm_output_refuses_non_webm_video() {
    let limits = Limits::default();
    let hevc = Mp4TrackConfig {
        encoder: EncoderConfig {
            codec: Codec::Hevc,
            timescale: 30,
            decoder_config: vec![0, 0, 0, 8, b'h', b'v', b'c', b'C'],
        },
        format: Mp4TrackFormat::Video(VideoDimensions::new(16, 16, &limits).unwrap()),
    };
    let error = block_on(WebmMuxer::new(MemorySink::new(), vec![hevc], 16))
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
}

#[test]
fn samples_must_arrive_in_presentation_order_across_tracks() {
    let limits = Limits::default();
    let track = Mp4TrackConfig {
        encoder: EncoderConfig {
            codec: Codec::Av1,
            timescale: 1_000,
            decoder_config: vec![0, 0, 0, 12, b'a', b'v', b'1', b'C', 0x81, 0, 0, 0],
        },
        format: Mp4TrackFormat::Video(VideoDimensions::new(16, 16, &limits).unwrap()),
    };
    let sample = |pts: i64| EncodedSample {
        data: vec![0x12, 0],
        dts: pts,
        pts,
        duration: 10,
        is_sync: true,
        dependency: SampleDependency::INDEPENDENT,
    };
    block_on(async {
        let mut muxer = WebmMuxer::new(MemorySink::new(), vec![track.clone(), track], 16)
            .await
            .unwrap();
        muxer.write_sample(0, sample(0)).await.unwrap();
        muxer.write_sample(1, sample(0)).await.unwrap();
        muxer.write_sample(0, sample(10)).await.unwrap();
        let error = muxer.write_sample(1, sample(5)).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let bytes = muxer.finish().await.unwrap().into_inner();
        let (_, demuxer) = demux(bytes);
        assert_eq!(demuxer.tracks.len(), 2);
        assert_eq!(demuxer.tracks[0].samples.len(), 2);
        assert_eq!(demuxer.tracks[1].samples.len(), 1);
    });
}

/// Issue #655: a VP9 track's range and color description travel in the WebM
/// `Color` element, which Chrome reads instead of the bitstream: a full-range
/// stream written without one plays its key frame and then fails to decode.
/// They come back out of the demuxer as the `vpcC` the track was written from.
#[test]
fn a_vp9_track_keeps_its_vpcc_color_description() {
    let limits = Limits::default();
    let written = Vp9CodecConfig {
        level: 21,
        chroma_subsampling: 1,
        video_full_range: true,
        color_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: 1,
        ..Vp9CodecConfig::default()
    };
    let track = Mp4TrackConfig {
        encoder: EncoderConfig {
            codec: Codec::Vp9,
            timescale: 30,
            decoder_config: written.to_vpcc(),
        },
        format: Mp4TrackFormat::Video(VideoDimensions::new(640, 360, &limits).unwrap()),
    };
    let bytes = block_on(async {
        let mut muxer = WebmMuxer::new(MemorySink::new(), vec![track], 1_000_000)
            .await
            .unwrap();
        muxer
            .write_sample(
                0,
                EncodedSample {
                    data: vec![0x82, 0x49, 0x83, 0x42, 0x00],
                    dts: 0,
                    pts: 0,
                    duration: 1,
                    is_sync: true,
                    dependency: SampleDependency::INDEPENDENT,
                },
            )
            .await
            .unwrap();
        muxer.finish().await.unwrap().into_inner()
    });
    let (_, demuxer) = demux(bytes);
    let read = Vp9CodecConfig::parse_vpcc(&demuxer.tracks[0].decoder_config).unwrap();
    assert_eq!(read, written);
}

fn ffmpeg_available() -> bool {
    ["ffmpeg", "ffprobe"].into_iter().all(|tool| {
        Command::new(tool)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
    })
}

fn framemd5(path: &std::path::Path) -> Vec<String> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:v:0", "-f", "framemd5", "-"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.rsplit(',').next().unwrap().trim().to_owned())
        .collect()
}

/// An independent demuxer reads the WebM as seekable AV1 with Cues and
/// decodes every frame to the same picture it decodes from the MP4.
#[test]
fn ffmpeg_reads_the_webm_as_the_same_seekable_av1() {
    if !ffmpeg_available() {
        eprintln!("skipping the independent check because ffmpeg is unavailable");
        return;
    }
    let directory = std::env::temp_dir();
    let webm = directory.join(format!("zvidlib-webm-{}.webm", std::process::id()));
    let mp4 = directory.join(format!("zvidlib-webm-{}.mp4", std::process::id()));
    std::fs::write(&webm, remux_to_webm()).unwrap();
    std::fs::write(&mp4, AV1_MP4).unwrap();

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=format_name:stream=codec_name,width,height",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&webm)
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&probe.stdout).into_owned();
    // `-ss` before `-i` seeks through the container's index, which for a
    // Matroska file is its Cues.
    let seek = Command::new("ffmpeg")
        .args(["-v", "error", "-ss", "5", "-i"])
        .arg(&webm)
        .args(["-frames:v", "1", "-f", "null", "-"])
        .output()
        .unwrap();
    let from_webm = framemd5(&webm);
    let from_mp4 = framemd5(&mp4);
    let _ = std::fs::remove_file(&webm);
    let _ = std::fs::remove_file(&mp4);

    assert!(probe.status.success(), "ffprobe failed: {report}");
    assert!(report.contains("format_name=matroska,webm"), "{report}");
    assert!(report.contains("codec_name=av1"), "{report}");
    assert!(
        seek.status.success(),
        "ffmpeg could not seek: {}",
        String::from_utf8_lossy(&seek.stderr)
    );
    assert!(!from_webm.is_empty());
    assert_eq!(from_webm, from_mp4);
}
