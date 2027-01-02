//! H.264 through the platform encoders (#716): VideoToolbox on macOS and Media
//! Foundation on Windows. Linux has no platform H.264 encoder, so this file is
//! empty there. A stream from whichever encoder `Prefer` selects is muxed with
//! an AAC track through `MediaOutput`, and FFmpeg - an independent decoder -
//! has to decode it within a PSNR bound, in the profile asked for, with both
//! tracks starting together. The tests take turns through the `hardware` test
//! group in `.config/nextest.toml`.

#![cfg(any(target_os = "macos", windows))]

mod encoder_support;

use encoder_support::{BoxedAudioEncoder, BoxedVideoEncoder};
use std::f32::consts::PI;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use zvidlib::io::{MemorySink, MemorySource};
use zvidlib::{
    AudioBuffer, AudioEncoderConfig, AudioEncoderFactory, Codec, CodecProfile, CodecSupport,
    ColorRange, CpuFrameSource, FrameIndex, FrameRate, FrameSource, HardwarePreference, Limits,
    MediaOutput, Mp4Demuxer, Mp4DemuxerOptions, Orientation, OutputOptions, PixelFormat, Plane,
    SampleRange, Timeline, VideoDecoderConfig, VideoDimensions, VideoEncoderConfig,
    VideoEncoderConformanceVector, VideoEncoderFactory, VideoFrame,
    native_aac_audio_encoder_factory, native_h264_video_decoder_factory,
    native_h264_video_encoder_factory, verify_video_encoder_conformance,
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const FPS: u32 = 30;
const FRAMES: u32 = 45;
const KEYFRAME_INTERVAL: u32 = 15;
const SAMPLE_RATE: u32 = 48_000;
const MINIMUM_PSNR_DB: f64 = 30.0;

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

fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

fn configuration(profile: CodecProfile) -> VideoEncoderConfig {
    let mut configuration = 2_000_000_u32.to_be_bytes().to_vec();
    configuration.extend_from_slice(&KEYFRAME_INTERVAL.to_be_bytes());
    VideoEncoderConfig {
        codec: Codec::H264,
        profile,
        coded_dimensions: VideoDimensions::new(WIDTH, HEIGHT, &Limits::default()).unwrap(),
        input_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Prefer,
        timescale: FPS,
        frame_duration: 1,
        configuration,
        color_description: None,
    }
}

/// Whether the host has an H.264 encoder for `configuration`, printing which
/// kind, or why not, either way.
fn encoder_available(configuration: &VideoEncoderConfig) -> bool {
    let support = native_h264_video_encoder_factory().capability(configuration);
    eprintln!(
        "H.264 {:?} under Prefer: {support:?}",
        configuration.profile
    );
    matches!(support, CodecSupport::Supported { .. })
}

/// Smooth moving content: a gradient with a bright square traveling across it.
fn rgba_frame(index: u32) -> Vec<u8> {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let square = h / 4;
    let left = (index as usize * 7) % (w - square);
    let top = (index as usize * 3) % (h - square);
    let mut pixels = vec![0_u8; w * h * 4];
    for (offset, pixel) in pixels.chunks_exact_mut(4).enumerate() {
        let (x, y) = (offset % w, offset / w);
        if (left..left + square).contains(&x) && (top..top + square).contains(&y) {
            pixel.copy_from_slice(&[230, 200, 60, 255]);
        } else {
            let r = 40 + (x * 150 / w) as u8;
            let g = 40 + (y * 150 / h) as u8;
            let b = 40 + ((x + y) * 100 / (w + h)) as u8;
            pixel.copy_from_slice(&[r, g, b, 255]);
        }
    }
    pixels
}

fn sine_wave(range: SampleRange) -> AudioBuffer {
    let frames = usize::try_from(range.len()).unwrap();
    let mut samples = Vec::with_capacity(frames * 2);
    for frame in 0..frames {
        let t = (range.start + frame as u64) as f32 / SAMPLE_RATE as f32;
        let value = (2.0 * PI * 440.0 * t).sin() * 0.25;
        samples.extend([value, value]);
    }
    AudioBuffer::new(range, SAMPLE_RATE, 2, samples, &Limits::default()).unwrap()
}

/// The `avcC` field by field (ISO/IEC 14496-15 5.3.3.1): the profile asked
/// for, four-byte NAL lengths, and one SPS and at least one PPS filed under
/// their own NAL unit types.
fn assert_avcc(avcc: &[u8], profile: CodecProfile) {
    assert_eq!(&avcc[4..8], b"avcC");
    assert_eq!(
        u32::from_be_bytes(avcc[..4].try_into().unwrap()) as usize,
        avcc.len()
    );
    let body = &avcc[8..];
    assert_eq!(body[0], 1, "configurationVersion");
    let profile_idc = match profile {
        CodecProfile::H264Baseline => 66,
        CodecProfile::H264Main => 77,
        _ => 100,
    };
    assert_eq!(body[1], profile_idc, "AVCProfileIndication");
    assert_eq!(body[4] & 3, 3, "four-byte NAL unit lengths");
    let sps_count = usize::from(body[5] & 0x1f);
    assert!(sps_count >= 1);
    let mut rest = &body[6..];
    for _ in 0..sps_count {
        let length = usize::from(u16::from_be_bytes([rest[0], rest[1]]));
        assert_eq!(rest[2] & 0x1f, 7, "SPS filed as an SPS");
        assert_eq!(rest[3], profile_idc, "the SPS names the same profile");
        rest = &rest[2 + length..];
    }
    let pps_count = usize::from(rest[0]);
    assert!(pps_count >= 1);
    rest = &rest[1..];
    for _ in 0..pps_count {
        let length = usize::from(u16::from_be_bytes([rest[0], rest[1]]));
        assert_eq!(rest[2] & 0x1f, 8, "PPS filed as a PPS");
        rest = &rest[2 + length..];
    }
    if profile_idc == 100 {
        assert_eq!(rest.len(), 4, "High profile chroma and bit depth trailer");
        assert_eq!(rest[0] & 3, 1, "4:2:0");
        assert_eq!(rest[1] & 7, 0, "8-bit luma");
        assert_eq!(rest[2] & 7, 0, "8-bit chroma");
    } else {
        assert!(rest.is_empty(), "avcC has trailing bytes");
    }
}

/// Samples an `avc1` track can carry: one a frame in presentation order, opening on a keyframe and keyed at least every interval, with no
/// parameter sets or delimiters left in band.
fn assert_muxable_samples(samples: &[zvidlib::EncodedVideoSample]) {
    assert!(samples[0].random_access, "the stream opens on a keyframe");
    let mut last_key = 0;
    for (index, sample) in samples.iter().enumerate() {
        assert_eq!(
            sample.presentation_index,
            FrameIndex(index as u64),
            "no reordering"
        );
        if sample.random_access {
            assert!(index - last_key <= KEYFRAME_INTERVAL as usize || index == 0);
            last_key = index;
        }
        let mut rest = sample.data.as_slice();
        let mut has_slice = false;
        while !rest.is_empty() {
            let length = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
            let kind = rest[4] & 0x1f;
            assert!(
                !matches!(kind, 7..=9 | 13),
                "parameter set or delimiter type {kind} left in sample {index}"
            );
            has_slice |= (1..=5).contains(&kind);
            rest = &rest[4 + length..];
        }
        assert!(has_slice, "sample {index} carries a picture");
    }
    assert!(
        samples.len() - 1 - last_key < KEYFRAME_INTERVAL as usize,
        "a keyframe at least every {KEYFRAME_INTERVAL} frames"
    );
}

/// Writes `FRAMES` frames and the matching AAC audio through [`MediaOutput`].
fn record(configuration: &VideoEncoderConfig) -> (Vec<u8>, Vec<Vec<u8>>, String) {
    let limits = Limits::default();
    let video = native_h264_video_encoder_factory()
        .create(configuration, &limits)
        .unwrap();
    let backend = video.backend_name().to_owned();
    assert_avcc(&video.config().decoder_config, configuration.profile);
    let audio = native_aac_audio_encoder_factory()
        .create(
            &AudioEncoderConfig {
                codec: Codec::Aac,
                profile: CodecProfile::AacLowComplexity,
                sample_rate: SAMPLE_RATE,
                channels: 2,
                timescale: SAMPLE_RATE,
                configuration: Vec::new(),
            },
            &limits,
        )
        .unwrap();
    let timeline = Timeline::new(FrameRate::new(FPS, 1).unwrap(), SAMPLE_RATE).unwrap();
    let mut output = block_on(MediaOutput::new(
        MemorySink::new(),
        BoxedVideoEncoder(video),
        BoxedAudioEncoder(audio),
        timeline,
        OutputOptions::default(),
    ))
    .unwrap();
    let per_frame = u64::from(SAMPLE_RATE / FPS);
    let mut sources = Vec::new();
    for index in 0..FRAMES {
        let data = rgba_frame(index);
        let frame = VideoFrame::new(
            configuration.coded_dimensions,
            PixelFormat::Rgba8,
            ColorRange::Limited,
            vec![Plane {
                data: data.clone(),
                stride: WIDTH as usize * 4,
            }],
            &limits,
        )
        .unwrap();
        block_on(output.put_video(
            FrameIndex(u64::from(index)),
            FrameSource::Cpu(CpuFrameSource {
                frame: &frame,
                orientation: Orientation::TopLeft,
            }),
        ))
        .unwrap();
        let start = u64::from(index) * per_frame;
        let range = SampleRange::new(start, start + per_frame).unwrap();
        block_on(output.put_audio(FrameIndex(u64::from(index)), sine_wave(range))).unwrap();
        sources.push(data);
    }
    let bytes = block_on(output.finish()).unwrap().into_inner();
    (bytes, sources, backend)
}

/// One `key=value` field of ffprobe's `default=noprint_wrappers=1` output.
fn field<'a>(probe: &'a str, key: &str) -> &'a str {
    probe
        .lines()
        .find_map(|line| line.strip_prefix(key)?.strip_prefix('='))
        .unwrap_or_else(|| panic!("ffprobe reported no {key}: {probe}"))
}

fn probe_stream(path: &Path, stream: &str) -> String {
    let output = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", stream, "-show_entries"])
        .arg("stream=codec_name,profile,width,height,start_time,nb_read_frames")
        .args(["-count_frames", "-of", "default=noprint_wrappers=1"])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

/// PSNR over the color channels of an RGBA source and FFmpeg's RGB24 decode.
fn psnr(source: &[u8], decoded: &[u8]) -> f64 {
    let mut squared = 0.0;
    for (rgba, rgb) in source.chunks_exact(4).zip(decoded.chunks_exact(3)) {
        for channel in 0..3 {
            let difference = f64::from(rgba[channel]) - f64::from(rgb[channel]);
            squared += difference * difference;
        }
    }
    if squared == 0.0 {
        return f64::INFINITY;
    }
    let count = (source.len() / 4 * 3) as f64;
    10.0 * (255.0 * 255.0 / (squared / count)).log10()
}

fn round_trip(profile: CodecProfile, expected_profiles: &[&str]) {
    let configuration = configuration(profile);
    if !encoder_available(&configuration) {
        eprintln!("skipping: this host has no H.264 encoder for {profile:?}");
        return;
    }
    let (bytes, sources, backend) = record(&configuration);

    // The muxed track declares what the encoder did and carries valid samples.
    let limits = Limits::default();
    let source = MemorySource::new(bytes.clone());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = demuxer
        .tracks
        .iter()
        .find(|track| track.codec == Codec::H264)
        .expect("an avc1 track");
    assert_avcc(&track.decoder_config, profile);
    let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
    assert_eq!(samples.len(), FRAMES as usize);
    assert_muxable_samples(&samples);
    assert!(demuxer.tracks.iter().any(|track| track.codec == Codec::Aac));

    if !tool_available("ffmpeg") || !tool_available("ffprobe") {
        eprintln!("skipping the FFmpeg decode: ffmpeg/ffprobe is unavailable");
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "zvidlib-h264-{profile:?}-{}.mp4",
        std::process::id()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let video = probe_stream(&path, "v:0");
    let audio = probe_stream(&path, "a:0");
    let decode = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(field(&video, "codec_name"), "h264");
    assert!(
        expected_profiles.contains(&field(&video, "profile")),
        "{profile:?} came out as {}",
        field(&video, "profile")
    );
    assert_eq!(field(&video, "width"), WIDTH.to_string());
    assert_eq!(field(&video, "height"), HEIGHT.to_string());
    assert_eq!(field(&video, "nb_read_frames"), FRAMES.to_string());
    assert_eq!(field(&audio, "codec_name"), "aac");
    // The edit lists present both tracks from the same instant.
    let video_start: f64 = field(&video, "start_time").parse().unwrap();
    let audio_start: f64 = field(&audio, "start_time").parse().unwrap();
    assert!(
        (video_start - audio_start).abs() < 1.0 / f64::from(FPS),
        "video starts at {video_start} s and audio at {audio_start} s"
    );

    assert!(
        decode.status.success(),
        "ffmpeg could not decode the H.264 track: {}",
        String::from_utf8_lossy(&decode.stderr)
    );
    let frame_bytes = (WIDTH * HEIGHT * 3) as usize;
    assert_eq!(decode.stdout.len(), frame_bytes * FRAMES as usize);
    let mut minimum = f64::INFINITY;
    for (index, (decoded, source)) in decode
        .stdout
        .chunks_exact(frame_bytes)
        .zip(&sources)
        .enumerate()
    {
        let psnr = psnr(source, decoded);
        assert!(
            psnr >= MINIMUM_PSNR_DB,
            "{backend} frame {index} decoded at {psnr:.2} dB"
        );
        minimum = minimum.min(psnr);
    }
    eprintln!(
        "{backend} {profile:?}: {FRAMES} frames decoded by FFmpeg, minimum PSNR {minimum:.2} dB"
    );
}

#[test]
fn h264_high_output_with_audio_decodes_in_ffmpeg() {
    round_trip(CodecProfile::H264High, &["High"]);
}

#[test]
fn h264_main_output_with_audio_decodes_in_ffmpeg() {
    round_trip(CodecProfile::H264Main, &["Main"]);
}

#[test]
fn h264_baseline_output_with_audio_decodes_in_ffmpeg() {
    round_trip(
        CodecProfile::H264Baseline,
        &["Baseline", "Constrained Baseline"],
    );
}

/// A moving 10-bit 4:2:0 gradient, as `Yuv420p10` planes of little-endian
/// words in limited range.
fn yuv420p10_frame(index: u32) -> VideoFrame {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let plane = |width: usize, height: usize, value: &dyn Fn(usize, usize) -> u16| Plane {
        data: (0..height)
            .flat_map(|y| (0..width).flat_map(move |x| value(x, y).to_le_bytes()))
            .collect(),
        stride: width * 2,
    };
    let shift = index as usize * 5;
    VideoFrame::new(
        VideoDimensions::new(WIDTH, HEIGHT, &Limits::default()).unwrap(),
        PixelFormat::Yuv420p10,
        ColorRange::Limited,
        vec![
            plane(w, h, &|x, y| {
                64 + (((x + shift) * 700 / w + y * 150 / h) % 876) as u16
            }),
            plane(w / 2, h / 2, &|x, _| 312 + ((x + shift) * 400 / w) as u16),
            plane(w / 2, h / 2, &|_, y| 312 + (y * 800 / h) as u16),
        ],
        &Limits::default(),
    )
    .unwrap()
}

/// Encodes `frames` under `Require` in `profile` from `input_format` where
/// the host's hardware reports the profile, and decodes the stream with
/// zvidlib's own pure-Rust decoder within the PSNR bound. Skipped, saying
/// so, on a host without one.
fn hardware_round_trip(
    profile: CodecProfile,
    input_format: PixelFormat,
    frames: Vec<VideoFrame>,
    profile_idc: u8,
    chroma_format_idc: u8,
) {
    let mut required = configuration(profile);
    required.input_format = input_format;
    required.hardware = HardwarePreference::Require;
    let factory = native_h264_video_encoder_factory();
    let support = factory.capability(&required);
    if !support.is_supported() {
        eprintln!(
            "skipping: no hardware H.264 {profile:?} encoder from {input_format:?} ({support:?})"
        );
        return;
    }
    let encoder = factory.create(&required, &Limits::default()).unwrap();
    assert_ne!(encoder.backend_name(), "zvidlib");
    let record = zvidlib::AvcConfigurationRecord::parse(&encoder.config().decoder_config).unwrap();
    assert_eq!(record.codec_profile().unwrap(), profile);
    assert_eq!(
        (record.profile_idc, record.chroma_format_idc),
        (profile_idc, chroma_format_idc)
    );
    drop(encoder);
    let frame_count = frames.len() as u64;
    let vector = VideoEncoderConformanceVector {
        name: format!("h264-hardware-{profile:?}"),
        decoder_configuration: VideoDecoderConfig {
            codec: Codec::H264,
            profile,
            coded_dimensions: required.coded_dimensions,
            output_format: input_format,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: Vec::new(),
        },
        configuration: required,
        frames,
        minimum_psnr_db: MINIMUM_PSNR_DB,
    };
    let report = block_on(verify_video_encoder_conformance(
        &factory,
        &native_h264_video_decoder_factory(),
        &vector,
        Limits::default(),
    ))
    .unwrap();
    assert_eq!(report.frames_encoded, frame_count);
    eprintln!(
        "hardware {profile:?}: minimum PSNR {:.2} dB",
        report.minimum_observed_psnr_db
    );
}

#[test]
fn hardware_h264_high_422_decodes_with_zvidlib() {
    let dimensions = VideoDimensions::new(WIDTH, HEIGHT, &Limits::default()).unwrap();
    let frames = (0..15)
        .map(|index| {
            VideoFrame::new(
                dimensions,
                PixelFormat::Rgba8,
                ColorRange::Limited,
                vec![Plane {
                    data: rgba_frame(index),
                    stride: WIDTH as usize * 4,
                }],
                &Limits::default(),
            )
            .unwrap()
        })
        .collect();
    hardware_round_trip(
        CodecProfile::H264High422,
        PixelFormat::Rgba8,
        frames,
        122,
        2,
    );
}

#[test]
fn hardware_h264_high_10_decodes_with_zvidlib() {
    let frames = (0..15).map(yuv420p10_frame).collect();
    hardware_round_trip(
        CodecProfile::H264High10,
        PixelFormat::Yuv420p10,
        frames,
        110,
        1,
    );
}
