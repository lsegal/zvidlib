#![cfg(not(target_arch = "wasm32"))]

//! VP9 profile 2 (10-bit) output from the native encoder, muxed into MP4 and
//! WebM with an HDR10 color description (issue #958): the containers declare
//! the profile, bit depth and color, and ffprobe reads them back where it is
//! installed.

use std::future::Future;
use std::pin::pin;
use std::process::Command;
use std::task::{Context, Poll, Waker};
use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{
    Mp4Demuxer, Mp4DemuxerOptions, WebmDemuxer, WebmDemuxerOptions, WebmMuxer,
};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    Codec, CodecProfile, ColorDescription, ColorRange, CpuFrameSource, EncodedSample, FrameIndex,
    FrameSource, HardwarePreference, Limits, Orientation, PixelFormat, Plane, VideoDimensions,
    VideoEncoderConfig, VideoEncoderFactory, VideoFrame,
};
use zvidlib_vp9_encoder::native_vp9_video_encoder_factory;

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;
const FRAMES: u32 = 6;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
    }
}

/// A 10-bit frame: a gradient across the whole studio range under a moving
/// bright square.
fn frame(index: u32, limits: &Limits) -> VideoFrame {
    let (width, height) = (WIDTH as usize, HEIGHT as usize);
    let plane = |w: usize, h: usize, sample: &dyn Fn(usize, usize) -> u16| {
        let mut data = Vec::with_capacity(w * h * 2);
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&sample(x, y).to_le_bytes());
            }
        }
        Plane {
            data,
            stride: w * 2,
        }
    };
    let square = 8 + index as usize * 3;
    VideoFrame::new(
        VideoDimensions::new(WIDTH, HEIGHT, limits).unwrap(),
        PixelFormat::Yuv420p10,
        ColorRange::Limited,
        vec![
            plane(width, height, &|x, y| {
                if (square..square + 16).contains(&x) && (20..36).contains(&y) {
                    940
                } else {
                    (64 + x * 876 / width + (y & 3)) as u16
                }
            }),
            plane(width / 2, height / 2, &|x, _| (400 + x * 4) as u16),
            plane(width / 2, height / 2, &|_, y| (600 - y * 3) as u16),
        ],
        limits,
    )
    .unwrap()
}

fn encode() -> (Mp4TrackConfig, Vec<EncodedSample>) {
    let limits = Limits::default();
    let configuration = VideoEncoderConfig {
        codec: Codec::Vp9,
        profile: CodecProfile::Vp9Profile2,
        coded_dimensions: VideoDimensions::new(WIDTH, HEIGHT, &limits).unwrap(),
        input_format: PixelFormat::Yuv420p10,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        timescale: 30,
        frame_duration: 1,
        configuration: vec![80, 0, 3],
        color_description: Some(ColorDescription::HDR10),
    };
    let mut encoder = native_vp9_video_encoder_factory()
        .create(&configuration, &limits)
        .unwrap();
    let track = Mp4TrackConfig {
        encoder: encoder.config().clone(),
        format: Mp4TrackFormat::Video(configuration.coded_dimensions),
    };
    let mut samples = Vec::new();
    for index in 0..FRAMES {
        let frame = frame(index, &limits);
        let source = FrameSource::Cpu(CpuFrameSource {
            frame: &frame,
            orientation: Orientation::TopLeft,
        });
        samples.extend(block_on(encoder.encode(FrameIndex(u64::from(index)), source)).unwrap());
    }
    samples.extend(block_on(encoder.finish()).unwrap());
    assert_eq!(samples.len(), FRAMES as usize);
    (track, samples)
}

fn mp4() -> (Vec<u8>, Vec<u8>) {
    let (track, samples) = encode();
    let vpcc = track.encoder.decoder_config.clone();
    let mut muxer = block_on(Mp4Muxer::new(MemorySink::new(), vec![track], 64)).unwrap();
    for sample in samples {
        block_on(muxer.write_sample(0, sample)).unwrap();
    }
    (block_on(muxer.finish()).unwrap().into_inner(), vpcc)
}

fn webm() -> Vec<u8> {
    let (track, samples) = encode();
    let mut muxer = block_on(WebmMuxer::new(MemorySink::new(), vec![track], 64)).unwrap();
    for sample in samples {
        block_on(muxer.write_sample(0, sample)).unwrap();
    }
    block_on(muxer.finish()).unwrap().into_inner()
}

/// ffprobe's view of a file's video stream, as `key=value` lines, or `None`
/// where ffprobe is not installed.
fn ffprobe(bytes: &[u8], extension: &str) -> Option<String> {
    let directory = std::env::temp_dir().join(format!(
        "zvidlib-vp9-profile2-{}-{extension}",
        std::process::id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join(format!("profile2.{extension}"));
    std::fs::write(&path, bytes).unwrap();
    let output = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
        .arg("stream=codec_name,profile,pix_fmt,color_range,color_primaries,color_transfer,color_space")
        .args(["-of", "default=noprint_wrappers=1"])
        .arg(&path)
        .output();
    std::fs::remove_dir_all(&directory).unwrap();
    let output = output.ok()?;
    assert!(
        output.status.success(),
        "ffprobe could not read the {extension}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(String::from_utf8(output.stdout).unwrap())
}

fn assert_hdr10_profile_2(probe: &str) {
    for line in [
        "codec_name=vp9",
        "profile=Profile 2",
        "pix_fmt=yuv420p10le",
        "color_range=tv",
        "color_space=bt2020nc",
        "color_transfer=smpte2084",
        "color_primaries=bt2020",
    ] {
        assert!(
            probe.lines().any(|probed| probed == line),
            "{line} in\n{probe}"
        );
    }
}

#[test]
fn profile_2_mp4_declares_its_bit_depth_and_color() {
    let (bytes, vpcc) = mp4();
    assert_eq!(&vpcc[12..18], &[2, 10, 0xa2, 9, 16, 9]);
    let demuxer = block_on(Mp4Demuxer::open(
        &MemorySource::new(bytes.clone()),
        Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    let track = &demuxer.tracks[0];
    assert_eq!(track.decoder_config, vpcc);
    assert_eq!(track.color_description, Some(ColorDescription::HDR10));
    assert_eq!(track.color_range, Some(ColorRange::Limited));
    let derived =
        zvidlib_container::derive_codec_string(Codec::Vp9, &track.decoder_config).unwrap();
    assert_eq!(derived.codec_string, "vp09.02.10.10");
    assert_eq!(derived.profile, CodecProfile::Vp9Profile2);
    match ffprobe(&bytes, "mp4") {
        Some(probe) => assert_hdr10_profile_2(&probe),
        None => eprintln!("skipping the ffprobe check because ffprobe is not installed"),
    }
}

#[test]
fn profile_2_webm_declares_its_bit_depth_and_color() {
    let bytes = webm();
    let demuxer = block_on(WebmDemuxer::open(
        &MemorySource::new(bytes.clone()),
        WebmDemuxerOptions::default(),
    ))
    .unwrap();
    let track = &demuxer.tracks[0];
    let derived =
        zvidlib_container::derive_codec_string(Codec::Vp9, &track.decoder_config).unwrap();
    assert_eq!(derived.codec_string, "vp09.02.10.10");
    assert_eq!(&track.decoder_config[15..18], &[9, 16, 9]);
    assert_eq!(track.samples.len(), FRAMES as usize);
    match ffprobe(&bytes, "webm") {
        Some(probe) => assert_hdr10_profile_2(&probe),
        None => eprintln!("skipping the ffprobe check because ffprobe is not installed"),
    }
}
