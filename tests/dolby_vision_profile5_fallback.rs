//! Issue #1027: an 8-bit HEVC stream carrying Dolby Vision profile 5 RPUs has no 10-bit base
//! layer to reconstruct from, so the native HEVC decoder outputs its pictures unreshaped, as it
//! would a stream without RPUs.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use zvidlib::dolby_vision::{hevc_sample_rpu, is_profile5_rpu};
use zvidlib::io::MemorySource;
use zvidlib::{
    CancellationToken, Codec, CodecProfile, ColorRange, CpuFrameSource, EncodedVideoSample,
    FrameIndex, FrameSource, HardwarePreference, Limits, Mp4Demuxer, Mp4DemuxerOptions,
    Orientation, PixelFormat, Plane, TrackKind, VideoDecoderConfig, VideoDecoderFactory,
    VideoDimensions, VideoEncoderConfig, VideoEncoderFactory, VideoFrame,
    native_hevc_video_decoder_factory, native_hevc_video_encoder_factory,
};

const PROFILE5: &[u8] = include_bytes!("fixtures/dolby_vision/dv_p5_iptpqc2.mp4");
const SIZE: u32 = 64;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = pin!(future);
    match future.as_mut().poll(&mut context) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("unexpected pending future"),
    }
}

/// The first sample's length-prefixed RPU NAL unit from the profile 5 fixture.
fn profile5_rpu_nal() -> Vec<u8> {
    let source = MemorySource::new(PROFILE5.to_vec());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let video = demuxer
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap();
    let samples = block_on(video.to_encoded_video_samples(&source, &Limits::default())).unwrap();
    let data = &samples[0].data;
    let mut at = 0;
    loop {
        let len = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        if (data[at + 4] >> 1) & 0x3F == 62 {
            return data[at..at + 4 + len].to_vec();
        }
        at += 4 + len;
    }
}

/// A gradient coded as 8-bit HEVC Main: its `hvcC` box and its one sample.
fn eight_bit_stream() -> (Vec<u8>, EncodedVideoSample) {
    let limits = Limits::default();
    let dimensions = VideoDimensions::new(SIZE, SIZE, &limits).unwrap();
    let configuration = VideoEncoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain,
        coded_dimensions: dimensions,
        input_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        timescale: 24,
        frame_duration: 1,
        configuration: Vec::new(),
        color_description: None,
    };
    let mut encoder = native_hevc_video_encoder_factory()
        .create(&configuration, &limits)
        .unwrap();
    let stride = SIZE as usize * 4;
    let data = (0..stride * SIZE as usize)
        .map(|at| {
            if at % 4 == 3 {
                255
            } else {
                (at / 4 % 256) as u8
            }
        })
        .collect();
    let picture = VideoFrame {
        dimensions,
        pixel_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        color_description: None,
        planes: vec![Plane { stride, data }],
    };
    let mut samples = block_on(encoder.encode(
        FrameIndex(0),
        FrameSource::Cpu(CpuFrameSource {
            frame: &picture,
            orientation: Orientation::TopLeft,
        }),
    ))
    .unwrap();
    samples.extend(block_on(encoder.finish()).unwrap());
    assert_eq!(samples.len(), 1);
    let sample = samples.remove(0);
    (
        encoder.config().decoder_config.clone(),
        EncodedVideoSample {
            presentation_index: FrameIndex(0),
            random_access: true,
            data: sample.data,
        },
    )
}

fn decode(configuration: &VideoDecoderConfig, sample: &EncodedVideoSample) -> Vec<VideoFrame> {
    let cancellation = CancellationToken::new();
    let mut decoder = native_hevc_video_decoder_factory()
        .create(configuration, &Limits::default())
        .unwrap();
    let mut frames = decoder.submit(sample, &cancellation).unwrap();
    frames.extend(decoder.drain(&cancellation).unwrap());
    frames.into_iter().map(|frame| frame.frame).collect()
}

#[test]
fn an_8_bit_stream_with_profile_5_rpus_decodes_unreshaped() {
    let (hvcc, sample) = eight_bit_stream();
    let mut with_rpu = sample.clone();
    with_rpu.data.extend_from_slice(&profile5_rpu_nal());
    let rpu = hevc_sample_rpu(&with_rpu.data, 4).unwrap().unwrap();
    assert!(is_profile5_rpu(&rpu));
    let limits = Limits::default();
    let configuration = VideoDecoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain,
        coded_dimensions: VideoDimensions::new(SIZE, SIZE, &limits).unwrap(),
        output_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: hvcc,
    };
    let frames = decode(&configuration, &with_rpu);
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].pixel_format, PixelFormat::Rgba8);
    assert_eq!(frames[0].color_description, None);
    assert_eq!(frames, decode(&configuration, &sample));
}
