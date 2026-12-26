//! Hardware AV1 encoding through the registered factory (#957).
//!
//! Where the host has a hardware AV1 encoder (Media Foundation on Windows with
//! NVENC, Quick Sync or AMF, or VideoToolbox on a Mac whose media engine has
//! one), `Require` selects it: its stream opens on a key frame, its `av1C`
//! describes 8-bit 4:2:0 Main, it muxes into MP4 and WebM as the software
//! encoder's does, and it decodes through the native AV1 decoder. Elsewhere
//! `Prefer` falls back to the software encoder, `Require` reports
//! `HardwareUnavailable`, and the encode checks skip with the reason.
#![cfg(not(target_arch = "wasm32"))]

use zvidlib_av1_decoder::native_av1_video_decoder_factory;
use zvidlib_av1_encoder::native_av1_video_encoder_factory;
use zvidlib_av1_syntax::Av1CodecConfigurationRecord;
use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{
    Mp4Demuxer, VideoEncoderConformanceVector, WebmDemuxer, WebmMuxer,
    verify_video_encoder_conformance,
};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange, CpuFrameSource, ErrorKind,
    FrameIndex, FrameSource, HardwarePreference, Limits, Orientation, PixelFormat, Plane,
    VideoDecoderConfig, VideoDimensions, VideoEncoderConfig, VideoEncoderFactory, VideoFrame,
};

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

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;

fn encoder_configuration(
    hardware: HardwarePreference,
    configuration: Vec<u8>,
) -> VideoEncoderConfig {
    VideoEncoderConfig {
        codec: Codec::Av1,
        profile: CodecProfile::Av1Main,
        coded_dimensions: VideoDimensions::new(WIDTH, HEIGHT, &Limits::default()).unwrap(),
        input_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware,
        timescale: 30,
        frame_duration: 1,
        configuration,
        color_description: None,
    }
}

const HARDWARE: CodecSupport = CodecSupport::Supported {
    implementation: CodecImplementation::Hardware,
};
const SOFTWARE: CodecSupport = CodecSupport::Supported {
    implementation: CodecImplementation::Software,
};

/// A 320x240 RGBA test card that pans four pixels a frame under a fixed block.
fn frame(index: u32, limits: &Limits) -> VideoFrame {
    let mut data = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let u = x + index * 4;
            if (80..160).contains(&x) && (60..120).contains(&y) {
                data.extend_from_slice(&[200, 60, 40, 255]);
            } else {
                data.extend_from_slice(&[
                    (u * 255 / (WIDTH + 64)) as u8,
                    (y * 255 / HEIGHT) as u8,
                    ((u + y) * 255 / (WIDTH + HEIGHT + 64)) as u8,
                    255,
                ]);
            }
        }
    }
    VideoFrame::new(
        VideoDimensions::new(WIDTH, HEIGHT, limits).unwrap(),
        PixelFormat::Rgba8,
        ColorRange::Limited,
        vec![Plane {
            data,
            stride: (WIDTH * 4) as usize,
        }],
        limits,
    )
    .unwrap()
}

/// `Avoid` is always the software encoder; `Prefer` is the hardware one exactly
/// where `Require` can be met, and the software one elsewhere; and a
/// configuration no hardware encoder takes, such as a lossless one, falls back
/// under `Prefer` and is refused under `Require`.
#[test]
fn the_hardware_preference_selects_or_falls_back() {
    let factory = native_av1_video_encoder_factory();
    let limits = Limits::default();
    let quantized = vec![80, 0, 10];
    assert_eq!(
        factory.capability(&encoder_configuration(
            HardwarePreference::Avoid,
            quantized.clone()
        )),
        SOFTWARE
    );
    let required = encoder_configuration(HardwarePreference::Require, quantized.clone());
    let preferred = encoder_configuration(HardwarePreference::Prefer, quantized);
    let mut encoder = factory.create(&preferred, &limits).unwrap();
    if factory.capability(&required) == HARDWARE {
        assert_eq!(factory.capability(&preferred), HARDWARE);
        assert_eq!(encoder.implementation(), CodecImplementation::Hardware);
    } else {
        assert_eq!(
            factory.capability(&required),
            CodecSupport::HardwareUnavailable
        );
        assert_eq!(factory.capability(&preferred), SOFTWARE);
        assert_eq!(encoder.implementation(), CodecImplementation::Software);
        let error = factory.create(&required, &limits).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }
    // Whichever it is, it encodes.
    let first = frame(0, &limits);
    let source = FrameSource::Cpu(CpuFrameSource {
        frame: &first,
        orientation: Orientation::TopLeft,
    });
    let samples = block_on(encoder.encode(FrameIndex(0), source)).unwrap();
    let samples = [samples, block_on(encoder.finish()).unwrap()].concat();
    assert_eq!(samples.len(), 1);
    assert!(samples[0].is_sync);

    // Hardware encoders do not encode losslessly, so the default (lossless)
    // configuration stays in software under `Prefer`.
    let lossless = encoder_configuration(HardwarePreference::Prefer, Vec::new());
    assert_eq!(factory.capability(&lossless), SOFTWARE);
    let encoder = factory.create(&lossless, &limits).unwrap();
    assert_eq!(encoder.implementation(), CodecImplementation::Software);
    let lossless = encoder_configuration(HardwarePreference::Require, Vec::new());
    assert!(!factory.capability(&lossless).is_supported());
    assert!(factory.create(&lossless, &limits).is_err());
}

/// `Require` encodes in hardware where the host has an AV1 encoder: the stream
/// opens on a key frame with contiguous timing, its `av1C` is 8-bit 4:2:0
/// Main, it muxes as `av01`/`av1C` in MP4 and `V_AV1` in WebM, and it decodes
/// through the native AV1 decoder. A host without one skips with the reason.
#[test]
fn hardware_av1_encoder_output_muxes_and_decodes_through_the_native_decoder() {
    const FRAMES: u32 = 12;
    let limits = Limits::default();
    let factory = native_av1_video_encoder_factory();
    let required = encoder_configuration(HardwarePreference::Require, vec![80, 0, 5]);
    if factory.capability(&required) != HARDWARE {
        let reason = factory
            .create(&required, &limits)
            .err()
            .map_or_else(|| "unknown reason".into(), |error| error.to_string());
        eprintln!("skipping: hardware AV1 encoding unavailable: {reason}");
        return;
    }

    let frames: Vec<_> = (0..FRAMES).map(|index| frame(index, &limits)).collect();
    let mut encoder = factory.create(&required, &limits).unwrap();
    assert_eq!(encoder.implementation(), CodecImplementation::Hardware);
    eprintln!("hardware AV1 encoder: {}", encoder.backend_name());
    let av1c = encoder.config().decoder_config.clone();
    let record = Av1CodecConfigurationRecord::parse(&av1c, &limits).unwrap();
    assert_eq!(record.seq_profile, 0);
    assert!(!record.high_bitdepth && !record.monochrome);
    assert!(record.chroma_subsampling_x && record.chroma_subsampling_y);
    let derived = zvidlib_container::derive_codec_string(Codec::Av1, &av1c).unwrap();
    assert!(
        derived.codec_string.starts_with("av01.0."),
        "{}",
        derived.codec_string
    );

    let mut samples = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        let source = FrameSource::Cpu(CpuFrameSource {
            frame,
            orientation: Orientation::TopLeft,
        });
        samples.extend(block_on(encoder.encode(FrameIndex(index as u64), source)).unwrap());
    }
    samples.extend(block_on(encoder.finish()).unwrap());
    assert!(!samples.is_empty());
    assert!(samples[0].is_sync, "the stream opens on a key frame");
    assert_eq!(samples[0].dts, 0);
    for pair in samples.windows(2) {
        assert_eq!(pair[0].dts + i64::from(pair[0].duration), pair[1].dts);
    }
    let last = samples.last().unwrap();
    assert_eq!(last.dts + i64::from(last.duration), i64::from(FRAMES));
    for sample in &samples {
        // No temporal delimiter: an MP4 or WebM sample does not carry one.
        assert_ne!(sample.data[0] >> 3 & 0x0f, 2);
    }

    let dimensions = required.coded_dimensions;
    let track = Mp4TrackConfig {
        encoder: encoder.config().clone(),
        format: Mp4TrackFormat::Video(dimensions),
    };
    let mut mp4 = block_on(Mp4Muxer::new(MemorySink::new(), vec![track.clone()], 64)).unwrap();
    let mut webm = block_on(WebmMuxer::new(MemorySink::new(), vec![track], 64)).unwrap();
    for sample in &samples {
        block_on(mp4.write_sample(0, sample.clone())).unwrap();
        block_on(webm.write_sample(0, sample.clone())).unwrap();
    }
    let mp4 = block_on(mp4.finish()).unwrap().into_inner();
    let webm = block_on(webm.finish()).unwrap().into_inner();
    let movie = block_on(Mp4Demuxer::open(
        &MemorySource::new(mp4),
        Default::default(),
    ))
    .unwrap();
    let demuxed = &movie.tracks[0];
    assert_eq!(demuxed.codec, Codec::Av1);
    assert_eq!(demuxed.decoder_config, av1c);
    assert_eq!(demuxed.samples.len(), samples.len());
    let matroska = block_on(WebmDemuxer::open(
        &MemorySource::new(webm),
        Default::default(),
    ))
    .unwrap();
    let demuxed_webm = &matroska.tracks[0];
    assert_eq!(demuxed_webm.codec, Codec::Av1);
    assert_eq!(demuxed_webm.samples.len(), samples.len());
    for (index, sample) in samples.iter().enumerate() {
        assert_eq!(
            demuxed.samples[index].is_sync, sample.is_sync,
            "MP4 sample {index}"
        );
        assert_eq!(
            demuxed_webm.samples[index].is_sync, sample.is_sync,
            "WebM sample {index}"
        );
    }

    let vector = VideoEncoderConformanceVector {
        name: "av1-hardware-rgba-pan".into(),
        configuration: required,
        decoder_configuration: VideoDecoderConfig {
            codec: Codec::Av1,
            profile: CodecProfile::Av1Main,
            coded_dimensions: dimensions,
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: Vec::new(),
        },
        frames,
        minimum_psnr_db: 30.0,
    };
    let report = block_on(verify_video_encoder_conformance(
        &factory,
        &native_av1_video_decoder_factory(),
        &vector,
        limits,
    ))
    .unwrap();
    assert_eq!(report.frames_encoded, u64::from(FRAMES));
}
