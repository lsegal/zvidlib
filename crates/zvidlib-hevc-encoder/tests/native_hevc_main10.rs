//! Issue #895: HEVC Main 10 from the software encoder, measured from the
//! public factory: `Yuv420p10` and 8-bit RGBA/BGRA input, muxed by `Mp4Muxer`,
//! read back through the `hvcC` and decoded by zvidlib's own decoder and by
//! FFmpeg.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions, derive_codec_string};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    CancellationToken, Codec, CodecImplementation, CodecProfile, CodecSupport, ColorDescription,
    ColorRange, CpuFrameSource, EncodedSample, ExactFrameReader, FrameIndex, FrameSource,
    HardwarePreference, Limits, Orientation, PixelFormat, Plane, VideoDecoderConfig,
    VideoDimensions, VideoEncoder, VideoEncoderConfig, VideoEncoderFactory, VideoFrame,
};
use zvidlib_hevc_decoder::native_hevc_video_decoder_factory;
use zvidlib_hevc_encoder::engine::hvcc::parse_hvcc;
use zvidlib_hevc_encoder::engine::sps::SeqParameterSet;
use zvidlib_hevc_encoder::native_hevc_video_encoder_factory;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}

fn config(
    width: u32,
    height: u32,
    input_format: PixelFormat,
    configuration: Vec<u8>,
) -> VideoEncoderConfig {
    VideoEncoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain10,
        coded_dimensions: VideoDimensions::new(width, height, &Limits::default()).unwrap(),
        input_format,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        timescale: 30,
        frame_duration: 1,
        configuration,
        color_description: None,
    }
}

/// One frame's 10-bit 4:2:0 planes: Y, Cb, Cr.
type Planes = [Vec<u16>; 3];

/// A moving 10-bit picture whose samples use all ten bits: a smooth gradient
/// drifting with `index`, a sharp edge, and fine texture in the two low bits
/// an 8-bit picture could not carry.
fn source_planes(width: usize, height: usize, index: usize) -> Planes {
    let sample = |x: usize, y: usize, scale: f64, center: f64, phase: f64| -> u16 {
        let (x, y) = (
            x as f64 + index as f64 * 1.5 + phase,
            y as f64 + index as f64 * 0.5,
        );
        let smooth = center + scale * ((x / 13.0).sin() + (y / 9.0).cos());
        let edge = if (x + y) as usize % 48 < 24 {
            60.0
        } else {
            -60.0
        };
        let texture = ((x as usize * 7 + y as usize * 3) % 4) as f64;
        (smooth + edge + texture).round().clamp(64.0, 940.0) as u16
    };
    let luma = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| sample(x, y, 180.0, 500.0, 0.0))
        .collect();
    let chroma = |phase: f64| {
        (0..height / 2)
            .flat_map(|y| (0..width / 2).map(move |x| (x, y)))
            .map(|(x, y)| sample(x * 2, y * 2, 90.0, 512.0, phase))
            .collect()
    };
    [luma, chroma(5.0), chroma(17.0)]
}

fn yuv_frame(width: u32, height: u32, planes: &Planes) -> VideoFrame {
    let plane = |samples: &[u16], w: u32| Plane {
        data: samples.iter().flat_map(|v| v.to_le_bytes()).collect(),
        stride: w as usize * 2,
    };
    VideoFrame::new(
        VideoDimensions::new(width, height, &Limits::default()).unwrap(),
        PixelFormat::Yuv420p10,
        ColorRange::Limited,
        vec![
            plane(&planes[0], width),
            plane(&planes[1], width / 2),
            plane(&planes[2], width / 2),
        ],
        &Limits::default(),
    )
    .unwrap()
}

/// An 8-bit frame in `format`, `Rgba8` or `Bgra8`, of a moving color pattern.
fn rgb_frame(width: u32, height: u32, index: u32, format: PixelFormat) -> VideoFrame {
    let mut data = vec![0u8; (width * height * 4) as usize];
    for (i, px) in data.chunks_exact_mut(4).enumerate() {
        let (x, y) = (i as u32 % width, i as u32 / width);
        let r = ((x * 5 + index * 3) % 256) as u8;
        let g = ((y * 7 + x) % 256) as u8;
        let b = (((x ^ y) * 3 + index) % 256) as u8;
        let rgb = match format {
            PixelFormat::Bgra8 => [b, g, r],
            _ => [r, g, b],
        };
        px[..3].copy_from_slice(&rgb);
        px[3] = 255;
    }
    VideoFrame::new(
        VideoDimensions::new(width, height, &Limits::default()).unwrap(),
        format,
        ColorRange::Limited,
        vec![Plane {
            data,
            stride: width as usize * 4,
        }],
        &Limits::default(),
    )
    .unwrap()
}

fn encode_all(encoder: &mut dyn VideoEncoder, frames: &[VideoFrame]) -> Vec<EncodedSample> {
    let mut samples = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        samples.extend(
            block_on(encoder.encode(
                FrameIndex(index as u64),
                FrameSource::Cpu(CpuFrameSource {
                    frame,
                    orientation: Orientation::TopLeft,
                }),
            ))
            .unwrap(),
        );
    }
    samples.extend(block_on(encoder.finish()).unwrap());
    samples
}

fn mux(
    encoder: &dyn VideoEncoder,
    dimensions: VideoDimensions,
    samples: Vec<EncodedSample>,
) -> Vec<u8> {
    block_on(async {
        let mut muxer = Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: encoder.config().clone(),
                format: Mp4TrackFormat::Video(dimensions),
            }],
            1_000,
        )
        .await
        .unwrap();
        for sample in samples {
            muxer.write_sample(0, sample).await.unwrap();
        }
        muxer.finish().await.unwrap().into_inner()
    })
}

/// Encodes `frames` under `configuration` and muxes them into an MP4.
fn encode_to_mp4(configuration: &VideoEncoderConfig, frames: &[VideoFrame]) -> Vec<u8> {
    let factory = native_hevc_video_encoder_factory();
    assert_eq!(
        factory.capability(configuration),
        CodecSupport::Supported {
            implementation: CodecImplementation::Software
        }
    );
    let mut encoder = factory.create(configuration, &Limits::default()).unwrap();
    assert_eq!(encoder.implementation(), CodecImplementation::Software);
    let samples = encode_all(encoder.as_mut(), frames);
    assert_eq!(samples.len(), frames.len());
    mux(encoder.as_ref(), configuration.coded_dimensions, samples)
}

/// Every picture of `mp4` in presentation order, decoded by zvidlib's own
/// decoder to 10-bit planes, after checking its `hvcC` declares Main 10.
fn decode_mp4(mp4: &[u8], dimensions: VideoDimensions, count: usize) -> Vec<Planes> {
    let limits = Limits::default();
    let source = MemorySource::new(mp4.to_vec());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = &demuxer.tracks[0];
    assert_eq!(track.samples.len(), count);
    let record = parse_hvcc(&track.decoder_config[8..]).unwrap();
    assert_eq!(record.general_profile_idc, 2, "hvcC profile is Main 10");
    assert_eq!(
        (record.bit_depth_luma_minus8, record.bit_depth_chroma_minus8),
        (2, 2),
        "hvcC declares 10-bit samples"
    );
    let derived = derive_codec_string(Codec::Hevc, &track.decoder_config).unwrap();
    assert_eq!(derived.profile, CodecProfile::HevcMain10);
    let encoded = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
    let mut reader = ExactFrameReader::new(
        &native_hevc_video_decoder_factory(),
        VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain10,
            coded_dimensions: dimensions,
            output_format: PixelFormat::Yuv420p10,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: track.decoder_config.clone(),
        },
        encoded,
        limits,
    )
    .unwrap();
    (0..count)
        .map(|index| {
            let frame = reader
                .get(FrameIndex(index as u64), &CancellationToken::new())
                .unwrap();
            assert_eq!(frame.pixel_format, PixelFormat::Yuv420p10);
            let (w, h) = (dimensions.width as usize, dimensions.height as usize);
            let plane = |p: &Plane, pw: usize, ph: usize| -> Vec<u16> {
                (0..ph)
                    .flat_map(|row| {
                        p.data[row * p.stride..][..pw * 2]
                            .chunks_exact(2)
                            .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    })
                    .collect()
            };
            [
                plane(&frame.planes[0], w, h),
                plane(&frame.planes[1], w / 2, h / 2),
                plane(&frame.planes[2], w / 2, h / 2),
            ]
        })
        .collect()
}

/// PSNR of `decoded` against `source` over all three planes, at the 10-bit
/// peak of 1023.
fn psnr10(source: &Planes, decoded: &Planes) -> f64 {
    let (mut sse, mut count) = (0f64, 0usize);
    for (a, b) in source.iter().zip(decoded) {
        assert_eq!(a.len(), b.len());
        for (&p, &q) in a.iter().zip(b) {
            let d = f64::from(p) - f64::from(q);
            sse += d * d;
        }
        count += a.len();
    }
    if sse == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (1023f64.powi(2) * count as f64 / sse).log10()
}

fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// `mp4` decoded by FFmpeg to `yuv420p10le` planes in presentation order, or
/// `None` without an `ffmpeg` binary. Also checks `ffprobe` reads the stream
/// as HEVC Main 10.
fn ffmpeg_decode(mp4: &[u8], width: usize, height: usize, name: &str) -> Option<Vec<Planes>> {
    if !tool_available("ffmpeg") || !tool_available("ffprobe") {
        eprintln!("skipping the FFmpeg decode because ffmpeg/ffprobe is unavailable");
        return None;
    }
    let path = std::env::temp_dir().join(format!(
        "zvidlib-hevc-main10-{name}-{}.mp4",
        std::process::id()
    ));
    std::fs::write(&path, mp4).unwrap();
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0"])
        .args(["-show_entries", "stream=codec_name,profile,pix_fmt"])
        .args(["-of", "default=noprint_wrappers=1"])
        .arg(&path)
        .output()
        .unwrap();
    let decode = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror", "-i"])
        .arg(&path)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    let report = String::from_utf8_lossy(&probe.stdout).into_owned();
    assert!(probe.status.success(), "ffprobe failed: {report}");
    for expected in ["codec_name=hevc", "profile=Main 10", "pix_fmt=yuv420p10le"] {
        assert!(
            report.lines().any(|line| line == expected),
            "{expected} not in:\n{report}"
        );
    }
    let errors = String::from_utf8_lossy(&decode.stderr);
    assert!(
        decode.status.success() && errors.trim().is_empty(),
        "ffmpeg: {errors}"
    );
    let samples: Vec<u16> = decode
        .stdout
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    let (luma, chroma) = (width * height, width * height / 4);
    assert_eq!(samples.len() % (luma + 2 * chroma), 0, "partial frame");
    Some(
        samples
            .chunks_exact(luma + 2 * chroma)
            .map(|frame| {
                [
                    frame[..luma].to_vec(),
                    frame[luma..luma + chroma].to_vec(),
                    frame[luma + chroma..].to_vec(),
                ]
            })
            .collect(),
    )
}

#[test]
fn main10_capability_takes_ten_bit_and_rgb_input_and_no_hardware_takes_a_fixed_qp() {
    let factory = native_hevc_video_encoder_factory();
    for format in [
        PixelFormat::Yuv420p10,
        PixelFormat::Rgba8,
        PixelFormat::Bgra8,
    ] {
        let mut c = config(64, 32, format, vec![26]);
        for hardware in [HardwarePreference::Avoid, HardwarePreference::Prefer] {
            c.hardware = hardware;
            assert_eq!(
                factory.capability(&c),
                CodecSupport::Supported {
                    implementation: CodecImplementation::Software
                },
                "{format:?} {hardware:?}"
            );
        }
        // The hardware encoders take target-bitrate Main 10 only, so a fixed
        // QP cannot be required of them: unavailable where there is no
        // platform encoder, and an invalid configuration where there is.
        c.hardware = HardwarePreference::Require;
        assert!(matches!(
            factory.capability(&c),
            CodecSupport::HardwareUnavailable | CodecSupport::InvalidConfiguration { .. }
        ));
        assert!(factory.create(&c, &Limits::default()).is_err());
    }
    for format in [PixelFormat::Yuv420p8, PixelFormat::Gray8] {
        assert!(matches!(
            factory.capability(&config(64, 32, format, vec![26])),
            CodecSupport::InvalidConfiguration { .. }
        ));
    }
    let mut full_range = config(64, 32, PixelFormat::Yuv420p10, vec![26]);
    full_range.color_range = ColorRange::Full;
    assert!(matches!(
        factory.capability(&full_range),
        CodecSupport::InvalidConfiguration { .. }
    ));
    // Main keeps its own input requirement: 10-bit input is Main 10's.
    let mut main = config(64, 32, PixelFormat::Yuv420p10, vec![26]);
    main.profile = CodecProfile::HevcMain;
    assert!(matches!(
        factory.capability(&main),
        CodecSupport::InvalidConfiguration { .. }
    ));
}

/// The acceptance path: lossy Main 10 with I, P and B pictures, muxed into an
/// MP4 whose `hvcC` reports Main 10 at 10 bits, decoded by zvidlib and FFmpeg
/// to the same samples at the PSNR the quantizer allows.
#[test]
fn lossy_main10_muxes_to_an_mp4_that_zvidlib_and_ffmpeg_decode() {
    let (width, height) = (96u32, 64u32);
    let sources: Vec<Planes> = (0..10)
        .map(|i| source_planes(width as usize, height as usize, i))
        .collect();
    let frames: Vec<VideoFrame> = sources
        .iter()
        .map(|p| yuv_frame(width, height, p))
        .collect();
    for (configuration, floor) in [
        // Fixed QP 22 and QP 37, with an IDR picture every eight pictures.
        ([&[22][..], &8_u32.to_be_bytes()].concat(), 40.0),
        ([&[37][..], &8_u32.to_be_bytes()].concat(), 30.0),
        // A generous target bitrate, which rate control may meet below QP 0.
        (
            [20_000_000_u32.to_be_bytes(), 8_u32.to_be_bytes()].concat(),
            45.0,
        ),
    ] {
        let c = config(width, height, PixelFormat::Yuv420p10, configuration.clone());
        let mp4 = encode_to_mp4(&c, &frames);
        let decoded = decode_mp4(&mp4, c.coded_dimensions, frames.len());
        for (index, (source, picture)) in sources.iter().zip(&decoded).enumerate() {
            let psnr = psnr10(source, picture);
            assert!(
                psnr > floor && psnr.is_finite(),
                "{configuration:?}: picture {index} decoded at {psnr:.2} dB"
            );
        }
        if let Some(ffmpeg) = ffmpeg_decode(&mp4, width as usize, height as usize, "lossy") {
            assert_eq!(ffmpeg.len(), decoded.len());
            for (index, (theirs, ours)) in ffmpeg.iter().zip(&decoded).enumerate() {
                assert!(
                    theirs == ours,
                    "{configuration:?}: FFmpeg and zvidlib differ at picture {index}"
                );
            }
        }
    }
}

/// The lossless PCM operating point keeps all ten bits of every sample.
#[test]
fn lossless_main10_round_trips_bit_exactly() {
    let (width, height) = (64u32, 48u32);
    let sources: Vec<Planes> = (0..3)
        .map(|i| source_planes(width as usize, height as usize, i))
        .collect();
    let frames: Vec<VideoFrame> = sources
        .iter()
        .map(|p| yuv_frame(width, height, p))
        .collect();
    let c = config(width, height, PixelFormat::Yuv420p10, Vec::new());
    let mp4 = encode_to_mp4(&c, &frames);
    let decoded = decode_mp4(&mp4, c.coded_dimensions, frames.len());
    assert!(
        decoded == sources,
        "the lossless stream did not reproduce its source"
    );
    if let Some(ffmpeg) = ffmpeg_decode(&mp4, width as usize, height as usize, "lossless") {
        assert!(
            ffmpeg == sources,
            "FFmpeg did not reproduce the lossless source"
        );
    }
}

/// 8-bit RGBA and BGRA input is converted to 10-bit 4:2:0 and coded as Main
/// 10: the same picture in either byte order codes to the same stream, and
/// losslessly the decoded samples are the converted picture, two bits deeper
/// than an 8-bit conversion of it.
#[test]
fn rgba_and_bgra_input_encode_to_main10() {
    let (width, height) = (64u32, 32u32);
    let rgba: Vec<VideoFrame> = (0..3)
        .map(|i| rgb_frame(width, height, i, PixelFormat::Rgba8))
        .collect();
    let bgra: Vec<VideoFrame> = (0..3)
        .map(|i| rgb_frame(width, height, i, PixelFormat::Bgra8))
        .collect();
    for configuration in [Vec::new(), vec![24, 0, 0, 0, 3]] {
        let from_rgba = encode_to_mp4(
            &config(width, height, PixelFormat::Rgba8, configuration.clone()),
            &rgba,
        );
        let from_bgra = encode_to_mp4(
            &config(width, height, PixelFormat::Bgra8, configuration.clone()),
            &bgra,
        );
        assert!(
            from_rgba == from_bgra,
            "{configuration:?}: byte order changed the stream"
        );
        let dimensions = rgba[0].dimensions;
        let decoded = decode_mp4(&from_rgba, dimensions, rgba.len());
        for (frame, picture) in rgba.iter().zip(&decoded) {
            // The BT.601 studio-swing conversion at 10 bits.
            let px = |x: usize, y: usize| {
                let at = (y * width as usize + x) * 4;
                let d = &frame.planes[0].data[at..at + 3];
                (i32::from(d[0]), i32::from(d[1]), i32::from(d[2]))
            };
            let expected_luma: Vec<u16> = (0..height as usize)
                .flat_map(|y| (0..width as usize).map(move |x| (x, y)))
                .map(|(x, y)| {
                    let (r, g, b) = px(x, y);
                    (((66 * r + 129 * g + 25 * b + 32) >> 6) + 64) as u16
                })
                .collect();
            let psnr = psnr10(
                &[
                    expected_luma.clone(),
                    picture[1].clone(),
                    picture[2].clone(),
                ],
                picture,
            );
            if configuration.is_empty() {
                assert!(expected_luma == picture[0], "lossless luma differs");
                // Chroma averages each 2x2 block, centered on 512.
                let (r, g, b) = (0..2)
                    .flat_map(|dy| (0..2).map(move |dx| (dx, dy)))
                    .map(|(dx, dy)| px(dx, dy))
                    .fold((0, 0, 0), |a, p| (a.0 + p.0, a.1 + p.1, a.2 + p.2));
                let cb = ((-38 * r - 74 * g + 112 * b + (512 << 8) + 128) >> 8).clamp(64, 960);
                assert_eq!(i32::from(picture[1][0]), cb, "lossless Cb differs");
            } else {
                assert!(psnr > 38.0, "lossy RGBA input decoded at {psnr:.2} dB");
            }
        }
    }
}

/// Main 10 is what HDR10 is carried in: a color description is written into
/// the SPS VUI beside the Main 10 profile and depth, and RGB input is
/// converted with the described matrix at 10 bits rather than with BT.601.
#[test]
fn main10_signals_a_color_description_and_converts_rgb_with_its_matrix() {
    let (width, height) = (32u32, 32u32);
    let mut red = rgb_frame(width, height, 0, PixelFormat::Rgba8);
    for px in red.planes[0].data.chunks_exact_mut(4) {
        px.copy_from_slice(&[255, 0, 0, 255]);
    }
    let mut c = config(width, height, PixelFormat::Rgba8, Vec::new());
    c.color_description = Some(ColorDescription::HDR10);
    let mp4 = encode_to_mp4(&c, std::slice::from_ref(&red));
    let source = MemorySource::new(mp4.clone());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let record = parse_hvcc(&demuxer.tracks[0].decoder_config[8..]).unwrap();
    let sps_unit = record
        .nal_units
        .iter()
        .find(|unit| unit.header.nal_unit_type == 33)
        .unwrap();
    let sps = SeqParameterSet::parse(&sps_unit.rbsp).unwrap();
    assert_eq!(sps.ptl.general_profile_idc, 2);
    assert_eq!(sps.bit_depth_luma_minus8, 2);
    let described = sps
        .vui_parameters
        .and_then(|vui| vui.video_signal_type)
        .and_then(|signal| signal.color_description)
        .expect("the SPS VUI describes the color");
    assert_eq!(
        (
            described.color_primaries,
            described.transfer_characteristics,
            described.matrix_coeffs
        ),
        (9, 16, 9)
    );
    // Lossless, so the decoded samples are the conversion itself: BT.2020's
    // red weight of 0.2627 puts pure red at 64 + 0.2627 * 876 = 294, where
    // BT.601's would put it at 327.
    let decoded = decode_mp4(&mp4, c.coded_dimensions, 1);
    assert!(
        decoded[0][0].iter().all(|&y| y == 294),
        "{:?}",
        &decoded[0][0][..4]
    );
}
