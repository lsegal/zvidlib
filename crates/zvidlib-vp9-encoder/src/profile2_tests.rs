//! VP9 profile 2 (10-bit 4:2:0) encoding (issue #958): the factory surface,
//! the stream's configuration record and color, and output that decodes to
//! the encoder's own reconstruction through the native decoder and libvpx.

use super::*;
use crate::{ColorDescription, CpuFrameSource, Plane};
use std::future::Future;
use std::io::Write;
use std::pin::pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};
use zvidlib_vp9_decoder::vp9_dec::Decoder;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
    }
}

fn configuration(width: u32, height: u32, input_format: PixelFormat) -> VideoEncoderConfig {
    VideoEncoderConfig {
        codec: Codec::Vp9,
        profile: CodecProfile::Vp9Profile2,
        coded_dimensions: VideoDimensions { width, height },
        input_format,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        timescale: 30_000,
        frame_duration: 1_001,
        configuration: Vec::new(),
        color_description: None,
    }
}

/// A textured scene in the full 10-bit range that pans four samples a frame
/// under a square moving two, with detail in the two bits 8-bit video lacks.
fn moving_frame(width: u32, height: u32, index: u32) -> VideoFrame {
    let (width, height) = (width as usize, height as usize);
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    let shift = index as usize * 4;
    let mut luma = Vec::with_capacity(width * height * 2);
    for y in 0..height {
        for x in 0..width {
            let u = x + shift;
            let texture = ((u * 7) ^ (y * 13)) & 0xff;
            let mut value = 100 + (u * 600 / (width + 30)) + texture;
            let square = 10 + index as usize * 2;
            if (square..square + 12).contains(&x) && (8..20).contains(&y) {
                value = 1000 - ((x + y) & 7) * 13;
            }
            luma.extend_from_slice(&(value.min(1023) as u16).to_le_bytes());
        }
    }
    let chroma = |sample: &dyn Fn(usize, usize) -> usize| {
        let mut plane = Vec::with_capacity(chroma_width * chroma_height * 2);
        for y in 0..chroma_height {
            for x in 0..chroma_width {
                plane.extend_from_slice(&(sample(x, y).min(1023) as u16).to_le_bytes());
            }
        }
        plane
    };
    let cb = chroma(&|x, _| 400 + (x + shift / 2) * 201 / (chroma_width + 30));
    let cr = chroma(&|_, y| 601 - y % 160);
    VideoFrame::new(
        VideoDimensions {
            width: width as u32,
            height: height as u32,
        },
        PixelFormat::Yuv420p10,
        ColorRange::Limited,
        vec![
            Plane {
                data: luma,
                stride: width * 2,
            },
            Plane {
                data: cb,
                stride: chroma_width * 2,
            },
            Plane {
                data: cr,
                stride: chroma_width * 2,
            },
        ],
        &Limits::default(),
    )
    .unwrap()
}

/// The visible `yuv420p10le` bytes of a picture.
fn visible(picture: &Picture<u16>, geometry: &Geometry) -> Vec<u8> {
    let mut bytes = Vec::new();
    for (plane, width, height) in [
        (0, geometry.width, geometry.height),
        (1, geometry.chroma_width(), geometry.chroma_height()),
        (2, geometry.chroma_width(), geometry.chroma_height()),
    ] {
        let stride = picture.strides[plane];
        for row in 0..height {
            for sample in &picture.planes[plane][row * stride..row * stride + width] {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
        }
    }
    bytes
}

/// Encodes `frames`, returning the samples and the visible bytes of each
/// reconstruction.
fn encode(
    config: &VideoEncoderConfig,
    frames: &[VideoFrame],
) -> (Vec<EncodedSample>, Vec<Vec<u8>>) {
    let mut encoder = NativeVp9Encoder::<u16>::new(config, &Limits::default()).unwrap();
    let mut samples = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        let source = FrameSource::Cpu(CpuFrameSource {
            frame,
            orientation: Orientation::TopLeft,
        });
        samples.extend(block_on(encoder.encode(FrameIndex(index as u64), source)).unwrap());
    }
    samples.extend(block_on(encoder.finish()).unwrap());
    assert_eq!(samples.len(), frames.len());
    let reconstructions = encoder
        .reconstructions
        .iter()
        .map(|picture| visible(picture, &encoder.geometry))
        .collect();
    (samples, reconstructions)
}

fn frames(width: u32, height: u32, count: u32) -> Vec<VideoFrame> {
    (0..count)
        .map(|index| moving_frame(width, height, index))
        .collect()
}

/// The visible bytes of a frame's planes, as [`visible`] lays them out.
fn source_bytes(frame: &VideoFrame) -> Vec<u8> {
    let width = frame.dimensions.width as usize;
    let height = frame.dimensions.height as usize;
    let mut bytes = Vec::new();
    for (plane, (plane_width, plane_height)) in frame.planes.iter().zip([
        (width, height),
        (width.div_ceil(2), height.div_ceil(2)),
        (width.div_ceil(2), height.div_ceil(2)),
    ]) {
        for row in 0..plane_height {
            bytes.extend_from_slice(&plane.data[row * plane.stride..][..plane_width * 2]);
        }
    }
    bytes
}

fn psnr_10(a: &[u8], b: &[u8]) -> f64 {
    let samples = |bytes: &[u8]| -> Vec<f64> {
        bytes
            .chunks_exact(2)
            .map(|pair| f64::from(u16::from_le_bytes([pair[0], pair[1]])))
            .collect()
    };
    let (a, b) = (samples(a), samples(b));
    let error = a.iter().zip(&b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / a.len() as f64;
    10.0 * (1023.0 * 1023.0 / error.max(1e-9)).log10()
}

/// Decodes `samples` with the native decoder, returning each picture's
/// planes as `yuv420p10le` bytes.
fn native_decode(samples: &[EncodedSample]) -> Vec<Vec<u8>> {
    let mut decoder = Decoder::new(Limits::default());
    samples
        .iter()
        .map(|sample| {
            let picture = decoder.decode_chunk(&sample.data).unwrap().unwrap();
            assert_eq!(picture.bit_depth, 10);
            picture.planes.concat()
        })
        .collect()
}

#[test]
fn the_factory_selects_profile_2_for_10_bit_input() {
    let factory = native_vp9_video_encoder_factory();
    for format in [
        PixelFormat::Yuv420p10,
        PixelFormat::Rgba8,
        PixelFormat::Bgra8,
    ] {
        assert_eq!(
            factory.capability(&configuration(17, 9, format)),
            CodecSupport::Supported {
                implementation: CodecImplementation::Software,
            },
            "{format:?}"
        );
    }
    let encoder = factory
        .create(
            &configuration(64, 48, PixelFormat::Yuv420p10),
            &Limits::default(),
        )
        .unwrap();
    assert_eq!(encoder.format().pixel_format, PixelFormat::Yuv420p10);
    assert_eq!(encoder.implementation(), CodecImplementation::Software);

    let invalid = |config: &VideoEncoderConfig| {
        matches!(
            factory.capability(config),
            CodecSupport::InvalidConfiguration { .. }
        ) && factory.create(config, &Limits::default()).is_err()
    };
    // Profile 2 is 10-bit only, and profile 0 8-bit only.
    for format in [
        PixelFormat::Yuv420p8,
        PixelFormat::Gray8,
        PixelFormat::Yuv420p12,
    ] {
        assert!(invalid(&configuration(64, 48, format)), "{format:?}");
    }
    let mut config = configuration(64, 48, PixelFormat::Yuv420p10);
    config.profile = CodecProfile::Vp9Profile0;
    assert!(invalid(&config));
    // RGB input converts to limited range only.
    let mut config = configuration(64, 48, PixelFormat::Rgba8);
    config.color_range = ColorRange::Full;
    assert!(invalid(&config));
    config.input_format = PixelFormat::Yuv420p10;
    assert!(!invalid(&config));
    // A matrix VP9 has no color space for, or RGB input has no conversion
    // with, is refused.
    let mut config = configuration(64, 48, PixelFormat::Yuv420p10);
    config.color_description = Some(ColorDescription {
        matrix_coefficients: 10,
        ..ColorDescription::HDR10
    });
    assert!(invalid(&config));
    let mut config = configuration(64, 48, PixelFormat::Rgba8);
    config.color_description = Some(ColorDescription {
        matrix_coefficients: 7,
        ..ColorDescription::BT709
    });
    assert!(invalid(&config));
    config.input_format = PixelFormat::Yuv420p10;
    assert!(!invalid(&config));
}

#[test]
fn the_vpcc_and_key_frames_declare_profile_2_at_10_bits() {
    let config = configuration(1920, 1080, PixelFormat::Yuv420p10);
    let encoder = NativeVp9Encoder::<u16>::new(&config, &Limits::default()).unwrap();
    let vpcc = &encoder.config().decoder_config;
    assert_eq!(
        &vpcc[..12],
        &[0, 0, 0, 20, b'v', b'p', b'c', b'C', 1, 0, 0, 0]
    );
    assert_eq!(vpcc[12], 2, "profile");
    assert_eq!(vpcc[13], 40, "level 4 for 1080p30");
    assert_eq!(vpcc[14], 0xa2, "10-bit, 4:2:0 co-located, limited range");
    assert_eq!(
        &vpcc[15..18],
        &[6, 6, 6],
        "BT.601, as the bitstream signals"
    );
    let derived = crate::derive_codec_string(Codec::Vp9, vpcc).unwrap();
    assert_eq!(derived.codec_string, "vp09.02.40.10");
    assert_eq!(derived.profile, CodecProfile::Vp9Profile2);

    // HDR10: the record carries the whole description, and the key frame
    // the BT.2020 color space its matrix names.
    let mut config = configuration(64, 48, PixelFormat::Yuv420p10);
    config.color_description = Some(ColorDescription::HDR10);
    let (samples, _) = encode(&config, &frames(64, 48, 2));
    let encoder = NativeVp9Encoder::<u16>::new(&config, &Limits::default()).unwrap();
    let vpcc = &encoder.config().decoder_config;
    assert_eq!(&vpcc[12..18], &[2, 10, 0xa2, 9, 16, 9]);
    let signaled = vpcc_from_key_frame(&samples[0].data, 10).unwrap();
    assert_eq!(&signaled[12..18], &[2, 10, 0xa2, 9, 14, 9]);
    assert_eq!(vpcc_from_key_frame(&samples[1].data, 10), None);
    let picture = Decoder::new(Limits::default())
        .decode_chunk(&samples[0].data)
        .unwrap()
        .unwrap();
    assert_eq!((picture.bit_depth, picture.color_space), (10, 5));
    assert!(!picture.full_range);

    // A full-range 10-bit stream says so in both.
    let mut config = configuration(32, 16, PixelFormat::Yuv420p10);
    config.color_range = ColorRange::Full;
    let mut frame = moving_frame(32, 16, 0);
    frame.color_range = ColorRange::Full;
    let (samples, _) = encode(&config, &[frame]);
    let encoder = NativeVp9Encoder::<u16>::new(&config, &Limits::default()).unwrap();
    assert_eq!(
        vpcc_from_key_frame(&samples[0].data, 10).unwrap(),
        encoder.config().decoder_config
    );
    assert_eq!(encoder.config().decoder_config[14], 0xa3);
}

/// The acceptance criterion: what the encoder reconstructs is what a decoder
/// decodes, key and inter frames alike, at every quantizer and frame size.
#[test]
fn profile_2_decodes_to_the_reconstruction_through_the_native_decoder() {
    for (width, height, base_q_idx, interval) in [
        (96, 64, 60, 4_u16),
        (67, 45, 160, 3),
        (130, 72, 20, 60),
        (32, 32, 240, 2),
    ] {
        let mut config = configuration(width, height, PixelFormat::Yuv420p10);
        config.configuration = [&[base_q_idx][..], &interval.to_be_bytes()].concat();
        let sources = frames(width, height, 6);
        let (samples, reconstructions) = encode(&config, &sources);
        assert!(samples[0].is_sync);
        assert!(samples.iter().skip(1).any(|sample| !sample.is_sync));
        assert_eq!(
            native_decode(&samples),
            reconstructions,
            "{width}x{height} at q {base_q_idx}"
        );
        // And it is a faithful 10-bit coding of the source.
        let quality = psnr_10(&reconstructions[5], &source_bytes(&sources[5]));
        let floor = match base_q_idx {
            0..=60 => 40.0,
            61..=160 => 30.0,
            _ => 22.0,
        };
        assert!(
            quality > floor,
            "{width}x{height} at q {base_q_idx}: {quality:.1} dB"
        );
    }
}

/// Error-resilient frames, the finest quantizer and full-swing edges reach
/// the extremes of the 10-bit coefficient range and the longest `CAT6`
/// tokens.
#[test]
fn profile_2_codes_extreme_10_bit_content_exactly() {
    let (width, height) = (64_usize, 64_usize);
    let frames: Vec<VideoFrame> = (0..3)
        .map(|index| {
            let sample = |x: usize, y: usize| -> u16 {
                if ((x + index * 3) / 5 + y / 7) % 2 == 0 {
                    0
                } else {
                    1023
                }
            };
            let plane = |w: usize, h: usize| {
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
            VideoFrame::new(
                VideoDimensions {
                    width: width as u32,
                    height: height as u32,
                },
                PixelFormat::Yuv420p10,
                ColorRange::Full,
                vec![plane(width, height), plane(32, 32), plane(32, 32)],
                &Limits::default(),
            )
            .unwrap()
        })
        .collect();
    let mut config = configuration(64, 64, PixelFormat::Yuv420p10);
    config.color_range = ColorRange::Full;
    config.configuration = vec![1, 0, 60, FLAG_ERROR_RESILIENT];
    let (samples, reconstructions) = encode(&config, &frames);
    assert_eq!(native_decode(&samples), reconstructions);
    assert!(psnr_10(&reconstructions[0], &source_bytes(&frames[0])) > 45.0);
}

#[test]
fn profile_2_converts_limited_range_rgb_to_10_bits() {
    let (width, height) = (19_u32, 11_u32);
    let rgba: Vec<u8> = (0..width * height)
        .flat_map(|index| {
            let (x, y) = (index % width, index / width);
            [(x * 13) as u8, (y * 23) as u8, ((x + y) * 9) as u8, 255]
        })
        .collect();
    let bgra: Vec<u8> = rgba
        .chunks_exact(4)
        .flat_map(|pixel| [pixel[2], pixel[1], pixel[0], pixel[3]])
        .collect();
    let frame = |format, data: Vec<u8>| {
        VideoFrame::new(
            VideoDimensions { width, height },
            format,
            ColorRange::Limited,
            vec![Plane {
                data,
                stride: width as usize * 4,
            }],
            &Limits::default(),
        )
        .unwrap()
    };
    let geometry = Geometry::new(width as usize, height as usize);
    let rgba = frame(PixelFormat::Rgba8, rgba);
    let picture = source_picture_10(&geometry, &rgba, Orientation::TopLeft, None).unwrap();
    let bgra_picture = source_picture_10(
        &geometry,
        &frame(PixelFormat::Bgra8, bgra),
        Orientation::TopLeft,
        None,
    )
    .unwrap();
    assert_eq!(picture.planes, bgra_picture.planes);
    // The 8-bit BT.601 conversion's codes, two bits finer.
    let eight = source_picture(&geometry, &rgba, Orientation::TopLeft).unwrap();
    for plane in 0..3 {
        for (&ten, &eight) in picture.planes[plane].iter().zip(&eight.planes[plane]) {
            assert!(
                (i32::from(ten) - i32::from(eight) * 4).abs() <= 4,
                "plane {plane}: {ten} against {eight}"
            );
        }
    }
    // Black and white land on the 10-bit studio-swing extremes, with chroma
    // centered, whatever the matrix.
    for weights in [None, Some((0.2126, 0.0722)), Some((0.2627, 0.0593))] {
        for (value, luma) in [(0_u8, 64), (255, 940)] {
            let gray = frame(
                PixelFormat::Rgba8,
                vec![value; (width * height * 4) as usize],
            );
            let picture =
                source_picture_10(&geometry, &gray, Orientation::TopLeft, weights).unwrap();
            assert!(picture.planes[0].iter().all(|&sample| sample == luma));
            assert!(
                picture.planes[1..]
                    .iter()
                    .flatten()
                    .all(|&sample| sample == 512)
            );
        }
    }

    // RGB input encodes, and decodes to the reconstruction.
    let config = configuration(width, height, PixelFormat::Rgba8);
    let (samples, reconstructions) = encode(&config, &[rgba.clone(), rgba]);
    assert_eq!(native_decode(&samples), reconstructions);
}

/// libvpx, through ffmpeg's `libvpx-vp9` decoder, decodes a profile 2 encode
/// to the encoder's reconstruction, frame for frame. Skipped where ffmpeg has
/// no libvpx.
#[test]
fn libvpx_decodes_profile_2_to_the_reconstruction() {
    let has_libvpx = Command::new("ffmpeg")
        .args(["-hide_banner", "-decoders"])
        .output()
        .is_ok_and(|output| {
            String::from_utf8_lossy(&output.stdout)
                .split_whitespace()
                .any(|word| word == "libvpx-vp9")
        });
    if !has_libvpx {
        eprintln!("skipping the libvpx decode because ffmpeg has no libvpx-vp9 decoder");
        return;
    }
    let (width, height) = (98_u32, 66_u32);
    let mut config = configuration(width, height, PixelFormat::Yuv420p10);
    config.configuration = vec![90, 0, 4];
    config.color_description = Some(ColorDescription::HDR10);
    let (samples, reconstructions) = encode(&config, &frames(width, height, 9));
    let mut ivf = Vec::new();
    ivf.extend_from_slice(b"DKIF");
    ivf.extend_from_slice(&0_u16.to_le_bytes());
    ivf.extend_from_slice(&32_u16.to_le_bytes());
    ivf.extend_from_slice(b"VP90");
    ivf.extend_from_slice(&(width as u16).to_le_bytes());
    ivf.extend_from_slice(&(height as u16).to_le_bytes());
    ivf.extend_from_slice(&30_u32.to_le_bytes());
    ivf.extend_from_slice(&1_u32.to_le_bytes());
    ivf.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    ivf.extend_from_slice(&0_u32.to_le_bytes());
    for (index, sample) in samples.iter().enumerate() {
        ivf.extend_from_slice(&(sample.data.len() as u32).to_le_bytes());
        ivf.extend_from_slice(&(index as u64).to_le_bytes());
        ivf.extend_from_slice(&sample.data);
    }
    let mut child = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-c:v",
            "libvpx-vp9",
            "-f",
            "ivf",
            "-i",
            "pipe:0",
        ])
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p10le", "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&ivf));
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap().unwrap();
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "libvpx could not decode the profile 2 stream: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, reconstructions.concat());
}

/// The 8-bit frame closest to a 10-bit one.
fn to_8_bit(frame: &VideoFrame) -> VideoFrame {
    let planes = frame
        .planes
        .iter()
        .map(|plane| Plane {
            data: plane
                .data
                .chunks_exact(2)
                .map(|pair| ((u16::from_le_bytes([pair[0], pair[1]]) + 2) >> 2).min(255) as u8)
                .collect(),
            stride: plane.stride / 2,
        })
        .collect();
    VideoFrame::new(
        frame.dimensions,
        PixelFormat::Yuv420p8,
        frame.color_range,
        planes,
        &Limits::default(),
    )
    .unwrap()
}

/// The same content and quantizer code to about the same size and quality
/// at either bit depth: the 10-bit quantizer steps, lambda and loop filter
/// guess are on the 10-bit scale throughout.
#[test]
fn profile_2_trades_rate_for_distortion_as_profile_0_does() {
    let (width, height) = (96, 64);
    let ten = frames(width, height, 6);
    let eight: Vec<VideoFrame> = ten.iter().map(to_8_bit).collect();
    for base_q_idx in [60, 120, 160, 240] {
        let mut config = configuration(width, height, PixelFormat::Yuv420p10);
        config.configuration = vec![base_q_idx];
        let (samples, reconstructions) = encode(&config, &ten);
        let ten_bytes: usize = samples.iter().map(|sample| sample.data.len()).sum();
        let ten_quality = psnr_10(&reconstructions[5], &source_bytes(&ten[5]));

        config.profile = CodecProfile::Vp9Profile0;
        config.input_format = PixelFormat::Yuv420p8;
        let mut encoder = NativeVp9Encoder::<u8>::new(&config, &Limits::default()).unwrap();
        let mut samples = Vec::new();
        for (index, frame) in eight.iter().enumerate() {
            let source = FrameSource::Cpu(CpuFrameSource {
                frame,
                orientation: Orientation::TopLeft,
            });
            samples.extend(block_on(encoder.encode(FrameIndex(index as u64), source)).unwrap());
        }
        samples.extend(block_on(encoder.finish()).unwrap());
        let eight_bytes: usize = samples.iter().map(|sample| sample.data.len()).sum();
        let reconstruction = &encoder.reconstructions[5];
        let source = &eight[5];
        let (mut error, mut count) = (0.0, 0.0);
        for plane in 0..3 {
            let (plane_width, plane_height) = if plane == 0 {
                (width as usize, height as usize)
            } else {
                (width as usize / 2, height as usize / 2)
            };
            for y in 0..plane_height {
                for x in 0..plane_width {
                    let a = reconstruction.planes[plane][y * reconstruction.strides[plane] + x];
                    let b = source.planes[plane].data[y * source.planes[plane].stride + x];
                    error += (f64::from(a) - f64::from(b)).powi(2);
                    count += 1.0;
                }
            }
        }
        let eight_quality = 10.0 * (255.0_f64 * 255.0 / (error / count)).log10();
        assert!(
            ten_quality > eight_quality - 0.5 && (ten_bytes as f64) < eight_bytes as f64 * 1.1,
            "q {base_q_idx}: 10-bit {ten_quality:.2} dB in {ten_bytes} bytes, 8-bit \
             {eight_quality:.2} dB in {eight_bytes}"
        );
    }
}

/// A hardware encoder that takes 10-bit input but codes an 8-bit stream, or
/// the reverse, is refused, so `Prefer` falls back to the software encoder.
#[test]
fn hardware_streams_must_code_the_profile_asked_for() {
    let declared = |profile, bit_depth| EncoderConfig {
        codec: Codec::Vp9,
        timescale: 30,
        decoder_config: vpcc_box_with(10, profile, bit_depth, false, (1, 1, 1)),
    };
    let ten = configuration(64, 48, PixelFormat::Yuv420p10);
    let mut eight = ten.clone();
    eight.profile = CodecProfile::Vp9Profile0;
    assert!(hardware_profile_matches(&ten, &declared(2, 10)).is_ok());
    assert!(hardware_profile_matches(&eight, &declared(0, 8)).is_ok());
    for (config, profile, bit_depth) in [(&ten, 0, 8), (&ten, 2, 12), (&eight, 2, 10)] {
        let error = hardware_profile_matches(config, &declared(profile, bit_depth)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }
    let empty = EncoderConfig {
        decoder_config: Vec::new(),
        ..declared(2, 10)
    };
    assert!(hardware_profile_matches(&ten, &empty).is_err());
}

/// `Prefer` and `Require` take a hardware profile 2 encoder only where the
/// host has one, as for profile 0, and a description no hardware encoder
/// signals leaves `Prefer` to the software encoder.
#[test]
fn the_hardware_preference_selects_profile_2_hardware_only_where_the_host_has_it() {
    let factory = native_vp9_video_encoder_factory();
    let software = CodecSupport::Supported {
        implementation: CodecImplementation::Software,
    };
    // `Yuv420p10` is the input every platform's profile 2 encoder takes.
    let mut config = configuration(64, 48, PixelFormat::Yuv420p10);
    config.hardware = HardwarePreference::Require;
    let required = factory.capability(&config);
    if required == CodecSupport::HardwareUnavailable {
        let error = factory.create(&config, &Limits::default()).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
        config.hardware = HardwarePreference::Prefer;
        assert_eq!(factory.capability(&config), software);
    }
    for preference in [HardwarePreference::Avoid, HardwarePreference::Prefer] {
        config.hardware = preference;
        let encoder = factory.create(&config, &Limits::default()).unwrap();
        assert_eq!(&encoder.config().decoder_config[12..15], &[2, 10, 0xa2]);
    }
    config.color_description = Some(ColorDescription::HDR10);
    config.hardware = HardwarePreference::Prefer;
    assert_eq!(factory.capability(&config), software);
    let encoder = factory.create(&config, &Limits::default()).unwrap();
    assert_eq!(encoder.implementation(), CodecImplementation::Software);
}
