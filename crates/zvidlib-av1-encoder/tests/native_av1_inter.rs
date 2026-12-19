//! Inter-coded AV1 output (a key frame every few frames and inter frames
//! predicted from the previous frame between them) round-trips through the
//! native decoder and decodes through dav1d, where ffmpeg has it, in color and
//! monochrome, both from the start and from each key frame, raw and through
//! MP4 and WebM. On moving content it is smaller than the all-key-frame
//! stream at the same quantizer.

#![cfg(not(target_arch = "wasm32"))]

use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};
use std::{future::Future, io::Write, pin::pin};
use zvidlib_av1_decoder::native_av1_video_decoder_factory;
use zvidlib_av1_encoder::native_av1_video_encoder_factory;
use zvidlib_container::WebmMuxer;
use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions, Track, WebmDemuxer, WebmDemuxerOptions};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    CancellationToken, Codec, CodecProfile, ColorRange, CpuFrameSource, EncodedSample,
    EncodedVideoSample, FrameIndex, FrameSource, HardwarePreference, Limits, Orientation,
    PixelFormat, Plane, SampleDependency, VideoDecoderConfig, VideoDecoderFactory, VideoDimensions,
    VideoEncoderConfig, VideoEncoderFactory, VideoFrame,
};

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
    }
}

/// A smooth texture with a few hard edges, sampled at `(x, y)` in a plane that
/// pans by `(3, 1)` samples per frame, while a bright square moves the other
/// way faster, so frames differ by real motion rather than by noise.
fn texture(x: i32, y: i32, index: i32, seed: i32) -> u8 {
    let (u, v) = (x + 3 * index, y + index);
    let wave = ((u * 7 + v * 3 + seed * 11).rem_euclid(97) - 48).abs() * 2;
    let stripes = if (u / 6 + v / 9).rem_euclid(3) == 0 {
        50
    } else {
        0
    };
    let (sx, sy) = (x - 30 + 4 * index, y - 6 + 2 * index);
    let square = if (0..10).contains(&sx.rem_euclid(48)) && (0..10).contains(&sy.rem_euclid(40)) {
        110
    } else {
        0
    };
    (30 + wave + stripes + square).min(255) as u8
}

/// The `Yuv420p8` planes of frame `index`.
fn yuv_planes(width: u32, height: u32, index: u32) -> [Vec<u8>; 3] {
    let plane = |w: u32, h: u32, scale: i32, seed: i32| -> Vec<u8> {
        (0..h as i32)
            .flat_map(|y| {
                (0..w as i32).map(move |x| texture(x * scale, y * scale, index as i32, seed))
            })
            .collect()
    };
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    [
        plane(width, height, 1, 0),
        plane(cw, ch, 2, 5),
        plane(cw, ch, 2, 9),
    ]
}

fn rgba_pixels(width: u32, height: u32, index: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let i = index as i32;
            pixels.extend_from_slice(&[
                texture(x, y, i, 0),
                texture(x, y, i, 3),
                texture(x + 5, y, i, 7),
                255,
            ]);
        }
    }
    pixels
}

fn frame(dimensions: VideoDimensions, format: PixelFormat, index: u32) -> VideoFrame {
    let (width, height) = (dimensions.width, dimensions.height);
    let planes = match format {
        PixelFormat::Gray8 => vec![Plane {
            data: yuv_planes(width, height, index)[0].clone(),
            stride: width as usize,
        }],
        PixelFormat::Yuv420p8 => {
            let [y, u, v] = yuv_planes(width, height, index);
            let chroma = width.div_ceil(2) as usize;
            vec![
                Plane {
                    data: y,
                    stride: width as usize,
                },
                Plane {
                    data: u,
                    stride: chroma,
                },
                Plane {
                    data: v,
                    stride: chroma,
                },
            ]
        }
        PixelFormat::Rgba8 => vec![Plane {
            data: rgba_pixels(width, height, index),
            stride: width as usize * 4,
        }],
        _ => unreachable!("not a test format"),
    };
    VideoFrame::new(
        dimensions,
        format,
        ColorRange::Full,
        planes,
        &Limits::default(),
    )
    .unwrap()
}

/// The configuration for `base_q_idx` with a key frame every `interval`
/// frames, in the three-byte layout.
fn configuration(
    dimensions: VideoDimensions,
    format: PixelFormat,
    base_q_idx: u8,
    interval: u16,
) -> VideoEncoderConfig {
    let [high, low] = interval.to_be_bytes();
    VideoEncoderConfig {
        codec: Codec::Av1,
        profile: CodecProfile::Av1Main,
        coded_dimensions: dimensions,
        input_format: format,
        color_range: ColorRange::Full,
        hardware: HardwarePreference::Avoid,
        timescale: 30,
        frame_duration: 1,
        configuration: vec![base_q_idx, high, low],
        color_description: None,
    }
}

fn encode(
    dimensions: VideoDimensions,
    format: PixelFormat,
    base_q_idx: u8,
    interval: u16,
    frames: u32,
) -> (Mp4TrackConfig, Vec<EncodedSample>) {
    let limits = Limits::default();
    let mut encoder = native_av1_video_encoder_factory()
        .create(
            &configuration(dimensions, format, base_q_idx, interval),
            &limits,
        )
        .unwrap();
    let mut samples = Vec::new();
    for index in 0..frames {
        let frame = frame(dimensions, format, index);
        samples.extend(
            block_on(encoder.encode(
                FrameIndex(u64::from(index)),
                FrameSource::Cpu(CpuFrameSource {
                    frame: &frame,
                    orientation: Orientation::TopLeft,
                }),
            ))
            .unwrap(),
        );
    }
    samples.extend(block_on(encoder.finish()).unwrap());
    assert_eq!(samples.len(), frames as usize);
    let track = Mp4TrackConfig {
        encoder: encoder.config().clone(),
        format: Mp4TrackFormat::Video(dimensions),
    };
    (track, samples)
}

/// Decodes temporal units with the native decoder into tightly packed RGBA.
fn decode_native(dimensions: VideoDimensions, av1c: &[u8], units: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let limits = Limits::default();
    let mut decoder = native_av1_video_decoder_factory()
        .create(
            &VideoDecoderConfig {
                codec: Codec::Av1,
                profile: CodecProfile::Av1Main,
                coded_dimensions: dimensions,
                output_format: PixelFormat::Rgba8,
                color_range: ColorRange::Full,
                hardware: HardwarePreference::Avoid,
                configuration: av1c.to_vec(),
            },
            &limits,
        )
        .unwrap();
    let cancellation = CancellationToken::new();
    let mut decoded = Vec::new();
    for (index, data) in units.iter().enumerate() {
        let sample = EncodedVideoSample {
            presentation_index: FrameIndex(index as u64),
            random_access: index == 0,
            data: data.clone(),
        };
        decoded.extend(decoder.submit(&sample, &cancellation).unwrap());
    }
    decoded.extend(decoder.drain(&cancellation).unwrap());
    decoded.sort_by_key(|frame| frame.presentation_index.0);
    assert_eq!(decoded.len(), units.len());
    let row_bytes = dimensions.width as usize * 4;
    decoded
        .into_iter()
        .map(|decoded| {
            let plane = &decoded.frame.planes[0];
            (0..dimensions.height as usize)
                .flat_map(|row| &plane.data[row * plane.stride..row * plane.stride + row_bytes])
                .copied()
                .collect()
        })
        .collect()
}

fn psnr(source: &[u8], decoded: &[u8], keep: impl Fn(usize) -> bool) -> f64 {
    assert_eq!(source.len(), decoded.len());
    let (mut squared, mut count) = (0.0, 0usize);
    for (index, (&a, &b)) in source.iter().zip(decoded).enumerate() {
        if keep(index) {
            squared += (f64::from(a) - f64::from(b)).powi(2);
            count += 1;
        }
    }
    if squared == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255.0 * 255.0 / (squared / count as f64)).log10()
}

/// The expected decode of every frame as RGBA. A `Gray8` source decodes to
/// `(y, y, y, 255)`. An RGB source is first converted to 4:2:0, which loses
/// detail the codec never sees, so its reference is the native decode of the
/// lossless all-key-frame stream: what the codec is measured against is then
/// its own input, and a lossless inter stream must match it exactly.
fn expected_rgba(dimensions: VideoDimensions, format: PixelFormat, frames: u32) -> Vec<Vec<u8>> {
    let (width, height) = (dimensions.width, dimensions.height);
    match format {
        PixelFormat::Gray8 => (0..frames)
            .map(|index| {
                yuv_planes(width, height, index)[0]
                    .iter()
                    .flat_map(|&y| [y, y, y, 255])
                    .collect()
            })
            .collect(),
        PixelFormat::Rgba8 => {
            let (track, samples) = encode(dimensions, format, 0, 1, frames);
            decode_native(dimensions, &track.encoder.decoder_config, &units(&samples))
        }
        _ => unreachable!(),
    }
}

const FRAMES: u32 = 7;
const INTERVAL: u16 = 3;

fn units(samples: &[EncodedSample]) -> Vec<Vec<u8>> {
    samples.iter().map(|sample| sample.data.clone()).collect()
}

#[test]
fn inter_samples_are_dependent_between_key_frames() {
    let dimensions = VideoDimensions::new(24, 16, &Limits::default()).unwrap();
    let (_, samples) = encode(dimensions, PixelFormat::Gray8, 60, INTERVAL, FRAMES);
    for (index, sample) in samples.iter().enumerate() {
        let key = index % usize::from(INTERVAL) == 0;
        assert_eq!(sample.is_sync, key, "frame {index}");
        let dependency = if key {
            SampleDependency::INDEPENDENT
        } else {
            SampleDependency::DEPENDENT
        };
        assert_eq!(sample.dependency, dependency, "frame {index}");
        // Every key temporal unit starts with a sequence header OBU (type 1);
        // an inter one is a lone frame OBU (type 6).
        assert_eq!(
            sample.data[0] >> 3,
            if key { 1 } else { 6 },
            "frame {index}"
        );
    }
}

#[test]
fn inter_frames_round_trip_through_the_native_decoder() {
    let limits = Limits::default();
    for (width, height) in [(37_u32, 21_u32), (72, 40)] {
        let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
        for format in [PixelFormat::Gray8, PixelFormat::Rgba8] {
            let expected = expected_rgba(dimensions, format, FRAMES);
            // The RGB floors are lower because they also count the chroma
            // planes' error, converted back to RGB.
            let floors = if format == PixelFormat::Gray8 {
                [(0_u8, f64::INFINITY), (60, 38.0), (160, 27.0)]
            } else {
                [(0_u8, f64::INFINITY), (60, 34.0), (160, 20.0)]
            };
            for (base_q_idx, floor) in floors {
                let (track, samples) = encode(dimensions, format, base_q_idx, INTERVAL, FRAMES);
                let all = units(&samples);
                let av1c = &track.encoder.decoder_config;
                let sequential = decode_native(dimensions, av1c, &all);
                for (index, decoded) in sequential.iter().enumerate() {
                    let psnr = psnr(&expected[index], decoded, |i| i % 4 != 3);
                    assert!(
                        psnr >= floor,
                        "{width}x{height} {format:?} q{base_q_idx} frame {index}: {psnr:.2} dB \
                         is below {floor} dB"
                    );
                }
                // Seeking: decoding from each key frame on reproduces the
                // sequential decode exactly.
                for start in (0..FRAMES as usize).step_by(usize::from(INTERVAL)) {
                    let seeked = decode_native(dimensions, av1c, &all[start..]);
                    assert!(
                        seeked == sequential[start..],
                        "{width}x{height} {format:?} q{base_q_idx}: decoding from key frame \
                         {start} differs from the sequential decode"
                    );
                }
            }
        }
    }
}

#[test]
fn inter_frames_are_smaller_than_key_frames_on_moving_content() {
    let dimensions = VideoDimensions::new(96, 64, &Limits::default()).unwrap();
    for format in [PixelFormat::Gray8, PixelFormat::Yuv420p8] {
        for base_q_idx in [0_u8, 60, 160] {
            let size = |interval| -> usize {
                let (_, samples) = encode(dimensions, format, base_q_idx, interval, 6);
                samples.iter().map(|sample| sample.data.len()).sum()
            };
            let (intra, inter) = (size(1), size(6));
            assert!(
                inter * 10 < intra * 8,
                "{format:?} q{base_q_idx}: the inter stream ({inter} bytes) is not at least 20% \
                 smaller than the all-key-frame stream ({intra} bytes)"
            );
        }
    }
}

fn ffmpeg_has_dav1d() -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-decoders"])
        .output()
        .is_ok_and(|output| {
            String::from_utf8_lossy(&output.stdout)
                .split_whitespace()
                .any(|word| word == "libdav1d")
        })
}

fn dav1d(input: &str, stdin: &[u8], format: &[&str], pix_fmt: &str) -> Vec<u8> {
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-c:v", "libdav1d"])
        .args(format)
        .args(["-i", input, "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(stdin).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "dav1d could not decode the stream: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn ivf(dimensions: VideoDimensions, units: &[Vec<u8>]) -> Vec<u8> {
    let mut output = Vec::new();
    output.extend_from_slice(b"DKIF");
    output.extend_from_slice(&0_u16.to_le_bytes());
    output.extend_from_slice(&32_u16.to_le_bytes());
    output.extend_from_slice(b"AV01");
    output.extend_from_slice(&(dimensions.width as u16).to_le_bytes());
    output.extend_from_slice(&(dimensions.height as u16).to_le_bytes());
    output.extend_from_slice(&30_u32.to_le_bytes());
    output.extend_from_slice(&1_u32.to_le_bytes());
    output.extend_from_slice(&(units.len() as u32).to_le_bytes());
    output.extend_from_slice(&0_u32.to_le_bytes());
    for (index, unit) in units.iter().enumerate() {
        output.extend_from_slice(&(unit.len() as u32).to_le_bytes());
        output.extend_from_slice(&(index as u64).to_le_bytes());
        output.extend_from_slice(unit);
    }
    output
}

#[test]
fn inter_frames_decode_through_dav1d() {
    if !ffmpeg_has_dav1d() {
        eprintln!("skipping the dav1d decode because ffmpeg has no libdav1d decoder");
        return;
    }
    let limits = Limits::default();
    for (width, height) in [(37_u32, 21_u32), (72, 40)] {
        let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
        let luma = (width * height) as usize;
        for format in [PixelFormat::Gray8, PixelFormat::Yuv420p8] {
            let (pix_fmt, frame_bytes) = if format == PixelFormat::Gray8 {
                ("gray", luma)
            } else {
                (
                    "yuv420p",
                    luma + 2 * (width.div_ceil(2) * height.div_ceil(2)) as usize,
                )
            };
            for base_q_idx in [0_u8, 60, 160] {
                let (track, samples) = encode(dimensions, format, base_q_idx, INTERVAL, FRAMES);
                let all = units(&samples);
                let sequential = dav1d("-", &ivf(dimensions, &all), &["-f", "ivf"], pix_fmt);
                assert_eq!(sequential.len(), frame_bytes * FRAMES as usize);
                for index in 0..FRAMES {
                    let source = yuv_planes(width, height, index).concat();
                    let source = &source[..frame_bytes];
                    let decoded = &sequential[index as usize * frame_bytes..][..frame_bytes];
                    if base_q_idx == 0 {
                        assert!(
                            source == decoded,
                            "{width}x{height} {format:?} lossless frame {index} did not \
                             round-trip exactly"
                        );
                        continue;
                    }
                    let floor = if base_q_idx == 60 { 30.0 } else { 23.0 };
                    let psnr = psnr(source, decoded, |_| true);
                    assert!(
                        psnr >= floor,
                        "{width}x{height} {format:?} q{base_q_idx} frame {index}: {psnr:.2} dB \
                         is below {floor} dB"
                    );
                }
                if format == PixelFormat::Gray8 {
                    // Both decoders implement the same decoding process, so
                    // they agree on every sample.
                    let native = decode_native(dimensions, &track.encoder.decoder_config, &all);
                    for (index, native) in native.iter().enumerate() {
                        let luma_samples: Vec<u8> = native.chunks_exact(4).map(|p| p[0]).collect();
                        assert!(
                            luma_samples == sequential[index * frame_bytes..][..frame_bytes],
                            "{width}x{height} q{base_q_idx} frame {index}: the native decoder and \
                             dav1d disagree"
                        );
                    }
                }
                for start in (usize::from(INTERVAL)..FRAMES as usize).step_by(usize::from(INTERVAL))
                {
                    let seeked = dav1d(
                        "-",
                        &ivf(dimensions, &all[start..]),
                        &["-f", "ivf"],
                        pix_fmt,
                    );
                    assert!(
                        seeked == sequential[start * frame_bytes..],
                        "{width}x{height} {format:?} q{base_q_idx}: dav1d decoding from key \
                         frame {start} differs from the sequential decode"
                    );
                }
            }
        }
    }
}

const WIDTH: u32 = 72;
const HEIGHT: u32 = 40;
const CONTAINER_Q: u8 = 60;
const CONTAINER_FLOOR: f64 = 30.0;
/// dav1d converts to RGB with its own rounding, so its decode is measured
/// against the RGB source, through the 4:2:0 conversion loss as well.
const DAV1D_RGB_FLOOR: f64 = 24.0;

fn mux_mp4(track: Mp4TrackConfig, samples: Vec<EncodedSample>) -> Vec<u8> {
    let mut muxer = block_on(Mp4Muxer::new(MemorySink::new(), vec![track], 64)).unwrap();
    for sample in samples {
        block_on(muxer.write_sample(0, sample)).unwrap();
    }
    block_on(muxer.finish()).unwrap().into_inner()
}

fn mux_webm(track: Mp4TrackConfig, samples: Vec<EncodedSample>) -> Vec<u8> {
    let mut muxer = block_on(WebmMuxer::new(MemorySink::new(), vec![track], 64)).unwrap();
    for sample in samples {
        block_on(muxer.write_sample(0, sample)).unwrap();
    }
    block_on(muxer.finish()).unwrap().into_inner()
}

/// Checks the demuxed track's sync samples are exactly the key frames, then
/// decodes it with the native decoder from the start and from every sync
/// sample.
fn check_demuxed(bytes: &[u8], track: &Track, container: &str) {
    assert_eq!(track.codec, Codec::Av1);
    assert_eq!(track.samples.len(), FRAMES as usize);
    let units: Vec<Vec<u8>> = track
        .samples
        .iter()
        .map(|sample| {
            let start = sample.offset as usize;
            bytes[start..start + sample.size as usize].to_vec()
        })
        .collect();
    let sync: Vec<usize> = (0..units.len())
        .filter(|&index| track.samples[index].is_sync)
        .collect();
    let expected: Vec<usize> = (0..FRAMES as usize)
        .step_by(usize::from(INTERVAL))
        .collect();
    assert_eq!(sync, expected, "{container} sync samples");
    let dimensions = VideoDimensions {
        width: WIDTH,
        height: HEIGHT,
    };
    let sequential = decode_native(dimensions, &track.decoder_config, &units);
    let expected = expected_rgba(dimensions, PixelFormat::Rgba8, FRAMES);
    for (index, decoded) in sequential.iter().enumerate() {
        let psnr = psnr(&expected[index], decoded, |i| i % 4 != 3);
        assert!(
            psnr >= CONTAINER_FLOOR,
            "{container} frame {index}: {psnr:.2} dB is below {CONTAINER_FLOOR} dB"
        );
    }
    for start in sync {
        let seeked = decode_native(dimensions, &track.decoder_config, &units[start..]);
        assert!(
            seeked == sequential[start..],
            "{container}: decoding from sync sample {start} differs"
        );
    }
}

/// Decodes a container file through dav1d and checks every frame against the
/// RGB source.
fn check_dav1d_file(bytes: &[u8], extension: &str) {
    if !ffmpeg_has_dav1d() {
        eprintln!("skipping the dav1d {extension} decode because ffmpeg has no libdav1d decoder");
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "zvidlib-av1-inter-{}.{extension}",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let decoded = dav1d(path.to_str().unwrap(), &[], &[], "rgb24");
    let _ = std::fs::remove_file(&path);
    let frame_bytes = (WIDTH * HEIGHT * 3) as usize;
    assert_eq!(decoded.len(), frame_bytes * FRAMES as usize, "{extension}");
    for index in 0..FRAMES {
        let source: Vec<u8> = rgba_pixels(WIDTH, HEIGHT, index)
            .chunks_exact(4)
            .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
            .collect();
        let frame = &decoded[index as usize * frame_bytes..][..frame_bytes];
        let psnr = psnr(&source, frame, |_| true);
        assert!(
            psnr >= DAV1D_RGB_FLOOR,
            "dav1d {extension} frame {index}: {psnr:.2} dB is below {DAV1D_RGB_FLOOR} dB"
        );
    }
}

#[test]
fn inter_mp4_round_trips_and_decodes_through_dav1d() {
    let dimensions = VideoDimensions::new(WIDTH, HEIGHT, &Limits::default()).unwrap();
    let (track, samples) = encode(
        dimensions,
        PixelFormat::Rgba8,
        CONTAINER_Q,
        INTERVAL,
        FRAMES,
    );
    let bytes = mux_mp4(track, samples);
    let demuxer = block_on(Mp4Demuxer::open(
        &MemorySource::new(bytes.clone()),
        Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    assert_eq!(demuxer.tracks.len(), 1);
    check_demuxed(&bytes, &demuxer.tracks[0], "MP4");
    check_dav1d_file(&bytes, "mp4");
}

#[test]
fn inter_webm_round_trips_and_decodes_through_dav1d() {
    let dimensions = VideoDimensions::new(WIDTH, HEIGHT, &Limits::default()).unwrap();
    let (track, samples) = encode(
        dimensions,
        PixelFormat::Rgba8,
        CONTAINER_Q,
        INTERVAL,
        FRAMES,
    );
    let bytes = mux_webm(track, samples);
    let demuxer = block_on(WebmDemuxer::open(
        &MemorySource::new(bytes.clone()),
        WebmDemuxerOptions::default(),
    ))
    .unwrap();
    assert_eq!(demuxer.tracks.len(), 1);
    check_demuxed(&bytes, &demuxer.tracks[0], "WebM");
    check_dav1d_file(&bytes, "webm");
}
