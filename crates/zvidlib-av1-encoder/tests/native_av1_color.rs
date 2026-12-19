//! Color (4:2:0) AV1 output from `Yuv420p8`, `Rgba8` and `Bgra8` input
//! round-trips through the native decoder, through MP4 and WebM, and decodes
//! through dav1d, where ffmpeg has it, within asserted distortion bounds.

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
    PixelFormat, Plane, VideoDecoderConfig, VideoDecoderFactory, VideoDimensions,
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

/// A smooth, colorful RGBA test card that moves with `index`: hue gradients
/// plus a hard-edged block, so both low and high frequencies reach every
/// plane. The block's edges stay on even coordinates, where 4:2:0 chroma
/// subsampling can represent them, so the bounds below measure the codec
/// rather than the subsampling.
fn rgba_card(width: u32, height: u32, index: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let inside = (x + index * 4) % 24 < 10 && (y + index * 2) % 16 < 8;
            let (r, g, b) = if inside {
                (230, 40, 60)
            } else {
                // A triangle wave, so blue ramps up and down without a cliff.
                let phase = (x + y + index * 6) % 64;
                let blue = if phase < 32 { phase } else { 63 - phase } * 8;
                (
                    (x * 255 / width.max(1)) as u8,
                    (y * 255 / height.max(1)) as u8,
                    blue as u8,
                )
            };
            pixels.extend_from_slice(&[r, g, b, 255]);
        }
    }
    pixels
}

/// A 4:2:0 test card: luma ramp with a block, and chroma gradients.
fn yuv_card(width: u32, height: u32, index: u32) -> [Vec<u8>; 3] {
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    let luma = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                if (x + index * 2) % 20 < 8 && y % 12 < 6 {
                    220
                } else {
                    (16 + (x * 3 + y * 2 + index * 5) % 200) as u8
                }
            })
        })
        .collect();
    let u = (0..ch)
        .flat_map(|y| (0..cw).map(move |x| (40 + (x * 7 + index * 3) % 180) as u8 ^ (y as u8 & 1)))
        .collect();
    let v = (0..ch)
        .flat_map(|y| (0..cw).map(move |x| (200 - (y * 9 + x + index) % 160) as u8))
        .collect();
    [luma, u, v]
}

fn frame(dimensions: VideoDimensions, format: PixelFormat, index: u32) -> VideoFrame {
    let (width, height) = (dimensions.width, dimensions.height);
    let planes = match format {
        PixelFormat::Yuv420p8 => {
            let [y, u, v] = yuv_card(width, height, index);
            vec![
                Plane {
                    data: y,
                    stride: width as usize,
                },
                Plane {
                    data: u,
                    stride: width.div_ceil(2) as usize,
                },
                Plane {
                    data: v,
                    stride: width.div_ceil(2) as usize,
                },
            ]
        }
        PixelFormat::Rgba8 | PixelFormat::Bgra8 => {
            let mut data = rgba_card(width, height, index);
            if format == PixelFormat::Bgra8 {
                for pixel in data.chunks_exact_mut(4) {
                    pixel.swap(0, 2);
                }
            }
            vec![Plane {
                data,
                stride: width as usize * 4,
            }]
        }
        _ => unreachable!("not a color format"),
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

fn configuration(
    dimensions: VideoDimensions,
    format: PixelFormat,
    base_q_idx: u8,
) -> VideoEncoderConfig {
    VideoEncoderConfig {
        codec: Codec::Av1,
        profile: CodecProfile::Av1Main,
        coded_dimensions: dimensions,
        input_format: format,
        color_range: ColorRange::Full,
        hardware: HardwarePreference::Avoid,
        timescale: 30,
        frame_duration: 1,
        configuration: if base_q_idx == 0 {
            Vec::new()
        } else {
            vec![base_q_idx]
        },
        color_description: None,
    }
}

/// Encodes `frames` frames, returning the encoder's declared `av1C` and the
/// samples.
fn encode(
    dimensions: VideoDimensions,
    format: PixelFormat,
    base_q_idx: u8,
    frames: u32,
) -> (Mp4TrackConfig, Vec<EncodedSample>) {
    let limits = Limits::default();
    let mut encoder = native_av1_video_encoder_factory()
        .create(&configuration(dimensions, format, base_q_idx), &limits)
        .unwrap();
    assert_eq!(encoder.format().pixel_format, format);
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

/// Decodes AV1 temporal units with the native decoder into tightly packed
/// RGBA frames.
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
            random_access: true,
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

/// PSNR in decibels of `decoded` against `source`, over the bytes `keep`
/// selects by index; identical inputs give infinity.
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

/// RGB PSNR of an RGBA (or BGRA) decode against the RGBA source card.
fn rgb_psnr(source: &[u8], decoded: &[u8]) -> f64 {
    psnr(source, decoded, |index| index % 4 != 3)
}

#[test]
fn rgb_input_round_trips_through_the_native_decoder() {
    let limits = Limits::default();
    // Odd dimensions exercise the chroma edge replication and the cropped
    // MI padding; 72x40 covers several superblocks of quantized partitions.
    for (width, height) in [(37_u32, 21_u32), (72, 40)] {
        let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
        for format in [PixelFormat::Rgba8, PixelFormat::Bgra8] {
            // Lossless coding leaves only the 4:2:0 conversion error, which a
            // smooth card keeps far above the quantized floor.
            for (base_q_idx, floor) in [(0_u8, 30.0), (40, 28.0), (160, 22.0)] {
                let (track, samples) = encode(dimensions, format, base_q_idx, 2);
                let units: Vec<Vec<u8>> = samples.into_iter().map(|s| s.data).collect();
                let decoded = decode_native(dimensions, &track.encoder.decoder_config, &units);
                for (index, decoded) in decoded.iter().enumerate() {
                    let source = rgba_card(width, height, index as u32);
                    let psnr = rgb_psnr(&source, decoded);
                    assert!(
                        psnr >= floor,
                        "{width}x{height} {format:?} q{base_q_idx} frame {index}: {psnr:.2} dB \
                         is below {floor} dB"
                    );
                }
            }
        }
    }
}

#[test]
fn the_av1c_and_sequence_header_describe_420_color() {
    let limits = Limits::default();
    let dimensions = VideoDimensions::new(16, 16, &limits).unwrap();
    let (track, _) = encode(dimensions, PixelFormat::Yuv420p8, 0, 1);
    let av1c = &track.encoder.decoder_config;
    assert_eq!(&av1c[4..8], b"av1C");
    // monochrome = 0, chroma_subsampling_x = chroma_subsampling_y = 1.
    assert_eq!(av1c[10] & 0x1c, 0x0c);
    let derived = zvidlib_container::derive_codec_string(Codec::Av1, av1c).unwrap();
    assert_eq!(derived.profile, CodecProfile::Av1Main);
    assert!(
        derived.codec_string.starts_with("av01.0."),
        "{}",
        derived.codec_string
    );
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

/// Decodes `input` (a file path, or `-` for IVF on standard input) through
/// dav1d into raw frames of `pix_fmt`.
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

/// The tightly packed Y, U and V planes of the 4:2:0 test card frame `index`.
fn yuv_bytes(width: u32, height: u32, index: u32) -> Vec<u8> {
    yuv_card(width, height, index).concat()
}

#[test]
fn yuv420_input_decodes_through_dav1d() {
    if !ffmpeg_has_dav1d() {
        eprintln!("skipping the dav1d decode because ffmpeg has no libdav1d decoder");
        return;
    }
    let limits = Limits::default();
    for (width, height) in [(37_u32, 21_u32), (72, 40)] {
        let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
        let luma = (width * height) as usize;
        let frame_bytes = luma + 2 * (width.div_ceil(2) * height.div_ceil(2)) as usize;
        for base_q_idx in [0_u8, 40, 160] {
            let (_, samples) = encode(dimensions, PixelFormat::Yuv420p8, base_q_idx, 2);
            let units: Vec<Vec<u8>> = samples.into_iter().map(|s| s.data).collect();
            let decoded = dav1d("-", &ivf(dimensions, &units), &["-f", "ivf"], "yuv420p");
            assert_eq!(decoded.len(), frame_bytes * 2);
            for index in 0..2_u32 {
                let source = yuv_bytes(width, height, index);
                let decoded = &decoded[index as usize * frame_bytes..][..frame_bytes];
                if base_q_idx == 0 {
                    // Lossless: every plane reproduces the input exactly.
                    assert!(
                        source == decoded,
                        "{width}x{height} lossless frame {index} did not round-trip exactly"
                    );
                    continue;
                }
                let floor = if base_q_idx == 40 { 30.0 } else { 22.0 };
                for (plane, range) in [
                    ("Y", 0..luma),
                    ("U", luma..luma + (frame_bytes - luma) / 2),
                    ("V", luma + (frame_bytes - luma) / 2..frame_bytes),
                ] {
                    let psnr = psnr(&source[range.clone()], &decoded[range], |_| true);
                    assert!(
                        psnr >= floor,
                        "{width}x{height} q{base_q_idx} frame {index} {plane}: {psnr:.2} dB \
                         is below {floor} dB"
                    );
                }
            }
        }
    }
}

const WIDTH: u32 = 72;
const HEIGHT: u32 = 40;
const FRAMES: u32 = 3;
const CONTAINER_Q: u8 = 60;
const CONTAINER_FLOOR: f64 = 26.0;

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

/// Demuxes the single AV1 track's samples and decodes them with the native
/// decoder from the container's own `av1C`.
fn decode_demuxed(bytes: &[u8], track: &Track) -> Vec<Vec<u8>> {
    assert_eq!(track.codec, Codec::Av1);
    assert_eq!(track.samples.len(), FRAMES as usize);
    assert!(track.samples.iter().all(|sample| sample.is_sync));
    let units: Vec<Vec<u8>> = track
        .samples
        .iter()
        .map(|sample| {
            let start = sample.offset as usize;
            bytes[start..start + sample.size as usize].to_vec()
        })
        .collect();
    let dimensions = VideoDimensions {
        width: WIDTH,
        height: HEIGHT,
    };
    decode_native(dimensions, &track.decoder_config, &units)
}

fn assert_card(decoded: &[Vec<u8>], container: &str) {
    for (index, decoded) in decoded.iter().enumerate() {
        let psnr = rgb_psnr(&rgba_card(WIDTH, HEIGHT, index as u32), decoded);
        assert!(
            psnr >= CONTAINER_FLOOR,
            "{container} frame {index}: {psnr:.2} dB is below {CONTAINER_FLOOR} dB"
        );
    }
}

/// Decodes a container file through dav1d and checks every frame against
/// the RGB source card.
fn assert_dav1d_file(bytes: &[u8], extension: &str) {
    let path = std::env::temp_dir().join(format!(
        "zvidlib-av1-color-{}.{extension}",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let decoded = dav1d(path.to_str().unwrap(), &[], &[], "rgb24");
    let _ = std::fs::remove_file(&path);
    let frame_bytes = (WIDTH * HEIGHT * 3) as usize;
    assert_eq!(decoded.len(), frame_bytes * FRAMES as usize, "{extension}");
    for index in 0..FRAMES {
        let source: Vec<u8> = rgba_card(WIDTH, HEIGHT, index)
            .chunks_exact(4)
            .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
            .collect();
        let frame = &decoded[index as usize * frame_bytes..][..frame_bytes];
        let psnr = psnr(&source, frame, |_| true);
        assert!(
            psnr >= CONTAINER_FLOOR,
            "dav1d {extension} frame {index}: {psnr:.2} dB is below {CONTAINER_FLOOR} dB"
        );
    }
}

#[test]
fn color_mp4_round_trips_and_decodes_through_dav1d() {
    let dimensions = VideoDimensions::new(WIDTH, HEIGHT, &Limits::default()).unwrap();
    let (track, samples) = encode(dimensions, PixelFormat::Rgba8, CONTAINER_Q, FRAMES);
    let av1c = track.encoder.decoder_config.clone();
    let bytes = mux_mp4(track, samples);
    let demuxer = block_on(Mp4Demuxer::open(
        &MemorySource::new(bytes.clone()),
        Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    assert_eq!(demuxer.tracks.len(), 1);
    assert_eq!(demuxer.tracks[0].decoder_config, av1c);
    assert_card(&decode_demuxed(&bytes, &demuxer.tracks[0]), "MP4");
    if ffmpeg_has_dav1d() {
        assert_dav1d_file(&bytes, "mp4");
    } else {
        eprintln!("skipping the dav1d MP4 decode because ffmpeg has no libdav1d decoder");
    }
}

#[test]
fn color_webm_round_trips_and_decodes_through_dav1d() {
    let dimensions = VideoDimensions::new(WIDTH, HEIGHT, &Limits::default()).unwrap();
    let (track, samples) = encode(dimensions, PixelFormat::Rgba8, CONTAINER_Q, FRAMES);
    let bytes = mux_webm(track, samples);
    let demuxer = block_on(WebmDemuxer::open(
        &MemorySource::new(bytes.clone()),
        WebmDemuxerOptions::default(),
    ))
    .unwrap();
    assert_eq!(demuxer.tracks.len(), 1);
    assert_card(&decode_demuxed(&bytes, &demuxer.tracks[0]), "WebM");
    if ffmpeg_has_dav1d() {
        assert_dav1d_file(&bytes, "webm");
    } else {
        eprintln!("skipping the dav1d WebM decode because ffmpeg has no libdav1d decoder");
    }
}
