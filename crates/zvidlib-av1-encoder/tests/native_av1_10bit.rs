//! 10-bit AV1 Main output (`high_bitdepth = 1`) from `Yuv420p10` input, and
//! from limited-range `Rgba8` input converted to 10-bit 4:2:0, round-trips
//! through the native decoder and decodes through dav1d, where ffmpeg has it,
//! with key and inter frames, lossless (identical to the input) and quantized
//! (identical to the native decode), raw and through MP4 and WebM, whose
//! `colr` box and `Color` element carry the configured color description.

#![cfg(not(target_arch = "wasm32"))]

use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};
use std::{future::Future, io::Write, pin::pin};
use zvidlib_av1_decoder::native_av1_video_decoder_factory;
use zvidlib_av1_encoder::native_av1_video_encoder_factory;
use zvidlib_container::WebmMuxer;
use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions, WebmDemuxer, WebmDemuxerOptions};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    CancellationToken, Codec, CodecProfile, CodecSupport, ColorDescription, ColorRange,
    CpuFrameSource, EncodedSample, EncodedVideoSample, FrameIndex, FrameSource, HardwarePreference,
    Limits, Orientation, PixelFormat, Plane, VideoDecoderConfig, VideoDecoderFactory,
    VideoDimensions, VideoEncoderConfig, VideoEncoderFactory, VideoFrame,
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

/// A 10-bit texture that pans by `(3, 1)` samples a frame, with a bright
/// square moving the other way, and fine steps in its two low bits so a
/// stream that dropped them could not reproduce it.
fn texture(x: i32, y: i32, index: i32, seed: i32) -> u16 {
    let (u, v) = (x + 3 * index, y + index);
    let wave = ((u * 7 + v * 3 + seed * 11).rem_euclid(97) - 48).abs() * 8;
    let fine = (u + 2 * v + seed).rem_euclid(4);
    let stripes = if (u / 6 + v / 9).rem_euclid(3) == 0 {
        200
    } else {
        0
    };
    let (sx, sy) = (x - 30 + 4 * index, y - 6 + 2 * index);
    let square = if (0..10).contains(&sx.rem_euclid(48)) && (0..10).contains(&sy.rem_euclid(40)) {
        300
    } else {
        0
    };
    (64 + wave + fine + stripes + square).min(1023) as u16
}

/// The Y, U and V samples of frame `index`.
fn planes(dimensions: VideoDimensions, index: u32) -> [Vec<u16>; 3] {
    let plane = |w: u32, h: u32, scale: i32, seed: i32| -> Vec<u16> {
        (0..h as i32)
            .flat_map(|y| {
                (0..w as i32).map(move |x| texture(x * scale, y * scale, index as i32, seed))
            })
            .collect()
    };
    let (width, height) = (dimensions.width, dimensions.height);
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    [
        plane(width, height, 1, 0),
        plane(cw, ch, 2, 5),
        plane(cw, ch, 2, 9),
    ]
}

fn words(samples: &[u16]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect()
}

fn rgba_pixels(dimensions: VideoDimensions, index: u32) -> Vec<u8> {
    let mut pixels = Vec::new();
    for y in 0..dimensions.height as i32 {
        for x in 0..dimensions.width as i32 {
            let i = index as i32;
            let channel = |seed| (texture(x, y, i, seed) >> 2) as u8;
            pixels.extend_from_slice(&[channel(0), channel(3), channel(7), 255]);
        }
    }
    pixels
}

fn frame(dimensions: VideoDimensions, format: PixelFormat, index: u32) -> VideoFrame {
    let planes = match format {
        PixelFormat::Yuv420p10 => {
            let chroma_stride = dimensions.width.div_ceil(2) as usize * 2;
            let [y, u, v] = planes(dimensions, index);
            vec![
                Plane {
                    data: words(&y),
                    stride: dimensions.width as usize * 2,
                },
                Plane {
                    data: words(&u),
                    stride: chroma_stride,
                },
                Plane {
                    data: words(&v),
                    stride: chroma_stride,
                },
            ]
        }
        PixelFormat::Rgba8 => vec![Plane {
            data: rgba_pixels(dimensions, index),
            stride: dimensions.width as usize * 4,
        }],
        _ => unreachable!("not a test format"),
    };
    VideoFrame::new(
        dimensions,
        format,
        ColorRange::Limited,
        planes,
        &Limits::default(),
    )
    .unwrap()
}

fn configuration(
    dimensions: VideoDimensions,
    format: PixelFormat,
    blob: Vec<u8>,
    color_description: Option<ColorDescription>,
) -> VideoEncoderConfig {
    VideoEncoderConfig {
        codec: Codec::Av1,
        profile: CodecProfile::Av1Main,
        coded_dimensions: dimensions,
        input_format: format,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        timescale: 30,
        frame_duration: 1,
        configuration: blob,
        color_description,
    }
}

/// `base_q_idx`, a key frame every `interval` frames, and 10 bits.
fn blob(base_q_idx: u8, interval: u16) -> Vec<u8> {
    let [high, low] = interval.to_be_bytes();
    vec![base_q_idx, high, low, 10]
}

fn encode(configuration: &VideoEncoderConfig, frames: u32) -> (Mp4TrackConfig, Vec<EncodedSample>) {
    let mut encoder = native_av1_video_encoder_factory()
        .create(configuration, &Limits::default())
        .unwrap();
    let mut samples = Vec::new();
    for index in 0..frames {
        let frame = frame(
            configuration.coded_dimensions,
            configuration.input_format,
            index,
        );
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
        format: Mp4TrackFormat::Video(configuration.coded_dimensions),
    };
    (track, samples)
}

fn units(samples: &[EncodedSample]) -> Vec<Vec<u8>> {
    samples.iter().map(|sample| sample.data.clone()).collect()
}

/// Decodes temporal units with the native decoder into `Yuv420p10` planes,
/// each tightly packed.
fn decode_native(
    dimensions: VideoDimensions,
    av1c: &[u8],
    units: &[Vec<u8>],
) -> Vec<[Vec<u16>; 3]> {
    let limits = Limits::default();
    let mut decoder = native_av1_video_decoder_factory()
        .create(
            &VideoDecoderConfig {
                codec: Codec::Av1,
                profile: CodecProfile::Av1Main,
                coded_dimensions: dimensions,
                output_format: PixelFormat::Yuv420p10,
                color_range: ColorRange::Limited,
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
    let (width, height) = (dimensions.width as usize, dimensions.height as usize);
    let sizes = [
        (width, height),
        (width.div_ceil(2), height.div_ceil(2)),
        (width.div_ceil(2), height.div_ceil(2)),
    ];
    decoded
        .into_iter()
        .map(|decoded| {
            assert_eq!(decoded.frame.pixel_format, PixelFormat::Yuv420p10);
            std::array::from_fn(|index| {
                let plane = &decoded.frame.planes[index];
                let (w, h) = sizes[index];
                (0..h)
                    .flat_map(|row| {
                        plane.data[row * plane.stride..][..w * 2]
                            .chunks_exact(2)
                            .map(|word| u16::from_le_bytes([word[0], word[1]]))
                    })
                    .collect()
            })
        })
        .collect()
}

/// 10-bit PSNR, peak 1023.
fn psnr(source: &[u16], decoded: &[u16]) -> f64 {
    assert_eq!(source.len(), decoded.len());
    let squared: f64 = source
        .iter()
        .zip(decoded)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    if squared == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (1023.0 * 1023.0 / (squared / source.len() as f64)).log10()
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

/// Decodes `stdin` (or the file `input`) through libdav1d into
/// `yuv420p10le` frames, split into planes.
fn dav1d(
    dimensions: VideoDimensions,
    input: &str,
    stdin: &[u8],
    format: &[&str],
) -> Vec<[Vec<u16>; 3]> {
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-c:v", "libdav1d"])
        .args(format)
        .args([
            "-i",
            input,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p10le",
            "pipe:1",
        ])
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
    let (width, height) = (dimensions.width as usize, dimensions.height as usize);
    let luma = width * height;
    let chroma = width.div_ceil(2) * height.div_ceil(2);
    let samples: Vec<u16> = output
        .stdout
        .chunks_exact(2)
        .map(|word| u16::from_le_bytes([word[0], word[1]]))
        .collect();
    assert_eq!(samples.len() % (luma + 2 * chroma), 0);
    samples
        .chunks_exact(luma + 2 * chroma)
        .map(|frame| {
            [
                frame[..luma].to_vec(),
                frame[luma..luma + chroma].to_vec(),
                frame[luma + chroma..].to_vec(),
            ]
        })
        .collect()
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

const FRAMES: u32 = 7;
const INTERVAL: u16 = 3;

#[test]
fn the_av1c_signals_10_bit_main() {
    let dimensions = VideoDimensions::new(24, 16, &Limits::default()).unwrap();
    for (format, blob) in [
        (PixelFormat::Yuv420p10, vec![]),
        (PixelFormat::Yuv420p10, vec![40, 0, 1, 10]),
        (PixelFormat::Rgba8, vec![40, 0, 1, 10]),
    ] {
        let (track, _) = encode(&configuration(dimensions, format, blob, None), 1);
        let av1c = &track.encoder.decoder_config;
        assert_eq!(&av1c[4..8], b"av1C");
        // seq_profile 0; high_bitdepth set, twelve_bit and mono_chrome clear,
        // 4:2:0 subsampling.
        assert_eq!(av1c[9] >> 5, 0, "{format:?}");
        assert_eq!(av1c[10] & 0x7c, 0x40 | 0x08 | 0x04, "{format:?}");
    }
    // The same RGB input without the fourth byte stays 8-bit.
    let (track, _) = encode(
        &configuration(dimensions, PixelFormat::Rgba8, vec![40, 0, 1], None),
        1,
    );
    assert_eq!(track.encoder.decoder_config[10] & 0x40, 0);
}

#[test]
fn lossless_10_bit_streams_reproduce_their_input() {
    let limits = Limits::default();
    let dav1d_available = ffmpeg_has_dav1d();
    if !dav1d_available {
        eprintln!("skipping the dav1d decodes because ffmpeg has no libdav1d decoder");
    }
    for (width, height) in [(37_u32, 21_u32), (72, 40)] {
        let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
        for interval in [1, INTERVAL] {
            let config = configuration(dimensions, PixelFormat::Yuv420p10, blob(0, interval), None);
            let (track, samples) = encode(&config, FRAMES);
            let all = units(&samples);
            let decoded = decode_native(dimensions, &track.encoder.decoder_config, &all);
            for (index, decoded) in decoded.iter().enumerate() {
                assert!(
                    *decoded == planes(dimensions, index as u32),
                    "{width}x{height} interval {interval} frame {index}: the native decode is \
                     not the input"
                );
            }
            if dav1d_available {
                let decoded = dav1d(dimensions, "-", &ivf(dimensions, &all), &["-f", "ivf"]);
                assert_eq!(decoded.len(), FRAMES as usize);
                for (index, decoded) in decoded.iter().enumerate() {
                    assert!(
                        *decoded == planes(dimensions, index as u32),
                        "{width}x{height} interval {interval} frame {index}: dav1d's decode is \
                         not the input"
                    );
                }
            }
        }
    }
}

#[test]
fn quantized_10_bit_streams_decode_alike_in_dav1d_and_the_native_decoder() {
    let limits = Limits::default();
    let dav1d_available = ffmpeg_has_dav1d();
    if !dav1d_available {
        eprintln!("skipping the dav1d decodes because ffmpeg has no libdav1d decoder");
    }
    for (width, height) in [(37_u32, 21_u32), (72, 40)] {
        let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
        for (base_q_idx, floor) in [(20_u8, 44.0), (60, 38.0), (160, 27.0)] {
            for interval in [1, INTERVAL] {
                let context = format!("{width}x{height} q{base_q_idx} interval {interval}");
                let config = configuration(
                    dimensions,
                    PixelFormat::Yuv420p10,
                    blob(base_q_idx, interval),
                    None,
                );
                let (track, samples) = encode(&config, FRAMES);
                let all = units(&samples);
                let av1c = &track.encoder.decoder_config;
                let native = decode_native(dimensions, av1c, &all);
                for (index, decoded) in native.iter().enumerate() {
                    let source = planes(dimensions, index as u32);
                    let psnr = psnr(&source[0], &decoded[0]);
                    assert!(
                        psnr >= floor,
                        "{context} frame {index}: luma {psnr:.2} dB is below {floor} dB"
                    );
                }
                // Seeking from each key frame reproduces the sequential decode.
                for start in (0..FRAMES as usize).step_by(usize::from(interval)) {
                    let seeked = decode_native(dimensions, av1c, &all[start..]);
                    assert!(seeked == native[start..], "{context}: seek to {start}");
                }
                if dav1d_available {
                    let decoded = dav1d(dimensions, "-", &ivf(dimensions, &all), &["-f", "ivf"]);
                    assert!(
                        decoded == native,
                        "{context}: dav1d and the native decoder differ"
                    );
                }
            }
        }
    }
}

#[test]
fn ten_bit_rgb_input_keeps_two_more_bits_of_luma() {
    let dimensions = VideoDimensions::new(40, 24, &Limits::default()).unwrap();
    for interval in [1, 2] {
        let config = configuration(dimensions, PixelFormat::Rgba8, blob(0, interval), None);
        let (track, samples) = encode(&config, 2);
        let decoded = decode_native(dimensions, &track.encoder.decoder_config, &units(&samples));
        for (index, decoded) in decoded.iter().enumerate() {
            // Lossless, so the decode is the BT.601 studio-swing conversion
            // itself, with two more bits than the 8-bit one keeps.
            let expected: Vec<u16> = rgba_pixels(dimensions, index as u32)
                .chunks_exact(4)
                .map(|pixel| {
                    let [r, g, b] = [pixel[0], pixel[1], pixel[2]].map(i32::from);
                    (((66 * r + 129 * g + 25 * b + 32) >> 6) + 64).clamp(64, 940) as u16
                })
                .collect();
            assert!(decoded[0] == expected, "interval {interval} frame {index}");
            assert!(
                decoded[0].iter().any(|&y| y % 4 != 0),
                "the 10-bit conversion kept no extra precision"
            );
        }
    }
}

#[test]
fn the_factory_rejects_combinations_it_cannot_code() {
    let dimensions = VideoDimensions::new(16, 16, &Limits::default()).unwrap();
    let factory = native_av1_video_encoder_factory();
    let invalid = |config: VideoEncoderConfig| {
        assert!(
            matches!(
                factory.capability(&config),
                CodecSupport::InvalidConfiguration { .. }
            ),
            "{:?} {:?} {:?}",
            config.input_format,
            config.configuration,
            config.color_description
        );
        assert!(factory.create(&config, &Limits::default()).is_err());
    };
    // 10-bit input cannot be coded as 8-bit, and 8-bit YUV and gray input has
    // no 10-bit conversion.
    invalid(configuration(
        dimensions,
        PixelFormat::Yuv420p10,
        vec![0, 0, 1, 8],
        None,
    ));
    for format in [PixelFormat::Gray8, PixelFormat::Yuv420p8] {
        invalid(configuration(dimensions, format, vec![0, 0, 1, 10], None));
    }
    // Only 8 and 10 bits.
    invalid(configuration(
        dimensions,
        PixelFormat::Yuv420p10,
        vec![0, 0, 1, 12],
        None,
    ));
    // Full-range RGB has no 10-bit conversion.
    let mut full = configuration(dimensions, PixelFormat::Rgba8, vec![0, 0, 1, 10], None);
    full.color_range = ColorRange::Full;
    invalid(full);
    // The identity matrix needs 4:4:4, and RGB input is converted with BT.601.
    let identity = ColorDescription {
        color_primaries: 1,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
    };
    invalid(configuration(
        dimensions,
        PixelFormat::Yuv420p10,
        vec![],
        Some(identity),
    ));
    invalid(configuration(
        dimensions,
        PixelFormat::Rgba8,
        vec![0, 0, 1, 10],
        Some(ColorDescription::HDR10),
    ));
    // HDR10 from 10-bit YUV is fine.
    let hdr = configuration(
        dimensions,
        PixelFormat::Yuv420p10,
        vec![],
        Some(ColorDescription::HDR10),
    );
    assert!(matches!(
        factory.capability(&hdr),
        CodecSupport::Supported { .. }
    ));
}

/// The bytes of a Matroska unsigned-integer element `id` holding `value`, as
/// the muxer writes them: the shortest big-endian payload, one size byte.
fn ebml_uint(id: u32, value: u64) -> Vec<u8> {
    let mut element: Vec<u8> = id
        .to_be_bytes()
        .into_iter()
        .skip_while(|&b| b == 0)
        .collect();
    let payload: Vec<u8> = value
        .to_be_bytes()
        .into_iter()
        .skip_while(|&b| b == 0)
        .collect();
    let payload = if payload.is_empty() { vec![0] } else { payload };
    element.push(0x80 | payload.len() as u8);
    element.extend(payload);
    element
}

#[test]
fn hdr10_metadata_reaches_mp4_and_webm() {
    let dimensions = VideoDimensions::new(40, 24, &Limits::default()).unwrap();
    let config = configuration(
        dimensions,
        PixelFormat::Yuv420p10,
        blob(60, INTERVAL),
        Some(ColorDescription::HDR10),
    );
    let (track, samples) = encode(&config, FRAMES);
    let av1c = track.encoder.decoder_config.clone();
    let expected = decode_native(dimensions, &av1c, &units(&samples));

    let mut muxer = block_on(Mp4Muxer::new(MemorySink::new(), vec![track.clone()], 64)).unwrap();
    for sample in samples.clone() {
        block_on(muxer.write_sample(0, sample)).unwrap();
    }
    let mp4 = block_on(muxer.finish()).unwrap().into_inner();
    let demuxer = block_on(Mp4Demuxer::open(
        &MemorySource::new(mp4.clone()),
        Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    let demuxed = &demuxer.tracks[0];
    assert_eq!(demuxed.decoder_config, av1c);
    assert_eq!(demuxed.color_description, Some(ColorDescription::HDR10));
    assert_eq!(demuxed.color_range, Some(ColorRange::Limited));
    let units: Vec<Vec<u8>> = demuxed
        .samples
        .iter()
        .map(|sample| mp4[sample.offset as usize..][..sample.size as usize].to_vec())
        .collect();
    assert!(decode_native(dimensions, &demuxed.decoder_config, &units) == expected);

    let mut muxer = block_on(WebmMuxer::new(MemorySink::new(), vec![track], 64)).unwrap();
    for sample in samples {
        block_on(muxer.write_sample(0, sample)).unwrap();
    }
    let webm = block_on(muxer.finish()).unwrap().into_inner();
    // Color: BitsPerChannel 10, MatrixCoefficients 9, TransferCharacteristics
    // 16, Primaries 9, Range 1 (broadcast).
    let color: Vec<u8> = [
        ebml_uint(0x55B2, 10),
        ebml_uint(0x55B1, 9),
        ebml_uint(0x55BA, 16),
        ebml_uint(0x55BB, 9),
        ebml_uint(0x55B9, 1),
    ]
    .concat();
    let mut element = vec![0x55, 0xB0, 0x80 | color.len() as u8];
    element.extend(&color);
    assert!(
        webm.windows(element.len()).any(|window| window == element),
        "the WebM track has no 10-bit HDR10 Color element"
    );
    let demuxer = block_on(WebmDemuxer::open(
        &MemorySource::new(webm.clone()),
        WebmDemuxerOptions::default(),
    ))
    .unwrap();
    let demuxed = &demuxer.tracks[0];
    let units: Vec<Vec<u8>> = demuxed
        .samples
        .iter()
        .map(|sample| webm[sample.offset as usize..][..sample.size as usize].to_vec())
        .collect();
    assert!(decode_native(dimensions, &demuxed.decoder_config, &units) == expected);

    if ffmpeg_has_dav1d() {
        for (bytes, extension) in [(&mp4, "mp4"), (&webm, "webm")] {
            let path = std::env::temp_dir().join(format!(
                "zvidlib-av1-10bit-{}.{extension}",
                std::process::id()
            ));
            std::fs::write(&path, bytes).unwrap();
            let decoded = dav1d(dimensions, path.to_str().unwrap(), &[], &[]);
            let _ = std::fs::remove_file(&path);
            assert!(decoded == expected, "dav1d {extension}");
        }
    } else {
        eprintln!("skipping the dav1d container decodes because ffmpeg has no libdav1d decoder");
    }
}
