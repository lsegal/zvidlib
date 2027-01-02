//! Issue #1004: HEVC Format Range Extensions from the software encoder,
//! measured from the public factory. `CodecProfile::HevcRext` with 12-bit
//! 4:2:0, 10- and 12-bit 4:2:2 and 4:4:4 planar input, or 8-bit RGBA/BGRA for
//! Main 4:4:4, muxed by `Mp4Muxer` and decoded by zvidlib's own decoder and
//! by FFmpeg: bit-exactly lossless at the PCM operating point, and identical
//! in both decoders at a quantized one.

#![cfg(not(target_arch = "wasm32"))]

mod encode_support;

use std::process::{Command, Stdio};

use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions};
use zvidlib_core::io::MemorySource;
use zvidlib_core::{
    Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange, ErrorKind,
    HardwarePreference, Limits, PixelFormat, Plane, VideoDimensions, VideoEncoderConfig,
    VideoEncoderFactory, VideoFrame,
};
use zvidlib_hevc_encoder::engine::hvcc::parse_hvcc;
use zvidlib_hevc_encoder::engine::sequence::decode_annexb_sequence;
use zvidlib_hevc_encoder::native_hevc_video_encoder_factory;

use encode_support::{block_on, encode_all, mux};

/// The planar 16-bit formats and the profile each is coded as, with its
/// depth and `(SubWidthC, SubHeightC)`.
const PLANAR: [(PixelFormat, u8, usize, usize); 5] = [
    (PixelFormat::Yuv420p12, 12, 2, 2),
    (PixelFormat::Yuv422p10, 10, 2, 1),
    (PixelFormat::Yuv422p12, 12, 2, 1),
    (PixelFormat::Yuv444p10, 10, 1, 1),
    (PixelFormat::Yuv444p12, 12, 1, 1),
];

fn config(
    width: u32,
    height: u32,
    input_format: PixelFormat,
    configuration: Vec<u8>,
) -> VideoEncoderConfig {
    VideoEncoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcRext,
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

/// One frame's planes: Y, Cb, Cr.
type Planes = [Vec<u16>; 3];

/// A moving picture using every bit of `depth`, with chroma detail at the
/// chroma planes' own resolution.
fn source_planes(
    width: usize,
    height: usize,
    depth: u8,
    (sub_w, sub_h): (usize, usize),
    index: usize,
) -> Planes {
    let scale = f64::from((1u32 << depth) - 1) / 1023.0;
    let sample = |x: usize, y: usize, amplitude: f64, center: f64, phase: f64| -> u16 {
        let (x, y) = (
            x as f64 + index as f64 * 1.5 + phase,
            y as f64 + index as f64 * 0.5,
        );
        let smooth = center + amplitude * ((x / 13.0).sin() + (y / 9.0).cos());
        let edge = if (x + y) as usize % 48 < 24 {
            60.0
        } else {
            -60.0
        };
        let texture = ((x as usize * 7 + y as usize * 3) % 4) as f64;
        ((smooth + edge) * scale + texture)
            .round()
            .clamp(64.0 * scale, 940.0 * scale) as u16
    };
    let luma = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| sample(x, y, 180.0, 500.0, 0.0))
        .collect();
    let chroma = |phase: f64| {
        (0..height / sub_h)
            .flat_map(|y| (0..width / sub_w).map(move |x| (x, y)))
            .map(|(x, y)| sample(x * sub_w, y * sub_h, 90.0, 512.0, phase))
            .collect()
    };
    [luma, chroma(5.0), chroma(17.0)]
}

fn yuv_frame(width: u32, height: u32, format: PixelFormat, planes: &Planes) -> VideoFrame {
    let (_, sub_x, _) = format.high_bit_depth_yuv().unwrap();
    let chroma_width = if sub_x { width / 2 } else { width };
    let plane = |samples: &[u16], w: u32| Plane {
        data: samples.iter().flat_map(|v| v.to_le_bytes()).collect(),
        stride: w as usize * 2,
    };
    VideoFrame::new(
        VideoDimensions::new(width, height, &Limits::default()).unwrap(),
        format,
        ColorRange::Limited,
        vec![
            plane(&planes[0], width),
            plane(&planes[1], chroma_width),
            plane(&planes[2], chroma_width),
        ],
        &Limits::default(),
    )
    .unwrap()
}

/// An 8-bit frame in `format`, `Rgba8` or `Bgra8`, of a moving color pattern
/// with full-resolution color detail.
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
/// HEVC decoder from the `hvcC` parameter sets and the track's samples, after
/// checking the `hvcC` declares the Range Extensions profile at `depth` and
/// `chroma_format_idc`.
fn decode_mp4(mp4: &[u8], depth: u8, chroma_format_idc: u8, count: usize) -> Vec<Planes> {
    let limits = Limits::default();
    let source = MemorySource::new(mp4.to_vec());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = &demuxer.tracks[0];
    assert_eq!(track.samples.len(), count);
    let record = parse_hvcc(&track.decoder_config[8..]).unwrap();
    assert_eq!(record.general_profile_idc, 4, "hvcC profile is RExt");
    assert_eq!(record.general_profile_compatibility_flags, 1 << (31 - 4));
    assert_eq!(record.chroma_format_idc, chroma_format_idc);
    assert_eq!(
        (record.bit_depth_luma_minus8, record.bit_depth_chroma_minus8),
        (depth - 8, depth - 8)
    );
    // general_max_12bit_constraint_flag, the first of the Table A.2 flags.
    assert_ne!(record.general_constraint_indicator_flags & (1 << 43), 0);

    let mut annexb = Vec::new();
    let mut put = |unit: &[u8]| {
        annexb.extend_from_slice(&[0, 0, 0, 1]);
        annexb.extend_from_slice(unit);
    };
    for unit in &record.nal_units {
        // nuh_layer_id 0 and nuh_temporal_id_plus1 1, as every unit here is.
        let mut coded = vec![unit.header.nal_unit_type << 1, 1];
        coded.extend_from_slice(&unit.escaped);
        put(&coded);
    }
    let encoded = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
    // The track's samples in file order, which is decoding order.
    for sample in &encoded {
        let mut data = &sample.data[..];
        while !data.is_empty() {
            let len = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
            put(&data[4..4 + len]);
            data = &data[4 + len..];
        }
    }
    let mut frames = decode_annexb_sequence(&annexb).expect("zvidlib decodes the stream");
    frames.sort_by_key(|frame| frame.poc);
    frames
        .iter()
        .map(|frame| {
            let picture = &frame.picture;
            assert_eq!(picture.chroma_array_type(), chroma_format_idc);
            assert_eq!(picture.bit_depth_luma(), depth);
            let samples: Vec<u16> = picture
                .to_planar_le16()
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            let luma = picture.width_luma() * picture.height_luma();
            let chroma = (samples.len() - luma) / 2;
            [
                samples[..luma].to_vec(),
                samples[luma..luma + chroma].to_vec(),
                samples[luma + chroma..].to_vec(),
            ]
        })
        .collect()
}

fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// `mp4` decoded by FFmpeg to raw `pix_fmt` planes in presentation order, or
/// `None` without `ffmpeg` and `ffprobe`. Also checks `ffprobe` reads the
/// stream as HEVC Rext in `pix_fmt`.
fn ffmpeg_decode(mp4: &[u8], pix_fmt: &str, name: &str, reference: &Planes) -> Option<Vec<Planes>> {
    if !tool_available("ffmpeg") || !tool_available("ffprobe") {
        eprintln!("skipping the FFmpeg decode because ffmpeg/ffprobe is unavailable");
        return None;
    }
    let path = std::env::temp_dir().join(format!(
        "zvidlib-hevc-rext-{name}-{}.mp4",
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
        .args(["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    let report = String::from_utf8_lossy(&probe.stdout).into_owned();
    assert!(probe.status.success(), "ffprobe failed: {report}");
    let expected_pix_fmt = format!("pix_fmt={pix_fmt}");
    for expected in ["codec_name=hevc", "profile=Rext", expected_pix_fmt.as_str()] {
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
    let samples: Vec<u16> = if pix_fmt.ends_with("le") {
        decode
            .stdout
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect()
    } else {
        decode.stdout.iter().map(|&b| u16::from(b)).collect()
    };
    let (luma, chroma) = (reference[0].len(), reference[1].len());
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

fn pix_fmt(depth: u8, (sub_w, sub_h): (usize, usize)) -> String {
    let chroma = match (sub_w, sub_h) {
        (2, 2) => "420",
        (2, 1) => "422",
        _ => "444",
    };
    match depth {
        8 => format!("yuv{chroma}p"),
        depth => format!("yuv{chroma}p{depth}le"),
    }
}

fn chroma_format_idc((sub_w, sub_h): (usize, usize)) -> u8 {
    match (sub_w, sub_h) {
        (2, 2) => 1,
        (2, 1) => 2,
        _ => 3,
    }
}

#[test]
fn rext_capability_takes_range_extensions_formats_in_software_only() {
    let factory = native_hevc_video_encoder_factory();
    let formats = PLANAR
        .iter()
        .map(|&(format, ..)| format)
        .chain([PixelFormat::Rgba8, PixelFormat::Bgra8]);
    for format in formats {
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
            let encoder = factory.create(&c, &Limits::default()).unwrap();
            assert_eq!(encoder.implementation(), CodecImplementation::Software);
        }
        // No platform encoder zvidlib drives offers a Range Extensions
        // profile, so hardware cannot be required of it.
        c.hardware = HardwarePreference::Require;
        assert_eq!(factory.capability(&c), CodecSupport::HardwareUnavailable);
        let error = factory.create(&c, &Limits::default()).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }
    // Formats no Range Extensions profile is coded from here: 8- and 10-bit
    // 4:2:0 are Main and Main 10, and the rest are not YUV the encoder reads.
    for format in [
        PixelFormat::Yuv420p8,
        PixelFormat::Yuv420p10,
        PixelFormat::Gray8,
        PixelFormat::Rgb8,
    ] {
        let c = config(64, 32, format, vec![26]);
        assert_eq!(factory.capability(&c), CodecSupport::UnsupportedProfile);
        let error = factory.create(&c, &Limits::default()).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{format:?}");
    }
    let mut full_range = config(64, 32, PixelFormat::Yuv444p10, vec![26]);
    full_range.color_range = ColorRange::Full;
    assert!(matches!(
        factory.capability(&full_range),
        CodecSupport::InvalidConfiguration { .. }
    ));
    assert!(matches!(
        factory.capability(&config(40, 32, PixelFormat::Yuv422p10, vec![26])),
        CodecSupport::InvalidConfiguration { .. }
    ));
}

#[test]
fn lossless_rext_round_trips_bit_exactly() {
    let (width, height) = (64, 48);
    for (format, depth, sub_w, sub_h) in PLANAR {
        let sources: Vec<Planes> = (0..3)
            .map(|i| source_planes(width, height, depth, (sub_w, sub_h), i))
            .collect();
        let frames: Vec<VideoFrame> = sources
            .iter()
            .map(|planes| yuv_frame(width as u32, height as u32, format, planes))
            .collect();
        let mp4 = encode_to_mp4(
            &config(width as u32, height as u32, format, Vec::new()),
            &frames,
        );
        let idc = chroma_format_idc((sub_w, sub_h));
        let decoded = decode_mp4(&mp4, depth, idc, frames.len());
        assert!(
            decoded == sources,
            "{format:?}: zvidlib decode is not lossless"
        );
        let name = format!("lossless-{format:?}");
        if let Some(ffmpeg) =
            ffmpeg_decode(&mp4, &pix_fmt(depth, (sub_w, sub_h)), &name, &sources[0])
        {
            assert!(
                ffmpeg == sources,
                "{format:?}: FFmpeg decode is not lossless"
            );
        }
    }
}

/// PSNR of `decoded` against `source` over all three planes at `depth`.
fn psnr(source: &Planes, decoded: &Planes, depth: u8) -> f64 {
    let (mut sse, mut count) = (0f64, 0usize);
    for (a, b) in source.iter().zip(decoded) {
        assert_eq!(a.len(), b.len());
        for (&p, &q) in a.iter().zip(b) {
            let d = f64::from(p) - f64::from(q);
            sse += d * d;
        }
        count += a.len();
    }
    let peak = f64::from((1u32 << depth) - 1);
    10.0 * (peak * peak * count as f64 / sse.max(1e-9)).log10()
}

#[test]
fn quantized_rext_decodes_identically_in_zvidlib_and_ffmpeg() {
    let (width, height) = (64, 48);
    for (format, depth, sub_w, sub_h) in PLANAR {
        let sources: Vec<Planes> = (0..5)
            .map(|i| source_planes(width, height, depth, (sub_w, sub_h), i))
            .collect();
        let frames: Vec<VideoFrame> = sources
            .iter()
            .map(|planes| yuv_frame(width as u32, height as u32, format, planes))
            .collect();
        // A fixed QP and a target bitrate, the two quantized operating
        // points.
        let target = 400_000u32.to_be_bytes().to_vec();
        for (label, configuration) in [("qp", vec![24]), ("bitrate", target)] {
            let mp4 = encode_to_mp4(
                &config(width as u32, height as u32, format, configuration),
                &frames,
            );
            let idc = chroma_format_idc((sub_w, sub_h));
            let decoded = decode_mp4(&mp4, depth, idc, frames.len());
            for (source, picture) in sources.iter().zip(&decoded) {
                let quality = psnr(source, picture, depth);
                assert!(quality > 30.0, "{format:?} {label}: {quality:.2} dB");
            }
            let name = format!("{label}-{format:?}");
            if let Some(ffmpeg) =
                ffmpeg_decode(&mp4, &pix_fmt(depth, (sub_w, sub_h)), &name, &sources[0])
            {
                assert!(ffmpeg == decoded, "{format:?} {label}: FFmpeg diverged");
            }
        }
    }
}

#[test]
fn rgba_and_bgra_input_encode_to_main_444() {
    let (width, height) = (64u32, 32u32);
    let mut coded: Vec<Vec<Planes>> = Vec::new();
    for format in [PixelFormat::Rgba8, PixelFormat::Bgra8] {
        let frames: Vec<VideoFrame> = (0..3)
            .map(|i| rgb_frame(width, height, i, format))
            .collect();
        let mp4 = encode_to_mp4(&config(width, height, format, Vec::new()), &frames);
        let decoded = decode_mp4(&mp4, 8, 3, frames.len());
        for picture in &decoded {
            assert_eq!(
                picture[1].len(),
                (width * height) as usize,
                "full-resolution chroma"
            );
        }
        // The two byte orders are the same picture, so they code the same.
        if let Some(ffmpeg) = ffmpeg_decode(&mp4, "yuv444p", &format!("{format:?}"), &decoded[0]) {
            assert!(ffmpeg == decoded, "{format:?}: FFmpeg diverged");
        }
        coded.push(decoded);
    }
    assert!(coded[0] == coded[1], "RGBA and BGRA input disagree");
    // Lossless, so the chroma carries each pixel's own color: neighboring
    // pixels of different color keep different Cb, which 4:2:0 would merge.
    let cb = &coded[0][0][1];
    assert!(cb.chunks_exact(2).any(|pair| pair[0] != pair[1]));
}

#[test]
fn rext_frames_must_match_the_configured_format() {
    let factory = native_hevc_video_encoder_factory();
    let c = config(32, 32, PixelFormat::Yuv422p10, vec![26]);
    let mut encoder = factory.create(&c, &Limits::default()).unwrap();
    let other = source_planes(32, 32, 10, (1, 1), 0);
    let frame = yuv_frame(32, 32, PixelFormat::Yuv444p10, &other);
    let error = block_on(encoder.encode(
        zvidlib_core::FrameIndex(0),
        zvidlib_core::FrameSource::Cpu(zvidlib_core::CpuFrameSource {
            frame: &frame,
            orientation: zvidlib_core::Orientation::TopLeft,
        }),
    ))
    .err()
    .unwrap();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}
