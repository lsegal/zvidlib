//! Issue #898: the software HEVC encoder signals a configured color
//! description in its SPS VUI, `Mp4Muxer` copies it into an `nclx` `colr`
//! box, and FFmpeg, zvidlib's demuxer and zvidlib's decoder all read it back.
//! Without one, the output is what it was before.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::path::Path;
use std::pin::pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions, Track};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    CancellationToken, Codec, CodecProfile, CodecSupport, ColorDescription, ColorRange,
    CpuFrameSource, EncodedSample, EncoderConfig, ExactFrameReader, FrameIndex, FrameSource,
    HardwarePreference, Limits, Orientation, PixelFormat, Plane, VideoDecoderConfig,
    VideoDimensions, VideoEncoder, VideoEncoderConfig, VideoEncoderFactory, VideoFrame,
};
use zvidlib_hevc_decoder::native_hevc_video_decoder_factory;
use zvidlib_hevc_encoder::native_hevc_video_encoder_factory;
use zvidlib_hevc_syntax::{SeqParameterSet, parse_hvcc};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: u64 = 4;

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

fn frame(index: u64, width: u32, height: u32) -> VideoFrame {
    let limits = Limits::default();
    let (w, h) = (width as usize, height as usize);
    let shift = index as usize * 4;
    let data = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [
                    ((x + shift) * 255 / w) as u8,
                    (y * 255 / h) as u8,
                    ((x + y + shift) % 256) as u8,
                    255,
                ]
            })
        })
        .collect();
    VideoFrame::new(
        VideoDimensions::new(width, height, &limits).unwrap(),
        PixelFormat::Rgba8,
        ColorRange::Limited,
        vec![Plane {
            data,
            stride: w * 4,
        }],
        &limits,
    )
    .unwrap()
}

/// QP 30 software encoding of [`FRAMES`] frames, signaling `color`.
fn encode(color: Option<ColorDescription>) -> (EncoderConfig, Vec<EncodedSample>) {
    let limits = Limits::default();
    let configuration = VideoEncoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain,
        coded_dimensions: VideoDimensions::new(WIDTH, HEIGHT, &limits).unwrap(),
        input_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        timescale: 30,
        frame_duration: 1,
        configuration: vec![30],
        color_description: color,
    };
    let mut encoder = native_hevc_video_encoder_factory()
        .create(&configuration, &limits)
        .unwrap();
    let samples = encode_frames(encoder.as_mut(), WIDTH, HEIGHT);
    (encoder.config().clone(), samples)
}

/// [`FRAMES`] frames of `width` by `height` through `encoder`.
fn encode_frames(encoder: &mut dyn VideoEncoder, width: u32, height: u32) -> Vec<EncodedSample> {
    let mut samples = Vec::new();
    for index in 0..FRAMES {
        let frame = frame(index, width, height);
        samples.extend(
            block_on(encoder.encode(
                FrameIndex(index),
                FrameSource::Cpu(CpuFrameSource {
                    frame: &frame,
                    orientation: Orientation::TopLeft,
                }),
            ))
            .unwrap(),
        );
    }
    samples.extend(block_on(encoder.finish()).unwrap());
    samples
}

fn mux(config: &EncoderConfig, samples: &[EncodedSample]) -> Vec<u8> {
    mux_sized(config, samples, WIDTH, HEIGHT)
}

fn mux_sized(
    config: &EncoderConfig,
    samples: &[EncodedSample],
    width: u32,
    height: u32,
) -> Vec<u8> {
    let limits = Limits::default();
    block_on(async {
        let mut muxer = Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: config.clone(),
                format: Mp4TrackFormat::Video(
                    VideoDimensions::new(width, height, &limits).unwrap(),
                ),
            }],
            1_000,
        )
        .await
        .unwrap();
        for sample in samples {
            muxer.write_sample(0, sample.clone()).await.unwrap();
        }
        muxer.finish().await.unwrap().into_inner()
    })
}

fn demux(bytes: &[u8]) -> (MemorySource, Track) {
    let source = MemorySource::new(bytes.to_vec());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = demuxer.tracks[0].clone();
    (source, track)
}

/// The SPS VUI's (primaries, transfer, matrix, full range), or `None`
/// without a color description.
fn sps_color(hvcc_box: &[u8]) -> Option<(u8, u8, u8, bool)> {
    let record = parse_hvcc(&hvcc_box[8..]).unwrap();
    let sps = record
        .nal_units
        .iter()
        .find(|unit| unit.header.nal_unit_type == 33)
        .unwrap();
    let sps = SeqParameterSet::parse(&sps.rbsp).unwrap();
    let signal = sps.vui_parameters?.video_signal_type?;
    let color = signal.color_description?;
    Some((
        color.color_primaries,
        color.transfer_characteristics,
        color.matrix_coeffs,
        signal.video_full_range_flag,
    ))
}

/// Every frame decodes through zvidlib's own decoder, which parses the VUI.
fn decode_all(source: &MemorySource, track: &Track) {
    decode_all_sized(source, track, WIDTH, HEIGHT);
}

fn decode_all_sized(source: &MemorySource, track: &Track, width: u32, height: u32) {
    let limits = Limits::default();
    let encoded = block_on(track.to_encoded_video_samples(source, &limits)).unwrap();
    let mut reader = ExactFrameReader::new(
        &native_hevc_video_decoder_factory(),
        VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: VideoDimensions::new(width, height, &limits).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: track.decoder_config.clone(),
        },
        encoded,
        limits,
    )
    .unwrap()
    .with_color_description(track.coded_color_description());
    for index in 0..FRAMES {
        let frame = reader
            .get(FrameIndex(index), &CancellationToken::new())
            .unwrap();
        assert_eq!(frame.color_description, track.coded_color_description());
    }
}

/// The parameter sets and samples as an Annex B elementary stream, which
/// FFmpeg reads with no container to take color from.
fn annexb(config: &EncoderConfig, samples: &[EncodedSample]) -> Vec<u8> {
    let record = parse_hvcc(&config.decoder_config[8..]).unwrap();
    let mut out = Vec::new();
    for unit in &record.nal_units {
        out.extend_from_slice(&[0, 0, 0, 1]);
        let h = unit.header;
        out.push(h.nal_unit_type << 1);
        out.push(h.temporal_id + 1);
        out.extend_from_slice(&unit.escaped);
    }
    for sample in samples {
        let mut rest = &sample.data[..];
        while !rest.is_empty() {
            let length = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&rest[4..4 + length]);
            rest = &rest[4 + length..];
        }
    }
    out
}

fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

/// What ffprobe reports for the first video stream's color.
fn ffprobe_color(path: &Path, format: Option<&str>) -> Vec<String> {
    let mut command = Command::new("ffprobe");
    command.args(["-v", "error"]);
    if let Some(format) = format {
        command.args(["-f", format]);
    }
    let probe = command
        .args(["-select_streams", "v:0", "-show_entries"])
        .arg("stream=color_range,color_space,color_transfer,color_primaries")
        .args(["-of", "default=noprint_wrappers=1"])
        .arg(path)
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&probe.stdout).into_owned();
    assert!(probe.status.success(), "ffprobe failed: {report}");
    report.lines().map(str::to_owned).collect()
}

struct RemoveOnDrop(std::path::PathBuf);
impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn temp_path(name: &str, extension: &str) -> RemoveOnDrop {
    RemoveOnDrop(std::env::temp_dir().join(format!(
        "zvidlib-hevc-color-{name}-{}-{:?}.{extension}",
        std::process::id(),
        std::thread::current().id()
    )))
}

#[test]
fn hdr10_and_hlg_reach_the_sps_the_colr_box_ffmpeg_and_zvidlib() {
    for (name, color, transfer) in [
        ("hdr10", ColorDescription::HDR10, "smpte2084"),
        ("hlg", ColorDescription::HLG, "arib-std-b67"),
    ] {
        let (config, samples) = encode(Some(color));
        check_signaled(name, color, transfer, &config, &samples, WIDTH, HEIGHT);
    }
}

/// Checks that `config` and `samples`, encoded signaling `color`, carry it
/// in the `hvcC` SPS VUI and the MP4 `colr` box, that zvidlib reads it back
/// and decodes every frame, and that `ffprobe` reports it for the MP4 and
/// for a raw Annex B stream with no container.
fn check_signaled(
    name: &str,
    color: ColorDescription,
    transfer: &str,
    config: &EncoderConfig,
    samples: &[EncodedSample],
    width: u32,
    height: u32,
) {
    assert_eq!(
        sps_color(&config.decoder_config),
        Some((
            color.color_primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            false
        )),
        "{name}"
    );
    let bytes = mux_sized(config, samples, width, height);
    let (source, track) = demux(&bytes);
    assert_eq!(track.color_description, Some(color), "{name}");
    assert_eq!(track.color_range, Some(ColorRange::Limited), "{name}");
    assert_eq!(track.coded_color_description(), Some(color), "{name}");
    // Without a `colr` box, as a Matroska track has none, the SPS VUI says.
    let mut bare = track.clone();
    bare.color_description = None;
    assert_eq!(bare.coded_color_description(), Some(color), "{name}");
    decode_all_sized(&source, &track, width, height);

    if !tool_available("ffprobe") {
        eprintln!("skipping the ffprobe check because ffprobe is unavailable");
        return;
    }
    let expected = [
        "color_range=tv".to_owned(),
        "color_space=bt2020nc".to_owned(),
        format!("color_transfer={transfer}"),
        "color_primaries=bt2020".to_owned(),
    ];
    let mp4 = temp_path(name, "mp4");
    std::fs::write(&mp4.0, &bytes).unwrap();
    let elementary = temp_path(name, "hevc");
    std::fs::write(&elementary.0, annexb(config, samples)).unwrap();
    for (path, format) in [(&mp4.0, None), (&elementary.0, Some("hevc"))] {
        let report = ffprobe_color(path, format);
        for line in &expected {
            assert!(report.contains(line), "{name}: {line} not in {report:?}");
        }
    }
}

#[test]
fn an_unset_color_description_leaves_the_output_unsignaled() {
    let (plain, plain_samples) = encode(None);
    assert_eq!(sps_color(&plain.decoder_config), None);
    let bytes = mux(&plain, &plain_samples);
    assert!(!bytes.windows(4).any(|window| window == b"colr"));
    let (source, track) = demux(&bytes);
    assert_eq!(track.color_description, None);
    assert_eq!(track.color_range, None);
    assert_eq!(track.coded_color_description(), None);
    decode_all(&source, &track);

    // Signaling the BT.601 matrix the encoder converts with anyway changes
    // only the SPS: the coded pictures are the same.
    let smpte170m = ColorDescription {
        color_primaries: 6,
        transfer_characteristics: 6,
        matrix_coefficients: 6,
    };
    let (signaled, signaled_samples) = encode(Some(smpte170m));
    assert_ne!(signaled.decoder_config, plain.decoder_config);
    let data = |samples: &[EncodedSample]| -> Vec<Vec<u8>> {
        samples.iter().map(|sample| sample.data.clone()).collect()
    };
    assert_eq!(data(&signaled_samples), data(&plain_samples));
    // The BT.2020 matrix HDR10 names converts the input differently.
    let (_, hdr10_samples) = encode(Some(ColorDescription::HDR10));
    assert_ne!(data(&hdr10_samples), data(&plain_samples));
}

#[test]
fn a_matrix_the_encoder_cannot_convert_with_is_an_invalid_configuration() {
    let limits = Limits::default();
    let configuration = VideoEncoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain,
        coded_dimensions: VideoDimensions::new(WIDTH, HEIGHT, &limits).unwrap(),
        input_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        timescale: 30,
        frame_duration: 1,
        configuration: vec![30],
        color_description: Some(ColorDescription {
            // BT.2020 constant luminance.
            matrix_coefficients: 10,
            ..ColorDescription::HDR10
        }),
    };
    let factory = native_hevc_video_encoder_factory();
    assert!(matches!(
        factory.capability(&configuration),
        CodecSupport::InvalidConfiguration { .. }
    ));
    assert!(factory.create(&configuration, &limits).is_err());
}

/// A hardware encoder `Require` selects signals the color description too,
/// where the host has one (VideoToolbox, or a Media Foundation MFT), and on
/// Windows so does Microsoft's software HEVC MFT where the HEVC Video
/// Extensions are installed. A host with neither skips.
#[test]
fn hardware_output_signals_the_color_description() {
    let limits = Limits::default();
    let (width, height) = (256, 144);
    for (name, color, transfer) in [
        ("hdr10", ColorDescription::HDR10, "smpte2084"),
        ("hlg", ColorDescription::HLG, "arib-std-b67"),
    ] {
        let mut rate = 2_000_000_u32.to_be_bytes().to_vec();
        rate.extend_from_slice(&30_u32.to_be_bytes());
        let configuration = VideoEncoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: VideoDimensions::new(width, height, &limits).unwrap(),
            input_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Require,
            timescale: 30,
            frame_duration: 1,
            configuration: rate,
            color_description: Some(color),
        };
        let mut encoders = platform_encoders(&configuration);
        let factory = native_hevc_video_encoder_factory();
        let support = factory.capability(&configuration);
        if support.is_supported() {
            encoders.push(factory.create(&configuration, &limits).unwrap());
        } else {
            eprintln!("no hardware HEVC encoder here: {support:?}");
        }
        for mut encoder in encoders {
            let label = format!("{name} from {}", encoder.backend_name());
            let samples = encode_frames(encoder.as_mut(), width, height);
            check_signaled(
                &label,
                color,
                transfer,
                encoder.config(),
                &samples,
                width,
                height,
            );
        }
    }
}

/// Microsoft's software HEVC MFT, which `Require` never selects, where it
/// is installed.
#[cfg(windows)]
fn platform_encoders(c: &VideoEncoderConfig) -> Vec<Box<dyn VideoEncoder>> {
    use zvidlib_hardware::windows_mf_encoder::{self, MftClass, OutputFormat, Settings};
    let settings = Settings {
        format: OutputFormat::Hevc,
        width: c.coded_dimensions.width,
        height: c.coded_dimensions.height,
        input_format: c.input_format,
        timescale: c.timescale,
        frame_duration: c.frame_duration,
        bits_per_second: 2_000_000,
        quality: None,
        keyframe_interval: 30,
        color_description: c.color_description,
    };
    match windows_mf_encoder::create(settings, MftClass::Software, &Limits::default()) {
        Ok(encoder) => vec![encoder],
        Err(error) => {
            eprintln!("no software HEVC MFT here: {error}");
            Vec::new()
        }
    }
}

#[cfg(not(windows))]
fn platform_encoders(_: &VideoEncoderConfig) -> Vec<Box<dyn VideoEncoder>> {
    Vec::new()
}

/// `Prefer` always yields an encoder that signals the color description:
/// a hardware one, or the native one where the host has none.
#[test]
fn a_preferred_encoder_always_signals_the_color_description() {
    let limits = Limits::default();
    let mut rate = 2_000_000_u32.to_be_bytes().to_vec();
    rate.extend_from_slice(&30_u32.to_be_bytes());
    let configuration = VideoEncoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain,
        coded_dimensions: VideoDimensions::new(256, 144, &limits).unwrap(),
        input_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Prefer,
        timescale: 30,
        frame_duration: 1,
        configuration: rate,
        color_description: Some(ColorDescription::HDR10),
    };
    let encoder = native_hevc_video_encoder_factory()
        .create(&configuration, &limits)
        .unwrap();
    assert_eq!(
        sps_color(&encoder.config().decoder_config),
        Some((9, 16, 9, false)),
        "{}",
        encoder.backend_name()
    );
}
