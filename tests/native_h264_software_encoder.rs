//! `put(n)` through the native H.264 encoder under `HardwarePreference::Avoid`
//! writes an MP4 that FFmpeg plays: a Constrained Baseline (CAVLC) or Main
//! (CABAC) `avc1` track that decodes close to the source frames, with the Opus audio beside it covering
//! the same span.

use std::future::Future;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};
use zvidlib::io::MemorySink;
use zvidlib::{
    AudioBuffer, AudioDrain, AudioEncoder, AudioEncoderConfig, AudioEncoderFactory,
    AudioEncoderFormat, Codec, CodecProfile, ColorRange, CpuFrameSource, EncodedSample,
    EncoderConfig, EncoderFuture, FrameIndex, FrameRate, FrameSource, HardwarePreference, Limits,
    MediaOutput, Orientation, OutputOptions, PixelFormat, Plane, Timeline, VideoDimensions,
    VideoEncoder, VideoEncoderConfig, VideoEncoderFactory, VideoEncoderFormat, VideoFrame,
    native_h264_video_encoder_factory, native_opus_audio_encoder_factory,
};

/// Not a multiple of 16 on either axis, so the stream crops.
const WIDTH: u32 = 100;
const HEIGHT: u32 = 58;
const FRAMES: u64 = 45;
const RATE: u32 = 30;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
    }
}

/// `MediaOutput` takes its encoders by value; the factories return boxes.
struct BoxedVideoEncoder(Box<dyn VideoEncoder>);

impl VideoEncoder for BoxedVideoEncoder {
    fn config(&self) -> &EncoderConfig {
        self.0.config()
    }

    fn format(&self) -> VideoEncoderFormat {
        self.0.format()
    }

    fn encode<'a>(
        &'a mut self,
        index: FrameIndex,
        frame: FrameSource<'a>,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        self.0.encode(index, frame)
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, Vec<EncodedSample>> {
        self.0.finish()
    }
}

/// The audio counterpart to [`BoxedVideoEncoder`].
struct BoxedAudioEncoder(Box<dyn AudioEncoder>);

impl AudioEncoder for BoxedAudioEncoder {
    fn config(&self) -> &EncoderConfig {
        self.0.config()
    }

    fn format(&self) -> AudioEncoderFormat {
        self.0.format()
    }

    fn encode<'a>(
        &'a mut self,
        index: FrameIndex,
        buffer: AudioBuffer,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        self.0.encode(index, buffer)
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, AudioDrain> {
        self.0.finish()
    }
}

fn ffmpeg_available() -> bool {
    ["ffmpeg", "ffprobe"].iter().all(|tool| {
        Command::new(tool)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    })
}

/// A smooth moving scene: a color gradient drifting by fractional samples and
/// a bright block crossing it.
fn source_rgba(index: u64) -> Vec<u8> {
    let t = index as f64;
    (0..HEIGHT)
        .flat_map(|y| {
            (0..WIDTH).flat_map(move |x| {
                let (fx, fy) = (f64::from(x) + t * 1.5, f64::from(y) + t * 0.5);
                let block = (f64::from(x) - t * 2.0).rem_euclid(f64::from(WIDTH)) < 20.0
                    && (20..40).contains(&y);
                if block {
                    [230, 200, 40, 255]
                } else {
                    [
                        (128.0 + 90.0 * (fx * 0.06).sin()) as u8,
                        (128.0 + 80.0 * (fy * 0.09).cos()) as u8,
                        (100.0 + (fx + fy) * 0.5) as u8,
                        255,
                    ]
                }
            })
        })
        .collect()
}

fn record(profile: CodecProfile, configuration: Vec<u8>) -> Vec<u8> {
    block_on(async {
        let limits = Limits::default();
        let dimensions = VideoDimensions::new(WIDTH, HEIGHT, &limits).unwrap();
        let timeline = Timeline::new(FrameRate::new(RATE, 1).unwrap(), 48_000).unwrap();
        let video = native_h264_video_encoder_factory()
            .create(
                &VideoEncoderConfig {
                    codec: Codec::H264,
                    profile,
                    coded_dimensions: dimensions,
                    input_format: PixelFormat::Rgba8,
                    color_range: ColorRange::Limited,
                    hardware: HardwarePreference::Avoid,
                    timescale: RATE,
                    frame_duration: 1,
                    configuration,
                },
                &limits,
            )
            .unwrap();
        let audio = native_opus_audio_encoder_factory()
            .create(
                &AudioEncoderConfig {
                    codec: Codec::Opus,
                    profile: CodecProfile::Opus,
                    sample_rate: 48_000,
                    channels: 2,
                    timescale: 48_000,
                    configuration: Vec::new(),
                },
                &limits,
            )
            .unwrap();
        let mut output = MediaOutput::new(
            MemorySink::new(),
            BoxedVideoEncoder(video),
            BoxedAudioEncoder(audio),
            timeline,
            OutputOptions::default(),
        )
        .await
        .unwrap();
        for index in 0..FRAMES {
            let frame = VideoFrame::new(
                dimensions,
                PixelFormat::Rgba8,
                ColorRange::Limited,
                vec![Plane {
                    data: source_rgba(index),
                    stride: WIDTH as usize * 4,
                }],
                &limits,
            )
            .unwrap();
            output
                .put_video(
                    FrameIndex(index),
                    FrameSource::Cpu(CpuFrameSource {
                        frame: &frame,
                        orientation: Orientation::TopLeft,
                    }),
                )
                .await
                .unwrap();
            let range = timeline
                .audio_interval_for_frame(FrameIndex(index))
                .unwrap();
            let pcm = (range.start..range.end)
                .flat_map(|i| {
                    let s = 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin();
                    [s, s]
                })
                .collect();
            output
                .put_audio(
                    FrameIndex(index),
                    AudioBuffer::new(range, 48_000, 2, pcm, &limits).unwrap(),
                )
                .await
                .unwrap();
        }
        output.finish().await.unwrap().into_inner()
    })
}

fn write_temp(bytes: &[u8], name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("zvidlib-{}-{name}", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

fn ffprobe(path: &std::path::Path, stream: &str, entries: &str) -> Vec<String> {
    let output = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", stream, "-show_entries"])
        .arg(format!("stream={entries}"))
        .args(["-of", "default=noprint_wrappers=1:nokey=1"])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}

/// PSNR, in decibels, of every decoded RGB frame against its source.
fn decoded_psnr(path: &std::path::Path) -> Vec<f64> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:V", "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .output()
        .unwrap();
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "ffmpeg reported: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let frame_bytes = (WIDTH * HEIGHT * 4) as usize;
    assert_eq!(output.stdout.len(), frame_bytes * FRAMES as usize);
    output
        .stdout
        .chunks(frame_bytes)
        .enumerate()
        .map(|(index, decoded)| {
            let source = source_rgba(index as u64);
            let (mut error, mut count) = (0.0, 0.0);
            for (d, s) in decoded.chunks(4).zip(source.chunks(4)) {
                for channel in 0..3 {
                    let diff = f64::from(d[channel]) - f64::from(s[channel]);
                    error += diff * diff;
                    count += 1.0;
                }
            }
            10.0 * (255.0 * 255.0 / (error / count).max(1e-9)).log10()
        })
        .collect()
}

#[test]
fn put_writes_an_h264_mp4_ffmpeg_decodes_close_to_the_source() {
    if !ffmpeg_available() {
        eprintln!("skipping the H.264 MP4 check because ffmpeg is unavailable");
        return;
    }
    // The default quality, then a fine fixed QP, each with its own bound. RGB
    // PSNR tops out near 39 dB even at fine quantizers, because 4:2:0 halves
    // the chroma resolution.
    // Baseline streams are CAVLC coded and Main streams CABAC coded.
    for (profile, name) in [
        (CodecProfile::H264Baseline, "Constrained Baseline"),
        (CodecProfile::H264Main, "Main"),
    ] {
        for (configuration, bound) in [(Vec::new(), 33.0), (vec![14], 37.0)] {
            let path = write_temp(&record(profile, configuration.clone()), "h264.mp4");
            let video = ffprobe(&path, "v:0", "codec_name,profile,width,height,nb_frames");
            assert_eq!(
                video,
                ["h264", name, "100", "58", "45"],
                "{profile:?} {configuration:?}"
            );
            let psnr = decoded_psnr(&path);
            let worst = psnr.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(
                worst >= bound,
                "{profile:?} {configuration:?}: worst frame PSNR {worst:.2} dB, all {psnr:?}"
            );
            std::fs::remove_file(&path).unwrap();
        }
    }
}

#[test]
fn audio_and_video_cover_the_same_span() {
    if !ffmpeg_available() {
        eprintln!("skipping the H.264 MP4 check because ffmpeg is unavailable");
        return;
    }
    let path = write_temp(
        &record(CodecProfile::H264Baseline, Vec::new()),
        "h264-av.mp4",
    );
    let video = ffprobe(&path, "v:0", "start_time,duration");
    let audio = ffprobe(&path, "a:0", "codec_name,start_time,duration");
    std::fs::remove_file(&path).unwrap();
    let seconds = |text: &str| text.parse::<f64>().unwrap();
    assert_eq!(audio[0], "opus");
    assert_eq!(seconds(&video[0]), 0.0);
    assert!(
        (seconds(&video[1]) - 1.5).abs() < 1e-6,
        "video lasts {}",
        video[1]
    );
    assert!(
        seconds(&audio[1]).abs() < 1e-3,
        "audio starts at {}",
        audio[1]
    );
    assert!(
        (seconds(&audio[2]) - seconds(&video[1])).abs() < 1.0 / f64::from(RATE),
        "audio lasts {} against video {}",
        audio[2],
        video[1]
    );
}
