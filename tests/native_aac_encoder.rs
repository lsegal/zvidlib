//! The default AAC encoder - AudioToolbox on macOS, Media Foundation on
//! Windows, and zvidlib's pure-Rust encoder elsewhere (#704). Its impulse
//! tests are what hold each backend's reported priming and padding to the
//! access units it actually emits (#488).

#![cfg(not(target_arch = "wasm32"))]

mod encoder_support;

use encoder_support::{BoxedAudioEncoder, BoxedVideoEncoder};
use std::f32::consts::PI;
use std::future::Future;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use zvidlib::io::{MemorySink, MemorySource};
use zvidlib::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib::{
    AacSampleReader, CancellationToken, Mp4Demuxer, Mp4DemuxerOptions, NativeAacDecoder, TrackKind,
    WebmDemuxer, WebmDemuxerOptions, WebmMuxer,
};
use zvidlib::{
    AudioBuffer, AudioEncoderConfig, AudioEncoderFactory, Codec, CodecProfile, ColorRange,
    CpuFrameSource, FrameIndex, FrameRate, FrameSource, HardwarePreference, Limits, MediaOutput,
    Orientation, OutputOptions, PixelFormat, Plane, SampleRange, Timeline, VideoDimensions,
    VideoEncoderConfig, VideoEncoderFactory, VideoFrame, native_aac_audio_encoder_factory,
    native_av1_video_encoder_factory,
};

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    loop {
        match Pin::new(&mut future).poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

fn sine_wave(range: SampleRange, sample_rate: u32, channels: u16, frequency: f32) -> AudioBuffer {
    let frames = usize::try_from(range.len()).unwrap();
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    for frame in 0..frames {
        let t = (range.start + frame as u64) as f32 / sample_rate as f32;
        let value = (2.0 * PI * frequency * t).sin() * 0.25;
        for _ in 0..channels {
            samples.push(value);
        }
    }
    AudioBuffer::new(range, sample_rate, channels, samples, &Limits::default()).unwrap()
}

/// Mux a few frames of synthesized video and a 440 Hz sine tone through
/// [`MediaOutput`] with the native AAC-LC encoder, and hand the
/// resulting MP4 to an independent ffmpeg to decode both tracks end to end -
/// the audio counterpart to `native_av1_output_decodes_with_independent_ffmpeg`.
#[test]
fn native_aac_output_decodes_with_independent_ffmpeg() {
    if !tool_available("ffmpeg") || !tool_available("ffprobe") {
        eprintln!("skipping independent AAC decode because ffmpeg/ffprobe is unavailable");
        return;
    }

    let limits = Limits::default();
    let sample_rate = 48_000_u32;
    let channels = 2_u16;

    let audio_configuration = AudioEncoderConfig {
        codec: Codec::Aac,
        profile: CodecProfile::AacLowComplexity,
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration: Vec::new(),
    };
    let audio_factory = native_aac_audio_encoder_factory();
    let audio_encoder =
        BoxedAudioEncoder(audio_factory.create(&audio_configuration, &limits).unwrap());

    let dimensions = VideoDimensions::new(16, 16, &limits).unwrap();
    let video_configuration = VideoEncoderConfig {
        codec: Codec::Av1,
        profile: CodecProfile::Av1Main,
        coded_dimensions: dimensions,
        input_format: PixelFormat::Gray8,
        color_range: ColorRange::Full,
        hardware: HardwarePreference::Avoid,
        timescale: 30,
        frame_duration: 1,
        configuration: Vec::new(),
        color_description: None,
    };
    let video_factory = native_av1_video_encoder_factory();
    let video_encoder =
        BoxedVideoEncoder(video_factory.create(&video_configuration, &limits).unwrap());

    let timeline = Timeline::new(FrameRate::new(30, 1).unwrap(), sample_rate).unwrap();
    let mut output = block_on(MediaOutput::new(
        MemorySink::new(),
        video_encoder,
        audio_encoder,
        timeline,
        OutputOptions::default(),
    ))
    .unwrap();

    let samples_per_video_frame = u64::from(sample_rate / 30);
    for index in 0..6_u64 {
        let pixels = (0..dimensions.height)
            .flat_map(|y| {
                (0..dimensions.width)
                    .map(move |x| ((x * 11 + y * 17 + index as u32 * 29) & 0xff) as u8)
            })
            .collect::<Vec<_>>();
        let frame = VideoFrame::new(
            dimensions,
            PixelFormat::Gray8,
            ColorRange::Full,
            vec![Plane {
                data: pixels,
                stride: dimensions.width as usize,
            }],
            &limits,
        )
        .unwrap();
        block_on(output.put_video(
            FrameIndex(index),
            FrameSource::Cpu(CpuFrameSource {
                frame: &frame,
                orientation: Orientation::TopLeft,
            }),
        ))
        .unwrap();

        let start = index * samples_per_video_frame;
        let range = SampleRange::new(start, start + samples_per_video_frame).unwrap();
        let buffer = sine_wave(range, sample_rate, channels, 440.0);
        block_on(output.put_audio(FrameIndex(index), buffer)).unwrap();
    }

    let bytes = block_on(output.finish()).unwrap().into_inner();
    assert!(!bytes.is_empty(), "the muxed MP4 must not be empty");

    let path = std::env::temp_dir().join(format!(
        "zvidlib-native-aac-encoder-test-{}.mp4",
        std::process::id()
    ));
    std::fs::write(&path, &bytes).unwrap();

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&path)
        .output();
    let decode = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-f", "null", "-"])
        .output();
    let _ = std::fs::remove_file(&path);

    let probe = probe.unwrap();
    assert!(
        probe.status.success(),
        "ffprobe could not inspect the audio track: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let probe_output = String::from_utf8_lossy(&probe.stdout);
    assert!(
        probe_output.contains("codec_name=aac"),
        "expected an AAC audio track, ffprobe reported: {probe_output}"
    );
    assert!(
        probe_output.contains(&format!("sample_rate={sample_rate}")),
        "expected sample rate {sample_rate}, ffprobe reported: {probe_output}"
    );
    assert!(
        probe_output.contains(&format!("channels={channels}")),
        "expected {channels} channels, ffprobe reported: {probe_output}"
    );

    let decode = decode.unwrap();
    assert!(
        decode.status.success(),
        "independent ffmpeg decode failed: {}",
        String::from_utf8_lossy(&decode.stderr)
    );
}

/// The container an impulse test muxes into.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Muxed {
    Mp4,
    /// Matroska, as `A_AAC` with its `CodecDelay` and `DiscardPadding` (#1035).
    Matroska,
}

/// Encodes `total_frames` of silence with a single full-scale-ish impulse at
/// `impulse_frame` through the native AAC encoder at `profile`, and muxes the
/// access units and the encoder's own gapless metadata into an MP4.
fn encode_impulse_mp4(
    profile: CodecProfile,
    sample_rate: u32,
    channels: u16,
    total_frames: u64,
    impulse_frame: u64,
    configuration: Vec<u8>,
) -> Vec<u8> {
    encode_impulse(
        Muxed::Mp4,
        profile,
        sample_rate,
        channels,
        total_frames,
        impulse_frame,
        configuration,
    )
}

/// [`encode_impulse_mp4`], muxing into `container`.
fn encode_impulse(
    container: Muxed,
    profile: CodecProfile,
    sample_rate: u32,
    channels: u16,
    total_frames: u64,
    impulse_frame: u64,
    configuration: Vec<u8>,
) -> Vec<u8> {
    let limits = Limits::default();
    let audio_configuration = AudioEncoderConfig {
        codec: Codec::Aac,
        profile,
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration,
    };
    let mut encoder = native_aac_audio_encoder_factory()
        .create(&audio_configuration, &limits)
        .unwrap();

    // Deliberately not a multiple of the 1024-frame AAC frame, so buffers
    // straddle access units and the stream ends on a partial frame.
    let chunk = 1_000_u64;
    let mut packets = Vec::new();
    let mut start = 0;
    while start < total_frames {
        let end = (start + chunk).min(total_frames);
        let range = SampleRange::new(start, end).unwrap();
        let mut samples =
            vec![0.0_f32; usize::try_from((end - start) * u64::from(channels)).unwrap()];
        if (start..end).contains(&impulse_frame) {
            let offset = usize::try_from(impulse_frame - start).unwrap() * usize::from(channels);
            samples[offset..offset + usize::from(channels)].fill(0.9);
        }
        let buffer = AudioBuffer::new(range, sample_rate, channels, samples, &limits).unwrap();
        packets.extend(block_on(encoder.encode(FrameIndex(start / chunk), buffer)).unwrap());
        start = end;
    }
    let drain = block_on(encoder.finish()).unwrap();
    packets.extend(drain.samples);
    let encoded_frames = packets
        .iter()
        .map(|packet| u64::from(packet.duration))
        .sum::<u64>();
    assert_eq!(
        encoded_frames,
        u64::from(drain.gapless.priming) + total_frames + u64::from(drain.gapless.padding),
        "the reported priming and padding must account for exactly the emitted access units"
    );

    let tracks = vec![Mp4TrackConfig {
        encoder: encoder.config().clone(),
        format: Mp4TrackFormat::Audio { channels },
    }];
    if container == Muxed::Matroska {
        let mut muxer = block_on(WebmMuxer::new(MemorySink::new(), tracks, packets.len())).unwrap();
        for packet in packets {
            block_on(muxer.write_sample(0, packet)).unwrap();
        }
        muxer.set_audio_gapless(0, drain.gapless).unwrap();
        return block_on(muxer.finish()).unwrap().into_inner();
    }
    let mut muxer = block_on(Mp4Muxer::new(MemorySink::new(), tracks, packets.len())).unwrap();
    for packet in packets {
        block_on(muxer.write_sample(0, packet)).unwrap();
    }
    muxer.set_audio_gapless(0, drain.gapless).unwrap();
    block_on(muxer.finish()).unwrap().into_inner()
}

/// Encodes an impulse as [`encode_impulse`] does into `container`, then
/// demuxes and decodes it back: through the MP4 edit list, or a Matroska
/// track's `CodecDelay` and `DiscardPadding`. Returns the decoded presentation
/// length and the frame holding the loudest decoded sample.
fn encode_impulse_and_find_it_in(
    container: Muxed,
    profile: CodecProfile,
    sample_rate: u32,
    channels: u16,
    total_frames: u64,
    impulse_frame: u64,
    configuration: Vec<u8>,
) -> (u64, u64) {
    let limits = Limits::default();
    let bytes = encode_impulse(
        container,
        profile,
        sample_rate,
        channels,
        total_frames,
        impulse_frame,
        configuration,
    );
    let source = MemorySource::new(bytes);
    let (track, timing) = if container == Muxed::Matroska {
        let demuxer = block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default())).unwrap();
        assert_eq!(demuxer.doc_type, "matroska");
        let track = demuxer
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Audio)
            .unwrap()
            .clone();
        let timing = demuxer.audio_timing(track.id).unwrap();
        (track, timing)
    } else {
        let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = movie
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Audio)
            .unwrap()
            .clone();
        let timing = track.audio_timing(movie.movie_timescale).unwrap();
        (track, timing)
    };
    let track = &track;
    let config = track.aac_config().unwrap();
    assert_eq!(config.sample_rate, sample_rate);
    assert_eq!(config.channels, channels);
    let encoded = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
    let decoder = NativeAacDecoder::new(&config, limits).unwrap();
    let mut reader =
        AacSampleReader::new(decoder, encoded, sample_rate, channels, timing, 1, limits).unwrap();
    let length = reader.presentation_length();
    let decoded = reader
        .get_range(
            SampleRange::new(0, length).unwrap(),
            &CancellationToken::new(),
        )
        .unwrap();
    let loudest = decoded
        .samples
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(index, _)| (index / usize::from(channels)) as u64)
        .unwrap();
    (length, loudest)
}

fn assert_impulse_round_trips(sample_rate: u32, channels: u16, configuration: Vec<u8>) {
    assert_profile_impulse_round_trips(
        CodecProfile::AacLowComplexity,
        sample_rate,
        channels,
        configuration,
    );
}

fn assert_profile_impulse_round_trips(
    profile: CodecProfile,
    sample_rate: u32,
    channels: u16,
    configuration: Vec<u8>,
) {
    // Two seconds with the impulse at one: well clear of both ends, so neither
    // the encoder's priming nor its end padding can hide or clip it.
    assert_impulse_round_trips_over(
        profile,
        sample_rate,
        channels,
        u64::from(sample_rate) * 2,
        configuration,
    );
}

/// An impulse halfway through `total_frames` decodes back in place, and the
/// presentation is exactly `total_frames` long.
fn assert_impulse_round_trips_over(
    profile: CodecProfile,
    sample_rate: u32,
    channels: u16,
    total_frames: u64,
    configuration: Vec<u8>,
) {
    assert_impulse_round_trips_through(
        Muxed::Mp4,
        profile,
        sample_rate,
        channels,
        total_frames,
        configuration,
    );
}

/// [`assert_impulse_round_trips_over`] through `container`.
fn assert_impulse_round_trips_through(
    container: Muxed,
    profile: CodecProfile,
    sample_rate: u32,
    channels: u16,
    total_frames: u64,
    configuration: Vec<u8>,
) {
    let impulse_frame = total_frames / 2;
    let (length, loudest) = encode_impulse_and_find_it_in(
        container,
        profile,
        sample_rate,
        channels,
        total_frames,
        impulse_frame,
        configuration,
    );
    assert_eq!(
        length, total_frames,
        "gapless trimming must present exactly the encoded input"
    );
    assert!(
        loudest.abs_diff(impulse_frame) <= 16,
        "an impulse at frame {impulse_frame} decoded at frame {loudest} \
         ({container:?}, {profile:?}, {sample_rate} Hz, {channels} channels)"
    );
}

/// Issue #488's acceptance test: an impulse at one second decodes within 16
/// samples of frame 48,000 after a round trip through the MP4 muxer and
/// demuxer, which only holds if the encoder's reported priming is its real
/// delay and its padding matches the access units it emitted.
#[test]
fn native_aac_impulse_survives_mux_and_demux_at_48k_stereo() {
    assert_impulse_round_trips(48_000, 2, Vec::new());
}

#[test]
fn native_aac_impulse_survives_mux_and_demux_at_44_1k_mono() {
    assert_impulse_round_trips(44_100, 1, Vec::new());
}

#[test]
fn native_aac_impulse_survives_mux_and_demux_at_a_requested_bit_rate() {
    assert_impulse_round_trips(48_000, 2, 128_000_u32.to_be_bytes().to_vec());
}

/// Whether this target has a platform encoder for HE-AAC `profile` at
/// `sample_rate`/`channels`. macOS must; any other target without one must
/// report the profile unsupported rather than fall back to the pure-Rust
/// AAC-LC encoder.
fn high_efficiency_available(profile: CodecProfile, sample_rate: u32, channels: u16) -> bool {
    let configuration = AudioEncoderConfig {
        codec: Codec::Aac,
        profile,
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration: Vec::new(),
    };
    let support = native_aac_audio_encoder_factory().capability(&configuration);
    // AudioToolbox always takes HE-AAC at the rates these tests use, so a
    // skip there would hide a broken backend. Windows is only probed: the
    // AAC encoder MFT on the `windows-latest` runners rejects the HE-AAC
    // profile indications and reports `HardwareUnavailable`, which must then
    // surface as `Unsupported` rather than AAC-LC.
    if cfg!(target_os = "macos") {
        assert!(
            support.is_supported(),
            "the platform encoder encodes {profile:?}: {support:?}"
        );
    }
    if !support.is_supported() {
        let error = native_aac_audio_encoder_factory()
            .create(&configuration, &Limits::default())
            .err()
            .expect("an unsupported HE-AAC configuration must not create an encoder");
        assert_eq!(error.kind(), zvidlib::ErrorKind::Unsupported, "{error}");
        eprintln!("skipping {profile:?}: no platform encoder here ({support:?})");
    }
    support.is_supported()
}

/// Issue #1000: HE-AAC v1's reported priming, which includes the SBR
/// decoder's extra delay, keeps an impulse in place after a round trip.
#[test]
fn native_he_aac_impulse_survives_mux_and_demux_at_48k_stereo() {
    if high_efficiency_available(CodecProfile::AacHighEfficiency, 48_000, 2) {
        assert_profile_impulse_round_trips(CodecProfile::AacHighEfficiency, 48_000, 2, Vec::new());
    }
}

#[test]
fn native_he_aac_impulse_survives_mux_and_demux_at_44_1k_mono() {
    if high_efficiency_available(CodecProfile::AacHighEfficiency, 44_100, 1) {
        assert_profile_impulse_round_trips(CodecProfile::AacHighEfficiency, 44_100, 1, Vec::new());
    }
}

#[test]
fn native_he_aac_v2_impulse_survives_mux_and_demux_at_48k_stereo() {
    if high_efficiency_available(CodecProfile::AacHighEfficiencyV2, 48_000, 2) {
        assert_profile_impulse_round_trips(
            CodecProfile::AacHighEfficiencyV2,
            48_000,
            2,
            Vec::new(),
        );
    }
}

/// Issue #1000: however the input ends against HE-AAC's 2048-frame access
/// units, the stream holds every input frame past the encoder's and the SBR
/// decoder's delay, and trims back to exactly the input.
#[test]
fn native_he_aac_trims_sample_exact_at_any_length() {
    for profile in [
        CodecProfile::AacHighEfficiency,
        CodecProfile::AacHighEfficiencyV2,
    ] {
        if !high_efficiency_available(profile, 48_000, 2) {
            continue;
        }
        for total_frames in [1_000, 2_047, 2_048, 4_095, 5_185, 9_999] {
            assert_impulse_round_trips_over(profile, 48_000, 2, total_frames, Vec::new());
        }
    }
}

/// Issue #1000: an independent FFmpeg reads an HE-AAC track zvidlib wrote as
/// HE-AAC at the output rate, and its edit list trims FFmpeg's decode to the
/// input sample for sample.
#[test]
fn native_he_aac_decodes_sample_exact_with_independent_ffmpeg() {
    if !tool_available("ffmpeg") || !tool_available("ffprobe") {
        eprintln!("skipping independent HE-AAC decode because ffmpeg/ffprobe is unavailable");
        return;
    }
    for (profile, ffprobe_profile) in [
        (CodecProfile::AacHighEfficiency, "profile=HE-AAC\n"),
        (CodecProfile::AacHighEfficiencyV2, "profile=HE-AACv2\n"),
    ] {
        if !high_efficiency_available(profile, 48_000, 2) {
            continue;
        }
        let bytes = encode_impulse_mp4(profile, 48_000, 2, 96_000, 48_000, Vec::new());
        let path = std::env::temp_dir().join(format!(
            "zvidlib-he-aac-{profile:?}-{}.mp4",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let probe = Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "a:0", "-show_entries"])
            .arg("stream=codec_name,profile,sample_rate,channels")
            .args(["-of", "default=noprint_wrappers=1"])
            .arg(&path)
            .output()
            .unwrap();
        let decode = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&path)
            .args(["-f", "f32le", "-"])
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        let probe = String::from_utf8_lossy(&probe.stdout).into_owned();
        for expected in [
            "codec_name=aac\n",
            ffprobe_profile,
            "sample_rate=48000\n",
            "channels=2\n",
        ] {
            assert!(
                probe.contains(expected),
                "{profile:?}: ffprobe reported {probe}"
            );
        }
        assert!(
            decode.status.success(),
            "{profile:?}: {}",
            String::from_utf8_lossy(&decode.stderr)
        );
        let samples: Vec<f32> = decode
            .stdout
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(
            samples.len(),
            96_000 * 2,
            "{profile:?}: FFmpeg's trimmed length"
        );
        let loudest = samples
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(index, _)| index / 2)
            .unwrap();
        assert!(
            loudest.abs_diff(48_000) <= 16,
            "{profile:?}: FFmpeg decoded the impulse at frame {loudest}"
        );
    }
}

/// Issue #1035: AAC-LC, HE-AAC and HE-AAC v2 written to Matroska keep an
/// impulse in place and trim to exactly the input through zvidlib's own
/// demuxer, from the track's `CodecDelay` and last block's `DiscardPadding`.
#[test]
fn native_aac_impulse_survives_matroska_mux_and_demux() {
    for (profile, sample_rate, channels) in [
        (CodecProfile::AacLowComplexity, 48_000, 2),
        (CodecProfile::AacLowComplexity, 44_100, 1),
        (CodecProfile::AacHighEfficiency, 48_000, 2),
        (CodecProfile::AacHighEfficiency, 44_100, 1),
        (CodecProfile::AacHighEfficiencyV2, 48_000, 2),
    ] {
        if profile != CodecProfile::AacLowComplexity
            && !high_efficiency_available(profile, sample_rate, channels)
        {
            continue;
        }
        for total_frames in [u64::from(sample_rate) * 2, 9_999] {
            assert_impulse_round_trips_through(
                Muxed::Matroska,
                profile,
                sample_rate,
                channels,
                total_frames,
                Vec::new(),
            );
        }
    }
}

/// Issue #1035: an independent FFmpeg reads each AAC profile zvidlib wrote to
/// Matroska with the right codec, profile, output sample rate and channel
/// count, and trims its decode to the input sample for sample.
#[test]
fn native_aac_matroska_decodes_sample_exact_with_independent_ffmpeg() {
    if !tool_available("ffmpeg") || !tool_available("ffprobe") {
        eprintln!("skipping independent Matroska AAC probe because ffmpeg/ffprobe is unavailable");
        return;
    }
    for (profile, ffprobe_profile) in [
        (CodecProfile::AacLowComplexity, "profile=LC\n"),
        (CodecProfile::AacHighEfficiency, "profile=HE-AAC\n"),
        (CodecProfile::AacHighEfficiencyV2, "profile=HE-AACv2\n"),
    ] {
        if profile != CodecProfile::AacLowComplexity
            && !high_efficiency_available(profile, 48_000, 2)
        {
            continue;
        }
        let bytes = encode_impulse(
            Muxed::Matroska,
            profile,
            48_000,
            2,
            96_000,
            48_000,
            Vec::new(),
        );
        let path = std::env::temp_dir().join(format!(
            "zvidlib-matroska-aac-{profile:?}-{}.mkv",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let probe = Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "a:0", "-show_entries"])
            .arg("stream=codec_name,profile,sample_rate,channels")
            .args(["-of", "default=noprint_wrappers=1"])
            .arg(&path)
            .output()
            .unwrap();
        let decode = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&path)
            .args(["-f", "f32le", "-"])
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        let probe = String::from_utf8_lossy(&probe.stdout).into_owned();
        for expected in [
            "codec_name=aac\n",
            ffprobe_profile,
            "sample_rate=48000\n",
            "channels=2\n",
        ] {
            assert!(
                probe.contains(expected),
                "{profile:?}: ffprobe reported {probe}"
            );
        }
        assert!(
            decode.status.success(),
            "{profile:?}: {}",
            String::from_utf8_lossy(&decode.stderr)
        );
        let samples: Vec<f32> = decode
            .stdout
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(
            samples.len(),
            96_000 * 2,
            "{profile:?}: FFmpeg's length trimmed by CodecDelay and DiscardPadding"
        );
        let loudest = samples
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(index, _)| index / 2)
            .unwrap();
        assert!(
            loudest.abs_diff(48_000) <= 16,
            "{profile:?}: FFmpeg decoded the impulse at frame {loudest}"
        );
    }
}
