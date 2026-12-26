//! The AC-3 encoder end to end: zvidlib's decoder and FFmpeg decode every
//! frame it writes, CRCs included, to audio within a stated SNR of the
//! input, at every layout, sample rate and bit rate it takes.

use std::future::Future;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use zvidlib_ac3_decoder::{AC3_PREROLL_PACKETS, SoftwareAc3Decoder, parse_ac3_frame_header};
use zvidlib_ac3_encoder::{AC3_FRAME_SAMPLES, ac3_audio_encoder_factory};
use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{
    Ac3Config, Mp4Demuxer, Mp4DemuxerOptions, WebmDemuxer, WebmDemuxerOptions, WebmMuxer,
};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    AudioBuffer, AudioDecoder, AudioEncoderConfig, AudioEncoderFactory, AudioGapless,
    AudioSampleReader, AudioTrackTiming, CancellationToken, Codec, CodecProfile,
    EncodedAudioSample, EncodedSample, EncoderConfig, FrameIndex, HardwarePreference, Limits,
    SampleRange,
};

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = Box::pin(future);
    loop {
        match Pin::new(&mut future).poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn config(sample_rate: u32, channels: u16, bit_rate: Option<u32>) -> AudioEncoderConfig {
    AudioEncoderConfig {
        codec: Codec::Ac3,
        profile: CodecProfile::Ac3,
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration: bit_rate
            .map(|rate| rate.to_be_bytes().to_vec())
            .unwrap_or_default(),
    }
}

/// Interleaved test audio: per channel, a different chord of tones with a
/// little noise, then a run of sharp clicks (to switch blocks), and a
/// stretch of silence. The LFE channel of a six-channel signal gets a
/// 60 Hz tone.
fn test_signal(frames: usize, channels: u16, sample_rate: u32) -> Vec<f32> {
    let mut state = 0x2545_f491_u32;
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    let rate = f64::from(sample_rate);
    for frame in 0..frames {
        let time = frame as f64 / rate;
        for channel in 0..channels {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = f64::from(state >> 8) / f64::from(1_u32 << 24) - 0.5;
            let value = if channels == 6 && channel == 3 {
                0.5 * (std::f64::consts::TAU * 60.0 * time).sin()
            } else {
                let base = 220.0 * f64::from(channel + 1);
                let tone = (std::f64::consts::TAU * base * time).sin()
                    + 0.5 * (std::f64::consts::TAU * base * 2.51 * time).sin()
                    + 0.25 * (std::f64::consts::TAU * 3_100.0 * time).sin();
                let phase = frame % (sample_rate as usize);
                let section = phase * 4 / sample_rate as usize;
                match section {
                    2 if phase % 4_000 < 40 => 0.8 * (1.0 - (phase % 4_000) as f64 / 40.0),
                    2 => 0.01 * noise,
                    3 if phase % (sample_rate as usize / 4) > sample_rate as usize / 8 => 0.0,
                    _ => 0.35 * tone + 0.01 * noise,
                }
            };
            samples.push(value as f32);
        }
    }
    samples
}

struct Encoded {
    config: EncoderConfig,
    frames: Vec<EncodedSample>,
    gapless: AudioGapless,
}

/// Encodes `pcm` in uneven chunks with the pure-Rust encoder.
fn encode(pcm: &[f32], sample_rate: u32, channels: u16, bit_rate: Option<u32>) -> Encoded {
    let factory = ac3_audio_encoder_factory(HardwarePreference::Avoid);
    let mut encoder = factory
        .create(&config(sample_rate, channels, bit_rate), &Limits::default())
        .expect("encoder");
    let width = usize::from(channels);
    let total = pcm.len() / width;
    let mut frames = Vec::new();
    let mut position = 0;
    let mut chunk = 1_000;
    while position < total {
        let end = (position + chunk).min(total);
        let buffer = AudioBuffer::new(
            SampleRange::new(position as u64, end as u64).unwrap(),
            sample_rate,
            channels,
            pcm[position * width..end * width].to_vec(),
            &Limits::default(),
        )
        .unwrap();
        frames.extend(block_on(encoder.encode(FrameIndex(0), buffer)).expect("encode"));
        position = end;
        chunk = chunk * 7 % 4_093 + 300;
    }
    let drain = block_on(encoder.finish()).expect("finish");
    frames.extend(drain.samples);
    Encoded {
        config: encoder.config().clone(),
        frames,
        gapless: drain.gapless,
    }
}

/// Decodes the frames with zvidlib's decoder and trims the encoder delay
/// and padding, so the result lines up with the input.
fn decode(encoded: &Encoded, sample_rate: u32, channels: u16) -> Vec<f32> {
    let mut decoder = SoftwareAc3Decoder::new(channels, sample_rate, Limits::default()).unwrap();
    let mut pcm = Vec::new();
    for (index, frame) in encoded.frames.iter().enumerate() {
        let start = index as u64 * u64::from(AC3_FRAME_SAMPLES);
        assert_eq!(frame.dts, start as i64);
        assert_eq!(frame.duration, AC3_FRAME_SAMPLES);
        let sample = EncodedAudioSample {
            decoded_range: SampleRange::new(start, start + u64::from(AC3_FRAME_SAMPLES)).unwrap(),
            data: frame.data.clone(),
        };
        let buffer = decoder
            .decode(&sample, &CancellationToken::new())
            .unwrap_or_else(|error| panic!("frame {index}: {error}"));
        pcm.extend(buffer.samples);
    }
    let width = usize::from(channels);
    let priming = encoded.gapless.priming as usize * width;
    let padding = encoded.gapless.padding as usize * width;
    pcm[priming..pcm.len() - padding].to_vec()
}

/// The SNR in dB of each channel of `decoded` against `input`.
fn snr(input: &[f32], decoded: &[f32], channels: u16) -> Vec<f64> {
    assert_eq!(input.len(), decoded.len());
    let width = usize::from(channels);
    (0..width)
        .map(|channel| {
            let (mut signal, mut noise) = (0.0_f64, 0.0_f64);
            for (a, b) in input.iter().zip(decoded).skip(channel).step_by(width) {
                signal += f64::from(*a).powi(2);
                noise += f64::from(a - b).powi(2);
            }
            10.0 * (signal / noise.max(1e-20)).log10()
        })
        .collect()
}

/// Encodes `seconds` of the test signal and decodes it with zvidlib's
/// decoder, checking the stream's framing on the way: every frame is a
/// sync frame of the configured rate, layout and bit rate.
fn round_trip(sample_rate: u32, channels: u16, bit_rate: u32, seconds: f64) -> (Encoded, Vec<f64>) {
    let frames = (f64::from(sample_rate) * seconds) as usize;
    let input = test_signal(frames, channels, sample_rate);
    let encoded = encode(&input, sample_rate, channels, Some(bit_rate));
    let config = Ac3Config::from_dac3(&encoded.config.decoder_config).unwrap();
    assert_eq!(
        (config.sample_rate(), config.channels(), config.bit_rate()),
        (sample_rate, channels, bit_rate)
    );
    assert_eq!(encoded.gapless.priming, 256);
    let presented = frames as u64 + 256 + u64::from(encoded.gapless.padding);
    assert_eq!(presented, encoded.frames.len() as u64 * 1536);
    assert!(encoded.gapless.padding < 1536);
    for frame in &encoded.frames {
        let header = parse_ac3_frame_header(&frame.data).unwrap();
        assert_eq!(header.frame_bytes, frame.data.len());
        assert_eq!(
            (header.sample_rate, header.channels, header.bit_rate),
            (sample_rate, channels, bit_rate)
        );
        assert_eq!(Ac3Config::from_sync_frame(&frame.data).unwrap(), config);
    }
    let decoded = decode(&encoded, sample_rate, channels);
    let snr = snr(&input, &decoded, channels);
    (encoded, snr)
}

#[test]
fn stereo_round_trips_through_zvidlibs_decoder() {
    let (_, snr) = round_trip(48_000, 2, 192_000, 2.0);
    assert!(snr.iter().all(|&db| db > 30.0), "{snr:?}");
}

#[test]
fn surround_5_1_round_trips_through_zvidlibs_decoder() {
    let (_, snr) = round_trip(48_000, 6, 448_000, 1.5);
    // The LFE channel (index 3) gets the coarsest quantization.
    assert!(snr.iter().all(|&db| db > 24.0), "{snr:?}");
}

#[test]
fn every_layout_rate_and_bit_rate_decodes() {
    for channels in 1..=6 {
        for sample_rate in [32_000, 44_100, 48_000] {
            for bit_rate in [32_000, 96_000, 640_000] {
                // `round_trip` checks every frame decodes, CRCs included.
                let (_, snr) = round_trip(sample_rate, channels, bit_rate, 0.25);
                // Below 32 kb/s a channel is starved (FFmpeg's encoder
                // refuses such rates), so only decoding is checked there.
                if bit_rate / u32::from(channels) >= 32_000 {
                    assert!(
                        snr.iter().all(|&db| db > 15.0),
                        "{channels} channels {sample_rate} Hz {bit_rate} b/s: {snr:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn quality_grows_with_the_bit_rate() {
    let mut previous = 0.0;
    for bit_rate in [64_000, 128_000, 192_000, 320_000, 640_000] {
        let (_, snr) = round_trip(48_000, 2, bit_rate, 0.5);
        let mean = snr.iter().sum::<f64>() / snr.len() as f64;
        assert!(
            mean > previous,
            "{bit_rate} b/s: {mean} dB after {previous} dB"
        );
        previous = mean;
    }
}

#[test]
fn frames_at_44_1_khz_alternate_sizes_to_average_the_bit_rate() {
    let (encoded, _) = round_trip(44_100, 2, 192_000, 3.0);
    let sizes: std::collections::BTreeSet<usize> = encoded
        .frames
        .iter()
        .map(|frame| frame.data.len())
        .collect();
    assert_eq!(sizes.into_iter().collect::<Vec<_>>(), [834, 836]);
    let bytes: usize = encoded.frames.iter().map(|frame| frame.data.len()).sum();
    let seconds = encoded.frames.len() as f64 * 1536.0 / 44_100.0;
    let rate = bytes as f64 * 8.0 / seconds;
    assert!((rate - 192_000.0).abs() < 192.0, "{rate} b/s");
}

#[test]
fn an_impulse_comes_back_where_it_was() {
    let mut input = vec![0.0_f32; 10_000];
    input[5_000] = 0.9;
    let encoded = encode(&input, 48_000, 1, Some(192_000));
    let decoded = decode(&encoded, 48_000, 1);
    let peak = decoded
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap();
    assert_eq!(peak.0, 5_000);
    assert!(*peak.1 > 0.5, "{}", peak.1);
}

#[test]
fn out_of_range_input_is_clamped_and_nan_is_silence() {
    let input: Vec<f32> = (0..6_000)
        .map(|i| match i % 3 {
            0 => 4.0,
            1 => f32::NAN,
            _ => -4.0,
        })
        .collect();
    let encoded = encode(&input, 48_000, 2, None);
    let decoded = decode(&encoded, 48_000, 2);
    assert!(
        decoded
            .iter()
            .all(|sample| sample.is_finite() && sample.abs() < 2.0)
    );
}

#[test]
fn encoding_after_finish_fails_and_finish_is_idempotent() {
    let factory = ac3_audio_encoder_factory(HardwarePreference::Avoid);
    let mut encoder = factory
        .create(&config(48_000, 2, None), &Limits::default())
        .unwrap();
    let empty = block_on(encoder.finish()).unwrap();
    assert!(empty.samples.is_empty());
    assert_eq!(block_on(encoder.finish()).unwrap().samples.len(), 0);
    let buffer = AudioBuffer::new(
        SampleRange::new(0, 4).unwrap(),
        48_000,
        2,
        vec![0.0; 8],
        &Limits::default(),
    )
    .unwrap();
    assert!(block_on(encoder.encode(FrameIndex(0), buffer)).is_err());

    let mut encoder = factory
        .create(&config(48_000, 2, None), &Limits::default())
        .unwrap();
    let mono = AudioBuffer::new(
        SampleRange::new(0, 4).unwrap(),
        48_000,
        1,
        vec![0.0; 4],
        &Limits::default(),
    )
    .unwrap();
    assert!(block_on(encoder.encode(FrameIndex(0), mono)).is_err());
}

/// Muxes encoded frames into an MP4 and reads them back through
/// zvidlib's demuxer and decoder, trimmed by the edit list.
fn mp4_round_trip(encoded: &Encoded, channels: u16) -> (Vec<u8>, Vec<f32>) {
    let bytes = block_on(async {
        let mut muxer = Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: encoded.config.clone(),
                format: Mp4TrackFormat::Audio { channels },
            }],
            10_000,
        )
        .await
        .unwrap();
        for frame in &encoded.frames {
            muxer.write_sample(0, frame.clone()).await.unwrap();
        }
        muxer.set_audio_gapless(0, encoded.gapless).unwrap();
        muxer.finish().await.unwrap().into_inner()
    });
    let source = MemorySource::new(bytes.clone());
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = &movie.tracks[0];
    assert_eq!(track.codec, Codec::Ac3);
    assert_eq!(track.decoder_config, encoded.config.decoder_config);
    let packets = block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
    let timing = track.audio_timing(movie.movie_timescale).unwrap();
    (
        bytes,
        read_all(packets, timing, encoded.config.timescale, channels),
    )
}

fn read_all(
    packets: Vec<EncodedAudioSample>,
    timing: AudioTrackTiming,
    sample_rate: u32,
    channels: u16,
) -> Vec<f32> {
    let mut reader = AudioSampleReader::new(
        SoftwareAc3Decoder::new(channels, sample_rate, Limits::default()).unwrap(),
        packets,
        sample_rate,
        channels,
        timing,
        AC3_PREROLL_PACKETS,
        Limits::default(),
    )
    .unwrap();
    let range = SampleRange::new(0, reader.presentation_length()).unwrap();
    reader
        .get_range(range, &CancellationToken::new())
        .unwrap()
        .samples
}

/// Muxes encoded frames into a Matroska file and reads them back, trimmed by
/// the track's `CodecDelay` and the last block's `DiscardPadding`.
fn matroska_round_trip(encoded: &Encoded, channels: u16) -> (Vec<u8>, Vec<f32>) {
    let bytes = block_on(async {
        let mut muxer = WebmMuxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: encoded.config.clone(),
                format: Mp4TrackFormat::Audio { channels },
            }],
            10_000,
        )
        .await
        .unwrap();
        for frame in &encoded.frames {
            muxer.write_sample(0, frame.clone()).await.unwrap();
        }
        muxer.set_audio_gapless(0, encoded.gapless).unwrap();
        muxer.finish().await.unwrap().into_inner()
    });
    let source = MemorySource::new(bytes.clone());
    let file = block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default())).unwrap();
    assert_eq!(file.doc_type, "matroska");
    let track = &file.tracks[0];
    assert_eq!(track.codec, Codec::Ac3);
    assert_eq!(track.decoder_config, encoded.config.decoder_config);
    let packets = block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
    let timing = file.audio_timing(track.id).unwrap();
    (
        bytes,
        read_all(packets, timing, encoded.config.timescale, channels),
    )
}

#[test]
fn mp4_and_matroska_tracks_trim_to_exactly_the_input() {
    for (sample_rate, channels) in [(48_000, 2), (44_100, 6)] {
        let input = test_signal(20_001, channels, sample_rate);
        let encoded = encode(&input, sample_rate, channels, None);
        let expected = decode(&encoded, sample_rate, channels);
        let (_, mp4) = mp4_round_trip(&encoded, channels);
        assert_eq!(mp4.len(), input.len(), "MP4 {channels} channels");
        assert_eq!(mp4, expected, "MP4 {channels} channels");
        let (_, matroska) = matroska_round_trip(&encoded, channels);
        assert_eq!(matroska.len(), input.len(), "Matroska {channels} channels");
        assert_eq!(matroska, expected, "Matroska {channels} channels");
    }
}

#[test]
fn muxers_refuse_a_dac3_that_disagrees_with_the_track() {
    let input = test_signal(3_000, 2, 48_000);
    let encoded = encode(&input, 48_000, 2, None);
    let mut wrong_rate = encoded.config.clone();
    wrong_rate.timescale = 44_100;
    for (config, channels) in [(encoded.config.clone(), 6), (wrong_rate, 2)] {
        let tracks = || {
            vec![Mp4TrackConfig {
                encoder: config.clone(),
                format: Mp4TrackFormat::Audio { channels },
            }]
        };
        assert!(block_on(Mp4Muxer::new(MemorySink::new(), tracks(), 10)).is_err());
        assert!(block_on(WebmMuxer::new(MemorySink::new(), tracks(), 10)).is_err());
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

/// FFmpeg's decode of `path` as interleaved `f32`, failing on any CRC or
/// bitstream error.
fn ffmpeg_decode(path: &std::path::Path) -> Vec<f32> {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-err_detect",
            "crccheck+bitstream+explode",
            "-i",
        ])
        .arg(path)
        .args(["-f", "f32le", "-"])
        .output()
        .unwrap();
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "ffmpeg failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    output
        .stdout
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

/// The stream's codec, sample rate, channels and bit rate, `|`-separated.
fn ffprobe(path: &std::path::Path) -> String {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,bit_rate",
            "-of",
            "compact=p=0:nk=1",
        ])
        .arg(path)
        .output()
        .unwrap();
    // Some ffprobe builds print empty extra fields for container streams,
    // so only the fields that hold a value are compared.
    String::from_utf8(output.stdout)
        .unwrap()
        .trim()
        .split('|')
        .filter(|field| !field.is_empty())
        .collect::<Vec<_>>()
        .join("|")
}

#[test]
fn ffmpeg_decodes_raw_mp4_and_matroska_streams() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg checks because ffmpeg is unavailable");
        return;
    }
    let directory = std::env::temp_dir().join(format!("zvidlib-ac3-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for (sample_rate, channels, bit_rate) in [
        (48_000, 2, 192_000),
        (44_100, 6, 384_000),
        (32_000, 1, 32_000),
        (48_000, 6, 32_000),
        (48_000, 5, 640_000),
    ] {
        let input = test_signal(sample_rate as usize, channels, sample_rate);
        let encoded = encode(&input, sample_rate, channels, Some(bit_rate));
        let name = format!("{sample_rate}-{channels}-{bit_rate}");
        let raw = directory.join(format!("{name}.ac3"));
        let stream: Vec<u8> = encoded
            .frames
            .iter()
            .flat_map(|frame| frame.data.clone())
            .collect();
        std::fs::write(&raw, stream).unwrap();
        assert_eq!(
            ffprobe(&raw),
            format!("ac3|{sample_rate}|{channels}|{bit_rate}")
        );
        // A raw stream carries no trim, so FFmpeg's output starts with the
        // encoder delay.
        let width = usize::from(channels);
        let decoded = ffmpeg_decode(&raw);
        assert_eq!(decoded.len(), encoded.frames.len() * 1536 * width);
        let trimmed = &decoded[256 * width..256 * width + input.len()];
        let snr = snr(&input, trimmed, channels);
        let ours = snr_of_ours(&encoded, &input, sample_rate, channels);
        for (theirs, ours) in snr.iter().zip(&ours) {
            // FFmpeg's dither differs from ours, which matters only where
            // the signal is quiet.
            assert!(
                (theirs - ours).abs() < 1.0,
                "{name}: FFmpeg {snr:?}, zvidlib {ours:?}"
            );
        }

        let (mp4_bytes, _) = mp4_round_trip(&encoded, channels);
        let mp4 = directory.join(format!("{name}.mp4"));
        std::fs::write(&mp4, mp4_bytes).unwrap();
        assert_eq!(
            ffprobe(&mp4),
            format!("ac3|{sample_rate}|{channels}|{bit_rate}")
        );
        assert_trimmed(
            &ffmpeg_decode(&mp4),
            &input,
            &encoded,
            &ours,
            Trim::Mp4,
            &format!("{name}.mp4"),
        );

        let (mkv_bytes, _) = matroska_round_trip(&encoded, channels);
        let mkv = directory.join(format!("{name}.mkv"));
        std::fs::write(&mkv, mkv_bytes).unwrap();
        assert_eq!(
            ffprobe(&mkv),
            format!("ac3|{sample_rate}|{channels}|{bit_rate}")
        );
        assert_trimmed(
            &ffmpeg_decode(&mkv),
            &input,
            &encoded,
            &ours,
            Trim::Matroska,
            &format!("{name}.mkv"),
        );
    }
    std::fs::remove_dir_all(&directory).unwrap();
}

fn snr_of_ours(encoded: &Encoded, input: &[f32], sample_rate: u32, channels: u16) -> Vec<f64> {
    snr(input, &decode(encoded, sample_rate, channels), channels)
}

/// How much of a muxed track's trim a reader may leave in place. Every
/// FFmpeg applies an MP4 edit list's start trim, but older builds such as
/// Ubuntu's keep the end padding, and apply a Matroska `CodecDelay` only to
/// Opus tracks though they honor `DiscardPadding`: on CI a 48,000-sample
/// stereo track decodes to 48,256 samples, the 256 of priming kept and the
/// 896 of padding cut.
#[derive(Clone, Copy)]
enum Trim {
    Mp4,
    Matroska,
}

/// Checks FFmpeg's decode of a muxed track is the input with, at most, the
/// untrimmed priming ahead of it and the untrimmed padding after it, and
/// that the input's samples, found at that offset, match it within 1 dB of
/// zvidlib's own decode, which a misplaced trim would not.
fn assert_trimmed(
    decoded: &[f32],
    input: &[f32],
    encoded: &Encoded,
    ours: &[f64],
    trim: Trim,
    name: &str,
) {
    let width = ours.len();
    let priming = encoded.gapless.priming as usize * width;
    let padding = encoded.gapless.padding as usize * width;
    let leads: &[usize] = match trim {
        Trim::Mp4 => &[0],
        Trim::Matroska => &[0, priming],
    };
    let channels = u16::try_from(width).unwrap();
    let mut matched = false;
    for &lead in leads {
        for tail in [0, padding] {
            if lead + input.len() + tail != decoded.len() {
                continue;
            }
            let snr = snr(input, &decoded[lead..lead + input.len()], channels);
            matched |= snr
                .iter()
                .zip(ours)
                .all(|(theirs, ours)| (theirs - ours).abs() < 1.0);
        }
    }
    assert!(
        matched,
        "{name}: {} samples do not hold the {} input samples behind an untrimmed \
         priming of {priming} or ahead of an untrimmed padding of {padding}",
        decoded.len(),
        input.len()
    );
}
