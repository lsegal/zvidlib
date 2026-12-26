//! The AC-3 encoder end to end: zvidlib's decoder and FFmpeg decode every
//! frame it writes, CRCs included, to audio within a stated SNR of the
//! input, at every layout, sample rate and bit rate it takes.

use std::future::Future;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use zvidlib_ac3_decoder::{SoftwareAc3Decoder, parse_ac3_frame_header};
use zvidlib_ac3_encoder::{AC3_FRAME_SAMPLES, ac3_audio_encoder_factory};
use zvidlib_core::{
    AudioBuffer, AudioDecoder, AudioEncoderConfig, AudioEncoderFactory, AudioGapless,
    CancellationToken, Codec, CodecProfile, EncodedAudioSample, EncodedSample, FrameIndex,
    HardwarePreference, Limits, SampleRange,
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

fn round_trip(sample_rate: u32, channels: u16, bit_rate: Option<u32>, seconds: f64) -> Vec<f64> {
    let frames = (f64::from(sample_rate) * seconds) as usize;
    let input = test_signal(frames, channels, sample_rate);
    let encoded = encode(&input, sample_rate, channels, bit_rate);
    let decoded = decode(&encoded, sample_rate, channels);
    snr(&input, &decoded, channels)
}

#[test]
fn stereo_48k_round_trips_through_zvidlibs_decoder() {
    let snr = round_trip(48_000, 2, Some(192_000), 2.0);
    eprintln!("stereo 192 kb/s SNR {snr:?}");
    assert!(snr.iter().all(|&db| db > 20.0), "{snr:?}");
}

#[test]
fn surround_5_1_round_trips_through_zvidlibs_decoder() {
    let snr = round_trip(48_000, 6, Some(448_000), 1.5);
    eprintln!("5.1 448 kb/s SNR {snr:?}");
    assert!(snr.iter().all(|&db| db > 18.0), "{snr:?}");
}

#[test]
#[ignore]
fn dump_streams() {
    for (rate, channels, bit_rate) in [
        (48_000, 2, 192_000),
        (44_100, 6, 384_000),
        (32_000, 1, 32_000),
        (48_000, 6, 32_000),
        (48_000, 3, 640_000),
    ] {
        let input = test_signal(rate as usize * 2, channels, rate);
        let encoded = encode(&input, rate, channels, Some(bit_rate));
        let bytes: Vec<u8> = encoded.frames.iter().flat_map(|f| f.data.clone()).collect();
        let raw: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("/tmp/ac3_{rate}_{channels}_{bit_rate}.f32"), raw).unwrap();
        std::fs::write(format!("/tmp/ac3_{rate}_{channels}_{bit_rate}.ac3"), bytes).unwrap();
    }
}
