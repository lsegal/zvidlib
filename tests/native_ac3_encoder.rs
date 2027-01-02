//! The default AC-3 (#962) and E-AC-3 (#1002) encoders through an MP4 and
//! back through `NativeAc3Decoder`: AudioToolbox decodes zvidlib's AC-3 and
//! E-AC-3 on macOS and Media Foundation's Dolby decoder on Windows where it
//! decodes, so this is what holds the encoders' output to the platform
//! players, 7.1's channel layout included. Elsewhere the pure-Rust decoders
//! read it, as they do in `zvidlib-ac3-encoder`'s own tests. On Windows,
//! where Media Foundation's Dolby Digital and Dolby Digital Plus encoders
//! are installed, their delay and `dac3` or `dec3` are held to the same mux
//! and demux.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib::io::{MemorySink, MemorySource};
use zvidlib::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib::{
    AC3_PREROLL_PACKETS, AudioBuffer, AudioEncoderConfig, AudioEncoderFactory, AudioSampleReader,
    CancellationToken, Codec, CodecProfile, CodecSupport, FrameIndex, HardwarePreference, Limits,
    Mp4Demuxer, Mp4DemuxerOptions, NativeAc3Decoder, SampleRange, ac3_audio_encoder_factory,
    eac3_audio_encoder_factory, native_ac3_audio_encoder_factory,
    native_eac3_audio_encoder_factory,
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

fn config(codec: Codec, sample_rate: u32, channels: u16) -> AudioEncoderConfig {
    AudioEncoderConfig {
        codec,
        profile: if codec == Codec::Eac3 {
            CodecProfile::Eac3
        } else {
            CodecProfile::Ac3
        },
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration: Vec::new(),
    }
}

/// A chord per channel, with an impulse on channel 0 at `impulse`. The
/// LFE channel of 5.1 and 7.1, which carries only its lowest 7 bins, gets
/// 50 Hz.
fn signal(frames: usize, channels: u16, sample_rate: u32, impulse: usize) -> Vec<f32> {
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    for frame in 0..frames {
        let time = frame as f32 / sample_rate as f32;
        for channel in 0..channels {
            let base = 110.0 * f32::from(channel + 2);
            let value = if matches!(channels, 6 | 8) && channel == 3 {
                0.4 * (std::f32::consts::TAU * 50.0 * time).sin()
            } else {
                0.3 * (std::f32::consts::TAU * base * time).sin()
                    + 0.1 * (std::f32::consts::TAU * base * 3.03 * time).sin()
            };
            samples.push(if channel == 0 && frame == impulse {
                0.95
            } else {
                value
            });
        }
    }
    samples
}

/// Encodes `input` with `factory`, muxes it into an MP4, and reads it back
/// through `NativeAc3Decoder`, trimmed by the edit list.
fn round_trip(
    factory: &impl AudioEncoderFactory,
    codec: Codec,
    input: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Vec<f32> {
    let mut encoder = factory
        .create(&config(codec, sample_rate, channels), &Limits::default())
        .expect("encoder");
    let bytes = block_on(async {
        let mut muxer = Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: encoder.config().clone(),
                format: Mp4TrackFormat::Audio { channels },
            }],
            10_000,
        )
        .await
        .unwrap();
        let width = usize::from(channels);
        let mut start = 0;
        for chunk in input.chunks(1_024 * width) {
            let frames = (chunk.len() / width) as u64;
            let buffer = AudioBuffer::new(
                SampleRange::new(start, start + frames).unwrap(),
                sample_rate,
                channels,
                chunk.to_vec(),
                &Limits::default(),
            )
            .unwrap();
            start += frames;
            for sample in encoder.encode(FrameIndex(0), buffer).await.unwrap() {
                muxer.write_sample(0, sample).await.unwrap();
            }
        }
        let drain = encoder.finish().await.unwrap();
        for sample in drain.samples {
            muxer.write_sample(0, sample).await.unwrap();
        }
        muxer.set_audio_gapless(0, drain.gapless).unwrap();
        muxer.finish().await.unwrap().into_inner()
    });
    let source = MemorySource::new(bytes);
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = &movie.tracks[0];
    assert_eq!(track.codec, codec);
    let decoder = NativeAc3Decoder::for_track(track, Limits::default()).unwrap();
    eprintln!(
        "{codec:?} {channels} channels at {sample_rate} Hz decode through the {} decoder",
        if decoder.is_software() {
            "pure-Rust"
        } else {
            "platform"
        }
    );
    let packets = block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
    let mut reader = AudioSampleReader::new(
        decoder,
        packets,
        sample_rate,
        channels,
        track.audio_timing(movie.movie_timescale).unwrap(),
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

/// Checks `decoded` has exactly the input's length, the impulse where it was,
/// and every channel within `min_snr` dB of the input away from the impulse.
fn assert_matches(input: &[f32], decoded: &[f32], channels: u16, impulse: usize, min_snr: f64) {
    assert_eq!(decoded.len(), input.len());
    let width = usize::from(channels);
    let first: Vec<f32> = decoded.iter().copied().step_by(width).collect();
    let peak = first
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap()
        .0;
    assert_eq!(peak, impulse, "the impulse moved");
    for channel in 0..width {
        let (mut signal, mut noise) = (0.0_f64, 0.0_f64);
        for (frame, (a, b)) in input
            .iter()
            .zip(decoded)
            .skip(channel)
            .step_by(width)
            .enumerate()
        {
            if frame.abs_diff(impulse) < 512 {
                continue;
            }
            signal += f64::from(*a).powi(2);
            noise += f64::from(a - b).powi(2);
        }
        let snr = 10.0 * (signal / noise).log10();
        assert!(snr > min_snr, "channel {channel}: {snr:.1} dB");
    }
}

#[test]
fn native_ac3_output_decodes_through_the_platform_decoder() {
    let factory = native_ac3_audio_encoder_factory();
    for (sample_rate, channels) in [(48_000, 2), (44_100, 6), (32_000, 1)] {
        let impulse = 7_777;
        let input = signal(30_000, channels, sample_rate, impulse);
        let decoded = round_trip(&factory, Codec::Ac3, &input, sample_rate, channels);
        assert_matches(&input, &decoded, channels, impulse, 20.0);
    }
}

#[test]
fn native_eac3_output_decodes_through_the_platform_decoder() {
    let factory = native_eac3_audio_encoder_factory();
    // Every channel carries its own chord, so 7.1 decoded with a channel
    // out of place fails its SNR.
    for (sample_rate, channels) in [(48_000, 2), (44_100, 6), (48_000, 8), (32_000, 1)] {
        let impulse = 7_777;
        let input = signal(30_000, channels, sample_rate, impulse);
        let decoded = round_trip(&factory, Codec::Eac3, &input, sample_rate, channels);
        assert_matches(&input, &decoded, channels, impulse, 20.0);
    }
}

#[test]
fn the_platform_encoders_are_held_to_the_same_round_trip_where_installed() {
    let cases = [
        (
            Codec::Ac3,
            2,
            ac3_audio_encoder_factory(HardwarePreference::Require),
        ),
        (
            Codec::Ac3,
            6,
            ac3_audio_encoder_factory(HardwarePreference::Require),
        ),
    ];
    for (codec, channels, factory) in cases {
        platform_round_trip(&factory, codec, channels);
    }
    let factory = eac3_audio_encoder_factory(HardwarePreference::Require);
    for channels in [2, 6, 8] {
        platform_round_trip(&factory, Codec::Eac3, channels);
    }
}

fn platform_round_trip(factory: &impl AudioEncoderFactory, codec: Codec, channels: u16) {
    let sample_rate = 48_000;
    match factory.capability(&config(codec, sample_rate, channels)) {
        CodecSupport::Supported { .. } => {}
        support => {
            eprintln!(
                "skipping the platform {codec:?} encoder at {channels} channels: {support:?}"
            );
            return;
        }
    }
    let impulse = 9_001;
    let input = signal(30_000, channels, sample_rate, impulse);
    let decoded = round_trip(factory, codec, &input, sample_rate, channels);
    assert_matches(&input, &decoded, channels, impulse, 20.0);
}
