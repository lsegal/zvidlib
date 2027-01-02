//! Encodes through the factory and decodes with Symphonia's MP3 decoder,
//! the one zvidlib's `NativeMp3Decoder` runs.

use super::*;
use symphonia_bundle_mp3::MpaDecoder;
use symphonia_core::audio::SampleBuffer;
use symphonia_core::codecs::{CODEC_TYPE_MP3, CodecParameters, Decoder, DecoderOptions};
use symphonia_core::formats::Packet;
use zvidlib_container::Mp3FrameHeader;

fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match std::pin::pin!(future).poll(&mut context) {
        std::task::Poll::Ready(value) => value,
        std::task::Poll::Pending => panic!("the MP3 encoder returned a pending future"),
    }
}

fn configuration(sample_rate: u32, channels: u16, bits_per_second: Option<u32>) -> AudioEncoderConfig {
    AudioEncoderConfig {
        codec: Codec::Mp3,
        profile: CodecProfile::Mp3,
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration: bits_per_second.map_or_else(Vec::new, |rate| rate.to_be_bytes().to_vec()),
    }
}

/// Chords, noise, clicks and silence, different in each channel.
pub(crate) fn test_signal(sample_rate: u32, channels: u16, frames: usize) -> Vec<f32> {
    let mut seed = 0x1234_5678_u32;
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    for n in 0..frames {
        let t = n as f64 / f64::from(sample_rate);
        for channel in 0..channels {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (f64::from(seed >> 8) / 16_777_216.0 - 0.5) * 0.1;
            let phase = f64::from(channel) * 0.7;
            let section = n * 4 / frames.max(1);
            let value = match section {
                0 => {
                    0.3 * (2.0 * std::f64::consts::PI * 440.0 * t + phase).sin()
                        + 0.2 * (2.0 * std::f64::consts::PI * 660.0 * t).sin()
                        + 0.1 * (2.0 * std::f64::consts::PI * 3_520.0 * t).sin()
                }
                1 => noise * 4.0 + 0.2 * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin(),
                2 => {
                    if n % 4_410 < 20 {
                        0.8 * (1.0 - (n % 4_410) as f64 / 20.0)
                    } else {
                        noise * 0.2
                    }
                }
                _ => 0.0,
            };
            samples.push(value as f32);
        }
    }
    samples
}

pub(crate) struct Encoded {
    pub(crate) frames: Vec<EncodedSample>,
    pub(crate) gapless: AudioGapless,
    pub(crate) config: EncoderConfig,
}

pub(crate) fn encode_with(
    factory: &impl AudioEncoderFactory,
    configuration: &AudioEncoderConfig,
    samples: &[f32],
    chunk: usize,
) -> Encoded {
    let mut encoder = factory.create(configuration, &Limits::default()).unwrap();
    let channels = usize::from(configuration.channels);
    let mut frames = Vec::new();
    let mut at = 0;
    for piece in samples.chunks(chunk * channels) {
        let length = (piece.len() / channels) as u64;
        let buffer = AudioBuffer::new(
            zvidlib_core::SampleRange::new(at, at + length).unwrap(),
            configuration.sample_rate,
            configuration.channels,
            piece.to_vec(),
            &Limits::default(),
        )
        .unwrap();
        at += length;
        frames.extend(block_on(encoder.encode(FrameIndex(0), buffer)).unwrap());
    }
    let drain = block_on(encoder.finish()).unwrap();
    frames.extend(drain.samples);
    Encoded {
        frames,
        gapless: drain.gapless,
        config: encoder.config().clone(),
    }
}

/// Decodes every frame and trims the gapless priming and padding.
pub(crate) fn decode(encoded: &Encoded, channels: usize) -> Vec<f32> {
    let mut parameters = CodecParameters::new();
    parameters.for_codec(CODEC_TYPE_MP3);
    let mut decoder = MpaDecoder::try_new(&parameters, &DecoderOptions::default()).unwrap();
    let mut output = Vec::new();
    for (index, frame) in encoded.frames.iter().enumerate() {
        let decoded = decoder
            .decode(&Packet::new_from_slice(0, index as u64, u64::from(frame.duration), &frame.data))
            .unwrap_or_else(|error| panic!("frame {index}: {error}"));
        let mut buffer = SampleBuffer::<f32>::new(decoded.frames() as u64, *decoded.spec());
        buffer.copy_interleaved_ref(decoded);
        assert_eq!(buffer.samples().len(), frame.duration as usize * channels);
        output.extend_from_slice(buffer.samples());
    }
    let start = encoded.gapless.priming as usize * channels;
    let end = output.len() - encoded.gapless.padding as usize * channels;
    output[start..end].to_vec()
}

/// The signal-to-noise ratio of `decoded` against `reference`, in dB, with
/// `decoded` shifted `shift` frames later.
pub(crate) fn snr(reference: &[f32], decoded: &[f32], channels: usize, channel: usize, shift: isize) -> f64 {
    let frames = reference.len() / channels;
    let mut signal = 0.0;
    let mut noise = 0.0;
    for frame in 64..frames - 64 {
        let expected = f64::from(reference[frame * channels + channel]);
        let got = f64::from(decoded[(frame as isize + shift) as usize * channels + channel]);
        signal += expected * expected;
        noise += (got - expected).powi(2);
    }
    10.0 * (signal / noise.max(1e-30)).log10()
}

#[test]
fn decodes_to_the_input_at_every_rate_and_layout() {
    for (sample_rate, bits) in [
        (44_100, 192_000),
        (48_000, 128_000),
        (32_000, 96_000),
        (22_050, 64_000),
        (24_000, 96_000),
        (16_000, 48_000),
    ] {
        for channels in [1_u16, 2] {
            let frames = sample_rate as usize;
            let input = test_signal(sample_rate, channels, frames);
            let factory = native_mp3_audio_encoder_factory();
            let configuration = configuration(sample_rate, channels, Some(bits));
            let encoded = encode_with(&factory, &configuration, &input, 1_000);
            let decoded = decode(&encoded, usize::from(channels));
            assert_eq!(decoded.len(), input.len(), "{sample_rate} Hz x{channels}");
            let frame_samples = if sample_rate >= 32_000 { 1152 } else { 576 };
            for frame in &encoded.frames {
                let header = Mp3FrameHeader::parse(&frame.data).unwrap();
                assert_eq!((header.sample_rate, header.channels), (sample_rate, channels));
                assert_eq!(header.samples(), frame_samples);
            }
            // Constant bit rate: the stream averages the rate asked for.
            let bytes: usize = encoded.frames.iter().map(|frame| frame.data.len()).sum();
            let seconds = (encoded.frames.len() as f64 * f64::from(frame_samples)) / f64::from(sample_rate);
            let rate = bytes as f64 * 8.0 / seconds;
            assert!((rate / f64::from(bits) - 1.0).abs() < 0.01, "{sample_rate} Hz: {rate}");
            for channel in 0..usize::from(channels) {
                let aligned = snr(&input, &decoded, usize::from(channels), channel, 0);
                assert!(aligned > 12.0, "{sample_rate} Hz x{channels} channel {channel}: {aligned} dB");
                for shift in [-1, 1] {
                    assert!(
                        aligned > snr(&input, &decoded, usize::from(channels), channel, shift) + 3.0,
                        "{sample_rate} Hz x{channels}: misaligned"
                    );
                }
            }
        }
    }
}

#[test]
fn zz_debug() {
    let sample_rate = 44_100;
    for (name, input) in [
        ("sine", (0..44_100).flat_map(|n| { let v = (0.5 * (2.0 * std::f64::consts::PI * 1000.0 * n as f64 / 44_100.0).sin()) as f32; [v, v] }).collect::<Vec<f32>>()),
        ("signal", test_signal(sample_rate, 2, 44_100)),
    ] {
        for bits in [128_000, 192_000, 320_000] {
            let factory = native_mp3_audio_encoder_factory();
            let encoded = encode_with(&factory, &configuration(sample_rate, 2, Some(bits)), &input, 1000);
            let decoded = decode(&encoded, 2);
            let quarter = input.len() / 4;
            let sections: Vec<String> = (0..4).map(|q| {
                let r = &input[q * quarter..(q + 1) * quarter];
                let d = &decoded[q * quarter..(q + 1) * quarter];
                format!("{:.1}", snr(r, d, 2, 0, 0))
            }).collect();
            eprintln!("{name} {bits}: {:?}", sections);
        }
    }
}
