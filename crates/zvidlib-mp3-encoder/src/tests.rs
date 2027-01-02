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

fn configuration(
    sample_rate: u32,
    channels: u16,
    bits_per_second: Option<u32>,
) -> AudioEncoderConfig {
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
            .decode(&Packet::new_from_slice(
                0,
                index as u64,
                u64::from(frame.duration),
                &frame.data,
            ))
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
pub(crate) fn snr(
    reference: &[f32],
    decoded: &[f32],
    channels: usize,
    channel: usize,
    shift: isize,
) -> f64 {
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
                assert_eq!(
                    (header.sample_rate, header.channels),
                    (sample_rate, channels)
                );
                assert_eq!(header.samples(), frame_samples);
            }
            // Constant bit rate: the stream averages the rate asked for.
            let bytes: usize = encoded.frames.iter().map(|frame| frame.data.len()).sum();
            let seconds =
                (encoded.frames.len() as f64 * f64::from(frame_samples)) / f64::from(sample_rate);
            let rate = bytes as f64 * 8.0 / seconds;
            assert!(
                (rate / f64::from(bits) - 1.0).abs() < 0.01,
                "{sample_rate} Hz: {rate}"
            );
            // The chords keep their waveform; the noise is coded only as
            // closely as it masks its own noise.
            let count = usize::from(channels);
            let chords = input.len() / 4;
            for channel in 0..count {
                let whole = snr(&input, &decoded, count, channel, 0);
                assert!(
                    whole > 5.0,
                    "{sample_rate} Hz x{channels} channel {channel}: {whole} dB"
                );
                let aligned = snr(&input[..chords], &decoded[..chords], count, channel, 0);
                assert!(
                    aligned > 10.0,
                    "{sample_rate} Hz x{channels} channel {channel}: {aligned} dB"
                );
                for shift in [-1, 1] {
                    let shifted = snr(
                        &input[..chords],
                        &decoded[..chords + 2 * count],
                        count,
                        channel,
                        shift,
                    );
                    assert!(
                        aligned > shifted + 3.0,
                        "{sample_rate} Hz x{channels}: misaligned"
                    );
                }
            }
        }
    }
}

/// The bit rate, in bits a second, of `encoded`.
fn bit_rate(encoded: &Encoded, sample_rate: u32) -> f64 {
    let bytes: usize = encoded.frames.iter().map(|frame| frame.data.len()).sum();
    let samples: u64 = encoded
        .frames
        .iter()
        .map(|frame| u64::from(frame.duration))
        .sum();
    bytes as f64 * 8.0 * f64::from(sample_rate) / samples as f64
}

#[test]
fn variable_bit_rate_follows_the_quality() {
    let input = test_signal(44_100, 2, 44_100);
    let mut rates = Vec::new();
    for quality in [0, 3, 6, 9] {
        let factory = mp3_audio_encoder_factory(Mp3RateControl::Variable { quality });
        let encoded = encode_with(&factory, &configuration(44_100, 2, None), &input, 4_096);
        let decoded = decode(&encoded, 2);
        assert_eq!(decoded.len(), input.len());
        let chords = input.len() / 4;
        assert!(
            snr(&input[..chords], &decoded[..chords], 2, 0, 0) > 12.0,
            "V{quality}"
        );
        // Frames change rate with the signal: silence takes the smallest.
        let indices: std::collections::BTreeSet<u8> = encoded
            .frames
            .iter()
            .map(|frame| frame.data[2] >> 4)
            .collect();
        assert!(indices.len() > 2, "V{quality}: {indices:?}");
        assert!(indices.contains(&1), "V{quality}: {indices:?}");
        rates.push(bit_rate(&encoded, 44_100));
    }
    assert!(rates.windows(2).all(|pair| pair[0] > pair[1]), "{rates:?}");
    // MPEG-2 and mono.
    let input = test_signal(22_050, 1, 22_050);
    let factory = mp3_audio_encoder_factory(Mp3RateControl::Variable { quality: 2 });
    let encoded = encode_with(&factory, &configuration(22_050, 1, None), &input, 333);
    assert_eq!(decode(&encoded, 1).len(), input.len());
}

/// Each granule's `block_type` and each frame's mid/side flag, read from
/// MPEG-1 stereo frames' side information.
fn side_info(encoded: &Encoded) -> (Vec<u8>, Vec<bool>) {
    let mut blocks = Vec::new();
    let mut mid_side = Vec::new();
    for frame in &encoded.frames {
        mid_side.push(frame.data[3] & 0x20 != 0);
        let bits: Vec<bool> = frame.data[4..36]
            .iter()
            .flat_map(|byte| (0..8).rev().map(move |bit| byte >> bit & 1 == 1))
            .collect();
        let read = |at: usize, count: usize| {
            bits[at..at + count]
                .iter()
                .fold(0_u32, |value, &bit| value << 1 | u32::from(bit))
        };
        let mut at = 9 + 3 + 8;
        for _ in 0..4 {
            at += 12 + 9 + 8 + 4;
            let switched = read(at, 1) == 1;
            blocks.push(if switched { read(at + 1, 2) as u8 } else { 0 });
            at += 1 + 22 + 3;
        }
    }
    (blocks, mid_side)
}

#[test]
fn switches_to_short_blocks_around_attacks() {
    let mut input = vec![0.0_f32; 2 * 44_100];
    for (n, pair) in input.chunks_exact_mut(2).enumerate() {
        let t = n as f32 / 44_100.0;
        let tone = 0.05 * (2.0 * std::f32::consts::PI * 300.0 * t).sin();
        let click = if n % 11_025 < 30 && n > 5_000 {
            0.9
        } else {
            0.0
        };
        pair[0] = tone + click;
        pair[1] = tone - click;
    }
    let encoded = encode_with(
        &native_mp3_audio_encoder_factory(),
        &configuration(44_100, 2, None),
        &input,
        1_000,
    );
    let (blocks, _) = side_info(&encoded);
    assert!(blocks.contains(&2));
    // Every short run is entered through a start block and left through a
    // stop block, and both channels always share a block type.
    for granule in blocks.chunks_exact(2) {
        assert_eq!(granule[0], granule[1]);
    }
    let left: Vec<u8> = blocks.iter().step_by(2).copied().collect();
    for pair in left.windows(2) {
        match pair[1] {
            2 => assert!(matches!(pair[0], 1 | 2), "{left:?}"),
            3 => assert_eq!(pair[0], 2, "{left:?}"),
            _ => assert!(pair[0] != 1, "{left:?}"),
        }
    }
    let decoded = decode(&encoded, 2);
    assert_eq!(decoded.len(), input.len());
    // The clicks survive, with little pre-echo ahead of them.
    let click = 11_025 * 2;
    let before: f32 = decoded[2 * (click - 400)..2 * (click - 100)]
        .iter()
        .map(|v| v * v)
        .sum();
    let tone: f32 = input[2 * (click - 400)..2 * (click - 100)]
        .iter()
        .map(|v| v * v)
        .sum();
    assert!(before < tone * 4.0, "{before} vs {tone}");
    assert!(
        decoded[2 * click..2 * (click + 30)]
            .iter()
            .any(|v| v.abs() > 0.5)
    );
}

#[test]
fn codes_alike_channels_mid_side_and_unalike_ones_left_right() {
    let frames = 44_100 / 2;
    let mono = test_signal(44_100, 1, frames);
    let same: Vec<f32> = mono
        .iter()
        .flat_map(|&value| [value, value * 0.98])
        .collect();
    let encoded = encode_with(
        &native_mp3_audio_encoder_factory(),
        &configuration(44_100, 2, None),
        &same,
        1_000,
    );
    let (_, mid_side) = side_info(&encoded);
    assert!(mid_side.iter().filter(|&&flag| flag).count() * 2 > mid_side.len());
    assert!(snr(&same, &decode(&encoded, 2), 2, 1, 0) > 5.0);
    // A tone on the left and noise on the right share nothing.
    let mut seed = 5_u32;
    let apart: Vec<f32> = (0..frames)
        .flat_map(|n| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let tone = 0.5 * (2.0 * std::f32::consts::PI * 500.0 * n as f32 / 44_100.0).sin();
            [tone, (seed >> 8) as f32 / 16_777_216.0 * 0.2 - 0.1]
        })
        .collect();
    let encoded = encode_with(
        &native_mp3_audio_encoder_factory(),
        &configuration(44_100, 2, None),
        &apart,
        1_000,
    );
    let (_, mid_side) = side_info(&encoded);
    assert!(mid_side.iter().filter(|&&flag| !flag).count() * 2 > mid_side.len());
    assert!(snr(&apart, &decode(&encoded, 2), 2, 0, 0) > 20.0);
}

#[test]
fn clamps_input_and_rejects_misuse() {
    let factory = native_mp3_audio_encoder_factory();
    let configuration = configuration(48_000, 1, Some(64_000));
    let mut input = test_signal(48_000, 1, 4_800);
    input[10] = f32::NAN;
    input[20] = 5.0;
    input[30] = f32::NEG_INFINITY;
    let encoded = encode_with(&factory, &configuration, &input, 4_800);
    let decoded = decode(&encoded, 1);
    assert_eq!(decoded.len(), input.len());
    assert!(decoded.iter().all(|value| value.is_finite()));

    let mut encoder = factory.create(&configuration, &Limits::default()).unwrap();
    let stereo = AudioBuffer::new(
        zvidlib_core::SampleRange::new(0, 10).unwrap(),
        48_000,
        2,
        vec![0.0; 20],
        &Limits::default(),
    )
    .unwrap();
    assert_eq!(
        block_on(encoder.encode(FrameIndex(0), stereo))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // No input: no frames.
    let drain = block_on(encoder.finish()).unwrap();
    assert!(drain.samples.is_empty());
    assert_eq!(drain.gapless, AudioGapless::default());
    assert!(block_on(encoder.finish()).unwrap().samples.is_empty());
    let mono = AudioBuffer::new(
        zvidlib_core::SampleRange::new(0, 10).unwrap(),
        48_000,
        1,
        vec![0.0; 10],
        &Limits::default(),
    )
    .unwrap();
    assert_eq!(
        block_on(encoder.encode(FrameIndex(0), mono))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidState
    );
    assert_eq!(encoder.format().channels, 1);
}

#[test]
fn a_short_input_still_decodes_to_exactly_its_samples() {
    for frames in [1, 100, 575, 576, 1_152, 1_153] {
        let input = test_signal(44_100, 2, frames);
        let encoded = encode_with(
            &native_mp3_audio_encoder_factory(),
            &configuration(44_100, 2, None),
            &input,
            64,
        );
        assert_eq!(encoded.gapless.priming, zvidlib_container::MP3_CODEC_DELAY);
        let decoded = decode(&encoded, 2);
        assert_eq!(decoded.len(), input.len(), "{frames}");
        assert!(encoded.gapless.padding < 1152);
    }
}

#[test]
fn capability_rejects_what_mp3_cannot_carry() {
    let supported = CodecSupport::Supported {
        implementation: CodecImplementation::Software,
    };
    let constant = native_mp3_audio_encoder_factory();
    let variable = mp3_audio_encoder_factory(Mp3RateControl::Variable { quality: 4 });
    assert_eq!(
        constant.capability(&configuration(44_100, 2, None)),
        supported
    );
    assert_eq!(
        variable.capability(&configuration(16_000, 1, None)),
        supported
    );
    type Change = fn(&mut AudioEncoderConfig);
    let cases: [(Change, bool); 8] = [
        (|c| c.codec = Codec::Aac, false),
        (|c| c.profile = CodecProfile::AacLowComplexity, false),
        (|c| c.configuration = vec![1], true),
        (|c| c.configuration = 0_u32.to_be_bytes().to_vec(), true),
        (|c| c.sample_rate = 96_000, true),
        (|c| c.sample_rate = 8_000, true),
        (|c| c.channels = 3, true),
        (|c| c.timescale = 1_000, true),
    ];
    for (change, invalid) in cases {
        let mut candidate = configuration(44_100, 2, None);
        change(&mut candidate);
        for factory in [&constant as &dyn AudioEncoderFactory, &variable] {
            let support = factory.capability(&candidate);
            assert_eq!(
                matches!(support, CodecSupport::InvalidConfiguration { .. }),
                invalid,
                "{support:?}"
            );
            assert_ne!(support, supported);
            assert!(factory.create(&candidate, &Limits::default()).is_err());
        }
    }
    // Variable bit rate takes its rate from the quality alone.
    assert!(matches!(
        variable.capability(&configuration(44_100, 2, Some(128_000))),
        CodecSupport::InvalidConfiguration { .. }
    ));
    let too_high = mp3_audio_encoder_factory(Mp3RateControl::Variable { quality: 10 });
    assert!(matches!(
        too_high.capability(&configuration(44_100, 2, None)),
        CodecSupport::InvalidConfiguration { .. }
    ));
}

#[test]
fn requested_bit_rates_round_to_layer_iii_rates() {
    let kbps = |sample_rate: u32, channels: u16, requested: Option<u32>| {
        rates(sample_rate)[bit_rate_index(sample_rate, channels, requested)]
    };
    assert_eq!(kbps(44_100, 2, None), 128);
    assert_eq!(kbps(44_100, 1, None), 64);
    assert_eq!(kbps(22_050, 2, None), 64);
    assert_eq!(kbps(16_000, 1, None), 32);
    assert_eq!(kbps(48_000, 2, Some(1)), 32);
    assert_eq!(kbps(48_000, 2, Some(190_000)), 192);
    assert_eq!(kbps(48_000, 2, Some(1_000_000)), 320);
    assert_eq!(kbps(24_000, 2, Some(150_000)), 144);
    assert_eq!(kbps(24_000, 2, Some(500_000)), 160);
    // The encoder config names MPEG-1 or MPEG-2 audio in its esds.
    let encoded = encode_with(
        &native_mp3_audio_encoder_factory(),
        &configuration(24_000, 1, None),
        &[0.1; 100],
        100,
    );
    assert_eq!(
        encoded.config.decoder_config,
        zvidlib_container::esds::mpeg_audio_esds_box(false)
    );
    assert_eq!(encoded.config.timescale, 24_000);
}
