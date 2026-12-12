//! `SoftwareAc3Decoder` against FFmpeg's decode of the same AC-3 streams
//! (#809).
//!
//! The fixtures are raw AC-3 elementary streams, one per kind of stream the
//! decoder has to handle. FFmpeg's encoder made mono at 32 kHz, coupled
//! stereo with rematrixing and dithered coupling bins at 48 kHz, 2/1 with the
//! LFE channel at 44.1 kHz (whose frames alternate between two sizes), and
//! 5.1 at 48 kHz. Aften, which FFmpeg's encoder cannot stand in for, made
//! stereo at 48 kHz whose transients switch blocks to the 256-point
//! transform, and dual mono (1+1) at 44.1 kHz whose two programs carry
//! different dynamic range gains (#822). `tools/ac3_reference/make_software_reference.py` records three
//! windows of FFmpeg's decode of each, with the dither seeded from each
//! frame as zvidlib's decoder seeds it, so the two agree to within float
//! rounding.

use zvidlib_ac3_decoder::{
    AC3_PREROLL_PACKETS, AC3_SAMPLES_PER_FRAME, SoftwareAc3Decoder, parse_ac3_frame_header,
};
use zvidlib_core::{
    AudioDecoder, CancellationToken, EncodedAudioSample, ErrorKind, Limits, SampleRange,
};

/// Frames in each reference window.
const WINDOW: usize = 512;

/// The signal-to-noise ratio, in dB, every window must reach against FFmpeg's
/// decode. The decoders agree to about 135 dB, float rounding; a decode that
/// gets any coefficient wrong falls far below this.
const MIN_SNR_DB: f64 = 110.0;

struct Fixture {
    name: &'static str,
    bytes: &'static [u8],
    sample_rate: u32,
    channels: u16,
}

const FIXTURES: [Fixture; 6] = [
    Fixture {
        name: "ac3_mono_32k.ac3",
        bytes: include_bytes!("fixtures/ac3_mono_32k.ac3"),
        sample_rate: 32_000,
        channels: 1,
    },
    Fixture {
        name: "ac3_stereo_coupled_48k.ac3",
        bytes: include_bytes!("fixtures/ac3_stereo_coupled_48k.ac3"),
        sample_rate: 48_000,
        channels: 2,
    },
    Fixture {
        name: "ac3_2_1_lfe_44k.ac3",
        bytes: include_bytes!("fixtures/ac3_2_1_lfe_44k.ac3"),
        sample_rate: 44_100,
        channels: 4,
    },
    Fixture {
        name: "ac3_5_1_48k.ac3",
        bytes: include_bytes!("fixtures/ac3_5_1_48k.ac3"),
        sample_rate: 48_000,
        channels: 6,
    },
    Fixture {
        name: "ac3_stereo_blksw_48k.ac3",
        bytes: include_bytes!("fixtures/ac3_stereo_blksw_48k.ac3"),
        sample_rate: 48_000,
        channels: 2,
    },
    Fixture {
        name: "ac3_dual_mono_44k.ac3",
        bytes: include_bytes!("fixtures/ac3_dual_mono_44k.ac3"),
        sample_rate: 44_100,
        channels: 2,
    },
];

/// Splits a raw AC-3 stream into its sync frames.
fn frames(bytes: &[u8]) -> Vec<&[u8]> {
    let mut frames = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let header = parse_ac3_frame_header(rest).expect("sync frame header");
        let (frame, tail) = rest.split_at(header.frame_bytes);
        frames.push(frame);
        rest = tail;
    }
    frames
}

fn packet(frame: &[u8], index: usize) -> EncodedAudioSample {
    let start = index as u64 * u64::from(AC3_SAMPLES_PER_FRAME);
    EncodedAudioSample {
        decoded_range: SampleRange::new(start, start + u64::from(AC3_SAMPLES_PER_FRAME))
            .expect("range"),
        data: frame.to_vec(),
    }
}

/// Decodes `frames[first..]`, returning interleaved PCM from `first`.
fn decode_from(fixture: &Fixture, frames: &[&[u8]], first: usize) -> Vec<f32> {
    let mut decoder =
        SoftwareAc3Decoder::new(fixture.channels, fixture.sample_rate, Limits::default())
            .expect("decoder");
    let mut pcm = Vec::new();
    for (index, frame) in frames.iter().enumerate().skip(first) {
        let buffer = decoder
            .decode(&packet(frame, index), &CancellationToken::new())
            .unwrap_or_else(|error| panic!("{} frame {index}: {error}", fixture.name));
        assert_eq!(buffer.channels, fixture.channels);
        assert_eq!(buffer.sample_rate, fixture.sample_rate);
        pcm.extend_from_slice(&buffer.samples);
    }
    pcm
}

fn window_starts(length: usize) -> [usize; 3] {
    [0, length / 2 + 333, length - WINDOW]
}

fn reference_windows(index: usize) -> Vec<Vec<f32>> {
    let bytes = include_bytes!("fixtures/ac3_reference.bin");
    let samples: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("four bytes")))
        .collect();
    let mut offset = 0;
    let mut windows = Vec::new();
    for (position, fixture) in FIXTURES.iter().enumerate() {
        let len = WINDOW * usize::from(fixture.channels);
        for _ in 0..3 {
            if position == index {
                windows.push(samples[offset..offset + len].to_vec());
            }
            offset += len;
        }
    }
    assert_eq!(offset, samples.len(), "reference size");
    windows
}

fn snr_db(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut signal = 0.0_f64;
    let mut noise = 0.0_f64;
    for (&a, &e) in actual.iter().zip(expected) {
        signal += f64::from(e) * f64::from(e);
        noise += (f64::from(a) - f64::from(e)).powi(2);
    }
    assert!(signal > 0.0, "reference window is silent");
    10.0 * (signal / noise.max(1e-30)).log10()
}

#[test]
fn ac3_streams_decode_like_ffmpeg() {
    for (index, fixture) in FIXTURES.iter().enumerate() {
        let frames = frames(fixture.bytes);
        let pcm = decode_from(fixture, &frames, 0);
        let channels = usize::from(fixture.channels);
        let length = pcm.len() / channels;
        assert_eq!(length, frames.len() * AC3_SAMPLES_PER_FRAME as usize);
        for (start, expected) in window_starts(length)
            .into_iter()
            .zip(reference_windows(index))
        {
            let actual = &pcm[start * channels..(start + WINDOW) * channels];
            let snr = snr_db(actual, &expected);
            assert!(
                snr >= MIN_SNR_DB,
                "{} window at {start}: {snr:.1} dB against FFmpeg",
                fixture.name
            );
        }
    }
}

/// A decode that starts mid-stream, as a seek does, produces exactly what
/// the whole decode has there once its preroll frames are dropped: the
/// dither is seeded from each frame, so only the transform overlap carries
/// across frames.
#[test]
fn ac3_decode_after_preroll_matches_a_whole_decode() {
    for fixture in &FIXTURES {
        let frames = frames(fixture.bytes);
        let whole = decode_from(fixture, &frames, 0);
        let channels = usize::from(fixture.channels);
        let frame_len = AC3_SAMPLES_PER_FRAME as usize * channels;
        for target in [2, frames.len() / 2, frames.len() - 1] {
            let first = target - AC3_PREROLL_PACKETS;
            let partial = decode_from(fixture, &frames, first);
            let dropped = AC3_PREROLL_PACKETS * frame_len;
            assert_eq!(
                partial[dropped..],
                whole[target * frame_len..],
                "{} from frame {target}",
                fixture.name
            );
        }
    }
}

#[test]
fn ac3_decoder_reports_frames_that_disagree_with_the_track() {
    let fixture = &FIXTURES[3];
    let frames = frames(fixture.bytes);
    let mut decoder = SoftwareAc3Decoder::new(2, 48_000, Limits::default()).expect("decoder");
    let error = decoder
        .decode(&packet(frames[0], 0), &CancellationToken::new())
        .expect_err("a 5.1 frame in a stereo track");
    assert_eq!(error.kind(), ErrorKind::Codec);
}

#[test]
fn ac3_decoder_rejects_a_corrupted_frame() {
    let fixture = &FIXTURES[1];
    let frames = frames(fixture.bytes);
    let mut frame = frames[1].to_vec();
    let middle = frame.len() / 2;
    frame[middle] ^= 0x10;
    let mut decoder =
        SoftwareAc3Decoder::new(fixture.channels, fixture.sample_rate, Limits::default())
            .expect("decoder");
    let error = decoder
        .decode(&packet(&frame, 1), &CancellationToken::new())
        .expect_err("a frame failing its CRC");
    assert_eq!(error.kind(), ErrorKind::Codec);
}

#[test]
fn ac3_decoder_reports_e_ac3_as_unsupported() {
    let fixture = &FIXTURES[1];
    let frames = frames(fixture.bytes);
    // `bsid` 16, E-AC-3, in the top five bits of the sixth byte.
    let mut frame = frames[0].to_vec();
    frame[5] = (16 << 3) | (frame[5] & 7);
    let error = parse_ac3_frame_header(&frame).expect_err("an E-AC-3 header");
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    let mut decoder =
        SoftwareAc3Decoder::new(fixture.channels, fixture.sample_rate, Limits::default())
            .expect("decoder");
    let error = decoder
        .decode(&packet(&frame, 0), &CancellationToken::new())
        .expect_err("an E-AC-3 frame");
    assert_eq!(error.kind(), ErrorKind::Unsupported);
}

#[test]
fn ac3_frame_headers_describe_their_streams() {
    let expected = [
        (32_000, 1, 1, false, 64_000),
        (48_000, 2, 2, false, 192_000),
        (44_100, 4, 4, true, 192_000),
        (48_000, 6, 7, true, 384_000),
        (48_000, 2, 2, false, 192_000),
        (44_100, 2, 0, false, 128_000),
    ];
    for (fixture, (sample_rate, channels, acmod, lfe, bit_rate)) in FIXTURES.iter().zip(expected) {
        let header = parse_ac3_frame_header(fixture.bytes).expect("header");
        assert_eq!(header.sample_rate, sample_rate, "{}", fixture.name);
        assert_eq!(header.channels, channels, "{}", fixture.name);
        assert_eq!(header.acmod, acmod, "{}", fixture.name);
        assert_eq!(header.lfe, lfe, "{}", fixture.name);
        assert_eq!(header.bit_rate, bit_rate, "{}", fixture.name);
    }
    // 44.1 kHz frames alternate between the two sizes of their frame size
    // code to keep the bit rate exact.
    let sizes: Vec<usize> = frames(FIXTURES[2].bytes).iter().map(|f| f.len()).collect();
    assert!(sizes.contains(&834) && sizes.contains(&836), "{sizes:?}");
}
