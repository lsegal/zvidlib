//! `SoftwareEac3Decoder`, zvidlib's pure-Rust E-AC-3 decoder, on E-AC-3 in
//! MP4 (`ec-3` sample entries) and Matroska (`A_EAC3`) against FFmpeg's
//! decode (#883): the 5.1 fixtures from #806, which FFmpeg's encoder wrote,
//! and 7.1 from the decoder crate's test-only stream writer, an AHT 5.1
//! independent substream with a dependent substream adding the back pair.
//! It runs on every platform.
//!
//! Each fixture is read through the exact-range reader and held to FFmpeg's
//! decode of three windows of its presentation timeline, recorded in
//! `tests/fixtures/codec/eac3_software_reference.bin` by
//! `tools/ac3_reference/make_software_reference.py`. FFmpeg decodes with
//! consistent noise generation, seeding each packet's dither from its bytes
//! as zvidlib's decoder does, so the two agree to within float rounding, and
//! each window must match the reference clearly better than it does one
//! sample early or late, which pins the timeline to the sample. A read of
//! any range must also return exactly the samples a decode of the whole
//! track has there, however the reads before it left the decoder.

#![cfg(not(target_arch = "wasm32"))]

mod audio_support;

use audio_support::block_on;

use zvidlib::io::MemorySource;
use zvidlib::{
    AC3_PREROLL_PACKETS, AudioSampleReader, CancellationToken, Codec, Limits, SampleRange,
    SoftwareEac3Decoder,
};

/// Frames in each reference window.
const WINDOW: u64 = 512;

/// The signal-to-noise ratio, in dB, every window must reach against FFmpeg's
/// decode. The decoders agree to about 135 dB.
const MIN_SNR_DB: f32 = 110.0;

/// How much closer to the reference a window must be than the same window one
/// sample early or late.
const MIN_ALIGNMENT_MARGIN_DB: f32 = 10.0;

struct Fixture {
    name: &'static str,
    bytes: &'static [u8],
    sample_rate: u32,
    channels: u16,
    /// FFmpeg's decoded length after trimming.
    presentation_length: u64,
}

const FIXTURES: [Fixture; 4] = [
    Fixture {
        name: "eac3_5.1_48k.mp4",
        bytes: include_bytes!("../crates/zvidlib-container/tests/fixtures/dolby/eac3_5.1_48k.mp4"),
        sample_rate: 48_000,
        channels: 6,
        presentation_length: 24_000,
    },
    Fixture {
        name: "eac3_5.1_48k.mkv",
        bytes: include_bytes!("../crates/zvidlib-container/tests/fixtures/dolby/eac3_5.1_48k.mkv"),
        sample_rate: 48_000,
        channels: 6,
        presentation_length: 24_000,
    },
    Fixture {
        name: "eac3_7_1_48k.mp4",
        bytes: include_bytes!("../crates/zvidlib-ac3-decoder/tests/fixtures/eac3_7_1_48k.mp4"),
        sample_rate: 48_000,
        channels: 8,
        presentation_length: 12_288,
    },
    Fixture {
        name: "eac3_7_1_48k.mkv",
        bytes: include_bytes!("../crates/zvidlib-ac3-decoder/tests/fixtures/eac3_7_1_48k.mkv"),
        sample_rate: 48_000,
        channels: 8,
        presentation_length: 12_288,
    },
];

fn window_starts(length: u64) -> [u64; 3] {
    [0, length / 2 + 333, length - WINDOW]
}

/// The fixture's reference windows, in [`window_starts`] order.
fn reference_windows(index: usize) -> Vec<Vec<f32>> {
    audio_support::reference_windows(
        include_bytes!("fixtures/codec/eac3_software_reference.bin"),
        FIXTURES.iter().map(|fixture| fixture.channels),
        WINDOW,
        3,
        index,
    )
}

fn open_reader(fixture: &Fixture) -> AudioSampleReader<SoftwareEac3Decoder> {
    let limits = Limits::default();
    let source = MemorySource::new(fixture.bytes.to_vec());
    let (track, timing) =
        block_on(zvidlib::container::open_audio_track(&source, 0, &limits)).unwrap();
    assert_eq!(track.codec, Codec::Eac3, "{}", fixture.name);
    assert_eq!(track.audio_sample_rate().unwrap(), fixture.sample_rate);
    assert_eq!(track.eac3_config().unwrap().channels(), fixture.channels);
    let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();

    AudioSampleReader::new(
        SoftwareEac3Decoder::new(fixture.channels, fixture.sample_rate, limits).unwrap(),
        packets,
        fixture.sample_rate,
        fixture.channels,
        timing,
        AC3_PREROLL_PACKETS,
        limits,
    )
    .unwrap()
}

fn read(reader: &mut AudioSampleReader<SoftwareEac3Decoder>, start: u64, len: u64) -> Vec<f32> {
    reader
        .get_range(
            SampleRange::new(start, start + len).unwrap(),
            &CancellationToken::new(),
        )
        .unwrap()
        .samples
}

fn snr_db(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let signal: f64 = expected.iter().map(|&s| f64::from(s).powi(2)).sum();
    let noise: f64 = actual
        .iter()
        .zip(expected)
        .map(|(&a, &e)| (f64::from(a) - f64::from(e)).powi(2))
        .sum();
    (10.0 * (signal / noise.max(1e-30)).log10()) as f32
}

#[test]
fn eac3_tracks_decode_like_ffmpeg() {
    for (index, fixture) in FIXTURES.iter().enumerate() {
        let mut reader = open_reader(fixture);
        assert_eq!(
            reader.presentation_length(),
            fixture.presentation_length,
            "{}",
            fixture.name
        );
        let length = fixture.presentation_length;
        let channels = usize::from(fixture.channels);
        let whole = read(&mut reader, 0, length);
        for (start, expected) in window_starts(length)
            .into_iter()
            .zip(reference_windows(index))
        {
            let at = |offset: u64| {
                let first = offset as usize * channels;
                &whole[first..first + WINDOW as usize * channels]
            };
            let snr = snr_db(at(start), &expected);
            assert!(
                snr >= MIN_SNR_DB,
                "{} window at {start}: {snr:.1} dB against FFmpeg",
                fixture.name
            );
            let mut neighbors = Vec::new();
            if start + WINDOW < length {
                neighbors.push(snr_db(at(start + 1), &expected));
            }
            if start > 0 {
                neighbors.push(snr_db(at(start - 1), &expected));
            }
            for neighbor in neighbors {
                assert!(
                    snr - neighbor >= MIN_ALIGNMENT_MARGIN_DB,
                    "{} window at {start}: {snr:.1} dB, but {neighbor:.1} dB a sample off",
                    fixture.name
                );
            }
        }
    }
}

#[test]
fn eac3_range_reads_match_a_whole_decode() {
    for fixture in &FIXTURES {
        let length = fixture.presentation_length;
        let channels = usize::from(fixture.channels);
        let whole = read(&mut open_reader(fixture), 0, length);
        let slice = |start: u64, len: u64| {
            &whole[start as usize * channels..(start + len) as usize * channels]
        };
        // Fresh readers, which decode from a reset with preroll, at windows
        // on and off frame boundaries.
        for (start, len) in [
            (0, 100),
            (1536 * 5 + 7, 999),
            (length / 3, 2048),
            (length - 77, 77),
        ] {
            assert_eq!(
                read(&mut open_reader(fixture), start, len),
                slice(start, len),
                "{} fresh read of {start}+{len}",
                fixture.name
            );
        }
        // One reader seeking backwards and forwards.
        let mut reader = open_reader(fixture);
        for (start, len) in [
            (length - 3000, 3000),
            (10, 4000),
            (length / 2, 1),
            (length / 2 - 600, 1200),
        ] {
            assert_eq!(
                read(&mut reader, start, len),
                slice(start, len),
                "{} seek to {start}+{len}",
                fixture.name
            );
        }
    }
}
