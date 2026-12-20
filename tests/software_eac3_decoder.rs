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

use audio_support::{
    ReferenceCheck, assert_range_reads_match_a_whole_decode, block_on, read_range,
};

use zvidlib::io::MemorySource;
use zvidlib::{AC3_PREROLL_PACKETS, AudioSampleReader, Codec, Limits, SoftwareEac3Decoder};

/// Frames in each reference window.
const WINDOW: u64 = 512;

/// FFmpeg's reference windows, which every window must match to 110 dB (the
/// decoders agree to about 135 dB) and 10 dB better than one sample off.
const CHECK: ReferenceCheck = ReferenceCheck {
    window: WINDOW,
    min_snr_db: 110.0,
    min_alignment_margin_db: 10.0,
};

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
        let whole = read_range(&mut reader, 0, length);
        CHECK.assert_windows(
            fixture.name,
            &whole,
            fixture.channels,
            window_starts(length)
                .into_iter()
                .zip(reference_windows(index)),
        );
    }
}

#[test]
fn eac3_range_reads_match_a_whole_decode() {
    for fixture in &FIXTURES {
        assert_range_reads_match_a_whole_decode(
            fixture.name,
            (fixture.presentation_length, fixture.channels),
            || open_reader(fixture),
        );
    }
}
