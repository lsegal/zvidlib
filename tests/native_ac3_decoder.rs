//! `NativeAc3Decoder` on AC-3 in MP4 (`ac-3` sample entries) and Matroska
//! (`A_AC3`) against FFmpeg's decode (#809), on the 2.0 and 5.1 fixtures
//! from #806.
//!
//! Each fixture is read through the exact-range reader and held to FFmpeg's
//! decode of three windows of its presentation timeline, recorded in
//! `tests/fixtures/codec/ac3_reference.bin` by
//! `tools/ac3_reference/make_reference.py`. FFmpeg decodes with consistent
//! noise generation, seeding each frame's dither from the frame's bytes as
//! zvidlib's decoder does, so the two agree to within float rounding, and
//! each window must match the reference clearly better than it does one
//! sample early or late, which pins the timeline to the sample.
//!
//! A read of any range must also return exactly the samples a decode of the
//! whole track has there, however the reads before it left the decoder, and
//! on-demand playback must return the eager reader's samples.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib::io::MemorySource;
use zvidlib::{
    AC3_PREROLL_PACKETS, AudioPacketProvider, AudioSampleReader, CancellationToken, Codec,
    ErrorKind, Limits, NativeAc3Decoder, OnDemandAudioSource, PlaybackAudioSource,
    PrefetchAudioSource, SampleRange, TrackAudioPacketProvider, TrackSampleLoader,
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
        name: "ac3_stereo_48k.mp4",
        bytes: include_bytes!(
            "../crates/zvidlib-container/tests/fixtures/dolby/ac3_stereo_48k.mp4"
        ),
        sample_rate: 48_000,
        channels: 2,
        presentation_length: 24_000,
    },
    Fixture {
        name: "ac3_stereo_48k.mkv",
        bytes: include_bytes!(
            "../crates/zvidlib-container/tests/fixtures/dolby/ac3_stereo_48k.mkv"
        ),
        sample_rate: 48_000,
        channels: 2,
        presentation_length: 24_000,
    },
    Fixture {
        name: "ac3_5.1_44k.mp4",
        bytes: include_bytes!("../crates/zvidlib-container/tests/fixtures/dolby/ac3_5.1_44k.mp4"),
        sample_rate: 44_100,
        channels: 6,
        presentation_length: 22_050,
    },
    Fixture {
        name: "ac3_5.1_44k.mkv",
        bytes: include_bytes!("../crates/zvidlib-container/tests/fixtures/dolby/ac3_5.1_44k.mkv"),
        sample_rate: 44_100,
        channels: 6,
        presentation_length: 22_050,
    },
];

fn window_starts(length: u64) -> [u64; 3] {
    [0, length / 2 + 333, length - WINDOW]
}

/// The fixture's reference windows, in [`window_starts`] order.
fn reference_windows(index: usize) -> Vec<Vec<f32>> {
    let bytes = include_bytes!("fixtures/codec/ac3_reference.bin");
    let mut offset = 0;
    let mut windows = Vec::new();
    for (position, fixture) in FIXTURES.iter().enumerate() {
        for _ in 0..3 {
            let len = WINDOW as usize * usize::from(fixture.channels) * 4;
            if position == index {
                windows.push(
                    bytes[offset..offset + len]
                        .chunks_exact(4)
                        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                        .collect(),
                );
            }
            offset += len;
        }
    }
    assert_eq!(offset, bytes.len(), "reference size");
    windows
}

fn open_reader(fixture: &Fixture) -> AudioSampleReader<NativeAc3Decoder> {
    let limits = Limits::default();
    let source = MemorySource::new(fixture.bytes.to_vec());
    let (track, timing) =
        block_on(zvidlib::container::open_audio_track(&source, 0, &limits)).unwrap();
    assert_eq!(track.codec, Codec::Ac3, "{}", fixture.name);
    assert_eq!(track.audio_sample_rate().unwrap(), fixture.sample_rate);
    assert_eq!(track.ac3_config().unwrap().channels(), fixture.channels);
    let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();

    // The on-demand provider indexes the same intervals without reading.
    let provider = TrackAudioPacketProvider::new(track.clone(), source.clone()).unwrap();
    assert_eq!(provider.len(), packets.len());
    for (index, packet) in packets.iter().enumerate() {
        assert_eq!(provider.decoded_range(index), packet.decoded_range);
        assert_eq!(&*provider.read(index).unwrap(), packet.data.as_slice());
    }

    AudioSampleReader::new(
        NativeAc3Decoder::new(fixture.channels, fixture.sample_rate, limits).unwrap(),
        packets,
        fixture.sample_rate,
        fixture.channels,
        timing,
        AC3_PREROLL_PACKETS,
        limits,
    )
    .unwrap()
}

fn read(reader: &mut AudioSampleReader<NativeAc3Decoder>, start: u64, len: u64) -> Vec<f32> {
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
fn ac3_tracks_decode_like_ffmpeg() {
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
fn ac3_range_reads_match_a_whole_decode() {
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

/// On-demand playback's audio: a [`TrackSampleLoader`]'s AC-3 provider
/// indexes the packets without reading any, and an [`OnDemandAudioSource`]
/// over it returns the eager reader's samples as prefetches load what reads
/// reach, within a budget a few frames over the preroll.
#[test]
fn ac3_tracks_play_on_demand() {
    let limits = Limits::default();
    for fixture in &FIXTURES {
        let source = MemorySource::new(fixture.bytes.to_vec());
        let (track, timing) =
            block_on(zvidlib::container::open_audio_track(&source, 0, &limits)).unwrap();
        let largest = track
            .samples
            .iter()
            .map(|sample| u64::from(sample.size))
            .max()
            .unwrap();
        let budget = largest * (AC3_PREROLL_PACKETS as u64 + 8);
        let loader = TrackSampleLoader::new(track.clone(), source, budget).unwrap();
        let provider = loader.ac3_packet_provider().unwrap();
        loader
            .check_audio_budget(&provider, AC3_PREROLL_PACKETS)
            .unwrap();
        let reader = AudioSampleReader::from_provider(
            NativeAc3Decoder::new(fixture.channels, fixture.sample_rate, limits).unwrap(),
            Box::new(provider),
            fixture.sample_rate,
            fixture.channels,
            timing,
            AC3_PREROLL_PACKETS,
            limits,
        )
        .unwrap();
        let mut audio = OnDemandAudioSource::new(reader, loader, 4);
        let mut eager = open_reader(fixture);
        let length = audio.presentation_length();
        assert_eq!(length, fixture.presentation_length, "{}", fixture.name);
        let cancellation = CancellationToken::new();
        for (start, len) in [
            (0, 4096),
            (length - 5000, 5000),
            (length / 2, 700),
            (100, 1),
        ] {
            let range = SampleRange::new(start, start + len).unwrap();
            let got = loop {
                match audio.read(range, &cancellation) {
                    Err(error) if error.kind() == ErrorKind::WouldBlock => {
                        block_on(audio.prefetch(range)).unwrap();
                    }
                    result => break result.unwrap(),
                }
            };
            let expected = eager.get_range(range, &cancellation).unwrap();
            assert_eq!(got.samples, expected.samples, "{} {range:?}", fixture.name);
            assert!(audio.loader().resident_bytes() <= budget);
        }
    }
}
