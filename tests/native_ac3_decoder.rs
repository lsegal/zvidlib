//! `NativeAc3Decoder` on AC-3 and E-AC-3 in MP4 (`ac-3`/`ec-3` sample
//! entries) and Matroska (`A_AC3`/`A_EAC3`) against FFmpeg's decode (#807).
//!
//! On Windows each fixture is read through the exact-range reader, decoded by
//! Media Foundation's Dolby decoder MFT, and held to FFmpeg's decode of three
//! windows of its presentation timeline, recorded in
//! `tests/fixtures/codec/ac3_reference.bin` by
//! `tools/ac3_reference/make_reference.py`. The two decoders are not
//! bit-exact, so the PCM is compared by signal-to-noise ratio, and each window
//! must match the reference clearly better than it does one sample early or
//! late, which pins the priming the container trims to the sample.
//!
//! A Windows host without a decoding Dolby MFT - Windows Server, whose MFT
//! only passes the stream through as S/PDIF, or an N edition - and every
//! other platform must report `Unsupported`.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib::io::MemorySource;
use zvidlib::{Codec, ErrorKind, Limits, NativeAc3Decoder};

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

struct Fixture {
    name: &'static str,
    bytes: &'static [u8],
    codec: Codec,
    sample_rate: u32,
    channels: u16,
    /// FFmpeg's decoded length after trimming.
    #[cfg_attr(not(windows), allow(dead_code))]
    presentation_length: u64,
}

macro_rules! dolby {
    ($name:literal) => {
        include_bytes!(concat!(
            "../crates/zvidlib-container/tests/fixtures/dolby/",
            $name
        ))
    };
}

/// Half a second of FFmpeg's `ac3` and `eac3` encoders, in its MP4 muxer
/// (with an edit list trimming the encoder's 256-sample priming) and its
/// Matroska muxer (with `CodecDelay`).
const FIXTURES: [Fixture; 6] = [
    Fixture {
        name: "ac3_stereo_48k.mp4",
        bytes: dolby!("ac3_stereo_48k.mp4"),
        codec: Codec::Ac3,
        sample_rate: 48_000,
        channels: 2,
        presentation_length: 24_000,
    },
    Fixture {
        name: "ac3_stereo_48k.mkv",
        bytes: dolby!("ac3_stereo_48k.mkv"),
        codec: Codec::Ac3,
        sample_rate: 48_000,
        channels: 2,
        presentation_length: 24_000,
    },
    Fixture {
        name: "ac3_5.1_44k.mp4",
        bytes: dolby!("ac3_5.1_44k.mp4"),
        codec: Codec::Ac3,
        sample_rate: 44_100,
        channels: 6,
        presentation_length: 22_050,
    },
    Fixture {
        name: "ac3_5.1_44k.mkv",
        bytes: dolby!("ac3_5.1_44k.mkv"),
        codec: Codec::Ac3,
        sample_rate: 44_100,
        channels: 6,
        presentation_length: 22_050,
    },
    Fixture {
        name: "eac3_5.1_48k.mp4",
        bytes: dolby!("eac3_5.1_48k.mp4"),
        codec: Codec::Eac3,
        sample_rate: 48_000,
        channels: 6,
        presentation_length: 24_000,
    },
    Fixture {
        name: "eac3_5.1_48k.mkv",
        bytes: dolby!("eac3_5.1_48k.mkv"),
        codec: Codec::Eac3,
        sample_rate: 48_000,
        channels: 6,
        presentation_length: 24_000,
    },
];

fn open_track(fixture: &Fixture) -> (zvidlib::Track, zvidlib::AudioTrackTiming, MemorySource) {
    let source = MemorySource::new(fixture.bytes.to_vec());
    let (track, timing) = block_on(zvidlib::container::open_audio_track(
        &source,
        0,
        &Limits::default(),
    ))
    .unwrap();
    assert_eq!(track.codec, fixture.codec, "{}", fixture.name);
    assert_eq!(track.audio_sample_rate().unwrap(), fixture.sample_rate);
    assert_eq!(track.channels, Some(fixture.channels), "{}", fixture.name);
    (track, timing, source)
}

#[cfg(not(windows))]
#[test]
fn ac3_tracks_report_unsupported_without_a_backend() {
    for fixture in &FIXTURES {
        let (track, _, _) = open_track(fixture);
        let error = NativeAc3Decoder::for_track(&track, Limits::default())
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{}", fixture.name);
    }
}

#[test]
fn ac3_decoder_refuses_other_tracks_and_impossible_layouts() {
    let limits = Limits::default();
    let mp3 = MemorySource::new(include_bytes!("fixtures/codec/mp3_stereo_44k.mp4").to_vec());
    let (track, _) = block_on(zvidlib::container::open_audio_track(&mp3, 0, &limits)).unwrap();
    let error = NativeAc3Decoder::for_track(&track, limits).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    for (format, channels, output) in [
        (zvidlib::Ac3Format::Ac3, 7, 7),
        (zvidlib::Ac3Format::Eac3, 9, 2),
        (zvidlib::Ac3Format::Ac3, 2, 6),
        (zvidlib::Ac3Format::Ac3, 2, 0),
    ] {
        let error = NativeAc3Decoder::new(format, 48_000, channels, output, limits)
            .err()
            .unwrap();
        assert_eq!(
            error.kind(),
            ErrorKind::Unsupported,
            "{channels} -> {output}"
        );
    }
}

#[cfg(windows)]
mod windows {
    use super::*;
    use zvidlib::{
        AudioSampleReader, CancellationToken, OnDemandAudioSource, PlaybackAudioSource,
        PrefetchAudioSource, SampleRange, TrackSampleLoader,
    };

    /// Frames in each reference window.
    const WINDOW: u64 = 512;

    /// The signal-to-noise ratio, in dB, every window must reach against
    /// FFmpeg's decode.
    const MIN_SNR_DB: f32 = 60.0;

    /// How much closer to the reference a window must be than the same window
    /// one sample early or late.
    const MIN_ALIGNMENT_MARGIN_DB: f32 = 10.0;

    /// A sync frame's first block overlaps the previous frame's last.
    const PREROLL: usize = 1;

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

    /// Whether this host's Media Foundation decodes Dolby audio. Windows
    /// Server, which GitHub's runners use, ships a Dolby MFT that only passes
    /// the stream through as S/PDIF, and the N editions none at all; there
    /// the decoder must report `Unsupported`, and nothing else.
    fn host_decodes_dolby() -> bool {
        let (track, _, _) = open_track(&FIXTURES[0]);
        match NativeAc3Decoder::for_track(&track, Limits::default()) {
            Ok(_) => true,
            Err(error) => {
                assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
                eprintln!("skipping: {error}");
                false
            }
        }
    }

    fn open_reader(fixture: &Fixture) -> AudioSampleReader<NativeAc3Decoder> {
        let limits = Limits::default();
        let (track, timing, source) = open_track(fixture);
        let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
        let decoder = NativeAc3Decoder::for_track(&track, limits).unwrap();
        assert_eq!(decoder.channels(), fixture.channels);
        AudioSampleReader::new(
            decoder,
            packets,
            fixture.sample_rate,
            fixture.channels,
            timing,
            PREROLL,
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
        if !host_decodes_dolby() {
            return;
        }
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
                eprintln!("{} window at {start}: {snr:.1} dB", fixture.name);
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
        if !host_decodes_dolby() {
            return;
        }
        for fixture in &FIXTURES {
            let length = fixture.presentation_length;
            let channels = usize::from(fixture.channels);
            let whole = read(&mut open_reader(fixture), 0, length);
            let slice = |start: u64, len: u64| {
                &whole[start as usize * channels..(start + len) as usize * channels]
            };
            // Fresh readers, which decode from a reset with preroll, at
            // windows on and off frame boundaries.
            for (start, len) in [(0, 100), (1536 * 5 + 7, 999), (length - 77, 77)] {
                let got = read(&mut open_reader(fixture), start, len);
                let snr = snr_db(&got, slice(start, len));
                assert!(
                    snr >= MIN_SNR_DB,
                    "{} fresh read of {start}+{len}: {snr:.1} dB against a whole decode",
                    fixture.name
                );
            }
            // One reader seeking backwards and forwards.
            let mut reader = open_reader(fixture);
            for (start, len) in [(length - 3000, 3000), (10, 4000), (length / 2 - 600, 1200)] {
                let got = read(&mut reader, start, len);
                let snr = snr_db(&got, slice(start, len));
                assert!(
                    snr >= MIN_SNR_DB,
                    "{} seek to {start}+{len}: {snr:.1} dB against a whole decode",
                    fixture.name
                );
            }
        }
    }

    /// On-demand playback's audio: a [`TrackSampleLoader`]'s AC-3 provider
    /// times the packets from the first one's sync frames, and an
    /// [`OnDemandAudioSource`] over it returns the eager reader's samples as
    /// prefetches load what reads reach.
    #[test]
    fn ac3_tracks_play_on_demand() {
        if !host_decodes_dolby() {
            return;
        }
        let limits = Limits::default();
        for fixture in &FIXTURES {
            let (track, timing, source) = open_track(fixture);
            let largest = track
                .samples
                .iter()
                .map(|sample| u64::from(sample.size))
                .max()
                .unwrap();
            let budget = largest * (PREROLL as u64 + 16);
            let loader = TrackSampleLoader::new(track.clone(), source, budget).unwrap();
            let provider = block_on(loader.ac3_packet_provider()).unwrap();
            loader.check_audio_budget(&provider, PREROLL).unwrap();
            let reader = AudioSampleReader::from_provider(
                NativeAc3Decoder::for_track(&track, limits).unwrap(),
                Box::new(provider),
                fixture.sample_rate,
                fixture.channels,
                timing,
                PREROLL,
                limits,
            )
            .unwrap();
            let mut audio = OnDemandAudioSource::new(reader, loader, 8);
            let mut eager = open_reader(fixture);
            let length = audio.presentation_length();
            assert_eq!(length, fixture.presentation_length, "{}", fixture.name);
            let cancellation = CancellationToken::new();
            for (start, len) in [(0, 4096), (length - 5000, 5000), (length / 2, 700)] {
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
}
