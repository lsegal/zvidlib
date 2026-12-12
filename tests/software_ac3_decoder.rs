//! `SoftwareAc3Decoder`, zvidlib's pure-Rust AC-3 decoder, on AC-3 in MP4
//! (`ac-3` sample entries) and Matroska (`A_AC3`) against FFmpeg's decode
//! (#809), on the 2.0 and 5.1 fixtures from #806. It runs on every platform;
//! `tests/native_ac3_decoder.rs` covers `NativeAc3Decoder`'s AudioToolbox
//! backend on macOS.
//!
//! Each fixture is read through the exact-range reader and held to FFmpeg's
//! decode of three windows of its presentation timeline, recorded in
//! `tests/fixtures/codec/ac3_software_reference.bin` by
//! `tools/ac3_reference/make_software_reference.py`. FFmpeg decodes with consistent
//! noise generation, seeding each frame's dither from the frame's bytes as
//! zvidlib's decoder does, so the two agree to within float rounding, and
//! each window must match the reference clearly better than it does one
//! sample early or late, which pins the timeline to the sample.
//!
//! A read of any range must also return exactly the samples a decode of the
//! whole track has there, however the reads before it left the decoder, and
//! on-demand playback must return the eager reader's samples. Last,
//! `OnDemandPlayer` plays AC-3 through `NativeAc3Decoder`, whichever backend
//! that picks.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib::io::MemorySource;
use zvidlib::{
    AC3_PREROLL_PACKETS, AudioPacketProvider, AudioSampleReader, CancellationToken, Codec,
    ErrorKind, Limits, OnDemandAudioSource, PlaybackAudioSource, PrefetchAudioSource, SampleRange,
    SoftwareAc3Decoder, TrackAudioPacketProvider, TrackSampleLoader,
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
    let bytes = include_bytes!("fixtures/codec/ac3_software_reference.bin");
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

fn open_reader(fixture: &Fixture) -> AudioSampleReader<SoftwareAc3Decoder> {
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
        SoftwareAc3Decoder::new(fixture.channels, fixture.sample_rate, limits).unwrap(),
        packets,
        fixture.sample_rate,
        fixture.channels,
        timing,
        AC3_PREROLL_PACKETS,
        limits,
    )
    .unwrap()
}

fn read(reader: &mut AudioSampleReader<SoftwareAc3Decoder>, start: u64, len: u64) -> Vec<f32> {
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
        let provider = block_on(loader.ac3_packet_provider()).unwrap();
        loader
            .check_audio_budget(&provider, AC3_PREROLL_PACKETS)
            .unwrap();
        let reader = AudioSampleReader::from_provider(
            SoftwareAc3Decoder::new(fixture.channels, fixture.sample_rate, limits).unwrap(),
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

/// `OnDemandPlayer` plays a VP9 video's AC-3 audio from an MP4 and from a
/// Matroska file, choosing the AC-3 decoder and packet provider itself, and
/// schedules exactly the samples the eager reader decodes.
#[cfg(all(feature = "vp9-decoder", any(unix, windows)))]
mod player {
    use super::*;
    use std::sync::{Arc, Mutex};
    use zvidlib::{
        AudioBuffer, AudioOutputBackend, AudioOutputOpener, NativeAc3Decoder, NativeAudioOutput,
        OnDemandOptions, OnDemandPlayer, PlaybackAudioOutput,
    };

    #[derive(Clone, Default)]
    struct Recorded {
        clock: Arc<Mutex<u64>>,
        buffers: Arc<Mutex<Vec<AudioBuffer>>>,
    }

    struct Backend(Recorded);

    impl AudioOutputBackend for Backend {
        fn clock_samples(&self) -> u64 {
            *self.0.clock.lock().unwrap()
        }
        fn start(&mut self, _: u64) -> zvidlib::Result<()> {
            Ok(())
        }
        fn schedule(&mut self, buffer: AudioBuffer, _: u64) -> zvidlib::Result<()> {
            self.0.buffers.lock().unwrap().push(buffer);
            Ok(())
        }
        fn cancel_queued(&mut self, _: u64) -> zvidlib::Result<()> {
            Ok(())
        }
        fn stop(&mut self) -> zvidlib::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn plays_ac3_audio_on_demand() {
        let fixtures: [(&str, &[u8]); 2] = [
            (
                "ac3_vp9_48k.mp4",
                include_bytes!("../crates/zvidlib-ac3-decoder/tests/fixtures/ac3_vp9_48k.mp4"),
            ),
            (
                "ac3_vp9_48k.mkv",
                include_bytes!("../crates/zvidlib-ac3-decoder/tests/fixtures/ac3_vp9_48k.mkv"),
            ),
        ];
        for (name, bytes) in fixtures {
            let fixture = Fixture {
                name,
                bytes,
                sample_rate: 48_000,
                channels: 2,
                presentation_length: 0,
            };
            // The player decodes through `NativeAc3Decoder`, so the eager
            // reader does too: the platform's decoder on macOS and Windows
            // where it takes the stream, the pure-Rust decoder elsewhere.
            let limits = Limits::default();
            let source = MemorySource::new(bytes.to_vec());
            let (track, timing) =
                block_on(zvidlib::container::open_audio_track(&source, 0, &limits)).unwrap();
            let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
            let decoder = NativeAc3Decoder::for_track(&track, limits).unwrap();
            // The pure-Rust decoder decodes every frame the same however a
            // read reached it; a platform decoder agrees with itself to
            // within float rounding.
            let tolerance = if decoder.is_software() { 0.0 } else { 1e-3 };
            let mut eager = AudioSampleReader::new(
                decoder,
                packets,
                fixture.sample_rate,
                fixture.channels,
                timing,
                AC3_PREROLL_PACKETS,
                limits,
            )
            .unwrap();

            let recorded = Recorded::default();
            let opener_recorded = recorded.clone();
            let opener: AudioOutputOpener = Box::new(move |_, _| {
                Ok(
                    Box::new(NativeAudioOutput(Backend(opener_recorded.clone())))
                        as Box<dyn PlaybackAudioOutput>,
                )
            });
            let mut player = OnDemandPlayer::with_output(
                MemorySource::new(bytes.to_vec()),
                OnDemandOptions::default(),
                opener,
            )
            .unwrap();
            assert_eq!(player.sample_rate(), Some(48_000), "{name}");
            assert_eq!(player.audio_tracks()[0].codec, Codec::Ac3, "{name}");
            player.play().unwrap();
            for _ in 0..4 {
                *recorded.clock.lock().unwrap() += 4_800;
                player.present().unwrap();
            }
            player.seek(std::time::Duration::from_millis(200)).unwrap();
            player.present().unwrap();

            let buffers = recorded.buffers.lock().unwrap();
            assert!(!buffers.is_empty(), "{name}: no audio was scheduled");
            assert!(
                buffers.iter().any(|buffer| buffer.range.start == 9_600),
                "{name}: nothing was scheduled from the seek"
            );
            for buffer in buffers.iter() {
                let expected = eager
                    .get_range(buffer.range, &CancellationToken::new())
                    .unwrap();
                assert_eq!(buffer.channels, 2, "{name}");
                assert_eq!(buffer.samples.len(), expected.samples.len(), "{name}");
                let largest = buffer
                    .samples
                    .iter()
                    .zip(&expected.samples)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    largest <= tolerance,
                    "{name}: {:?} differs from the eager decode by {largest}",
                    buffer.range
                );
            }
        }
    }
}
