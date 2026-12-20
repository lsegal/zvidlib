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

mod audio_support;

use audio_support::{
    ReferenceCheck, assert_range_reads_match_a_whole_decode, block_on, read_range,
};

use zvidlib::io::MemorySource;
use zvidlib::{
    AC3_PREROLL_PACKETS, AudioPacketProvider, AudioSampleReader, CancellationToken, Codec,
    ErrorKind, Limits, OnDemandAudioSource, PlaybackAudioSource, PrefetchAudioSource, SampleRange,
    SoftwareAc3Decoder, TrackAudioPacketProvider, TrackSampleLoader,
};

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
    audio_support::reference_windows(
        include_bytes!("fixtures/codec/ac3_software_reference.bin"),
        FIXTURES.iter().map(|fixture| fixture.channels),
        WINDOW,
        3,
        index,
    )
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
fn ac3_range_reads_match_a_whole_decode() {
    for fixture in &FIXTURES {
        assert_range_reads_match_a_whole_decode(
            fixture.name,
            (fixture.presentation_length, fixture.channels),
            || open_reader(fixture),
        );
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
    use audio_support::player::{OnDemandPlayback, play_on_demand};
    use zvidlib::NativeAc3Decoder;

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
                48_000,
                2,
                timing,
                AC3_PREROLL_PACKETS,
                limits,
            )
            .unwrap();

            let expect = OnDemandPlayback {
                codec: Codec::Ac3,
                sample_rate: 48_000,
                channels: 2,
                seek: std::time::Duration::from_millis(200),
                tolerance,
            };
            play_on_demand(name, bytes, &mut eager, &expect);
        }
    }
}
