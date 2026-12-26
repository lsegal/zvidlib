//! `NativeAacDecoder` on HE-AAC v1 (SBR) and HE-AAC v2 (SBR and parametric
//! stereo) against FFmpeg's decode (#702).
//!
//! Each fixture is read through the exact-range reader, the same way the AAC-LC
//! tests in `native_aac_decoder.rs` read theirs, and held to FFmpeg's decode of
//! three windows of it, recorded in `tests/fixtures/codec/aac_he_reference.bin`
//! by `tools/aac_he_reference/make_reference.py`. FFmpeg decodes every access
//! unit in order from the first. The decoders are not bit-exact with FFmpeg's
//! or each other, so the PCM is compared by signal-to-noise ratio, and each
//! window must match the reference clearly better than it does one sample
//! early or late, which pins the SBR output rate, the decoder delay and the
//! edit-list trim to the sample.
//!
//! A read that starts mid-stream cannot match an in-order decode that closely,
//! with any decoder, FFmpeg's included. SBR fills the high band partly with
//! noise and sinusoids whose generators run on from wherever decoding started,
//! and an encoder may code SBR envelopes and parametric stereo parameters as
//! differences from the previous frame without ever restarting them, as
//! AudioToolbox's does. So after a seek the high band has the right energy
//! but not the same waveform, and HE-AAC v2's stereo balance can be a decibel
//! or two off. Random-access reads are held to the waveform below the SBR
//! band, where the AAC-LC core is decoded exactly, and to the energy of each
//! channel.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib::io::MemorySource;
use zvidlib::{
    AacSampleReader, CancellationToken, Limits, Mp4Demuxer, Mp4DemuxerOptions, NativeAacDecoder,
    SampleRange, TrackKind,
};

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    loop {
        match Pin::new(&mut future).poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

/// Frames in each reference window.
const WINDOW: u64 = 1024;

/// The preroll zvidlib's AAC readers use.
const PREROLL: usize = 2;

/// The signal-to-noise ratio, in dB, an in-order window must reach against
/// FFmpeg's. AudioToolbox and `rusty_aac` agree with FFmpeg to better than
/// 100 dB on the HE-AAC v1 fixtures and 60 dB or more on the HE-AAC v2 one
/// once its parametric stereo has settled, but decoders start parametric
/// stereo differently, and the v2 fixture's first window agrees to about
/// 28 dB.
const MIN_SNR_DB: f32 = 20.0;

/// The signal-to-noise ratio, in dB, a random-access window's mono sum must
/// reach against FFmpeg's below [`CORE_BAND_HZ`]. Measured at 70 dB or more
/// on the HE-AAC v1 fixtures and about 27 dB on the HE-AAC v2 one, whose
/// parametric stereo mixes the bands differently until its parameters
/// converge.
const MIN_CORE_BAND_SNR_DB: f32 = 20.0;

/// The low-pass cutoff of the random-access comparison, under every fixture's
/// SBR crossover.
const CORE_BAND_HZ: f32 = 4_000.0;

/// How far, in dB, a random-access window's energy in each channel may be
/// from FFmpeg's.
const MAX_ENERGY_DIFFERENCE_DB: f32 = 3.0;

/// How much closer to the reference a window must be than the same window one
/// sample early or late.
const MIN_ALIGNMENT_MARGIN_DB: f32 = 5.0;

struct Fixture {
    name: &'static str,
    bytes: &'static [u8],
    audio_object_type: u8,
    presentation_length: u64,
}

const FIXTURES: [Fixture; 3] = [
    // AudioToolbox's HE-AAC through FFmpeg: the backward-compatible SBR
    // extension, a sample entry at the 44.1 kHz output rate, and an edit list
    // trimming 2112 frames of priming.
    Fixture {
        name: "aac_he_v1_stereo_44k.m4a",
        bytes: include_bytes!("fixtures/codec/aac_he_v1_stereo_44k.m4a"),
        audio_object_type: 5,
        presentation_length: 93_939,
    },
    // AudioToolbox's own HE-AAC v2: a mono core with the SBR and PS
    // extensions, and a sample table and entry at the 22.05 kHz core rate.
    Fixture {
        name: "aac_he_v2_44k.m4a",
        bytes: include_bytes!("fixtures/codec/aac_he_v2_44k.m4a"),
        audio_object_type: 29,
        presentation_length: 96_256,
    },
    // The first fixture remuxed from ADTS by FFmpeg: a plain AAC-LC
    // configuration whose SBR only the 44.1 kHz sample entry gives away.
    Fixture {
        name: "aac_he_v1_implicit_44k.m4a",
        bytes: include_bytes!("fixtures/codec/aac_he_v1_implicit_44k.m4a"),
        audio_object_type: 5,
        presentation_length: 96_256,
    },
];

/// Where each fixture's reference windows start: past the decoder's start-up
/// silence but still within the preroll of the first access unit, a point off
/// every access-unit boundary partway through, and the last full window.
fn window_starts(length: u64) -> [u64; 3] {
    [FIRST_WINDOW, length / 2 + 333, length - WINDOW]
}

/// The first window's start. A read of it decodes from the first access unit,
/// as FFmpeg's decode did.
const FIRST_WINDOW: u64 = 2048;

fn open_reader(fixture: &Fixture) -> AacSampleReader<NativeAacDecoder> {
    let limits = Limits::default();
    let source = MemorySource::new(fixture.bytes.to_vec());
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = movie
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Audio)
        .expect("the fixture has an audio track");
    let config = track.aac_config().unwrap();
    assert_eq!(
        (
            config.audio_object_type,
            config.sample_rate,
            config.channels
        ),
        (fixture.audio_object_type, 44_100, 2),
        "{}",
        fixture.name
    );
    assert_eq!(config.frame_length(), 2048, "{}", fixture.name);
    let timing = track.audio_timing(movie.movie_timescale).unwrap();
    let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
    assert!(
        packets
            .iter()
            .all(|packet| packet.decoded_range.len() == 2048),
        "{}: every access unit decodes to 2048 frames at the SBR rate",
        fixture.name
    );
    let decoder = NativeAacDecoder::new(&config, limits).unwrap();
    AacSampleReader::new(
        decoder,
        packets,
        config.sample_rate,
        config.channels,
        timing,
        PREROLL,
        limits,
    )
    .unwrap()
}

/// FFmpeg's windows for every fixture, in [`FIXTURES`] order and each
/// fixture's windows in [`window_starts`] order.
fn reference_windows() -> Vec<Vec<f32>> {
    let bytes = include_bytes!("fixtures/codec/aac_he_reference.bin");
    let mut samples = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()));
    let windows = (0..FIXTURES.len() * 3)
        .map(|_| samples.by_ref().take(WINDOW as usize * 2).collect())
        .collect();
    assert_eq!(samples.next(), None, "the reference holds only the windows");
    windows
}

fn snr_db(decoded: &[f32], reference: &[f32]) -> f32 {
    let signal: f32 = reference.iter().map(|sample| sample * sample).sum();
    let noise: f32 = decoded
        .iter()
        .zip(reference)
        .map(|(decoded, reference)| (decoded - reference) * (decoded - reference))
        .sum();
    10.0 * (signal / noise.max(f32::MIN_POSITIVE)).log10()
}

/// Holds `decoded` to [`MIN_SNR_DB`] against `reference`, and to agreeing with
/// it [`MIN_ALIGNMENT_MARGIN_DB`] better than either neighboring alignment.
fn assert_matches_reference(name: &str, start: u64, decoded: &[f32], reference: &[f32]) {
    assert_eq!(decoded.len(), reference.len(), "{name} at {start}");
    let (aligned, early, late) = alignments(decoded, reference);
    println!(
        "{name} window at {start}: {aligned:.1} dB aligned, {early:.1} dB a sample early, \
         {late:.1} dB a sample late"
    );
    assert!(
        aligned >= MIN_SNR_DB && aligned - early.max(late) >= MIN_ALIGNMENT_MARGIN_DB,
        "{name} window at {start} is {aligned:.1} dB from FFmpeg's decode ({early:.1} dB a \
         sample early, {late:.1} dB a sample late)"
    );
}

/// The signal-to-noise ratio of `decoded` against `reference`, both mono, as
/// they are and with `decoded` a sample early and a sample late.
fn alignments(decoded: &[f32], reference: &[f32]) -> (f32, f32, f32) {
    let step = 2;
    (
        snr_db(decoded, reference),
        snr_db(&decoded[step..], &reference[..reference.len() - step]),
        snr_db(&decoded[..decoded.len() - step], &reference[step..]),
    )
}

/// The mono sum of an interleaved stereo window, low-passed at
/// [`CORE_BAND_HZ`] with a windowed-sinc filter. Only the samples the filter
/// sees whole are kept.
fn core_band(stereo: &[f32]) -> Vec<f32> {
    const TAPS: usize = 127;
    let mono: Vec<f32> = stereo
        .chunks_exact(2)
        .map(|frame| frame[0] + frame[1])
        .collect();
    let cutoff = CORE_BAND_HZ / 44_100.0;
    let taps: Vec<f32> = (0..TAPS)
        .map(|index| {
            let n = index as f32 - (TAPS - 1) as f32 / 2.0;
            let sinc = if n == 0.0 {
                2.0 * cutoff
            } else {
                (2.0 * std::f32::consts::PI * cutoff * n).sin() / (std::f32::consts::PI * n)
            };
            let hamming =
                0.54 - 0.46 * (2.0 * std::f32::consts::PI * index as f32 / (TAPS - 1) as f32).cos();
            sinc * hamming
        })
        .collect();
    mono.windows(TAPS)
        .map(|window| {
            window
                .iter()
                .zip(&taps)
                .map(|(sample, tap)| sample * tap)
                .sum()
        })
        .collect()
}

fn channel_energy_db(stereo: &[f32], channel: usize) -> f32 {
    let energy: f32 = stereo
        .iter()
        .skip(channel)
        .step_by(2)
        .map(|sample| sample * sample)
        .sum();
    10.0 * energy.max(f32::MIN_POSITIVE).log10()
}

/// Holds a window read mid-stream to FFmpeg's in-order decode below the SBR
/// band, to the sample, and to its energy in each channel.
fn assert_random_access_matches_reference(
    name: &str,
    start: u64,
    decoded: &[f32],
    reference: &[f32],
) {
    assert_eq!(decoded.len(), reference.len(), "{name} at {start}");
    let decoded_core = core_band(decoded);
    let reference_core = core_band(reference);
    let (aligned, early, late) = {
        let step = 1;
        (
            snr_db(&decoded_core, &reference_core),
            snr_db(
                &decoded_core[step..],
                &reference_core[..reference_core.len() - step],
            ),
            snr_db(
                &decoded_core[..decoded_core.len() - step],
                &reference_core[step..],
            ),
        )
    };
    let energy = [0, 1]
        .map(|channel| channel_energy_db(decoded, channel) - channel_energy_db(reference, channel));
    println!(
        "{name} random access at {start}: core band {aligned:.1} dB aligned, {early:.1} dB a \
         sample early, {late:.1} dB a sample late; energy off by {:.2} and {:.2} dB",
        energy[0], energy[1]
    );
    assert!(
        aligned >= MIN_CORE_BAND_SNR_DB && aligned - early.max(late) >= MIN_ALIGNMENT_MARGIN_DB,
        "{name} random access at {start}: core band {aligned:.1} dB from FFmpeg's decode \
         ({early:.1} dB a sample early, {late:.1} dB a sample late)"
    );
    assert!(
        energy
            .iter()
            .all(|difference| difference.abs() <= MAX_ENERGY_DIFFERENCE_DB),
        "{name} random access at {start}: energy off by {energy:?} dB"
    );
}

/// The issue's acceptance check: HE-AAC v1 and v2 open, decode at the SBR rate
/// in stereo, and, read in order, return sample-exact ranges matching FFmpeg's
/// decode. The whole presentation is read at once, so every access unit passes
/// through the decoder in order and comes back exactly as long as its indexed
/// interval, and the reference windows are cut from it.
#[test]
fn he_aac_read_in_order_matches_ffmpeg() {
    let reference = reference_windows();
    for (fixture_index, fixture) in FIXTURES.iter().enumerate() {
        let mut reader = open_reader(fixture);
        let length = reader.presentation_length();
        assert_eq!(length, fixture.presentation_length, "{}", fixture.name);
        let buffer = reader
            .get_range(
                SampleRange::new(0, length).unwrap(),
                &CancellationToken::new(),
            )
            .unwrap();
        assert_eq!((buffer.sample_rate, buffer.channels), (44_100, 2));
        assert_eq!(buffer.samples.len() as u64, length * 2, "{}", fixture.name);
        for (window, start) in window_starts(length).into_iter().enumerate() {
            let first = start as usize * 2;
            assert_matches_reference(
                fixture.name,
                start,
                &buffer.samples[first..first + WINDOW as usize * 2],
                &reference[fixture_index * 3 + window],
            );
        }
        // Parametric stereo gives the v2 fixture's mono core two distinct
        // channels.
        let difference: f32 = buffer
            .samples
            .chunks_exact(2)
            .map(|frame| (frame[0] - frame[1]).abs())
            .sum();
        assert!(
            difference > 1.0,
            "{} decoded both channels the same",
            fixture.name
        );
    }
}

/// Every window read on its own, forwards and then backwards, so each read
/// resets the decoder and decodes the preroll again. The first window's read
/// starts from the first access unit, as FFmpeg's decode did, and matches it
/// as closely as an in-order read; the others are held to what a decoder
/// starting mid-stream can reproduce.
#[test]
fn he_aac_random_access_matches_ffmpeg_below_the_sbr_band() {
    let reference = reference_windows();
    let cancellation = CancellationToken::new();
    for (fixture_index, fixture) in FIXTURES.iter().enumerate() {
        let mut reader = open_reader(fixture);
        let starts = window_starts(fixture.presentation_length);
        for window in [0, 1, 2, 2, 1, 0] {
            let start = starts[window];
            let range = SampleRange::new(start, start + WINDOW).unwrap();
            let buffer = reader.get_range(range, &cancellation).unwrap();
            assert_eq!(buffer.range, range);
            assert_eq!((buffer.sample_rate, buffer.channels), (44_100, 2));
            let expected = &reference[fixture_index * 3 + window];
            if start == FIRST_WINDOW {
                assert_matches_reference(fixture.name, start, &buffer.samples, expected);
            } else {
                assert_random_access_matches_reference(
                    fixture.name,
                    start,
                    &buffer.samples,
                    expected,
                );
            }
        }
    }
}
