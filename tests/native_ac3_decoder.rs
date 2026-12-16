//! `NativeAc3Decoder` on AC-3 and E-AC-3 against FFmpeg's decode (#808).
//!
//! Each fixture from #806, MP4 and Matroska, is read through the exact-range
//! reader and held to FFmpeg's decode of three windows of its presentation,
//! recorded in `tests/fixtures/codec/ac3_reference.bin` by
//! `tools/ac3_reference/make_reference.py`. The decoders are not bit-exact
//! with each other, so the PCM is compared by signal-to-noise ratio, and each
//! window must match the reference clearly better than it does one frame early
//! or late, which pins the decoder delay, the channel order and the edit-list
//! trim to the frame.
//!
//! AudioToolbox decodes AC-3 on macOS and Media Foundation's Dolby decoder on
//! Windows (#807). A Windows host whose Dolby MFT does not decode - Windows
//! Server, which GitHub's runners use, ships one that only passes the stream
//! through as S/PDIF, and the N editions none - falls back, like every other
//! target, to zvidlib's pure-Rust AC-3 decoder, which
//! `tests/software_ac3_decoder.rs` holds to FFmpeg, and skips the PCM
//! comparisons here; creating an E-AC-3 decoder there reports `Unsupported`.

#![cfg(all(feature = "ac3-decoder", not(target_arch = "wasm32")))]
// Most of the harness compares PCM, which only macOS and Windows decode.
#![cfg_attr(
    not(any(target_os = "macos", windows)),
    allow(unused_imports, dead_code)
)]

use std::future::Future;
use std::task::{Context, Poll, Waker};

use zvidlib::io::MemorySource;
use zvidlib::{
    AC3_PREROLL_PACKETS, AudioPacketProvider, AudioSampleReader, AudioTrackTiming,
    CancellationToken, Codec, Limits, Mp4Demuxer, Mp4DemuxerOptions, NativeAc3Decoder,
    PlaybackAudioSource, SampleRange, Track, TrackKind, TrackSampleLoader, WebmDemuxer,
    WebmDemuxerOptions,
};

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
    }
}

#[cfg(any(target_os = "macos", windows))]
/// Frames in each reference window.
const WINDOW: u64 = 256;

#[cfg(any(target_os = "macos", windows))]
/// The signal-to-noise ratio, in dB, a window must reach against FFmpeg's.
/// AudioToolbox agrees with FFmpeg to about 80 dB on every fixture.
const MIN_SNR_DB: f32 = 60.0;

#[cfg(any(target_os = "macos", windows))]
/// How much better, in dB, a window must match FFmpeg's than it does one frame
/// early or late.
const MIN_ALIGNMENT_MARGIN_DB: f32 = 20.0;

struct Fixture {
    name: &'static str,
    bytes: &'static [u8],
    codec: Codec,
    sample_rate: u32,
    channels: u16,
    presentation_length: u64,
}

macro_rules! fixture {
    ($name:literal, $codec:expr, $sample_rate:literal, $channels:literal) => {
        Fixture {
            name: $name,
            bytes: include_bytes!(concat!(
                "../crates/zvidlib-container/tests/fixtures/dolby/",
                $name
            )),
            codec: $codec,
            sample_rate: $sample_rate,
            channels: $channels,
            presentation_length: if $sample_rate == 44_100 {
                22_050
            } else {
                24_000
            },
        }
    };
}

/// In the order `tools/ac3_reference/make_reference.py` lists them.
fn fixtures() -> [Fixture; 6] {
    [
        fixture!("ac3_stereo_48k.mp4", Codec::Ac3, 48_000, 2),
        fixture!("ac3_stereo_48k.mkv", Codec::Ac3, 48_000, 2),
        fixture!("ac3_5.1_44k.mp4", Codec::Ac3, 44_100, 6),
        fixture!("ac3_5.1_44k.mkv", Codec::Ac3, 44_100, 6),
        fixture!("eac3_5.1_48k.mp4", Codec::Eac3, 48_000, 6),
        fixture!("eac3_5.1_48k.mkv", Codec::Eac3, 48_000, 6),
    ]
}

#[cfg(any(target_os = "macos", windows))]
fn window_starts(length: u64) -> [u64; 3] {
    [512, length / 2 + 333, length - WINDOW]
}

#[cfg(any(target_os = "macos", windows))]
/// FFmpeg's windows for every fixture, in [`fixtures`] order and each
/// fixture's windows in [`window_starts`] order.
fn reference_windows() -> Vec<Vec<f32>> {
    let bytes = include_bytes!("fixtures/codec/ac3_reference.bin");
    let mut samples = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()));
    let mut windows = Vec::new();
    for fixture in fixtures() {
        for _ in 0..3 {
            let length = WINDOW as usize * usize::from(fixture.channels);
            windows.push(samples.by_ref().take(length).collect());
        }
    }
    assert_eq!(samples.next(), None, "the reference holds only the windows");
    windows
}

/// Opens the audio track of an MP4 or, by its `.mkv` name, a Matroska file.
fn open(fixture: &Fixture) -> (Track, AudioTrackTiming) {
    let source = MemorySource::new(fixture.bytes.to_vec());
    if fixture.name.ends_with(".mkv") {
        let demuxer = block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default())).unwrap();
        let track = demuxer
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Audio)
            .cloned()
            .expect("an audio track");
        let timing = demuxer.audio_timing(track.id).unwrap();
        (track, timing)
    } else {
        let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = movie
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Audio)
            .cloned()
            .expect("an audio track");
        let timing = track.audio_timing(movie.movie_timescale).unwrap();
        (track, timing)
    }
}

#[cfg(any(target_os = "macos", windows))]
fn open_reader(fixture: &Fixture) -> AudioSampleReader<NativeAc3Decoder> {
    let limits = Limits::default();
    let (track, _) = open(fixture);
    let source = MemorySource::new(fixture.bytes.to_vec());
    let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
    reader_from(fixture, Box::new(packets))
}

#[cfg(any(target_os = "macos", windows))]
fn reader_from(
    fixture: &Fixture,
    packets: Box<dyn AudioPacketProvider>,
) -> AudioSampleReader<NativeAc3Decoder> {
    let limits = Limits::default();
    let (track, timing) = open(fixture);
    assert_eq!(track.codec, fixture.codec, "{}", fixture.name);
    let decoder = NativeAc3Decoder::for_track(&track, limits).unwrap();
    assert_eq!(
        (decoder.sample_rate(), decoder.channels()),
        (fixture.sample_rate, fixture.channels),
        "{}",
        fixture.name
    );
    AudioSampleReader::from_provider(
        decoder,
        packets,
        fixture.sample_rate,
        fixture.channels,
        timing,
        AC3_PREROLL_PACKETS,
        limits,
    )
    .unwrap()
}

#[cfg(any(target_os = "macos", windows))]
fn snr_db(decoded: &[f32], reference: &[f32]) -> f32 {
    let signal: f32 = reference.iter().map(|sample| sample * sample).sum();
    let noise: f32 = decoded
        .iter()
        .zip(reference)
        .map(|(decoded, reference)| (decoded - reference) * (decoded - reference))
        .sum();
    10.0 * (signal / noise.max(f32::MIN_POSITIVE)).log10()
}

#[cfg(any(target_os = "macos", windows))]
/// Holds `decoded` to [`MIN_SNR_DB`] against `reference`, and to agreeing with
/// it [`MIN_ALIGNMENT_MARGIN_DB`] better than either neighboring alignment.
fn assert_matches_reference(
    fixture: &Fixture,
    what: &str,
    start: u64,
    decoded: &[f32],
    reference: &[f32],
) {
    let name = fixture.name;
    assert_eq!(decoded.len(), reference.len(), "{name} {what} at {start}");
    let step = usize::from(fixture.channels);
    let aligned = snr_db(decoded, reference);
    let early = snr_db(&decoded[step..], &reference[..reference.len() - step]);
    let late = snr_db(&decoded[..decoded.len() - step], &reference[step..]);
    println!(
        "{name} {what} at {start}: {aligned:.1} dB aligned, {early:.1} dB a frame early, \
         {late:.1} dB a frame late"
    );
    assert!(
        aligned >= MIN_SNR_DB && aligned - early.max(late) >= MIN_ALIGNMENT_MARGIN_DB,
        "{name} {what} at {start} is {aligned:.1} dB from FFmpeg's decode ({early:.1} dB a \
         frame early, {late:.1} dB a frame late)"
    );
}

/// Whether this host's platform decoder decodes AC-3: always on macOS, and on
/// Windows when its Media Foundation has a Dolby MFT that decodes rather than
/// only passing the stream through. Where it does not, an AC-3 decoder falls
/// back to the pure-Rust decoder, which `tests/software_ac3_decoder.rs`
/// checks, and creating an E-AC-3 decoder reports `Unsupported` and nothing
/// else.
#[cfg(any(target_os = "macos", windows))]
fn host_decodes() -> bool {
    if cfg!(target_os = "macos") {
        return true;
    }
    let (track, _) = open(&fixtures()[0]);
    let decoder = NativeAc3Decoder::for_track(&track, Limits::default())
        .unwrap_or_else(|error| panic!("an AC-3 decoder: {error}"));
    if !decoder.is_software() {
        return true;
    }
    let enhanced = fixtures()
        .into_iter()
        .find(|fixture| fixture.codec == Codec::Eac3)
        .expect("an E-AC-3 fixture");
    let (track, _) = open(&enhanced);
    let Err(error) = NativeAc3Decoder::for_track(&track, Limits::default()) else {
        panic!("an E-AC-3 decoder without the platform's");
    };
    assert_eq!(error.kind(), zvidlib::ErrorKind::Unsupported, "{error}");
    eprintln!("skipping the PCM comparison: {error}");
    false
}

/// The issue's acceptance check: every fixture decodes, read in order, at its
/// own rate and channel count, in WAVE channel order, matching FFmpeg's
/// decode of the same presentation.
#[cfg(any(target_os = "macos", windows))]
#[test]
fn ac3_read_in_order_matches_ffmpeg() {
    if !host_decodes() {
        return;
    }
    let reference = reference_windows();
    for (index, fixture) in fixtures().iter().enumerate() {
        let mut reader = open_reader(fixture);
        let length = fixture.presentation_length;
        assert_eq!(reader.presentation_length(), length, "{}", fixture.name);
        let whole = reader
            .read(
                SampleRange::new(0, length).unwrap(),
                &CancellationToken::new(),
            )
            .unwrap();
        assert_eq!(whole.channels, fixture.channels, "{}", fixture.name);
        let channels = usize::from(fixture.channels);
        for (window, start) in window_starts(length).into_iter().enumerate() {
            let first = start as usize * channels;
            let decoded = &whole.samples[first..first + WINDOW as usize * channels];
            assert_matches_reference(
                fixture,
                "in order",
                start,
                decoded,
                &reference[index * 3 + window],
            );
        }
    }
}

/// A read that starts mid-stream decodes its preroll packet first, and so
/// matches an in-order decode as closely: an AC-3 frame depends only on the
/// one before it. The windows are read out of order, each from wherever the
/// last read left the decoder.
#[cfg(any(target_os = "macos", windows))]
#[test]
fn ac3_random_access_matches_ffmpeg() {
    if !host_decodes() {
        return;
    }
    let reference = reference_windows();
    for (index, fixture) in fixtures().iter().enumerate() {
        let mut reader = open_reader(fixture);
        let starts = window_starts(fixture.presentation_length);
        for window in [1, 2, 0, 1] {
            let start = starts[window];
            let decoded = reader
                .read(
                    SampleRange::new(start, start + WINDOW).unwrap(),
                    &CancellationToken::new(),
                )
                .unwrap();
            assert_matches_reference(
                fixture,
                "random access",
                start,
                &decoded.samples,
                &reference[index * 3 + window],
            );
        }
    }
}

/// Without a platform decoder, an AC-3 decoder runs the pure-Rust decoder,
/// and creating an E-AC-3 decoder reports `Unsupported` rather than decoding
/// wrongly.
#[cfg(not(any(target_os = "macos", windows)))]
#[test]
fn ac3_decoder_without_a_platform_decoder_is_software_and_e_ac3_unsupported() {
    for fixture in fixtures() {
        let (track, _) = open(&fixture);
        let decoder = NativeAc3Decoder::for_track(&track, Limits::default());
        if fixture.codec == Codec::Ac3 {
            let decoder = decoder.unwrap_or_else(|error| panic!("{}: {error}", fixture.name));
            assert!(decoder.is_software(), "{}", fixture.name);
            continue;
        }
        let Err(error) = decoder else {
            panic!(
                "{}: an E-AC-3 decoder without a platform decoder",
                fixture.name
            );
        };
        assert_eq!(
            error.kind(),
            zvidlib::ErrorKind::Unsupported,
            "{}",
            fixture.name
        );
    }
}

/// The on-demand packet provider indexes every packet at the first packet's
/// length, the intervals the eager read gives, and a reader over
/// it decodes the same PCM as FFmpeg.
#[test]
fn ac3_on_demand_provider_matches_the_eager_packets() {
    #[cfg(any(target_os = "macos", windows))]
    let reference = host_decodes().then(reference_windows);
    for (index, fixture) in fixtures().iter().enumerate() {
        let (track, _) = open(fixture);
        let source = MemorySource::new(fixture.bytes.to_vec());
        let eager = block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
        let loader = TrackSampleLoader::new(track, source, 1 << 20).unwrap();
        let prefetched = block_on(loader.ac3_packet_provider()).unwrap();
        assert_eq!(prefetched.len(), eager.len(), "{}", fixture.name);
        for (packet_index, packet) in eager.iter().enumerate() {
            assert_eq!(
                prefetched.decoded_range(packet_index),
                packet.decoded_range,
                "{}",
                fixture.name
            );
        }
        #[cfg(any(target_os = "macos", windows))]
        if let Some(reference) = &reference {
            block_on(loader.load(0..prefetched.len(), 0)).unwrap();
            let mut reader = reader_from(fixture, Box::new(prefetched));
            let start = window_starts(fixture.presentation_length)[1];
            let decoded = reader
                .read(
                    SampleRange::new(start, start + WINDOW).unwrap(),
                    &CancellationToken::new(),
                )
                .unwrap();
            assert_matches_reference(
                fixture,
                "on demand",
                start,
                &decoded.samples,
                &reference[index * 3 + 1],
            );
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        let _ = index;
    }
}

/// A packet whose sync frames decode to a different length than its indexed
/// interval is refused, not played out of time, by every backend.
#[test]
fn ac3_packet_that_disagrees_with_its_interval_is_malformed() {
    let fixture = &fixtures()[0];
    let (track, _) = open(fixture);
    let source = MemorySource::new(fixture.bytes.to_vec());
    let mut packets =
        block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
    let mut decoder = NativeAc3Decoder::for_track(&track, Limits::default()).unwrap();
    let packet = &mut packets[3];
    packet.decoded_range =
        SampleRange::new(packet.decoded_range.start, packet.decoded_range.end - 256).unwrap();
    let Err(error) = zvidlib::AudioDecoder::decode(&mut decoder, packet, &CancellationToken::new())
    else {
        panic!("a mismatched interval decoded");
    };
    assert_eq!(error.kind(), zvidlib::ErrorKind::MalformedMedia);
}

/// A track that is not AC-3 or E-AC-3 is refused as unsupported, and one whose
/// `dac3` or `dec3` box is unusable as malformed.
#[test]
fn ac3_decoder_refuses_other_codecs_and_unusable_configurations() {
    let (ac3, _) = open(&fixtures()[0]);
    let mut other = ac3.clone();
    other.codec = Codec::Aac;
    let Err(error) = NativeAc3Decoder::for_track(&other, Limits::default()) else {
        panic!("an AC-3 decoder for an AAC track");
    };
    assert_eq!(error.kind(), zvidlib::ErrorKind::Unsupported, "{error}");

    let (eac3, _) = open(&fixtures()[4]);
    for mut track in [ac3, eac3] {
        track.decoder_config.truncate(8);
        let Err(error) = NativeAc3Decoder::for_track(&track, Limits::default()) else {
            panic!("a {:?} decoder from a truncated configuration", track.codec);
        };
        assert_eq!(error.kind(), zvidlib::ErrorKind::MalformedMedia, "{error}");
    }
}

/// A stream with more channels or a higher sample rate than the limits allow
/// is refused before any decoder is created.
#[test]
fn ac3_decoder_respects_channel_and_sample_rate_limits() {
    let (track, _) = open(&fixtures()[2]);
    let decoder = NativeAc3Decoder::for_track(&track, Limits::default()).unwrap();
    assert_eq!((decoder.sample_rate(), decoder.channels()), (44_100, 6));
    for limits in [
        Limits {
            max_audio_channels: 5,
            ..Limits::default()
        },
        Limits {
            max_sample_rate: 32_000,
            ..Limits::default()
        },
    ] {
        let Err(error) = NativeAc3Decoder::for_track(&track, limits) else {
            panic!("an AC-3 decoder over the limits");
        };
        assert_eq!(error.kind(), zvidlib::ErrorKind::ResourceLimit, "{error}");
    }
}

/// A canceled decode reports `Canceled` and decodes nothing.
#[test]
fn ac3_decode_honors_cancellation() {
    let fixture = &fixtures()[0];
    let (track, _) = open(fixture);
    let source = MemorySource::new(fixture.bytes.to_vec());
    let packets = block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
    let mut decoder = NativeAc3Decoder::for_track(&track, Limits::default()).unwrap();
    let cancellation = CancellationToken::new();
    cancellation.cancel();
    let Err(error) = zvidlib::AudioDecoder::decode(&mut decoder, &packets[0], &cancellation) else {
        panic!("a canceled decode decoded");
    };
    assert_eq!(error.kind(), zvidlib::ErrorKind::Canceled, "{error}");
}
