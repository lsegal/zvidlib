//! `NativeMp3Decoder` on MPEG audio in MP4 (`mp4a` with `esds` object type
//! `0x6B`, and a QuickTime `.mp3` sample entry) and Matroska (`A_MPEG/L3`
//! and `A_MPEG/L2`) against FFmpeg's decode (#771, #788).
//!
//! Each fixture is read through the exact-range reader and held to FFmpeg's
//! decode of three windows of its presentation timeline, recorded in
//! `tests/fixtures/codec/mp3_reference.bin` by
//! `tools/mp3_reference/make_reference.py`. FFmpeg trims each track as its
//! container says - the MP4 edit list, or the Matroska `CodecDelay` and the
//! last block's `DiscardPadding` - so the presentation lengths match FFmpeg's
//! exactly. MP3 decoders are not bit-exact with each other, so the PCM is
//! compared by signal-to-noise ratio, and each window must match the reference
//! clearly better than it does one sample early or late, which pins the
//! encoder delay and the decoder's filterbank delay to the sample.
//!
//! A read of any range must also return exactly the samples a decode of the
//! whole track has there, however the reads before it left the decoder: the
//! preroll covers the bit reservoir and the filterbank's overlap.

#![cfg(not(target_arch = "wasm32"))]

mod audio_support;

use audio_support::block_on;

use zvidlib::io::MemorySource;
use zvidlib::{
    AudioPacketProvider, AudioSampleReader, CancellationToken, Codec, ErrorKind, Limits,
    NativeMp3Decoder, OnDemandAudioSource, PlaybackAudioSource, PrefetchAudioSource, SampleRange,
    TrackAudioPacketProvider, TrackSampleLoader,
};

/// Frames in each reference window.
const WINDOW: u64 = 512;

/// The signal-to-noise ratio, in dB, every window must reach against FFmpeg's
/// decode. Symphonia and FFmpeg agree to 125 dB or more on the Layer III
/// fixtures and about 109 dB on the Layer II one; a window a sample off is far
/// below this.
const MIN_SNR_DB: f32 = 90.0;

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

const FIXTURES: [Fixture; 6] = [
    // libmp3lame through FFmpeg's MP4 muxer: `mp4a` with esds object type
    // 0x6B, and an edit list trimming 1105 samples of encoder and decoder
    // delay.
    Fixture {
        name: "mp3_stereo_44k.mp4",
        bytes: include_bytes!("fixtures/codec/mp3_stereo_44k.mp4"),
        sample_rate: 44_100,
        channels: 2,
        presentation_length: 44_100,
    },
    // MPEG-2 Layer III at 32 kbit/s in Matroska: 576-sample frames whose
    // main data reaches back across several frames, with CodecDelay and
    // DiscardPadding.
    Fixture {
        name: "mp3_mono_22k.mkv",
        bytes: include_bytes!("fixtures/codec/mp3_mono_22k.mkv"),
        sample_rate: 22_050,
        channels: 1,
        presentation_length: 22_050,
    },
    // Variable bit rate through FFmpeg's QuickTime muxer: a `.mp3` sample
    // entry with no configuration box.
    Fixture {
        name: "mp3_vbr_48k.mov",
        bytes: include_bytes!("fixtures/codec/mp3_vbr_48k.mov"),
        sample_rate: 48_000,
        channels: 2,
        presentation_length: 48_000,
    },
    // MPEG-1 Layer II in `mp4a` with esds object type 0x6B, trimmed by
    // FFmpeg's 481-sample encoder delay.
    Fixture {
        name: "mp2_stereo_48k.mp4",
        bytes: include_bytes!("fixtures/codec/mp2_stereo_48k.mp4"),
        sample_rate: 48_000,
        channels: 2,
        presentation_length: 47_903,
    },
    // MPEG-1 Layer II as Matroska `A_MPEG/L2` (#788), with CodecDelay and
    // DiscardPadding.
    Fixture {
        name: "mp2_stereo_44k.mkv",
        bytes: include_bytes!("fixtures/codec/mp2_stereo_44k.mkv"),
        sample_rate: 44_100,
        channels: 2,
        presentation_length: 44_100,
    },
    // MPEG-2 Layer II at 24 kHz as `A_MPEG/L2`: its frames are 1152 samples,
    // where a Layer III frame below 32 kHz is 576.
    Fixture {
        name: "mp2_mono_24k.mkv",
        bytes: include_bytes!("fixtures/codec/mp2_mono_24k.mkv"),
        sample_rate: 24_000,
        channels: 1,
        presentation_length: 23_711,
    },
];

fn window_starts(length: u64) -> [u64; 3] {
    [0, length / 2 + 333, length - WINDOW]
}

/// The fixture's reference windows, in [`window_starts`] order.
fn reference_windows(index: usize) -> Vec<Vec<f32>> {
    audio_support::reference_windows(
        include_bytes!("fixtures/codec/mp3_reference.bin"),
        FIXTURES.iter().map(|fixture| fixture.channels),
        WINDOW,
        3,
        index,
    )
}

fn open_reader(fixture: &Fixture) -> AudioSampleReader<NativeMp3Decoder> {
    let limits = Limits::default();
    let source = MemorySource::new(fixture.bytes.to_vec());
    let (track, timing) =
        block_on(zvidlib::container::open_audio_track(&source, 0, &limits)).unwrap();
    assert_eq!(track.codec, Codec::Mp3, "{}", fixture.name);
    assert_eq!(track.audio_sample_rate().unwrap(), fixture.sample_rate);
    assert_eq!(track.channels, Some(fixture.channels));
    let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();

    // The on-demand provider indexes the same intervals without reading.
    let provider = TrackAudioPacketProvider::new(track.clone(), source.clone()).unwrap();
    assert_eq!(provider.len(), packets.len());
    for (index, packet) in packets.iter().enumerate() {
        assert_eq!(provider.decoded_range(index), packet.decoded_range);
        assert_eq!(&*provider.read(index).unwrap(), packet.data.as_slice());
    }

    AudioSampleReader::new(
        NativeMp3Decoder::for_track(&track, limits).unwrap(),
        packets,
        fixture.sample_rate,
        fixture.channels,
        timing,
        track.mp3_preroll_packets(),
        limits,
    )
    .unwrap()
}

fn read(reader: &mut AudioSampleReader<NativeMp3Decoder>, start: u64, len: u64) -> Vec<f32> {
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
fn mp3_tracks_decode_like_ffmpeg() {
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
fn mp3_range_reads_match_a_whole_decode() {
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
            (1152 * 7 + 5, 999),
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

/// On-demand playback's audio: a [`TrackSampleLoader`]'s MP3 provider indexes
/// the packets without reading any, and an [`OnDemandAudioSource`] over it
/// returns the eager reader's samples as prefetches load what reads reach,
/// within a budget a few frames over the preroll.
#[test]
fn mp3_tracks_play_on_demand() {
    let limits = Limits::default();
    for fixture in &FIXTURES {
        let source = MemorySource::new(fixture.bytes.to_vec());
        let (track, timing) =
            block_on(zvidlib::container::open_audio_track(&source, 0, &limits)).unwrap();
        let preroll = track.mp3_preroll_packets();
        let largest = track
            .samples
            .iter()
            .map(|sample| u64::from(sample.size))
            .max()
            .unwrap();
        let budget = largest * (preroll as u64 + 16);
        let loader = TrackSampleLoader::new(track.clone(), source, budget).unwrap();
        let provider = loader.mp3_packet_provider().unwrap();
        loader.check_audio_budget(&provider, preroll).unwrap();
        let reader = AudioSampleReader::from_provider(
            NativeMp3Decoder::for_track(&track, limits).unwrap(),
            Box::new(provider),
            fixture.sample_rate,
            fixture.channels,
            timing,
            preroll,
            limits,
        )
        .unwrap();
        let mut audio = OnDemandAudioSource::new(reader, loader, 8);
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

/// A LAME `.mp3` remuxed with its Xing/Info frame kept as the track's first
/// packet and no edit list or `CodecDelay` (#789), next to FFmpeg's ordinary
/// MP4 remux of the same `.mp3`, which reads the LAME tag itself and writes an
/// edit list. Made by
/// `tools/mp3_reference/make_info_frame_fixtures.py`.
struct InfoFrameFixture {
    name: &'static str,
    info: &'static [u8],
    trimmed: &'static [u8],
    /// The frames of PCM LAME encoded.
    source_length: u64,
    channels: u16,
    /// The Info frame's samples, LAME's encoder delay and the 529-sample
    /// decoder delay.
    priming: u32,
}

const INFO_FRAME_FIXTURES: [InfoFrameFixture; 2] = [
    // MPEG-1 Layer III at 44.1 kHz in MP4, written with no edit list.
    InfoFrameFixture {
        name: "mp3_lame_info_44k.mp4",
        info: include_bytes!("fixtures/codec/mp3_lame_info_44k.mp4"),
        trimmed: include_bytes!("fixtures/codec/mp3_lame_info_44k_trimmed.mp4"),
        source_length: 44_100,
        channels: 2,
        priming: 1152 + 576 + 529,
    },
    // MPEG-2 Layer III at 22.05 kHz in Matroska, with neither `CodecDelay`
    // nor `DiscardPadding`; its Info frame is 576 samples long.
    InfoFrameFixture {
        name: "mp3_lame_info_22k.mkv",
        info: include_bytes!("fixtures/codec/mp3_lame_info_22k.mkv"),
        trimmed: include_bytes!("fixtures/codec/mp3_lame_info_22k_trimmed.mp4"),
        source_length: 20_000,
        channels: 1,
        priming: 576 + 576 + 529,
    },
];

fn open_bytes(
    bytes: &[u8],
) -> (
    AudioSampleReader<NativeMp3Decoder>,
    zvidlib::AudioTrackTiming,
) {
    let limits = Limits::default();
    let source = MemorySource::new(bytes.to_vec());
    let (track, timing) =
        block_on(zvidlib::container::open_audio_track(&source, 0, &limits)).unwrap();
    let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
    let reader = AudioSampleReader::new(
        NativeMp3Decoder::for_track(&track, limits).unwrap(),
        packets,
        track.audio_sample_rate().unwrap(),
        track.channels.unwrap(),
        timing.clone(),
        track.mp3_preroll_packets(),
        limits,
    )
    .unwrap();
    (reader, timing)
}

#[test]
fn mp3_tracks_are_trimmed_by_an_in_stream_lame_info_frame() {
    for fixture in &INFO_FRAME_FIXTURES {
        let (mut info, timing) = open_bytes(fixture.info);
        assert!(timing.edits.is_empty(), "{}", fixture.name);
        assert_eq!(timing.priming, fixture.priming, "{}", fixture.name);
        // The track presents exactly the PCM LAME encoded.
        assert_eq!(
            info.presentation_length(),
            fixture.source_length,
            "{}",
            fixture.name
        );
        // FFmpeg's own edit-list trim of the same encode is unchanged and
        // presents the same samples: no
        // leading Info-frame silence or delay, and no trailing padding.
        let (mut trimmed, trimmed_timing) = open_bytes(fixture.trimmed);
        assert_ne!(trimmed_timing, timing, "{}", fixture.name);
        let length = trimmed.presentation_length();
        assert_eq!(length, fixture.source_length, "{}", fixture.name);
        let whole = read(&mut info, 0, length);
        assert_eq!(whole, read(&mut trimmed, 0, length), "{}", fixture.name);
        let channels = usize::from(fixture.channels);
        assert!(
            whole[..64 * channels].iter().any(|&sample| sample != 0.0),
            "{} starts with silence",
            fixture.name
        );
        // Range reads of the Info-frame track match its whole decode.
        for (start, len) in [(0, 100), (length / 3, 2048), (length - 77, 77)] {
            let (mut fresh, _) = open_bytes(fixture.info);
            assert_eq!(
                read(&mut fresh, start, len),
                &whole[start as usize * channels..(start + len) as usize * channels],
                "{} fresh read of {start}+{len}",
                fixture.name
            );
        }
    }
}

/// An MPEG-1 frame at 48 kHz whose side information and data are all zero,
/// which decodes to silence: Layer I at 64 kbit/s (64 bytes, room for
/// Symphonia's read of both channels' bit allocations) or Layer III at
/// 32 kbit/s (96 bytes), mono or stereo.
fn silent_frame(layer: u8, channels: u16) -> Vec<u8> {
    let (layer_bits, bit_rate_and_sample_rate, size) = match layer {
        1 => (0xff, 0x24, 64),
        _ => (0xfb, 0x14, 96),
    };
    let mode = if channels == 1 { 0xc0 } else { 0x00 };
    let mut frame = vec![0; size];
    frame[..4].copy_from_slice(&[0xff, layer_bits, bit_rate_and_sample_rate, mode]);
    frame
}

fn packet(start: u64, len: u64, data: Vec<u8>) -> zvidlib::EncodedAudioSample {
    zvidlib::EncodedAudioSample {
        decoded_range: SampleRange::new(start, start + len).unwrap(),
        data,
    }
}

fn decoder(sample_rate: u32, channels: u16) -> NativeMp3Decoder {
    NativeMp3Decoder::new(sample_rate, channels, Limits::default()).unwrap()
}

fn fixture_track(name: &str) -> (zvidlib::Track, Vec<zvidlib::EncodedAudioSample>) {
    let fixture = FIXTURES
        .iter()
        .find(|fixture| fixture.name == name)
        .unwrap();
    let limits = Limits::default();
    let source = MemorySource::new(fixture.bytes.to_vec());
    let (track, _) = block_on(zvidlib::container::open_audio_track(&source, 0, &limits)).unwrap();
    let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
    (track, packets)
}

#[test]
fn mp3_decoders_reject_unsupported_shapes_and_limits() {
    let error_kind = |sample_rate, channels, limits| {
        NativeMp3Decoder::new(sample_rate, channels, limits)
            .err()
            .map(|error| error.kind())
    };
    let limits = Limits::default();
    assert_eq!(error_kind(48_000, 0, limits), Some(ErrorKind::Unsupported));
    assert_eq!(error_kind(48_000, 3, limits), Some(ErrorKind::Unsupported));
    assert_eq!(error_kind(0, 2, limits), Some(ErrorKind::ResourceLimit));
    let low_rate = Limits {
        max_sample_rate: 44_100,
        ..limits
    };
    assert_eq!(
        error_kind(48_000, 2, low_rate),
        Some(ErrorKind::ResourceLimit)
    );
    let mono_only = Limits {
        max_audio_channels: 1,
        ..limits
    };
    assert_eq!(
        error_kind(48_000, 2, mono_only),
        Some(ErrorKind::ResourceLimit)
    );

    let decoder = decoder(22_050, 1);
    assert_eq!((decoder.sample_rate(), decoder.channels()), (22_050, 1));
}

#[test]
fn mp3_decoders_for_tracks_require_an_mp3_track_with_channels() {
    let limits = Limits::default();
    let (track, _) = fixture_track("mp3_mono_22k.mkv");
    let decoder = NativeMp3Decoder::for_track(&track, limits).unwrap();
    assert_eq!((decoder.sample_rate(), decoder.channels()), (22_050, 1));

    let not_mp3 = zvidlib::Track {
        codec: Codec::Aac,
        ..track.clone()
    };
    let error = NativeMp3Decoder::for_track(&not_mp3, limits).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Unsupported);

    let no_channels = zvidlib::Track {
        channels: None,
        ..track
    };
    let error = NativeMp3Decoder::for_track(&no_channels, limits)
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
}

#[test]
fn mp3_decodes_reject_frames_that_do_not_fit_the_track() {
    use zvidlib::AudioDecoder;
    let cancellation = CancellationToken::new();
    let decode_error = |decoder: &mut NativeMp3Decoder, sample| {
        decoder
            .decode(&sample, &cancellation)
            .err()
            .map(|error| error.kind())
    };

    let canceled = CancellationToken::new();
    canceled.cancel();
    let error = decoder(48_000, 1)
        .decode(&packet(0, 1152, silent_frame(3, 1)), &canceled)
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Canceled);

    // A 48 kHz frame in a 44.1 kHz track.
    assert_eq!(
        decode_error(&mut decoder(44_100, 1), packet(0, 1152, silent_frame(3, 1))),
        Some(ErrorKind::MalformedMedia)
    );
    // An interval longer than the frame decodes.
    assert_eq!(
        decode_error(&mut decoder(48_000, 1), packet(0, 1153, silent_frame(3, 1))),
        Some(ErrorKind::MalformedMedia)
    );
    // A packet longer than its header's frame size.
    let mut long = silent_frame(3, 1);
    long.push(0);
    assert_eq!(
        decode_error(&mut decoder(48_000, 1), packet(0, 1152, long)),
        Some(ErrorKind::Codec)
    );

    // A Layer I frame decodes its 384 samples; a Layer III frame after it
    // in the same track is refused, and a reset keeps the layer.
    let mut layers = decoder(48_000, 1);
    let buffer = layers
        .decode(&packet(0, 384, silent_frame(1, 1)), &cancellation)
        .unwrap();
    assert_eq!(buffer.samples, vec![0.0; 384]);
    assert_eq!(
        decode_error(&mut layers, packet(384, 1152, silent_frame(3, 1))),
        Some(ErrorKind::Codec)
    );
    layers.reset().unwrap();
    assert_eq!(
        decode_error(&mut layers, packet(384, 1152, silent_frame(3, 1))),
        Some(ErrorKind::Codec)
    );

    // A stereo frame after a mono one, which Symphonia refuses mid-stream.
    let mut modes = decoder(48_000, 2);
    modes
        .decode(&packet(0, 1152, silent_frame(3, 1)), &cancellation)
        .unwrap();
    assert_eq!(
        decode_error(&mut modes, packet(1152, 1152, silent_frame(3, 2))),
        Some(ErrorKind::Codec)
    );
}

/// A mono track's frames decoded by a stereo decoder land in both channels,
/// and a stereo track's frames decoded by a mono decoder are mixed down to
/// the mean of the two channels.
#[test]
fn mp3_frames_are_remapped_to_the_track_channel_count() {
    use zvidlib::AudioDecoder;
    let cancellation = CancellationToken::new();
    for (name, native, mapped) in [("mp3_mono_22k.mkv", 1, 2), ("mp3_stereo_44k.mp4", 2, 1)] {
        let (track, packets) = fixture_track(name);
        let sample_rate = track.audio_sample_rate().unwrap();
        let mut native_decoder = decoder(sample_rate, native);
        let mut mapped_decoder = decoder(sample_rate, mapped);
        let mut audible = false;
        for packet in packets.iter().take(12) {
            let source = native_decoder.decode(packet, &cancellation).unwrap();
            let remapped = mapped_decoder.decode(packet, &cancellation).unwrap();
            assert_eq!(remapped.channels, mapped, "{name}");
            let expected: Vec<f32> = if native == 1 {
                source.samples.iter().flat_map(|&s| [s, s]).collect()
            } else {
                source
                    .samples
                    .chunks_exact(2)
                    .map(|pair| (pair[0] + pair[1]) * 0.5)
                    .collect()
            };
            assert_eq!(remapped.samples, expected, "{name}");
            audible |= source.samples.iter().any(|&s| s != 0.0);
        }
        assert!(audible, "{name} decodes only silence in its first packets");
    }
}
