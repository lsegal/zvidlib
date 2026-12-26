//! Opus channel mapping families 2 and 3 (ambisonics, RFC 8486) and 255
//! (discrete channels), decoded against libopus.
//!
//! The `opus_*_family*` fixtures were encoded by libopus's multistream and
//! projection encoders, and each `*_libopus.s16` is libopus's own decode of
//! the same packets; see the fixtures' README.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions, WebmDemuxer, WebmDemuxerOptions};
use zvidlib_core::io::MemorySource;
use zvidlib_core::{
    AudioDecoder, AudioSampleReader, AudioTrackTiming, CancellationToken, Codec,
    EncodedAudioSample, ErrorKind, Limits, SampleRange, TrackKind,
};
use zvidlib_opus::{
    NativeOpusDecoder, OPUS_SAMPLE_RATE, OpusChannelLayout, OpusHead, opus_preroll_packets,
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

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn read_s16(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()))
        .chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])))
        .collect()
}

fn to_s16(samples: &[f32]) -> Vec<f32> {
    samples
        .iter()
        .map(|value| (value * 32_768.0).round().clamp(-32_768.0, 32_767.0))
        .collect()
}

/// The Opus track of an MP4 or WebM fixture: its header, packets and timing.
fn open_track(name: &str) -> (OpusHead, Vec<EncodedAudioSample>, AudioTrackTiming) {
    let source = MemorySource::new(std::fs::read(fixture(name)).unwrap());
    let limits = Limits::default();
    if name.ends_with(".mp4") {
        let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = movie
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Audio)
            .expect("an audio track");
        assert_eq!(track.codec, Codec::Opus);
        let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
        let timing = track.audio_timing(movie.movie_timescale).unwrap();
        (track.opus_config().unwrap(), packets, timing)
    } else {
        let webm = block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default())).unwrap();
        let track = webm
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Audio)
            .expect("an audio track");
        assert_eq!(track.codec, Codec::Opus);
        let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
        let timing = webm.audio_timing(track.id).unwrap();
        (track.opus_config().unwrap(), packets, timing)
    }
}

/// Decodes a fixture's whole presentation through the native decoder.
fn decode(name: &str) -> (OpusHead, Vec<f32>) {
    let (head, packets, timing) = open_track(name);
    let preroll = opus_preroll_packets(&packets);
    let decoder = NativeOpusDecoder::new(&head, Limits::default()).unwrap();
    let mut reader = AudioSampleReader::new(
        decoder,
        packets,
        OPUS_SAMPLE_RATE,
        u16::from(head.channels),
        timing,
        preroll,
        Limits::default(),
    )
    .unwrap();
    let range = SampleRange::new(0, reader.presentation_length()).unwrap();
    let buffer = reader.get_range(range, &CancellationToken::new()).unwrap();
    assert_eq!(buffer.channels, u16::from(head.channels), "{name}");
    (head, buffer.samples)
}

/// Asserts a fixture decodes to libopus's samples, within a step of 16-bit
/// PCM either way for `f32` rounding, and that every channel carries signal.
fn assert_matches_libopus(name: &str, family: u8, channels: u8, frames: usize) -> OpusHead {
    let (head, decoded) = decode(name);
    assert_eq!(head.channel_mapping_family, family, "{name}");
    assert_eq!(head.channels, channels, "{name}");
    let decoded = to_s16(&decoded);
    let stem = name.rsplit_once('.').unwrap().0;
    let reference = read_s16(&fixture(&format!("{stem}_libopus.s16")));
    assert_eq!(reference.len(), frames * usize::from(channels), "{name}");
    assert_eq!(decoded.len(), reference.len(), "{name}");
    let largest_difference = decoded
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        largest_difference <= 2.0,
        "{name}: decoded samples differ from libopus's by up to {largest_difference}"
    );
    for channel in 0..usize::from(channels) {
        let energy: f64 = decoded
            .iter()
            .skip(channel)
            .step_by(usize::from(channels))
            .map(|&value| f64::from(value).powi(2))
            .sum();
        assert!(energy > 0.0, "{name}: channel {channel} is silent");
    }
    head
}

#[test]
fn first_order_ambisonics_with_a_mapping_table_decodes_as_libopus_does() {
    let head = assert_matches_libopus("opus_foa_family2.mp4", 2, 4, 12_000);
    assert_eq!(
        head.channel_layout(),
        OpusChannelLayout::Ambisonic {
            order: 1,
            non_diegetic_stereo: false
        }
    );
}

#[test]
fn third_order_ambisonics_with_a_mapping_table_decodes_as_libopus_does() {
    let head = assert_matches_libopus("opus_toa_family2.webm", 2, 16, 4_800);
    assert_eq!(
        head.channel_layout(),
        OpusChannelLayout::Ambisonic {
            order: 3,
            non_diegetic_stereo: false
        }
    );
}

#[test]
fn first_order_ambisonics_with_a_demixing_matrix_decodes_as_libopus_does() {
    let head = assert_matches_libopus("opus_foa_family3.mp4", 3, 4, 12_000);
    assert_eq!((head.stream_count, head.coupled_count), (2, 2));
    assert_eq!(head.demixing_matrix.len(), 4 * 4);
    assert!(head.channel_mapping.is_empty());
    assert_eq!(
        head.channel_layout(),
        OpusChannelLayout::Ambisonic {
            order: 1,
            non_diegetic_stereo: false
        }
    );
}

#[test]
fn third_order_ambisonics_with_a_demixing_matrix_decodes_as_libopus_does() {
    let head = assert_matches_libopus("opus_toa_family3.webm", 3, 16, 4_800);
    assert_eq!(head.demixing_matrix.len(), 16 * 16);
}

#[test]
fn discrete_channels_decode_every_channel_in_mapping_order() {
    let head = assert_matches_libopus("opus_discrete_family255.webm", 255, 3, 12_000);
    assert_eq!(head.channel_mapping, [1, 2, 0]);
    assert_eq!(head.channel_layout(), OpusChannelLayout::Unassigned);
}

#[test]
fn speaker_families_report_a_speaker_layout() {
    let stereo = OpusHead::new(2, 312, 48_000).unwrap();
    assert_eq!(stereo.channel_layout(), OpusChannelLayout::Speakers);
    let surround = OpusHead {
        channels: 6,
        channel_mapping_family: 1,
        stream_count: 4,
        coupled_count: 2,
        channel_mapping: vec![0, 4, 1, 2, 3, 5],
        ..stereo
    };
    assert_eq!(surround.channel_layout(), OpusChannelLayout::Speakers);
    assert!(NativeOpusDecoder::new(&surround, Limits::default()).is_ok());
}

#[test]
fn ambisonic_layouts_include_a_non_diegetic_pair() {
    let (head, _, _) = open_track("opus_foa_family2.mp4");
    let mut with_pair = head.to_identification_header();
    // Six channels, the last two a stereo pair decoded from a fifth stream.
    with_pair[9] = 6;
    with_pair.truncate(19);
    with_pair.extend_from_slice(&[5, 1, 2, 3, 4, 5, 0, 1]);
    let head = OpusHead::from_identification_header(&with_pair).unwrap();
    assert_eq!(
        head.channel_layout(),
        OpusChannelLayout::Ambisonic {
            order: 1,
            non_diegetic_stereo: true
        }
    );
}

#[test]
fn ambisonic_headers_round_trip_through_both_forms() {
    for name in [
        "opus_foa_family2.mp4",
        "opus_foa_family3.mp4",
        "opus_toa_family3.webm",
        "opus_discrete_family255.webm",
    ] {
        let (head, _, _) = open_track(name);
        assert_eq!(
            OpusHead::from_dops(&head.to_dops()).unwrap(),
            head,
            "{name}"
        );
        assert_eq!(
            OpusHead::from_identification_header(&head.to_identification_header()).unwrap(),
            head,
            "{name}"
        );
    }
}

#[test]
fn malformed_ambisonic_headers_are_rejected() {
    let (head, _, _) = open_track("opus_foa_family3.mp4");
    let packet = head.to_identification_header();

    // Five channels is no ambisonic order, with or without a stereo pair.
    let mut five = packet.clone();
    five[9] = 5;
    let error = OpusHead::from_identification_header(&five).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);

    // The demixing matrix is cut short.
    let truncated = &packet[..packet.len() - 1];
    let error = OpusHead::from_identification_header(truncated).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    let mut dops_head = head.clone();
    dops_head.demixing_matrix.pop();
    let mut dops = dops_head.to_dops();
    let error = OpusHead::from_dops(&dops).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);

    // A matrix that does not fit the counts is refused by the decoder too.
    let error = NativeOpusDecoder::new(&dops_head, Limits::default())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);

    // More decoded channels than a mapping can name.
    dops = head.to_dops();
    let counts = dops.len() - 2 * head.demixing_matrix.len() - 2;
    dops[counts] = 200;
    dops[counts + 1] = 100;
    let error = OpusHead::from_dops(&dops).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
}

#[test]
fn a_packet_missing_streams_is_a_codec_error() {
    let (head, packets, _) = open_track("opus_toa_family2.webm");
    let mut decoder = NativeOpusDecoder::new(&head, Limits::default()).unwrap();
    let mut packet = packets[0].clone();
    packet.data.truncate(packet.data.len() / 2);
    let error = decoder
        .decode(&packet, &CancellationToken::new())
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Codec);
    decoder.reset().unwrap();
    assert!(
        decoder
            .decode(&packets[0], &CancellationToken::new())
            .is_ok()
    );
}

#[test]
fn other_mapping_families_are_unsupported() {
    let (head, _, _) = open_track("opus_discrete_family255.webm");
    for family in [4, 100, 254] {
        let other = OpusHead {
            channel_mapping_family: family,
            ..head.clone()
        };
        assert_eq!(other.channel_layout(), OpusChannelLayout::Unassigned);
        let error = NativeOpusDecoder::new(&other, Limits::default())
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported, "family {family}");
    }
}
