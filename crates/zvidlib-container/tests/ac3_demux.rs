//! AC-3 and E-AC-3 tracks in MP4 and Matroska (#806): FFmpeg-made fixtures
//! open, and their track lists the right codec, channels, sample rate and
//! packets, whether the container stores a `dac3`/`dec3` box (MP4) or the
//! configuration has to be read from the first sync frames (Matroska).

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use zvidlib_container::{
    Mp4Demuxer, Mp4DemuxerOptions, Track, TrackSampleLoader, WebmCuedIndex, WebmDemuxer,
    WebmDemuxerOptions,
};
use zvidlib_core::audio::AudioPacketProvider;
use zvidlib_core::io::MemorySource;
use zvidlib_core::{Codec, ErrorKind, Limits, TrackKind};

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
    channels: u16,
    sample_rate: u32,
    packets: usize,
}

macro_rules! fixture {
    ($name:literal, $codec:expr, $channels:expr, $rate:expr, $packets:expr) => {
        Fixture {
            name: $name,
            bytes: include_bytes!(concat!("fixtures/dolby/", $name)),
            codec: $codec,
            channels: $channels,
            sample_rate: $rate,
            packets: $packets,
        }
    };
}

/// Half a second of a 440 Hz tone, encoded as described in
/// `fixtures/dolby/README.md`.
fn fixtures() -> [Fixture; 6] {
    [
        fixture!("ac3_stereo_48k.mp4", Codec::Ac3, 2, 48_000, 16),
        fixture!("ac3_stereo_48k.mkv", Codec::Ac3, 2, 48_000, 16),
        fixture!("ac3_5.1_44k.mp4", Codec::Ac3, 6, 44_100, 15),
        fixture!("ac3_5.1_44k.mkv", Codec::Ac3, 6, 44_100, 15),
        fixture!("eac3_5.1_48k.mp4", Codec::Eac3, 6, 48_000, 16),
        fixture!("eac3_5.1_48k.mkv", Codec::Eac3, 6, 48_000, 16),
    ]
}

fn open(fixture: &Fixture) -> (MemorySource, Track) {
    let source = MemorySource::new(fixture.bytes.to_vec());
    let tracks = if fixture.name.ends_with(".mp4") {
        block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default()))
            .unwrap()
            .tracks
    } else {
        block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default()))
            .unwrap()
            .tracks
    };
    assert_eq!(tracks.len(), 1, "{}", fixture.name);
    let track = tracks.into_iter().next().unwrap();
    (source, track)
}

#[test]
fn dolby_tracks_list_their_codec_channels_rate_and_packets() {
    for fixture in fixtures() {
        let name = fixture.name;
        let (source, track) = open(&fixture);
        assert_eq!(track.kind, TrackKind::Audio, "{name}");
        assert_eq!(track.codec, fixture.codec, "{name}");
        assert_eq!(track.channels, Some(fixture.channels), "{name}");
        assert_eq!(track.sample_rate, Some(fixture.sample_rate), "{name}");
        assert_eq!(
            track.audio_sample_rate().unwrap(),
            fixture.sample_rate,
            "{name}"
        );
        assert_eq!(track.samples.len(), fixture.packets, "{name}");

        let (channels, rate) = match fixture.codec {
            Codec::Ac3 => {
                let config = track.ac3_config().unwrap();
                assert_eq!(
                    config.bit_rate(),
                    if fixture.channels == 2 {
                        96_000
                    } else {
                        192_000
                    },
                    "{name}"
                );
                (config.channels(), config.sample_rate())
            }
            _ => {
                let config = track.eac3_config().unwrap();
                assert_eq!(config.substreams.len(), 1, "{name}");
                assert_eq!(config.substreams[0].num_dep_sub, 0, "{name}");
                (config.channels(), config.sample_rate())
            }
        };
        assert_eq!(
            (channels, rate),
            (fixture.channels, fixture.sample_rate),
            "{name}"
        );

        // Every packet decodes to one 1536-sample frame.
        let packets =
            block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
        assert_eq!(packets.len(), fixture.packets, "{name}");
        for (index, packet) in packets.iter().enumerate() {
            let start = index as u64 * 1_536;
            assert_eq!(
                (packet.decoded_range.start, packet.decoded_range.end),
                (start, start + 1_536),
                "{name} packet {index}"
            );
        }
    }
}

/// The configuration a Matroska track's first sync frames give matches the
/// one FFmpeg wrote to the MP4 of the same stream, save E-AC-3's data rate,
/// which a `dec3` box FFmpeg writes rounds differently.
#[test]
fn matroska_configuration_matches_the_mp4_sample_entry() {
    let fixtures = fixtures();
    for pair in fixtures.chunks(2) {
        let (_, mp4) = open(&pair[0]);
        let (_, mkv) = open(&pair[1]);
        match mp4.codec {
            Codec::Ac3 => assert_eq!(mkv.ac3_config().unwrap(), mp4.ac3_config().unwrap()),
            _ => {
                let (mp4, mkv) = (mp4.eac3_config().unwrap(), mkv.eac3_config().unwrap());
                assert_eq!(mkv.substreams, mp4.substreams);
                assert!(
                    mkv.data_rate.abs_diff(mp4.data_rate) <= 8,
                    "{mkv:?} {mp4:?}"
                );
            }
        }
    }
}

#[test]
fn dolby_tracks_derive_no_codec_string_for_a_decoder() {
    for fixture in fixtures() {
        let (_, track) = open(&fixture);
        let error =
            zvidlib_container::derive_codec_string(track.codec, &track.decoder_config).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{}", fixture.name);
    }
}

/// A Matroska with `Cues` is indexed span by span, and its E-AC-3 track's
/// configuration is still read from its first sync frames: in the index's
/// track list and in every span's track.
#[test]
fn cued_matroska_dolby_tracks_carry_their_first_frames_configuration() {
    let bytes = include_bytes!("fixtures/dolby/eac3_5.1_48k_cued.mkv");
    let source = MemorySource::new(bytes.to_vec());
    let cued = block_on(WebmCuedIndex::open(&source, WebmDemuxerOptions::default()))
        .unwrap()
        .expect("the fixture has Cues for its video track");
    assert!(cued.span_count() > 1);
    let whole = block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default())).unwrap();
    let expected = whole
        .tracks
        .iter()
        .find(|track| track.codec == Codec::Eac3)
        .unwrap();
    assert_eq!(expected.channels, Some(6));
    assert_eq!(expected.eac3_config().unwrap().channels(), 6);

    let listed = cued
        .tracks
        .iter()
        .find(|track| track.codec == Codec::Eac3)
        .unwrap();
    assert_eq!(listed.decoder_config, expected.decoder_config);
    assert_eq!(
        (listed.channels, listed.sample_rate),
        (Some(6), Some(48_000))
    );
    for span in 0..cued.span_count() {
        let span = block_on(cued.index_span(&source, span)).unwrap();
        let track = span.track(listed.id).unwrap();
        assert_eq!(track.decoder_config, expected.decoder_config);
        assert_eq!(track.channels, Some(6));
        assert_eq!(track.audio_sample_rate().unwrap(), 48_000);
    }
}

/// Issue #818: an on-demand provider for an AC-3 or E-AC-3 track reads only
/// the first packet to index the track, gives every packet the interval an
/// eager read does, and serves each packet's bytes once it is loaded.
#[test]
fn prefetched_dolby_packets_match_the_eager_intervals() {
    for fixture in fixtures() {
        let (source, track) = open(&fixture);
        let eager =
            block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
        let loader = TrackSampleLoader::new(track, source, 1 << 20).unwrap();
        let packets = block_on(loader.ac3_packet_provider()).unwrap();
        assert_eq!(packets.len(), eager.len(), "{}", fixture.name);
        block_on(loader.load(0..eager.len(), 0)).unwrap();
        for (index, packet) in eager.iter().enumerate() {
            assert_eq!(
                packets.decoded_range(index),
                packet.decoded_range,
                "{} packet {index}",
                fixture.name
            );
            assert_eq!(
                packets.read(index).unwrap().as_ref(),
                packet.data.as_slice(),
                "{} packet {index}",
                fixture.name
            );
        }
    }
}

/// Issue #818: a packet whose sync frames decode to a different number of
/// samples than the first packet's is refused as it is read, rather than
/// played out of time.
#[test]
fn a_prefetched_dolby_packet_of_another_length_is_malformed() {
    let fixture = &fixtures()[4];
    assert_eq!(fixture.codec, Codec::Eac3);
    let (source, mut track) = open(fixture);
    // The second sample read as the first and second together, two sync
    // frames, 3072 samples rather than 1536.
    track.samples[1].offset = track.samples[0].offset;
    track.samples[1].size += track.samples[0].size;
    let loader = TrackSampleLoader::new(track, source, 1 << 20).unwrap();
    let packets = block_on(loader.ac3_packet_provider()).unwrap();
    block_on(loader.load(0..2, 0)).unwrap();
    assert!(packets.read(0).is_ok());
    assert_eq!(
        packets.read(1).unwrap_err().kind(),
        ErrorKind::MalformedMedia
    );
}

#[test]
fn an_ac3_provider_requires_a_dolby_track() {
    let (source, mut track) = open(&fixtures()[0]);
    track.codec = Codec::Aac;
    let loader = TrackSampleLoader::new(track, source, 1 << 20).unwrap();
    assert_eq!(
        block_on(loader.ac3_packet_provider()).err().unwrap().kind(),
        ErrorKind::Unsupported
    );
}
