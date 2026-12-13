//! FLAC decoding (issue #775): MP4 `fLaC` and Matroska `A_FLAC` tracks that
//! FFmpeg wrote demux and decode sample for sample against the PCM they were
//! encoded from, eagerly and through the on-demand packet providers, and play
//! through `OnDemandPlayer`.

#![cfg(not(target_arch = "wasm32"))]

mod audio_support;

use audio_support::{Fixture, Source, eager_packets, open};
use zvidlib::io::MemorySource;
use zvidlib::{
    AudioPacketProvider, AudioSampleReader, AudioTrackTiming, CancellationToken, Codec, ErrorKind,
    FLAC_PREROLL_PACKETS, FlacConfig, Limits, NativeFlacDecoder, SampleRange, Track,
    TrackAudioPacketProvider, TrackSampleLoader,
};

macro_rules! fixture {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!(
                "../crates/zvidlib-flac-decoder/tests/fixtures/",
                $name
            ))
            .as_slice(),
        )
    };
}

const S16_STEREO: Source = Source {
    channels: 2,
    sample_rate: 44_100,
    bits: 16,
    frames: 10_000,
    amplitude: 12_000,
    step: 480,
    step_per_channel: 53,
    noise_bits: 4,
};

const S24_5_1: Source = Source {
    channels: 6,
    sample_rate: 48_000,
    bits: 24,
    frames: 5_000,
    amplitude: 3_000_000,
    step: 120_000,
    step_per_channel: 13_001,
    noise_bits: 8,
};

fn fixtures() -> Vec<Fixture> {
    [
        (fixture!("flac_s16_stereo_44k.mp4"), &S16_STEREO),
        (fixture!("flac_s16_stereo_44k.mkv"), &S16_STEREO),
        (fixture!("flac_s24_5_1_48k.mp4"), &S24_5_1),
        (fixture!("flac_s24_5_1_48k.mkv"), &S24_5_1),
    ]
    .into_iter()
    .map(|((name, bytes), source)| Fixture::open(name, bytes, source))
    .collect()
}

impl Fixture {
    fn config(&self) -> FlacConfig {
        self.track.flac_config().unwrap()
    }

    fn reader(
        &self,
        packets: Box<dyn AudioPacketProvider>,
    ) -> AudioSampleReader<NativeFlacDecoder> {
        reader(&self.track, self.timing.clone(), packets)
    }
}

/// A reader that decodes `track` from `packets`.
fn reader(
    track: &Track,
    timing: AudioTrackTiming,
    packets: Box<dyn AudioPacketProvider>,
) -> AudioSampleReader<NativeFlacDecoder> {
    let config = track.flac_config().unwrap();
    AudioSampleReader::from_provider(
        NativeFlacDecoder::new(&config, Limits::default()).unwrap(),
        packets,
        config.sample_rate,
        u16::from(config.channels),
        timing,
        FLAC_PREROLL_PACKETS,
        Limits::default(),
    )
    .unwrap()
}

/// Ranges out of order: the start, the end, back to the start across a frame
/// boundary, a single sample, then the middle.
fn ranges(length: u64) -> Vec<SampleRange> {
    let range = |start: u64, end: u64| SampleRange::new(start, end.min(length)).unwrap();
    vec![
        range(0, 1_000),
        range(length - 1_500, length),
        range(4_000, 4_200),
        range(length / 3, length / 3 + 1),
        range(length / 2 - 700, length / 2 + 700),
    ]
}

#[test]
fn ffmpeg_tracks_demux_with_their_streaminfo_and_frame_intervals() {
    for fixture in fixtures() {
        let name = fixture.name;
        let source = fixture.source;
        assert_eq!(fixture.track.codec, Codec::Flac, "{name}");
        assert_eq!(fixture.track.channels, Some(source.channels), "{name}");
        assert_eq!(
            fixture.track.audio_sample_rate().unwrap(),
            source.sample_rate,
            "{name}"
        );
        let config = fixture.config();
        assert_eq!(config.bits_per_sample, source.bits, "{name}");
        assert_eq!(u16::from(config.channels), source.channels, "{name}");
        assert_eq!(config.max_block_size, 4096, "{name}");
        assert_eq!(
            zvidlib::derive_codec_string(Codec::Flac, &fixture.track.decoder_config)
                .unwrap()
                .codec_string,
            "flac"
        );
        // A Matroska block's millisecond timestamps cannot time a frame, so
        // the demuxer records every frame's block size from its header.
        if name.ends_with(".mkv") {
            assert_eq!(
                fixture.track.flac_block_sizes.len(),
                fixture.track.samples.len()
            );
        } else {
            assert!(fixture.track.flac_block_sizes.is_empty(), "{name}");
        }
        // Full 4096-sample frames and a short last one, back to back.
        let packets = fixture.eager_packets();
        let mut start = 0;
        for (index, packet) in packets.iter().enumerate() {
            assert_eq!(packet.decoded_range.start, start, "{name}: packet {index}");
            if index + 1 < packets.len() {
                assert_eq!(packet.decoded_range.len(), 4096, "{name}: packet {index}");
            }
            assert_eq!(
                u64::from(zvidlib::flac_frame_block_size(&packet.data).unwrap()),
                packet.decoded_range.len(),
                "{name}: packet {index}"
            );
            start = packet.decoded_range.end;
        }
        assert_eq!(start, source.frames, "{name}");
        assert_ne!(
            source.frames % 4096,
            0,
            "{name}: the last frame should be short"
        );
    }
}

#[test]
fn ffmpeg_tracks_decode_sample_for_sample() {
    for fixture in fixtures() {
        let name = fixture.name;
        let reference = fixture.source.samples();
        let mut reader = fixture.reader(Box::new(fixture.eager_packets()));
        let length = reader.presentation_length();
        assert_eq!(length, fixture.source.frames, "{name}");
        let whole = SampleRange::new(0, length).unwrap();
        let decoded = reader.get_range(whole, &CancellationToken::new()).unwrap();
        assert_eq!(decoded.channels, fixture.source.channels, "{name}");
        assert_eq!(decoded.sample_rate, fixture.source.sample_rate, "{name}");
        assert!(
            fixture.integers(&decoded.samples) == reference,
            "{name}: the decode differs from the source PCM"
        );
        for range in ranges(length) {
            let decoded = reader.get_range(range, &CancellationToken::new()).unwrap();
            assert!(
                fixture.integers(&decoded.samples) == fixture.expected(&reference, range),
                "{name}: {range:?} differs from the source PCM"
            );
        }
    }
}

#[test]
fn on_demand_providers_index_without_reading_and_decode_the_same_samples() {
    for fixture in fixtures() {
        let name = fixture.name;
        let reference = fixture.source.samples();
        let eager = fixture.eager_packets();

        let provider = TrackAudioPacketProvider::new(
            fixture.track.clone(),
            MemorySource::new(fixture.bytes.clone()),
        )
        .unwrap();
        let loader = TrackSampleLoader::new(
            fixture.track.clone(),
            MemorySource::new(fixture.bytes.clone()),
            1 << 20,
        )
        .unwrap();
        let prefetched = loader.flac_packet_provider().unwrap();
        assert_eq!(provider.len(), eager.len(), "{name}");
        assert_eq!(prefetched.len(), eager.len(), "{name}");
        for (index, packet) in eager.iter().enumerate() {
            assert_eq!(
                provider.decoded_range(index),
                packet.decoded_range,
                "{name}"
            );
            assert_eq!(
                prefetched.decoded_range(index),
                packet.decoded_range,
                "{name}"
            );
        }

        let mut reader = fixture.reader(Box::new(provider));
        for range in ranges(reader.presentation_length()) {
            let decoded = reader.get_range(range, &CancellationToken::new()).unwrap();
            assert!(
                fixture.integers(&decoded.samples) == fixture.expected(&reference, range),
                "{name}: {range:?} differs from the source PCM"
            );
        }
    }
}

#[test]
fn a_damaged_frame_is_a_decode_error() {
    let fixture = fixtures().remove(0);
    let mut packets = fixture.eager_packets();
    // A frame that lost its sync code.
    packets[1].data[0] = 0;
    let mut reader = fixture.reader(Box::new(packets));
    let error = reader
        .get_range(
            SampleRange::new(4096, 4200).unwrap(),
            &CancellationToken::new(),
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    // A frame whose subframes are cut short.
    let mut packets = fixture.eager_packets();
    packets[0].data.truncate(40);
    let mut reader = fixture.reader(Box::new(packets));
    let error = reader
        .get_range(SampleRange::new(0, 100).unwrap(), &CancellationToken::new())
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Codec);
}

#[test]
fn a_track_whose_streaminfo_exceeds_the_limits_is_refused() {
    let fixture = fixtures().remove(2);
    let limits = Limits {
        max_audio_channels: 2,
        ..Limits::default()
    };
    let error = NativeFlacDecoder::new(&fixture.config(), limits)
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}

/// `OnDemandPlayer` plays a VP9 video's FLAC audio from an MP4 and from a
/// Matroska file, scheduling exactly the samples the eager reader decodes.
#[cfg(all(feature = "vp9-decoder", any(unix, windows)))]
mod player {
    use super::*;
    use audio_support::player::{OnDemandPlayback, play_on_demand};

    #[test]
    fn plays_flac_audio_on_demand() {
        for (name, bytes) in [fixture!("flac_vp9_16k.mp4"), fixture!("flac_vp9_16k.mkv")] {
            let (track, timing) = open(name, bytes).unwrap();
            let packets = eager_packets(&track, bytes);
            let mut eager = reader(&track, timing, Box::new(packets));
            let expect = OnDemandPlayback {
                codec: Codec::Flac,
                sample_rate: 16_000,
                channels: 2,
                seek: std::time::Duration::from_millis(100),
                tolerance: 0.0,
            };
            play_on_demand(name, bytes, &mut eager, &expect);
        }
    }
}
