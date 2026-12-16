//! ALAC decoding (issue #800): MP4 and QuickTime `alac` and Matroska
//! `A_ALAC` tracks that FFmpeg wrote demux and decode sample for sample
//! against the PCM they were encoded from, eagerly and through the on-demand
//! packet providers, and play through `OnDemandPlayer`. Damaged frames are
//! errors, never panics.

#![cfg(not(target_arch = "wasm32"))]

mod audio_support;

use audio_support::{Fixture, Source};
use zvidlib::io::MemorySource;
use zvidlib::{
    ALAC_PREROLL_PACKETS, AlacConfig, AudioDecoder, AudioPacketProvider, AudioSampleReader,
    AudioTrackTiming, CancellationToken, Codec, ErrorKind, Limits, NativeAlacDecoder, SampleRange,
    Track, TrackAudioPacketProvider, TrackSampleLoader,
};

macro_rules! fixture {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!("fixtures/codec/", $name)).as_slice(),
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
        (fixture!("alac_s16_stereo_44k.m4a"), &S16_STEREO),
        (fixture!("alac_s16_stereo_44k.mov"), &S16_STEREO),
        (fixture!("alac_s16_stereo_44k.mkv"), &S16_STEREO),
        (fixture!("alac_s24_5_1_48k.m4a"), &S24_5_1),
        (fixture!("alac_s24_5_1_48k.mkv"), &S24_5_1),
    ]
    .into_iter()
    .map(|((name, bytes), source)| Fixture::open(name, bytes, source))
    .collect()
}

impl Fixture {
    fn config(&self) -> AlacConfig {
        self.track.alac_config().unwrap()
    }

    fn reader(
        &self,
        packets: Box<dyn AudioPacketProvider>,
    ) -> AudioSampleReader<NativeAlacDecoder> {
        reader(&self.track, self.timing.clone(), packets)
    }
}

/// A reader that decodes `track` from `packets`.
fn reader(
    track: &Track,
    timing: AudioTrackTiming,
    packets: Box<dyn AudioPacketProvider>,
) -> AudioSampleReader<NativeAlacDecoder> {
    let config = track.alac_config().unwrap();
    let decoder = NativeAlacDecoder::new(&config, Limits::default()).unwrap();
    let format = (config.sample_rate, u16::from(config.channels));
    audio_support::reader(decoder, format, timing, ALAC_PREROLL_PACKETS, packets)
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
fn ffmpeg_tracks_demux_with_their_magic_cookie_and_frame_intervals() {
    for fixture in fixtures() {
        let name = fixture.name;
        let source = fixture.source;
        assert_eq!(fixture.track.codec, Codec::Alac, "{name}");
        assert_eq!(fixture.track.channels, Some(source.channels), "{name}");
        assert_eq!(
            fixture.track.audio_sample_rate().unwrap(),
            source.sample_rate,
            "{name}"
        );
        let config = fixture.config();
        assert_eq!(config.bit_depth, source.bits, "{name}");
        assert_eq!(u16::from(config.channels), source.channels, "{name}");
        assert_eq!(config.frame_length, 4096, "{name}");
        assert_eq!(
            zvidlib::derive_codec_string(Codec::Alac, &fixture.track.decoder_config)
                .unwrap()
                .codec_string,
            "alac"
        );
        // A Matroska block's millisecond timestamps cannot time a frame, so
        // the demuxer records every frame's length from its header.
        if name.ends_with(".mkv") {
            assert_eq!(
                fixture.track.alac_frame_lengths.len(),
                fixture.track.samples.len()
            );
        } else {
            assert!(fixture.track.alac_frame_lengths.is_empty(), "{name}");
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
                u64::from(zvidlib::alac_frame_length(&packet.data, &config).unwrap()),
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
        let prefetched = loader.alac_packet_provider().unwrap();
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
    // A frame whose channel pair is cut short.
    let mut packets = fixture.eager_packets();
    packets[0].data.truncate(40);
    let mut reader = fixture.reader(Box::new(packets));
    let error = reader
        .get_range(SampleRange::new(0, 100).unwrap(), &CancellationToken::new())
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Codec);
    // A frame claiming more samples than the frame length.
    let mut packets = fixture.eager_packets();
    let last = packets.len() - 1;
    packets[last].data[2] |= 0x10;
    packets[last].data[3..7].copy_from_slice(&[0x7f, 0xff, 0xff, 0xff]);
    let mut reader = fixture.reader(Box::new(packets));
    let error = reader
        .get_range(
            SampleRange::new(9_000, 9_100).unwrap(),
            &CancellationToken::new(),
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Codec);
}

/// Single-byte corruptions of a frame, and truncations of it, are decoded or
/// refused without a panic, whatever they do to the bitstream.
#[test]
fn corrupted_frames_never_panic() {
    for fixture in [fixtures().remove(0), fixtures().remove(3)] {
        let config = fixture.config();
        let packets = fixture.eager_packets();
        let mut decoder = NativeAlacDecoder::new(&config, Limits::default()).unwrap();
        let cancellation = CancellationToken::new();
        let packet = packets.last().unwrap();
        let mut state = 0x2545_f491_u32;
        for at in 0..packet.data.len().min(512) {
            for _ in 0..4 {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let mut damaged = packet.clone();
                damaged.data[at] ^= (state as u8).max(1);
                let _ = decoder.decode(&damaged, &cancellation);
            }
            // Cut short, the frame's first half cannot decode; a frame that
            // only lost its tail may still decode every channel.
            let mut truncated = packet.clone();
            truncated.data.truncate(at);
            let result = decoder.decode(&truncated, &cancellation);
            if at < packet.data.len() / 2 {
                assert!(
                    result.is_err(),
                    "{}: a frame cut to {at} bytes decoded",
                    fixture.name
                );
            }
        }
        // The decoder is still sound afterwards.
        let decoded = decoder.decode(packet, &cancellation).unwrap();
        assert_eq!(decoded.range, packet.decoded_range);
    }
}

#[test]
fn a_track_whose_magic_cookie_exceeds_the_limits_is_refused() {
    let fixture = fixtures().remove(3);
    let limits = Limits {
        max_audio_channels: 2,
        ..Limits::default()
    };
    let error = NativeAlacDecoder::new(&fixture.config(), limits)
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}

/// A decoder built for a track reports the track's channel count and sample
/// rate, refuses to decode once canceled, and still decodes the same frame
/// with a live token afterwards.
#[test]
fn a_canceled_decode_is_refused_without_disturbing_the_decoder() {
    for fixture in fixtures() {
        let mut decoder = NativeAlacDecoder::for_track(&fixture.track, Limits::default()).unwrap();
        assert_eq!(
            decoder.channels(),
            fixture.source.channels,
            "{}",
            fixture.name
        );
        assert_eq!(
            decoder.sample_rate(),
            fixture.source.sample_rate,
            "{}",
            fixture.name
        );
        let packets = fixture.eager_packets();
        let packet = &packets[0];
        let canceled = CancellationToken::new();
        canceled.cancel();
        let error = decoder.decode(packet, &canceled).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Canceled, "{}", fixture.name);
        let decoded = decoder.decode(packet, &CancellationToken::new()).unwrap();
        assert_eq!(decoded.range, packet.decoded_range, "{}", fixture.name);
        assert_eq!(decoded.sample_rate, fixture.source.sample_rate);
    }
}

/// `OnDemandPlayer` plays a VP9 video's ALAC audio from an MP4 and from a
/// Matroska file, scheduling exactly the samples the eager reader decodes.
#[cfg(all(feature = "vp9-decoder", any(unix, windows)))]
mod player {
    use super::*;
    use audio_support::player::{OnDemandPlayback, play_on_demand};
    use audio_support::{eager_packets, open};

    #[test]
    fn plays_alac_audio_on_demand() {
        for (name, bytes) in [fixture!("alac_vp9_16k.mp4"), fixture!("alac_vp9_16k.mkv")] {
            let (track, timing) = open(name, bytes).unwrap();
            let packets = eager_packets(&track, bytes);
            let mut eager = reader(&track, timing, Box::new(packets));
            let expect = OnDemandPlayback {
                codec: Codec::Alac,
                sample_rate: 16_000,
                channels: 2,
                seek: std::time::Duration::from_millis(100),
                tolerance: 0.0,
            };
            play_on_demand(name, bytes, &mut eager, &expect);
        }
    }
}
