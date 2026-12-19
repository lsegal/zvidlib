//! G.711 A-law and μ-law (issue #888): QuickTime `alaw` and `ulaw` tracks
//! and Matroska `A_MS/ACM` tracks that FFmpeg wrote demux as PCM and decode
//! every code to the 16-bit value FFmpeg's G.711 decoder gives it, eagerly,
//! through the on-demand packet provider, and over exact sub-ranges.

#![cfg(not(target_arch = "wasm32"))]

mod audio_support;

use audio_support::{block_on, eager_packets, open};
use zvidlib::io::{MemorySink, MemorySource};
use zvidlib::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib::{
    AudioSampleReader, CancellationToken, Codec, EncoderConfig, Limits, NativePcmDecoder,
    PCM_PACKET_FRAMES, PCM_PREROLL_PACKETS, PcmConfig, PcmSampleFormat, SampleRange, Track,
    TrackAudioPacketProvider, WebmMuxer,
};

/// FFmpeg's `s16le` decode of every A-law code, 0 to 255, then of every
/// μ-law code.
const REFERENCE: &[u8] = include_bytes!("fixtures/codec/g711_reference.bin");

/// Frames in every fixture, at 8 kHz.
const FRAMES: u64 = 6_000;

struct Fixture {
    name: &'static str,
    bytes: &'static [u8],
    format: PcmSampleFormat,
    channels: u16,
}

macro_rules! fixture {
    ($name:literal, $format:ident, $channels:literal) => {
        Fixture {
            name: $name,
            bytes: include_bytes!(concat!("fixtures/codec/", $name)),
            format: PcmSampleFormat::$format,
            channels: $channels,
        }
    };
}

fn fixtures() -> [Fixture; 4] {
    [
        fixture!("g711_alaw_mono_8k.mov", ALaw, 1),
        fixture!("g711_mulaw_stereo_8k.mov", MuLaw, 2),
        fixture!("g711_alaw_stereo_8k.mkv", ALaw, 2),
        fixture!("g711_mulaw_mono_8k.mkv", MuLaw, 1),
    ]
}

impl Fixture {
    fn open(&self) -> (Track, zvidlib::AudioTrackTiming) {
        open(self.name, self.bytes).unwrap()
    }

    /// The code the fixture's generator stored for `frame` and `channel`:
    /// every code in turn, offset per channel.
    fn code(frame: u64, channel: u64) -> usize {
        ((frame * 37 + channel * 101) % 256) as usize
    }

    /// The decoded samples of `range`, interleaved, from FFmpeg's values.
    fn expected(&self, range: SampleRange) -> Vec<f32> {
        let table = match self.format {
            PcmSampleFormat::ALaw => &REFERENCE[..512],
            _ => &REFERENCE[512..],
        };
        (range.start..range.end)
            .flat_map(|frame| (0..u64::from(self.channels)).map(move |c| (frame, c)))
            .map(|(frame, channel)| {
                let code = Self::code(frame, channel);
                f32::from(i16::from_le_bytes([table[2 * code], table[2 * code + 1]])) / 32_768.0
            })
            .collect()
    }
}

/// Ranges out of order: the start, the end, across a packet boundary, a
/// single frame, then the middle.
fn ranges() -> Vec<SampleRange> {
    let packet = u64::from(PCM_PACKET_FRAMES);
    [
        (0, 1_000),
        (FRAMES - 1_500, FRAMES),
        (packet - 100, packet + 100),
        (FRAMES / 3, FRAMES / 3 + 1),
        (FRAMES / 2 - 700, FRAMES / 2 + 700),
    ]
    .into_iter()
    .map(|(start, end)| SampleRange::new(start, end).unwrap())
    .collect()
}

#[test]
fn ffmpeg_tracks_demux_as_g711_pcm() {
    for fixture in fixtures() {
        let name = fixture.name;
        let (track, _) = fixture.open();
        assert_eq!(track.codec, Codec::Pcm, "{name}");
        assert_eq!(track.channels, Some(fixture.channels), "{name}");
        assert_eq!(track.audio_sample_rate().unwrap(), 8_000, "{name}");
        let config = track.pcm_config().unwrap();
        assert_eq!(config.format, fixture.format, "{name}");
        assert_eq!(config.bits_per_sample, 8, "{name}");
        let packets = eager_packets(&track, fixture.bytes);
        let mut start = 0;
        for packet in &packets {
            assert_eq!(packet.decoded_range.start, start, "{name}");
            assert!(packet.decoded_range.len() <= u64::from(PCM_PACKET_FRAMES));
            assert_eq!(
                packet.data.len() as u64,
                packet.decoded_range.len() * u64::from(fixture.channels),
                "{name}"
            );
            start = packet.decoded_range.end;
        }
        assert_eq!(start, FRAMES, "{name}");
    }
}

#[test]
fn every_code_decodes_to_the_g711_reference_over_any_range() {
    for fixture in fixtures() {
        let name = fixture.name;
        let (track, timing) = fixture.open();
        let config = track.pcm_config().unwrap();
        let eager = Box::new(eager_packets(&track, fixture.bytes));
        let on_demand = Box::new(
            TrackAudioPacketProvider::new(track.clone(), MemorySource::new(fixture.bytes.to_vec()))
                .unwrap(),
        );
        for packets in [
            eager as Box<dyn zvidlib::AudioPacketProvider>,
            on_demand as Box<dyn zvidlib::AudioPacketProvider>,
        ] {
            let mut reader = AudioSampleReader::from_provider(
                NativePcmDecoder::new(&config, Limits::default()).unwrap(),
                packets,
                8_000,
                fixture.channels,
                timing.clone(),
                PCM_PREROLL_PACKETS,
                Limits::default(),
            )
            .unwrap();
            assert_eq!(reader.presentation_length(), FRAMES, "{name}");
            let whole = SampleRange::new(0, FRAMES).unwrap();
            for range in std::iter::once(whole).chain(ranges()) {
                let decoded = reader.get_range(range, &CancellationToken::new()).unwrap();
                assert_eq!(decoded.range, range, "{name}");
                assert!(
                    decoded.samples == fixture.expected(range),
                    "{name}: {range:?} differs from the G.711 reference"
                );
            }
        }
    }
}

#[test]
fn muxers_refuse_g711_tracks() {
    for format in [PcmSampleFormat::ALaw, PcmSampleFormat::MuLaw] {
        let config = PcmConfig::new(format, 8, true, 1, 8_000).unwrap();
        let configs = vec![Mp4TrackConfig {
            encoder: EncoderConfig {
                codec: Codec::Pcm,
                timescale: 8_000,
                decoder_config: config.to_bytes(),
            },
            format: Mp4TrackFormat::Audio { channels: 1 },
        }];
        block_on(async {
            assert!(
                Mp4Muxer::new(MemorySink::new(), configs.clone(), 100)
                    .await
                    .is_err()
            );
            assert!(
                WebmMuxer::new(MemorySink::new(), configs, 100)
                    .await
                    .is_err()
            );
        });
    }
}
