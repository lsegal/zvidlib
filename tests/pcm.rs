//! Uncompressed PCM (issue #799): QuickTime `sowt`, `in24` and `lpcm`, MP4
//! `ipcm` and Matroska `A_PCM/INT/LIT` tracks that FFmpeg wrote demux and
//! decode sample for sample against the PCM they were made from, eagerly,
//! through the on-demand packet providers and over exact sub-ranges; and
//! the native encoder's tracks written to MP4 and Matroska read back
//! bit-identically and decode in FFmpeg (where it is installed).

#![cfg(not(target_arch = "wasm32"))]

mod audio_support;

use std::process::{Command, Stdio};

use audio_support::{Fixture, Source, block_on, open};
use zvidlib::io::{MemorySink, MemorySource};
use zvidlib::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib::{
    AudioBuffer, AudioDecoder, AudioEncoderConfig, AudioEncoderFactory, AudioPacketProvider,
    AudioSampleReader, AudioTrackTiming, CancellationToken, Codec, CodecProfile, CodecSupport,
    EncodedAudioSample, ErrorKind, FrameIndex, Limits, NativePcmDecoder, PCM_PACKET_FRAMES,
    PCM_PREROLL_PACKETS, PcmConfig, PcmSampleFormat, SampleRange, Track, TrackAudioPacketProvider,
    TrackSampleLoader, WebmMuxer, native_pcm_audio_encoder_factory,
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
    frames: 5_000,
    amplitude: 12_000,
    step: 480,
    step_per_channel: 53,
    noise_bits: 4,
};

const S24_MONO: Source = Source {
    channels: 1,
    sample_rate: 48_000,
    bits: 24,
    frames: 5_000,
    amplitude: 3_000_000,
    step: 120_000,
    step_per_channel: 13_001,
    noise_bits: 8,
};

const F32_3CH: Source = Source {
    channels: 3,
    sample_rate: 48_000,
    bits: 24,
    frames: 2_000,
    amplitude: 3_000_000,
    step: 90_000,
    step_per_channel: 7_001,
    noise_bits: 8,
};

/// The format a fixture's sample entry or `CodecID` describes.
type Format = (PcmSampleFormat, u8, bool);

fn fixtures() -> Vec<Fixture> {
    fixtures_with_formats()
        .into_iter()
        .map(|(fixture, _)| fixture)
        .collect()
}

fn fixtures_with_formats() -> Vec<(Fixture, Format)> {
    use PcmSampleFormat::{Float, Signed};
    [
        (
            fixture!("pcm_sowt_s16_stereo_44k.mov"),
            &S16_STEREO,
            (Signed, 16, true),
        ),
        (
            fixture!("pcm_ipcm_s16_stereo_44k.mp4"),
            &S16_STEREO,
            (Signed, 16, true),
        ),
        (
            fixture!("pcm_s16_stereo_44k.mkv"),
            &S16_STEREO,
            (Signed, 16, true),
        ),
        (
            fixture!("pcm_in24_mono_48k.mov"),
            &S24_MONO,
            (Signed, 24, false),
        ),
        (
            fixture!("pcm_lpcm_f32_3ch_48k.mov"),
            &F32_3CH,
            (Float, 32, true),
        ),
    ]
    .into_iter()
    .map(|((name, bytes), source, format)| (Fixture::open(name, bytes, source), format))
    .collect()
}

impl Fixture {
    fn config(&self) -> PcmConfig {
        self.track.pcm_config().unwrap()
    }

    fn reader(&self, packets: Box<dyn AudioPacketProvider>) -> AudioSampleReader<NativePcmDecoder> {
        reader(&self.track, self.timing.clone(), packets)
    }
}

/// A reader that decodes `track` from `packets`.
fn reader(
    track: &Track,
    timing: AudioTrackTiming,
    packets: Box<dyn AudioPacketProvider>,
) -> AudioSampleReader<NativePcmDecoder> {
    let config = track.pcm_config().unwrap();
    let decoder = NativePcmDecoder::new(&config, Limits::default()).unwrap();
    let format = (config.sample_rate, config.channels);
    audio_support::reader(decoder, format, timing, PCM_PREROLL_PACKETS, packets)
}

/// Ranges out of order: the start, the end, back across a packet boundary,
/// a single sample, then the middle.
fn ranges(length: u64) -> Vec<SampleRange> {
    let range = |start: u64, end: u64| SampleRange::new(start, end.min(length)).unwrap();
    vec![
        range(0, 1_000),
        range(length - 1_500, length),
        range(length.min(4_096) - 100, length.min(4_096) + 100),
        range(length / 3, length / 3 + 1),
        range(length / 2 - 700, length / 2 + 700),
    ]
}

#[test]
fn ffmpeg_tracks_demux_as_pcm_with_their_format() {
    for (fixture, format) in fixtures_with_formats() {
        let name = fixture.name;
        let source = fixture.source;
        assert_eq!(fixture.track.codec, Codec::Pcm, "{name}");
        assert_eq!(fixture.track.channels, Some(source.channels), "{name}");
        assert_eq!(
            fixture.track.audio_sample_rate().unwrap(),
            source.sample_rate,
            "{name}"
        );
        let config = fixture.config();
        assert_eq!(
            (config.format, config.bits_per_sample, config.little_endian),
            format,
            "{name}"
        );
        // QuickTime and MP4 store one sample per frame; the demuxer regroups
        // them into packets of at most `PCM_PACKET_FRAMES` frames.
        let packets = fixture.eager_packets();
        let mut start = 0;
        for (index, packet) in packets.iter().enumerate() {
            assert_eq!(packet.decoded_range.start, start, "{name}: packet {index}");
            assert!(
                packet.decoded_range.len() <= u64::from(PCM_PACKET_FRAMES),
                "{name}: packet {index}"
            );
            assert_eq!(
                packet.data.len() as u64,
                packet.decoded_range.len() * config.bytes_per_frame() as u64,
                "{name}: packet {index}"
            );
            start = packet.decoded_range.end;
        }
        assert_eq!(start, source.frames, "{name}");
        if !name.ends_with(".mkv") && source.frames > u64::from(PCM_PACKET_FRAMES) {
            assert!(packets.len() > 1, "{name}: the chunk was not split");
        }
    }
}

#[test]
fn ffmpeg_tracks_decode_sample_for_sample_over_any_range() {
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
            assert_eq!(decoded.range, range, "{name}");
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
        let prefetched = loader.pcm_packet_provider().unwrap();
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
fn a_truncated_packet_is_a_decode_error() {
    let fixture = fixtures().remove(0);
    let mut packets = fixture.eager_packets();
    packets[0].data.pop();
    let mut reader = fixture.reader(Box::new(packets));
    let error = reader
        .get_range(SampleRange::new(0, 100).unwrap(), &CancellationToken::new())
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
}

#[test]
fn a_track_beyond_the_limits_is_refused() {
    let fixture = fixtures().remove(4);
    let limits = Limits {
        max_audio_channels: 2,
        ..Limits::default()
    };
    let error = NativePcmDecoder::new(&fixture.config(), limits)
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}

fn encoder_config(sample_rate: u32, channels: u16, configuration: Vec<u8>) -> AudioEncoderConfig {
    AudioEncoderConfig {
        codec: Codec::Pcm,
        profile: CodecProfile::Pcm,
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration,
    }
}

/// Interleaved samples every format holds exactly: integers of `bits` bits
/// over `2^(bits - 1)`, the generator's at 16 or 24 bits, full scale at
/// both rails, and silence.
fn signal(frames: u64, channels: u16, bits: u8) -> Vec<f32> {
    let source = Source {
        channels,
        sample_rate: 48_000,
        bits,
        frames,
        amplitude: if bits == 16 { 12_000 } else { 3_000_000 },
        step: if bits == 16 { 480 } else { 120_000 },
        step_per_channel: 53,
        noise_bits: 4,
    };
    let scale = f64::from(1_u32 << (bits - 1));
    let mut samples: Vec<f32> = source
        .samples()
        .into_iter()
        .map(|value| (f64::from(value) / scale) as f32)
        .collect();
    let channels = usize::from(channels);
    samples[..channels].fill(-1.0);
    samples[channels..2 * channels].fill(((scale - 1.0) / scale) as f32);
    samples[2 * channels..3 * channels].fill(0.0);
    samples
}

/// What the encoder's configuration bytes ask for, the bits the test's
/// samples are exact at, and a label.
const ENCODINGS: [(&[u8], u8, &str); 5] = [
    (&[], 16, "s16"),
    (&[24], 24, "s24"),
    (&[32], 24, "s32"),
    (&[32, 1], 24, "f32"),
    (&[64, 1], 24, "f64"),
];

fn encode(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    configuration: &[u8],
) -> (zvidlib::EncoderConfig, Vec<zvidlib::EncodedSample>) {
    let mut encoder = native_pcm_audio_encoder_factory()
        .create(
            &encoder_config(sample_rate, channels, configuration.to_vec()),
            &Limits::default(),
        )
        .unwrap();
    let mut packets = Vec::new();
    // Two buffers, the first longer than one packet.
    let split = (usize::try_from(PCM_PACKET_FRAMES).unwrap() + 500) * usize::from(channels);
    let mut start = 0_u64;
    for (index, part) in [&samples[..split], &samples[split..]]
        .into_iter()
        .enumerate()
    {
        let frames = (part.len() / usize::from(channels)) as u64;
        let buffer = AudioBuffer::new(
            SampleRange::new(start, start + frames).unwrap(),
            sample_rate,
            channels,
            part.to_vec(),
            &Limits::default(),
        )
        .unwrap();
        start += frames;
        packets.extend(block_on(encoder.encode(FrameIndex(index as u64), buffer)).unwrap());
    }
    let drain = block_on(encoder.finish()).unwrap();
    assert!(drain.samples.is_empty());
    (encoder.config().clone(), packets)
}

fn mux(
    matroska: bool,
    config: zvidlib::EncoderConfig,
    channels: u16,
    packets: &[zvidlib::EncodedSample],
) -> Vec<u8> {
    let configs = vec![Mp4TrackConfig {
        encoder: config,
        format: Mp4TrackFormat::Audio { channels },
    }];
    block_on(async {
        if matroska {
            let mut muxer = WebmMuxer::new(MemorySink::new(), configs, 100_000)
                .await
                .unwrap();
            for packet in packets {
                muxer.write_sample(0, packet.clone()).await.unwrap();
            }
            muxer.finish().await.unwrap().into_inner()
        } else {
            let mut muxer = Mp4Muxer::new(MemorySink::new(), configs, 100_000)
                .await
                .unwrap();
            for packet in packets {
                muxer.write_sample(0, packet.clone()).await.unwrap();
            }
            muxer.finish().await.unwrap().into_inner()
        }
    })
}

#[test]
fn the_encoder_reports_its_formats() {
    let factory = native_pcm_audio_encoder_factory();
    for (configuration, _, label) in ENCODINGS {
        assert!(
            factory
                .capability(&encoder_config(48_000, 2, configuration.to_vec()))
                .is_supported(),
            "{label}"
        );
    }
    for configuration in [vec![8], vec![20], vec![16, 1], vec![32, 2]] {
        assert!(matches!(
            factory.capability(&encoder_config(48_000, 2, configuration)),
            CodecSupport::InvalidConfiguration { .. }
        ));
    }
    assert!(matches!(
        factory.capability(&encoder_config(48_000, 9, Vec::new())),
        CodecSupport::InvalidConfiguration { .. }
    ));
    let mut opus = encoder_config(48_000, 2, Vec::new());
    opus.codec = Codec::Opus;
    assert_eq!(factory.capability(&opus), CodecSupport::UnsupportedCodec);
}

#[test]
fn muxed_tracks_read_back_bit_identically() {
    for matroska in [false, true] {
        for (configuration, bits, label) in ENCODINGS {
            for (sample_rate, channels) in [(44_100, 2_u16), (96_000, 8)] {
                let name = format!(
                    "{label} {channels}ch {sample_rate} Hz {}",
                    if matroska { "mkv" } else { "mp4" }
                );
                let frames = 10_000;
                let samples = signal(frames, channels, bits);
                let (config, packets) = encode(&samples, sample_rate, channels, configuration);
                assert!(
                    packets
                        .iter()
                        .all(|packet| packet.duration <= PCM_PACKET_FRAMES),
                    "{name}"
                );
                let written: Vec<u8> = packets.iter().flat_map(|p| p.data.clone()).collect();
                let bytes = mux(matroska, config, channels, &packets);
                let file = if matroska { "a.mkv" } else { "a.mp4" };
                let (track, timing) = open(file, &bytes).unwrap();
                assert_eq!(track.codec, Codec::Pcm, "{name}");
                assert_eq!(track.audio_sample_rate().unwrap(), sample_rate, "{name}");
                let source = MemorySource::new(bytes);
                let read =
                    block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
                let read_bytes: Vec<u8> = read.iter().flat_map(|p| p.data.clone()).collect();
                assert!(read_bytes == written, "{name}: the payload differs");
                assert_eq!(read.last().unwrap().decoded_range.end, frames, "{name}");

                let config = track.pcm_config().unwrap();
                let mut reader = AudioSampleReader::new(
                    NativePcmDecoder::new(&config, Limits::default()).unwrap(),
                    read,
                    sample_rate,
                    channels,
                    timing,
                    PCM_PREROLL_PACKETS,
                    Limits::default(),
                )
                .unwrap();
                assert_eq!(reader.presentation_length(), frames, "{name}");
                for range in [
                    SampleRange::new(0, frames).unwrap(),
                    SampleRange::new(4_000, 4_200).unwrap(),
                    SampleRange::new(frames - 1, frames).unwrap(),
                ] {
                    let decoded = reader.get_range(range, &CancellationToken::new()).unwrap();
                    let channels = usize::from(channels);
                    let expected =
                        &samples[range.start as usize * channels..range.end as usize * channels];
                    assert!(decoded.samples == expected, "{name}: {range:?} differs");
                }
            }
        }
    }
}

#[test]
fn muxers_refuse_pcm_tracks_they_cannot_write() {
    let (config, _) = encode(&signal(5_000, 2, 16), 48_000, 2, &[]);
    let open = |config: zvidlib::EncoderConfig, channels: u16, matroska: bool| {
        let configs = vec![Mp4TrackConfig {
            encoder: config,
            format: Mp4TrackFormat::Audio { channels },
        }];
        block_on(async {
            if matroska {
                WebmMuxer::new(MemorySink::new(), configs, 100)
                    .await
                    .map(|_| ())
            } else {
                Mp4Muxer::new(MemorySink::new(), configs, 100)
                    .await
                    .map(|_| ())
            }
        })
    };
    for matroska in [false, true] {
        assert!(open(config.clone(), 2, matroska).is_ok());
        assert!(open(config.clone(), 1, matroska).is_err());
        let mut wrong_rate = config.clone();
        wrong_rate.timescale = 44_100;
        assert!(open(wrong_rate, 2, matroska).is_err());
    }
    // ISO/IEC 23003-5 has no unsigned integers; Matroska has them at 8 bits.
    let unsigned = zvidlib::EncoderConfig {
        decoder_config: PcmConfig::new(PcmSampleFormat::Unsigned, 8, true, 2, 48_000)
            .unwrap()
            .to_bytes(),
        ..config.clone()
    };
    assert!(open(unsigned.clone(), 2, false).is_err());
    assert!(open(unsigned, 2, true).is_ok());
    // Matroska has no big-endian floats.
    let big_float = zvidlib::EncoderConfig {
        decoder_config: PcmConfig::new(PcmSampleFormat::Float, 32, false, 2, 48_000)
            .unwrap()
            .to_bytes(),
        ..config
    };
    assert!(open(big_float.clone(), 2, true).is_err());
    assert!(open(big_float, 2, false).is_ok());
}

fn ffmpeg_available() -> bool {
    ["ffmpeg", "ffprobe"].iter().all(|tool| {
        Command::new(tool)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    })
}

#[test]
fn ffmpeg_decodes_pcm_written_by_zvidlib_to_the_same_bytes() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg round trip because ffmpeg is unavailable");
        return;
    }
    let dir = std::env::temp_dir().join(format!("zvidlib-799-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for matroska in [false, true] {
        for ((configuration, bits, label), ffmpeg_format) in ENCODINGS.into_iter().zip([
            ("pcm_s16le", "s16le"),
            ("pcm_s24le", "s24le"),
            ("pcm_s32le", "s32le"),
            ("pcm_f32le", "f32le"),
            ("pcm_f64le", "f64le"),
        ]) {
            for (sample_rate, channels) in [(44_100, 2_u16), (96_000, 6)] {
                let samples = signal(10_000, channels, bits);
                let (config, packets) = encode(&samples, sample_rate, channels, configuration);
                let written: Vec<u8> = packets.iter().flat_map(|p| p.data.clone()).collect();
                let extension = if matroska { "mkv" } else { "mp4" };
                let path = dir.join(format!("{label}-{sample_rate}-{channels}.{extension}"));
                std::fs::write(&path, mux(matroska, config, channels, &packets)).unwrap();

                let probe = Command::new("ffprobe")
                    .args(["-v", "error", "-select_streams", "a:0", "-show_entries"])
                    .arg("stream=codec_name,sample_rate,channels")
                    .args(["-of", "default=noprint_wrappers=1"])
                    .arg(&path)
                    .output()
                    .unwrap();
                let report = String::from_utf8_lossy(&probe.stdout);
                assert!(probe.status.success(), "ffprobe failed: {report}");
                assert!(
                    report.contains(&format!("codec_name={}", ffmpeg_format.0)),
                    "{label} {extension}: {report}"
                );
                assert!(
                    report.contains(&format!("sample_rate={sample_rate}")),
                    "{report}"
                );
                assert!(report.contains(&format!("channels={channels}")), "{report}");

                let decode = Command::new("ffmpeg")
                    .args(["-v", "error", "-xerror", "-i"])
                    .arg(&path)
                    .args(["-f", ffmpeg_format.1, "-"])
                    .output()
                    .unwrap();
                assert!(
                    decode.status.success() && decode.stderr.is_empty(),
                    "ffmpeg failed to decode {label} {extension}: {}",
                    String::from_utf8_lossy(&decode.stderr)
                );
                assert!(
                    decode.stdout == written,
                    "FFmpeg decodes {label} {extension} {sample_rate} Hz {channels}ch differently"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `OnDemandPlayer` plays and seeks a VP9 video's PCM audio from an MP4 and
/// a Matroska file, scheduling exactly the samples the eager reader decodes.
#[cfg(all(feature = "vp9-decoder", any(unix, windows)))]
mod player {
    use super::*;
    use audio_support::eager_packets;
    use audio_support::player::{OnDemandPlayback, play_on_demand};

    #[test]
    fn plays_and_seeks_pcm_audio_on_demand() {
        for (name, bytes) in [fixture!("pcm_vp9_16k.mp4"), fixture!("pcm_vp9_16k.mkv")] {
            let (track, timing) = open(name, bytes).unwrap();
            let packets = eager_packets(&track, bytes);
            let mut eager = reader(&track, timing, Box::new(packets));
            let expect = OnDemandPlayback {
                codec: Codec::Pcm,
                sample_rate: 16_000,
                channels: 2,
                seek: std::time::Duration::from_millis(100),
                tolerance: 0.0,
            };
            play_on_demand(name, bytes, &mut eager, &expect);
        }
    }
}

/// Sixteen-bit stereo packets of `frames` frames, with the indexed interval
/// `decoded_frames` long.
fn s16_stereo_packet(frames: usize, decoded_frames: u64) -> EncodedAudioSample {
    EncodedAudioSample {
        decoded_range: SampleRange::new(0, decoded_frames).unwrap(),
        data: (0..frames * 4).map(|byte| byte as u8).collect(),
    }
}

fn s16_stereo() -> PcmConfig {
    PcmConfig::new(PcmSampleFormat::Signed, 16, true, 2, 48_000).unwrap()
}

#[test]
fn the_decoder_rejects_canceled_mismatched_and_oversized_packets() {
    let mut decoder = NativePcmDecoder::new(&s16_stereo(), Limits::default()).unwrap();
    let decoded = decoder
        .decode(&s16_stereo_packet(3, 3), &CancellationToken::new())
        .unwrap();
    assert_eq!(decoded.samples.len(), 6);
    assert_eq!(decoded.samples[0], f32::from(0x0100_i16) / 32_768.0);
    decoder.reset().unwrap();

    let canceled = CancellationToken::new();
    canceled.cancel();
    let error = decoder
        .decode(&s16_stereo_packet(3, 3), &canceled)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Canceled);

    let error = decoder
        .decode(&s16_stereo_packet(3, 4), &CancellationToken::new())
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Codec);

    // Three stereo frames decode to 24 bytes of `f32`.
    let limits = Limits {
        max_allocation_bytes: 23,
        ..Limits::default()
    };
    let mut decoder = NativePcmDecoder::new(&s16_stereo(), limits).unwrap();
    let error = decoder
        .decode(&s16_stereo_packet(3, 3), &CancellationToken::new())
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}

#[test]
fn the_encoder_refuses_other_profiles_and_timescales() {
    let factory = native_pcm_audio_encoder_factory();
    let mut profile = encoder_config(48_000, 2, Vec::new());
    profile.profile = CodecProfile::Opus;
    assert_eq!(
        factory.capability(&profile),
        CodecSupport::UnsupportedProfile
    );
    let error = factory.create(&profile, &Limits::default()).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Unsupported);

    let mut timescale = encoder_config(48_000, 2, Vec::new());
    timescale.timescale = 90_000;
    assert!(matches!(
        factory.capability(&timescale),
        CodecSupport::InvalidConfiguration { .. }
    ));
    let error = factory
        .create(&timescale, &Limits::default())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);

    let error = factory
        .create(&encoder_config(48_000, 2, vec![20]), &Limits::default())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}

fn buffer(sample_rate: u32, channels: u16, frames: u64) -> AudioBuffer {
    AudioBuffer::new(
        SampleRange::new(0, frames).unwrap(),
        sample_rate,
        channels,
        vec![0.25; (frames * u64::from(channels)) as usize],
        &Limits::default(),
    )
    .unwrap()
}

#[test]
fn the_encoder_rejects_mismatched_oversized_and_late_buffers() {
    let factory = native_pcm_audio_encoder_factory();
    let config = encoder_config(44_100, 2, vec![24]);
    let mut encoder = factory.create(&config, &Limits::default()).unwrap();
    let format = encoder.format();
    assert_eq!((format.sample_rate, format.channels), (44_100, 2));

    for mismatched in [buffer(48_000, 2, 4), buffer(44_100, 1, 4)] {
        let error = block_on(encoder.encode(FrameIndex(0), mismatched)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    let packets = block_on(encoder.encode(FrameIndex(0), buffer(44_100, 2, 4))).unwrap();
    assert_eq!(packets.len(), 1);
    assert_eq!(packets[0].data.len(), 4 * 2 * 3);
    assert_eq!(packets[0].duration, 4);

    block_on(encoder.finish()).unwrap();
    let error = block_on(encoder.encode(FrameIndex(1), buffer(44_100, 2, 4))).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidState);

    // Four stereo 24-bit frames encode to 24 bytes.
    let limits = Limits {
        max_allocation_bytes: 23,
        ..Limits::default()
    };
    let mut encoder = factory.create(&config, &limits).unwrap();
    let error = block_on(encoder.encode(FrameIndex(0), buffer(44_100, 2, 4))).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}
