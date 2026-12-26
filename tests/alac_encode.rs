//! The native ALAC encoder (issue #960): encode, mux into MP4 or Matroska,
//! demux and decode round trips are bit-exact with zvidlib's decoder and with
//! FFmpeg's (where FFmpeg is installed), for 16- and 24-bit audio of one to
//! eight channels.

#![cfg(not(target_arch = "wasm32"))]

mod audio_support;

use std::process::{Command, Stdio};

use audio_support::block_on;
use zvidlib::io::{MemorySink, MemorySource};
use zvidlib::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib::{
    ALAC_PREROLL_PACKETS, AlacConfig, AudioBuffer, AudioEncoderConfig, AudioEncoderFactory,
    AudioSampleReader, CancellationToken, Codec, CodecProfile, CodecSupport, EncodedSample,
    EncoderConfig, FrameIndex, Limits, NativeAlacDecoder, SampleRange, WebmMuxer,
    native_alac_audio_encoder_factory,
};

/// Every channel count the encoder writes, at both bit depths and at rates
/// the MP4 sample entry's 16-bit rate field can and cannot hold.
const FORMATS: [(u32, u16, u8); 8] = [
    (44_100, 1, 16),
    (44_100, 2, 16),
    (48_000, 3, 24),
    (32_000, 4, 16),
    (48_000, 5, 24),
    (48_000, 6, 24),
    (44_100, 7, 16),
    (96_000, 8, 24),
];

fn config(sample_rate: u32, channels: u16, configuration: Vec<u8>) -> AudioEncoderConfig {
    AudioEncoderConfig {
        codec: Codec::Alac,
        profile: CodecProfile::Alac,
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration,
    }
}

/// Interleaved integer PCM at `bits` bits: a tone per channel with a little
/// noise, a stretch of full-scale square wave that clips at both rails, a
/// run of silence, and a stretch of full-scale white noise no prediction
/// shrinks.
fn test_signal(frames: usize, channels: u16, bits: u8, sample_rate: u32) -> Vec<i32> {
    let largest = (1_i64 << (bits - 1)) - 1;
    let mut state = 0x2545_f491_u32;
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    for frame in 0..frames {
        for channel in 0..channels {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = f64::from(state >> 8) / f64::from(1_u32 << 24) - 0.5;
            let time = frame as f64 / f64::from(sample_rate);
            let tone = (std::f64::consts::TAU * 220.0 * f64::from(channel + 1) * time).sin();
            let value = match frame % 20_000 {
                5_000..6_000 if frame % 40 < 20 => largest,
                5_000..6_000 => -largest - 1,
                9_000..10_000 => 0,
                14_000..16_000 => (2.0 * noise * largest as f64) as i64,
                _ => ((0.7 * tone + 0.002 * noise) * largest as f64) as i64,
            };
            samples.push(value as i32);
        }
    }
    samples
}

/// Encodes `pcm` in chunks that do not divide the frame length.
fn encode(
    pcm: &[i32],
    sample_rate: u32,
    channels: u16,
    bits: u8,
) -> (EncoderConfig, Vec<EncodedSample>) {
    let mut encoder = native_alac_audio_encoder_factory()
        .create(
            &config(sample_rate, channels, vec![bits]),
            &Limits::default(),
        )
        .unwrap();
    let scale = f64::from(1_u32 << (bits - 1));
    let mut samples = Vec::new();
    block_on(async {
        let mut start = 0_u64;
        for (index, chunk) in pcm.chunks(1_000 * usize::from(channels)).enumerate() {
            let frames = (chunk.len() / usize::from(channels)) as u64;
            let buffer = AudioBuffer::new(
                SampleRange::new(start, start + frames).unwrap(),
                sample_rate,
                channels,
                chunk
                    .iter()
                    .map(|&sample| (f64::from(sample) / scale) as f32)
                    .collect(),
                &Limits::default(),
            )
            .unwrap();
            start += frames;
            samples.extend(
                encoder
                    .encode(FrameIndex(index as u64), buffer)
                    .await
                    .unwrap(),
            );
        }
        let drain = encoder.finish().await.unwrap();
        assert_eq!((drain.gapless.priming, drain.gapless.padding), (0, 0));
        samples.extend(drain.samples);
    });
    (encoder.config().clone(), samples)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Container {
    Mp4,
    Matroska,
}

impl Container {
    fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "m4a",
            Self::Matroska => "mkv",
        }
    }
}

fn mux(
    container: Container,
    config: EncoderConfig,
    channels: u16,
    samples: Vec<EncodedSample>,
) -> Vec<u8> {
    let track = Mp4TrackConfig {
        encoder: config,
        format: Mp4TrackFormat::Audio { channels },
    };
    block_on(async {
        match container {
            Container::Mp4 => {
                let mut muxer = Mp4Muxer::new(MemorySink::new(), vec![track], 10_000)
                    .await
                    .unwrap();
                for sample in samples {
                    muxer.write_sample(0, sample).await.unwrap();
                }
                muxer.finish().await.unwrap().into_inner()
            }
            Container::Matroska => {
                let mut muxer = WebmMuxer::new(MemorySink::new(), vec![track], 10_000)
                    .await
                    .unwrap();
                for sample in samples {
                    muxer.write_sample(0, sample).await.unwrap();
                }
                muxer.finish().await.unwrap().into_inner()
            }
        }
    })
}

fn encode_to(
    container: Container,
    pcm: &[i32],
    sample_rate: u32,
    channels: u16,
    bits: u8,
) -> Vec<u8> {
    let (config, samples) = encode(pcm, sample_rate, channels, bits);
    mux(container, config, channels, samples)
}

/// Demuxes and decodes a file's ALAC track back to integer PCM.
fn decode(container: Container, bytes: Vec<u8>) -> (Vec<i32>, AlacConfig) {
    let name = format!("encoded.{}", container.extension());
    let (track, timing) = audio_support::open(&name, &bytes).unwrap();
    assert_eq!(track.codec, Codec::Alac);
    let config = track.alac_config().unwrap();
    let packets =
        block_on(track.to_encoded_audio_samples(&MemorySource::new(bytes), &Limits::default()))
            .unwrap();
    let mut reader = AudioSampleReader::new(
        NativeAlacDecoder::new(&config, Limits::default()).unwrap(),
        packets,
        config.sample_rate,
        u16::from(config.channels),
        timing,
        ALAC_PREROLL_PACKETS,
        Limits::default(),
    )
    .unwrap();
    let range = SampleRange::new(0, reader.presentation_length()).unwrap();
    let decoded = reader.get_range(range, &CancellationToken::new()).unwrap();
    let scale = f64::from(1_u32 << (config.bit_depth - 1));
    let pcm = decoded
        .samples
        .iter()
        .map(|&sample| (f64::from(sample) * scale).round() as i32)
        .collect();
    (pcm, config)
}

#[test]
fn every_format_round_trips_bit_exactly_through_mp4_and_matroska() {
    for (sample_rate, channels, bits) in FORMATS {
        let pcm = test_signal(30_001, channels, bits, sample_rate);
        for container in [Container::Mp4, Container::Matroska] {
            let label = format!("{container:?} {sample_rate} Hz {channels}ch {bits}-bit");
            let bytes = encode_to(container, &pcm, sample_rate, channels, bits);
            let raw_bytes = pcm.len() * usize::from(bits / 8);
            assert!(
                bytes.len() < raw_bytes * 3 / 4,
                "{label}: {} bytes for {raw_bytes} of PCM",
                bytes.len()
            );
            let (decoded, config) = decode(container, bytes);
            assert_eq!(
                (config.sample_rate, config.channels, config.bit_depth),
                (sample_rate, channels as u8, bits),
                "{label}"
            );
            assert_eq!(config.channel_layout_tag.is_some(), channels > 2, "{label}");
            assert_eq!(decoded.len(), pcm.len(), "{label}");
            let first_difference = decoded.iter().zip(&pcm).position(|(a, b)| a != b);
            assert_eq!(first_difference, None, "{label} decodes differently");
        }
    }
}

#[test]
fn frames_are_whole_frame_lengths_and_a_short_last_frame() {
    let pcm = test_signal(10_000, 2, 16, 44_100);
    let (config, samples) = encode(&pcm, 44_100, 2, 16);
    let alac = AlacConfig::from_mp4_box(&config.decoder_config).unwrap();
    let lengths: Vec<u32> = samples
        .iter()
        .map(|sample| zvidlib::alac_frame_length(&sample.data, &alac).unwrap())
        .collect();
    assert_eq!(lengths, [4096, 4096, 1808]);
    let timing: Vec<(i64, u32)> = samples
        .iter()
        .map(|sample| (sample.dts, sample.duration))
        .collect();
    assert_eq!(timing, [(0, 4096), (4096, 4096), (8192, 1808)]);
    assert!(
        samples
            .iter()
            .all(|sample| sample.is_sync && sample.pts == sample.dts)
    );
    assert!(
        samples
            .iter()
            .all(|sample| sample.data.len() as u32 <= alac.max_frame_bytes)
    );
}

/// The `alac` audio sample entry's `samplesize` and `samplerate` fields and
/// the box types after it.
fn sample_entry(bytes: &[u8]) -> (u16, u32, Vec<[u8; 4]>) {
    let at = bytes
        .windows(8)
        .position(|window| &window[4..] == b"alac")
        .expect("an alac sample entry");
    let size = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let entry = &bytes[at + 8..at + size];
    let sample_size = u16::from_be_bytes([entry[18], entry[19]]);
    let rate = u32::from_be_bytes(entry[24..28].try_into().unwrap());
    let mut children = Vec::new();
    let mut child = &entry[28..];
    while child.len() >= 8 {
        let length = u32::from_be_bytes(child[..4].try_into().unwrap()) as usize;
        children.push(child[4..8].try_into().unwrap());
        child = &child[length..];
    }
    (sample_size, rate, children)
}

#[test]
fn the_mp4_sample_entry_records_the_bit_depth_rate_and_layout() {
    let pcm = test_signal(5_000, 2, 24, 48_000);
    assert_eq!(
        sample_entry(&encode_to(Container::Mp4, &pcm, 48_000, 2, 24)),
        (24, 48_000 << 16, vec![*b"alac"])
    );
    let pcm = test_signal(5_000, 6, 16, 96_000);
    assert_eq!(
        sample_entry(&encode_to(Container::Mp4, &pcm, 96_000, 6, 16)),
        (16, 0, vec![*b"alac", *b"chan"])
    );
}

#[test]
fn the_factory_reports_what_it_encodes() {
    let factory = native_alac_audio_encoder_factory();
    assert!(
        factory
            .capability(&config(44_100, 2, Vec::new()))
            .is_supported()
    );
    assert!(
        factory
            .capability(&config(192_000, 8, vec![24]))
            .is_supported()
    );
    let invalid = |configuration: AudioEncoderConfig| {
        matches!(
            factory.capability(&configuration),
            CodecSupport::InvalidConfiguration { .. }
        )
    };
    assert!(invalid(config(44_100, 2, vec![20])));
    assert!(invalid(config(44_100, 2, vec![16, 0])));
    assert!(invalid(config(44_100, 9, Vec::new())));
    assert!(invalid(config(44_100, 0, Vec::new())));
    assert!(invalid(AudioEncoderConfig {
        timescale: 1_000,
        ..config(44_100, 2, Vec::new())
    }));
    assert_eq!(
        factory.capability(&AudioEncoderConfig {
            codec: Codec::Flac,
            ..config(48_000, 2, Vec::new())
        }),
        CodecSupport::UnsupportedCodec
    );
    assert_eq!(
        factory.capability(&AudioEncoderConfig {
            profile: CodecProfile::Flac,
            ..config(48_000, 2, Vec::new())
        }),
        CodecSupport::UnsupportedProfile
    );
    assert!(
        factory
            .create(&config(44_100, 2, vec![8]), &Limits::default())
            .is_err()
    );
    assert!(
        factory
            .create(
                &AudioEncoderConfig {
                    codec: Codec::Opus,
                    ..config(48_000, 2, Vec::new())
                },
                &Limits::default()
            )
            .is_err()
    );
}

#[test]
fn input_beyond_full_scale_clamps_and_a_mismatched_buffer_is_refused() {
    let factory = native_alac_audio_encoder_factory();
    let mut encoder = factory
        .create(&config(8_000, 1, Vec::new()), &Limits::default())
        .unwrap();
    let buffer = |sample_rate: u32, samples: Vec<f32>| {
        AudioBuffer::new(
            SampleRange::new(0, samples.len() as u64).unwrap(),
            sample_rate,
            1,
            samples,
            &Limits::default(),
        )
        .unwrap()
    };
    let config = encoder.config().clone();
    let frames = block_on(async {
        assert!(
            encoder
                .encode(FrameIndex(0), buffer(16_000, vec![0.0]))
                .await
                .is_err()
        );
        assert!(
            encoder
                .encode(FrameIndex(0), buffer(8_000, vec![2.0, -2.0, f32::NAN, 0.5]))
                .await
                .unwrap()
                .is_empty()
        );
        let frames = encoder.finish().await.unwrap().samples;
        assert!(
            encoder
                .encode(FrameIndex(1), buffer(8_000, vec![0.0]))
                .await
                .is_err()
        );
        assert!(encoder.finish().await.unwrap().samples.is_empty());
        frames
    });
    assert_eq!(frames.len(), 1);
    assert_eq!((frames[0].dts, frames[0].duration), (0, 4));
    let bytes = mux(Container::Mp4, config, 1, frames);
    assert_eq!(
        decode(Container::Mp4, bytes).0,
        [32_767, -32_768, 0, 16_384]
    );
}

#[test]
fn the_muxers_refuse_an_alac_track_that_disagrees_with_its_cookie() {
    let encoder = native_alac_audio_encoder_factory()
        .create(&config(44_100, 2, Vec::new()), &Limits::default())
        .unwrap();
    let open = |timescale: u32, channels: u16| {
        let mut config = encoder.config().clone();
        config.timescale = timescale;
        let track = Mp4TrackConfig {
            encoder: config,
            format: Mp4TrackFormat::Audio { channels },
        };
        let mp4 = block_on(Mp4Muxer::new(MemorySink::new(), vec![track.clone()], 1_000)).is_ok();
        let mkv = block_on(WebmMuxer::new(MemorySink::new(), vec![track], 1_000)).is_ok();
        (mp4, mkv)
    };
    assert_eq!(open(44_100, 2), (true, true));
    assert_eq!(open(48_000, 2), (false, false));
    assert_eq!(open(44_100, 1), (false, false));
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
fn ffmpeg_decodes_alac_files_written_by_zvidlib_to_the_same_samples() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg round trip because ffmpeg is unavailable");
        return;
    }
    let dir = std::env::temp_dir().join(format!("zvidlib-960-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (sample_rate, channels, bits) in FORMATS {
        let pcm = test_signal(20_000, channels, bits, sample_rate);
        for container in [Container::Mp4, Container::Matroska] {
            let label = format!("{container:?} {sample_rate} Hz {channels}ch {bits}-bit");
            let path = dir.join(format!(
                "alac-{sample_rate}-{channels}-{bits}.{}",
                container.extension()
            ));
            std::fs::write(
                &path,
                encode_to(container, &pcm, sample_rate, channels, bits),
            )
            .unwrap();

            let probe = Command::new("ffprobe")
                .args(["-v", "error", "-select_streams", "a:0", "-show_entries"])
                .arg("stream=codec_name,sample_rate,channels")
                .args(["-of", "default=noprint_wrappers=1"])
                .arg(&path)
                .output()
                .unwrap();
            let report = String::from_utf8_lossy(&probe.stdout);
            assert!(probe.status.success(), "{label}: ffprobe failed: {report}");
            assert!(report.contains("codec_name=alac"), "{label}: {report}");
            assert!(
                report.contains(&format!("sample_rate={sample_rate}")),
                "{label}: {report}"
            );
            assert!(
                report.contains(&format!("channels={channels}")),
                "{label}: {report}"
            );

            // FFmpeg's decoder outputs 24-bit ALAC as 32-bit samples shifted
            // up a byte; `s24le` takes them back down without dithering.
            let format = if bits == 16 { "s16le" } else { "s24le" };
            let decode = Command::new("ffmpeg")
                .args(["-v", "error", "-xerror", "-i"])
                .arg(&path)
                .args(["-f", format, "-"])
                .output()
                .unwrap();
            assert!(
                decode.status.success() && decode.stderr.is_empty(),
                "{label}: ffmpeg failed to decode: {}",
                String::from_utf8_lossy(&decode.stderr)
            );
            let bytes_per_sample = usize::from(bits / 8);
            let expected: Vec<u8> = pcm
                .iter()
                .flat_map(|sample| sample.to_le_bytes()[..bytes_per_sample].to_vec())
                .collect();
            assert!(
                decode.stdout == expected,
                "{label}: FFmpeg decodes differently"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
