//! The native MP3 encoder (issue #1001): encode, mux into MP4, Matroska or a
//! raw `.mp3` stream, demux and decode. zvidlib's demuxers and decoder trim
//! MP4 and Matroska tracks to exactly the samples encoded, aligned to the
//! sample, and FFmpeg (where it is installed) decodes all three containers
//! to the same length, the raw stream trimmed by its LAME tag.

#![cfg(not(target_arch = "wasm32"))]

mod audio_support;

use std::process::{Command, Stdio};

use audio_support::block_on;
use zvidlib::io::{MemorySink, MemorySource};
use zvidlib::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib::{
    AudioBuffer, AudioEncoderConfig, AudioEncoderFactory, AudioGapless, AudioSampleReader,
    CancellationToken, Codec, CodecProfile, EncodedSample, EncoderConfig, FrameIndex, Limits,
    MP3_CODEC_DELAY, Mp3Muxer, Mp3RateControl, NativeMp3Decoder, SampleRange, WebmMuxer,
    mp3_audio_encoder_factory, native_mp3_audio_encoder_factory,
};

fn config(sample_rate: u32, channels: u16, kbps: Option<u32>) -> AudioEncoderConfig {
    AudioEncoderConfig {
        codec: Codec::Mp3,
        profile: CodecProfile::Mp3,
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration: kbps.map_or_else(Vec::new, |kbps| (kbps * 1000).to_be_bytes().to_vec()),
    }
}

/// Chords that move between the channels over a steady 2.5 kHz tone, which
/// shows a decode a sample off, with a click every quarter second.
fn test_signal(frames: usize, channels: u16, sample_rate: u32) -> Vec<f32> {
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    for frame in 0..frames {
        let time = frame as f64 / f64::from(sample_rate);
        for channel in 0..channels {
            let pan = if channel == 0 {
                time * 2.0
            } else {
                1.0 - time * 2.0
            }
            .rem_euclid(1.0);
            let chord = [220.0, 277.2, 329.6]
                .iter()
                .map(|frequency| (std::f64::consts::TAU * frequency * time).sin())
                .sum::<f64>()
                * 0.15
                * (0.5 + pan)
                + 0.1 * (std::f64::consts::TAU * 2_500.0 * time).sin();
            let click = if frame % (sample_rate as usize / 4) < 8 {
                0.4
            } else {
                0.0
            };
            samples.push((chord + click) as f32);
        }
    }
    samples
}

fn encode(
    factory: &impl AudioEncoderFactory,
    configuration: &AudioEncoderConfig,
    pcm: &[f32],
) -> (EncoderConfig, Vec<EncodedSample>, AudioGapless) {
    let mut encoder = factory.create(configuration, &Limits::default()).unwrap();
    let channels = usize::from(configuration.channels);
    let mut samples = Vec::new();
    let gapless = block_on(async {
        let mut start = 0_u64;
        for (index, chunk) in pcm.chunks(1_000 * channels).enumerate() {
            let frames = (chunk.len() / channels) as u64;
            let buffer = AudioBuffer::new(
                SampleRange::new(start, start + frames).unwrap(),
                configuration.sample_rate,
                configuration.channels,
                chunk.to_vec(),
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
        samples.extend(drain.samples);
        drain.gapless
    });
    (encoder.config().clone(), samples, gapless)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Container {
    Mp4,
    Matroska,
    Raw,
}

impl Container {
    fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "m4a",
            Self::Matroska => "mkv",
            Self::Raw => "mp3",
        }
    }
}

fn mux(
    container: Container,
    config: EncoderConfig,
    channels: u16,
    samples: Vec<EncodedSample>,
    gapless: AudioGapless,
) -> Vec<u8> {
    let track = Mp4TrackConfig {
        encoder: config,
        format: Mp4TrackFormat::Audio { channels },
    };
    block_on(async {
        match container {
            Container::Mp4 => {
                let mut muxer = Mp4Muxer::new(MemorySink::new(), vec![track], 100_000)
                    .await
                    .unwrap();
                for sample in samples {
                    muxer.write_sample(0, sample).await.unwrap();
                }
                muxer.set_audio_gapless(0, gapless).unwrap();
                muxer.finish().await.unwrap().into_inner()
            }
            Container::Matroska => {
                let mut muxer = WebmMuxer::new(MemorySink::new(), vec![track], 100_000)
                    .await
                    .unwrap();
                for sample in samples {
                    muxer.write_sample(0, sample).await.unwrap();
                }
                muxer.set_audio_gapless(0, gapless).unwrap();
                muxer.finish().await.unwrap().into_inner()
            }
            Container::Raw => {
                let mut muxer = Mp3Muxer::new(MemorySink::new()).await.unwrap();
                for sample in samples {
                    muxer.write_sample(sample).await.unwrap();
                }
                muxer.set_audio_gapless(gapless).unwrap();
                muxer.finish().await.unwrap().into_inner()
            }
        }
    })
}

/// Demuxes an MP4 or Matroska file and decodes its trimmed presentation.
fn decode(container: Container, bytes: Vec<u8>) -> Vec<f32> {
    let name = format!("encoded.{}", container.extension());
    let (track, timing) = audio_support::open(&name, &bytes).unwrap();
    assert_eq!(track.codec, Codec::Mp3);
    let packets =
        block_on(track.to_encoded_audio_samples(&MemorySource::new(bytes), &Limits::default()))
            .unwrap();
    let sample_rate = track.audio_sample_rate().unwrap();
    let channels = track.channels.unwrap();
    let mut reader = AudioSampleReader::new(
        NativeMp3Decoder::for_track(&track, Limits::default()).unwrap(),
        packets,
        sample_rate,
        channels,
        timing,
        track.mp3_preroll_packets(),
        Limits::default(),
    )
    .unwrap();
    let range = SampleRange::new(0, reader.presentation_length()).unwrap();
    reader
        .get_range(range, &CancellationToken::new())
        .unwrap()
        .samples
}

/// SNR in dB of `decoded` against `reference`'s channel `channel`, with
/// `decoded` read `shift` frames later.
fn snr(reference: &[f32], decoded: &[f32], channels: usize, channel: usize, shift: isize) -> f64 {
    let frames = reference.len() / channels;
    let (mut signal, mut noise) = (0.0, 0.0);
    for frame in 100..frames - 100 {
        let expected = f64::from(reference[frame * channels + channel]);
        let index = (frame as isize + shift) as usize * channels + channel;
        signal += expected * expected;
        noise += (f64::from(decoded[index]) - expected).powi(2);
    }
    10.0 * (signal / noise).log10()
}

/// The shift from -3 to 3 frames that matches `decoded` best to
/// `reference`: 0 when the decode is aligned to the sample.
fn best_shift(reference: &[f32], decoded: &[f32], channels: usize, channel: usize) -> isize {
    (-3..=3)
        .max_by(|&a, &b| {
            snr(reference, decoded, channels, channel, a)
                .total_cmp(&snr(reference, decoded, channels, channel, b))
        })
        .unwrap()
}

const FORMATS: [(u32, u16, u32); 6] = [
    (44_100, 2, 192),
    (48_000, 1, 96),
    (32_000, 2, 128),
    (24_000, 2, 64),
    (22_050, 1, 40),
    (16_000, 2, 48),
];

#[test]
fn mp4_and_matroska_round_trips_trim_to_the_samples_encoded() {
    for (sample_rate, channels, kbps) in FORMATS {
        let pcm = test_signal(sample_rate as usize, channels, sample_rate);
        let (config, samples, gapless) = encode(
            &native_mp3_audio_encoder_factory(),
            &config(sample_rate, channels, Some(kbps)),
            &pcm,
        );
        assert_eq!(gapless.priming, MP3_CODEC_DELAY);
        for container in [Container::Mp4, Container::Matroska] {
            let label = format!("{container:?} {sample_rate} Hz x{channels}");
            let bytes = mux(
                container,
                config.clone(),
                channels,
                samples.clone(),
                gapless,
            );
            let decoded = decode(container, bytes);
            assert_eq!(decoded.len(), pcm.len(), "{label}");
            for channel in 0..usize::from(channels) {
                let aligned = snr(&pcm, &decoded, usize::from(channels), channel, 0);
                assert!(aligned > 10.0, "{label}: {aligned} dB");
                assert_eq!(
                    best_shift(&pcm, &decoded, usize::from(channels), channel),
                    0,
                    "{label}"
                );
            }
        }
    }
}

#[test]
fn variable_bit_rate_streams_mux_and_trim_too() {
    let pcm = test_signal(44_100, 2, 44_100);
    let factory = mp3_audio_encoder_factory(Mp3RateControl::Variable { quality: 2 });
    let (config, samples, gapless) = encode(&factory, &config(44_100, 2, None), &pcm);
    let sizes: std::collections::BTreeSet<usize> =
        samples.iter().map(|sample| sample.data.len()).collect();
    assert!(sizes.len() > 2, "{sizes:?}");
    for container in [Container::Mp4, Container::Matroska] {
        let decoded = decode(
            container,
            mux(container, config.clone(), 2, samples.clone(), gapless),
        );
        assert_eq!(decoded.len(), pcm.len());
        assert!(snr(&pcm, &decoded, 2, 0, 0) > 15.0);
    }
    // The raw stream starts with a Xing frame whose LAME tag holds the
    // encoder's delay and padding.
    let raw = mux(Container::Raw, config, 2, samples, gapless);
    let info = zvidlib::mp3::Mp3InfoFrame::parse(&raw).unwrap();
    assert_eq!(info.encoder_delay, 576);
    assert_eq!(info.padding(), gapless.padding);
    assert_eq!(&raw[36..40], b"Xing");
}

#[test]
fn the_muxers_refuse_an_mp3_track_they_cannot_describe() {
    let (config, _, _) = encode(
        &native_mp3_audio_encoder_factory(),
        &config(44_100, 2, None),
        &[0.0; 2],
    );
    let refuses = |encoder: EncoderConfig, channels: u16| {
        let track = Mp4TrackConfig {
            encoder,
            format: Mp4TrackFormat::Audio { channels },
        };
        let mp4 = block_on(Mp4Muxer::new(MemorySink::new(), vec![track.clone()], 10)).is_err();
        let webm = block_on(WebmMuxer::new(MemorySink::new(), vec![track], 10)).is_err();
        (mp4, webm)
    };
    assert_eq!(refuses(config.clone(), 2), (false, false));
    assert_eq!(refuses(config.clone(), 3), (true, true));
    // An MPEG-1 esds for an MPEG-2 rate.
    let mut wrong_rate = config.clone();
    wrong_rate.timescale = 22_050;
    assert!(refuses(wrong_rate, 2).0);
    let mut unknown = config.clone();
    unknown.timescale = 11_025;
    assert_eq!(refuses(unknown, 2), (true, true));
    // An esds naming MPEG-4 audio (AAC) in place of MPEG-1 audio.
    let mut aac = config;
    assert_eq!(aac.decoder_config[19], 0x6b);
    aac.decoder_config[19] = 0x40;
    assert!(refuses(aac, 2).0);
    // Matroska's CodecDelay is the encoder's delay, so no other priming fits.
    let (encoder, samples, gapless) = encode(
        &native_mp3_audio_encoder_factory(),
        &self::config(44_100, 2, None),
        &[0.1; 20_000],
    );
    let track = Mp4TrackConfig {
        encoder,
        format: Mp4TrackFormat::Audio { channels: 2 },
    };
    let mut muxer = block_on(WebmMuxer::new(MemorySink::new(), vec![track], 100)).unwrap();
    for sample in samples {
        block_on(muxer.write_sample(0, sample)).unwrap();
    }
    let wrong = AudioGapless {
        priming: gapless.priming + 1,
        ..gapless
    };
    assert!(muxer.set_audio_gapless(0, wrong).is_err());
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
fn ffmpeg_decodes_every_container_to_the_samples_encoded() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg round trip because ffmpeg is unavailable");
        return;
    }
    let dir = std::env::temp_dir().join(format!("zvidlib-1001-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let variable = mp3_audio_encoder_factory(Mp3RateControl::Variable { quality: 4 });
    for (sample_rate, channels, kbps) in FORMATS {
        let pcm = test_signal(sample_rate as usize / 2, channels, sample_rate);
        for vbr in [false, true] {
            let (config, samples, gapless) = if vbr {
                encode(&variable, &config(sample_rate, channels, None), &pcm)
            } else {
                encode(
                    &native_mp3_audio_encoder_factory(),
                    &config(sample_rate, channels, Some(kbps)),
                    &pcm,
                )
            };
            for container in [Container::Mp4, Container::Matroska, Container::Raw] {
                let label = format!("{container:?} {sample_rate} Hz x{channels} vbr={vbr}");
                let path = dir.join(format!(
                    "mp3-{sample_rate}-{channels}-{vbr}.{}",
                    container.extension()
                ));
                std::fs::write(
                    &path,
                    mux(
                        container,
                        config.clone(),
                        channels,
                        samples.clone(),
                        gapless,
                    ),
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
                assert!(probe.status.success(), "{label}: {report}");
                assert!(report.contains("codec_name=mp3"), "{label}: {report}");
                assert!(
                    report.contains(&format!("sample_rate={sample_rate}")),
                    "{label}: {report}"
                );
                assert!(
                    report.contains(&format!("channels={channels}")),
                    "{label}: {report}"
                );
                let decode = Command::new("ffmpeg")
                    .args([
                        "-v",
                        "error",
                        "-xerror",
                        "-err_detect",
                        "crccheck+bitstream+buffer",
                        "-i",
                    ])
                    .arg(&path)
                    .args(["-f", "f32le", "-c:a", "pcm_f32le", "-"])
                    .output()
                    .unwrap();
                assert!(
                    decode.status.success() && decode.stderr.is_empty(),
                    "{label}: {}",
                    String::from_utf8_lossy(&decode.stderr)
                );
                let decoded: Vec<f32> = decode
                    .stdout
                    .chunks_exact(4)
                    .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                    .collect();
                // Some FFmpeg builds (Ubuntu's) leave less than a frame of
                // the trim in place: an MP4 edit list's end padding, or a
                // Matroska MP3 track's CodecDelay priming, which they apply
                // only to Opus. Find where the samples encoded start within
                // that slack: at the very start or the very end of it.
                let count = usize::from(channels);
                assert!(
                    decoded.len() >= pcm.len() && decoded.len() - pcm.len() < 1152 * count,
                    "{label}: {} decoded samples for {}",
                    decoded.len(),
                    pcm.len()
                );
                let slack = (decoded.len() - pcm.len()) / count;
                let offset = (0..=slack)
                    .max_by(|&a, &b| {
                        let at = |offset: usize| snr(&pcm, &decoded[offset * count..], count, 0, 0);
                        at(a).total_cmp(&at(b))
                    })
                    .unwrap();
                assert!(
                    offset == 0 || offset == slack,
                    "{label}: starts {offset} of {slack} in"
                );
                let decoded = &decoded[offset * count..offset * count + pcm.len()];
                let aligned = snr(&pcm, decoded, usize::from(channels), 0, 0);
                assert!(aligned > 10.0, "{label}: {aligned} dB");
                assert_eq!(
                    best_shift(&pcm, decoded, usize::from(channels), 0),
                    0,
                    "{label}"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
