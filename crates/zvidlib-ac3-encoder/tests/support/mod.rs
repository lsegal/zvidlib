//! What the AC-3 and E-AC-3 encoder tests share: the test signal, encoding
//! with the pure-Rust encoder, decoding with zvidlib's decoders, MP4 and
//! Matroska round trips, and FFmpeg's decode.

#![allow(dead_code)]

use std::future::Future;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use zvidlib_ac3_decoder::{AC3_PREROLL_PACKETS, SoftwareAc3Decoder, SoftwareEac3Decoder};
use zvidlib_ac3_encoder::{
    AC3_FRAME_SAMPLES, ac3_audio_encoder_factory, eac3_audio_encoder_factory,
};
use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{
    Eac3Config, Mp4Demuxer, Mp4DemuxerOptions, WebmDemuxer, WebmDemuxerOptions, WebmMuxer,
};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    AudioBuffer, AudioDecoder, AudioEncoderConfig, AudioEncoderFactory, AudioGapless,
    AudioSampleReader, AudioTrackTiming, CancellationToken, Codec, CodecProfile,
    EncodedAudioSample, EncodedSample, EncoderConfig, FrameIndex, HardwarePreference, Limits,
    SampleRange,
};

pub fn block_on<T>(future: impl Future<Output = T>) -> T {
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

/// The bitstream under test.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Format {
    Ac3,
    Eac3,
}

impl Format {
    pub fn codec(self) -> Codec {
        match self {
            Self::Ac3 => Codec::Ac3,
            Self::Eac3 => Codec::Eac3,
        }
    }

    /// The pure-Rust encoder's factory.
    pub fn factory(self) -> Box<dyn AudioEncoderFactory> {
        match self {
            Self::Ac3 => Box::new(ac3_audio_encoder_factory(HardwarePreference::Avoid)),
            Self::Eac3 => Box::new(eac3_audio_encoder_factory(HardwarePreference::Avoid)),
        }
    }

    /// zvidlib's pure-Rust decoder.
    pub fn decoder(self, channels: u16, sample_rate: u32) -> Box<dyn AudioDecoder> {
        match self {
            Self::Ac3 => {
                Box::new(SoftwareAc3Decoder::new(channels, sample_rate, Limits::default()).unwrap())
            }
            Self::Eac3 => Box::new(
                SoftwareEac3Decoder::new(channels, sample_rate, Limits::default()).unwrap(),
            ),
        }
    }

    pub fn config(
        self,
        sample_rate: u32,
        channels: u16,
        bit_rate: Option<u32>,
    ) -> AudioEncoderConfig {
        AudioEncoderConfig {
            codec: self.codec(),
            profile: match self {
                Self::Ac3 => CodecProfile::Ac3,
                Self::Eac3 => CodecProfile::Eac3,
            },
            sample_rate,
            channels,
            timescale: sample_rate,
            configuration: bit_rate
                .map(|rate| rate.to_be_bytes().to_vec())
                .unwrap_or_default(),
        }
    }
}

/// Whether channel `channel` of a `channels`-channel WAVE layout is LFE.
fn is_lfe(channels: u16, channel: u16) -> bool {
    matches!(channels, 6 | 8) && channel == 3
}

/// Interleaved test audio: per channel, a different chord of tones with a
/// little noise, then a run of sharp clicks (to switch blocks), and a
/// stretch of silence. The LFE channel of 5.1 and 7.1 gets a 60 Hz tone.
pub fn test_signal(frames: usize, channels: u16, sample_rate: u32) -> Vec<f32> {
    let mut state = 0x2545_f491_u32;
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    let rate = f64::from(sample_rate);
    for frame in 0..frames {
        let time = frame as f64 / rate;
        for channel in 0..channels {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = f64::from(state >> 8) / f64::from(1_u32 << 24) - 0.5;
            let value = if is_lfe(channels, channel) {
                0.5 * (std::f64::consts::TAU * 60.0 * time).sin()
            } else {
                let base = 220.0 * f64::from(channel + 1);
                let tone = (std::f64::consts::TAU * base * time).sin()
                    + 0.5 * (std::f64::consts::TAU * base * 2.51 * time).sin()
                    + 0.25 * (std::f64::consts::TAU * 3_100.0 * time).sin();
                let phase = frame % (sample_rate as usize);
                let section = phase * 4 / sample_rate as usize;
                match section {
                    2 if phase % 4_000 < 40 => 0.8 * (1.0 - (phase % 4_000) as f64 / 40.0),
                    2 => 0.01 * noise,
                    3 if phase % (sample_rate as usize / 4) > sample_rate as usize / 8 => 0.0,
                    _ => 0.35 * tone + 0.01 * noise,
                }
            };
            samples.push(value as f32);
        }
    }
    samples
}

pub struct Encoded {
    pub format: Format,
    pub config: EncoderConfig,
    pub frames: Vec<EncodedSample>,
    pub gapless: AudioGapless,
}

/// Encodes `pcm` in uneven chunks with the pure-Rust encoder.
pub fn encode(
    format: Format,
    pcm: &[f32],
    sample_rate: u32,
    channels: u16,
    bit_rate: Option<u32>,
) -> Encoded {
    let mut encoder = format
        .factory()
        .create(
            &format.config(sample_rate, channels, bit_rate),
            &Limits::default(),
        )
        .expect("encoder");
    let width = usize::from(channels);
    let total = pcm.len() / width;
    let mut frames = Vec::new();
    let mut position = 0;
    let mut chunk = 1_000;
    while position < total {
        let end = (position + chunk).min(total);
        let buffer = AudioBuffer::new(
            SampleRange::new(position as u64, end as u64).unwrap(),
            sample_rate,
            channels,
            pcm[position * width..end * width].to_vec(),
            &Limits::default(),
        )
        .unwrap();
        frames.extend(block_on(encoder.encode(FrameIndex(0), buffer)).expect("encode"));
        position = end;
        chunk = chunk * 7 % 4_093 + 300;
    }
    let drain = block_on(encoder.finish()).expect("finish");
    frames.extend(drain.samples);
    Encoded {
        format,
        config: encoder.config().clone(),
        frames,
        gapless: drain.gapless,
    }
}

/// Decodes packets of 1536 samples with `decoder`.
pub fn decode_packets(
    decoder: &mut dyn AudioDecoder,
    packets: impl IntoIterator<Item = Vec<u8>>,
) -> Vec<f32> {
    let mut pcm = Vec::new();
    for (index, data) in packets.into_iter().enumerate() {
        let start = index as u64 * u64::from(AC3_FRAME_SAMPLES);
        let sample = EncodedAudioSample {
            decoded_range: SampleRange::new(start, start + u64::from(AC3_FRAME_SAMPLES)).unwrap(),
            data,
        };
        let buffer = decoder
            .decode(&sample, &CancellationToken::new())
            .unwrap_or_else(|error| panic!("packet {index}: {error}"));
        pcm.extend(buffer.samples);
    }
    pcm
}

/// Decodes the frames with zvidlib's decoder and trims the encoder delay
/// and padding, so the result lines up with the input.
pub fn decode(encoded: &Encoded, sample_rate: u32, channels: u16) -> Vec<f32> {
    for (index, frame) in encoded.frames.iter().enumerate() {
        assert_eq!(frame.dts, index as i64 * i64::from(AC3_FRAME_SAMPLES));
        assert_eq!(frame.duration, AC3_FRAME_SAMPLES);
    }
    let mut decoder = encoded.format.decoder(channels, sample_rate);
    let pcm = decode_packets(
        decoder.as_mut(),
        encoded.frames.iter().map(|frame| frame.data.clone()),
    );
    let width = usize::from(channels);
    let priming = encoded.gapless.priming as usize * width;
    let padding = encoded.gapless.padding as usize * width;
    pcm[priming..pcm.len() - padding].to_vec()
}

/// The SNR in dB of each channel of `decoded` against `input`.
pub fn snr(input: &[f32], decoded: &[f32], channels: u16) -> Vec<f64> {
    assert_eq!(input.len(), decoded.len());
    let width = usize::from(channels);
    (0..width)
        .map(|channel| {
            let (mut signal, mut noise) = (0.0_f64, 0.0_f64);
            for (a, b) in input.iter().zip(decoded).skip(channel).step_by(width) {
                signal += f64::from(*a).powi(2);
                noise += f64::from(a - b).powi(2);
            }
            10.0 * (signal / noise.max(1e-20)).log10()
        })
        .collect()
}

pub fn snr_of_ours(encoded: &Encoded, input: &[f32], sample_rate: u32, channels: u16) -> Vec<f64> {
    snr(input, &decode(encoded, sample_rate, channels), channels)
}

fn track_config(encoded: &Encoded, channels: u16) -> Vec<Mp4TrackConfig> {
    vec![Mp4TrackConfig {
        encoder: encoded.config.clone(),
        format: Mp4TrackFormat::Audio { channels },
    }]
}

/// Muxes encoded frames into an MP4 and reads them back through
/// zvidlib's demuxer and decoder, trimmed by the edit list.
pub fn mp4_round_trip(encoded: &Encoded, channels: u16) -> (Vec<u8>, Vec<f32>) {
    let bytes = block_on(async {
        let mut muxer = Mp4Muxer::new(MemorySink::new(), track_config(encoded, channels), 10_000)
            .await
            .unwrap();
        for frame in &encoded.frames {
            muxer.write_sample(0, frame.clone()).await.unwrap();
        }
        muxer.set_audio_gapless(0, encoded.gapless).unwrap();
        muxer.finish().await.unwrap().into_inner()
    });
    let source = MemorySource::new(bytes.clone());
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = &movie.tracks[0];
    assert_eq!(track.codec, encoded.format.codec());
    assert_eq!(track.decoder_config, encoded.config.decoder_config);
    let packets = block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
    let timing = track.audio_timing(movie.movie_timescale).unwrap();
    (bytes, read_all(encoded, packets, timing, channels))
}

fn read_all(
    encoded: &Encoded,
    packets: Vec<EncodedAudioSample>,
    timing: AudioTrackTiming,
    channels: u16,
) -> Vec<f32> {
    let sample_rate = encoded.config.timescale;
    let mut reader = AudioSampleReader::new(
        encoded.format.decoder(channels, sample_rate),
        packets,
        sample_rate,
        channels,
        timing,
        AC3_PREROLL_PACKETS,
        Limits::default(),
    )
    .unwrap();
    let range = SampleRange::new(0, reader.presentation_length()).unwrap();
    reader
        .get_range(range, &CancellationToken::new())
        .unwrap()
        .samples
}

/// Checks the `dac3` or `dec3` a demuxer read from a track's first packet,
/// as it does for Matroska, describes the encoder's stream. An AC-3 frame
/// names its bit rate; an E-AC-3 packet's data rate is its size over its
/// duration, which for the first packet can be a kilobit a second short.
fn assert_derived_config(encoded: &Encoded, derived: &[u8]) {
    match encoded.format {
        Format::Ac3 => assert_eq!(derived, encoded.config.decoder_config),
        Format::Eac3 => {
            let derived = Eac3Config::from_dec3(derived).unwrap();
            let expected = Eac3Config::from_dec3(&encoded.config.decoder_config).unwrap();
            assert_eq!(derived.substreams, expected.substreams);
            assert!(
                derived.data_rate.abs_diff(expected.data_rate) <= 1,
                "{derived:?} {expected:?}"
            );
        }
    }
}

/// Muxes encoded frames into a Matroska file and reads them back, trimmed by
/// the track's `CodecDelay` and the last block's `DiscardPadding`.
pub fn matroska_round_trip(encoded: &Encoded, channels: u16) -> (Vec<u8>, Vec<f32>) {
    let bytes = block_on(async {
        let mut muxer = WebmMuxer::new(MemorySink::new(), track_config(encoded, channels), 10_000)
            .await
            .unwrap();
        for frame in &encoded.frames {
            muxer.write_sample(0, frame.clone()).await.unwrap();
        }
        muxer.set_audio_gapless(0, encoded.gapless).unwrap();
        muxer.finish().await.unwrap().into_inner()
    });
    let source = MemorySource::new(bytes.clone());
    let file = block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default())).unwrap();
    assert_eq!(file.doc_type, "matroska");
    let track = &file.tracks[0];
    assert_eq!(track.codec, encoded.format.codec());
    assert_derived_config(encoded, &track.decoder_config);
    let packets = block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
    let timing = file.audio_timing(track.id).unwrap();
    (bytes, read_all(encoded, packets, timing, channels))
}

/// Checks both muxers refuse the encoded `channels`-channel track as
/// `wrong_channels` channels, or with its timescale changed to 44.1 kHz.
pub fn assert_muxers_refuse_mismatched_tracks(
    encoded: &Encoded,
    channels: u16,
    wrong_channels: u16,
) {
    let mut wrong_rate = encoded.config.clone();
    wrong_rate.timescale = 44_100;
    for (config, channels) in [
        (encoded.config.clone(), wrong_channels),
        (wrong_rate, channels),
    ] {
        let tracks = || {
            vec![Mp4TrackConfig {
                encoder: config.clone(),
                format: Mp4TrackFormat::Audio { channels },
            }]
        };
        assert!(block_on(Mp4Muxer::new(MemorySink::new(), tracks(), 10)).is_err());
        assert!(block_on(WebmMuxer::new(MemorySink::new(), tracks(), 10)).is_err());
    }
}

pub fn ffmpeg_available() -> bool {
    ["ffmpeg", "ffprobe"].iter().all(|tool| {
        Command::new(tool)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    })
}

/// FFmpeg's decode of `path` as interleaved `f32`, failing on any CRC or
/// bitstream error.
pub fn ffmpeg_decode(path: &std::path::Path) -> Vec<f32> {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-err_detect",
            "crccheck+bitstream+explode",
            "-i",
        ])
        .arg(path)
        .args(["-f", "f32le", "-"])
        .output()
        .unwrap();
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "ffmpeg failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    output
        .stdout
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

/// The stream's `entries` (such as `codec_name,sample_rate`), `|`-separated.
pub fn ffprobe(path: &std::path::Path, entries: &str) -> String {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            &format!("stream={entries}"),
            "-of",
            "compact=p=0:nk=1",
        ])
        .arg(path)
        .output()
        .unwrap();
    // Some ffprobe builds print empty extra fields for container streams,
    // so only the fields that hold a value are compared.
    String::from_utf8(output.stdout)
        .unwrap()
        .trim()
        .split('|')
        .filter(|field| !field.is_empty())
        .collect::<Vec<_>>()
        .join("|")
}

/// How much of a muxed track's trim a reader may leave in place. Every
/// FFmpeg applies an MP4 edit list's start trim, but older builds such as
/// Ubuntu's keep the end padding, and apply a Matroska `CodecDelay` only to
/// Opus tracks though they honor `DiscardPadding`: on CI a 48,000-sample
/// stereo track decodes to 48,256 samples, the 256 of priming kept and the
/// 896 of padding cut.
#[derive(Clone, Copy)]
pub enum Trim {
    Mp4,
    Matroska,
}

/// Whether the stream's packets hold several E-AC-3 frames of one
/// substream, frames shorter than six blocks, which FFmpeg's parser splits
/// apart.
pub fn splits_packets(encoded: &Encoded) -> bool {
    encoded.format == Format::Eac3
        && encoded.frames.first().is_some_and(|packet| {
            zvidlib_ac3_decoder::parse_eac3_frame_header(&packet.data)
                .unwrap()
                .blocks
                < 6
        })
}

/// Checks FFmpeg's decode of a muxed track is the input with, at most, the
/// untrimmed priming ahead of it and the untrimmed padding after it, and
/// that the input's samples, found at that offset, match it within 1 dB of
/// zvidlib's own decode, which a misplaced trim would not.
pub fn assert_trimmed(
    decoded: &[f32],
    input: &[f32],
    encoded: &Encoded,
    ours: &[f64],
    trim: Trim,
    name: &str,
) {
    let width = ours.len();
    let priming = encoded.gapless.priming as usize * width;
    let padding = encoded.gapless.padding as usize * width;
    let leads: &[usize] = match trim {
        Trim::Mp4 => &[0],
        Trim::Matroska => &[0, priming],
    };
    let channels = u16::try_from(width).unwrap();
    // FFmpeg splits a packet of shorter E-AC-3 frames into its frames and
    // trims only those wholly inside the end padding, so such a track can
    // keep any tail up to the padding.
    let split = splits_packets(encoded);
    let tail_allowed = |tail: usize| tail == 0 || tail == padding || (split && tail < padding);
    let matched = leads.iter().any(|&lead| {
        let Some(tail) = decoded.len().checked_sub(lead + input.len()) else {
            return false;
        };
        tail_allowed(tail)
            && snr(input, &decoded[lead..lead + input.len()], channels)
                .iter()
                .zip(ours)
                .all(|(theirs, ours)| (theirs - ours).abs() < 1.0)
    });
    assert!(
        matched,
        "{name}: {} samples do not hold the {} input samples behind an untrimmed \
         priming of {priming} or ahead of an untrimmed padding of {padding}",
        decoded.len(),
        input.len()
    );
}

/// Checks `ffprobe` reports `probe`, the codec, sample rate, channels and
/// bit rate, for the file at `path`: the first three exactly, and the bit
/// rate within 0.5%, since FFmpeg reads an E-AC-3 stream's from its first
/// frame, which is a word longer or shorter than the mean where the bit
/// rate does not divide into whole words.
fn assert_probe(path: &std::path::Path, probe: &str, name: &str) {
    let reported = ffprobe(path, "codec_name,sample_rate,channels,bit_rate");
    let reported: Vec<&str> = reported.split('|').collect();
    let expected: Vec<&str> = probe.split('|').collect();
    assert_eq!(reported.len(), expected.len(), "{name}: {reported:?}");
    assert_eq!(reported[..3], expected[..3], "{name}");
    let rate = |field: &str| field.parse::<f64>().unwrap();
    let (reported_rate, expected_rate) = (rate(reported[3]), rate(expected[3]));
    assert!(
        (reported_rate - expected_rate).abs() <= expected_rate * 0.005,
        "{name}: {reported_rate} b/s"
    );
}

/// Writes the encoded track raw, to MP4 and to Matroska in `directory`,
/// checks `ffprobe` reports `probe` (its `codec_name`, `sample_rate`,
/// `channels` and `bit_rate`) for each, and that FFmpeg decodes each to the
/// input within 1 dB of zvidlib's own decode per channel.
pub fn assert_ffmpeg_decodes(
    directory: &std::path::Path,
    name: &str,
    encoded: &Encoded,
    input: &[f32],
    channels: u16,
    probe: &str,
) {
    let sample_rate = encoded.config.timescale;
    let extension = match encoded.format {
        Format::Ac3 => "ac3",
        Format::Eac3 => "eac3",
    };
    let raw = directory.join(format!("{name}.{extension}"));
    let stream: Vec<u8> = encoded
        .frames
        .iter()
        .flat_map(|frame| frame.data.clone())
        .collect();
    std::fs::write(&raw, stream).unwrap();
    assert_probe(&raw, probe, &format!("{name} raw"));
    // A raw stream carries no trim, so FFmpeg's output starts with the
    // encoder delay.
    let width = usize::from(channels);
    let decoded = ffmpeg_decode(&raw);
    assert_eq!(decoded.len(), encoded.frames.len() * 1536 * width);
    let trimmed = &decoded[256 * width..256 * width + input.len()];
    let theirs = snr(input, trimmed, channels);
    let ours = snr_of_ours(encoded, input, sample_rate, channels);
    for (theirs_db, ours_db) in theirs.iter().zip(&ours) {
        // FFmpeg's dither differs from ours, which matters only where the
        // signal is quiet.
        assert!(
            (theirs_db - ours_db).abs() < 1.0,
            "{name}: FFmpeg {theirs:?}, zvidlib {ours:?}"
        );
    }

    let (mp4_bytes, _) = mp4_round_trip(encoded, channels);
    let mp4 = directory.join(format!("{name}.mp4"));
    std::fs::write(&mp4, mp4_bytes).unwrap();
    assert_probe(&mp4, probe, &format!("{name}.mp4"));
    let label = format!("{name}.mp4");
    assert_trimmed(
        &ffmpeg_decode(&mp4),
        input,
        encoded,
        &ours,
        Trim::Mp4,
        &label,
    );

    let (mkv_bytes, _) = matroska_round_trip(encoded, channels);
    let mkv = directory.join(format!("{name}.mkv"));
    std::fs::write(&mkv, mkv_bytes).unwrap();
    assert_probe(&mkv, probe, &format!("{name}.mkv"));
    let label = format!("{name}.mkv");
    let decoded = ffmpeg_decode(&mkv);
    if splits_packets(encoded) {
        // FFmpeg 9.1 copies a Matroska block's skip-samples side data, the
        // track's `CodecDelay`, onto every frame its parser splits from the
        // block, so it trims the priming from each of the first packet's
        // frames. zvidlib's demuxer trims exactly; FFmpeg is only held to
        // decoding the track cleanly.
        assert!(!decoded.is_empty(), "{label}");
    } else {
        assert_trimmed(&decoded, input, encoded, &ours, Trim::Matroska, &label);
    }
}
