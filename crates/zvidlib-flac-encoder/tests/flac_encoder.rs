//! The native FLAC encoder through `Mp4Muxer`: encode, mux, demux and decode
//! round trips are bit-exact, the `fLaC` sample entry carries the stream's
//! bit depth, and FFmpeg decodes the file to the same samples (where FFmpeg
//! is installed).

use std::future::Future;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    AudioBuffer, AudioEncoderConfig, AudioEncoderFactory, AudioSampleReader, CancellationToken,
    Codec, CodecProfile, CodecSupport, FrameIndex, Limits, SampleRange,
};
use zvidlib_flac_decoder::{FLAC_PREROLL_PACKETS, FlacConfig, NativeFlacDecoder};
use zvidlib_flac_encoder::native_flac_audio_encoder_factory;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    loop {
        match Pin::new(&mut future).poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn config(sample_rate: u32, channels: u16, configuration: Vec<u8>) -> AudioEncoderConfig {
    AudioEncoderConfig {
        codec: Codec::Flac,
        profile: CodecProfile::Flac,
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration,
    }
}

/// Interleaved integer PCM at `bits` bits: a tone per channel with a little
/// noise, a stretch of full-scale square wave that clips at both rails, and
/// a run of silence.
fn test_signal(frames: usize, channels: u16, bits: u8, sample_rate: u32) -> Vec<i32> {
    let largest = (1i64 << (bits - 1)) - 1;
    let mut state = 0x2545_f491_u32;
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    for frame in 0..frames {
        for channel in 0..channels {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = f64::from(state >> 8) / f64::from(1u32 << 24) - 0.5;
            let time = frame as f64 / f64::from(sample_rate);
            let tone = (std::f64::consts::TAU * 220.0 * f64::from(channel + 1) * time).sin();
            let value = match frame % 20_000 {
                5_000..6_000 if frame % 40 < 20 => largest,
                5_000..6_000 => -largest - 1,
                9_000..10_000 => 0,
                _ => ((0.7 * tone + 0.02 * noise) * largest as f64) as i64,
            };
            samples.push(value as i32);
        }
    }
    samples
}

/// Encodes `pcm` in uneven chunks and muxes it into an MP4.
fn encode_to_mp4(pcm: &[i32], sample_rate: u32, channels: u16, bits: u8) -> Vec<u8> {
    let factory = native_flac_audio_encoder_factory();
    let mut encoder = factory
        .create(
            &config(sample_rate, channels, vec![bits]),
            &Limits::default(),
        )
        .unwrap();
    let scale = f64::from(1u32 << (bits - 1));
    block_on(async {
        let mut muxer = Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: encoder.config().clone(),
                format: Mp4TrackFormat::Audio { channels },
            }],
            1_000,
        )
        .await
        .unwrap();
        let mut start = 0u64;
        // Chunks that do not divide the block size exercise the buffering.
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
            for sample in encoder
                .encode(FrameIndex(index as u64), buffer)
                .await
                .unwrap()
            {
                muxer.write_sample(0, sample).await.unwrap();
            }
        }
        let drain = encoder.finish().await.unwrap();
        assert_eq!((drain.gapless.priming, drain.gapless.padding), (0, 0));
        for sample in drain.samples {
            muxer.write_sample(0, sample).await.unwrap();
        }
        muxer.finish().await.unwrap().into_inner()
    })
}

/// Demuxes and decodes an MP4's FLAC track back to integer PCM at `bits`.
fn decode_mp4(bytes: Vec<u8>, bits: u8) -> (Vec<i32>, FlacConfig) {
    let source = MemorySource::new(bytes);
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = &movie.tracks[0];
    assert_eq!(track.codec, Codec::Flac);
    let flac = FlacConfig::from_dfla(&track.decoder_config).unwrap();
    let packets = block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
    let timing = track.audio_timing(movie.movie_timescale).unwrap();
    let mut reader = AudioSampleReader::new(
        NativeFlacDecoder::new(&flac, Limits::default()).unwrap(),
        packets,
        flac.sample_rate,
        u16::from(flac.channels),
        timing,
        FLAC_PREROLL_PACKETS,
        Limits::default(),
    )
    .unwrap();
    let range = SampleRange::new(0, reader.presentation_length()).unwrap();
    let decoded = reader.get_range(range, &CancellationToken::new()).unwrap();
    let scale = f64::from(1u32 << (bits - 1));
    let pcm = decoded
        .samples
        .iter()
        .map(|&sample| (f64::from(sample) * scale).round() as i32)
        .collect();
    (pcm, flac)
}

fn assert_round_trips(sample_rate: u32, channels: u16, bits: u8) {
    let pcm = test_signal(30_001, channels, bits, sample_rate);
    let bytes = encode_to_mp4(&pcm, sample_rate, channels, bits);
    let raw_bytes = pcm.len() * usize::from(bits / 8);
    assert!(
        bytes.len() < raw_bytes * 3 / 4,
        "{sample_rate} Hz {channels}ch {bits}-bit: {} bytes for {raw_bytes} of PCM",
        bytes.len()
    );
    let (decoded, flac) = decode_mp4(bytes, bits);
    assert_eq!(
        (flac.sample_rate, flac.channels, flac.bits_per_sample),
        (sample_rate, channels as u8, bits)
    );
    assert_eq!(decoded.len(), pcm.len());
    let first_difference = decoded.iter().zip(&pcm).position(|(a, b)| a != b);
    assert_eq!(
        first_difference, None,
        "{sample_rate} Hz {channels}ch {bits}-bit decodes differently"
    );
}

#[test]
fn sixteen_bit_stereo_round_trips_bit_exactly() {
    assert_round_trips(44_100, 2, 16);
}

#[test]
fn twenty_four_bit_multichannel_round_trips_bit_exactly() {
    assert_round_trips(48_000, 6, 24);
    assert_round_trips(22_050, 8, 16);
}

#[test]
fn rates_above_the_sample_entry_field_round_trip_bit_exactly() {
    assert_round_trips(96_000, 1, 24);
}

/// The `fLaC` audio sample entry's `samplesize` and `samplerate` fields.
fn sample_entry_fields(bytes: &[u8]) -> (u16, u32) {
    let at = bytes
        .windows(4)
        .position(|window| window == b"fLaC")
        .expect("an fLaC sample entry");
    // After the fourcc: six reserved bytes, the data reference index, eight
    // reserved bytes, the channel count, then the sample size and, after four
    // more bytes, the 16.16 sample rate.
    let entry = &bytes[at + 4..];
    let size = u16::from_be_bytes([entry[18], entry[19]]);
    let rate = u32::from_be_bytes(entry[24..28].try_into().unwrap());
    assert_eq!(&entry[28 + 4..28 + 8], b"dfLa");
    (size, rate)
}

#[test]
fn the_sample_entry_records_the_bit_depth_and_rate() {
    let pcm = test_signal(5_000, 2, 24, 48_000);
    assert_eq!(
        sample_entry_fields(&encode_to_mp4(&pcm, 48_000, 2, 24)),
        (24, 48_000 << 16)
    );
    let pcm = test_signal(5_000, 1, 16, 96_000);
    assert_eq!(
        sample_entry_fields(&encode_to_mp4(&pcm, 96_000, 1, 16)),
        (16, 0)
    );
}

#[test]
fn the_factory_reports_what_it_encodes() {
    let factory = native_flac_audio_encoder_factory();
    let supported = |support: CodecSupport| support.is_supported();
    assert!(supported(factory.capability(&config(
        44_100,
        2,
        Vec::new()
    ))));
    assert!(supported(factory.capability(&config(192_000, 8, vec![24]))));
    let invalid = |configuration: AudioEncoderConfig| {
        matches!(
            factory.capability(&configuration),
            CodecSupport::InvalidConfiguration { .. }
        )
    };
    assert!(invalid(config(44_100, 2, vec![20])));
    assert!(invalid(config(44_100, 2, vec![0, 0, 0, 1])));
    assert!(invalid(config(44_100, 9, Vec::new())));
    assert!(invalid(AudioEncoderConfig {
        timescale: 1_000,
        ..config(44_100, 2, Vec::new())
    }));
    assert_eq!(
        factory.capability(&AudioEncoderConfig {
            codec: Codec::Opus,
            ..config(48_000, 2, Vec::new())
        }),
        CodecSupport::UnsupportedCodec
    );
    assert_eq!(
        factory.capability(&AudioEncoderConfig {
            profile: CodecProfile::Opus,
            ..config(48_000, 2, Vec::new())
        }),
        CodecSupport::UnsupportedProfile
    );
    assert!(
        factory
            .create(&config(44_100, 2, vec![8]), &Limits::default())
            .is_err()
    );
}

#[test]
fn input_beyond_full_scale_clamps_to_the_bit_depth() {
    let factory = native_flac_audio_encoder_factory();
    let mut encoder = factory
        .create(&config(8_000, 1, Vec::new()), &Limits::default())
        .unwrap();
    let samples = vec![2.0, -2.0, f32::NAN, 0.5];
    let buffer = AudioBuffer::new(
        SampleRange::new(0, 4).unwrap(),
        8_000,
        1,
        samples,
        &Limits::default(),
    )
    .unwrap();
    let config = encoder.config().clone();
    let frames = block_on(async {
        assert!(
            encoder
                .encode(FrameIndex(0), buffer)
                .await
                .unwrap()
                .is_empty()
        );
        encoder.finish().await.unwrap().samples
    });
    assert_eq!(frames.len(), 1);
    assert_eq!((frames[0].dts, frames[0].duration), (0, 4));
    let bytes = block_on(async {
        let mut muxer = Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: config,
                format: Mp4TrackFormat::Audio { channels: 1 },
            }],
            1_000,
        )
        .await
        .unwrap();
        muxer.write_sample(0, frames[0].clone()).await.unwrap();
        muxer.finish().await.unwrap().into_inner()
    });
    assert_eq!(decode_mp4(bytes, 16).0, [32_767, -32_768, 0, 16_384]);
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
fn ffmpeg_decodes_flac_mp4s_written_by_zvidlib_to_the_same_samples() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg round trip because ffmpeg is unavailable");
        return;
    }
    let dir = std::env::temp_dir().join(format!("zvidlib-776-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (sample_rate, channels, bits) in [(44_100, 2, 16u8), (48_000, 6, 24), (96_000, 1, 24)] {
        let pcm = test_signal(20_000, channels, bits, sample_rate);
        let path = dir.join(format!("flac-{sample_rate}-{channels}-{bits}.mp4"));
        std::fs::write(&path, encode_to_mp4(&pcm, sample_rate, channels, bits)).unwrap();

        let probe = Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "a:0", "-show_entries"])
            .arg("stream=codec_name,sample_rate,channels")
            .args(["-of", "default=noprint_wrappers=1"])
            .arg(&path)
            .output()
            .unwrap();
        let report = String::from_utf8_lossy(&probe.stdout);
        assert!(probe.status.success(), "ffprobe failed: {report}");
        assert!(report.contains("codec_name=flac"), "{report}");
        assert!(
            report.contains(&format!("sample_rate={sample_rate}")),
            "{report}"
        );
        assert!(report.contains(&format!("channels={channels}")), "{report}");

        let format = if bits == 16 { "s16le" } else { "s24le" };
        let decode = Command::new("ffmpeg")
            .args(["-v", "error", "-xerror", "-i"])
            .arg(&path)
            .args(["-f", format, "-"])
            .output()
            .unwrap();
        assert!(
            decode.status.success() && decode.stderr.is_empty(),
            "ffmpeg failed to decode: {}",
            String::from_utf8_lossy(&decode.stderr)
        );
        let bytes_per_sample = usize::from(bits / 8);
        let expected: Vec<u8> = pcm
            .iter()
            .flat_map(|sample| sample.to_le_bytes()[..bytes_per_sample].to_vec())
            .collect();
        assert!(
            decode.stdout == expected,
            "FFmpeg decodes {sample_rate} Hz {channels}ch {bits}-bit differently"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_muxer_refuses_a_flac_track_that_disagrees_with_its_streaminfo() {
    let encoder = native_flac_audio_encoder_factory()
        .create(&config(44_100, 2, Vec::new()), &Limits::default())
        .unwrap();
    let open = |timescale: u32, channels: u16| {
        let mut config = encoder.config().clone();
        config.timescale = timescale;
        block_on(Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: config,
                format: Mp4TrackFormat::Audio { channels },
            }],
            1_000,
        ))
        .map(|_| ())
    };
    assert!(open(44_100, 2).is_ok());
    assert!(open(48_000, 2).is_err());
    assert!(open(44_100, 1).is_err());
}
