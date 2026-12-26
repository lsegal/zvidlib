//! zvidlib's pure-Rust AAC-LC encoder (#704), selected with
//! [`HardwarePreference::Avoid`] so these run the same encoder on every
//! target. Each test decodes the output independently: through the
//! platform's own decoder via `NativeAacDecoder` (AudioToolbox on macOS,
//! Media Foundation on Windows, Symphonia elsewhere) and through FFmpeg, and
//! holds the round trip to a sample-exact length and a quality bound.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use zvidlib::io::{MemorySink, MemorySource};
use zvidlib::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib::{
    AacSampleReader, AudioBuffer, AudioEncoderConfig, AudioEncoderFactory, CancellationToken,
    Codec, CodecImplementation, CodecProfile, CodecSupport, ErrorKind, FrameIndex,
    HardwarePreference, Limits, Mp4Demuxer, Mp4DemuxerOptions, NativeAacDecoder, SampleRange,
    TrackKind, aac_audio_encoder_factory,
};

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

fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

/// A deterministic pseudo-random sequence in [-1, 1).
struct Noise(u32);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1 << 23) as f32 - 1.0
    }
}

/// A music-like test signal: a chord of harmonic tones with a slow
/// amplitude swell, quiet noise, and a percussive click every half second,
/// each channel on its own fundamental so channel mix-ups show.
fn test_signal(sample_rate: u32, channels: u16, frames: usize) -> Vec<f32> {
    let mut noise = Noise(0x1234_5678);
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    let rate = sample_rate as f32;
    let click_every = (sample_rate / 2) as usize;
    for frame in 0..frames {
        let t = frame as f32 / rate;
        let swell = 0.6 + 0.4 * (2.0 * std::f32::consts::PI * 0.5 * t).sin();
        let since_click = frame % click_every;
        let click = if frame >= click_every {
            (-(since_click as f32) / (rate * 0.004)).exp()
        } else {
            0.0
        };
        let shared_noise = noise.next();
        for channel in 0..channels {
            let fundamental = 110.0 * (1.0 + 0.25 * f32::from(channel));
            let mut value = 0.0;
            for harmonic in 1..=6 {
                let frequency = fundamental * harmonic as f32;
                if frequency < rate / 2.0 - 1000.0 {
                    value += (2.0 * std::f32::consts::PI * frequency * t).sin() / harmonic as f32;
                }
            }
            value = value * 0.18 * swell + 0.01 * shared_noise + 0.3 * click * noise.next();
            samples.push(value);
        }
    }
    samples
}

struct Encoded {
    mp4: Vec<u8>,
    payload_bytes: usize,
    implementation: CodecSupport,
}

/// Encodes interleaved `samples` with the pure-Rust encoder in deliberately
/// uneven buffers and muxes them, with the encoder's gapless metadata, into
/// an MP4.
fn encode(sample_rate: u32, channels: u16, samples: &[f32], bit_rate: Option<u32>) -> Encoded {
    encode_with(
        HardwarePreference::Avoid,
        sample_rate,
        channels,
        samples,
        bit_rate,
    )
}

/// [`encode`] with an explicit backend preference.
fn encode_with(
    hardware: HardwarePreference,
    sample_rate: u32,
    channels: u16,
    samples: &[f32],
    bit_rate: Option<u32>,
) -> Encoded {
    let limits = Limits::default();
    let configuration = AudioEncoderConfig {
        codec: Codec::Aac,
        profile: CodecProfile::AacLowComplexity,
        sample_rate,
        channels,
        timescale: sample_rate,
        configuration: bit_rate.map_or_else(Vec::new, |rate| rate.to_be_bytes().to_vec()),
    };
    let factory = aac_audio_encoder_factory(hardware);
    let implementation = factory.capability(&configuration);
    let mut encoder = factory.create(&configuration, &limits).unwrap();

    let frames = samples.len() / usize::from(channels);
    let mut packets = Vec::new();
    let mut start = 0;
    let mut chunk = 700;
    while start < frames {
        let end = (start + chunk).min(frames);
        let range = SampleRange::new(start as u64, end as u64).unwrap();
        let buffer = AudioBuffer::new(
            range,
            sample_rate,
            channels,
            samples[start * usize::from(channels)..end * usize::from(channels)].to_vec(),
            &limits,
        )
        .unwrap();
        packets.extend(block_on(encoder.encode(FrameIndex(start as u64), buffer)).unwrap());
        start = end;
        chunk = if chunk == 700 { 1_500 } else { 700 };
    }
    let drain = block_on(encoder.finish()).unwrap();
    packets.extend(drain.samples);
    let encoded_frames = packets
        .iter()
        .map(|packet| u64::from(packet.duration))
        .sum::<u64>();
    assert_eq!(
        encoded_frames,
        u64::from(drain.gapless.priming) + frames as u64 + u64::from(drain.gapless.padding),
        "the reported priming and padding must account for exactly the emitted access units"
    );
    for (index, packet) in packets.iter().enumerate() {
        assert_eq!(packet.pts, (index * 1024) as i64);
    }
    let payload_bytes = packets.iter().map(|packet| packet.data.len()).sum();

    let mut muxer = block_on(Mp4Muxer::new(
        MemorySink::new(),
        vec![Mp4TrackConfig {
            encoder: encoder.config().clone(),
            format: Mp4TrackFormat::Audio { channels },
        }],
        packets.len(),
    ))
    .unwrap();
    for packet in packets {
        block_on(muxer.write_sample(0, packet)).unwrap();
    }
    muxer.set_audio_gapless(0, drain.gapless).unwrap();
    Encoded {
        mp4: block_on(muxer.finish()).unwrap().into_inner(),
        payload_bytes,
        implementation,
    }
}

/// Decodes an MP4's AAC track through the edit list with `NativeAacDecoder`.
fn decode_natively(mp4: Vec<u8>) -> Vec<f32> {
    try_decode_natively(mp4).expect("the platform AAC decoder accepts this configuration")
}

/// [`decode_natively`], or `None` when the platform decoder refuses the
/// configuration with `Unsupported`: Media Foundation's decoder, for one,
/// treats low-rate AAC as implicit HE-AAC and offers no 8 kHz mono output.
fn try_decode_natively(mp4: Vec<u8>) -> Option<Vec<f32>> {
    let limits = Limits::default();
    let source = MemorySource::new(mp4);
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = movie
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Audio)
        .unwrap();
    let config = track.aac_config().unwrap();
    let timing = track.audio_timing(movie.movie_timescale).unwrap();
    let encoded = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
    let decoder = match NativeAacDecoder::new(&config, limits) {
        Ok(decoder) => decoder,
        Err(error) if error.kind() == ErrorKind::Unsupported => return None,
        Err(error) => panic!("the platform AAC decoder failed to open: {error:?}"),
    };
    let mut reader = AacSampleReader::new(
        decoder,
        encoded,
        config.sample_rate,
        config.channels,
        timing,
        1,
        limits,
    )
    .unwrap();
    let length = reader.presentation_length();
    reader
        .get_range(
            SampleRange::new(0, length).unwrap(),
            &CancellationToken::new(),
        )
        .unwrap()
        .samples
        .into()
}

/// Decodes an MP4's audio with FFmpeg, which applies the edit list, to
/// interleaved `f32` samples.
fn decode_with_ffmpeg(mp4: &[u8], tag: &str) -> Vec<f32> {
    let path = std::env::temp_dir().join(format!(
        "zvidlib-software-aac-{tag}-{}.mp4",
        std::process::id()
    ));
    std::fs::write(&path, mp4).unwrap();
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-f", "f32le", "-"])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(
        output.status.success(),
        "ffmpeg could not decode the AAC track: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
        .stdout
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

/// The signal-to-noise ratio of `decoded` against `original` for one
/// channel, in dB.
fn channel_snr_db(original: &[f32], decoded: &[f32], channels: usize, channel: usize) -> f64 {
    let (mut signal, mut noise) = (0.0_f64, 0.0_f64);
    for (a, b) in original
        .iter()
        .skip(channel)
        .step_by(channels)
        .zip(decoded.iter().skip(channel).step_by(channels))
    {
        signal += f64::from(*a).powi(2);
        noise += f64::from(a - b).powi(2);
    }
    10.0 * (signal / noise.max(1e-20)).log10()
}

fn assert_round_trip(
    sample_rate: u32,
    channels: u16,
    bit_rate: Option<u32>,
    decoded: &[f32],
    original: &[f32],
    minimum_snr_db: f64,
    decoder: &str,
) {
    assert_eq!(
        decoded.len(),
        original.len(),
        "{decoder} must decode exactly the encoded samples ({sample_rate} Hz, {channels} channels)"
    );
    for channel in 0..usize::from(channels) {
        let snr = channel_snr_db(original, decoded, usize::from(channels), channel);
        eprintln!(
            "{decoder}: {sample_rate} Hz, {channels} ch, {bit_rate:?} b/s, channel {channel}: \
             SNR {snr:.1} dB"
        );
        assert!(
            snr >= minimum_snr_db,
            "{decoder} channel {channel} SNR {snr:.1} dB is below {minimum_snr_db} dB \
             ({sample_rate} Hz, {channels} channels, {bit_rate:?} b/s)"
        );
    }
}

#[test]
fn avoid_selects_the_software_encoder() {
    let encoded = encode(48_000, 2, &test_signal(48_000, 2, 4_800), None);
    assert_eq!(
        encoded.implementation,
        CodecSupport::Supported {
            implementation: CodecImplementation::Software
        }
    );
}

#[test]
fn software_aac_round_trips_through_the_platform_decoder() {
    for (sample_rate, channels, bit_rate, minimum_snr_db) in [
        (48_000, 2, Some(128_000), 17.0),
        (44_100, 1, Some(96_000), 19.0),
        (48_000, 2, None, 17.0),
        (44_100, 2, Some(64_000), 13.0),
    ] {
        let frames = sample_rate as usize * 2 + 333;
        let original = test_signal(sample_rate, channels, frames);
        let encoded = encode(sample_rate, channels, &original, bit_rate);
        let decoded = decode_natively(encoded.mp4);
        assert_round_trip(
            sample_rate,
            channels,
            bit_rate,
            &decoded,
            &original,
            minimum_snr_db,
            "NativeAacDecoder",
        );
    }
}

#[test]
fn software_aac_decodes_with_ffmpeg_from_mono_through_5_1() {
    if !tool_available("ffmpeg") {
        eprintln!("skipping the FFmpeg decode because ffmpeg is unavailable");
        return;
    }
    for (channels, bit_rate) in [
        (1, Some(64_000)),
        (2, Some(128_000)),
        (3, None),
        (4, None),
        (5, None),
        (6, Some(320_000)),
    ] {
        let sample_rate = 48_000;
        let frames = 48_000 + 777;
        let original = test_signal(sample_rate, channels, frames);
        let encoded = encode(sample_rate, channels, &original, bit_rate);
        let mut decoded = decode_with_ffmpeg(&encoded.mp4, &format!("{channels}ch"));
        // FFmpeg trims the priming the edit list declares, so the decoded
        // audio starts on the first input sample. Older FFmpeg releases (such
        // as Ubuntu's) ignore where the edit ends and keep the last frame's
        // padding, so up to one frame past the input is allowed and dropped;
        // the `NativeAacDecoder` tests hold the length to the exact sample.
        let channel_count = usize::from(channels);
        assert!(
            decoded.len() >= original.len()
                && decoded.len() - original.len() < 1024 * channel_count,
            "FFmpeg decoded {} samples for {} encoded ({channels} channels)",
            decoded.len(),
            original.len()
        );
        decoded.truncate(original.len());
        // The LFE channel is coded only below 200 Hz, and this signal's
        // channel 3 (192.5 Hz and its harmonics, plus noise) mostly lies
        // above that, so its bound only shows the low end arrived in the
        // right channel.
        let lfe = channels == 6;
        for channel in 0..usize::from(channels) {
            let snr = channel_snr_db(&original, &decoded, usize::from(channels), channel);
            eprintln!("ffmpeg: {channels} ch, channel {channel}: SNR {snr:.1} dB");
            let minimum = if lfe && channel == 3 { 3.0 } else { 17.0 };
            assert!(
                snr >= minimum,
                "ffmpeg channel {channel} of {channels} SNR {snr:.1} dB is below {minimum} dB"
            );
        }
    }
}

#[test]
fn software_aac_round_trips_at_every_sampling_rate_family() {
    for sample_rate in [8_000, 16_000, 22_050, 32_000, 64_000] {
        let frames = sample_rate as usize + 100;
        let original = test_signal(sample_rate, 1, frames);
        let encoded = encode(sample_rate, 1, &original, None);
        let (decoded, decoder) = match try_decode_natively(encoded.mp4.clone()) {
            Some(decoded) => (decoded, "NativeAacDecoder"),
            None if tool_available("ffmpeg") => {
                let mut decoded = decode_with_ffmpeg(&encoded.mp4, &format!("{sample_rate}hz"));
                // Older FFmpeg keeps the last frame's padding; see
                // `software_aac_decodes_with_ffmpeg_from_mono_through_5_1`.
                assert!(decoded.len() >= original.len() && decoded.len() - original.len() < 1024);
                decoded.truncate(original.len());
                (decoded, "ffmpeg")
            }
            None => {
                eprintln!("skipping {sample_rate} Hz: the platform decoder refuses it");
                continue;
            }
        };
        assert_round_trip(sample_rate, 1, None, &decoded, &original, 15.0, decoder);
    }
}

#[test]
fn software_aac_holds_its_average_bit_rate() {
    // White noise is the hardest case for the rate loop: every band wants
    // bits.
    let sample_rate = 48_000;
    let mut noise = Noise(42);
    let frames = sample_rate as usize * 3;
    let samples: Vec<f32> = (0..frames * 2).map(|_| noise.next() * 0.5).collect();
    for bit_rate in [64_000_u32, 128_000, 192_000] {
        let encoded = encode(sample_rate, 2, &samples, Some(bit_rate));
        let seconds = frames as f64 / f64::from(sample_rate);
        let actual = encoded.payload_bytes as f64 * 8.0 / seconds;
        eprintln!("requested {bit_rate} b/s, got {actual:.0} b/s");
        assert!(
            actual <= f64::from(bit_rate) * 1.05 && actual >= f64::from(bit_rate) * 0.85,
            "requested {bit_rate} b/s, got {actual:.0} b/s"
        );
    }
}

#[test]
fn software_aac_keeps_an_impulse_in_place() {
    let sample_rate = 48_000;
    let frames = 96_000;
    let mut samples = vec![0.0_f32; frames * 2];
    samples[48_000 * 2] = 0.9;
    samples[48_000 * 2 + 1] = 0.9;
    let encoded = encode(sample_rate, 2, &samples, None);
    let decoded = decode_natively(encoded.mp4);
    assert_eq!(decoded.len(), samples.len());
    let loudest = decoded
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(index, _)| index / 2)
        .unwrap();
    assert!(
        loudest.abs_diff(48_000) <= 16,
        "the impulse at frame 48000 decoded at frame {loudest}"
    );
}

/// Where the platform has its own AAC encoder, the pure-Rust encoder's
/// quality at the same bit rate stays within a few dB of it.
#[test]
fn software_aac_quality_is_close_to_the_platform_encoder() {
    let sample_rate = 48_000;
    let frames = sample_rate as usize * 2;
    let original = test_signal(sample_rate, 2, frames);
    let configuration = AudioEncoderConfig {
        codec: Codec::Aac,
        profile: CodecProfile::AacLowComplexity,
        sample_rate,
        channels: 2,
        timescale: sample_rate,
        configuration: 128_000_u32.to_be_bytes().to_vec(),
    };
    if !aac_audio_encoder_factory(HardwarePreference::Require)
        .capability(&configuration)
        .is_supported()
    {
        eprintln!("skipping the comparison because this target has no platform AAC encoder");
        return;
    }
    let snr = |hardware| {
        let encoded = encode_with(hardware, sample_rate, 2, &original, Some(128_000));
        let decoded = decode_natively(encoded.mp4);
        (0..2)
            .map(|channel| channel_snr_db(&original, &decoded, 2, channel))
            .sum::<f64>()
            / 2.0
    };
    let software = snr(HardwarePreference::Avoid);
    let platform = snr(HardwarePreference::Require);
    eprintln!("128 kb/s stereo SNR: software {software:.1} dB, platform {platform:.1} dB");
    assert!(
        software >= platform - 5.0,
        "the software encoder's {software:.1} dB trails the platform's {platform:.1} dB by more \
         than 5 dB"
    );
}
