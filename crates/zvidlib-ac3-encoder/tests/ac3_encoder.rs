//! The AC-3 encoder end to end: zvidlib's decoder and FFmpeg decode every
//! frame it writes, CRCs included, to audio within a stated SNR of the
//! input, at every layout, sample rate and bit rate it takes.

mod support;

use support::{
    Encoded, Format, assert_ffmpeg_decodes, assert_muxers_refuse_mismatched_tracks, block_on,
    ffmpeg_available, matroska_round_trip, mp4_round_trip, test_signal,
};
use zvidlib_ac3_decoder::parse_ac3_frame_header;
use zvidlib_container::Ac3Config;
use zvidlib_core::{AudioBuffer, FrameIndex, Limits, SampleRange};

fn encode(pcm: &[f32], sample_rate: u32, channels: u16, bit_rate: Option<u32>) -> Encoded {
    support::encode(Format::Ac3, pcm, sample_rate, channels, bit_rate)
}

use support::{decode, snr};

/// Encodes `seconds` of the test signal and decodes it with zvidlib's
/// decoder, checking the stream's framing on the way: every frame is a
/// sync frame of the configured rate, layout and bit rate.
fn round_trip(sample_rate: u32, channels: u16, bit_rate: u32, seconds: f64) -> (Encoded, Vec<f64>) {
    let frames = (f64::from(sample_rate) * seconds) as usize;
    let input = test_signal(frames, channels, sample_rate);
    let encoded = encode(&input, sample_rate, channels, Some(bit_rate));
    let config = Ac3Config::from_dac3(&encoded.config.decoder_config).unwrap();
    assert_eq!(
        (config.sample_rate(), config.channels(), config.bit_rate()),
        (sample_rate, channels, bit_rate)
    );
    assert_eq!(encoded.gapless.priming, 256);
    let presented = frames as u64 + 256 + u64::from(encoded.gapless.padding);
    assert_eq!(presented, encoded.frames.len() as u64 * 1536);
    assert!(encoded.gapless.padding < 1536);
    for frame in &encoded.frames {
        let header = parse_ac3_frame_header(&frame.data).unwrap();
        assert_eq!(header.frame_bytes, frame.data.len());
        assert_eq!(
            (header.sample_rate, header.channels, header.bit_rate),
            (sample_rate, channels, bit_rate)
        );
        assert_eq!(Ac3Config::from_sync_frame(&frame.data).unwrap(), config);
    }
    let decoded = decode(&encoded, sample_rate, channels);
    let snr = snr(&input, &decoded, channels);
    (encoded, snr)
}

#[test]
fn stereo_round_trips_through_zvidlibs_decoder() {
    let (_, snr) = round_trip(48_000, 2, 192_000, 2.0);
    assert!(snr.iter().all(|&db| db > 30.0), "{snr:?}");
}

#[test]
fn surround_5_1_round_trips_through_zvidlibs_decoder() {
    let (_, snr) = round_trip(48_000, 6, 448_000, 1.5);
    // The LFE channel (index 3) gets the coarsest quantization.
    assert!(snr.iter().all(|&db| db > 24.0), "{snr:?}");
}

#[test]
fn every_layout_rate_and_bit_rate_decodes() {
    for channels in 1..=6 {
        for sample_rate in [32_000, 44_100, 48_000] {
            for bit_rate in [32_000, 96_000, 640_000] {
                // `round_trip` checks every frame decodes, CRCs included.
                let (_, snr) = round_trip(sample_rate, channels, bit_rate, 0.25);
                // Below 32 kb/s a channel is starved (FFmpeg's encoder
                // refuses such rates), so only decoding is checked there.
                if bit_rate / u32::from(channels) >= 32_000 {
                    assert!(
                        snr.iter().all(|&db| db > 15.0),
                        "{channels} channels {sample_rate} Hz {bit_rate} b/s: {snr:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn quality_grows_with_the_bit_rate() {
    let mut previous = 0.0;
    for bit_rate in [64_000, 128_000, 192_000, 320_000, 640_000] {
        let (_, snr) = round_trip(48_000, 2, bit_rate, 0.5);
        let mean = snr.iter().sum::<f64>() / snr.len() as f64;
        assert!(
            mean > previous,
            "{bit_rate} b/s: {mean} dB after {previous} dB"
        );
        previous = mean;
    }
}

#[test]
fn frames_at_44_1_khz_alternate_sizes_to_average_the_bit_rate() {
    let (encoded, _) = round_trip(44_100, 2, 192_000, 3.0);
    let sizes: std::collections::BTreeSet<usize> = encoded
        .frames
        .iter()
        .map(|frame| frame.data.len())
        .collect();
    assert_eq!(sizes.into_iter().collect::<Vec<_>>(), [834, 836]);
    let bytes: usize = encoded.frames.iter().map(|frame| frame.data.len()).sum();
    let seconds = encoded.frames.len() as f64 * 1536.0 / 44_100.0;
    let rate = bytes as f64 * 8.0 / seconds;
    assert!((rate - 192_000.0).abs() < 192.0, "{rate} b/s");
}

#[test]
fn an_impulse_comes_back_where_it_was() {
    let mut input = vec![0.0_f32; 10_000];
    input[5_000] = 0.9;
    let encoded = encode(&input, 48_000, 1, Some(192_000));
    let decoded = decode(&encoded, 48_000, 1);
    let peak = decoded
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap();
    assert_eq!(peak.0, 5_000);
    assert!(*peak.1 > 0.5, "{}", peak.1);
}

#[test]
fn out_of_range_input_is_clamped_and_nan_is_silence() {
    let input: Vec<f32> = (0..6_000)
        .map(|i| match i % 3 {
            0 => 4.0,
            1 => f32::NAN,
            _ => -4.0,
        })
        .collect();
    let encoded = encode(&input, 48_000, 2, None);
    let decoded = decode(&encoded, 48_000, 2);
    assert!(
        decoded
            .iter()
            .all(|sample| sample.is_finite() && sample.abs() < 2.0)
    );
}

#[test]
fn encoding_after_finish_fails_and_finish_is_idempotent() {
    let factory = Format::Ac3.factory();
    let mut encoder = factory
        .create(&Format::Ac3.config(48_000, 2, None), &Limits::default())
        .unwrap();
    let empty = block_on(encoder.finish()).unwrap();
    assert!(empty.samples.is_empty());
    assert_eq!(block_on(encoder.finish()).unwrap().samples.len(), 0);
    let buffer = AudioBuffer::new(
        SampleRange::new(0, 4).unwrap(),
        48_000,
        2,
        vec![0.0; 8],
        &Limits::default(),
    )
    .unwrap();
    assert!(block_on(encoder.encode(FrameIndex(0), buffer)).is_err());

    let mut encoder = factory
        .create(&Format::Ac3.config(48_000, 2, None), &Limits::default())
        .unwrap();
    let mono = AudioBuffer::new(
        SampleRange::new(0, 4).unwrap(),
        48_000,
        1,
        vec![0.0; 4],
        &Limits::default(),
    )
    .unwrap();
    assert!(block_on(encoder.encode(FrameIndex(0), mono)).is_err());
}

#[test]
fn mp4_and_matroska_tracks_trim_to_exactly_the_input() {
    for (sample_rate, channels) in [(48_000, 2), (44_100, 6)] {
        let input = test_signal(20_001, channels, sample_rate);
        let encoded = encode(&input, sample_rate, channels, None);
        let expected = decode(&encoded, sample_rate, channels);
        let (_, mp4) = mp4_round_trip(&encoded, channels);
        assert_eq!(mp4.len(), input.len(), "MP4 {channels} channels");
        assert_eq!(mp4, expected, "MP4 {channels} channels");
        let (_, matroska) = matroska_round_trip(&encoded, channels);
        assert_eq!(matroska.len(), input.len(), "Matroska {channels} channels");
        assert_eq!(matroska, expected, "Matroska {channels} channels");
    }
}

#[test]
fn muxers_refuse_a_dac3_that_disagrees_with_the_track() {
    let input = test_signal(3_000, 2, 48_000);
    let encoded = encode(&input, 48_000, 2, None);
    assert_muxers_refuse_mismatched_tracks(&encoded, 2, 6);
}

#[test]
fn ffmpeg_decodes_raw_mp4_and_matroska_streams() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg checks because ffmpeg is unavailable");
        return;
    }
    let directory = std::env::temp_dir().join(format!("zvidlib-ac3-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for (sample_rate, channels, bit_rate) in [
        (48_000, 2, 192_000),
        (44_100, 6, 384_000),
        (32_000, 1, 32_000),
        (48_000, 6, 32_000),
        (48_000, 5, 640_000),
    ] {
        let input = test_signal(sample_rate as usize, channels, sample_rate);
        let encoded = encode(&input, sample_rate, channels, Some(bit_rate));
        assert_ffmpeg_decodes(
            &directory,
            &format!("{sample_rate}-{channels}-{bit_rate}"),
            &encoded,
            &input,
            channels,
            &format!("ac3|{sample_rate}|{channels}|{bit_rate}"),
        );
    }
    std::fs::remove_dir_all(&directory).unwrap();
}
