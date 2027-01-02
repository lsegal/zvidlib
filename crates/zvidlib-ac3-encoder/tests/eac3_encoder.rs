//! The E-AC-3 encoder end to end: zvidlib's decoder and FFmpeg decode every
//! packet it writes, CRCs included, to audio within a stated SNR of the
//! input, at every layout, sample rate and bit rate it takes, 7.1 with its
//! channels in place.

mod support;

use support::{
    Encoded, Format, assert_ffmpeg_decodes, assert_muxers_refuse_mismatched_tracks, decode,
    decode_packets, ffmpeg_available, ffprobe, matroska_round_trip, mp4_round_trip, snr,
    test_signal,
};
use zvidlib_ac3_decoder::parse_eac3_frame_header;
use zvidlib_container::Eac3Config;
use zvidlib_core::{CodecSupport, ErrorKind, Limits};

fn encode(pcm: &[f32], sample_rate: u32, channels: u16, bit_rate: Option<u32>) -> Encoded {
    support::encode(Format::Eac3, pcm, sample_rate, channels, bit_rate)
}

/// Each packet's sync frames: independent substream frames, each followed
/// by its dependent frames.
fn frames(packet: &[u8]) -> Vec<&[u8]> {
    let mut frames = Vec::new();
    let mut rest = packet;
    while !rest.is_empty() {
        let header = parse_eac3_frame_header(rest).unwrap();
        frames.push(&rest[..header.frame_bytes]);
        rest = &rest[header.frame_bytes..];
    }
    frames
}

/// Encodes `seconds` of the test signal and decodes it with zvidlib's
/// decoder, checking the stream's framing on the way: every packet holds
/// 1536 samples of sync frames of the configured rate and layout, no frame
/// exceeds 4096 bytes, and the packets describe the encoder's `dec3`.
fn round_trip(sample_rate: u32, channels: u16, bit_rate: u32, seconds: f64) -> (Encoded, Vec<f64>) {
    let frames_in = (f64::from(sample_rate) * seconds) as usize;
    let input = test_signal(frames_in, channels, sample_rate);
    let encoded = encode(&input, sample_rate, channels, Some(bit_rate));
    let config = Eac3Config::from_dec3(&encoded.config.decoder_config).unwrap();
    assert_eq!(
        (config.sample_rate(), config.channels()),
        (sample_rate, channels)
    );
    assert_eq!(u32::from(config.data_rate), bit_rate / 1000);
    assert_eq!(encoded.gapless.priming, 256);
    let presented = frames_in as u64 + 256 + u64::from(encoded.gapless.padding);
    assert_eq!(presented, encoded.frames.len() as u64 * 1536);
    for packet in &encoded.frames {
        let mut samples = 0;
        let mut previous_dependent = true;
        for frame in frames(&packet.data) {
            let header = parse_eac3_frame_header(frame).unwrap();
            assert!(frame.len() <= 4096);
            assert_eq!((header.sample_rate, header.bsid), (sample_rate, 16));
            if header.is_dependent() {
                assert!(
                    !previous_dependent,
                    "a dependent frame follows its independent one"
                );
            } else {
                samples += header.samples();
            }
            previous_dependent = header.is_dependent();
        }
        assert_eq!(samples, 1536);
        let described = Eac3Config::from_frames(&packet.data).unwrap();
        assert_eq!(described.substreams, config.substreams);
    }
    let decoded = decode(&encoded, sample_rate, channels);
    let snr = snr(&input, &decoded, channels);
    (encoded, snr)
}

/// The mean bit rate of a stream's packets.
fn measured_bit_rate(encoded: &Encoded, sample_rate: u32) -> f64 {
    let bytes: usize = encoded.frames.iter().map(|frame| frame.data.len()).sum();
    let seconds = encoded.frames.len() as f64 * 1536.0 / f64::from(sample_rate);
    bytes as f64 * 8.0 / seconds
}

#[test]
fn stereo_and_5_1_round_trip_through_zvidlibs_decoder() {
    let (_, snr) = round_trip(48_000, 2, 192_000, 2.0);
    assert!(snr.iter().all(|&db| db > 30.0), "{snr:?}");
    let (_, snr) = round_trip(48_000, 6, 448_000, 1.5);
    assert!(snr.iter().all(|&db| db > 24.0), "{snr:?}");
}

#[test]
fn surround_7_1_round_trips_with_every_channel_in_place() {
    // Every channel has its own chord, so a channel decoded in another's
    // place would come back with a negative SNR.
    let (encoded, snr) = round_trip(48_000, 8, 768_000, 1.5);
    assert!(snr.iter().all(|&db| db > 22.0), "{snr:?}");
    let config = Eac3Config::from_dec3(&encoded.config.decoder_config).unwrap();
    let main = config.substreams[0];
    assert_eq!((main.acmod, main.lfe, main.num_dep_sub), (7, true, 1));
    // Each packet is a 5.1 frame and a 2/2 frame with a custom channel map.
    let packet = frames(&encoded.frames[0].data);
    assert_eq!(packet.len(), 2);
    let dependent = parse_eac3_frame_header(packet[1]).unwrap();
    assert!(dependent.is_dependent());
    assert_eq!((dependent.acmod, dependent.lfe), (6, false));
}

#[test]
fn a_5_1_decoder_of_a_7_1_stream_plays_the_mixed_surrounds() {
    let input = test_signal(24_000, 8, 48_000);
    let encoded = encode(&input, 48_000, 8, Some(768_000));
    // Only the independent substream: L R C LFE and the two mixed pairs.
    let mut decoder = Format::Eac3.decoder(6, 48_000);
    let main = decode_packets(
        decoder.as_mut(),
        encoded
            .frames
            .iter()
            .map(|packet| frames(&packet.data)[0].to_vec()),
    );
    let expected: Vec<f32> = input
        .chunks_exact(8)
        .flat_map(|frame| {
            let [l, r, c, lfe, bl, br, sl, sr] = frame.try_into().unwrap();
            [l, r, c, lfe, (sl + bl) * 0.5, (sr + br) * 0.5]
        })
        .collect();
    let priming = 256 * 6;
    let snr = snr(&expected, &main[priming..priming + expected.len()], 6);
    assert!(snr.iter().all(|&db| db > 20.0), "{snr:?}");
}

#[test]
fn every_layout_rate_and_bit_rate_decodes() {
    for channels in [1, 2, 3, 4, 5, 6, 8] {
        for sample_rate in [32_000, 44_100, 48_000] {
            for bit_rate in [32_000, 192_000, 1_024_000, 3_072_000] {
                // `round_trip` checks every packet decodes, CRCs included.
                let (encoded, snr) = round_trip(sample_rate, channels, bit_rate, 0.25);
                let name = format!("{channels} channels {sample_rate} Hz {bit_rate} b/s");
                if bit_rate / u32::from(channels) >= 32_000 {
                    assert!(snr.iter().all(|&db| db > 15.0), "{name}: {snr:?}");
                }
                let rate = measured_bit_rate(&encoded, sample_rate);
                // Side information can outgrow the frames of a starved
                // stream; every other stream keeps its rate.
                if bit_rate / u32::from(channels) >= 16_000 {
                    assert!(
                        (rate - f64::from(bit_rate)).abs() < f64::from(bit_rate) * 0.02,
                        "{name}: {rate} b/s"
                    );
                }
            }
        }
    }
}

#[test]
fn high_bit_rates_split_packets_into_shorter_frames() {
    for (bit_rate, blocks) in [
        (1_000_000, 6),
        (2_000_000, 3),
        (3_000_000, 2),
        (6_144_000, 1),
    ] {
        let (encoded, snr) = round_trip(48_000, 2, bit_rate, 0.5);
        for packet in &encoded.frames {
            for frame in frames(&packet.data) {
                assert_eq!(parse_eac3_frame_header(frame).unwrap().blocks, blocks);
            }
        }
        let rate = measured_bit_rate(&encoded, 48_000);
        assert!(
            (rate - f64::from(bit_rate)).abs() < f64::from(bit_rate) * 0.001,
            "{bit_rate} b/s: {rate} b/s"
        );
        assert!(snr.iter().all(|&db| db > 40.0), "{bit_rate} b/s: {snr:?}");
    }
}

#[test]
fn quality_grows_with_the_bit_rate() {
    let mut previous = 0.0;
    for bit_rate in [64_000, 128_000, 256_000, 640_000, 1_536_000] {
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
fn frames_at_44_1_khz_vary_by_a_word_to_average_the_bit_rate() {
    let (encoded, _) = round_trip(44_100, 2, 192_000, 3.0);
    let sizes: std::collections::BTreeSet<usize> = encoded
        .frames
        .iter()
        .map(|frame| frame.data.len())
        .collect();
    assert_eq!(sizes.into_iter().collect::<Vec<_>>(), [834, 836]);
    let rate = measured_bit_rate(&encoded, 44_100);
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
fn configurations_e_ac_3_cannot_carry_are_refused() {
    let factory = Format::Eac3.factory();
    for sample_rate in [8_000, 22_050, 24_000, 88_200, 96_000] {
        let config = Format::Eac3.config(sample_rate, 2, None);
        assert!(matches!(
            factory.capability(&config),
            CodecSupport::InvalidConfiguration { .. }
        ));
        let error = factory.create(&config, &Limits::default()).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{sample_rate} Hz");
    }
    for channels in [0, 7, 9] {
        let config = Format::Eac3.config(48_000, channels, None);
        assert!(!factory.capability(&config).is_supported(), "{channels}");
        let error = factory.create(&config, &Limits::default()).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::InvalidInput, "{channels}");
    }
    // The AC-3 codec and profile belong to the AC-3 encoder.
    let ac3 = Format::Ac3.config(48_000, 2, None);
    assert_eq!(factory.capability(&ac3), CodecSupport::UnsupportedCodec);
}

#[test]
fn bit_rates_clamp_to_what_e_ac_3_frames_carry() {
    for (sample_rate, channels, requested, expected) in [
        (48_000, 2, 1, 32_000),
        (48_000, 2, 10_000_000, 6_144_000),
        (32_000, 1, 10_000_000, 4_096_000),
        (44_100, 2, 10_000_000, 5_644_800),
        (32_000, 8, 10_000_000, 6_144_000),
    ] {
        let input = test_signal(3_000, channels, sample_rate);
        let encoded = encode(&input, sample_rate, channels, Some(requested));
        let config = Eac3Config::from_dec3(&encoded.config.decoder_config).unwrap();
        assert_eq!(u32::from(config.data_rate), expected / 1000);
        decode(&encoded, sample_rate, channels);
    }
    // No bit rate asks for the defaults.
    for (channels, expected) in [(1, 96), (2, 192), (6, 448), (8, 768)] {
        let input = test_signal(3_000, channels, 48_000);
        let encoded = encode(&input, 48_000, channels, None);
        let config = Eac3Config::from_dec3(&encoded.config.decoder_config).unwrap();
        assert_eq!(config.data_rate, expected, "{channels} channels");
    }
}

#[test]
fn mp4_and_matroska_tracks_trim_to_exactly_the_input() {
    for (sample_rate, channels) in [(48_000, 2), (44_100, 6), (48_000, 8)] {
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
fn muxers_refuse_a_dec3_that_disagrees_with_the_track() {
    let input = test_signal(3_000, 8, 48_000);
    let encoded = encode(&input, 48_000, 8, None);
    assert_muxers_refuse_mismatched_tracks(&encoded, 8, 6);
}

#[test]
fn ffmpeg_decodes_raw_mp4_and_matroska_streams() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg checks because ffmpeg is unavailable");
        return;
    }
    let directory = std::env::temp_dir().join(format!("zvidlib-eac3-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for (sample_rate, channels, bit_rate, layout) in [
        (48_000, 2, 192_000, "stereo"),
        (44_100, 6, 384_000, "5.1(side)"),
        (32_000, 1, 32_000, "mono"),
        (48_000, 8, 768_000, "7.1"),
        (44_100, 8, 1_536_000, "7.1"),
        (48_000, 2, 3_072_000, "stereo"),
    ] {
        let input = test_signal(sample_rate as usize, channels, sample_rate);
        let encoded = encode(&input, sample_rate, channels, Some(bit_rate));
        let name = format!("{sample_rate}-{channels}-{bit_rate}");
        assert_ffmpeg_decodes(
            &directory,
            &name,
            &encoded,
            &input,
            channels,
            &format!("eac3|{sample_rate}|{channels}|{bit_rate}"),
        );
        let raw = directory.join(format!("{name}.eac3"));
        assert_eq!(ffprobe(&raw, "channel_layout"), layout, "{name}");
    }
    std::fs::remove_dir_all(&directory).unwrap();
}
