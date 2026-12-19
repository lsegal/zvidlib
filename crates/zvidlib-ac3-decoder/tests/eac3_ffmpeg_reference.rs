//! `SoftwareEac3Decoder` against FFmpeg's decode of the same E-AC-3 streams
//! (#883).
//!
//! Two fixtures are FFmpeg's E-AC-3 encoder's output, stereo and 5.1. FFmpeg
//! never writes the rest of E-AC-3's syntax, so the crate's test-only stream
//! writer wrote the others, random but valid frames that exercise it: coupled
//! stereo through the adaptive hybrid transform; 5.1 with spectral extension
//! above coupling, its notch filter and every optional field and metadata
//! block; 7.1 from an AHT 5.1 independent substream and a dependent substream
//! whose Ls/Rs replace the independent ones and whose Lrs/Rrs add the back
//! pair; mono in one-block frames at 44.1 kHz; 2/1 with LFE in three-block
//! frames at 32 kHz; and dual mono in two-block frames.
//! `tools/ac3_reference/make_software_reference.py` records three windows of
//! FFmpeg's decode of each, with the dither and the spectral extension noise
//! seeded from each packet as zvidlib's decoder seeds them, so the two agree
//! to within float rounding.

use zvidlib_ac3_decoder::{
    AC3_PREROLL_PACKETS, Eac3FrameHeader, SoftwareEac3Decoder, parse_eac3_frame_header,
};
use zvidlib_core::{
    AudioDecoder, CancellationToken, EncodedAudioSample, ErrorKind, Limits, SampleRange,
};

/// Frames in each reference window.
const WINDOW: usize = 512;

/// The signal-to-noise ratio, in dB, every window must reach against FFmpeg's
/// decode. The decoders agree to about 135 dB, float rounding; a decode that
/// gets any coefficient wrong falls far below this.
const MIN_SNR_DB: f64 = 110.0;

struct Fixture {
    name: &'static str,
    bytes: &'static [u8],
    sample_rate: u32,
    channels: u16,
}

macro_rules! fixture {
    ($name:literal, $sample_rate:expr, $channels:expr) => {
        Fixture {
            name: $name,
            bytes: include_bytes!(concat!("fixtures/", $name)),
            sample_rate: $sample_rate,
            channels: $channels,
        }
    };
}

const FIXTURES: [Fixture; 8] = [
    fixture!("eac3_stereo_48k.eac3", 48_000, 2),
    fixture!("eac3_5_1_48k.eac3", 48_000, 6),
    fixture!("eac3_aht_stereo_48k.eac3", 48_000, 2),
    fixture!("eac3_spx_5_1_48k.eac3", 48_000, 6),
    fixture!("eac3_7_1_48k.eac3", 48_000, 8),
    fixture!("eac3_mono_1blk_44k.eac3", 44_100, 1),
    fixture!("eac3_2_1_lfe_3blk_32k.eac3", 32_000, 4),
    fixture!("eac3_dual_mono_2blk_48k.eac3", 48_000, 2),
];

/// Splits a raw E-AC-3 stream into packets as FFmpeg's parser does: each
/// independent frame with the dependent frames after it.
fn packets(bytes: &[u8]) -> Vec<(&[u8], u32)> {
    let mut packets = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let header = parse_eac3_frame_header(rest).expect("sync frame header");
        assert!(!header.is_dependent());
        let mut length = header.frame_bytes;
        while length < rest.len() {
            let next = parse_eac3_frame_header(&rest[length..]).expect("sync frame header");
            if !next.is_dependent() {
                break;
            }
            length += next.frame_bytes;
        }
        let (packet, tail) = rest.split_at(length);
        packets.push((packet, header.samples()));
        rest = tail;
    }
    packets
}

fn decoder(fixture: &Fixture) -> SoftwareEac3Decoder {
    SoftwareEac3Decoder::new(fixture.channels, fixture.sample_rate, Limits::default())
        .expect("decoder")
}

/// Decodes `packets[first..]`, returning interleaved PCM from `first`.
fn decode_from(fixture: &Fixture, packets: &[(&[u8], u32)], first: usize) -> Vec<f32> {
    let mut decoder = decoder(fixture);
    let mut start = packets[..first]
        .iter()
        .map(|&(_, samples)| u64::from(samples))
        .sum::<u64>();
    let mut pcm = Vec::new();
    for (index, &(packet, samples)) in packets.iter().enumerate().skip(first) {
        let end = start + u64::from(samples);
        let buffer = decoder
            .decode(
                &EncodedAudioSample {
                    decoded_range: SampleRange::new(start, end).expect("range"),
                    data: packet.to_vec(),
                },
                &CancellationToken::new(),
            )
            .unwrap_or_else(|error| panic!("{} packet {index}: {error}", fixture.name));
        assert_eq!(buffer.channels, fixture.channels);
        assert_eq!(buffer.sample_rate, fixture.sample_rate);
        pcm.extend_from_slice(&buffer.samples);
        start = end;
    }
    pcm
}

fn window_starts(length: usize) -> [usize; 3] {
    [0, length / 2 + 333, length - WINDOW]
}

fn reference_windows(index: usize) -> Vec<Vec<f32>> {
    let bytes = include_bytes!("fixtures/eac3_reference.bin");
    let samples: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("four bytes")))
        .collect();
    let mut offset = 0;
    let mut windows = Vec::new();
    for (position, fixture) in FIXTURES.iter().enumerate() {
        let len = WINDOW * usize::from(fixture.channels);
        for _ in 0..3 {
            if position == index {
                windows.push(samples[offset..offset + len].to_vec());
            }
            offset += len;
        }
    }
    assert_eq!(offset, samples.len(), "reference size");
    windows
}

fn snr_db(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut signal = 0.0_f64;
    let mut noise = 0.0_f64;
    for (&a, &e) in actual.iter().zip(expected) {
        signal += f64::from(e) * f64::from(e);
        noise += (f64::from(a) - f64::from(e)).powi(2);
    }
    assert!(signal > 0.0, "reference window is silent");
    10.0 * (signal / noise.max(1e-30)).log10()
}

#[test]
fn eac3_streams_decode_like_ffmpeg() {
    for (index, fixture) in FIXTURES.iter().enumerate() {
        let packets = packets(fixture.bytes);
        let pcm = decode_from(fixture, &packets, 0);
        let channels = usize::from(fixture.channels);
        let length = pcm.len() / channels;
        for (start, expected) in window_starts(length)
            .into_iter()
            .zip(reference_windows(index))
        {
            let actual = &pcm[start * channels..(start + WINDOW) * channels];
            let snr = snr_db(actual, &expected);
            assert!(
                snr >= MIN_SNR_DB,
                "{} window at {start}: {snr:.1} dB against FFmpeg",
                fixture.name
            );
        }
    }
}

/// A decode that starts mid-stream, as a seek does, produces exactly what
/// the whole decode has there once its preroll packets are dropped: the
/// dither and noise are seeded from each packet, so only the transform
/// overlap carries across packets.
#[test]
fn eac3_decode_after_preroll_matches_a_whole_decode() {
    for fixture in &FIXTURES {
        let packets = packets(fixture.bytes);
        let whole = decode_from(fixture, &packets, 0);
        let channels = usize::from(fixture.channels);
        let offset = |packet: usize| {
            packets[..packet]
                .iter()
                .map(|&(_, samples)| samples as usize * channels)
                .sum::<usize>()
        };
        for target in [2, packets.len() / 2, packets.len() - 1] {
            let first = target - AC3_PREROLL_PACKETS;
            let partial = decode_from(fixture, &packets, first);
            let dropped = offset(target) - offset(first);
            assert_eq!(
                partial[dropped..],
                whole[offset(target)..],
                "{} from packet {target}",
                fixture.name
            );
        }
    }
}

/// A container packet holds 1536 samples, so with one-, two- or three-block
/// frames it holds several independent frames, each decoding in turn.
#[test]
fn eac3_packets_of_several_frames_decode_whole() {
    for fixture in &FIXTURES[5..] {
        let packets = packets(fixture.bytes);
        let per_packet = (1536 / packets[0].1) as usize;
        assert!(per_packet > 1, "{}", fixture.name);
        let mut decoder = decoder(fixture);
        let mut start = 0;
        for group in packets.chunks(per_packet) {
            let data: Vec<u8> = group
                .iter()
                .flat_map(|&(packet, _)| packet.to_vec())
                .collect();
            let buffer = decoder
                .decode(
                    &EncodedAudioSample {
                        decoded_range: SampleRange::new(start, start + 1536).expect("range"),
                        data,
                    },
                    &CancellationToken::new(),
                )
                .unwrap_or_else(|error| panic!("{}: {error}", fixture.name));
            assert_eq!(buffer.samples.len(), 1536 * usize::from(fixture.channels));
            start += 1536;
        }
    }
}

#[test]
fn eac3_frame_headers_describe_their_streams() {
    // (blocks, acmod, lfe, coded channels) of each fixture's first frame.
    let expected = [
        (6, 2, false, 2),
        (6, 7, true, 6),
        (6, 2, false, 2),
        (6, 7, true, 6),
        (6, 7, true, 6),
        (1, 1, false, 1),
        (3, 4, true, 4),
        (2, 0, false, 2),
    ];
    for (fixture, (blocks, acmod, lfe, channels)) in FIXTURES.iter().zip(expected) {
        let header = parse_eac3_frame_header(fixture.bytes).expect("header");
        assert_eq!(header.sample_rate, fixture.sample_rate, "{}", fixture.name);
        assert_eq!(
            (header.blocks, header.acmod, header.lfe, header.channels),
            (blocks, acmod, lfe, channels),
            "{}",
            fixture.name
        );
        assert_eq!(header.stream_type, 0);
        assert_eq!(header.channel_map, None);
    }
    // The 7.1 stream's dependent frame: 2/2 coding Ls, Rs, Lrs and Rrs.
    let first: Eac3FrameHeader = parse_eac3_frame_header(FIXTURES[4].bytes).expect("header");
    let dependent =
        parse_eac3_frame_header(&FIXTURES[4].bytes[first.frame_bytes..]).expect("header");
    assert!(dependent.is_dependent());
    assert_eq!((dependent.acmod, dependent.channels), (6, 4));
    assert_eq!(dependent.channel_map, Some(0b0001_1010_0000_0000));
}

#[test]
fn eac3_decoder_rejects_a_corrupted_frame() {
    let fixture = &FIXTURES[2];
    let packets = packets(fixture.bytes);
    let mut packet = packets[1].0.to_vec();
    let middle = packet.len() / 2;
    packet[middle] ^= 0x10;
    let error = decoder(fixture)
        .decode(
            &EncodedAudioSample {
                decoded_range: SampleRange::new(1536, 3072).expect("range"),
                data: packet,
            },
            &CancellationToken::new(),
        )
        .expect_err("a frame failing its CRC");
    assert_eq!(error.kind(), ErrorKind::Codec);
}

#[test]
fn eac3_decoder_reports_frames_that_disagree_with_the_track() {
    // The 7.1 stream in a track that says 5.1.
    let fixture = &FIXTURES[4];
    let surround = packets(fixture.bytes);
    let mut decoder = SoftwareEac3Decoder::new(6, 48_000, Limits::default()).expect("decoder");
    let error = decoder
        .decode(
            &EncodedAudioSample {
                decoded_range: SampleRange::new(0, 1536).expect("range"),
                data: surround[0].0.to_vec(),
            },
            &CancellationToken::new(),
        )
        .expect_err("a 7.1 program in a 5.1 track");
    assert_eq!(error.kind(), ErrorKind::Codec);
    // A packet indexed for the wrong number of samples.
    let error = decoder
        .decode(
            &EncodedAudioSample {
                decoded_range: SampleRange::new(0, 1024).expect("range"),
                data: packets(FIXTURES[1].bytes)[0].0.to_vec(),
            },
            &CancellationToken::new(),
        )
        .expect_err("1536 samples for a 1024-sample interval");
    assert_eq!(error.kind(), ErrorKind::Codec);
}

#[test]
fn eac3_headers_outside_the_standard_are_refused() {
    let frame = packets(FIXTURES[0].bytes)[0].0.to_vec();
    let with = |byte: usize, value: u8| {
        let mut frame = frame.clone();
        frame[byte] = value;
        parse_eac3_frame_header(&frame)
            .expect_err("a refused header")
            .kind()
    };
    // `bsid` above 16, in the top five bits of the sixth byte.
    assert_eq!(with(5, (17 << 3) | (frame[5] & 7)), ErrorKind::Unsupported);
    // An AC-3 `bsid`.
    assert_eq!(with(5, (8 << 3) | (frame[5] & 7)), ErrorKind::Codec);
    // `fscod` 3, once the reduced sample rates, in the top bits of byte 4.
    assert_eq!(with(4, 0xc0 | (frame[4] & 0x3f)), ErrorKind::Unsupported);
    // The reserved stream type, in the top bits of byte 2.
    assert_eq!(with(2, 0xc0 | (frame[2] & 0x3f)), ErrorKind::Codec);
    assert_eq!(with(0, 0), ErrorKind::Codec);
    assert!(SoftwareEac3Decoder::new(2, 24_000, Limits::default()).is_err());
    assert!(SoftwareEac3Decoder::new(0, 48_000, Limits::default()).is_err());
    let limits = Limits {
        max_audio_channels: 2,
        ..Limits::default()
    };
    let error = SoftwareEac3Decoder::new(6, 48_000, limits)
        .err()
        .expect("over the limit");
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}
