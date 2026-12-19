//! `get(n)` through the H.264 software decoder on a long-GOP MP4 with
//! B-frames: two 48-frame groups of pictures with three B-frames between
//! references, a B-pyramid, four references and weighted prediction.
//!
//! The decoder's pictures are first checked against FFmpeg's decode of the
//! same file (`fixtures/long_gop_bframes_160x96.sha256` lists the SHA-256 of
//! each packed I420 frame, from `ffmpeg -i ... -f framehash -hash sha256`),
//! then converted to RGBA to fingerprint every frame. Those fingerprints are
//! what `ExactFrameReader` must return for each frame under sequential,
//! reverse and alternating seeks.
//!
//! `fixtures/long_gop_high10_160x96.mp4` is the same kind of stream at 10
//! bits (High 10, CABAC, four references, a B-pyramid and weighted
//! prediction), hashed with `-pix_fmt yuv420p10le`, and is read both as RGBA
//! and as unchanged `Yuv420p10` samples.
#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib_container::conformance::sha256;
use zvidlib_container::{
    FrameDigest, Mp4Demuxer, Mp4DemuxerOptions, VideoDecoderConformanceVector,
    verify_video_decoder_conformance,
};
use zvidlib_core::io::MemorySource;
use zvidlib_core::{
    Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange, HardwarePreference, Limits,
    PixelFormat, Result, VideoDecoder, VideoDecoderConfig, VideoDecoderFactory, VideoDimensions,
};
use zvidlib_h264::{
    DecodedPicture, H264Decoder, parse_avcc, picture_to_rgba, picture_to_yuv420p10,
};

const MP4: &[u8] = include_bytes!("fixtures/long_gop_bframes_160x96.mp4");
const SHA256: &str = include_str!("fixtures/long_gop_bframes_160x96.sha256");
const HIGH10_MP4: &[u8] = include_bytes!("fixtures/long_gop_high10_160x96.mp4");
const HIGH10_SHA256: &str = include_str!("fixtures/long_gop_high10_160x96.sha256");

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = Box::pin(future);
    loop {
        if let Poll::Ready(value) = Pin::new(&mut future).poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}

/// The software decoder alone, as a factory.
struct SoftwareFactory;

impl VideoDecoderFactory for SoftwareFactory {
    fn capability(&self, configuration: &VideoDecoderConfig) -> CodecSupport {
        match zvidlib_h264::supports(configuration) {
            Ok(()) => CodecSupport::Supported {
                implementation: CodecImplementation::Software,
            },
            Err(_) => CodecSupport::UnsupportedCodec,
        }
    }

    fn create(
        &self,
        configuration: &VideoDecoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn VideoDecoder>> {
        zvidlib_h264::create_video_decoder(configuration, limits)
    }
}

fn configuration(
    limits: &Limits,
    profile: CodecProfile,
    output_format: PixelFormat,
) -> VideoDecoderConfig {
    VideoDecoderConfig {
        codec: Codec::H264,
        profile,
        coded_dimensions: VideoDimensions::new(160, 96, limits).unwrap(),
        output_format,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: Vec::new(),
    }
}

/// Decodes the track in order with the NAL-level decoder and checks each
/// picture against FFmpeg's.
fn reference_pictures(mp4: &[u8], ffmpeg: &str, limits: &Limits) -> Vec<DecodedPicture> {
    let source = MemorySource::new(mp4.to_vec());
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = movie.track(1).unwrap();
    let samples = block_on(track.to_encoded_video_samples(&source, limits)).unwrap();
    let record = &track.decoder_config;
    let record = if record.len() >= 8 && &record[4..8] == b"avcC" {
        &record[8..]
    } else {
        record
    };
    let (length_size, parameter_sets) = parse_avcc(record).unwrap();
    let mut decoder = H264Decoder::new();
    for unit in &parameter_sets {
        decoder.decode_nal(unit).unwrap();
    }
    let mut pictures = Vec::new();
    for sample in &samples {
        let mut data = &sample.data[..];
        while !data.is_empty() {
            let len = data[..length_size]
                .iter()
                .fold(0usize, |acc, &b| (acc << 8) | usize::from(b));
            decoder
                .decode_nal(&data[length_size..length_size + len])
                .unwrap();
            data = &data[length_size + len..];
        }
        decoder.end_access_unit().unwrap();
        pictures.extend(decoder.take_output());
    }
    decoder.flush().unwrap();
    pictures.extend(decoder.take_output());
    let ffmpeg: Vec<&str> = ffmpeg.lines().collect();
    assert_eq!(pictures.len(), ffmpeg.len());
    for (index, (picture, want)) in pictures.iter().zip(ffmpeg).enumerate() {
        let got: String = sha256(&picture.planes.concat())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(got, want, "picture {index} differs from FFmpeg");
    }
    pictures
}

/// Checks that `ExactFrameReader` returns `expected` for every frame of
/// `mp4` decoded with `configuration`, under each access pattern.
fn verify_exact_frames(
    name: &str,
    mp4: &[u8],
    configuration: VideoDecoderConfig,
    expected: &[FrameDigest],
    limits: Limits,
) {
    let source = MemorySource::new(mp4.to_vec());
    let vector = block_on(VideoDecoderConformanceVector::from_mp4(
        name,
        &source,
        Mp4DemuxerOptions::default(),
        1,
        configuration,
        expected,
    ))
    .unwrap();
    assert_eq!(vector.samples.len(), 96);
    assert_eq!(vector.samples.iter().filter(|s| s.random_access).count(), 2);
    let report = verify_video_decoder_conformance(&SoftwareFactory, &vector, limits).unwrap();
    assert_eq!(report.access_patterns_verified, 3);
    assert!(report.frames_verified >= 96 * 3);
}

fn rgba_digests(pictures: &[DecodedPicture], limits: &Limits) -> Vec<FrameDigest> {
    pictures
        .iter()
        .map(|picture| FrameDigest::from_frame(&picture_to_rgba(picture, limits).unwrap()).unwrap())
        .collect()
}

#[test]
fn exact_frame_reader_returns_every_frame_of_a_long_gop_b_frame_stream() {
    let limits = Limits::default();
    let expected = rgba_digests(&reference_pictures(MP4, SHA256, &limits), &limits);
    verify_exact_frames(
        "long-GOP H.264 High with B-frames",
        MP4,
        configuration(&limits, CodecProfile::H264High, PixelFormat::Rgba8),
        &expected,
        limits,
    );
}

#[test]
fn exact_frame_reader_returns_every_rgba_frame_of_a_long_gop_high10_stream() {
    let limits = Limits::default();
    let expected = rgba_digests(
        &reference_pictures(HIGH10_MP4, HIGH10_SHA256, &limits),
        &limits,
    );
    verify_exact_frames(
        "long-GOP H.264 High 10 with B-frames, RGBA",
        HIGH10_MP4,
        configuration(&limits, CodecProfile::H264High10, PixelFormat::Rgba8),
        &expected,
        limits,
    );
}

#[test]
fn exact_frame_reader_returns_every_yuv420p10_frame_of_a_long_gop_high10_stream() {
    let limits = Limits::default();
    let expected: Vec<FrameDigest> = reference_pictures(HIGH10_MP4, HIGH10_SHA256, &limits)
        .iter()
        .map(|picture| {
            let frame = picture_to_yuv420p10(picture, ColorRange::Limited, &limits).unwrap();
            assert_eq!(frame.pixel_format, PixelFormat::Yuv420p10);
            // The frame's planes are FFmpeg's yuv420p10le samples unchanged.
            let planes: Vec<u8> = frame.planes.iter().flat_map(|p| p.data.clone()).collect();
            assert_eq!(planes, picture.planes.concat());
            FrameDigest::from_frame(&frame).unwrap()
        })
        .collect();
    verify_exact_frames(
        "long-GOP H.264 High 10 with B-frames, Yuv420p10",
        HIGH10_MP4,
        configuration(&limits, CodecProfile::H264High10, PixelFormat::Yuv420p10),
        &expected,
        limits,
    );
}

#[test]
fn high10_rgba_matches_the_8_bit_conversion_of_its_rounded_samples() {
    let limits = Limits::default();
    let mut worst = 0;
    for picture in reference_pictures(HIGH10_MP4, HIGH10_SHA256, &limits) {
        let rounded = DecodedPicture {
            bit_depth: 8,
            planes: picture.planes.clone().map(|plane| {
                plane
                    .chunks_exact(2)
                    .map(|pair| ((u16::from_le_bytes([pair[0], pair[1]]) + 2) >> 2).min(255) as u8)
                    .collect()
            }),
            ..picture.clone()
        };
        let wide = picture_to_rgba(&picture, &limits).unwrap();
        let narrow = picture_to_rgba(&rounded, &limits).unwrap();
        for (a, b) in wide.planes[0].data.iter().zip(&narrow.planes[0].data) {
            worst = worst.max(a.abs_diff(*b));
        }
    }
    // Rounding to 8 bits moves each sample by up to half an 8-bit step,
    // which BT.601 amplifies by up to (1.164 + 2.018) / 2 in blue; each
    // conversion also rounds its own output.
    assert!(worst <= 3, "10-bit RGBA differs from 8-bit by {worst}");
}

#[test]
fn yuv420p10_output_is_refused_for_8_bit_streams() {
    let limits = Limits::default();
    let source = MemorySource::new(MP4.to_vec());
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let mut configuration = configuration(&limits, CodecProfile::H264High, PixelFormat::Yuv420p10);
    configuration.configuration = movie.track(1).unwrap().decoder_config.clone();
    let error = zvidlib_h264::supports(&configuration).unwrap_err();
    assert_eq!(error.kind(), zvidlib_core::ErrorKind::InvalidInput);
}
