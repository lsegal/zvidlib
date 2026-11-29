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
use zvidlib_h264::{H264Decoder, parse_avcc, picture_to_rgba};

const MP4: &[u8] = include_bytes!("fixtures/long_gop_bframes_160x96.mp4");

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

fn configuration(limits: &Limits) -> VideoDecoderConfig {
    VideoDecoderConfig {
        codec: Codec::H264,
        profile: CodecProfile::H264High,
        coded_dimensions: VideoDimensions::new(160, 96, limits).unwrap(),
        output_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: Vec::new(),
    }
}

/// Decodes the track in order with the NAL-level decoder, checks each
/// picture against FFmpeg's, and returns each frame's RGBA fingerprint.
fn reference_digests(limits: &Limits) -> Vec<FrameDigest> {
    let source = MemorySource::new(MP4.to_vec());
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
    let ffmpeg: Vec<&str> = include_str!("fixtures/long_gop_bframes_160x96.sha256")
        .lines()
        .collect();
    assert_eq!(pictures.len(), ffmpeg.len());
    pictures
        .iter()
        .zip(ffmpeg)
        .enumerate()
        .map(|(index, (picture, want))| {
            let got: String = sha256(&picture.planes.concat())
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(got, want, "picture {index} differs from FFmpeg");
            FrameDigest::from_frame(&picture_to_rgba(picture, limits).unwrap()).unwrap()
        })
        .collect()
}

#[test]
fn exact_frame_reader_returns_every_frame_of_a_long_gop_b_frame_stream() {
    let limits = Limits::default();
    let expected = reference_digests(&limits);
    let source = MemorySource::new(MP4.to_vec());
    let vector = block_on(VideoDecoderConformanceVector::from_mp4(
        "long-GOP H.264 High with B-frames",
        &source,
        Mp4DemuxerOptions::default(),
        1,
        configuration(&limits),
        &expected,
    ))
    .unwrap();
    assert_eq!(vector.samples.len(), 96);
    assert_eq!(vector.samples.iter().filter(|s| s.random_access).count(), 2);
    let report = verify_video_decoder_conformance(&SoftwareFactory, &vector, limits).unwrap();
    assert_eq!(report.access_patterns_verified, 3);
    assert!(report.frames_verified >= 96 * 3);
}
