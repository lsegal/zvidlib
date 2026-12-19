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
//! `fixtures/long_gop_mono_160x96.mp4` is the same check for a monochrome
//! (4:0:0) High-profile track: two 24-frame groups of pictures from
//! `libx264 -pix_fmt gray`, its `.sha256` hashing FFmpeg's luma alone
//! (`-vf extractplanes=y`).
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

/// A test track and FFmpeg's decode of it.
struct Case {
    name: &'static str,
    mp4: &'static [u8],
    ffmpeg: &'static str,
    /// The stream is 4:0:0: FFmpeg's hashes cover luma only, and the
    /// decoder's chroma must be neutral.
    monochrome: bool,
    frames: usize,
}

const LONG_GOP: Case = Case {
    name: "long-GOP H.264 High with B-frames",
    mp4: include_bytes!("fixtures/long_gop_bframes_160x96.mp4"),
    ffmpeg: include_str!("fixtures/long_gop_bframes_160x96.sha256"),
    monochrome: false,
    frames: 96,
};

const MONOCHROME: Case = Case {
    name: "long-GOP H.264 High 4:0:0 with B-frames",
    mp4: include_bytes!("fixtures/long_gop_mono_160x96.mp4"),
    ffmpeg: include_str!("fixtures/long_gop_mono_160x96.sha256"),
    monochrome: true,
    frames: 48,
};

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
fn reference_digests(case: &Case, limits: &Limits) -> Vec<FrameDigest> {
    let source = MemorySource::new(case.mp4.to_vec());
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
    let ffmpeg: Vec<&str> = case.ffmpeg.lines().collect();
    assert_eq!(pictures.len(), ffmpeg.len());
    pictures
        .iter()
        .zip(ffmpeg)
        .enumerate()
        .map(|(index, (picture, want))| {
            let hashed = if case.monochrome {
                assert!(
                    picture.planes[1..].iter().flatten().all(|&s| s == 128),
                    "picture {index} has non-neutral chroma"
                );
                picture.planes[0].clone()
            } else {
                picture.planes.concat()
            };
            let got: String = sha256(&hashed)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(got, want, "picture {index} differs from FFmpeg");
            FrameDigest::from_frame(&picture_to_rgba(picture, limits).unwrap()).unwrap()
        })
        .collect()
}

fn verify_exact_frames(case: &Case) {
    let limits = Limits::default();
    let expected = reference_digests(case, &limits);
    let source = MemorySource::new(case.mp4.to_vec());
    let vector = block_on(VideoDecoderConformanceVector::from_mp4(
        case.name,
        &source,
        Mp4DemuxerOptions::default(),
        1,
        configuration(&limits),
        &expected,
    ))
    .unwrap();
    assert_eq!(vector.samples.len(), case.frames);
    assert_eq!(vector.samples.iter().filter(|s| s.random_access).count(), 2);
    let report = verify_video_decoder_conformance(&SoftwareFactory, &vector, limits).unwrap();
    assert_eq!(report.access_patterns_verified, 3);
    assert!(report.frames_verified >= case.frames as u64 * 3);
}

#[test]
fn exact_frame_reader_returns_every_frame_of_a_long_gop_b_frame_stream() {
    verify_exact_frames(&LONG_GOP);
}

#[test]
fn exact_frame_reader_returns_every_frame_of_a_monochrome_stream() {
    verify_exact_frames(&MONOCHROME);
}
