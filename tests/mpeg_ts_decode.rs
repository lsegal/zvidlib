//! Issue #1005: H.264 and HEVC read from an MPEG transport stream decode
//! frame-accurately. Every frame zvidlib's software decoders return for an
//! exact read, in any order, is the frame FFmpeg decodes at that position.
//!
//! The fixtures are described in `crates/zvidlib-container/tests/mpeg_ts.rs`.
//! Each reference digest is the 64-bit FNV-1a hash of one frame of
//! `ffmpeg -i <fixture> -map 0:v:0 -fps_mode passthrough -f rawvideo -pix_fmt
//! yuv420p10le -`, in presentation order. The fixtures are 10-bit, which the
//! decoders return as planar Y'CbCr, so the comparison is bit for bit.
#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::task::{Context, Poll, Waker};

use zvidlib::io::MemorySource;
use zvidlib::{
    CancellationToken, CodecProfile, ColorRange, ExactFrameReader, FrameIndex, HardwarePreference,
    Limits, PixelFormat, TrackKind, VideoDecoderConfig, VideoDecoderFactory, VideoFrame,
};

const H264_AAC: &[u8] =
    include_bytes!("../crates/zvidlib-container/tests/fixtures/mpeg_ts/h264_aac.ts");
const HEVC_AC3: &[u8] =
    include_bytes!("../crates/zvidlib-container/tests/fixtures/mpeg_ts/hevc_ac3.m2ts");
const H264_WRAP: &[u8] =
    include_bytes!("../crates/zvidlib-container/tests/fixtures/mpeg_ts/h264_mp3_wrap.ts");

const H264_FRAMES: [u64; 30] = [
    0xf25686ac4bc91efa,
    0x42e22d8504c8c1fc,
    0x3d5a508874bfafed,
    0x3fdc7840880df848,
    0x4b0f7d3a4fd6f8b9,
    0xa0f1a78ba7b9fa99,
    0x941a94bf6b8c1947,
    0x5bab494893bd7c3e,
    0xcdd68d968908b360,
    0x98c57f3d4c47b537,
    0xd4e8e4d048f58aba,
    0x34db79706e3cb266,
    0x554eeaa4cee101b9,
    0x625ca75decd7e4a0,
    0xa50e68785b1c7461,
    0xcbf4d9671cc82066,
    0x01c006fcbe4f1536,
    0x69a06c235b5a4b16,
    0xab19e605927de9ba,
    0xfef687e5a5ee8701,
    0x7d29829f168abe28,
    0xee07741e4fb0d5af,
    0xb049590b4123cb67,
    0x322404e0e9b8ab21,
    0xad90d69af11eb4bc,
    0xcf59debf0b51ba3d,
    0x207c609faf12a110,
    0xea172261aa24ce32,
    0x7e6a0e6c17b65898,
    0x3ba0aaa6a7b77c9c,
];

const HEVC_FRAMES: [u64; 24] = [
    0x30494e57c43a8e10,
    0xecd807a2542a0854,
    0x2a115ea7edd132fc,
    0x4b9163d3d9fcc79f,
    0x07f2ad1c7f1db486,
    0x9fa92244c6c81c9f,
    0x3268808d5475ce52,
    0xfbcbb86c05b0b807,
    0x1326a46139ee46e3,
    0xbf123f1c00124c9b,
    0x05617d6c3eb5fa94,
    0x20c61f0255a33cd3,
    0xc2db1e7f164826f6,
    0xaf825fae98bd994d,
    0xb524e9c3e8e8c2a2,
    0x16a55b0f2af17aa3,
    0x5fa8556c505bb894,
    0xb9193a460c0a29bb,
    0xc8c6bdc4d614fd9c,
    0x25b3b7ae999eb6f0,
    0x3a3bcc54311f2bf7,
    0xa9cd5a01d2e684dd,
    0xbd014fd16f9152e3,
    0x0f182fc809ac3178,
];

/// `h264_mp3_wrap.ts`, whose timestamps pass 2^33 after its 13th frame.
const WRAP_FRAMES: [u64; 25] = [
    0x9bc0940bbe13a73c,
    0x9bc0940bbe13a73c,
    0x9bc0940bbe13a73c,
    0x913bc017d4987668,
    0x913bc017d4987668,
    0x913bc017d4987668,
    0x6b4184d5012ccb06,
    0x95bcab74827c248b,
    0x95bcab74827c248b,
    0x23e0ab7d0f9addf9,
    0xc76cde560626df13,
    0x8d4cf56bf96d0277,
    0x8d4cf56bf96d0277,
    0xf499c156aa4fbf79,
    0xf499c156aa4fbf79,
    0x4ae8aa8a3747ec84,
    0xac5ee2ca849823af,
    0xac5ee2ca849823af,
    0xd04ae19f2d783a63,
    0xb6733be60b34a63d,
    0x70ade7ee312c90be,
    0x70ade7ee312c90be,
    0xc40e868ef779b552,
    0x489f53881f22b741,
    0x489f53881f22b741,
];

fn block_on<F: Future>(future: F) -> F::Output {
    let mut boxed = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    match boxed.as_mut().poll(&mut context) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("unexpected pending future"),
    }
}

/// FNV-1a over the frame's active Y, U and V rows of little-endian 16-bit
/// samples, as FFmpeg's `rawvideo` output lays them out.
fn digest(frame: &VideoFrame) -> u64 {
    assert_eq!(frame.pixel_format, PixelFormat::Yuv420p10);
    let width = frame.dimensions.width as usize;
    let height = frame.dimensions.height as usize;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for (index, plane) in frame.planes.iter().enumerate() {
        let (columns, rows) = if index == 0 {
            (width * 2, height)
        } else {
            (width.div_ceil(2) * 2, height.div_ceil(2))
        };
        for row in 0..rows {
            for &byte in &plane.data[row * plane.stride..row * plane.stride + columns] {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    hash
}

fn reader(
    bytes: &[u8],
    profile: CodecProfile,
    factory: &dyn VideoDecoderFactory,
) -> (ExactFrameReader, usize) {
    let source = MemorySource::new(bytes);
    let limits = Limits::default();
    let media = block_on(zvidlib::container::open_media(&source, &limits)).unwrap();
    let video = media.first_track(TrackKind::Video).unwrap();
    let samples = block_on(video.to_encoded_video_samples(&source, &limits)).unwrap();
    let configuration = VideoDecoderConfig {
        codec: video.codec,
        profile,
        coded_dimensions: video.dimensions.unwrap(),
        output_format: PixelFormat::Yuv420p10,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: video.decoder_config.clone(),
    };
    let frames = video.presentation_order.len();
    (
        ExactFrameReader::new(factory, configuration, samples, limits).unwrap(),
        frames,
    )
}

/// Reads every frame out of order, so each read seeks, and then in order.
fn check((mut reader, frames): (ExactFrameReader, usize), expected: &[u64]) {
    assert_eq!(frames, expected.len());
    let cancellation = CancellationToken::new();
    let count = expected.len() as u64;
    let mut order: Vec<u64> = (0..count).map(|index| index * 7 % count).collect();
    order.reverse();
    order.extend(0..count);
    for index in order {
        let frame = reader.get(FrameIndex(index), &cancellation).unwrap();
        assert_eq!(
            digest(&frame),
            expected[index as usize],
            "frame {index} differs from FFmpeg's"
        );
    }
}

#[cfg(feature = "h264-decoder")]
#[test]
fn h264_from_a_transport_stream_decodes_frame_accurately() {
    let factory = zvidlib::native_h264_video_decoder_factory();
    check(
        reader(H264_AAC, CodecProfile::H264High10, &factory),
        &H264_FRAMES,
    );
}

#[cfg(feature = "hevc-decoder")]
#[test]
fn hevc_from_a_blu_ray_m2ts_decodes_frame_accurately() {
    let factory = zvidlib::native_hevc_video_decoder_factory();
    check(
        reader(HEVC_AC3, CodecProfile::HevcMain10, &factory),
        &HEVC_FRAMES,
    );
}

#[cfg(feature = "h264-decoder")]
#[test]
fn h264_whose_timestamps_wrap_decodes_frame_accurately() {
    let factory = zvidlib::native_h264_video_decoder_factory();
    check(
        reader(H264_WRAP, CodecProfile::H264High10, &factory),
        &WRAP_FRAMES,
    );
}

#[cfg(feature = "h264-decoder")]
#[test]
fn h264_cut_part_of_the_way_through_decodes_from_its_next_key_frame() {
    let factory = zvidlib::native_h264_video_decoder_factory();
    // A third of the way in, part of the way through a packet: the stream
    // resumes at the second GOP's IDR frame, FFmpeg's frame 12.
    let cut = &H264_AAC[H264_AAC.len() / 3 + 57..];
    check(
        reader(cut, CodecProfile::H264High10, &factory),
        &H264_FRAMES[12..],
    );
}

#[test]
fn audio_tracks_start_where_their_timestamps_place_them() {
    let source = MemorySource::new(H264_AAC);
    let limits = Limits::default();
    let (track, timing) =
        block_on(zvidlib::container::open_audio_track(&source, 0, &limits)).unwrap();
    assert_eq!(track.codec, zvidlib::Codec::Aac);
    // FFmpeg starts the AAC stream 1024 samples of priming before the first
    // video frame, so the track's start is trimmed by that much.
    let first = timing.edits.first().unwrap();
    assert_eq!(first.media_start, Some(1_024));
}
