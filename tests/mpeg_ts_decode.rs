//! Issue #1005: H.264 and HEVC read from an MPEG transport stream decode
//! frame-accurately. Every frame zvidlib's software decoders return for an
//! exact read, in any order, is the frame FFmpeg decodes at that position.
//!
//! The fixtures are described in `crates/zvidlib-container/tests/mpeg_ts.rs`.
//! Each reference digest is the 64-bit FNV-1a hash of one frame of
//! `ffmpeg -i <fixture> -map 0:v:0 -fps_mode passthrough -f rawvideo -pix_fmt
//! yuv420p -`, in presentation order.
#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::task::{Context, Poll, Waker};

use zvidlib::io::MemorySource;
use zvidlib::{
    CancellationToken, CodecProfile, ColorRange, ExactFrameReader, FrameIndex,
    HardwarePreference, Limits, PixelFormat, TrackKind, VideoDecoderConfig, VideoDecoderFactory,
    VideoFrame,
};

const H264_AAC: &[u8] =
    include_bytes!("../crates/zvidlib-container/tests/fixtures/mpeg_ts/h264_aac.ts");
const HEVC_AC3: &[u8] =
    include_bytes!("../crates/zvidlib-container/tests/fixtures/mpeg_ts/hevc_ac3.m2ts");

const H264_FRAMES: [u64; 30] = [
    0xb1aa0ce0fb89fac3,
    0xcc853d00ca1ab685,
    0xe9f5169ffc87ab7a,
    0x82dcbdfe48536348,
    0xd070d33785a158f4,
    0x1ccb96a8b7e06aa1,
    0x01717df6ad535061,
    0xd05745bcfd3f4246,
    0xc1f9415549ba64ab,
    0xac087774cac6bf74,
    0x09d0cd130a4ee84f,
    0x0588d0dbd374dc2c,
    0x5727b959d9c1b5da,
    0x0c7c3847454aa7a0,
    0x45b82cd730fb3b64,
    0xdbf57b7995070fb6,
    0xea80f1c799211799,
    0xff6badd721a4bd38,
    0x90e867d9d277aeae,
    0xa65122c8d295b82c,
    0xd6bdaf08aee744dc,
    0x5f9c926eacbdec79,
    0x83d0ab6b82916f32,
    0x5c05ed576eae9f33,
    0x81ef86374a357f43,
    0xc0c36983ca471d6f,
    0xec6aae559acb89ef,
    0xd9d51c0815c56d92,
    0xd1c46dd8e164a4b4,
    0x2272aa687799532e,
];

const HEVC_FRAMES: [u64; 24] = [
    0x5107eacb98fa473b,
    0xeb5d996acadf725d,
    0xae44c92392a9dad5,
    0x32762e9fb9207081,
    0x38a240bf735909d3,
    0x677b1d9825100371,
    0x6240a3c2345cede5,
    0xc1c6eb4042229525,
    0x8a67f08bc82de545,
    0xce34265019f28d2b,
    0xe7d6970fe89a8b2b,
    0x649ac6a4e2ad994b,
    0xcde505420eabf21a,
    0xeafe1463cab5cd2d,
    0x69f5183455aa2d82,
    0x9c61b59df74cdc70,
    0xf081f7585d7f80c3,
    0xdeeb3ff05dbb64c3,
    0xba3e84dc519db7d1,
    0x8b9d98145955fd76,
    0xfbcc453c775fc1e1,
    0x1f20d1e20e0824f0,
    0xaeb13b70ab4cfa34,
    0x073c5167ec4a4247,
];

fn block_on<F: Future>(future: F) -> F::Output {
    let mut boxed = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    match boxed.as_mut().poll(&mut context) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("unexpected pending future"),
    }
}

/// FNV-1a over the frame's active Y, U and V rows, as FFmpeg's `rawvideo`
/// output lays them out.
fn digest(frame: &VideoFrame) -> u64 {
    assert_eq!(frame.pixel_format, PixelFormat::Yuv420p8);
    let width = frame.dimensions.width as usize;
    let height = frame.dimensions.height as usize;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for (index, plane) in frame.planes.iter().enumerate() {
        let (columns, rows) = if index == 0 {
            (width, height)
        } else {
            (width.div_ceil(2), height.div_ceil(2))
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
    bytes: &'static [u8],
    profile: CodecProfile,
    factory: &dyn VideoDecoderFactory,
) -> ExactFrameReader {
    let source = MemorySource::new(bytes);
    let limits = Limits::default();
    let media = block_on(zvidlib::container::open_media(&source, &limits)).unwrap();
    let video = media.first_track(TrackKind::Video).unwrap();
    let samples = block_on(video.to_encoded_video_samples(&source, &limits)).unwrap();
    let configuration = VideoDecoderConfig {
        codec: video.codec,
        profile,
        coded_dimensions: video.dimensions.unwrap(),
        output_format: PixelFormat::Yuv420p8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: video.decoder_config.clone(),
    };
    ExactFrameReader::new(factory, configuration, samples, limits).unwrap()
}

/// Reads every frame out of order, so each read seeks, and then in order.
fn check(mut reader: ExactFrameReader, expected: &[u64]) {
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
        reader(H264_AAC, CodecProfile::H264High, &factory),
        &H264_FRAMES,
    );
}

#[cfg(feature = "hevc-decoder")]
#[test]
fn hevc_from_a_blu_ray_m2ts_decodes_frame_accurately() {
    let factory = zvidlib::native_hevc_video_decoder_factory();
    check(
        reader(HEVC_AC3, CodecProfile::HevcMain, &factory),
        &HEVC_FRAMES,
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
