//! Helpers shared by this crate's integration tests.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib_container::{FrameDigest, Mp4DemuxerOptions, VideoDecoderConformanceVector};
use zvidlib_core::io::MemorySource;
use zvidlib_core::{
    Codec, CodecProfile, ColorRange, HardwarePreference, Limits, PixelFormat, VideoDecoderConfig,
    VideoDimensions,
};

/// Drives `future` to completion on the current thread.
pub fn block_on<T>(future: impl Future<Output = T>) -> T {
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

/// The bundled 1080p HEVC Main sample with its expected RGBA frame digests,
/// configured for the software decoder.
pub fn bundled_vector() -> VideoDecoderConformanceVector {
    let expected = include_str!(
        "../../../zvidlib-hevc-decoder/tests/fixtures/big_buck_bunny_hevc_rgba.sha256"
    )
    .lines()
    .map(|line| {
        let (_, digest) = line.split_once(' ').unwrap();
        FrameDigest::from_hex(digest).unwrap()
    })
    .collect::<Vec<_>>();
    let limits = Limits::default();
    let source =
        MemorySource::new(include_bytes!("../../../../examples/media/BigBuckBunny.mp4").to_vec());
    block_on(VideoDecoderConformanceVector::from_mp4(
        "bundled HEVC Main sample",
        &source,
        Mp4DemuxerOptions::default(),
        1,
        VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: VideoDimensions::new(1920, 1080, &limits).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: Vec::new(),
        },
        &expected,
    ))
    .unwrap()
}
