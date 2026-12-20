//! Encode-and-mux helpers shared by the native HEVC encoder tests.

use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_core::io::MemorySink;
use zvidlib_core::{
    CpuFrameSource, EncodedSample, FrameIndex, FrameSource, Orientation, VideoDimensions,
    VideoEncoder, VideoFrame,
};

/// Drives `future` to completion on the current thread.
pub fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}

/// Encodes every frame in `frames` in order, then flushes `encoder`.
pub fn encode_all(encoder: &mut dyn VideoEncoder, frames: &[VideoFrame]) -> Vec<EncodedSample> {
    let mut samples = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        samples.extend(
            block_on(encoder.encode(
                FrameIndex(index as u64),
                FrameSource::Cpu(CpuFrameSource {
                    frame,
                    orientation: Orientation::TopLeft,
                }),
            ))
            .unwrap(),
        );
    }
    samples.extend(block_on(encoder.finish()).unwrap());
    samples
}

/// `samples` from `encoder` muxed by `Mp4Muxer` into a single-track MP4.
pub fn mux(
    encoder: &dyn VideoEncoder,
    dimensions: VideoDimensions,
    samples: Vec<EncodedSample>,
) -> Vec<u8> {
    block_on(async {
        let mut muxer = Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: encoder.config().clone(),
                format: Mp4TrackFormat::Video(dimensions),
            }],
            1_000,
        )
        .await
        .unwrap();
        for sample in samples {
            muxer.write_sample(0, sample).await.unwrap();
        }
        muxer.finish().await.unwrap().into_inner()
    })
}
