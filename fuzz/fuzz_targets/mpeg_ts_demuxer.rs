//! The MPEG-TS demuxer on arbitrary bytes (#1005): opening must never panic,
//! and every sample of every track it indexes must read back at its indexed
//! size.

#![no_main]

use libfuzzer_sys::fuzz_target;
use std::future::Future;
use std::task::{Context, Poll, Waker};
use zvidlib_container::MpegTsDemuxer;
use zvidlib_container::MpegTsDemuxerOptions;
use zvidlib_core::Limits;
use zvidlib_core::io::MemorySource;

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    match future.as_mut().poll(&mut context) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("in-memory reads never wait"),
    }
}

fuzz_target!(|data: &[u8]| {
    let source = MemorySource::new(data);
    let options = MpegTsDemuxerOptions {
        limits: Limits {
            max_allocation_bytes: 64 * 1024 * 1024,
            ..Limits::default()
        },
        max_samples_per_track: 100_000,
    };
    let Ok(demuxer) = block_on(MpegTsDemuxer::open(&source, options)) else {
        return;
    };
    for track in &demuxer.tracks {
        assert_eq!(track.presentation_order.len(), track.samples.len());
        for (index, sample) in track.samples.iter().enumerate() {
            let mut bytes = vec![0; sample.size as usize];
            block_on(track.read_sample_into(&source, index, &mut bytes))
                .expect("an indexed sample reads back");
        }
    }
});
