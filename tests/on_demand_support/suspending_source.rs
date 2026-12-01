//! A [`ByteSource`] whose every read suspends once before completing, the
//! way a browser `fetch` or another network read does, so a caller that polls
//! a read once gets no answer. The on-demand integration tests reach it
//! through `on_demand_support`, and the `zvidlib` `playback` and
//! `zvidlib-container` `prefetch` unit tests include this file by path, which
//! is why it names only `zvidlib-core` types.

#![allow(dead_code)]

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll};

use zvidlib_core::io::{ByteSource, IoFuture, MemorySource};

/// Reads `bytes`, suspending once on each read, and counts the reads. Clones
/// share the bytes and the count.
#[derive(Clone)]
pub struct SuspendingSource {
    inner: Arc<MemorySource>,
    reads: Arc<AtomicUsize>,
}

impl SuspendingSource {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self {
            inner: Arc::new(MemorySource::new(bytes)),
            reads: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// How many reads this source and its clones have been asked for.
    pub fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }
}

impl ByteSource for SuspendingSource {
    fn len(&self) -> Option<u64> {
        self.inner.len()
    }

    fn read_at<'a>(&'a self, offset: u64, destination: &'a mut [u8]) -> IoFuture<'a, usize> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move {
            YieldOnce(false).await;
            self.inner.read_at(offset, destination).await
        })
    }
}

/// Pending on its first poll, after asking to be polled again, and ready on
/// the next.
struct YieldOnce(bool);

impl Future for YieldOnce {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            context.waker().wake_by_ref();
            Poll::Pending
        }
    }
}
