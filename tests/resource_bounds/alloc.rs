//! A global allocator that counts live bytes, remembers the peak since the
//! last [`reset`], and refuses any allocation that would take the live total
//! past a cap.
//!
//! A refused allocation either surfaces as an `Err` from a fallible
//! reservation or aborts the process through `handle_alloc_error`. Either way
//! the case has already lost: [`exceeded`] reports it, and on Unix the
//! allocator writes the case and the refused size to stderr before returning,
//! so an abort still says what it was doing. Every case runs in its own child
//! process, so an abort costs only that case.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub struct Tracking;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CAP: AtomicUsize = AtomicUsize::new(usize::MAX);
static EXCEEDED: AtomicBool = AtomicBool::new(false);
static ITERATION: AtomicUsize = AtomicUsize::new(usize::MAX);

unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !reserve(layout.size()) {
            return std::ptr::null_mut();
        }
        let pointer = unsafe { System.alloc(layout) };
        if pointer.is_null() {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !reserve(layout.size()) {
            return std::ptr::null_mut();
        }
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if pointer.is_null() {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() && !reserve(new_size - layout.size()) {
            return std::ptr::null_mut();
        }
        let moved = unsafe { System.realloc(pointer, layout, new_size) };
        if moved.is_null() {
            if new_size > layout.size() {
                LIVE.fetch_sub(new_size - layout.size(), Ordering::Relaxed);
            }
        } else if new_size < layout.size() {
            LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
        }
        moved
    }
}

/// Adds `size` to the live total, or refuses it when that would pass the cap.
fn reserve(size: usize) -> bool {
    let live = LIVE.fetch_add(size, Ordering::Relaxed).saturating_add(size);
    if live > CAP.load(Ordering::Relaxed) {
        LIVE.fetch_sub(size, Ordering::Relaxed);
        if !EXCEEDED.swap(true, Ordering::Relaxed) {
            report_refusal(size, live);
        }
        return false;
    }
    PEAK.fetch_max(live, Ordering::Relaxed);
    true
}

/// Live bytes right now.
pub fn live() -> usize {
    LIVE.load(Ordering::Relaxed)
}

/// Starts a measurement: the peak restarts at the current live total, and
/// nothing may allocate more than `budget` bytes on top of it.
pub fn reset(budget: usize) -> usize {
    let baseline = live();
    EXCEEDED.store(false, Ordering::Relaxed);
    PEAK.store(baseline, Ordering::Relaxed);
    CAP.store(baseline.saturating_add(budget), Ordering::Relaxed);
    baseline
}

/// Ends a measurement, lifting the cap, and returns the peak above
/// `baseline` and whether any allocation was refused.
pub fn finish(baseline: usize) -> (usize, bool) {
    CAP.store(usize::MAX, Ordering::Relaxed);
    (
        PEAK.load(Ordering::Relaxed).saturating_sub(baseline),
        EXCEEDED.load(Ordering::Relaxed),
    )
}

/// The mutation iteration running now, which a refusal report names.
pub fn set_iteration(iteration: usize) {
    ITERATION.store(iteration, Ordering::Relaxed);
}

/// Writes the refusal to stderr without allocating, so the parent can say
/// which allocation broke the bound even when the child then aborts.
#[cfg(unix)]
fn report_refusal(size: usize, live: usize) {
    use std::fmt::Write as _;
    use std::io::Write as _;
    use std::os::fd::FromRawFd;

    struct Stack {
        bytes: [u8; 160],
        len: usize,
    }
    impl std::fmt::Write for Stack {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            let end = (self.len + text.len()).min(self.bytes.len());
            let taken = end - self.len;
            self.bytes[self.len..end].copy_from_slice(&text.as_bytes()[..taken]);
            self.len = end;
            Ok(())
        }
    }
    let mut message = Stack {
        bytes: [0; 160],
        len: 0,
    };
    let iteration = ITERATION.load(Ordering::Relaxed);
    let _ = if iteration == usize::MAX {
        writeln!(
            message,
            "resource-bounds: refused an allocation of {size} bytes (live would be {live})"
        )
    } else {
        writeln!(
            message,
            "resource-bounds: refused an allocation of {size} bytes (live would be {live}) at iteration {iteration}"
        )
    };
    // Stderr is file descriptor 2 for the life of the process; the
    // `ManuallyDrop` keeps it open.
    let mut stderr = std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(2) });
    let _ = stderr.write_all(&message.bytes[..message.len]);
}

#[cfg(not(unix))]
fn report_refusal(_: usize, _: usize) {}
