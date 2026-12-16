//! A bounded preview tier over a track: one shrunk picture every *N* frames.
//!
//! [`ExactFrameReader`] answers "which frame is this" exactly, and issue #395
//! measured what that costs at an arbitrary point of a track that codes its
//! frames as one long group of pictures: the reader must decode every sample
//! from the nearest random-access point, and on a 1080p HEVC track with one such
//! point the last frame is over a second of hardware decode away. No arrangement
//! of one decoder reaches 50 ms when the frame depends on 767 others.
//!
//! What reaches 50 ms is a picture that was decoded already. A [`PreviewIndex`]
//! decodes the track once, in the background, on a decoder of its own, and keeps
//! every `stride`-th frame shrunk by [`PreviewOptions::scale`]. A drag then
//! draws the nearest kept picture the moment the pointer moves - a lookup and a
//! clone, no decoding at all - while a reader goes after the exact frame
//! underneath it and replaces the preview when it lands. The two answer
//! different questions: this one is "what is at this point of the movie", which
//! a scrub asks continuously and needs immediately, and the reader's is "which
//! frame is the pointer on", which a committed scrub needs exactly and can wait
//! for.
//!
//! It is a *tier*, not a replacement: it costs one decode pass over the track
//! and a bounded amount of memory, it is never frame-exact, and a caller that
//! only ever asks for exact frames should not build one. The pass runs forwards
//! from frame zero, which is the only order that is one pass rather than one
//! walk per preview: each request continues from where the last left the reader.
//! Until it reaches a point, a lookup there falls back to the nearest earlier
//! preview, so the picture is progressively right rather than absent.
//!
//! # What is portable, and what the driver is
//!
//! The pass is a loop, and a loop needs somewhere to run. On native that is a
//! thread of its own, which [`PreviewIndex`] owns and which is why it is gated
//! to non-`wasm32` targets. A browser has no thread to give it, so issue #432
//! split this module in two. Everything the loop *operates on* is portable and
//! lives here: [`PreviewOptions`] and the stride it derives, the
//! [`PreviewStore`] of pictures with its nearest-with-fallback lookup, and the
//! [`PreviewPass`] cursor that says which frame the next preview is of and what
//! becomes of the picture once something has decoded it. Only the driver is
//! native-only - [`PreviewIndex`]'s thread here, against an idle-callback slice
//! in `crate::web_previews` for the browser. Both fill the same store, and a
//! [`PreviewStore`] is what [`ExactFrameReader::seek`] answers from on either
//! target.
//!
//! [`ExactFrameReader::seek`]: crate::codec::ExactFrameReader::seek

use std::sync::{Arc, Mutex};

use crate::api::{Limits, Result};
use crate::codec::SeekPreviewSource;
use crate::media::{PixelFormat, Plane, VideoDimensions, VideoFrame};
use crate::timeline::FrameIndex;

#[cfg(not(target_arch = "wasm32"))]
use std::thread::{self, JoinHandle};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

use crate::api::{Error, ErrorKind};
#[cfg(not(target_arch = "wasm32"))]
use crate::codec::{
    CancellationToken, EncodedVideoSample, ExactFrameReader, VideoDecoderConfig,
    VideoDecoderFactory,
};

/// How the index trades memory and pass length against how fine the scrub is.
///
/// Every field has a defensible default and a reason a caller would change it,
/// which is why this is a struct rather than three arguments: a 4K source wants
/// a smaller [`scale`](Self::scale) than a 480p one, a long documentary wants
/// fewer previews per second than a short clip, and an embedded caller wants a
/// smaller [`budget_bytes`](Self::budget_bytes) than a desktop editor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreviewOptions {
    /// The source's frame rate, which is what turns
    /// [`previews_per_second`](Self::previews_per_second) into a frame stride.
    pub frames_per_second: u64,
    /// How far each preview is shrunk on each axis.
    ///
    /// A preview is drawn stretched back over the whole video quad, so this is a
    /// resolution the picture is recognizable at rather than one it is sharp at:
    /// a quarter on each axis is a sixteenth of the memory and reads as the right
    /// shot on a 1080p source. The exact frame replaces it shortly anyway.
    pub scale: u32,
    /// How many previews a second of playback gets, when memory allows it.
    ///
    /// Closer together is a finer scrub but a longer pass - every preview is a
    /// full-resolution picture the reader has to convert before it can be shrunk,
    /// and until the pass reaches the far end of the track a lookup there falls
    /// back to an earlier picture. Half a second apart is about as coarse as a
    /// scrub can be before the picture stops answering "which shot is this".
    pub previews_per_second: u64,
    /// A ceiling on what the whole index may hold.
    ///
    /// The stride follows from this and the track length rather than being fixed,
    /// so a long track keeps fewer, further-apart previews instead of growing
    /// without bound. At a quarter scale a 1080p preview is 480x270x4 bytes, so
    /// the default holds about 129 of them.
    pub budget_bytes: u64,
}

impl PreviewOptions {
    /// The defaults, for a source running at `frames_per_second`.
    pub fn for_frame_rate(frames_per_second: u64) -> Self {
        Self {
            frames_per_second,
            scale: 4,
            previews_per_second: 2,
            budget_bytes: 64 << 20,
        }
    }

    /// How many frames apart the previews are: [`previews_per_second`] of
    /// playback, or further apart when that many would not fit in the budget.
    ///
    /// [`previews_per_second`]: Self::previews_per_second
    pub fn stride(&self, dimensions: &VideoDimensions, frame_count: u64) -> u64 {
        let bytes = self.preview_bytes(dimensions).max(1);
        let affordable = (self.budget_bytes / bytes).max(1);
        let budgeted = frame_count.div_ceil(affordable);
        let wanted = self
            .frames_per_second
            .div_ceil(self.previews_per_second.max(1));
        budgeted.max(wanted).max(1)
    }

    /// What one preview of a `dimensions` source costs in memory.
    pub fn preview_bytes(&self, dimensions: &VideoDimensions) -> u64 {
        let scale = self.scale.max(1);
        let width = u64::from(dimensions.width.div_ceil(scale).max(1));
        let height = u64::from(dimensions.height.div_ceil(scale).max(1));
        width * height * 4
    }
}

/// The previews decoded so far, and how far apart they are.
struct Store {
    stride: u64,
    /// One slot per preview position, filled in as the background pass reaches it.
    slots: Vec<Option<VideoFrame>>,
}

impl Store {
    /// The kept picture closest to `frame`, preferring the one at or before it.
    ///
    /// A lookup ahead of where the pass has reached gets the newest picture
    /// behind it rather than nothing, which is what makes the index useful while
    /// it is still being built.
    fn nearest(&self, frame: u64) -> Option<VideoFrame> {
        self.nearest_at(frame).map(|(_, preview)| preview)
    }

    /// [`Self::nearest`], with the frame the picture it returned is actually of.
    fn nearest_at(&self, frame: u64) -> Option<(FrameIndex, VideoFrame)> {
        if self.slots.is_empty() {
            return None;
        }
        let slot = ((frame / self.stride) as usize).min(self.slots.len() - 1);
        for distance in 0..self.slots.len() {
            if distance <= slot {
                if let Some(preview) = self.slots[slot - distance].as_ref() {
                    return Some((self.frame_of(slot - distance), preview.clone()));
                }
            }
            if distance > 0 {
                if let Some(preview) = self.slots.get(slot + distance).and_then(Option::as_ref) {
                    return Some((self.frame_of(slot + distance), preview.clone()));
                }
            }
        }
        None
    }

    fn frame_of(&self, slot: usize) -> FrameIndex {
        FrameIndex(slot as u64 * self.stride)
    }
}

/// The pictures a preview pass has decoded so far, shared between whatever is
/// filling them in and whatever is answering seeks from them.
///
/// This is the half of the tier a seek touches, and it is portable because a
/// seek is: it locks, searches an array and clones a picture, and it neither
/// decodes nor waits on a decoder. Cloning a handle shares the pictures rather
/// than copying them, which is what lets a reader start answering seeks while
/// the pass is still walking the track.
#[derive(Clone)]
pub struct PreviewStore {
    store: Arc<Mutex<Store>>,
}

impl PreviewStore {
    /// The kept picture closest to `frame`, or `None` while the pass has decoded
    /// nothing.
    ///
    /// This is a lock, a search and a clone of an already-decoded picture.
    /// Nothing here decodes, and nothing here waits on the decoder, so it is safe
    /// to call from an event loop.
    pub fn nearest(&self, frame: u64) -> Option<VideoFrame> {
        self.store.lock().ok()?.nearest(frame)
    }

    /// [`Self::nearest`], with the frame the picture it returned is actually of.
    ///
    /// This is [`SeekPreviewSource::nearest_at`] as an inherent method, so a
    /// caller holding a concrete store - the browser's wasm bindings do - reads
    /// it without importing the trait.
    pub fn nearest_at(&self, frame: FrameIndex) -> Option<(FrameIndex, VideoFrame)> {
        self.store.lock().ok()?.nearest_at(frame.0)
    }

    /// How many of the pass's positions are filled, out of how many there are.
    pub fn coverage(&self) -> (usize, usize) {
        match self.store.lock() {
            Ok(store) => (
                store.slots.iter().filter(|slot| slot.is_some()).count(),
                store.slots.len(),
            ),
            Err(_) => (0, 0),
        }
    }

    /// How many frames apart the previews in this store are.
    pub fn stride(&self) -> u64 {
        self.store.lock().map(|store| store.stride).unwrap_or(1)
    }
}

/// A [`PreviewStore`] is what [`ExactFrameReader::seek`] answers a position
/// from, and the reader reaches it through this trait rather than by name: the
/// reader is portable, and until issue #432 the only implementation was not.
/// The store is portable now, and both drivers - [`PreviewIndex`]'s thread and
/// the browser's idle callback - fill one of these.
///
/// [`ExactFrameReader::seek`]: crate::codec::ExactFrameReader::seek
impl SeekPreviewSource for PreviewStore {
    fn nearest_at(&self, frame: FrameIndex) -> Option<(FrameIndex, VideoFrame)> {
        PreviewStore::nearest_at(self, frame)
    }
}

/// The portable half of a preview pass: which frame the next preview is of, and
/// what becomes of the picture once something has decoded it.
///
/// What is *not* here is the loop. The pass walks forwards one preview at a
/// time and something has to advance it: a thread on native ([`PreviewIndex`]),
/// an idle callback in a browser (`crate::web_previews`). Both drive this, so
/// the stride derivation, the slot bookkeeping and the shrink are written once
/// and a browser preview is the same picture a native one is.
pub struct PreviewPass {
    store: PreviewStore,
    options: PreviewOptions,
    stride: u64,
    slots: usize,
    next_slot: usize,
}

impl PreviewPass {
    /// A pass over `frame_count` frames of a `dimensions` source, with the
    /// stride [`PreviewOptions::stride`] derives from the two.
    pub fn new(options: PreviewOptions, dimensions: &VideoDimensions, frame_count: u64) -> Self {
        let frame_count = frame_count.max(1);
        let stride = options.stride(dimensions, frame_count);
        let slots = frame_count.div_ceil(stride) as usize;
        Self {
            store: PreviewStore {
                store: Arc::new(Mutex::new(Store {
                    stride,
                    slots: vec![None; slots],
                })),
            },
            options,
            stride,
            slots,
            next_slot: 0,
        }
    }

    /// A handle on the pictures, for whatever answers seeks from them.
    pub fn store(&self) -> PreviewStore {
        self.store.clone()
    }

    /// How many frames apart this pass's previews are.
    pub fn stride(&self) -> u64 {
        self.stride
    }

    /// The frame the next preview is of, or `None` once the pass has visited
    /// every position.
    pub fn next_frame(&self) -> Option<FrameIndex> {
        (self.next_slot < self.slots).then(|| FrameIndex(self.next_slot as u64 * self.stride))
    }

    /// Shrinks `picture` into the position [`next_frame`](Self::next_frame)
    /// named, and advances past it.
    ///
    /// A picture that cannot be shrunk leaves its slot empty, exactly as a frame
    /// that would not decode does: the index is an optimization, and a gap in it
    /// costs a fallback to the neighbor rather than an error the caller has to
    /// show.
    pub fn accept(&mut self, picture: &VideoFrame, limits: &Limits) {
        let slot = self.next_slot;
        self.skip();
        if slot >= self.slots {
            return;
        }
        let Ok(preview) = shrink(picture, self.options.scale, limits) else {
            return;
        };
        if let Ok(mut store) = self.store.store.lock() {
            store.slots[slot] = Some(preview);
        }
    }

    /// Advances past a position whose frame would not decode, leaving its slot
    /// empty.
    pub fn skip(&mut self) {
        self.next_slot = self.next_slot.saturating_add(1);
    }
}

/// A background pass over a track that keeps a shrunk picture every `stride`
/// frames.
///
/// Dropping the index cancels the pass and joins its thread.
#[cfg(not(target_arch = "wasm32"))]
pub struct PreviewIndex {
    store: PreviewStore,
    cancellation: CancellationToken,
    worker: Option<JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PreviewIndex {
    /// Starts the pass over `samples`, on a decoder of its own.
    ///
    /// The decoder is separate on purpose: sharing a caller's
    /// [`ExactFrameReader`] would make every preview the index decodes a seek
    /// that reader has to undo, and the two want opposite things from it - the
    /// index walks forwards once and never goes back, a scrub jumps.
    ///
    /// Every sample is counted as a presentation frame, which holds for an MP4
    /// track. A track with decode-only samples, such as a VP8 WebM track's
    /// hidden alternate references, wants
    /// [`with_frame_count`](Self::with_frame_count) instead.
    pub fn new(
        factory: &dyn VideoDecoderFactory,
        configuration: VideoDecoderConfig,
        samples: Vec<EncodedVideoSample>,
        limits: Limits,
        options: PreviewOptions,
    ) -> Result<Self> {
        let frame_count = samples.len() as u64;
        Self::with_frame_count(
            factory,
            configuration,
            samples,
            frame_count,
            limits,
            options,
        )
    }

    /// [`Self::new`], over the track's first `frame_count` presentation frames.
    ///
    /// Issue #543: a decode-only sample takes an identity past the last
    /// presentation frame (see [`Track::to_encoded_video_samples`]), and
    /// asking for it never produces a picture. Counting it would plan slots no
    /// decode fills and space the rest further apart, so a caller with such a
    /// track passes `presentation_order.len()` here.
    ///
    /// [`Track::to_encoded_video_samples`]: crate::Track::to_encoded_video_samples
    pub fn with_frame_count(
        factory: &dyn VideoDecoderFactory,
        configuration: VideoDecoderConfig,
        samples: Vec<EncodedVideoSample>,
        frame_count: u64,
        limits: Limits,
        options: PreviewOptions,
    ) -> Result<Self> {
        let pass = PreviewPass::new(options, &configuration.coded_dimensions, frame_count);
        let store = pass.store();
        // The pass never asks for a frame twice, so it asks for every preview as
        // a step rather than a destination (see `build`) and keeps the caller's
        // cache limit. #374 had to shrink `max_cached_frames` to 1 here instead,
        // because the tail was the reader's and not the request's; #402 moved it
        // to the request, which is what let this go back to the limits it was
        // handed.
        let reader = ExactFrameReader::new(factory, configuration, samples, limits)?;
        let cancellation = CancellationToken::new();
        let worker_cancellation = cancellation.clone();
        let worker = thread::Builder::new()
            .name("zvidlib-preview-index".to_string())
            .spawn(move || {
                build(reader, pass, &worker_cancellation);
            })
            .map_err(thread_error)?;
        Ok(Self {
            store,
            cancellation,
            worker: Some(worker),
        })
    }

    /// How many of the index's positions the background pass has filled, out of
    /// how many there are.
    ///
    /// A caller that wants the whole track covered before it shows a scrub bar
    /// polls this, or calls [`wait_for_coverage`](Self::wait_for_coverage); one
    /// that is happy to draw a progressively better picture ignores it.
    pub fn coverage(&self) -> (usize, usize) {
        self.store.coverage()
    }

    /// Blocks until the background pass has visited every position.
    ///
    /// The pass leaves a slot empty when its frame will not decode, so this
    /// returns once nothing more is coming rather than once every slot is full,
    /// and it returns immediately on a canceled index.
    pub fn wait_for_coverage(&self) {
        while let Some(worker) = self.worker.as_ref() {
            if worker.is_finished() {
                return;
            }
            // The pass is decode-bound and takes seconds, so polling it is a
            // millisecond of latency on a wait measured in thousands of them,
            // against a spin that would take a core away from the decode.
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// The kept picture closest to `frame`, or `None` while the pass has decoded
    /// nothing.
    ///
    /// This is a lock, a search and a clone of an already-decoded picture.
    /// Nothing here decodes, and nothing here waits on the decoder, so it is safe
    /// to call from an event loop.
    pub fn nearest(&self, frame: u64) -> Option<VideoFrame> {
        self.store.nearest(frame)
    }

    /// A handle on the pictures, for a reader that answers seeks from them
    /// without owning the index.
    pub fn store(&self) -> PreviewStore {
        self.store.clone()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl SeekPreviewSource for PreviewIndex {
    fn nearest_at(&self, frame: FrameIndex) -> Option<(FrameIndex, VideoFrame)> {
        self.store.nearest_at(frame)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for PreviewIndex {
    fn drop(&mut self) {
        self.cancellation.cancel();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// What [`PreviewIndex::new`] reports when the OS will not start its thread.
///
/// A function of its own rather than a closure at the call site, because a
/// thread spawn only fails when the process is out of threads or memory, which
/// no test can arrange; this way the message is still exercised.
#[cfg(not(target_arch = "wasm32"))]
fn thread_error(error: std::io::Error) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        format!("could not start the preview index thread: {error}"),
    )
}

/// Walks the track once, forwards, keeping a shrunk copy of every `stride`-th
/// frame.
#[cfg(not(target_arch = "wasm32"))]
fn build(mut reader: ExactFrameReader, mut pass: PreviewPass, cancellation: &CancellationToken) {
    let limits = Limits::default();
    while let Some(frame) = pass.next_frame() {
        if cancellation.is_canceled() {
            return;
        }
        // A preview that cannot be decoded leaves its slot empty and the pass
        // carries on: the index is an optimization, and a gap in it costs a
        // fallback to the neighbor rather than an error the caller has to show.
        //
        // A step, not a destination: this pass walks forwards and never comes
        // back, so the frames behind each preview would be converted at full
        // resolution for nobody.
        let Ok(picture) = reader.get_step(frame, cancellation) else {
            pass.skip();
            continue;
        };
        pass.accept(&picture, &limits);
    }
}

/// Averages `scale` x `scale` blocks of an RGBA frame into one pixel each.
///
/// Averaging rather than dropping pixels is what keeps a preview readable at a
/// quarter scale: point sampling a 1080p frame down to 480x270 aliases hard on
/// exactly the detail - faces, edges, text - that says which shot this is.
pub fn shrink(frame: &VideoFrame, scale: u32, limits: &Limits) -> Result<VideoFrame> {
    if frame.pixel_format != PixelFormat::Rgba8 || frame.planes.len() != 1 {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "a preview can only be made from a single-plane RGBA frame",
        ));
    }
    let source = &frame.planes[0];
    let source_width = frame.dimensions.width as usize;
    let source_height = frame.dimensions.height as usize;
    let scale = scale.max(1) as usize;
    let width = source_width.div_ceil(scale).max(1);
    let height = source_height.div_ceil(scale).max(1);
    let stride = width * 4;
    let mut data = vec![0_u8; stride * height];
    for y in 0..height {
        for x in 0..width {
            let mut totals = [0_u32; 4];
            let mut count = 0_u32;
            for block_y in 0..scale {
                let source_y = y * scale + block_y;
                if source_y >= source_height {
                    break;
                }
                for block_x in 0..scale {
                    let source_x = x * scale + block_x;
                    if source_x >= source_width {
                        break;
                    }
                    let offset = source_y * source.stride + source_x * 4;
                    for (total, channel) in totals.iter_mut().zip(&source.data[offset..offset + 4])
                    {
                        *total += u32::from(*channel);
                    }
                    count += 1;
                }
            }
            let offset = y * stride + x * 4;
            for (channel, total) in data[offset..offset + 4].iter_mut().zip(totals) {
                *channel = (total / count.max(1)) as u8;
            }
        }
    }
    VideoFrame::new(
        VideoDimensions::new(width as u32, height as u32, limits)?,
        PixelFormat::Rgba8,
        frame.color_range,
        vec![Plane { data, stride }],
        limits,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::ColorRange;

    const SCALE: u32 = 4;

    fn options() -> PreviewOptions {
        PreviewOptions::for_frame_rate(24)
    }

    fn rgba(width: u32, height: u32, fill: impl Fn(u32, u32) -> [u8; 4]) -> VideoFrame {
        let stride = width as usize * 4;
        let mut data = vec![0_u8; stride * height as usize];
        for y in 0..height {
            for x in 0..width {
                let offset = y as usize * stride + x as usize * 4;
                data[offset..offset + 4].copy_from_slice(&fill(x, y));
            }
        }
        VideoFrame::new(
            VideoDimensions::new(width, height, &Limits::default()).unwrap(),
            PixelFormat::Rgba8,
            ColorRange::Limited,
            vec![Plane { data, stride }],
            &Limits::default(),
        )
        .unwrap()
    }

    /// A preview is the source averaged down, not point-sampled: a block that is half black and
    /// half white has to come out gray, or a scrub over fine detail flickers between the two
    /// pixels the sampling happens to land on.
    #[test]
    fn a_preview_averages_the_block_it_replaces() {
        let frame = rgba(SCALE * 2, SCALE, |x, _| {
            if x % 2 == 0 {
                [0, 0, 0, 0]
            } else {
                [255, 255, 255, 255]
            }
        });
        let preview = shrink(&frame, SCALE, &Limits::default()).unwrap();
        assert_eq!(preview.dimensions.width, 2);
        assert_eq!(preview.dimensions.height, 1);
        assert_eq!(&preview.planes[0].data[..4], &[127, 127, 127, 127]);
        assert_eq!(&preview.planes[0].data[4..8], &[127, 127, 127, 127]);
    }

    /// A source whose size is not a multiple of the scale still produces a whole preview, with
    /// its edge pixels averaged over the part-block that exists rather than over zeroes.
    #[test]
    fn a_preview_covers_a_source_the_scale_does_not_divide() {
        let frame = rgba(SCALE + 1, SCALE + 1, |_, _| [10, 20, 30, 40]);
        let preview = shrink(&frame, SCALE, &Limits::default()).unwrap();
        assert_eq!(preview.dimensions.width, 2);
        assert_eq!(preview.dimensions.height, 2);
        for pixel in preview.planes[0].data.chunks_exact(4) {
            assert_eq!(pixel, [10, 20, 30, 40]);
        }
    }

    /// The scale is what the caller asked for, not a constant: a caller with a 4K source and a
    /// small budget picks a bigger one and gets a proportionally smaller picture.
    #[test]
    fn the_scale_is_the_callers() {
        let frame = rgba(16, 16, |_, _| [7, 7, 7, 255]);
        for scale in [1_u32, 2, 4, 8, 16] {
            let preview = shrink(&frame, scale, &Limits::default()).unwrap();
            assert_eq!(preview.dimensions.width, 16 / scale);
            assert_eq!(preview.dimensions.height, 16 / scale);
        }
        // A zero scale would divide by zero rather than mean anything, so it is read as 1.
        assert_eq!(
            shrink(&frame, 0, &Limits::default()).unwrap().dimensions,
            frame.dimensions
        );
    }

    /// The stride is whatever keeps the whole index inside its memory budget, so a longer track
    /// keeps previews further apart rather than more of them.
    #[test]
    fn the_stride_keeps_the_index_inside_its_budget() {
        let dimensions = VideoDimensions::new(1920, 1080, &Limits::default()).unwrap();
        let options = options();
        for frame_count in [1_u64, 768, 100_000, 10_000_000] {
            let stride = options.stride(&dimensions, frame_count);
            let slots = frame_count.div_ceil(stride);
            assert!(
                slots * options.preview_bytes(&dimensions) <= options.budget_bytes,
                "{frame_count} frames at stride {stride} exceeds the budget"
            );
        }
        // A short track is spaced by the frame rate rather than by the budget, and a long one the
        // other way around: the budget only takes over once half a second apart is too many.
        assert_eq!(options.stride(&dimensions, 768), 12);
        assert!(options.stride(&dimensions, 10_000_000) > 12);
    }

    /// A drag ahead of where the pass has reached draws the newest picture behind it, and one
    /// behind a gap draws the nearest picture either side.
    #[test]
    fn the_nearest_preview_falls_back_to_a_neighbor() {
        let picture = |value: u8| rgba(4, 4, move |_, _| [value, value, value, 255]);
        let store = Store {
            stride: 10,
            slots: vec![Some(picture(1)), None, Some(picture(3)), None, None],
        };
        let value = |frame| store.nearest(frame).map(|f| f.planes[0].data[0]);
        assert_eq!(value(0), Some(1));
        assert_eq!(
            value(15),
            Some(1),
            "a gap falls back to the picture behind it"
        );
        assert_eq!(value(25), Some(3));
        assert_eq!(
            value(999),
            Some(3),
            "past the end draws the last one decoded"
        );
        assert_eq!(
            Store {
                stride: 10,
                slots: vec![None]
            }
            .nearest(0),
            None
        );
    }

    /// A frame that is not single-plane RGBA is not something this can shrink, and says so
    /// rather than reading past the plane it was handed.
    #[test]
    fn a_preview_refuses_a_format_it_cannot_read() {
        let mut frame = rgba(4, 4, |_, _| [0, 0, 0, 0]);
        frame.pixel_format = PixelFormat::Yuv420p8;
        assert!(shrink(&frame, SCALE, &Limits::default()).is_err());
    }

    /// A store with no positions has nothing to draw, and a lookup at a position whose own slot
    /// and every slot behind it are empty draws the nearest picture ahead of it instead.
    #[test]
    fn the_nearest_preview_looks_ahead_when_nothing_is_behind() {
        let picture = |value: u8| rgba(4, 4, move |_, _| [value, value, value, 255]);
        let empty = Store {
            stride: 10,
            slots: Vec::new(),
        };
        assert!(empty.nearest_at(0).is_none());
        let store = Store {
            stride: 10,
            slots: vec![None, None, Some(picture(9))],
        };
        let (frame, preview) = store.nearest_at(3).unwrap();
        assert_eq!(frame, FrameIndex(20));
        assert_eq!(preview.planes[0].data[0], 9);
    }

    /// A one-second pass over `frames` frames of a 4x4 source: one preview per frame.
    fn pass(frames: u64) -> PreviewPass {
        let options = PreviewOptions {
            frames_per_second: 1,
            previews_per_second: 1,
            ..options()
        };
        let dimensions = VideoDimensions::new(4, 4, &Limits::default()).unwrap();
        PreviewPass::new(options, &dimensions, frames)
    }

    /// The pass fills the store a seek reads from, through every way a seek reads it: the store's
    /// own lookups, the trait the exact reader answers seeks through, and its progress counters.
    #[test]
    fn a_pass_fills_the_store_a_seek_reads() {
        let mut pass = pass(3);
        let store = pass.store();
        assert_eq!(pass.stride(), 1);
        assert_eq!(store.stride(), 1);
        assert_eq!(store.coverage(), (0, 3));
        assert!(store.nearest(2).is_none());

        assert_eq!(pass.next_frame(), Some(FrameIndex(0)));
        pass.accept(
            &rgba(4, 4, |_, _| [5, 5, 5, 255]),
            &Limits::default(),
        );
        assert_eq!(pass.next_frame(), Some(FrameIndex(1)));
        pass.skip();
        // A picture the pass cannot shrink leaves its slot empty and still advances the pass.
        let mut gray = rgba(4, 4, |_, _| [0, 0, 0, 0]);
        gray.pixel_format = PixelFormat::Gray8;
        pass.accept(&gray, &Limits::default());
        assert_eq!(pass.next_frame(), None);
        // A picture handed in after the last position has nowhere to go.
        pass.accept(
            &rgba(4, 4, |_, _| [6, 6, 6, 255]),
            &Limits::default(),
        );

        assert_eq!(store.coverage(), (1, 3));
        assert_eq!(store.nearest(2).unwrap().planes[0].data[0], 1);
        let (frame, preview) = store.nearest_at(FrameIndex(2)).unwrap();
        assert_eq!((frame, preview.planes[0].data[0]), (FrameIndex(0), 1));
        let (frame, _) = SeekPreviewSource::nearest_at(&store, FrameIndex(1)).unwrap();
        assert_eq!(frame, FrameIndex(0));
    }

    /// A store whose lock was poisoned by a panicking holder answers as an empty one rather than
    /// passing the panic on to the event loop asking it for a picture, and a pass over it carries
    /// on without filling anything.
    #[test]
    fn a_poisoned_store_answers_as_an_empty_one() {
        let mut pass = pass(2);
        let store = pass.store();
        pass.accept(
            &rgba(4, 4, |_, _| [5, 5, 5, 255]),
            &Limits::default(),
        );
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _held = store.store.lock().unwrap();
            panic!("poison the preview store");
        }));
        assert!(poisoned.is_err());

        assert_eq!(store.coverage(), (0, 0));
        assert_eq!(store.stride(), 1);
        assert!(store.nearest(0).is_none());
        assert!(store.nearest_at(FrameIndex(0)).is_none());
        pass.accept(
            &rgba(4, 4, |_, _| [6, 6, 6, 255]),
            &Limits::default(),
        );
        assert_eq!(pass.next_frame(), None);
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod index {
        use super::*;
        use crate::codec::{
            CodecImplementation, CodecSupport, DecodedVideoFrame, HardwarePreference, VideoDecoder,
        };
        use crate::codec::CodecProfile;
        use crate::media::Codec;
        use std::sync::atomic::{AtomicBool, Ordering};

        /// A sample this decoder holds on until the pass is canceled.
        const HOLD: u8 = 0;

        /// Decodes a one-byte sample to a 4x4 RGBA picture of that byte, and fails on any
        /// other sample, so a test can say which frames decode and to what.
        struct FillFactory {
            holding: Arc<AtomicBool>,
        }

        struct FillDecoder {
            holding: Arc<AtomicBool>,
        }

        impl VideoDecoderFactory for FillFactory {
            fn capability(&self, _: &VideoDecoderConfig) -> CodecSupport {
                CodecSupport::Supported {
                    implementation: CodecImplementation::Software,
                }
            }

            fn create(&self, _: &VideoDecoderConfig, _: &Limits) -> Result<Box<dyn VideoDecoder>> {
                Ok(Box::new(FillDecoder {
                    holding: Arc::clone(&self.holding),
                }))
            }
        }

        impl VideoDecoder for FillDecoder {
            fn submit(
                &mut self,
                sample: &EncodedVideoSample,
                cancellation: &CancellationToken,
            ) -> Result<Vec<DecodedVideoFrame>> {
                let &[value] = sample.data.as_slice() else {
                    return Err(Error::new(ErrorKind::MalformedMedia, "not a fill sample"));
                };
                while value == HOLD && !cancellation.is_canceled() {
                    self.holding.store(true, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(1));
                }
                Ok(vec![DecodedVideoFrame {
                    presentation_index: sample.presentation_index,
                    frame: rgba(4, 4, |_, _| [value, value, value, 255]),
                }])
            }

            fn drain(&mut self, _: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
                Ok(Vec::new())
            }

            fn reset(&mut self) -> Result<()> {
                Ok(())
            }
        }

        fn configuration() -> VideoDecoderConfig {
            VideoDecoderConfig {
                codec: Codec::UncompressedVideo,
                profile: CodecProfile::UncompressedGray8,
                coded_dimensions: VideoDimensions::new(4, 4, &Limits::default()).unwrap(),
                output_format: PixelFormat::Rgba8,
                color_range: ColorRange::Limited,
                hardware: HardwarePreference::Avoid,
                configuration: Vec::new(),
            }
        }

        fn samples(data: &[&[u8]]) -> Vec<EncodedVideoSample> {
            data.iter()
                .enumerate()
                .map(|(index, data)| EncodedVideoSample {
                    presentation_index: FrameIndex(index as u64),
                    random_access: true,
                    data: data.to_vec(),
                })
                .collect()
        }

        fn one_per_frame() -> PreviewOptions {
            PreviewOptions {
                frames_per_second: 1,
                previews_per_second: 1,
                ..PreviewOptions::for_frame_rate(1)
            }
        }

        /// The background pass decodes every position it can, leaves the one that will not
        /// decode empty, and answers lookups there from its neighbors.
        #[test]
        fn the_index_leaves_an_undecodable_frame_to_its_neighbors() {
            let factory = FillFactory {
                holding: Arc::default(),
            };
            let index = PreviewIndex::new(
                &factory,
                configuration(),
                samples(&[&[10], &[], &[30]]),
                Limits::default(),
                one_per_frame(),
            )
            .unwrap();
            index.wait_for_coverage();
            assert_eq!(index.coverage(), (2, 3));
            assert_eq!(index.nearest(1).unwrap().planes[0].data[0], 10);
            let (frame, preview) = SeekPreviewSource::nearest_at(&index, FrameIndex(2)).unwrap();
            assert_eq!((frame, preview.planes[0].data[0]), (FrameIndex(2), 30));
            assert_eq!(index.store().stride(), 1);
        }

        /// Dropping the index while its pass is in the middle of a decode cancels that decode
        /// and stops the pass before the next position, rather than walking the rest of the
        /// track for nobody.
        #[test]
        fn dropping_the_index_stops_its_pass() {
            let factory = FillFactory {
                holding: Arc::default(),
            };
            let index = PreviewIndex::new(
                &factory,
                configuration(),
                samples(&[&[HOLD], &[20], &[30]]),
                Limits::default(),
                one_per_frame(),
            )
            .unwrap();
            while !factory.holding.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(1));
            }
            let store = index.store();
            drop(index);
            assert_eq!(store.coverage().1, 3);
            assert!(store.nearest(2).is_none_or(|preview| preview.planes[0].data[0] == HOLD));
        }

        /// The error a failed thread spawn becomes names what could not be started.
        #[test]
        fn a_failed_thread_spawn_is_reported() {
            let error = thread_error(std::io::Error::other("out of threads"));
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
            assert!(error.message().contains("out of threads"));
        }
    }
}
