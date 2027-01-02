//! §C.5.2 "output order" DPB operation: which decoded pictures are output,
//! and when.
//!
//! [`crate::engine::sequence::SequenceDecoder`] hands its pictures over in
//! decode order, each carrying the [`OutputContext`] the bumping process
//! needs. [`OutputQueue`] runs that process over them:
//!
//! - §C.5.2.2, before the current picture is decoded: at an IRAP picture with
//!   `NoRaslOutputFlag == 1` that is not the first picture, every picture
//!   still waiting is either output or, when `NoOutputOfPriorPicsFlag` is 1,
//!   discarded without output. Otherwise pictures are "bumped" while more are
//!   waiting than `sps_max_num_reorder_pics` allows, one has waited
//!   `SpsMaxLatencyPictures` pictures, or the DPB is full
//!   (`sps_max_dec_pic_buffering_minus1 + 1`).
//! - §C.5.2.3, after it is decoded: the current picture waits for output when
//!   its `PicOutputFlag` is 1, and the reorder and latency limits bump again.
//!
//! A caller that drives `SequenceDecoder` itself (rather than the registered
//! decoder) feeds [`SequenceDecoder::take_decoded`] into an `OutputQueue` to
//! get the same output pictures in the same order.
//!
//! [`SequenceDecoder::take_decoded`]: crate::engine::sequence::SequenceDecoder::take_decoded

use std::collections::VecDeque;

use crate::engine::sequence::DecodedFrame;

/// What §C.5.2.2 does with the pictures still waiting for output when a
/// picture arrives.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PriorPictures {
    /// Not an IRAP picture that starts a new coded video sequence: the
    /// ordinary bumping limits apply.
    #[default]
    Bump,
    /// An IRAP picture with `NoRaslOutputFlag == 1` and
    /// `NoOutputOfPriorPicsFlag == 0`: every waiting picture is output first.
    Output,
    /// An IRAP picture with `NoRaslOutputFlag == 1` and
    /// `NoOutputOfPriorPicsFlag == 1`: every waiting picture is discarded
    /// without being output.
    Discard,
}

/// The §C.5.2 inputs that come with one decoded picture.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutputContext {
    /// What happens to the pictures still waiting for output.
    pub prior: PriorPictures,
    /// `sps_max_num_reorder_pics[ HighestTid ]` of the picture's SPS.
    pub max_num_reorder: u32,
    /// `SpsMaxLatencyPictures[ HighestTid ]`, or `None` when
    /// `sps_max_latency_increase_plus1[ HighestTid ]` is 0 (no limit).
    pub max_latency_pictures: Option<u32>,
    /// `sps_max_dec_pic_buffering_minus1[ HighestTid ] + 1`.
    pub max_dec_pic_buffering: u32,
    /// `PicOrderCntVal` of every DPB picture still marked "used for
    /// reference" once the picture's RPS is applied, not counting the picture
    /// itself. Together with the pictures waiting for output they make up the
    /// DPB fullness of §C.5.2.2.
    pub reference_pocs: Vec<i32>,
}

impl OutputContext {
    /// The §C.5.2 limits of one SPS, with no prior-picture handling and no
    /// references.
    #[must_use]
    pub fn from_sps(sps: &crate::engine::sps::SeqParameterSet) -> Self {
        let index =
            usize::from(sps.max_sub_layers_minus1).min(sps.sub_layer_ordering_info.len() - 1);
        Self::from_ordering(sps.sub_layer_ordering_info[index])
    }

    /// The §C.5.2 limits of one sub-layer's ordering information.
    #[must_use]
    pub fn from_ordering(ordering: crate::engine::vps::SubLayerOrderingInfo) -> Self {
        Self {
            prior: PriorPictures::Bump,
            max_num_reorder: ordering.max_num_reorder_pics,
            // Equation 7-9.
            max_latency_pictures: (ordering.max_latency_increase_plus1 != 0).then(|| {
                ordering
                    .max_num_reorder_pics
                    .saturating_add(ordering.max_latency_increase_plus1)
                    - 1
            }),
            max_dec_pic_buffering: ordering.max_dec_pic_buffering_minus1.saturating_add(1),
            reference_pocs: Vec::new(),
        }
    }
}

/// A picture waiting for output, with its `PicLatencyCount`.
#[derive(Debug)]
struct Waiting {
    frame: DecodedFrame,
    latency: u32,
}

/// The §C.5.2 output process over pictures in decode order. See the
/// [module documentation](self).
#[derive(Debug, Default)]
pub struct OutputQueue {
    waiting: Vec<Waiting>,
    ready: VecDeque<DecodedFrame>,
    discarded: u64,
}

impl OutputQueue {
    /// An empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Run the output process for each picture, in decode order.
    pub fn extend(&mut self, frames: impl IntoIterator<Item = DecodedFrame>) {
        for frame in frames {
            self.push(frame);
        }
    }

    /// Run the output process for the next picture in decode order.
    pub fn push(&mut self, frame: DecodedFrame) {
        let context = &frame.output_context;
        // §C.5.2.2 — before the picture is decoded.
        match context.prior {
            PriorPictures::Discard => {
                self.discarded += self.waiting.len() as u64;
                self.waiting.clear();
            }
            PriorPictures::Output => self.flush(),
            PriorPictures::Bump => {
                while self.waiting.len() > context.max_num_reorder as usize
                    || self.latency_exceeded(context)
                    || self.fullness(context) >= context.max_dec_pic_buffering as usize
                {
                    if !self.bump() {
                        break;
                    }
                }
            }
        }
        // §C.5.2.3 — after it is decoded.
        for waiting in &mut self.waiting {
            waiting.latency = waiting.latency.saturating_add(1);
        }
        let max_num_reorder = context.max_num_reorder as usize;
        let max_latency_pictures = context.max_latency_pictures;
        if frame.output {
            self.waiting.push(Waiting { frame, latency: 0 });
        }
        while self.waiting.len() > max_num_reorder
            || max_latency_pictures.is_some_and(|limit| self.latency_at_least(limit))
        {
            self.bump();
        }
    }

    /// Output every picture still waiting, as at the end of the bitstream.
    pub fn flush(&mut self) {
        while self.bump() {}
    }

    /// Drop every waiting and ready picture, as when decoding restarts.
    pub fn clear(&mut self) {
        self.waiting.clear();
        self.ready.clear();
    }

    /// The pictures output so far and not yet taken, in output order.
    pub fn take_ready(&mut self) -> Vec<DecodedFrame> {
        self.ready.drain(..).collect()
    }

    /// How many pictures are waiting for output.
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// How many pictures were discarded without output because an IRAP
    /// picture's `NoOutputOfPriorPicsFlag` was 1.
    #[must_use]
    pub const fn discarded(&self) -> u64 {
        self.discarded
    }

    fn latency_exceeded(&self, context: &OutputContext) -> bool {
        context
            .max_latency_pictures
            .is_some_and(|limit| self.latency_at_least(limit))
    }

    fn latency_at_least(&self, limit: u32) -> bool {
        self.waiting.iter().any(|waiting| waiting.latency >= limit)
    }

    /// The DPB fullness: pictures waiting for output plus reference pictures
    /// that are not.
    fn fullness(&self, context: &OutputContext) -> usize {
        let unlisted_references = context
            .reference_pocs
            .iter()
            .filter(|&&poc| !self.waiting.iter().any(|waiting| waiting.frame.poc == poc))
            .count();
        self.waiting.len() + unlisted_references
    }

    /// §C.5.2.4 "bumping": output the waiting picture that comes first in
    /// output order. Returns `false` when nothing is waiting.
    fn bump(&mut self) -> bool {
        let Some(index) = self
            .waiting
            .iter()
            .enumerate()
            .min_by_key(|(_, waiting)| (waiting.frame.cvs_index, waiting.frame.poc))
            .map(|(index, _)| index)
        else {
            return false;
        };
        self.ready.push_back(self.waiting.remove(index).frame);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::picture::Picture;

    fn limits(max_num_reorder: u32, max_latency_pictures: Option<u32>, dpb: u32) -> OutputContext {
        OutputContext {
            prior: PriorPictures::Bump,
            max_num_reorder,
            max_latency_pictures,
            max_dec_pic_buffering: dpb,
            reference_pocs: Vec::new(),
        }
    }

    fn picture(poc: i32, output: bool, output_context: OutputContext) -> DecodedFrame {
        DecodedFrame {
            cvs_index: 0,
            poc,
            output,
            picture: Picture::new(8, 8, 1, 8, 8),
            output_context,
            matrix_coeffs: None,
        }
    }

    fn pocs(frames: &[DecodedFrame]) -> Vec<i32> {
        frames.iter().map(|frame| frame.poc).collect()
    }

    /// Pushes pictures in decode order, returning what is output after each.
    fn run(queue: &mut OutputQueue, pictures: Vec<DecodedFrame>) -> Vec<Vec<i32>> {
        pictures
            .into_iter()
            .map(|frame| {
                queue.push(frame);
                pocs(&queue.take_ready())
            })
            .collect()
    }

    #[test]
    fn pictures_are_bumped_in_poc_order_once_more_wait_than_the_reorder_limit() {
        let mut queue = OutputQueue::new();
        let context = limits(1, None, 4);
        let output = run(
            &mut queue,
            [0, 2, 1, 4, 3]
                .into_iter()
                .map(|poc| picture(poc, true, context.clone()))
                .collect(),
        );
        assert_eq!(output, [vec![], vec![0], vec![1], vec![2], vec![3]]);
        queue.flush();
        assert_eq!(pocs(&queue.take_ready()), [4]);
    }

    #[test]
    fn a_picture_with_pic_output_flag_0_is_never_output() {
        let mut queue = OutputQueue::new();
        let context = limits(0, None, 4);
        let output = run(
            &mut queue,
            vec![
                picture(0, true, context.clone()),
                picture(1, false, context.clone()),
                picture(2, true, context),
            ],
        );
        assert_eq!(output, [vec![0], vec![], vec![2]]);
    }

    #[test]
    fn a_picture_that_waited_sps_max_latency_pictures_is_output() {
        let mut queue = OutputQueue::new();
        // A reorder limit that never bumps, and a latency limit of 2.
        let context = limits(8, Some(2), 16);
        let output = run(
            &mut queue,
            [0, 4, 3, 2]
                .into_iter()
                .map(|poc| picture(poc, true, context.clone()))
                .collect(),
        );
        // POC 0 has waited two pictures when POC 3 is decoded; when POC 2 is,
        // POC 4 has, and bumping it outputs every picture before it too.
        assert_eq!(output, [vec![], vec![], vec![0], vec![2, 3, 4]]);
        assert_eq!(queue.waiting(), 0);
    }

    #[test]
    fn a_full_dpb_bumps_before_the_next_picture() {
        let mut queue = OutputQueue::new();
        let mut context = limits(8, None, 3);
        queue.push(picture(0, true, context.clone()));
        queue.push(picture(1, true, context.clone()));
        assert!(queue.take_ready().is_empty());
        // Two waiting pictures plus a reference picture that was already
        // output fill a three-picture DPB; outputting POC 0 makes room.
        context.reference_pocs = vec![-1];
        queue.push(picture(2, true, context));
        assert_eq!(pocs(&queue.take_ready()), [0]);
    }

    #[test]
    fn an_irap_picture_outputs_or_discards_the_waiting_pictures() {
        let context = limits(2, None, 4);
        for (prior, expected, discarded) in [
            (PriorPictures::Output, vec![1, 2], 0),
            (PriorPictures::Discard, vec![], 2),
        ] {
            let mut queue = OutputQueue::new();
            queue.push(picture(2, true, context.clone()));
            queue.push(picture(1, true, context.clone()));
            assert!(queue.take_ready().is_empty());
            let mut irap = picture(0, true, context.clone());
            irap.cvs_index = 1;
            irap.output_context.prior = prior;
            queue.push(irap);
            assert_eq!(pocs(&queue.take_ready()), expected);
            assert_eq!(queue.discarded(), discarded);
            queue.flush();
            assert_eq!(pocs(&queue.take_ready()), [0]);
        }
    }

    #[test]
    fn limits_follow_the_sub_layer_ordering_information() {
        let mut ordering = crate::engine::vps::SubLayerOrderingInfo {
            max_dec_pic_buffering_minus1: 4,
            max_num_reorder_pics: 2,
            max_latency_increase_plus1: 3,
        };
        let context = OutputContext::from_ordering(ordering);
        assert_eq!(context.max_dec_pic_buffering, 5);
        assert_eq!(context.max_num_reorder, 2);
        // Equation 7-9: SpsMaxLatencyPictures.
        assert_eq!(context.max_latency_pictures, Some(4));
        ordering.max_latency_increase_plus1 = 0;
        assert_eq!(
            OutputContext::from_ordering(ordering).max_latency_pictures,
            None
        );
    }
}
