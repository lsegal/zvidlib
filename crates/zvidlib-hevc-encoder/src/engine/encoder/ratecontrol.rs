//! Per-picture rate control for the lossy HEVC writer.
//!
//! [`crate::engine::encoder::lossy`] codes a picture at whatever
//! `SliceQpY` it is handed; deciding that QP against a bitrate is this
//! module's job.
//!
//! ## I and P pictures
//!
//! A stream with a keyframe interval of one is all IDR pictures, and each gets
//! the same share of the target. Otherwise every keyframe interval is one IDR
//! picture followed by P pictures, and an IDR picture costs several times what
//! a P picture predicted from the picture before it does at the same QP. So
//! the interval's budget is split by the two kinds' size ratio: with `N`
//! pictures per interval and an I picture `R` times the size of a P one, the I
//! picture is allowed `N * R / (R + N - 1)` pictures' worth of the per-picture
//! budget and each P picture `N / (R + N - 1)`. `R` is measured as the stream
//! goes — the last I picture against the mean of the P pictures after it — so
//! the split follows the content rather than a constant. Each picture is then
//! judged against its own kind's share, which is what keeps the shared QP
//! from lurching coarser at every keyframe and finer at every P picture.
//!
//! ## B pictures
//!
//! With B pictures between the anchors, the pictures after the IDR picture
//! are of two kinds again: the P anchors, predicted from the anchor before
//! them, and the B pictures between anchors, predicted from both anchors
//! around them and never predicted from, which cost less than a P picture at
//! the same QP. They get their own share the same way: with `P` P pictures
//! and `B` B pictures in an interval and a P picture `Q` times the size of a
//! B picture, each picture's share is its kind's weight — `R` for the I
//! picture, 1 for a P picture, `1 / Q` for a B picture — over
//! `R + P + B / Q`. `Q` is measured like `R`, the mean P picture since the
//! last I picture against the mean B picture, and how many pictures of each
//! kind an interval holds follows from where the encoder puts its anchors.
//!
//! The model is the standard one — a quantizer step doubles the rate every six
//! QP, so `bits(qp) ~= K * 2^(-qp/6)` — used in the only way an encoder with
//! no lookahead can use it: `K` is whatever the *previous* picture's actual
//! size implies, and the next picture's QP is the one that model puts on the
//! budget. That is a one-step feedback loop, not a lookahead rate allocator;
//! it converges within a picture or two of a scene change and tracks a
//! stationary source closely, which is what a target-bitrate operating point
//! with no lookahead needs. For a P picture `K` is still the previous
//! picture's, read against that picture's own share of the budget.
//!
//! Everything here is integer arithmetic, including the base-2 logarithm the
//! model needs, because a QP that lands on a different value on a different
//! host would make the bitstream unreproducible — the failure
//! `benches`-adjacent reproducibility tests exist to catch.

/// The `SliceQpY` range the writer accepts at 8-bit depth
/// (`QpBdOffsetY == 0`).
const QP_RANGE: core::ops::RangeInclusive<i32> = 0..=51;

/// How far one picture's QP may move from the last, in QP steps.
///
/// The model's own answer is trusted, but not to jump the whole range on one
/// observation: a single picture that codes very differently from the model's
/// prediction — a cut, a flash — would otherwise slam the quantizer to a limit
/// and spend the next pictures walking back. Six steps is one full doubling of
/// the rate per picture, which is as fast as the loop can move while still
/// being a loop.
const MAX_QP_STEP: i32 = 6;

/// QP the initial-guess model puts at one bit per pixel.
///
/// Measured against the writer this controls rather than assumed: over the
/// QP 26..=51 span where the doubling-per-six-QP slope actually holds for it,
/// an access unit of one bit per luma sample lands between QP 35 and 37.
const QP_AT_UNIT_BPP: i32 = 36;

/// The I/P size ratio a stream opens with, in Q8, before it has coded a P
/// picture to measure one from.
const INITIAL_KEY_RATIO_Q8: u64 = 5 * 256;
/// The range the measured I/P size ratio is held to, in Q8: an I picture is
/// never budgeted less than a P picture, nor more than 32 of them.
const KEY_RATIO_RANGE_Q8: core::ops::RangeInclusive<u64> = 256..=32 * 256;
/// The P/B size ratio a stream with B pictures opens with, in Q8.
const INITIAL_B_RATIO_Q8: u64 = 2 * 256;
/// The range the measured P/B size ratio is held to, in Q8: a B picture is
/// never budgeted more than a P picture, nor less than an eighth of one.
const B_RATIO_RANGE_Q8: core::ops::RangeInclusive<u64> = 256..=8 * 256;

/// Which kind of picture a budget share or an observation is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PictureKind {
    /// The IDR picture opening a keyframe interval.
    Key,
    /// A P anchor picture.
    P,
    /// A B picture between two anchors.
    B,
}

/// A one-step per-picture QP feedback loop against a target bitrate.
#[derive(Clone, Copy, Debug)]
pub struct RateController {
    /// Bits one picture is allowed, from the target bitrate and the frame
    /// duration. At least 1, so the model never takes the log of zero.
    picture_bits: u64,
    /// The QP the next picture is coded at.
    qp: i32,
    /// The finest QP the loop may choose: 0 at 8 bits, `-QpBdOffsetY` deeper.
    min_qp: i32,
    /// The QP the budget's bits per pixel opens at, before it is clamped to
    /// the codable range, so a deeper stream's wider range can open finer.
    open_qp: i32,
    /// Pictures from one IDR picture to the next; 1 for an all-intra stream.
    keyframe_interval: u64,
    /// The I/P size ratio the budget is split by, in Q8.
    key_ratio_q8: u64,
    /// What the last I picture cost.
    key_bits: u64,
    /// What the P pictures since it cost, and how many there were.
    p_bits: u64,
    p_count: u64,
    /// The most B pictures between two anchors; 0 for a stream of I and P
    /// pictures.
    b_pictures: u64,
    /// The P/B size ratio the budget is split by, in Q8.
    b_ratio_q8: u64,
    /// What the B pictures since the last I picture cost, and how many.
    b_bits: u64,
    b_count: u64,
}

impl RateController {
    /// A controller for `bits_per_second` over pictures of `frame_duration`
    /// ticks in a `timescale`-tick second, covering `pixels` luma samples.
    ///
    /// The first picture has no observation to work from, so its QP comes from
    /// the budget's bits per pixel alone; from the second on it is the
    /// feedback loop's.
    pub fn new(bits_per_second: u32, timescale: u32, frame_duration: u32, pixels: u64) -> Self {
        let picture_bits = (u64::from(bits_per_second) * u64::from(frame_duration)
            / u64::from(timescale.max(1)))
        .max(1);
        let open_qp = open_qp(picture_bits, pixels.max(1));
        Self {
            picture_bits,
            qp: open_qp.clamp(*QP_RANGE.start(), *QP_RANGE.end()),
            min_qp: *QP_RANGE.start(),
            open_qp,
            keyframe_interval: 1,
            key_ratio_q8: INITIAL_KEY_RATIO_Q8,
            key_bits: 0,
            p_bits: 0,
            p_count: 0,
            b_pictures: 0,
            b_ratio_q8: INITIAL_B_RATIO_Q8,
            b_bits: 0,
            b_count: 0,
        }
    }

    /// The same controller for a stream with an IDR picture every
    /// `frames` pictures and P pictures between them. One (or zero) is an
    /// all-intra stream.
    #[must_use]
    pub fn with_keyframe_interval(mut self, frames: u64) -> Self {
        self.keyframe_interval = frames.max(1);
        self
    }

    /// The same controller for a stream whose `SliceQpY` may go as fine as
    /// `min_qp`: `-QpBdOffsetY`, which is -12 for a 10-bit stream. At equal
    /// `SliceQpY` a deeper stream quantizes as finely relative to its sample
    /// range as an 8-bit one does, so the rate model is the same and only the
    /// range it may reach grows.
    #[must_use]
    pub fn with_min_qp(mut self, min_qp: i32) -> Self {
        self.min_qp = min_qp.min(*QP_RANGE.end());
        self.qp = self.open_qp.clamp(self.min_qp, *QP_RANGE.end());
        self
    }

    /// The same controller for a stream with up to `b_pictures` B pictures
    /// between consecutive anchors, placed as the encoder places them: every
    /// `b_pictures + 1`-th picture after the IDR picture is a P anchor, and a
    /// shorter run at the end of an interval ends on one.
    #[must_use]
    pub fn with_b_pictures(mut self, b_pictures: u64) -> Self {
        self.b_pictures = b_pictures;
        self
    }

    /// How many P and B pictures follow the IDR picture of one interval.
    fn interval_counts(&self) -> (u128, u128) {
        let after_key = u128::from(self.keyframe_interval.saturating_sub(1));
        let run = u128::from(self.b_pictures) + 1;
        let b = after_key / run * (run - 1) + (after_key % run).saturating_sub(1);
        (after_key - b, b)
    }

    /// The bits the next picture is allowed: the per-picture budget for an
    /// all-intra stream, and otherwise its kind's share of the keyframe
    /// interval's budget (see the module documentation). `keyframe` is
    /// whether it is the IDR picture, and otherwise it is a P picture.
    pub fn target_bits(&self, keyframe: bool) -> u64 {
        self.target_bits_for(if keyframe {
            PictureKind::Key
        } else {
            PictureKind::P
        })
    }

    /// [`Self::target_bits`] for a picture of any kind.
    pub fn target_bits_for(&self, kind: PictureKind) -> u64 {
        let n = u128::from(self.keyframe_interval);
        if n <= 1 {
            return self.picture_bits;
        }
        let ratio = u128::from(self.key_ratio_q8);
        // A B picture's weight, 1 / Q, in Q8.
        let b_weight = 256 * 256 / u128::from(self.b_ratio_q8);
        let share_q8 = match kind {
            PictureKind::Key => ratio,
            PictureKind::P => 256,
            PictureKind::B => b_weight,
        };
        let (p, b) = self.interval_counts();
        let denominator = ratio + p * 256 + b * b_weight;
        let bits = u128::from(self.picture_bits) * n * share_q8 / denominator;
        u64::try_from(bits).unwrap_or(u64::MAX).max(1)
    }

    /// The `SliceQpY` the next picture is to be coded at.
    pub fn qp(&self) -> i32 {
        self.qp
    }

    /// The bits one picture is allowed at the configured target.
    pub fn picture_bits(&self) -> u64 {
        self.picture_bits
    }

    /// Fold in what a picture coded at [`Self::qp`] actually cost, moving the
    /// QP the next picture will use.
    pub fn observe(&mut self, coded_bits: u64) {
        self.observe_picture(coded_bits, true);
    }

    /// [`Self::observe`] for a picture of either kind: `keyframe` is whether
    /// it was the IDR picture of its keyframe interval. The picture is judged
    /// against its kind's share of the budget, and its size updates the I/P
    /// ratio the shares are drawn by.
    pub fn observe_picture(&mut self, coded_bits: u64, keyframe: bool) {
        self.observe_kind(
            coded_bits,
            if keyframe {
                PictureKind::Key
            } else {
                PictureKind::P
            },
        );
    }

    /// [`Self::observe`] for a picture of any kind: the picture is judged
    /// against its kind's share of the budget, and its size updates the
    /// ratio between its kind and the one it is measured against.
    pub fn observe_kind(&mut self, coded_bits: u64, kind: PictureKind) {
        let coded = coded_bits.max(1);
        let target = self.target_bits_for(kind);
        if kind == PictureKind::Key {
            self.key_bits = coded;
            self.p_bits = 0;
            self.p_count = 0;
            self.b_bits = 0;
            self.b_count = 0;
        } else if kind == PictureKind::B {
            self.b_bits = self.b_bits.saturating_add(coded);
            self.b_count += 1;
            if self.p_count > 0 {
                // The mean P picture against the mean B picture since the
                // last I picture, folded in a quarter at a time.
                let measured = (u128::from(self.p_bits) * 256 * u128::from(self.b_count)
                    / (u128::from(self.b_bits.max(1)) * u128::from(self.p_count)))
                .min(u128::from(*B_RATIO_RANGE_Q8.end())) as u64;
                self.b_ratio_q8 = ((self.b_ratio_q8 * 3 + measured) / 4)
                    .clamp(*B_RATIO_RANGE_Q8.start(), *B_RATIO_RANGE_Q8.end());
            }
        } else if self.key_bits > 0 {
            self.p_bits = self.p_bits.saturating_add(coded);
            self.p_count += 1;
            // The last I picture against the mean P picture since, folded in
            // a quarter at a time so one odd picture cannot swing the split.
            let measured = (u128::from(self.key_bits) * 256 * u128::from(self.p_count)
                / u128::from(self.p_bits.max(1)))
            .min(u128::from(*KEY_RATIO_RANGE_Q8.end())) as u64;
            self.key_ratio_q8 = ((self.key_ratio_q8 * 3 + measured) / 4)
                .clamp(*KEY_RATIO_RANGE_Q8.start(), *KEY_RATIO_RANGE_Q8.end());
        }
        // bits ~= K * 2^(-qp/6), so the QP that would have hit the budget is
        // `qp + 6 * log2(coded / budget)`.
        let error_q8 = log2_q8(coded) - log2_q8(target);
        let step = round_shift(i64::from(error_q8) * 6, 8) as i32;
        self.qp = (self.qp + step.clamp(-MAX_QP_STEP, MAX_QP_STEP))
            .clamp(self.min_qp, *QP_RANGE.end());
    }
}

/// The QP to open at, from the budget's bits per pixel.
///
/// The same doubling-per-six-QP model, anchored at the QP this writer spends
/// one bit per luma sample at. It is not clamped here: the controller clamps
/// it to the range its stream can code, and a budget the writer cannot reach
/// at any codable QP opens at the closest end of that range and stays there,
/// which is the honest answer for a writer asked for a rate it cannot reach.
/// It only has to be close enough that the feedback loop is correcting rather
/// than searching.
fn open_qp(picture_bits: u64, pixels: u64) -> i32 {
    // log2(bits per pixel) in Q8, without leaving the integers.
    let log2_bpp_q8 = log2_q8(picture_bits) - log2_q8(pixels);
    let qp = i64::from(QP_AT_UNIT_BPP) - round_shift(i64::from(log2_bpp_q8) * 6, 8);
    qp.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// `round(x / 2^shift)` for a signed numerator, rounding halves away from
/// zero, since `/` alone truncates towards zero and would bias every negative
/// QP correction towards doing nothing.
fn round_shift(x: i64, shift: u32) -> i64 {
    let half = 1i64 << (shift - 1);
    if x >= 0 {
        (x + half) >> shift
    } else {
        -((-x + half) >> shift)
    }
}

/// Base-2 logarithm of a positive integer in Q8 fixed point.
///
/// The integer part is the position of the leading bit; the fraction comes
/// from one linear interpolation across the mantissa, which is within about
/// 0.09 of the true logarithm — well under the quarter-QP the caller's
/// rounding discards anyway.
fn log2_q8(x: u64) -> i32 {
    let x = x.max(1);
    let integer = x.ilog2();
    // The mantissa in [1, 2) scaled to Q8: 256..=511.
    let mantissa_q8 = if integer >= 8 {
        x >> (integer - 8)
    } else {
        x << (8 - integer)
    };
    (integer as i32) * 256 + (mantissa_q8 as i32 - 256)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_keyframe_interval_splits_its_budget_between_i_and_p_pictures() {
        let c = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64)
            .with_keyframe_interval(30);
        let (key, p) = (c.target_bits(true), c.target_bits(false));
        assert!(
            key > 4 * p,
            "an I picture gets several P pictures' share: {key} vs {p}"
        );
        let interval = key + 29 * p;
        let budget = 30 * c.picture_bits();
        assert!(
            interval.abs_diff(budget) * 100 <= budget,
            "the shares add up to the interval's budget: {interval} vs {budget}"
        );
        let intra = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64);
        assert_eq!(intra.target_bits(true), intra.picture_bits());
        assert_eq!(intra.target_bits(false), intra.picture_bits());
    }

    #[test]
    fn the_i_p_split_follows_the_measured_size_ratio() {
        let mut c = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64)
            .with_keyframe_interval(10);
        let opening = c.target_bits(true);
        // I pictures twenty times the size of P pictures: the I share grows.
        for _ in 0..3 {
            c.observe_picture(200_000, true);
            for _ in 0..9 {
                c.observe_picture(10_000, false);
            }
        }
        assert!(
            c.target_bits(true) > opening,
            "{} vs {opening}",
            c.target_bits(true)
        );
        // A P picture that hits its own share leaves the QP alone.
        let qp = c.qp();
        let share = c.target_bits(false);
        c.observe_picture(share, false);
        assert!((c.qp() - qp).abs() <= 1);
    }

    #[test]
    fn b_pictures_take_their_own_share_of_the_interval() {
        let c = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64)
            .with_keyframe_interval(30)
            .with_b_pictures(2);
        // 29 pictures after the IDR picture: nine runs of P + 2 B, then two
        // pictures ending on a P anchor.
        assert_eq!(c.interval_counts(), (10, 19));
        let (key, p, b) = (
            c.target_bits_for(PictureKind::Key),
            c.target_bits_for(PictureKind::P),
            c.target_bits_for(PictureKind::B),
        );
        assert!(key > p && p > b, "shares {key} > {p} > {b}");
        let interval = key + 10 * p + 19 * b;
        let budget = 30 * c.picture_bits();
        assert!(
            interval.abs_diff(budget) * 100 <= budget,
            "the shares add up to the interval's budget: {interval} vs {budget}"
        );
        // Without B pictures the split is the I/P one.
        let ippp = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64)
            .with_keyframe_interval(30);
        assert_eq!(ippp.interval_counts(), (29, 0));
        assert_eq!(
            ippp.target_bits_for(PictureKind::P),
            ippp.target_bits(false)
        );
    }

    #[test]
    fn the_p_b_split_follows_the_measured_size_ratio() {
        let mut c = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64)
            .with_keyframe_interval(13)
            .with_b_pictures(1);
        let opening = c.target_bits_for(PictureKind::B);
        // B pictures a sixth of the P pictures: their share shrinks.
        for _ in 0..4 {
            c.observe_kind(200_000, PictureKind::Key);
            for _ in 0..6 {
                c.observe_kind(30_000, PictureKind::P);
                c.observe_kind(5_000, PictureKind::B);
            }
        }
        let b = c.target_bits_for(PictureKind::B);
        assert!(b < opening, "{b} vs {opening}");
        let p = c.target_bits_for(PictureKind::P);
        assert!(
            (5 * 256..=7 * 256).contains(&(p * 256 / b)),
            "the P/B split approaches the measured 6x: {p} vs {b}"
        );
        // A B picture that hits its own share leaves the QP alone.
        let qp = c.qp();
        c.observe_kind(b, PictureKind::B);
        assert!((c.qp() - qp).abs() <= 1);
    }

    /// 30000/1001 pictures a second, the rate the encoder's own tests use.
    const TIMESCALE: u32 = 30_000;
    const FRAME_DURATION: u32 = 1_001;

    #[test]
    fn log2_q8_tracks_the_real_logarithm() {
        for x in [
            1u64,
            2,
            3,
            7,
            100,
            1_000,
            65_535,
            1 << 20,
            u64::from(u32::MAX),
        ] {
            let approximated = f64::from(log2_q8(x)) / 256.0;
            let exact = (x as f64).log2();
            assert!(
                (approximated - exact).abs() < 0.09,
                "log2({x}) approximated as {approximated} against {exact}"
            );
        }
        // Exact on the powers of two the interpolation is anchored at.
        for shift in 0..40u32 {
            assert_eq!(log2_q8(1 << shift), (shift as i32) * 256);
        }
    }

    #[test]
    fn the_budget_is_the_bitrate_over_the_frame_rate() {
        let c = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64);
        // 1 Mbit/s at 29.97 fps is ~33_366 bits a picture.
        assert_eq!(c.picture_bits(), 1_000_000 * 1_001 / 30_000);
        // Never zero, however small the target, so the model stays defined.
        let starved = RateController::new(1, TIMESCALE, FRAME_DURATION, 64 * 64);
        assert_eq!(starved.picture_bits(), 1);
    }

    #[test]
    fn the_opening_qp_is_coarser_the_tighter_the_budget() {
        // 64x64 at 29.97 pictures a second, so these five targets are 8, 4, 2,
        // 1 and 0.5 bits a luma sample — the span this writer codes across.
        let pixels = 64 * 64;
        let qps: Vec<i32> = [1_000_000u32, 500_000, 250_000, 125_000, 62_000]
            .iter()
            .map(|&bitrate| RateController::new(bitrate, TIMESCALE, FRAME_DURATION, pixels).qp())
            .collect();
        for pair in qps.windows(2) {
            assert!(
                pair[1] > pair[0],
                "a tighter budget must open coarser: {qps:?}"
            );
        }
        assert!(
            qps.iter().all(|qp| QP_RANGE.contains(qp)),
            "the opening QP must be codable: {qps:?}"
        );
        // The anchor itself: one bit per luma sample a picture.
        let one_bpp = RateController::new(125_000, TIMESCALE, FRAME_DURATION, pixels);
        assert!(
            (one_bpp.qp() - QP_AT_UNIT_BPP).abs() <= 1,
            "one bit per pixel should open near {QP_AT_UNIT_BPP}, got {}",
            one_bpp.qp()
        );
        // A rate no codable QP reaches saturates rather than wrapping.
        assert_eq!(
            RateController::new(100, TIMESCALE, FRAME_DURATION, pixels).qp(),
            *QP_RANGE.end()
        );
    }

    #[test]
    fn overshooting_the_budget_coarsens_and_undershooting_refines() {
        let mut c = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64);
        let opened = c.qp();
        c.observe(c.picture_bits() * 2);
        assert!(
            c.qp() > opened,
            "a picture over budget must coarsen: {opened} -> {}",
            c.qp()
        );
        let mut c = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64);
        c.observe(c.picture_bits() / 4);
        assert!(
            c.qp() < opened,
            "a picture under budget must refine: {opened} -> {}",
            c.qp()
        );
        // Exactly on budget is exactly no movement.
        let mut c = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64);
        c.observe(c.picture_bits());
        assert_eq!(c.qp(), opened, "hitting the budget must not move the QP");
    }

    #[test]
    fn one_observation_moves_at_most_a_full_doubling_and_stays_in_range() {
        let mut c = RateController::new(1_000_000, TIMESCALE, FRAME_DURATION, 64 * 64);
        let opened = c.qp();
        c.observe(u64::from(u32::MAX));
        assert_eq!(
            c.qp(),
            (opened + MAX_QP_STEP).min(*QP_RANGE.end()),
            "a wildly oversized picture must still move one step"
        );
        // Repeated extremes clamp at the ends rather than running away.
        for _ in 0..64 {
            c.observe(u64::from(u32::MAX));
        }
        assert_eq!(c.qp(), *QP_RANGE.end());
        for _ in 0..64 {
            c.observe(1);
        }
        assert_eq!(c.qp(), *QP_RANGE.start());
    }

    /// The loop's whole claim: pointed at a source whose rate follows the
    /// model, it settles on the QP that spends the budget.
    #[test]
    fn a_deeper_stream_may_go_below_qp_zero() {
        // A budget far past what QP 0 spends opens at the bottom of the range:
        // 0 at 8 bits, and the deeper stream's own -12 once it allows it.
        let generous = RateController::new(u32::MAX, 30, 1, 16 * 16);
        assert_eq!(generous.qp(), 0);
        let mut deep = generous.with_min_qp(-12);
        assert_eq!(deep.qp(), -12);
        // Undershooting keeps refining, but never past the deeper floor.
        deep.observe(1);
        assert_eq!(deep.qp(), -12);
        // Overshooting coarsens out of it as an 8-bit stream would.
        deep.observe(u64::MAX / 2);
        assert_eq!(deep.qp(), -12 + MAX_QP_STEP);
    }

    #[test]
    fn the_loop_converges_on_the_qp_that_spends_the_budget() {
        // A synthetic picture costing `K * 2^(-qp/6)` bits.
        let k = 1_000_000.0f64;
        let cost = |qp: i32| (k * 2f64.powf(-f64::from(qp) / 6.0)) as u64;
        let mut c = RateController::new(2_000_000, TIMESCALE, FRAME_DURATION, 64 * 64);
        for _ in 0..12 {
            let bits = cost(c.qp());
            c.observe(bits);
        }
        let settled = cost(c.qp()) as f64 / c.picture_bits() as f64;
        assert!(
            (0.75..1.35).contains(&settled),
            "the loop settled at QP {} spending {settled:.3} of its budget",
            c.qp()
        );
    }
}
