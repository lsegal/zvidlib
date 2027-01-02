//! Frames: block switching, stereo coding, rate control, the bit reservoir
//! and the bitstream.
//!
//! Every channel runs the same filterbank, and block switching is decided
//! for all of them at once, one granule ahead: a granule whose window holds
//! an attack is coded as a short block, with a start block before it and a
//! stop block after. A stereo frame is coded mid/side when the model says
//! the two are cheaper to code that way than left/right, with both channels'
//! thresholds then the lower of the two.
//!
//! The rate control quantizes each granule to its masking threshold
//! first. A constant bit rate frame that needs more than its own bytes and
//! the reservoir hold raises every granule's noise in proportion instead;
//! one that needs less leaves the rest to the reservoir, and an adaptive
//! offset on the thresholds keeps the reservoir from running dry or
//! overflowing. A variable bit rate frame is the smallest frame the
//! granules' bits fit in.
//!
//! A frame's main data may start up to 511 bytes (255 in MPEG-2) back in the
//! frames before it, so a frame is held until its main data area is final:
//! filled, or out of reach of any later frame.

use std::collections::VecDeque;

use crate::bits::BitWriter;
use crate::filterbank::{
    Analysis, AttackDetector, BlockType, GRANULE, Mdct, Subbands, short_to_bitstream,
};
use crate::huffman;
use crate::psy::{MAX_BANDS, Masking, Model};
use crate::quantize::{BandSet, Granule, MAX_GRANULE_BITS, Quantizer};

/// Layer III bit rates in kbit/s by `bitrate_index` 1 to 14, for MPEG-1
/// and for MPEG-2 (ISO/IEC 11172-3 2.4.2.3, ISO/IEC 13818-3 2.4.2.3).
pub(crate) const MPEG1_BIT_RATES: [u32; 14] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];
pub(crate) const MPEG2_BIT_RATES: [u32; 14] = [
    8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160,
];

/// The sample rates the encoder writes, in the order of the band tables.
pub(crate) const SAMPLE_RATES: [u32; 6] = [44_100, 48_000, 32_000, 22_050, 24_000, 16_000];

/// The total delay from input to a decoder's output: the LAME tag's 576
/// samples of encoder delay and the 529 of a decoder's.
pub(crate) const TOTAL_DELAY: u32 = 576 + zvidlib_container::MP3_DECODER_DELAY;

/// The filterbank's own delay, which the input is padded up to
/// [`TOTAL_DELAY`] from: a granule of MDCT overlap and the polyphase pair's
/// 481 samples.
const FILTERBANK_DELAY: u32 = 576 + 481;

/// Zeros fed ahead of the input.
pub(crate) const LEADING_ZEROS: usize = (TOTAL_DELAY - FILTERBANK_DELAY) as usize;

/// The largest main data buffer a decoder is assumed to have: LAME's,
/// 1440 bytes, the largest frame.
const DECODER_BUFFER_BYTES: usize = 1440;

/// How the bit rate is chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RateControl {
    /// Every frame at this `bitrate_index`.
    Constant { index: usize },
    /// Each frame at the lowest rate that holds the quality asked for: 0 is
    /// the best, 9 the smallest.
    Variable { quality: u8 },
}

/// The lowpass, in Hz, for a stereo bit rate in kbit/s (LAME's table).
fn lowpass_for_rate(kbps: u32) -> f64 {
    const TABLE: [(u32, f64); 17] = [
        (8, 2_000.0),
        (16, 3_700.0),
        (24, 3_900.0),
        (32, 5_500.0),
        (40, 7_000.0),
        (48, 7_500.0),
        (56, 10_000.0),
        (64, 11_000.0),
        (80, 13_500.0),
        (96, 15_100.0),
        (112, 15_600.0),
        (128, 17_000.0),
        (160, 17_500.0),
        (192, 18_600.0),
        (224, 19_400.0),
        (256, 19_700.0),
        (320, 20_500.0),
    ];
    TABLE
        .iter()
        .rev()
        .find(|&&(rate, _)| kbps >= rate)
        .map_or(TABLE[0].1, |&(_, hz)| hz)
}

/// Each variable bit rate quality's threshold offset in dB and lowpass.
const VBR_QUALITY: [(f32, f64); 10] = [
    (-6.0, 19_500.0),
    (-4.5, 19_000.0),
    (-3.0, 18_600.0),
    (-1.5, 18_000.0),
    (0.0, 17_500.0),
    (1.5, 16_500.0),
    (3.0, 15_500.0),
    (4.5, 14_500.0),
    (6.0, 13_000.0),
    (8.0, 11_000.0),
];

struct Channel {
    analysis: Analysis,
    mdct: Mdct,
    attacks: AttackDetector,
    /// Partition thresholds of the channel's last long block.
    previous_thresholds: Vec<f32>,
}

/// One block of one channel, ready to quantize.
#[derive(Clone)]
struct Block {
    lines: [f32; 576],
    masking: Masking,
}

/// A frame whose main data area may still be written into.
struct PendingFrame {
    /// Header and side information.
    head: Vec<u8>,
    area: Vec<u8>,
    /// Where `area` starts in the stream of all main data areas.
    area_start: u64,
}

/// The encoder from granules of input to finished frames.
pub(crate) struct FrameEncoder {
    mpeg1: bool,
    sample_rate: u32,
    rate_index: usize,
    channels: usize,
    rate: RateControl,
    model: Model,
    quantizer: Quantizer,
    state: Vec<Channel>,
    /// The granule transformed next, per channel, once the one after it
    /// has been analyzed.
    waiting: Option<Vec<Subbands>>,
    /// The attacks, by third, of the granule before the waiting one and of
    /// the waiting one.
    attack_before: u8,
    attack_waiting: u8,
    previous_block: BlockType,
    /// Blocks of the frame being collected, by granule then channel.
    blocks: Vec<(BlockType, Vec<Block>)>,
    lowpass_line: usize,
    /// The offset, in dB, on every threshold.
    offset_db: f32,
    padding_remainder: u32,
    /// How far the main data stream is written, and where the last frame's
    /// area ends.
    fill: u64,
    area_end: u64,
    pending: VecDeque<PendingFrame>,
    finished: Vec<Vec<u8>>,
}

impl FrameEncoder {
    /// An encoder for one of [`SAMPLE_RATES`] and one or two channels.
    pub(crate) fn new(sample_rate: u32, channels: usize, rate: RateControl) -> Option<Self> {
        let rate_index = SAMPLE_RATES.iter().position(|&rate| rate == sample_rate)?;
        if !(1..=2).contains(&channels) {
            return None;
        }
        let mpeg1 = rate_index < 3;
        let (offset_db, lowpass) = match rate {
            RateControl::Constant { index } => {
                let kbps = Self::rates(mpeg1)[index];
                // A mono stream gets a stereo stream's bandwidth at twice
                // its rate.
                (0.0, lowpass_for_rate(kbps * (3 - channels as u32)))
            }
            RateControl::Variable { quality } => VBR_QUALITY[usize::from(quality.min(9))],
        };
        let lowpass = lowpass.min(f64::from(sample_rate) / 2.0);
        let lowpass_line = ((lowpass / (f64::from(sample_rate) / 1152.0)).round() as usize).min(576);
        Some(Self {
            mpeg1,
            sample_rate,
            rate_index,
            channels,
            rate,
            model: Model::new(sample_rate, rate_index),
            quantizer: Quantizer::new(mpeg1, rate_index),
            state: (0..channels)
                .map(|_| Channel {
                    analysis: Analysis::new(),
                    mdct: Mdct::new(),
                    attacks: AttackDetector::new(),
                    previous_thresholds: Vec::new(),
                })
                .collect(),
            waiting: None,
            attack_before: 0,
            attack_waiting: 0,
            previous_block: BlockType::Long,
            blocks: Vec::new(),
            lowpass_line,
            offset_db,
            padding_remainder: 0,
            fill: 0,
            area_end: 0,
            pending: VecDeque::new(),
            finished: Vec::new(),
        })
    }

    fn rates(mpeg1: bool) -> &'static [u32; 14] {
        if mpeg1 { &MPEG1_BIT_RATES } else { &MPEG2_BIT_RATES }
    }

    /// Granules per frame.
    pub(crate) fn granules(&self) -> usize {
        if self.mpeg1 { 2 } else { 1 }
    }

    /// Samples per channel per frame.
    pub(crate) fn frame_samples(&self) -> usize {
        self.granules() * GRANULE
    }

    fn side_info_bytes(&self) -> usize {
        match (self.mpeg1, self.channels) {
            (true, 1) => 17,
            (true, _) => 32,
            (false, 1) => 9,
            (false, _) => 17,
        }
    }

    /// The bytes of a frame at `bitrate_index` `index`, and whether it is
    /// padded.
    fn frame_bytes(&self, index: usize, remainder: &mut u32) -> (usize, bool) {
        let numerator = if self.mpeg1 { 144_000 } else { 72_000 } * Self::rates(self.mpeg1)[index];
        let bytes = (numerator / self.sample_rate) as usize;
        *remainder += numerator % self.sample_rate;
        if *remainder >= self.sample_rate {
            *remainder -= self.sample_rate;
            (bytes + 1, true)
        } else {
            (bytes, false)
        }
    }

    /// Analyzes one granule of input per channel, each [`GRANULE`] samples,
    /// and encodes whatever that completes.
    pub(crate) fn push(&mut self, input: &[&[f32]]) {
        let mut subbands = vec![[[0.0; 18]; 32]; self.channels];
        let mut attack = 0;
        for ((channel, out), samples) in self.state.iter_mut().zip(&mut subbands).zip(input) {
            channel.analysis.granule(samples, out);
            attack |= channel.attacks.detect(out);
        }
        if let Some(current) = self.waiting.replace(subbands) {
            // The block of `current` spans the granule before it and
            // `current`. An attack in `current` is in its second half, where
            // a long window would smear noise ahead of it; one in the last
            // third of the granule before is close enough to this block's
            // start to need it short too, and one earlier is not.
            let late = 0b100;
            let short_now = self.attack_before & late != 0 || self.attack_waiting != 0;
            let short_next = self.attack_waiting & late != 0 || attack != 0;
            let block = match (short_now, self.previous_block, short_next) {
                (true, _, _) => BlockType::Short,
                (false, BlockType::Short, true) => BlockType::Short,
                (false, BlockType::Short, false) => BlockType::Stop,
                (false, _, true) => BlockType::Start,
                (false, _, false) => BlockType::Long,
            };
            self.previous_block = block;
            if std::env::var_os("ZVID_MP3_DEBUG").is_some() { eprint!("{}", match block { BlockType::Long => 'L', BlockType::Start => 'S', BlockType::Short => '#', BlockType::Stop => 'E' }); }
            self.transform(&current, block);
        }
        self.attack_before = self.attack_waiting;
        self.attack_waiting = attack;
    }

    fn transform(&mut self, current: &[Subbands], block: BlockType) {
        let mut blocks = Vec::with_capacity(self.channels);
        for (channel, subbands) in self.state.iter_mut().zip(current) {
            let mut lines = [0.0; 576];
            channel.mdct.transform(subbands, block, &mut lines);
            if block.is_short() {
                for (index, line) in lines.iter_mut().enumerate() {
                    // Line 3k + w of subband s is window w's line 6s + k,
                    // three long lines wide.
                    let (subband, k) = (index / 18, index % 18 / 3);
                    if 3 * (6 * subband + k) >= self.lowpass_line {
                        *line = 0.0;
                    }
                }
                lines = short_to_bitstream(&lines, &crate::tables::SHORT_BANDS[self.rate_index]);
            } else {
                lines[self.lowpass_line..].fill(0.0);
            }
            let masking = if block.is_short() {
                self.model.short(&lines, &mut channel.previous_thresholds)
            } else {
                self.model.long(&lines, &mut channel.previous_thresholds)
            };
            blocks.push(Block { lines, masking });
        }
        self.blocks.push((block, blocks));
        if self.blocks.len() == self.granules() {
            let blocks = std::mem::take(&mut self.blocks);
            self.encode_frame(blocks);
        }
    }

    /// Whether to code a stereo frame mid/side, and its blocks so coded: a
    /// rough count of the bits each coding needs, from every band's
    /// signal-to-mask ratio.
    fn stereo(&self, blocks: &mut [(BlockType, Vec<Block>)]) -> bool {
        if self.channels != 2 {
            return false;
        }
        let mut left_right = 0.0_f64;
        let mut mid_side = 0.0_f64;
        let mut coded = Vec::with_capacity(blocks.len());
        for (block, channels) in blocks.iter() {
            let bands = BandSet::new(block.is_short(), self.rate_index);
            let (left, right) = (&channels[0], &channels[1]);
            let mut mid = left.clone();
            let mut side = right.clone();
            let root_half = std::f32::consts::FRAC_1_SQRT_2;
            for line in 0..576 {
                mid.lines[line] = (left.lines[line] + right.lines[line]) * root_half;
                side.lines[line] = (left.lines[line] - right.lines[line]) * root_half;
            }
            let cost = |energy: f32, allowed: f32| f64::from((energy / allowed).max(1.0)).log2();
            for band in 0..bands.count {
                let (start, end) = bands.ranges[band];
                let width = (end - start) as f64;
                let energy = |lines: &[f32; 576]| lines[start..end].iter().map(|v| v * v).sum::<f32>();
                let allowed = left.masking.allowed[band].min(right.masking.allowed[band]);
                mid.masking.energy[band] = energy(&mid.lines);
                side.masking.energy[band] = energy(&side.lines);
                mid.masking.allowed[band] = allowed;
                side.masking.allowed[band] = allowed;
                left_right += width
                    * (cost(left.masking.energy[band], left.masking.allowed[band])
                        + cost(right.masking.energy[band], right.masking.allowed[band]));
                mid_side += width
                    * (cost(mid.masking.energy[band], allowed)
                        + cost(side.masking.energy[band], allowed));
            }
            coded.push(vec![mid, side]);
        }
        if mid_side < left_right {
            for ((_, channels), coded) in blocks.iter_mut().zip(coded) {
                *channels = coded;
            }
            true
        } else {
            false
        }
    }

    fn quantize_all(
        &self,
        blocks: &[(BlockType, Vec<Block>)],
        offset_db: f32,
        budgets: Option<&[u32]>,
    ) -> Vec<Granule> {
        let scale = 10_f32.powf(offset_db / 10.0);
        let mut granules = Vec::new();
        for (block, channels) in blocks {
            for channel in channels {
                let allowed: [f32; MAX_BANDS] =
                    std::array::from_fn(|band| channel.masking.allowed[band] * scale);
                let budget = budgets.map_or(MAX_GRANULE_BITS, |budgets| budgets[granules.len()]);
                granules.push(self.quantizer.quantize(&channel.lines, *block, &allowed, budget));
            }
        }
        granules
    }

    /// The most main data bytes a frame of `frame_bytes` can reach back
    /// for.
    fn reservoir_limit(&self, frame_bytes: usize) -> usize {
        let pointer_limit = if self.mpeg1 { 511 } else { 255 };
        pointer_limit.min(DECODER_BUFFER_BYTES.saturating_sub(frame_bytes))
    }

    fn encode_frame(&mut self, mut blocks: Vec<(BlockType, Vec<Block>)>) {
        let mid_side = self.stereo(&mut blocks);
        let head_bytes = 4 + self.side_info_bytes();
        let total = |granules: &[Granule]| granules.iter().map(Granule::bits).sum::<u32>();
        let mut granules = self.quantize_all(&blocks, self.offset_db, None);
        let needed = total(&granules);
        let index = match self.rate {
            RateControl::Constant { index } => index,
            RateControl::Variable { .. } => {
                let mut remainder = self.padding_remainder;
                (0..14)
                    .find(|&index| {
                        let mut trial = remainder;
                        let (bytes, _) = self.frame_bytes(index, &mut trial);
                        let reservoir = (self.area_end - self.fill)
                            .min(self.reservoir_limit(bytes) as u64)
                            as usize;
                        needed as usize <= (bytes - head_bytes + reservoir) * 8
                    })
                    .unwrap_or_else(|| {
                        remainder = 0;
                        13
                    })
            }
        };
        let mut remainder = self.padding_remainder;
        let (frame_bytes, padded) = self.frame_bytes(index, &mut remainder);
        self.padding_remainder = remainder;
        let area_bytes = frame_bytes - head_bytes;
        let limit = self.reservoir_limit(frame_bytes);
        let area_start = self.area_end;
        if area_start - self.fill > limit as u64 {
            self.fill = area_start - limit as u64;
        }
        let reservoir = (area_start - self.fill) as usize;
        let capacity = ((reservoir + area_bytes) * 8) as u32;
        if let RateControl::Constant { .. } = self.rate {
            // Bits below this would leave more in the reservoir than the
            // next frame can reach, wasting them.
            let floor = (reservoir + area_bytes).saturating_sub(limit) as u32 * 8;
            let mut offset = self.offset_db;
            if needed > capacity || needed < floor {
                // Bits fall as the offset rises. Step away from the offset
                // until the bits cross into range, then bisect.
                let too_many = needed > capacity;
                let in_range = |bits: u32| bits <= capacity && bits >= floor;
                let mut inside = if too_many { None } else { Some((offset, std::mem::take(&mut granules))) };
                let mut outside = offset;
                let mut step = if too_many { 2.0 } else { -2.0 };
                let mut found = None;
                for _ in 0..6 {
                    let trial = offset + step;
                    let candidate = self.quantize_all(&blocks, trial, None);
                    let bits = total(&candidate);
                    if in_range(bits) {
                        found = Some((trial, candidate));
                        break;
                    }
                    if (too_many && bits <= capacity) || (!too_many && bits > capacity) {
                        // Crossed the whole range: bisect between the two.
                        if too_many {
                            inside = Some((trial, candidate));
                        }
                        break;
                    }
                    if !too_many {
                        inside = Some((trial, candidate));
                    }
                    outside = trial;
                    step *= 2.0;
                }
                if found.is_none() {
                    if let Some((edge, _)) = &inside {
                        let (mut fit, mut miss) = (*edge, if too_many { outside } else { offset + step });
                        for _ in 0..5 {
                            let middle = 0.5 * (fit + miss);
                            let candidate = self.quantize_all(&blocks, middle, None);
                            let bits = total(&candidate);
                            if bits <= capacity {
                                let done = in_range(bits);
                                fit = middle;
                                inside = Some((middle, candidate));
                                if done {
                                    break;
                                }
                            } else {
                                miss = middle;
                            }
                        }
                    }
                    found = inside;
                }
                match found {
                    Some((fitted_offset, fitted)) => {
                        offset = fitted_offset;
                        granules = fitted;
                    }
                    None => {
                        // Not even far over the thresholds fits: share the
                        // bits in proportion to what each granule needs.
                        offset += step;
                        let coarse = self.quantize_all(&blocks, offset, None);
                        let needed = total(&coarse).max(1);
                        let budgets: Vec<u32> = coarse
                            .iter()
                            .map(|granule| {
                                (u64::from(granule.bits()) * u64::from(capacity) / u64::from(needed))
                                    as u32
                            })
                            .collect();
                        granules = self.quantize_all(&blocks, offset, Some(&budgets));
                    }
                }
            }
            // Drift the offset toward what this frame needed, so the next
            // frames start close to it.
            self.offset_db = (0.7 * self.offset_db + 0.3 * offset).clamp(-40.0, 60.0);
            if std::env::var_os("ZVID_MP3_DEBUG2").is_some() { eprintln!("off {:.1} frame {:.1} ms {} bits {:?}", self.offset_db, offset, mid_side, granules.iter().map(|g| g.bits()).collect::<Vec<_>>()); }
        } else if needed > capacity {
            let budgets: Vec<u32> = granules
                .iter()
                .map(|granule| {
                    (u64::from(granule.bits()) * u64::from(capacity) / u64::from(needed)) as u32
                })
                .collect();
            granules = self.quantize_all(&blocks, self.offset_db, Some(&budgets));
        }

        // Main data: each granule's channels' scalefactors and Huffman code.
        let mut main = BitWriter::new();
        for granule in &granules {
            self.write_scalefactors(&mut main, granule);
            huffman::write(&mut main, &granule.values, &granule.layout);
        }
        debug_assert_eq!(
            main.bit_len(),
            granules.iter().map(|granule| granule.bits() as usize).sum::<usize>()
        );
        let main = main.into_bytes();
        debug_assert!(main.len() <= reservoir + area_bytes);

        let mut head = BitWriter::new();
        self.write_header(&mut head, index, padded, mid_side);
        self.write_side_info(&mut head, reservoir, &granules);
        let head = head.into_bytes();
        debug_assert_eq!(head.len(), head_bytes);

        self.pending.push_back(PendingFrame {
            head,
            area: vec![0; area_bytes],
            area_start,
        });
        self.area_end = area_start + area_bytes as u64;
        let mut position = self.fill;
        for byte in main {
            let frame = self
                .pending
                .iter_mut()
                .find(|frame| {
                    position >= frame.area_start
                        && position < frame.area_start + frame.area.len() as u64
                })
                .expect("main data lies in a pending frame's area");
            frame.area[(position - frame.area_start) as usize] = byte;
            position += 1;
        }
        self.fill = position;

        self.release(false);
    }

    /// Moves frames no later frame can write into to the finished list.
    fn release(&mut self, all: bool) {
        let reach = if self.mpeg1 { 511 } else { 255 };
        let final_before = self.fill.max(self.area_end.saturating_sub(reach));
        while let Some(frame) = self.pending.front() {
            if !all && frame.area_start + frame.area.len() as u64 > final_before {
                break;
            }
            let frame = self.pending.pop_front().expect("front exists");
            let mut bytes = frame.head;
            bytes.extend_from_slice(&frame.area);
            self.finished.push(bytes);
        }
    }

    /// Finished frames, in order.
    pub(crate) fn take_frames(&mut self) -> Vec<Vec<u8>> {
        std::mem::take(&mut self.finished)
    }

    /// Releases every frame still held.
    pub(crate) fn flush(&mut self) {
        self.release(true);
    }

    fn write_header(&self, writer: &mut BitWriter, index: usize, padded: bool, mid_side: bool) {
        writer.put(0x7ff, 11);
        writer.put(if self.mpeg1 { 0b11 } else { 0b10 }, 2);
        writer.put(0b01, 2); // Layer III
        writer.put(1, 1); // no CRC
        writer.put(index as u32 + 1, 4);
        writer.put((self.rate_index % 3) as u32, 2);
        writer.put(u32::from(padded), 1);
        writer.put(0, 1); // private
        if self.channels == 1 {
            writer.put(0b11, 2);
            writer.put(0, 2);
        } else {
            writer.put(0b01, 2); // joint stereo
            writer.put(if mid_side { 0b10 } else { 0 }, 2);
        }
        writer.put(0, 1); // copyright
        writer.put(1, 1); // original
        writer.put(0, 2); // no emphasis
    }

    fn write_side_info(&self, writer: &mut BitWriter, main_data_begin: usize, granules: &[Granule]) {
        if self.mpeg1 {
            writer.put(main_data_begin as u32, 9);
            writer.put(0, if self.channels == 1 { 5 } else { 3 });
            // No scalefactor reuse between granules.
            writer.put(0, 4 * self.channels as u32);
        } else {
            writer.put(main_data_begin as u32, 8);
            writer.put(0, self.channels as u32);
        }
        for granule in granules {
            let layout = &granule.layout;
            writer.put(granule.bits(), 12);
            writer.put(layout.big_values, 9);
            writer.put(u32::from(granule.global_gain), 8);
            writer.put(u32::from(granule.coding.compress), if self.mpeg1 { 4 } else { 9 });
            if granule.block == BlockType::Long {
                writer.put(0, 1);
                for &table in &layout.table_select {
                    writer.put(u32::from(table), 5);
                }
                writer.put(u32::from(layout.region0_count), 4);
                writer.put(u32::from(layout.region1_count), 3);
            } else {
                writer.put(1, 1);
                writer.put(granule.block as u32, 2);
                writer.put(0, 1); // not mixed
                for &table in &layout.table_select[..2] {
                    writer.put(u32::from(table), 5);
                }
                writer.put(0, 9); // subblock gains
            }
            if self.mpeg1 {
                writer.put(0, 1); // preflag
            }
            writer.put(u32::from(granule.scalefac_scale), 1);
            writer.put(u32::from(layout.count1_table_b), 1);
        }
    }

    fn write_scalefactors(&self, writer: &mut BitWriter, granule: &Granule) {
        let coding = &granule.coding;
        let mut index = 0;
        for (&count, &length) in coding.counts.iter().zip(&coding.lengths) {
            for _ in 0..count {
                writer.put(u32::from(granule.scalefactors[index]), u32::from(length));
                index += 1;
            }
        }
    }
}
