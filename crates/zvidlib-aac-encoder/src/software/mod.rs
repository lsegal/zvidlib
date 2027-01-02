//! zvidlib's own AAC-LC encoder, in pure Rust with no dependencies, for
//! targets with no platform encoder and for callers that ask to avoid one
//! (issue #704).
//!
//! The pipeline per 1024-sample frame:
//!
//! 1. Transient detection picks long or eight short windows per block, with
//!    start and stop windows around every short run (one block of
//!    look-ahead, which delays output but not timestamps).
//! 2. The sine-window MDCT (`filterbank`) produces 1024 coefficients.
//! 3. The psychoacoustic model (`psy`) gives each scalefactor band an
//!    energy and a masking threshold; channel pairs pick mid/side coding per
//!    band where it costs fewer bits for the same masking.
//! 4. The rate loop searches one threshold scale for the whole frame: each
//!    band takes the coarsest scalefactor whose quantization noise stays
//!    under its scaled threshold (`quantize`), codebooks are chosen by
//!    dynamic programming, and the scale is the lowest whose frame fits the
//!    bit budget (the target rate plus a bit reservoir).
//!
//! Frames are raw `raw_data_block()`s for MP4: single channel elements,
//! channel pair elements with a common window, and an LFE element for 5.1.
//! The encoder delay is exactly one frame, 1024 samples, reported as
//! [`AudioGapless::priming`]; the padding is whatever the last frame holds
//! past the input.
//!
//! HE-AAC v1 and v2 (issue #1034) run this same encoder as their core, at
//! half the output rate and band-limited to the SBR crossover, with [`sbr`]
//! adding each frame's SBR data (and, for v2, parametric stereo) in a fill
//! element. Their access units are 2048 output frames, and the priming is
//! the core's frame at the output rate, the decimator's delay, and the SBR
//! decoder's own [`SBR_DECODER_DELAY`](super::SBR_DECODER_DELAY).

mod bits;
mod filterbank;
mod psy;
mod quantize;
mod sbr;
mod tables;

use std::collections::VecDeque;

use bits::BitWriter;
use filterbank::{FilterBank, LONG, SHORT, WindowSequence};
use psy::{BandModel, TransientDetector};
use quantize::{Prepared, Quantized};

use crate::{
    AudioBuffer, AudioDrain, AudioEncoder, AudioEncoderConfig, AudioEncoderFormat, AudioGapless,
    Codec, EncodedSample, EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, Result,
    SampleDependency,
};

use super::{AacProfile, FRAME_LENGTH, SBR_DECODER_DELAY, esds_box, gapless_padding};

/// The input scale the AAC bit stream's quantizer and the decoders' output
/// assume: 16-bit PCM, where a decoder's output of 32768 is full scale.
const PCM_SCALE: f32 = 32_768.0;
/// The most bits one channel may spend on a frame (the decoder input buffer
/// ISO/IEC 14496-3 guarantees per channel).
const MAX_BITS_PER_CHANNEL: usize = 6144;
/// The low-pass cutoff of an LFE channel, in hertz.
const LFE_CUTOFF_HZ: f32 = 200.0;

/// How far the quality moves, in dB, per frame's worth of bits the
/// reservoir is off its half-full target.
const QUALITY_GAIN_DB: f32 = 1.0;
/// The finest and coarsest threshold scales the quality settles at, in dB.
const MIN_QUALITY_DB: f32 = -20.0;
const MAX_QUALITY_DB: f32 = 60.0;

/// The default bit rate for one full-bandwidth channel, in bits a second.
const DEFAULT_BITS_PER_CHANNEL: u32 = 64_000;
/// The lowest bit rate accepted for one channel.
const MIN_BITS_PER_CHANNEL: u32 = 8_000;
/// The default HE-AAC bit rate for each channel the core codes (the mono
/// downmix alone for v2), SBR included.
const DEFAULT_HIGH_EFFICIENCY_BITS_PER_CHANNEL: u32 = 32_000;

/// `ID_FIL`, the fill element that carries SBR data.
const ID_FIL: u32 = 6;

/// One scalefactor band layout: a window sequence, how many bands it codes,
/// and where each band's coefficients sit in the 1024-coefficient spectrum.
pub(super) struct Layout {
    sequence: WindowSequence,
    /// Coded bands per window group.
    max_sfb: usize,
    /// One group for long windows; eight one-window groups for short ones.
    groups: usize,
    offsets: &'static [u16],
}

impl Layout {
    fn window_len(&self) -> usize {
        if self.groups == 8 { SHORT } else { LONG }
    }

    fn band_count(&self) -> usize {
        self.groups * self.max_sfb
    }

    /// The coefficients of `band` in window group `group`.
    fn band(&self, group: usize, band: usize) -> std::ops::Range<usize> {
        let base = group * self.window_len();
        base + usize::from(self.offsets[band])..base + usize::from(self.offsets[band + 1])
    }

    fn section_length_bits(&self) -> u32 {
        if self.groups == 8 { 3 } else { 5 }
    }
}

/// The scalefactor band offsets for long and short windows at a sample rate
/// (ISO/IEC 14496-3 subpart 4, tables 4.129 through 4.147).
fn band_offsets(sample_rate: u32) -> (&'static [u16], &'static [u16]) {
    use tables::*;
    match sample_rate {
        92_017.. => (&SWB_OFFSET_96K_LONG, &SWB_OFFSET_64K_SHORT),
        75_132.. => (&SWB_OFFSET_96K_LONG, &SWB_OFFSET_64K_SHORT),
        55_426.. => (&SWB_OFFSET_64K_LONG, &SWB_OFFSET_64K_SHORT),
        37_566.. => (&SWB_OFFSET_48K_LONG, &SWB_OFFSET_48K_SHORT),
        27_713.. => (&SWB_OFFSET_32K_LONG, &SWB_OFFSET_48K_SHORT),
        18_783.. => (&SWB_OFFSET_24K_LONG, &SWB_OFFSET_24K_SHORT),
        9_391.. => (&SWB_OFFSET_16K_LONG, &SWB_OFFSET_16K_SHORT),
        _ => (&SWB_OFFSET_8K_LONG, &SWB_OFFSET_8K_SHORT),
    }
}

/// The number of bands of `offsets` (for a window of `window_len`
/// coefficients) that start below `cutoff_hz`.
fn bands_below(offsets: &[u16], window_len: usize, sample_rate: u32, cutoff_hz: f32) -> usize {
    let bin_hz = sample_rate as f32 / 2.0 / window_len as f32;
    let cutoff_bin = (cutoff_hz / bin_hz).ceil() as usize;
    offsets[..offsets.len() - 1]
        .iter()
        .take_while(|start| usize::from(**start) < cutoff_bin)
        .count()
        .max(1)
}

/// What kind of syntax element carries a group of channels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ElementKind {
    Single,
    Pair,
    LowFrequency,
}

impl ElementKind {
    fn id(self) -> u32 {
        match self {
            Self::Single => 0,
            Self::Pair => 1,
            Self::LowFrequency => 3,
        }
    }
}

/// The elements of an MPEG-4 `channelConfiguration` 1 through 6, in bit
/// stream order, and for each AAC channel the input channel it reads.
///
/// Input with more than two channels is in the WAVE (and FFmpeg) order:
/// front left, front right, front center, LFE, back left, back right for
/// 5.1; front left, right, center and back center for four channels; and
/// front left, right, center, back left and back right for five. The AAC
/// bit stream instead carries center first and the LFE last.
fn channel_layout(channels: u16) -> (&'static [ElementKind], &'static [usize]) {
    use ElementKind::*;
    match channels {
        1 => (&[Single], &[0]),
        2 => (&[Pair], &[0, 1]),
        3 => (&[Single, Pair], &[2, 0, 1]),
        4 => (&[Single, Pair, Single], &[2, 0, 1, 3]),
        5 => (&[Single, Pair, Pair], &[2, 0, 1, 3, 4]),
        6 => (&[Single, Pair, Pair, LowFrequency], &[2, 0, 1, 4, 5, 3]),
        other => unreachable!("caller already validated the channel count: {other}"),
    }
}

/// Whether this encoder supports `channels` input channels.
pub(super) fn supports_channels(channels: u16) -> bool {
    (1..=6).contains(&channels)
}

/// One element's state across frames.
struct Element {
    kind: ElementKind,
    instance_tag: u32,
    /// First AAC-order channel this element codes (one or two channels).
    first_channel: usize,
    detectors: Vec<TransientDetector>,
    previous_sequence: WindowSequence,
    /// Transient decisions for blocks detected but not yet encoded, oldest
    /// (the next block to encode) first.
    decisions: VecDeque<bool>,
}

impl Element {
    fn channel_count(&self) -> usize {
        if self.kind == ElementKind::Pair { 2 } else { 1 }
    }
}

/// The per-sample-rate tables the frame encoder needs.
struct Bands {
    long: &'static [u16],
    short: &'static [u16],
    long_model: BandModel,
    short_model: BandModel,
    /// Coded bands for full-bandwidth channels.
    long_max_sfb: usize,
    short_max_sfb: usize,
    /// Coded long bands for the LFE channel.
    lfe_max_sfb: usize,
}

/// One channel's analysis for the frame being encoded.
struct ChannelFrame {
    prepared: Prepared,
    energies: Vec<f32>,
    thresholds: Vec<f32>,
}

/// One element's analysis for the frame being encoded.
struct ElementFrame {
    kind: ElementKind,
    instance_tag: u32,
    layout: Layout,
    channels: Vec<ChannelFrame>,
    /// Per band, for channel pairs: whether the band is coded as mid/side.
    mid_side: Vec<bool>,
}

/// zvidlib's pure-Rust AAC encoder: AAC-LC, or HE-AAC v1 and v2 on an
/// AAC-LC core.
pub struct SoftwareAacEncoder {
    config: EncoderConfig,
    format: AudioEncoderFormat,
    /// Channels in the caller's interleaved input.
    input_channels: usize,
    /// The SBR and PS stage for HE-AAC, which decimates the input for the
    /// core.
    sbr: Option<sbr::SbrEncoder>,
    /// Output frames per access unit: 1024, or 2048 for HE-AAC.
    frame_length: u32,
    /// The encoder delay at the output rate.
    priming: u32,
    input_map: &'static [usize],
    filter_bank: FilterBank,
    bands: Bands,
    elements: Vec<Element>,
    /// Deinterleaved input in AAC channel order, scaled to 16-bit PCM; index
    /// 0 is input frame `buffer_start`, which starts out negative: the
    /// frame of silence the encoder delay puts before the input.
    buffers: Vec<Vec<f32>>,
    buffer_start: i64,
    /// The next block to detect transients in, and the next to encode.
    next_detect: u64,
    next_encode: u64,
    /// The bits one frame aims at, and the most it may spend.
    frame_bits: usize,
    max_frame_bits: usize,
    /// Bits earlier frames saved, which a demanding frame may spend.
    reservoir: usize,
    /// The threshold scale, in dB, frames are coded at unless their bits do
    /// not fit; adapted frame to frame to hold the average bit rate.
    quality_db: f32,
    scratch: BitWriter,
    total_input_frames: u64,
    finished: bool,
}

/// Creates the software encoder for an already validated configuration.
pub(super) fn create(
    configuration: &AudioEncoderConfig,
    bit_rate: Option<u32>,
) -> Box<dyn AudioEncoder> {
    Box::new(SoftwareAacEncoder::new(configuration, bit_rate))
}

impl SoftwareAacEncoder {
    fn new(configuration: &AudioEncoderConfig, bit_rate: Option<u32>) -> Self {
        let profile = AacProfile::from_codec_profile(configuration.profile)
            .expect("caller already validated the profile");
        let mode = match (profile, configuration.channels) {
            (AacProfile::LowComplexity, _) => None,
            (AacProfile::HighEfficiencyV2, _) => Some(sbr::Mode::ParametricStereo),
            (_, 1) => Some(sbr::Mode::Mono),
            _ => Some(sbr::Mode::Stereo),
        };
        // The core's rate and channels: half the rate for HE-AAC, and one
        // channel for v2's downmix.
        let sample_rate = if mode.is_some() {
            configuration.sample_rate / 2
        } else {
            configuration.sample_rate
        };
        let core_channels = mode.map_or(configuration.channels, |mode| {
            mode.core_channels() as u16
        });
        let channels = usize::from(core_channels);
        let (kinds, input_map) = channel_layout(core_channels);
        let full_channels = kinds
            .iter()
            .map(|kind| match kind {
                ElementKind::Single => 1,
                ElementKind::Pair => 2,
                ElementKind::LowFrequency => 0,
            })
            .sum::<u32>();

        let max_frame_bits = MAX_BITS_PER_CHANNEL * channels;
        let max_rate = (max_frame_bits as u64 * u64::from(sample_rate) / 1024) as u32;
        let default_per_channel = if mode.is_some() {
            DEFAULT_HIGH_EFFICIENCY_BITS_PER_CHANNEL
        } else {
            DEFAULT_BITS_PER_CHANNEL
        };
        let rate = bit_rate
            .unwrap_or(default_per_channel * full_channels)
            .clamp(MIN_BITS_PER_CHANNEL * channels as u32, max_rate);
        let frame_bits = (u64::from(rate) * 1024 / u64::from(sample_rate)) as usize;

        // The coded bandwidth grows with the bit rate each full channel gets.
        // With SBR the core stops at the crossover, which grows the same way
        // but SBR regenerates everything above it.
        let per_channel = rate as f32 / full_channels as f32;
        let sbr = mode.map(|mode| {
            let crossover = (3_000.0 + per_channel * 0.12).clamp(4_500.0, 9_000.0);
            sbr::SbrEncoder::new(mode, configuration.sample_rate, crossover)
        });
        let cutoff = match &sbr {
            Some(sbr) => sbr.crossover_hz(configuration.sample_rate),
            None => (4_000.0 + per_channel * 0.18)
                .min(20_000.0)
                .min(sample_rate as f32 / 2.0),
        };
        let (frame_length, priming) = if sbr.is_some() {
            (
                profile.frame_length(),
                2 * FRAME_LENGTH + sbr::downsample::DELAY + SBR_DECODER_DELAY,
            )
        } else {
            (FRAME_LENGTH, FRAME_LENGTH)
        };

        let filter_bank = FilterBank::new();
        let (long, short) = band_offsets(sample_rate);
        let bands = Bands {
            long,
            short,
            long_model: BandModel::new(
                long,
                LONG,
                sample_rate,
                full_scale_energy(&filter_bank, false),
            ),
            short_model: BandModel::new(
                short,
                SHORT,
                sample_rate,
                full_scale_energy(&filter_bank, true),
            ),
            long_max_sfb: bands_below(long, LONG, sample_rate, cutoff),
            short_max_sfb: bands_below(short, SHORT, sample_rate, cutoff),
            lfe_max_sfb: bands_below(long, LONG, sample_rate, LFE_CUTOFF_HZ),
        };

        let mut elements = Vec::new();
        let mut first_channel = 0;
        let mut tags = [0_u32; 4];
        for &kind in kinds {
            let tag = &mut tags[kind.id() as usize];
            let count = if kind == ElementKind::Pair { 2 } else { 1 };
            elements.push(Element {
                kind,
                instance_tag: *tag,
                first_channel,
                detectors: vec![TransientDetector::new(); count],
                previous_sequence: WindowSequence::OnlyLong,
                decisions: VecDeque::new(),
            });
            *tag += 1;
            first_channel += count;
        }

        Self {
            config: EncoderConfig {
                codec: Codec::Aac,
                timescale: configuration.sample_rate,
                decoder_config: esds_box(
                    profile,
                    configuration.sample_rate,
                    configuration.channels,
                ),
            },
            format: AudioEncoderFormat {
                sample_rate: configuration.sample_rate,
                channels: configuration.channels,
            },
            input_channels: usize::from(configuration.channels),
            sbr,
            frame_length,
            priming,
            input_map,
            filter_bank,
            bands,
            elements,
            buffers: vec![vec![0.0; LONG]; channels],
            buffer_start: -(LONG as i64),
            next_detect: 0,
            next_encode: 0,
            frame_bits,
            max_frame_bits,
            reservoir: 0,
            quality_db: 0.0,
            scratch: BitWriter::new(),
            total_input_frames: 0,
            finished: false,
        }
    }

    /// The input frame just past the last one buffered.
    fn buffered_end(&self) -> i64 {
        self.buffer_start + self.buffers[0].len() as i64
    }

    /// Whether every input frame block `block` covers, `(block - 1) * 1024`
    /// up to `(block + 1) * 1024`, is buffered.
    fn block_available(&self, block: u64) -> bool {
        (block as i64 + 1) * LONG as i64 <= self.buffered_end()
    }

    /// The 2048 input samples block `block` covers in AAC channel `channel`.
    fn block_samples(&self, channel: usize, block: u64) -> &[f32] {
        let start = ((block as i64 - 1) * LONG as i64 - self.buffer_start) as usize;
        &self.buffers[channel][start..start + 2 * LONG]
    }

    /// Detects transients in every buffered block, then encodes every block
    /// whose successor's decision is known. With `flush`, the last block is
    /// encoded too, as if the block after it held no transient.
    fn encode_ready(&mut self, flush: bool) -> Result<Vec<EncodedSample>> {
        let mut output = Vec::new();
        while self.block_available(self.next_detect) {
            let block = self.next_detect;
            for index in 0..self.elements.len() {
                let first = self.elements[index].first_channel;
                let count = self.elements[index].channel_count();
                let mut short = false;
                for offset in 0..count {
                    // The 1024 samples the eight short windows are centered
                    // on: block samples 576 up to 1600.
                    let start = (LONG - SHORT) / 2 + SHORT;
                    let samples =
                        self.block_samples(first + offset, block)[start..start + LONG].to_vec();
                    short |= self.elements[index].detectors[offset].detect(&samples);
                }
                let element = &mut self.elements[index];
                // An LFE channel only ever uses long windows.
                element
                    .decisions
                    .push_back(short && element.kind != ElementKind::LowFrequency);
            }
            self.next_detect += 1;
            while self.next_encode + 1 < self.next_detect {
                output.push(self.encode_block(false)?);
            }
        }
        if flush {
            while self.next_encode < self.next_detect {
                let last = self.next_encode + 1 == self.next_detect;
                output.push(self.encode_block(last)?);
            }
        }
        Ok(output)
    }

    /// Encodes block `next_encode` into one access unit.
    fn encode_block(&mut self, last: bool) -> Result<EncodedSample> {
        let block = self.next_encode;
        let mut frames = Vec::with_capacity(self.elements.len());
        for index in 0..self.elements.len() {
            let element = &mut self.elements[index];
            let short = element.decisions.pop_front().unwrap_or(false);
            let next_short = !last && element.decisions.front().copied().unwrap_or(false);
            let sequence = WindowSequence::choose(element.previous_sequence, short, next_short);
            element.previous_sequence = sequence;
            frames.push(self.analyze_element(index, block, sequence));
        }

        let extension = self.sbr.as_mut().map(|sbr| {
            let mut extension = BitWriter::new();
            sbr.write_frame(block, &mut extension);
            extension
        });
        let budget = (self.frame_bits + self.reservoir).min(self.max_frame_bits);
        let (quantized, used) = self.rate_loop(&frames, extension.as_ref(), budget);
        let mut writer = BitWriter::new();
        write_frame(&frames, &quantized, extension.as_ref(), &mut writer);
        debug_assert_eq!(writer.bit_len(), used);
        let data = writer.into_bytes();
        let used = data.len() * 8;
        let reservoir_size = self.max_frame_bits - self.frame_bits;
        let reservoir = self.reservoir as i64 + self.frame_bits as i64 - used as i64;
        self.reservoir = reservoir.clamp(0, reservoir_size as i64) as usize;
        // Steer the quality toward keeping the reservoir half full: a filling
        // reservoir means frames are cheaper than the target, so the next
        // ones can be finer, and a draining one the reverse.
        let error = (reservoir_size / 2) as f32 - self.reservoir as f32;
        self.quality_db = (self.quality_db + QUALITY_GAIN_DB * error / self.frame_bits as f32)
            .clamp(MIN_QUALITY_DB, MAX_QUALITY_DB);

        self.next_encode += 1;
        self.discard_consumed();
        let dts = i64::try_from(block * u64::from(self.frame_length))
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AAC sample position overflowed"))?;
        Ok(EncodedSample {
            data,
            dts,
            pts: dts,
            duration: self.frame_length,
            is_sync: true,
            dependency: SampleDependency::INDEPENDENT,
        })
    }

    /// Drops input no block still to be encoded or detected needs.
    fn discard_consumed(&mut self) {
        let keep_from = (self.next_encode as i64 - 1) * LONG as i64;
        let drop = (keep_from - self.buffer_start).max(0) as usize;
        if drop > 0 {
            for buffer in &mut self.buffers {
                buffer.drain(..drop);
            }
            self.buffer_start += drop as i64;
        }
    }

    /// Transforms one element's channels for `sequence` and runs the
    /// psychoacoustic model, picking mid/side bands for a channel pair.
    fn analyze_element(&self, index: usize, block: u64, sequence: WindowSequence) -> ElementFrame {
        let element = &self.elements[index];
        let bands = &self.bands;
        let (layout, model) = if sequence == WindowSequence::EightShort {
            (
                Layout {
                    sequence,
                    max_sfb: bands.short_max_sfb,
                    groups: 8,
                    offsets: bands.short,
                },
                &bands.short_model,
            )
        } else {
            let max_sfb = if element.kind == ElementKind::LowFrequency {
                bands.lfe_max_sfb
            } else {
                bands.long_max_sfb
            };
            (
                Layout {
                    sequence,
                    max_sfb,
                    groups: 1,
                    offsets: bands.long,
                },
                &bands.long_model,
            )
        };

        let mut spectra = Vec::with_capacity(element.channel_count());
        let mut analyses = Vec::with_capacity(element.channel_count());
        for offset in 0..element.channel_count() {
            let mut spectrum = vec![0.0_f32; LONG];
            self.filter_bank.analyze(
                self.block_samples(element.first_channel + offset, block),
                sequence,
                &mut spectrum,
            );
            analyses.push(psy::analyze(&spectrum, &layout, model));
            spectra.push(spectrum);
        }

        let mut mid_side = vec![false; layout.band_count()];
        if element.kind == ElementKind::Pair {
            choose_mid_side(&layout, &mut spectra, &mut analyses, &mut mid_side);
        }

        let channels = spectra
            .iter()
            .zip(analyses)
            .map(|(spectrum, (energies, thresholds))| ChannelFrame {
                prepared: Prepared::new(spectrum),
                energies,
                thresholds,
            })
            .collect();
        ElementFrame {
            kind: element.kind,
            instance_tag: element.instance_tag,
            layout,
            channels,
            mid_side,
        }
    }

    /// Codes the frame at the current quality, or, when that does not fit
    /// `budget` bits, at the finest threshold scale that does; returns the
    /// quantized channels and the frame's size in bits.
    fn rate_loop(
        &mut self,
        frames: &[ElementFrame],
        extension: Option<&BitWriter>,
        budget: usize,
    ) -> (Vec<Vec<Quantized>>, usize) {
        const STEP_DB: f32 = 0.5;
        let floor_db = self.quality_db;
        let attempt = |scale_db: f32, writer: &mut BitWriter| {
            let quantized = quantize_frame(frames, scale_db);
            writer.clear();
            write_frame(frames, &quantized, extension, writer);
            let bits = writer.bit_len();
            (quantized, bits)
        };
        let mut scratch = std::mem::take(&mut self.scratch);
        let mut best = attempt(floor_db, &mut scratch);
        if best.1 > budget {
            // Grow the scale until the frame fits; a high enough scale zeroes
            // every band, which always fits.
            let mut low = floor_db;
            let mut high = floor_db + 24.0;
            loop {
                let candidate = attempt(high, &mut scratch);
                if candidate.1 <= budget || high > 300.0 {
                    best = candidate;
                    break;
                }
                low = high;
                high += 24.0;
            }
            while high - low > STEP_DB {
                let middle = (low + high) / 2.0;
                let candidate = attempt(middle, &mut scratch);
                if candidate.1 <= budget {
                    best = candidate;
                    high = middle;
                } else {
                    low = middle;
                }
            }
        }
        self.scratch = scratch;
        best
    }
}

/// Picks, per band of a channel pair, whether mid/side coding needs fewer
/// bits for the same masking, by comparing perceptual entropy estimates,
/// and converts the chosen bands to mid (`(L + R) / 2`) and side
/// (`(L - R) / 2`) in place.
fn choose_mid_side(
    layout: &Layout,
    spectra: &mut [Vec<f32>],
    analyses: &mut [(Vec<f32>, Vec<f32>)],
    mid_side: &mut [bool],
) {
    let entropy = |energy: f32, threshold: f32, width: f32| {
        if energy > threshold && threshold > 0.0 {
            width * (energy / threshold).log2()
        } else {
            0.0
        }
    };
    for group in 0..layout.groups {
        for band in 0..layout.max_sfb {
            let index = group * layout.max_sfb + band;
            let range = layout.band(group, band);
            let width = range.len() as f32;
            let (left_energy, left_threshold) = (analyses[0].0[index], analyses[0].1[index]);
            let (right_energy, right_threshold) = (analyses[1].0[index], analyses[1].1[index]);
            let (mut mid_energy, mut side_energy) = (0.0_f32, 0.0_f32);
            for i in range.clone() {
                let mid = (spectra[0][i] + spectra[1][i]) / 2.0;
                let side = (spectra[0][i] - spectra[1][i]) / 2.0;
                mid_energy += mid * mid;
                side_energy += side * side;
            }
            // Noise in each of mid and side reaches both outputs, so each
            // gets half the stricter channel's threshold.
            let threshold = left_threshold.min(right_threshold) / 2.0;
            let separate = entropy(left_energy, left_threshold, width)
                + entropy(right_energy, right_threshold, width);
            let joint =
                entropy(mid_energy, threshold, width) + entropy(side_energy, threshold, width);
            if joint < separate {
                mid_side[index] = true;
                for i in range {
                    let (left, right) = (spectra[0][i], spectra[1][i]);
                    spectra[0][i] = (left + right) / 2.0;
                    spectra[1][i] = (left - right) / 2.0;
                }
                analyses[0].0[index] = mid_energy;
                analyses[1].0[index] = side_energy;
                analyses[0].1[index] = threshold;
                analyses[1].1[index] = threshold;
            }
        }
    }
}

/// Quantizes every channel of a frame with every threshold scaled by
/// `scale_db`.
fn quantize_frame(frames: &[ElementFrame], scale_db: f32) -> Vec<Vec<Quantized>> {
    let scale = 10_f32.powf(scale_db / 10.0);
    frames
        .iter()
        .map(|frame| {
            frame
                .channels
                .iter()
                .map(|channel| {
                    let allowed: Vec<f32> = channel.thresholds.iter().map(|t| t * scale).collect();
                    quantize::quantize(
                        &channel.prepared,
                        &frame.layout,
                        &channel.energies,
                        &allowed,
                    )
                })
                .collect()
        })
        .collect()
}

/// Writes one `raw_data_block()`: every element, the SBR fill element
/// after the one element an HE-AAC frame has, `ID_END`, byte alignment.
fn write_frame(
    frames: &[ElementFrame],
    quantized: &[Vec<Quantized>],
    extension: Option<&BitWriter>,
    writer: &mut BitWriter,
) {
    for (frame, channels) in frames.iter().zip(quantized) {
        writer.write(frame.kind.id(), 3);
        writer.write(frame.instance_tag, 4);
        if frame.kind == ElementKind::Pair {
            writer.write(1, 1); // common_window
            quantize::write_ics_info(&frame.layout, writer);
            let used = frame.mid_side.iter().filter(|m| **m).count();
            if used == 0 {
                writer.write(0, 2);
            } else if used == frame.mid_side.len() {
                writer.write(2, 2);
            } else {
                writer.write(1, 2);
                for &flag in &frame.mid_side {
                    writer.write_bool(flag);
                }
            }
            quantize::write_ics(&frame.layout, &channels[0], true, writer);
            quantize::write_ics(&frame.layout, &channels[1], true, writer);
        } else {
            quantize::write_ics(&frame.layout, &channels[0], false, writer);
        }
    }
    if let Some(extension) = extension {
        write_sbr_fill(extension, writer);
    }
    writer.write(7, 3); // ID_END
    writer.byte_align();
}

/// Writes a fill element whose `extension_payload()` is `EXT_SBR_DATA`
/// holding `extension`, padded to whole bytes.
fn write_sbr_fill(extension: &BitWriter, writer: &mut BitWriter) {
    let bytes = (4 + extension.bit_len()).div_ceil(8);
    writer.write(ID_FIL, 3);
    if bytes >= 15 {
        // count 15 escapes to 15 + esc_count - 1 bytes.
        writer.write(15, 4);
        writer.write((bytes - 14) as u32, 8);
    } else {
        writer.write(bytes as u32, 4);
    }
    writer.write(sbr::EXT_SBR_DATA, 4);
    writer.append(extension);
    writer.write(0, (bytes * 8 - 4 - extension.bit_len()) as u32);
}

impl AudioEncoder for SoftwareAacEncoder {
    fn config(&self) -> &EncoderConfig {
        &self.config
    }

    fn format(&self) -> AudioEncoderFormat {
        self.format
    }

    fn encode<'a>(
        &'a mut self,
        _index: FrameIndex,
        buffer: AudioBuffer,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move {
            if self.finished {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "the AAC encoder has already finished",
                ));
            }
            if buffer.sample_rate != self.format.sample_rate
                || buffer.channels != self.format.channels
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "audio buffer format does not match the AAC encoder",
                ));
            }
            let frames = buffer.samples.len() / self.input_channels;
            self.push_input(&buffer.samples);
            self.total_input_frames += frames as u64;
            self.encode_ready(false)
        })
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, AudioDrain> {
        Box::pin(async move {
            if self.finished {
                return Ok(AudioDrain {
                    samples: Vec::new(),
                    gapless: AudioGapless::default(),
                });
            }
            self.finished = true;
            // Access unit k presents output frames k * frame_length onward,
            // the first `priming` of them ahead of the input, so the stream
            // needs enough of them to present every input frame past that.
            let frames = (u64::from(self.priming) + self.total_input_frames)
                .div_ceil(u64::from(self.frame_length));
            if self.sbr.is_some() {
                // Silence through the decimator and SBR analysis up to the
                // last frame's end; block k reads core frames up to (k + 1) *
                // 1024, which is input frame (k + 1) * 2048.
                let missing = frames * u64::from(self.frame_length) - self.total_input_frames;
                let silence = vec![0.0; missing as usize * self.input_channels];
                self.push_input(&silence);
            }
            // Frame k decodes core frames (k - 1) * 1024 up to k * 1024, and
            // the last block reads one frame beyond that, which is silence.
            let end = (frames * u64::from(FRAME_LENGTH)) as i64;
            let missing = (end - self.buffered_end()).max(0) as usize;
            for buffer in &mut self.buffers {
                buffer.resize(buffer.len() + missing, 0.0);
            }
            let samples = self.encode_ready(true)?;
            let padding = gapless_padding(
                self.next_encode * u64::from(self.frame_length),
                self.priming,
                self.total_input_frames,
            )?;
            Ok(AudioDrain {
                samples,
                gapless: AudioGapless {
                    priming: self.priming,
                    padding,
                },
            })
        })
    }
}

impl SoftwareAacEncoder {
    /// Appends interleaved input to the core's buffers: deinterleaved and
    /// reordered for AAC-LC, or through SBR's decimator for HE-AAC.
    fn push_input(&mut self, samples: &[f32]) {
        if let Some(sbr) = &mut self.sbr {
            let scaled: Vec<f32> = samples.iter().map(|sample| sample * PCM_SCALE).collect();
            let mut core = vec![Vec::new(); self.buffers.len()];
            sbr.push(&scaled, &mut core);
            for (buffer, core) in self.buffers.iter_mut().zip(core) {
                buffer.extend(core);
            }
            return;
        }
        let frames = samples.len() / self.input_channels;
        for (channel, &input) in self.input_map.iter().enumerate() {
            let target = &mut self.buffers[channel];
            target.reserve(frames);
            target.extend(
                samples
                    .iter()
                    .skip(input)
                    .step_by(self.input_channels)
                    .map(|sample| sample * PCM_SCALE),
            );
        }
    }
}

/// The energy one MDCT coefficient holds for a full-scale sine centered on
/// it, measured through the filter bank itself so the absolute threshold of
/// hearing lands on the same scale as the spectrum.
fn full_scale_energy(filter_bank: &FilterBank, short: bool) -> f32 {
    let window_len = if short { SHORT } else { LONG };
    let bin = window_len / 4;
    let frequency = (bin as f64 + 0.5) / (2 * window_len) as f64;
    let block: Vec<f32> = (0..2 * LONG)
        .map(|n| {
            (f64::from(PCM_SCALE) * (2.0 * std::f64::consts::PI * frequency * n as f64).cos())
                as f32
        })
        .collect();
    let mut spectrum = vec![0.0_f32; LONG];
    let sequence = if short {
        WindowSequence::EightShort
    } else {
        WindowSequence::OnlyLong
    };
    filter_bank.analyze(&block, sequence, &mut spectrum);
    spectrum[..window_len]
        .iter()
        .map(|x| x * x)
        .fold(0.0, f32::max)
}
