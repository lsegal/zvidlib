//! Spectral band replication (SBR) and parametric stereo (PS) for HE-AAC v1
//! and v2 (ISO/IEC 14496-3 subclauses 4.6.18 and 8.6.4), issue #1034.
//!
//! The AAC-LC core runs at half the output rate on a decimated copy of the
//! input, coding only the band below the SBR crossover. A 64-band QMF
//! analysis of the original input, delayed to line up with the decoder's own
//! QMF domain, gives each frame's high-band envelope: one, two or four
//! envelopes on a fixed grid depending on how much the high band's energy
//! moves within the frame, with a noise floor and an inverse-filtering level
//! per noise band from how much less tonal the original is than the low band
//! the decoder transposes. For HE-AAC v2 the core and SBR code a mono
//! downmix, and PS adds 20 bands of inter-channel intensity and coherence.
//!
//! Each frame's SBR data is an `EXT_SBR_DATA` fill element after the core's
//! channel element, with the header repeated in every frame so a decoder can
//! start anywhere.

mod bands;
pub(super) mod downsample;
mod ps;
mod qmf;
mod tables;

use std::collections::VecDeque;

use super::bits::BitWriter;
use bands::FrequencyBands;
use downsample::Downsampler;
use qmf::{BANDS, QmfAnalysis, Slot, power};

/// QMF time slots in one frame (2048 output samples).
const FRAME_SLOTS: usize = 32;
/// How many QMF slots a decoder's envelope adjustment trails the analysis of
/// the same frame's core output: `t_HFGen` (8) less `t_HFAdj` (2).
const DECODER_LAG_SLOTS: i64 = 6;
/// The AAC-LC core's own delay, one frame, at the output rate.
const CORE_DELAY: u32 = 2048;
/// `NOISE_FLOOR_OFFSET`: a noise-floor value of 6 means equal noise and
/// transposed signal.
const NOISE_FLOOR_OFFSET: i32 = 6;
/// The largest noise-floor value, which means almost no added noise.
const MAX_NOISE_FLOOR: i32 = 30;
/// Tonality (tonal to noise energy) is capped here; anything above is a
/// pure tone for every decision made from it.
const MAX_TONALITY: f32 = 1_000.0;

/// `bs_limiter_gains`: how far the decoder may raise one subband's gain over
/// its limiter band's average.
const LIMITER_GAINS: u32 = 3;

/// The `extension_type` of a fill element carrying SBR data.
pub(super) const EXT_SBR_DATA: u32 = 13;

/// How an HE-AAC stream's channels are coded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Mode {
    /// HE-AAC v1 on one channel.
    Mono,
    /// HE-AAC v1 on a channel pair.
    Stereo,
    /// HE-AAC v2: a mono core and SBR, plus parametric stereo.
    ParametricStereo,
}

impl Mode {
    /// Channels the core and SBR code.
    pub(super) fn core_channels(self) -> usize {
        if self == Self::Stereo { 2 } else { 1 }
    }

    fn input_channels(self) -> usize {
        if self == Self::Mono { 1 } else { 2 }
    }
}

/// The SBR (and PS) half of an HE-AAC encoder.
pub(super) struct SbrEncoder {
    mode: Mode,
    bands: FrequencyBands,
    /// Analysis banks: one per core channel, then left and right for PS.
    analyses: Vec<QmfAnalysis>,
    /// Input not yet a whole time slot, per analysis bank.
    partial: Vec<Vec<f32>>,
    /// Analyzed time slots per bank; index 0 is slot `first_slot`.
    slots: Vec<VecDeque<Slot>>,
    first_slot: i64,
    downsamplers: Vec<Downsampler>,
    downmixer: Downmixer,
}

/// HE-AAC v2's mono downmix, `(L + R) / 2` scaled so it carries the average
/// of the two channels' energy: the decoder's upmix spreads the mono core's
/// energy over both channels, so a plain average of uncorrelated channels
/// would come back 3 dB quieter.
struct Downmixer {
    /// Smoothed energies of left, right and the plain average.
    energies: [f32; 3],
    /// The smoothing factor per sample.
    decay: f32,
}

impl Downmixer {
    fn new(sample_rate: u32) -> Self {
        // A 20 ms time constant follows the signal without modulating it.
        Self {
            energies: [0.0; 3],
            decay: (-1.0 / (0.02 * sample_rate as f32)).exp(),
        }
    }

    fn downmix(&mut self, left: f32, right: f32) -> f32 {
        let average = (left + right) / 2.0;
        for (energy, sample) in self.energies.iter_mut().zip([left, right, average]) {
            *energy = self.decay * *energy + (1.0 - self.decay) * sample * sample;
        }
        let [left_energy, right_energy, average_energy] = self.energies;
        // Up to 6 dB, for channels that nearly cancel.
        let gain = if average_energy > 0.0 {
            ((left_energy + right_energy) / (2.0 * average_energy))
                .sqrt()
                .clamp(1.0, 2.0)
        } else {
            1.0
        };
        average * gain
    }
}

/// One channel's parameters for a frame.
struct ChannelData {
    /// Envelopes on the fixed grid: 1, 2 or 4.
    envelopes: usize,
    /// Quantized envelope energies, per envelope and band.
    energies: Vec<Vec<i32>>,
    /// Quantized noise floors, per noise envelope and noise band.
    noise: Vec<Vec<i32>>,
    /// `bs_invf_mode` per noise band.
    inverse_filtering: Vec<u32>,
}

impl SbrEncoder {
    /// An encoder for output rate `sample_rate` with its crossover near
    /// `crossover_hz`.
    pub(super) fn new(mode: Mode, sample_rate: u32, crossover_hz: f32) -> Self {
        let bands = FrequencyBands::choose(
            sample_rate,
            crossover_hz,
            16_000.0_f32.min(sample_rate as f32 / 2.0),
        );
        let banks = mode.core_channels() + if mode == Mode::ParametricStereo { 2 } else { 0 };
        let mut encoder = Self {
            mode,
            bands,
            analyses: vec![QmfAnalysis::new(); banks],
            partial: vec![Vec::with_capacity(BANDS); banks],
            slots: vec![VecDeque::new(); banks],
            first_slot: 0,
            downsamplers: vec![Downsampler::new(); mode.core_channels()],
            downmixer: Downmixer::new(sample_rate),
        };
        // The analysis sees the input as the decoder's QMF sees the core's
        // output: behind by the core's delay and the decimator's.
        let delay = (CORE_DELAY + downsample::DELAY) as usize;
        for bank in 0..banks {
            encoder.analyze(bank, std::iter::repeat_n(0.0, delay));
        }
        encoder
    }

    /// The crossover the core codes up to, in hertz at the output rate.
    pub(super) fn crossover_hz(&self, sample_rate: u32) -> f32 {
        self.bands.low as f32 * sample_rate as f32 / 128.0
    }

    /// Takes interleaved output-rate input, already at PCM scale, and
    /// appends the decimated core signal to `core`, one buffer per core
    /// channel.
    pub(super) fn push(&mut self, input: &[f32], core: &mut [Vec<f32>]) {
        let channels = self.mode.input_channels();
        match self.mode {
            Mode::Mono | Mode::Stereo => {
                for channel in 0..channels {
                    let samples = input.iter().skip(channel).step_by(channels).copied();
                    self.analyze(channel, samples.clone());
                    self.downsamplers[channel].push(samples, &mut core[channel]);
                }
            }
            Mode::ParametricStereo => {
                let downmix: Vec<f32> = input
                    .chunks_exact(2)
                    .map(|pair| self.downmixer.downmix(pair[0], pair[1]))
                    .collect();
                self.analyze(0, downmix.iter().copied());
                self.downsamplers[0].push(downmix.into_iter(), &mut core[0]);
                for channel in 0..2 {
                    let samples = input.iter().skip(channel).step_by(2).copied();
                    self.analyze(1 + channel, samples);
                }
            }
        }
    }

    fn analyze(&mut self, bank: usize, samples: impl Iterator<Item = f32>) {
        for sample in samples {
            let partial = &mut self.partial[bank];
            partial.push(sample);
            if partial.len() == BANDS {
                let slot = self.analyses[bank].analyze(partial);
                partial.clear();
                self.slots[bank].push_back(slot);
            }
        }
    }

    /// Slot `index` of analysis bank `bank`; silence before the input.
    fn slot(&self, bank: usize, index: i64) -> &Slot {
        static SILENCE: Slot = [[0.0; 2]; BANDS];
        if index < self.first_slot {
            return &SILENCE;
        }
        &self.slots[bank][(index - self.first_slot) as usize]
    }

    /// Writes frame `frame`'s `sbr_extension_data()` and drops the analysis
    /// no later frame needs.
    pub(super) fn write_frame(&mut self, frame: u64, writer: &mut BitWriter) {
        let start = frame as i64 * FRAME_SLOTS as i64 - DECODER_LAG_SLOTS;
        for bank in 0..self.slots.len() {
            assert!(
                start + FRAME_SLOTS as i64 <= self.first_slot + self.slots[bank].len() as i64,
                "SBR frame {frame} needs input the encoder has not analyzed"
            );
        }
        let envelopes = (0..self.mode.core_channels())
            .map(|bank| self.envelope_count(bank, start))
            .max()
            .unwrap_or(1);
        let data: Vec<ChannelData> = (0..self.mode.core_channels())
            .map(|bank| self.channel_data(bank, start, envelopes))
            .collect();
        self.write_extension(&data, start, writer);

        let keep_from = start + FRAME_SLOTS as i64;
        let drop = (keep_from - self.first_slot).max(0) as usize;
        for slots in &mut self.slots {
            slots.drain(..drop.min(slots.len()));
        }
        self.first_slot += drop as i64;
    }

    /// How many envelopes the fixed grid needs for how much the high band's
    /// energy moves across the frame starting at slot `start`.
    fn envelope_count(&self, bank: usize, start: i64) -> usize {
        let (low, high) = (self.bands.low, self.bands.high);
        let quarters: Vec<f32> = (0..4)
            .map(|quarter| {
                (0..FRAME_SLOTS / 4)
                    .map(|l| {
                        let slot = self.slot(bank, start + (quarter * FRAME_SLOTS / 4 + l) as i64);
                        slot[low..high].iter().map(|x| power(*x)).sum::<f32>()
                    })
                    .sum()
            })
            .collect();
        // A floor well under any audible high band keeps silence and noise
        // in it from switching the grid.
        let floor = 1e4 * (FRAME_SLOTS / 4 * (high - low)) as f32;
        let ratio = |a: f32, b: f32| (a.max(floor) / b.max(floor)).max(b.max(floor) / a.max(floor));
        let quarter_swing = quarters
            .windows(2)
            .map(|pair| ratio(pair[0], pair[1]))
            .fold(1.0, f32::max);
        if quarter_swing > 8.0 {
            4
        } else if ratio(quarters[0] + quarters[1], quarters[2] + quarters[3]) > 3.0 {
            2
        } else {
            1
        }
    }

    /// Estimates and quantizes one channel's envelopes, noise floors and
    /// inverse filtering.
    fn channel_data(&self, bank: usize, start: i64, envelopes: usize) -> ChannelData {
        // A single envelope always codes at 1.5 dB; more at the header's
        // 3 dB.
        let fine = envelopes == 1;
        let slots_per_envelope = FRAME_SLOTS / envelopes;
        let borders = self.bands.envelope(fine);
        let energies = (0..envelopes)
            .map(|envelope| {
                let first = start + (envelope * slots_per_envelope) as i64;
                let values = borders.windows(2).map(|band| {
                    let mut sum = 0.0_f64;
                    for l in 0..slots_per_envelope {
                        let slot = self.slot(bank, first + l as i64);
                        sum += slot[band[0]..band[1]]
                            .iter()
                            .map(|x| f64::from(power(*x)))
                            .sum::<f64>();
                    }
                    sum / (slots_per_envelope * (band[1] - band[0])) as f64
                });
                quantize_envelope(values, fine)
            })
            .collect();

        let tonality = |k: usize| self.tonality(bank, start, k);
        let width = (self.bands.low - 1)
            .min(self.bands.high - self.bands.low)
            .max(1);
        let source = |k: usize| self.bands.low - width + (k - self.bands.low) % width;
        let mut floors = Vec::new();
        let mut inverse_filtering = Vec::new();
        for band in self.bands.noise.windows(2) {
            let count = (band[1] - band[0]) as f32;
            let original = (band[0]..band[1]).map(tonality).sum::<f32>() / count;
            let transposed = (band[0]..band[1]).map(|k| tonality(source(k))).sum::<f32>() / count;
            // The noise the decoder has to add is the original's noise share
            // less what the transposed band already brings, and at least the
            // energy the transposed band has nothing in the right subbands
            // to scale up to (a tone with no tone under it to transpose).
            let noise_share = 1.0 / (1.0 + original) - 1.0 / (1.0 + transposed);
            let missing = self.missing_share(bank, start, band[0]..band[1], source);
            let added = noise_share.max(missing).clamp(0.0, 0.99);
            let ratio = added / (1.0 - added).max(1e-6);
            let value = if ratio <= 0.0 {
                MAX_NOISE_FLOOR
            } else {
                (NOISE_FLOOR_OFFSET as f32 - ratio.log2()).round() as i32
            };
            floors.push(value.clamp(0, MAX_NOISE_FLOOR));
            inverse_filtering.push(if transposed < 4.0 || original * 2.0 > transposed {
                0
            } else if original * 8.0 > transposed {
                1
            } else {
                2
            });
        }
        let noise_envelopes = if envelopes == 1 { 1 } else { 2 };
        ChannelData {
            envelopes,
            energies,
            noise: vec![floors; noise_envelopes],
            inverse_filtering,
        }
    }

    /// The share of the original energy in subbands `range` the decoder
    /// cannot reach by scaling the transposed subbands `source(k)`: their
    /// gains are limited to the limiter's 3 dB over the band's average gain.
    fn missing_share(
        &self,
        bank: usize,
        start: i64,
        range: std::ops::Range<usize>,
        source: impl Fn(usize) -> usize,
    ) -> f32 {
        let energy = |k: usize| {
            (0..FRAME_SLOTS as i64)
                .map(|l| f64::from(power(self.slot(bank, start + l)[k])))
                .sum::<f64>()
        };
        let original: Vec<f64> = range.clone().map(energy).collect();
        let transposed: Vec<f64> = range.map(|k| energy(source(k))).collect();
        let (total, available) = (original.iter().sum::<f64>(), transposed.iter().sum::<f64>());
        if total <= 0.0 {
            return 0.0;
        }
        if available <= 0.0 {
            return 1.0;
        }
        let scale = 2.0 * total / available;
        let reached: f64 = original
            .iter()
            .zip(&transposed)
            .map(|(original, transposed)| original.min(scale * transposed))
            .sum();
        (1.0 - reached / total) as f32
    }

    /// Subband `k`'s tonality over the frame starting at slot `start`: the
    /// ratio of its predictable to unpredictable energy from one slot to the
    /// next.
    fn tonality(&self, bank: usize, start: i64, k: usize) -> f32 {
        let (mut energy, mut previous_energy) = (0.0_f64, 0.0_f64);
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for l in 1..FRAME_SLOTS as i64 {
            let [a_re, a_im] = self.slot(bank, start + l)[k].map(f64::from);
            let [b_re, b_im] = self.slot(bank, start + l - 1)[k].map(f64::from);
            energy += a_re * a_re + a_im * a_im;
            previous_energy += b_re * b_re + b_im * b_im;
            re += a_re * b_re + a_im * b_im;
            im += a_im * b_re - a_re * b_im;
        }
        if energy <= 0.0 || previous_energy <= 0.0 {
            return 0.0;
        }
        let correlation = ((re * re + im * im) / (energy * previous_energy)).min(1.0) as f32;
        (correlation / (1.0 - correlation).max(1.0 / MAX_TONALITY)).min(MAX_TONALITY)
    }

    fn write_extension(&self, data: &[ChannelData], start: i64, writer: &mut BitWriter) {
        // sbr_header(), in every frame.
        writer.write_bool(true); // bs_header_flag
        writer.write(1, 1); // bs_amp_res: 3 dB where the grid allows it
        writer.write(u32::from(self.bands.start_freq), 4);
        writer.write(u32::from(self.bands.stop_freq), 4);
        writer.write(0, 3); // bs_xover_band
        writer.write(0, 2); // bs_reserved
        writer.write(0, 1); // bs_header_extra_1
        writer.write(1, 1); // bs_header_extra_2
        writer.write(2, 2); // bs_limiter_bands: the default two per octave
        writer.write(LIMITER_GAINS, 2);
        writer.write(1, 1); // bs_interpol_freq
        writer.write(1, 1); // bs_smoothing_mode

        writer.write(0, 1); // bs_data_extra
        if data.len() == 2 {
            writer.write(0, 1); // bs_coupling
        }
        for channel in data {
            write_grid(channel.envelopes, writer);
        }
        for channel in data {
            // bs_df_env and bs_df_noise: every value is coded across
            // frequency.
            writer.write(0, (channel.envelopes + channel.noise.len()) as u32);
        }
        for channel in data {
            for &mode in &channel.inverse_filtering {
                writer.write(mode, 2);
            }
        }
        for channel in data {
            write_envelopes(channel, writer);
        }
        for channel in data {
            write_noise(channel, writer);
        }
        for _ in data {
            writer.write(0, 1); // bs_add_harmonic_flag
        }
        if self.mode == Mode::ParametricStereo {
            let mut payload = BitWriter::new();
            payload.write(ps::EXTENSION_ID, 2);
            let parameters = ps::estimate(
                |l| (self.slot(1, start + l), self.slot(2, start + l)),
                FRAME_SLOTS as i64,
            );
            ps::write(&parameters, &mut payload);
            writer.write(1, 1); // bs_extended_data
            let bytes = payload.bit_len().div_ceil(8);
            if bytes >= 15 {
                writer.write(15, 4);
                writer.write((bytes - 15) as u32, 8);
            } else {
                writer.write(bytes as u32, 4);
            }
            payload.byte_align();
            writer.append(&payload);
        } else {
            writer.write(0, 1); // bs_extended_data
        }
    }
}

/// Quantizes mean subband energies to `bs_amp_res` steps (1.5 dB when
/// `fine`, else 3 dB) of `64 * 2^(value / steps)`, keeping every delta
/// across frequency within what its Huffman code can carry.
fn quantize_envelope(values: impl Iterator<Item = f64>, fine: bool) -> Vec<i32> {
    let (steps, first_max, delta_max) = if fine { (2.0, 127, 60) } else { (1.0, 63, 31) };
    let mut out: Vec<i32> = Vec::new();
    for value in values {
        let wanted = (steps * (value.max(64.0) / 64.0).log2()).round() as i32;
        let quantized = match out.last() {
            None => wanted.clamp(0, first_max),
            Some(&previous) => wanted.clamp(previous - delta_max, previous + delta_max),
        };
        out.push(quantized.clamp(0, 127));
    }
    out
}

/// A `FIXFIX` grid of `envelopes` equal envelopes, at high frequency
/// resolution for a single envelope and low for more.
fn write_grid(envelopes: usize, writer: &mut BitWriter) {
    writer.write(0, 2); // bs_frame_class: FIXFIX
    writer.write(envelopes.trailing_zeros(), 2);
    writer.write_bool(envelopes == 1); // bs_freq_res
}

fn write_envelopes(channel: &ChannelData, writer: &mut BitWriter) {
    let fine = channel.envelopes == 1;
    for values in &channel.energies {
        writer.write(values[0] as u32, if fine { 7 } else { 6 });
        for pair in values.windows(2) {
            let delta = pair[1] - pair[0];
            if fine {
                write_code(&tables::ENVELOPE_1_5_DB_FREQUENCY, delta, writer);
            } else {
                write_code(&tables::ENVELOPE_3_0_DB_FREQUENCY, delta, writer);
            }
        }
    }
}

fn write_noise(channel: &ChannelData, writer: &mut BitWriter) {
    for values in &channel.noise {
        writer.write(values[0] as u32, 5);
        for pair in values.windows(2) {
            write_code(
                &tables::ENVELOPE_3_0_DB_FREQUENCY,
                pair[1] - pair[0],
                writer,
            );
        }
    }
}

/// Writes `delta`'s codeword from a Huffman table of `(offset, codes)`.
pub(super) fn write_code<const N: usize>(
    (offset, codes): &(i32, [(u32, u8); N]),
    delta: i32,
    writer: &mut BitWriter,
) {
    let (code, length) = codes[(delta - offset) as usize];
    writer.write(code, u32::from(length));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic white noise at PCM scale.
    fn noise(seed: &mut u64, level: f32) -> f32 {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((*seed >> 40) as f32 / (1 << 24) as f32 - 0.5) * 2.0 * level
    }

    fn encoder_fed(mode: Mode, frames: usize, sample: impl FnMut(usize) -> [f32; 2]) -> SbrEncoder {
        let mut encoder = SbrEncoder::new(mode, 48_000, 6_000.0);
        let channels = mode.input_channels();
        let mut sample = sample;
        let input: Vec<f32> = (0..frames)
            .flat_map(|n| sample(n).into_iter().take(channels))
            .collect();
        let mut core = vec![Vec::new(); mode.core_channels()];
        encoder.push(&input, &mut core);
        assert_eq!(core[0].len(), frames / 2);
        encoder
    }

    #[test]
    fn envelopes_quantize_to_64_times_powers_of_two() {
        let values = [64.0, 128.0, 64.0 * 2_f64.powf(10.5), 1.0];
        assert_eq!(quantize_envelope(values.into_iter(), true), [0, 2, 21, 0]);
        assert_eq!(quantize_envelope(values.into_iter(), false), [0, 1, 11, 0]);
        // A jump too big for one Huffman delta is spread over the bands.
        let jump = [64.0, 64.0 * 2_f64.powi(50), 64.0 * 2_f64.powi(50)];
        assert_eq!(quantize_envelope(jump.into_iter(), false), [0, 31, 50]);
    }

    /// A steady high band codes one envelope; a burst after silence in the
    /// same frame splits it into four.
    #[test]
    fn the_grid_follows_the_high_band_s_energy() {
        let mut seed = 1;
        let steady = encoder_fed(Mode::Mono, 48_000, |_| [noise(&mut seed, 3_000.0), 0.0]);
        assert_eq!(steady.envelope_count(0, 600), 1);

        let burst_start = 20_000;
        let mut seed = 1;
        let burst = encoder_fed(Mode::Mono, 48_000, |n| {
            let level = if n >= burst_start { 10_000.0 } else { 0.0 };
            [noise(&mut seed, level), 0.0]
        });
        // The frame whose analysis window the burst starts halfway through.
        let delay = i64::from(CORE_DELAY + downsample::DELAY);
        let slot = (burst_start as i64 + delay) / 64;
        assert_eq!(burst.envelope_count(0, slot - 16), 4);
    }

    /// Noise coded as noise needs no inverse filtering, and its envelope is
    /// the same, to within a noise estimate's spread, whichever frame
    /// measures it.
    #[test]
    fn steady_noise_codes_the_same_envelope_in_every_frame() {
        let mut seed = 7;
        let encoder = encoder_fed(Mode::Mono, 48_000, |_| [noise(&mut seed, 3_000.0), 0.0]);
        let first = encoder.channel_data(0, 320, 1);
        let second = encoder.channel_data(0, 352, 1);
        assert_eq!(
            first.inverse_filtering,
            vec![0; first.inverse_filtering.len()]
        );
        for (a, b) in first.energies[0].iter().zip(&second.energies[0]) {
            assert!(
                a.abs_diff(*b) <= 2,
                "{:?} {:?}",
                first.energies,
                second.energies
            );
        }
    }

    /// Left-only input is IID +25 dB; identical channels are IID 0 dB and
    /// fully coherent; opposite channels are coherence -1.
    #[test]
    fn parametric_stereo_measures_intensity_and_coherence() {
        let parameters = |left: f32, right: f32| {
            let mut seed = 3;
            let encoder = encoder_fed(Mode::ParametricStereo, 24_000, |_| {
                let value = noise(&mut seed, 3_000.0);
                [value * left, value * right]
            });
            ps::estimate(|l| (encoder.slot(1, 320 + l), encoder.slot(2, 320 + l)), 32)
        };
        let left_only = parameters(1.0, 0.0);
        assert_eq!(left_only.iid, [7; 20]);
        let mono = parameters(1.0, 1.0);
        assert_eq!(mono.iid, [0; 20]);
        assert_eq!(mono.icc, [0; 20]);
        let opposite = parameters(1.0, -1.0);
        assert_eq!(opposite.icc, [7; 20]);
    }

    /// The downmix keeps the average of two uncorrelated channels' energy,
    /// and leaves identical channels as they are.
    #[test]
    fn the_downmix_keeps_the_channels_energy() {
        let mut downmixer = Downmixer::new(48_000);
        let (mut seed, mut input, mut output) = (5, 0.0_f64, 0.0_f64);
        for n in 0..48_000 {
            let (left, right) = (noise(&mut seed, 1.0), noise(&mut seed, 1.0));
            let mixed = downmixer.downmix(left, right);
            if n >= 4_800 {
                input += f64::from(left * left + right * right) / 2.0;
                output += f64::from(mixed * mixed);
            }
        }
        assert!((10.0 * (output / input).log10()).abs() < 0.2);
        let mut downmixer = Downmixer::new(48_000);
        for n in 0..1_000 {
            let value = (n as f32 * 0.1).sin();
            assert!((downmixer.downmix(value, value) - value).abs() < 1e-6);
        }
    }

    /// Every frame's payload parses back to the header this encoder sends:
    /// the header flag, amplitude resolution, and start and stop bands.
    #[test]
    fn frames_start_with_the_header() {
        let mut seed = 9;
        let mut encoder = encoder_fed(Mode::Stereo, 24_000, |_| {
            [noise(&mut seed, 3_000.0), noise(&mut seed, 3_000.0)]
        });
        let mut writer = BitWriter::new();
        encoder.write_frame(0, &mut writer);
        let bytes = writer.into_bytes();
        let bits = u32::from_be_bytes(bytes[..4].try_into().unwrap());
        assert_eq!(bits >> 31, 1);
        assert_eq!((bits >> 30) & 1, 1);
        assert_eq!((bits >> 26) & 15, u32::from(encoder.bands.start_freq));
        assert_eq!((bits >> 22) & 15, u32::from(encoder.bands.stop_freq));
    }
}
