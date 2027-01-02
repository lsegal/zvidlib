//! Quantization of one granule of one channel: the global gain, the
//! scalefactors and the quantized lines.
//!
//! A decoder reconstructs line `i` of band `b` as
//! `sign * |q|^(4/3) * 2^((global_gain - 210) / 4 - m * scalefac[b])`, with
//! `m` 1/2 or 1 (`scalefac_scale`). The encoder first finds, for every
//! band, the coarsest step whose quantization noise the psychoacoustic model
//! says the band hides; the global gain is then the coarsest of those, and
//! each band's scalefactor refines it down to its own step. Which of the two
//! scalefactor scales is cheaper is tried both ways.
//!
//! To meet a bit budget, every band's allowed noise is raised by the same
//! number of decibels - the smallest that fits, found by bisection - so the
//! noise stays shaped like the masking threshold. Only if even 60 dB over
//! the threshold does not fit does the global gain alone coarsen the
//! spectrum until it does.

use std::sync::OnceLock;

use crate::filterbank::BlockType;
use crate::huffman::{self, Effort, Layout, MAX_QUANTIZED, Regions};
use crate::psy::MAX_BANDS;
use crate::tables::{LONG_BANDS, SHORT_BANDS};

/// The most bits `part2_3_length` can count.
pub(crate) const MAX_GRANULE_BITS: u32 = 4095;

/// What LAME's quantizer adds before truncating, which lands closer to the
/// value minimizing the `4/3` power law's error than rounding does.
const ROUNDING: f32 = 0.4054;

/// `|q|^(4/3)` for every magnitude a table can code.
fn pow43() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=MAX_QUANTIZED)
            .map(|q| f64::from(q).powf(4.0 / 3.0) as f32)
            .collect()
    })
}

/// The bands of one block and the largest scalefactor each can carry.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BandSet {
    pub(crate) count: usize,
    /// Each band's lines, in bitstream order.
    pub(crate) ranges: [(usize, usize); MAX_BANDS],
    pub(crate) max_scalefactor: [u8; MAX_BANDS],
}

impl BandSet {
    pub(crate) fn new(short: bool, rate_index: usize) -> Self {
        let mut set = Self {
            count: 0,
            ranges: [(0, 0); MAX_BANDS],
            max_scalefactor: [0; MAX_BANDS],
        };
        if short {
            let bands = &SHORT_BANDS[rate_index];
            for band in 0..13 {
                let (start, end) = (usize::from(bands[band]), usize::from(bands[band + 1]));
                let width = end - start;
                for window in 0..3 {
                    let first = 3 * start + window * width;
                    set.ranges[3 * band + window] = (first, first + width);
                    // MPEG-1 codes bands 0-5 in up to four bits and 6-11 in
                    // three; MPEG-2's first two groups of three bands take
                    // four and the last two three. Band 12 has none.
                    set.max_scalefactor[3 * band + window] = match band {
                        12 => 0,
                        0..6 => 15,
                        _ => 7,
                    };
                }
            }
            set.count = 39;
        } else {
            let bands = &LONG_BANDS[rate_index];
            for band in 0..22 {
                set.ranges[band] = (usize::from(bands[band]), usize::from(bands[band + 1]));
                // Both versions code bands 0-10 in up to four bits and 11-20
                // in three (MPEG-2 in groups of 6, 5, 5 and 5 bands); band
                // 21 has no scalefactor.
                set.max_scalefactor[band] = match band {
                    21 => 0,
                    0..11 => 15,
                    _ => 7,
                };
            }
            set.count = 22;
        }
        set
    }
}

/// How a granule's scalefactors are coded.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ScalefactorCoding {
    /// `scalefac_compress`: four bits in MPEG-1, nine in MPEG-2.
    pub(crate) compress: u16,
    /// The bits of each group's scalefactors (two groups in MPEG-1).
    pub(crate) lengths: [u8; 4],
    /// How many scalefactors each group holds.
    pub(crate) counts: [u8; 4],
    /// `part2_length`.
    pub(crate) bits: u32,
}

/// `(slen1, slen2)` by MPEG-1 `scalefac_compress` (ISO/IEC 11172-3
/// 2.4.2.7).
pub(crate) const MPEG1_LENGTHS: [(u8, u8); 16] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (3, 0),
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 1),
    (2, 2),
    (2, 3),
    (3, 1),
    (3, 2),
    (3, 3),
    (4, 2),
    (4, 3),
];

fn bit_length(value: u8) -> u8 {
    (8 - value.leading_zeros()) as u8
}

/// The cheapest coding of `scalefactors`, which [`BandSet`]'s limits
/// bound.
pub(crate) fn scalefactor_coding(
    scalefactors: &[u8; MAX_BANDS],
    short: bool,
    mpeg1: bool,
) -> ScalefactorCoding {
    let counts: [u8; 4] = match (mpeg1, short) {
        (true, false) => [11, 10, 0, 0],
        (true, true) => [18, 18, 0, 0],
        (false, false) => [6, 5, 5, 5],
        (false, true) => [9, 9, 9, 9],
    };
    let mut needed = [0_u8; 4];
    let mut start = 0;
    for (group, &count) in counts.iter().enumerate() {
        let end = start + usize::from(count);
        needed[group] = scalefactors[start..end]
            .iter()
            .map(|&value| bit_length(value))
            .max()
            .unwrap_or(0);
        start = end;
    }
    if mpeg1 {
        let (compress, &(first, second)) = MPEG1_LENGTHS
            .iter()
            .enumerate()
            .filter(|(_, (first, second))| *first >= needed[0] && *second >= needed[1])
            .min_by_key(|(_, (first, second))| {
                u32::from(counts[0]) * u32::from(*first) + u32::from(counts[1]) * u32::from(*second)
            })
            .expect("scalefactors are within MPEG-1's limits");
        ScalefactorCoding {
            compress: compress as u16,
            lengths: [first, second, 0, 0],
            counts,
            bits: u32::from(counts[0]) * u32::from(first)
                + u32::from(counts[1]) * u32::from(second),
        }
    } else {
        // ISO/IEC 13818-3 2.4.3.2, for channels without intensity stereo and
        // `scalefac_compress` below 400: slen1 and slen2 up to 4 bits,
        // slen3 and slen4 up to 3.
        let compress = ((u16::from(needed[0]) * 5 + u16::from(needed[1])) << 4)
            | (u16::from(needed[2]) << 2)
            | u16::from(needed[3]);
        ScalefactorCoding {
            compress,
            lengths: needed,
            counts,
            bits: counts
                .iter()
                .zip(&needed)
                .map(|(&count, &length)| u32::from(count) * u32::from(length))
                .sum(),
        }
    }
}

/// One quantized granule of one channel.
#[derive(Clone, Debug)]
pub(crate) struct Granule {
    pub(crate) block: BlockType,
    pub(crate) values: [i32; 576],
    pub(crate) global_gain: u8,
    pub(crate) scalefactors: [u8; MAX_BANDS],
    pub(crate) scalefac_scale: bool,
    pub(crate) coding: ScalefactorCoding,
    pub(crate) layout: Layout,
}

impl Granule {
    /// `part2_3_length`.
    pub(crate) fn bits(&self) -> u32 {
        self.coding.bits + self.layout.bits
    }
}

/// Quantizes one block of one channel.
pub(crate) struct Quantizer {
    mpeg1: bool,
    rate_index: usize,
}

/// A block's spectrum, prepared for quantization.
struct Spectrum<'a> {
    bands: BandSet,
    block: BlockType,
    magnitudes: [f32; 576],
    /// `|xr|^(3/4)`.
    powered: [f32; 576],
    signs: &'a [f32; 576],
}

/// The amplification, in quarter steps of the global gain, that one unit of
/// scalefactor applies.
fn scalefactor_step(scalefac_scale: bool) -> i32 {
    if scalefac_scale { 4 } else { 2 }
}

impl Spectrum<'_> {
    /// Quantizes band `band` at effective gain `gain`: `None` when a value
    /// overflows what a table can code.
    fn quantize_band(&self, band: usize, gain: i32, out: &mut [u32; 576]) -> Option<()> {
        let (start, end) = self.bands.ranges[band];
        let factor = 2_f32.powf(-0.1875 * (gain - 210) as f32);
        for line in start..end {
            let value = self.powered[line] * factor + ROUNDING;
            if value >= (MAX_QUANTIZED + 1) as f32 {
                return None;
            }
            out[line] = value as u32;
        }
        Some(())
    }

    /// The noise energy of band `band` quantized at effective gain `gain`.
    fn band_noise(&self, band: usize, gain: i32, quantized: &[u32; 576]) -> f32 {
        let (start, end) = self.bands.ranges[band];
        let step = 2_f32.powf(0.25 * (gain - 210) as f32);
        let table = pow43();
        (start..end)
            .map(|line| {
                let error = self.magnitudes[line] - table[quantized[line] as usize] * step;
                error * error
            })
            .sum()
    }

    /// The smallest effective gain at which band `band` does not overflow.
    fn finest_gain(&self, band: usize) -> i32 {
        let (start, end) = self.bands.ranges[band];
        let largest = self.powered[start..end].iter().copied().fold(0.0, f32::max);
        if largest <= 0.0 {
            return i32::MIN;
        }
        // powered * 2^(-3/16 (g - 210)) + rounding < MAX + 1.
        let limit = f64::from(MAX_QUANTIZED) + 1.0 - f64::from(ROUNDING);
        let gain = 210.0 - (limit / f64::from(largest)).log2() * 16.0 / 3.0;
        let mut gain = gain.ceil() as i32;
        let mut scratch = [0_u32; 576];
        while self.quantize_band(band, gain, &mut scratch).is_none() {
            gain += 1;
        }
        gain
    }

    /// The coarsest effective gain for band `band` whose noise is at most
    /// `allowed`, no finer than `finest`.
    fn coarsest_gain(&self, band: usize, allowed: f32, finest: i32) -> i32 {
        let mut scratch = [0_u32; 576];
        let (mut low, mut high) = (finest, 255);
        let fits = |gain: i32, scratch: &mut [u32; 576]| {
            self.quantize_band(band, gain, scratch).is_some()
                && self.band_noise(band, gain, scratch) <= allowed
        };
        if fits(high, &mut scratch) {
            return high;
        }
        if !fits(low, &mut scratch) {
            return low;
        }
        // fits(low) and not fits(high).
        while high - low > 1 {
            let middle = (low + high) / 2;
            if fits(middle, &mut scratch) {
                low = middle;
            } else {
                high = middle;
            }
        }
        low
    }
}

impl Quantizer {
    pub(crate) fn new(mpeg1: bool, rate_index: usize) -> Self {
        Self { mpeg1, rate_index }
    }

    fn regions(&self, block: BlockType) -> Regions<'static> {
        match block {
            BlockType::Long => Regions::Long {
                bands: &LONG_BANDS[self.rate_index],
            },
            BlockType::Short => Regions::Switched { region1_start: 36 },
            BlockType::Start | BlockType::Stop => Regions::Switched {
                region1_start: if self.mpeg1 { 36 } else { 54 },
            },
        }
    }

    fn spectrum<'a>(&self, lines: &'a [f32; 576], block: BlockType) -> Spectrum<'a> {
        let magnitudes = lines.map(f32::abs);
        Spectrum {
            bands: BandSet::new(block.is_short(), self.rate_index),
            block,
            magnitudes,
            powered: magnitudes.map(|value| value.powf(0.75)),
            signs: lines,
        }
    }

    /// Quantizes `lines` (bitstream order) of a block of type `block` so
    /// each band's noise stays within `allowed`, spending no more than
    /// `budget` bits, which is at most [`MAX_GRANULE_BITS`].
    pub(crate) fn quantize(
        &self,
        lines: &[f32; 576],
        block: BlockType,
        allowed: &[f32; MAX_BANDS],
        budget: u32,
    ) -> Granule {
        let spectrum = self.spectrum(lines, block);
        let finest: Vec<i32> = (0..spectrum.bands.count)
            .map(|band| spectrum.finest_gain(band))
            .collect();
        let shaped = |offset_db: f32| {
            let scale = 10_f32.powf(offset_db / 10.0);
            let raised: [f32; MAX_BANDS] = std::array::from_fn(|band| allowed[band] * scale);
            self.shaped(&spectrum, &finest, &raised)
        };
        let exact = shaped(0.0);
        if exact.bits() <= budget {
            return self.finish(&spectrum, exact);
        }
        let mut low = 0.0_f32;
        let mut high = 60.0_f32;
        let loose = shaped(high);
        if loose.bits() > budget {
            return self.finish(&spectrum, self.fit_gain(&spectrum, loose, budget));
        }
        let mut best = loose;
        for _ in 0..9 {
            let middle = 0.5 * (low + high);
            let candidate = shaped(middle);
            if candidate.bits() <= budget {
                best = candidate;
                high = middle;
            } else {
                low = middle;
            }
        }
        self.finish(&spectrum, best)
    }

    /// The granule whose bands each get the coarsest step within `allowed`,
    /// with whichever scalefactor scale codes it in fewer bits.
    fn shaped(
        &self,
        spectrum: &Spectrum<'_>,
        finest: &[i32],
        allowed: &[f32; MAX_BANDS],
    ) -> Granule {
        let count = spectrum.bands.count;
        let targets: Vec<i32> = (0..count)
            .map(|band| {
                if finest[band] == i32::MIN {
                    i32::MAX
                } else {
                    spectrum.coarsest_gain(band, allowed[band], finest[band])
                }
            })
            .collect();
        let mut best: Option<Granule> = None;
        for scalefac_scale in [false, true] {
            let step = scalefactor_step(scalefac_scale);
            let Some(mut gain) = targets.iter().copied().filter(|&t| t != i32::MAX).max() else {
                return self.silent(spectrum.block);
            };
            for band in 0..count {
                // The top band has no scalefactor, so holding it to its own
                // step would refine every other band; it takes the global
                // gain's step, as in LAME.
                let max = spectrum.bands.max_scalefactor[band];
                if targets[band] == i32::MAX || max == 0 {
                    continue;
                }
                let most = i32::from(max) * step;
                gain = gain.min(targets[band] + most);
            }
            // No band may overflow at the global gain, where a scalefactor
            // of zero leaves it: a band that needs more refinement than its
            // scalefactor reaches keeps more noise instead.
            let floor = finest.iter().copied().max().unwrap_or(0);
            let gain = gain.max(floor).clamp(0, 255);
            let mut scalefactors = [0_u8; MAX_BANDS];
            for band in 0..count {
                if targets[band] == i32::MAX {
                    continue;
                }
                let max = i32::from(spectrum.bands.max_scalefactor[band]);
                let mut scalefactor = ((gain - targets[band]).max(0) + step - 1) / step;
                scalefactor = scalefactor.min(max);
                // Rounding up may cross the overflow limit; back off a unit.
                while scalefactor > 0 && gain - scalefactor * step < finest[band] {
                    scalefactor -= 1;
                }
                scalefactors[band] = scalefactor as u8;
            }
            let Some(granule) = self.assemble(spectrum, gain as u8, scalefactors, scalefac_scale)
            else {
                continue;
            };
            if best
                .as_ref()
                .is_none_or(|best| granule.bits() < best.bits())
            {
                best = Some(granule);
            }
        }
        best.unwrap_or_else(|| self.silent(spectrum.block))
    }

    /// Quantizes at `global_gain` and `scalefactors`: `None` when a line
    /// overflows.
    fn assemble(
        &self,
        spectrum: &Spectrum<'_>,
        global_gain: u8,
        scalefactors: [u8; MAX_BANDS],
        scalefac_scale: bool,
    ) -> Option<Granule> {
        let step = scalefactor_step(scalefac_scale);
        let mut magnitudes = [0_u32; 576];
        for band in 0..spectrum.bands.count {
            let gain = i32::from(global_gain) - i32::from(scalefactors[band]) * step;
            spectrum.quantize_band(band, gain, &mut magnitudes)?;
        }
        let layout = huffman::layout(&magnitudes, self.regions(spectrum.block), Effort::Fast);
        let mut values = [0_i32; 576];
        for (value, (&magnitude, &line)) in
            values.iter_mut().zip(magnitudes.iter().zip(spectrum.signs))
        {
            *value = if line < 0.0 {
                -(magnitude as i32)
            } else {
                magnitude as i32
            };
        }
        Some(Granule {
            block: spectrum.block,
            values,
            global_gain,
            scalefactors,
            scalefac_scale,
            coding: scalefactor_coding(&scalefactors, spectrum.block.is_short(), self.mpeg1),
            layout,
        })
    }

    /// Coarsens `granule`'s global gain until it fits `budget`.
    fn fit_gain(&self, spectrum: &Spectrum<'_>, granule: Granule, budget: u32) -> Granule {
        let mut gain = granule.global_gain;
        let mut current = granule;
        while current.bits() > budget && gain < 255 {
            gain += 1;
            if let Some(next) =
                self.assemble(spectrum, gain, current.scalefactors, current.scalefac_scale)
            {
                current = next;
            }
        }
        if current.bits() > budget {
            // Every line quantizes to zero at the coarsest gain with no
            // scalefactors.
            return self
                .assemble(spectrum, 255, [0; MAX_BANDS], false)
                .unwrap_or_else(|| self.silent(spectrum.block));
        }
        current
    }

    fn finish(&self, spectrum: &Spectrum<'_>, mut granule: Granule) -> Granule {
        let magnitudes = granule.values.map(i32::unsigned_abs);
        granule.layout =
            huffman::layout(&magnitudes, self.regions(spectrum.block), Effort::Thorough);
        granule
    }

    /// A granule of nothing but zeros.
    pub(crate) fn silent(&self, block: BlockType) -> Granule {
        Granule {
            block,
            values: [0; 576],
            global_gain: 0,
            scalefactors: [0; MAX_BANDS],
            scalefac_scale: false,
            coding: scalefactor_coding(&[0; MAX_BANDS], block.is_short(), self.mpeg1),
            layout: Layout::default(),
        }
    }
}

/// The lines a decoder reconstructs from `granule`.
#[cfg(test)]
pub(crate) fn dequantize(granule: &Granule, rate_index: usize) -> [f32; 576] {
    let bands = BandSet::new(granule.block.is_short(), rate_index);
    let step = scalefactor_step(granule.scalefac_scale);
    let mut out = [0.0; 576];
    for band in 0..bands.count {
        let gain = i32::from(granule.global_gain) - i32::from(granule.scalefactors[band]) * step;
        let scale = 2_f32.powf(0.25 * (gain - 210) as f32);
        let (start, end) = bands.ranges[band];
        for line in start..end {
            let value = granule.values[line];
            let magnitude = pow43()[value.unsigned_abs() as usize] * scale;
            out[line] = if value < 0 { -magnitude } else { magnitude };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spectrum() -> [f32; 576] {
        let mut seed = 99_u32;
        std::array::from_fn(|line| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let noise = (seed >> 8) as f32 / 16_777_216.0 - 0.5;
            let envelope = 0.2 / (1.0 + line as f32 / 20.0);
            if line == 30 { 0.6 } else { noise * envelope }
        })
    }

    fn band_noise(lines: &[f32; 576], granule: &Granule, bands: &BandSet) -> Vec<f32> {
        let decoded = dequantize(granule, 0);
        (0..bands.count)
            .map(|band| {
                let (start, end) = bands.ranges[band];
                (start..end)
                    .map(|line| (lines[line] - decoded[line]).powi(2))
                    .sum()
            })
            .collect()
    }

    #[test]
    fn meets_the_allowed_noise_when_the_budget_allows() {
        let quantizer = Quantizer::new(true, 0);
        let lines = spectrum();
        let bands = BandSet::new(false, 0);
        let mut allowed = [0.0_f32; MAX_BANDS];
        for band in 0..22 {
            let (start, end) = bands.ranges[band];
            let energy: f32 = lines[start..end].iter().map(|v| v * v).sum();
            allowed[band] = energy / 100.0 + 1e-12;
        }
        let granule = quantizer.quantize(&lines, BlockType::Long, &allowed, MAX_GRANULE_BITS);
        assert!(granule.bits() <= MAX_GRANULE_BITS);
        let noise = band_noise(&lines, &granule, &bands);
        for band in 0..21 {
            assert!(
                noise[band] <= allowed[band] * 1.6,
                "band {band}: {} > {}",
                noise[band],
                allowed[band]
            );
        }
        // A tighter budget is met, with more noise.
        let tight = quantizer.quantize(&lines, BlockType::Long, &allowed, granule.bits() / 2);
        assert!(tight.bits() <= granule.bits() / 2);
        let tight_noise: f32 = band_noise(&lines, &tight, &bands).iter().sum();
        assert!(tight_noise > noise.iter().sum::<f32>());
        // And a budget of nothing codes nothing.
        let none = quantizer.quantize(&lines, BlockType::Long, &allowed, 0);
        assert_eq!(none.bits(), 0);
    }

    #[test]
    fn scalefactors_stay_within_each_versions_limits() {
        for mpeg1 in [true, false] {
            for block in [BlockType::Long, BlockType::Short] {
                let quantizer = Quantizer::new(mpeg1, if mpeg1 { 0 } else { 3 });
                let bands = BandSet::new(block.is_short(), if mpeg1 { 0 } else { 3 });
                let mut lines = [0.0_f32; 576];
                lines[2] = 0.9;
                lines[500] = 1e-4;
                let allowed = [1e-14_f32; MAX_BANDS];
                let granule = quantizer.quantize(&lines, block, &allowed, MAX_GRANULE_BITS);
                for band in 0..bands.count {
                    assert!(granule.scalefactors[band] <= bands.max_scalefactor[band]);
                }
                assert!(granule.bits() <= MAX_GRANULE_BITS);
            }
        }
    }

    #[test]
    fn codes_scalefactors_in_the_fewest_bits() {
        let mut scalefactors = [0_u8; MAX_BANDS];
        scalefactors[0] = 9;
        scalefactors[15] = 2;
        let coding = scalefactor_coding(&scalefactors, false, true);
        assert_eq!(coding.lengths[..2], [4, 2]);
        assert_eq!(coding.compress, 14);
        assert_eq!(coding.bits, 11 * 4 + 10 * 2);
        let coding = scalefactor_coding(&scalefactors, false, false);
        assert_eq!(coding.lengths, [4, 0, 2, 0]);
        assert_eq!(coding.compress, ((4 * 5) << 4) | (2 << 2));
        assert_eq!(coding.bits, 6 * 4 + 5 * 2);
        assert_eq!(scalefactor_coding(&[0; MAX_BANDS], true, true).bits, 0);
    }

    #[test]
    fn silence_costs_nothing() {
        let quantizer = Quantizer::new(false, 4);
        let granule = quantizer.quantize(&[0.0; 576], BlockType::Short, &[1e-9; MAX_BANDS], 100);
        assert_eq!(granule.bits(), 0);
        assert!(granule.values.iter().all(|&value| value == 0));
    }
}
