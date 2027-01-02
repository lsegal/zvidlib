//! The SBR frequency band tables (ISO/IEC 14496-3 subclause 4.6.18.3.2),
//! derived exactly as a decoder derives them from the header this encoder
//! sends: `bs_freq_scale` 2, `bs_alter_scale` 1, `bs_noise_bands` 2 and
//! `bs_xover_band` 0, the defaults a header without extra fields implies.

use super::tables::START_OFFSETS;

/// Bands per octave, `bs_freq_scale` 2.
const HALF_BANDS: f32 = 5.0;
/// Noise bands per octave, `bs_noise_bands` 2.
const NOISE_BANDS: f32 = 2.0;

/// The tables one header's start and stop bands imply.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct FrequencyBands {
    /// `bs_start_freq` and `bs_stop_freq`.
    pub(super) start_freq: u8,
    pub(super) stop_freq: u8,
    /// The first QMF subband SBR regenerates (`kx`), and the one past its
    /// last (`k2`).
    pub(super) low: usize,
    pub(super) high: usize,
    /// Envelope band borders at high and low frequency resolution.
    pub(super) high_resolution: Vec<usize>,
    pub(super) low_resolution: Vec<usize>,
    /// Noise-floor band borders.
    pub(super) noise: Vec<usize>,
}

fn round(value: f32) -> i32 {
    value.round_ties_even() as i32
}

/// `numBands` band widths splitting `start` to `stop` logarithmically.
fn logarithmic_widths(start: i32, stop: i32, bands: usize) -> Vec<i32> {
    let base = (stop as f32 / start as f32).powf(1.0 / bands as f32);
    let mut widths = Vec::with_capacity(bands);
    let mut product = start as f32;
    let mut previous = start;
    for _ in 0..bands - 1 {
        product *= base;
        let present = round(product);
        widths.push(present - previous);
        previous = present;
    }
    widths.push(stop - previous);
    widths
}

fn rate_row(sample_rate: u32) -> Option<usize> {
    Some(match sample_rate {
        16_000 => 0,
        22_050 => 1,
        24_000 => 2,
        32_000 => 3,
        44_100 | 48_000 => 4,
        _ => return None,
    })
}

/// The start band `k0` for `bs_start_freq` at an output rate.
fn start_band(sample_rate: u32, start_freq: u8) -> Option<i32> {
    let row = rate_row(sample_rate)?;
    let min = ((start_minimum_hz(sample_rate) << 7) + (sample_rate >> 1)) / sample_rate;
    Some(min as i32 + i32::from(START_OFFSETS[row][usize::from(start_freq)]))
}

fn start_minimum_hz(sample_rate: u32) -> u32 {
    if sample_rate < 32_000 { 3_000 } else { 4_000 }
}

/// The stop band `k2` for `bs_stop_freq` 0 through 13 at an output rate.
fn stop_band(sample_rate: u32, stop_freq: u8) -> i32 {
    let min = (((start_minimum_hz(sample_rate) << 8) + (sample_rate >> 1)) / sample_rate) as i32;
    let mut widths = logarithmic_widths(min, 64, 13);
    widths.sort_unstable();
    (min + widths[..usize::from(stop_freq)].iter().sum::<i32>()).min(64)
}

/// The widest SBR range, in subbands, a decoder accepts at an output rate.
fn max_range(sample_rate: u32) -> i32 {
    match sample_rate {
        ..=32_000 => 48,
        44_100 => 35,
        _ => 32,
    }
}

/// The sorted cumulative borders of `widths` from `start`, or `None` if a
/// width is not positive.
fn borders(start: i32, widths: &[i32]) -> Option<Vec<i32>> {
    let mut out = vec![start];
    for &width in widths {
        if width <= 0 {
            return None;
        }
        out.push(out.last()? + width);
    }
    Some(out)
}

/// The master table for `bs_freq_scale` 2 and `bs_alter_scale` 1.
fn master(k0: i32, k2: i32) -> Option<Vec<i32>> {
    let two_regions = 49 * k2 > 110 * k0;
    let k1 = if two_regions { 2 * k0 } else { k2 };
    let bands0 = round(HALF_BANDS * (k1 as f32 / k0 as f32).log2()) * 2;
    if !(1..=48).contains(&bands0) {
        return None;
    }
    let mut widths0 = logarithmic_widths(k0, k1, bands0 as usize);
    widths0.sort_unstable();
    let mut table = borders(k0, &widths0)?;
    if two_regions {
        let warp = 0.769_230_8_f32;
        let bands1 = round(HALF_BANDS * warp * (k2 as f32 / k1 as f32).log2()) * 2;
        if bands1 <= 0 {
            return None;
        }
        let bands1 = bands1 as usize;
        let mut widths1 = logarithmic_widths(k1, k2, bands1);
        let widest0 = *widths0.last()?;
        if *widths1.iter().min()? < widest0 {
            widths1.sort_unstable();
            let change = (widest0 - widths1[0]).min((widths1[bands1 - 1] - widths1[0]) >> 1);
            widths1[0] += change;
            widths1[bands1 - 1] -= change;
        }
        widths1.sort_unstable();
        table.extend_from_slice(&borders(k1, &widths1)?[1..]);
    }
    (table.len() - 1 <= 48).then_some(table)
}

impl FrequencyBands {
    /// The tables for `bs_start_freq` and `bs_stop_freq` at an output rate,
    /// or `None` if a decoder would refuse them.
    pub(super) fn new(sample_rate: u32, start_freq: u8, stop_freq: u8) -> Option<Self> {
        let k0 = start_band(sample_rate, start_freq)?;
        let k2 = stop_band(sample_rate, stop_freq);
        if k0 <= 0 || k2 - k0 > max_range(sample_rate) || k2 <= k0 {
            return None;
        }
        let master = master(k0, k2)?;
        let high: Vec<usize> = master.iter().map(|&k| k as usize).collect();
        let (low, top) = (high[0], *high.last()?);
        if low > 32 || top > 64 {
            return None;
        }
        let high_bands = high.len() - 1;
        let low_bands = high_bands.div_ceil(2);
        let odd = high_bands & 1;
        let low_resolution: Vec<usize> = std::iter::once(high[0])
            .chain((1..=low_bands).map(|k| high[2 * k - odd]))
            .collect();
        let noise_bands = round(NOISE_BANDS * (k2 as f32 / low as f32).log2()).max(1) as usize;
        if noise_bands > 5 {
            return None;
        }
        let mut noise = vec![low_resolution[0]];
        let mut index = 0;
        for k in 1..=noise_bands {
            index += (low_bands - index) / (noise_bands + 1 - k);
            noise.push(low_resolution[index]);
        }
        Some(Self {
            start_freq,
            stop_freq,
            low,
            high: top,
            high_resolution: high,
            low_resolution,
            noise,
        })
    }

    /// The header whose crossover is nearest `crossover_hz` and whose top is
    /// the highest at or under `top_hz`, among those a decoder accepts.
    pub(super) fn choose(sample_rate: u32, crossover_hz: f32, top_hz: f32) -> Self {
        let band_hz = sample_rate as f32 / 128.0;
        let mut best: Option<(f32, Self)> = None;
        for start_freq in 0..16 {
            for stop_freq in 0..14 {
                let Some(bands) = Self::new(sample_rate, start_freq, stop_freq) else {
                    continue;
                };
                let top = bands.high as f32 * band_hz;
                let over = (top - top_hz).max(0.0);
                let cost = (bands.low as f32 * band_hz - crossover_hz).abs() + 4.0 * over
                    - 0.25 * top.min(top_hz);
                if best.as_ref().is_none_or(|(best, _)| cost < *best) {
                    best = Some((cost, bands));
                }
            }
        }
        best.expect("every HE-AAC rate has a valid SBR header").1
    }

    /// The band borders for one envelope's frequency resolution.
    pub(super) fn envelope(&self, high_resolution: bool) -> &[usize] {
        if high_resolution {
            &self.high_resolution
        } else {
            &self.low_resolution
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every HE-AAC output rate has headers a decoder accepts, and their
    /// tables are well formed.
    #[test]
    fn every_rate_has_valid_tables() {
        for sample_rate in [16_000, 22_050, 24_000, 32_000, 44_100, 48_000] {
            let bands = FrequencyBands::choose(sample_rate, 6_000.0, 16_000.0);
            assert!(bands.low < bands.high && bands.high <= 64, "{bands:?}");
            for table in [&bands.high_resolution, &bands.low_resolution, &bands.noise] {
                assert_eq!(table[0], bands.low);
                assert_eq!(*table.last().unwrap(), bands.high);
                assert!(table.windows(2).all(|pair| pair[0] < pair[1]), "{bands:?}");
            }
        }
    }

    /// 48 kHz with `bs_start_freq` 5 and `bs_stop_freq` 9, worked through
    /// subclause 4.6.18.3.2 by hand: `k0` 13, `k2` 45, two warped regions.
    #[test]
    fn matches_the_specification_s_derivation() {
        let bands = FrequencyBands::new(48_000, 5, 9).unwrap();
        assert_eq!(
            bands.high_resolution,
            [
                13, 14, 15, 16, 17, 18, 19, 20, 22, 24, 26, 28, 31, 34, 37, 41, 45
            ]
        );
        assert_eq!(bands.low_resolution, [13, 15, 17, 19, 22, 26, 31, 37, 45]);
        assert_eq!(bands.noise, [13, 17, 22, 31, 45]);
    }
}
