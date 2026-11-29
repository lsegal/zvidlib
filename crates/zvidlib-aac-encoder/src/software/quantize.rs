//! Quantization, scalefactor selection, Huffman codebook selection and the
//! `individual_channel_stream` bitstream syntax.

use std::sync::OnceLock;

use super::Layout;
use super::bits::BitWriter;
use super::tables::*;

/// The scalefactor the quantizer's step size is relative to.
const SCALEFACTOR_OFFSET: i32 = 100;
/// The largest quantized magnitude the escape codebook can carry.
const MAX_QUANTIZED: u32 = 8191;
/// The quantizer's rounding offset: values round down unless within 0.4054
/// of the next integer, which lowers the bit cost at a small noise cost.
const ROUNDING: f32 = 0.4054;
/// The codebook number of an all-zero band.
const ZERO_CODEBOOK: u8 = 0;
/// The escape codebook.
const ESCAPE_CODEBOOK: u8 = 11;

/// `q^(4/3)` for every quantized magnitude, the inverse quantizer's table.
fn pow43() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=MAX_QUANTIZED)
            .map(|q| f64::from(q).powf(4.0 / 3.0) as f32)
            .collect()
    })
}

/// The forward quantizer's gain for scalefactor `sf`: `2^(-3/16 * (sf - 100))`.
fn quantizer_gain(sf: i32) -> f32 {
    2_f32.powf(-0.1875 * (sf - SCALEFACTOR_OFFSET) as f32)
}

/// The inverse quantizer's gain for scalefactor `sf`: `2^(1/4 * (sf - 100))`.
fn dequantizer_gain(sf: i32) -> f32 {
    2_f32.powf(0.25 * (sf - SCALEFACTOR_OFFSET) as f32)
}

/// One channel's spectrum prepared for repeated quantization: magnitudes and
/// their 3/4 powers.
pub(super) struct Prepared {
    magnitude: Vec<f32>,
    companded: Vec<f32>,
    negative: Vec<bool>,
}

impl Prepared {
    pub(super) fn new(spectrum: &[f32]) -> Self {
        Self {
            magnitude: spectrum.iter().map(|x| x.abs()).collect(),
            companded: spectrum.iter().map(|x| x.abs().powf(0.75)).collect(),
            negative: spectrum.iter().map(|x| *x < 0.0).collect(),
        }
    }
}

/// One channel's quantized spectrum and its side information.
#[derive(Clone, Debug)]
pub(super) struct Quantized {
    /// Scalefactor per band, indexed like [`Layout::band`].
    pub(super) scalefactors: Vec<i32>,
    /// Huffman codebook per band; [`ZERO_CODEBOOK`] for a band coded as zero.
    pub(super) codebooks: Vec<u8>,
    /// Signed quantized values, laid out like the spectrum.
    pub(super) values: Vec<i32>,
}

impl Quantized {
    fn global_gain(&self) -> i32 {
        self.codebooks
            .iter()
            .zip(&self.scalefactors)
            .find(|(codebook, _)| **codebook != ZERO_CODEBOOK)
            .map_or(SCALEFACTOR_OFFSET, |(_, sf)| *sf)
    }
}

/// Quantizes `range` of `prepared` at `sf` into `values`, returning the
/// squared error against the original magnitudes and the largest magnitude.
fn quantize_band(
    prepared: &Prepared,
    range: std::ops::Range<usize>,
    sf: i32,
    values: &mut [i32],
) -> (f32, u32) {
    let table = pow43();
    let gain = quantizer_gain(sf);
    let inverse = dequantizer_gain(sf);
    let mut error = 0.0_f32;
    let mut largest = 0_u32;
    for index in range {
        let q = ((prepared.companded[index] * gain + ROUNDING) as u32).min(MAX_QUANTIZED);
        let difference = prepared.magnitude[index] - table[q as usize] * inverse;
        error += difference * difference;
        largest = largest.max(q);
        values[index] = if prepared.negative[index] {
            -(q as i32)
        } else {
            q as i32
        };
    }
    (error, largest)
}

/// The squared error of quantizing `range` at `sf`, without keeping values.
fn band_error(prepared: &Prepared, range: std::ops::Range<usize>, sf: i32) -> f32 {
    let table = pow43();
    let gain = quantizer_gain(sf);
    let inverse = dequantizer_gain(sf);
    range
        .map(|index| {
            let q = ((prepared.companded[index] * gain + ROUNDING) as u32).min(MAX_QUANTIZED);
            let difference = prepared.magnitude[index] - table[q as usize] * inverse;
            difference * difference
        })
        .sum()
}

/// Quantizes a channel so each band's noise stays within `allowed`, choosing
/// the coarsest scalefactor that does, then picks Huffman codebooks.
pub(super) fn quantize(
    prepared: &Prepared,
    layout: &Layout,
    energies: &[f32],
    allowed: &[f32],
) -> Quantized {
    let band_count = layout.band_count();
    let mut scalefactors = vec![SCALEFACTOR_OFFSET; band_count];
    let mut codebooks = vec![ZERO_CODEBOOK; band_count];
    let mut values = vec![0_i32; prepared.magnitude.len()];
    let mut previous: Option<i32> = None;
    for group in 0..layout.groups {
        for band in 0..layout.max_sfb {
            let index = group * layout.max_sfb + band;
            if energies[index] <= allowed[index] {
                continue;
            }
            let range = layout.band(group, band);
            let peak = range
                .clone()
                .map(|i| prepared.companded[i])
                .fold(0.0_f32, f32::max);
            // The finest scalefactor that keeps every value in range of the
            // escape codebook.
            let finest = if peak > 0.0 {
                (SCALEFACTOR_OFFSET as f32 + 16.0 / 3.0 * (peak / (MAX_QUANTIZED as f32)).log2())
                    .ceil() as i32
            } else {
                0
            }
            .clamp(0, 255);
            // The coarsest scalefactor whose noise fits.
            let (mut low, mut high) = (finest, 255);
            if band_error(prepared, range.clone(), low) > allowed[index] {
                high = low;
            }
            while low < high {
                let middle = (low + high + 1) / 2;
                if band_error(prepared, range.clone(), middle) <= allowed[index] {
                    low = middle;
                } else {
                    high = middle - 1;
                }
            }
            let mut sf = low;
            // Consecutive coded scalefactors may differ by at most 60.
            if let Some(previous) = previous {
                sf = sf.clamp(previous - 60, previous + 60);
            }
            let (_, largest) = quantize_band(prepared, range.clone(), sf, &mut values);
            if largest == 0 {
                continue;
            }
            scalefactors[index] = sf;
            codebooks[index] = 1;
            previous = Some(sf);
        }
    }
    let mut quantized = Quantized {
        scalefactors,
        codebooks,
        values,
    };
    choose_codebooks(&mut quantized, layout);
    quantized
}

/// The parameters of one spectral codebook.
struct Codebook {
    table: &'static [(u32, u8)],
    /// 4 for quads, 2 for pairs.
    dimension: usize,
    signed: bool,
    /// The largest magnitude the codebook carries directly (16 marks an
    /// escape for codebook 11).
    largest: u32,
}

fn codebook(number: u8) -> Codebook {
    let (table, dimension, signed, largest): (&'static [(u32, u8)], usize, bool, u32) =
        match number {
            1 => (&SPECTRUM_CODEBOOK1, 4, true, 1),
            2 => (&SPECTRUM_CODEBOOK2, 4, true, 1),
            3 => (&SPECTRUM_CODEBOOK3, 4, false, 2),
            4 => (&SPECTRUM_CODEBOOK4, 4, false, 2),
            5 => (&SPECTRUM_CODEBOOK5, 2, true, 4),
            6 => (&SPECTRUM_CODEBOOK6, 2, true, 4),
            7 => (&SPECTRUM_CODEBOOK7, 2, false, 7),
            8 => (&SPECTRUM_CODEBOOK8, 2, false, 7),
            9 => (&SPECTRUM_CODEBOOK9, 2, false, 12),
            10 => (&SPECTRUM_CODEBOOK10, 2, false, 12),
            11 => (&SPECTRUM_CODEBOOK11, 2, false, 16),
            other => unreachable!("no spectral codebook {other}"),
        };
    Codebook {
        table,
        dimension,
        signed,
        largest,
    }
}

impl Codebook {
    /// The codebook index of one tuple.
    fn index(&self, tuple: &[i32]) -> usize {
        if self.signed {
            let modulo = 2 * self.largest as i32 + 1;
            tuple
                .iter()
                .fold(0, |acc, &v| acc * modulo + v + self.largest as i32) as usize
        } else {
            let modulo = self.largest + 1;
            tuple
                .iter()
                .fold(0, |acc, &v| acc * modulo + v.unsigned_abs().min(self.largest))
                as usize
        }
    }

    /// Whether every value of `values` fits this codebook.
    fn fits(&self, largest_magnitude: u32) -> bool {
        self.largest == 16 || largest_magnitude <= self.largest
    }

    /// Bits to code `values` with this codebook.
    fn bits(&self, values: &[i32]) -> usize {
        let mut bits = 0;
        for tuple in values.chunks(self.dimension) {
            bits += usize::from(self.table[self.index(tuple)].1);
            if !self.signed {
                bits += tuple.iter().filter(|v| **v != 0).count();
                if self.largest == 16 {
                    bits += tuple
                        .iter()
                        .map(|v| escape_bits(v.unsigned_abs()))
                        .sum::<usize>();
                }
            }
        }
        bits
    }

    fn write(&self, values: &[i32], writer: &mut BitWriter) {
        for tuple in values.chunks(self.dimension) {
            let (code, length) = self.table[self.index(tuple)];
            writer.write(code, u32::from(length));
            if self.signed {
                continue;
            }
            for &value in tuple {
                if value != 0 {
                    writer.write_bool(value < 0);
                }
            }
            if self.largest == 16 {
                for &value in tuple {
                    write_escape(value.unsigned_abs(), writer);
                }
            }
        }
    }
}

/// Bits of the escape sequence that follows a codebook 11 value of 16 or more.
fn escape_bits(magnitude: u32) -> usize {
    if magnitude < 16 {
        return 0;
    }
    let exponent = 31 - magnitude.leading_zeros() as usize;
    2 * exponent - 3
}

/// Writes the escape sequence: `exponent - 4` ones, a zero, then the value's
/// low `exponent` bits.
fn write_escape(magnitude: u32, writer: &mut BitWriter) {
    if magnitude < 16 {
        return;
    }
    let exponent = 31 - magnitude.leading_zeros();
    let ones = exponent - 4;
    writer.write((1 << ones) - 1, ones);
    writer.write(0, 1);
    writer.write(magnitude - (1 << exponent), exponent);
}

/// Bits of a section's codebook number plus its length field, which is
/// 5 bits for long windows and 3 bits for short ones.
fn section_header_bits(layout: &Layout) -> usize {
    4 + layout.section_length_bits() as usize
}

/// Picks each band's codebook to minimize the spectral bits plus the section
/// side information, by dynamic programming over each window group.
fn choose_codebooks(quantized: &mut Quantized, layout: &Layout) {
    let header = section_header_bits(layout);
    const STATES: usize = 12;
    for group in 0..layout.groups {
        let bands = layout.max_sfb;
        if bands == 0 {
            continue;
        }
        // cost[band][codebook]: the bits to code bands 0..=band with `band`
        // in a section of `codebook`.
        let mut cost = vec![[usize::MAX; STATES]; bands];
        let mut from = vec![[0_u8; STATES]; bands];
        for band in 0..bands {
            let index = group * bands + band;
            let range = layout.band(group, band);
            let values = &quantized.values[range];
            let mut band_bits = [usize::MAX; STATES];
            if quantized.codebooks[index] == ZERO_CODEBOOK {
                band_bits[0] = 0;
            } else {
                let largest = values.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
                for number in 1..=ESCAPE_CODEBOOK {
                    let book = codebook(number);
                    if book.fits(largest) {
                        band_bits[usize::from(number)] = book.bits(values);
                    }
                }
            }
            let (best_previous, best_previous_cost) = if band == 0 {
                (0, 0)
            } else {
                cost[band - 1]
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, c)| **c)
                    .map(|(state, c)| (state as u8, *c))
                    .unwrap()
            };
            for state in 0..STATES {
                if band_bits[state] == usize::MAX {
                    continue;
                }
                let start_new = best_previous_cost.saturating_add(header + band_bits[state]);
                let continued = if band == 0 {
                    usize::MAX
                } else {
                    cost[band - 1][state].saturating_add(band_bits[state])
                };
                if continued <= start_new {
                    cost[band][state] = continued;
                    from[band][state] = state as u8;
                } else {
                    cost[band][state] = start_new;
                    from[band][state] = best_previous;
                }
            }
        }
        let mut state = cost[bands - 1]
            .iter()
            .enumerate()
            .min_by_key(|(_, c)| **c)
            .map(|(state, _)| state as u8)
            .unwrap();
        for band in (0..bands).rev() {
            quantized.codebooks[group * bands + band] = state;
            state = from[band][usize::from(state)];
        }
    }
}

/// Writes `ics_info()` for a long or short window sequence (sine windows, no
/// prediction, no grouping of short windows).
pub(super) fn write_ics_info(layout: &Layout, writer: &mut BitWriter) {
    writer.write(0, 1); // ics_reserved_bit
    writer.write(layout.sequence as u32, 2);
    writer.write(0, 1); // window_shape: sine
    if layout.groups == 8 {
        writer.write(layout.max_sfb as u32, 4);
        writer.write(0, 7); // scale_factor_grouping: every window its own group
    } else {
        writer.write(layout.max_sfb as u32, 6);
        writer.write(0, 1); // predictor_data_present
    }
}

/// Writes one `individual_channel_stream()`. `common_window` streams share
/// the `ics_info()` their channel pair element already wrote.
pub(super) fn write_ics(
    layout: &Layout,
    quantized: &Quantized,
    common_window: bool,
    writer: &mut BitWriter,
) {
    let global_gain = quantized.global_gain();
    writer.write(global_gain as u32, 8);
    if !common_window {
        write_ics_info(layout, writer);
    }
    // section_data()
    let length_bits = layout.section_length_bits();
    let escape = (1_u32 << length_bits) - 1;
    for group in 0..layout.groups {
        let codebooks = &quantized.codebooks[group * layout.max_sfb..(group + 1) * layout.max_sfb];
        let mut band = 0;
        while band < codebooks.len() {
            let number = codebooks[band];
            let mut length = codebooks[band..]
                .iter()
                .take_while(|c| **c == number)
                .count() as u32;
            band += length as usize;
            writer.write(u32::from(number), 4);
            while length >= escape {
                writer.write(escape, length_bits);
                length -= escape;
            }
            writer.write(length, length_bits);
        }
    }
    // scale_factor_data()
    let mut last = global_gain;
    for (number, &sf) in quantized.codebooks.iter().zip(&quantized.scalefactors) {
        if *number == ZERO_CODEBOOK {
            continue;
        }
        let (code, length) = SCALEFACTOR_CODEBOOK[(sf - last + 60) as usize];
        writer.write(code, u32::from(length));
        last = sf;
    }
    writer.write(0, 1); // pulse_data_present
    writer.write(0, 1); // tns_data_present
    writer.write(0, 1); // gain_control_data_present
    // spectral_data()
    for group in 0..layout.groups {
        for band in 0..layout.max_sfb {
            let number = quantized.codebooks[group * layout.max_sfb + band];
            if number == ZERO_CODEBOOK {
                continue;
            }
            codebook(number).write(&quantized.values[layout.band(group, band)], writer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_sequences_cover_the_full_magnitude_range() {
        for magnitude in [16_u32, 17, 31, 32, 1000, 8191] {
            let mut writer = BitWriter::new();
            write_escape(magnitude, &mut writer);
            assert_eq!(writer.bit_len(), escape_bits(magnitude), "{magnitude}");
        }
        // 16 is a zero prefix and four zero bits.
        let mut writer = BitWriter::new();
        write_escape(16, &mut writer);
        assert_eq!(writer.into_bytes(), vec![0]);
    }

    #[test]
    fn codebook_bit_counts_match_what_is_written() {
        let values: [i32; 12] = [1, -1, 0, 1, 2, 0, -2, 1, 5, -7, 20, -300];
        for number in 1..=ESCAPE_CODEBOOK {
            let book = codebook(number);
            let slice = &values[..if book.dimension == 4 { 8 } else { 12 }];
            let largest = slice.iter().map(|v| v.unsigned_abs()).max().unwrap();
            if !book.fits(largest) {
                continue;
            }
            let mut writer = BitWriter::new();
            book.write(slice, &mut writer);
            assert_eq!(writer.bit_len(), book.bits(slice), "codebook {number}");
        }
    }

    #[test]
    fn codebook_tables_are_prefix_free() {
        for number in 1..=ESCAPE_CODEBOOK {
            let table = codebook(number).table;
            for (i, &(code_a, len_a)) in table.iter().enumerate() {
                for &(code_b, len_b) in &table[i + 1..] {
                    let shorter = len_a.min(len_b);
                    let prefix_a = code_a >> (len_a - shorter);
                    let prefix_b = code_b >> (len_b - shorter);
                    assert_ne!(prefix_a, prefix_b, "codebook {number} is not prefix-free");
                }
            }
        }
    }

    #[test]
    fn quantization_round_trips_within_half_a_step() {
        let spectrum: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 123.4).collect();
        let prepared = Prepared::new(&spectrum);
        let mut values = vec![0; 16];
        let (error, _) = quantize_band(&prepared, 0..16, 100, &mut values);
        for (value, original) in values.iter().zip(&spectrum) {
            let restored = (value.unsigned_abs() as f32).powf(4.0 / 3.0) * value.signum() as f32;
            assert!((restored - original).abs() <= original.abs().powf(0.25) * 2.0 + 1.0);
        }
        assert!(error < spectrum.iter().map(|x| x * x).sum::<f32>() * 0.01);
    }
}
