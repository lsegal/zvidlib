//! Layer III Huffman coding of a granule's quantized spectrum
//! (ISO/IEC 11172-3 2.4.2.7): the big-value pairs in up to three regions,
//! each with its own table, then quadruples of values no larger than one in
//! the count1 region, and zeros after it, which are not coded at all.

use crate::bits::BitWriter;
use crate::tables::{
    CODES_1, CODES_2, CODES_3, CODES_5, CODES_6, CODES_7, CODES_8, CODES_9, CODES_10, CODES_11,
    CODES_12, CODES_13, CODES_15, CODES_16, CODES_24, LENGTHS_1, LENGTHS_2, LENGTHS_3, LENGTHS_5,
    LENGTHS_6, LENGTHS_7, LENGTHS_8, LENGTHS_9, LENGTHS_10, LENGTHS_11, LENGTHS_12, LENGTHS_13,
    LENGTHS_15, LENGTHS_16, LENGTHS_24, QUAD_A_CODES, QUAD_A_LENGTHS,
};

/// The largest magnitude a big-value table codes: 15 plus 13 linbits.
pub(crate) const MAX_QUANTIZED: u32 = 15 + 8191;

/// Each big-value table's linbits (ISO/IEC 11172-3 Table B.7).
const LINBITS: [u32; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 6, 8, 10, 13, 4, 5, 6, 7, 8, 9, 11,
    13,
];

/// A big-value table: codes and lengths indexed by `x * wrap + y`.
#[derive(Clone, Copy)]
struct BigTable {
    codes: &'static [u32],
    lengths: &'static [u8],
    wrap: usize,
    linbits: u32,
}

impl BigTable {
    /// Table `number`, one of 1-3, 5-13 or 15-31.
    fn get(number: usize) -> Self {
        let (codes, lengths, wrap): (&'static [u32], &'static [u8], usize) = match number {
            1 => (&CODES_1, &LENGTHS_1, 2),
            2 => (&CODES_2, &LENGTHS_2, 3),
            3 => (&CODES_3, &LENGTHS_3, 3),
            5 => (&CODES_5, &LENGTHS_5, 4),
            6 => (&CODES_6, &LENGTHS_6, 4),
            7 => (&CODES_7, &LENGTHS_7, 6),
            8 => (&CODES_8, &LENGTHS_8, 6),
            9 => (&CODES_9, &LENGTHS_9, 6),
            10 => (&CODES_10, &LENGTHS_10, 8),
            11 => (&CODES_11, &LENGTHS_11, 8),
            12 => (&CODES_12, &LENGTHS_12, 8),
            13 => (&CODES_13, &LENGTHS_13, 16),
            15 => (&CODES_15, &LENGTHS_15, 16),
            16..=23 => (&CODES_16, &LENGTHS_16, 16),
            24..=31 => (&CODES_24, &LENGTHS_24, 16),
            _ => unreachable!("table {number} codes no big values"),
        };
        Self {
            codes,
            lengths,
            wrap,
            linbits: LINBITS[number],
        }
    }

    /// The bits one pair of magnitudes takes, signs included.
    #[inline]
    fn pair_bits(&self, x: u32, y: u32) -> u32 {
        let signs = u32::from(x != 0) + u32::from(y != 0);
        if self.linbits == 0 {
            return u32::from(self.lengths[x as usize * self.wrap + y as usize]) + signs;
        }
        let escapes = u32::from(x >= 15) + u32::from(y >= 15);
        u32::from(self.lengths[x.min(15) as usize * 16 + y.min(15) as usize])
            + escapes * self.linbits
            + signs
    }

    fn region_bits(&self, magnitudes: &[u32]) -> u32 {
        magnitudes
            .chunks_exact(2)
            .map(|pair| self.pair_bits(pair[0], pair[1]))
            .sum()
    }

    fn write_pair(&self, writer: &mut BitWriter, x: i32, y: i32) {
        let (ax, ay) = (x.unsigned_abs(), y.unsigned_abs());
        if self.linbits == 0 {
            let index = ax as usize * self.wrap + ay as usize;
            writer.put(self.codes[index], u32::from(self.lengths[index]));
        } else {
            let index = ax.min(15) as usize * 16 + ay.min(15) as usize;
            writer.put(self.codes[index], u32::from(self.lengths[index]));
        }
        for (value, magnitude) in [(x, ax), (y, ay)] {
            if self.linbits > 0 && magnitude >= 15 {
                writer.put(magnitude - 15, self.linbits);
            }
            if magnitude != 0 {
                writer.put(u32::from(value < 0), 1);
            }
        }
    }
}

/// The tables worth trying for a region whose largest magnitude is
/// `largest`: the family sized for it, and with `thorough` every table that
/// can hold it.
fn candidates(largest: u32, thorough: bool) -> &'static [usize] {
    match (largest, thorough) {
        (0, _) => &[],
        (1, false) => &[1],
        (1, true) => &[1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15],
        (2, false) => &[2, 3],
        (2, true) => &[2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15],
        (3, false) => &[5, 6],
        (3, true) => &[5, 6, 7, 8, 9, 10, 11, 12, 13, 15],
        (4 | 5, false) => &[7, 8, 9],
        (4 | 5, true) => &[7, 8, 9, 10, 11, 12, 13, 15],
        (6 | 7, _) => &[10, 11, 12, 13, 15],
        (8..=15, _) => &[13, 15],
        _ => &[],
    }
}

/// The cheapest table for `magnitudes` and its bits: table 0, taking no
/// bits, when they are all zero.
pub(crate) fn choose_table(magnitudes: &[u32], thorough: bool) -> (u8, u32) {
    let largest = magnitudes.iter().copied().max().unwrap_or(0);
    if largest == 0 {
        return (0, 0);
    }
    let mut best = (0_u8, u32::MAX);
    let mut consider = |number: usize| {
        let bits = BigTable::get(number).region_bits(magnitudes);
        if bits < best.1 {
            best = (number as u8, bits);
        }
    };
    if largest <= 15 {
        for &number in candidates(largest, thorough) {
            consider(number);
        }
        if thorough {
            consider(16);
            consider(24);
        }
    } else {
        debug_assert!(largest <= MAX_QUANTIZED);
        let needed = largest - 15;
        for range in [16..24, 24..32] {
            if let Some(number) = range
                .clone()
                .find(|&number| needed < (1 << LINBITS[number]))
            {
                consider(number);
            }
        }
    }
    best
}

/// The count1 region's bits with table A and with table B.
fn count1_bits(magnitudes: &[u32]) -> (u32, u32) {
    let mut a = 0;
    let mut b = 0;
    for quad in magnitudes.chunks_exact(4) {
        let index = (quad[0] << 3 | quad[1] << 2 | quad[2] << 1 | quad[3]) as usize;
        let signs: u32 = quad.iter().sum();
        a += u32::from(QUAD_A_LENGTHS[index]) + signs;
        b += 4 + signs;
    }
    (a, b)
}

/// How a granule's spectrum is split and which tables code it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Layout {
    /// Big-value pairs: the big-value region spans `2 * big_values` lines.
    pub(crate) big_values: u32,
    /// The line after the count1 region.
    pub(crate) count1_end: usize,
    /// The region boundaries, in lines, clamped to the big-value region.
    pub(crate) region1_start: usize,
    pub(crate) region2_start: usize,
    /// The side information's region counts, for a long block.
    pub(crate) region0_count: u8,
    pub(crate) region1_count: u8,
    pub(crate) table_select: [u8; 3],
    /// `true` for count1 table B.
    pub(crate) count1_table_b: bool,
    /// The Huffman-coded bits, `part3_length`.
    pub(crate) bits: u32,
}

/// How a block's regions are fixed.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Regions<'a> {
    /// A long block without window switching: regions end on the
    /// scalefactor band boundaries `bands` (23 entries), chosen freely.
    Long { bands: &'a [u16; 23] },
    /// A window-switched block: region 1 starts at `region1_start` and
    /// region 2 is empty.
    Switched { region1_start: usize },
}

/// Which region split a long block tries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Effort {
    /// One split, by the number of bands in the big-value region, and the
    /// usual tables for each region's largest value.
    Fast,
    /// Every split and every table.
    Thorough,
}

/// `region0_count` and `region1_count` by how many scalefactor bands the
/// big-value region reaches into: LAME's `subdv_table` heuristic.
const SUBDIVISION: [(u8, u8); 23] = [
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 1),
    (1, 1),
    (1, 1),
    (1, 2),
    (2, 2),
    (2, 3),
    (2, 3),
    (3, 4),
    (3, 4),
    (3, 4),
    (4, 5),
    (4, 5),
    (4, 6),
    (5, 6),
    (5, 6),
    (5, 7),
    (6, 7),
    (6, 7),
];

/// The line after the last nonzero pair, and where the count1 region
/// starts: as many trailing quadruples of magnitudes no larger than one as
/// there are.
fn partition(magnitudes: &[u32; 576]) -> (usize, usize) {
    let mut end = 576;
    while end >= 2 && magnitudes[end - 1] == 0 && magnitudes[end - 2] == 0 {
        end -= 2;
    }
    let mut start = end;
    while start >= 4 && magnitudes[start - 4..start].iter().all(|&value| value <= 1) {
        start -= 4;
    }
    (start, end)
}

/// Splits and codes `magnitudes`, a granule's quantized spectrum in
/// bitstream order, every value at most [`MAX_QUANTIZED`].
pub(crate) fn layout(magnitudes: &[u32; 576], regions: Regions<'_>, effort: Effort) -> Layout {
    let (big_end, count1_end) = partition(magnitudes);
    let (a, b) = count1_bits(&magnitudes[big_end..count1_end]);
    let thorough = effort == Effort::Thorough;
    let mut best = Layout {
        big_values: (big_end / 2) as u32,
        count1_end,
        count1_table_b: b < a,
        bits: u32::MAX,
        ..Layout::default()
    };
    let count1 = a.min(b);
    let mut try_split = |region1_start: usize, region2_start: usize, counts: (u8, u8)| {
        let r1 = region1_start.min(big_end);
        let r2 = region2_start.min(big_end).max(r1);
        let (t0, b0) = choose_table(&magnitudes[..r1], thorough);
        let (t1, b1) = choose_table(&magnitudes[r1..r2], thorough);
        let (t2, b2) = choose_table(&magnitudes[r2..big_end], thorough);
        let bits = b0 + b1 + b2 + count1;
        if bits < best.bits {
            best.region1_start = r1;
            best.region2_start = r2;
            best.region0_count = counts.0;
            best.region1_count = counts.1;
            best.table_select = [t0, t1, t2];
            best.bits = bits;
        }
    };
    match regions {
        Regions::Switched { region1_start } => try_split(region1_start, 576, (0, 0)),
        Regions::Long { bands } => {
            let boundary = |index: usize| usize::from(bands[index.min(22)]);
            if thorough {
                for region0 in 0..16_u8 {
                    if boundary(usize::from(region0) + 1) > big_end && region0 > 0 {
                        break;
                    }
                    for region1 in 0..8_u8 {
                        let start1 = boundary(usize::from(region0) + 1);
                        let start2 = boundary(usize::from(region0 + region1) + 2);
                        try_split(start1, start2, (region0, region1));
                        if start2 >= big_end {
                            break;
                        }
                    }
                }
            } else {
                let reached = bands
                    .iter()
                    .position(|&start| usize::from(start) >= big_end);
                let (region0, region1) = SUBDIVISION[reached.unwrap_or(22).min(22)];
                try_split(
                    boundary(usize::from(region0) + 1),
                    boundary(usize::from(region0 + region1) + 2),
                    (region0, region1),
                );
            }
        }
    }
    best
}

/// Writes `values`, whose magnitudes `layout` was made for.
pub(crate) fn write(writer: &mut BitWriter, values: &[i32; 576], layout: &Layout) {
    let big_end = layout.big_values as usize * 2;
    let bounds = [
        (0, layout.region1_start),
        (layout.region1_start, layout.region2_start),
        (layout.region2_start, big_end),
    ];
    for (&(start, end), &table) in bounds.iter().zip(&layout.table_select) {
        if table == 0 {
            continue;
        }
        let table = BigTable::get(usize::from(table));
        for pair in values[start..end].chunks_exact(2) {
            table.write_pair(writer, pair[0], pair[1]);
        }
    }
    for quad in values[big_end..layout.count1_end].chunks_exact(4) {
        let magnitude = |index: usize| u32::from(quad[index] != 0);
        let index =
            (magnitude(0) << 3 | magnitude(1) << 2 | magnitude(2) << 1 | magnitude(3)) as usize;
        if layout.count1_table_b {
            writer.put(15 - index as u32, 4);
        } else {
            writer.put(
                u32::from(QUAD_A_CODES[index]),
                u32::from(QUAD_A_LENGTHS[index]),
            );
        }
        for &value in quad {
            if value != 0 {
                writer.put(u32::from(value < 0), 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every table's codes are a prefix-free set, which a misread table
    /// would not be.
    #[test]
    fn every_table_is_prefix_free() {
        let tables: Vec<usize> = [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 24].to_vec();
        for number in tables {
            let table = BigTable::get(number);
            let codes: Vec<(u32, u8)> = table
                .codes
                .iter()
                .zip(table.lengths)
                .map(|(&code, &length)| (code, length))
                .collect();
            assert_eq!(codes.len(), table.wrap * table.wrap, "table {number}");
            for (i, &(code, length)) in codes.iter().enumerate() {
                assert!(code < 1 << length, "table {number} entry {i}");
                for (j, &(other, other_length)) in codes.iter().enumerate() {
                    if i != j && other_length >= length {
                        assert_ne!(other >> (other_length - length), code, "table {number}");
                    }
                }
            }
            // Kraft's equality: a complete code.
            let kraft: f64 = codes
                .iter()
                .map(|&(_, length)| 0.5_f64.powi(i32::from(length)))
                .sum();
            assert!((kraft - 1.0).abs() < 1e-9, "table {number}: {kraft}");
        }
    }

    #[test]
    fn chooses_the_smallest_table_that_holds_a_region() {
        assert_eq!(choose_table(&[0, 0, 0, 0], false), (0, 0));
        assert_eq!(choose_table(&[1, 0], false).0, 1);
        assert!(matches!(choose_table(&[3, 2], false).0, 5 | 6));
        assert!(matches!(choose_table(&[15, 0], false).0, 13 | 15));
        // 16 needs one linbit: table 16 or 24 (which has four).
        assert!(matches!(choose_table(&[16, 1], false).0, 16 | 24));
        // The largest value needs table 23 or 31's thirteen linbits.
        assert!(matches!(
            choose_table(&[MAX_QUANTIZED, 0], false).0,
            23 | 31
        ));
        // Thorough search never costs more.
        let values = [1, 0, 1, 1, 0, 0, 2, 1, 0, 1, 1, 0];
        assert!(choose_table(&values, true).1 <= choose_table(&values, false).1);
    }

    #[test]
    fn partitions_into_big_values_and_count1_quadruples() {
        let mut magnitudes = [0_u32; 576];
        magnitudes[0] = 5;
        magnitudes[1] = 2;
        magnitudes[7] = 1;
        magnitudes[9] = 1;
        let (big, end) = partition(&magnitudes);
        assert_eq!(end, 10);
        assert_eq!(big, 2);
        assert_eq!((end - big) % 4, 0);
        assert_eq!(partition(&[0; 576]), (0, 0));
    }

    /// Writing a layout takes exactly the bits it counted.
    #[test]
    fn writes_exactly_the_counted_bits() {
        let bands = &crate::tables::LONG_BANDS[0];
        let mut values = [0_i32; 576];
        let mut seed = 12_345_u32;
        for (index, value) in values.iter_mut().enumerate().take(500) {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let scale = if index < 20 {
                400
            } else if index < 200 {
                12
            } else {
                2
            };
            let magnitude = (seed >> 16) % scale;
            *value = if seed & 1 == 0 {
                magnitude as i32
            } else {
                -(magnitude as i32)
            };
        }
        values[3] = 8000;
        let magnitudes = values.map(i32::unsigned_abs);
        for effort in [Effort::Fast, Effort::Thorough] {
            for regions in [
                Regions::Long { bands },
                Regions::Switched { region1_start: 36 },
            ] {
                let layout = layout(&magnitudes, regions, effort);
                let mut writer = BitWriter::new();
                write(&mut writer, &values, &layout);
                assert_eq!(
                    writer.bit_len(),
                    layout.bits as usize,
                    "{effort:?} {regions:?}"
                );
            }
        }
        let fast = layout(&magnitudes, Regions::Long { bands }, Effort::Fast);
        let thorough = layout(&magnitudes, Regions::Long { bands }, Effort::Thorough);
        assert!(thorough.bits <= fast.bits);
    }
}
