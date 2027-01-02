//! `residual_block_cavlc()` (H.264 section 7.3.5.3.2) as an encoder writes it.

use crate::bitstream::BitWriter;
use crate::tables::{
    CHROMA_DC_COEFF_TOKEN, CHROMA_DC_TOTAL_ZEROS, COEFF_TOKEN, RUN_BEFORE, TOTAL_ZEROS, Vlc,
};

fn put(writer: &mut BitWriter, (length, value): Vlc) {
    debug_assert!(length > 0, "an impossible VLC was selected");
    writer.bits(u32::from(length), u32::from(value));
}

/// The table `coeff_token` is coded with for a block whose predicted count is
/// `nc`; `None` selects the chroma DC table.
fn coeff_token(nc: Option<u32>, total: usize, ones: usize) -> Vlc {
    let index = total * 4 + ones;
    match nc {
        None => CHROMA_DC_COEFF_TOKEN[index],
        Some(0..=1) => COEFF_TOKEN[0][index],
        Some(2..=3) => COEFF_TOKEN[1][index],
        Some(4..=7) => COEFF_TOKEN[2][index],
        Some(_) => COEFF_TOKEN[3][index],
    }
}

/// Writes the coefficient levels `coefficients`, in scan order, of one block
/// of `coefficients.len()` coefficients (16, 15 for an AC block, or 4 for
/// chroma DC). `nc` is the block's predicted coefficient count, `None` for
/// chroma DC. Returns `TotalCoeff`, which neighboring blocks predict from.
pub(crate) fn write_block(writer: &mut BitWriter, coefficients: &[i32], nc: Option<u32>) -> u8 {
    let max = coefficients.len();
    // The nonzero levels from the highest frequency down, with the zeros run
    // before each.
    let mut levels = [0i32; 16];
    let mut runs = [0usize; 16];
    let mut total = 0usize;
    let mut last = None;
    for (position, &value) in coefficients.iter().enumerate().rev() {
        if value != 0 {
            if let Some(previous) = last {
                runs[total - 1] = previous - position - 1;
            }
            levels[total] = value;
            total += 1;
            last = Some(position);
        }
    }
    let Some(lowest) = last else {
        put(writer, coeff_token(nc, 0, 0));
        return 0;
    };
    // The run before the lowest-frequency coefficient is whatever precedes it.
    runs[total - 1] = lowest;
    let mut ones = 0;
    while ones < total.min(3) && levels[ones].abs() == 1 {
        ones += 1;
    }
    put(writer, coeff_token(nc, total, ones));

    for &level in &levels[..ones] {
        writer.flag(level < 0);
    }
    let mut suffix_length = u32::from(total > 10 && ones < 3);
    for (i, &level) in levels[..total].iter().enumerate().skip(ones) {
        let mut code = if level > 0 {
            2 * level - 2
        } else {
            -2 * level - 1
        } as u32;
        if i == ones && ones < 3 {
            code -= 2;
        }
        write_level(writer, code, suffix_length);
        if suffix_length == 0 {
            suffix_length = 1;
        }
        if level.unsigned_abs() > (3 << (suffix_length - 1)) && suffix_length < 6 {
            suffix_length += 1;
        }
    }

    if total < max {
        let total_zeros: usize = runs[..total].iter().sum();
        let table = if nc.is_none() {
            CHROMA_DC_TOTAL_ZEROS[total - 1]
        } else {
            TOTAL_ZEROS[total - 1]
        };
        put(writer, table[total_zeros]);
        let mut zeros_left = total_zeros;
        for &run in &runs[..total - 1] {
            if zeros_left == 0 {
                break;
            }
            put(writer, RUN_BEFORE[zeros_left.min(7) - 1][run]);
            zeros_left -= run;
        }
    }
    total as u8
}

/// Writes `level_prefix` and `level_suffix` for `levelCode` `code`.
fn write_level(writer: &mut BitWriter, code: u32, suffix_length: u32) {
    if suffix_length == 0 && code < 14 {
        writer.unary_zeros_then_one(code);
        return;
    }
    if suffix_length == 0 && code < 30 {
        writer.unary_zeros_then_one(14);
        writer.bits(4, code - 14);
        return;
    }
    if suffix_length > 0 && code < (15 << suffix_length) {
        writer.unary_zeros_then_one(code >> suffix_length);
        writer.bits(suffix_length, code & ((1 << suffix_length) - 1));
        return;
    }
    // An escape: `level_prefix` 15 and a 12-bit suffix after
    // `15 << suffixLength`, and 15 more when `suffixLength` is zero
    // (section 9.2.2.1).
    let escape = code - (15 << suffix_length) - if suffix_length == 0 { 15 } else { 0 };
    if escape < 4096 {
        writer.unary_zeros_then_one(15);
        writer.bits(12, escape);
        return;
    }
    // Beyond Baseline's range, which only High profile streams of more than
    // 8 bits reach: `level_prefix` 16 or more adds
    // `(1 << (level_prefix - 3)) - 4096` and a `level_prefix - 3` bit suffix.
    let shifted = escape + 4096;
    let size = 31 - shifted.leading_zeros();
    writer.unary_zeros_then_one(size + 3);
    writer.bits(size, shifted - (1 << size));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits_of(coefficients: &[i32], nc: Option<u32>) -> String {
        let mut writer = BitWriter::new();
        write_block(&mut writer, coefficients, nc);
        let length = writer.bit_len();
        let bytes = writer.finish_rbsp();
        bytes
            .iter()
            .map(|b| format!("{b:08b}"))
            .collect::<String>()
            .chars()
            .take(length)
            .collect()
    }

    /// The worked example of Richardson's "H.264 and MPEG-4 Video
    /// Compression", CAVLC example 1: the zigzag-ordered levels `0, 3, 0, 1,
    /// -1, -1, 0, 1, 0, ...` with `nC` = 0 code as
    /// `000010001110010111101101`.
    #[test]
    fn codes_the_textbook_example() {
        let mut coefficients = [0i32; 16];
        coefficients[..8].copy_from_slice(&[0, 3, 0, 1, -1, -1, 0, 1]);
        assert_eq!(bits_of(&coefficients, Some(0)), "000010001110010111101101");
    }

    #[test]
    fn empty_blocks_code_only_the_token() {
        assert_eq!(bits_of(&[0; 16], Some(0)), "1");
        assert_eq!(bits_of(&[0; 4], None), "01");
        assert_eq!(bits_of(&[0; 16], Some(9)), "000011");
    }

    #[test]
    fn levels_beyond_baselines_escape_take_longer_prefixes() {
        let code = |code: u32, suffix_length: u32| {
            let mut writer = BitWriter::new();
            write_level(&mut writer, code, suffix_length);
            writer.align_with_ones();
            let bits: String = writer
                .finish_aligned()
                .iter()
                .map(|byte| format!("{byte:08b}"))
                .collect();
            bits
        };
        // Baseline's last escape: level_prefix 15 and a 12-bit suffix.
        assert!(code(30 + 4095, 0).starts_with(&format!("{}1{}", "0".repeat(15), "1".repeat(12))));
        // The next code takes level_prefix 16 and a 13-bit suffix of zero,
        // with either suffix length.
        let first = format!("{}1{}", "0".repeat(16), "0".repeat(13));
        assert!(code(30 + 4096, 0).starts_with(&first));
        assert!(code((15 << 2) + 4096, 2).starts_with(&first));
        // And 8192 codes later, level_prefix 17.
        assert!(code(30 + 4096 + 8192 + 5, 0).starts_with(&format!(
            "{}1{:014b}",
            "0".repeat(17),
            5
        )));
    }

    #[test]
    fn returns_the_total_coefficient_count() {
        let mut writer = BitWriter::new();
        let coefficients: Vec<i32> = (0..15)
            .map(|i| if i % 2 == 0 { 40 - i } else { 0 })
            .collect();
        assert_eq!(write_block(&mut writer, &coefficients, Some(3)), 8);
    }
}
