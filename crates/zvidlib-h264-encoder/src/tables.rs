//! The fixed tables of H.264's 4x4 and 8x8 transform paths and their CAVLC
//! and CABAC entropy coding.
//!
//! The VLC tables are the code lengths and values of the standard's tables
//! 9-5 (`coeff_token`), 9-7, 9-8 and 9-9 (`total_zeros`) and 9-10
//! (`run_before`). The CABAC tables live in the data-only [`cabac`] module.

mod cabac;

pub(crate) use cabac::{CABAC_CONTEXTS, CABAC_INIT_I, CABAC_INIT_P, RANGE_TAB_LPS, TRANS_IDX_LPS};

/// Frame zigzag scan of a 4x4 block: scan position to raster index
/// (section 8.5.6, table 8-13).
pub(crate) const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Frame zigzag scan of an 8x8 block: scan position to raster index
/// (section 8.5.7, table 8-14).
pub(crate) const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Position of each 4x4 luma block, `luma4x4BlkIdx` order (section 6.4.3), in
/// units of 4 samples: equations 6-17 and 6-18, the 8x8 quadrant's position
/// plus the 4x4 block's position inside it.
pub(crate) const LUMA_BLOCK_XY: [(usize, usize); 16] = {
    let mut xy = [(0, 0); 16];
    let mut index = 0;
    while index < 16 {
        let (quadrant, block) = (index / 4, index % 4);
        xy[index] = (quadrant % 2 * 2 + block % 2, quadrant / 2 * 2 + block / 2);
        index += 1;
    }
    xy
};

/// The forward quantizer multipliers by `QP % 6` and coefficient class: both
/// coordinates even, both odd, and mixed.
pub(crate) const QUANT_MF: [[i32; 3]; 6] = [
    [13107, 5243, 8066],
    [11916, 4660, 7490],
    [10082, 4194, 6554],
    [9362, 3647, 5825],
    [8192, 3355, 5243],
    [7282, 2893, 4559],
];

/// `normAdjust4x4` (section 8.5.9) by `QP % 6` and the same classes.
pub(crate) const DEQUANT_V: [[i32; 3]; 6] = [
    [10, 16, 13],
    [11, 18, 14],
    [13, 20, 16],
    [14, 23, 18],
    [16, 25, 20],
    [18, 29, 23],
];

/// Coefficient class of a raster position in a 4x4 block.
pub(crate) const fn coefficient_class(raster: usize) -> usize {
    let (x, y) = (raster % 4, raster / 4);
    match (x % 2, y % 2) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 2,
    }
}

/// `normAdjust8x8` (section 8.5.9) by `QP % 6` and 8x8 coefficient class
/// (see [`coefficient_class_8x8`]).
pub(crate) const DEQUANT_V8: [[i32; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// Coefficient class of a raster position in an 8x8 block, as equation
/// 8-318 groups `normAdjust8x8`.
pub(crate) const fn coefficient_class_8x8(raster: usize) -> usize {
    let (i, j) = (raster / 8, raster % 8);
    if i % 4 == 0 && j % 4 == 0 {
        0
    } else if i % 2 == 1 && j % 2 == 1 {
        1
    } else if i % 4 == 2 && j % 4 == 2 {
        2
    } else if (i % 4 == 0 && j % 2 == 1) || (i % 2 == 1 && j % 4 == 0) {
        3
    } else if (i % 4 == 0 && j % 4 == 2) || (i % 4 == 2 && j % 4 == 0) {
        4
    } else {
        5
    }
}

/// The squared norm of row `i` of the 8x8 core transform matrix
/// ([`crate::transform::forward_8x8`]): 512 for rows 0 and 4, 320 for rows
/// 2 and 6, and 578 for the odd rows.
const fn row_norm_8x8(i: usize) -> u64 {
    match i % 4 {
        0 => 512,
        2 => 320,
        _ => 578,
    }
}

/// The forward quantizer multipliers of 8x8 blocks by `QP % 6` and raster
/// position, for a quantizer shift of `22 + QP / 6`: the inverse of the
/// scaling of section 8.5.13.1 with flat scaling lists and of the inverse
/// transform's gain, `2^36 / (norm_i * norm_j * normAdjust8x8)`, rounded.
pub(crate) const QUANT_MF8: [[i32; 64]; 6] = {
    let mut table = [[0i32; 64]; 6];
    let mut m = 0;
    while m < 6 {
        let mut raster = 0;
        while raster < 64 {
            let v = DEQUANT_V8[m][coefficient_class_8x8(raster)] as u64;
            let divisor = row_norm_8x8(raster / 8) * row_norm_8x8(raster % 8) * v;
            table[m][raster] = (((1u64 << 36) + divisor / 2) / divisor) as i32;
            raster += 1;
        }
        m += 1;
    }
    table
};

/// `QPc` for `qPI` of 30 and above (table 8-15); below 30 it equals `qPI`.
const CHROMA_QP_HIGH: [u8; 22] = [
    29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
];

pub(crate) fn chroma_qp(qp: u8) -> u8 {
    if qp < 30 {
        qp
    } else {
        CHROMA_QP_HIGH[usize::from(qp.min(51)) - 30]
    }
}

/// `coded_block_pattern` to its `me(v)` code number for inter macroblocks,
/// the inverse of table 9-4's Inter column.
pub(crate) const INTER_CBP_TO_CODE: [u8; 48] = invert_cbp_table([
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
]);

/// `coded_block_pattern` to its `me(v)` code number for Intra4x4
/// macroblocks, the inverse of table 9-4's Intra_4x4 column.
pub(crate) const INTRA_CBP_TO_CODE: [u8; 48] = invert_cbp_table([
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
]);

const fn invert_cbp_table(code_to_cbp: [u8; 48]) -> [u8; 48] {
    let mut inverse = [0u8; 48];
    let mut code = 0;
    while code < 48 {
        inverse[code_to_cbp[code] as usize] = code as u8;
        code += 1;
    }
    inverse
}

/// One variable-length code: its length in bits and its value.
pub(crate) type Vlc = (u8, u16);

const fn vlc_table<const N: usize>(lengths: [u8; N], bits: [u16; N]) -> [Vlc; N] {
    let mut table = [(0u8, 0u16); N];
    let mut i = 0;
    while i < N {
        table[i] = (lengths[i], bits[i]);
        i += 1;
    }
    table
}

/// `coeff_token` for `nC` in `0..2`, `2..4`, `4..8` and `8..`, indexed by
/// `TotalCoeff * 4 + TrailingOnes`. Length zero marks a combination that
/// cannot occur.
pub(crate) const COEFF_TOKEN: [[Vlc; 68]; 4] = [
    vlc_table(
        [
            1, 0, 0, 0, 6, 2, 0, 0, 8, 6, 3, 0, 9, 8, 7, 5, 10, 9, 8, 6, 11, 10, 9, 7, 13, 11, 10,
            8, 13, 13, 11, 9, 13, 13, 13, 10, 14, 14, 13, 11, 14, 14, 14, 13, 15, 15, 14, 14, 15,
            15, 15, 14, 16, 15, 15, 15, 16, 16, 16, 15, 16, 16, 16, 16, 16, 16, 16, 16,
        ],
        [
            1, 0, 0, 0, 5, 1, 0, 0, 7, 4, 1, 0, 7, 6, 5, 3, 7, 6, 5, 3, 7, 6, 5, 4, 15, 6, 5, 4,
            11, 14, 5, 4, 8, 10, 13, 4, 15, 14, 9, 4, 11, 10, 13, 12, 15, 14, 9, 12, 11, 10, 13, 8,
            15, 1, 9, 12, 11, 14, 13, 8, 7, 10, 9, 12, 4, 6, 5, 8,
        ],
    ),
    vlc_table(
        [
            2, 0, 0, 0, 6, 2, 0, 0, 6, 5, 3, 0, 7, 6, 6, 4, 8, 6, 6, 4, 8, 7, 7, 5, 9, 8, 8, 6, 11,
            9, 9, 6, 11, 11, 11, 7, 12, 11, 11, 9, 12, 12, 12, 11, 12, 12, 12, 11, 13, 13, 13, 12,
            13, 13, 13, 13, 13, 14, 13, 13, 14, 14, 14, 13, 14, 14, 14, 14,
        ],
        [
            3, 0, 0, 0, 11, 2, 0, 0, 7, 7, 3, 0, 7, 10, 9, 5, 7, 6, 5, 4, 4, 6, 5, 6, 7, 6, 5, 8,
            15, 6, 5, 4, 11, 14, 13, 4, 15, 10, 9, 4, 11, 14, 13, 12, 8, 10, 9, 8, 15, 14, 13, 12,
            11, 10, 9, 12, 7, 11, 6, 8, 9, 8, 10, 1, 7, 6, 5, 4,
        ],
    ),
    vlc_table(
        [
            4, 0, 0, 0, 6, 4, 0, 0, 6, 5, 4, 0, 6, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 6, 6, 4, 7,
            6, 6, 4, 8, 7, 7, 5, 8, 8, 7, 6, 9, 8, 8, 7, 9, 9, 8, 8, 9, 9, 9, 8, 10, 9, 9, 9, 10,
            10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
        ],
        [
            15, 0, 0, 0, 15, 14, 0, 0, 11, 15, 13, 0, 8, 12, 14, 12, 15, 10, 11, 11, 11, 8, 9, 10,
            9, 14, 13, 9, 8, 10, 9, 8, 15, 14, 13, 13, 11, 14, 10, 12, 15, 10, 13, 12, 11, 14, 9,
            12, 8, 10, 13, 8, 13, 7, 9, 12, 9, 12, 11, 10, 5, 8, 7, 6, 1, 4, 3, 2,
        ],
    ),
    fixed_length_coeff_token(),
];

/// The `nC >= 8` table: six bits, `TotalCoeff - 1` then `TrailingOnes`, with
/// `000011` for no coefficients.
const fn fixed_length_coeff_token() -> [Vlc; 68] {
    let mut table = [(0u8, 0u16); 68];
    table[0] = (6, 3);
    let mut total = 1;
    while total <= 16 {
        let mut ones = 0;
        while ones <= 3 && ones <= total {
            table[total * 4 + ones] = (6, (((total - 1) << 2) | ones) as u16);
            ones += 1;
        }
        total += 1;
    }
    table
}

/// `coeff_token` for chroma DC (`nC == -1`), indexed like [`COEFF_TOKEN`].
pub(crate) const CHROMA_DC_COEFF_TOKEN: [Vlc; 20] = vlc_table(
    [2, 0, 0, 0, 6, 1, 0, 0, 6, 6, 3, 0, 6, 7, 7, 6, 6, 8, 8, 7],
    [1, 0, 0, 0, 7, 1, 0, 0, 4, 6, 1, 0, 3, 3, 2, 5, 2, 3, 2, 0],
);

/// `total_zeros` for 4x4 blocks, indexed by `TotalCoeff - 1` then
/// `total_zeros`.
pub(crate) const TOTAL_ZEROS: [&[Vlc]; 15] = [
    &vlc_table(
        [1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9],
        [1, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1],
    ),
    &vlc_table(
        [3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6],
        [7, 6, 5, 4, 3, 5, 4, 3, 2, 3, 2, 3, 2, 1, 0],
    ),
    &vlc_table(
        [4, 3, 3, 3, 4, 4, 3, 3, 4, 5, 5, 6, 5, 6],
        [5, 7, 6, 5, 4, 3, 4, 3, 2, 3, 2, 1, 1, 0],
    ),
    &vlc_table(
        [5, 3, 4, 4, 3, 3, 3, 4, 3, 4, 5, 5, 5],
        [3, 7, 5, 4, 6, 5, 4, 3, 3, 2, 2, 1, 0],
    ),
    &vlc_table(
        [4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 4, 5],
        [5, 4, 3, 7, 6, 5, 4, 3, 2, 1, 1, 0],
    ),
    &vlc_table(
        [6, 5, 3, 3, 3, 3, 3, 3, 4, 3, 6],
        [1, 1, 7, 6, 5, 4, 3, 2, 1, 1, 0],
    ),
    &vlc_table(
        [6, 5, 3, 3, 3, 2, 3, 4, 3, 6],
        [1, 1, 5, 4, 3, 3, 2, 1, 1, 0],
    ),
    &vlc_table([6, 4, 5, 3, 2, 2, 3, 3, 6], [1, 1, 1, 3, 3, 2, 2, 1, 0]),
    &vlc_table([6, 6, 4, 2, 2, 3, 2, 5], [1, 0, 1, 3, 2, 1, 1, 1]),
    &vlc_table([5, 5, 3, 2, 2, 2, 4], [1, 0, 1, 3, 2, 1, 1]),
    &vlc_table([4, 4, 3, 3, 1, 3], [0, 1, 1, 2, 1, 3]),
    &vlc_table([4, 4, 2, 1, 3], [0, 1, 1, 1, 1]),
    &vlc_table([3, 3, 1, 2], [0, 1, 1, 1]),
    &vlc_table([2, 2, 1], [0, 1, 1]),
    &vlc_table([1, 1], [0, 1]),
];

/// `total_zeros` for 2x2 chroma DC, indexed by `TotalCoeff - 1` then
/// `total_zeros`.
pub(crate) const CHROMA_DC_TOTAL_ZEROS: [&[Vlc]; 3] = [
    &vlc_table([1, 2, 3, 3], [1, 1, 1, 0]),
    &vlc_table([1, 2, 2], [1, 1, 0]),
    &vlc_table([1, 1], [1, 0]),
];

/// `run_before` indexed by `min(zerosLeft, 7) - 1` then `run_before`.
pub(crate) const RUN_BEFORE: [&[Vlc]; 7] = [
    &vlc_table([1, 1], [1, 0]),
    &vlc_table([1, 2, 2], [1, 1, 0]),
    &vlc_table([2, 2, 2, 2], [3, 2, 1, 0]),
    &vlc_table([2, 2, 2, 3, 3], [3, 2, 1, 1, 0]),
    &vlc_table([2, 2, 3, 3, 3, 3], [3, 2, 3, 2, 1, 0]),
    &vlc_table([2, 3, 3, 3, 3, 3, 3], [3, 0, 1, 3, 2, 5, 4]),
    &vlc_table(
        [3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        [7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// No code of a table may be a prefix of another, or the decoder could not
    /// tell them apart.
    fn assert_prefix_free(name: &str, table: &[Vlc]) {
        let codes: Vec<Vlc> = table.iter().copied().filter(|&(len, _)| len > 0).collect();
        for (i, &(la, va)) in codes.iter().enumerate() {
            assert!(
                u32::from(va) < 1 << la,
                "{name}: code {i} overflows its length"
            );
            for (j, &(lb, vb)) in codes.iter().enumerate() {
                if i == j {
                    continue;
                }
                if la <= lb {
                    assert_ne!(
                        u32::from(vb) >> (lb - la),
                        u32::from(va),
                        "{name}: code {i} is a prefix of code {j}"
                    );
                }
            }
        }
    }

    #[test]
    fn vlc_tables_are_prefix_codes() {
        for (n, table) in COEFF_TOKEN.iter().enumerate() {
            assert_prefix_free(&format!("coeff_token[{n}]"), table);
        }
        assert_prefix_free("chroma DC coeff_token", &CHROMA_DC_COEFF_TOKEN);
        for (n, table) in TOTAL_ZEROS.iter().enumerate() {
            assert_prefix_free(&format!("total_zeros[{n}]"), table);
            assert_eq!(
                table.len(),
                16 - n,
                "total_zeros[{n}] covers 0..=15-TotalCoeff"
            );
        }
        for (n, table) in CHROMA_DC_TOTAL_ZEROS.iter().enumerate() {
            assert_prefix_free(&format!("chroma DC total_zeros[{n}]"), table);
        }
        for (n, table) in RUN_BEFORE.iter().enumerate() {
            assert_prefix_free(&format!("run_before[{n}]"), table);
        }
    }

    #[test]
    fn coeff_token_tables_cover_every_possible_token() {
        for table in &COEFF_TOKEN {
            for total in 0..=16usize {
                for ones in 0..=3usize {
                    let possible = ones <= total;
                    assert_eq!(table[total * 4 + ones].0 > 0, possible, "{total}/{ones}");
                }
            }
        }
    }

    #[test]
    fn cbp_tables_are_permutations() {
        for table in [&INTER_CBP_TO_CODE, &INTRA_CBP_TO_CODE] {
            let mut seen = [false; 48];
            for &code in table {
                assert!(!seen[usize::from(code)]);
                seen[usize::from(code)] = true;
            }
        }
        assert_eq!(INTER_CBP_TO_CODE[0], 0);
        assert_eq!(INTER_CBP_TO_CODE[47], 12);
        assert_eq!(INTRA_CBP_TO_CODE[47], 0);
        assert_eq!(INTRA_CBP_TO_CODE[0], 3);
    }
}
