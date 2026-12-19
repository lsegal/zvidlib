//! Constant tables of ITU-T H.264.

pub(crate) use crate::tables_gen::*;

/// The 4:2:2 chroma DC scan (8-330): the scan index of each raster
/// position of the 2-wide, 4-high matrix `c`.
pub(crate) const CHROMA_DC422_SCAN: [u8; 8] = [0, 2, 1, 5, 3, 6, 4, 7];

/// `coeff_token` for 4:2:2 chroma DC (Table 9-5, nC equal to -2): code
/// lengths and values indexed by `TotalCoeff * 4 + TrailingOnes`.
pub(crate) const CHROMA_DC422_COEFF_TOKEN_LEN: [u8; 36] = [
    1, 0, 0, 0, 7, 2, 0, 0, 7, 7, 3, 0, 9, 7, 7, 5, 9, 9, 7, 6, 10, 10, 9, 7, 11, 11, 10, 7, 12,
    12, 11, 10, 13, 12, 12, 11,
];

pub(crate) const CHROMA_DC422_COEFF_TOKEN_BITS: [u8; 36] = [
    1, 0, 0, 0, 15, 1, 0, 0, 14, 13, 1, 0, 7, 12, 11, 1, 6, 5, 10, 1, 7, 6, 4, 9, 7, 6, 5, 8, 7, 6,
    5, 4, 7, 5, 4, 4,
];

/// `total_zeros` for 4:2:2 chroma DC (Table 9-9b), per `TotalCoeff` 1..=7:
/// code lengths and values indexed by `total_zeros`.
pub(crate) const CHROMA_DC422_TOTAL_ZEROS_LEN: [[u8; 8]; 7] = [
    [1, 3, 3, 4, 4, 4, 5, 5],
    [3, 2, 3, 3, 3, 3, 3, 0],
    [3, 3, 2, 2, 3, 3, 0, 0],
    [3, 2, 2, 2, 3, 0, 0, 0],
    [2, 2, 2, 2, 0, 0, 0, 0],
    [2, 2, 1, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0],
];

pub(crate) const CHROMA_DC422_TOTAL_ZEROS_BITS: [[u8; 8]; 7] = [
    [1, 2, 3, 2, 3, 1, 1, 0],
    [0, 1, 1, 4, 5, 6, 7, 0],
    [0, 1, 1, 2, 6, 7, 0, 0],
    [6, 0, 1, 2, 7, 0, 0, 0],
    [0, 1, 2, 3, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
];

/// The 4x4 frame zigzag scan (Table 8-13): the raster position of each scan
/// index.
pub(crate) const ZIGZAG4: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// The 8x8 frame zigzag scan (Table 8-14).
pub(crate) const ZIGZAG8: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The 4x4 field scan (Table 8-13) for field macroblocks: the raster
/// position of each scan index.
pub(crate) const FIELD_SCAN4: [u8; 16] = [0, 4, 1, 8, 12, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// The 8x8 field scan (Table 8-14).
pub(crate) const FIELD_SCAN8: [u8; 64] = [
    0, 8, 16, 1, 9, 24, 32, 17, 2, 25, 40, 48, 56, 33, 10, 3, 18, 41, 49, 57, 26, 11, 4, 19, 34,
    42, 50, 58, 27, 12, 5, 20, 35, 43, 51, 59, 28, 13, 6, 21, 36, 44, 52, 60, 29, 14, 22, 37, 45,
    53, 61, 30, 7, 15, 38, 46, 54, 62, 23, 31, 39, 47, 55, 63,
];

/// The decoding-order index of the 4x4 luma block at (x, y) in 4x4 units,
/// indexed `[y * 4 + x]`.
pub(crate) const BLK_INDEX: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// The position of each 4x4 luma block (in decoding order, Figure 6-10) in
/// 4x4-block units: (x, y). The inverse of [`BLK_INDEX`].
pub(crate) const BLK_XY: [(u8, u8); 16] = {
    let mut xy = [(0, 0); 16];
    let mut raster = 0;
    while raster < 16 {
        xy[BLK_INDEX[raster] as usize] = ((raster % 4) as u8, (raster / 4) as u8);
        raster += 1;
    }
    xy
};

/// `normAdjust4x4` (8-315): `v[m][class]`, with class 0 for both
/// coordinates even, 1 for one odd and 2 for both odd.
pub(crate) const NORM_ADJUST4: [[i32; 3]; 6] = [
    [10, 13, 16],
    [11, 14, 18],
    [13, 16, 20],
    [14, 18, 23],
    [16, 20, 25],
    [18, 23, 29],
];

/// `normAdjust8x8` (8-318): `v[m][class]`.
pub(crate) const NORM_ADJUST8: [[i32; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

pub(crate) fn norm_adjust4(m: usize, pos: usize) -> i32 {
    let (i, j) = (pos / 4, pos % 4);
    let class = match (i % 2, j % 2) {
        (0, 0) => 0,
        (1, 1) => 2,
        _ => 1,
    };
    NORM_ADJUST4[m][class]
}

pub(crate) fn norm_adjust8(m: usize, pos: usize) -> i32 {
    let (i, j) = (pos / 8, pos % 8);
    let class = if i % 4 == 0 && j % 4 == 0 {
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
    };
    NORM_ADJUST8[m][class]
}

/// `QPc` as a function of `qPI` (Table 8-15), for `qPI` in 0..=51.
pub(crate) const CHROMA_QP: [u8; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39,
    39, 39,
];

/// `QPC` for the unclipped `QPY + qPOffset`, at `QpBdOffsetC` `bd`
/// (clause 8.5.8): `qPI` is clipped to `-bd..=51` and only values from 30 up
/// map through Table 8-15.
pub(crate) fn chroma_qp(qpi: i32, bd: i32) -> i32 {
    let qpi = qpi.clamp(-bd, 51);
    if qpi < 0 {
        qpi
    } else {
        i32::from(CHROMA_QP[qpi as usize])
    }
}

/// `coded_block_pattern` for each `me(v)` codeNum, intra (Intra_4x4 and
/// Intra_8x8) column of Table 9-4.
pub(crate) const GOLOMB_TO_INTRA_CBP: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];

/// The inter column of Table 9-4.
pub(crate) const GOLOMB_TO_INTER_CBP: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

/// The intra column of Table 9-4 for `ChromaArrayType` 0 (and 3), whose
/// `coded_block_pattern` has no chroma bits.
pub(crate) const GOLOMB_TO_INTRA_CBP_GRAY: [u8; 16] =
    [15, 0, 7, 11, 13, 14, 3, 5, 10, 12, 1, 2, 4, 8, 6, 9];

/// The inter column of Table 9-4 for `ChromaArrayType` 0 (and 3).
pub(crate) const GOLOMB_TO_INTER_CBP_GRAY: [u8; 16] =
    [0, 1, 2, 4, 8, 3, 5, 10, 12, 15, 7, 11, 13, 14, 6, 9];

/// `alpha'` of Table 8-16, indexed by `indexA`.
pub(crate) const ALPHA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20,
    22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226,
    255, 255,
];

/// `beta'` of Table 8-16, indexed by `indexB`.
pub(crate) const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
];

/// `tC0'` of Table 8-17 for bS = 1, 2, 3, indexed by `indexA`.
pub(crate) const TC0: [[u8; 3]; 52] = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 1, 1],
    [0, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 2],
    [1, 1, 2],
    [1, 1, 2],
    [1, 1, 2],
    [1, 2, 3],
    [1, 2, 3],
    [2, 2, 3],
    [2, 2, 4],
    [2, 3, 4],
    [2, 3, 4],
    [3, 3, 5],
    [3, 4, 6],
    [3, 4, 6],
    [4, 5, 7],
    [4, 5, 8],
    [4, 6, 9],
    [5, 7, 10],
    [6, 8, 11],
    [6, 8, 13],
    [7, 10, 14],
    [8, 11, 16],
    [9, 12, 18],
    [10, 13, 20],
    [11, 15, 23],
    [13, 17, 25],
];
