//! Intra prediction (clause 8.3). Every function predicts into the plane in
//! place from the already reconstructed, not yet deblocked, neighbors.

/// Which neighboring samples a block may predict from.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Neighbors {
    pub(crate) left: bool,
    /// The lower half of the left column, which only chroma DC prediction
    /// reads separately (an MBAFF frame can have only one half).
    pub(crate) left_lower: bool,
    pub(crate) top: bool,
    pub(crate) top_right: bool,
    pub(crate) top_left: bool,
}

#[inline]
fn clip(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// Gathers the edge samples of an `n`x`n` block at (x, y): `top[k + 1]` is
/// p[k, -1] for k in -1..2n, `left[k + 1]` is p[-1, k] for k in -1..n.
/// Unavailable top-right samples are replaced by p[n - 1, -1].
fn gather(
    plane: &[u8],
    stride: usize,
    x: usize,
    y: usize,
    n: usize,
    avail: Neighbors,
    top: &mut [i32; 17],
    left: &mut [i32; 9],
) {
    if avail.top {
        let row = (y - 1) * stride + x;
        for k in 0..n {
            top[k + 1] = i32::from(plane[row + k]);
        }
        for k in n..2 * n {
            top[k + 1] = if avail.top_right {
                i32::from(plane[row + k])
            } else {
                top[n]
            };
        }
    }
    if avail.left {
        for k in 0..n {
            left[k + 1] = i32::from(plane[(y + k) * stride + x - 1]);
        }
    }
    if avail.top_left {
        let corner = i32::from(plane[(y - 1) * stride + x - 1]);
        top[0] = corner;
        left[0] = corner;
    }
}

/// The nine directional modes shared by Intra_4x4 and Intra_8x8, on edge
/// arrays (already filtered for 8x8).
fn directional(
    mode: u8,
    n: usize,
    top: &[i32; 17],
    left: &[i32; 9],
    out: &mut [[u8; 8]; 8],
    avail: Neighbors,
) {
    let t = |k: isize| top[(k + 1) as usize];
    let l = |k: isize| left[(k + 1) as usize];
    let n_i = n as isize;
    for y in 0..n_i {
        for x in 0..n_i {
            let value = match mode {
                0 => t(x),
                1 => l(y),
                2 => {
                    let sum_top: i32 = (0..n_i).map(t).sum();
                    let sum_left: i32 = (0..n_i).map(l).sum();
                    let shift = n.trailing_zeros() as i32;
                    match (avail.top, avail.left) {
                        (true, true) => (sum_top + sum_left + n as i32) >> (shift + 1),
                        (false, true) => (sum_left + (n as i32 >> 1)) >> shift,
                        (true, false) => (sum_top + (n as i32 >> 1)) >> shift,
                        (false, false) => 128,
                    }
                }
                3 => {
                    if x == n_i - 1 && y == n_i - 1 {
                        (t(2 * n_i - 2) + 3 * t(2 * n_i - 1) + 2) >> 2
                    } else {
                        (t(x + y) + 2 * t(x + y + 1) + t(x + y + 2) + 2) >> 2
                    }
                }
                4 => {
                    if x > y {
                        (t(x - y - 2) + 2 * t(x - y - 1) + t(x - y) + 2) >> 2
                    } else if x < y {
                        (l(y - x - 2) + 2 * l(y - x - 1) + l(y - x) + 2) >> 2
                    } else {
                        (t(0) + 2 * t(-1) + l(0) + 2) >> 2
                    }
                }
                5 => {
                    let z = 2 * x - y;
                    if z >= 0 && z % 2 == 0 {
                        (t(x - (y >> 1) - 1) + t(x - (y >> 1)) + 1) >> 1
                    } else if z >= 0 {
                        (t(x - (y >> 1) - 2) + 2 * t(x - (y >> 1) - 1) + t(x - (y >> 1)) + 2) >> 2
                    } else if z == -1 {
                        (l(0) + 2 * l(-1) + t(0) + 2) >> 2
                    } else {
                        (l(y - 2 * x - 1) + 2 * l(y - 2 * x - 2) + l(y - 2 * x - 3) + 2) >> 2
                    }
                }
                6 => {
                    let z = 2 * y - x;
                    if z >= 0 && z % 2 == 0 {
                        (l(y - (x >> 1) - 1) + l(y - (x >> 1)) + 1) >> 1
                    } else if z >= 0 {
                        (l(y - (x >> 1) - 2) + 2 * l(y - (x >> 1) - 1) + l(y - (x >> 1)) + 2) >> 2
                    } else if z == -1 {
                        (l(0) + 2 * l(-1) + t(0) + 2) >> 2
                    } else {
                        (t(x - 2 * y - 1) + 2 * t(x - 2 * y - 2) + t(x - 2 * y - 3) + 2) >> 2
                    }
                }
                7 => {
                    if y % 2 == 0 {
                        (t(x + (y >> 1)) + t(x + (y >> 1) + 1) + 1) >> 1
                    } else {
                        (t(x + (y >> 1)) + 2 * t(x + (y >> 1) + 1) + t(x + (y >> 1) + 2) + 2) >> 2
                    }
                }
                _ => {
                    let z = x + 2 * y;
                    let limit = 2 * n_i - 3;
                    if z < limit && z % 2 == 0 {
                        (l(y + (x >> 1)) + l(y + (x >> 1) + 1) + 1) >> 1
                    } else if z < limit {
                        (l(y + (x >> 1)) + 2 * l(y + (x >> 1) + 1) + l(y + (x >> 1) + 2) + 2) >> 2
                    } else if z == limit {
                        (l(n_i - 2) + 3 * l(n_i - 1) + 2) >> 2
                    } else {
                        l(n_i - 1)
                    }
                }
            };
            out[y as usize][x as usize] = clip(value);
        }
    }
}

fn store(plane: &mut [u8], stride: usize, x: usize, y: usize, n: usize, out: &[[u8; 8]; 8]) {
    for (row, values) in out.iter().enumerate().take(n) {
        let start = (y + row) * stride + x;
        plane[start..start + n].copy_from_slice(&values[..n]);
    }
}

/// Intra_4x4 prediction of the block at (x, y).
pub(crate) fn predict4x4(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    mode: u8,
    avail: Neighbors,
) {
    let mut top = [128i32; 17];
    let mut left = [128i32; 9];
    gather(plane, stride, x, y, 4, avail, &mut top, &mut left);
    let mut out = [[0u8; 8]; 8];
    directional(mode, 4, &top, &left, &mut out, avail);
    store(plane, stride, x, y, 4, &out);
}

/// Intra_8x8 prediction of the block at (x, y), with the reference sample
/// filtering of 8.3.2.2.1.
pub(crate) fn predict8x8(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    mode: u8,
    avail: Neighbors,
) {
    let mut top = [128i32; 17];
    let mut left = [128i32; 9];
    gather(plane, stride, x, y, 8, avail, &mut top, &mut left);
    let mut ft = top;
    let mut fl = left;
    if avail.top {
        ft[1] = if avail.top_left {
            (top[0] + 2 * top[1] + top[2] + 2) >> 2
        } else {
            (3 * top[1] + top[2] + 2) >> 2
        };
        for k in 1..15 {
            ft[k + 1] = (top[k] + 2 * top[k + 1] + top[k + 2] + 2) >> 2;
        }
        ft[16] = (top[15] + 3 * top[16] + 2) >> 2;
    }
    if avail.top_left {
        let corner = match (avail.top, avail.left) {
            (true, true) => (top[1] + 2 * top[0] + left[1] + 2) >> 2,
            (true, false) => (3 * top[0] + top[1] + 2) >> 2,
            (false, true) => (3 * top[0] + left[1] + 2) >> 2,
            (false, false) => top[0],
        };
        ft[0] = corner;
        fl[0] = corner;
    }
    if avail.left {
        fl[1] = if avail.top_left {
            (left[0] + 2 * left[1] + left[2] + 2) >> 2
        } else {
            (3 * left[1] + left[2] + 2) >> 2
        };
        for k in 1..7 {
            fl[k + 1] = (left[k] + 2 * left[k + 1] + left[k + 2] + 2) >> 2;
        }
        fl[8] = (left[7] + 3 * left[8] + 2) >> 2;
    }
    let mut out = [[0u8; 8]; 8];
    directional(mode, 8, &ft, &fl, &mut out, avail);
    store(plane, stride, x, y, 8, &out);
}

/// Intra plane prediction (sections 8.3.3.4 and 8.3.4.4) of an `N`x`N` block
/// from its top row, left column and top-left corner sample. `scale` weighs
/// the gradients: 5 for 16x16 luma, 34 for 4:2:0 chroma.
#[inline(always)]
fn plane_prediction<const N: usize>(
    top: &[i32; N],
    left: &[i32; N],
    corner: i32,
    scale: i32,
    block: &mut [[u8; N]; N],
) {
    let half = N as isize / 2;
    let edge = |samples: &[i32; N], k: isize| if k < 0 { corner } else { samples[k as usize] };
    let gradient = |samples: &[i32; N]| {
        (0..half)
            .map(|k| (k as i32 + 1) * (edge(samples, half + k) - edge(samples, half - 2 - k)))
            .sum::<i32>()
    };
    let a = 16 * (left[N - 1] + top[N - 1]);
    let b = (scale * gradient(top) + 32) >> 6;
    let c = (scale * gradient(left) + 32) >> 6;
    let center = half as i32 - 1;
    for (row, values) in block.iter_mut().enumerate() {
        for (col, value) in values.iter_mut().enumerate() {
            *value = clip((a + b * (col as i32 - center) + c * (row as i32 - center) + 16) >> 5);
        }
    }
}

/// Intra_16x16 prediction of the macroblock at (x, y).
pub(crate) fn predict16x16(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    mode: u8,
    avail: Neighbors,
) {
    let top: [i32; 16] = std::array::from_fn(|k| {
        if avail.top {
            i32::from(plane[(y - 1) * stride + x + k])
        } else {
            0
        }
    });
    let left: [i32; 16] = std::array::from_fn(|k| {
        if avail.left {
            i32::from(plane[(y + k) * stride + x - 1])
        } else {
            0
        }
    });
    let mut block = [[0u8; 16]; 16];
    match mode {
        0 => {
            for row in &mut block {
                for (k, value) in row.iter_mut().enumerate() {
                    *value = top[k] as u8;
                }
            }
        }
        1 => {
            for (k, row) in block.iter_mut().enumerate() {
                row.fill(left[k] as u8);
            }
        }
        2 => {
            let sum_top: i32 = top.iter().sum();
            let sum_left: i32 = left.iter().sum();
            let dc = match (avail.top, avail.left) {
                (true, true) => (sum_top + sum_left + 16) >> 5,
                (false, true) => (sum_left + 8) >> 4,
                (true, false) => (sum_top + 8) >> 4,
                (false, false) => 128,
            };
            for row in &mut block {
                row.fill(dc as u8);
            }
        }
        _ => {
            let corner = i32::from(plane[(y - 1) * stride + x - 1]);
            plane_prediction(&top, &left, corner, 5, &mut block);
        }
    }
    for (row, values) in block.iter().enumerate() {
        let start = (y + row) * stride + x;
        plane[start..start + 16].copy_from_slice(values);
    }
}

/// 4:2:0 chroma intra prediction of the 8x8 block at (x, y).
pub(crate) fn predict_chroma(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    mode: u8,
    avail: Neighbors,
) {
    let top: [i32; 8] = std::array::from_fn(|k| {
        if avail.top {
            i32::from(plane[(y - 1) * stride + x + k])
        } else {
            0
        }
    });
    let left: [i32; 8] = std::array::from_fn(|k| {
        if (k < 4 && avail.left) || (k >= 4 && avail.left_lower) {
            i32::from(plane[(y + k) * stride + x - 1])
        } else {
            0
        }
    });
    let mut block = [[0u8; 8]; 8];
    match mode {
        0 => {
            for by in 0..2 {
                for bx in 0..2 {
                    let sum_top: i32 = top[bx * 4..bx * 4 + 4].iter().sum();
                    let sum_left: i32 = left[by * 4..by * 4 + 4].iter().sum();
                    let both = (sum_top + sum_left + 4) >> 3;
                    let only_top = (sum_top + 2) >> 2;
                    let only_left = (sum_left + 2) >> 2;
                    let left_avail = if by == 0 {
                        avail.left
                    } else {
                        avail.left_lower
                    };
                    let avail = Neighbors {
                        left: left_avail,
                        ..avail
                    };
                    let dc = match (bx, by) {
                        (0, 0) | (1, 1) => match (avail.top, avail.left) {
                            (true, true) => both,
                            (false, true) => only_left,
                            (true, false) => only_top,
                            (false, false) => 128,
                        },
                        (1, 0) => {
                            if avail.top {
                                only_top
                            } else if avail.left {
                                only_left
                            } else {
                                128
                            }
                        }
                        _ => {
                            if avail.left {
                                only_left
                            } else if avail.top {
                                only_top
                            } else {
                                128
                            }
                        }
                    };
                    for row in &mut block[by * 4..by * 4 + 4] {
                        row[bx * 4..bx * 4 + 4].fill(dc as u8);
                    }
                }
            }
        }
        1 => {
            for (k, row) in block.iter_mut().enumerate() {
                row.fill(left[k] as u8);
            }
        }
        2 => {
            for row in &mut block {
                for (k, value) in row.iter_mut().enumerate() {
                    *value = top[k] as u8;
                }
            }
        }
        _ => {
            let corner = i32::from(plane[(y - 1) * stride + x - 1]);
            plane_prediction(&top, &left, corner, 34, &mut block);
        }
    }
    for (row, values) in block.iter().enumerate() {
        let start = (y + row) * stride + x;
        plane[start..start + 8].copy_from_slice(values);
    }
}
