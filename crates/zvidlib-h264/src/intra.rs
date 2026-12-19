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

use crate::picture::Pixel;

/// `Clip1` of a sample at `depth` bits.
#[inline]
fn clip<T: Pixel>(value: i32, depth: u32) -> T {
    T::clip(value, depth)
}

/// The mid-gray value predictions fall back to without neighbors.
#[inline]
fn mid(depth: u32) -> i32 {
    1 << (depth - 1)
}

/// Gathers the edge samples of an `n`x`n` block at (x, y): `top[k + 1]` is
/// p[k, -1] for k in -1..2n, `left[k + 1]` is p[-1, k] for k in -1..n.
/// Unavailable top-right samples are replaced by p[n - 1, -1].
fn gather<T: Pixel>(
    plane: &[T],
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
            top[k + 1] = plane[row + k].get();
        }
        for k in n..2 * n {
            top[k + 1] = if avail.top_right {
                plane[row + k].get()
            } else {
                top[n]
            };
        }
    }
    if avail.left {
        for k in 0..n {
            left[k + 1] = plane[(y + k) * stride + x - 1].get();
        }
    }
    if avail.top_left {
        let corner = plane[(y - 1) * stride + x - 1].get();
        top[0] = corner;
        left[0] = corner;
    }
}

/// The nine directional modes shared by Intra_4x4 and Intra_8x8, on edge
/// arrays (already filtered for 8x8).
fn directional<T: Pixel>(
    mode: u8,
    n: usize,
    top: &[i32; 17],
    left: &[i32; 9],
    out: &mut [[T; 8]; 8],
    avail: Neighbors,
    depth: u32,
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
                        (false, false) => mid(depth),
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
            out[y as usize][x as usize] = clip(value, depth);
        }
    }
}

fn store<T: Pixel>(
    plane: &mut [T],
    stride: usize,
    x: usize,
    y: usize,
    n: usize,
    out: &[[T; 8]; 8],
) {
    for (row, values) in out.iter().enumerate().take(n) {
        let start = (y + row) * stride + x;
        plane[start..start + n].copy_from_slice(&values[..n]);
    }
}

/// Intra_4x4 prediction of the block at (x, y).
pub(crate) fn predict4x4<T: Pixel>(
    plane: &mut [T],
    stride: usize,
    x: usize,
    y: usize,
    mode: u8,
    avail: Neighbors,
    depth: u32,
) {
    let mut top = [mid(depth); 17];
    let mut left = [mid(depth); 9];
    gather(plane, stride, x, y, 4, avail, &mut top, &mut left);
    let mut out = [[T::default(); 8]; 8];
    directional(mode, 4, &top, &left, &mut out, avail, depth);
    store(plane, stride, x, y, 4, &out);
}

/// Intra_8x8 prediction of the block at (x, y), with the reference sample
/// filtering of 8.3.2.2.1.
pub(crate) fn predict8x8<T: Pixel>(
    plane: &mut [T],
    stride: usize,
    x: usize,
    y: usize,
    mode: u8,
    avail: Neighbors,
    depth: u32,
) {
    let mut top = [mid(depth); 17];
    let mut left = [mid(depth); 9];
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
    let mut out = [[T::default(); 8]; 8];
    directional(mode, 8, &ft, &fl, &mut out, avail, depth);
    store(plane, stride, x, y, 8, &out);
}

/// Intra plane prediction (sections 8.3.3.4 and 8.3.4.4) of an `N`x`N` block
/// from its top row, left column and top-left corner sample. `scale` weighs
/// the gradients: 5 for 16x16 luma.
#[inline(always)]
fn plane_prediction<const N: usize, T: Pixel>(
    top: &[i32; N],
    left: &[i32; N],
    corner: i32,
    scale: i32,
    block: &mut [[T; N]; N],
    depth: u32,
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
            *value = clip(
                (a + b * (col as i32 - center) + c * (row as i32 - center) + 16) >> 5,
                depth,
            );
        }
    }
}

/// Intra_16x16 prediction of the macroblock at (x, y).
pub(crate) fn predict16x16<T: Pixel>(
    plane: &mut [T],
    stride: usize,
    x: usize,
    y: usize,
    mode: u8,
    avail: Neighbors,
    depth: u32,
) {
    let top: [i32; 16] = std::array::from_fn(|k| {
        if avail.top {
            plane[(y - 1) * stride + x + k].get()
        } else {
            0
        }
    });
    let left: [i32; 16] = std::array::from_fn(|k| {
        if avail.left {
            plane[(y + k) * stride + x - 1].get()
        } else {
            0
        }
    });
    let mut block = [[T::default(); 16]; 16];
    match mode {
        0 => {
            for row in &mut block {
                for (k, value) in row.iter_mut().enumerate() {
                    *value = T::from_clipped(top[k]);
                }
            }
        }
        1 => {
            for (k, row) in block.iter_mut().enumerate() {
                row.fill(T::from_clipped(left[k]));
            }
        }
        2 => {
            let sum_top: i32 = top.iter().sum();
            let sum_left: i32 = left.iter().sum();
            let dc = match (avail.top, avail.left) {
                (true, true) => (sum_top + sum_left + 16) >> 5,
                (false, true) => (sum_left + 8) >> 4,
                (true, false) => (sum_top + 8) >> 4,
                (false, false) => mid(depth),
            };
            for row in &mut block {
                row.fill(T::from_clipped(dc));
            }
        }
        _ => {
            let corner = plane[(y - 1) * stride + x - 1].get();
            plane_prediction(&top, &left, corner, 5, &mut block, depth);
        }
    }
    for (row, values) in block.iter().enumerate() {
        let start = (y + row) * stride + x;
        plane[start..start + 16].copy_from_slice(values);
    }
}

/// Chroma intra prediction (8.3.4) of the 8-wide block at (x, y), `height`
/// 8 (4:2:0) or 16 (4:2:2) rows high. `avail.left` covers the upper half of
/// the left column and `avail.left_lower` the lower half.
pub(crate) fn predict_chroma<T: Pixel>(
    plane: &mut [T],
    stride: usize,
    x: usize,
    y: usize,
    height: usize,
    mode: u8,
    avail: Neighbors,
    depth: u32,
) {
    let half = height / 2;
    let top: [i32; 8] = std::array::from_fn(|k| {
        if avail.top {
            plane[(y - 1) * stride + x + k].get()
        } else {
            0
        }
    });
    let mut left = [0i32; 16];
    for (k, value) in left.iter_mut().enumerate().take(height) {
        if (k < half && avail.left) || (k >= half && avail.left_lower) {
            *value = plane[(y + k) * stride + x - 1].get();
        }
    }
    let mut block = [[T::default(); 8]; 16];
    match mode {
        0 => {
            for by in 0..height / 4 {
                for bx in 0..2 {
                    let sum_top: i32 = top[bx * 4..bx * 4 + 4].iter().sum();
                    let sum_left: i32 = left[by * 4..by * 4 + 4].iter().sum();
                    let both = (sum_top + sum_left + 4) >> 3;
                    let only_top = (sum_top + 2) >> 2;
                    let only_left = (sum_left + 2) >> 2;
                    let left_avail = if by * 4 < half {
                        avail.left
                    } else {
                        avail.left_lower
                    };
                    let dc = match (bx, by) {
                        // (xO, yO) equal to (0, 0), or both positive.
                        (0, 0) | (1, 1..) => match (avail.top, left_avail) {
                            (true, true) => both,
                            (false, true) => only_left,
                            (true, false) => only_top,
                            (false, false) => mid(depth),
                        },
                        (1, 0) => {
                            if avail.top {
                                only_top
                            } else if left_avail {
                                only_left
                            } else {
                                mid(depth)
                            }
                        }
                        _ => {
                            if left_avail {
                                only_left
                            } else if avail.top {
                                only_top
                            } else {
                                mid(depth)
                            }
                        }
                    };
                    for row in &mut block[by * 4..by * 4 + 4] {
                        row[bx * 4..bx * 4 + 4].fill(T::from_clipped(dc));
                    }
                }
            }
        }
        1 => {
            for (k, row) in block.iter_mut().enumerate().take(height) {
                row.fill(T::from_clipped(left[k]));
            }
        }
        2 => {
            for row in block.iter_mut().take(height) {
                for (k, value) in row.iter_mut().enumerate() {
                    *value = T::from_clipped(top[k]);
                }
            }
        }
        _ => {
            // Plane prediction: xCF is 0, and yCF is 4 for 4:2:2.
            let corner = plane[(y - 1) * stride + x - 1].get();
            let edge = |samples: &[i32], k: isize| if k < 0 { corner } else { samples[k as usize] };
            let gradient = |samples: &[i32], half: isize| {
                (0..half)
                    .map(|k| {
                        (k as i32 + 1) * (edge(samples, half + k) - edge(samples, half - 2 - k))
                    })
                    .sum::<i32>()
            };
            let a = 16 * (left[height - 1] + top[7]);
            let b = (34 * gradient(&top, 4) + 32) >> 6;
            let scale_c = if height == 8 { 34 } else { 5 };
            let c = (scale_c * gradient(&left, half as isize) + 32) >> 6;
            let center = half as i32 - 1;
            for (row, values) in block.iter_mut().enumerate().take(height) {
                for (col, value) in values.iter_mut().enumerate() {
                    *value = clip(
                        (a + b * (col as i32 - 3) + c * (row as i32 - center) + 16) >> 5,
                        depth,
                    );
                }
            }
        }
    }
    for (row, values) in block.iter().enumerate().take(height) {
        let start = (y + row) * stride + x;
        plane[start..start + 8].copy_from_slice(values);
    }
}
