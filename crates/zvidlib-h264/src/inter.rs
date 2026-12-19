//! Fractional sample interpolation (clause 8.4.2.2) and weighted sample
//! prediction (clause 8.4.2.3).

use crate::picture::Pixel;

/// A reference plane: a frame plane, or one field of it (every other line
/// from `offset`, with twice the frame's stride).
#[derive(Clone, Copy)]
pub(crate) struct RefPlane<'a, T> {
    pub(crate) samples: &'a [T],
    pub(crate) offset: usize,
    pub(crate) stride: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// The sample bit depth.
    pub(crate) depth: u32,
}

impl<T: Pixel> RefPlane<'_, T> {
    #[inline]
    fn index(&self, x: usize, y: usize) -> usize {
        self.offset + y * self.stride + x
    }

    #[inline]
    fn at(&self, x: isize, y: isize) -> i32 {
        let x = x.clamp(0, self.width as isize - 1) as usize;
        let y = y.clamp(0, self.height as isize - 1) as usize;
        self.samples[self.index(x, y)].get()
    }
}

/// `Clip1` of a sample at `depth` bits.
#[inline]
fn clip(value: i32, depth: u32) -> i32 {
    value.clamp(0, (1 << depth) - 1)
}

#[inline]
fn tap(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

/// Predicts a `w`x`h` luma block whose top-left full-sample position is
/// (`x`, `y`) displaced by `mv` (quarter samples), into `out` (stride 16).
pub(crate) fn luma<T: Pixel>(
    plane: RefPlane<'_, T>,
    x: isize,
    y: isize,
    mv: [i32; 2],
    w: usize,
    h: usize,
    out: &mut [i32; 256],
) {
    let x_int = x + (mv[0] >> 2) as isize;
    let y_int = y + (mv[1] >> 2) as isize;
    let x_frac = mv[0] & 3;
    let y_frac = mv[1] & 3;
    // A window of the reference with 2 samples before and 3 after the block
    // in each direction, edge-extended.
    const PAD: usize = 21;
    let mut win = [0i32; PAD * PAD];
    let ww = w + 5;
    let wh = h + 5;
    let inside = x_int >= 2
        && y_int >= 2
        && x_int + w as isize + 3 <= plane.width as isize
        && y_int + h as isize + 3 <= plane.height as isize;
    for r in 0..wh {
        let sy = y_int + r as isize - 2;
        if inside {
            let base = plane.index((x_int - 2) as usize, sy as usize);
            for c in 0..ww {
                win[r * PAD + c] = plane.samples[base + c].get();
            }
        } else {
            for c in 0..ww {
                win[r * PAD + c] = plane.at(x_int + c as isize - 2, sy);
            }
        }
    }
    let depth = plane.depth;
    let g = |r: usize, c: usize| win[(r + 2) * PAD + c + 2];
    // Unclipped horizontal half-sample value b1 at row r (relative, may be
    // -2..h+3) between columns c and c+1.
    let b1 = |r: isize, c: usize| {
        let row = ((r + 2) as usize) * PAD + c;
        tap(
            win[row],
            win[row + 1],
            win[row + 2],
            win[row + 3],
            win[row + 4],
            win[row + 5],
        )
    };
    // Unclipped vertical half-sample value h1 at column c (relative, may be
    // -2..w+3) between rows r and r+1.
    let h1 = |r: usize, c: isize| {
        let col = (c + 2) as usize;
        tap(
            win[r * PAD + col],
            win[(r + 1) * PAD + col],
            win[(r + 2) * PAD + col],
            win[(r + 3) * PAD + col],
            win[(r + 4) * PAD + col],
            win[(r + 5) * PAD + col],
        )
    };
    let b = |r: usize, c: usize| clip((b1(r as isize, c) + 16) >> 5, depth);
    let hh = |r: usize, c: usize| clip((h1(r, c as isize) + 16) >> 5, depth);
    let j = |r: usize, c: usize| {
        let j1 = tap(
            b1(r as isize - 2, c),
            b1(r as isize - 1, c),
            b1(r as isize, c),
            b1(r as isize + 1, c),
            b1(r as isize + 2, c),
            b1(r as isize + 3, c),
        );
        clip((j1 + 512) >> 10, depth)
    };
    for r in 0..h {
        for c in 0..w {
            let value = match (x_frac, y_frac) {
                (0, 0) => g(r, c),
                (0, 1) => (g(r, c) + hh(r, c) + 1) >> 1,
                (0, 2) => hh(r, c),
                (0, 3) => (g(r + 1, c) + hh(r, c) + 1) >> 1,
                (1, 0) => (g(r, c) + b(r, c) + 1) >> 1,
                (2, 0) => b(r, c),
                (3, 0) => (g(r, c + 1) + b(r, c) + 1) >> 1,
                (1, 1) => (b(r, c) + hh(r, c) + 1) >> 1,
                (3, 1) => (b(r, c) + hh(r, c + 1) + 1) >> 1,
                (1, 3) => (b(r + 1, c) + hh(r, c) + 1) >> 1,
                (3, 3) => (b(r + 1, c) + hh(r, c + 1) + 1) >> 1,
                (2, 2) => j(r, c),
                (2, 1) => (b(r, c) + j(r, c) + 1) >> 1,
                (2, 3) => (b(r + 1, c) + j(r, c) + 1) >> 1,
                (1, 2) => (hh(r, c) + j(r, c) + 1) >> 1,
                _ => (hh(r, c + 1) + j(r, c) + 1) >> 1,
            };
            out[r * 16 + c] = value;
        }
    }
}

/// Predicts a `w`x`h` 4:2:0 chroma block at chroma position (`x`, `y`)
/// displaced by the luma `mv` (eighth chroma samples), into `out` (stride 8).
pub(crate) fn chroma<T: Pixel>(
    plane: RefPlane<'_, T>,
    x: isize,
    y: isize,
    mv: [i32; 2],
    w: usize,
    h: usize,
    out: &mut [i32; 64],
) {
    let x_int = x + (mv[0] >> 3) as isize;
    let y_int = y + (mv[1] >> 3) as isize;
    let xf = mv[0] & 7;
    let yf = mv[1] & 7;
    let inside = x_int >= 0
        && y_int >= 0
        && x_int + (w as isize) < plane.width as isize
        && y_int + (h as isize) < plane.height as isize;
    for r in 0..h {
        for c in 0..w {
            let (px, py) = (x_int + c as isize, y_int + r as isize);
            let (a, b, cc, d) = if inside {
                let i = plane.index(px as usize, py as usize);
                (
                    plane.samples[i].get(),
                    plane.samples[i + 1].get(),
                    plane.samples[i + plane.stride].get(),
                    plane.samples[i + plane.stride + 1].get(),
                )
            } else {
                (
                    plane.at(px, py),
                    plane.at(px + 1, py),
                    plane.at(px, py + 1),
                    plane.at(px + 1, py + 1),
                )
            };
            out[r * 8 + c] = ((8 - xf) * (8 - yf) * a
                + xf * (8 - yf) * b
                + (8 - xf) * yf * cc
                + xf * yf * d
                + 32)
                >> 6;
        }
    }
}

/// How the predictions of one partition combine.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Weighting {
    /// Default prediction: one list as is, two averaged.
    Default,
    /// Explicit or implicit weights: `log_wd`, then (weight, offset) for
    /// each list used.
    Weighted {
        log_wd: u32,
        w: [i32; 2],
        o: [i32; 2],
    },
}

/// Combines one or two predictions into final samples (8.4.2.3).
pub(crate) fn combine<T: Pixel>(
    p0: Option<&[i32]>,
    p1: Option<&[i32]>,
    weighting: Weighting,
    w: usize,
    h: usize,
    stride: usize,
    dst: &mut [T],
    dst_stride: usize,
    depth: u32,
) {
    for r in 0..h {
        for c in 0..w {
            let i = r * stride + c;
            let value = match (p0, p1, weighting) {
                (Some(a), Some(b), Weighting::Default) => (a[i] + b[i] + 1) >> 1,
                (Some(a), None, Weighting::Default) | (None, Some(a), Weighting::Default) => a[i],
                (Some(a), Some(b), Weighting::Weighted { log_wd, w, o }) => {
                    ((a[i] * w[0] + b[i] * w[1] + (1 << log_wd)) >> (log_wd + 1))
                        + ((o[0] + o[1] + 1) >> 1)
                }
                (Some(a), None, Weighting::Weighted { log_wd, w, o }) => {
                    single(a[i], log_wd, w[0], o[0])
                }
                (None, Some(b), Weighting::Weighted { log_wd, w, o }) => {
                    single(b[i], log_wd, w[1], o[1])
                }
                (None, None, _) => 0,
            };
            dst[r * dst_stride + c] = T::from_clipped(clip(value, depth));
        }
    }
}

#[inline]
fn single(p: i32, log_wd: u32, w: i32, o: i32) -> i32 {
    if log_wd >= 1 {
        ((p * w + (1 << (log_wd - 1))) >> log_wd) + o
    } else {
        p * w + o
    }
}
