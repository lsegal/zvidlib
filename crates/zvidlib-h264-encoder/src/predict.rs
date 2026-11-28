//! Intra prediction (H.264 sections 8.3.3 and 8.3.4) and inter prediction
//! sample interpolation (section 8.4.2.2), exactly as a decoder forms them.

/// One 8-bit sample plane.
#[derive(Clone, Debug)]
pub(crate) struct Plane {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) data: Vec<u8>,
}

impl Plane {
    pub(crate) fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0; width * height],
        }
    }

    #[inline]
    pub(crate) fn at(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.width + x]
    }

    /// The sample at `(x, y)`, with coordinates outside the plane clamped to
    /// its edge, as reference sample fetching does (equations 8-228, 8-229).
    #[inline]
    pub(crate) fn clamped(&self, x: isize, y: isize) -> u8 {
        let x = x.clamp(0, self.width as isize - 1) as usize;
        let y = y.clamp(0, self.height as isize - 1) as usize;
        self.data[y * self.width + x]
    }
}

#[inline]
fn clip(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// The neighboring samples a block is intra predicted from.
pub(crate) struct Neighbors<const N: usize> {
    pub(crate) top: Option<[u8; N]>,
    pub(crate) left: Option<[u8; N]>,
    pub(crate) top_left: Option<u8>,
}

impl<const N: usize> Neighbors<N> {
    /// The neighbors of the `N`x`N` block at `(x, y)` of `plane`, with the
    /// picture's top and left edges unavailable.
    pub(crate) fn gather(plane: &Plane, x: usize, y: usize) -> Self {
        let top = (y > 0).then(|| std::array::from_fn(|i| plane.at(x + i, y - 1)));
        let left = (x > 0).then(|| std::array::from_fn(|i| plane.at(x - 1, y + i)));
        let top_left = (x > 0 && y > 0).then(|| plane.at(x - 1, y - 1));
        Self {
            top,
            left,
            top_left,
        }
    }
}

/// `Intra16x16PredMode`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Intra16Mode {
    Vertical = 0,
    Horizontal = 1,
    Dc = 2,
    Plane = 3,
}

impl Intra16Mode {
    pub(crate) const ALL: [Self; 4] = [Self::Vertical, Self::Horizontal, Self::Dc, Self::Plane];

    pub(crate) fn available(self, n: &Neighbors<16>) -> bool {
        match self {
            Self::Vertical => n.top.is_some(),
            Self::Horizontal => n.left.is_some(),
            Self::Dc => true,
            Self::Plane => n.top.is_some() && n.left.is_some() && n.top_left.is_some(),
        }
    }
}

/// Forms the 16x16 luma prediction for `mode`, which must be available.
pub(crate) fn intra16(mode: Intra16Mode, n: &Neighbors<16>, out: &mut [u8; 256]) {
    match mode {
        Intra16Mode::Vertical => {
            let top = n.top.expect("vertical prediction needs the top row");
            for row in out.chunks_exact_mut(16) {
                row.copy_from_slice(&top);
            }
        }
        Intra16Mode::Horizontal => {
            let left = n.left.expect("horizontal prediction needs the left column");
            for (row, &value) in out.chunks_exact_mut(16).zip(&left) {
                row.fill(value);
            }
        }
        Intra16Mode::Dc => {
            let sum = |samples: &[u8; 16]| samples.iter().map(|&s| u32::from(s)).sum::<u32>();
            let value = match (&n.top, &n.left) {
                (Some(top), Some(left)) => (sum(top) + sum(left) + 16) >> 5,
                (None, Some(left)) => (sum(left) + 8) >> 4,
                (Some(top), None) => (sum(top) + 8) >> 4,
                (None, None) => 128,
            };
            out.fill(value as u8);
        }
        Intra16Mode::Plane => {
            let top = n.top.expect("plane prediction needs the top row");
            let left = n.left.expect("plane prediction needs the left column");
            let corner = i32::from(n.top_left.expect("plane prediction needs the corner"));
            let t = |i: i32| if i < 0 { corner } else { i32::from(top[i as usize]) };
            let l = |i: i32| if i < 0 { corner } else { i32::from(left[i as usize]) };
            let mut h = 0;
            let mut v = 0;
            for k in 0..8 {
                h += (k + 1) * (t(8 + k) - t(6 - k));
                v += (k + 1) * (l(8 + k) - l(6 - k));
            }
            let a = 16 * (l(15) + t(15));
            let b = (5 * h + 32) >> 6;
            let c = (5 * v + 32) >> 6;
            for y in 0..16 {
                for x in 0..16 {
                    out[y * 16 + x] = clip((a + b * (x as i32 - 7) + c * (y as i32 - 7) + 16) >> 5);
                }
            }
        }
    }
}

/// `intra_chroma_pred_mode`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ChromaMode {
    Dc = 0,
    Horizontal = 1,
    Vertical = 2,
    Plane = 3,
}

impl ChromaMode {
    pub(crate) const ALL: [Self; 4] = [Self::Dc, Self::Horizontal, Self::Vertical, Self::Plane];

    pub(crate) fn available(self, n: &Neighbors<8>) -> bool {
        match self {
            Self::Dc => true,
            Self::Horizontal => n.left.is_some(),
            Self::Vertical => n.top.is_some(),
            Self::Plane => n.top.is_some() && n.left.is_some() && n.top_left.is_some(),
        }
    }
}

/// Forms one 8x8 4:2:0 chroma prediction for `mode`, which must be available.
pub(crate) fn intra_chroma(mode: ChromaMode, n: &Neighbors<8>, out: &mut [u8; 64]) {
    match mode {
        ChromaMode::Dc => {
            let sum = |samples: &[u8; 8], from: usize| {
                samples[from..from + 4]
                    .iter()
                    .map(|&s| u32::from(s))
                    .sum::<u32>()
            };
            for by in 0..2 {
                for bx in 0..2 {
                    let top = n.top.as_ref().map(|t| sum(t, bx * 4));
                    let left = n.left.as_ref().map(|l| sum(l, by * 4));
                    // The top-right block prefers its top neighbors and the
                    // bottom-left block its left ones (equations 8-138 to
                    // 8-143).
                    let value = match (bx, by, top, left) {
                        (1, 0, Some(t), _) => (t + 2) >> 2,
                        (1, 0, None, Some(l)) => (l + 2) >> 2,
                        (0, 1, _, Some(l)) => (l + 2) >> 2,
                        (0, 1, Some(t), None) => (t + 2) >> 2,
                        (_, _, Some(t), Some(l)) if bx == by => (t + l + 4) >> 3,
                        (_, _, None, Some(l)) if bx == by => (l + 2) >> 2,
                        (_, _, Some(t), None) if bx == by => (t + 2) >> 2,
                        _ => 128,
                    };
                    for y in 0..4 {
                        let start = (by * 4 + y) * 8 + bx * 4;
                        out[start..start + 4].fill(value as u8);
                    }
                }
            }
        }
        ChromaMode::Horizontal => {
            let left = n.left.expect("horizontal prediction needs the left column");
            for (row, &value) in out.chunks_exact_mut(8).zip(&left) {
                row.fill(value);
            }
        }
        ChromaMode::Vertical => {
            let top = n.top.expect("vertical prediction needs the top row");
            for row in out.chunks_exact_mut(8) {
                row.copy_from_slice(&top);
            }
        }
        ChromaMode::Plane => {
            let top = n.top.expect("plane prediction needs the top row");
            let left = n.left.expect("plane prediction needs the left column");
            let corner = i32::from(n.top_left.expect("plane prediction needs the corner"));
            let t = |i: i32| if i < 0 { corner } else { i32::from(top[i as usize]) };
            let l = |i: i32| if i < 0 { corner } else { i32::from(left[i as usize]) };
            let mut h = 0;
            let mut v = 0;
            for k in 0..4 {
                h += (k + 1) * (t(4 + k) - t(2 - k));
                v += (k + 1) * (l(4 + k) - l(2 - k));
            }
            let a = 16 * (l(7) + t(7));
            let b = (34 * h + 32) >> 6;
            let c = (34 * v + 32) >> 6;
            for y in 0..8 {
                for x in 0..8 {
                    out[y * 8 + x] = clip((a + b * (x as i32 - 3) + c * (y as i32 - 3) + 16) >> 5);
                }
            }
        }
    }
}

/// The six-tap half-sample filter `E - 5F + 20G + 20H - 5I + J`.
#[inline]
fn tap(e: i32, f: i32, g: i32, h: i32, i: i32, j: i32) -> i32 {
    e - 5 * f + 20 * g + 20 * h - 5 * i + j
}

/// Predicts the 16x16 luma block at `(x0, y0)` from `reference` displaced by
/// the quarter-sample motion vector `(mvx, mvy)` (section 8.4.2.2.1).
pub(crate) fn luma_mc(
    reference: &Plane,
    x0: usize,
    y0: usize,
    (mvx, mvy): (i32, i32),
    out: &mut [u8; 256],
) {
    let x_int = x0 as isize + (mvx >> 2) as isize;
    let y_int = y0 as isize + (mvy >> 2) as isize;
    let (x_frac, y_frac) = (mvx & 3, mvy & 3);
    if x_frac == 0 && y_frac == 0 {
        for y in 0..16 {
            for x in 0..16 {
                out[y * 16 + x] = reference.clamped(x_int + x as isize, y_int + y as isize);
            }
        }
        return;
    }
    // The block's integer samples with a margin of two before and three
    // after on each axis, which every filter tap and the neighbors the
    // quarter positions average reach.
    const SIZE: usize = 22;
    let mut window = [0i32; SIZE * SIZE];
    for wy in 0..SIZE {
        for wx in 0..SIZE {
            window[wy * SIZE + wx] = i32::from(
                reference.clamped(x_int + wx as isize - 2, y_int + wy as isize - 2),
            );
        }
    }
    let g = |x: usize, y: usize| window[(y + 2) * SIZE + x + 2];
    // Unclipped horizontal and vertical half-sample intermediates.
    let b1 = |x: usize, y: usize| {
        let row = &window[(y + 2) * SIZE + x..];
        tap(row[0], row[1], row[2], row[3], row[4], row[5])
    };
    let h1 = |x: usize, y: usize| {
        let at = |dy: usize| window[(y + dy) * SIZE + x + 2];
        tap(at(0), at(1), at(2), at(3), at(4), at(5))
    };
    let half = |value: i32| i32::from(clip((value + 16) >> 5));
    let b = |x: usize, y: usize| half(b1(x, y));
    let h = |x: usize, y: usize| half(h1(x, y));
    let j = |x: usize, y: usize| {
        // `y` is at least zero, so `y + dy - 2` is computed in the window's
        // shifted coordinates.
        let at = |dy: usize| {
            let row = &window[(y + dy) * SIZE + x..];
            tap(row[0], row[1], row[2], row[3], row[4], row[5])
        };
        let j1 = tap(at(0), at(1), at(2), at(3), at(4), at(5));
        i32::from(clip((j1 + 512) >> 10))
    };
    let avg = |p: i32, q: i32| ((p + q + 1) >> 1) as u8;
    for y in 0..16 {
        for x in 0..16 {
            out[y * 16 + x] = match (x_frac, y_frac) {
                (1, 0) => avg(g(x, y), b(x, y)),
                (2, 0) => b(x, y) as u8,
                (3, 0) => avg(g(x + 1, y), b(x, y)),
                (0, 1) => avg(g(x, y), h(x, y)),
                (0, 2) => h(x, y) as u8,
                (0, 3) => avg(g(x, y + 1), h(x, y)),
                (1, 1) => avg(b(x, y), h(x, y)),
                (3, 1) => avg(b(x, y), h(x + 1, y)),
                (1, 3) => avg(h(x, y), b(x, y + 1)),
                (3, 3) => avg(h(x + 1, y), b(x, y + 1)),
                (2, 2) => j(x, y) as u8,
                (2, 1) => avg(b(x, y), j(x, y)),
                (2, 3) => avg(j(x, y), b(x, y + 1)),
                (1, 2) => avg(h(x, y), j(x, y)),
                (3, 2) => avg(j(x, y), h(x + 1, y)),
                _ => unreachable!("the integer position returned early"),
            };
        }
    }
}

/// Predicts the 8x8 chroma block at `(x0, y0)` from `reference` displaced by
/// the eighth-sample chroma motion vector `(mvx, mvy)` (section 8.4.2.2.2).
pub(crate) fn chroma_mc(
    reference: &Plane,
    x0: usize,
    y0: usize,
    (mvx, mvy): (i32, i32),
    out: &mut [u8; 64],
) {
    let x_int = x0 as isize + (mvx >> 3) as isize;
    let y_int = y0 as isize + (mvy >> 3) as isize;
    let (xf, yf) = (mvx & 7, mvy & 7);
    let weights = [
        (8 - xf) * (8 - yf),
        xf * (8 - yf),
        (8 - xf) * yf,
        xf * yf,
    ];
    for y in 0..8 {
        for x in 0..8 {
            let px = x_int + x as isize;
            let py = y_int + y as isize;
            let a = i32::from(reference.clamped(px, py));
            let b = i32::from(reference.clamped(px + 1, py));
            let c = i32::from(reference.clamped(px, py + 1));
            let d = i32::from(reference.clamped(px + 1, py + 1));
            out[y * 8 + x] =
                ((weights[0] * a + weights[1] * b + weights[2] * c + weights[3] * d + 32) >> 6)
                    as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(width: usize, height: usize) -> Plane {
        let mut plane = Plane::new(width, height);
        for y in 0..height {
            for x in 0..width {
                plane.data[y * width + x] = ((x * 7 + y * 3) % 256) as u8;
            }
        }
        plane
    }

    #[test]
    fn integer_motion_copies_the_displaced_block() {
        let plane = ramp(64, 64);
        let mut out = [0u8; 256];
        luma_mc(&plane, 16, 16, (8, -4), &mut out);
        assert_eq!(out[0], plane.at(18, 15));
        assert_eq!(out[255], plane.at(33, 30));
    }

    #[test]
    fn half_sample_of_a_flat_area_is_flat() {
        let mut plane = Plane::new(48, 48);
        plane.data.fill(77);
        for mv in [(1, 0), (2, 2), (3, 3), (2, 1), (1, 2)] {
            let mut out = [0u8; 256];
            luma_mc(&plane, 16, 16, mv, &mut out);
            assert!(out.iter().all(|&s| s == 77), "{mv:?}");
        }
    }

    #[test]
    fn half_sample_of_a_linear_ramp_is_the_midpoint() {
        // The six-tap filter is exact on a linear ramp away from clipping.
        let mut plane = Plane::new(48, 48);
        for y in 0..48 {
            for x in 0..48 {
                plane.data[y * 48 + x] = (x * 2 + 20) as u8;
            }
        }
        let mut out = [0u8; 256];
        luma_mc(&plane, 16, 16, (2, 0), &mut out);
        // Between 2 * 16 + 20 = 52 and 54.
        assert_eq!(out[0], 53);
    }

    #[test]
    fn dc_prediction_without_neighbors_is_mid_gray() {
        let n = Neighbors::<16> {
            top: None,
            left: None,
            top_left: None,
        };
        let mut out = [0u8; 256];
        intra16(Intra16Mode::Dc, &n, &mut out);
        assert!(out.iter().all(|&s| s == 128));
    }
}
