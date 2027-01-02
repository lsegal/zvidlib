//! Intra prediction (H.264 sections 8.3.1 to 8.3.4) and inter prediction
//! sample interpolation (section 8.4.2.2), exactly as a decoder forms them.

/// One plane of samples of 8 to 10 bits.
#[derive(Clone, Debug)]
pub(crate) struct Plane {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) data: Vec<u16>,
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
    pub(crate) fn at(&self, x: usize, y: usize) -> u16 {
        self.data[y * self.width + x]
    }

    /// The sample at `(x, y)`, with coordinates outside the plane clamped to
    /// its edge, as reference sample fetching does (equations 8-228, 8-229).
    #[inline]
    pub(crate) fn clamped(&self, x: isize, y: isize) -> u16 {
        let x = x.clamp(0, self.width as isize - 1) as usize;
        let y = y.clamp(0, self.height as isize - 1) as usize;
        self.data[y * self.width + x]
    }
}

/// The largest sample value at `depth` bits.
#[inline]
pub(crate) fn max_sample(depth: u32) -> i32 {
    (1 << depth) - 1
}

/// The middle sample value at `depth` bits, which DC prediction falls back
/// to without neighbors.
#[inline]
pub(crate) fn mid_sample(depth: u32) -> u16 {
    1 << (depth - 1)
}

#[inline]
fn clip(value: i32, max: i32) -> u16 {
    value.clamp(0, max) as u16
}

/// Intra plane prediction (sections 8.3.3.4 and 8.3.4.4) of an `N`x`N` block
/// into `out`, row by row, from its top row, left column and top-left corner
/// sample. `scale` weighs the gradients: 5 for 16x16 luma, 34 for 4:2:0
/// chroma. Samples are clipped to `depth` bits.
#[inline(always)]
fn plane_prediction<const N: usize>(
    top: &[u16; N],
    left: &[u16; N],
    corner: u16,
    scale: i32,
    depth: u32,
    out: &mut [u16],
) {
    let max = max_sample(depth);
    let half = N as i32 / 2;
    let edge =
        |samples: &[u16; N], i: i32| i32::from(if i < 0 { corner } else { samples[i as usize] });
    let gradient = |samples: &[u16; N]| {
        (0..half)
            .map(|k| (k + 1) * (edge(samples, half + k) - edge(samples, half - 2 - k)))
            .sum::<i32>()
    };
    let a = 16 * (i32::from(left[N - 1]) + i32::from(top[N - 1]));
    let b = (scale * gradient(top) + 32) >> 6;
    let c = (scale * gradient(left) + 32) >> 6;
    for (y, row) in out.chunks_exact_mut(N).enumerate() {
        for (x, value) in row.iter_mut().enumerate() {
            *value = clip(
                (a + b * (x as i32 - half + 1) + c * (y as i32 - half + 1) + 16) >> 5,
                max,
            );
        }
    }
}

/// The neighboring samples a block is intra predicted from.
pub(crate) struct Neighbors<const N: usize> {
    pub(crate) top: Option<[u16; N]>,
    pub(crate) left: Option<[u16; N]>,
    pub(crate) top_left: Option<u16>,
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

/// Forms the 16x16 luma prediction of `depth`-bit samples for `mode`, which
/// must be available.
pub(crate) fn intra16(mode: Intra16Mode, n: &Neighbors<16>, depth: u32, out: &mut [u16; 256]) {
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
            let sum = |samples: &[u16; 16]| samples.iter().map(|&s| u32::from(s)).sum::<u32>();
            let value = match (&n.top, &n.left) {
                (Some(top), Some(left)) => (sum(top) + sum(left) + 16) >> 5,
                (None, Some(left)) => (sum(left) + 8) >> 4,
                (Some(top), None) => (sum(top) + 8) >> 4,
                (None, None) => u32::from(mid_sample(depth)),
            };
            out.fill(value as u16);
        }
        Intra16Mode::Plane => {
            let top = n.top.expect("plane prediction needs the top row");
            let left = n.left.expect("plane prediction needs the left column");
            let corner = n.top_left.expect("plane prediction needs the corner");
            plane_prediction(&top, &left, corner, 5, depth, out);
        }
    }
}

/// `Intra4x4PredMode`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Intra4Mode {
    Vertical = 0,
    Horizontal = 1,
    Dc = 2,
    DiagonalDownLeft = 3,
    DiagonalDownRight = 4,
    VerticalRight = 5,
    HorizontalDown = 6,
    VerticalLeft = 7,
    HorizontalUp = 8,
}

impl Intra4Mode {
    pub(crate) const ALL: [Self; 9] = [
        Self::Vertical,
        Self::Horizontal,
        Self::Dc,
        Self::DiagonalDownLeft,
        Self::DiagonalDownRight,
        Self::VerticalRight,
        Self::HorizontalDown,
        Self::VerticalLeft,
        Self::HorizontalUp,
    ];

    /// Whether the samples `mode` predicts from are available (section
    /// 8.3.1.2): the top row includes the top-right samples, which
    /// [`Neighbors4::new`] substitutes when they are not.
    pub(crate) fn available(self, n: &Neighbors4) -> bool {
        let all = n.top.is_some() && n.left.is_some() && n.top_left.is_some();
        match self {
            Self::Vertical | Self::DiagonalDownLeft | Self::VerticalLeft => n.top.is_some(),
            Self::Horizontal | Self::HorizontalUp => n.left.is_some(),
            Self::Dc => true,
            Self::DiagonalDownRight | Self::VerticalRight | Self::HorizontalDown => all,
        }
    }
}

/// The neighboring samples a 4x4 luma block is intra predicted from: eight
/// above (the block's own four and the four to its top right), four to its
/// left and the corner.
pub(crate) struct Neighbors4 {
    pub(crate) top: Option<[u16; 8]>,
    pub(crate) left: Option<[u16; 4]>,
    pub(crate) top_left: Option<u16>,
}

impl Neighbors4 {
    /// Builds the neighbors from the available samples, repeating the last
    /// top sample over the top-right ones when those are unavailable but the
    /// top row is (section 8.3.1.2).
    pub(crate) fn new(
        top: Option<[u16; 4]>,
        top_right: Option<[u16; 4]>,
        left: Option<[u16; 4]>,
        top_left: Option<u16>,
    ) -> Self {
        let top = top.map(|top| {
            let right = top_right.unwrap_or([top[3]; 4]);
            std::array::from_fn(|i| if i < 4 { top[i] } else { right[i - 4] })
        });
        Self {
            top,
            left,
            top_left,
        }
    }
}

/// Forms the 4x4 luma prediction of `depth`-bit samples for `mode`, which
/// must be available (equations 8-46 to 8-84).
pub(crate) fn intra4(mode: Intra4Mode, n: &Neighbors4, depth: u32, out: &mut [u16; 16]) {
    // `p[x, -1]` for x in -1..8 and `p[-1, y]` for y in -1..4, with the
    // corner at index -1 of both; unavailable samples read as zero and are
    // never used by an available mode.
    let top = n.top.unwrap_or([0; 8]);
    let left = n.left.unwrap_or([0; 4]);
    let corner = i32::from(n.top_left.unwrap_or(0));
    let t = |x: i32| {
        if x < 0 {
            corner
        } else {
            i32::from(top[x as usize])
        }
    };
    let l = |y: i32| {
        if y < 0 {
            corner
        } else {
            i32::from(left[y as usize])
        }
    };
    let three = |a: i32, b: i32, c: i32| ((a + 2 * b + c + 2) >> 2) as u16;
    let two = |a: i32, b: i32| ((a + b + 1) >> 1) as u16;
    for y in 0..4i32 {
        for x in 0..4i32 {
            out[(y * 4 + x) as usize] = match mode {
                Intra4Mode::Vertical => t(x) as u16,
                Intra4Mode::Horizontal => l(y) as u16,
                Intra4Mode::Dc => {
                    let sum_top = (0..4).map(t).sum::<i32>();
                    let sum_left = (0..4).map(l).sum::<i32>();
                    match (n.top.is_some(), n.left.is_some()) {
                        (true, true) => ((sum_top + sum_left + 4) >> 3) as u16,
                        (false, true) => ((sum_left + 2) >> 2) as u16,
                        (true, false) => ((sum_top + 2) >> 2) as u16,
                        (false, false) => mid_sample(depth),
                    }
                }
                Intra4Mode::DiagonalDownLeft => {
                    if x == 3 && y == 3 {
                        ((t(6) + 3 * t(7) + 2) >> 2) as u16
                    } else {
                        three(t(x + y), t(x + y + 1), t(x + y + 2))
                    }
                }
                Intra4Mode::DiagonalDownRight => match x.cmp(&y) {
                    std::cmp::Ordering::Greater => three(t(x - y - 2), t(x - y - 1), t(x - y)),
                    std::cmp::Ordering::Less => three(l(y - x - 2), l(y - x - 1), l(y - x)),
                    std::cmp::Ordering::Equal => three(t(0), corner, l(0)),
                },
                Intra4Mode::VerticalRight => {
                    let z = 2 * x - y;
                    let x = x - (y >> 1);
                    match z {
                        0 | 2 | 4 | 6 => two(t(x - 1), t(x)),
                        1 | 3 | 5 => three(t(x - 2), t(x - 1), t(x)),
                        -1 => three(l(0), corner, t(0)),
                        _ => three(l(y - 1), l(y - 2), l(y - 3)),
                    }
                }
                Intra4Mode::HorizontalDown => {
                    let z = 2 * y - x;
                    let y = y - (x >> 1);
                    match z {
                        0 | 2 | 4 | 6 => two(l(y - 1), l(y)),
                        1 | 3 | 5 => three(l(y - 2), l(y - 1), l(y)),
                        -1 => three(l(0), corner, t(0)),
                        _ => three(t(x - 1), t(x - 2), t(x - 3)),
                    }
                }
                Intra4Mode::VerticalLeft => {
                    let x = x + (y >> 1);
                    if y % 2 == 0 {
                        two(t(x), t(x + 1))
                    } else {
                        three(t(x), t(x + 1), t(x + 2))
                    }
                }
                Intra4Mode::HorizontalUp => {
                    let z = x + 2 * y;
                    let y = y + (x >> 1);
                    match z {
                        0 | 2 | 4 => two(l(y), l(y + 1)),
                        1 | 3 => three(l(y), l(y + 1), l(y + 2)),
                        5 => ((l(2) + 3 * l(3) + 2) >> 2) as u16,
                        _ => l(3) as u16,
                    }
                }
            };
        }
    }
}

impl Intra4Mode {
    /// Whether the samples `mode` predicts an 8x8 block from are available:
    /// Intra8x8 shares the nine Intra4x4 directions and their rules.
    pub(crate) fn available_8x8(self, n: &Neighbors8) -> bool {
        let all = n.has_top && n.has_left && n.has_top_left;
        match self {
            Self::Vertical | Self::DiagonalDownLeft | Self::VerticalLeft => n.has_top,
            Self::Horizontal | Self::HorizontalUp => n.has_left,
            Self::Dc => true,
            Self::DiagonalDownRight | Self::VerticalRight | Self::HorizontalDown => all,
        }
    }
}

/// The reference samples an 8x8 luma block is intra predicted from, after
/// the filtering of section 8.3.2.2.1: `top[k + 1]` is `p'[k, -1]` for `k`
/// in -1..16 (the corner first, then the block's own eight and the eight to
/// its top right), and `left[k + 1]` is `p'[-1, k]` for `k` in -1..8.
pub(crate) struct Neighbors8 {
    top: [i32; 17],
    left: [i32; 9],
    pub(crate) has_top: bool,
    pub(crate) has_left: bool,
    pub(crate) has_top_left: bool,
}

impl Neighbors8 {
    /// Filters the available samples, repeating the last top sample over
    /// the top-right ones when those are unavailable but the top row is
    /// (section 8.3.2.2).
    pub(crate) fn new(
        top: Option<[u16; 8]>,
        top_right: Option<[u16; 8]>,
        left: Option<[u16; 8]>,
        top_left: Option<u16>,
    ) -> Self {
        // Unfiltered samples, laid out like the filtered ones.
        let mut p_top = [0i32; 17];
        let mut p_left = [0i32; 9];
        if let Some(top) = top {
            let right = top_right.unwrap_or([top[7]; 8]);
            for k in 0..8 {
                p_top[k + 1] = i32::from(top[k]);
                p_top[k + 9] = i32::from(right[k]);
            }
        }
        if let Some(left) = left {
            for k in 0..8 {
                p_left[k + 1] = i32::from(left[k]);
            }
        }
        if let Some(corner) = top_left {
            p_top[0] = i32::from(corner);
            p_left[0] = i32::from(corner);
        }
        let (has_top, has_left, has_top_left) = (top.is_some(), left.is_some(), top_left.is_some());
        let mut ft = p_top;
        let mut fl = p_left;
        if has_top {
            ft[1] = if has_top_left {
                (p_top[0] + 2 * p_top[1] + p_top[2] + 2) >> 2
            } else {
                (3 * p_top[1] + p_top[2] + 2) >> 2
            };
            for k in 1..15 {
                ft[k + 1] = (p_top[k] + 2 * p_top[k + 1] + p_top[k + 2] + 2) >> 2;
            }
            ft[16] = (p_top[15] + 3 * p_top[16] + 2) >> 2;
        }
        if has_top_left {
            let corner = match (has_top, has_left) {
                (true, true) => (p_top[1] + 2 * p_top[0] + p_left[1] + 2) >> 2,
                (true, false) => (3 * p_top[0] + p_top[1] + 2) >> 2,
                (false, true) => (3 * p_top[0] + p_left[1] + 2) >> 2,
                (false, false) => p_top[0],
            };
            ft[0] = corner;
            fl[0] = corner;
        }
        if has_left {
            fl[1] = if has_top_left {
                (p_left[0] + 2 * p_left[1] + p_left[2] + 2) >> 2
            } else {
                (3 * p_left[1] + p_left[2] + 2) >> 2
            };
            for k in 1..7 {
                fl[k + 1] = (p_left[k] + 2 * p_left[k + 1] + p_left[k + 2] + 2) >> 2;
            }
            fl[8] = (p_left[7] + 3 * p_left[8] + 2) >> 2;
        }
        Self {
            top: ft,
            left: fl,
            has_top,
            has_left,
            has_top_left,
        }
    }
}

/// Forms the 8x8 luma prediction of `depth`-bit samples for `mode`, which
/// must be available (equations 8-85 to 8-121), from the filtered reference
/// samples.
pub(crate) fn intra8(mode: Intra4Mode, n: &Neighbors8, depth: u32, out: &mut [u16; 64]) {
    let max = max_sample(depth);
    let t = |k: i32| n.top[(k + 1) as usize];
    let l = |k: i32| n.left[(k + 1) as usize];
    let three = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
    let two = |a: i32, b: i32| (a + b + 1) >> 1;
    let dc = {
        let sum_top = (0..8).map(t).sum::<i32>();
        let sum_left = (0..8).map(l).sum::<i32>();
        match (n.has_top, n.has_left) {
            (true, true) => (sum_top + sum_left + 8) >> 4,
            (false, true) => (sum_left + 4) >> 3,
            (true, false) => (sum_top + 4) >> 3,
            (false, false) => i32::from(mid_sample(depth)),
        }
    };
    for y in 0..8i32 {
        for x in 0..8i32 {
            let value = match mode {
                Intra4Mode::Vertical => t(x),
                Intra4Mode::Horizontal => l(y),
                Intra4Mode::Dc => dc,
                Intra4Mode::DiagonalDownLeft => {
                    if x == 7 && y == 7 {
                        (t(14) + 3 * t(15) + 2) >> 2
                    } else {
                        three(t(x + y), t(x + y + 1), t(x + y + 2))
                    }
                }
                Intra4Mode::DiagonalDownRight => match x.cmp(&y) {
                    std::cmp::Ordering::Greater => three(t(x - y - 2), t(x - y - 1), t(x - y)),
                    std::cmp::Ordering::Less => three(l(y - x - 2), l(y - x - 1), l(y - x)),
                    std::cmp::Ordering::Equal => three(t(0), t(-1), l(0)),
                },
                Intra4Mode::VerticalRight => {
                    let z = 2 * x - y;
                    let k = x - (y >> 1);
                    if z >= 0 && z % 2 == 0 {
                        two(t(k - 1), t(k))
                    } else if z >= 0 {
                        three(t(k - 2), t(k - 1), t(k))
                    } else if z == -1 {
                        three(l(0), l(-1), t(0))
                    } else {
                        three(l(y - 2 * x - 1), l(y - 2 * x - 2), l(y - 2 * x - 3))
                    }
                }
                Intra4Mode::HorizontalDown => {
                    let z = 2 * y - x;
                    let k = y - (x >> 1);
                    if z >= 0 && z % 2 == 0 {
                        two(l(k - 1), l(k))
                    } else if z >= 0 {
                        three(l(k - 2), l(k - 1), l(k))
                    } else if z == -1 {
                        three(l(0), l(-1), t(0))
                    } else {
                        three(t(x - 2 * y - 1), t(x - 2 * y - 2), t(x - 2 * y - 3))
                    }
                }
                Intra4Mode::VerticalLeft => {
                    let k = x + (y >> 1);
                    if y % 2 == 0 {
                        two(t(k), t(k + 1))
                    } else {
                        three(t(k), t(k + 1), t(k + 2))
                    }
                }
                Intra4Mode::HorizontalUp => {
                    let z = x + 2 * y;
                    let k = y + (x >> 1);
                    if z < 13 && z % 2 == 0 {
                        two(l(k), l(k + 1))
                    } else if z < 13 {
                        three(l(k), l(k + 1), l(k + 2))
                    } else if z == 13 {
                        (l(6) + 3 * l(7) + 2) >> 2
                    } else {
                        l(7)
                    }
                }
            };
            out[(y * 8 + x) as usize] = clip(value, max);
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

    pub(crate) fn available(self, n: &ChromaNeighbors) -> bool {
        match self {
            Self::Dc => true,
            Self::Horizontal => n.left.is_some(),
            Self::Vertical => n.top.is_some(),
            Self::Plane => n.top.is_some() && n.left.is_some() && n.top_left.is_some(),
        }
    }
}

/// The neighboring samples a macroblock's chroma is intra predicted from:
/// it is 8 samples wide and `rows` high, 8 for 4:2:0 and 16 for 4:2:2.
pub(crate) struct ChromaNeighbors {
    pub(crate) top: Option<[u16; 8]>,
    /// The left column, of which the first `rows` samples are used.
    pub(crate) left: Option<[u16; 16]>,
    pub(crate) top_left: Option<u16>,
    pub(crate) rows: usize,
}

impl ChromaNeighbors {
    /// The neighbors of the 8-wide, `rows`-high block at `(x, y)` of
    /// `plane`, with the picture's top and left edges unavailable.
    pub(crate) fn gather(plane: &Plane, x: usize, y: usize, rows: usize) -> Self {
        let top = (y > 0).then(|| std::array::from_fn(|i| plane.at(x + i, y - 1)));
        let left = (x > 0)
            .then(|| std::array::from_fn(|i| if i < rows { plane.at(x - 1, y + i) } else { 0 }));
        let top_left = (x > 0 && y > 0).then(|| plane.at(x - 1, y - 1));
        Self {
            top,
            left,
            top_left,
            rows,
        }
    }
}

/// Forms one macroblock's chroma prediction of `depth`-bit samples for
/// `mode`, which must be available, into the first `8 * n.rows` samples of
/// `out` (sections 8.3.4.1 to 8.3.4.4).
pub(crate) fn intra_chroma(
    mode: ChromaMode,
    n: &ChromaNeighbors,
    depth: u32,
    out: &mut [u16; 128],
) {
    let rows = n.rows;
    let out = &mut out[..8 * rows];
    match mode {
        ChromaMode::Dc => {
            let sum = |samples: &[u16], from: usize| {
                samples[from..from + 4]
                    .iter()
                    .map(|&s| u32::from(s))
                    .sum::<u32>()
            };
            for by in 0..rows / 4 {
                for bx in 0..2 {
                    let top = n.top.as_ref().map(|t| sum(t, bx * 4));
                    let left = n.left.as_ref().map(|l| sum(l, by * 4));
                    let both = match (top, left) {
                        (Some(t), Some(l)) => (t + l + 4) >> 3,
                        (None, Some(l)) => (l + 2) >> 2,
                        (Some(t), None) => (t + 2) >> 2,
                        (None, None) => u32::from(mid_sample(depth)),
                    };
                    // The blocks on the top row right of the first prefer
                    // their top neighbors, those down the left column below
                    // the first their left ones, and the others use both
                    // (equations 8-138 to 8-143).
                    let value = match (bx, by, top, left) {
                        (0, 0, ..) | (1, 1.., ..) => both,
                        (1, 0, Some(t), _) => (t + 2) >> 2,
                        (0, _, _, Some(l)) => (l + 2) >> 2,
                        _ => both,
                    };
                    for y in 0..4 {
                        let start = (by * 4 + y) * 8 + bx * 4;
                        out[start..start + 4].fill(value as u16);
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
            let edge = |samples: &[u16], i: isize| {
                if i < 0 {
                    corner
                } else {
                    i32::from(samples[i as usize])
                }
            };
            let gradient = |samples: &[u16], half: isize| {
                (0..half)
                    .map(|k| {
                        (k as i32 + 1) * (edge(samples, half + k) - edge(samples, half - 2 - k))
                    })
                    .sum::<i32>()
            };
            let half = rows as isize / 2;
            // xCF is 0, and yCF is 4 for 4:2:2 (equations 8-145 to 8-147).
            let a = 16 * (i32::from(left[rows - 1]) + i32::from(top[7]));
            let b = (34 * gradient(&top, 4) + 32) >> 6;
            let scale = if rows == 8 { 34 } else { 5 };
            let c = (scale * gradient(&left, half) + 32) >> 6;
            let max = max_sample(depth);
            for (y, row) in out.chunks_exact_mut(8).enumerate() {
                for (x, value) in row.iter_mut().enumerate() {
                    *value = clip(
                        (a + b * (x as i32 - 3) + c * (y as i32 - half as i32 + 1) + 16) >> 5,
                        max,
                    );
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
/// the quarter-sample motion vector `(mvx, mvy)` (section 8.4.2.2.1), sample
/// by sample as the standard states it, clipping to `depth` bits: the
/// reference [`LumaReference`] is checked against.
#[cfg(test)]
pub(crate) fn luma_mc(
    reference: &Plane,
    depth: u32,
    x0: usize,
    y0: usize,
    (mvx, mvy): (i32, i32),
    out: &mut [u16; 256],
) {
    let max = max_sample(depth);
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
            window[wy * SIZE + wx] =
                i32::from(reference.clamped(x_int + wx as isize - 2, y_int + wy as isize - 2));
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
    let half = |value: i32| i32::from(clip((value + 16) >> 5, max));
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
        i32::from(clip((j1 + 512) >> 10, max))
    };
    let avg = |p: i32, q: i32| ((p + q + 1) >> 1) as u16;
    for y in 0..16 {
        for x in 0..16 {
            out[y * 16 + x] = match (x_frac, y_frac) {
                (1, 0) => avg(g(x, y), b(x, y)),
                (2, 0) => b(x, y) as u16,
                (3, 0) => avg(g(x + 1, y), b(x, y)),
                (0, 1) => avg(g(x, y), h(x, y)),
                (0, 2) => h(x, y) as u16,
                (0, 3) => avg(g(x, y + 1), h(x, y)),
                (1, 1) => avg(b(x, y), h(x, y)),
                (3, 1) => avg(b(x, y), h(x + 1, y)),
                (1, 3) => avg(h(x, y), b(x, y + 1)),
                (3, 3) => avg(h(x + 1, y), b(x, y + 1)),
                (2, 2) => j(x, y) as u16,
                (2, 1) => avg(b(x, y), j(x, y)),
                (2, 3) => avg(j(x, y), b(x, y + 1)),
                (1, 2) => avg(h(x, y), j(x, y)),
                (3, 2) => avg(j(x, y), h(x + 1, y)),
                _ => unreachable!("the integer position returned early"),
            };
        }
    }
}

/// Predicts the `width`x`height` chroma block at `(x0, y0)` from `reference`
/// displaced by the eighth-sample chroma motion vector `(mvx, mvy)` (section
/// 8.4.2.2.2), into `out` with a row stride of `width`.
pub(crate) fn chroma_mc(
    reference: &Plane,
    (x0, y0): (usize, usize),
    (width, height): (usize, usize),
    (mvx, mvy): (i32, i32),
    out: &mut [u16],
) {
    let x_int = x0 as isize + (mvx >> 3) as isize;
    let y_int = y0 as isize + (mvy >> 3) as isize;
    let (xf, yf) = (mvx & 7, mvy & 7);
    let weights = [(8 - xf) * (8 - yf), xf * (8 - yf), (8 - xf) * yf, xf * yf];
    for y in 0..height {
        for x in 0..width {
            let px = x_int + x as isize;
            let py = y_int + y as isize;
            let a = i32::from(reference.clamped(px, py));
            let b = i32::from(reference.clamped(px + 1, py));
            let c = i32::from(reference.clamped(px, py + 1));
            let d = i32::from(reference.clamped(px + 1, py + 1));
            out[y * width + x] =
                ((weights[0] * a + weights[1] * b + weights[2] * c + weights[3] * d + 32) >> 6)
                    as u16;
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
                plane.data[y * width + x] = ((x * 7 + y * 3) % 256) as u16;
            }
        }
        plane
    }

    #[test]
    fn integer_motion_copies_the_displaced_block() {
        let plane = ramp(64, 64);
        let mut out = [0u16; 256];
        luma_mc(&plane, 8, 16, 16, (8, -4), &mut out);
        assert_eq!(out[0], plane.at(18, 15));
        assert_eq!(out[255], plane.at(33, 30));
    }

    #[test]
    fn half_sample_of_a_flat_area_is_flat() {
        let mut plane = Plane::new(48, 48);
        plane.data.fill(77);
        for mv in [(1, 0), (2, 2), (3, 3), (2, 1), (1, 2)] {
            let mut out = [0u16; 256];
            luma_mc(&plane, 8, 16, 16, mv, &mut out);
            assert!(out.iter().all(|&s| s == 77), "{mv:?}");
        }
    }

    #[test]
    fn half_sample_of_a_linear_ramp_is_the_midpoint() {
        // The six-tap filter is exact on a linear ramp away from clipping.
        let mut plane = Plane::new(48, 48);
        for y in 0..48 {
            for x in 0..48 {
                plane.data[y * 48 + x] = (x * 2 + 20) as u16;
            }
        }
        let mut out = [0u16; 256];
        luma_mc(&plane, 8, 16, 16, (2, 0), &mut out);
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
        let mut out = [0u16; 256];
        intra16(Intra16Mode::Dc, &n, 8, &mut out);
        assert!(out.iter().all(|&s| s == 128));
    }
}

/// How far outside the picture the interpolated planes of [`LumaReference`]
/// extend: the largest motion vector searched plus a block and the filter
/// taps.
const MARGIN: usize = 96;

/// A luma reference picture with its half-sample positions interpolated once,
/// so predicting a block at any quarter-sample vector is a few lookups per
/// sample. Every plane holds exactly what [`luma_mc`] computes for that
/// position, including the edge clamping, over the picture and a margin of
/// [`MARGIN`] samples around it.
pub(crate) struct LumaReference {
    stride: usize,
    /// Integer samples `G`.
    full: Vec<u16>,
    /// Horizontal half samples `b`, between `(x, y)` and `(x + 1, y)`.
    horizontal: Vec<u16>,
    /// Vertical half samples `h`, between `(x, y)` and `(x, y + 1)`.
    vertical: Vec<u16>,
    /// Center half samples `j`.
    center: Vec<u16>,
    width: usize,
    height: usize,
}

impl LumaReference {
    /// Interpolates `plane`, of `depth`-bit samples.
    pub(crate) fn new(plane: &Plane, depth: u32) -> Self {
        let max = max_sample(depth);
        let stride = plane.width + 2 * MARGIN;
        let rows = plane.height + 2 * MARGIN;
        // The integer samples, edge-clamped, over the margin plus the three
        // samples on each side the filter taps reach.
        let pad = MARGIN + 3;
        let wide = plane.width + 2 * pad;
        let tall = plane.height + 2 * pad;
        let mut padded = vec![0i32; wide * tall];
        for row in 0..tall {
            let y = row as isize - pad as isize;
            for col in 0..wide {
                padded[row * wide + col] = i32::from(plane.clamped(col as isize - pad as isize, y));
            }
        }
        let mut full = vec![0u16; stride * rows];
        let mut horizontal = vec![0u16; stride * rows];
        let mut vertical = vec![0u16; stride * rows];
        let mut center = vec![0u16; stride * rows];
        // Unclipped horizontal intermediates `b1` of every padded row, for
        // the horizontal and center filters.
        let mut b1 = vec![0i32; stride * tall];
        for row in 0..tall {
            let source = &padded[row * wide..row * wide + wide];
            let out = &mut b1[row * stride..row * stride + stride];
            for (col, value) in out.iter_mut().enumerate() {
                let t = &source[col + 1..col + 7];
                *value = tap(t[0], t[1], t[2], t[3], t[4], t[5]);
            }
        }
        for row in 0..rows {
            // Padded row of the output row's integer samples.
            let prow = row + 3;
            let at = row * stride;
            for col in 0..stride {
                let pcol = col + 3;
                let g = |dy: usize| padded[(prow + dy - 2) * wide + pcol];
                full[at + col] = g(2) as u16;
                horizontal[at + col] = clip((b1[prow * stride + col] + 16) >> 5, max);
                vertical[at + col] = clip((tap(g(0), g(1), g(2), g(3), g(4), g(5)) + 16) >> 5, max);
                let b = |dy: usize| b1[(prow + dy - 2) * stride + col];
                let j1 = tap(b(0), b(1), b(2), b(3), b(4), b(5));
                center[at + col] = clip((j1 + 512) >> 10, max);
            }
        }
        Self {
            stride,
            full,
            horizontal,
            vertical,
            center,
            width: plane.width,
            height: plane.height,
        }
    }

    /// Whether the `width`x`height` block at `(x0, y0)` displaced by `mv`
    /// lies inside the interpolated area, including the sample after it that
    /// quarter positions average with.
    fn covers(
        &self,
        (x0, y0): (usize, usize),
        (width, height): (usize, usize),
        mv: (i32, i32),
    ) -> bool {
        let x = x0 as isize + (mv.0 >> 2) as isize;
        let y = y0 as isize + (mv.1 >> 2) as isize;
        let m = MARGIN as isize;
        x >= -m
            && y >= -m
            && x + width as isize + 1 < self.width as isize + m
            && y + height as isize + 1 < self.height as isize + m
    }

    /// Predicts the 16x16 luma block at `(x0, y0)` displaced by the
    /// quarter-sample vector `mv`, exactly as [`luma_mc`] does.
    #[cfg(test)]
    pub(crate) fn predict(&self, x0: usize, y0: usize, mv: (i32, i32), out: &mut [u16; 256]) {
        self.predict_block((x0, y0), (16, 16), mv, out);
    }

    /// Predicts the `width`x`height` luma block at `(x0, y0)` displaced by the
    /// quarter-sample vector `mv` into `out`, with a row stride of `width`.
    pub(crate) fn predict_block(
        &self,
        (x0, y0): (usize, usize),
        (width, height): (usize, usize),
        mv: (i32, i32),
        out: &mut [u16],
    ) {
        debug_assert!(
            self.covers((x0, y0), (width, height), mv),
            "motion vector beyond the margin"
        );
        let (mvx, mvy) = mv;
        let x = (x0 as isize + (mvx >> 2) as isize + MARGIN as isize) as usize;
        let y = (y0 as isize + (mvy >> 2) as isize + MARGIN as isize) as usize;
        let s = self.stride;
        let base = y * s + x;
        let (g, b, h, j) = (&self.full, &self.horizontal, &self.vertical, &self.center);
        // The two samples each quarter position averages, as plane and
        // offset from the block's integer position (table 8-12 and
        // equations 8-250 to 8-261); half and integer positions use one.
        let (p, po, q, qo): (&[u16], usize, Option<&[u16]>, usize) = match (mvx & 3, mvy & 3) {
            (0, 0) => (g, 0, None, 0),
            (1, 0) => (g, 0, Some(b), 0),
            (2, 0) => (b, 0, None, 0),
            (3, 0) => (g, 1, Some(b), 0),
            (0, 1) => (g, 0, Some(h), 0),
            (0, 2) => (h, 0, None, 0),
            (0, 3) => (g, s, Some(h), 0),
            (1, 1) => (b, 0, Some(h), 0),
            (3, 1) => (b, 0, Some(h), 1),
            (1, 3) => (h, 0, Some(b), s),
            (3, 3) => (h, 1, Some(b), s),
            (2, 2) => (j, 0, None, 0),
            (2, 1) => (b, 0, Some(j), 0),
            (2, 3) => (j, 0, Some(b), s),
            (1, 2) => (h, 0, Some(j), 0),
            _ => (j, 0, Some(h), 1), // (3, 2)
        };
        for row in 0..height {
            let start = base + row * s;
            let first = &p[start + po..start + po + width];
            let out_row = &mut out[row * width..row * width + width];
            match q {
                None => out_row.copy_from_slice(first),
                Some(q) => {
                    let second = &q[start + qo..start + qo + width];
                    for ((o, &a), &c) in out_row.iter_mut().zip(first).zip(second) {
                        *o = (a + c + 1) >> 1;
                    }
                }
            }
        }
    }

    /// The sum of absolute differences between `source`, a `width`x`height`
    /// block with a row stride of `width`, and the block at `(x0, y0)`
    /// displaced by an integer vector, without forming the prediction.
    pub(crate) fn integer_sad(
        &self,
        (x0, y0): (usize, usize),
        (width, height): (usize, usize),
        mv: (i32, i32),
        source: &[u16],
    ) -> u32 {
        debug_assert!(mv.0 & 3 == 0 && mv.1 & 3 == 0);
        let x = (x0 as isize + (mv.0 >> 2) as isize + MARGIN as isize) as usize;
        let y = (y0 as isize + (mv.1 >> 2) as isize + MARGIN as isize) as usize;
        let mut total = 0;
        for row in 0..height {
            let start = (y + row) * self.stride + x;
            total += self.full[start..start + width]
                .iter()
                .zip(&source[row * width..row * width + width])
                .map(|(&a, &b)| u32::from(a.abs_diff(b)))
                .sum::<u32>();
        }
        total
    }
}

#[cfg(test)]
mod reference_tests {
    use super::*;

    #[test]
    fn interpolated_planes_predict_exactly_like_the_direct_filter() {
        // Random samples over the whole range of each depth, so the filters
        // clip at both ends.
        for depth in [8, 10] {
            let mut plane = Plane::new(48, 32);
            let mut seed = 7u32;
            for sample in &mut plane.data {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                *sample = ((seed >> 16) & ((1 << depth) - 1)) as u16;
            }
            let reference = LumaReference::new(&plane, depth);
            for (x0, y0) in [(0, 0), (16, 16), (32, 0)] {
                for mvy in -70..=70 {
                    for mvx in [-300, -71, -5, -1, 0, 1, 2, 3, 6, 61, 255] {
                        let mut direct = [0u16; 256];
                        let mut fast = [0u16; 256];
                        luma_mc(&plane, depth, x0, y0, (mvx, mvy), &mut direct);
                        reference.predict(x0, y0, (mvx, mvy), &mut fast);
                        assert_eq!(
                            direct, fast,
                            "{depth} bits: block ({x0}, {y0}) vector ({mvx}, {mvy})"
                        );
                        assert!(direct.iter().all(|&s| s < 1 << depth));
                    }
                }
            }
        }
    }

    #[test]
    fn partition_predictions_are_regions_of_the_macroblock_prediction() {
        let mut plane = Plane::new(48, 48);
        let mut seed = 11u32;
        for sample in &mut plane.data {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            *sample = u16::from((seed >> 16) as u8);
        }
        let reference = LumaReference::new(&plane, 8);
        for mv in [(0, 0), (5, -3), (-6, 2), (2, 2), (-13, 7), (3, 1)] {
            let mut whole = [0u16; 256];
            luma_mc(&plane, 8, 16, 16, mv, &mut whole);
            for (width, height) in [(16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)] {
                for (bx, by) in [(0, 0), (16 - width, 16 - height)] {
                    let mut part = vec![0u16; width * height];
                    reference.predict_block((16 + bx, 16 + by), (width, height), mv, &mut part);
                    for y in 0..height {
                        let expected = &whole[(by + y) * 16 + bx..][..width];
                        assert_eq!(
                            &part[y * width..][..width],
                            expected,
                            "{width}x{height} {mv:?}"
                        );
                    }
                }
            }
        }
    }
}
