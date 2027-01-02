//! SIMD-accelerated RGBA8 to YUV420 input conversion for the encoder.
//!
//! Every encoded frame arrives as interleaved 8-bit RGBA and has to be converted to the
//! planar 8-bit YUV 4:2:0 the encoder codes, which is straight-line integer arithmetic over
//! a contiguous plane — the most directly vectorizable stage in the encoder. Two kernels
//! cover it:
//!
//! - [`luma_row`], the BT.601 studio-swing luma of one row of pixels.
//! - [`chroma_row_pair`], the Cb and Cr of one row of chroma samples, each averaged over the
//!   2x2 block of source pixels it subsamples.
//!
//! Both dispatch once per call through cached runtime CPU feature detection ([`isa`]) to an
//! SSE4.1 or AVX2 implementation on `x86_64`, a NEON implementation on `aarch64`, or the
//! portable scalar implementation everywhere else. Every vectorized path is bit-identical to
//! the scalar one, so enabling SIMD changes only how fast a frame is converted, never what
//! the encoder codes.
//!
//! # Coefficients, and why the clamps never fire
//!
//! The coefficients are the usual BT.601 full-range-RGB to studio-swing-YUV integer forms:
//! `Y = ((66R + 129G + 25B + 128) >> 8) + 16` per pixel, and, over the sum of a 2x2 block,
//! `Cb = (-38R - 74G + 112B + 131584) >> 10` and `Cr = (112R - 94G - 18B + 131584) >> 10`.
//! Their reachable ranges are exactly the studio-swing ranges the scalar code clamps to —
//! luma spans 16 through 235 and chroma 16 through 240 at the extremes of the RGB cube — so
//! the clamps are saturation the kernels can rely on rather than a case they must reproduce.
//! That is what lets the luma path stay in 16-bit lanes (its widest intermediate is
//! 66*255 + 129*255 + 25*255 + 128 = 56228) and the chroma path narrow with a saturating
//! pack. The scalar reference keeps its clamps written out, and the tests below drive both
//! paths over the corners of the RGB cube, so a coefficient change that made them reachable
//! would be caught rather than silently diverging.

use std::sync::atomic::{AtomicU8, Ordering};

/// The instruction set the conversion kernels in this module are running on — the same
/// backends the crate's other conversion kernels choose between.
pub use crate::kernel_isa::Isa;

const ISA_UNDETECTED: u8 = 0;
const ISA_SCALAR: u8 = 1;
#[cfg(target_arch = "x86_64")]
const ISA_SSE41: u8 = 2;
#[cfg(target_arch = "x86_64")]
const ISA_AVX2: u8 = 3;
#[cfg(target_arch = "aarch64")]
const ISA_NEON: u8 = 4;

static DETECTED_ISA: AtomicU8 = AtomicU8::new(ISA_UNDETECTED);

fn detect_isa() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return ISA_AVX2;
        }
        // The 128-bit path deinterleaves RGBA with `pshufb`, which is SSSE3; every CPU with
        // SSE4.1 has it, but the probe says so rather than assuming it.
        if is_x86_feature_detected!("sse4.1") && is_x86_feature_detected!("ssse3") {
            return ISA_SSE41;
        }
    }
    // NEON is part of the aarch64 baseline, so no runtime probe is needed there.
    #[cfg(target_arch = "aarch64")]
    {
        return ISA_NEON;
    }
    #[allow(unreachable_code)]
    ISA_SCALAR
}

/// Maps the crate-wide SIMD override, if any, onto this module's ISA codes.
#[inline]
fn overridden_isa_code() -> Option<u8> {
    use crate::simd::SimdIsa;
    Some(match crate::simd::override_isa()? {
        SimdIsa::Scalar => ISA_SCALAR,
        #[cfg(target_arch = "x86_64")]
        SimdIsa::Sse41 => ISA_SSE41,
        #[cfg(target_arch = "x86_64")]
        SimdIsa::Avx2 => ISA_AVX2,
        #[cfg(target_arch = "aarch64")]
        SimdIsa::Neon => ISA_NEON,
        #[allow(unreachable_patterns)]
        _ => ISA_SCALAR,
    })
}

/// The cached ISA code, with any [`crate::simd::set_override`] override taking precedence so
/// it applies even after detection has resolved.
fn isa_code() -> u8 {
    if let Some(code) = overridden_isa_code() {
        return code;
    }
    let cached = DETECTED_ISA.load(Ordering::Relaxed);
    if cached != ISA_UNDETECTED {
        return cached;
    }
    let detected = detect_isa();
    DETECTED_ISA.store(detected, Ordering::Relaxed);
    detected
}

/// Returns the instruction set the conversion kernels will use on this machine.
pub fn isa() -> Isa {
    match isa_code() {
        #[cfg(target_arch = "x86_64")]
        ISA_AVX2 => Isa::Avx2,
        #[cfg(target_arch = "x86_64")]
        ISA_SSE41 => Isa::Sse41,
        #[cfg(target_arch = "aarch64")]
        ISA_NEON => Isa::Neon,
        _ => Isa::Scalar,
    }
}

/// Panics unless `rgba` holds at least `pixels` whole RGBA quads, so the vectorized paths can
/// read whole vectors of pixels through raw pointers without re-checking bounds per pixel.
fn check_row(rgba: &[u8], pixels: usize) {
    let needed = pixels * 4;
    assert!(
        rgba.len() >= needed,
        "row holds {} bytes, {pixels} RGBA pixels need {needed}",
        rgba.len()
    );
}

/// Converts one row of interleaved RGBA8 pixels to `out.len()` luma samples.
///
/// Panics if `rgba` is shorter than `out.len()` whole pixels.
pub fn luma_row(rgba: &[u8], out: &mut [u8]) {
    check_row(rgba, out.len());
    match isa_code() {
        #[cfg(target_arch = "x86_64")]
        ISA_AVX2 => {
            // SAFETY: `check_row` proved the row is fully in bounds, and this arm was only
            // selected after `is_x86_feature_detected!("avx2")`.
            unsafe { x86::luma_row_avx2(rgba, out) }
        }
        #[cfg(target_arch = "x86_64")]
        ISA_SSE41 => {
            // SAFETY: as above, with SSE4.1 and SSSE3 detected.
            unsafe { x86::luma_row_sse41(rgba, out) }
        }
        #[cfg(target_arch = "aarch64")]
        ISA_NEON => {
            // SAFETY: `check_row` proved the row is fully in bounds, and NEON is part of the
            // aarch64 baseline this code is compiled for.
            unsafe { neon::luma_row(rgba, out) }
        }
        _ => luma_row_scalar(rgba, out),
    }
}

/// Converts two rows of interleaved RGBA8 pixels to `cb.len()` Cb and Cr samples, each
/// averaged over the 2x2 block of source pixels it subsamples.
///
/// Panics if `cb` and `cr` differ in length or either row is shorter than `2 * cb.len()`
/// whole pixels.
pub fn chroma_row_pair(top: &[u8], bottom: &[u8], cb: &mut [u8], cr: &mut [u8]) {
    assert_eq!(
        cb.len(),
        cr.len(),
        "Cb and Cr rows differ in length: {} vs {}",
        cb.len(),
        cr.len()
    );
    let pixels = cb.len() * 2;
    check_row(top, pixels);
    check_row(bottom, pixels);
    match isa_code() {
        #[cfg(target_arch = "x86_64")]
        ISA_AVX2 => {
            // SAFETY: `check_row` proved both rows hold the pixels the samples subsample, and
            // this arm was only selected after `is_x86_feature_detected!("avx2")`.
            unsafe { x86::chroma_row_pair_avx2(top, bottom, cb, cr) }
        }
        #[cfg(target_arch = "x86_64")]
        ISA_SSE41 => {
            // SAFETY: as above, with SSE4.1 and SSSE3 detected.
            unsafe { x86::chroma_row_pair_sse41(top, bottom, cb, cr) }
        }
        #[cfg(target_arch = "aarch64")]
        ISA_NEON => {
            // SAFETY: `check_row` proved both rows hold the pixels the samples subsample, and
            // NEON is part of the aarch64 baseline this code is compiled for.
            unsafe { neon::chroma_row_pair(top, bottom, cb, cr) }
        }
        _ => chroma_row_pair_scalar(top, bottom, cb, cr),
    }
}

/// Portable luma conversion, and the reference every vectorized luma path is checked against.
pub fn luma_row_scalar(rgba: &[u8], out: &mut [u8]) {
    for (x, y) in out.iter_mut().enumerate() {
        let p = &rgba[x * 4..];
        let (r, g, b) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
        *y = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).clamp(16, 235) as u8;
    }
}

/// Portable chroma conversion, and the reference every vectorized chroma path is checked
/// against.
pub fn chroma_row_pair_scalar(top: &[u8], bottom: &[u8], cb: &mut [u8], cr: &mut [u8]) {
    for (x, (u, v)) in cb.iter_mut().zip(cr.iter_mut()).enumerate() {
        let (mut r, mut g, mut b) = (0i32, 0i32, 0i32);
        for row in [top, bottom] {
            for dx in 0..2 {
                let at = (x * 2 + dx) * 4;
                r += i32::from(row[at]);
                g += i32::from(row[at + 1]);
                b += i32::from(row[at + 2]);
            }
        }
        *u = ((-38 * r - 74 * g + 112 * b + 131_584) >> 10).clamp(16, 240) as u8;
        *v = ((112 * r - 94 * g - 18 * b + 131_584) >> 10).clamp(16, 240) as u8;
    }
}

/// The luma weights (`Kr`, `Kb`) for an H.273 `matrix_coefficients` code point an encoder
/// can convert RGBA8 input with: `Some(None)` for BT.601 (5 and 6) and unspecified (2), which
/// use [`luma_row`] and [`chroma_row_pair`]; `Some(Some(weights))` for BT.709 (1) and BT.2020
/// non-constant luminance (9), which use [`luma_row_weighted`] and
/// [`chroma_row_pair_weighted`]; `None` for any other matrix.
pub fn matrix_weights(matrix_coefficients: u8) -> Option<Option<(f32, f32)>> {
    match matrix_coefficients {
        2 | 5 | 6 => Some(None),
        1 => Some(Some((0.2126, 0.0722))),
        9 => Some(Some((0.2627, 0.0593))),
        _ => None,
    }
}

/// [`luma_row`] with the luma weights `kr` and `kb` instead of BT.601's, in floating point.
///
/// Panics if `rgba` is shorter than `out.len()` whole pixels.
pub fn luma_row_weighted(rgba: &[u8], out: &mut [u8], (kr, kb): (f32, f32)) {
    check_row(rgba, out.len());
    let kg = 1.0 - kr - kb;
    for (x, sample) in out.iter_mut().enumerate() {
        let p = &rgba[x * 4..];
        let value = kr * f32::from(p[0]) + kg * f32::from(p[1]) + kb * f32::from(p[2]);
        *sample = (16.0 + value * 219.0 / 255.0).round().clamp(16.0, 235.0) as u8;
    }
}

/// [`chroma_row_pair`] with the luma weights `kr` and `kb` instead of BT.601's, in floating
/// point: each sample from the average of the 2x2 block of source pixels it subsamples.
///
/// Panics if `cb` and `cr` differ in length or either row is shorter than `2 * cb.len()`
/// whole pixels.
pub fn chroma_row_pair_weighted(
    top: &[u8],
    bottom: &[u8],
    cb: &mut [u8],
    cr: &mut [u8],
    (kr, kb): (f32, f32),
) {
    assert_eq!(cb.len(), cr.len(), "Cb and Cr rows differ in length");
    check_row(top, cb.len() * 2);
    check_row(bottom, cb.len() * 2);
    let kg = 1.0 - kr - kb;
    let scale = 224.0 / 255.0;
    for (x, (u, v)) in cb.iter_mut().zip(cr.iter_mut()).enumerate() {
        let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
        for row in [top, bottom] {
            for px in row[x * 8..x * 8 + 8].chunks_exact(4) {
                r += f32::from(px[0]);
                g += f32::from(px[1]);
                b += f32::from(px[2]);
            }
        }
        let (r, g, b) = (r / 4.0, g / 4.0, b / 4.0);
        let value = kr * r + kg * g + kb * b;
        *u = (128.0 + (b - value) / (2.0 * (1.0 - kb)) * scale)
            .round()
            .clamp(16.0, 240.0) as u8;
        *v = (128.0 + (r - value) / (2.0 * (1.0 - kr)) * scale)
            .round()
            .clamp(16.0, 240.0) as u8;
    }
}

/// Converts the `pixels` trailing pixels a vector kernel could not fill a whole vector with.
fn luma_tail(rgba: &[u8], out: &mut [u8], done: usize) {
    if done < out.len() {
        luma_row_scalar(&rgba[done * 4..], &mut out[done..]);
    }
}

/// Converts the trailing chroma samples a vector kernel could not fill a whole vector with.
fn chroma_tail(top: &[u8], bottom: &[u8], cb: &mut [u8], cr: &mut [u8], done: usize) {
    if done < cb.len() {
        chroma_row_pair_scalar(
            &top[done * 8..],
            &bottom[done * 8..],
            &mut cb[done..],
            &mut cr[done..],
        );
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// `pshufb` selectors that scatter one color channel of four consecutive RGBA pixels into
    /// the low byte of four `i32` lanes, zeroing the rest. Applied to a 256-bit vector they
    /// act per 128-bit lane, which is exactly one group of four pixels each.
    const SHUFFLE_R: [i8; 16] = [0, -1, -1, -1, 4, -1, -1, -1, 8, -1, -1, -1, 12, -1, -1, -1];
    const SHUFFLE_G: [i8; 16] = [1, -1, -1, -1, 5, -1, -1, -1, 9, -1, -1, -1, 13, -1, -1, -1];
    const SHUFFLE_B: [i8; 16] = [2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1, -1];
    /// Gathers the low byte of four `i32` lanes into the low four bytes of the vector.
    const NARROW: [i8; 16] = [0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];

    #[target_feature(enable = "ssse3", enable = "sse4.1")]
    unsafe fn selector(bytes: &[i8; 16]) -> __m128i {
        unsafe { _mm_loadu_si128(bytes.as_ptr() as *const __m128i) }
    }

    /// The R, G and B of four consecutive pixels, one channel per vector of `i32` lanes.
    #[target_feature(enable = "ssse3", enable = "sse4.1")]
    unsafe fn split_rgb(px: __m128i) -> (__m128i, __m128i, __m128i) {
        unsafe {
            (
                _mm_shuffle_epi8(px, selector(&SHUFFLE_R)),
                _mm_shuffle_epi8(px, selector(&SHUFFLE_G)),
                _mm_shuffle_epi8(px, selector(&SHUFFLE_B)),
            )
        }
    }

    /// `((66R + 129G + 25B + 128) >> 8) + 16` over four pixels' worth of `i32` lanes.
    #[target_feature(enable = "ssse3", enable = "sse4.1")]
    unsafe fn luma_lanes(r: __m128i, g: __m128i, b: __m128i) -> __m128i {
        let acc = _mm_mullo_epi32(r, _mm_set1_epi32(66));
        let acc = _mm_add_epi32(acc, _mm_mullo_epi32(g, _mm_set1_epi32(129)));
        let acc = _mm_add_epi32(acc, _mm_mullo_epi32(b, _mm_set1_epi32(25)));
        let acc = _mm_add_epi32(acc, _mm_set1_epi32(128));
        _mm_add_epi32(_mm_srai_epi32(acc, 8), _mm_set1_epi32(16))
    }

    /// `(-38R - 74G + 112B + 131584) >> 10` over four chroma samples' worth of 2x2 channel
    /// sums, and the same for Cr's `(112R - 94G - 18B + 131584) >> 10`.
    #[target_feature(enable = "ssse3", enable = "sse4.1")]
    unsafe fn chroma_lanes(r: __m128i, g: __m128i, b: __m128i) -> (__m128i, __m128i) {
        let bias = _mm_set1_epi32(131_584);
        let cb = _mm_add_epi32(bias, _mm_mullo_epi32(b, _mm_set1_epi32(112)));
        let cb = _mm_sub_epi32(cb, _mm_mullo_epi32(r, _mm_set1_epi32(38)));
        let cb = _mm_sub_epi32(cb, _mm_mullo_epi32(g, _mm_set1_epi32(74)));
        let cr = _mm_add_epi32(bias, _mm_mullo_epi32(r, _mm_set1_epi32(112)));
        let cr = _mm_sub_epi32(cr, _mm_mullo_epi32(g, _mm_set1_epi32(94)));
        let cr = _mm_sub_epi32(cr, _mm_mullo_epi32(b, _mm_set1_epi32(18)));
        (_mm_srai_epi32(cb, 10), _mm_srai_epi32(cr, 10))
    }

    /// Writes four `i32` lanes, each already inside `0..=255`, as four bytes at `out`.
    #[target_feature(enable = "ssse3", enable = "sse4.1")]
    unsafe fn store4(v: __m128i, out: *mut u8) {
        unsafe {
            let packed = _mm_shuffle_epi8(v, selector(&NARROW));
            (out as *mut u32).write_unaligned(_mm_cvtsi128_si32(packed) as u32);
        }
    }

    /// SSE4.1 luma: four pixels per iteration, with a scalar tail.
    #[target_feature(enable = "ssse3", enable = "sse4.1")]
    pub unsafe fn luma_row_sse41(rgba: &[u8], out: &mut [u8]) {
        unsafe {
            let w = out.len();
            let src = rgba.as_ptr();
            let dst = out.as_mut_ptr();
            let mut x = 0;
            while x + 4 <= w {
                let px = _mm_loadu_si128(src.add(x * 4) as *const __m128i);
                let (r, g, b) = split_rgb(px);
                store4(luma_lanes(r, g, b), dst.add(x));
                x += 4;
            }
            super::luma_tail(rgba, out, x);
        }
    }

    /// AVX2 luma: eight pixels per iteration, with the 128-bit path finishing a four-pixel
    /// remainder and the scalar reference the rest.
    #[target_feature(enable = "avx2")]
    pub unsafe fn luma_row_avx2(rgba: &[u8], out: &mut [u8]) {
        unsafe {
            let w = out.len();
            let src = rgba.as_ptr();
            let dst = out.as_mut_ptr();
            let r_sel =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(SHUFFLE_R.as_ptr() as *const __m128i));
            let g_sel =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(SHUFFLE_G.as_ptr() as *const __m128i));
            let b_sel =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(SHUFFLE_B.as_ptr() as *const __m128i));
            let mut x = 0;
            while x + 8 <= w {
                let px = _mm256_loadu_si256(src.add(x * 4) as *const __m256i);
                let r = _mm256_shuffle_epi8(px, r_sel);
                let g = _mm256_shuffle_epi8(px, g_sel);
                let b = _mm256_shuffle_epi8(px, b_sel);
                let acc = _mm256_mullo_epi32(r, _mm256_set1_epi32(66));
                let acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(g, _mm256_set1_epi32(129)));
                let acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(b, _mm256_set1_epi32(25)));
                let acc = _mm256_add_epi32(acc, _mm256_set1_epi32(128));
                let y = _mm256_add_epi32(_mm256_srai_epi32(acc, 8), _mm256_set1_epi32(16));
                store4(_mm256_castsi256_si128(y), dst.add(x));
                store4(_mm256_extracti128_si256(y, 1), dst.add(x + 4));
                x += 8;
            }
            if x + 4 <= w {
                let px = _mm_loadu_si128(src.add(x * 4) as *const __m128i);
                let (r, g, b) = split_rgb(px);
                store4(luma_lanes(r, g, b), dst.add(x));
                x += 4;
            }
            super::luma_tail(rgba, out, x);
        }
    }

    /// The 2x2 channel sums for two chroma samples, from four pixels of each row.
    ///
    /// `_mm_hadd_epi32` adds the adjacent pixel pairs the subsampling averages over, so the
    /// two sums land in the low two lanes of each returned vector.
    #[target_feature(enable = "ssse3", enable = "sse4.1")]
    unsafe fn block_sums_sse41(top: *const u8, bottom: *const u8) -> (__m128i, __m128i, __m128i) {
        unsafe {
            let (tr, tg, tb) = split_rgb(_mm_loadu_si128(top as *const __m128i));
            let (br, bg, bb) = split_rgb(_mm_loadu_si128(bottom as *const __m128i));
            let r = _mm_add_epi32(tr, br);
            let g = _mm_add_epi32(tg, bg);
            let b = _mm_add_epi32(tb, bb);
            (
                _mm_hadd_epi32(r, r),
                _mm_hadd_epi32(g, g),
                _mm_hadd_epi32(b, b),
            )
        }
    }

    /// SSE4.1 chroma: four chroma samples (eight source pixels) per iteration, with a scalar
    /// tail.
    #[target_feature(enable = "ssse3", enable = "sse4.1")]
    pub unsafe fn chroma_row_pair_sse41(top: &[u8], bottom: &[u8], cb: &mut [u8], cr: &mut [u8]) {
        unsafe {
            let n = cb.len();
            let (tp, bp) = (top.as_ptr(), bottom.as_ptr());
            let (cbp, crp) = (cb.as_mut_ptr(), cr.as_mut_ptr());
            let mut x = 0;
            while x + 4 <= n {
                let lo = block_sums_sse41(tp.add(x * 8), bp.add(x * 8));
                let hi = block_sums_sse41(tp.add(x * 8 + 16), bp.add(x * 8 + 16));
                // Each half carries its two sums in its low two lanes; interleaving the low
                // halves puts all four samples in order.
                let r = _mm_unpacklo_epi64(lo.0, hi.0);
                let g = _mm_unpacklo_epi64(lo.1, hi.1);
                let b = _mm_unpacklo_epi64(lo.2, hi.2);
                let (u, v) = chroma_lanes(r, g, b);
                store4(u, cbp.add(x));
                store4(v, crp.add(x));
                x += 4;
            }
            super::chroma_tail(top, bottom, cb, cr, x);
        }
    }

    /// AVX2 chroma: eight chroma samples (sixteen source pixels) per iteration, with the
    /// 128-bit path finishing a four-sample remainder and the scalar reference the rest.
    #[target_feature(enable = "avx2")]
    pub unsafe fn chroma_row_pair_avx2(top: &[u8], bottom: &[u8], cb: &mut [u8], cr: &mut [u8]) {
        unsafe {
            let n = cb.len();
            let (tp, bp) = (top.as_ptr(), bottom.as_ptr());
            let (cbp, crp) = (cb.as_mut_ptr(), cr.as_mut_ptr());
            let r_sel =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(SHUFFLE_R.as_ptr() as *const __m128i));
            let g_sel =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(SHUFFLE_G.as_ptr() as *const __m128i));
            let b_sel =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(SHUFFLE_B.as_ptr() as *const __m128i));
            // `_mm256_hadd_epi32(a, b)` interleaves its operands per 128-bit lane, so the
            // eight pairwise sums come out as [a01 a23 b01 b23 | a45 a67 b45 b67]; this
            // permutation restores sample order.
            let order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
            let mut x = 0;
            while x + 8 <= n {
                // Channel sums for pixels 0..8 (`a`) and 8..16 (`c`) of this iteration.
                let load = |base: usize| {
                    let t = _mm256_loadu_si256(tp.add(base) as *const __m256i);
                    let b = _mm256_loadu_si256(bp.add(base) as *const __m256i);
                    [
                        _mm256_add_epi32(
                            _mm256_shuffle_epi8(t, r_sel),
                            _mm256_shuffle_epi8(b, r_sel),
                        ),
                        _mm256_add_epi32(
                            _mm256_shuffle_epi8(t, g_sel),
                            _mm256_shuffle_epi8(b, g_sel),
                        ),
                        _mm256_add_epi32(
                            _mm256_shuffle_epi8(t, b_sel),
                            _mm256_shuffle_epi8(b, b_sel),
                        ),
                    ]
                };
                let a = load(x * 8);
                let c = load(x * 8 + 32);
                let mut sums = [_mm256_setzero_si256(); 3];
                for (channel, sum) in sums.iter_mut().enumerate() {
                    *sum = _mm256_permutevar8x32_epi32(
                        _mm256_hadd_epi32(a[channel], c[channel]),
                        order,
                    );
                }
                let bias = _mm256_set1_epi32(131_584);
                let (r, g, b) = (sums[0], sums[1], sums[2]);
                let u = _mm256_add_epi32(bias, _mm256_mullo_epi32(b, _mm256_set1_epi32(112)));
                let u = _mm256_sub_epi32(u, _mm256_mullo_epi32(r, _mm256_set1_epi32(38)));
                let u = _mm256_srai_epi32(
                    _mm256_sub_epi32(u, _mm256_mullo_epi32(g, _mm256_set1_epi32(74))),
                    10,
                );
                let v = _mm256_add_epi32(bias, _mm256_mullo_epi32(r, _mm256_set1_epi32(112)));
                let v = _mm256_sub_epi32(v, _mm256_mullo_epi32(g, _mm256_set1_epi32(94)));
                let v = _mm256_srai_epi32(
                    _mm256_sub_epi32(v, _mm256_mullo_epi32(b, _mm256_set1_epi32(18))),
                    10,
                );
                store4(_mm256_castsi256_si128(u), cbp.add(x));
                store4(_mm256_extracti128_si256(u, 1), cbp.add(x + 4));
                store4(_mm256_castsi256_si128(v), crp.add(x));
                store4(_mm256_extracti128_si256(v, 1), crp.add(x + 4));
                x += 8;
            }
            if x + 4 <= n {
                let lo = block_sums_sse41(tp.add(x * 8), bp.add(x * 8));
                let hi = block_sums_sse41(tp.add(x * 8 + 16), bp.add(x * 8 + 16));
                let (u, v) = chroma_lanes(
                    _mm_unpacklo_epi64(lo.0, hi.0),
                    _mm_unpacklo_epi64(lo.1, hi.1),
                    _mm_unpacklo_epi64(lo.2, hi.2),
                );
                store4(u, cbp.add(x));
                store4(v, crp.add(x));
                x += 4;
            }
            super::chroma_tail(top, bottom, cb, cr, x);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// `((66R + 129G + 25B + 128) >> 8) + 16` over eight pixels, in 16-bit lanes.
    ///
    /// The widest intermediate a full-scale pixel reaches is 56228, so the accumulation stays
    /// inside a `u16` lane and the shift can narrow straight to bytes.
    unsafe fn luma8(r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) -> uint8x8_t {
        unsafe {
            let acc = vmull_u8(r, vdup_n_u8(66));
            let acc = vmlal_u8(acc, g, vdup_n_u8(129));
            let acc = vmlal_u8(acc, b, vdup_n_u8(25));
            let acc = vaddq_u16(acc, vdupq_n_u16(128));
            vadd_u8(vshrn_n_u16::<8>(acc), vdup_n_u8(16))
        }
    }

    /// NEON luma: sixteen pixels per iteration through `vld4q_u8`'s four-way deinterleave,
    /// with a scalar tail.
    pub unsafe fn luma_row(rgba: &[u8], out: &mut [u8]) {
        unsafe {
            let w = out.len();
            let src = rgba.as_ptr();
            let dst = out.as_mut_ptr();
            let mut x = 0;
            while x + 16 <= w {
                let px = vld4q_u8(src.add(x * 4));
                let lo = luma8(vget_low_u8(px.0), vget_low_u8(px.1), vget_low_u8(px.2));
                let hi = luma8(vget_high_u8(px.0), vget_high_u8(px.1), vget_high_u8(px.2));
                vst1q_u8(dst.add(x), vcombine_u8(lo, hi));
                x += 16;
            }
            super::luma_tail(rgba, out, x);
        }
    }

    /// The 2x2 channel sums of one channel over eight chroma samples.
    ///
    /// `vld4q_u8` leaves adjacent pixels in adjacent lanes, so `vpaddlq_u8` is exactly the
    /// horizontal half of the 2x2 sum and a plain add is the vertical half.
    unsafe fn block_sums(top: uint8x16_t, bottom: uint8x16_t) -> uint16x8_t {
        unsafe { vaddq_u16(vpaddlq_u8(top), vpaddlq_u8(bottom)) }
    }

    /// Cb and Cr over four chroma samples' 2x2 channel sums, in 32-bit lanes.
    unsafe fn chroma4(r: int32x4_t, g: int32x4_t, b: int32x4_t) -> (int32x4_t, int32x4_t) {
        unsafe {
            let bias = vdupq_n_s32(131_584);
            let cb = vmlaq_n_s32(bias, b, 112);
            let cb = vmlsq_n_s32(cb, r, 38);
            let cb = vmlsq_n_s32(cb, g, 74);
            let cr = vmlaq_n_s32(bias, r, 112);
            let cr = vmlsq_n_s32(cr, g, 94);
            let cr = vmlsq_n_s32(cr, b, 18);
            (vshrq_n_s32::<10>(cb), vshrq_n_s32::<10>(cr))
        }
    }

    /// Widens the low or high half of eight 2x2 channel sums to signed 32-bit lanes.
    unsafe fn widen_low(v: uint16x8_t) -> int32x4_t {
        unsafe { vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v))) }
    }

    unsafe fn widen_high(v: uint16x8_t) -> int32x4_t {
        unsafe { vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v))) }
    }

    /// Narrows eight chroma samples, each already inside `0..=255`, to bytes.
    unsafe fn narrow(lo: int32x4_t, hi: int32x4_t) -> uint8x8_t {
        unsafe { vqmovn_u16(vcombine_u16(vqmovun_s32(lo), vqmovun_s32(hi))) }
    }

    /// NEON chroma: eight chroma samples (sixteen source pixels) per iteration, with a scalar
    /// tail.
    pub unsafe fn chroma_row_pair(top: &[u8], bottom: &[u8], cb: &mut [u8], cr: &mut [u8]) {
        unsafe {
            let n = cb.len();
            let (tp, bp) = (top.as_ptr(), bottom.as_ptr());
            let (cbp, crp) = (cb.as_mut_ptr(), cr.as_mut_ptr());
            let mut x = 0;
            while x + 8 <= n {
                let t = vld4q_u8(tp.add(x * 8));
                let b = vld4q_u8(bp.add(x * 8));
                let rs = block_sums(t.0, b.0);
                let gs = block_sums(t.1, b.1);
                let bs = block_sums(t.2, b.2);
                let (u_lo, v_lo) = chroma4(widen_low(rs), widen_low(gs), widen_low(bs));
                let (u_hi, v_hi) = chroma4(widen_high(rs), widen_high(gs), widen_high(bs));
                vst1_u8(cbp.add(x), narrow(u_lo, u_hi));
                vst1_u8(crp.add(x), narrow(v_lo, v_hi));
                x += 8;
            }
            super::chroma_tail(top, bottom, cb, cr, x);
        }
    }
}

/// Converts the first plane of an `Rgba8` or `Bgra8` frame, read in
/// `orientation`, to BT.601 limited-range 4:2:0 planes of
/// `padded_width` x `padded_height`, padding by repeating the last column and
/// row of the source.
///
/// The output planes are luma, Cb and Cr: luma is `padded_width` samples wide
/// and Cb and Cr are `padded_width / 2` wide. Both padded dimensions are even
/// and at least the frame's. The caller checks the frame has a plane at least
/// `width * 4` bytes per row; this panics if it does not.
pub fn frame_to_yuv420(
    frame: &zvidlib_core::VideoFrame,
    orientation: zvidlib_core::Orientation,
    padded: (usize, usize),
    planes: [&mut [u8]; 3],
) {
    frame_to_yuv(frame, orientation, padded, planes, true);
}

/// [`frame_to_yuv420`] with 4:2:2 chroma: Cb and Cr are `padded_width / 2`
/// wide and `padded_height` high, each sample the average of two
/// horizontally adjacent pixels.
pub fn frame_to_yuv422(
    frame: &zvidlib_core::VideoFrame,
    orientation: zvidlib_core::Orientation,
    padded: (usize, usize),
    planes: [&mut [u8]; 3],
) {
    frame_to_yuv(frame, orientation, padded, planes, false);
}

/// [`frame_to_yuv420`], or [`frame_to_yuv422`] unless `subsample_y`.
fn frame_to_yuv(
    frame: &zvidlib_core::VideoFrame,
    orientation: zvidlib_core::Orientation,
    (padded_width, padded_height): (usize, usize),
    [luma, cb, cr]: [&mut [u8]; 3],
    subsample_y: bool,
) {
    let width = frame.dimensions.width as usize;
    let height = frame.dimensions.height as usize;
    let plane = &frame.planes[0];
    let row_bytes = width * 4;
    let bgra = frame.pixel_format == zvidlib_core::PixelFormat::Bgra8;
    // One padded RGBA row of the source, for row `y` of the padded picture.
    let fill_row = |y: usize, row: &mut [u8]| {
        let y = y.min(height - 1);
        let stored = match orientation {
            zvidlib_core::Orientation::TopLeft => y,
            zvidlib_core::Orientation::BottomLeft => height - 1 - y,
        };
        let start = stored * plane.stride;
        row[..row_bytes].copy_from_slice(&plane.data[start..start + row_bytes]);
        if bgra {
            for pixel in row[..row_bytes].chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        let (filled, rest) = row.split_at_mut(row_bytes);
        let last = &filled[row_bytes - 4..];
        for pixel in rest.chunks_exact_mut(4) {
            pixel.copy_from_slice(last);
        }
    };
    let mut top = vec![0u8; padded_width * 4];
    let mut bottom = vec![0u8; padded_width * 4];
    let chroma_width = padded_width / 2;
    for pair in 0..padded_height / 2 {
        fill_row(pair * 2, &mut top);
        fill_row(pair * 2 + 1, &mut bottom);
        let y = pair * 2 * padded_width;
        luma_row(&top, &mut luma[y..y + padded_width]);
        luma_row(&bottom, &mut luma[y + padded_width..y + 2 * padded_width]);
        if subsample_y {
            let c = pair * chroma_width;
            chroma_row_pair(
                &top,
                &bottom,
                &mut cb[c..c + chroma_width],
                &mut cr[c..c + chroma_width],
            );
        } else {
            // Each row averaged with itself subsamples it horizontally only.
            for (row, pixels) in [&top, &bottom].into_iter().enumerate() {
                let c = (pair * 2 + row) * chroma_width;
                chroma_row_pair(
                    pixels,
                    pixels,
                    &mut cb[c..c + chroma_width],
                    &mut cr[c..c + chroma_width],
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{self, SimdIsa};

    /// Deterministic xorshift so every run compares the SIMD and scalar paths on identical
    /// data.
    struct Rng(u64);

    impl Rng {
        fn next_u8(&mut self) -> u8 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 33) as u8
        }
    }

    fn row(seed: u64, pixels: usize) -> Vec<u8> {
        let mut rng = Rng(seed);
        (0..pixels * 4).map(|_| rng.next_u8()).collect()
    }

    /// Widths that exercise every vector width and every tail: below one vector, exactly one,
    /// one plus a partial, and several vectors plus a partial. Chroma consumes pixels in
    /// pairs, so every width here is even.
    const WIDTHS: &[usize] = &[
        2, 4, 6, 8, 10, 14, 16, 18, 24, 30, 32, 34, 48, 62, 64, 66, 80, 128, 176, 640,
    ];

    /// Runs `check` once per instruction set this host can execute, with the crate-wide
    /// override pinned to it.
    fn for_each_isa(check: impl Fn(SimdIsa)) {
        let _guard = simd::test_lock();
        for isa in simd::available() {
            simd::set_override(Some(isa));
            assert_eq!(
                super::isa() == Isa::Scalar,
                isa == SimdIsa::Scalar,
                "pinning {} did not reach the color conversion kernels",
                isa.name()
            );
            check(isa);
        }
        simd::set_override(None);
    }

    #[test]
    fn yuv422_keeps_every_row_of_chroma_that_yuv420_averages() {
        // 6x3, padded to 8x4: red rows between blue ones, so each row's
        // chroma differs from its neighbor's.
        let (width, height) = (6usize, 3usize);
        let mut data = vec![0u8; width * height * 4];
        for (index, pixel) in data.chunks_exact_mut(4).enumerate() {
            let red = (index / width) % 2 == 1;
            pixel.copy_from_slice(if red {
                &[220, 30, 30, 255]
            } else {
                &[30, 30, 220, 255]
            });
        }
        let frame = zvidlib_core::VideoFrame {
            dimensions: zvidlib_core::VideoDimensions {
                width: width as u32,
                height: height as u32,
            },
            pixel_format: zvidlib_core::PixelFormat::Rgba8,
            color_range: zvidlib_core::ColorRange::Limited,
            planes: vec![zvidlib_core::Plane {
                data,
                stride: width * 4,
            }],
            color_description: None,
        };
        let orientation = zvidlib_core::Orientation::TopLeft;
        let (padded_width, padded_height) = (8, 4);
        let mut luma = vec![0u8; padded_width * padded_height];
        let (mut cb, mut cr) = (vec![0u8; 16], vec![0u8; 16]);
        frame_to_yuv422(
            &frame,
            orientation,
            (padded_width, padded_height),
            [&mut luma, &mut cb, &mut cr],
        );
        let mut luma420 = vec![0u8; padded_width * padded_height];
        let (mut cb420, mut cr420) = (vec![0u8; 8], vec![0u8; 8]);
        frame_to_yuv420(
            &frame,
            orientation,
            (padded_width, padded_height),
            [&mut luma420, &mut cb420, &mut cr420],
        );
        assert_eq!(luma, luma420, "the luma is the same");
        let blue = |row: &[u8]| row.iter().all(|&v| v == row[0]) && row[0] > 200;
        let red = |row: &[u8]| row.iter().all(|&v| v == row[0]) && row[0] < 128;
        // Rows 0 and 2 are blue, row 1 red, and the padding repeats row 2.
        for (y, is_blue) in [true, false, true, true].into_iter().enumerate() {
            let row = &cb[y * 4..y * 4 + 4];
            assert!(
                if is_blue { blue(row) } else { red(row) },
                "Cb row {y}: {row:?}"
            );
            let row = &cr[y * 4..y * 4 + 4];
            assert!(
                if is_blue { red(row) } else { !red(row) },
                "Cr row {y}: {row:?}"
            );
        }
        // 4:2:0 averages rows 0 and 1 into its first chroma row.
        assert!(cb420[0] < cb[0] && cb420[0] > cb[4]);
    }

    #[test]
    fn luma_matches_the_scalar_reference_at_every_width() {
        for_each_isa(|isa| {
            for &w in WIDTHS {
                let src = row(0x1234_5678_9abc_def1, w);
                let mut expected = vec![0u8; w];
                luma_row_scalar(&src, &mut expected);
                let mut got = vec![0u8; w];
                luma_row(&src, &mut got);
                assert_eq!(got, expected, "{w}-pixel luma row on {}", isa.name());
            }
        });
    }

    #[test]
    fn chroma_matches_the_scalar_reference_at_every_width() {
        for_each_isa(|isa| {
            for &w in WIDTHS {
                let top = row(0x0fed_cba9_8765_4321, w);
                let bottom = row(0x5deece66_d0000001, w);
                let (mut want_cb, mut want_cr) = (vec![0u8; w / 2], vec![0u8; w / 2]);
                chroma_row_pair_scalar(&top, &bottom, &mut want_cb, &mut want_cr);
                let (mut cb, mut cr) = (vec![0u8; w / 2], vec![0u8; w / 2]);
                chroma_row_pair(&top, &bottom, &mut cb, &mut cr);
                assert_eq!(cb, want_cb, "{w}-pixel Cb row on {}", isa.name());
                assert_eq!(cr, want_cr, "{w}-pixel Cr row on {}", isa.name());
            }
        });
    }

    /// The corners of the RGB cube are where the studio-swing ranges are reached, so this is
    /// what would catch a vector path that saturated differently from the scalar clamps.
    fn rgb_cube_corners(pixels: usize) -> Vec<u8> {
        const CORNERS: [[u8; 3]; 8] = [
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [255, 0, 255],
            [0, 255, 255],
            [255, 255, 255],
        ];
        (0..pixels)
            .flat_map(|x| {
                let c = CORNERS[x % CORNERS.len()];
                [c[0], c[1], c[2], 255]
            })
            .collect()
    }

    #[test]
    fn the_rgb_cube_corners_stay_inside_studio_swing_on_every_path() {
        let pixels = 64;
        let src = rgb_cube_corners(pixels);
        // Offsetting the second row by one corner puts eight different 2x2 blocks under the
        // chroma kernel rather than eight copies of one.
        let bottom = rgb_cube_corners(pixels + 1)[4..].to_vec();
        for_each_isa(|isa| {
            let mut luma = vec![0u8; pixels];
            luma_row(&src, &mut luma);
            let mut expected = vec![0u8; pixels];
            luma_row_scalar(&src, &mut expected);
            assert_eq!(luma, expected, "corner luma on {}", isa.name());
            assert!(
                luma.iter().all(|&y| (16..=235).contains(&y)),
                "corner luma left studio swing on {}: {luma:?}",
                isa.name()
            );
            assert!(luma.contains(&16) && luma.contains(&235));

            let (mut cb, mut cr) = (vec![0u8; pixels / 2], vec![0u8; pixels / 2]);
            chroma_row_pair(&src, &bottom, &mut cb, &mut cr);
            let (mut want_cb, mut want_cr) = (vec![0u8; pixels / 2], vec![0u8; pixels / 2]);
            chroma_row_pair_scalar(&src, &bottom, &mut want_cb, &mut want_cr);
            assert_eq!(cb, want_cb, "corner Cb on {}", isa.name());
            assert_eq!(cr, want_cr, "corner Cr on {}", isa.name());
            assert!(
                cb.iter().chain(cr.iter()).all(|&c| (16..=240).contains(&c)),
                "corner chroma left studio swing on {}",
                isa.name()
            );
        });
    }

    #[test]
    fn the_conversion_is_a_dispatch_site_the_override_reaches() {
        let _guard = simd::test_lock();
        for isa in simd::available() {
            simd::set_override(Some(isa));
            assert_eq!(
                super::isa().as_simd_isa(),
                isa,
                "pinning {} left the site behind",
                isa.name()
            );
        }
        simd::set_override(None);
    }
}
