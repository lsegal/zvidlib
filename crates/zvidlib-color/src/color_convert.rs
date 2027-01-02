//! Runtime-dispatched kernels for the decoder's 8-bit 4:2:0 YUV-to-RGBA output
//! conversion.
//!
//! This is the pass every decoded picture takes on its way out of
//! `super::picture_to_rgba`: a limited-range integer [`StudioMatrix`] (the
//! stream's BT.601, BT.709 or BT.2020 matrix, issue #1021), applied per sample, with the chroma planes read at half resolution
//! in both directions. It is not decoding, but it is on the path of both
//! whole-frame benchmark groups, and the issue #189 stage attribution recorded
//! in `benches/README.md` measured it at a third of everything those groups
//! time — the single largest item in a whole-frame decode, and until now the
//! largest one with no vector kernel at all.
//!
//! # The kernel
//!
//! One output pixel is
//!
//! ```text
//! yScaled = 8·Y - 128      uScaled = 8·Cb - 1024      vScaled = 8·Cr - 1024
//! yTerm   = (yScaled · 9539) >> 16
//! R = Clip3(0, 255, yTerm + (vScaled ·  13075) >> 16)
//! G = Clip3(0, 255, yTerm + (uScaled ·  -3209) >> 16 + (vScaled · -6660) >> 16)
//! B = Clip3(0, 255, yTerm + (uScaled ·  16525) >> 16)
//! A = 255
//! ```
//!
//! with BT.601's coefficients shown; BT.709 and BT.2020 substitute their own
//! [`StudioMatrix`] values, which the kernels broadcast once per row.
//!
//! which is embarrassingly parallel per sample: a constant integer matrix, an
//! arithmetic right shift, and a clip. The vector backends compute four
//! (SSE4.1, NEON) or eight (AVX2) pixels at a time in `i32` lanes and write the
//! four components of each pixel as one little-endian `u32`
//! `R | G<<8 | B<<16 | 0xFF00_0000`, which turns the RGBA interleave into two
//! shifts and two ORs instead of a byte-level pack.
//!
//! # Bit-exactness
//!
//! Every backend is **bit-exact** with `convert_row_scalar`, which is the
//! reference the shipped scalar path uses and which
//! `canonical_conversion_uses_decoder_integer_rounding` in [`super`] pins. The
//! arithmetic is plain `i32` throughout, in the same order, and the `>> 16` is
//! an arithmetic shift in every backend, so the negative `Cb`/`Cr` products
//! round toward negative infinity exactly as the scalar reference does.
//!
//! The scalar reference reaches for `saturating_mul` / `saturating_add` where
//! the vector kernels wrap. That is not a divergence: a decoded 8-bit picture's
//! samples are clipped to `0..=255` by reconstruction, so `yScaled` stays in
//! `-128..=1912` and the chroma terms in `-1024..=1016`, and the widest product
//! any matrix can form is `1912 · 17545 ≈ 3.4e7` (BT.2020's blue) — three orders of magnitude
//! inside `i32`. No saturation is reachable, so saturating and wrapping
//! arithmetic agree on every input this kernel is given.
//!
//! # Dispatch
//!
//! [`detected_isa`] resolves the backend once per process, and consults
//! [`crate::simd::override_isa`] ahead of that cache on every call, so
//! `simd::set_override` reaches this kernel the way it reaches the engine's.
//! The site is reported as `hevc_color_convert` by
//! `crate::simd::active_by_site`.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub use crate::kernel_isa::{Isa, detected_isa};

/// A limited-range YUV-to-RGB matrix, as the Q16 fixed-point coefficients
/// the kernels evaluate on the 11-bit sample scale (issue #1021).
///
/// Each coefficient is `8192 · c` rounded to nearest, where `c` is the
/// matrix's studio-swing coefficient: `255/219` for luma, and for chroma the
/// `Kr`/`Kb` derivation of H.273 §8.3 scaled by `255/224`. [`Self::BT601`]'s
/// values are the ones the kernels always used, so a picture that signals no
/// matrix converts exactly as it did before.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StudioMatrix {
    y: i32,
    v_to_r: i32,
    u_to_g: i32,
    v_to_g: i32,
    u_to_b: i32,
}

impl StudioMatrix {
    /// ITU-R BT.601 (`matrix_coefficients` 5 and 6), and the fallback for a
    /// picture that signals no matrix or one the kernels do not implement.
    pub const BT601: Self = Self {
        y: 9_539,
        v_to_r: 13_075,
        u_to_g: -3_209,
        v_to_g: -6_660,
        u_to_b: 16_525,
    };
    /// ITU-R BT.709 (`matrix_coefficients` 1).
    pub const BT709: Self = Self {
        y: 9_539,
        v_to_r: 14_686,
        u_to_g: -1_747,
        v_to_g: -4_366,
        u_to_b: 17_305,
    };
    /// ITU-R BT.2020 non-constant luminance (`matrix_coefficients` 9).
    pub const BT2020_NCL: Self = Self {
        y: 9_539,
        v_to_r: 13_752,
        u_to_g: -1_535,
        v_to_g: -5_328,
        u_to_b: 17_545,
    };

    /// The matrix for an H.273 `matrix_coefficients` code point: BT.709 for
    /// 1, BT.2020 NCL for 9, and BT.601 for every other value, including 2
    /// (unspecified).
    #[must_use]
    pub const fn from_matrix_coefficients(matrix_coefficients: u8) -> Self {
        match matrix_coefficients {
            1 => Self::BT709,
            9 => Self::BT2020_NCL,
            _ => Self::BT601,
        }
    }

    /// One pixel from its samples on the 11-bit scale, offsets removed.
    #[inline]
    fn pixel(&self, y_scaled: i32, u_scaled: i32, v_scaled: i32, out: &mut [u8]) {
        let y_term = multiply_high(y_scaled, self.y);
        out[0] = clip_u8(y_term.saturating_add(multiply_high(v_scaled, self.v_to_r)));
        out[1] = clip_u8(
            y_term
                .saturating_add(multiply_high(u_scaled, self.u_to_g))
                .saturating_add(multiply_high(v_scaled, self.v_to_g)),
        );
        out[2] = clip_u8(y_term.saturating_add(multiply_high(u_scaled, self.u_to_b)));
        out[3] = 255;
    }
}

/// The `A = 255` byte, pre-placed in the high lane of the packed pixel.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const OPAQUE: i32 = 0xFF00_0000_u32 as i32;

/// Converts a whole 8-bit 4:2:0 picture to RGBA with `matrix` on the
/// detected backend.
///
/// `luma`, `cb` and `cr` are the picture's row-major planes with the given
/// strides in samples; `rgba` is the destination with `rgba_stride` bytes per
/// row. Every plane must be large enough for `width` x `height` luma samples
/// and the corresponding half-resolution chroma.
///
/// # Panics
/// Panics if any plane or the destination is too small for the dimensions.
#[allow(clippy::too_many_arguments)]
pub fn convert_yuv420_to_rgba(
    matrix: StudioMatrix,
    luma: &[u16],
    luma_stride: usize,
    cb: &[u16],
    cr: &[u16],
    chroma_stride: usize,
    width: usize,
    height: usize,
    rgba: &mut [u8],
    rgba_stride: usize,
) {
    convert_yuv420_to_rgba_with(
        detected_isa(),
        matrix,
        luma,
        luma_stride,
        cb,
        cr,
        chroma_stride,
        width,
        height,
        rgba,
        rgba_stride,
    );
}

/// [`convert_yuv420_to_rgba`] on an explicitly chosen backend.
///
/// An [`Isa`] the running CPU cannot execute is not reachable — the variants
/// are compiled per architecture and [`crate::simd::set_override`] refuses to
/// pin an unavailable one — so every arm here is safe to call.
///
/// # Panics
/// Panics if any plane or the destination is too small for the dimensions.
#[allow(clippy::too_many_arguments)]
pub fn convert_yuv420_to_rgba_with(
    isa: Isa,
    matrix: StudioMatrix,
    luma: &[u16],
    luma_stride: usize,
    cb: &[u16],
    cr: &[u16],
    chroma_stride: usize,
    width: usize,
    height: usize,
    rgba: &mut [u8],
    rgba_stride: usize,
) {
    let chroma_width = width.div_ceil(2);
    for y in 0..height {
        let luma_row = &luma[y * luma_stride..y * luma_stride + width];
        let chroma_base = (y / 2) * chroma_stride;
        let cb_row = &cb[chroma_base..chroma_base + chroma_width];
        let cr_row = &cr[chroma_base..chroma_base + chroma_width];
        let out_row = &mut rgba[y * rgba_stride..y * rgba_stride + width * 4];
        convert_row_with(isa, &matrix, luma_row, cb_row, cr_row, out_row);
    }
}

/// One output row, on `isa`.
fn convert_row_with(
    isa: Isa,
    matrix: &StudioMatrix,
    luma: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u8],
) {
    match isa {
        Isa::Scalar => convert_row_scalar(matrix, luma, cb, cr, out, 0),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `Isa::Sse41` is only reachable on a CPU `detect` or
        // `crate::simd::available` confirmed supports SSE4.1.
        Isa::Sse41 => unsafe { convert_row_sse41(matrix, luma, cb, cr, out) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as above, for AVX2.
        Isa::Avx2 => unsafe { convert_row_avx2(matrix, luma, cb, cr, out) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is architecturally mandatory on aarch64.
        Isa::Neon => unsafe { convert_row_neon(matrix, luma, cb, cr, out) },
    }
}

/// The scalar reference, converting the row from `start` onward.
///
/// The vector backends call it with the first index their whole-vector loop did
/// not cover, so the tail of an odd-width row runs the same arithmetic that
/// defines the result.
fn convert_row_scalar(
    matrix: &StudioMatrix,
    luma: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u8],
    start: usize,
) {
    for x in start..luma.len() {
        let y_scaled = i32::from(luma[x]) * 8 - 128;
        let u_scaled = i32::from(cb[x / 2]) * 8 - 1024;
        let v_scaled = i32::from(cr[x / 2]) * 8 - 1024;
        matrix.pixel(y_scaled, u_scaled, v_scaled, &mut out[x * 4..x * 4 + 4]);
    }
}

/// Converts a whole 4:2:0 picture with 9- to 11-bit samples to RGBA (issue
/// #508), for HEVC Main 10.
///
/// This is [`convert_high_bit_depth_yuv_to_rgba`] with both chroma planes
/// subsampled in both directions; see it for the scaling.
///
/// # Panics
/// Panics if either bit depth is outside `8..=11`, or if any plane or the
/// destination is too small for the dimensions.
#[allow(clippy::too_many_arguments)]
pub fn convert_high_bit_depth_yuv420_to_rgba(
    matrix: StudioMatrix,
    luma: &[u16],
    luma_stride: usize,
    luma_bit_depth: u8,
    cb: &[u16],
    cr: &[u16],
    chroma_stride: usize,
    chroma_bit_depth: u8,
    width: usize,
    height: usize,
    rgba: &mut [u8],
    rgba_stride: usize,
) {
    assert!((8..=11).contains(&luma_bit_depth) && (8..=11).contains(&chroma_bit_depth));
    convert_high_bit_depth_yuv_to_rgba(
        matrix,
        luma,
        luma_stride,
        luma_bit_depth,
        Some(ChromaPlanes {
            cb,
            cr,
            stride: chroma_stride,
            bit_depth: chroma_bit_depth,
            subsampled_x: true,
            subsampled_y: true,
        }),
        width,
        height,
        rgba,
        rgba_stride,
    );
}

/// The two chroma planes of a picture [`convert_high_bit_depth_yuv_to_rgba`]
/// converts, and how they are subsampled against luma.
#[derive(Clone, Copy, Debug)]
pub struct ChromaPlanes<'a> {
    pub cb: &'a [u16],
    pub cr: &'a [u16],
    /// The row stride of both planes, in samples.
    pub stride: usize,
    pub bit_depth: u8,
    /// Whether a chroma sample covers two luma columns (4:2:0 and 4:2:2).
    pub subsampled_x: bool,
    /// Whether a chroma sample covers two luma rows (4:2:0).
    pub subsampled_y: bool,
}

/// Converts a whole picture in any chroma format, with 8- to 16-bit samples,
/// to RGBA (issues #508 and #887): 4:2:0, 4:2:2 and 4:4:4 when `chroma` is
/// given, and monochrome with neutral chroma when it is `None`.
///
/// `matrix` is applied as the 8-bit kernel applies it. Only the scaling in front of it changes:
/// the 8-bit kernel's `8·Y` is `Y` at 11 bits, so a sample of up to 11 bits is
/// shifted up by `11 - BitDepth` and keeps every bit it was decoded with rather
/// than being rounded to 8 bits first, and a 12- to 16-bit sample is rounded
/// down to 11 bits. The offsets stay `128` and `1024`, which are 16 and 128 at
/// 11 bits. Each component is scaled by its own bit depth, since HEVC lets luma
/// and chroma differ. Subsampled chroma is repeated over the luma samples it
/// covers, as the 4:2:0 kernels do.
///
/// This runs on the scalar path only: these formats reach the software
/// decoders as fallbacks, and a vector kernel for them can follow if that ever
/// becomes a throughput path.
///
/// # Panics
/// Panics if either bit depth is outside `8..=16`, or if any plane or the
/// destination is too small for the dimensions.
#[allow(clippy::too_many_arguments)]
pub fn convert_high_bit_depth_yuv_to_rgba(
    matrix: StudioMatrix,
    luma: &[u16],
    luma_stride: usize,
    luma_bit_depth: u8,
    chroma: Option<ChromaPlanes<'_>>,
    width: usize,
    height: usize,
    rgba: &mut [u8],
    rgba_stride: usize,
) {
    assert!((8..=16).contains(&luma_bit_depth));
    if let Some(chroma) = &chroma {
        assert!((8..=16).contains(&chroma.bit_depth));
    }
    let chroma_width = chroma.as_ref().map_or(0, |chroma| {
        if chroma.subsampled_x {
            width.div_ceil(2)
        } else {
            width
        }
    });
    for y in 0..height {
        let luma_row = &luma[y * luma_stride..y * luma_stride + width];
        let chroma_rows = chroma.as_ref().map(|chroma| {
            let base = if chroma.subsampled_y { y / 2 } else { y } * chroma.stride;
            (
                &chroma.cb[base..base + chroma_width],
                &chroma.cr[base..base + chroma_width],
                chroma.bit_depth,
                usize::from(chroma.subsampled_x),
            )
        });
        let out_row = &mut rgba[y * rgba_stride..y * rgba_stride + width * 4];
        for x in 0..width {
            let y_scaled = to_11_bits(i32::from(luma_row[x]), luma_bit_depth) - 128;
            let (u_scaled, v_scaled) = match chroma_rows {
                Some((cb_row, cr_row, bit_depth, shift)) => (
                    to_11_bits(i32::from(cb_row[x >> shift]), bit_depth) - 1024,
                    to_11_bits(i32::from(cr_row[x >> shift]), bit_depth) - 1024,
                ),
                None => (0, 0),
            };
            matrix.pixel(y_scaled, u_scaled, v_scaled, &mut out_row[x * 4..x * 4 + 4]);
        }
    }
}

/// A `bit_depth`-bit sample on the 11-bit scale the matrix works at: shifted
/// up when it has fewer bits, and rounded to nearest when it has more.
fn to_11_bits(sample: i32, bit_depth: u8) -> i32 {
    if bit_depth <= 11 {
        sample << (11 - bit_depth)
    } else {
        let shift = bit_depth - 11;
        (sample + (1 << (shift - 1))) >> shift
    }
}

/// The decoder's Q16 fixed-point multiply: a full-width product, then an
/// arithmetic shift back down.
pub fn multiply_high(left: i32, right: i32) -> i32 {
    left.saturating_mul(right) >> 16
}

/// The §C.3 style clip to the 8-bit output range.
pub fn clip_u8(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// Four pixels per step in `i32` lanes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn convert_row_neon(
    matrix: &StudioMatrix,
    luma: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u8],
) {
    /// `[a, b] -> [a, a, b, b]`: the 4:2:0 horizontal chroma upsample of
    /// the two samples at `pair`, widened to `i32`.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn duplicate(pair: *const u16) -> int32x4_t {
        // SAFETY: the caller guarantees two readable samples at `pair`.
        let samples = unsafe { vld1_lane_u16::<1>(pair.add(1), vld1_dup_u16(pair)) };
        vreinterpretq_s32_u32(vmovl_u16(vzip1_u16(samples, samples)))
    }
    /// `(value · coefficient) >> 16`, lane-wise.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn multiply_high_lanes(value: int32x4_t, coefficient: i32) -> int32x4_t {
        vshrq_n_s32(vmulq_s32(value, vdupq_n_s32(coefficient)), 16)
    }

    let width = luma.len();
    let zero = vdupq_n_s32(0);
    let max = vdupq_n_s32(255);
    let mut x = 0;
    while x + 4 <= width {
        unsafe {
            let y_scaled = vsubq_s32(
                vshlq_n_s32(
                    vreinterpretq_s32_u32(vmovl_u16(vld1_u16(luma.as_ptr().add(x)))),
                    3,
                ),
                vdupq_n_s32(128),
            );
            let u_scaled = vsubq_s32(
                vshlq_n_s32(duplicate(cb.as_ptr().add(x / 2)), 3),
                vdupq_n_s32(1024),
            );
            let v_scaled = vsubq_s32(
                vshlq_n_s32(duplicate(cr.as_ptr().add(x / 2)), 3),
                vdupq_n_s32(1024),
            );
            let y_term = multiply_high_lanes(y_scaled, matrix.y);
            let clip = |value| vminq_s32(vmaxq_s32(value, zero), max);
            let red = clip(vaddq_s32(
                y_term,
                multiply_high_lanes(v_scaled, matrix.v_to_r),
            ));
            let green = clip(vaddq_s32(
                vaddq_s32(y_term, multiply_high_lanes(u_scaled, matrix.u_to_g)),
                multiply_high_lanes(v_scaled, matrix.v_to_g),
            ));
            let blue = clip(vaddq_s32(
                y_term,
                multiply_high_lanes(u_scaled, matrix.u_to_b),
            ));
            let packed = vorrq_s32(
                vorrq_s32(red, vshlq_n_s32(green, 8)),
                vorrq_s32(vshlq_n_s32(blue, 16), vdupq_n_s32(OPAQUE)),
            );
            vst1q_u8(out.as_mut_ptr().add(x * 4), vreinterpretq_u8_s32(packed));
        }
        x += 4;
    }
    convert_row_scalar(matrix, luma, cb, cr, out, x);
}

/// Four pixels per step in `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_row_sse41(
    matrix: &StudioMatrix,
    luma: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u8],
) {
    /// `[a, b] -> [a, a, b, b]`: the 4:2:0 horizontal chroma upsample.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn duplicate(pair: *const u16) -> __m128i {
        // SAFETY: the caller guarantees two readable samples at `pair`.
        let bits = unsafe { pair.cast::<i32>().read_unaligned() };
        _mm_shuffle_epi32(_mm_cvtepu16_epi32(_mm_cvtsi32_si128(bits)), 0b01_01_00_00)
    }
    /// `(value · coefficient) >> 16`, lane-wise.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn multiply_high_lanes(value: __m128i, coefficient: i32) -> __m128i {
        _mm_srai_epi32(_mm_mullo_epi32(value, _mm_set1_epi32(coefficient)), 16)
    }

    let width = luma.len();
    let zero = _mm_setzero_si128();
    let max = _mm_set1_epi32(255);
    let mut x = 0;
    while x + 4 <= width {
        unsafe {
            let y_scaled = _mm_sub_epi32(
                _mm_slli_epi32(
                    _mm_cvtepu16_epi32(_mm_loadl_epi64(luma.as_ptr().add(x).cast())),
                    3,
                ),
                _mm_set1_epi32(128),
            );
            let u_scaled = _mm_sub_epi32(
                _mm_slli_epi32(duplicate(cb.as_ptr().add(x / 2)), 3),
                _mm_set1_epi32(1024),
            );
            let v_scaled = _mm_sub_epi32(
                _mm_slli_epi32(duplicate(cr.as_ptr().add(x / 2)), 3),
                _mm_set1_epi32(1024),
            );
            let y_term = multiply_high_lanes(y_scaled, matrix.y);
            let clip = |value| _mm_min_epi32(_mm_max_epi32(value, zero), max);
            let red = clip(_mm_add_epi32(
                y_term,
                multiply_high_lanes(v_scaled, matrix.v_to_r),
            ));
            let green = clip(_mm_add_epi32(
                _mm_add_epi32(y_term, multiply_high_lanes(u_scaled, matrix.u_to_g)),
                multiply_high_lanes(v_scaled, matrix.v_to_g),
            ));
            let blue = clip(_mm_add_epi32(
                y_term,
                multiply_high_lanes(u_scaled, matrix.u_to_b),
            ));
            let packed = _mm_or_si128(
                _mm_or_si128(red, _mm_slli_epi32(green, 8)),
                _mm_or_si128(_mm_slli_epi32(blue, 16), _mm_set1_epi32(OPAQUE)),
            );
            _mm_storeu_si128(out.as_mut_ptr().add(x * 4).cast(), packed);
        }
        x += 4;
    }
    convert_row_scalar(matrix, luma, cb, cr, out, x);
}

/// Eight pixels per step in `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn convert_row_avx2(
    matrix: &StudioMatrix,
    luma: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u8],
) {
    /// `[a, b, c, d] -> [a, a, b, b, c, c, d, d]`: the horizontal upsample.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn duplicate(quad: *const u16, pattern: __m256i) -> __m256i {
        unsafe {
            _mm256_permutevar8x32_epi32(
                _mm256_broadcastsi128_si256(_mm_cvtepu16_epi32(_mm_loadl_epi64(quad.cast()))),
                pattern,
            )
        }
    }
    /// `(value · coefficient) >> 16`, lane-wise.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn multiply_high_lanes(value: __m256i, coefficient: i32) -> __m256i {
        _mm256_srai_epi32(
            _mm256_mullo_epi32(value, _mm256_set1_epi32(coefficient)),
            16,
        )
    }

    let width = luma.len();
    let pattern = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    let zero = _mm256_setzero_si256();
    let max = _mm256_set1_epi32(255);
    let mut x = 0;
    while x + 8 <= width {
        unsafe {
            let y_scaled = _mm256_sub_epi32(
                _mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(luma.as_ptr().add(x).cast())),
                    3,
                ),
                _mm256_set1_epi32(128),
            );
            let u_scaled = _mm256_sub_epi32(
                _mm256_slli_epi32(duplicate(cb.as_ptr().add(x / 2), pattern), 3),
                _mm256_set1_epi32(1024),
            );
            let v_scaled = _mm256_sub_epi32(
                _mm256_slli_epi32(duplicate(cr.as_ptr().add(x / 2), pattern), 3),
                _mm256_set1_epi32(1024),
            );
            let y_term = multiply_high_lanes(y_scaled, matrix.y);
            let clip = |value| _mm256_min_epi32(_mm256_max_epi32(value, zero), max);
            let red = clip(_mm256_add_epi32(
                y_term,
                multiply_high_lanes(v_scaled, matrix.v_to_r),
            ));
            let green = clip(_mm256_add_epi32(
                _mm256_add_epi32(y_term, multiply_high_lanes(u_scaled, matrix.u_to_g)),
                multiply_high_lanes(v_scaled, matrix.v_to_g),
            ));
            let blue = clip(_mm256_add_epi32(
                y_term,
                multiply_high_lanes(u_scaled, matrix.u_to_b),
            ));
            let packed = _mm256_or_si256(
                _mm256_or_si256(red, _mm256_slli_epi32(green, 8)),
                _mm256_or_si256(_mm256_slli_epi32(blue, 16), _mm256_set1_epi32(OPAQUE)),
            );
            _mm256_storeu_si256(out.as_mut_ptr().add(x * 4).cast(), packed);
        }
        x += 8;
    }
    convert_row_scalar(matrix, luma, cb, cr, out, x);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColorRange;
    use crate::frame::MatrixCoefficients;
    use crate::simd::{self, SimdIsa};
    use crate::yuv_to_rgba::Conversion;

    const MATRICES: [StudioMatrix; 3] = [
        StudioMatrix::BT601,
        StudioMatrix::BT709,
        StudioMatrix::BT2020_NCL,
    ];

    /// Issue #1021: every table is its matrix's `Kr`/`Kb` derivation in Q16 on the 11-bit
    /// scale, rounded to nearest, which for BT.601 is the table the kernels always used.
    #[test]
    fn every_matrix_table_is_derived_from_its_kr_and_kb() {
        for (table, matrix) in [
            (StudioMatrix::BT601, MatrixCoefficients::Bt601),
            (StudioMatrix::BT709, MatrixCoefficients::Bt709),
            (StudioMatrix::BT2020_NCL, MatrixCoefficients::Bt2020Ncl),
        ] {
            let (kr, kb) = matrix.kr_kb();
            let kg = 1.0 - kr - kb;
            let q16 = |value: f64| (value * 8192.0).round() as i32;
            let v_to_r = 2.0 * (1.0 - kr) * 255.0 / 224.0;
            let u_to_b = 2.0 * (1.0 - kb) * 255.0 / 224.0;
            assert_eq!(
                table,
                StudioMatrix {
                    y: q16(255.0 / 219.0),
                    v_to_r: q16(v_to_r),
                    u_to_g: q16(-kb * u_to_b / kg),
                    v_to_g: q16(-kr * v_to_r / kg),
                    u_to_b: q16(u_to_b),
                },
                "{matrix:?}"
            );
        }
        assert_eq!(
            StudioMatrix::from_matrix_coefficients(1),
            StudioMatrix::BT709
        );
        assert_eq!(
            StudioMatrix::from_matrix_coefficients(9),
            StudioMatrix::BT2020_NCL
        );
        for unsupported in [0, 2, 5, 6, 10, 255] {
            assert_eq!(
                StudioMatrix::from_matrix_coefficients(unsupported),
                StudioMatrix::BT601
            );
        }
    }

    /// Issue #1021: each matrix's fixed-point pixels stay within three output steps of the
    /// `f64` limited-range conversion the AV1 and VP9 decoders define, over a grid that covers
    /// the whole sample range. Each `>> 16` floors, and green sums three floored products.
    #[test]
    fn every_matrix_converts_within_three_steps_of_the_f64_reference() {
        for (table, matrix) in [
            (StudioMatrix::BT601, MatrixCoefficients::Bt601),
            (StudioMatrix::BT709, MatrixCoefficients::Bt709),
            (StudioMatrix::BT2020_NCL, MatrixCoefficients::Bt2020Ncl),
        ] {
            let reference = Conversion::new(ColorRange::Limited, matrix);
            let mut worst = 0;
            for y in (0..=255_u16).step_by(3) {
                for cb in (0..=255_u16).step_by(5) {
                    for cr in (0..=255_u16).step_by(7) {
                        let mut pixel = [0_u8; 4];
                        convert_yuv420_to_rgba_with(
                            Isa::Scalar,
                            table,
                            &[y],
                            1,
                            &[cb],
                            &[cr],
                            1,
                            1,
                            1,
                            &mut pixel,
                            4,
                        );
                        let expected = reference.reference(y as u8, cb as u8, cr as u8);
                        for (got, want) in pixel[..3].iter().zip(expected) {
                            worst = worst.max(got.abs_diff(want));
                        }
                    }
                }
            }
            assert!(worst <= 3, "{matrix:?} is {worst} steps from the reference");
        }
    }

    /// Every available backend against the scalar reference, over content that
    /// exercises the clip on both ends and both chroma parities.
    fn planes(width: usize, height: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>, usize) {
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);
        let mut luma = vec![0; width * height];
        for (index, sample) in luma.iter_mut().enumerate() {
            // A ramp that reaches both 0 and 255, so the clip is live.
            *sample = ((index * 7) % 256) as u16;
        }
        let mut cb = vec![0; chroma_width * chroma_height];
        let mut cr = vec![0; chroma_width * chroma_height];
        for (index, sample) in cb.iter_mut().enumerate() {
            *sample = ((index * 13) % 256) as u16;
        }
        for (index, sample) in cr.iter_mut().enumerate() {
            *sample = (255 - (index * 11) % 256) as u16;
        }
        (luma, cb, cr, chroma_width)
    }

    fn convert(isa: Isa, width: usize, height: usize) -> Vec<u8> {
        convert_in(isa, StudioMatrix::BT601, width, height)
    }

    fn convert_in(isa: Isa, matrix: StudioMatrix, width: usize, height: usize) -> Vec<u8> {
        let (luma, cb, cr, chroma_width) = planes(width, height);
        let mut rgba = vec![0_u8; width * height * 4];
        convert_yuv420_to_rgba_with(
            isa,
            matrix,
            &luma,
            width,
            &cb,
            &cr,
            chroma_width,
            width,
            height,
            &mut rgba,
            width * 4,
        );
        rgba
    }

    #[test]
    fn every_backend_is_bit_exact_with_the_scalar_reference() {
        // Widths that leave a tail for the 4-lane and the 8-lane kernels, and
        // odd widths where the last pixel's chroma column is a half sample.
        for width in [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64] {
            for height in [1, 2, 3, 8] {
                for matrix in MATRICES {
                    let reference = convert_in(Isa::Scalar, matrix, width, height);
                    for isa in backends() {
                        assert_eq!(
                            convert_in(isa, matrix, width, height),
                            reference,
                            "{isa:?} diverged at {width}x{height} with {matrix:?}"
                        );
                    }
                }
            }
        }
    }

    fn backends() -> Vec<Isa> {
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut isas = vec![Isa::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("sse4.1") {
                isas.push(Isa::Sse41);
            }
            if is_x86_feature_detected!("avx2") {
                isas.push(Isa::Avx2);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            isas.push(Isa::Neon);
        }
        isas
    }

    #[test]
    fn the_alpha_channel_is_opaque_and_the_clip_saturates() {
        // Y = 255 with neutral chroma is the top of the range; Y = 0 is the
        // bottom, and both have to land on the clip rather than wrap.
        for (luma_sample, expected) in [(0_u16, 0_u8), (255, 255)] {
            let mut rgba = [0_u8; 4 * 4];
            convert_yuv420_to_rgba_with(
                detected_isa(),
                StudioMatrix::BT601,
                &[luma_sample; 4],
                4,
                &[128; 2],
                &[128; 2],
                2,
                4,
                1,
                &mut rgba,
                16,
            );
            for pixel in rgba.chunks_exact(4) {
                assert_eq!(pixel[0], expected);
                assert_eq!(pixel[3], 255, "alpha is always opaque");
            }
        }
    }

    #[test]
    fn a_10_bit_sample_converts_like_the_8_bit_sample_it_widens() {
        // `4·v` at 10 bits is exactly `v` at 8 bits, so both kernels have to agree on it; the
        // same content with its two low bits set is then allowed to differ, which is the
        // precision the 10-bit kernel keeps.
        let (width, height) = (9, 3);
        let (luma, cb, cr, chroma_width) = planes(width, height);
        let reference = convert(Isa::Scalar, width, height);
        let widen = |plane: &[u16], low: u16| plane.iter().map(|v| v * 4 + low).collect::<Vec<_>>();
        let mut rgba = vec![0_u8; width * height * 4];
        convert_high_bit_depth_yuv420_to_rgba(
            StudioMatrix::BT601,
            &widen(&luma, 0),
            width,
            10,
            &widen(&cb, 0),
            &widen(&cr, 0),
            chroma_width,
            10,
            width,
            height,
            &mut rgba,
            width * 4,
        );
        assert_eq!(rgba, reference);

        convert_high_bit_depth_yuv420_to_rgba(
            StudioMatrix::BT601,
            &widen(&luma, 3),
            width,
            10,
            &widen(&cb, 3),
            &widen(&cr, 3),
            chroma_width,
            10,
            width,
            height,
            &mut rgba,
            width * 4,
        );
        assert_ne!(rgba, reference);
        assert!(rgba.chunks_exact(4).all(|pixel| pixel[3] == 255));
    }

    /// Issue #887: 4:2:2 and 4:4:4 chroma repeated out of the same 4:2:0 content convert to the
    /// 4:2:0 kernel's pixels, a 12-bit sample rounds to the 11-bit scale the 10-bit one shifts
    /// to, and monochrome converts with neutral chroma.
    #[test]
    fn every_chroma_format_converts_like_the_4_2_0_content_it_repeats() {
        let (width, height) = (9, 3);
        let (luma, cb, cr, chroma_width) = planes(width, height);
        let reference = convert(Isa::Scalar, width, height);
        let convert_with = |luma: &[u16], luma_bit_depth, chroma: Option<ChromaPlanes<'_>>| {
            let mut rgba = vec![0_u8; width * height * 4];
            convert_high_bit_depth_yuv_to_rgba(
                StudioMatrix::BT601,
                luma,
                width,
                luma_bit_depth,
                chroma,
                width,
                height,
                &mut rgba,
                width * 4,
            );
            rgba
        };
        // Each 4:2:0 chroma sample repeated over the columns and rows it covers.
        let repeat = |plane: &[u16], subsampled_y: bool| {
            let rows = if subsampled_y {
                height.div_ceil(2)
            } else {
                height
            };
            let mut out = Vec::with_capacity(width * rows);
            for row in 0..rows {
                let source = if subsampled_y { row } else { row / 2 };
                for column in 0..width {
                    out.push(plane[source * chroma_width + column / 2]);
                }
            }
            out
        };
        let (cb_444, cr_444) = (repeat(&cb, false), repeat(&cr, false));
        let full = ChromaPlanes {
            cb: &cb_444,
            cr: &cr_444,
            stride: width,
            bit_depth: 8,
            subsampled_x: false,
            subsampled_y: false,
        };
        assert_eq!(convert_with(&luma, 8, Some(full)), reference, "4:4:4");
        let (cb_422, cr_422) = (
            (0..height)
                .flat_map(|row| cb[(row / 2) * chroma_width..][..chroma_width].to_vec())
                .collect::<Vec<_>>(),
            (0..height)
                .flat_map(|row| cr[(row / 2) * chroma_width..][..chroma_width].to_vec())
                .collect::<Vec<_>>(),
        );
        let horizontal = ChromaPlanes {
            cb: &cb_422,
            cr: &cr_422,
            stride: chroma_width,
            bit_depth: 8,
            subsampled_x: true,
            subsampled_y: false,
        };
        assert_eq!(convert_with(&luma, 8, Some(horizontal)), reference, "4:2:2");

        let widen =
            |plane: &[u16], factor: u16| plane.iter().map(|v| v * factor).collect::<Vec<_>>();
        let (cb_12, cr_12) = (widen(&cb_444, 16), widen(&cr_444, 16));
        let twelve = ChromaPlanes {
            cb: &cb_12,
            cr: &cr_12,
            bit_depth: 12,
            ..full
        };
        assert_eq!(
            convert_with(&widen(&luma, 16), 12, Some(twelve)),
            reference,
            "12-bit"
        );

        let neutral = vec![128; width * height];
        let gray = ChromaPlanes {
            cb: &neutral,
            cr: &neutral,
            ..full
        };
        assert_eq!(
            convert_with(&luma, 8, None),
            convert_with(&luma, 8, Some(gray))
        );
    }

    #[test]
    fn the_override_reaches_this_kernel() {
        let _guard = simd::test_lock();
        for isa in simd::available() {
            simd::set_override(Some(isa));
            let expected = match isa {
                SimdIsa::Scalar => Isa::Scalar,
                #[cfg(target_arch = "x86_64")]
                SimdIsa::Sse41 => Isa::Sse41,
                #[cfg(target_arch = "x86_64")]
                SimdIsa::Avx2 => Isa::Avx2,
                #[cfg(target_arch = "aarch64")]
                SimdIsa::Neon => Isa::Neon,
                #[allow(unreachable_patterns)]
                _ => Isa::Scalar,
            };
            assert_eq!(detected_isa(), expected, "{}", isa.name());
        }
        simd::set_override(None);
    }
}
