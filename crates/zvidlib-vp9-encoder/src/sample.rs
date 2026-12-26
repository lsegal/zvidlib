//! The sample type of the encoder's pictures: `u8` for 8-bit (profile 0)
//! streams and `u16` for 10-bit (profile 2) ones.
//!
//! The frame encoder is generic over it. 8-bit samples run the kernels of
//! [`super::simd`], exactly as the encoder did before it took 10-bit input,
//! so a profile 0 stream codes the same either way. 10-bit samples run the
//! scalar forms here, which are the 8-bit kernels with the clipping range
//! scaled to the bit depth, as libvpx's `vpx_highbd_*` functions are. The
//! decoder's [`Pixel`] supplies the reconstruction kernels (inverse
//! transforms and the loop filter) for both.

use zvidlib_vp9_decoder::vp9_dec::pixel::Pixel;

use super::simd;
use super::tables::{
    AC_QLOOKUP, AC_QLOOKUP_10, CAT6_PROBS, CAT6_PROBS_10, DC_QLOOKUP, DC_QLOOKUP_10,
};

/// One sample of an encoder picture.
pub(super) trait Sample: Pixel {
    /// The bit depth the frame header signals.
    const BIT_DEPTH: u8;
    /// The `CAT6` token's extra-bit probabilities at this bit depth.
    const CAT6_PROBS: &'static [u8];
    /// The quantizer steps by quantizer index (`dc_qlookup`/`ac_qlookup`
    /// for the bit depth).
    const DC_QLOOKUP: &'static [i32; 256];
    const AC_QLOOKUP: &'static [i32; 256];

    /// The largest sample value.
    #[inline]
    fn max_sample() -> i32 {
        (1 << Self::BIT_DEPTH) - 1
    }

    /// The largest dequantized coefficient magnitude: VP9 requires every one
    /// to fit `8 + BitDepth` signed bits.
    #[inline]
    fn max_dequantized() -> i32 {
        (1 << (7 + Self::BIT_DEPTH)) - 1
    }

    /// The middle of the sample range, and the value an intra edge that is
    /// not available stands one below (above) or one above (left) of.
    #[inline]
    fn middle() -> i32 {
        1 << (Self::BIT_DEPTH - 1)
    }

    /// [`simd::sad`] over samples of this type.
    fn sad(
        source: &[Self],
        source_stride: usize,
        reference: &[Self],
        reference_stride: usize,
        size: usize,
        limit: u32,
    ) -> u32;

    /// [`simd::sse`] over samples of this type.
    fn sse(
        a: &[Self],
        a_stride: usize,
        b: &[Self],
        b_stride: usize,
        width: usize,
        height: usize,
    ) -> u64;

    /// [`simd::residual`] over samples of this type.
    fn residual(
        source: &[Self],
        source_stride: usize,
        prediction: &[Self],
        prediction_stride: usize,
        n: usize,
        output: &mut [i32],
    ) -> u64;

    /// [`simd::predict_tm`] over samples of this type.
    fn predict_tm(
        block: &mut [Self],
        stride: usize,
        size: usize,
        above: &[Self],
        left: &[Self],
        above_left: Self,
    );

    /// [`simd::convolve8`] over samples of this type.
    #[allow(clippy::too_many_arguments)]
    fn convolve8(
        window: &[Self],
        window_stride: usize,
        w: usize,
        h: usize,
        filter_x: &[i32],
        filter_y: &[i32],
        intermediate: &mut [Self],
        output: &mut [Self],
    );

    /// [`simd::forward_transform_4x4`] of a residual of this bit depth.
    fn forward_transform_4x4(
        residual: &[i32],
        vertical_adst: bool,
        horizontal_adst: bool,
    ) -> [i32; 16];

    /// Four samples folded into one word, for hashing a prediction.
    fn word(samples: &[Self]) -> u64;
}

impl Sample for u8 {
    const BIT_DEPTH: u8 = 8;
    const CAT6_PROBS: &'static [u8] = &CAT6_PROBS;
    const DC_QLOOKUP: &'static [i32; 256] = &DC_QLOOKUP;
    const AC_QLOOKUP: &'static [i32; 256] = &AC_QLOOKUP;

    #[inline]
    fn sad(
        source: &[Self],
        source_stride: usize,
        reference: &[Self],
        reference_stride: usize,
        size: usize,
        limit: u32,
    ) -> u32 {
        simd::sad(
            source,
            source_stride,
            reference,
            reference_stride,
            size,
            limit,
        )
    }

    #[inline]
    fn sse(
        a: &[Self],
        a_stride: usize,
        b: &[Self],
        b_stride: usize,
        width: usize,
        height: usize,
    ) -> u64 {
        simd::sse(a, a_stride, b, b_stride, width, height)
    }

    #[inline]
    fn residual(
        source: &[Self],
        source_stride: usize,
        prediction: &[Self],
        prediction_stride: usize,
        n: usize,
        output: &mut [i32],
    ) -> u64 {
        simd::residual(
            source,
            source_stride,
            prediction,
            prediction_stride,
            n,
            output,
        )
    }

    #[inline]
    fn predict_tm(
        block: &mut [Self],
        stride: usize,
        size: usize,
        above: &[Self],
        left: &[Self],
        above_left: Self,
    ) {
        simd::predict_tm(block, stride, size, above, left, above_left);
    }

    #[inline]
    fn convolve8(
        window: &[Self],
        window_stride: usize,
        w: usize,
        h: usize,
        filter_x: &[i32],
        filter_y: &[i32],
        intermediate: &mut [Self],
        output: &mut [Self],
    ) {
        simd::convolve8(
            window,
            window_stride,
            w,
            h,
            filter_x,
            filter_y,
            intermediate,
            output,
        );
    }

    #[inline]
    fn forward_transform_4x4(
        residual: &[i32],
        vertical_adst: bool,
        horizontal_adst: bool,
    ) -> [i32; 16] {
        simd::forward_transform_4x4(residual, vertical_adst, horizontal_adst)
    }

    #[inline]
    fn word(samples: &[Self]) -> u64 {
        u64::from(u32::from_le_bytes(
            samples.try_into().expect("four samples"),
        ))
    }
}

impl Sample for u16 {
    const BIT_DEPTH: u8 = 10;
    const CAT6_PROBS: &'static [u8] = &CAT6_PROBS_10;
    const DC_QLOOKUP: &'static [i32; 256] = &DC_QLOOKUP_10;
    const AC_QLOOKUP: &'static [i32; 256] = &AC_QLOOKUP_10;

    fn sad(
        source: &[Self],
        source_stride: usize,
        reference: &[Self],
        reference_stride: usize,
        size: usize,
        limit: u32,
    ) -> u32 {
        let mut sad = 0_u32;
        for row in 0..size {
            sad += source[row * source_stride..][..size]
                .iter()
                .zip(&reference[row * reference_stride..][..size])
                .map(|(&a, &b)| u32::from(a.abs_diff(b)))
                .sum::<u32>();
            if sad >= limit {
                return sad;
            }
        }
        sad
    }

    fn sse(
        a: &[Self],
        a_stride: usize,
        b: &[Self],
        b_stride: usize,
        width: usize,
        height: usize,
    ) -> u64 {
        (0..height)
            .map(|row| {
                a[row * a_stride..][..width]
                    .iter()
                    .zip(&b[row * b_stride..][..width])
                    .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
                    .sum::<u64>()
            })
            .sum()
    }

    fn residual(
        source: &[Self],
        source_stride: usize,
        prediction: &[Self],
        prediction_stride: usize,
        n: usize,
        output: &mut [i32],
    ) -> u64 {
        let mut error = 0_u64;
        for row in 0..n {
            let source = &source[row * source_stride..][..n];
            let prediction = &prediction[row * prediction_stride..][..n];
            for ((&source, &predicted), output) in source
                .iter()
                .zip(prediction)
                .zip(&mut output[row * n..][..n])
            {
                let difference = i32::from(source) - i32::from(predicted);
                *output = difference;
                error += (difference * difference) as u64;
            }
        }
        error
    }

    fn predict_tm(
        block: &mut [Self],
        stride: usize,
        size: usize,
        above: &[Self],
        left: &[Self],
        above_left: Self,
    ) {
        let max = Self::max_sample();
        for (row, &left) in left[..size].iter().enumerate() {
            let output = &mut block[row * stride..][..size];
            for (output, &above) in output.iter_mut().zip(above) {
                *output = (i32::from(left) + i32::from(above) - i32::from(above_left)).clamp(0, max)
                    as u16;
            }
        }
    }

    fn convolve8(
        window: &[Self],
        window_stride: usize,
        w: usize,
        h: usize,
        filter_x: &[i32],
        filter_y: &[i32],
        intermediate: &mut [Self],
        output: &mut [Self],
    ) {
        if w == 0 || h == 0 {
            return;
        }
        let max = Self::max_sample();
        let tap = |sum: i32| ((sum + 64) >> 7).clamp(0, max) as u16;
        // Rows `rows` of `w` outputs, row stride `w`, from `source`.
        let filter_rows = |source: &[u16], rows: usize, output: &mut [u16]| {
            for row in 0..rows {
                let source = &source[row * window_stride..];
                for (column, output) in output[row * w..][..w].iter_mut().enumerate() {
                    *output = tap((0..8)
                        .map(|k| filter_x[k] * i32::from(source[column + k]))
                        .sum());
                }
            }
        };
        let filter_columns = |source: &[u16], stride: usize, output: &mut [u16]| {
            for row in 0..h {
                for (column, output) in output[row * w..][..w].iter_mut().enumerate() {
                    *output = tap((0..8)
                        .map(|k| filter_y[k] * i32::from(source[(row + k) * stride + column]))
                        .sum());
                }
            }
        };
        let identity = |filter: &[i32]| filter[..8] == [0, 0, 0, 128, 0, 0, 0, 0];
        if identity(filter_y) {
            filter_rows(&window[3 * window_stride..], h, output);
        } else if identity(filter_x) {
            filter_columns(&window[3..], window_stride, output);
        } else {
            let intermediate = &mut intermediate[..(h + 7) * w];
            filter_rows(window, h + 7, intermediate);
            filter_columns(intermediate, w, output);
        }
    }

    fn forward_transform_4x4(
        residual: &[i32],
        vertical_adst: bool,
        horizontal_adst: bool,
    ) -> [i32; 16] {
        // The vector arms compute in `i32` lanes, which only 8-bit residuals
        // stay inside; the scalar reference computes in `i64`.
        super::dsp::forward_transform_4x4_scalar(residual, vertical_adst, horizontal_adst)
    }

    #[inline]
    fn word(samples: &[Self]) -> u64 {
        samples
            .iter()
            .fold(0, |word, &sample| (word << 16) | u64::from(sample))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic sequence of samples below `max`.
    fn samples(count: usize, seed: u32, max: u32) -> Vec<u16> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) % (max + 1)) as u16
            })
            .collect()
    }

    #[test]
    fn ten_bit_kernels_match_the_eight_bit_ones_on_eight_bit_values() {
        // On values from 64 through 191 not even the filters' overshoot
        // reaches either bit depth's clipping, so the 10-bit forms give what
        // the 8-bit ones do.
        let stride = 80;
        let a16: Vec<u16> = samples(stride * 72, 1, 127)
            .iter()
            .map(|v| v + 64)
            .collect();
        let b16: Vec<u16> = samples(stride * 72, 2, 127)
            .iter()
            .map(|v| v + 64)
            .collect();
        let a8: Vec<u8> = a16.iter().map(|&v| v as u8).collect();
        let b8: Vec<u8> = b16.iter().map(|&v| v as u8).collect();
        for size in [4, 8, 16, 32, 64] {
            assert_eq!(
                u16::sad(&a16, stride, &b16, stride, size, u32::MAX),
                u8::sad(&a8, stride, &b8, stride, size, u32::MAX)
            );
            assert_eq!(
                u16::sse(&a16, stride, &b16, stride, size, size),
                u8::sse(&a8, stride, &b8, stride, size, size)
            );
        }
        for n in [4, 8, 16, 32] {
            let (mut r8, mut r16) = (vec![0; n * n], vec![0; n * n]);
            assert_eq!(
                u16::residual(&a16, stride, &b16, stride, n, &mut r16),
                u8::residual(&a8, stride, &b8, stride, n, &mut r8)
            );
            assert_eq!(r8, r16);
        }
        let kernels = &super::super::tables::SUBPEL_FILTERS_REGULAR;
        for (fx, fy) in [(0, 5), (7, 0), (3, 11), (15, 8)] {
            let (filter_x, filter_y) = (&kernels[fx * 8..][..8], &kernels[fy * 8..][..8]);
            let (w, h) = (16, 16);
            let (mut i8, mut i16) = (vec![0_u8; (h + 7) * w], vec![0_u16; (h + 7) * w]);
            let (mut o8, mut o16) = (vec![0_u8; w * h], vec![0_u16; w * h]);
            u8::convolve8(&a8, stride, w, h, filter_x, filter_y, &mut i8, &mut o8);
            u16::convolve8(&a16, stride, w, h, filter_x, filter_y, &mut i16, &mut o16);
            assert!(o8.iter().zip(&o16).all(|(&a, &b)| u16::from(a) == b));
        }
    }

    #[test]
    fn ten_bit_kernels_clip_to_ten_bits() {
        let stride = 24;
        let mut block = vec![0_u16; stride * 4];
        u16::predict_tm(&mut block, stride, 4, &[1023; 4], &[1023; 4], 0);
        assert!(block[..4].iter().all(|&v| v == 1023));
        u16::predict_tm(&mut block, stride, 4, &[0; 4], &[0; 4], 1023);
        assert!(block[..4].iter().all(|&v| v == 0));
        // A sharp edge rings past the range, which the filter clips.
        let window: Vec<u16> = (0..stride * 16)
            .map(|i| if i % stride < 6 { 1023 } else { 0 })
            .collect();
        let kernels = &super::super::tables::SUBPEL_FILTERS_REGULAR;
        let mut intermediate = vec![0; 15 * 8];
        let mut output = vec![0; 8 * 8];
        u16::convolve8(
            &window,
            stride,
            8,
            8,
            &kernels[8 * 8..][..8],
            &kernels[0..8],
            &mut intermediate,
            &mut output,
        );
        assert!(output.iter().all(|&v| v <= 1023));
        assert!(output.contains(&1023));
        assert_eq!(u16::max_dequantized(), 131_071);
        assert_eq!(u8::max_dequantized(), 32_767);
    }
}
