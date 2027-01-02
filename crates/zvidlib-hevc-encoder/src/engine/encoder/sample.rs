//! The sample type the lossy writer is generic over, and through it the bit
//! depth and chroma format: `u8` codes HEVC Main (8-bit 4:2:0), `u16` codes
//! HEVC Main 10 (10-bit 4:2:0), and [`RextSample`] codes the Format Range
//! Extensions profiles at 8, 10 or 12 bits in 4:2:0, 4:2:2 or 4:4:4.
//!
//! The writer's per-sample arithmetic is the same at either depth: §8.6.6
//! reconstruction clips to `( 1 << BitDepth ) - 1`, §8.6.2 scaling adds
//! `QpBdOffset` to the quantizer, §8.7.3.2 band offset classifies by the top
//! five bits of a sample, and the transforms take the depth as a parameter.
//! What differs is the storage width and which distortion kernels run: `u8`
//! keeps the vector kernels [`super::rdcost`] and [`super::recon_simd`]
//! dispatch, so an 8-bit stream is byte-identical to what the writer coded
//! before it was generic, while `u16` runs their portable references, widened.

use super::bitwriter::BitWriter;
use super::rdcost;
use super::recon_simd::{self, BandStats, EdgeStats};

/// One plane sample of the picture being coded, at a fixed bit depth.
pub trait Sample:
    Copy + Clone + Default + PartialEq + Eq + core::fmt::Debug + Send + Sync + 'static
{
    /// `BitDepthY` and `BitDepthC`, which this writer keeps equal.
    const BIT_DEPTH: u8;
    /// `chroma_format_idc`: 1 for 4:2:0, 2 for 4:2:2 and 3 for 4:4:4. With
    /// `separate_color_plane_flag` always 0 it is also `ChromaArrayType`.
    const CHROMA_FORMAT_IDC: u8 = 1;
    /// `Log2( SubWidthC )`: 1 for 4:2:0 and 4:2:2, 0 for 4:4:4.
    const CHROMA_SHIFT_X: u32 = (Self::CHROMA_FORMAT_IDC < 3) as u32;
    /// `Log2( SubHeightC )`: 1 for 4:2:0, 0 for 4:2:2 and 4:4:4.
    const CHROMA_SHIFT_Y: u32 = (Self::CHROMA_FORMAT_IDC == 1) as u32;
    /// The largest sample value, `( 1 << BitDepth ) - 1`.
    const MAX_VALUE: i32 = (1 << Self::BIT_DEPTH) - 1;
    /// §7.4.3.2.1 `QpBdOffsetY`, `6 * bit_depth_luma_minus8`.
    const QP_BD_OFFSET: i32 = 6 * (Self::BIT_DEPTH as i32 - 8);
    /// The finest `SliceQpY` §7.4.7.1 allows at this depth, `-QpBdOffsetY`.
    const MIN_QP: i32 = -Self::QP_BD_OFFSET;
    /// How many bits squared error grows by over the 8-bit range,
    /// `2 * ( BitDepth - 8 )`: a sample difference at this depth is
    /// `1 << ( BitDepth - 8 )` times its 8-bit one.
    const DISTORTION_SHIFT: u32 = 2 * (Self::BIT_DEPTH as u32 - 8);

    /// The dimensions of a chroma plane of a `width` by `height` picture.
    fn chroma_dims(width: usize, height: usize) -> (usize, usize) {
        (
            width >> Self::CHROMA_SHIFT_X,
            height >> Self::CHROMA_SHIFT_Y,
        )
    }

    /// The sample as a signed value.
    fn to_i32(self) -> i32;

    /// `v` clipped to `0..=MAX_VALUE`, as §8.6.6 `Clip1` does.
    fn clip(v: i32) -> Self;

    /// Sum of absolute differences over a `w` by `h` block.
    fn sad(
        src: &[Self],
        src_stride: usize,
        pred: &[Self],
        pred_stride: usize,
        w: usize,
        h: usize,
    ) -> u32;

    /// Hadamard-transformed difference over a `w` by `h` block, as
    /// `rdcost::satd` defines it.
    fn satd(
        src: &[Self],
        src_stride: usize,
        pred: &[Self],
        pred_stride: usize,
        w: usize,
        h: usize,
    ) -> u32;

    /// `recon_simd::edge_offset_row` over source samples of this type.
    fn edge_offset_row(here: &[i32], a: &[i32], b: &[i32], src: &[Self], stats: &mut EdgeStats);

    /// `recon_simd::band_offset_rect` over source samples of this type.
    #[allow(clippy::too_many_arguments)]
    fn band_offset_rect(
        here: &[i32],
        here_stride: usize,
        src: &[Self],
        src_stride: usize,
        width: usize,
        height: usize,
        stats: &mut BandStats,
    );

    /// One row of §7.3.8.7 `pcm_sample_luma` / `pcm_sample_chroma` values,
    /// each `BitDepth` bits wide.
    fn put_pcm_row(w: &mut BitWriter, row: &[Self]);
}

impl Sample for u8 {
    const BIT_DEPTH: u8 = 8;

    #[inline(always)]
    fn to_i32(self) -> i32 {
        i32::from(self)
    }

    #[inline(always)]
    fn clip(v: i32) -> Self {
        v.clamp(0, 255) as u8
    }

    #[inline]
    fn sad(
        src: &[u8],
        src_stride: usize,
        pred: &[u8],
        pred_stride: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        rdcost::sad(src, src_stride, pred, pred_stride, w, h)
    }

    #[inline]
    fn satd(
        src: &[u8],
        src_stride: usize,
        pred: &[u8],
        pred_stride: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        rdcost::satd(src, src_stride, pred, pred_stride, w, h)
    }

    #[inline]
    fn edge_offset_row(here: &[i32], a: &[i32], b: &[i32], src: &[u8], stats: &mut EdgeStats) {
        recon_simd::edge_offset_row(here, a, b, src, stats);
    }

    #[inline]
    fn band_offset_rect(
        here: &[i32],
        here_stride: usize,
        src: &[u8],
        src_stride: usize,
        width: usize,
        height: usize,
        stats: &mut BandStats,
    ) {
        recon_simd::band_offset_rect(here, here_stride, src, src_stride, width, height, stats);
    }

    #[inline]
    fn put_pcm_row(w: &mut BitWriter, row: &[u8]) {
        // `pcm_alignment_zero_bit` leaves the writer byte-aligned and the
        // samples are 8-bit, so a row is a contiguous byte run.
        w.put_bytes(row);
    }
}

impl Sample for u16 {
    const BIT_DEPTH: u8 = 10;

    #[inline(always)]
    fn to_i32(self) -> i32 {
        i32::from(self)
    }

    #[inline(always)]
    fn clip(v: i32) -> Self {
        v.clamp(0, Self::MAX_VALUE) as u16
    }

    fn sad(
        src: &[u16],
        src_stride: usize,
        pred: &[u16],
        pred_stride: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        rdcost::sad_scalar(src, src_stride, pred, pred_stride, w, h)
    }

    fn satd(
        src: &[u16],
        src_stride: usize,
        pred: &[u16],
        pred_stride: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        rdcost::satd_scalar(src, src_stride, pred, pred_stride, w, h)
    }

    fn edge_offset_row(here: &[i32], a: &[i32], b: &[i32], src: &[u16], stats: &mut EdgeStats) {
        recon_simd::edge_offset_row_scalar(here, a, b, src, stats);
    }

    fn band_offset_rect(
        here: &[i32],
        here_stride: usize,
        src: &[u16],
        src_stride: usize,
        width: usize,
        height: usize,
        stats: &mut BandStats,
    ) {
        for y in 0..height {
            recon_simd::band_offset_row_scalar(
                &here[y * here_stride..][..width],
                &src[y * src_stride..][..width],
                stats,
            );
        }
    }

    fn put_pcm_row(w: &mut BitWriter, row: &[u16]) {
        for &v in row {
            w.put_bits(u32::from(v), Self::BIT_DEPTH);
        }
    }
}

/// One sample of a Format Range Extensions stream (§A.3.5): `BIT_DEPTH` bits
/// (8, 10 or 12) in a 16-bit word, under `CHROMA_FORMAT_IDC` (1, 2 or 3).
///
/// Main and Main 10 keep `u8` and `u16`, which code 4:2:0 and which the
/// vector kernels serve; a Range Extensions stream runs the portable
/// references, as Main 10 does.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct RextSample<const BIT_DEPTH: u8, const CHROMA_FORMAT_IDC: u8>(pub u16);

impl<const D: u8, const C: u8> Sample for RextSample<D, C> {
    const BIT_DEPTH: u8 = D;
    const CHROMA_FORMAT_IDC: u8 = C;

    #[inline(always)]
    fn to_i32(self) -> i32 {
        i32::from(self.0)
    }

    #[inline(always)]
    fn clip(v: i32) -> Self {
        Self(v.clamp(0, Self::MAX_VALUE) as u16)
    }

    fn sad(
        src: &[Self],
        src_stride: usize,
        pred: &[Self],
        pred_stride: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        rdcost::sad_scalar(src, src_stride, pred, pred_stride, w, h)
    }

    fn satd(
        src: &[Self],
        src_stride: usize,
        pred: &[Self],
        pred_stride: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        rdcost::satd_scalar(src, src_stride, pred, pred_stride, w, h)
    }

    fn edge_offset_row(here: &[i32], a: &[i32], b: &[i32], src: &[Self], stats: &mut EdgeStats) {
        recon_simd::edge_offset_row_scalar(here, a, b, src, stats);
    }

    fn band_offset_rect(
        here: &[i32],
        here_stride: usize,
        src: &[Self],
        src_stride: usize,
        width: usize,
        height: usize,
        stats: &mut BandStats,
    ) {
        for y in 0..height {
            recon_simd::band_offset_row_scalar(
                &here[y * here_stride..][..width],
                &src[y * src_stride..][..width],
                stats,
            );
        }
    }

    fn put_pcm_row(w: &mut BitWriter, row: &[Self]) {
        for &v in row {
            w.put_bits(u32::from(v.0), Self::BIT_DEPTH);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_constants_follow_the_bit_depth() {
        assert_eq!((u8::MAX_VALUE, u8::QP_BD_OFFSET, u8::MIN_QP), (255, 0, 0));
        assert_eq!(u8::DISTORTION_SHIFT, 0);
        assert_eq!(
            (u16::MAX_VALUE, u16::QP_BD_OFFSET, u16::MIN_QP),
            (1023, 12, -12)
        );
        assert_eq!(u16::DISTORTION_SHIFT, 4);
        assert_eq!(
            (u16::clip(-3), u16::clip(1024), u16::clip(700)),
            (0, 1023, 700)
        );
    }

    #[test]
    fn range_extension_samples_carry_depth_and_chroma_format() {
        type Main12 = RextSample<12, 1>;
        type Main422_10 = RextSample<10, 2>;
        type Main444 = RextSample<8, 3>;
        assert_eq!(
            (Main12::MAX_VALUE, Main12::MIN_QP, Main12::DISTORTION_SHIFT),
            (4095, -24, 8)
        );
        assert_eq!(Main12::clip(5000), RextSample(4095));
        assert_eq!(Main12::chroma_dims(64, 32), (32, 16));
        assert_eq!(Main422_10::chroma_dims(64, 32), (32, 32));
        assert_eq!(Main444::chroma_dims(64, 32), (64, 32));
        assert_eq!(u8::chroma_dims(64, 32), (32, 16));
        let mut w = BitWriter::new();
        Main12::put_pcm_row(&mut w, &[RextSample(4095), RextSample(1)]);
        assert_eq!(w.finish(), [0xff, 0xf0, 0x01]);
    }

    #[test]
    fn ten_bit_pcm_rows_are_ten_bits_a_sample() {
        let mut w = BitWriter::new();
        u16::put_pcm_row(&mut w, &[1023, 0, 512, 1]);
        assert_eq!(w.finish(), [0xff, 0xc0, 0x08, 0x00, 0x01]);
    }
}
