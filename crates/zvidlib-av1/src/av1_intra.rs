//! Bounded pixel primitives used by AV1 intra-frame reconstruction.
//!
//! This is deliberately a reconstruction building block rather than a video
//! decoder.  Tile syntax owns mode and coefficient parsing; this module owns
//! checked YUV allocation and applying a decoded intra block to a plane.

use crate::{
    ColorRange, Error, ErrorKind, Limits, PixelFormat, Plane, Result, VideoDimensions, VideoFrame,
    av1_intra_pred::{
        SmoothMode, add_residual_row, directional_row, paeth_row, smooth_row, sum_samples,
    },
};

/// Intra predictors used by the first AV1 reconstruction stages.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Av1IntraMode {
    Dc,
    Vertical,
    Horizontal,
    Paeth,
    Smooth,
    SmoothVertical,
    SmoothHorizontal,
    D45,
    D63,
    D67,
    D113,
    D135,
    D157,
    D203,
    Directional { angle: i16, filter_edges: bool },
}

/// Geometry and prediction mode for one decoded intra block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Av1IntraBlock {
    pub plane: usize,
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub mode: Av1IntraMode,
}

/// A bounded 8-bit 4:2:0 reconstruction target.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Av1IntraFrame {
    dimensions: VideoDimensions,
    color_range: ColorRange,
    planes: [Vec<u8>; 3],
    strides: [usize; 3],
}

impl Av1IntraFrame {
    /// Allocates neutral-chroma planes after applying the public frame limits.
    pub fn new(dimensions: VideoDimensions, limits: &Limits) -> Result<Self> {
        let width = usize::try_from(dimensions.width)
            .map_err(|_| limit("AV1 width is not representable"))?;
        let height = usize::try_from(dimensions.height)
            .map_err(|_| limit("AV1 height is not representable"))?;
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);
        let y_len = width
            .checked_mul(height)
            .ok_or_else(|| limit("AV1 luma plane size overflows"))?;
        let c_len = chroma_width
            .checked_mul(chroma_height)
            .ok_or_else(|| limit("AV1 chroma plane size overflows"))?;
        let total = y_len
            .checked_add(c_len)
            .and_then(|n| n.checked_add(c_len))
            .ok_or_else(|| limit("AV1 frame size overflows"))?;
        if u64::try_from(total).map_err(|_| limit("AV1 frame size is not representable"))?
            > limits.max_allocation_bytes
        {
            return Err(limit(
                "AV1 reconstructed frame exceeds the allocation limit",
            ));
        }
        Ok(Self {
            dimensions,
            color_range: ColorRange::Limited,
            planes: [vec![0; y_len], vec![128; c_len], vec![128; c_len]],
            strides: [width, chroma_width, chroma_width],
        })
    }

    /// Creates a neutral-chroma 4:2:0 frame from a tightly packed decoded
    /// luma plane.
    pub fn from_luma(
        dimensions: VideoDimensions,
        luma: Vec<u8>,
        color_range: ColorRange,
        limits: &Limits,
    ) -> Result<Self> {
        let mut frame = Self::new(dimensions, limits)?;
        if luma.len() != frame.planes[0].len() {
            return Err(malformed(
                "AV1 luma plane length does not match the coded dimensions",
            ));
        }
        frame.planes[0] = luma;
        frame.color_range = color_range;
        Ok(frame)
    }

    /// Applies one luma or chroma intra block. Residuals are signed spatial
    /// samples after the tile decoder's inverse transform stage.
    pub fn reconstruct_block(&mut self, block: Av1IntraBlock, residuals: &[i16]) -> Result<()> {
        let Av1IntraBlock {
            plane,
            x,
            y,
            width,
            height,
            mode,
        } = block;
        if plane > 2 || width == 0 || height == 0 {
            return Err(malformed("AV1 intra block has an invalid plane or size"));
        }
        let count = width
            .checked_mul(height)
            .ok_or_else(|| limit("AV1 intra block size overflows"))?;
        if residuals.len() != count {
            return Err(malformed(
                "AV1 intra residual count does not match block size",
            ));
        }
        let stride = self.strides[plane];
        let rows = self.planes[plane].len() / stride;
        if x.checked_add(width).is_none_or(|end| end > stride)
            || y.checked_add(height).is_none_or(|end| end > rows)
        {
            return Err(malformed(
                "AV1 intra block exceeds its reconstruction plane",
            ));
        }
        let top_left = if x > 0 && y > 0 {
            self.planes[plane][(y - 1) * stride + x - 1]
        } else {
            128
        };
        let mut top = vec![128; width];
        let mut left = vec![128; height];
        if y > 0 {
            let above = (y - 1) * stride + x;
            top.copy_from_slice(&self.planes[plane][above..above + width]);
        }
        if x > 0 {
            for (i, sample) in left.iter_mut().enumerate() {
                *sample = self.planes[plane][(y + i) * stride + x - 1];
            }
        }
        let dc = ((sum_samples(&top)
            + sum_samples(&left)
            + u32::try_from(width + height).expect("nonzero block dimensions") / 2)
            / u32::try_from(width + height).expect("nonzero block dimensions"))
            as u8;
        let mut prediction = vec![0u8; width];
        for row in 0..height {
            match mode {
                Av1IntraMode::Dc => prediction.fill(dc),
                Av1IntraMode::Vertical => prediction.copy_from_slice(&top),
                Av1IntraMode::Horizontal => prediction.fill(left[row]),
                Av1IntraMode::Paeth => paeth_row(top_left, &top, left[row], &mut prediction),
                Av1IntraMode::Smooth => {
                    smooth_row(SmoothMode::Smooth, &top, &left, row, &mut prediction)
                }
                Av1IntraMode::SmoothVertical => smooth_row(
                    SmoothMode::SmoothVertical,
                    &top,
                    &left,
                    row,
                    &mut prediction,
                ),
                Av1IntraMode::SmoothHorizontal => smooth_row(
                    SmoothMode::SmoothHorizontal,
                    &top,
                    &left,
                    row,
                    &mut prediction,
                ),
                Av1IntraMode::D45 => directional_row(45, &top, &left, row, true, &mut prediction),
                Av1IntraMode::D63 => directional_row(63, &top, &left, row, true, &mut prediction),
                Av1IntraMode::D67 => directional_row(67, &top, &left, row, true, &mut prediction),
                Av1IntraMode::D113 => directional_row(113, &top, &left, row, true, &mut prediction),
                Av1IntraMode::D135 => directional_row(135, &top, &left, row, true, &mut prediction),
                Av1IntraMode::D157 => directional_row(157, &top, &left, row, true, &mut prediction),
                Av1IntraMode::D203 => directional_row(203, &top, &left, row, true, &mut prediction),
                Av1IntraMode::Directional {
                    angle,
                    filter_edges,
                } => directional_row(angle, &top, &left, row, filter_edges, &mut prediction),
            }
            let start = (y + row) * stride + x;
            let destination = &mut self.planes[plane][start..start + width];
            destination.copy_from_slice(&prediction);
            add_residual_row(&residuals[row * width..row * width + width], destination);
        }
        Ok(())
    }

    pub fn into_video_frame(self, limits: &Limits) -> Result<VideoFrame> {
        VideoFrame::new(
            self.dimensions,
            PixelFormat::Yuv420p8,
            self.color_range,
            vec![
                Plane {
                    data: self.planes[0].clone(),
                    stride: self.strides[0],
                },
                Plane {
                    data: self.planes[1].clone(),
                    stride: self.strides[1],
                },
                Plane {
                    data: self.planes[2].clone(),
                    stride: self.strides[2],
                },
            ],
            limits,
        )
    }
}

/// The normative inverse 4x4 Walsh-Hadamard transform used by lossless AV1
/// blocks. The input is the coded coefficient array before the required
/// 8-bit lossless dequantization by four.
pub fn inverse_wht_4x4(coefficients: &[i32; 16]) -> [i16; 16] {
    let mut rows = [[0i64; 4]; 4];
    for row in 0..4 {
        rows[row] = inverse_wht_1d(
            [
                i64::from(coefficients[row * 4]) * 4,
                i64::from(coefficients[row * 4 + 1]) * 4,
                i64::from(coefficients[row * 4 + 2]) * 4,
                i64::from(coefficients[row * 4 + 3]) * 4,
            ],
            2,
        );
    }
    let mut output = [0i16; 16];
    for column in 0..4 {
        let transformed = inverse_wht_1d(
            [
                rows[0][column],
                rows[1][column],
                rows[2][column],
                rows[3][column],
            ],
            0,
        );
        for row in 0..4 {
            output[row * 4 + column] =
                transformed[row].clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        }
    }
    output
}

fn inverse_wht_1d(values: [i64; 4], shift: u32) -> [i64; 4] {
    let mut a = values[0] >> shift;
    let mut c = values[1] >> shift;
    let mut d = values[2] >> shift;
    let mut b = values[3] >> shift;
    a += c;
    d -= b;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    [a, b, c, d]
}

// ---------------------------------------------------------------------
// Non-lossless dequantization and inverse transforms (AV1 spec §7.12,
// §7.13), used when `base_q_idx != 0` for the 4x4/8x8 transform sizes this
// crate's decoders support under `TX_MODE_LARGEST`.
//
// The 256-entry 8-bit `DC_QLOOKUP`/`AC_QLOOKUP` tables in `qlookup` are the
// specification's `Dc_Qlookup[0]`/`Ac_Qlookup[0]`. The inverse transforms
// themselves are in `crate::av1_itx`, a transcription of the specification's
// own `cos128`/`B()`/`H()` butterflies with its rounding and intermediate
// clamps, so the residual they produce is bit-exact to any conforming
// decoder's (issue #738).
mod qlookup;
use qlookup::{AC_QLOOKUP, AC_QLOOKUP_10, DC_QLOOKUP, DC_QLOOKUP_10};

/// AV1 spec §7.12.2 `get_dc_quant`: the DC dequantization step for 8-bit
/// content at `qindex` (0..=255).
pub fn get_dc_quant(qindex: u8) -> i32 {
    DC_QLOOKUP[qindex as usize]
}

/// AV1 spec §7.12.2 `get_ac_quant`: the AC dequantization step for 8-bit
/// content at `qindex` (0..=255).
pub fn get_ac_quant(qindex: u8) -> i32 {
    AC_QLOOKUP[qindex as usize]
}

/// [`get_dc_quant`] for `bit_depth`-bit content: `Dc_Qlookup[0]` at 8 bits and
/// `Dc_Qlookup[1]` at 10.
///
/// # Panics
///
/// Panics when `bit_depth` is neither 8 nor 10.
pub fn get_dc_quant_at(qindex: u8, bit_depth: u32) -> i32 {
    match bit_depth {
        8 => DC_QLOOKUP[qindex as usize],
        10 => DC_QLOOKUP_10[qindex as usize],
        _ => panic!("AV1 dequantization is only tabulated here for 8 and 10 bits"),
    }
}

/// [`get_ac_quant`] for `bit_depth`-bit content: `Ac_Qlookup[0]` at 8 bits and
/// `Ac_Qlookup[1]` at 10.
///
/// # Panics
///
/// Panics when `bit_depth` is neither 8 nor 10.
pub fn get_ac_quant_at(qindex: u8, bit_depth: u32) -> i32 {
    match bit_depth {
        8 => AC_QLOOKUP[qindex as usize],
        10 => AC_QLOOKUP_10[qindex as usize],
        _ => panic!("AV1 dequantization is only tabulated here for 8 and 10 bits"),
    }
}

/// A non-lossless transform type (AV1 spec §5.11.47 `TxType`).
///
/// Every entry of every transform set the decoders can derive is covered:
/// the 2-D identity, every combination of the DCT, ADST, and flipped-ADST
/// kernels, and the half-identity `V_*`/`H_*` types, which run one of those
/// kernels along one axis and the identity along the other. The decoders
/// signal these through the full `get_tx_set`/`read_tx_type` derivation
/// (spec §5.11.47, §5.11.48).
///
/// The spec names a type after its vertical kernel first: `V_DCT` is the DCT
/// vertically and the identity horizontally, `H_DCT` the other way round.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Av1TxType {
    DctDct,
    Idtx,
    AdstDct,
    DctAdst,
    AdstAdst,
    FlipadstDct,
    DctFlipadst,
    FlipadstFlipadst,
    AdstFlipadst,
    FlipadstAdst,
    VDct,
    HDct,
    VAdst,
    HAdst,
    VFlipadst,
    HFlipadst,
}

/// One of the two separable 1-D kernels an [`Av1TxType`] applies.
///
/// The spec names each transform type after its vertical and horizontal
/// kernels; `FLIPADST` is the ADST kernel plus a reversal of the finished
/// block along that axis, so it is represented here as [`Tx1d::Adst`] with a
/// flip flag rather than as a separate kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tx1d {
    /// Inverse DCT. Defined for 4, 8, 16, 32, and 64 points.
    Dct,
    /// Inverse ADST. Defined for 4, 8, and 16 points; a 32- or 64-point block
    /// always uses the DCT.
    Adst,
    /// The identity, the kernel the half-identity `V_*`/`H_*` types apply
    /// along their other axis. It carries no butterfly, only the
    /// `sqrt(points / 2)` gain that keeps it on the same scale as the DCT and
    /// ADST passes of its size, so a block that is identity along one axis
    /// reconstructs at the same magnitude as one that is not. Defined at
    /// every transform size.
    Identity,
}

/// `round(2^14 * sqrt(points / 2))`: the gain one identity pass applies, in
/// the same 14-bit fixed point the butterflies multiply in.
///
/// This is AV1's own identity scale (`sqrt(2)` at 4 points through `4` at 32),
/// and it is what makes the identity interchangeable with a DCT or ADST pass
/// here: the DCT and ADST kernels of an `N`-point block each carry a gain of
/// `sqrt(N / 2)` that [`transform_shift`] divides back out over two passes,
/// so an identity pass has to carry the same gain or a half-identity block
/// would come out two to four times too small. The forward transform uses it;
/// the inverse runs the specification's own 12-bit identity multipliers.
///
/// [`Av1TxType::Idtx`] is the same pass on both axes: two of these gains and
/// one [`transform_shift`], exactly as a DCT or ADST pair of its size.
#[must_use]
pub(crate) const fn identity_scale(points: usize) -> i64 {
    match points {
        4 => 23170,
        8 => 32768,
        16 => 46341,
        32 => 65536,
        _ => 92682,
    }
}

/// The block's `YMode` as spec §5.11.48 indexes `Default_Intra_Ext_Tx_Cdf`
/// by it (`DC_PRED` = 0 through `PAETH_PRED` = 12).
///
/// [`Av1IntraMode::Directional`] and [`Av1IntraMode::D63`] are not coded
/// `YMode` values — they come from the public prediction API rather than
/// from a bitstream — so they map to `DC_PRED`'s row.
#[must_use]
pub(crate) fn intra_dir_index(mode: Av1IntraMode) -> usize {
    match mode {
        Av1IntraMode::Dc | Av1IntraMode::D63 | Av1IntraMode::Directional { .. } => 0,
        Av1IntraMode::Vertical => 1,
        Av1IntraMode::Horizontal => 2,
        Av1IntraMode::D45 => 3,
        Av1IntraMode::D135 => 4,
        Av1IntraMode::D113 => 5,
        Av1IntraMode::D157 => 6,
        Av1IntraMode::D203 => 7,
        Av1IntraMode::D67 => 8,
        Av1IntraMode::Smooth => 9,
        Av1IntraMode::SmoothVertical => 10,
        Av1IntraMode::SmoothHorizontal => 11,
        Av1IntraMode::Paeth => 12,
    }
}

impl Av1TxType {
    /// The vertical kernel, the horizontal kernel, and whether the finished
    /// block is reversed left-to-right and/or top-to-bottom.
    ///
    /// [`Av1TxType::Idtx`] has no butterfly pass at all and reports the
    /// identity along both axes; the half-identity types report
    /// [`Tx1d::Identity`] along the axis the spec leaves untransformed.
    #[must_use]
    pub fn kernels(self) -> (Tx1d, Tx1d, bool, bool) {
        use Tx1d::{Adst, Dct, Identity};
        match self {
            Av1TxType::DctDct => (Dct, Dct, false, false),
            Av1TxType::Idtx => (Identity, Identity, false, false),
            Av1TxType::AdstDct => (Adst, Dct, false, false),
            Av1TxType::DctAdst => (Dct, Adst, false, false),
            Av1TxType::AdstAdst => (Adst, Adst, false, false),
            Av1TxType::FlipadstDct => (Adst, Dct, false, true),
            Av1TxType::DctFlipadst => (Dct, Adst, true, false),
            Av1TxType::FlipadstFlipadst => (Adst, Adst, true, true),
            Av1TxType::AdstFlipadst => (Adst, Adst, true, false),
            Av1TxType::FlipadstAdst => (Adst, Adst, false, true),
            Av1TxType::VDct => (Dct, Identity, false, false),
            Av1TxType::HDct => (Identity, Dct, false, false),
            Av1TxType::VAdst => (Adst, Identity, false, false),
            Av1TxType::HAdst => (Identity, Adst, false, false),
            Av1TxType::VFlipadst => (Adst, Identity, false, true),
            Av1TxType::HFlipadst => (Identity, Adst, true, false),
        }
    }
}

/// One separable 1-D inverse pass of `values.len()` points, the
/// specification's own kernel (see `crate::av1_itx`) with its intermediate
/// clamps set wide enough never to bind. There is no 32- or 64-point ADST, so
/// [`Tx1d::Adst`] runs the DCT at those sizes, as [`inverse_transform`] does.
#[cfg(test)]
pub(crate) fn inverse_transform_1d(kind: Tx1d, values: &[i64]) -> Vec<i64> {
    crate::av1_itx::inverse_1d(kind, values)
}

/// `Dq_Denom[txSz]` (spec §7.12.3): the divisor the reconstruction applies to every dequantized
/// coefficient, which keeps the larger transforms' intermediate magnitudes in range. It is `1`
/// for `TX_4X4` through `TX_16X16`, `2` for `TX_32X32`, and `4` for `TX_64X64`.
#[must_use]
pub fn dq_denom(size: usize) -> i32 {
    match size {
        0..=16 => 1,
        32 => 2,
        _ => 4,
    }
}

/// Total downshift the 2-D inverse transform applies to a `size x size`
/// block: the specification's `Transform_Row_Shift` after the row pass plus
/// the `4` after the column pass. The forward transform scales against it.
///
/// The 64-point size keeps the 32-point shift: both 1-D passes have unit
/// gain on a DC-only block regardless of size, so the extra points widen the
/// dynamic range of the *coefficients* a block can carry rather than the
/// scale of its output samples.
#[cfg(test)]
pub(crate) fn transform_shift(size: usize) -> u32 {
    match size {
        4 => 4,
        8 => 5,
        _ => 6,
    }
}

/// Dequantizes and applies the non-lossless inverse transform (spec
/// §7.12.3, §7.13.3) for one 8-bit `size x size` transform block, returning
/// row-major residual samples.
///
/// This is bit-exact to the specification, so the residual is exactly the one
/// any conforming decoder adds to the prediction for the same coefficients: the
/// encoder's reconstruction, which every later prediction reads, never drifts
/// from the decoder's (issue #738). See `crate::av1_itx`.
///
/// `size` must be 4, 8, 16, 32, or 64. The ADST kernels are only defined for
/// 4, 8, and 16 points, so a 32- or 64-point block runs the DCT in place of
/// any ADST pass `tx_type` names; the identity pass of a half-identity type
/// is kept. Only the top-left 32x32 coefficients of a 64-point block are
/// read, as only those can be coded.
pub fn inverse_transform(
    coefficients: &[i32],
    size: usize,
    tx_type: Av1TxType,
    dc_quant: i32,
    ac_quant: i32,
) -> Vec<i16> {
    inverse_transform_at(coefficients, size, tx_type, dc_quant, ac_quant, 8)
}

/// [`inverse_transform`] for `bit_depth`-bit content (8 or 10): the dequantized
/// coefficients are clamped to `BitDepth + 8` bits and the 2-D transform's
/// intermediate clamps follow `bit_depth`, as §7.12.3 and §7.13.3 specify, so a
/// 10-bit encoder's reconstruction matches a conforming decoder's too. 8-bit
/// blocks take the vector kernels; 10-bit blocks the scalar reference.
pub fn inverse_transform_at(
    coefficients: &[i32],
    size: usize,
    tx_type: Av1TxType,
    dc_quant: i32,
    ac_quant: i32,
    bit_depth: u32,
) -> Vec<i16> {
    debug_assert!(matches!(bit_depth, 8 | 10));
    debug_assert_eq!(coefficients.len(), size * size);
    debug_assert!(matches!(size, 4 | 8 | 16 | 32 | 64));
    // §7.12.3 at 8 bits: the dequantized magnitude keeps its low 24 bits, is divided by
    // `Dq_Denom[txSz]` truncating towards zero, and is clamped to the row transform's
    // `BitDepth + 8`-bit input range.
    let denominator = i64::from(dq_denom(size));
    let (min, max) = (-(1i64 << (bit_depth + 7)), (1i64 << (bit_depth + 7)) - 1);
    let dequantized: Vec<i32> = coefficients
        .iter()
        .enumerate()
        .map(|(index, &level)| {
            let quant = if index == 0 { dc_quant } else { ac_quant };
            let product = i64::from(level) * i64::from(quant);
            let magnitude = (product.abs() & 0xFF_FFFF) / denominator;
            // Clamped to `bit_depth + 8` bits, so the narrowing is exact.
            (product.signum() * magnitude).clamp(min, max) as i32
        })
        .collect();
    let (column, row, lr_flip, ud_flip) = tx_type.kernels();
    let mut residual = vec![0i32; size * size];
    if bit_depth != 8 {
        let wide: Vec<i64> = dequantized.iter().map(|&value| i64::from(value)).collect();
        let mut out = vec![0i64; size * size];
        crate::av1_itx::inverse_2d_at(&wide, size, column, row, &mut out, bit_depth);
        for (target, value) in residual.iter_mut().zip(out) {
            // The column pass reads `bit_depth + 6`-bit inputs, so its output fits 32 bits.
            *target = value as i32;
        }
    } else if !crate::av1_simd::inverse_transform(
        crate::av1_simd::active_isa(),
        &dequantized,
        size,
        column,
        row,
        &mut residual,
    ) {
        inverse_2d_scalar(&dequantized, size, column, row, &mut residual);
    }
    let mut output = vec![0i16; size * size];
    for (index, &value) in residual.iter().enumerate() {
        let (row_index, column_index) = (index / size, index % size);
        let target_row = if ud_flip {
            size - 1 - row_index
        } else {
            row_index
        };
        let target_column = if lr_flip {
            size - 1 - column_index
        } else {
            column_index
        };
        // Any residual past `i16` saturates an 8- or 10-bit sample just the same.
        output[target_row * size + target_column] =
            value.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    }
    output
}

/// The scalar reference `crate::av1_itx::inverse_2d` on the `i32` buffers the
/// vector kernel (`crate::av1_simd::inverse_transform`) takes. Its output
/// always fits 32 bits: the column pass reads 16-bit inputs.
pub(crate) fn inverse_2d_scalar(
    dequantized: &[i32],
    size: usize,
    column: Tx1d,
    row: Tx1d,
    residual: &mut [i32],
) {
    let dequantized: Vec<i64> = dequantized.iter().map(|&value| i64::from(value)).collect();
    let mut wide = vec![0i64; size * size];
    crate::av1_itx::inverse_2d(&dequantized, size, column, row, &mut wide);
    for (target, value) in residual.iter_mut().zip(wide) {
        *target = value as i32;
    }
}

fn malformed(message: &str) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}
fn limit(message: &str) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The identity pass has to carry AV1's own identity scale, or a
    /// half-identity block reconstructs two to four times too small next to
    /// the butterfly its other axis runs.
    #[test]
    fn the_identity_scale_is_the_transforms_own() {
        for points in [4usize, 8, 16, 32, 64] {
            let exact = (points as f64 / 2.0).sqrt() * f64::from(1 << 14);
            assert_eq!(identity_scale(points), exact.round() as i64, "{points}");
        }
        // §7.13.2.15: the inverse identity multiplies by the same gains in 12-bit fixed point.
        for (points, gain) in [(4usize, 5793), (8, 8192), (16, 11586), (32, 16384)] {
            let scaled = inverse_transform_1d(Tx1d::Identity, &vec![1 << 12; points]);
            assert!(scaled.iter().all(|&value| value == gain), "{points}");
        }
    }

    /// A half-identity type must leave its identity axis alone: energy in one
    /// row (or column) of coefficients may not spread along that axis, which
    /// is exactly what distinguishes `V_DCT`/`H_DCT` from `DCT_DCT`.
    #[test]
    fn a_half_identity_type_transforms_one_axis_only() {
        for size in [4usize, 8, 16] {
            // `H_DCT` is the identity vertically, so a coefficient block with
            // only its first row populated stays in its first row.
            let mut coefficients = vec![0i32; size * size];
            for (column, value) in coefficients[..size].iter_mut().enumerate() {
                *value = 40 - 7 * column as i32;
            }
            let residuals = inverse_transform(&coefficients, size, Av1TxType::HDct, 8, 8);
            assert!(
                residuals[size..].iter().all(|&value| value == 0),
                "H_DCT spread coefficients down the identity axis at {size}"
            );
            assert!(residuals[..size].iter().any(|&value| value != 0));

            // `V_DCT` is the transpose of that case.
            let mut coefficients = vec![0i32; size * size];
            for row in 0..size {
                coefficients[row * size] = 40 - 7 * row as i32;
            }
            let residuals = inverse_transform(&coefficients, size, Av1TxType::VDct, 8, 8);
            for row in 0..size {
                assert!(
                    residuals[row * size + 1..(row + 1) * size]
                        .iter()
                        .all(|&value| value == 0),
                    "V_DCT spread coefficients across the identity axis at {size}"
                );
            }
            assert!((0..size).any(|row| residuals[row * size] != 0));
        }
    }

    #[test]
    fn reconstruction_is_bounded_and_exports_valid_yuv() {
        let limits = Limits {
            max_allocation_bytes: 32,
            ..Limits::default()
        };
        let dimensions = VideoDimensions::new(4, 4, &limits).unwrap();
        let mut frame = Av1IntraFrame::new(dimensions, &limits).unwrap();
        frame
            .reconstruct_block(
                Av1IntraBlock {
                    plane: 0,
                    x: 0,
                    y: 0,
                    width: 4,
                    height: 4,
                    mode: Av1IntraMode::Dc,
                },
                &[0; 16],
            )
            .unwrap();
        let frame = frame.into_video_frame(&limits).unwrap();
        assert_eq!(frame.planes[0].data, vec![128; 16]);
        assert_eq!(frame.planes[1].data, vec![128; 4]);
    }

    #[test]
    fn blocks_cannot_escape_their_plane() {
        let limits = Limits::default();
        let dimensions = VideoDimensions::new(4, 4, &limits).unwrap();
        let mut frame = Av1IntraFrame::new(dimensions, &limits).unwrap();
        assert_eq!(
            frame
                .reconstruct_block(
                    Av1IntraBlock {
                        plane: 0,
                        x: 3,
                        y: 0,
                        width: 2,
                        height: 1,
                        mode: Av1IntraMode::Dc
                    },
                    &[0, 0]
                )
                .unwrap_err()
                .kind(),
            ErrorKind::MalformedMedia
        );
    }

    #[test]
    fn wht_matches_lossless_av1_dc_reconstruction() {
        let mut coefficients = [0; 16];
        coefficients[0] = 64;
        assert_eq!(inverse_wht_4x4(&coefficients), [16; 16]);
    }

    #[test]
    fn dc_qlookup_matches_lossless_scale_by_four_at_qindex_zero() {
        assert_eq!(get_dc_quant(0), 4);
        assert_eq!(get_ac_quant(0), 4);
    }

    #[test]
    fn qlookup_tables_are_monotonic_non_decreasing() {
        for window in DC_QLOOKUP.windows(2) {
            assert!(window[1] >= window[0]);
        }
        for window in AC_QLOOKUP.windows(2) {
            assert!(window[1] >= window[0]);
        }
        for window in DC_QLOOKUP_10.windows(2) {
            assert!(window[1] >= window[0]);
        }
        for window in AC_QLOOKUP_10.windows(2) {
            assert!(window[1] >= window[0]);
        }
    }

    #[test]
    fn ten_bit_quantizers_are_the_spec_tables() {
        // Spot values of `Dc_Qlookup[1]` and `Ac_Qlookup[1]` (§7.12.2).
        assert_eq!(get_dc_quant_at(0, 10), 4);
        assert_eq!(get_dc_quant_at(255, 10), 5347);
        assert_eq!(get_ac_quant_at(1, 10), 9);
        assert_eq!(get_ac_quant_at(255, 10), 7312);
        assert_eq!(get_dc_quant_at(100, 8), get_dc_quant(100));
        assert_eq!(get_ac_quant_at(100, 8), get_ac_quant(100));
    }

    /// The 10-bit inverse transform is the 8-bit one wherever no clamp binds, and
    /// keeps magnitudes the 8-bit clamps cut off.
    #[test]
    fn ten_bit_inverse_transform_widens_only_the_clamps() {
        for size in [4usize, 8, 16, 32, 64] {
            for tx_type in [Av1TxType::DctDct, Av1TxType::Idtx, Av1TxType::AdstAdst] {
                if size > 16 && tx_type != Av1TxType::DctDct {
                    continue;
                }
                let levels: Vec<i32> = (0..size * size)
                    .map(|index| ((index * 7 + 3) % 11) as i32 - 5)
                    .collect();
                let narrow = inverse_transform(&levels, size, tx_type, 20, 24);
                let wide = inverse_transform_at(&levels, size, tx_type, 20, 24, 10);
                assert_eq!(narrow, wide, "{tx_type:?} {size}x{size}");
            }
        }
        // A DC level the 8-bit clamp limits to 2^15 - 1 passes through at 10 bits.
        let mut levels = vec![0i32; 16];
        levels[0] = 400;
        let narrow = inverse_transform(&levels, 4, Av1TxType::DctDct, 4000, 4000);
        let wide = inverse_transform_at(&levels, 4, Av1TxType::DctDct, 4000, 4000, 10);
        assert!(wide[0] > narrow[0], "{} > {}", wide[0], narrow[0]);
    }

    /// `IDTX` runs the scaled identity on both axes, so a dequantized
    /// coefficient reaches the output multiplied by the §7.13.2.15 identity
    /// gain twice, rounded after each pass as §7.13.3 does - the same net gain
    /// the DCT pair of that size carries - and still spreads into no other
    /// position.
    #[test]
    fn idtx_applies_the_scaled_identity_on_both_axes() {
        for size in [4usize, 8, 16, 32] {
            let mut coefficients = vec![0i32; size * size];
            coefficients[0] = 5;
            coefficients[1] = -3;
            let residuals = inverse_transform(&coefficients, size, Av1TxType::Idtx, 4, 4);
            let round2 = |value: i64, bits: u32| -> i64 {
                if bits == 0 {
                    value
                } else {
                    (value + (1 << (bits - 1))) >> bits
                }
            };
            let identity = |value: i64| -> i64 {
                match size {
                    4 => round2(value * 5793, 12),
                    8 => value * 2,
                    16 => round2(value * 11586, 12),
                    _ => value * 4,
                }
            };
            let expect = |coefficient: i64| -> i64 {
                // §7.12.3 divides the dequantized coefficient by `Dq_Denom[txSz]`.
                let dequantized = coefficient * 4 / i64::from(dq_denom(size));
                let row_shift = transform_shift(size) - 4;
                let row = round2(identity(dequantized), row_shift);
                round2(identity(row), 4)
            };
            assert_eq!(i64::from(residuals[0]), expect(5), "{size}");
            assert_eq!(i64::from(residuals[1]), expect(-3), "{size}");
            assert!(
                residuals[2..].iter().all(|&value| value == 0),
                "IDTX spread a coefficient at {size}"
            );
        }
    }

    #[test]
    fn dct4_dc_only_produces_a_flat_block() {
        let mut coefficients = [0; 16];
        coefficients[0] = 64;
        let residuals = inverse_transform(&coefficients, 4, Av1TxType::DctDct, 4, 4);
        // A DC-only input produces a spatially flat output for a real DCT.
        assert!(residuals.iter().all(|&value| value == residuals[0]));
        assert!(residuals[0] > 0);
    }

    #[test]
    fn dct8_dc_only_produces_a_flat_block() {
        let mut coefficients = [0; 64];
        coefficients[0] = 64;
        let residuals = inverse_transform(&coefficients, 8, Av1TxType::DctDct, 4, 4);
        assert!(residuals.iter().all(|&value| value == residuals[0]));
        assert!(residuals[0] > 0);
    }

    #[test]
    fn dct4_ac_coefficient_produces_a_horizontal_gradient() {
        let mut coefficients = [0; 16];
        coefficients[1] = 32;
        let residuals = inverse_transform(&coefficients, 4, Av1TxType::DctDct, 4, 4);
        // A single horizontal-frequency AC coefficient should vary by
        // column but be identical down each column.
        for row in 0..4 {
            assert_eq!(
                &residuals[row * 4..row * 4 + 4],
                &residuals[0..4],
                "row {row} should match row 0"
            );
        }
        assert_ne!(residuals[0], residuals[1]);
    }
}
