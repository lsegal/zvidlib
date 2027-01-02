//! Profile 7 composition: the base layer reshaped through the RPU's mapping
//! curves, plus the enhancement layer's residual through its nonlinear
//! quantizer, gives the full-range (VDR) picture.
//!
//! Every value is normalized to `[0, 1]` by its layer's full scale,
//! `2^bit_depth - 1`:
//!
//! - **Reshaping.** Each component's pivots are base-layer code values. A
//!   sample selects the piece whose pivot range holds it (clamped to the
//!   first and last pivot), and the piece maps it: a polynomial
//!   `sum(c[i] * x^i)` of the component's own value, or a multivariate
//!   multiple regression (MMR) of all three components,
//!   `c0 + sum over orders k of sum(c[k][j] * t[j]^k)` with
//!   `t = [y, cb, cr, y*cb, y*cr, cb*cr, y*cb*cr]`. Chroma sites take the
//!   mean of their four luma samples; luma sites take the chroma sample
//!   they share.
//! - **Residual.** The linear dead-zone quantizer maps an enhancement-layer
//!   code `e` to `d = e - nlq_offset`; `d == 0` is no residual, otherwise
//!   `sign(d) * (linear_deadzone_threshold + linear_deadzone_slope * |d| /
//!   (2^el_bit_depth - 1))`, clamped to `±vdr_in_max`.
//! - **Composition.** The output is the clamped sum, quantized to the VDR
//!   bit depth. An enhancement layer at half the base layer's width and
//!   height is upsampled by sample replication.
//!
//! When the stream cannot be composed the base layer is returned unchanged,
//! with the HDR10 color description a profile 7 base layer carries, and
//! [`CompositionOutcome::BaseLayerOnly`] says why.

use std::fmt;

use super::rpu::{
    Coefficient, MappingComponent, MappingPiece, NlqParams, Rpu, RpuMapping, SequenceInfo,
    UnsignedCoefficient,
};
use crate::{
    ColorDescription, ColorRange, Error, ErrorKind, Limits, PixelFormat, Plane, Result,
    VideoDimensions, VideoFrame,
};

/// How many earlier RPUs' mapping data a [`Profile7Composer`] keeps for
/// RPUs that reuse one through `prev_vdr_rpu_id`: the ID is coded in
/// 0 to 15.
const MAPPING_CACHE: usize = 16;

/// What the enhancement layer contributed to a composed picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Enhancement {
    /// A full enhancement layer (FEL): its residual was added.
    Full,
    /// A minimal enhancement layer (MEL), or an RPU that disables the
    /// residual: the picture is the reshaped base layer alone.
    Minimal,
}

/// Why a picture could not be composed and the base layer was returned.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FallbackReason {
    /// The access unit carried no RPU.
    MissingRpu,
    /// The RPU calls for a residual but no enhancement-layer picture was
    /// given.
    MissingEnhancementLayer,
    /// The RPU reuses mapping data (`prev_vdr_rpu_id`) or sequence
    /// information this composer has not seen, as after a seek into the
    /// middle of a run of such RPUs.
    MissingMapping,
    /// The enhancement layer's size is neither the base layer's nor half of
    /// it, or a layer's format does not match the RPU's bit depths.
    LayerMismatch(String),
    /// The RPU uses syntax composition does not implement.
    UnsupportedRpu(String),
}

impl fmt::Display for FallbackReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingRpu => f.write_str("the access unit has no RPU"),
            Self::MissingEnhancementLayer => {
                f.write_str("the RPU needs an enhancement layer and none was decoded")
            }
            Self::MissingMapping => {
                f.write_str("the RPU reuses mapping data or sequence information that was not seen")
            }
            Self::LayerMismatch(detail) => write!(f, "layer mismatch: {detail}"),
            Self::UnsupportedRpu(detail) => write!(f, "unsupported RPU: {detail}"),
        }
    }
}

/// Whether a picture was composed, and from what.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompositionOutcome {
    /// The picture is the composed VDR signal.
    Composed(Enhancement),
    /// The picture is the base layer, unchanged.
    BaseLayerOnly(FallbackReason),
}

/// One output picture of [`Profile7Composer::compose`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Composition {
    /// A composed picture is 4:2:0 at the RPU's VDR bit depth
    /// ([`PixelFormat::Yuv420p12`] for the usual 12 bits) and full range;
    /// a fallback is the base-layer frame as given. Either is tagged with
    /// [`Self::color`] in its `VideoFrame::color_description`.
    pub frame: VideoFrame,
    /// PQ and BT.2020 for both: profile 7's VDR signal and its
    /// HDR10-compatible base layer.
    pub color: ColorDescription,
    pub outcome: CompositionOutcome,
}

/// Composes Dolby Vision profile 7 pictures from decoded base- and
/// enhancement-layer frames and their RPUs.
///
/// The composer remembers the sequence information and mapping data of the
/// RPUs it has seen, so that RPUs which reuse them compose; call
/// [`Self::reset`] after a seek.
#[derive(Clone, Debug, Default)]
pub struct Profile7Composer {
    sequence: Option<SequenceInfo>,
    mappings: Vec<RpuMapping>,
}

impl Profile7Composer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forgets the RPUs seen so far.
    pub fn reset(&mut self) {
        self.sequence = None;
        self.mappings.clear();
    }

    /// Composes one picture.
    ///
    /// `base` and `enhancement` are 4:2:0 frames in one of the 16-bit-word
    /// YUV formats ([`PixelFormat::Yuv420p10`] or
    /// [`PixelFormat::Yuv420p12`]), as the native HEVC decoder returns
    /// them. Any condition that prevents composition returns the base layer
    /// with [`CompositionOutcome::BaseLayerOnly`] rather than an error.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::ResourceLimit`] when the composed frame exceeds
    /// `limits`, and [`ErrorKind::InvalidInput`] when `base` is not a
    /// 16-bit-word 4:2:0 frame.
    pub fn compose(
        &mut self,
        base: &VideoFrame,
        enhancement: Option<&VideoFrame>,
        rpu: Option<&Rpu>,
        limits: &Limits,
    ) -> Result<Composition> {
        if !matches!(
            base.pixel_format.high_bit_depth_yuv(),
            Some((_, true, true))
        ) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Dolby Vision composition needs a 10- or 12-bit 4:2:0 base layer",
            ));
        }
        let plan = match rpu {
            None => Err(FallbackReason::MissingRpu),
            Some(rpu) => self.plan(base, enhancement, rpu),
        };
        match plan {
            Ok(plan) => Ok(Composition {
                frame: plan
                    .run(base, limits)?
                    .with_color_description(Some(ColorDescription::HDR10)),
                color: ColorDescription::HDR10,
                outcome: CompositionOutcome::Composed(plan.enhancement()),
            }),
            Err(reason) => Ok(Composition {
                frame: base
                    .clone()
                    .with_color_description(Some(ColorDescription::HDR10)),
                color: ColorDescription::HDR10,
                outcome: CompositionOutcome::BaseLayerOnly(reason),
            }),
        }
    }

    /// Records `rpu`'s reusable data and works out how to compose with it.
    fn plan<'a>(
        &mut self,
        base: &VideoFrame,
        enhancement: Option<&'a VideoFrame>,
        rpu: &Rpu,
    ) -> std::result::Result<Plan<'a>, FallbackReason> {
        if let Some(sequence) = &rpu.header.sequence_info {
            self.sequence = Some(sequence.clone());
        }
        let mapping = match (&rpu.mapping, rpu.header.prev_vdr_rpu_id) {
            (Some(mapping), _) => {
                self.remember(mapping);
                mapping.clone()
            }
            (None, Some(id)) => self
                .mappings
                .iter()
                .find(|mapping| mapping.vdr_rpu_id == id)
                .cloned()
                .ok_or(FallbackReason::MissingMapping)?,
            (None, None) => return Err(FallbackReason::MissingMapping),
        };
        let sequence = self
            .sequence
            .as_ref()
            .ok_or(FallbackReason::MissingMapping)?;
        let depths = sequence.bit_depths.as_ref().ok_or_else(|| {
            FallbackReason::UnsupportedRpu("the sequence information has no bit depths".into())
        })?;
        if mapping.mapping_color_space != 0 || mapping.mapping_chroma_format_idc != 0 {
            return Err(FallbackReason::UnsupportedRpu(
                "only YCbCr 4:2:0 mapping is composed".into(),
            ));
        }
        if mapping.num_x_partitions_minus1 != 0 || mapping.num_y_partitions_minus1 != 0 {
            return Err(FallbackReason::UnsupportedRpu(
                "only a single mapping partition is composed".into(),
            ));
        }
        let vdr_bits = depths.vdr_bit_depth();
        let output_format = match vdr_bits {
            10 => PixelFormat::Yuv420p10,
            12 => PixelFormat::Yuv420p12,
            bits => {
                return Err(FallbackReason::UnsupportedRpu(format!(
                    "a {bits}-bit VDR signal"
                )));
            }
        };
        let bl_bits = depths.bl_bit_depth();
        if layer_bits(base) != Some(bl_bits) {
            return Err(FallbackReason::LayerMismatch(format!(
                "the base layer is not {bl_bits}-bit 4:2:0"
            )));
        }
        let coefficient = CoefficientScale {
            float: sequence.coefficient_data_type != 0,
            denom: sequence.coefficient_log2_denom,
        };
        let components =
            [0, 1, 2].map(|c| Curve::new(&mapping.components[c], bl_bits, coefficient));
        let residual = match (&mapping.nlq, depths.disable_residual_flag) {
            (Some(nlq), false)
                if nlq
                    .iter()
                    .any(|p| p.vdr_in_max != UnsignedCoefficient::default()) =>
            {
                let enhancement = enhancement.ok_or(FallbackReason::MissingEnhancementLayer)?;
                let el_bits = depths.el_bit_depth();
                if layer_bits(enhancement) != Some(el_bits) {
                    return Err(FallbackReason::LayerMismatch(format!(
                        "the enhancement layer is not {el_bits}-bit 4:2:0"
                    )));
                }
                let scale =
                    layer_scale(base.dimensions, enhancement.dimensions).ok_or_else(|| {
                        FallbackReason::LayerMismatch(format!(
                            "a {}x{} enhancement layer for a {}x{} base layer",
                            enhancement.dimensions.width,
                            enhancement.dimensions.height,
                            base.dimensions.width,
                            base.dimensions.height
                        ))
                    })?;
                Some(Residual {
                    frame: enhancement,
                    shift: scale,
                    tables: [0, 1, 2].map(|c| nlq_table(&nlq[c], el_bits, coefficient)),
                })
            }
            _ => None,
        };
        Ok(Plan {
            components,
            residual,
            output_format,
            vdr_max: f64::from((1u32 << vdr_bits) - 1),
        })
    }

    fn remember(&mut self, mapping: &RpuMapping) {
        self.mappings.retain(|m| m.vdr_rpu_id != mapping.vdr_rpu_id);
        if self.mappings.len() == MAPPING_CACHE {
            self.mappings.remove(0);
        }
        self.mappings.push(mapping.clone());
    }
}

/// A 16-bit-word 4:2:0 frame's bit depth.
fn layer_bits(frame: &VideoFrame) -> Option<u32> {
    match frame.pixel_format.high_bit_depth_yuv()? {
        (bits, true, true) => Some(u32::from(bits)),
        _ => None,
    }
}

/// 0 when the enhancement layer matches the base layer's size, 1 when it is
/// half of it (rounded up).
fn layer_scale(base: VideoDimensions, enhancement: VideoDimensions) -> Option<u32> {
    if base == enhancement {
        Some(0)
    } else if base.width.div_ceil(2) == enhancement.width
        && base.height.div_ceil(2) == enhancement.height
    {
        Some(1)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug)]
struct CoefficientScale {
    float: bool,
    denom: u32,
}

impl CoefficientScale {
    fn signed(self, c: Coefficient) -> f64 {
        if self.float {
            f64::from(f32::from_bits(c.frac))
        } else {
            f64::from(c.int) + f64::from(c.frac) / 2f64.powi(self.denom as i32)
        }
    }

    fn unsigned(self, c: UnsignedCoefficient) -> f64 {
        if self.float {
            f64::from(f32::from_bits(c.frac))
        } else {
            f64::from(c.int) + f64::from(c.frac) / 2f64.powi(self.denom as i32)
        }
    }
}

#[derive(Clone, Debug)]
enum Piece {
    Polynomial(Vec<f64>),
    Mmr {
        constant: f64,
        orders: Vec<[f64; 7]>,
    },
}

/// One component's mapping curve with its coefficients evaluated.
#[derive(Clone, Debug)]
struct Curve {
    /// Normalized pivots.
    pivots: Vec<f64>,
    pieces: Vec<Piece>,
    /// For a curve of polynomials only, its value at every base-layer code.
    table: Option<Vec<f64>>,
}

impl Curve {
    fn new(component: &MappingComponent, bl_bits: u32, scale: CoefficientScale) -> Self {
        let full = f64::from((1u32 << bl_bits) - 1);
        let pivots = component
            .pivots()
            .into_iter()
            .map(|p| f64::from(p) / full)
            .collect();
        let pieces: Vec<Piece> = component
            .pieces
            .iter()
            .map(|piece| match piece {
                MappingPiece::Polynomial { coefficients } => {
                    Piece::Polynomial(coefficients.iter().map(|c| scale.signed(*c)).collect())
                }
                MappingPiece::Mmr {
                    constant,
                    coefficients,
                    ..
                } => Piece::Mmr {
                    constant: scale.signed(*constant),
                    orders: coefficients
                        .iter()
                        .map(|row| row.map(|c| scale.signed(c)))
                        .collect(),
                },
            })
            .collect();
        let mut curve = Self {
            pivots,
            pieces,
            table: None,
        };
        if curve
            .pieces
            .iter()
            .all(|piece| matches!(piece, Piece::Polynomial(_)))
        {
            let codes = 1usize << bl_bits;
            curve.table = Some(
                (0..codes)
                    .map(|code| curve.evaluate(code as f64 / full, [0.0; 3]))
                    .collect(),
            );
        }
        curve
    }

    /// The piece for normalized value `x`, and `x` clamped to the pivots.
    fn piece(&self, x: f64) -> (&Piece, f64) {
        let first = self.pivots.first().copied().unwrap_or(0.0);
        let last = self.pivots.last().copied().unwrap_or(1.0);
        let x = x.clamp(first, last);
        let index = self.pivots[1..self.pivots.len().saturating_sub(1)]
            .iter()
            .take_while(|pivot| x >= **pivot)
            .count();
        (&self.pieces[index.min(self.pieces.len() - 1)], x)
    }

    /// Maps normalized value `x`, with `yuv` the normalized Y, Cb and Cr at
    /// the same site for MMR pieces.
    fn evaluate(&self, x: f64, yuv: [f64; 3]) -> f64 {
        let (piece, x) = self.piece(x);
        let value = match piece {
            Piece::Polynomial(coefficients) => {
                coefficients.iter().rev().fold(0.0, |sum, c| sum * x + c)
            }
            Piece::Mmr { constant, orders } => {
                let [y, u, v] = yuv;
                let terms = [y, u, v, y * u, y * v, u * v, y * u * v];
                let mut sum = *constant;
                let mut powers = terms;
                for row in orders {
                    sum += row.iter().zip(powers).map(|(c, t)| c * t).sum::<f64>();
                    for (power, term) in powers.iter_mut().zip(terms) {
                        *power *= term;
                    }
                }
                sum
            }
        };
        value.clamp(0.0, 1.0)
    }

    fn map(&self, code: u16, full: f64, yuv: [f64; 3]) -> f64 {
        match &self.table {
            Some(table) => table[usize::from(code).min(table.len() - 1)],
            None => self.evaluate(f64::from(code) / full, yuv),
        }
    }
}

/// The residual of every enhancement-layer code for one component.
fn nlq_table(params: &NlqParams, el_bits: u32, scale: CoefficientScale) -> Vec<f64> {
    let full = f64::from((1u32 << el_bits) - 1);
    let offset = i64::from(params.nlq_offset);
    let max = scale.unsigned(params.vdr_in_max);
    let slope = scale.unsigned(params.linear_deadzone_slope);
    let threshold = scale.unsigned(params.linear_deadzone_threshold);
    (0..1i64 << el_bits)
        .map(|code| {
            let d = code - offset;
            if d == 0 {
                0.0
            } else {
                let magnitude = (threshold + slope * (d.unsigned_abs() as f64) / full).min(max);
                magnitude.copysign(d as f64)
            }
        })
        .collect()
}

struct Residual<'a> {
    frame: &'a VideoFrame,
    /// 0 for a full-size enhancement layer, 1 for a half-size one.
    shift: u32,
    tables: [Vec<f64>; 3],
}

struct Plan<'a> {
    components: [Curve; 3],
    residual: Option<Residual<'a>>,
    output_format: PixelFormat,
    vdr_max: f64,
}

impl Plan<'_> {
    fn enhancement(&self) -> Enhancement {
        if self.residual.is_some() {
            Enhancement::Full
        } else {
            Enhancement::Minimal
        }
    }

    fn run(&self, base: &VideoFrame, limits: &Limits) -> Result<VideoFrame> {
        let width = base.dimensions.width as usize;
        let height = base.dimensions.height as usize;
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);
        let bl_full = f64::from((1u32 << layer_bits(base).unwrap_or(10)) - 1);
        let bl = |plane: usize, x: usize, y: usize| sample(&base.planes[plane], x, y);
        let normalized = |plane: usize, x: usize, y: usize| f64::from(bl(plane, x, y)) / bl_full;
        let residual = |plane: usize, x: usize, y: usize| match &self.residual {
            None => 0.0,
            Some(r) => {
                let s = r.shift as usize;
                let code = sample(&r.frame.planes[plane], x >> s, y >> s);
                let table = &r.tables[plane];
                table[usize::from(code).min(table.len() - 1)]
            }
        };
        let quantize = |value: f64| ((value.clamp(0.0, 1.0) * self.vdr_max).round()) as u16;
        let mmr_luma = self.components[0].table.is_none();
        let mmr_chroma = self.components[1].table.is_none() || self.components[2].table.is_none();

        let mut luma = vec![0u16; width * height];
        for y in 0..height {
            for x in 0..width {
                let yuv = if mmr_luma {
                    [
                        normalized(0, x, y),
                        normalized(1, x / 2, y / 2),
                        normalized(2, x / 2, y / 2),
                    ]
                } else {
                    [0.0; 3]
                };
                let mapped = self.components[0].map(bl(0, x, y), bl_full, yuv);
                luma[y * width + x] = quantize(mapped + residual(0, x, y));
            }
        }
        let mut chroma = [
            vec![0u16; chroma_width * chroma_height],
            vec![0u16; chroma_width * chroma_height],
        ];
        for y in 0..chroma_height {
            for x in 0..chroma_width {
                let yuv = if mmr_chroma {
                    let (x0, y0) = (2 * x, 2 * y);
                    let (x1, y1) = ((x0 + 1).min(width - 1), (y0 + 1).min(height - 1));
                    let mean = (normalized(0, x0, y0)
                        + normalized(0, x1, y0)
                        + normalized(0, x0, y1)
                        + normalized(0, x1, y1))
                        / 4.0;
                    [mean, normalized(1, x, y), normalized(2, x, y)]
                } else {
                    [0.0; 3]
                };
                for (c, plane) in chroma.iter_mut().enumerate() {
                    let component = c + 1;
                    let mapped = self.components[component].map(bl(component, x, y), bl_full, yuv);
                    plane[y * chroma_width + x] = quantize(mapped + residual(component, x, y));
                }
            }
        }
        let [u, v] = chroma;
        VideoFrame::new(
            base.dimensions,
            self.output_format,
            ColorRange::Full,
            vec![
                words_plane(&luma, width),
                words_plane(&u, chroma_width),
                words_plane(&v, chroma_width),
            ],
            limits,
        )
    }
}

fn sample(plane: &Plane, x: usize, y: usize) -> u16 {
    let at = y * plane.stride + 2 * x;
    u16::from_le_bytes([plane.data[at], plane.data[at + 1]])
}

fn words_plane(samples: &[u16], width: usize) -> Plane {
    Plane {
        data: samples.iter().flat_map(|s| s.to_le_bytes()).collect(),
        stride: width * 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dolby_vision::{BitDepths, RawBits, RpuHeader};

    const DENOM: u32 = 23;

    fn fixed(value: f64) -> Coefficient {
        let int = value.floor();
        Coefficient {
            int: int as i32,
            frac: ((value - int) * f64::from(1u32 << DENOM)).round() as u32,
        }
    }

    fn unsigned(value: f64) -> UnsignedCoefficient {
        let int = value.floor();
        UnsignedCoefficient {
            int: int as u32,
            frac: ((value - int) * f64::from(1u32 << DENOM)).round() as u32,
        }
    }

    /// A curve over the whole 10-bit range made of `pieces`, split at
    /// `inner_pivots`.
    fn component(inner_pivots: &[u32], pieces: Vec<MappingPiece>) -> MappingComponent {
        let mut pivots = vec![0];
        pivots.extend_from_slice(inner_pivots);
        pivots.push(1023);
        let mut previous = 0;
        MappingComponent {
            pivot_deltas: pivots
                .iter()
                .map(|p| {
                    let delta = p - previous;
                    previous = *p;
                    delta
                })
                .collect(),
            pieces,
        }
    }

    fn polynomial(coefficients: &[f64]) -> MappingPiece {
        MappingPiece::Polynomial {
            coefficients: coefficients.iter().map(|c| fixed(*c)).collect(),
        }
    }

    fn identity() -> MappingComponent {
        component(&[], vec![polynomial(&[0.0, 1.0])])
    }

    fn nlq(offset: u32, slope: f64, threshold: f64, max: f64) -> NlqParams {
        NlqParams {
            nlq_offset: offset,
            vdr_in_max: unsigned(max),
            linear_deadzone_slope: unsigned(slope),
            linear_deadzone_threshold: unsigned(threshold),
        }
    }

    fn mapping(
        id: u32,
        components: [MappingComponent; 3],
        residual: Option<NlqParams>,
    ) -> RpuMapping {
        RpuMapping {
            vdr_rpu_id: id,
            mapping_color_space: 0,
            mapping_chroma_format_idc: 0,
            components,
            nlq_method_idc: residual.map(|_| 0),
            num_x_partitions_minus1: 0,
            num_y_partitions_minus1: 0,
            nlq: residual.map(|p| [p; 3]),
        }
    }

    fn rpu(mapping: Option<RpuMapping>, prev: Option<u32>, disable_residual: bool) -> Rpu {
        Rpu {
            header: RpuHeader {
                rpu_type: 2,
                rpu_format: 18,
                vdr_rpu_profile: 1,
                vdr_rpu_level: 0,
                sequence_info: Some(SequenceInfo {
                    chroma_resampling_explicit_filter_flag: false,
                    coefficient_data_type: 0,
                    coefficient_log2_denom: DENOM,
                    vdr_rpu_normalized_idc: 1,
                    bl_video_full_range_flag: false,
                    bit_depths: Some(BitDepths {
                        bl_bit_depth_minus8: 2,
                        el_bit_depth_minus8: 2,
                        vdr_bit_depth_minus8: 4,
                        spatial_resampling_filter_flag: false,
                        reserved_zero_3bits: 0,
                        el_spatial_resampling_filter_flag: false,
                        disable_residual_flag: disable_residual,
                    }),
                }),
                vdr_dm_metadata_present: false,
                prev_vdr_rpu_id: prev,
            },
            mapping,
            dm: None,
            trailing_bits: RawBits {
                bytes: Vec::new(),
                bit_len: 0,
            },
        }
    }

    /// A 10-bit 4:2:0 frame whose planes are `sample(plane, x, y)`.
    fn frame(width: u32, height: u32, sample: impl Fn(usize, usize, usize) -> u16) -> VideoFrame {
        let limits = Limits::default();
        let planes = (0..3)
            .map(|plane| {
                let (w, h) = if plane == 0 {
                    (width as usize, height as usize)
                } else {
                    ((width as usize).div_ceil(2), (height as usize).div_ceil(2))
                };
                let samples: Vec<u16> = (0..h)
                    .flat_map(|y| (0..w).map(move |x| (x, y)))
                    .map(|(x, y)| sample(plane, x, y))
                    .collect();
                words_plane(&samples, w)
            })
            .collect();
        VideoFrame::new(
            VideoDimensions::new(width, height, &limits).unwrap(),
            PixelFormat::Yuv420p10,
            ColorRange::Limited,
            planes,
            &limits,
        )
        .unwrap()
    }

    fn vdr(normalized: f64) -> u16 {
        (normalized.clamp(0.0, 1.0) * 4095.0).round() as u16
    }

    fn compose(
        composer: &mut Profile7Composer,
        base: &VideoFrame,
        el: Option<&VideoFrame>,
        rpu: Option<&Rpu>,
    ) -> Composition {
        composer.compose(base, el, rpu, &Limits::default()).unwrap()
    }

    #[test]
    fn a_full_enhancement_layer_adds_its_dequantized_residual() {
        let base = frame(4, 4, |plane, x, y| {
            [400, 300, 700][plane] + (x + 4 * y) as u16
        });
        let el = frame(4, 4, |plane, x, _| [612, 500, 512][plane] + x as u16);
        let params = nlq(512, 0.5, 1.0 / 64.0, 0.25);
        let rpu = rpu(
            Some(mapping(
                0,
                [identity(), identity(), identity()],
                Some(params),
            )),
            None,
            false,
        );
        let out = compose(&mut Profile7Composer::new(), &base, Some(&el), Some(&rpu));

        assert_eq!(out.outcome, CompositionOutcome::Composed(Enhancement::Full));
        assert_eq!(out.frame.pixel_format, PixelFormat::Yuv420p12);
        assert_eq!(out.frame.color_range, ColorRange::Full);
        assert_eq!(out.color, ColorDescription::HDR10);
        assert_eq!(out.frame.color_description, Some(ColorDescription::HDR10));
        let residual = |e: u16| {
            let d = f64::from(e) - 512.0;
            if d == 0.0 {
                0.0
            } else {
                (1.0 / 64.0 + 0.5 * d.abs() / 1023.0).min(0.25).copysign(d)
            }
        };
        for plane in 0..3 {
            let w = if plane == 0 { 4 } else { 2 };
            for y in 0..w {
                for x in 0..w {
                    let bl = f64::from(sample(&base.planes[plane], x, y)) / 1023.0;
                    let expected = vdr(bl + residual(sample(&el.planes[plane], x, y)));
                    assert_eq!(
                        sample(&out.frame.planes[plane], x, y),
                        expected,
                        "plane {plane} ({x}, {y})"
                    );
                }
            }
        }
        // Cr sits on the offset at x = 0: no residual there.
        assert_eq!(sample(&out.frame.planes[2], 0, 0), vdr(700.0 / 1023.0));
    }

    #[test]
    fn a_half_size_enhancement_layer_is_upsampled_by_replication() {
        let base = frame(4, 4, |_, _, _| 512);
        let el = frame(2, 2, |plane, x, y| {
            if plane == 0 {
                512 + 100 * (x + 2 * y) as u16
            } else {
                512
            }
        });
        let params = nlq(512, 1.0, 0.0, 1.0);
        let rpu = rpu(
            Some(mapping(
                0,
                [identity(), identity(), identity()],
                Some(params),
            )),
            None,
            false,
        );
        let out = compose(&mut Profile7Composer::new(), &base, Some(&el), Some(&rpu));

        assert_eq!(out.outcome, CompositionOutcome::Composed(Enhancement::Full));
        for y in 0..4 {
            for x in 0..4 {
                let d = 100.0 * (x / 2 + 2 * (y / 2)) as f64;
                assert_eq!(
                    sample(&out.frame.planes[0], x, y),
                    vdr((512.0 + d) / 1023.0)
                );
            }
        }
    }

    #[test]
    fn polynomial_pieces_are_chosen_by_pivot() {
        // Below 512 the curve doubles the value; from 512 on it is a
        // quadratic.
        let luma = component(
            &[512],
            vec![polynomial(&[0.0, 2.0]), polynomial(&[0.25, 0.0, 0.5])],
        );
        let base = frame(4, 2, |plane, x, _| {
            if plane == 0 {
                [100, 511, 512, 900][x]
            } else {
                512
            }
        });
        let rpu = rpu(
            Some(mapping(0, [luma, identity(), identity()], None)),
            None,
            false,
        );
        let out = compose(&mut Profile7Composer::new(), &base, None, Some(&rpu));

        assert_eq!(
            out.outcome,
            CompositionOutcome::Composed(Enhancement::Minimal)
        );
        let quadratic = |v: f64| 0.25 + 0.5 * (v / 1023.0).powi(2);
        let expected = [
            vdr(2.0 * 100.0 / 1023.0),
            vdr(2.0 * 511.0 / 1023.0),
            vdr(quadratic(512.0)),
            vdr(quadratic(900.0)),
        ];
        for (x, expected) in expected.into_iter().enumerate() {
            assert_eq!(sample(&out.frame.planes[0], x, 0), expected, "x = {x}");
        }
    }

    #[test]
    fn mmr_chroma_uses_all_three_components_at_the_chroma_site() {
        let mut first = [0.0; 7];
        first[0] = 0.5; // y
        first[3] = 1.0; // y * cb
        let mut second = [0.0; 7];
        second[2] = 0.25; // cr^2
        let mmr = MappingPiece::Mmr {
            order_minus1: 1,
            constant: fixed(0.125),
            coefficients: vec![first.map(fixed), second.map(fixed)],
        };
        let cb = component(&[], vec![mmr]);
        // Each chroma site's four luma samples average to 400.
        let base = frame(2, 2, |plane, x, y| match plane {
            0 => [[300, 500], [350, 450]][y][x],
            1 => 200,
            _ => 800,
        });
        let rpu = rpu(
            Some(mapping(0, [identity(), cb, identity()], None)),
            None,
            false,
        );
        let out = compose(&mut Profile7Composer::new(), &base, None, Some(&rpu));

        let (y, u, v) = (400.0 / 1023.0, 200.0 / 1023.0, 800.0 / 1023.0);
        let expected = 0.125 + 0.5 * y + y * u + 0.25 * v * v;
        assert_eq!(sample(&out.frame.planes[1], 0, 0), vdr(expected));
        assert_eq!(sample(&out.frame.planes[2], 0, 0), vdr(v));
    }

    #[test]
    fn a_disabled_residual_composes_without_an_enhancement_layer() {
        let base = frame(2, 2, |_, _, _| 600);
        let params = nlq(512, 1.0, 0.0, 1.0);
        let rpu = rpu(
            Some(mapping(
                0,
                [identity(), identity(), identity()],
                Some(params),
            )),
            None,
            true,
        );
        let out = compose(&mut Profile7Composer::new(), &base, None, Some(&rpu));

        assert_eq!(
            out.outcome,
            CompositionOutcome::Composed(Enhancement::Minimal)
        );
        assert_eq!(sample(&out.frame.planes[0], 1, 1), vdr(600.0 / 1023.0));
    }

    #[test]
    fn an_rpu_reusing_earlier_mapping_composes_with_it() {
        let base = frame(2, 2, |_, _, _| 400);
        let doubling = component(&[], vec![polynomial(&[0.0, 2.0])]);
        let mut composer = Profile7Composer::new();
        let first = rpu(
            Some(mapping(3, [doubling, identity(), identity()], None)),
            None,
            false,
        );
        compose(&mut composer, &base, None, Some(&first));

        let mut reuse = rpu(None, Some(3), false);
        reuse.header.sequence_info = None;
        let out = compose(&mut composer, &base, None, Some(&reuse));
        assert_eq!(
            out.outcome,
            CompositionOutcome::Composed(Enhancement::Minimal)
        );
        assert_eq!(sample(&out.frame.planes[0], 0, 0), vdr(800.0 / 1023.0));

        composer.reset();
        let out = compose(&mut composer, &base, None, Some(&reuse));
        assert_eq!(
            out.outcome,
            CompositionOutcome::BaseLayerOnly(FallbackReason::MissingMapping)
        );
    }

    #[test]
    fn uncomposable_pictures_fall_back_to_the_base_layer() {
        let base = frame(4, 4, |plane, x, y| 100 + (plane * 50 + x + y) as u16);
        let residual = Some(nlq(512, 1.0, 0.0, 1.0));
        let full = rpu(
            Some(mapping(0, [identity(), identity(), identity()], residual)),
            None,
            false,
        );
        let mut composer = Profile7Composer::new();
        let fallback = |out: Composition| {
            // The base layer as given, tagged with its HDR10 color (#979).
            assert_eq!(
                out.frame,
                base.clone()
                    .with_color_description(Some(ColorDescription::HDR10))
            );
            assert_eq!(out.color, ColorDescription::HDR10);
            out.outcome
        };
        let base_only = CompositionOutcome::BaseLayerOnly;

        assert_eq!(
            fallback(compose(&mut composer, &base, None, None)),
            base_only(FallbackReason::MissingRpu)
        );
        assert_eq!(
            fallback(compose(&mut composer, &base, None, Some(&full))),
            base_only(FallbackReason::MissingEnhancementLayer)
        );
        let odd = frame(3, 3, |_, _, _| 512);
        assert!(matches!(
            fallback(compose(&mut composer, &base, Some(&odd), Some(&full))),
            CompositionOutcome::BaseLayerOnly(FallbackReason::LayerMismatch(_))
        ));
        let mut partitioned = full.clone();
        partitioned
            .mapping
            .as_mut()
            .unwrap()
            .num_x_partitions_minus1 = 1;
        assert!(matches!(
            fallback(compose(&mut composer, &base, None, Some(&partitioned))),
            CompositionOutcome::BaseLayerOnly(FallbackReason::UnsupportedRpu(_))
        ));
        assert!(
            FallbackReason::MissingEnhancementLayer
                .to_string()
                .contains("enhancement layer")
        );
    }

    #[test]
    fn a_base_layer_that_is_not_16_bit_yuv_is_an_error() {
        let limits = Limits::default();
        let rgba = VideoFrame::new(
            VideoDimensions::new(2, 2, &limits).unwrap(),
            PixelFormat::Rgba8,
            ColorRange::Full,
            vec![Plane {
                data: vec![0; 16],
                stride: 8,
            }],
            &limits,
        )
        .unwrap();
        let error = Profile7Composer::new()
            .compose(&rgba, None, None, &limits)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    /// The fallback reason of composing `base` (with `el`) under `rpu`.
    fn fallback_reason(
        composer: &mut Profile7Composer,
        base: &VideoFrame,
        el: Option<&VideoFrame>,
        rpu: &Rpu,
    ) -> CompositionOutcome {
        let out = compose(composer, base, el, Some(rpu));
        assert_eq!(out.frame.pixel_format, base.pixel_format);
        out.outcome
    }

    fn bit_depths(rpu: &mut Rpu) -> &mut BitDepths {
        rpu.header
            .sequence_info
            .as_mut()
            .and_then(|sequence| sequence.bit_depths.as_mut())
            .expect("the test RPU has bit depths")
    }

    fn unsupported(outcome: &CompositionOutcome, detail: &str) -> bool {
        matches!(
            outcome,
            CompositionOutcome::BaseLayerOnly(FallbackReason::UnsupportedRpu(d)) if d.contains(detail)
        )
    }

    fn mismatch(outcome: &CompositionOutcome, detail: &str) -> bool {
        matches!(
            outcome,
            CompositionOutcome::BaseLayerOnly(FallbackReason::LayerMismatch(d)) if d.contains(detail)
        )
    }

    #[test]
    fn fallback_reasons_describe_themselves() {
        assert_eq!(
            FallbackReason::MissingRpu.to_string(),
            "the access unit has no RPU"
        );
        assert!(
            FallbackReason::MissingMapping
                .to_string()
                .contains("reuses mapping data")
        );
        assert_eq!(
            FallbackReason::LayerMismatch("sizes".into()).to_string(),
            "layer mismatch: sizes"
        );
        assert_eq!(
            FallbackReason::UnsupportedRpu("syntax".into()).to_string(),
            "unsupported RPU: syntax"
        );
    }

    #[test]
    fn rpus_without_usable_mapping_or_sequence_data_fall_back() {
        let base = frame(2, 2, |_, _, _| 512);
        let identity_mapping = || Some(mapping(0, [identity(), identity(), identity()], None));
        let mut composer = Profile7Composer::new();

        // No mapping and no earlier RPU to reuse one from.
        assert_eq!(
            fallback_reason(&mut composer, &base, None, &rpu(None, None, false)),
            CompositionOutcome::BaseLayerOnly(FallbackReason::MissingMapping)
        );

        // Mapping data, but never any sequence information.
        let mut no_sequence = rpu(identity_mapping(), None, false);
        no_sequence.header.sequence_info = None;
        assert_eq!(
            fallback_reason(&mut Profile7Composer::new(), &base, None, &no_sequence),
            CompositionOutcome::BaseLayerOnly(FallbackReason::MissingMapping)
        );

        // Sequence information without bit depths.
        let mut no_depths = rpu(identity_mapping(), None, false);
        no_depths.header.sequence_info.as_mut().unwrap().bit_depths = None;
        assert!(unsupported(
            &fallback_reason(&mut composer, &base, None, &no_depths),
            "no bit depths"
        ));

        // Mapping in another color space or chroma format.
        let mut color_space = rpu(identity_mapping(), None, false);
        color_space.mapping.as_mut().unwrap().mapping_color_space = 1;
        assert!(unsupported(
            &fallback_reason(&mut composer, &base, None, &color_space),
            "4:2:0 mapping"
        ));
        let mut chroma_format = rpu(identity_mapping(), None, false);
        chroma_format
            .mapping
            .as_mut()
            .unwrap()
            .mapping_chroma_format_idc = 1;
        assert!(unsupported(
            &fallback_reason(&mut composer, &base, None, &chroma_format),
            "4:2:0 mapping"
        ));

        // A VDR signal deeper than 12 bits.
        let mut deep = rpu(identity_mapping(), None, false);
        bit_depths(&mut deep).vdr_bit_depth_minus8 = 6;
        assert!(unsupported(
            &fallback_reason(&mut composer, &base, None, &deep),
            "14-bit VDR"
        ));
    }

    #[test]
    fn layers_that_do_not_match_the_rpu_bit_depths_fall_back() {
        let base = frame(2, 2, |_, _, _| 512);
        let mut composer = Profile7Composer::new();

        // The RPU says the base layer is 12-bit; it is 10-bit.
        let mut twelve_bit_base = rpu(
            Some(mapping(0, [identity(), identity(), identity()], None)),
            None,
            false,
        );
        bit_depths(&mut twelve_bit_base).bl_bit_depth_minus8 = 4;
        assert!(mismatch(
            &fallback_reason(&mut composer, &base, None, &twelve_bit_base),
            "base layer is not 12-bit"
        ));

        let full = rpu(
            Some(mapping(
                0,
                [identity(), identity(), identity()],
                Some(nlq(512, 1.0, 0.0, 1.0)),
            )),
            None,
            false,
        );
        // A 4:2:2 enhancement layer is not 4:2:0 at any depth.
        let limits = Limits::default();
        let el_422 = VideoFrame::new(
            VideoDimensions::new(2, 2, &limits).unwrap(),
            PixelFormat::Yuv422p10,
            ColorRange::Limited,
            vec![
                words_plane(&[512; 4], 2),
                words_plane(&[512; 2], 1),
                words_plane(&[512; 2], 1),
            ],
            &limits,
        )
        .unwrap();
        assert!(mismatch(
            &fallback_reason(&mut composer, &base, Some(&el_422), &full),
            "enhancement layer is not 10-bit"
        ));
        // A 10-bit enhancement layer where the RPU says 12 bits.
        let mut twelve_bit_el = full.clone();
        bit_depths(&mut twelve_bit_el).el_bit_depth_minus8 = 4;
        assert!(mismatch(
            &fallback_reason(&mut composer, &base, Some(&base), &twelve_bit_el),
            "enhancement layer is not 12-bit"
        ));
    }

    #[test]
    fn a_10_bit_vdr_signal_composes_to_10_bit_output() {
        let base = frame(2, 2, |_, _, _| 600);
        let mut rpu = rpu(
            Some(mapping(0, [identity(), identity(), identity()], None)),
            None,
            false,
        );
        bit_depths(&mut rpu).vdr_bit_depth_minus8 = 2;
        let out = compose(&mut Profile7Composer::new(), &base, None, Some(&rpu));

        assert_eq!(
            out.outcome,
            CompositionOutcome::Composed(Enhancement::Minimal)
        );
        assert_eq!(out.frame.pixel_format, PixelFormat::Yuv420p10);
        assert_eq!(sample(&out.frame.planes[0], 0, 0), 600);
    }

    #[test]
    fn the_oldest_remembered_mapping_is_evicted() {
        let base = frame(2, 2, |_, _, _| 400);
        let doubling = || component(&[], vec![polynomial(&[0.0, 2.0])]);
        let mut composer = Profile7Composer::new();
        for id in 0..=MAPPING_CACHE as u32 {
            let rpu = rpu(
                Some(mapping(id, [doubling(), identity(), identity()], None)),
                None,
                false,
            );
            compose(&mut composer, &base, None, Some(&rpu));
        }

        let reuse = |id| rpu(None, Some(id), false);
        assert_eq!(
            compose(&mut composer, &base, None, Some(&reuse(0))).outcome,
            CompositionOutcome::BaseLayerOnly(FallbackReason::MissingMapping)
        );
        for id in [1, MAPPING_CACHE as u32] {
            let out = compose(&mut composer, &base, None, Some(&reuse(id)));
            assert_eq!(
                out.outcome,
                CompositionOutcome::Composed(Enhancement::Minimal),
                "id {id}"
            );
            assert_eq!(sample(&out.frame.planes[0], 0, 0), vdr(800.0 / 1023.0));
        }
    }

    #[test]
    fn floating_point_coefficients_are_read_as_f32_bits() {
        let float = |value: f32| Coefficient {
            int: 0,
            frac: value.to_bits(),
        };
        let unsigned_float = |value: f32| UnsignedCoefficient {
            int: 0,
            frac: value.to_bits(),
        };
        let halving = MappingComponent {
            pivot_deltas: vec![0, 1023],
            pieces: vec![MappingPiece::Polynomial {
                coefficients: vec![float(0.0), float(0.5)],
            }],
        };
        let params = NlqParams {
            nlq_offset: 512,
            vdr_in_max: unsigned_float(1.0),
            linear_deadzone_slope: unsigned_float(1.0),
            linear_deadzone_threshold: unsigned_float(0.0),
        };
        let mut rpu = rpu(
            Some(mapping(0, [halving, identity(), identity()], Some(params))),
            None,
            false,
        );
        let sequence = rpu.header.sequence_info.as_mut().unwrap();
        sequence.coefficient_data_type = 1;
        // The identity chroma curves in float: 0 and 1.0.
        for component in &mut rpu.mapping.as_mut().unwrap().components[1..] {
            component.pieces = vec![MappingPiece::Polynomial {
                coefficients: vec![float(0.0), float(1.0)],
            }];
        }
        let base = frame(2, 2, |_, _, _| 800);
        let el = frame(2, 2, |plane, _, _| if plane == 0 { 612 } else { 512 });
        let out = compose(&mut Profile7Composer::new(), &base, Some(&el), Some(&rpu));

        assert_eq!(out.outcome, CompositionOutcome::Composed(Enhancement::Full));
        let luma = 0.5 * 800.0 / 1023.0 + 100.0 / 1023.0;
        assert_eq!(sample(&out.frame.planes[0], 1, 1), vdr(luma));
        assert_eq!(sample(&out.frame.planes[1], 0, 0), vdr(800.0 / 1023.0));
    }

    #[test]
    fn mmr_luma_uses_the_chroma_sample_it_shares() {
        let mut first = [0.0; 7];
        first[1] = 0.5; // cb
        first[2] = 0.25; // cr
        let mmr = MappingPiece::Mmr {
            order_minus1: 0,
            constant: fixed(0.0),
            coefficients: vec![first.map(fixed)],
        };
        let luma = component(&[], vec![mmr]);
        let base = frame(4, 2, |plane, x, _| match plane {
            0 => 100,
            1 => [200, 600][x],
            _ => 400,
        });
        let rpu = rpu(
            Some(mapping(0, [luma, identity(), identity()], None)),
            None,
            false,
        );
        let out = compose(&mut Profile7Composer::new(), &base, None, Some(&rpu));

        for x in 0..4 {
            let expected = 0.5 * [200.0, 600.0][x / 2] / 1023.0 + 0.25 * 400.0 / 1023.0;
            assert_eq!(sample(&out.frame.planes[0], x, 1), vdr(expected), "x = {x}");
        }
    }
}
