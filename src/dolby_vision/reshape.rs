//! Profile 5 reconstruction: the RPU's reshaping curves applied to a decoded
//! IPTPQc2 base layer, and the IPTPQc2 signal converted to PQ BT.2020.
//!
//! A profile 5 base layer is not YCbCr. Its three components are Dolby's
//! IPT-PQ-c2 signal (an intensity and two opponent-color components computed
//! from PQ-coded LMS cone responses), reshaped by a per-scene curve so it
//! codes efficiently. Shown as if it were YCbCr, it has a green and purple
//! cast. Reconstruction undoes both steps with what the RPU carries:
//!
//! 1. The mapping curves (`rpu_data_mapping`) map each base-layer component
//!    to the output (VDR) signal: piecewise polynomials of order one or two
//!    of the component's own value between its pivots, or for the chroma
//!    components multivariate multiple regression (MMR) of all three.
//! 2. The display-management payload's `ycc_to_rgb_coef` and
//!    `ycc_to_rgb_offset` turn the reshaped I, Ct and Cp into PQ-coded LMS.
//!    The PQ EOTF makes that linear, and the inverse of `rgb_to_lms_coef`
//!    turns linear LMS into linear BT.2020 RGB.
//! 3. The PQ inverse EOTF codes the RGB again, and the BT.2020
//!    non-constant-luminance matrix gives limited-range Y'CbCr: an HDR10
//!    signal.
//!
//! The output is PQ with BT.2020 primaries, as `ColorDescription::HDR10`
//! describes. This is the profile's reference reconstruction only; tone
//! mapping it to a particular display is not part of it.

use std::sync::{Arc, OnceLock};

use super::{Coefficient, DmData, MappingComponent, MappingPiece, Rpu};
use crate::{
    ColorRange, Error, ErrorKind, Limits, PixelFormat, Plane, Result, VideoDimensions, VideoFrame,
};

/// How many `vdr_rpu_id` values an RPU can name: the syntax limits the ID
/// to 0 through 15.
const RPU_IDS: usize = 16;

/// Whether `rpu` is a profile 5 RPU: one whose base layer is IPTPQc2 and
/// has to be reshaped to be shown.
///
/// A profile 5 RPU has `vdr_rpu_profile` 0, a full-range base layer, no
/// enhancement-layer residual and a 10-bit base layer. Profiles 7 and 8
/// carry `vdr_rpu_profile` 1. An RPU without sequence information (one that
/// only reuses an earlier RPU's mapping) says nothing either way and is not
/// counted as profile 5 here.
pub fn is_profile5_rpu(rpu: &Rpu) -> bool {
    let Some(sequence) = &rpu.header.sequence_info else {
        return false;
    };
    let Some(bit_depths) = &sequence.bit_depths else {
        return false;
    };
    rpu.header.vdr_rpu_profile == 0
        && sequence.bl_video_full_range_flag
        && bit_depths.disable_residual_flag
        && bit_depths.bl_bit_depth() == 10
}

/// Resolves each frame's RPU, in decode order, into the reshaping that
/// reconstructs that frame.
///
/// An RPU can reuse an earlier RPU's mapping curves (`use_prev_vdr_rpu_flag`
/// with `prev_vdr_rpu_id`), and can omit its display-management payload, so
/// what a frame needs depends on the RPUs before it. Feed every RPU of the
/// stream to [`Profile5Reshaper::resolve`] in decode order and apply the
/// [`Profile5Reshaping`] it returns to that frame, in whatever order the
/// decoder outputs it.
#[derive(Clone, Debug, Default)]
pub struct Profile5Reshaper {
    curves: [Option<Arc<Curves>>; RPU_IDS],
    matrices: Option<Arc<Matrices>>,
}

impl Profile5Reshaper {
    /// A resolver that has seen no RPU yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// The reshaping that reconstructs the frame `rpu` belongs to.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::MalformedMedia`] when the RPU reuses a mapping or a
    /// display-management payload no earlier RPU carried, names an ID
    /// above 15, or its color matrices cannot be inverted, and
    /// [`ErrorKind::Unsupported`] when it is not a 10-bit, single-layer RPU
    /// or maps luma with MMR.
    pub fn resolve(&mut self, rpu: &Rpu) -> Result<Profile5Reshaping> {
        let curves = match (&rpu.mapping, rpu.header.prev_vdr_rpu_id) {
            (Some(mapping), _) => {
                let id = rpu_id(mapping.vdr_rpu_id)?;
                let curves = Arc::new(Curves::new(rpu, &mapping.components)?);
                self.curves[id] = Some(Arc::clone(&curves));
                curves
            }
            (None, Some(previous)) => self.curves[rpu_id(previous)?]
                .clone()
                .ok_or_else(|| malformed("the RPU reuses a mapping no earlier RPU carried"))?,
            (None, None) => return Err(malformed("the RPU has no mapping")),
        };
        let matrices = match &rpu.dm {
            Some(dm) => {
                let matrices = Arc::new(Matrices::new(dm)?);
                self.matrices = Some(Arc::clone(&matrices));
                matrices
            }
            None => self.matrices.clone().ok_or_else(|| {
                malformed("the RPU has no display-management data and no earlier RPU had any")
            })?,
        };
        Ok(Profile5Reshaping { curves, matrices })
    }
}

fn rpu_id(id: u32) -> Result<usize> {
    usize::try_from(id)
        .ok()
        .filter(|id| *id < RPU_IDS)
        .ok_or_else(|| malformed("vdr_rpu_id is above 15"))
}

/// Everything one profile 5 frame's reconstruction needs: its mapping
/// curves and color matrices. Cloning it is cheap.
#[derive(Clone, Debug)]
pub struct Profile5Reshaping {
    curves: Arc<Curves>,
    matrices: Arc<Matrices>,
}

impl Profile5Reshaping {
    /// The reshaping a single RPU describes on its own: the RPU must carry
    /// both its mapping and its display-management payload. Use
    /// [`Profile5Reshaper`] for a stream, whose RPUs may reuse earlier ones.
    ///
    /// # Errors
    ///
    /// As [`Profile5Reshaper::resolve`].
    pub fn from_rpu(rpu: &Rpu) -> Result<Self> {
        Profile5Reshaper::new().resolve(rpu)
    }

    /// Reconstructs a decoded profile 5 base-layer frame, a 10-bit
    /// `PixelFormat::Yuv420p10` frame of IPTPQc2 samples, as PQ BT.2020.
    ///
    /// `output` is `PixelFormat::Yuv420p10`, for BT.2020
    /// non-constant-luminance Y'CbCr coded in `range` (HDR10 is
    /// `ColorRange::Limited`), or `PixelFormat::Rgba8`, for full-range
    /// PQ-coded BT.2020 R'G'B' with opaque alpha, whatever `range`. Chroma is
    /// upsampled by repeating each sample over its two by two block, and
    /// downsampled again for `Yuv420p10` by averaging that block.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InvalidInput`] when `frame` is not `Yuv420p10` or
    /// `output` is another format, and [`ErrorKind::ResourceLimit`] when the
    /// working buffers exceed `limits`.
    pub fn apply(
        &self,
        frame: &VideoFrame,
        output: PixelFormat,
        range: ColorRange,
        limits: &Limits,
    ) -> Result<VideoFrame> {
        if frame.pixel_format != PixelFormat::Yuv420p10 {
            return Err(invalid(
                "profile 5 reconstruction reads a Yuv420p10 base-layer frame",
            ));
        }
        if !matches!(output, PixelFormat::Yuv420p10 | PixelFormat::Rgba8) {
            return Err(invalid(
                "profile 5 reconstruction writes Yuv420p10 or Rgba8 frames",
            ));
        }
        let width = frame.dimensions.width as usize;
        let height = frame.dimensions.height as usize;
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);
        let chroma_samples = chroma_width * chroma_height;
        // Two reshaped chroma planes of `f32`, the output planes, and for
        // `Yuv420p10` the chroma sums.
        let output_bytes = match output {
            PixelFormat::Rgba8 => width * height * 4,
            _ => width * height * 2 + chroma_samples * (4 + 3 * 4),
        };
        let working = chroma_samples * 8 + output_bytes;
        if working as u64 > limits.max_allocation_bytes {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "profile 5 reconstruction exceeds the allocation limit",
            ));
        }

        let planes = &frame.planes;
        let sample = |plane: usize, x: usize, y: usize| -> u16 {
            let p = &planes[plane];
            let at = y * p.stride + x * 2;
            u16::from_le_bytes([p.data[at], p.data[at + 1]]) & 0x3FF
        };
        let curves = &self.curves;

        // The reshaped Ct and Cp, at chroma resolution. MMR takes the base
        // layer's luma at that resolution too: the average of the block.
        let mut ct = vec![0f32; chroma_samples];
        let mut cp = vec![0f32; chroma_samples];
        for cy in 0..chroma_height {
            for cx in 0..chroma_width {
                let mut luma = 0u32;
                let mut count = 0u32;
                for y in cy * 2..(cy * 2 + 2).min(height) {
                    for x in cx * 2..(cx * 2 + 2).min(width) {
                        luma += u32::from(sample(0, x, y));
                        count += 1;
                    }
                }
                let yuv = [
                    luma as f32 / count as f32 / BL_MAX,
                    f32::from(sample(1, cx, cy)) / BL_MAX,
                    f32::from(sample(2, cx, cy)) / BL_MAX,
                ];
                let at = cy * chroma_width + cx;
                ct[at] = curves.chroma[0].map(yuv[1], yuv);
                cp[at] = curves.chroma[1].map(yuv[2], yuv);
            }
        }

        let tables = tables();
        let pixel = |x: usize, y: usize| -> [f32; 3] {
            let at = (y / 2) * chroma_width + x / 2;
            let ipt = [curves.luma[usize::from(sample(0, x, y))], ct[at], cp[at]];
            self.matrices.ipt_to_pq_rgb(ipt, tables)
        };

        let dimensions =
            VideoDimensions::new(frame.dimensions.width, frame.dimensions.height, limits)?;
        match output {
            PixelFormat::Rgba8 => {
                let mut rgba = vec![255u8; width * height * 4];
                for y in 0..height {
                    for x in 0..width {
                        let rgb = pixel(x, y);
                        let at = (y * width + x) * 4;
                        for (channel, value) in rgb.iter().enumerate() {
                            rgba[at + channel] = (value * 255.0 + 0.5) as u8;
                        }
                    }
                }
                VideoFrame::new(
                    dimensions,
                    PixelFormat::Rgba8,
                    ColorRange::Full,
                    vec![Plane {
                        data: rgba,
                        stride: width * 4,
                    }],
                    limits,
                )
            }
            _ => {
                // Limited range puts Y' on 64 to 940 and chroma on 64 to 960;
                // full range uses every code value.
                let (y_offset, y_scale, c_scale) = match range {
                    ColorRange::Full => (0.0, 1023.0, 1023.0),
                    _ => (64.0, 876.0, 896.0),
                };
                let mut luma = vec![0u8; width * height * 2];
                let mut sums = vec![[0f32; 2]; chroma_samples];
                let mut counts = vec![0u8; chroma_samples];
                for y in 0..height {
                    for x in 0..width {
                        let [r, g, b] = pixel(x, y);
                        let y_prime = KR * r + KG * g + KB * b;
                        let at = (y * width + x) * 2;
                        luma[at..at + 2].copy_from_slice(&code(y_offset + y_scale * y_prime));
                        let c = (y / 2) * chroma_width + x / 2;
                        sums[c][0] += (b - y_prime) / CB_SCALE;
                        sums[c][1] += (r - y_prime) / CR_SCALE;
                        counts[c] += 1;
                    }
                }
                let mut cb = vec![0u8; chroma_samples * 2];
                let mut cr = vec![0u8; chroma_samples * 2];
                for (c, (sum, count)) in sums.iter().zip(&counts).enumerate() {
                    let count = f32::from(*count);
                    cb[c * 2..c * 2 + 2].copy_from_slice(&code(512.0 + c_scale * sum[0] / count));
                    cr[c * 2..c * 2 + 2].copy_from_slice(&code(512.0 + c_scale * sum[1] / count));
                }
                VideoFrame::new(
                    dimensions,
                    PixelFormat::Yuv420p10,
                    range,
                    vec![
                        Plane {
                            data: luma,
                            stride: width * 2,
                        },
                        Plane {
                            data: cb,
                            stride: chroma_width * 2,
                        },
                        Plane {
                            data: cr,
                            stride: chroma_width * 2,
                        },
                    ],
                    limits,
                )
            }
        }
    }
}

/// The largest 10-bit code value, which normalizes base-layer samples to
/// the range 0 to 1.
const BL_MAX: f32 = 1023.0;

/// The BT.2020 non-constant-luminance luma weights and chroma scales.
const KR: f32 = 0.2627;
const KB: f32 = 0.0593;
const KG: f32 = 1.0 - KR - KB;
const CB_SCALE: f32 = 2.0 * (1.0 - KB);
const CR_SCALE: f32 = 2.0 * (1.0 - KR);

/// A 10-bit code value, rounded and clamped, as little-endian bytes.
fn code(value: f32) -> [u8; 2] {
    (value.round().clamp(0.0, 1023.0) as u16).to_le_bytes()
}

/// One RPU's mapping curves, prepared for evaluation: luma as a table over
/// every 10-bit code value, chroma as pieces.
#[derive(Debug)]
struct Curves {
    luma: Vec<f32>,
    chroma: [Curve; 2],
}

impl Curves {
    fn new(rpu: &Rpu, components: &[MappingComponent; 3]) -> Result<Self> {
        let sequence = rpu
            .header
            .sequence_info
            .as_ref()
            .ok_or_else(|| malformed("the RPU's mapping has no sequence information"))?;
        let bit_depths = sequence
            .bit_depths
            .as_ref()
            .ok_or_else(|| malformed("the RPU's mapping has no bit depths"))?;
        if bit_depths.bl_bit_depth() != 10 {
            return Err(unsupported(
                "profile 5 reconstruction needs a 10-bit base layer",
            ));
        }
        if !bit_depths.disable_residual_flag {
            return Err(unsupported(
                "profile 5 reconstruction has no enhancement layer to add",
            ));
        }
        // `coefficient_log2_denom` is at most 32, which the parser checks.
        let denominator = 2f64.powi(sequence.coefficient_log2_denom as i32);
        let value = |c: &Coefficient| -> f32 {
            if sequence.coefficient_data_type == 0 {
                (f64::from(c.int) + f64::from(c.frac) / denominator) as f32
            } else {
                f32::from_bits(c.frac)
            }
        };
        let luma_curve = Curve::new(&components[0], &value)?;
        if luma_curve
            .pieces
            .iter()
            .any(|piece| matches!(piece, Piece::Mmr { .. }))
        {
            return Err(unsupported("luma mapped by MMR"));
        }
        let luma = (0..=1023u16)
            .map(|code| {
                let x = f32::from(code) / BL_MAX;
                luma_curve.map(x, [x, 0.0, 0.0])
            })
            .collect();
        Ok(Self {
            luma,
            chroma: [
                Curve::new(&components[1], &value)?,
                Curve::new(&components[2], &value)?,
            ],
        })
    }
}

/// One component's curve: its pivots, normalized to 0 to 1, and a piece
/// between each pair of them.
#[derive(Debug)]
struct Curve {
    pivots: Vec<f32>,
    pieces: Vec<Piece>,
}

#[derive(Debug)]
enum Piece {
    /// `coefficients[i]` multiplies `x^i`.
    Polynomial { coefficients: [f32; 3] },
    /// A constant, then per order the seven coefficients of `y`, `u`, `v`,
    /// `yu`, `yv`, `uv` and `yuv` raised to that order.
    Mmr {
        constant: f32,
        coefficients: Vec<[f32; 7]>,
    },
}

impl Curve {
    fn new(component: &MappingComponent, value: &dyn Fn(&Coefficient) -> f32) -> Result<Self> {
        let pivots: Vec<f32> = component
            .pivots()
            .iter()
            .map(|pivot| *pivot as f32 / BL_MAX)
            .collect();
        if pivots.len() < 2 || component.pieces.len() + 1 != pivots.len() {
            return Err(malformed(
                "a mapping curve needs one piece per pair of pivots",
            ));
        }
        let pieces = component
            .pieces
            .iter()
            .map(|piece| match piece {
                MappingPiece::Polynomial { coefficients } => {
                    let mut c = [0f32; 3];
                    for (slot, coefficient) in c.iter_mut().zip(coefficients) {
                        *slot = value(coefficient);
                    }
                    Piece::Polynomial { coefficients: c }
                }
                MappingPiece::Mmr {
                    constant,
                    coefficients,
                    ..
                } => Piece::Mmr {
                    constant: value(constant),
                    coefficients: coefficients
                        .iter()
                        .map(|row| row.map(|coefficient| value(&coefficient)))
                        .collect(),
                },
            })
            .collect();
        Ok(Self { pivots, pieces })
    }

    /// The output value of `x`, this component's own base-layer value, with
    /// `yuv` the three base-layer components MMR reads. Values outside the
    /// pivots are clamped to them, and the result to 0 to 1.
    fn map(&self, x: f32, yuv: [f32; 3]) -> f32 {
        let last = self.pivots.len() - 1;
        let x = x.clamp(self.pivots[0], self.pivots[last]);
        let piece = self.pivots[1..last]
            .iter()
            .take_while(|pivot| x >= **pivot)
            .count();
        let out = match &self.pieces[piece] {
            Piece::Polynomial { coefficients: c } => c[0] + x * (c[1] + x * c[2]),
            Piece::Mmr {
                constant,
                coefficients,
            } => {
                let [y, u, v] = yuv;
                let terms = [y, u, v, y * u, y * v, u * v, y * u * v];
                let mut power = terms;
                let mut sum = *constant;
                for (order, row) in coefficients.iter().enumerate() {
                    if order > 0 {
                        for (p, t) in power.iter_mut().zip(terms) {
                            *p *= t;
                        }
                    }
                    sum += row.iter().zip(power).map(|(c, p)| c * p).sum::<f32>();
                }
                sum
            }
        };
        out.clamp(0.0, 1.0)
    }
}

/// The display-management payload's color matrices: reshaped IPT to
/// PQ-coded LMS, and linear LMS to linear BT.2020 RGB.
#[derive(Debug)]
struct Matrices {
    ipt_to_lms: [f32; 9],
    ipt_offset: [f32; 3],
    lms_to_rgb: [f32; 9],
}

impl Matrices {
    fn new(dm: &DmData) -> Result<Self> {
        let ipt_to_lms = dm.ycc_to_rgb_coef.map(|c| f32::from(c) / 8192.0);
        let ipt_offset = dm
            .ycc_to_rgb_offset
            .map(|o| (f64::from(o) / f64::from(1u32 << 28)) as f32);
        let rgb_to_lms = dm.rgb_to_lms_coef.map(|c| f64::from(c) / 16384.0);
        let lms_to_rgb = invert(rgb_to_lms)
            .ok_or_else(|| malformed("the RPU's RGB to LMS matrix cannot be inverted"))?
            .map(|c| c as f32);
        Ok(Self {
            ipt_to_lms,
            ipt_offset,
            lms_to_rgb,
        })
    }

    /// PQ-coded BT.2020 R'G'B', each 0 to 1, of one reshaped IPT sample.
    fn ipt_to_pq_rgb(&self, ipt: [f32; 3], tables: &PqTables) -> [f32; 3] {
        let d = [
            ipt[0] - self.ipt_offset[0],
            ipt[1] - self.ipt_offset[1],
            ipt[2] - self.ipt_offset[2],
        ];
        let lms = multiply(&self.ipt_to_lms, d).map(|v| tables.eotf(v));
        multiply(&self.lms_to_rgb, lms).map(|v| tables.inverse_eotf(v))
    }
}

fn multiply(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// The inverse of a row-major 3x3 matrix, or `None` when it is singular.
fn invert(m: [f64; 9]) -> Option<[f64; 9]> {
    let cofactor = [
        m[4] * m[8] - m[5] * m[7],
        m[5] * m[6] - m[3] * m[8],
        m[3] * m[7] - m[4] * m[6],
        m[2] * m[7] - m[1] * m[8],
        m[0] * m[8] - m[2] * m[6],
        m[1] * m[6] - m[0] * m[7],
        m[1] * m[5] - m[2] * m[4],
        m[2] * m[3] - m[0] * m[5],
        m[0] * m[4] - m[1] * m[3],
    ];
    let determinant = m[0] * cofactor[0] + m[1] * cofactor[1] + m[2] * cofactor[2];
    if determinant.abs() < 1e-9 {
        return None;
    }
    // The adjugate is the transposed cofactor matrix.
    Some([
        cofactor[0] / determinant,
        cofactor[3] / determinant,
        cofactor[6] / determinant,
        cofactor[1] / determinant,
        cofactor[4] / determinant,
        cofactor[7] / determinant,
        cofactor[2] / determinant,
        cofactor[5] / determinant,
        cofactor[8] / determinant,
    ])
}

/// SMPTE ST 2084 constants.
const M1: f64 = 2610.0 / 16384.0;
const M2: f64 = 2523.0 / 4096.0 * 128.0;
const C1: f64 = 3424.0 / 4096.0;
const C2: f64 = 2413.0 / 4096.0 * 32.0;
const C3: f64 = 2392.0 / 4096.0 * 32.0;

/// The PQ EOTF: a code value 0 to 1 to linear light, 1 being 10,000 cd/m².
fn pq_eotf(code: f64) -> f64 {
    let p = code.clamp(0.0, 1.0).powf(1.0 / M2);
    ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1)
}

/// The PQ inverse EOTF: linear light 0 to 1 to a code value.
fn pq_inverse_eotf(linear: f64) -> f64 {
    let l = linear.clamp(0.0, 1.0).powf(M1);
    ((C1 + C2 * l) / (1.0 + C3 * l)).powf(M2)
}

/// How many intervals the PQ tables divide their input into.
const TABLE_STEPS: usize = 4096;

/// Tables of the PQ EOTF and its inverse, linearly interpolated. The
/// inverse EOTF is steep near black, so its table is indexed by the fourth
/// root of linear light, over which it is close to linear.
struct PqTables {
    eotf: Vec<f32>,
    inverse_eotf: Vec<f32>,
}

fn tables() -> &'static PqTables {
    static TABLES: OnceLock<PqTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let steps = TABLE_STEPS as f64;
        PqTables {
            eotf: (0..=TABLE_STEPS)
                .map(|i| pq_eotf(i as f64 / steps) as f32)
                .collect(),
            inverse_eotf: (0..=TABLE_STEPS)
                .map(|i| pq_inverse_eotf((i as f64 / steps).powi(4)) as f32)
                .collect(),
        }
    })
}

impl PqTables {
    fn eotf(&self, code: f32) -> f32 {
        lerp(&self.eotf, code.clamp(0.0, 1.0))
    }

    fn inverse_eotf(&self, linear: f32) -> f32 {
        lerp(&self.inverse_eotf, linear.clamp(0.0, 1.0).sqrt().sqrt())
    }
}

fn lerp(table: &[f32], t: f32) -> f32 {
    let position = t * TABLE_STEPS as f32;
    let index = (position as usize).min(TABLE_STEPS - 1);
    let fraction = position - index as f32;
    table[index] + (table[index + 1] - table[index]) * fraction
}

fn malformed(message: &str) -> Error {
    Error::new(
        ErrorKind::MalformedMedia,
        format!("Dolby Vision profile 5: {message}"),
    )
}

fn unsupported(message: &str) -> Error {
    Error::new(
        ErrorKind::Unsupported,
        format!("Dolby Vision profile 5: {message}"),
    )
}

fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::super::{BitDepths, RawBits, RpuHeader, RpuMapping, SequenceInfo};
    use super::*;

    const DENOM: u32 = 16;

    fn c(value: f64) -> Coefficient {
        let scaled = (value * f64::from(1u32 << DENOM)).round() as i64;
        Coefficient {
            int: (scaled >> DENOM) as i32,
            frac: (scaled & ((1 << DENOM) - 1)) as u32,
        }
    }

    fn polynomial(coefficients: &[f64]) -> MappingPiece {
        MappingPiece::Polynomial {
            coefficients: coefficients.iter().map(|v| c(*v)).collect(),
        }
    }

    fn component(pivots: &[u32], pieces: Vec<MappingPiece>) -> MappingComponent {
        let mut previous = 0;
        MappingComponent {
            pivot_deltas: pivots
                .iter()
                .map(|pivot| {
                    let delta = pivot - previous;
                    previous = *pivot;
                    delta
                })
                .collect(),
            pieces,
        }
    }

    /// An identity IPT to LMS matrix with no offsets, and an identity RGB to
    /// LMS matrix: reconstruction is then the PQ round trip alone.
    fn identity_dm() -> DmData {
        DmData {
            affected_dm_metadata_id: 0,
            current_dm_metadata_id: 0,
            scene_refresh_flag: 0,
            ycc_to_rgb_coef: [8192, 0, 0, 0, 8192, 0, 0, 0, 8192],
            ycc_to_rgb_offset: [0; 3],
            rgb_to_lms_coef: [16384, 0, 0, 0, 16384, 0, 0, 0, 16384],
            signal_eotf: 65535,
            signal_eotf_param0: 0,
            signal_eotf_param1: 0,
            signal_eotf_param2: 0,
            signal_bit_depth: 12,
            signal_color_space: 0,
            signal_chroma_format: 0,
            signal_full_range_flag: 1,
            source_min_pq: 0,
            source_max_pq: 4095,
            source_diagonal: 42,
            cmv29_blocks: Vec::new(),
            cmv40_blocks: None,
        }
    }

    fn header(profile: u8, prev: Option<u32>) -> RpuHeader {
        RpuHeader {
            rpu_type: 2,
            rpu_format: 18,
            vdr_rpu_profile: profile,
            vdr_rpu_level: 0,
            sequence_info: Some(SequenceInfo {
                chroma_resampling_explicit_filter_flag: false,
                coefficient_data_type: 0,
                coefficient_log2_denom: DENOM,
                vdr_rpu_normalized_idc: 1,
                bl_video_full_range_flag: true,
                bit_depths: Some(BitDepths {
                    bl_bit_depth_minus8: 2,
                    el_bit_depth_minus8: 2,
                    vdr_bit_depth_minus8: 4,
                    spatial_resampling_filter_flag: false,
                    reserved_zero_3bits: 0,
                    el_spatial_resampling_filter_flag: false,
                    disable_residual_flag: true,
                }),
            }),
            vdr_dm_metadata_present: true,
            prev_vdr_rpu_id: prev,
        }
    }

    /// An RPU mapping every component through `components`, with `dm`.
    fn rpu(id: u32, components: [MappingComponent; 3], dm: Option<DmData>) -> Rpu {
        let mut header = header(0, None);
        header.vdr_dm_metadata_present = dm.is_some();
        Rpu {
            header,
            mapping: Some(RpuMapping {
                vdr_rpu_id: id,
                mapping_color_space: 0,
                mapping_chroma_format_idc: 0,
                components,
                nlq_method_idc: None,
                num_x_partitions_minus1: 0,
                num_y_partitions_minus1: 0,
                nlq: None,
            }),
            dm,
            trailing_bits: RawBits::default(),
        }
    }

    fn identity_components() -> [MappingComponent; 3] {
        std::array::from_fn(|_| component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]))
    }

    fn reuse(prev: u32, dm: Option<DmData>) -> Rpu {
        let mut header = header(0, Some(prev));
        header.vdr_dm_metadata_present = dm.is_some();
        Rpu {
            header,
            mapping: None,
            dm,
            trailing_bits: RawBits::default(),
        }
    }

    fn curves(components: [MappingComponent; 3]) -> Curves {
        let rpu = rpu(0, components, None);
        Curves::new(&rpu, &rpu.mapping.as_ref().unwrap().components).unwrap()
    }

    /// A flat `Yuv420p10` frame.
    fn frame(width: u32, height: u32, [y, u, v]: [u16; 3]) -> VideoFrame {
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let fill = |value: u16, count: usize| value.to_le_bytes().repeat(count);
        VideoFrame::new(
            VideoDimensions::new(width, height, &Limits::default()).unwrap(),
            PixelFormat::Yuv420p10,
            ColorRange::Full,
            vec![
                Plane {
                    data: fill(y, w * h),
                    stride: w * 2,
                },
                Plane {
                    data: fill(u, cw * ch),
                    stride: cw * 2,
                },
                Plane {
                    data: fill(v, cw * ch),
                    stride: cw * 2,
                },
            ],
            &Limits::default(),
        )
        .unwrap()
    }

    fn samples(frame: &VideoFrame, plane: usize) -> Vec<u16> {
        frame.planes[plane]
            .data
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect()
    }

    #[test]
    fn a_polynomial_curve_picks_its_piece_by_pivot_and_clamps() {
        let curve = &curves([
            component(
                &[100, 512, 900],
                vec![polynomial(&[0.1, 0.5]), polynomial(&[0.0, 0.2, 0.5])],
            ),
            component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
            component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
        ])
        .luma;
        let at = |code: u16| f64::from(curve[usize::from(code)]);
        let x = |code: f64| code / 1023.0;
        // Below the first pivot, the value is the first pivot's.
        assert!((at(0) - (0.1 + 0.5 * x(100.0))).abs() < 1e-5);
        assert!((at(300) - (0.1 + 0.5 * x(300.0))).abs() < 1e-5);
        // From the middle pivot on, the second piece.
        let second = |v: f64| 0.2 * x(v) + 0.5 * x(v) * x(v);
        assert!((at(512) - second(512.0)).abs() < 1e-5);
        assert!((at(700) - second(700.0)).abs() < 1e-5);
        // Above the last pivot, the last pivot's value.
        assert!((at(1023) - second(900.0)).abs() < 1e-5);
    }

    #[test]
    fn mapped_values_are_clamped_to_the_signal_range() {
        let curve = &curves([
            component(&[0, 1023], vec![polynomial(&[-0.5, 3.0])]),
            component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
            component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
        ])
        .luma;
        assert_eq!(curve[0], 0.0);
        assert_eq!(curve[1023], 1.0);
    }

    #[test]
    fn mmr_sums_every_order_of_the_seven_cross_terms() {
        let rows = [
            [0.01, 0.5, 0.02, 0.03, 0.04, 0.05, 0.06],
            [0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13],
            [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07],
        ];
        let mmr = MappingPiece::Mmr {
            order_minus1: 2,
            constant: c(0.1),
            coefficients: rows.iter().map(|row| row.map(c)).collect(),
        };
        let chroma = component(&[0, 1023], vec![mmr]);
        let curves = curves([
            component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
            chroma.clone(),
            chroma,
        ]);
        let (y, u, v) = (0.4f64, 0.6f64, 0.3f64);
        let terms = [y, u, v, y * u, y * v, u * v, y * u * v];
        let mut expected = 0.1;
        for (order, row) in rows.iter().enumerate() {
            for (coefficient, term) in row.iter().zip(terms) {
                expected += coefficient * term.powi(order as i32 + 1);
            }
        }
        let got = curves.chroma[0].map(u as f32, [y as f32, u as f32, v as f32]);
        assert!(
            (f64::from(got) - expected).abs() < 1e-4,
            "{got} for {expected}"
        );
    }

    #[test]
    fn floating_point_coefficients_are_read_as_ieee_754_bits() {
        let mut rpu = rpu(0, identity_components(), None);
        let sequence = rpu.header.sequence_info.as_mut().unwrap();
        sequence.coefficient_data_type = 1;
        sequence.coefficient_log2_denom = 0;
        let float = |v: f32| Coefficient {
            int: 0,
            frac: v.to_bits(),
        };
        rpu.mapping.as_mut().unwrap().components[0] = component(
            &[0, 1023],
            vec![MappingPiece::Polynomial {
                coefficients: vec![float(0.25), float(0.5)],
            }],
        );
        let curves = Curves::new(&rpu, &rpu.mapping.as_ref().unwrap().components).unwrap();
        assert!((curves.luma[1023] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn negative_fixed_point_coefficients_keep_their_fraction_positive() {
        assert_eq!(c(-0.25).int, -1);
        let curves = curves([
            component(&[0, 1023], vec![polynomial(&[0.5, -0.25])]),
            component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
            component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
        ]);
        assert!((curves.luma[1023] - 0.25).abs() < 1e-5);
    }

    #[test]
    fn luma_mapped_by_mmr_and_other_base_layers_are_unsupported() {
        let mut components = identity_components();
        components[0] = component(
            &[0, 1023],
            vec![MappingPiece::Mmr {
                order_minus1: 0,
                constant: c(0.0),
                coefficients: vec![[c(1.0); 7]],
            }],
        );
        let error =
            Profile5Reshaping::from_rpu(&rpu(0, components, Some(identity_dm()))).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);

        let mut eight_bit = rpu(0, identity_components(), Some(identity_dm()));
        let depths = eight_bit.header.sequence_info.as_mut().unwrap();
        depths.bit_depths.as_mut().unwrap().bl_bit_depth_minus8 = 0;
        assert!(!is_profile5_rpu(&eight_bit));
        let error = Profile5Reshaping::from_rpu(&eight_bit).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);

        let mut residual = rpu(0, identity_components(), Some(identity_dm()));
        let depths = residual.header.sequence_info.as_mut().unwrap();
        depths.bit_depths.as_mut().unwrap().disable_residual_flag = false;
        assert!(!is_profile5_rpu(&residual));
        assert_eq!(
            Profile5Reshaping::from_rpu(&residual).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
    }

    #[test]
    fn profile_5_is_told_apart_from_profile_8() {
        let mut rpu = rpu(0, identity_components(), Some(identity_dm()));
        assert!(is_profile5_rpu(&rpu));
        rpu.header.vdr_rpu_profile = 1;
        assert!(!is_profile5_rpu(&rpu));
        rpu.header.vdr_rpu_profile = 0;
        rpu.header
            .sequence_info
            .as_mut()
            .unwrap()
            .bl_video_full_range_flag = false;
        assert!(!is_profile5_rpu(&rpu));
        rpu.header.sequence_info = None;
        assert!(!is_profile5_rpu(&rpu));
    }

    #[test]
    fn a_reused_rpu_takes_the_named_mapping_and_the_last_matrices() {
        let mut reshaper = Profile5Reshaper::new();
        // Nothing to reuse yet.
        let error = reshaper.resolve(&reuse(3, None)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
        let error = reshaper
            .resolve(&rpu(0, identity_components(), None))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);

        let mut halved = identity_components();
        halved[0] = component(&[0, 1023], vec![polynomial(&[0.0, 0.5])]);
        let first = reshaper
            .resolve(&rpu(3, halved, Some(identity_dm())))
            .unwrap();
        reshaper
            .resolve(&rpu(4, identity_components(), None))
            .unwrap();
        let reused = reshaper.resolve(&reuse(3, None)).unwrap();
        assert!(Arc::ptr_eq(&first.curves, &reused.curves));
        assert!(Arc::ptr_eq(&first.matrices, &reused.matrices));

        let error = reshaper.resolve(&reuse(16, None)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
        let error = reshaper
            .resolve(&rpu(16, identity_components(), Some(identity_dm())))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
        let mut neither = reuse(0, None);
        neither.header.prev_vdr_rpu_id = None;
        assert_eq!(
            reshaper.resolve(&neither).unwrap_err().kind(),
            ErrorKind::MalformedMedia
        );
    }

    #[test]
    fn a_singular_rgb_to_lms_matrix_is_malformed() {
        let mut dm = identity_dm();
        dm.rgb_to_lms_coef = [16384, 0, 0, 16384, 0, 0, 0, 0, 16384];
        let error =
            Profile5Reshaping::from_rpu(&rpu(0, identity_components(), Some(dm))).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    }

    #[test]
    fn matrix_inversion_inverts() {
        let m = [2.0, 1.0, 0.5, 0.25, 3.0, 1.0, 0.0, 0.5, 4.0];
        let inverse = invert(m).unwrap();
        for row in 0..3 {
            for column in 0..3 {
                let product: f64 = (0..3)
                    .map(|k| m[row * 3 + k] * inverse[k * 3 + column])
                    .sum();
                let identity = if row == column { 1.0 } else { 0.0 };
                assert!((product - identity).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn the_pq_tables_follow_st_2084() {
        let tables = tables();
        for step in 0..=1000 {
            let code = f64::from(step) / 1000.0;
            let linear = pq_eotf(code);
            let table = f64::from(tables.eotf(code as f32));
            assert!(
                (table - linear).abs() <= 2e-4 * linear.max(1e-3),
                "EOTF at {code}"
            );
            let back = f64::from(tables.inverse_eotf(linear as f32));
            assert!((back - code).abs() < 2e-4, "inverse EOTF at {code}: {back}");
        }
        // 100 cd/m² is PQ code value 0.508.
        assert!((pq_inverse_eotf(0.01) - 0.508).abs() < 1e-3);
    }

    #[test]
    fn identity_curves_and_matrices_round_trip_the_pq_signal() {
        let reshaping =
            Profile5Reshaping::from_rpu(&rpu(0, identity_components(), Some(identity_dm())))
                .unwrap();
        // A gray of PQ code value 0.5, and 0.5 chroma: all three LMS = RGB components 0.5.
        let gray = (0.5f32 * 1023.0).round() as u16;
        for (width, height) in [(4, 2), (5, 3)] {
            let input = frame(width, height, [gray, gray, gray]);
            let yuv = reshaping
                .apply(
                    &input,
                    PixelFormat::Yuv420p10,
                    ColorRange::Limited,
                    &Limits::default(),
                )
                .unwrap();
            assert_eq!(yuv.color_range, ColorRange::Limited);
            let expected_y = (64.0 + 876.0 * f32::from(gray) / 1023.0).round() as u16;
            assert!(samples(&yuv, 0).iter().all(|y| y.abs_diff(expected_y) <= 1));
            assert!(samples(&yuv, 1).iter().all(|c| c.abs_diff(512) <= 1));
            assert!(samples(&yuv, 2).iter().all(|c| c.abs_diff(512) <= 1));
            assert_eq!(yuv.planes[1].stride, width.div_ceil(2) as usize * 2);

            let full = reshaping
                .apply(
                    &input,
                    PixelFormat::Yuv420p10,
                    ColorRange::Full,
                    &Limits::default(),
                )
                .unwrap();
            assert_eq!(full.color_range, ColorRange::Full);
            assert!(samples(&full, 0).iter().all(|y| y.abs_diff(gray) <= 1));
            assert!(samples(&full, 1).iter().all(|c| c.abs_diff(512) <= 1));

            let rgba = reshaping
                .apply(
                    &input,
                    PixelFormat::Rgba8,
                    ColorRange::Limited,
                    &Limits::default(),
                )
                .unwrap();
            assert_eq!(rgba.color_range, ColorRange::Full);
            for pixel in rgba.planes[0].data.chunks_exact(4) {
                assert!(pixel[..3].iter().all(|v| v.abs_diff(128) <= 1), "{pixel:?}");
                assert_eq!(pixel[3], 255);
            }
        }
    }

    #[test]
    fn apply_refuses_other_formats_and_oversized_work() {
        let reshaping =
            Profile5Reshaping::from_rpu(&rpu(0, identity_components(), Some(identity_dm())))
                .unwrap();
        let input = frame(4, 4, [512, 512, 512]);
        let error = reshaping
            .apply(
                &input,
                PixelFormat::Bgra8,
                ColorRange::Limited,
                &Limits::default(),
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let rgba = reshaping
            .apply(
                &input,
                PixelFormat::Rgba8,
                ColorRange::Limited,
                &Limits::default(),
            )
            .unwrap();
        let error = reshaping
            .apply(
                &rgba,
                PixelFormat::Rgba8,
                ColorRange::Limited,
                &Limits::default(),
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let limits = Limits {
            max_allocation_bytes: 16,
            ..Limits::default()
        };
        let error = reshaping
            .apply(&input, PixelFormat::Yuv420p10, ColorRange::Limited, &limits)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit);
    }
}
