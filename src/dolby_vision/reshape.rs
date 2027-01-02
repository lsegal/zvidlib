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
    /// `output` is `PixelFormat::Yuv420p10`, for limited-range BT.2020
    /// non-constant-luminance Y'CbCr, or `PixelFormat::Rgba8`, for
    /// full-range PQ-coded BT.2020 R'G'B' with opaque alpha. Chroma is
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
            let ipt = [
                curves.luma[usize::from(sample(0, x, y))],
                ct[at],
                cp[at],
            ];
            self.matrices.ipt_to_pq_rgb(ipt, tables)
        };

        let dimensions = VideoDimensions::new(frame.dimensions.width, frame.dimensions.height, limits)?;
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
                let mut luma = vec![0u8; width * height * 2];
                let mut sums = vec![[0f32; 2]; chroma_samples];
                let mut counts = vec![0u8; chroma_samples];
                for y in 0..height {
                    for x in 0..width {
                        let [r, g, b] = pixel(x, y);
                        let y_prime = KR * r + KG * g + KB * b;
                        let at = (y * width + x) * 2;
                        luma[at..at + 2].copy_from_slice(&limited(64.0 + 876.0 * y_prime));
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
                    cb[c * 2..c * 2 + 2].copy_from_slice(&limited(512.0 + 896.0 * sum[0] / count));
                    cr[c * 2..c * 2 + 2].copy_from_slice(&limited(512.0 + 896.0 * sum[1] / count));
                }
                VideoFrame::new(
                    dimensions,
                    PixelFormat::Yuv420p10,
                    ColorRange::Limited,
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
fn limited(value: f32) -> [u8; 2] {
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
            return Err(malformed("a mapping curve needs one piece per pair of pivots"));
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
