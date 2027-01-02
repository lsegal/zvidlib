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

mod color;
mod curves;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use self::color::{Matrices, PqTables, tables};
use self::curves::Curves;
use super::Rpu;
use crate::{
    ColorDescription, ColorRange, Error, ErrorKind, Limits, PixelFormat, Plane, Result,
    VideoDimensions, VideoFrame,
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
    /// downsampled again for `Yuv420p10` by averaging that block. The frame
    /// is tagged `ColorDescription::HDR10` in `VideoFrame::color_description`.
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

        let reconstruction = Reconstruction::new(self, frame);
        let dimensions =
            VideoDimensions::new(frame.dimensions.width, frame.dimensions.height, limits)?;
        let (format, range, planes) = match output {
            PixelFormat::Rgba8 => (
                PixelFormat::Rgba8,
                ColorRange::Full,
                vec![Plane {
                    data: reconstruction.rgba(),
                    stride: width * 4,
                }],
            ),
            _ => {
                let [luma, cb, cr] = reconstruction.yuv(range);
                let plane = |data, stride| Plane { data, stride };
                (
                    PixelFormat::Yuv420p10,
                    range,
                    vec![
                        plane(luma, width * 2),
                        plane(cb, chroma_width * 2),
                        plane(cr, chroma_width * 2),
                    ],
                )
            }
        };
        // Either format is PQ BT.2020, which the frame says (#979).
        Ok(VideoFrame::new(dimensions, format, range, planes, limits)?
            .with_color_description(Some(ColorDescription::HDR10)))
    }
}

/// One frame's reconstruction in progress: its base layer, and its reshaped
/// chroma at chroma resolution.
struct Reconstruction<'a> {
    reshaping: &'a Profile5Reshaping,
    planes: &'a [Plane],
    width: usize,
    height: usize,
    chroma_width: usize,
    ct: Vec<f32>,
    cp: Vec<f32>,
}

impl<'a> Reconstruction<'a> {
    /// Reshapes the chroma of `frame`, a `Yuv420p10` base layer. MMR takes
    /// the base layer's luma at chroma resolution too: the average of the
    /// two by two block.
    fn new(reshaping: &'a Profile5Reshaping, frame: &'a VideoFrame) -> Self {
        let width = frame.dimensions.width as usize;
        let height = frame.dimensions.height as usize;
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);
        let mut reconstruction = Self {
            reshaping,
            planes: &frame.planes,
            width,
            height,
            chroma_width,
            ct: vec![0f32; chroma_width * chroma_height],
            cp: vec![0f32; chroma_width * chroma_height],
        };
        let curves = &reshaping.curves;
        for cy in 0..chroma_height {
            for cx in 0..chroma_width {
                let yuv = [
                    reconstruction.block_luma(cx, cy) / BL_MAX,
                    f32::from(reconstruction.sample(1, cx, cy)) / BL_MAX,
                    f32::from(reconstruction.sample(2, cx, cy)) / BL_MAX,
                ];
                let at = cy * chroma_width + cx;
                reconstruction.ct[at] = curves.chroma[0].map(yuv[1], yuv);
                reconstruction.cp[at] = curves.chroma[1].map(yuv[2], yuv);
            }
        }
        reconstruction
    }

    /// One 10-bit base-layer sample.
    fn sample(&self, plane: usize, x: usize, y: usize) -> u16 {
        let p = &self.planes[plane];
        let at = y * p.stride + x * 2;
        u16::from_le_bytes([p.data[at], p.data[at + 1]]) & 0x3FF
    }

    /// The average base-layer luma code value of the block chroma sample
    /// (`cx`, `cy`) covers, clipped to the picture.
    fn block_luma(&self, cx: usize, cy: usize) -> f32 {
        let xs = cx * 2..(cx * 2 + 2).min(self.width);
        let ys = cy * 2..(cy * 2 + 2).min(self.height);
        let count = (xs.len() * ys.len()) as f32;
        let sum: u32 = ys
            .flat_map(|y| xs.clone().map(move |x| (x, y)))
            .map(|(x, y)| u32::from(self.sample(0, x, y)))
            .sum();
        sum as f32 / count
    }

    /// PQ-coded BT.2020 R'G'B' of one pixel.
    fn pixel(&self, x: usize, y: usize, tables: &PqTables) -> [f32; 3] {
        let at = (y / 2) * self.chroma_width + x / 2;
        let luma = self.reshaping.curves.luma[usize::from(self.sample(0, x, y))];
        self.reshaping
            .matrices
            .ipt_to_pq_rgb([luma, self.ct[at], self.cp[at]], tables)
    }

    /// Every pixel as `Rgba8`, opaque.
    fn rgba(&self) -> Vec<u8> {
        let tables = tables();
        let mut rgba = vec![255u8; self.width * self.height * 4];
        for y in 0..self.height {
            for x in 0..self.width {
                let at = (y * self.width + x) * 4;
                for (slot, value) in rgba[at..at + 3].iter_mut().zip(self.pixel(x, y, tables)) {
                    *slot = (value * 255.0 + 0.5) as u8;
                }
            }
        }
        rgba
    }

    /// The Y', Cb and Cr planes of BT.2020 non-constant-luminance Y'CbCr
    /// 4:2:0 in `range`, each two by two block's chroma averaged.
    fn yuv(&self, range: ColorRange) -> [Vec<u8>; 3] {
        // Limited range puts Y' on 64 to 940 and chroma on 64 to 960; full
        // range uses every code value.
        let (y_offset, y_scale, c_scale) = match range {
            ColorRange::Full => (0.0, 1023.0, 1023.0),
            _ => (64.0, 876.0, 896.0),
        };
        let tables = tables();
        let chroma_samples = self.ct.len();
        let mut luma = vec![0u8; self.width * self.height * 2];
        let mut sums = vec![[0f32; 3]; chroma_samples];
        for y in 0..self.height {
            for x in 0..self.width {
                let [r, g, b] = self.pixel(x, y, tables);
                let y_prime = KR * r + KG * g + KB * b;
                let at = (y * self.width + x) * 2;
                luma[at..at + 2].copy_from_slice(&code(y_offset + y_scale * y_prime));
                let sum = &mut sums[(y / 2) * self.chroma_width + x / 2];
                sum[0] += (b - y_prime) / CB_SCALE;
                sum[1] += (r - y_prime) / CR_SCALE;
                sum[2] += 1.0;
            }
        }
        let chroma = |component: usize| -> Vec<u8> {
            sums.iter()
                .flat_map(|sum| code(512.0 + c_scale * sum[component] / sum[2]))
                .collect()
        };
        [luma, chroma(0), chroma(1)]
    }
}

/// The largest 10-bit code value, which normalizes base-layer samples to
/// the range 0 to 1.
pub(super) const BL_MAX: f32 = 1023.0;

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

pub(super) fn malformed(message: &str) -> Error {
    Error::new(
        ErrorKind::MalformedMedia,
        format!("Dolby Vision profile 5: {message}"),
    )
}

pub(super) fn unsupported(message: &str) -> Error {
    Error::new(
        ErrorKind::Unsupported,
        format!("Dolby Vision profile 5: {message}"),
    )
}

fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}
