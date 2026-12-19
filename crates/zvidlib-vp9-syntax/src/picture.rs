//! A decoded VP9 picture's conversion to `Rgba8`.

use zvidlib_color::{FilterFrame, FilterPlane, MatrixCoefficients, convert_to_rgba8};
use zvidlib_core::{ColorRange, Limits, PixelFormat, Result, VideoDimensions, VideoFrame};

use crate::{CS_RGB, DecodedPicture, limit, malformed};

/// The conversion matrix for a VP9 `color_space`: `CS_BT_709` (2) and
/// `CS_BT_2020` (5) have their own, `CS_RGB` (7), whose planes are G, B and
/// R, is the identity, and everything else, including `CS_UNKNOWN`,
/// `CS_BT_601` and `CS_SMPTE_170`, uses BT.601.
#[doc(hidden)]
pub fn matrix_for(color_space: u8) -> MatrixCoefficients {
    match color_space {
        2 => MatrixCoefficients::Bt709,
        5 => MatrixCoefficients::Bt2020Ncl,
        CS_RGB => MatrixCoefficients::Identity,
        _ => MatrixCoefficients::Bt601,
    }
}

/// The 8-bit samples of a plane: the plane itself at 8 bits, and above it
/// each little-endian sample rounded to 8 bits, so that 10- and 12-bit
/// pictures convert with the same matrix and range handling as 8-bit ones.
fn eight_bit_samples(plane: &[u8], bit_depth: u8) -> Result<Vec<u8>> {
    if bit_depth == 8 {
        return Ok(plane.to_vec());
    }
    if !(9..=16).contains(&bit_depth) || plane.len() % 2 != 0 {
        return Err(malformed(format!(
            "invalid VP9 decoded plane of bit depth {bit_depth}"
        )));
    }
    let shift = u32::from(bit_depth - 8);
    let round = 1u32 << (shift - 1);
    Ok(plane
        .chunks_exact(2)
        .map(|pair| {
            let sample = u32::from(u16::from_le_bytes([pair[0], pair[1]]));
            ((sample + round) >> shift).min(255) as u8
        })
        .collect())
}

pub fn picture_to_rgba(picture: &DecodedPicture, limits: &Limits) -> Result<VideoFrame> {
    let width = picture.width;
    let height = picture.height;
    let dimensions = VideoDimensions::new(width as u32, height as u32, limits)?;
    let plane = |index: usize, plane_width: usize, plane_height: usize| {
        FilterPlane::from_samples(
            plane_width,
            plane_height,
            eight_bit_samples(&picture.planes[index], picture.bit_depth)?,
            limits,
        )
        .map_err(|error| malformed(format!("invalid VP9 decoded plane: {error}")))
    };
    let chroma_width = width.div_ceil(1 << usize::from(picture.subsampling_x));
    let chroma_height = height.div_ceil(1 << usize::from(picture.subsampling_y));
    let frame = FilterFrame::new_yuv(
        plane(0, width, height)?,
        plane(1, chroma_width, chroma_height)?,
        plane(2, chroma_width, chroma_height)?,
        picture.subsampling_x,
        picture.subsampling_y,
    )
    .map_err(|error| malformed(format!("invalid VP9 decoded plane layout: {error}")))?;
    // An RGB picture is always full range.
    let color_range = if picture.full_range || picture.color_space == CS_RGB {
        ColorRange::Full
    } else {
        ColorRange::Limited
    };
    let rgba = convert_to_rgba8(&frame, color_range, matrix_for(picture.color_space), limits)?;
    let stride = width
        .checked_mul(4)
        .ok_or_else(|| limit("VP9 RGBA stride overflows"))?;
    VideoFrame::new(
        dimensions,
        PixelFormat::Rgba8,
        color_range,
        vec![zvidlib_core::Plane { data: rgba, stride }],
        limits,
    )
}
