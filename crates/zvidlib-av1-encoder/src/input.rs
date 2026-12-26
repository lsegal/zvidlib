//! Turns a CPU input frame into the tightly packed, top-down planes the tile coder reads.
//!
//! `Gray8` is a single luma plane and codes a monochrome stream. `Yuv420p8` is copied plane by
//! plane. `Rgba8` and `Bgra8` are converted to 4:2:0 with the BT.601 matrix in the frame's
//! range, using the same integer coefficients as the native VP9 encoder: luma per pixel, and
//! chroma from each 2x2 block's averaged channels, replicating the last column and row of an
//! odd-sized frame.
//!
//! For 10-bit output, `Yuv420p10` planes are read as the low ten bits of little-endian 16-bit
//! words, and limited-range `Rgba8` and `Bgra8` are converted with the same BT.601 coefficients
//! kept two bits finer, as the native HEVC Main 10 encoder converts them.

use crate::{Error, ErrorKind, Orientation, PixelFormat, Result, VideoFrame};

/// Packed source planes: luma `width x height`, and for a color frame U and V of
/// `ceil(width / 2) x ceil(height / 2)` each.
pub(crate) struct SourcePlanes<P = u8> {
    pub(crate) luma: Vec<P>,
    pub(crate) chroma: Option<[Vec<P>; 2]>,
}

/// Whether the native AV1 encoder accepts `format` as input.
pub(crate) fn is_supported_input(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::Gray8
            | PixelFormat::Yuv420p8
            | PixelFormat::Yuv420p10
            | PixelFormat::Rgba8
            | PixelFormat::Bgra8
    )
}

/// Checks that every plane of `frame` holds its format's rows at its stride, returning the
/// `(row_bytes, rows)` of each.
fn checked_layouts(frame: &VideoFrame) -> Result<Vec<(usize, usize)>> {
    let invalid = |message: &str| Error::new(ErrorKind::InvalidInput, message);
    let layouts =
        zvidlib_core::media::required_plane_layouts(frame.dimensions, frame.pixel_format)?;
    if frame.planes.len() < layouts.len() {
        return Err(invalid(
            "AV1 input frame has too few planes for its pixel format",
        ));
    }
    for (plane, &(row_bytes, rows)) in frame.planes.iter().zip(&layouts) {
        let required = rows
            .checked_sub(1)
            .and_then(|last| last.checked_mul(plane.stride))
            .and_then(|bytes| bytes.checked_add(row_bytes))
            .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "AV1 plane size overflow"))?;
        if plane.stride < row_bytes || plane.data.len() < required {
            return Err(invalid(
                "an AV1 input plane is shorter than its stride and height",
            ));
        }
    }
    Ok(layouts)
}

/// The stored row of logical row `logical` of plane `index` in a plane `rows` tall, as a slice
/// `row_bytes` long.
fn stored_row(
    frame: &VideoFrame,
    orientation: Orientation,
    index: usize,
    logical: usize,
    rows: usize,
    row_bytes: usize,
) -> &[u8] {
    let stored = match orientation {
        Orientation::TopLeft => logical,
        Orientation::BottomLeft => rows - 1 - logical,
    };
    let plane = &frame.planes[index];
    &plane.data[stored * plane.stride..stored * plane.stride + row_bytes]
}

/// The 8-bit source planes of a `Gray8`, `Yuv420p8`, `Rgba8` or `Bgra8` frame.
pub(crate) fn source_planes(frame: &VideoFrame, orientation: Orientation) -> Result<SourcePlanes> {
    let layouts = checked_layouts(frame)?;
    let row = |index: usize, logical: usize, rows: usize, row_bytes: usize| {
        stored_row(frame, orientation, index, logical, rows, row_bytes)
    };
    let pack = |index: usize| {
        let (row_bytes, rows) = layouts[index];
        let mut packed = Vec::with_capacity(row_bytes * rows);
        for logical in 0..rows {
            packed.extend_from_slice(row(index, logical, rows, row_bytes));
        }
        packed
    };

    match frame.pixel_format {
        PixelFormat::Gray8 => Ok(SourcePlanes {
            luma: pack(0),
            chroma: None,
        }),
        PixelFormat::Yuv420p8 => Ok(SourcePlanes {
            luma: pack(0),
            chroma: Some([pack(1), pack(2)]),
        }),
        PixelFormat::Rgba8 | PixelFormat::Bgra8 => {
            let (width, height) = (layouts[0].0 / 4, layouts[0].1);
            let rows: Vec<&[u8]> = (0..height)
                .map(|logical| row(0, logical, height, width * 4))
                .collect();
            Ok(rgb_to_yuv420(
                &rows,
                width,
                frame.pixel_format == PixelFormat::Bgra8,
                frame.color_range == crate::ColorRange::Full,
            ))
        }
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "the native AV1 encoder requires Gray8, Yuv420p8, Rgba8 or Bgra8 input",
        )),
    }
}

/// The 10-bit source planes of a `Yuv420p10` frame, or of a limited-range `Rgba8` or `Bgra8`
/// frame converted to 10-bit 4:2:0. `Yuv420p10` samples above 1023 are clipped to it.
pub(crate) fn source_planes_10(
    frame: &VideoFrame,
    orientation: Orientation,
) -> Result<SourcePlanes<u16>> {
    let layouts = checked_layouts(frame)?;
    let row = |index: usize, logical: usize, rows: usize, row_bytes: usize| {
        stored_row(frame, orientation, index, logical, rows, row_bytes)
    };
    match frame.pixel_format {
        PixelFormat::Yuv420p10 => {
            let pack = |index: usize| {
                let (row_bytes, rows) = layouts[index];
                let mut packed = Vec::with_capacity(row_bytes / 2 * rows);
                for logical in 0..rows {
                    packed.extend(
                        row(index, logical, rows, row_bytes)
                            .chunks_exact(2)
                            .map(|word| u16::from_le_bytes([word[0], word[1]]).min(1023)),
                    );
                }
                packed
            };
            Ok(SourcePlanes {
                luma: pack(0),
                chroma: Some([pack(1), pack(2)]),
            })
        }
        PixelFormat::Rgba8 | PixelFormat::Bgra8
            if frame.color_range == crate::ColorRange::Limited =>
        {
            let (width, height) = (layouts[0].0 / 4, layouts[0].1);
            let rows: Vec<&[u8]> = (0..height)
                .map(|logical| row(0, logical, height, width * 4))
                .collect();
            Ok(rgb_to_yuv420_10(
                &rows,
                width,
                frame.pixel_format == PixelFormat::Bgra8,
            ))
        }
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "native AV1 10-bit encoding requires Yuv420p10, or limited-range Rgba8 or Bgra8, input",
        )),
    }
}

/// Limited-range BT.601 RGB to 10-bit 4:2:0 over top-down rows of 4-byte pixels: the 8-bit
/// conversion's coefficients with two more bits kept, luma from each pixel and chroma from each
/// 2x2 block's channel sums, replicating the last column and row of an odd-sized frame. Luma is
/// clamped to 64 through 940 and chroma to 64 through 960, the 10-bit studio swing, exactly as
/// the HEVC Main 10 encoder's conversion clamps them.
pub(crate) fn rgb_to_yuv420_10(rows: &[&[u8]], width: usize, bgra: bool) -> SourcePlanes<u16> {
    let height = rows.len();
    let (mut luma, mut cb, mut cr) = ([66, 129, 25], [-38, -74, 112], [112, -94, -18]);
    if bgra {
        luma.swap(0, 2);
        cb.swap(0, 2);
        cr.swap(0, 2);
    }
    let dot = |coefficients: [i32; 3], pixel: [i32; 3]| {
        coefficients[0] * pixel[0] + coefficients[1] * pixel[1] + coefficients[2] * pixel[2]
    };
    let mut y_plane = Vec::with_capacity(width * height);
    for row in rows {
        for pixel in row.chunks_exact(4) {
            let rgb = [pixel[0], pixel[1], pixel[2]].map(i32::from);
            y_plane.push((((dot(luma, rgb) + 32) >> 6) + 64).clamp(64, 940) as u16);
        }
    }
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    let mut u_plane = Vec::with_capacity(chroma_width * chroma_height);
    let mut v_plane = Vec::with_capacity(chroma_width * chroma_height);
    for cy in 0..chroma_height {
        let pair = [rows[cy * 2], rows[(cy * 2 + 1).min(height - 1)]];
        for cx in 0..chroma_width {
            let columns = [cx * 2, (cx * 2 + 1).min(width - 1)];
            let mut sum = [0_i32; 3];
            for (channel, sum) in sum.iter_mut().enumerate() {
                *sum = pair
                    .iter()
                    .flat_map(|row| columns.map(|column| i32::from(row[column * 4 + channel])))
                    .sum();
            }
            // The sums carry four pixels, so `>> 8` is the luma path's per-pixel `>> 6`.
            let chroma = |coefficients| (dot(coefficients, sum) + (512 << 8) + 128) >> 8;
            u_plane.push(chroma(cb).clamp(64, 960) as u16);
            v_plane.push(chroma(cr).clamp(64, 960) as u16);
        }
    }
    SourcePlanes {
        luma: y_plane,
        chroma: Some([u_plane, v_plane]),
    }
}

/// BT.601 RGB to 4:2:0 over top-down rows of 4-byte pixels.
pub(crate) fn rgb_to_yuv420(rows: &[&[u8]], width: usize, bgra: bool, full: bool) -> SourcePlanes {
    let height = rows.len();
    let (mut luma, luma_offset, mut cb, mut cr) = if full {
        ([77, 150, 29], 0, [-43, -85, 128], [128, -107, -21])
    } else {
        ([66, 129, 25], 16, [-38, -74, 112], [112, -94, -18])
    };
    if bgra {
        // Reorder the R, G, B rows to the pixels' byte order.
        luma.swap(0, 2);
        cb.swap(0, 2);
        cr.swap(0, 2);
    }
    let dot = |coefficients: [i32; 3], pixel: [i32; 3]| {
        (coefficients[0] * pixel[0] + coefficients[1] * pixel[1] + coefficients[2] * pixel[2] + 128)
            >> 8
    };
    let mut y_plane = Vec::with_capacity(width * height);
    for row in rows {
        for pixel in row.chunks_exact(4) {
            let rgb = [pixel[0], pixel[1], pixel[2]].map(i32::from);
            y_plane.push((dot(luma, rgb) + luma_offset).clamp(0, 255) as u8);
        }
    }
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    let mut u_plane = Vec::with_capacity(chroma_width * chroma_height);
    let mut v_plane = Vec::with_capacity(chroma_width * chroma_height);
    for cy in 0..chroma_height {
        let pair = [rows[cy * 2], rows[(cy * 2 + 1).min(height - 1)]];
        for cx in 0..chroma_width {
            let columns = [cx * 2, (cx * 2 + 1).min(width - 1)];
            let mut average = [0_i32; 3];
            for (channel, average) in average.iter_mut().enumerate() {
                let sum: i32 = pair
                    .iter()
                    .flat_map(|row| columns.map(|column| i32::from(row[column * 4 + channel])))
                    .sum();
                *average = (sum + 2) >> 2;
            }
            u_plane.push((dot(cb, average) + 128).clamp(0, 255) as u8);
            v_plane.push((dot(cr, average) + 128).clamp(0, 255) as u8);
        }
    }
    SourcePlanes {
        luma: y_plane,
        chroma: Some([u_plane, v_plane]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ColorRange, Limits, Plane, VideoDimensions};

    fn rgba(width: u32, height: u32, rows: Vec<u8>, format: PixelFormat) -> VideoFrame {
        VideoFrame::new(
            VideoDimensions::new(width, height, &Limits::default()).unwrap(),
            format,
            ColorRange::Limited,
            vec![Plane {
                data: rows,
                stride: width as usize * 4,
            }],
            &Limits::default(),
        )
        .unwrap()
    }

    #[test]
    fn rgb_converts_with_bt601_and_bottom_up_frames_are_flipped() {
        // 3x3: odd in both directions, so the last chroma column and row
        // average the frame's edge with itself.
        let pixels: Vec<u8> = (0..9_u8)
            .flat_map(|index| [index * 28, 255 - index * 20, index * 9, 255])
            .collect();
        let top_down = source_planes(
            &rgba(3, 3, pixels.clone(), PixelFormat::Rgba8),
            Orientation::TopLeft,
        )
        .unwrap();
        let flipped: Vec<u8> = pixels.chunks_exact(12).rev().flatten().copied().collect();
        let bottom_up = source_planes(
            &rgba(3, 3, flipped, PixelFormat::Rgba8),
            Orientation::BottomLeft,
        )
        .unwrap();
        assert_eq!(top_down.luma, bottom_up.luma);
        assert_eq!(top_down.chroma, bottom_up.chroma);

        let bgra: Vec<u8> = pixels
            .chunks_exact(4)
            .flat_map(|pixel| [pixel[2], pixel[1], pixel[0], pixel[3]])
            .collect();
        let from_bgra =
            source_planes(&rgba(3, 3, bgra, PixelFormat::Bgra8), Orientation::TopLeft).unwrap();
        assert_eq!(top_down.luma, from_bgra.luma);
        assert_eq!(top_down.chroma, from_bgra.chroma);

        // Limited-range BT.601 luma of the first pixel, (0, 255, 0).
        assert_eq!(i32::from(top_down.luma[0]), ((129 * 255 + 128) >> 8) + 16);
        let [u, v] = top_down.chroma.unwrap();
        assert_eq!((u.len(), v.len()), (4, 4));
        // The last chroma sample covers only the bottom-right pixel.
        let last: [i32; 3] = [8 * 28, 255 - 8 * 20, 8 * 9];
        assert_eq!(
            i32::from(u[3]),
            ((-38 * last[0] - 74 * last[1] + 112 * last[2] + 128) >> 8) + 128
        );
    }

    #[test]
    fn ten_bit_rgb_keeps_two_more_bits_of_the_8_bit_conversion() {
        let pixels: Vec<u8> = (0..9_u8)
            .flat_map(|index| [index * 28, 255 - index * 20, index * 9, 255])
            .collect();
        let eight = source_planes(
            &rgba(3, 3, pixels.clone(), PixelFormat::Rgba8),
            Orientation::TopLeft,
        )
        .unwrap();
        let ten = source_planes_10(
            &rgba(3, 3, pixels.clone(), PixelFormat::Rgba8),
            Orientation::TopLeft,
        )
        .unwrap();
        let close = |eight: &[u8], ten: &[u16]| {
            eight.len() == ten.len()
                && eight
                    .iter()
                    .zip(ten)
                    .all(|(&e, &t)| (i32::from(e) * 4 - i32::from(t)).abs() <= 3)
        };
        assert!(
            close(&eight.luma, &ten.luma),
            "{:?} {:?}",
            eight.luma,
            ten.luma
        );
        let ([u8_, v8], [u10, v10]) = (eight.chroma.unwrap(), ten.chroma.unwrap());
        assert!(close(&u8_, &u10) && close(&v8, &v10));
        // White and black land on the 10-bit studio-swing limits.
        let white_black = [255, 255, 255, 255, 0, 0, 0, 255].repeat(2);
        let planes = source_planes_10(
            &rgba(2, 2, white_black, PixelFormat::Bgra8),
            Orientation::TopLeft,
        )
        .unwrap();
        assert_eq!(planes.luma, [940, 64, 940, 64]);
        assert_eq!(planes.chroma.unwrap(), [vec![512], vec![512]]);
        // Full-range RGB has no 10-bit conversion.
        let mut full = rgba(2, 2, vec![0; 16], PixelFormat::Rgba8);
        full.color_range = ColorRange::Full;
        assert!(source_planes_10(&full, Orientation::TopLeft).is_err());
    }

    #[test]
    fn yuv420p10_words_are_read_little_endian_and_clipped() {
        let dimensions = VideoDimensions::new(3, 2, &Limits::default()).unwrap();
        let words = |values: &[u16]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let frame = VideoFrame::new(
            dimensions,
            PixelFormat::Yuv420p10,
            ColorRange::Limited,
            vec![
                Plane {
                    data: words(&[64, 940, 1023, 7, 2000, 0, 512, 9]),
                    stride: 8,
                },
                Plane {
                    data: words(&[100, 200]),
                    stride: 4,
                },
                Plane {
                    data: words(&[300, 400]),
                    stride: 4,
                },
            ],
            &Limits::default(),
        )
        .unwrap();
        let top_down = source_planes_10(&frame, Orientation::TopLeft).unwrap();
        assert_eq!(top_down.luma, [64, 940, 1023, 1023, 0, 512]);
        assert_eq!(top_down.chroma.unwrap(), [vec![100, 200], vec![300, 400]]);
        let bottom_up = source_planes_10(&frame, Orientation::BottomLeft).unwrap();
        assert_eq!(bottom_up.luma, [1023, 0, 512, 64, 940, 1023]);
    }
}
