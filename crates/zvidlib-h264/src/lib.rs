//! A pure-Rust H.264/AVC software decoder.
//!
//! It decodes 4:2:0 streams of the Constrained Baseline, Main and High
//! profiles, the 9- and 10-bit streams of the High 10 and High 10 Intra
//! profiles, the 8- to 10-bit 4:2:2 streams of the High 4:2:2 and High
//! 4:2:2 Intra profiles, and monochrome (4:0:0) streams of those profiles as
//! gray: CAVLC and CABAC entropy coding, I, P and B slices
//! with multiple references, B-frame reordering, spatial and temporal direct
//! prediction, explicit and implicit weighted prediction, the 8x8 transform
//! and scaling matrices, long-term references and memory management
//! operations, frame-coded or interlaced: field pictures and complementary
//! field pairs, and MBAFF frames of frame and field macroblock pairs, output
//! as woven frames with both fields interleaved. Other chroma
//! formats, bit depths above 10, slice groups, data partitioning and SP/SI
//! slices are refused with [`H264Error::Unsupported`] rather than decoded
//! wrongly.
//!
//! [`H264Decoder`] works on NAL units; [`create_video_decoder`] wraps it as a
//! [`VideoDecoder`] fed from an MP4 track's `avcC` record and length-prefixed
//! samples, converting its pictures to RGBA, or for 10-bit streams
//! returning their samples unchanged as `Yuv420p10` (4:2:0) or `Yuv422p10`
//! (4:2:2).
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib).
//! Depend on `zvidlib` rather than on this crate directly.

// Codec kernels index fixed-size blocks by position, and the prediction
// functions take the block geometry and its neighbors as separate arguments.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

mod bitreader;
mod cabac;
mod cavlc;
mod deblock;
mod decoder;
mod error;
mod inter;
mod intra;
mod params;
mod picture;
mod recon;
mod slice;
mod slice_data;
mod tables;
mod tables_gen;
mod transform;

use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub use decoder::{DecodedPicture, H264Decoder, parse_avcc};
pub use error::H264Error;

use zvidlib_color::color_convert;
use zvidlib_core::{
    AvcConfigurationRecord, CancellationToken, Codec, ColorRange, DecodedVideoFrame,
    EncodedVideoSample, Error, ErrorKind, FrameIndex, Limits, PixelFormat, Plane, Result,
    VideoDecoder, VideoDecoderConfig, VideoDimensions, VideoFrame,
};

fn to_error(error: H264Error) -> Error {
    match error {
        H264Error::Malformed(message) => Error::new(ErrorKind::MalformedMedia, message),
        H264Error::Unsupported(message) => Error::new(ErrorKind::Unsupported, message),
        H264Error::ResourceLimit(message) => Error::new(ErrorKind::ResourceLimit, message),
    }
}

/// Strips an `avcC` box header when the configuration carries the whole box.
fn avcc_record(configuration: &[u8]) -> &[u8] {
    if configuration.len() >= 8 && &configuration[4..8] == b"avcC" {
        &configuration[8..]
    } else {
        configuration
    }
}

/// Checks that `configuration` is an H.264 track this decoder can decode,
/// returning its NAL length size and parameter sets.
fn validate(configuration: &VideoDecoderConfig) -> Result<(usize, Vec<Vec<u8>>)> {
    if configuration.codec != Codec::H264 {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "the H.264 software decoder requires H.264",
        ));
    }
    match configuration.output_format {
        PixelFormat::Rgba8 => {}
        format @ (PixelFormat::Yuv420p10 | PixelFormat::Yuv422p10) => {
            // The format carries 10-bit samples unchanged; widening 8- or
            // 9-bit samples would misrepresent them.
            let record = AvcConfigurationRecord::parse(&configuration.configuration)?;
            let (chroma_format_idc, name) = if format == PixelFormat::Yuv420p10 {
                (1, "Yuv420p10 output requires a 10-bit 4:2:0 H.264 stream")
            } else {
                (2, "Yuv422p10 output requires a 10-bit 4:2:2 H.264 stream")
            };
            if (record.bit_depth_luma, record.bit_depth_chroma) != (10, 10)
                || record.chroma_format_idc != chroma_format_idc
            {
                return Err(Error::new(ErrorKind::InvalidInput, name));
            }
        }
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "the H.264 software decoder outputs RGBA8, or Yuv420p10 or Yuv422p10 for 10-bit streams",
            ));
        }
    }
    let (length_size, units) =
        parse_avcc(avcc_record(&configuration.configuration)).map_err(to_error)?;
    // Parse the parameter sets now so an unsupported stream is refused before
    // any sample is submitted.
    let mut probe = H264Decoder::new();
    for unit in &units {
        probe.decode_nal(unit).map_err(to_error)?;
    }
    Ok((length_size, units))
}

/// Whether the software decoder can decode `configuration`.
pub fn supports(configuration: &VideoDecoderConfig) -> Result<()> {
    validate(configuration).map(|_| ())
}

/// Creates the software decoder for an H.264 track whose configuration is
/// its `avcC` record (or the whole `avcC` box).
pub fn create_video_decoder(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<Box<dyn VideoDecoder>> {
    let (length_size, units) = validate(configuration)?;
    let mut decoder = SoftwareDecoder {
        limits: *limits,
        output_format: configuration.output_format,
        color_range: configuration.color_range,
        length_size,
        parameter_sets: units,
        inner: H264Decoder::new(),
        presentation_indexes: BinaryHeap::new(),
        output_wanted: true,
    };
    decoder.reinitialize()?;
    Ok(Box::new(decoder))
}

struct SoftwareDecoder {
    limits: Limits,
    output_format: PixelFormat,
    color_range: ColorRange,
    length_size: usize,
    parameter_sets: Vec<Vec<u8>>,
    inner: H264Decoder,
    presentation_indexes: BinaryHeap<Reverse<FrameIndex>>,
    output_wanted: bool,
}

impl SoftwareDecoder {
    fn reinitialize(&mut self) -> Result<()> {
        self.inner = H264Decoder::new();
        // Each picture costs about 1.5 bytes per pixel (3 for 9- and 10-bit
        // samples) plus its motion; the allocation limit bounds a single
        // 8-bit picture.
        self.inner
            .set_max_pixels(self.limits.max_allocation_bytes / 2);
        for unit in &self.parameter_sets {
            self.inner.decode_nal(unit).map_err(to_error)?;
        }
        self.presentation_indexes.clear();
        Ok(())
    }

    fn collect(&mut self) -> Result<Vec<DecodedVideoFrame>> {
        let pictures = self.inner.take_output();
        let mut frames = Vec::with_capacity(pictures.len());
        for picture in pictures {
            let Reverse(presentation_index) = self.presentation_indexes.pop().ok_or_else(|| {
                Error::new(
                    ErrorKind::MalformedMedia,
                    "H.264 decoder produced a picture without a submitted sample",
                )
            })?;
            if self.output_wanted {
                let frame = match self.output_format {
                    PixelFormat::Yuv420p10 | PixelFormat::Yuv422p10 => {
                        picture_to_yuv420p10(&picture, self.color_range, &self.limits)?
                    }
                    _ => picture_to_rgba(&picture, &self.limits)?,
                };
                frames.push(DecodedVideoFrame {
                    presentation_index,
                    frame,
                });
            }
        }
        Ok(frames)
    }
}

impl VideoDecoder for SoftwareDecoder {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        cancellation.check()?;
        if sample.data.len() as u64 > self.limits.max_allocation_bytes {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "H.264 access unit exceeds the allocation limit",
            ));
        }
        let data = &sample.data;
        let mut pos = 0;
        while pos < data.len() {
            if pos + self.length_size > data.len() {
                return Err(Error::new(
                    ErrorKind::MalformedMedia,
                    "H.264 sample has a truncated NAL length",
                ));
            }
            let len = data[pos..pos + self.length_size]
                .iter()
                .fold(0usize, |acc, &b| (acc << 8) | usize::from(b));
            pos += self.length_size;
            let end = pos
                .checked_add(len)
                .filter(|&end| end <= data.len())
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::MalformedMedia,
                        "H.264 NAL unit runs past its sample",
                    )
                })?;
            self.inner.decode_nal(&data[pos..end]).map_err(to_error)?;
            pos = end;
        }
        self.inner.end_access_unit().map_err(to_error)?;
        self.presentation_indexes
            .push(Reverse(sample.presentation_index));
        self.collect()
    }

    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        cancellation.check()?;
        self.inner.flush().map_err(to_error)?;
        let frames = self.collect()?;
        // Samples that produced no picture (a damaged access unit) leave no
        // identity behind for the next sequence.
        self.presentation_indexes.clear();
        Ok(frames)
    }

    fn reset(&mut self) -> Result<()> {
        self.reinitialize()
    }

    fn set_output_wanted(&mut self, wanted: bool) {
        self.output_wanted = wanted;
    }
}

/// The samples of one plane of `picture`, as the `u16` samples
/// `zvidlib_color::color_convert` reads.
fn plane_samples(picture: &DecodedPicture, plane: usize) -> Vec<u16> {
    let bytes = &picture.planes[plane];
    if picture.bit_depth == 8 {
        bytes.iter().map(|&s| u16::from(s)).collect()
    } else {
        bytes
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect()
    }
}

/// Converts a decoded picture to a limited-range RGBA frame with the fixed
/// BT.601 integer conversion every zvidlib video decoder uses
/// (`zvidlib_color::color_convert`), so the software decoder returns the same
/// pixels as the hardware backends. 9- and 10-bit pictures convert from
/// their full-precision samples, as the HEVC Main 10 decoder's do.
pub fn picture_to_rgba(picture: &DecodedPicture, limits: &Limits) -> Result<VideoFrame> {
    let (width, height) = (picture.width as usize, picture.height as usize);
    let stride = width
        .checked_mul(4)
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "H.264 RGBA stride overflows"))?;
    let length = stride
        .checked_mul(height)
        .filter(|&length| length as u64 <= limits.max_allocation_bytes)
        .ok_or_else(|| {
            Error::new(
                ErrorKind::ResourceLimit,
                "H.264 RGBA output exceeds the allocation limit",
            )
        })?;
    let (luma, cb, cr) = (
        plane_samples(picture, 0),
        plane_samples(picture, 1),
        plane_samples(picture, 2),
    );
    let mut rgba = vec![0u8; length];
    let chroma_width = width.div_ceil(2);
    // Converts `rows` rows from row `first`; 4:2:2 has a chroma row per luma
    // row, so it converts one row at a time.
    let mut convert = |first: usize, rows: usize| {
        let chroma_first = if picture.chroma_format_idc == 2 {
            first
        } else {
            first / 2
        };
        let (luma, cb, cr, out) = (
            &luma[first * width..],
            &cb[chroma_first * chroma_width..],
            &cr[chroma_first * chroma_width..],
            &mut rgba[first * stride..],
        );
        if picture.bit_depth == 8 {
            color_convert::convert_yuv420_to_rgba(
                color_convert::StudioMatrix::BT601,
                luma,
                width,
                cb,
                cr,
                chroma_width,
                width,
                rows,
                out,
                stride,
            );
        } else {
            let depth = picture.bit_depth as u8;
            color_convert::convert_high_bit_depth_yuv420_to_rgba(
                color_convert::StudioMatrix::BT601,
                luma,
                width,
                depth,
                cb,
                cr,
                chroma_width,
                depth,
                width,
                rows,
                out,
                stride,
            );
        }
    };
    if picture.chroma_format_idc == 2 {
        for row in 0..height {
            convert(row, 1);
        }
    } else {
        convert(0, height);
    }
    VideoFrame::new(
        VideoDimensions::new(picture.width, picture.height, limits)?,
        PixelFormat::Rgba8,
        ColorRange::Limited,
        vec![Plane { data: rgba, stride }],
        limits,
    )
}

/// Returns a 10-bit picture's samples unchanged as a `Yuv420p10` frame (a
/// `Yuv422p10` frame for 4:2:2) of `range`: each sample a little-endian
/// 16-bit word in tightly packed rows, the layout [`DecodedPicture::planes`]
/// already has.
pub fn picture_to_yuv420p10(
    picture: &DecodedPicture,
    range: ColorRange,
    limits: &Limits,
) -> Result<VideoFrame> {
    if picture.bit_depth != 10 {
        return Err(Error::new(
            ErrorKind::MalformedMedia,
            "Yuv420p10 output requires 10-bit H.264 pictures, but this picture is not",
        ));
    }
    let length: usize = picture.planes.iter().map(Vec::len).sum();
    if length as u64 > limits.max_allocation_bytes {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "H.264 Yuv420p10 output exceeds the allocation limit",
        ));
    }
    let width = picture.width as usize;
    let chroma_stride = width.div_ceil(2) * 2;
    let [luma, cb, cr] = picture.planes.clone();
    let format = if picture.chroma_format_idc == 2 {
        PixelFormat::Yuv422p10
    } else {
        PixelFormat::Yuv420p10
    };
    VideoFrame::new(
        VideoDimensions::new(picture.width, picture.height, limits)?,
        format,
        range,
        vec![
            Plane {
                data: luma,
                stride: width * 2,
            },
            Plane {
                data: cb,
                stride: chroma_stride,
            },
            Plane {
                data: cr,
                stride: chroma_stride,
            },
        ],
        limits,
    )
}
