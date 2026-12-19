//! A pure-Rust H.264/AVC software decoder.
//!
//! It decodes 8-bit 4:2:0 streams of the Constrained Baseline,
//! Main and High profiles, and 8-bit monochrome (4:0:0) High streams as
//! gray: CAVLC and CABAC entropy coding, I, P and B slices
//! with multiple references, B-frame reordering, spatial and temporal direct
//! prediction, explicit and implicit weighted prediction, the 8x8 transform
//! and scaling matrices, long-term references and memory management
//! operations, frame-coded or interlaced: field pictures and complementary
//! field pairs, and MBAFF frames of frame and field macroblock pairs, output
//! as woven frames with both fields interleaved. Other chroma
//! formats, bit depths above 8, slice groups, data partitioning and SP/SI
//! slices are refused with [`H264Error::Unsupported`] rather than decoded
//! wrongly.
//!
//! [`H264Decoder`] works on NAL units; [`create_video_decoder`] wraps it as a
//! [`VideoDecoder`] fed from an MP4 track's `avcC` record and length-prefixed
//! samples, converting its pictures to RGBA.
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
    CancellationToken, Codec, ColorRange, DecodedVideoFrame, EncodedVideoSample, Error, ErrorKind,
    FrameIndex, Limits, PixelFormat, Plane, Result, VideoDecoder, VideoDecoderConfig,
    VideoDimensions, VideoFrame,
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
    if configuration.output_format != PixelFormat::Rgba8 {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "the H.264 software decoder outputs RGBA8",
        ));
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
    length_size: usize,
    parameter_sets: Vec<Vec<u8>>,
    inner: H264Decoder,
    presentation_indexes: BinaryHeap<Reverse<FrameIndex>>,
    output_wanted: bool,
}

impl SoftwareDecoder {
    fn reinitialize(&mut self) -> Result<()> {
        self.inner = H264Decoder::new();
        // Each picture costs about 1.5 bytes per pixel plus its motion; the
        // allocation limit bounds a single picture.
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
                frames.push(DecodedVideoFrame {
                    presentation_index,
                    frame: picture_to_rgba(&picture, &self.limits)?,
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

/// Converts a decoded picture to a limited-range RGBA frame with the fixed
/// BT.601 integer conversion every zvidlib video decoder uses
/// (`zvidlib_color::color_convert`), so the software decoder returns the same
/// pixels as the hardware backends.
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
    let widen = |plane: &[u8]| plane.iter().map(|&s| i32::from(s)).collect::<Vec<i32>>();
    let mut rgba = vec![0u8; length];
    color_convert::convert_yuv420_to_rgba(
        &widen(&picture.planes[0]),
        width,
        &widen(&picture.planes[1]),
        &widen(&picture.planes[2]),
        width.div_ceil(2),
        width,
        height,
        &mut rgba,
        stride,
    );
    VideoFrame::new(
        VideoDimensions::new(picture.width, picture.height, limits)?,
        PixelFormat::Rgba8,
        ColorRange::Limited,
        vec![Plane { data: rgba, stride }],
        limits,
    )
}
