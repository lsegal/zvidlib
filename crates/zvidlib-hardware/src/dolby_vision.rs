//! What the VideoToolbox and Media Foundation Dolby Vision paths share: the stream format they
//! take, and the conversion of the 10-bit 4:2:0 base-layer pictures they read back into the
//! frames the pure-Rust HEVC decoder returns for the same stream.
//!
//! A platform Dolby Vision decoder returns the base layer's samples; the per-frame RPU is left
//! to the display pipeline. Only profile 8, whose base layer is HDR10, SDR or HLG Y'CbCr, is
//! handed to one, so these are the pictures a plain HEVC Main 10 decoder would have produced.

use crate::engine::hvcc::{HvccRecord, parse_hvcc};
use crate::engine::sps::SeqParameterSet;
use crate::h264::{H264Format, H264Picture};
use crate::{
    ColorRange, Error, ErrorKind, Limits, PixelFormat, Plane, Result, VideoDecoderConfig,
    VideoFrame, color_convert,
};
use zvidlib_color::color_convert::StudioMatrix;

/// The one sample format the platform Dolby Vision paths decode: 10-bit 4:2:0, which every
/// profile 8 base layer is.
pub const FORMAT: H264Format = H264Format {
    bit_depth: 10,
    chroma_format_idc: 1,
};

/// Whether a platform Dolby Vision path takes the stream `record` describes for
/// `configuration`: 10-bit 4:2:0 samples, returned as `Yuv420p10` or as limited-range `Rgba8`.
pub fn takes(configuration: &VideoDecoderConfig, record: &HvccRecord) -> Result<()> {
    if record.chroma_format_idc != 1
        || record.bit_depth_luma_minus8 != 2
        || record.bit_depth_chroma_minus8 != 2
    {
        return Err(unsupported(
            "platform Dolby Vision decoding takes 10-bit 4:2:0 base layers only",
        ));
    }
    match configuration.output_format {
        PixelFormat::Yuv420p10 => Ok(()),
        PixelFormat::Rgba8 if configuration.color_range == ColorRange::Limited => Ok(()),
        _ => Err(unsupported(
            "platform Dolby Vision decoding outputs Yuv420p10, or Rgba8 for limited-range input",
        )),
    }
}

/// Converts a read-back 10-bit 4:2:0 picture to the configured output: its samples unchanged as
/// `Yuv420p10`, or `Rgba8` through the same conversion the pure-Rust HEVC decoder applies to a
/// Main 10 picture, with the matrix [`signaled_matrix`] reads from the configuration's SPS.
pub fn convert_picture(
    picture: H264Picture,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<VideoFrame> {
    if picture.format != FORMAT {
        return Err(Error::new(
            ErrorKind::Codec,
            "platform Dolby Vision decoder returned a picture that is not 10-bit 4:2:0",
        ));
    }
    let H264Picture {
        width,
        height,
        planes,
        ..
    } = picture;
    let chroma_width = width.div_ceil(2);
    if configuration.output_format == PixelFormat::Yuv420p10 {
        let [luma, cb, cr] = planes;
        return VideoFrame::new(
            configuration.coded_dimensions,
            PixelFormat::Yuv420p10,
            configuration.color_range,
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
        );
    }
    let samples = |plane: &[u8]| -> Vec<u16> {
        plane
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect()
    };
    let stride = width
        .checked_mul(4)
        .ok_or_else(|| limit("Dolby Vision RGBA stride overflows"))?;
    let length = stride
        .checked_mul(height)
        .ok_or_else(|| limit("Dolby Vision RGBA allocation overflows"))?;
    if length as u64 > limits.max_allocation_bytes {
        return Err(limit(
            "Dolby Vision RGBA output exceeds the allocation limit",
        ));
    }
    let (luma, cb, cr) = (
        samples(&planes[0]),
        samples(&planes[1]),
        samples(&planes[2]),
    );
    let mut rgba = vec![0_u8; length];
    color_convert::convert_high_bit_depth_yuv420_to_rgba(
        signaled_matrix(&configuration.configuration),
        &luma,
        width,
        10,
        &cb,
        &cr,
        chroma_width,
        10,
        width,
        height,
        &mut rgba,
        stride,
    );
    VideoFrame::new(
        configuration.coded_dimensions,
        PixelFormat::Rgba8,
        configuration.color_range,
        vec![Plane { data: rgba, stride }],
        limits,
    )
}

/// The matrix the pure-Rust HEVC decoder converts `Rgba8` output with: the `matrix_coeffs` of
/// the SPS VUI in the `hvcC` record `configuration` carries, or BT.601 when it signals none or
/// does not parse.
pub fn signaled_matrix(configuration: &[u8]) -> StudioMatrix {
    zvidlib_core::avc_config::configuration_record_payload(configuration, "hvcC", "HEVC")
        .ok()
        .and_then(|payload| parse_hvcc(payload).ok())
        .and_then(|record| {
            record
                .nal_units
                .into_iter()
                .find(|unit| unit.header.nal_unit_type == 33)
        })
        .and_then(|sps| SeqParameterSet::parse(&sps.rbsp).ok())
        .and_then(|sps| sps.vui_parameters)
        .and_then(|vui| vui.video_signal_type)
        .and_then(|signal| signal.color_description)
        .map_or(StudioMatrix::BT601, |color| {
            StudioMatrix::from_matrix_coefficients(color.matrix_coeffs)
        })
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

fn limit(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Codec, CodecProfile, HardwarePreference, VideoDimensions};

    fn configuration(output_format: PixelFormat) -> VideoDecoderConfig {
        VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain10,
            coded_dimensions: VideoDimensions {
                width: 3,
                height: 2,
            },
            output_format,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Prefer,
            configuration: Vec::new(),
        }
    }

    /// A 3×2 10-bit picture: luma ramps, chroma neutral.
    fn picture() -> H264Picture {
        let words = |values: &[u16]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
        H264Picture {
            width: 3,
            height: 2,
            format: FORMAT,
            planes: [
                words(&[64, 502, 940, 64, 502, 940]),
                words(&[512, 512]),
                words(&[512, 512]),
            ],
        }
    }

    #[test]
    fn yuv420p10_output_keeps_the_samples() {
        let frame = convert_picture(
            picture(),
            &configuration(PixelFormat::Yuv420p10),
            &Limits::default(),
        )
        .unwrap();
        assert_eq!(frame.pixel_format, PixelFormat::Yuv420p10);
        assert_eq!(frame.planes[0].data, picture().planes[0]);
        assert_eq!(frame.planes[1].stride, 4);
    }

    #[test]
    fn rgba_output_is_the_main_10_conversion() {
        let frame = convert_picture(
            picture(),
            &configuration(PixelFormat::Rgba8),
            &Limits::default(),
        )
        .unwrap();
        assert_eq!(frame.pixel_format, PixelFormat::Rgba8);
        let mut expected = vec![0_u8; 3 * 4 * 2];
        let luma = [64, 502, 940, 64, 502, 940];
        color_convert::convert_high_bit_depth_yuv420_to_rgba(
            StudioMatrix::BT601,
            &luma,
            3,
            10,
            &[512, 512],
            &[512, 512],
            2,
            10,
            3,
            2,
            &mut expected,
            12,
        );
        assert_eq!(frame.planes[0].data, expected);
        // Black, mid gray and white come out as such.
        assert_eq!(&frame.planes[0].data[..3], &[0, 0, 0]);
        assert_eq!(&frame.planes[0].data[8..11], &[255, 255, 255]);
    }

    /// The `hvcC` record of an MP4 fixture's first track.
    fn hvcc(bytes: &[u8]) -> Vec<u8> {
        use std::task::{Context, Poll, Waker};
        use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions};
        use zvidlib_core::io::MemorySource;
        let source = MemorySource::new(bytes.to_vec());
        let future = Mp4Demuxer::open(&source, Mp4DemuxerOptions::default());
        let Poll::Ready(demuxer) =
            std::pin::pin!(future).poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("an in-memory read suspended");
        };
        demuxer.unwrap().tracks[0].decoder_config.clone()
    }

    #[test]
    fn rgba_output_uses_the_matrix_the_sps_signals() {
        assert_eq!(
            signaled_matrix(&hvcc(include_bytes!(
                "../../../tests/fixtures/dolby_vision/dv_p81_hevc.mp4"
            ))),
            StudioMatrix::BT2020_NCL
        );
        assert_eq!(
            signaled_matrix(&hvcc(include_bytes!(
                "../../zvidlib-hevc-decoder/tests/fixtures/testsrc2_hevc_bt709_64x48.mp4"
            ))),
            StudioMatrix::BT709
        );
        // Nothing to read, or nothing signaled, is BT.601, as in the pure-Rust decoder.
        assert_eq!(signaled_matrix(&[]), StudioMatrix::BT601);
        let mut bt2020 = configuration(PixelFormat::Rgba8);
        bt2020.configuration = hvcc(include_bytes!(
            "../../../tests/fixtures/dolby_vision/dv_p81_hevc.mp4"
        ));
        // Colored chroma, so the matrix shows.
        let words = |values: &[u16]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut colored = picture();
        colored.planes[1] = words(&[600, 300]);
        colored.planes[2] = words(&[400, 700]);
        let frame = convert_picture(colored.clone(), &bt2020, &Limits::default()).unwrap();
        let expected = |matrix| {
            let mut rgba = vec![0_u8; 3 * 4 * 2];
            color_convert::convert_high_bit_depth_yuv420_to_rgba(
                matrix,
                &[64, 502, 940, 64, 502, 940],
                3,
                10,
                &[600, 300],
                &[400, 700],
                2,
                10,
                3,
                2,
                &mut rgba,
                12,
            );
            rgba
        };
        assert_eq!(frame.planes[0].data, expected(StudioMatrix::BT2020_NCL));
        assert_ne!(frame.planes[0].data, expected(StudioMatrix::BT601));
    }

    #[test]
    fn other_pictures_are_refused() {
        let mut eight_bit = picture();
        eight_bit.format = H264Format::EIGHT_BIT_420;
        assert!(
            convert_picture(
                eight_bit,
                &configuration(PixelFormat::Rgba8),
                &Limits::default()
            )
            .is_err()
        );
        let tiny = Limits {
            max_allocation_bytes: 8,
            ..Limits::default()
        };
        assert_eq!(
            convert_picture(picture(), &configuration(PixelFormat::Rgba8), &tiny)
                .unwrap_err()
                .kind(),
            ErrorKind::ResourceLimit
        );
    }
}
