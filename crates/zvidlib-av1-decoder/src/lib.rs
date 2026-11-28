//! Native, dependency-free AV1 software decoding, registered as a
//! [`VideoDecoderFactory`].
//!
//! This wraps the crate's AV1 Main-profile decoder (`crate::av1_dec`), which
//! implements the complete decoding process of the AV1 specification for
//! 8- and 10-bit 4:2:0 color and monochrome streams: every intra and inter
//! prediction tool, CDF adaptation, tiles, and the deblocking, CDEF,
//! super-resolution, loop restoration and film grain stages.
//!
//! With `Rgba8` output, decoded pictures are converted with
//! [`convert_to_rgba8`]; 10-bit samples are first rounded to the nearest 8-bit
//! value. With `Yuv420p10` output, which only 10-bit streams can request,
//! the decoder's 10-bit Y, U and V samples are returned unchanged, so no
//! precision is lost; a monochrome picture's chroma planes hold the neutral
//! value 512. For `Rgba8`, color
//! pictures use the matrix their sequence header signals (BT.601 when it is
//! unspecified or one the conversion does not implement); monochrome pictures
//! carry neutral chroma, for which the matrix choice is a no-op on the
//! resulting R=G=B luma value for every supported matrix except `Identity`, so
//! they are converted with `Bt601` whatever they signal.

mod av1_dec;

use crate::av1_dec::{DecodedPicture, Decoder};
use crate::{
    Av1CodecConfigurationRecord, Av1SyntaxSupport, CancellationToken, Codec, CodecImplementation,
    CodecProfile, CodecSupport, ColorRange, DecodedVideoFrame, EncodedVideoSample, Error,
    ErrorKind, FilterFrame, FilterPlane, HardwarePreference, Limits, MatrixCoefficients,
    PixelFormat, Result, VideoDecoder, VideoDecoderConfig, VideoDecoderFactory, VideoFrame,
    convert_to_rgba8,
};
#[allow(unused_imports)]
use zvidlib_av1_syntax::*;
#[allow(unused_imports)]
use zvidlib_color::*;
#[allow(unused_imports)]
use zvidlib_core::*;
// The containers and conformance harness the tests read their fixtures with.
#[cfg(test)]
#[allow(unused_imports)]
use zvidlib_container::*;

/// Returns the dependency-free native AV1 Main-profile (8- and 10-bit 4:2:0
/// and monochrome) software decoder backend.
pub fn native_av1_video_decoder_factory() -> impl VideoDecoderFactory {
    Av1DecoderFactory
}

#[derive(Clone, Copy, Debug)]
struct Av1DecoderFactory;

impl VideoDecoderFactory for Av1DecoderFactory {
    fn capability(&self, configuration: &VideoDecoderConfig) -> CodecSupport {
        match self.capability_without_parsing(configuration) {
            CodecSupport::Supported { .. } => {}
            other => return other,
        }
        if let Err(error) = ParsedConfiguration::parse(configuration, &Limits::default()) {
            return invalid_configuration(error.message());
        }
        CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        }
    }

    fn create(
        &self,
        configuration: &VideoDecoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn VideoDecoder>> {
        match self.capability_without_parsing(configuration) {
            CodecSupport::Supported { .. } => {}
            CodecSupport::UnsupportedCodec => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native AV1 decoder requires AV1",
                ));
            }
            CodecSupport::UnsupportedProfile => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native AV1 decoder supports the Main profile",
                ));
            }
            CodecSupport::HardwareUnavailable => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native AV1 decoder is software-only",
                ));
            }
            CodecSupport::InvalidConfiguration { reason } => {
                return Err(Error::new(ErrorKind::InvalidInput, reason));
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native AV1 decoder does not support this configuration",
                ));
            }
        }
        ParsedConfiguration::parse(configuration, limits)?;
        if limits.max_av1_blocks_per_frame == 0 {
            return Err(limit("AV1 reconstruction block limit must be nonzero"));
        }
        Ok(Box::new(Av1Decoder {
            configuration: configuration.clone(),
            limits: *limits,
            inner: Decoder::new(*limits),
        }))
    }
}

impl Av1DecoderFactory {
    fn capability_without_parsing(&self, configuration: &VideoDecoderConfig) -> CodecSupport {
        if configuration.codec != Codec::Av1 {
            return CodecSupport::UnsupportedCodec;
        }
        if configuration.profile != CodecProfile::Av1Main {
            return CodecSupport::UnsupportedProfile;
        }
        if configuration.hardware == HardwarePreference::Require {
            return CodecSupport::HardwareUnavailable;
        }
        if !matches!(
            configuration.output_format,
            PixelFormat::Rgba8 | PixelFormat::Yuv420p10
        ) {
            return invalid_configuration(
                "native AV1 Main decoding outputs Rgba8, or Yuv420p10 for 10-bit streams",
            );
        }
        CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        }
    }
}

fn invalid_configuration(reason: impl Into<String>) -> CodecSupport {
    CodecSupport::InvalidConfiguration {
        reason: reason.into(),
    }
}

/// A validated `av1C` configuration record. Unlike the HEVC decoder's hvcC
/// SPS, `av1C`'s `configOBUs` are not required to carry a sequence header
/// (AV1 spec §5.9.16 note), so the decoded frame's actual coded dimensions
/// are validated against `configuration.coded_dimensions` when each frame is
/// produced instead of upfront here.
struct ParsedConfiguration;

impl ParsedConfiguration {
    fn parse(configuration: &VideoDecoderConfig, limits: &Limits) -> Result<Self> {
        if configuration.configuration.len() as u64 > limits.max_allocation_bytes {
            return Err(limit("AV1 configuration exceeds the allocation limit"));
        }
        let record = Av1CodecConfigurationRecord::parse(&configuration.configuration, limits)
            .map_err(|error| malformed(format!("invalid av1C configuration: {error}")))?;
        let four_two_zero = record.chroma_subsampling_x && record.chroma_subsampling_y;
        if record.support != Av1SyntaxSupport::MainProfile
            || record.twelve_bit
            || !(record.monochrome || four_two_zero)
        {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "native AV1 decoder requires an 8- or 10-bit 4:2:0 or monochrome Main-profile av1C configuration",
            ));
        }
        if configuration.output_format == PixelFormat::Yuv420p10 && !record.high_bitdepth {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Yuv420p10 output requires a 10-bit (high_bitdepth) av1C configuration",
            ));
        }
        Ok(Self)
    }
}

struct Av1Decoder {
    configuration: VideoDecoderConfig,
    limits: Limits,
    inner: Decoder,
}

impl VideoDecoder for Av1Decoder {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        if sample.data.len() as u64 > self.limits.max_allocation_bytes {
            return Err(limit("AV1 temporal unit exceeds the allocation limit"));
        }
        // A temporal unit shows exactly one frame; with spatial layers the
        // last picture shown is the highest layer, the one to present.
        let shown_before = self.inner.frames_shown();
        let pictures = self.inner.decode_temporal_unit(&sample.data)?;
        if self.inner.frames_shown() == shown_before {
            return Err(malformed("AV1 temporal unit does not show a frame"));
        }
        let Some(picture) = pictures.into_iter().next_back() else {
            // The caller asked not to see this frame.
            return Ok(Vec::new());
        };
        let frame = match self.configuration.output_format {
            PixelFormat::Yuv420p10 => {
                picture_to_yuv420p10(&picture, &self.configuration, &self.limits)?
            }
            _ => picture_to_rgba(&picture, &self.configuration, &self.limits)?,
        };
        Ok(vec![DecodedVideoFrame {
            presentation_index: sample.presentation_index,
            frame,
        }])
    }

    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        // Every temporal unit this decoder accepts makes its frame visible
        // immediately (`show_frame` or `show_existing_frame`); there is no
        // delayed/reordered output to release on drain.
        Ok(Vec::new())
    }

    fn reset(&mut self) -> Result<()> {
        self.inner.reset();
        Ok(())
    }

    fn set_output_wanted(&mut self, wanted: bool) {
        // The frame is decoded and stays a reference for the ones after it;
        // only the output (film grain and the YUV-to-RGBA pass) is skipped,
        // which is what a caller walking to a later frame is paying for and
        // never looks at.
        self.inner.set_output_wanted(wanted);
    }
}

fn check_dimensions(picture: &DecodedPicture, configuration: &VideoDecoderConfig) -> Result<()> {
    if picture.width as u64 != u64::from(configuration.coded_dimensions.width)
        || picture.height as u64 != u64::from(configuration.coded_dimensions.height)
    {
        return Err(malformed(
            "decoded AV1 frame does not match its display dimensions",
        ));
    }
    Ok(())
}

fn picture_color_range(picture: &DecodedPicture) -> ColorRange {
    if picture.full_range {
        ColorRange::Full
    } else {
        ColorRange::Limited
    }
}

/// Returns a 10-bit picture's samples unchanged as a `Yuv420p10` frame: each
/// sample a little-endian 16-bit word, tightly packed rows.
fn picture_to_yuv420p10(
    picture: &DecodedPicture,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<VideoFrame> {
    check_dimensions(picture, configuration)?;
    if picture.bit_depth != 10 {
        return Err(malformed(
            "Yuv420p10 output requires a 10-bit AV1 stream, but this frame is not 10-bit",
        ));
    }
    if !picture.monochrome && !(picture.subsampling_x && picture.subsampling_y) {
        return Err(malformed("Yuv420p10 output requires a 4:2:0 AV1 stream"));
    }
    let chroma_samples = picture
        .width
        .div_ceil(2)
        .checked_mul(picture.height.div_ceil(2))
        .ok_or_else(|| limit("AV1 chroma plane size overflows"))?;
    let plane = |samples: &[u16], width: usize| crate::Plane {
        data: samples.iter().flat_map(|v| v.to_le_bytes()).collect(),
        stride: width * 2,
    };
    let neutral = vec![512u16; chroma_samples];
    let (u, v) = if picture.monochrome {
        (neutral.as_slice(), neutral.as_slice())
    } else {
        (picture.planes[1].as_slice(), picture.planes[2].as_slice())
    };
    let chroma_width = picture.width.div_ceil(2);
    VideoFrame::new(
        configuration.coded_dimensions,
        PixelFormat::Yuv420p10,
        picture_color_range(picture),
        vec![
            plane(&picture.planes[0], picture.width),
            plane(u, chroma_width),
            plane(v, chroma_width),
        ],
        limits,
    )
}

fn picture_to_rgba(
    picture: &DecodedPicture,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<VideoFrame> {
    check_dimensions(picture, configuration)?;
    let width = picture.width;
    let height = picture.height;
    let to_8bit = |plane: usize| to_8bit(&picture.planes[plane], picture.bit_depth);
    let y = FilterPlane::from_samples(width, height, to_8bit(0), limits)
        .map_err(|error| malformed(format!("invalid AV1 decoded plane: {error}")))?;
    let (filter_frame, matrix) = if picture.monochrome {
        (FilterFrame::new_monochrome(y), MatrixCoefficients::Bt601)
    } else {
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);
        let u = FilterPlane::from_samples(chroma_width, chroma_height, to_8bit(1), limits)
            .map_err(|error| malformed(format!("invalid AV1 decoded plane: {error}")))?;
        let v = FilterPlane::from_samples(chroma_width, chroma_height, to_8bit(2), limits)
            .map_err(|error| malformed(format!("invalid AV1 decoded plane: {error}")))?;
        let frame = FilterFrame::new_yuv(y, u, v, picture.subsampling_x, picture.subsampling_y)
            .map_err(|error| malformed(format!("invalid AV1 decoded plane layout: {error}")))?;
        let matrix = match MatrixCoefficients::from_raw(picture.matrix_coefficients) {
            Ok(MatrixCoefficients::Identity) | Err(_) => MatrixCoefficients::Bt601,
            Ok(matrix) => matrix,
        };
        (frame, matrix)
    };
    let color_range = picture_color_range(picture);
    let rgba = convert_to_rgba8(&filter_frame, color_range, matrix, limits)?;
    let stride = width
        .checked_mul(4)
        .ok_or_else(|| limit("AV1 RGBA stride overflows"))?;
    VideoFrame::new(
        configuration.coded_dimensions,
        PixelFormat::Rgba8,
        color_range,
        vec![crate::Plane { data: rgba, stride }],
        limits,
    )
}

/// Rounds `bit_depth`-bit samples to the nearest 8-bit value, so 10-bit
/// pictures reach the same 8-bit `Rgba8` conversion as 8-bit ones.
fn to_8bit(samples: &[u16], bit_depth: u8) -> Vec<u8> {
    let shift = u32::from(bit_depth.saturating_sub(8));
    if shift == 0 {
        return samples.iter().map(|&v| v.min(255) as u8).collect();
    }
    let half = 1u32 << (shift - 1);
    samples
        .iter()
        .map(|&v| ((u32::from(v) + half) >> shift).min(255) as u8)
        .collect()
}

fn check_canceled(cancellation: &CancellationToken) -> Result<()> {
    if cancellation.is_canceled() {
        Err(Error::new(ErrorKind::Canceled, "codec operation canceled"))
    } else {
        Ok(())
    }
}

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

fn limit(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VideoDimensions;

    fn av1c(payload: &[u8]) -> Vec<u8> {
        let mut bytes = (8u32 + payload.len() as u32).to_be_bytes().to_vec();
        bytes.extend_from_slice(b"av1C");
        bytes.extend_from_slice(payload);
        bytes
    }

    fn monochrome_main_av1c() -> Vec<u8> {
        av1c(&[0x81, 0x00, 0x1C, 0x00])
    }

    fn config() -> VideoDecoderConfig {
        VideoDecoderConfig {
            codec: Codec::Av1,
            profile: CodecProfile::Av1Main,
            coded_dimensions: VideoDimensions::new(16, 16, &Limits::default()).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Full,
            hardware: HardwarePreference::Avoid,
            configuration: monochrome_main_av1c(),
        }
    }

    #[test]
    fn capability_distinguishes_codec_profile_configuration_and_hardware() {
        let factory = native_av1_video_decoder_factory();
        assert!(factory.capability(&config()).is_supported());

        let mut candidate = config();
        candidate.codec = Codec::Hevc;
        assert_eq!(
            factory.capability(&candidate),
            CodecSupport::UnsupportedCodec
        );

        candidate = config();
        candidate.profile = CodecProfile::HevcMain;
        assert_eq!(
            factory.capability(&candidate),
            CodecSupport::UnsupportedProfile
        );

        candidate = config();
        candidate.hardware = HardwarePreference::Require;
        assert_eq!(
            factory.capability(&candidate),
            CodecSupport::HardwareUnavailable
        );

        candidate = config();
        candidate.output_format = PixelFormat::Yuv420p8;
        assert!(matches!(
            factory.capability(&candidate),
            CodecSupport::InvalidConfiguration { .. }
        ));

        candidate = config();
        candidate.configuration = vec![1, 2, 3];
        assert!(matches!(
            factory.capability(&candidate),
            CodecSupport::InvalidConfiguration { .. }
        ));

        // Color 4:2:0 av1C: monochrome bit cleared, both subsampling bits set.
        candidate = config();
        candidate.configuration = av1c(&[0x81, 0x00, 0x0C, 0x00]);
        assert!(factory.capability(&candidate).is_supported());

        // 10-bit (high_bitdepth) Main-profile av1C.
        candidate = config();
        candidate.configuration = av1c(&[0x81, 0x00, 0x4C, 0x00]);
        assert!(factory.capability(&candidate).is_supported());

        // Yuv420p10 output (issue #731) for a 10-bit av1C, but not an 8-bit one.
        candidate = config();
        candidate.output_format = PixelFormat::Yuv420p10;
        candidate.configuration = av1c(&[0x81, 0x00, 0x4C, 0x00]);
        assert!(factory.capability(&candidate).is_supported());
        candidate.configuration = av1c(&[0x81, 0x00, 0x0C, 0x00]);
        assert!(matches!(
            factory.capability(&candidate),
            CodecSupport::InvalidConfiguration { .. }
        ));
        assert_eq!(
            factory
                .create(&candidate, &Limits::default())
                .err()
                .unwrap()
                .kind(),
            ErrorKind::InvalidInput
        );

        // 4:4:4 (High-profile) av1C: neither subsampling bit set.
        candidate = config();
        candidate.configuration = av1c(&[0x81, 0x20, 0x00, 0x00]);
        assert!(matches!(
            factory.capability(&candidate),
            CodecSupport::InvalidConfiguration { .. }
        ));
    }

    #[test]
    fn ten_bit_samples_round_to_the_nearest_8_bit_value() {
        assert_eq!(
            to_8bit(&[0, 1, 2, 5, 6, 512, 1021, 1022, 1023], 10),
            [0, 0, 1, 1, 2, 128, 255, 255, 255]
        );
        assert_eq!(to_8bit(&[0, 128, 255], 8), [0, 128, 255]);
    }

    fn picture(bit_depth: u8, monochrome: bool) -> DecodedPicture {
        let luma: Vec<u16> = (0..9).map(|v| v * 100 + 3).collect();
        let mut planes = vec![luma];
        if !monochrome {
            planes.push(vec![1, 2, 3, 1023]);
            planes.push(vec![4, 5, 6, 0]);
        }
        DecodedPicture {
            width: 3,
            height: 3,
            planes,
            bit_depth,
            monochrome,
            subsampling_x: true,
            subsampling_y: true,
            full_range: false,
            matrix_coefficients: 1,
        }
    }

    fn yuv420p10_config() -> VideoDecoderConfig {
        VideoDecoderConfig {
            coded_dimensions: VideoDimensions::new(3, 3, &Limits::default()).unwrap(),
            output_format: PixelFormat::Yuv420p10,
            ..config()
        }
    }

    fn words(plane: &crate::Plane) -> Vec<u16> {
        plane
            .data
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect()
    }

    #[test]
    fn yuv420p10_output_keeps_every_10_bit_sample() {
        let limits = Limits::default();
        let frame =
            picture_to_yuv420p10(&picture(10, false), &yuv420p10_config(), &limits).unwrap();
        assert_eq!(frame.pixel_format, PixelFormat::Yuv420p10);
        assert_eq!(frame.color_range, ColorRange::Limited);
        assert_eq!(
            frame.planes.iter().map(|p| p.stride).collect::<Vec<_>>(),
            [6, 4, 4]
        );
        assert_eq!(words(&frame.planes[0]), picture(10, false).planes[0]);
        assert_eq!(words(&frame.planes[1]), [1, 2, 3, 1023]);
        assert_eq!(words(&frame.planes[2]), [4, 5, 6, 0]);

        let monochrome =
            picture_to_yuv420p10(&picture(10, true), &yuv420p10_config(), &limits).unwrap();
        assert_eq!(words(&monochrome.planes[1]), [512; 4]);
        assert_eq!(words(&monochrome.planes[2]), [512; 4]);

        let error =
            picture_to_yuv420p10(&picture(8, false), &yuv420p10_config(), &limits).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    }

    #[test]
    fn create_rejects_truncated_configuration_without_panicking() {
        let mut candidate = config();
        candidate.configuration = vec![1, 2, 3];
        let error = native_av1_video_decoder_factory()
            .create(&candidate, &Limits::default())
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    }

    #[test]
    fn create_enforces_allocation_limit() {
        let restrictive = Limits {
            max_allocation_bytes: 0,
            ..Limits::default()
        };
        let error = native_av1_video_decoder_factory()
            .create(&config(), &restrictive)
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit);
    }
}
