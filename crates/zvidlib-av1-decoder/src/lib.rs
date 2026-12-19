//! Native AV1 decoding, registered as a [`VideoDecoderFactory`]: a
//! dependency-free software decoder, and the platform's hardware decoder
//! where the host has one.
//!
//! This wraps the crate's AV1 decoder (`crate::av1_dec`), which implements
//! the complete decoding process of the AV1 specification for all three
//! profiles: Main (8- and 10-bit 4:2:0 and monochrome), High (8- and 10-bit
//! 4:4:4) and Professional (8- and 10-bit 4:2:2, and 12-bit 4:2:0, 4:2:2,
//! 4:4:4 and monochrome), with every intra and inter prediction tool
//! (including chroma-from-luma, palette and intra block copy at every chroma
//! subsampling), CDF adaptation, tiles, and the deblocking, CDEF,
//! super-resolution, loop restoration and film grain stages.
//!
//! With `Rgba8` output, decoded pictures are converted with
//! [`convert_to_rgba8`]; 10- and 12-bit samples are first rounded to the
//! nearest 8-bit value. A 10- or 12-bit stream can instead request the
//! 16-bit planar YUV format matching its bit depth and chroma subsampling
//! (`Yuv420p10`, `Yuv422p10`, `Yuv444p10`, `Yuv420p12`, `Yuv422p12` or
//! `Yuv444p12`), which returns the decoder's Y, U and V samples unchanged, so
//! no precision is lost; a monochrome picture, which requests the 4:2:0
//! format, has chroma planes holding the neutral value (512 at 10 bits, 2048
//! at 12). For `Rgba8`, color
//! pictures use the matrix their sequence header signals (BT.601 when it is
//! unspecified or one the conversion does not implement, and for `Identity`
//! on anything but 4:4:4, where AV1 cannot code it); monochrome pictures
//! carry neutral chroma, for which the matrix choice is a no-op on the
//! resulting R=G=B luma value for every supported matrix except `Identity`, so
//! they are converted with `Bt601` whatever they signal.
//!
//! The hardware backends decode 8- and 10-bit 4:2:0 Main-profile streams;
//! every other stream is decoded in software.
//! Their pictures are cropped to the configured dimensions and converted by
//! the same conversion as a software picture, with the color the stream's
//! sequence header names.

mod av1_dec;

use crate::av1_dec::{DecodedPicture, Decoder};
use crate::{
    Av1CodecConfigurationRecord, CancellationToken, Codec, CodecImplementation, CodecProfile,
    CodecSupport, CodecSupportMessages, ColorRange, DecodedVideoFrame, EncodedVideoSample, Error,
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

/// Returns the native AV1 decoder backend, for the Main (8- and 10-bit 4:2:0
/// and monochrome), High (8- and 10-bit 4:4:4) and Professional (4:2:2, and
/// 12-bit at any subsampling) profiles.
///
/// `Prefer` and `Require` select a hardware decoder where the host has one
/// that decodes the track's 8- or 10-bit 4:2:0 stream, as its `av1C` record
/// describes it, at the configured size: NVIDIA NVDEC on 64-bit Windows and
/// Linux (Ampere and later), then Media Foundation on Windows adapters that
/// expose the D3D11 AV1 decoder profile with the AV1 Video Extension
/// installed, and VideoToolbox on Macs whose media engine decodes AV1 (M3 and
/// later). Monochrome, High-profile and Professional-profile streams are
/// decoded in software. `Prefer` falls back to
/// the dependency-free software decoder when no backend is available, and
/// `Require` reports [`CodecSupport::HardwareUnavailable`]. `Avoid` always
/// selects software.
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
        if configuration.hardware != HardwarePreference::Avoid && hardware_available(configuration)
        {
            return CodecSupport::Supported {
                implementation: CodecImplementation::Hardware,
            };
        }
        if configuration.hardware == HardwarePreference::Require {
            return CodecSupport::HardwareUnavailable;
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
        self.capability_without_parsing(configuration)
            .into_result(&SUPPORT_MESSAGES)?;
        ParsedConfiguration::parse(configuration, limits)?;
        if limits.max_av1_blocks_per_frame == 0 {
            return Err(limit("AV1 reconstruction block limit must be nonzero"));
        }
        if let Some(decoder) = try_hardware_decoder(configuration.hardware, "AV1", || {
            create_hardware(configuration, limits)
        })? {
            return Ok(decoder);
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
        if !matches!(
            configuration.profile,
            CodecProfile::Av1Main | CodecProfile::Av1High | CodecProfile::Av1Professional
        ) {
            return CodecSupport::UnsupportedProfile;
        }
        if configuration.output_format != PixelFormat::Rgba8
            && configuration.output_format.high_bit_depth_yuv().is_none()
        {
            return invalid_configuration(
                "native AV1 decoding outputs Rgba8, or for 10- and 12-bit streams the 16-bit planar YUV format of their subsampling",
            );
        }
        CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        }
    }
}

const SUPPORT_MESSAGES: CodecSupportMessages = CodecSupportMessages {
    unsupported_codec: "native AV1 decoder requires AV1",
    unsupported_profile: "native AV1 decoder supports the Main, High and Professional profiles",
    hardware_unavailable: "native AV1 decoder does not support this configuration",
};

/// Whether a hardware backend this target builds decodes the track: its
/// `av1C` record must name an 8- or 10-bit 4:2:0 Main-profile stream.
fn hardware_available(_configuration: &VideoDecoderConfig) -> bool {
    #[cfg(all(
        feature = "hardware",
        any(
            windows,
            all(target_os = "linux", target_pointer_width = "64"),
            target_os = "macos"
        )
    ))]
    {
        let Some(bit_depth) =
            zvidlib_hardware::av1::configured_bit_depth(_configuration, &Limits::default())
        else {
            return false;
        };
        // The probes for the backends this target builds, in preference order.
        let backends: &[fn(crate::VideoDimensions, u8) -> bool] = &[
            #[cfg(all(any(windows, target_os = "linux"), target_pointer_width = "64"))]
            zvidlib_hardware::nvdec::is_av1_available,
            #[cfg(windows)]
            zvidlib_hardware::windows_mf::is_av1_available,
            #[cfg(target_os = "macos")]
            zvidlib_hardware::videotoolbox_av1::is_av1_available,
        ];
        backends
            .iter()
            .any(|is_available| is_available(_configuration.coded_dimensions, bit_depth))
    }
    #[cfg(not(all(
        feature = "hardware",
        any(
            windows,
            all(target_os = "linux", target_pointer_width = "64"),
            target_os = "macos"
        )
    )))]
    false
}

/// Creates the first hardware decoder that accepts the configuration, in the
/// order [`hardware_available`] checks them, or says why each refused it.
fn create_hardware(
    _configuration: &VideoDecoderConfig,
    _limits: &Limits,
) -> std::result::Result<Box<dyn VideoDecoder>, Vec<String>> {
    #[cfg_attr(
        not(all(
            feature = "hardware",
            any(
                windows,
                all(target_os = "linux", target_pointer_width = "64"),
                target_os = "macos"
            )
        )),
        allow(unused_mut)
    )]
    let mut errors = Vec::new();
    #[cfg(all(
        feature = "hardware",
        any(windows, target_os = "linux"),
        target_pointer_width = "64"
    ))]
    match zvidlib_hardware::nvdec::create_av1(_configuration, _limits, convert_hardware_picture) {
        Ok(decoder) => return Ok(decoder),
        Err(error) => errors.push(format!("NVDEC: {}", error.message())),
    }
    #[cfg(all(feature = "hardware", windows))]
    match zvidlib_hardware::windows_mf::create_av1(
        _configuration,
        _limits,
        convert_hardware_picture,
    ) {
        Ok(decoder) => return Ok(decoder),
        Err(error) => errors.push(format!("Media Foundation: {}", error.message())),
    }
    #[cfg(all(feature = "hardware", target_os = "macos"))]
    match zvidlib_hardware::videotoolbox_av1::create_av1(
        _configuration,
        _limits,
        convert_hardware_picture,
    ) {
        Ok(decoder) => return Ok(decoder),
        Err(error) => errors.push(format!("VideoToolbox: {}", error.message())),
    }
    Err(errors)
}

/// Converts a hardware backend's 4:2:0 picture exactly as a software picture
/// of the same samples and color is converted.
#[cfg(all(
    feature = "hardware",
    any(
        windows,
        all(target_os = "linux", target_pointer_width = "64"),
        target_os = "macos"
    )
))]
fn convert_hardware_picture(
    picture: zvidlib_hardware::av1::Av1Picture,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<VideoFrame> {
    let color = picture.color;
    let samples = |plane: Vec<u8>| -> Vec<u16> {
        if color.bit_depth > 8 {
            plane
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect()
        } else {
            plane.into_iter().map(u16::from).collect()
        }
    };
    let [y, u, v] = picture.planes;
    let decoded = DecodedPicture {
        width: picture.width,
        height: picture.height,
        planes: vec![samples(y), samples(u), samples(v)],
        bit_depth: color.bit_depth,
        monochrome: false,
        subsampling_x: true,
        subsampling_y: true,
        full_range: color.full_range,
        matrix_coefficients: color.matrix_coefficients,
    };
    picture_to_frame(&decoded, configuration, limits)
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
        // The profile, bit depth and subsampling are read from av1C itself;
        // the configured `CodecProfile` need only name an AV1 profile.
        let bit_depth = record_bit_depth(&record);
        let subsampling = (record.chroma_subsampling_x, record.chroma_subsampling_y);
        // AV1 spec §6.4.1's profile constraints on color_config().
        let valid = match record.seq_profile {
            0 => bit_depth <= 10 && (record.monochrome || subsampling == (true, true)),
            1 => bit_depth <= 10 && !record.monochrome && subsampling == (false, false),
            _ => {
                if bit_depth == 12 {
                    subsampling != (false, true)
                } else {
                    !record.monochrome && subsampling == (true, false)
                }
            }
        };
        if !valid || (record.monochrome && subsampling != (true, true)) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "av1C describes a {bit_depth}-bit {} stream, which the AV1 {} profile does not allow",
                    chroma_format_name(record.monochrome, subsampling),
                    profile_name(record.seq_profile)
                ),
            ));
        }
        if configuration.output_format != PixelFormat::Rgba8 {
            let wanted = PixelFormat::from_high_bit_depth_yuv(
                bit_depth,
                subsampling.0 || record.monochrome,
                subsampling.1 || record.monochrome,
            );
            if wanted != Some(configuration.output_format) {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "{:?} output requires a {:?} AV1 stream, but av1C describes a {bit_depth}-bit {} stream",
                        configuration.output_format,
                        configuration
                            .output_format
                            .high_bit_depth_yuv()
                            .map(|(depth, x, y)| {
                                format!("{depth}-bit {}", chroma_format_name(false, (x, y)))
                            })
                            .unwrap_or_default(),
                        chroma_format_name(record.monochrome, subsampling)
                    ),
                ));
            }
        }
        Ok(Self)
    }
}

/// The bit depth an `av1C` record's `high_bitdepth` and `twelve_bit` flags
/// name.
fn record_bit_depth(record: &Av1CodecConfigurationRecord) -> u8 {
    match (record.high_bitdepth, record.twelve_bit) {
        (true, true) => 12,
        (true, false) => 10,
        _ => 8,
    }
}

fn profile_name(seq_profile: u8) -> &'static str {
    match seq_profile {
        0 => "Main",
        1 => "High",
        _ => "Professional",
    }
}

fn chroma_format_name(monochrome: bool, subsampling: (bool, bool)) -> &'static str {
    match (monochrome, subsampling) {
        (true, _) => "monochrome",
        (false, (true, true)) => "4:2:0",
        (false, (true, false)) => "4:2:2",
        (false, (false, false)) => "4:4:4",
        (false, (false, true)) => "4:4:0",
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
        let frame = picture_to_frame(&picture, &self.configuration, &self.limits)?;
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

/// Converts a decoded picture to the configured output format.
fn picture_to_frame(
    picture: &DecodedPicture,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<VideoFrame> {
    if configuration.output_format == PixelFormat::Rgba8 {
        picture_to_rgba(picture, configuration, limits)
    } else {
        picture_to_yuv16(picture, configuration, limits)
    }
}

/// A chroma plane's size for a `width` x `height` picture: halved (rounding
/// up) along each subsampled axis.
fn chroma_size(width: usize, height: usize, subsampling: (bool, bool)) -> (usize, usize) {
    (
        if subsampling.0 {
            width.div_ceil(2)
        } else {
            width
        },
        if subsampling.1 {
            height.div_ceil(2)
        } else {
            height
        },
    )
}

/// Returns a 10- or 12-bit picture's samples unchanged in the configured
/// 16-bit planar YUV format (`Yuv420p10` and its 4:2:2, 4:4:4 and 12-bit
/// siblings), which must match the picture's bit depth and subsampling: each
/// sample a little-endian 16-bit word, tightly packed rows.
fn picture_to_yuv16(
    picture: &DecodedPicture,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<VideoFrame> {
    check_dimensions(picture, configuration)?;
    let format = configuration.output_format;
    let Some((bit_depth, subsampling_x, subsampling_y)) = format.high_bit_depth_yuv() else {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            format!("native AV1 decoding cannot output {format:?}"),
        ));
    };
    if picture.bit_depth != bit_depth {
        return Err(malformed(format!(
            "{format:?} output requires a {bit_depth}-bit AV1 stream, but this frame is {}-bit",
            picture.bit_depth
        )));
    }
    if (picture.subsampling_x, picture.subsampling_y) != (subsampling_x, subsampling_y) {
        return Err(malformed(format!(
            "{format:?} output requires a {} AV1 stream, but this frame is {}",
            chroma_format_name(false, (subsampling_x, subsampling_y)),
            chroma_format_name(
                picture.monochrome,
                (picture.subsampling_x, picture.subsampling_y)
            )
        )));
    }
    let (chroma_width, chroma_height) = chroma_size(
        picture.width,
        picture.height,
        (subsampling_x, subsampling_y),
    );
    let chroma_samples = chroma_width
        .checked_mul(chroma_height)
        .ok_or_else(|| limit("AV1 chroma plane size overflows"))?;
    let plane = |samples: &[u16], width: usize| crate::Plane {
        data: samples.iter().flat_map(|v| v.to_le_bytes()).collect(),
        stride: width * 2,
    };
    let neutral = vec![
        1u16 << (bit_depth - 1);
        if picture.monochrome {
            chroma_samples
        } else {
            0
        }
    ];
    let (u, v) = if picture.monochrome {
        (neutral.as_slice(), neutral.as_slice())
    } else {
        (picture.planes[1].as_slice(), picture.planes[2].as_slice())
    };
    VideoFrame::new(
        configuration.coded_dimensions,
        format,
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
        let (chroma_width, chroma_height) = chroma_size(
            width,
            height,
            (picture.subsampling_x, picture.subsampling_y),
        );
        let u = FilterPlane::from_samples(chroma_width, chroma_height, to_8bit(1), limits)
            .map_err(|error| malformed(format!("invalid AV1 decoded plane: {error}")))?;
        let v = FilterPlane::from_samples(chroma_width, chroma_height, to_8bit(2), limits)
            .map_err(|error| malformed(format!("invalid AV1 decoded plane: {error}")))?;
        let frame = FilterFrame::new_yuv(y, u, v, picture.subsampling_x, picture.subsampling_y)
            .map_err(|error| malformed(format!("invalid AV1 decoded plane layout: {error}")))?;
        let matrix = match MatrixCoefficients::from_raw(picture.matrix_coefficients) {
            // Identity (GBR) is only coded 4:4:4; on subsampled chroma it is
            // not a valid AV1 stream and falls back like an unknown matrix.
            Ok(MatrixCoefficients::Identity)
                if !picture.subsampling_x && !picture.subsampling_y =>
            {
                MatrixCoefficients::Identity
            }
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

/// Rounds `bit_depth`-bit samples to the nearest 8-bit value, so 10- and
/// 12-bit pictures reach the same 8-bit `Rgba8` conversion as 8-bit ones.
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

        // A profile that is not AV1's is refused before av1C is read.
        candidate = config();
        candidate.profile = CodecProfile::Vp9Profile0;
        assert_eq!(
            factory.capability(&candidate),
            CodecSupport::UnsupportedProfile
        );
    }

    /// Issue #885: High (4:4:4) and Professional (4:2:2, 12-bit) av1C
    /// records are decodable in software, never routed to hardware, and
    /// combinations their profile does not allow are refused.
    #[test]
    fn high_and_professional_profile_configurations_are_supported_in_software() {
        let factory = native_av1_video_decoder_factory();
        let software = CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        };
        let with = |profile, record: &[u8], output_format| VideoDecoderConfig {
            profile,
            output_format,
            configuration: av1c(record),
            ..config()
        };
        let supported = [
            // High: 8- and 10-bit 4:4:4.
            (CodecProfile::Av1High, [0x81, 0x20, 0x00, 0x00], None),
            (
                CodecProfile::Av1High,
                [0x81, 0x20, 0x40, 0x00],
                Some(PixelFormat::Yuv444p10),
            ),
            // Professional: 8- and 10-bit 4:2:2, 12-bit at every subsampling.
            (
                CodecProfile::Av1Professional,
                [0x81, 0x40, 0x08, 0x00],
                None,
            ),
            (
                CodecProfile::Av1Professional,
                [0x81, 0x40, 0x48, 0x00],
                Some(PixelFormat::Yuv422p10),
            ),
            (
                CodecProfile::Av1Professional,
                [0x81, 0x40, 0x6C, 0x00],
                Some(PixelFormat::Yuv420p12),
            ),
            (
                CodecProfile::Av1Professional,
                [0x81, 0x40, 0x68, 0x00],
                Some(PixelFormat::Yuv422p12),
            ),
            (
                CodecProfile::Av1Professional,
                [0x81, 0x40, 0x60, 0x00],
                Some(PixelFormat::Yuv444p12),
            ),
            (
                CodecProfile::Av1Professional,
                [0x81, 0x40, 0x7C, 0x00],
                Some(PixelFormat::Yuv420p12),
            ),
        ];
        for (profile, record, high_bit_depth_format) in supported {
            let mut candidate = with(profile, &record, PixelFormat::Rgba8);
            assert_eq!(factory.capability(&candidate), software, "{record:x?}");
            candidate.hardware = HardwarePreference::Prefer;
            assert_eq!(factory.capability(&candidate), software, "{record:x?}");
            assert!(!hardware_available(&candidate), "{record:x?}");
            candidate.hardware = HardwarePreference::Require;
            assert_eq!(
                factory.capability(&candidate),
                CodecSupport::HardwareUnavailable,
                "{record:x?}"
            );
            for format in [
                PixelFormat::Yuv420p10,
                PixelFormat::Yuv422p10,
                PixelFormat::Yuv444p10,
                PixelFormat::Yuv420p12,
                PixelFormat::Yuv422p12,
                PixelFormat::Yuv444p12,
            ] {
                let candidate = with(profile, &record, format);
                if Some(format) == high_bit_depth_format {
                    assert_eq!(factory.capability(&candidate), software, "{format:?}");
                    assert!(factory.create(&candidate, &Limits::default()).is_ok());
                } else {
                    assert!(
                        matches!(
                            factory.capability(&candidate),
                            CodecSupport::InvalidConfiguration { .. }
                        ),
                        "{record:x?} {format:?}"
                    );
                    assert_eq!(
                        factory
                            .create(&candidate, &Limits::default())
                            .err()
                            .unwrap()
                            .kind(),
                        ErrorKind::InvalidInput,
                        "{record:x?} {format:?}"
                    );
                }
            }
        }

        // Combinations AV1's profiles do not allow: a High-profile 4:2:0
        // record, an 8-bit Professional 4:4:4 one, and a Professional 4:4:0.
        for (record, message) in [
            (
                [0x81, 0x20, 0x0C, 0x00],
                "8-bit 4:2:0 stream, which the AV1 High",
            ),
            (
                [0x81, 0x40, 0x00, 0x00],
                "8-bit 4:4:4 stream, which the AV1 Professional",
            ),
            (
                [0x81, 0x40, 0x64, 0x00],
                "12-bit 4:4:0 stream, which the AV1 Professional",
            ),
        ] {
            let candidate = with(CodecProfile::Av1High, &record, PixelFormat::Rgba8);
            let error = factory
                .create(&candidate, &Limits::default())
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{record:x?}");
            assert!(error.message().contains(message), "{}", error.message());
        }
    }

    /// Issue #885: the 16-bit output path keeps 4:4:4, 4:2:2 and 12-bit
    /// samples, and a 12-bit monochrome picture's chroma is the neutral 2048.
    #[test]
    fn high_bit_depth_output_keeps_every_sample_at_any_subsampling() {
        let limits = Limits::default();
        let configured = |output_format| VideoDecoderConfig {
            coded_dimensions: VideoDimensions::new(3, 3, &Limits::default()).unwrap(),
            output_format,
            ..config()
        };
        let luma: Vec<u16> = (0..9).map(|v| v * 400 + 3).collect();
        let full: Vec<u16> = (0..9).map(|v| v * 450).collect();
        let half: Vec<u16> = (0..6).map(|v| 4095 - v).collect();
        for (format, bit_depth, subsampling, chroma, strides) in [
            (PixelFormat::Yuv444p12, 12, (false, false), &full, [6, 6, 6]),
            (PixelFormat::Yuv422p12, 12, (true, false), &half, [6, 4, 4]),
            (PixelFormat::Yuv444p10, 10, (false, false), &full, [6, 6, 6]),
            (PixelFormat::Yuv422p10, 10, (true, false), &half, [6, 4, 4]),
        ] {
            let picture = DecodedPicture {
                planes: vec![luma.clone(), chroma.clone(), chroma.clone()],
                bit_depth,
                subsampling_x: subsampling.0,
                subsampling_y: subsampling.1,
                ..picture(10, false)
            };
            let frame = picture_to_yuv16(&picture, &configured(format), &limits).unwrap();
            assert_eq!(frame.pixel_format, format);
            assert_eq!(
                frame.planes.iter().map(|p| p.stride).collect::<Vec<_>>(),
                strides
            );
            assert_eq!(words(&frame.planes[0]), luma);
            assert_eq!(&words(&frame.planes[1]), chroma);
            assert_eq!(&words(&frame.planes[2]), chroma);
            // Any other 16-bit format is refused rather than mislaid.
            let error = picture_to_yuv16(&picture, &yuv420p10_config(), &limits).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::MalformedMedia);
            // `Rgba8` converts the full-resolution or 4:2:2 chroma.
            let rgba = picture_to_rgba(&picture, &configured(PixelFormat::Rgba8), &limits);
            assert_eq!(rgba.unwrap().planes[0].data.len(), 3 * 3 * 4);
        }

        let monochrome = DecodedPicture {
            bit_depth: 12,
            ..picture(12, true)
        };
        let frame =
            picture_to_yuv16(&monochrome, &configured(PixelFormat::Yuv420p12), &limits).unwrap();
        assert_eq!(words(&frame.planes[1]), [2048; 4]);
        assert_eq!(words(&frame.planes[2]), [2048; 4]);
        let error =
            picture_to_yuv16(&monochrome, &configured(PixelFormat::Rgb8), &limits).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    /// Issue #885: an identity-matrix 4:4:4 track's planes are G, B and R,
    /// so its `Rgba8` output is those samples, not a BT.601 conversion.
    #[test]
    fn identity_rgb_tracks_convert_with_the_identity_matrix() {
        let limits = Limits::default();
        let (mut configuration, samples) = fixture(
            include_bytes!("../tests/fixtures/av1_high444_identity_rgb.mp4"),
            PixelFormat::Rgba8,
        );
        configuration.profile = CodecProfile::Av1High;
        let mut decoder = native_av1_video_decoder_factory()
            .create(&configuration, &limits)
            .unwrap();
        let mut reference = Decoder::new(limits);
        let outputs = decoder
            .submit(&samples[0], &CancellationToken::new())
            .unwrap();
        let picture = reference
            .decode_temporal_unit(&samples[0].data)
            .unwrap()
            .pop()
            .unwrap();
        let rgba = &outputs[0].frame.planes[0].data;
        assert_eq!(rgba.len(), 256 * 144 * 4);
        for (pixel, rgba) in rgba.chunks_exact(4).enumerate() {
            let [g, b, r] = [0, 1, 2].map(|plane| picture.planes[plane][pixel] as u8);
            assert_eq!(rgba, [r, g, b, 255], "pixel {pixel}");
        }
    }

    /// Issue #885: a 4:4:4 and a 12-bit 4:2:2 track decode through the
    /// factory to the same samples the decoder crate checks against libdav1d,
    /// both unchanged in their 16-bit format and converted to `Rgba8`.
    #[test]
    fn high_and_professional_tracks_decode_through_the_factory() {
        let factory = native_av1_video_decoder_factory();
        let limits = Limits::default();
        let cancellation = CancellationToken::new();
        for (mp4, format, profile) in [
            (
                &include_bytes!("../tests/fixtures/av1_high444_10_tools.mp4")[..],
                PixelFormat::Yuv444p10,
                CodecProfile::Av1High,
            ),
            (
                &include_bytes!("../tests/fixtures/av1_professional422_12.mp4")[..],
                PixelFormat::Yuv422p12,
                CodecProfile::Av1Professional,
            ),
        ] {
            for output_format in [format, PixelFormat::Rgba8] {
                let (mut configuration, samples) = fixture(mp4, output_format);
                configuration.profile = profile;
                let mut decoder = factory.create(&configuration, &limits).unwrap();
                let mut reference = Decoder::new(limits);
                for sample in &samples {
                    let outputs = decoder.submit(sample, &cancellation).unwrap();
                    let picture = reference
                        .decode_temporal_unit(&sample.data)
                        .unwrap()
                        .pop()
                        .unwrap();
                    let expected = picture_to_frame(&picture, &configuration, &limits).unwrap();
                    assert_eq!(outputs.len(), 1);
                    assert_eq!(outputs[0].frame.pixel_format, output_format);
                    assert_eq!(outputs[0].frame.planes, expected.planes);
                }
            }
        }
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
        let frame = picture_to_yuv16(&picture(10, false), &yuv420p10_config(), &limits).unwrap();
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
            picture_to_yuv16(&picture(10, true), &yuv420p10_config(), &limits).unwrap();
        assert_eq!(words(&monochrome.planes[1]), [512; 4]);
        assert_eq!(words(&monochrome.planes[2]), [512; 4]);

        let error = picture_to_yuv16(&picture(8, false), &yuv420p10_config(), &limits).unwrap_err();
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

    fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
        use std::task::{Context, Poll, Waker};
        let mut context = Context::from_waker(Waker::noop());
        let mut future = Box::pin(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
        }
    }

    /// A fixture's track configuration, with `output_format`, and its samples.
    fn fixture(
        mp4: &[u8],
        output_format: PixelFormat,
    ) -> (VideoDecoderConfig, Vec<EncodedVideoSample>) {
        let limits = Limits::default();
        let source = crate::io::MemorySource::new(mp4.to_vec());
        let movie = block_on(crate::Mp4Demuxer::open(&source, Default::default())).unwrap();
        let track = movie.track(1).unwrap();
        let configuration = VideoDecoderConfig {
            codec: Codec::Av1,
            profile: CodecProfile::Av1Main,
            coded_dimensions: track.dimensions.unwrap(),
            output_format,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: track.decoder_config.clone(),
        };
        let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
        (configuration, samples)
    }

    const TILES: &[u8] = include_bytes!("../tests/fixtures/av1_tiles.mp4");
    const MAIN10_TOOLS: &[u8] = include_bytes!("../tests/fixtures/av1_main10_tools.mp4");

    #[test]
    fn color_tracks_select_hardware_only_where_a_backend_decodes_them() {
        let factory = native_av1_video_decoder_factory();
        let hardware = CodecSupport::Supported {
            implementation: CodecImplementation::Hardware,
        };
        let software = CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        };
        for mp4 in [TILES, MAIN10_TOOLS] {
            let (mut candidate, _) = fixture(mp4, PixelFormat::Rgba8);
            let available = hardware_available(&candidate);
            candidate.hardware = HardwarePreference::Avoid;
            assert_eq!(factory.capability(&candidate), software);
            candidate.hardware = HardwarePreference::Prefer;
            assert_eq!(
                factory.capability(&candidate),
                if available { &hardware } else { &software }.clone()
            );
            candidate.hardware = HardwarePreference::Require;
            if available {
                assert_eq!(factory.capability(&candidate), hardware);
            } else {
                assert_eq!(
                    factory.capability(&candidate),
                    CodecSupport::HardwareUnavailable
                );
                let error = factory
                    .create(&candidate, &Limits::default())
                    .err()
                    .unwrap();
                assert_eq!(error.kind(), ErrorKind::Unsupported);
            }
            // `Prefer` decodes whichever implementation it selects.
            candidate.hardware = HardwarePreference::Prefer;
            assert!(factory.create(&candidate, &Limits::default()).is_ok());
        }
        // A monochrome track never has hardware.
        let mut candidate = config();
        assert!(!hardware_available(&candidate));
        candidate.hardware = HardwarePreference::Prefer;
        assert_eq!(factory.capability(&candidate), software);
    }

    /// The conversion the hardware backends hand their pictures to gives the
    /// software decoder's frames for the same samples: an 8-bit picture's
    /// planes as bytes, and a 10-bit one's as little-endian words, as they
    /// are read back from NV12 and P010 surfaces.
    #[cfg(all(
        feature = "hardware",
        any(
            windows,
            all(target_os = "linux", target_pointer_width = "64"),
            target_os = "macos"
        )
    ))]
    #[test]
    fn hardware_pictures_convert_exactly_as_software_pictures() {
        let limits = Limits::default();
        for (mp4, output_format) in [
            (TILES, PixelFormat::Rgba8),
            (MAIN10_TOOLS, PixelFormat::Rgba8),
            (MAIN10_TOOLS, PixelFormat::Yuv420p10),
        ] {
            let (configuration, samples) = fixture(mp4, output_format);
            let mut decoder = Decoder::new(limits);
            for sample in &samples {
                let pictures = decoder.decode_temporal_unit(&sample.data).unwrap();
                let picture = pictures.last().unwrap();
                let expected = match output_format {
                    PixelFormat::Yuv420p10 => {
                        picture_to_yuv16(picture, &configuration, &limits).unwrap()
                    }
                    _ => picture_to_rgba(picture, &configuration, &limits).unwrap(),
                };
                let bytes = |plane: &[u16]| -> Vec<u8> {
                    if picture.bit_depth > 8 {
                        plane.iter().flat_map(|v| v.to_le_bytes()).collect()
                    } else {
                        plane.iter().map(|&v| v as u8).collect()
                    }
                };
                let hardware = zvidlib_hardware::av1::Av1Picture {
                    width: picture.width,
                    height: picture.height,
                    planes: [
                        bytes(&picture.planes[0]),
                        bytes(&picture.planes[1]),
                        bytes(&picture.planes[2]),
                    ],
                    color: zvidlib_hardware::av1::Av1Color {
                        bit_depth: picture.bit_depth,
                        full_range: picture.full_range,
                        matrix_coefficients: picture.matrix_coefficients,
                    },
                };
                let converted =
                    convert_hardware_picture(hardware, &configuration, &limits).unwrap();
                assert_eq!(converted, expected);
            }
        }
    }

    /// Each hardware backend on its own, held to the software decoder: every
    /// frame of one uninterrupted decode and of `ExactFrameReader`'s
    /// sequential, reverse and alternating seeks must match. A backend the
    /// host lacks is skipped with the reason.
    #[cfg(all(
        feature = "hardware",
        any(
            windows,
            all(target_os = "linux", target_pointer_width = "64"),
            target_os = "macos"
        )
    ))]
    #[test]
    fn each_hardware_backend_matches_the_software_decoder_and_seeks_exactly() {
        use crate::{
            ExpectedVideoFrame, FrameDigest, FrameIndex, VideoDecoderConformanceVector,
            verify_video_decoder_conformance,
        };
        use zvidlib_hardware::av1::Av1Converter;

        type Create =
            fn(&VideoDecoderConfig, &Limits, Av1Converter) -> Result<Box<dyn VideoDecoder>>;

        struct Backend(Create);

        impl VideoDecoderFactory for Backend {
            fn capability(&self, _configuration: &VideoDecoderConfig) -> CodecSupport {
                CodecSupport::Supported {
                    implementation: CodecImplementation::Hardware,
                }
            }

            fn create(
                &self,
                configuration: &VideoDecoderConfig,
                limits: &Limits,
            ) -> Result<Box<dyn VideoDecoder>> {
                (self.0)(configuration, limits, convert_hardware_picture)
            }
        }

        let backends: [(&str, Create); _] = [
            #[cfg(all(any(windows, target_os = "linux"), target_pointer_width = "64"))]
            ("NVDEC", zvidlib_hardware::nvdec::create_av1),
            #[cfg(windows)]
            ("Media Foundation", zvidlib_hardware::windows_mf::create_av1),
            #[cfg(target_os = "macos")]
            (
                "VideoToolbox",
                zvidlib_hardware::videotoolbox_av1::create_av1,
            ),
        ];
        let streams = [
            ("AV1 8-bit tiles", fixture(TILES, PixelFormat::Rgba8)),
            (
                "AV1 8-bit superres",
                fixture(
                    include_bytes!("../tests/fixtures/av1_superres.mp4"),
                    PixelFormat::Rgba8,
                ),
            ),
            (
                "AV1 10-bit tools",
                fixture(MAIN10_TOOLS, PixelFormat::Rgba8),
            ),
            (
                "AV1 10-bit tools as Yuv420p10",
                fixture(MAIN10_TOOLS, PixelFormat::Yuv420p10),
            ),
            (
                "AV1 10-bit superres as Yuv420p10",
                fixture(
                    include_bytes!("../tests/fixtures/av1_main10_superres.mp4"),
                    PixelFormat::Yuv420p10,
                ),
            ),
        ];

        let limits = Limits::default();
        let cancellation = CancellationToken::new();
        let software = native_av1_video_decoder_factory();
        for (backend, create) in backends {
            let factory = Backend(create);
            for (name, (configuration, samples)) in &streams {
                // A backend that does not decode a bit depth on this host is
                // skipped for those streams, as the factory skips it.
                if let Err(error) = factory.create(configuration, &limits) {
                    eprintln!("skipping {backend} {name}: {error}");
                    continue;
                }
                let decode = |factory: &dyn VideoDecoderFactory| {
                    let mut decoder = factory.create(configuration, &limits).unwrap();
                    let mut digests = Vec::new();
                    for sample in samples {
                        let outputs = decoder
                            .submit(sample, &cancellation)
                            .unwrap_or_else(|error| panic!("{backend} {name}: {error}"));
                        assert_eq!(outputs.len(), 1, "{backend} {name}");
                        assert_eq!(outputs[0].presentation_index, sample.presentation_index);
                        digests.push(FrameDigest::from_frame(&outputs[0].frame).unwrap());
                    }
                    assert!(decoder.drain(&cancellation).unwrap().is_empty());
                    digests
                };
                let expected = decode(&software);
                assert_eq!(decode(&factory), expected, "{backend} {name}");
                let vector = VideoDecoderConformanceVector {
                    name: (*name).into(),
                    configuration: configuration.clone(),
                    expected_frames: expected
                        .iter()
                        .enumerate()
                        .map(|(index, &digest)| ExpectedVideoFrame {
                            presentation_index: FrameIndex(index as u64),
                            digest,
                        })
                        .collect(),
                    samples: samples.clone(),
                };
                verify_video_decoder_conformance(&factory, &vector, limits)
                    .unwrap_or_else(|error| panic!("{backend} {name}: {error}"));
                eprintln!("{backend}: every frame of {name} matches the software decoder");
            }
        }
    }
}
