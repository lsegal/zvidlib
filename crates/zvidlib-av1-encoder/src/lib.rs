//! Dependency-free native AV1 encoding.
//!
//! The backend is deliberately narrow and honest: AV1 Main profile, 8-bit
//! monochrome for `Gray8` input, 8-bit 4:2:0 color for `Yuv420p8`, `Rgba8` and
//! `Bgra8` input (RGB is converted with the BT.601 matrix, which the sequence
//! header signals), and 10-bit 4:2:0 color (`high_bitdepth = 1`) for
//! `Yuv420p10` input or for limited-range `Rgba8` and `Bgra8` input when the
//! configuration asks for ten bits. The coding tools are the same at both
//! depths; see `pixel`. Every key frame is an independent temporal unit containing
//! a sequence header, so MP4 random access does not depend on encoder-private
//! state. Between key frames, inter frames predict from the previous frame
//! (see `inter`).
//!
//! [`VideoEncoderConfig::configuration`] selects the quantizer and the key
//! frame interval: an empty configuration (the default) encodes losslessly with
//! the 4x4 WHT, a single-byte configuration carrying a nonzero `base_q_idx`
//! encodes non-lossless, which is what gives [`transform::forward_transform`] a
//! caller, and both code every frame as a key frame; three bytes add a key
//! frame interval and with it inter frames, and a fourth byte selects the bit
//! depth. See `parse_configuration`.
//!
//! With the `hardware` feature, `HardwarePreference::Prefer` and `Require` ask
//! for the platform's hardware AV1 encoder instead: see
//! [`native_av1_video_encoder_factory`].

pub mod bench;
#[allow(dead_code)]
mod bitwriter;
#[allow(dead_code)]
pub(crate) use zvidlib_av1::av1_encoder::cdf;
mod headers;
mod input;
mod inter;
#[allow(dead_code)]
mod leb128;
mod pixel;
#[allow(dead_code)]
mod symbol;
mod tile;
pub(crate) use zvidlib_av1::av1_encoder::transform;
#[allow(dead_code)]
pub(crate) use zvidlib_av1::av1_encoder::wht;

#[allow(unused_imports)]
use zvidlib_av1::*;
#[allow(unused_imports)]
use zvidlib_av1::{
    av1_cdf, av1_entropy, av1_filters, av1_inter_decoder, av1_intra, av1_intra_decoder,
    av1_intra_pred, av1_mc, av1_simd,
};
#[allow(unused_imports)]
use zvidlib_core::*;
// The containers and conformance harness the tests read their fixtures with.
#[cfg(test)]
#[allow(unused_imports)]
use zvidlib_av1_decoder::native_av1_video_decoder_factory;
#[cfg(test)]
#[allow(unused_imports)]
use zvidlib_container::*;

use crate::{
    Codec, CodecImplementation, CodecProfile, CodecSupport, ColorDescription, ColorRange,
    EncodedSample, EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, FrameSource,
    HardwarePreference, Limits, Orientation, PixelFormat, Result, SampleDependency,
    VideoDimensions, VideoEncoder, VideoEncoderConfig, VideoEncoderFactory, VideoEncoderFormat,
};
use headers::Av1StillConfig;
use pixel::Pixel;
use tile::FrameEncoder;

/// Returns the native AV1 encoder backend.
///
/// The backend encodes AV1 Main profile: 8-bit monochrome from `Gray8` input,
/// 8-bit 4:2:0 color from `Yuv420p8`, `Rgba8` or `Bgra8` input, and 10-bit
/// 4:2:0 color (`high_bitdepth = 1`) from `Yuv420p10` input, losslessly or
/// quantized. Every frame is a key frame unless the configuration names a key
/// frame interval, which adds inter frames predicted from the previous frame
/// between the key frames.
///
/// `Yuv420p10` input always encodes 10-bit. Limited-range `Rgba8` or `Bgra8`
/// input encodes 10-bit when the configuration's fourth byte is `10` (see
/// [`VideoEncoderConfig::configuration`] below), converted to 10-bit 4:2:0 with
/// the BT.601 matrix as the HEVC Main 10 encoder converts it. A 10-bit stream
/// codes every operating point an 8-bit one does: key and inter frames,
/// lossless and quantized.
///
/// The configuration is empty (lossless key frames), one `base_q_idx` byte,
/// `base_q_idx` and a big-endian `u16` key frame interval, or those three bytes
/// and a bit depth, `8` or `10`: `vec![0, 0, 30, 10]` is a lossless 10-bit
/// stream with a key frame every 30 frames.
///
/// [`VideoEncoderConfig::color_description`] is written into the sequence
/// header's `color_config`, which [`zvidlib_container`]'s MP4 and WebM muxers
/// copy into the `colr` box and the `Color` element. `None` keeps the
/// sequence header's earlier description: unspecified primaries and transfer,
/// and the BT.601 matrix for color streams. RGB input is converted with BT.601,
/// so with RGB input the description's matrix must be BT.601 (5 or 6) or
/// unspecified (2); the identity matrix needs 4:4:4 and is never accepted.
///
/// `Prefer` and `Require` ask for a hardware encoder: on Windows the GPU
/// vendor's Media Foundation AV1 encoder (NVENC on RTX 40 and later, Quick
/// Sync on Arc and later, AMF on RDNA 3 and later), which takes `Rgba8`,
/// `Bgra8` or `Yuv420p8`, and on macOS VideoToolbox's where the media engine
/// has one, which takes `Rgba8` or `Bgra8`, in both cases limited-range input
/// at even dimensions, 8-bit, with a nonzero `base_q_idx`, since hardware
/// encoders do not encode losslessly, and without a color description, which
/// only the software encoder signals. The `base_q_idx` is mapped onto the
/// encoder's quality-based rate control. Its output is an 8-bit 4:2:0 AV1 Main stream
/// with an `av1C` built from its first key frame's sequence header. `Prefer`
/// falls back to the software encoder when no hardware encoder is usable, and
/// `Require` reports [`CodecSupport::HardwareUnavailable`] instead. Linux has no
/// hardware encoder yet. [`VideoEncoder::implementation`] and
/// [`VideoEncoder::backend_name`] report which one a created encoder is.
///
/// [`zvidlib_container`]: https://docs.rs/zvidlib-container
pub fn native_av1_video_encoder_factory() -> impl VideoEncoderFactory {
    NativeAv1EncoderFactory
}

struct NativeAv1EncoderFactory;

impl VideoEncoderFactory for NativeAv1EncoderFactory {
    fn capability(&self, configuration: &VideoEncoderConfig) -> CodecSupport {
        if configuration.codec != Codec::Av1 {
            return CodecSupport::UnsupportedCodec;
        }
        if configuration.profile != CodecProfile::Av1Main {
            return CodecSupport::UnsupportedProfile;
        }
        if configuration.hardware != HardwarePreference::Avoid {
            if platform::capability(configuration) {
                return CodecSupport::Supported {
                    implementation: CodecImplementation::Hardware,
                };
            }
            if configuration.hardware == HardwarePreference::Require {
                return platform::unavailable(configuration);
            }
        }
        validate_configuration(configuration)
    }

    fn create(
        &self,
        configuration: &VideoEncoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn VideoEncoder>> {
        if configuration.codec != Codec::Av1 || configuration.profile != CodecProfile::Av1Main {
            return Err(self.capability(configuration).into_error(&SUPPORT_MESSAGES));
        }
        if configuration.hardware != HardwarePreference::Avoid {
            match platform::create(configuration, limits) {
                Ok(encoder) => return Ok(encoder),
                Err(error) if configuration.hardware == HardwarePreference::Require => {
                    return Err(error);
                }
                Err(_) => {}
            }
        }
        validate_configuration(configuration).into_result(&SUPPORT_MESSAGES)?;
        let settings = parse_configuration(&configuration.configuration)
            .ok_or_else(|| Error::new(ErrorKind::InvalidInput, CONFIGURATION_ERROR))?;
        let bit_depth = bit_depth(configuration, settings)
            .map_err(|reason| Error::new(ErrorKind::InvalidInput, reason))?;
        validate_limits(configuration.coded_dimensions, limits, bit_depth)?;

        let level = headers::pick_level(
            configuration.coded_dimensions.width,
            configuration.coded_dimensions.height,
            configuration.timescale,
            configuration.frame_duration,
        )?;
        let stream = stream_configuration(
            configuration.color_range,
            level,
            configuration.input_format == PixelFormat::Gray8,
            bit_depth == 10,
            configuration.color_description,
        );
        let decoder_config = make_av1c(configuration.coded_dimensions, &stream)?;
        Ok(Box::new(NativeAv1Encoder {
            declared: EncoderConfig {
                codec: Codec::Av1,
                timescale: configuration.timescale,
                decoder_config,
            },
            format: VideoEncoderFormat {
                dimensions: configuration.coded_dimensions,
                pixel_format: configuration.input_format,
            },
            color_range: configuration.color_range,
            frame_duration: configuration.frame_duration,
            limits: *limits,
            next_index: 0,
            finished: false,
            stream,
            base_q_idx: settings.base_q_idx,
            key_frame_interval: u64::from(settings.key_frame_interval),
            reference: None,
        }))
    }
}

/// Whether the software encoder takes `configuration`, whatever hardware it asks for.
fn validate_configuration(configuration: &VideoEncoderConfig) -> CodecSupport {
    if configuration.codec != Codec::Av1 {
        return CodecSupport::UnsupportedCodec;
    }
    if configuration.profile != CodecProfile::Av1Main {
        return CodecSupport::UnsupportedProfile;
    }
    if configuration.coded_dimensions.width == 0 || configuration.coded_dimensions.height == 0 {
        return invalid_support("AV1 coded dimensions must be nonzero");
    }
    if !input::is_supported_input(configuration.input_format) {
        return invalid_support(
            "the native AV1 backend requires Gray8, Yuv420p8, Yuv420p10, Rgba8 or Bgra8 input",
        );
    }
    if configuration.timescale == 0 || configuration.frame_duration == 0 {
        return invalid_support("AV1 timescale and frame duration must be nonzero");
    }
    let Some(settings) = parse_configuration(&configuration.configuration) else {
        return invalid_support(CONFIGURATION_ERROR);
    };
    if let Err(reason) = bit_depth(configuration, settings) {
        return invalid_support(reason);
    }
    if let Some(color) = configuration.color_description {
        // MC_IDENTITY codes RGB as 4:4:4, which Main cannot carry.
        if color.matrix_coefficients == 0 {
            return invalid_support(
                "the AV1 identity matrix needs 4:4:4, which the native encoder does not code",
            );
        }
        if matches!(
            configuration.input_format,
            PixelFormat::Rgba8 | PixelFormat::Bgra8
        ) && !matches!(color.matrix_coefficients, 2 | 5 | 6)
        {
            return invalid_support(
                "the native AV1 encoder converts RGB input with BT.601, so its color \
                 description's matrix must be BT.601 or unspecified",
            );
        }
    }
    if headers::pick_level(
        configuration.coded_dimensions.width,
        configuration.coded_dimensions.height,
        configuration.timescale,
        configuration.frame_duration,
    )
    .is_err()
    {
        return invalid_support("AV1 dimensions and frame rate exceed level 6.0 limits");
    }
    CodecSupport::Supported {
        implementation: CodecImplementation::Software,
    }
}

/// The settings a backend-private configuration selects.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Settings {
    /// The frame header's `base_q_idx` (AV1 §5.9.12); `0` selects the lossless profile.
    base_q_idx: u8,
    /// A key frame every this many frames; `1` makes every frame a key frame.
    key_frame_interval: u16,
    /// The bit depth the configuration's fourth byte names, `8` or `10`, or `None` to take it
    /// from the input format.
    bit_depth: Option<u8>,
}

/// The backend-private configuration this encoder accepts, or `None` when the blob is not one
/// this backend understands.
///
/// An empty configuration is `base_q_idx = 0`, the lossless profile every earlier release
/// emitted. A one-byte configuration is that byte, so `vec![32]` asks for non-lossless frames at
/// quantizer index 32. Both code every frame as a key frame, as earlier releases did. Three bytes
/// are `base_q_idx` followed by the key frame interval as a big-endian `u16`, the layout the
/// native VP9 encoder uses: `vec![32, 0, 30]` codes a key frame every 30 frames and inter frames
/// predicted from the previous frame between them. An interval of 1 is all-intra and 0 is
/// invalid. Four bytes are those three and the bit depth, `8` or `10`: `vec![32, 0, 30, 10]` is
/// the same stream coded with 10-bit samples.
fn parse_configuration(configuration: &[u8]) -> Option<Settings> {
    let (base_q_idx, key_frame_interval, bit_depth) = match *configuration {
        [] => (0, 1, None),
        [base_q_idx] => (base_q_idx, 1, None),
        [base_q_idx, high, low] => (base_q_idx, u16::from_be_bytes([high, low]), None),
        [base_q_idx, high, low, depth @ (8 | 10)] => {
            (base_q_idx, u16::from_be_bytes([high, low]), Some(depth))
        }
        _ => return None,
    };
    (key_frame_interval != 0).then_some(Settings {
        base_q_idx,
        key_frame_interval,
        bit_depth,
    })
}

/// What a hardware encoder is asked for, resolved from a configuration on
/// every platform alike.
#[cfg_attr(
    not(all(feature = "hardware", any(windows, target_os = "macos"))),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct HardwareRequest {
    /// `base_q_idx` mapped onto `0.0..=1.0`, best quality highest.
    quality: f64,
    /// A nominal bitrate for that quality, for encoders that want one declared
    /// even when they are rate controlled by quality.
    nominal_bits_per_second: u32,
    keyframe_interval: u32,
}

/// The hardware request `configuration` resolves to, or why no hardware
/// encoder can take it. Platform restrictions, such as the input formats a
/// backend converts, are the backend's to add.
#[cfg_attr(
    not(all(feature = "hardware", any(windows, target_os = "macos"))),
    allow(dead_code)
)]
fn hardware_request(
    configuration: &VideoEncoderConfig,
) -> std::result::Result<HardwareRequest, String> {
    let dimensions = configuration.coded_dimensions;
    if dimensions.width == 0 || dimensions.height == 0 {
        return Err("AV1 coded dimensions must be nonzero".into());
    }
    if dimensions.width % 2 != 0 || dimensions.height % 2 != 0 {
        return Err("hardware AV1 encoding requires even dimensions".into());
    }
    if configuration.color_range != ColorRange::Limited {
        return Err("hardware AV1 encoding requires limited-range input".into());
    }
    if configuration.timescale == 0 || configuration.frame_duration == 0 {
        return Err("AV1 timescale and frame duration must be nonzero".into());
    }
    let settings = parse_configuration(&configuration.configuration).ok_or(CONFIGURATION_ERROR)?;
    if settings.bit_depth == Some(10) || configuration.input_format == PixelFormat::Yuv420p10 {
        return Err("hardware AV1 encoding is 8-bit only".into());
    }
    if configuration.color_description.is_some() {
        return Err("hardware AV1 encoders cannot signal a color description".into());
    }
    if settings.base_q_idx == 0 {
        return Err(
            "hardware AV1 encoders cannot encode losslessly; configure a nonzero base_q_idx".into(),
        );
    }
    headers::pick_level(
        dimensions.width,
        dimensions.height,
        configuration.timescale,
        configuration.frame_duration,
    )
    .map_err(|_| "AV1 dimensions and frame rate exceed level 6.0 limits")?;
    // `base_q_idx` 1 is the finest quantizer and 255 the coarsest.
    let quality = f64::from(255 - settings.base_q_idx) / 254.0;
    // The VP9 hardware path's curve: about 0.17 bits a pixel at a middling
    // quantizer, rising steeply toward the finest one.
    let bits_per_pixel = 0.05 + 0.25 * quality * quality;
    let pixels_per_second = f64::from(dimensions.width)
        * f64::from(dimensions.height)
        * f64::from(configuration.timescale)
        / f64::from(configuration.frame_duration);
    Ok(HardwareRequest {
        quality,
        nominal_bits_per_second: (pixels_per_second * bits_per_pixel)
            .clamp(100_000.0, f64::from(i32::MAX)) as u32,
        keyframe_interval: u32::from(settings.key_frame_interval),
    })
}

/// The hardware encoders, behind one interface so the factory reads the same
/// on every target.
#[cfg(all(feature = "hardware", windows))]
mod platform {
    use crate::{CodecSupport, Error, ErrorKind, Limits, Result, VideoEncoder, VideoEncoderConfig};
    use zvidlib_hardware::windows_mf_encoder::{self, MftClass, OutputFormat, Settings};

    /// The Media Foundation request `c` resolves to, or why it cannot be one.
    fn settings(c: &VideoEncoderConfig) -> std::result::Result<Settings, String> {
        let request = super::hardware_request(c)?;
        let settings = Settings {
            format: OutputFormat::Av1,
            width: c.coded_dimensions.width,
            height: c.coded_dimensions.height,
            input_format: c.input_format,
            timescale: c.timescale,
            frame_duration: c.frame_duration,
            bits_per_second: request.nominal_bits_per_second,
            quality: Some((request.quality * 100.0).round() as u32),
            keyframe_interval: request.keyframe_interval,
            color_description: None,
        };
        match settings.unsupported_reason() {
            Some(reason) => Err(reason),
            None => Ok(settings),
        }
    }

    /// Whether a hardware AV1 MFT accepts `c`. Microsoft ships no software
    /// AV1 encoder, and the native one is the fallback in any case.
    pub(super) fn capability(c: &VideoEncoderConfig) -> bool {
        settings(c)
            .is_ok_and(|settings| windows_mf_encoder::probe(settings, MftClass::Hardware).is_ok())
    }

    /// Why `Require` cannot be met: a configuration no hardware encoder takes
    /// is invalid, and one it would take on a host without one is unavailable.
    pub(super) fn unavailable(c: &VideoEncoderConfig) -> CodecSupport {
        match settings(c) {
            Err(reason) => CodecSupport::InvalidConfiguration { reason },
            Ok(_) => CodecSupport::HardwareUnavailable,
        }
    }

    pub(super) fn create(c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
        let settings = settings(c).map_err(|reason| Error::new(ErrorKind::InvalidInput, reason))?;
        windows_mf_encoder::create(settings, MftClass::Hardware, limits).map_err(|error| {
            Error::new(
                ErrorKind::Unsupported,
                format!("hardware AV1 encoding is unavailable ({})", error.message()),
            )
        })
    }
}

#[cfg(all(feature = "hardware", target_os = "macos"))]
mod platform {
    use crate::{
        Codec, CodecSupport, Error, ErrorKind, Limits, PixelFormat, Result, VideoEncoder,
        VideoEncoderConfig,
    };
    use zvidlib_hardware::videotoolbox_encoder::{self, Settings};

    /// The VideoToolbox request `c` resolves to, or why it cannot be one.
    fn settings(c: &VideoEncoderConfig) -> std::result::Result<Settings, String> {
        let request = super::hardware_request(c)?;
        if !matches!(c.input_format, PixelFormat::Rgba8 | PixelFormat::Bgra8) {
            return Err("VideoToolbox AV1 encoding requires Rgba8 or Bgra8 input".into());
        }
        if i32::try_from(c.timescale).is_err() {
            return Err("VideoToolbox AV1 encoding requires a timescale below 2^31".into());
        }
        Ok(Settings {
            bits_per_second: request.nominal_bits_per_second,
            quality: Some(request.quality),
            keyframe_interval: request.keyframe_interval,
        })
    }

    pub(super) fn capability(c: &VideoEncoderConfig) -> bool {
        settings(c).is_ok() && videotoolbox_encoder::is_available(Codec::Av1, c.coded_dimensions)
    }

    /// Why `Require` cannot be met: a configuration VideoToolbox cannot take
    /// is invalid, and one it would take on a host without the hardware is
    /// unavailable.
    pub(super) fn unavailable(c: &VideoEncoderConfig) -> CodecSupport {
        match settings(c) {
            Err(reason) => CodecSupport::InvalidConfiguration { reason },
            Ok(_) => CodecSupport::HardwareUnavailable,
        }
    }

    pub(super) fn create(c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
        let settings = settings(c).map_err(|reason| Error::new(ErrorKind::InvalidInput, reason))?;
        if !videotoolbox_encoder::is_available(Codec::Av1, c.coded_dimensions) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "hardware AV1 encoding is unavailable (VideoToolbox has no hardware AV1 \
                 encoder for this size)",
            ));
        }
        videotoolbox_encoder::create(c, limits, settings)
    }
}

#[cfg(not(all(feature = "hardware", any(windows, target_os = "macos"))))]
mod platform {
    use crate::{CodecSupport, Error, ErrorKind, Limits, Result, VideoEncoder, VideoEncoderConfig};

    pub(super) fn capability(_: &VideoEncoderConfig) -> bool {
        false
    }

    pub(super) fn unavailable(_: &VideoEncoderConfig) -> CodecSupport {
        CodecSupport::HardwareUnavailable
    }

    pub(super) fn create(_: &VideoEncoderConfig, _: &Limits) -> Result<Box<dyn VideoEncoder>> {
        Err(Error::new(
            ErrorKind::Unsupported,
            "hardware AV1 encoding is unavailable (no platform encoder exists for this target)",
        ))
    }
}

const CONFIGURATION_ERROR: &str = "the native AV1 encoder's configuration is empty (lossless), a \
     single base_q_idx byte, base_q_idx followed by a nonzero big-endian u16 key frame interval, \
     or those three bytes followed by a bit depth of 8 or 10";

/// The bit depth `configuration` encodes at: 10 for `Yuv420p10` input or when the configuration
/// asks for it, otherwise 8, or why the combination is invalid.
fn bit_depth(
    configuration: &VideoEncoderConfig,
    settings: Settings,
) -> std::result::Result<u32, &'static str> {
    match (configuration.input_format, settings.bit_depth) {
        (PixelFormat::Yuv420p10, None | Some(10)) => Ok(10),
        (PixelFormat::Yuv420p10, Some(_)) => {
            Err("the native AV1 encoder codes Yuv420p10 input as 10-bit only")
        }
        (PixelFormat::Rgba8 | PixelFormat::Bgra8, Some(10)) => {
            if configuration.color_range == ColorRange::Limited {
                Ok(10)
            } else {
                Err("native AV1 10-bit encoding of RGB input requires limited range")
            }
        }
        (_, Some(10)) => Err("native AV1 10-bit encoding requires Yuv420p10, Rgba8 or Bgra8 input"),
        _ => Ok(8),
    }
}

fn invalid_support(reason: &str) -> CodecSupport {
    CodecSupport::InvalidConfiguration {
        reason: reason.into(),
    }
}

const SUPPORT_MESSAGES: CodecSupportMessages = CodecSupportMessages {
    unsupported_codec: "unsupported encoder codec",
    unsupported_profile: "unsupported AV1 encoder profile",
    hardware_unavailable: "hardware AV1 encoding is unavailable on this host",
};

fn validate_limits(dimensions: VideoDimensions, limits: &Limits, bit_depth: u32) -> Result<()> {
    if dimensions.width > limits.max_width || dimensions.height > limits.max_height {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "AV1 dimensions exceed the configured limits",
        ));
    }
    let pixels = u64::from(dimensions.width)
        .checked_mul(u64::from(dimensions.height))
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "AV1 frame size overflow"))?;
    // 10-bit samples take two bytes each, so the working set doubles.
    let bytes_per_pixel = if bit_depth > 8 { 16 } else { 8 };
    let bounded_working_allocation = pixels
        .checked_mul(bytes_per_pixel)
        .and_then(|bytes| bytes.checked_add(64 * 1024))
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "AV1 allocation size overflow"))?;
    if bounded_working_allocation > limits.max_allocation_bytes {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "AV1 frame exceeds the configured allocation limit",
        ));
    }
    Ok(())
}

/// The sequence configuration for a monochrome (`Gray8`) or 4:2:0 color stream of 8- or 10-bit
/// samples. Without a configured color description, monochrome streams leave it unspecified and
/// color streams signal the BT.601 matrix their RGB input is converted with, and with which a
/// decoder converts back; a configured one is signaled as given.
fn stream_configuration(
    color_range: ColorRange,
    level: u8,
    monochrome: bool,
    high_bitdepth: bool,
    color: Option<ColorDescription>,
) -> Av1StillConfig {
    let color = color.unwrap_or(ColorDescription {
        color_primaries: 2,
        transfer_characteristics: 2,
        // MC_BT_601 (SMPTE 170M) for color, MC_UNSPECIFIED for monochrome.
        matrix_coefficients: if monochrome { 2 } else { 6 },
    });
    Av1StillConfig {
        seq_profile: 0,
        seq_level_idx_0: level,
        seq_tier_0: 0,
        high_bitdepth,
        twelve_bit: false,
        monochrome,
        chroma_subsampling_x: 1,
        chroma_subsampling_y: 1,
        chroma_sample_position: 0,
        color_primaries: u16::from(color.color_primaries),
        transfer_characteristics: u16::from(color.transfer_characteristics),
        matrix_coefficients: u16::from(color.matrix_coefficients),
        full_range: color_range == ColorRange::Full,
    }
}

fn sequence_obu(dimensions: VideoDimensions, stream: &Av1StillConfig) -> Vec<u8> {
    let payload = headers::sequence_header_payload(stream, dimensions.width, dimensions.height);
    let mut obu = Vec::new();
    headers::write_obu(&mut obu, 1, &payload);
    obu
}

fn make_av1c(dimensions: VideoDimensions, stream: &Av1StillConfig) -> Result<Vec<u8>> {
    let config_obus = sequence_obu(dimensions, stream);
    let payload_len = 4_usize
        .checked_add(config_obus.len())
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "av1C size overflow"))?;
    let box_len = 8_usize
        .checked_add(payload_len)
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "av1C size overflow"))?;
    let box_len = u32::try_from(box_len)
        .map_err(|_| Error::new(ErrorKind::ResourceLimit, "av1C box is too large"))?;

    let mut output = Vec::with_capacity(box_len as usize);
    output.extend_from_slice(&box_len.to_be_bytes());
    output.extend_from_slice(b"av1C");
    output.push(0x81);
    output.push((stream.seq_profile << 5) | (stream.seq_level_idx_0 & 0x1f));
    output.push(
        (stream.seq_tier_0 << 7)
            | (u8::from(stream.high_bitdepth) << 6)
            | (u8::from(stream.twelve_bit) << 5)
            | (u8::from(stream.monochrome) << 4)
            | (stream.chroma_subsampling_x << 3)
            | (stream.chroma_subsampling_y << 2)
            | (stream.chroma_sample_position & 3),
    );
    output.push(0); // no initial presentation delay
    output.extend_from_slice(&config_obus);
    Ok(output)
}

struct NativeAv1Encoder {
    declared: EncoderConfig,
    format: VideoEncoderFormat,
    color_range: ColorRange,
    frame_duration: u32,
    limits: Limits,
    next_index: u64,
    finished: bool,
    stream: Av1StillConfig,
    /// The frame header's `base_q_idx`; `0` selects the lossless WHT profile.
    base_q_idx: u8,
    /// A key frame every this many frames.
    key_frame_interval: u64,
    /// The previous frame's reconstruction, which the next inter frame predicts from. Kept only
    /// when inter frames are enabled.
    reference: Option<Reference>,
}

/// A reconstructed reference picture at the stream's bit depth.
enum Reference {
    Eight(inter::Picture<u8>),
    Ten(inter::Picture<u16>),
}

impl VideoEncoder for NativeAv1Encoder {
    fn config(&self) -> &EncoderConfig {
        &self.declared
    }

    fn format(&self) -> VideoEncoderFormat {
        self.format
    }

    fn encode<'a>(
        &'a mut self,
        index: FrameIndex,
        frame: FrameSource<'a>,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move { self.encode_frame(index, frame) })
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move {
            self.finished = true;
            Ok(Vec::new())
        })
    }
}

impl NativeAv1Encoder {
    fn encode_frame(
        &mut self,
        index: FrameIndex,
        source: FrameSource<'_>,
    ) -> Result<Vec<EncodedSample>> {
        if self.finished {
            return Err(Error::new(
                ErrorKind::InvalidState,
                "cannot encode AV1 frames after finish",
            ));
        }
        if index.0 != self.next_index {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "AV1 input frame indexes must be zero-based and consecutive",
            ));
        }
        let FrameSource::Cpu(source) = source else {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "the native AV1 backend currently requires CPU frames",
            ));
        };
        let frame = source.frame;
        if frame.dimensions != self.format.dimensions
            || frame.pixel_format != self.format.pixel_format
            || frame.color_range != self.color_range
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "AV1 input frame does not match the configured dimensions, format, and range",
            ));
        }
        let width = usize::try_from(self.format.dimensions.width)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AV1 width overflow"))?;
        let height = usize::try_from(self.format.dimensions.height)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AV1 height overflow"))?;
        let inter_frames = self.key_frame_interval > 1;
        let (data, key) = if self.stream.high_bitdepth {
            let planes = input::source_planes_10(frame, source.orientation)?;
            let reference = match &self.reference {
                Some(Reference::Ten(picture)) => Some(picture),
                _ => None,
            };
            let (data, key, picture) = self.code_frame(index, width, height, &planes, reference)?;
            if inter_frames {
                self.reference = picture.map(Reference::Ten);
            }
            (data, key)
        } else {
            let planes = input::source_planes(frame, source.orientation)?;
            let reference = match &self.reference {
                Some(Reference::Eight(picture)) => Some(picture),
                _ => None,
            };
            let (data, key, picture) = self.code_frame(index, width, height, &planes, reference)?;
            if inter_frames {
                self.reference = picture.map(Reference::Eight);
            }
            (data, key)
        };
        if u64::try_from(data.len()).unwrap_or(u64::MAX) > self.limits.max_allocation_bytes {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "encoded AV1 access unit exceeds the configured allocation limit",
            ));
        }

        let timestamp = i64::try_from(index.0)
            .ok()
            .and_then(|value| value.checked_mul(i64::from(self.frame_duration)))
            .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "AV1 timestamp overflow"))?;
        self.next_index = self
            .next_index
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "AV1 frame index overflow"))?;
        Ok(vec![EncodedSample {
            data,
            dts: timestamp,
            pts: timestamp,
            duration: self.frame_duration,
            is_sync: key,
            dependency: if key {
                SampleDependency::INDEPENDENT
            } else {
                SampleDependency::DEPENDENT
            },
        }])
    }

    /// Codes one frame of `P::BIT_DEPTH`-bit `planes` as a key frame, or as an inter frame
    /// predicting from `reference`, returning its temporal unit, whether it is a key frame, and,
    /// when inter frames are enabled, the reconstruction the next frame predicts from.
    fn code_frame<P: Pixel>(
        &self,
        index: FrameIndex,
        width: usize,
        height: usize,
        planes: &input::SourcePlanes<P>,
        reference: Option<&inter::Picture<P>>,
    ) -> Result<(Vec<u8>, bool, Option<inter::Picture<P>>)> {
        let mi_cols = 2 * ((width + 7) >> 3);
        let mi_rows = 2 * ((height + 7) >> 3);
        let mi_cols = u32::try_from(mi_cols)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AV1 MI width overflow"))?;
        let mi_rows = u32::try_from(mi_rows)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AV1 MI height overflow"))?;
        let order_hint = (index.0 % u64::from(1u32 << headers::ORDER_HINT_BITS)) as u32;
        let inter_frames = self.key_frame_interval > 1;
        let key = index.0 % self.key_frame_interval == 0 || reference.is_none();
        let (data, reconstruction) = if key {
            let sequence = headers::sequence_header_payload(
                &self.stream,
                self.format.dimensions.width,
                self.format.dimensions.height,
            );
            let mut frame_payload = headers::frame_header_payload(
                self.format.dimensions.width,
                self.format.dimensions.height,
                mi_cols,
                mi_rows,
                order_hint,
                self.base_q_idx,
                self.stream.monochrome,
            );
            let mut tile = FrameEncoder::new(&planes.luma, width, height, self.base_q_idx);
            if let Some([u, v]) = &planes.chroma {
                tile = tile.with_chroma(tile::ChromaSource { u, v });
            }
            let (tile_data, reconstruction) = if inter_frames {
                let (tile_data, picture) = tile.encode_with_reconstruction();
                (tile_data, Some(picture))
            } else {
                (tile.encode(), None)
            };
            frame_payload.extend_from_slice(&tile_data);
            (
                headers::assemble_temporal_unit(&sequence, &frame_payload),
                reconstruction,
            )
        } else {
            let reference = reference.expect("an inter frame has a reference");
            let mut frame_payload = headers::inter_frame_header_payload(
                mi_cols,
                mi_rows,
                order_hint,
                self.base_q_idx,
                self.stream.monochrome,
            );
            let mut source: Vec<&[P]> = vec![&planes.luma];
            if let Some([u, v]) = &planes.chroma {
                source.extend([u.as_slice(), v.as_slice()]);
            }
            let (tile_data, picture) =
                inter::InterFrameEncoder::new(source, reference, self.base_q_idx).encode();
            frame_payload.extend_from_slice(&tile_data);
            // An inter temporal unit carries no sequence header: the key frame that starts its
            // group already did, and nothing about the sequence changes in between.
            let mut data = Vec::new();
            headers::write_obu(&mut data, headers::OBU_FRAME, &frame_payload);
            (data, Some(picture))
        };
        Ok((data, key, reconstruction))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuFrameSource, Plane, VideoFrame};
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let mut context = Context::from_waker(Waker::noop());
        let mut future = pin!(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
        }
    }

    pub(super) fn configuration() -> VideoEncoderConfig {
        VideoEncoderConfig {
            codec: Codec::Av1,
            profile: CodecProfile::Av1Main,
            coded_dimensions: VideoDimensions {
                width: 17,
                height: 9,
            },
            input_format: PixelFormat::Gray8,
            color_range: ColorRange::Full,
            hardware: HardwarePreference::Avoid,
            timescale: 30_000,
            frame_duration: 1_001,
            configuration: Vec::new(),
            color_description: None,
        }
    }

    fn frame(value: u8) -> VideoFrame {
        let config = configuration();
        let width = config.coded_dimensions.width as usize;
        let height = config.coded_dimensions.height as usize;
        VideoFrame::new(
            config.coded_dimensions,
            PixelFormat::Gray8,
            ColorRange::Full,
            vec![Plane {
                data: vec![value; width * height],
                stride: width,
            }],
            &Limits::default(),
        )
        .unwrap()
    }

    #[test]
    fn factory_advertises_only_the_implemented_surface() {
        let factory = native_av1_video_encoder_factory();
        assert!(factory.capability(&configuration()).is_supported());

        for color in [
            PixelFormat::Yuv420p8,
            PixelFormat::Rgba8,
            PixelFormat::Bgra8,
        ] {
            let mut color_configuration = configuration();
            color_configuration.input_format = color;
            assert!(factory.capability(&color_configuration).is_supported());
        }

        let mut invalid = configuration();
        invalid.input_format = PixelFormat::Rgb8;
        assert!(matches!(
            factory.capability(&invalid),
            CodecSupport::InvalidConfiguration { .. }
        ));

        // No hardware encoder takes the default, lossless, configuration.
        invalid = configuration();
        invalid.hardware = HardwarePreference::Require;
        assert!(!factory.capability(&invalid).is_supported());
        assert!(factory.create(&invalid, &Limits::default()).is_err());
        invalid.hardware = HardwarePreference::Prefer;
        assert_eq!(
            factory.capability(&invalid),
            CodecSupport::Supported {
                implementation: CodecImplementation::Software
            }
        );
    }

    #[test]
    fn hardware_requests_map_base_q_idx_onto_quality_and_refuse_what_hardware_cannot_take() {
        let quantized = |configuration_bytes: Vec<u8>| VideoEncoderConfig {
            coded_dimensions: VideoDimensions {
                width: 1280,
                height: 720,
            },
            input_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            configuration: configuration_bytes,
            ..configuration()
        };
        let finest = hardware_request(&quantized(vec![1, 0, 30])).unwrap();
        assert_eq!(finest.quality, 1.0);
        assert_eq!(finest.keyframe_interval, 30);
        let coarsest = hardware_request(&quantized(vec![255])).unwrap();
        assert_eq!(coarsest.quality, 0.0);
        assert_eq!(coarsest.keyframe_interval, 1);
        assert!(finest.nominal_bits_per_second > coarsest.nominal_bits_per_second);
        assert!(coarsest.nominal_bits_per_second >= 100_000);

        let refused = |configuration: VideoEncoderConfig| {
            hardware_request(&configuration).expect_err("no hardware encoder takes this")
        };
        assert!(refused(quantized(Vec::new())).contains("losslessly"));
        assert!(refused(quantized(vec![0])).contains("losslessly"));
        assert!(refused(quantized(vec![1, 2])).contains("configuration"));
        assert!(refused(quantized(vec![80, 0, 30, 10])).contains("8-bit"));
        assert_eq!(
            hardware_request(&quantized(vec![80, 0, 30, 8]))
                .map(|request| request.keyframe_interval),
            Ok(30)
        );
        assert!(
            refused(VideoEncoderConfig {
                color_description: Some(ColorDescription::HDR10),
                ..quantized(vec![80])
            })
            .contains("color description")
        );
        assert!(
            refused(VideoEncoderConfig {
                color_range: ColorRange::Full,
                ..quantized(vec![80])
            })
            .contains("limited-range")
        );
        assert!(
            refused(VideoEncoderConfig {
                coded_dimensions: VideoDimensions {
                    width: 15,
                    height: 16,
                },
                ..quantized(vec![80])
            })
            .contains("even")
        );
    }

    #[test]
    fn av1c_matches_the_monochrome_main_sequence_header() {
        let factory = native_av1_video_encoder_factory();
        let encoder = factory
            .create(&configuration(), &Limits::default())
            .unwrap();
        let av1c = &encoder.config().decoder_config;
        assert_eq!(&av1c[4..8], b"av1C");
        assert_eq!(av1c[8], 0x81);
        assert_eq!(av1c[9] >> 5, 0);
        assert_ne!(av1c[10] & 0x10, 0);
        assert_ne!(av1c[10] & 0x0c, 0);
        assert_eq!((av1c[12] >> 3) & 0x0f, 1);
    }

    #[test]
    fn emits_independent_standard_obu_access_units_with_exact_timing() {
        let factory = native_av1_video_encoder_factory();
        let mut encoder = factory
            .create(&configuration(), &Limits::default())
            .unwrap();
        for index in 0..2 {
            let source = frame(80 + index as u8);
            let packets = block_on(encoder.encode(
                FrameIndex(index),
                FrameSource::Cpu(CpuFrameSource {
                    frame: &source,
                    orientation: Orientation::TopLeft,
                }),
            ))
            .unwrap();
            assert_eq!(packets.len(), 1);
            let packet = &packets[0];
            assert_eq!(packet.dts, index as i64 * 1_001);
            assert_eq!(packet.pts, packet.dts);
            assert_eq!(packet.duration, 1_001);
            assert!(packet.is_sync);
            assert_eq!(packet.dependency, SampleDependency::INDEPENDENT);
            assert_eq!((packet.data[0] >> 3) & 0x0f, 1);
            let frame_header = packet
                .data
                .iter()
                .position(|byte| (byte >> 3) & 0x0f == 6)
                .unwrap();
            assert!(frame_header > 0);
        }
    }

    #[test]
    fn enforces_limits_and_consecutive_indexes() {
        let factory = native_av1_video_encoder_factory();
        let limits = Limits {
            max_width: 16,
            ..Limits::default()
        };
        let error = match factory.create(&configuration(), &limits) {
            Ok(_) => panic!("oversized AV1 configuration unexpectedly succeeded"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), ErrorKind::ResourceLimit);

        let mut encoder = factory
            .create(&configuration(), &Limits::default())
            .unwrap();
        let source = frame(10);
        let error = block_on(encoder.encode(
            FrameIndex(1),
            FrameSource::Cpu(CpuFrameSource {
                frame: &source,
                orientation: Orientation::TopLeft,
            }),
        ))
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
}

// Gated off wasm32: every test here round-trips through the in-tree AV1 decoder, whose factory
// is itself native-only.
#[cfg(all(test, not(target_arch = "wasm32")))]
mod nonlossless_tests {
    use super::*;
    use crate::av1_intra::Av1TxType;
    use crate::{
        CancellationToken, CpuFrameSource, EncodedVideoSample, Plane, VideoDecoderConfig,
        VideoDecoderFactory, VideoFrame, native_av1_video_decoder_factory,
    };
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let mut context = Context::from_waker(Waker::noop());
        let mut future = pin!(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
        }
    }

    fn test_pattern(width: u32, height: u32) -> Vec<u8> {
        (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    // A flat left half and a busy right half, so one frame exercises both the
                    // large-transform and the split/small-transform sides of the search.
                    if x < width / 2 {
                        (60 + y / 8) as u8
                    } else {
                        ((x * 7 + y * 29) ^ (x * y)) as u8
                    }
                })
            })
            .collect()
    }

    /// Deterministic 32-bit LCG, so a generated frame is the same on every host and run.
    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    /// Frames whose content statistics differ sharply from [`test_pattern`], which is the single
    /// frame the transform-gain sampling interval was originally calibrated on.
    ///
    /// The point of the set is *variation*, not difficulty: the sampled estimator reuses one
    /// frame's accumulated per-size gain ratio across the blocks it does not probe, so it is
    /// safe exactly while that ratio is stable over a frame. `quadrants` and `scene_edge` are
    /// the frames where it is not - their halves have deliberately unrelated statistics - and
    /// `noise`, `smooth` and `diagonals` pin the stationary extremes on either side of
    /// `test_pattern`.
    fn content_frames(width: u32, height: u32) -> Vec<(&'static str, Vec<u8>)> {
        let pixel = |f: &dyn Fn(u32, u32) -> u8| -> Vec<u8> {
            (0..height)
                .flat_map(|y| (0..width).map(move |x| f(x, y)).collect::<Vec<_>>())
                .collect()
        };
        // Full-range noise: no correlation for any transform to compact, so every size's type
        // gain is near zero and the ratio is measured off very small differences.
        let mut state = 0x1234_5678_u32;
        let noise: Vec<u8> = (0..width * height)
            .map(|_| (lcg(&mut state) >> 24) as u8)
            .collect();
        // Smooth: a slowly varying surface the largest transforms code almost for free.
        let smooth = pixel(&|x, y| (110 + (x * 3 + y * 2) / 5 % 40) as u8);
        // Diagonals: strongly directional edges, which is where the non-DCT types in the set
        // earn their keep and the gain ratio is at its largest.
        let diagonals = pixel(&|x, y| if (x + y) % 12 < 6 { 30 } else { 220 });
        // Quadrants: four unrelated statistics in one frame, so the frame-wide accumulated ratio
        // is never representative of the quadrant a block is in.
        let mut quad_state = 0x9E37_79B9_u32;
        let quadrants: Vec<u8> = (0..height)
            .flat_map(|y| {
                let mut row = Vec::with_capacity(width as usize);
                for x in 0..width {
                    let left = x < width / 2;
                    let top = y < height / 2;
                    row.push(match (top, left) {
                        (true, true) => 128, // flat
                        (true, false) => {
                            if x % 8 < 4 {
                                40
                            } else {
                                200
                            }
                        } // vertical stripes
                        (false, true) => (16 + (x + y) % 224) as u8, // ramp
                        (false, false) => (lcg(&mut quad_state) >> 24) as u8, // noise
                    });
                }
                row
            })
            .collect();
        // Scene edge: a low-contrast textured region meeting a high-frequency synthetic one at a
        // hard horizontal boundary, the case a frame-wide ratio is least able to represent.
        let scene_edge = pixel(&|x, y| {
            if y < height * 3 / 5 {
                (100 + ((x * 5 + y * 3) % 17)) as u8
            } else {
                (((x / 2) ^ (y / 2)) % 2 * 255) as u8
            }
        });
        // Bands: the same two statistics as `scene_edge` alternating every 16 rows, so the
        // content changes many times down the frame rather than once. Added by #308, which
        // needed content changing faster than a per-size accumulation could follow to decide
        // whether the recency weighting still separated from the un-decayed sum.
        let bands = pixel(&|x, y| {
            if (y / 16) % 2 == 0 {
                (100 + ((x * 5 + y * 3) % 17)) as u8
            } else {
                (((x / 2) ^ (y / 2)) % 2 * 255) as u8
            }
        });
        // Mosaic: those two statistics on a 32x32 checkerboard, so the boundaries run in both
        // axes instead of only across rows, which is the other half of what #308 needed - every
        // frame above changes along at most one axis at a time.
        let mosaic = pixel(&|x, y| {
            if ((x / 32) + (y / 32)) % 2 == 0 {
                (100 + ((x * 5 + y * 3) % 17)) as u8
            } else {
                (((x / 2) ^ (y / 2)) % 2 * 255) as u8
            }
        });
        // The three frames above vary the residual *energy* across a boundary, which is the
        // right axis for the sampling interval - its error is a stale cost - and the wrong one
        // for the shrinkage and the recency window. What those two carry across a boundary is
        // the ratio `(dct - best) / dct`, and a boundary between two regions that both happen to
        // have a near-zero type gain does not move it however sharply the energy jumps. That is
        // why `measure_type_gain_trust` and `measure_type_gain_memory_windows` read flat on the
        // whole set above once #299 stopped mispricing the levels a boundary produces, which is
        // what #343 recorded: neither constant was chosen by a measurement of its own any more.
        //
        // The three below put a region the non-DCT types win on next to a region they cannot. A
        // sawtooth ramp and hard diagonal edges both leave a residual with a strong one-sided
        // trend under DC prediction, which is what the `ADST` kernels are for and `DCT` is not,
        // while full-range noise has no trend for any type to exploit and a type gain of nearly
        // zero. The ratio therefore genuinely changes across the boundary, at every quantizer,
        // and `measure_type_gain_separation` is what says so: on `gain_edge` and `gain_bands` the
        // shrinkage moves the frame's penalty by 0.03% to 2.2% at almost every quantizer and both
        // sizes, against the 0.000% every frame above reads at all but two of the twelve.
        let ramp = |x: u32, y: u32| (((x + y) % 32) * 8) as u8;
        let mut gain_state = 0xC0FF_EE01_u32;
        let gain_noise: Vec<u8> = (0..width * height)
            .map(|_| (lcg(&mut gain_state) >> 24) as u8)
            .collect();
        let gain_noise = |x: u32, y: u32| gain_noise[(y * width + x) as usize];
        let edges = |x: u32, y: u32| if (x + y) % 12 < 6 { 30 } else { 220 };
        // One boundary, across rows.
        let gain_edge = pixel(&|x, y| {
            if y < height / 2 {
                ramp(x, y)
            } else {
                gain_noise(x, y)
            }
        });
        // The same two statistics alternating every 16 rows, so the gain changes many times.
        let gain_bands = pixel(&|x, y| {
            if (y / 16) % 2 == 0 {
                ramp(x, y)
            } else {
                gain_noise(x, y)
            }
        });
        // Boundaries in both axes, on a 32x32 checkerboard.
        let gain_mosaic = pixel(&|x, y| {
            if ((x / 32) + (y / 32)) % 2 == 0 {
                edges(x, y)
            } else {
                gain_noise(x, y)
            }
        });
        vec![
            ("noise", noise),
            ("smooth", smooth),
            ("diagonals", diagonals),
            ("quadrants", quadrants),
            ("scene_edge", scene_edge),
            ("bands", bands),
            ("mosaic", mosaic),
            ("gain_edge", gain_edge),
            ("gain_bands", gain_bands),
            ("gain_mosaic", gain_mosaic),
        ]
    }

    fn encode(width: u32, height: u32, qindex: u8, pixels: &[u8]) -> Vec<u8> {
        let limits = Limits::default();
        let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
        let configuration = VideoEncoderConfig {
            coded_dimensions: dimensions,
            configuration: if qindex == 0 {
                Vec::new()
            } else {
                vec![qindex]
            },
            ..super::tests::configuration()
        };
        let factory = native_av1_video_encoder_factory();
        let mut encoder = factory.create(&configuration, &limits).unwrap();
        let frame = VideoFrame::new(
            dimensions,
            PixelFormat::Gray8,
            ColorRange::Full,
            vec![Plane {
                data: pixels.to_vec(),
                stride: width as usize,
            }],
            &limits,
        )
        .unwrap();
        block_on(encoder.encode(
            FrameIndex(0),
            FrameSource::Cpu(CpuFrameSource {
                frame: &frame,
                orientation: Orientation::TopLeft,
            }),
        ))
        .unwrap()
        .remove(0)
        .data
    }

    /// Decodes one access unit with the crate's own AV1 decoder and returns its luma plane.
    /// The decoder emits RGBA and the stream is monochrome with identity matrix coefficients, so
    /// every luma sample is its pixel's R byte.
    fn decode_luma(data: &[u8], width: u32, height: u32) -> Vec<u8> {
        let limits = Limits::default();
        let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
        let encoder = native_av1_video_encoder_factory()
            .create(
                &VideoEncoderConfig {
                    coded_dimensions: dimensions,
                    ..super::tests::configuration()
                },
                &limits,
            )
            .unwrap();
        let mut decoder = native_av1_video_decoder_factory()
            .create(
                &VideoDecoderConfig {
                    codec: Codec::Av1,
                    profile: CodecProfile::Av1Main,
                    coded_dimensions: dimensions,
                    output_format: PixelFormat::Rgba8,
                    color_range: ColorRange::Full,
                    hardware: HardwarePreference::Avoid,
                    configuration: encoder.config().decoder_config.clone(),
                },
                &limits,
            )
            .unwrap();
        let cancellation = CancellationToken::new();
        let mut frames = decoder
            .submit(
                &EncodedVideoSample {
                    presentation_index: FrameIndex(0),
                    random_access: true,
                    data: data.to_vec(),
                },
                &cancellation,
            )
            .unwrap();
        frames.extend(decoder.drain(&cancellation).unwrap());
        assert_eq!(frames.len(), 1);
        let frame = &frames[0].frame;
        let plane = &frame.planes[0];
        (0..height as usize)
            .flat_map(|row| {
                let start = row * plane.stride;
                plane.data[start..start + width as usize * 4]
                    .iter()
                    .step_by(4)
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn psnr(source: &[u8], decoded: &[u8]) -> f64 {
        let sse: f64 = source
            .iter()
            .zip(decoded)
            .map(|(&a, &b)| {
                let error = f64::from(i32::from(a) - i32::from(b));
                error * error
            })
            .sum();
        if sse == 0.0 {
            return f64::INFINITY;
        }
        10.0 * (255.0 * 255.0 * source.len() as f64 / sse).log10()
    }

    /// The `(size, tx_type)` pairs the tile encoder wrote for `pixels`, checked against the
    /// access unit the public encoder produced for the same frame so the trace describes the
    /// stream that actually round-trips rather than a re-encode of it.
    fn traced_transform_blocks(
        width: u32,
        height: u32,
        qindex: u8,
        pixels: &[u8],
        access_unit: &[u8],
    ) -> Vec<(usize, Av1TxType)> {
        let (tile, emitted) =
            tile::FrameEncoder::new(pixels, width as usize, height as usize, qindex)
                .encode_with_trace();
        assert!(
            access_unit.ends_with(&tile),
            "the traced tile is not the tile the encoder emitted"
        );
        emitted
    }

    /// Every `(size, tx_type)` combination the encoder is able to write, derived from the same
    /// §5.11.47 set derivation the encoder and [`crate::av1_intra_decoder`] both use, under the
    /// `reduced_tx_set = 1` the frame header signals. `TX_64X64` has no forward kernel, so the
    /// sizes stop at 32.
    fn emittable() -> std::collections::BTreeSet<(usize, String)> {
        [4_usize, 8, 16, 32]
            .into_iter()
            .flat_map(|size| {
                let set = crate::av1_cdf::get_tx_set(size, false, true);
                crate::av1_cdf::tx_type_inverse_set(set)
                    .iter()
                    .filter_map(move |&(_, tx_type)| Some((size, format!("{:?}", tx_type?))))
            })
            .collect()
    }

    /// Every later block predicts from the encoder's own reconstruction, so that reconstruction
    /// has to be exactly what a decoder rebuilds from the same access unit, or the error a single
    /// block makes spreads to its neighbors. Busy, high-energy content is where a transform that
    /// is merely close to the specification's gives itself away (issue #738), so this sweeps
    /// `test_pattern`'s busy half and every content frame across several quantizers and asserts
    /// the encoder's reconstruction equals the native decoder's output sample for sample.
    #[test]
    fn the_reconstruction_is_what_the_decoder_rebuilds() {
        for (width, height) in [(96_u32, 64_u32), (160, 96)] {
            let mut frames = content_frames(width, height);
            frames.push(("test_pattern", test_pattern(width, height)));
            for (name, pixels) in &frames {
                for qindex in [20_u8, 60, 120, 200, 255] {
                    let access_unit = encode(width, height, qindex, pixels);
                    let report =
                        tile::FrameEncoder::new(pixels, width as usize, height as usize, qindex)
                            .encode_with_report();
                    assert!(
                        access_unit.ends_with(&report.tile),
                        "{name} {width}x{height} q{qindex}: the reported tile is not the one \
                         the encoder emitted"
                    );
                    let decoded = decode_luma(&access_unit, width, height);
                    let reconstruction: Vec<u8> = (0..height as usize)
                        .flat_map(|row| {
                            report.reconstruction[row * report.coded_width..][..width as usize]
                                .to_vec()
                        })
                        .collect();
                    let mismatches = reconstruction
                        .iter()
                        .zip(&decoded)
                        .filter(|(a, b)| a != b)
                        .count();
                    assert_eq!(
                        mismatches, 0,
                        "{name} {width}x{height} q{qindex}: {mismatches} reconstructed samples \
                         differ from the decoder's output"
                    );
                }
            }
        }
    }

    /// Encodes one 4:2:0 frame from tightly packed Y, U and V planes and returns its access unit.
    fn encode_color(width: u32, height: u32, qindex: u8, planes: &[Vec<u8>; 3]) -> Vec<u8> {
        let limits = Limits::default();
        let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
        let configuration = VideoEncoderConfig {
            coded_dimensions: dimensions,
            input_format: PixelFormat::Yuv420p8,
            configuration: vec![qindex],
            ..super::tests::configuration()
        };
        let mut encoder = native_av1_video_encoder_factory()
            .create(&configuration, &limits)
            .unwrap();
        let strides = [
            width as usize,
            width.div_ceil(2) as usize,
            width.div_ceil(2) as usize,
        ];
        let frame = VideoFrame::new(
            dimensions,
            PixelFormat::Yuv420p8,
            ColorRange::Full,
            planes
                .iter()
                .zip(strides)
                .map(|(data, stride)| Plane {
                    data: data.clone(),
                    stride,
                })
                .collect(),
            &limits,
        )
        .unwrap();
        block_on(encoder.encode(
            FrameIndex(0),
            FrameSource::Cpu(CpuFrameSource {
                frame: &frame,
                orientation: Orientation::TopLeft,
            }),
        ))
        .unwrap()
        .remove(0)
        .data
    }

    /// Decodes one access unit through ffmpeg's libdav1d into raw `pix_fmt` frames, or `None`
    /// when this host's ffmpeg has no libdav1d decoder.
    #[cfg(not(target_arch = "wasm32"))]
    fn dav1d(access_unit: &[u8], width: u32, height: u32, pix_fmt: &str) -> Option<Vec<u8>> {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let decoders = Command::new("ffmpeg")
            .args(["-hide_banner", "-decoders"])
            .output()
            .ok()?;
        if !String::from_utf8_lossy(&decoders.stdout)
            .split_whitespace()
            .any(|word| word == "libdav1d")
        {
            return None;
        }
        // A one-frame IVF file.
        let mut ivf = Vec::new();
        ivf.extend_from_slice(b"DKIF");
        ivf.extend_from_slice(&0_u16.to_le_bytes());
        ivf.extend_from_slice(&32_u16.to_le_bytes());
        ivf.extend_from_slice(b"AV01");
        ivf.extend_from_slice(&(width as u16).to_le_bytes());
        ivf.extend_from_slice(&(height as u16).to_le_bytes());
        ivf.extend_from_slice(&30_u32.to_le_bytes());
        ivf.extend_from_slice(&1_u32.to_le_bytes());
        ivf.extend_from_slice(&1_u32.to_le_bytes());
        ivf.extend_from_slice(&0_u32.to_le_bytes());
        ivf.extend_from_slice(&(access_unit.len() as u32).to_le_bytes());
        ivf.extend_from_slice(&0_u64.to_le_bytes());
        ivf.extend_from_slice(access_unit);
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-c:v", "libdav1d", "-f", "ivf", "-i", "-"])
            .args(["-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(&ivf).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success() && output.stderr.is_empty(),
            "dav1d could not decode the stream: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Some(output.stdout)
    }

    /// The first `width x height` samples of a plane stored `stride` samples wide.
    fn crop(plane: &[u8], stride: usize, width: usize, height: usize) -> Vec<u8> {
        (0..height)
            .flat_map(|row| plane[row * stride..][..width].to_vec())
            .collect()
    }

    /// The encoder's reconstruction must also be exactly what libdav1d rebuilds, for monochrome
    /// and 4:2:0 color streams alike, so the chroma transform blocks are covered as well as the
    /// luma ones (issue #738). Skips itself where ffmpeg has no libdav1d decoder.
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn the_reconstruction_is_what_dav1d_rebuilds() {
        for (width, height) in [(96_u32, 64_u32), (160, 96)] {
            let (w, h) = (width as usize, height as usize);
            let (chroma_w, chroma_h) = (w.div_ceil(2), h.div_ceil(2));
            let mut frames = content_frames(width, height);
            frames.push(("test_pattern", test_pattern(width, height)));
            // Chroma planes with their own high-energy content: two other frames of the set,
            // subsampled.
            let subsample = |plane: &[u8]| -> Vec<u8> {
                (0..chroma_h)
                    .flat_map(|y| (0..chroma_w).map(move |x| plane[2 * y * w + 2 * x]))
                    .collect()
            };
            for (index, (name, luma)) in frames.iter().enumerate() {
                let u = subsample(&frames[(index + 1) % frames.len()].1);
                let v = subsample(&frames[(index + 3) % frames.len()].1);
                for qindex in [20_u8, 120, 255] {
                    let context = format!("{name} {width}x{height} q{qindex}");
                    let access_unit = encode(width, height, qindex, luma);
                    let report = tile::FrameEncoder::new(luma, w, h, qindex).encode_with_report();
                    assert!(access_unit.ends_with(&report.tile), "{context}");
                    let Some(decoded) = dav1d(&access_unit, width, height, "gray") else {
                        eprintln!("skipping the dav1d decode because ffmpeg has no libdav1d");
                        return;
                    };
                    assert!(
                        decoded == crop(&report.reconstruction, report.coded_width, w, h),
                        "{context}: monochrome reconstruction differs from dav1d's output"
                    );

                    let planes = [luma.clone(), u.clone(), v.clone()];
                    let access_unit = encode_color(width, height, qindex, &planes);
                    let report = tile::FrameEncoder::new(luma, w, h, qindex)
                        .with_chroma(tile::ChromaSource { u: &u, v: &v })
                        .encode_with_report();
                    assert!(access_unit.ends_with(&report.tile), "{context} color");
                    let decoded = dav1d(&access_unit, width, height, "yuv420p").unwrap();
                    let chroma = report.chroma_reconstruction.as_ref().unwrap();
                    let chroma_stride = report.coded_width / 2;
                    let expected = [
                        crop(&report.reconstruction, report.coded_width, w, h),
                        crop(&chroma[0], chroma_stride, chroma_w, chroma_h),
                        crop(&chroma[1], chroma_stride, chroma_w, chroma_h),
                    ];
                    let (y_plane, rest) = decoded.split_at(w * h);
                    let (u_plane, v_plane) = rest.split_at(chroma_w * chroma_h);
                    for (plane, (got, want)) in ["Y", "U", "V"]
                        .into_iter()
                        .zip([y_plane, u_plane, v_plane].into_iter().zip(&expected))
                    {
                        assert!(
                            got == want.as_slice(),
                            "{context}: color {plane} reconstruction differs from dav1d's output"
                        );
                    }
                }
            }
        }
    }

    /// The 10-bit encoder's own reconstruction, of key frames and of the inter frames that
    /// predict from it, is exactly what libdav1d rebuilds from the stream, so a 10-bit encode
    /// never drifts from a conforming decoder's. Skips itself where ffmpeg has no libdav1d.
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn the_10_bit_reconstruction_is_what_dav1d_rebuilds() {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let has_dav1d = Command::new("ffmpeg")
            .args(["-hide_banner", "-decoders"])
            .output()
            .is_ok_and(|output| {
                String::from_utf8_lossy(&output.stdout)
                    .split_whitespace()
                    .any(|word| word == "libdav1d")
            });
        if !has_dav1d {
            eprintln!("skipping the dav1d decode because ffmpeg has no libdav1d");
            return;
        }
        let (width, height) = (72_u32, 40_u32);
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        // A 10-bit frame from the 8-bit test content: the pattern shifted up two bits, with
        // fine detail in the low bits, panning by `index` samples.
        let content = test_pattern(width, height);
        let plane = |pw: usize, ph: usize, index: usize, seed: usize| -> Vec<u16> {
            (0..ph)
                .flat_map(|y| {
                    let content = &content;
                    (0..pw).map(move |x| {
                        let source = content[(y * h / ph) * w + ((x + index) % pw) * w / pw];
                        (u16::from(source) << 2) | (((x + 2 * y + seed + index) % 4) as u16)
                    })
                })
                .collect()
        };
        let frames: Vec<[Vec<u16>; 3]> = (0..3)
            .map(|index| {
                [
                    plane(w, h, index, 0),
                    plane(cw, ch, index, 1),
                    plane(cw, ch, index, 2),
                ]
            })
            .collect();
        for qindex in [20_u8, 120, 255] {
            let limits = Limits::default();
            let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
            let configuration = VideoEncoderConfig {
                coded_dimensions: dimensions,
                input_format: PixelFormat::Yuv420p10,
                configuration: vec![qindex, 0, 3],
                ..super::tests::configuration()
            };
            let mut encoder = native_av1_video_encoder_factory()
                .create(&configuration, &limits)
                .unwrap();
            let mut units = Vec::new();
            for planes in &frames {
                let words = |samples: &[u16]| -> Vec<u8> {
                    samples
                        .iter()
                        .flat_map(|sample| sample.to_le_bytes())
                        .collect()
                };
                let frame = VideoFrame::new(
                    dimensions,
                    PixelFormat::Yuv420p10,
                    configuration.color_range,
                    vec![
                        Plane {
                            data: words(&planes[0]),
                            stride: w * 2,
                        },
                        Plane {
                            data: words(&planes[1]),
                            stride: cw * 2,
                        },
                        Plane {
                            data: words(&planes[2]),
                            stride: cw * 2,
                        },
                    ],
                    &limits,
                )
                .unwrap();
                units.push(
                    block_on(encoder.encode(
                        FrameIndex(units.len() as u64),
                        FrameSource::Cpu(CpuFrameSource {
                            frame: &frame,
                            orientation: Orientation::TopLeft,
                        }),
                    ))
                    .unwrap()
                    .remove(0)
                    .data,
                );
            }

            // The same frames through the tile coders directly, keeping each reconstruction.
            let mut reconstructions: Vec<inter::Picture<u16>> = Vec::new();
            for (index, planes) in frames.iter().enumerate() {
                let (tile, picture) = match reconstructions.last() {
                    None => tile::FrameEncoder::new(&planes[0], w, h, qindex)
                        .with_chroma(tile::ChromaSource {
                            u: &planes[1],
                            v: &planes[2],
                        })
                        .encode_with_reconstruction(),
                    Some(reference) => inter::InterFrameEncoder::new(
                        vec![&planes[0], &planes[1], &planes[2]],
                        reference,
                        qindex,
                    )
                    .encode(),
                };
                assert!(units[index].ends_with(&tile), "q{qindex} frame {index}");
                reconstructions.push(picture);
            }

            let mut ivf = Vec::new();
            ivf.extend_from_slice(b"DKIF");
            ivf.extend_from_slice(&0_u16.to_le_bytes());
            ivf.extend_from_slice(&32_u16.to_le_bytes());
            ivf.extend_from_slice(b"AV01");
            ivf.extend_from_slice(&(width as u16).to_le_bytes());
            ivf.extend_from_slice(&(height as u16).to_le_bytes());
            ivf.extend_from_slice(&30_u32.to_le_bytes());
            ivf.extend_from_slice(&1_u32.to_le_bytes());
            ivf.extend_from_slice(&(units.len() as u32).to_le_bytes());
            ivf.extend_from_slice(&0_u32.to_le_bytes());
            for (index, unit) in units.iter().enumerate() {
                ivf.extend_from_slice(&(unit.len() as u32).to_le_bytes());
                ivf.extend_from_slice(&(index as u64).to_le_bytes());
                ivf.extend_from_slice(unit);
            }
            let mut child = Command::new("ffmpeg")
                .args(["-v", "error", "-c:v", "libdav1d", "-f", "ivf", "-i", "-"])
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p10le", "pipe:1"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            child.stdin.take().unwrap().write_all(&ivf).unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(output.status.success() && output.stderr.is_empty());
            let decoded: Vec<u16> = output
                .stdout
                .chunks_exact(2)
                .map(|word| u16::from_le_bytes([word[0], word[1]]))
                .collect();
            let frame_samples = w * h + 2 * cw * ch;
            assert_eq!(decoded.len(), frame_samples * frames.len());
            for (index, (decoded, picture)) in decoded
                .chunks_exact(frame_samples)
                .zip(&reconstructions)
                .enumerate()
            {
                let expected: Vec<u16> = picture.planes.concat();
                assert!(
                    decoded == expected.as_slice(),
                    "q{qindex} frame {index}: the 10-bit reconstruction differs from dav1d's"
                );
            }
        }
    }

    /// The quantizers the determinism tests sweep. The same six the round-trip bound uses, so
    /// the reproducibility assertions cover exactly the operating points that test measures.
    const DETERMINISM_QINDEXES: [u8; 6] = [1, 8, 32, 80, 160, 200];

    /// FNV-1a over an access unit, so a divergence is reported as one digest rather than as a
    /// diff of several thousand bytes.
    fn digest(data: &[u8]) -> u64 {
        data.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    /// Everything one encode of `pixels` at `qindex` decides, as one comparable value: the
    /// access unit bytes, and the `(size, tx_type)` trace of both the shipped search and the
    /// exhaustive one it stands in for. The traces are where the transform-type divergence was
    /// observed, and the bytes are where a divergence anywhere else in the encoder would show up.
    #[derive(PartialEq, Eq)]
    struct EncodeFingerprint {
        access_unit: Vec<u8>,
        shipped: Vec<(usize, Av1TxType)>,
        exhaustive: Vec<(usize, Av1TxType)>,
    }

    fn encode_fingerprint(width: u32, height: u32, qindex: u8, pixels: &[u8]) -> EncodeFingerprint {
        let access_unit = encode(width, height, qindex, pixels);
        let shipped = traced_transform_blocks(width, height, qindex, pixels, &access_unit);
        let exhaustive = tile::FrameEncoder::new(pixels, width as usize, height as usize, qindex)
            .without_search_shortcuts()
            .encode_with_report()
            .trace;
        EncodeFingerprint {
            access_unit,
            shipped,
            exhaustive,
        }
    }

    /// An encoder has to produce one bitstream for one input, and the rate-distortion search that
    /// picks each block's transform size and type is decided by sums of squared errors that a
    /// single-coefficient difference can reorder. Every one of those coefficients comes from
    /// [`transform::forward_transform`] or [`crate::av1_intra::inverse_transform`], both of which
    /// dispatch on the host's instruction set, so "the vector kernels are bit-exact with scalar"
    /// is what makes the encoder reproducible - and until now nothing asserted it end to end.
    ///
    /// The crate-wide [`crate::simd`] override makes every instruction set the host offers
    /// runnable in one process, so this pins each in turn and asserts the whole encode is
    /// identical. It covers the dispatch as well as the kernels: an instruction set that fell
    /// back to a different path, or a size the vector driver declined on one host and not
    /// another, would show up here too.
    #[test]
    fn one_frame_encodes_identically_under_every_instruction_set() {
        let _guard = crate::simd::test_lock();
        let (width, height) = (96_u32, 80_u32);
        let pixels = test_pattern(width, height);
        for qindex in DETERMINISM_QINDEXES {
            let mut reference: Option<(crate::simd::SimdIsa, EncodeFingerprint)> = None;
            for isa in crate::simd::available() {
                crate::simd::set_override(Some(isa));
                assert_eq!(
                    crate::simd::active(),
                    isa,
                    "the override should pin {isa:?}"
                );
                let fingerprint = encode_fingerprint(width, height, qindex, &pixels);
                match &reference {
                    None => reference = Some((isa, fingerprint)),
                    Some((first, expected)) => {
                        assert!(
                            fingerprint.access_unit == expected.access_unit,
                            "qindex {qindex}: {isa:?} encoded {} bytes (digest {:016x}) against \
                             {first:?}'s {} bytes (digest {:016x})",
                            fingerprint.access_unit.len(),
                            digest(&fingerprint.access_unit),
                            expected.access_unit.len(),
                            digest(&expected.access_unit)
                        );
                        assert_eq!(
                            fingerprint.shipped, expected.shipped,
                            "qindex {qindex}: the shipped search picked different transform \
                             blocks under {isa:?} than under {first:?}"
                        );
                        assert_eq!(
                            fingerprint.exhaustive, expected.exhaustive,
                            "qindex {qindex}: the exhaustive search picked different transform \
                             blocks under {isa:?} than under {first:?}"
                        );
                    }
                }
            }
            crate::simd::set_override(None);
        }
    }

    /// The digests [`a_fixed_frame_encodes_to_the_same_bytes_on_every_host`] pins, one per entry
    /// of [`DETERMINISM_QINDEXES`], for the 96x80 [`test_pattern`] frame.
    ///
    /// These are constants of the format, not of the machine that produced them: regenerate them
    /// only alongside a deliberate change to what the encoder emits, never to make a host pass.
    const FIXED_FRAME_DIGESTS: [(usize, u64); 6] = [
        (6210, 0x976f_491c_0a90_707b),
        (5020, 0xc730_5549_fcc6_8d70),
        (3496, 0x92d9_e521_b949_9237),
        (2565, 0x4667_dff7_5618_9f74),
        (1525, 0x1c0e_8ad2_d34a_21c9),
        (1019, 0x3952_81e5_cc14_7e52),
    ];

    /// [`one_frame_encodes_identically_under_every_instruction_set`] can only compare the
    /// instruction sets *one* host offers, and the divergence this pair of tests exists for was
    /// between hosts: the same commit and the same frame selected `IDTX` on one machine and not
    /// on three CI runners. A per-host loop cannot see that. A committed digest can, because
    /// every runner has to reproduce the same bytes.
    ///
    /// This is the assertion that makes "reproducible bitstream" a property of the encoder rather
    /// than of the machine it was built on.
    #[test]
    fn a_fixed_frame_encodes_to_the_same_bytes_on_every_host() {
        let (width, height) = (96_u32, 80_u32);
        let pixels = test_pattern(width, height);
        for (qindex, (length, expected)) in
            DETERMINISM_QINDEXES.into_iter().zip(FIXED_FRAME_DIGESTS)
        {
            let data = encode(width, height, qindex, &pixels);
            assert_eq!(
                (data.len(), digest(&data)),
                (length, expected),
                "qindex {qindex} encoded to {} bytes with digest {:016x}, which is not what this \
                 frame encodes to on other hosts",
                data.len(),
                digest(&data)
            );
        }
    }

    #[test]
    fn non_lossless_frames_round_trip_within_a_distortion_bound() {
        let (width, height) = (96_u32, 80_u32);
        let pixels = test_pattern(width, height);
        let mut covered = std::collections::BTreeSet::new();
        let mut previous: Option<(f64, usize)> = None;
        // Measured floors with margin: the point is that a coarser quantizer keeps costing fewer
        // bits and reconstructing worse, never that a particular decibel is hit exactly.
        for (qindex, floor) in [
            (1_u8, 48.0),
            (8, 46.0),
            (32, 40.0),
            (80, 33.0),
            (160, 23.0),
            (200, 17.0),
        ] {
            let data = encode(width, height, qindex, &pixels);
            let decoded = decode_luma(&data, width, height);
            assert_eq!(decoded.len(), pixels.len());
            let measured = psnr(&pixels, &decoded);
            assert!(
                measured >= floor,
                "qindex {qindex} reconstructed at {measured:.2} dB, below the {floor} dB bound"
            );
            if let Some((previous_psnr, previous_bytes)) = previous {
                assert!(
                    measured < previous_psnr && data.len() < previous_bytes,
                    "qindex {qindex} ({measured:.2} dB, {} bytes) did not trade quality for size \
                     against the finer quantizer before it ({previous_psnr:.2} dB, \
                     {previous_bytes} bytes)",
                    data.len()
                );
            }
            previous = Some((measured, data.len()));
            covered.extend(
                traced_transform_blocks(width, height, qindex, &pixels, &data)
                    .into_iter()
                    .map(|(size, tx_type)| (size, format!("{tx_type:?}"))),
            );
        }
        // Which *pair* the rate-distortion search picks is a property of the test pattern, not of
        // the encoder, so the assertion is that nothing outside the signalable set is ever
        // written and that every size and every type the set names is exercised by some block.
        let emittable = emittable();
        assert!(
            covered.is_subset(&emittable),
            "the encoder wrote a transform the decoder cannot read back: {:?}",
            &covered - &emittable
        );
        let sizes = |set: &std::collections::BTreeSet<(usize, String)>| {
            set.iter()
                .map(|(size, _)| *size)
                .collect::<std::collections::BTreeSet<_>>()
        };
        let types = |set: &std::collections::BTreeSet<(usize, String)>| {
            set.iter()
                .map(|(_, tx_type)| tx_type.clone())
                .collect::<std::collections::BTreeSet<_>>()
        };
        // Every size the decoder can read back is selected by the shipped search on this
        // pattern, including `TX_4X4`: the size trials correct for what the transform-type
        // search is worth at each size (see `tile.rs`), so the smallest size keeps the advantage
        // its sixteen-chances-to-one type search gives it. Which *type* each block ends up with
        // is still not asserted here - the DCT-only ranking leaves the wins that decide IDTX
        // close enough together that they can fall either way - so type coverage runs against
        // the exhaustive search the shortcut stands in for, and the shipped one keeps the
        // assertion that it writes nothing outside the set.
        assert_eq!(
            sizes(&covered),
            sizes(&emittable),
            "the shipped search did not select every signalable transform size"
        );
        let exhaustively_covered: std::collections::BTreeSet<(usize, String)> =
            [1_u8, 8, 32, 80, 160, 200]
                .into_iter()
                .flat_map(|qindex| {
                    tile::FrameEncoder::new(&pixels, width as usize, height as usize, qindex)
                        .without_search_shortcuts()
                        .encode_with_report()
                        .trace
                        .into_iter()
                        .map(|(size, tx_type)| (size, format!("{tx_type:?}")))
                })
                .collect();
        assert_eq!(sizes(&exhaustively_covered), sizes(&emittable));
        assert_eq!(types(&exhaustively_covered), types(&emittable));
    }

    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_sampling_intervals() {
        // Both sizes the interval is judged at: 192x160, where the trade is measured, and 128x96,
        // where the per-frame penalties
        // `the_type_gain_per_frame_penalties_are_pinned_at_the_shipped_sampling_interval` pins
        // are read off.
        for (width, height) in [(192_usize, 160_usize), (128, 96)] {
            measure_type_gain_sampling_intervals_at(width, height);
        }
    }

    fn measure_type_gain_sampling_intervals_at(width: usize, height: usize) {
        let mut frames = content_frames(width as u32, height as u32);
        frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
        let quality = |report: &tile::SearchReport, pixels: &[u8]| {
            let reconstruction: Vec<u8> = (0..height)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..width].to_vec())
                .collect();
            psnr(pixels, &reconstruction)
        };
        let sse = |report: &tile::SearchReport, pixels: &[u8]| -> i64 {
            (0..height)
                .flat_map(|row| {
                    report.reconstruction[row * report.coded_width..][..width]
                        .iter()
                        .enumerate()
                        .map(move |(column, &value)| (row * width + column, value))
                })
                .map(|(index, value)| {
                    let error = i64::from(i32::from(pixels[index]) - i32::from(value));
                    error * error
                })
                .sum()
        };
        println!("size,{width}x{height}");
        println!(
            "frame,qindex,interval,fast_psnr,exhaustive_psnr,fast_bytes,exh_bytes,candidates,lambda,fast_rd,exh_rd"
        );
        for (name, pixels) in &frames {
            for qindex in [1_u8, 8, 32, 80, 160, 200] {
                let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                let lambda = (ac * ac / 256).max(1);
                let exhaustive = tile::FrameEncoder::new(pixels, width, height, qindex)
                    .without_search_shortcuts()
                    .encode_with_report();
                let exh_psnr = quality(&exhaustive, pixels);
                let exh_rd = sse(&exhaustive, pixels) + lambda * exhaustive.tile.len() as i64 * 8;
                for interval in [1_usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64] {
                    let fast = tile::FrameEncoder::new(pixels, width, height, qindex)
                        .with_type_gain_interval(interval)
                        .encode_with_report();
                    let fast_rd = sse(&fast, pixels) + lambda * fast.tile.len() as i64 * 8;
                    println!(
                        "{name},{qindex},{interval},{:.4},{exh_psnr:.4},{},{},{},{lambda},{fast_rd},{exh_rd}",
                        quality(&fast, pixels),
                        fast.tile.len(),
                        exhaustive.tile.len(),
                        fast.candidates_evaluated,
                    );
                }
            }
        }
    }

    /// Where the probed and the emitted transform-block key sets diverge, which is what any reuse
    /// of a size trial's probe on the emitting pass could ever have covered.
    ///
    /// A probe's result is only readable by the emitting pass when it was measured under the exact
    /// `(position, size, prediction)` that pass later reaches. This classifies every probe of the
    /// 640x352 frame at `base_q_idx` 32 and 160 against the blocks that pass wrote - reachable, a
    /// losing size trial (the position is emitted at another size), a losing partition candidate
    /// (the position is emitted at this size against another prediction), or a position that is
    /// not the start of an emitted block at all - and prints what bounds the overlap from the
    /// emitting side: `reusable_emitted`, the blocks that pass searches over more than one
    /// candidate at all. That column is what closed #291: 44 of 1,870 emitted blocks at
    /// `base_q_idx` 32 and 0 of 220 at 160, because the zero-block shortcut decides 1,716 of them
    /// and every 32x32 block's derived set names a single type. The removed reuse reached 21 of
    /// those 44, and covering all of them would have saved 220 of the frame's 18,957
    /// transform-type candidate evaluations - 1.2%, against 0% at 160.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_probe_reuse_coverage() {
        let (width, height) = (640_usize, 352_usize);
        let pixels = test_pattern(width as u32, height as u32);
        println!(
            "qindex,emitted_blocks,zero_skipped,reusable_emitted,emitted_coding_blocks,probing_size_searches,probes,distinct_probes,reachable,losing_size,losing_partition,unemitted_position,emitted_sizes"
        );
        for qindex in [32_u8, 160] {
            let report =
                tile::FrameEncoder::new(&pixels, width, height, qindex).encode_with_report();
            let distinct: std::collections::BTreeSet<_> =
                report.probe_keys.iter().copied().collect();
            let (mut reachable, mut losing_size, mut losing_partition, mut unemitted) =
                (0, 0, 0, 0);
            for &(x, y, size, prediction) in &distinct {
                match report.emitted_blocks.get(&(x, y)) {
                    None => unemitted += 1,
                    Some(&(emitted_size, _)) if emitted_size != size => losing_size += 1,
                    Some(&(_, emitted_prediction)) if emitted_prediction != prediction => {
                        losing_partition += 1
                    }
                    Some(_) => reachable += 1,
                }
            }
            let mut sizes: std::collections::BTreeMap<usize, usize> =
                std::collections::BTreeMap::new();
            for &(size, _) in report.emitted_blocks.values() {
                *sizes.entry(size).or_default() += 1;
            }
            let sizes: Vec<String> = sizes
                .iter()
                .map(|(size, count)| format!("{size}x{size}:{count}"))
                .collect();
            println!(
                "{qindex},{},{},{},{},{},{},{},{},{losing_size},{losing_partition},{unemitted},{}",
                report.emitted_blocks.len(),
                report.zero_skipped_emitted,
                report.reusable_emitted,
                report.emitted_coding_blocks,
                report.probing_size_searches,
                report.probe_keys.len(),
                distinct.len(),
                reachable,
                sizes.join(" "),
            );
        }
    }

    /// Why `TX_4X4` coverage depends on the sampling interval's *phase* against the block raster
    /// and not only on its rate, and what the guarantee that would remove it costs (#323).
    ///
    /// The first table is the mechanism. `TYPE_GAIN_SAMPLE_INTERVAL` counts *coding blocks*, and
    /// which transform sizes a size search can reach is a property of the coding block's width -
    /// `read_tx_size` signals a depth off `Max_Tx_Size_Rect`, so only a 16x16 or smaller block
    /// trials `TX_4X4` at all. The natural reading of the issue is that some strides never land on
    /// one of those, and that is not what happens: 30 of the 96x80 pattern's 37 size searches can
    /// reach `TX_4X4` and every stride from 1 to 16 probes at least one of them, so the per-size
    /// accumulator is never empty at any interval. What the strides differ on is *which* blocks
    /// they sample, and that is what decides the size, because a trial that probed is corrected by
    /// its own measurement at full strength while a trial that did not is corrected by the
    /// remembered ratio shrunk to [`tile::TYPE_GAIN_TRUST`] sixteenths - eight times weaker, and
    /// the sixteen-fold extrapolation `TX_4X4` needs does not survive the shrinkage. So `TX_4X4`
    /// is selectable exactly at coding blocks whose own size search probed. On this frame there
    /// are precisely two such blocks, at MI positions `(0, 12)` and `(16, 12)`; the second table
    /// prints every position that chose the size together with whether that search probed, and it
    /// is `true` in every row at every interval. Whether a stride keeps the size is therefore the
    /// question of whether those two search indices are multiples of it - 1 and 2 reach both, 4
    /// and 8 reach `(0, 12)`, and 3, 5, 6, 7 and 9 upwards reach neither. Sharing a factor with a
    /// trials-per-coding-block count has nothing to do with it.
    ///
    /// The third table prices the guarantee. Probing every size search that can reach the smallest
    /// transform - `with_forced_smallest_size_probes`, the cheapest rule that makes the size
    /// selectable independently of the stride - does restore it at every interval from 1 to 16, at
    /// 28-70% more transform-type candidate evaluations and about 10% more encode time. It also
    /// *loses* rate-distortion: +12.4% on `smooth` at 640x352 and `base_q_idx` 8, +10.0% at
    /// 192x160, +5.0% on `bands`, +1.7% on `scene_edge`, because the un-shrunk own-probe
    /// correction overshoots towards the smaller size - the same effect
    /// `measure_type_gain_sampling_intervals` already records as the sampled estimator costing
    /// *less* than the unsampled one. Paying a third more search to reconstruct worse is not a
    /// guarantee worth having, so nothing ships it, and what pins the size instead is
    /// `the_smallest_transform_is_selected_at_every_sampling_interval` over twelve frames rather
    /// than the one this aliasing shows up on.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_phase_aliasing() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let quantizers = [1_u8, 8, 32, 80, 160, 200];

        println!("interval,searches,reachable_4,probed_4,reachable_8,probed_8,selects_tx4x4_at");
        for interval in 1_usize..=16 {
            let report = tile::FrameEncoder::new(&pixels, width, height, 32)
                .with_type_gain_interval(interval)
                .encode_with_report();
            let count = |smallest: usize| {
                let reachable = report
                    .size_search_probes
                    .iter()
                    .filter(|&&(size, _)| size <= smallest)
                    .count();
                let probed = report
                    .size_search_probes
                    .iter()
                    .filter(|&&(size, probing)| size <= smallest && probing)
                    .count();
                (reachable, probed)
            };
            let (reachable4, probed4) = count(4);
            let (reachable8, probed8) = count(8);
            let selecting: Vec<u8> = quantizers
                .into_iter()
                .filter(|&qindex| {
                    tile::FrameEncoder::new(&pixels, width, height, qindex)
                        .with_type_gain_interval(interval)
                        .encode_with_report()
                        .trace
                        .iter()
                        .any(|&(size, _)| size == 4)
                })
                .collect();
            println!(
                "{interval},{},{reachable4},{probed4},{reachable8},{probed8},{selecting:?}",
                report.size_search_probes.len()
            );
        }

        println!("interval,qindex,positions_choosing_tx4x4_and_whether_that_search_probed");
        for interval in 1_usize..=16 {
            for qindex in quantizers {
                let report = tile::FrameEncoder::new(&pixels, width, height, qindex)
                    .with_type_gain_interval(interval)
                    .encode_with_report();
                // `size_choices` and `size_search_probes` are both pushed once per size search,
                // in search order, so the two zip position by position.
                let chose: Vec<(usize, usize, bool)> = report
                    .size_choices
                    .iter()
                    .zip(report.size_search_probes.iter())
                    .filter(|((_, _, _, chosen), _)| *chosen == 4)
                    .map(|((r, c, _, _), (_, probing))| (*r, *c, *probing))
                    .collect();
                if !chose.is_empty() {
                    println!("{interval},{qindex},{chose:?}");
                }
            }
        }

        println!("size,frame,qindex,candidates,forced_candidates,cost_percent,forced_selects_4");
        for (width, height) in [(128_usize, 96_usize), (192, 160), (640, 352)] {
            let mut frames = content_frames(width as u32, height as u32);
            frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
            for (name, pixels) in &frames {
                for qindex in [8_u8, 32, 160] {
                    let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                    let lambda = (ac * ac / 256).max(1);
                    let run = |forced: bool| {
                        let encoder = tile::FrameEncoder::new(pixels, width, height, qindex);
                        let encoder = if forced {
                            encoder.with_forced_smallest_size_probes()
                        } else {
                            encoder
                        };
                        let report = encoder.encode_with_report();
                        let cost = sse_against(&report, pixels, width, height)
                            + lambda * report.tile.len() as i64 * 8;
                        let selects = report.trace.iter().any(|&(size, _)| size == 4);
                        (report.candidates_evaluated, cost, selects)
                    };
                    let sampled = run(false);
                    let forced = run(true);
                    println!(
                        "{width}x{height},{name},{qindex},{},{},{:+.3},{}",
                        sampled.0,
                        forced.0,
                        (forced.1 as f64 / sampled.1 as f64 - 1.0) * 100.0,
                        forced.2
                    );
                }
            }
        }
    }

    /// How far the smallest transform and the per-frame rate-distortion ceilings survive past the
    /// `16` the coverage assertions stop at (#329).
    ///
    /// `the_smallest_transform_is_selected_at_every_sampling_interval` holds `TX_4X4` across nine
    /// frame-and-size pairs at every interval from `2` to `16`, and it passes at `16` precisely
    /// because it is phase-independent - so it does not, on its own, say where the interval's
    /// upper bound is. This carries both of the properties that could set one past that stop:
    /// the coverage sweep out to `64`, and the per-frame penalty
    /// `the_type_gain_per_frame_penalties_are_pinned_at_the_shipped_sampling_interval` pins at the
    /// shipped value, over the same intervals. Whichever fails first is the bound. This is also
    /// where those pinned values are re-measured from if the interval ever moves.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_intervals_past_sixteen() {
        let quantizers = [1_u8, 8, 32, 80, 160, 200];
        let coverage_intervals: Vec<usize> = (2..=64).collect();
        let intervals = [
            2_usize, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24, 32, 48, 64,
        ];

        println!("size,frame,interval,selects_tx4x4,candidates");
        for (width, height) in [(96_usize, 80_usize), (128, 96), (192, 160), (640, 352)] {
            for (name, pixels) in content_frames(width as u32, height as u32) {
                // The same nine pairs the coverage assertion runs, so the two columns compare.
                let covered = match name {
                    "smooth" => true,
                    "bands" => width < 640,
                    "quadrants" => (97..640).contains(&width),
                    _ => false,
                };
                if !covered {
                    continue;
                }
                for &interval in &coverage_intervals {
                    let selected = quantizers.into_iter().any(|qindex| {
                        tile::FrameEncoder::new(&pixels, width, height, qindex)
                            .with_type_gain_interval(interval)
                            .encode_with_report()
                            .trace
                            .iter()
                            .any(|&(size, _)| size == 4)
                    });
                    let candidates = tile::FrameEncoder::new(&pixels, width, height, 32)
                        .with_type_gain_interval(interval)
                        .encode_with_report()
                        .candidates_evaluated;
                    println!("{width}x{height},{name},{interval},{selected},{candidates}");
                }
            }
        }

        println!("size,frame,qindex,interval,penalty_percent");
        for (width, height) in [(128_usize, 96_usize), (192, 160)] {
            let mut frames = content_frames(width as u32, height as u32);
            frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
            for (name, pixels) in &frames {
                for qindex in quantizers {
                    let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                    let lambda = (ac * ac / 256).max(1);
                    let cost = |interval: usize| {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .with_type_gain_interval(interval)
                            .encode_with_report();
                        sse_against(&report, pixels, width, height)
                            + lambda * report.tile.len() as i64 * 8
                    };
                    let unsampled = cost(1);
                    for interval in intervals {
                        let penalty = cost(interval) as f64 / unsampled as f64 * 100.0 - 100.0;
                        println!("{width}x{height},{name},{qindex},{interval},{penalty:+.3}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_sampling_cost() {
        use std::time::Instant;
        let (width, height) = (192_usize, 160_usize);
        let mut frames = content_frames(width as u32, height as u32);
        frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
        let intervals = [1_usize, 2, 4, 8, 16];
        let mut best = std::collections::BTreeMap::new();
        let mut candidates = std::collections::BTreeMap::new();
        let mut exhaustive_candidates = 0_u64;
        let mut exhaustive_best = f64::MAX;
        // Interleaved rounds with the minimum taken per arm: a single pass would attribute this
        // host's own load to whichever arm happened to run under it.
        for _ in 0..5 {
            for interval in intervals {
                let start = Instant::now();
                let mut total = 0_u64;
                for (_, pixels) in &frames {
                    for qindex in [1_u8, 8, 32, 80, 160, 200] {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .with_type_gain_interval(interval)
                            .encode_with_report();
                        total += report.candidates_evaluated;
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                let slot = best.entry(interval).or_insert(f64::MAX);
                *slot = slot.min(elapsed);
                candidates.insert(interval, total);
            }
            let start = Instant::now();
            let mut total = 0_u64;
            for (_, pixels) in &frames {
                for qindex in [1_u8, 8, 32, 80, 160, 200] {
                    let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                        .without_search_shortcuts()
                        .encode_with_report();
                    total += report.candidates_evaluated;
                }
            }
            exhaustive_best = exhaustive_best.min(start.elapsed().as_secs_f64());
            exhaustive_candidates = total;
        }
        println!("interval,seconds,candidates");
        for interval in intervals {
            println!(
                "{interval},{:.4},{}",
                best[&interval], candidates[&interval]
            );
        }
        println!("exhaustive,{exhaustive_best:.4},{exhaustive_candidates}");
    }

    /// Summed squared error of a report's reconstruction against the source frame, over the
    /// visible `width x height` region rather than the coded one.
    fn sse_against(report: &tile::SearchReport, pixels: &[u8], width: usize, height: usize) -> i64 {
        (0..height)
            .flat_map(|row| {
                report.reconstruction[row * report.coded_width..][..width]
                    .iter()
                    .enumerate()
                    .map(move |(column, &value)| (row * width + column, value))
            })
            .map(|(index, value)| {
                let error = i64::from(i32::from(pixels[index]) - i32::from(value));
                error * error
            })
            .sum()
    }

    /// The per-frame penalty ceilings
    /// `the_type_gain_per_frame_penalties_are_pinned_at_the_shipped_sampling_interval` asserts
    /// and `measure_type_gain_memory_against_trust` sweeps against, so the two cannot drift.
    ///
    /// Measured at the shipped constants with margin, not derived from the frames' content; see
    /// that test for what a failure means and where these are re-measured from.
    fn type_gain_ceilings() -> std::collections::BTreeMap<&'static str, f64> {
        std::collections::BTreeMap::from([
            ("noise", 1.0),
            ("smooth", 1.0),
            ("diagonals", 1.0),
            ("quadrants", 1.0),
            ("scene_edge", 1.0),
            ("bands", 1.0),
            ("mosaic", 1.5),
            ("gain_edge", 1.0),
            ("gain_bands", 1.75),
            ("gain_mosaic", 1.0),
            ("test_pattern", 1.0),
        ])
    }

    /// One cell of a calibration sweep: the knobs whose values it varies.
    #[derive(Clone, Copy)]
    struct GainArm {
        probe_trust: i64,
        trust: i64,
        memory: usize,
        unified: bool,
    }

    impl GainArm {
        fn apply<'a>(self, encoder: tile::FrameEncoder<'a>) -> tile::FrameEncoder<'a> {
            let encoder = encoder
                .with_type_gain_probe_trust(self.probe_trust)
                .with_type_gain_trust(self.trust)
                .with_type_gain_memory(self.memory);
            if self.unified {
                encoder.with_unified_type_gain()
            } else {
                encoder
            }
        }

        /// The shipped calibration, which is what a sweep varies one knob of at a time.
        fn shipped() -> Self {
            Self {
                probe_trust: tile::TYPE_GAIN_PROBE_TRUST,
                trust: tile::TYPE_GAIN_TRUST,
                memory: tile::TYPE_GAIN_MEMORY,
                unified: false,
            }
        }
    }

    /// One size of the tuning set: its dimensions and the frames measured at them.
    type TuningFrames = (usize, usize, Vec<(&'static str, Vec<u8>)>);

    /// The frames a calibration sweep runs on, at both sizes: [`content_frames`] - which since
    /// #343 carries the three `gain_*` frames that separate the type gain - and the encoder's own
    /// `test_pattern`.
    fn tuning_set() -> Vec<TuningFrames> {
        [(128_usize, 96_usize), (192, 160)]
            .into_iter()
            .map(|(width, height)| {
                let mut frames = content_frames(width as u32, height as u32);
                frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
                (width, height, frames)
            })
            .collect()
    }

    /// The cost of the same estimator probing *every* size search, which is what a sampled arm's
    /// penalty is measured against and does not itself depend on any of the constants.
    fn unsampled_costs(
        sets: &[TuningFrames],
    ) -> std::collections::BTreeMap<(usize, &'static str, u8), i64> {
        let mut costs = std::collections::BTreeMap::new();
        for (width, height, frames) in sets {
            for (name, pixels) in frames {
                for qindex in DETERMINISM_QINDEXES {
                    let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                    let lambda = (ac * ac / 256).max(1);
                    let report = tile::FrameEncoder::new(pixels, *width, *height, qindex)
                        .with_type_gain_interval(1)
                        .encode_with_report();
                    let cost = sse_against(&report, pixels, *width, *height)
                        + lambda * report.tile.len() as i64 * 8;
                    costs.insert((*width, *name, qindex), cost);
                }
            }
        }
        costs
    }

    /// The worst frame's and the mean penalty an arm costs over [`tuning_set`], against the
    /// unsampled estimator.
    fn tuning_set_penalty(
        sets: &[TuningFrames],
        unsampled: &std::collections::BTreeMap<(usize, &'static str, u8), i64>,
        arm: GainArm,
    ) -> (f64, String, f64) {
        let mut worst = f64::NEG_INFINITY;
        let mut worst_name = String::new();
        let (mut total, mut count) = (0.0, 0.0);
        for (width, height, frames) in sets {
            for (name, pixels) in frames {
                for qindex in DETERMINISM_QINDEXES {
                    let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                    let lambda = (ac * ac / 256).max(1);
                    let report = arm
                        .apply(tile::FrameEncoder::new(pixels, *width, *height, qindex))
                        .with_type_gain_interval(tile::TYPE_GAIN_SAMPLE_INTERVAL)
                        .encode_with_report();
                    let cost = sse_against(&report, pixels, *width, *height)
                        + lambda * report.tile.len() as i64 * 8;
                    let penalty =
                        cost as f64 / unsampled[&(*width, *name, qindex)] as f64 * 100.0 - 100.0;
                    if penalty > worst {
                        worst = penalty;
                        worst_name = format!("{name}@{width}x{height}q{qindex}");
                    }
                    total += penalty;
                    count += 1.0;
                }
            }
        }
        (worst, worst_name, total / count)
    }

    /// The worst reconstruction an arm gives against the exhaustive search on the 96x80
    /// `test_pattern`, which is what
    /// `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` holds at 0.05 dB.
    fn bound_delta(arm: GainArm) -> f64 {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let quality = |report: &tile::SearchReport| {
            let reconstruction: Vec<u8> = (0..height)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..width].to_vec())
                .collect();
            psnr(&pixels, &reconstruction)
        };
        let mut worst = f64::INFINITY;
        for qindex in DETERMINISM_QINDEXES {
            let exhaustive = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .without_search_shortcuts()
                .encode_with_report();
            let fast = arm.apply(tile::FrameEncoder::new(&pixels, width, height, qindex));
            worst = worst.min(quality(&fast.encode_with_report()) - quality(&exhaustive));
        }
        worst
    }

    /// How far a trial's *own* probe measurement should be believed, which is where
    /// [`tile::TYPE_GAIN_PROBE_TRUST`] comes from.
    ///
    /// A trial that probed used to be corrected by the ratio it measured in full - not because
    /// anything measured that it should be, but because the ratio was the trial's own. That was
    /// the last unmeasured assumption in the correction, and it is the one that decides the
    /// distortion bound: `measure_dct_only_ranking_error` shows an estimator probing *every* size
    /// search, where every trial is corrected in full and no ratio is ever remembered,
    /// reconstructing 0.344 dB *below* the exhaustive search at `qindex` 1, against the sampled
    /// estimator's +0.023 dB.
    ///
    /// This sweeps that shrinkage against the one on a remembered correction, over the whole
    /// [`tuning_set`], and it is what chose `14`. At the shipped shrinkage of `8` the worst frame
    /// falls from +1.99% at the un-shrunk `16` to +1.67% at `14` and `15` and back to +1.86% at
    /// `13`, the mean improves from -0.085% to -0.145%, and the 0.05 dB bound holds over the
    /// whole `13..=16` by `trust` `8..=10` region rather than at the single cell #343 recorded.
    /// Below `13` the bound goes with it: `12` misses at 0.117 dB and `8` at 0.117 dB.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_probe_trust() {
        let sets = tuning_set();
        let unsampled = unsampled_costs(&sets);
        println!("probe_trust,trust,worst_penalty,worst_frame,mean_penalty,bound_delta");
        for probe_trust in 0_i64..=16 {
            for trust in [0_i64, 2, 4, 6, 8, 10, 12, 16] {
                let arm = GainArm {
                    probe_trust,
                    trust,
                    ..GainArm::shipped()
                };
                let (worst, worst_name, mean) = tuning_set_penalty(&sets, &unsampled, arm);
                let delta = bound_delta(arm);
                println!("{probe_trust},{trust},{worst:+.3},{worst_name},{mean:+.3},{delta:+.3}");
            }
        }
    }

    /// The shrinkage and the recency window swept together on the set that separates them.
    ///
    /// `measure_type_gain_memory_against_trust` sweeps the same grid against the two assertions
    /// the pair has to satisfy together, which is a search for a cell that passes rather than a
    /// measurement of the pair. This is the measurement: over the whole [`tuning_set`] it reports
    /// what each cell costs against the same estimator probing every size search - the worst
    /// frame and the mean - beside the 96x80 distortion delta.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_calibration() {
        let sets = tuning_set();
        let unsampled = unsampled_costs(&sets);
        println!("memory,trust,worst_penalty,worst_frame,mean_penalty,bound_delta");
        for memory in [1_usize, 2, 3, 4, 6, 8, 16, usize::MAX] {
            for trust in [0_i64, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16] {
                let arm = GainArm {
                    trust,
                    memory,
                    ..GainArm::shipped()
                };
                let (worst, worst_name, mean) = tuning_set_penalty(&sets, &unsampled, arm);
                let delta = bound_delta(arm);
                let window = if memory == usize::MAX {
                    "frame".to_string()
                } else {
                    memory.to_string()
                };
                println!("{window},{trust},{worst:+.3},{worst_name},{mean:+.3},{delta:+.3}");
            }
        }
    }

    /// What the probing asymmetry is worth, measured rather than assumed.
    ///
    /// A trial that probed is corrected by the ratio it measured on its own blocks; every other
    /// trial is corrected by a remembered one, shrunk further. Two adjacent coding blocks are
    /// therefore ranked by corrections of different strengths, and which of them the stride
    /// sampled decides which sizes stay selectable - the phase dependence #323 recorded, and the
    /// obvious suspect for the single passing cell #343 found. `with_unified_type_gain` removes
    /// the asymmetry: every trial reads the accumulator, which a probing trial has already
    /// contributed to, and one shrinkage applies to all of them.
    ///
    /// It is decisively worse, which is why the asymmetry stays. Unified, the worst frame of the
    /// tuning set costs between +6.4% and +37.9% at every window and shrinkage, against +1.2% to
    /// +1.8% for the shipped arrangement, and the distortion bound is missed at 0.203 dB almost
    /// everywhere. A ratio a trial measured on its own blocks is a genuinely better estimator
    /// than one carried from elsewhere in the frame, which is the policy
    /// [`tile::TYPE_GAIN_TRUST`] states; this is the measurement of it.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_unified_type_gain() {
        let sets = tuning_set();
        let unsampled = unsampled_costs(&sets);
        println!("unified,memory,trust,worst_penalty,worst_frame,mean_penalty,bound_delta");
        for unified in [false, true] {
            for memory in [1_usize, 2, 4, usize::MAX] {
                for trust in [0_i64, 2, 4, 6, 8, 10, 12, 14, 16] {
                    let arm = GainArm {
                        trust,
                        memory,
                        unified,
                        ..GainArm::shipped()
                    };
                    let (worst, worst_name, mean) = tuning_set_penalty(&sets, &unsampled, arm);
                    let delta = bound_delta(arm);
                    let window = if memory == usize::MAX {
                        "frame".to_string()
                    } else {
                        memory.to_string()
                    };
                    println!(
                        "{unified},{window},{trust},{worst:+.3},{worst_name},{mean:+.3},{delta:+.3}"
                    );
                }
            }
        }
    }

    /// Whether the distortion bound is reachable over a range of shrinkages rather than at one
    /// point, as a function of how many blocks a probe measures.
    ///
    /// The obvious reading of a single passing cell is an estimator with one sample in it:
    /// [`tile::TYPE_GAIN_PROBES`] is `1`, so a trial's ratio is measured on one block and
    /// extrapolated over all of them, and at `qindex` 1 - where nothing quantizes to zero and
    /// every block is coded - that one block decides the ranking. This sweeps the probe count
    /// against the shrinkage and prints, per cell, the 96x80 distortion delta, the `qindex` 1
    /// delta that drives it, and the candidate reduction the shortcuts have to keep.
    ///
    /// That reading is wrong, and this is what says so. Measuring the ratio on *more* blocks
    /// makes `qindex` 1 monotonically worse - `1` probe reaches +0.023 dB, `2` and `3` sit at
    /// -0.344 dB at every shrinkage, `4` and `6` at -0.418 and -0.460 dB - while the candidate
    /// reduction falls from 4.26x through 4.11x to 3.57x, under the 4x
    /// `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` requires. A better
    /// estimate of the ratio produces a worse size ranking, so what the error at `qindex` 1
    /// measures is not the sampling.
    ///
    /// It is not the extrapolation either, which is how #349 read it.
    /// `measure_type_gain_models` sweeps this same probe count against every shape the credit
    /// could have and finds the shape moves nothing: what a sharper probe removes is an
    /// *over*-credit, and the over-credit is the whole of what the correction is worth. See
    /// [`tile::GainModel`] and `the_type_gain_credit_is_a_magnitude_rather_than_a_shape`. That is
    /// why the shrinkages are what hold the bound, and why they are biases rather than a sharper
    /// estimator.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_probes_against_trust() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let quality = |report: &tile::SearchReport| {
            let reconstruction: Vec<u8> = (0..height)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..width].to_vec())
                .collect();
            psnr(&pixels, &reconstruction)
        };
        let mut exhaustive = std::collections::BTreeMap::new();
        for qindex in DETERMINISM_QINDEXES {
            let report = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .without_search_shortcuts()
                .encode_with_report();
            exhaustive.insert(qindex, (quality(&report), report.candidates_evaluated));
        }
        println!("probes,trust,worst_delta,worst_qindex,qindex_1_delta,worst_reduction");
        for probes in [1_usize, 2, 3, 4, 6, 8] {
            for trust in 0_i64..=16 {
                let mut worst = f64::INFINITY;
                let mut worst_qindex = 0_u8;
                let mut first = 0.0;
                let mut worst_reduction = f64::INFINITY;
                for qindex in DETERMINISM_QINDEXES {
                    let report = tile::FrameEncoder::new(&pixels, width, height, qindex)
                        .with_type_gain_probes(probes)
                        .with_type_gain_trust(trust)
                        .encode_with_report();
                    let delta = quality(&report) - exhaustive[&qindex].0;
                    if qindex == 1 {
                        first = delta;
                    }
                    if delta < worst {
                        worst = delta;
                        worst_qindex = qindex;
                    }
                    worst_reduction = worst_reduction
                        .min(exhaustive[&qindex].1 as f64 / report.candidates_evaluated as f64);
                }
                println!(
                    "{probes},{trust},{worst:+.3},{worst_qindex},{first:+.3},{worst_reduction:.2}"
                );
            }
        }
    }

    /// Whether the credit's *shape* is what makes a sharper probe rank worse.
    ///
    /// `measure_type_gain_probes_against_trust` reads a reconstruction that falls monotonically
    /// below the exhaustive search as the probe count rises. This crosses that probe count with
    /// every extrapolation the correction could use - the shipped
    /// [`tile::GainModel::Linear`], the per-block ratio, and the per-block ratio damped by a
    /// credit saturating in the trial's block count at every saturation from one block to
    /// sixty-four - and prints, per cell, the `qindex` 1 delta the sweep turns on, the worst
    /// delta over [`DETERMINISM_QINDEXES`], and the candidate reduction the shortcuts have to
    /// keep.
    ///
    /// A model is only a model while `p < b`. `Linear` and `PerBlock` both collapse to the
    /// measurement itself once a trial's probe count covers all of its blocks, so raising the
    /// probe count makes a four-block trial exact while a sixty-four-block trial is still
    /// extrapolated - it moves the sizes against each other rather than sharpening one estimate,
    /// which is the monotonicity failure. `Saturating` credits `e(b) = b * s / (b + s - 1)`
    /// blocks whether or not the probe covered them, so the probe count changes only how well
    /// the per-block gain is measured.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_models() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let quality = |report: &tile::SearchReport| {
            let reconstruction: Vec<u8> = (0..height)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..width].to_vec())
                .collect();
            psnr(&pixels, &reconstruction)
        };
        let mut exhaustive = std::collections::BTreeMap::new();
        for qindex in DETERMINISM_QINDEXES {
            let report = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .without_search_shortcuts()
                .encode_with_report();
            exhaustive.insert(qindex, (quality(&report), report.candidates_evaluated));
        }
        let mut arms: Vec<(String, tile::GainModel, usize, i64)> = vec![
            ("linear".to_string(), tile::GainModel::Linear, 1, 16),
            ("per_block".to_string(), tile::GainModel::PerBlock, 1, 16),
        ];
        for saturation in [1_usize, 2, 4, 8, 16, 32, 64] {
            arms.push((
                format!("saturating_{saturation}"),
                tile::GainModel::Saturating,
                saturation,
                16,
            ));
        }
        for amplification in [16_i64, 20, 24, 32, 48, 64, 96, 128, 192, 256] {
            arms.push((
                format!("amplified_{amplification}"),
                tile::GainModel::Amplified,
                1,
                amplification,
            ));
        }
        println!("model,probes,qindex_1_delta,worst_delta,worst_qindex,worst_reduction");
        for (name, model, saturation, amplification) in &arms {
            for probes in [1_usize, 2, 3, 4, 6, 8, 16, 64] {
                let mut worst = f64::INFINITY;
                let mut worst_qindex = 0_u8;
                let mut first = 0.0;
                let mut worst_reduction = f64::INFINITY;
                for qindex in DETERMINISM_QINDEXES {
                    let report = tile::FrameEncoder::new(&pixels, width, height, qindex)
                        .with_type_gain_model(*model)
                        .with_type_gain_saturation(*saturation)
                        .with_type_gain_amplification(*amplification)
                        .with_type_gain_probes(probes)
                        .encode_with_report();
                    let delta = quality(&report) - exhaustive[&qindex].0;
                    if qindex == 1 {
                        first = delta;
                    }
                    if delta < worst {
                        worst = delta;
                        worst_qindex = qindex;
                    }
                    worst_reduction = worst_reduction
                        .min(exhaustive[&qindex].1 as f64 / report.candidates_evaluated as f64);
                }
                println!(
                    "{name},{probes},{first:+.3},{worst:+.3},{worst_qindex},{worst_reduction:.2}"
                );
            }
        }
    }

    /// The transform-gain credit is a magnitude, fixed from opposite sides by the distortion
    /// bound and the candidate bound, and its *shape* is not what the residual at `base_q_idx` 1
    /// measures.
    ///
    /// #349 read the residual as the extrapolation: the credit grows linearly in a trial's
    /// searched cost, so it over-credits the size with the most blocks to extrapolate over, and
    /// `measure_type_gain_probes_against_trust` shows a sharper probe ranking monotonically
    /// worse - which is what a model error looks like. `measure_type_gain_models` builds all
    /// three replacements that reading asks for and this asserts what they measure, so the next
    /// change to the shape has to move these numbers rather than restate the reading.
    ///
    /// The four assertions are the four corners of the result:
    ///
    /// - A credit that does not depend on how much of the trial was probed
    ///   ([`tile::GainModel::Saturating`] at one block) is *flat* in the probe count - the
    ///   monotonicity #349 asks for, satisfied exactly - and it sits at the bare DCT-only
    ///   ranking's reconstruction, so it satisfies it by crediting nothing.
    /// - Counting the gain per block rather than per unit of searched cost
    ///   ([`tile::GainModel::PerBlock`]) does not move `base_q_idx` 1 at any probe count. The
    ///   cost weighting is not the axis the error lives on.
    /// - The shipped credit is worth about a fifth of a decibel at `base_q_idx` 1 over crediting
    ///   nothing, and it is worth it because a one-block sample of a trial's gain is larger than
    ///   the trial's own mean. That is the over-credit, and it is what a sharper probe removes.
    /// - Stating that over-credit explicitly instead of sampling it into existence
    ///   ([`tile::GainModel::Amplified`], where the probe count only sharpens the per-block gain)
    ///   does restore `base_q_idx` 1 with every block of every trial probed - and takes the
    ///   candidate reduction to under half of the 4x
    ///   `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` requires.
    ///
    /// So the ranking wants more credit at `base_q_idx` 1 and the candidate bound wants less, the
    /// shipped configuration is where the two meet, and the shape of the extrapolation has no
    /// freedom left in it. That is consistent with what #356 measured the correction to be: a
    /// scalar credit against a cost taken in contexts the emitting pass will not have, whose only
    /// useful degree of freedom is how much of it to believe.
    #[test]
    fn the_type_gain_credit_is_a_magnitude_rather_than_a_shape() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let quality = |report: &tile::SearchReport| {
            let reconstruction: Vec<u8> = (0..height)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..width].to_vec())
                .collect();
            psnr(&pixels, &reconstruction)
        };
        let mut exhaustive = std::collections::BTreeMap::new();
        for qindex in DETERMINISM_QINDEXES {
            let report = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .without_search_shortcuts()
                .encode_with_report();
            exhaustive.insert(qindex, (quality(&report), report.candidates_evaluated));
        }
        // The `base_q_idx` 1 delta against the exhaustive search, and the worst candidate
        // reduction over every quantizer, for one arm of the model sweep.
        let arm = |model: tile::GainModel, saturation: usize, amplification: i64, probes: usize| {
            let mut first = 0.0;
            let mut worst_reduction = f64::INFINITY;
            for qindex in DETERMINISM_QINDEXES {
                let report = tile::FrameEncoder::new(&pixels, width, height, qindex)
                    .with_type_gain_model(model)
                    .with_type_gain_saturation(saturation)
                    .with_type_gain_amplification(amplification)
                    .with_type_gain_probes(probes)
                    .encode_with_report();
                if qindex == 1 {
                    first = quality(&report) - exhaustive[&qindex].0;
                }
                worst_reduction = worst_reduction
                    .min(exhaustive[&qindex].1 as f64 / report.candidates_evaluated as f64);
            }
            (first, worst_reduction)
        };
        let probe_counts = [1_usize, 2, 3, 4, 6, 8, 16, 64];

        // The DCT-only ranking, which is what every credit is measured against.
        let uncorrected = quality(
            &tile::FrameEncoder::new(&pixels, width, height, 1)
                .without_type_gain_correction()
                .encode_with_report(),
        ) - exhaustive[&1].0;

        // A credit that saturates at one block does not depend on how much of the trial was
        // probed, so a larger probe count only sharpens the per-block gain it credits - and it
        // reconstructs where crediting nothing does.
        let flat = probe_counts.map(|probes| arm(tile::GainModel::Saturating, 1, 16, probes).0);
        for (probes, delta) in probe_counts.iter().zip(flat.iter()) {
            assert!(
                *delta >= flat[0] - 0.001,
                "a probe-count-independent credit is flat in the probe count, \
                 but {probes} probes reads {delta:+.3} dB against {:+.3} dB at one",
                flat[0],
            );
            assert!(
                (*delta - uncorrected).abs() < 0.01,
                "and it credits nothing: {probes} probes reads {delta:+.3} dB against the \
                 DCT-only ranking's {uncorrected:+.3} dB",
            );
        }

        // Counting the gain per block rather than per unit of searched cost changes nothing at
        // any probe count, so the cost weighting is not what the residual measures.
        for probes in probe_counts {
            let linear = arm(tile::GainModel::Linear, 1, 16, probes).0;
            let per_block = arm(tile::GainModel::PerBlock, 1, 16, probes).0;
            assert!(
                (linear - per_block).abs() < 0.01,
                "a per-block credit reads {per_block:+.3} dB at {probes} probes against the \
                 per-cost credit's {linear:+.3} dB",
            );
        }

        // What the shipped credit is worth, and that a sharper probe removes it: the one-block
        // sample over-credits, and the over-credit is the whole of the correction's value.
        let (shipped, shipped_reduction) = arm(tile::GainModel::Linear, 1, 16, 1);
        assert!(
            shipped - uncorrected > 0.2,
            "the shipped credit reads {shipped:+.3} dB against the DCT-only ranking's \
             {uncorrected:+.3} dB",
        );
        assert!(
            shipped_reduction >= 4.0,
            "and keeps the candidate reduction at {shipped_reduction:.2}x",
        );
        let sharper = arm(tile::GainModel::Linear, 1, 16, 2).0;
        assert!(
            sharper < shipped - 0.2,
            "a two-block sample of the same ratio reads {sharper:+.3} dB against the one-block \
             sample's {shipped:+.3} dB",
        );

        // Stating the over-credit instead of sampling it into existence restores `base_q_idx` 1
        // with every block probed, and cannot be afforded.
        let (amplified, amplified_reduction) = arm(tile::GainModel::Amplified, 1, 48, 64);
        assert!(
            amplified >= shipped - 0.001,
            "an explicit over-credit with every block probed reads {amplified:+.3} dB against \
             the shipped {shipped:+.3} dB",
        );
        assert!(
            amplified_reduction < 4.0,
            "but keeps only {amplified_reduction:.2}x of the exhaustive search's candidates, \
             against the 4x the bound requires",
        );
    }

    /// Where the DCT-only ranking's own error at `qindex` 1 comes from.
    ///
    /// The calibration constants cannot remove it and this is the measurement that says so: it
    /// prints, per quantizer on the 96x80 `test_pattern` the distortion bound is asserted on, the
    /// reconstruction of every arm the shortcut has - the shipped one, the same estimator probing
    /// every size search, the un-shrunk and fully-shrunk corrections, and forcing a probe at
    /// every search that can reach the smallest size - each against the exhaustive search,
    /// together with how many coding blocks chose a different transform size from the exhaustive
    /// search's.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_dct_only_ranking_error() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let quality = |report: &tile::SearchReport| {
            let reconstruction: Vec<u8> = (0..height)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..width].to_vec())
                .collect();
            psnr(&pixels, &reconstruction)
        };
        println!("qindex,arm,d_psnr,size_choices_differing,size_choices");
        for qindex in DETERMINISM_QINDEXES {
            let exhaustive = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .without_search_shortcuts()
                .encode_with_report();
            let reference = quality(&exhaustive);
            let arms: Vec<(&str, tile::SearchReport)> = vec![
                (
                    "shipped",
                    tile::FrameEncoder::new(&pixels, width, height, qindex).encode_with_report(),
                ),
                (
                    "probe_every_search",
                    tile::FrameEncoder::new(&pixels, width, height, qindex)
                        .with_type_gain_interval(1)
                        .encode_with_report(),
                ),
                (
                    "trust_16",
                    tile::FrameEncoder::new(&pixels, width, height, qindex)
                        .with_type_gain_trust(16)
                        .encode_with_report(),
                ),
                (
                    "trust_0",
                    tile::FrameEncoder::new(&pixels, width, height, qindex)
                        .with_type_gain_trust(0)
                        .encode_with_report(),
                ),
                (
                    "probe_trust_16",
                    tile::FrameEncoder::new(&pixels, width, height, qindex)
                        .with_type_gain_probe_trust(16)
                        .encode_with_report(),
                ),
                (
                    "forced_smallest_probes",
                    tile::FrameEncoder::new(&pixels, width, height, qindex)
                        .with_forced_smallest_size_probes()
                        .encode_with_report(),
                ),
            ];
            for (name, report) in &arms {
                let differing = report
                    .size_choices
                    .iter()
                    .zip(exhaustive.size_choices.iter())
                    .filter(|(fast, exh)| fast.3 != exh.3)
                    .count();
                println!(
                    "{qindex},{name},{:+.4},{differing},{}",
                    quality(report) - reference,
                    report.size_choices.len()
                );
            }
        }
    }

    /// Whether a frame separates the shrinkage and the recency window at all.
    ///
    /// Prints, per frame, the *spread* of the sampled estimator's penalty against the unsampled
    /// one over the whole `0..=16` shrinkage range and over every recency window - the quantity
    /// `measure_type_gain_trust` and `measure_type_gain_memory_windows` read flat on
    /// [`content_frames`]. A frame whose spread is zero cannot choose either constant; a frame
    /// whose spread is large is what a derivation needs.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_separation() {
        for (width, height) in [(128_usize, 96_usize), (192, 160)] {
            let mut frames = content_frames(width as u32, height as u32);
            frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
            println!("size,{width}x{height}");
            println!("frame,qindex,trust_spread,memory_spread,best_trust,best_memory");
            for (name, pixels) in &frames {
                for qindex in [1_u8, 8, 32, 80, 160, 200] {
                    let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                    let lambda = (ac * ac / 256).max(1);
                    let cost = |trust: i64, memory: usize| {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .with_type_gain_interval(tile::TYPE_GAIN_SAMPLE_INTERVAL)
                            .with_type_gain_trust(trust)
                            .with_type_gain_memory(memory)
                            .encode_with_report();
                        sse_against(&report, pixels, width, height)
                            + lambda * report.tile.len() as i64 * 8
                    };
                    let unsampled = {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .with_type_gain_interval(1)
                            .encode_with_report();
                        sse_against(&report, pixels, width, height)
                            + lambda * report.tile.len() as i64 * 8
                    };
                    let against = |c: i64| c as f64 / unsampled as f64 * 100.0 - 100.0;
                    let mut trust_lo = f64::INFINITY;
                    let mut trust_hi = f64::NEG_INFINITY;
                    let mut best_trust = 0_i64;
                    for trust in 0_i64..=16 {
                        let penalty = against(cost(trust, tile::TYPE_GAIN_MEMORY));
                        if penalty < trust_lo {
                            trust_lo = penalty;
                            best_trust = trust;
                        }
                        trust_hi = trust_hi.max(penalty);
                    }
                    let mut memory_lo = f64::INFINITY;
                    let mut memory_hi = f64::NEG_INFINITY;
                    let mut best_memory = String::new();
                    for memory in [1_usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, usize::MAX] {
                        let penalty = against(cost(tile::TYPE_GAIN_TRUST, memory));
                        if penalty < memory_lo {
                            memory_lo = penalty;
                            best_memory = if memory == usize::MAX {
                                "frame".to_string()
                            } else {
                                memory.to_string()
                            };
                        }
                        memory_hi = memory_hi.max(penalty);
                    }
                    println!(
                        "{name},{qindex},{:.3},{:.3},{best_trust},{best_memory}",
                        trust_hi - trust_lo,
                        memory_hi - memory_lo
                    );
                }
            }
        }
    }

    /// Sweeps where a trial that did not probe reads its gain ratio back from.
    ///
    /// The running accumulator is filled in *probe order*: the size searches are visited in
    /// superblock raster order, so the probes nearest a block are a horizontal run of coding
    /// blocks and carry nothing about the block directly above. This prints, per frame and quantizer, the sampled estimator's
    /// `sse + lambda * bits` against the same estimator probing every size search, for the
    /// running accumulator alone (what #272 shipped), the per-superblock-column accumulator
    /// alone, and the two summed, which is what `GainLocality::Blended` ships.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_locality() {
        for (width, height) in [(128_usize, 96_usize), (192, 160)] {
            measure_type_gain_locality_at(width, height);
        }
    }

    fn measure_type_gain_locality_at(width: usize, height: usize) {
        let mut frames = content_frames(width as u32, height as u32);
        frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
        let arms = [
            (
                "running/weighted",
                tile::GainLocality::Running,
                tile::GainRatio::Weighted,
            ),
            (
                "column/weighted",
                tile::GainLocality::Column,
                tile::GainRatio::Weighted,
            ),
            (
                "blended/weighted",
                tile::GainLocality::Blended,
                tile::GainRatio::Weighted,
            ),
            (
                "running/mean",
                tile::GainLocality::Running,
                tile::GainRatio::Mean,
            ),
            (
                "column/mean",
                tile::GainLocality::Column,
                tile::GainRatio::Mean,
            ),
            (
                "blended/mean",
                tile::GainLocality::Blended,
                tile::GainRatio::Mean,
            ),
        ];
        println!("size,{width}x{height}");
        println!("frame,qindex,arm,penalty_percent,bytes,candidates");
        for (name, pixels) in &frames {
            for qindex in [1_u8, 8, 32, 80, 160, 200] {
                let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                let lambda = (ac * ac / 256).max(1);
                let cost =
                    |interval: usize, locality: tile::GainLocality, ratio: tile::GainRatio| {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .with_type_gain_interval(interval)
                            .with_type_gain_locality(locality)
                            .with_type_gain_ratio(ratio)
                            .encode_with_report();
                        (
                            sse_against(&report, pixels, width, height)
                                + lambda * report.tile.len() as i64 * 8,
                            report.tile.len(),
                            report.candidates_evaluated,
                        )
                    };
                let (unsampled, _, _) =
                    cost(1, tile::GainLocality::Running, tile::GainRatio::Weighted);
                for (label, locality, ratio) in arms {
                    let (sampled, bytes, candidates) =
                        cost(tile::TYPE_GAIN_SAMPLE_INTERVAL, locality, ratio);
                    let penalty = sampled as f64 / unsampled as f64 * 100.0 - 100.0;
                    println!("{name},{qindex},{label},{penalty:+.2},{bytes},{candidates}");
                }
            }
        }
    }

    /// Sweeps how much of a remembered gain a trial that did not probe is corrected by.
    ///
    /// Neither locality nor a steadier probe moves the residual `scene_edge` penalty at 192x160,
    /// and the frame's flipped decisions are one-directional - the sampled estimator codes the
    /// frame in smaller transforms than the unsampled one. That is what an over-large correction
    /// looks like: it scales with the trial's block count, so inflating it favors the size with
    /// more blocks. This prints the penalty against the unsampled estimator as the remembered
    /// correction is shrunk from full (`16`) to none (`0`).
    ///
    /// The exhaustive search is printed alongside because the unsampled estimator is not a strict
    /// upper bound on quality: a trial that probes is corrected in full by its own measurement,
    /// so `16` is the only trust the interval-1 arm can express and the reference carries the
    /// over-large correction on every trial. Comparing both arms against the search that takes no
    /// shortcut at all separates what the shrinkage is worth from what the sampling costs.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_trust() {
        for (width, height) in [(128_usize, 96_usize), (192, 160)] {
            let mut frames = content_frames(width as u32, height as u32);
            frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
            println!("size,{width}x{height}");
            println!("frame,qindex,trust,penalty_percent,exhaustive_percent,bytes,candidates");
            for (name, pixels) in &frames {
                for qindex in [1_u8, 8, 32, 80, 160, 200] {
                    let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                    let lambda = (ac * ac / 256).max(1);
                    let cost = |interval: usize, trust: i64| {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .with_type_gain_interval(interval)
                            .with_type_gain_trust(trust)
                            .encode_with_report();
                        (
                            sse_against(&report, pixels, width, height)
                                + lambda * report.tile.len() as i64 * 8,
                            report.tile.len(),
                            report.candidates_evaluated,
                        )
                    };
                    let exhaustive = {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .without_search_shortcuts()
                            .encode_with_report();
                        sse_against(&report, pixels, width, height)
                            + lambda * report.tile.len() as i64 * 8
                    };
                    let (unsampled, _, _) = cost(1, 16);
                    let against =
                        |cost: i64, reference: i64| cost as f64 / reference as f64 * 100.0 - 100.0;
                    println!(
                        "{name},{qindex},unsampled,{:+.2},{:+.2},,",
                        0.0,
                        against(unsampled, exhaustive)
                    );
                    for trust in [0_i64, 1, 2, 3, 4, 5, 6, 8, 12, 16] {
                        let (sampled, bytes, candidates) =
                            cost(tile::TYPE_GAIN_SAMPLE_INTERVAL, trust);
                        let penalty = against(sampled, unsampled);
                        let versus = against(sampled, exhaustive);
                        println!(
                            "{name},{qindex},{trust},{penalty:+.2},{versus:+.2},{bytes},{candidates}"
                        );
                    }
                }
            }
        }
    }

    /// What the shrinkage costs in encode time, against the un-shrunk correction it replaced.
    ///
    /// The correction exists to be cheap, so this is the check that shrinking it did not make it
    /// expensive. Interleaved rounds with the minimum taken per arm: a single pass would
    /// attribute this host's own load to whichever arm happened to run under it.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_trust_cost() {
        use std::time::Instant;
        let (width, height) = (192_usize, 160_usize);
        let mut frames = content_frames(width as u32, height as u32);
        frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
        let arms = [0_i64, 2, 16];
        let mut best = std::collections::BTreeMap::new();
        let mut candidates = std::collections::BTreeMap::new();
        for _ in 0..5 {
            for trust in arms {
                let start = Instant::now();
                let mut total = 0_u64;
                for (_, pixels) in &frames {
                    for qindex in [1_u8, 8, 32, 80, 160, 200] {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .with_type_gain_trust(trust)
                            .encode_with_report();
                        total += report.candidates_evaluated;
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                let slot = best.entry(trust).or_insert(f64::MAX);
                *slot = slot.min(elapsed);
                candidates.insert(trust, total);
            }
        }
        println!("trust,seconds,candidates");
        for trust in arms {
            println!("{trust},{:.4},{}", best[&trust], candidates[&trust]);
        }
    }

    /// Sweeps how many blocks a probing size trial measures.
    ///
    /// If what is left of the `scene_edge` penalty were the *noise* in a one-block estimate
    /// rather than its size, steadying the estimate would move it. It does not, at 192x160: the
    /// frame sits at the same penalty from one probe per trial to sixteen.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_probes() {
        for (width, height) in [(128_usize, 96_usize), (192, 160)] {
            let mut frames = content_frames(width as u32, height as u32);
            frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
            println!("size,{width}x{height}");
            println!("frame,qindex,probes,penalty_percent,bytes,candidates");
            for (name, pixels) in &frames {
                for qindex in [1_u8, 8, 32, 80, 160, 200] {
                    let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                    let lambda = (ac * ac / 256).max(1);
                    let cost = |interval: usize, probes: usize, trust: i64| {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .with_type_gain_interval(interval)
                            .with_type_gain_probes(probes)
                            .with_type_gain_trust(trust)
                            .encode_with_report();
                        (
                            sse_against(&report, pixels, width, height)
                                + lambda * report.tile.len() as i64 * 8,
                            report.tile.len(),
                            report.candidates_evaluated,
                        )
                    };
                    let (unsampled, _, _) = cost(1, 1, 16);
                    for probes in [1_usize, 2, 4, 8, 16] {
                        // The un-shrunk correction, which is the state the diagnosis was made in.
                        let (sampled, bytes, candidates) =
                            cost(tile::TYPE_GAIN_SAMPLE_INTERVAL, probes, 16);
                        let penalty = sampled as f64 / unsampled as f64 * 100.0 - 100.0;
                        println!("{name},{qindex},{probes},{penalty:+.2},{bytes},{candidates}");
                    }
                }
            }
        }
    }

    /// Where in the frame the sampled estimator chooses a different transform size, which is the
    /// measurement that named the residual `scene_edge` penalty.
    ///
    /// At 192x160, qindex 160 - the one quantizer the whole penalty lives at - the differences
    /// are spread over the entire frame rather than gathered at the region boundary, and they
    /// almost all run one way: the sampled estimator codes a block in smaller transforms than
    /// the unsampled one. Neither is what a *locality* failure looks like.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_scene_edge_size_choices() {
        let (width, height) = (192_usize, 160_usize);
        let pixels = content_frames(width as u32, height as u32)
            .into_iter()
            .find(|(name, _)| *name == "scene_edge")
            .map(|(_, pixels)| pixels)
            .unwrap();
        let choices = |interval: usize, trust: i64| {
            tile::FrameEncoder::new(&pixels, width, height, 160)
                .with_type_gain_interval(interval)
                .with_type_gain_trust(trust)
                .encode_with_report()
                .size_choices
                .into_iter()
                .map(|(r, c, bw, tx)| ((r, c, bw), tx))
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let unsampled = choices(1, 16);
        for trust in [16_i64, 2] {
            let sampled = choices(tile::TYPE_GAIN_SAMPLE_INTERVAL, trust);
            let (mut smaller, mut larger) = (0_usize, 0_usize);
            println!("trust,{trust}");
            println!("y,x,block_width,unsampled_tx,sampled_tx");
            for (key, tx) in &unsampled {
                if let Some(other) = sampled.get(key)
                    && other != tx
                {
                    if other < tx {
                        smaller += 1;
                    } else {
                        larger += 1;
                    }
                    println!("{},{},{},{tx},{other}", key.0 * 4, key.1 * 4, key.2);
                }
            }
            println!(
                "decisions {}, differing {}, of which smaller {smaller} and larger {larger}",
                unsampled.len(),
                smaller + larger
            );
        }
    }

    /// Sweeps the recency window the per-size gain ratio is accumulated over.
    ///
    /// Prints, per frame and quantizer, the sampled estimator's `sse + lambda * bits` at each
    /// window against the same estimator probing every size search, which is what
    /// `TYPE_GAIN_MEMORY` is chosen from. `usize::MAX` is the frame-wide accumulation.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_memory_windows() {
        for (width, height) in [(128_usize, 96_usize), (192, 160)] {
            measure_type_gain_memory_windows_at(width, height);
        }
    }

    fn measure_type_gain_memory_windows_at(width: usize, height: usize) {
        let mut frames = content_frames(width as u32, height as u32);
        frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
        let sse = |report: &tile::SearchReport, pixels: &[u8]| -> i64 {
            (0..height)
                .flat_map(|row| {
                    report.reconstruction[row * report.coded_width..][..width]
                        .iter()
                        .enumerate()
                        .map(move |(column, &value)| (row * width + column, value))
                })
                .map(|(index, value)| {
                    let error = i64::from(i32::from(pixels[index]) - i32::from(value));
                    error * error
                })
                .sum()
        };
        println!("size,{width}x{height}");
        println!("frame,qindex,memory,penalty_percent,bytes,candidates");
        for (name, pixels) in &frames {
            for qindex in [1_u8, 8, 32, 80, 160, 200] {
                let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                let lambda = (ac * ac / 256).max(1);
                let cost = |interval: usize, memory: usize| {
                    let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                        .with_type_gain_interval(interval)
                        .with_type_gain_memory(memory)
                        .encode_with_report();
                    (
                        sse(&report, pixels) + lambda * report.tile.len() as i64 * 8,
                        report.tile.len(),
                        report.candidates_evaluated,
                    )
                };
                let (unsampled, _, _) = cost(1, usize::MAX);
                for memory in [1_usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, usize::MAX] {
                    let (sampled, bytes, candidates) =
                        cost(tile::TYPE_GAIN_SAMPLE_INTERVAL, memory);
                    let penalty = sampled as f64 / unsampled as f64 * 100.0 - 100.0;
                    println!("{name},{qindex},{memory},{penalty:+.2},{bytes},{candidates}");
                }
            }
        }
    }

    /// What the recency weighting costs in encode time.
    ///
    /// The correction exists to be cheap, so this is the check that aging the accumulator did
    /// not make it expensive. Interleaved rounds with the minimum taken per arm: a single pass
    /// would attribute this host's own load to whichever arm happened to run under it.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_memory_cost() {
        use std::time::Instant;
        let (width, height) = (192_usize, 160_usize);
        let mut frames = content_frames(width as u32, height as u32);
        frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
        let windows = [1_usize, 2, 4, 8, 32, usize::MAX];
        let mut best = std::collections::BTreeMap::new();
        let mut candidates = std::collections::BTreeMap::new();
        for _ in 0..5 {
            for memory in windows {
                let start = Instant::now();
                let mut total = 0_u64;
                for (_, pixels) in &frames {
                    for qindex in [1_u8, 8, 32, 80, 160, 200] {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .with_type_gain_memory(memory)
                            .encode_with_report();
                        total += report.candidates_evaluated;
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                let slot = best.entry(memory).or_insert(f64::MAX);
                *slot = slot.min(elapsed);
                candidates.insert(memory, total);
            }
        }
        println!("memory,seconds,candidates");
        for memory in windows {
            println!("{memory},{:.4},{}", best[&memory], candidates[&memory]);
        }
    }

    /// Sweeps the recency window against the shrinkage, which is how the pair was chosen.
    ///
    /// [`tile::TYPE_GAIN_MEMORY`] and [`tile::TYPE_GAIN_TRUST`] stopped being separable once
    /// #299 corrected the rate model: `measure_type_gain_memory_windows` and
    /// `measure_type_gain_trust` each read flat on the tuning set, so neither sweep on its own
    /// picks a value any more. What still discriminates is the pair of assertions the two have
    /// to satisfy together, so this measures both at once over the whole grid: the worst margin
    /// against `the_search_shortcuts_stay_within_their_rate_and_distortion_bound`'s 0.05 dB on
    /// `test_pattern` at 96x80, and the worst overshoot of
    /// `the_type_gain_sampling_interval_holds_on_content_it_was_not_tuned_on`'s per-frame
    /// ceilings on the tuning set. A cell ships only if `worst_bound_delta >= -0.05` and
    /// `worst_ceiling_overshoot <= 0`, and `(1, 8)` is the only one of the 66 that is.
    ///
    /// This is deliberately a grid search and is documented as one on the constants themselves.
    /// It is here so the claim is reproducible rather than asserted, and so the next change to
    /// the rate model can re-run it instead of inheriting a pair of numbers with no measurement
    /// behind them.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_type_gain_memory_against_trust() {
        let (bw, bh) = (96_usize, 80_usize);
        let bpix = test_pattern(bw as u32, bh as u32);
        let quality = |report: &tile::SearchReport| {
            let reconstruction: Vec<u8> = (0..bh)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..bw].to_vec())
                .collect();
            psnr(&bpix, &reconstruction)
        };
        let mut exhaustive = std::collections::BTreeMap::new();
        for qindex in DETERMINISM_QINDEXES {
            let report = tile::FrameEncoder::new(&bpix, bw, bh, qindex)
                .without_search_shortcuts()
                .encode_with_report();
            exhaustive.insert(qindex, quality(&report));
        }
        println!("memory,trust,worst_bound_delta,worst_ceiling_frame,worst_ceiling_overshoot");
        for memory in [1_usize, 2, 3, 4, 8, usize::MAX] {
            for trust in [0_i64, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16] {
                let mut worst_delta = f64::INFINITY;
                for qindex in DETERMINISM_QINDEXES {
                    let fast = tile::FrameEncoder::new(&bpix, bw, bh, qindex)
                        .with_type_gain_memory(memory)
                        .with_type_gain_trust(trust)
                        .encode_with_report();
                    worst_delta = worst_delta.min(quality(&fast) - exhaustive[&qindex]);
                }
                let mut worst_overshoot = f64::NEG_INFINITY;
                let mut worst_name = String::new();
                for (width, height) in [(128_usize, 96_usize), (192, 160)] {
                    let mut frames = content_frames(width as u32, height as u32);
                    frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
                    for (name, pixels) in &frames {
                        for qindex in [1_u8, 8, 32, 80, 160, 200] {
                            let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                            let lambda = (ac * ac / 256).max(1);
                            let cost = |interval: usize| {
                                let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                                    .with_type_gain_interval(interval)
                                    .with_type_gain_memory(memory)
                                    .with_type_gain_trust(trust)
                                    .encode_with_report();
                                sse_against(&report, pixels, width, height)
                                    + lambda * report.tile.len() as i64 * 8
                            };
                            let penalty = cost(tile::TYPE_GAIN_SAMPLE_INTERVAL) as f64
                                / cost(1) as f64
                                * 100.0
                                - 100.0;
                            // The ceilings
                            // `the_type_gain_per_frame_penalties_are_pinned_at_the_shipped_
                            // sampling_interval` asserts, as an overshoot so the worst is a max.
                            let ceiling = type_gain_ceilings()[name];
                            if penalty - ceiling > worst_overshoot {
                                worst_overshoot = penalty - ceiling;
                                worst_name = format!("{name}@{width}x{height}");
                            }
                        }
                    }
                }
                let window = if memory == usize::MAX {
                    "frame".to_string()
                } else {
                    memory.to_string()
                };
                println!("{window},{trust},{worst_delta:+.3},{worst_name},{worst_overshoot:+.2}");
            }
        }
    }

    /// What a transform-size trial would have to reconstruct for its ranking to be the emitting
    /// pass's own, and what that costs.
    ///
    /// #299 corrected the rate model and #343 re-derived the calibration on top of it, and about
    /// 0.2 dB of ranking error survived both at `base_q_idx` 1. #349 established that the error is
    /// not in how a probe's measurement is *credited*: every shape of credit it crossed - linear
    /// in the trial's searched cost, per block, saturating in the block count, accumulator-only,
    /// and a probe that keeps what the set won - read the identical figure at the shipped one
    /// probe and got monotonically worse with more probes. This measures the remaining candidate:
    /// that the residual is in what a size trial *is*.
    ///
    /// A shipped trial codes its blocks with the set's `DCT_DCT` and probes a sample of them with
    /// the rest of the set to measure only - the block keeps DCT's result, so the trial's cost and
    /// coefficient contexts are a DCT-only trial's. The emitting pass writes the type its own
    /// search picks and reconstructs from it. The two are therefore ranking different encodes, and
    /// no correction applied on top of a DCT-only ranking can reach that, because the correction
    /// is a scalar on a cost measured in the wrong contexts.
    ///
    /// `with_context_consistent_trials` removes the counterfactual completely: every block of
    /// every size candidate runs the full type set and *keeps* the winner, so the trial is the
    /// emitting pass block for block and nothing is corrected afterwards. Three arms are reported
    /// against the exhaustive search on the 96x80 `test_pattern` - the shipped estimator, the
    /// same search with the correction switched off entirely (`with_type_gain_trust(0)` and no
    /// probing, which is the bare DCT-only ranking), and the context-consistent trial - as
    /// reconstruction quality, emitted bytes, transform-type candidates, and how many of the
    /// frame's size decisions agree with the exhaustive search's.
    ///
    /// The last column is the one the answer is in. `candidates_ratio` is the exhaustive search's
    /// candidate count over the arm's, which is the reduction
    /// `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` requires to stay above
    /// `4x`.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_context_consistent_trials() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let quality = |report: &tile::SearchReport| {
            let reconstruction: Vec<u8> = (0..height)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..width].to_vec())
                .collect();
            psnr(&pixels, &reconstruction)
        };
        println!("qindex,arm,psnr,delta_db,bytes,candidates,candidates_ratio,sizes_agreeing,sizes");
        for qindex in DETERMINISM_QINDEXES {
            let exhaustive = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .without_search_shortcuts()
                .encode_with_report();
            let reference = quality(&exhaustive);
            let decisions: std::collections::BTreeMap<_, _> = exhaustive
                .size_choices
                .iter()
                .map(|&(r, c, bw, chosen)| ((r, c, bw), chosen))
                .collect();
            let arms = [
                (
                    "shipped",
                    tile::FrameEncoder::new(&pixels, width, height, qindex).encode_with_report(),
                ),
                (
                    "dct_only",
                    tile::FrameEncoder::new(&pixels, width, height, qindex)
                        .without_type_gain_correction()
                        .encode_with_report(),
                ),
                (
                    "consistent",
                    tile::FrameEncoder::new(&pixels, width, height, qindex)
                        .with_context_consistent_trials()
                        .encode_with_report(),
                ),
            ];
            for (name, report) in &arms {
                let agreeing = report
                    .size_choices
                    .iter()
                    .filter(|&&(r, c, bw, chosen)| decisions.get(&(r, c, bw)) == Some(&chosen))
                    .count();
                let ratio =
                    exhaustive.candidates_evaluated as f64 / report.candidates_evaluated as f64;
                println!(
                    "{qindex},{name},{:.3},{:+.3},{},{},{ratio:.2},{agreeing},{}",
                    quality(report),
                    quality(report) - reference,
                    report.tile.len(),
                    report.candidates_evaluated,
                    report.size_choices.len()
                );
            }
            println!(
                "{qindex},exhaustive,{reference:.3},+0.000,{},{},1.00,{},{}",
                exhaustive.tile.len(),
                exhaustive.candidates_evaluated,
                exhaustive.size_choices.len(),
                exhaustive.size_choices.len()
            );
        }
    }

    /// The candidate cost of a context-consistent size trial across the tuning set, so the
    /// answer #356 records is a property of the trial rather than of the 96x80 `test_pattern`
    /// the ranking comparison is run on.
    ///
    /// `consistent_ratio` is the exhaustive search's candidate count over the context-consistent
    /// trial's, against the `4x`
    /// `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` requires, and
    /// `shipped_ratio` is the same for the shipped estimator.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_context_consistent_trial_cost() {
        let (width, height) = (128_usize, 96_usize);
        let mut frames = content_frames(width as u32, height as u32);
        frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
        println!(
            "frame,qindex,exhaustive,shipped,consistent,bounded,shipped_ratio,consistent_ratio,\
             bounded_ratio,trial_blocks,budget_per_block"
        );
        for (name, pixels) in &frames {
            for qindex in DETERMINISM_QINDEXES {
                let exhaustive = tile::FrameEncoder::new(pixels, width, height, qindex)
                    .without_search_shortcuts()
                    .encode_with_report()
                    .candidates_evaluated;
                let shipped = tile::FrameEncoder::new(pixels, width, height, qindex)
                    .encode_with_report()
                    .candidates_evaluated;
                let consistent = tile::FrameEncoder::new(pixels, width, height, qindex)
                    .with_context_consistent_trials()
                    .encode_with_report()
                    .candidates_evaluated;
                let bounded = tile::FrameEncoder::new(pixels, width, height, qindex)
                    .with_context_consistent_size_trials()
                    .encode_with_report();
                // The candidate budget the 4x bound leaves once the shipped ranking's own
                // trials are paid for, spread over the blocks a consistent trial must search:
                // what it buys is how many transform types the trial could afford to try per
                // block, against the whole set an exact per-block minimum needs.
                let budget = exhaustive as f64 / 4.0 - shipped as f64;
                let per_block = if bounded.consistent_trial_blocks > 0 {
                    budget / bounded.consistent_trial_blocks as f64
                } else {
                    0.0
                };
                println!(
                    "{name},{qindex},{exhaustive},{shipped},{consistent},{},{:.2},{:.2},{:.2},{},{:.2}",
                    bounded.candidates_evaluated,
                    exhaustive as f64 / shipped as f64,
                    exhaustive as f64 / consistent as f64,
                    exhaustive as f64 / bounded.candidates_evaluated as f64,
                    bounded.consistent_trial_blocks,
                    per_block
                );
            }
        }
    }

    /// A transform-size trial that codes each block with the type the emitting pass would pick
    /// reproduces the exhaustive search's size decisions exactly, and costs what the exhaustive
    /// search costs.
    ///
    /// This is the answer to #356, asserted rather than left in a sweep, and it settles two
    /// things at once.
    ///
    /// **The counterfactual is the whole of the residual error.** The shipped trial ranks a size
    /// on the set's `DCT_DCT` and probes a sample of its blocks purely to measure - the block
    /// keeps DCT's result, so the trial's cost and coefficient contexts are a DCT-only trial's,
    /// which is not what the emitting pass goes on to produce. Remove that and nothing else -
    /// every block of every size candidate runs the full type set and *keeps* the winner, with no
    /// correction applied on top - and the size ranking becomes the exhaustive search's, on every
    /// coding block, at every quantizer here, to identical bytes and 0.000 dB. Not a better
    /// ranking: the same one. That is why #349 found no shape of credit that moved a single size
    /// decision, and why [`tile::TYPE_GAIN_TRUST`] is documented as a bias rather than a
    /// shrinkage - it damps a measurement of the wrong quantity, and the right one is not cheaper
    /// to estimate than to compute.
    ///
    /// **It cannot ship.** A context-consistent trial is the exhaustive type search, run once per
    /// size candidate instead of once per emitted block, so it buys a candidate reduction of only
    /// 1.69x-2.00x where `the_search_shortcuts_stay_within_their_rate_and_distortion_bound`
    /// requires 4x - between 2.2x and 2.9x more transform-type candidates than the shipped
    /// estimator. The bound is asserted here in the failing direction on purpose: if some later
    /// change ever makes a context-consistent trial fit inside `4x`, this test fails and says so,
    /// which is the outcome worth being told about.
    ///
    /// Those numbers are already net of the exact cost bound #388 added - a trial whose partial
    /// `sse + lambda * bits` sum passes the incumbent size's has lost and is abandoned where it
    /// stands. It is worth 0.00x-0.07x here and up to 0.30x across the tuning set, which is the
    /// measure of how little of this arm's cost is spent on trials that were going to lose.
    /// `a_bounded_context_consistent_size_trial_keeps_the_ranking_and_still_costs_too_much` is
    /// where the rest of #388's answer is: restricting the consistency to the size trial makes it
    /// twice as cheap and still not cheap enough, and costs 0.31 dB at `base_q_idx` 1 for it.
    ///
    /// The shipped estimator's disagreement at `base_q_idx` 1 is asserted too, so the comparison
    /// is not vacuous - a frame where every arm already agreed would pass the first half of this
    /// test without measuring anything.
    #[test]
    fn a_context_consistent_size_trial_ranks_like_the_exhaustive_search_and_costs_like_it() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let quality = |report: &tile::SearchReport| {
            let reconstruction: Vec<u8> = (0..height)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..width].to_vec())
                .collect();
            psnr(&pixels, &reconstruction)
        };
        for qindex in DETERMINISM_QINDEXES {
            let exhaustive = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .without_search_shortcuts()
                .encode_with_report();
            let decisions: std::collections::BTreeMap<_, _> = exhaustive
                .size_choices
                .iter()
                .map(|&(r, c, bw, chosen)| ((r, c, bw), chosen))
                .collect();
            let agreeing = |report: &tile::SearchReport| {
                report
                    .size_choices
                    .iter()
                    .filter(|&&(r, c, bw, chosen)| decisions.get(&(r, c, bw)) == Some(&chosen))
                    .count()
            };
            let consistent = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .with_context_consistent_trials()
                .encode_with_report();
            assert_eq!(
                agreeing(&consistent),
                consistent.size_choices.len(),
                "qindex {qindex}: a context-consistent trial agreed with the exhaustive search on                  {} of its {} size decisions, so removing the counterfactual is no longer the                  whole of the ranking error",
                agreeing(&consistent),
                consistent.size_choices.len()
            );
            assert_eq!(
                consistent.tile,
                exhaustive.tile,
                "qindex {qindex}: a context-consistent trial emitted {} bytes against the                  exhaustive search's {}",
                consistent.tile.len(),
                exhaustive.tile.len()
            );
            assert!(
                (quality(&consistent) - quality(&exhaustive)).abs() < 0.001,
                "qindex {qindex}: a context-consistent trial reconstructed at {:.3} dB against                  the exhaustive search's {:.3} dB",
                quality(&consistent),
                quality(&exhaustive)
            );
            // The reason it does not ship, in the direction that reports the good news as a
            // failure: this is the 4x reduction the shortcut bound requires, and a
            // context-consistent trial is well under it.
            assert!(
                consistent.candidates_evaluated * 4 >= exhaustive.candidates_evaluated,
                "qindex {qindex}: a context-consistent trial evaluated {} transform-type                  candidates against the exhaustive search's {}, which is inside the 4x reduction                  `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` requires - if                  that is genuinely so, it can replace the DCT-only ranking and the transform-gain                  correction with it",
                consistent.candidates_evaluated,
                exhaustive.candidates_evaluated
            );
            let shipped =
                tile::FrameEncoder::new(&pixels, width, height, qindex).encode_with_report();
            assert!(
                shipped.candidates_evaluated < consistent.candidates_evaluated,
                "qindex {qindex}: the shipped estimator evaluated {} candidates against a                  context-consistent trial's {}, so the trial costs nothing and should be shipped",
                shipped.candidates_evaluated,
                consistent.candidates_evaluated
            );
            if qindex == 1 {
                assert!(
                    agreeing(&shipped) < shipped.size_choices.len(),
                    "qindex 1: the shipped estimator already agrees with the exhaustive search on                      every one of its {} size decisions, so this frame no longer separates the                      two rankings and the comparison above measures nothing",
                    shipped.size_choices.len()
                );
            }
        }
    }

    /// A context-consistent trial restricted to the size search, and bounded by the incumbent
    /// size's cost, keeps the exhaustive search's size ranking exactly - and is *worse* than the
    /// estimator it would replace.
    ///
    /// This is #388's answer, and it is the second of the two outcomes that issue asks for: the
    /// 4x bound cannot be reached, and this is the measurement of why, on the frame the shortcut
    /// bound itself is asserted on.
    ///
    /// **Two exact reductions, neither of them available to the shipped estimator.**
    ///
    /// 1. *Consistency only where the size ranking needs it.* The counterfactual #356 named
    ///    belongs to the size trial; making every other speculative pass code the full type set
    ///    as well is what makes `with_context_consistent_trials` cost the exhaustive search.
    ///    Under `with_context_consistent_size_trials` the partition search's whole-block and
    ///    split-subtree measurements stay on the set's `DCT_DCT`, exactly as the shipped search
    ///    leaves them, and the size decisions are still the exhaustive search's - every coding
    ///    block, every quantizer here, asserted below.
    /// 2. *A cost bound on the trial.* A trial's cost is a sum of `sse + lambda * bits` over its
    ///    blocks, so it only grows: once the partial sum passes the incumbent size's the size has
    ///    lost, and the rest of its blocks need not be searched at all. That is exact.
    ///    `abandoned_trials` is asserted non-zero (42-67 per frame here) so the saving is known
    ///    to be reached rather than assumed.
    ///
    ///    This was recorded here as a reduction *available only to a context-consistent trial*,
    ///    on the grounds that the shipped trial ranks on `corrected_trial_cost`, which subtracts
    ///    a credit the trial has not finished measuring. #398 settled that: the credit a
    ///    non-probing trial reads under the shipped `GainModel::Linear` is a fixed fraction of
    ///    the trial's own searched cost, so the corrected cost is monotone in the sum too and the
    ///    shipped trial now takes the same bound - see
    ///    `the_shipped_size_trial_is_bounded_by_the_incumbents_cost_and_the_bound_is_exact`. It
    ///    is worth an order of magnitude less there, because the shipped trial spends one
    ///    candidate on a block where a consistent trial spends five, so it does not move this
    ///    test's conclusion: the gap below is measured against the shipped search *with* the
    ///    bound in force.
    ///
    /// Together they take the candidate reduction from the 1.69x-2.00x the arm above measures to
    /// 2.05x-2.23x here, and from 1.00x-1.93x to 1.13x-3.27x across the tuning set at 128x96.
    /// The 4x bound is still not close, and the arithmetic of the gap is not close either.
    ///
    /// **What the bound leaves to spend.** Under `reduced_tx_set = 1` an intra block's derived
    /// set is `TX_SET_INTRA_2` - five types - at 4x4, 8x8 and 16x16, and DCT-only at 32x32, so an
    /// exact per-block minimum costs five candidates where the DCT-only ranking costs one: four
    /// extra on every block a size trial searches. The whole budget the 4x bound allows is
    /// `exhaustive / 4`, the shipped ranking already spends most of it on the passes both arms
    /// share, and what is left divided over the blocks a consistent trial must search is
    /// 0.21-0.72 candidates per block on this frame - negative on 30 of the 48 frame-and-quantizer
    /// pairs at 128x96, where the shipped search does not itself reach 4x. No pruning of a
    /// five-type set fits four extra candidates into that allowance and still returns the set's
    /// minimum, and returning something other than the minimum is an *estimate* of it, which is
    /// the DCT-and-credit ranking this issue exists to replace. #349 crossed every shape that
    /// estimate can take.
    ///
    /// **The part that was not expected, and is the real answer.** The affordable form of
    /// consistency is not merely short of the candidate bound - it is worse than what ships. At
    /// `base_q_idx` 1 it reconstructs 0.312 dB *below* the exhaustive search, six times the
    /// shortcut bound's 0.05 dB, where the shipped estimator reconstructs 0.023 dB *above* it.
    /// The size decisions it makes are the exhaustive search's by construction, so the loss is
    /// not in the size ranking at all: it is that the partition search then ranks DCT-only costs
    /// over sizes chosen by a search whose costs it cannot see, and the two rankings disagree
    /// where they used to be consistently wrong together. The byte-for-byte identity the arm
    /// above records was being carried by the *partition* passes, not by the size trial.
    ///
    /// So the ~0.2 dB the size ranking carries at `base_q_idx` 1 is not reachable by making the
    /// size trial affordable. The half of consistency that is affordable does not carry the gain,
    /// and the half that carries it is inseparable from the partition passes, which together are
    /// the exhaustive search. That closes the route this issue opened.
    ///
    /// Both halves are asserted in the failing direction, like the arm above: a change that
    /// brings the bounded trial inside 4x, or that makes it hold the 0.05 dB bound, fails this
    /// test and says so.
    #[test]
    fn a_bounded_context_consistent_size_trial_keeps_the_ranking_and_still_costs_too_much() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let quality = |report: &tile::SearchReport| {
            let reconstruction: Vec<u8> = (0..height)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..width].to_vec())
                .collect();
            psnr(&pixels, &reconstruction)
        };
        // Candidates an exact per-block minimum costs over the DCT-only ranking, on the blocks a
        // size trial searches: `TX_SET_INTRA_2` is five types and the ranking it replaces is one.
        const EXTRA_PER_BLOCK: f64 = 4.0;
        for qindex in DETERMINISM_QINDEXES {
            let exhaustive = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .without_search_shortcuts()
                .encode_with_report();
            let decisions: std::collections::BTreeMap<_, _> = exhaustive
                .size_choices
                .iter()
                .map(|&(r, c, bw, chosen)| ((r, c, bw), chosen))
                .collect();
            let bounded = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .with_context_consistent_size_trials()
                .encode_with_report();
            let agreeing = bounded
                .size_choices
                .iter()
                .filter(|&&(r, c, bw, chosen)| decisions.get(&(r, c, bw)) == Some(&chosen))
                .count();
            assert_eq!(
                agreeing,
                bounded.size_choices.len(),
                "qindex {qindex}: a bounded context-consistent size trial agreed with the \
                 exhaustive search on {agreeing} of its {} size decisions, so restricting the \
                 consistency to the size trial, or bounding it by the incumbent's cost, is no \
                 longer exact",
                bounded.size_choices.len()
            );
            assert!(
                bounded.abandoned_trials > 0,
                "qindex {qindex}: no size trial was ever abandoned by the incumbent's cost, so \
                 the bound this arm is named for buys nothing on this frame"
            );
            // The cost half, in the failing direction like the arm above: this is the 4x
            // reduction the shortcut bound requires, and the bounded trial is still well under
            // it at 2.05x-2.23x here.
            assert!(
                bounded.candidates_evaluated * 4 >= exhaustive.candidates_evaluated,
                "qindex {qindex}: a bounded context-consistent size trial evaluated {} \
                 transform-type candidates against the exhaustive search's {}, which is inside \
                 the 4x reduction the shortcut bound requires - if that is genuinely so, it can \
                 replace the DCT-only ranking and the transform-gain correction with it",
                bounded.candidates_evaluated,
                exhaustive.candidates_evaluated
            );
            // And why no pruning closes the gap: the budget the 4x bound leaves once the passes
            // both arms share are paid for, spread over the blocks a consistent trial has to
            // search, is 0.21-0.72 candidates per block against the four an exact minimum over
            // the five-type intra set costs.
            let shipped =
                tile::FrameEncoder::new(&pixels, width, height, qindex).encode_with_report();
            let budget =
                exhaustive.candidates_evaluated as f64 / 4.0 - shipped.candidates_evaluated as f64;
            let blocks = bounded.consistent_trial_blocks as f64;
            assert!(
                blocks > 0.0,
                "qindex {qindex}: no block was searched by a context-consistent size trial, so \
                 the allowance below is divided by nothing"
            );
            assert!(
                budget / blocks < EXTRA_PER_BLOCK,
                "qindex {qindex}: the 4x bound leaves {:.2} candidates per trial block once the \
                 shipped ranking is paid for, which is the {EXTRA_PER_BLOCK:.0} an exact minimum \
                 over the five-type intra set costs - a context-consistent trial fits inside the \
                 bound with no pruning at all and should be shipped",
                budget / blocks
            );
            // The quality half, and the finding this test exists for. The affordable form of
            // consistency is not merely short of the bound: at `base_q_idx` 1 it reconstructs
            // 0.312 dB below the exhaustive search where the shipped estimator reconstructs
            // 0.023 dB *above* it. An exactly correct size ranking read by a DCT-only partition
            // search is worse than the approximate one, because the partition ranking cannot
            // cost the sizes the exact trial hands it. Asserted in the failing direction: a
            // change that makes the affordable arm hold the shortcut bound is the news.
            let (bounded_psnr, exhaustive_psnr) = (quality(&bounded), quality(&exhaustive));
            if qindex == 1 {
                assert!(
                    bounded_psnr < exhaustive_psnr - 0.05,
                    "qindex 1: a bounded context-consistent size trial reconstructed at \
                     {bounded_psnr:.3} dB against the exhaustive search's {exhaustive_psnr:.3} \
                     dB, which holds the shortcut bound's 0.05 dB - the affordable half of \
                     consistency now carries the size ranking's residual and only its candidate \
                     cost is left to solve",
                );
                let shipped_psnr = quality(&shipped);
                assert!(
                    shipped_psnr > bounded_psnr,
                    "qindex 1: the shipped estimator reconstructed at {shipped_psnr:.3} dB \
                     against a bounded context-consistent trial's {bounded_psnr:.3} dB, so the \
                     exact size ranking is no longer the worse of the two and this test's \
                     conclusion no longer holds"
                );
            }
        }
    }

    /// The per-frame rate-distortion penalties the sampled transform-gain estimator measures at
    /// the shipped [`tile::TYPE_GAIN_SAMPLE_INTERVAL`], pinned at the values they were measured
    /// at.
    ///
    /// **These ceilings are fitted to the shipped interval. They are not a property of the
    /// frames.** The value-fitting is intentional and is what this test is for, so the numbers
    /// below should not be read as what banded or checkerboard content costs a sampled estimator:
    /// `bands`'s 4% is what `bands` measured at an interval of `8`, and nothing more. #329 swept
    /// every interval from `2` to `64` and only `4` and `8` clear these ceilings at all - the rest
    /// exceed one or more of them by between +1.05% and +3.27%, with *which* frame pays moving
    /// from `quadrants` to `smooth` to `mosaic` as the interval changes and no frame anywhere in
    /// the range passing more than +3.48%. What separates the two intervals that pass from the 61
    /// that do not is therefore the sampling phase `8` happens to draw, not content the estimator
    /// handles versus content it does not.
    ///
    /// The content property those numbers used to stand in for is held instead by
    /// `the_type_gain_sampling_intervals_upper_bound_is_what_a_longer_one_buys`, as one `4.0%`
    /// bound over the whole swept range rather than eight per-frame ceilings fitted at one point
    /// in it. That is the test to change if the question is whether the estimator is sound; this
    /// one is the regression pin underneath it.
    ///
    /// What it pins, and what a failure means:
    ///
    /// - **The shipped constant.** The ceilings are claimed only at `TYPE_GAIN_SAMPLE_INTERVAL`,
    ///   and the assertion below refuses to run if that constant is no longer the `8` they were
    ///   measured at. Moving it is not a defect here; it means these eight numbers must be
    ///   re-measured from `measure_type_gain_intervals_past_sixteen` at the new value, exactly as
    ///   #278 re-measured them when it moved the interval from `2` to `8`. Failing this test in
    ///   that situation would say nothing about the new interval's quality - `4` would pass it and
    ///   `5` would not, for +1.22% on `mosaic`.
    /// - **The estimator underneath it.** With the constant held, every frame's penalty here is a
    ///   deterministic function of the encoder's search, the [`tile::TYPE_GAIN_TRUST`] shrinkage
    ///   and the per-size accumulation. A change to any of those that moves a frame past its
    ///   recorded margin is a real regression in the thing this suite is about, caught per frame
    ///   and per quantizer rather than only where it crosses the whole range's `4.0%`.
    ///
    /// Where the values come from. The comparison is against the *same* estimator probing every
    /// size search, not against the exhaustive search: that isolates what the sampling costs from
    /// what the other shortcuts do. Cost is the encoder's own `sse + lambda * bits` at equal
    /// quantizer. `test_pattern` at 96x80 - the frame the interval was originally chosen on -
    /// cannot see any of this, every interval from `1` to `16` landing within 0.03% of the
    /// unsampled estimator there, which is why this runs on a set of frames with deliberately
    /// unlike statistics at two sizes large enough for the accumulated ratio to drift. Both sizes
    /// are asserted because 128x96 alone could not see the 192x160 penalty the `TYPE_GAIN_TRUST`
    /// shrinkage was found from: it measured +2.13% there against +9.32% at the larger size, and
    /// that penalty sat unnoticed for as long as the larger frame was only in an `#[ignore]`d
    /// sweep. `bands` and `mosaic` - the scene edge's two statistics alternating every 16 rows,
    /// and the same two on a 32x32 checkerboard so the boundaries run in both axes - were added by
    /// #308 so that a correction which needs the frame's content to hold still is measured on
    /// content that changes many times and in both directions, not only on content that changes
    /// once. The three `gain_*` frames were added by #343 for the other half of that: they change
    /// the *type gain* across a boundary rather than the residual energy, which is what the
    /// shrinkages carry and what none of the frames above move at all.
    ///
    /// The ceilings were last re-measured for #343, which shrank a trial's own probe correction
    /// by [`tile::TYPE_GAIN_PROBE_TRUST`]. They came out tighter, not looser: `scene_edge` falls
    /// from the 2.5% it had needed to 1%, the whole set fits under 1% except `mosaic` at +1.22%
    /// and the new `gain_bands` at +1.44%, and the worst frame of the tuning set falls from
    /// +1.99% to +1.44%. They live in [`type_gain_ceilings`] so this assertion and
    /// `measure_type_gain_memory_against_trust` cannot drift apart.
    #[test]
    fn the_type_gain_per_frame_penalties_are_pinned_at_the_shipped_sampling_interval() {
        // The interval the ceilings below were measured at. This is an equality, not a bound:
        // the numbers are fitted to this value and mean nothing at another one, so a change to
        // the constant has to come here and re-measure rather than be reported as a penalty
        // regression on whichever frame the new phase happens to cost.
        const PINNED_AT: usize = 2;
        assert_eq!(
            tile::TYPE_GAIN_SAMPLE_INTERVAL,
            PINNED_AT,
            "the per-frame ceilings here were fitted at a sampling interval of {PINNED_AT}, so \
             they say nothing about the interval of {}: re-measure them at the new value from \
             `measure_type_gain_intervals_past_sixteen` instead of relaxing them",
            tile::TYPE_GAIN_SAMPLE_INTERVAL
        );
        for (width, height) in [(128_usize, 96_usize), (192, 160)] {
            let mut frames = content_frames(width as u32, height as u32);
            frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
            let ceilings = type_gain_ceilings();
            for (name, pixels) in &frames {
                let ceiling = ceilings[name];
                for qindex in [1_u8, 8, 32, 80, 160, 200] {
                    let ac = i64::from(crate::av1_intra::get_ac_quant(qindex));
                    let lambda = (ac * ac / 256).max(1);
                    let cost = |interval: usize| {
                        let report = tile::FrameEncoder::new(pixels, width, height, qindex)
                            .with_type_gain_interval(interval)
                            .encode_with_report();
                        sse_against(&report, pixels, width, height)
                            + lambda * report.tile.len() as i64 * 8
                    };
                    let sampled = cost(tile::TYPE_GAIN_SAMPLE_INTERVAL);
                    let unsampled = cost(1);
                    let penalty = sampled as f64 / unsampled as f64 * 100.0 - 100.0;
                    assert!(
                        penalty <= ceiling,
                        "{name} at {width}x{height}, qindex {qindex}, cost {sampled} against \
                         the unsampled estimator's {unsampled} ({penalty:+.2}%), past the \
                         {ceiling}% pinned for this frame at a sampling interval of {PINNED_AT} \
                         - the estimator has moved, since the interval has not"
                    );
                }
            }
        }
    }

    /// The smallest transform stays selectable whatever the sampling interval is, on frames with
    /// more than a couple of coding blocks where it wins.
    ///
    /// `the_type_gain_sampling_interval_is_the_longest_that_keeps_tx_4x4` used to pin the shipped
    /// interval on the 96x80 `test_pattern`, and #323 established what that frame was really
    /// measuring: the size is chosen there at exactly two coding blocks, and only ever by a search
    /// that probed, because a trial that probed is corrected by its own measurement at full
    /// strength while every other trial's correction is shrunk to [`tile::TYPE_GAIN_TRUST`]
    /// sixteenths. Whether an interval keeps the size on that frame is therefore the question of
    /// whether those two search indices are multiples of it, which is why 3, 6 and 12 lose a size
    /// the longer 4 and 8 keep. It is not a probe-coverage failure - every interval from 1 to 16
    /// probes some of the 30 searches that can reach `TX_4X4`, so the per-size accumulator is
    /// never empty - and `measure_type_gain_phase_aliasing` prices the only guarantee that removes
    /// the dependence at 28-70% more transform-type candidates for up to +12.4% worse
    /// rate-distortion. So the sampler is left alone and this widens what the property rests on.
    /// #329 retired that assertion outright in favor of
    /// `the_type_gain_sampling_intervals_upper_bound_is_what_a_longer_one_buys`, so this is now
    /// the only thing holding the smallest transform against the sampling interval at all.
    ///
    /// On content with enough blocks where the smallest transform wins - a smooth gradient,
    /// horizontal bands, and four flat quadrants - it is selected at *every* interval from 2 to 16
    /// at frame sizes from 96x80 to 640x352, so the size surviving is a property of the content
    /// and the estimator rather than of the stride's phase against one 37-search frame. A change
    /// to superblock traversal, to the partition search, or to which trials are enumerated moves
    /// which strides alias on any one frame; it cannot take the size away from nine frame-and-size
    /// pairs at fifteen intervals each without having broken the correction itself.
    ///
    /// Two exclusions, both of them the same effect this test exists to bound rather than
    /// exceptions to it. `1` is not an interval but the unsampled estimator: it probes every
    /// search and corrects every trial by its own measurement, and that overshoot selects the size
    /// at no quantizer on `quadrants` and `mosaic` at 96x80, where every sampled interval selects
    /// it at some. And `quadrants` at 96x80 - the smallest frame of the smallest set of blocks
    /// that wins - loses it at `13` alone, which is the phase dependence again on a frame small
    /// enough to show it, so that pair is left to the frames large enough not to.
    ///
    /// The upper end is sampled rather than exhaustive. `measure_type_gain_intervals_past_sixteen`
    /// ran all 567 cells of `2..=64` over these nine pairs without a failure; what runs here is
    /// every interval to `16` and then `20`, `24`, `32`, `48` and `64`, because the 640x352 pair
    /// costs six encodes a cell and the tail is where the property is least in doubt.
    #[test]
    fn the_smallest_transform_is_selected_at_every_sampling_interval() {
        for (width, height) in [(96_usize, 80_usize), (128, 96), (192, 160), (640, 352)] {
            for (name, pixels) in content_frames(width as u32, height as u32) {
                // `quadrants` at 96x80 is excluded above; at 640x352 only the frame the size
                // wins most of - a smooth gradient - is run, because a large frame's encode is
                // slow enough in a test build that three of them would dominate the suite.
                let covered = match name {
                    "smooth" => true,
                    "bands" => width < 640,
                    "quadrants" => (97..640).contains(&width),
                    _ => false,
                };
                if !covered {
                    continue;
                }
                // #329 swept every interval from 2 to 64 over these same nine pairs and found no
                // cell that loses the size, so the stop at 16 was where the sweep stopped rather
                // than where the property does. The long tail is sampled rather than exhaustive
                // to keep the 640x352 pair's encode count down.
                for interval in (2_usize..=16).chain([20, 24, 32, 48, 64]) {
                    let selected = [1_u8, 8, 32, 80, 160, 200].into_iter().any(|qindex| {
                        tile::FrameEncoder::new(&pixels, width, height, qindex)
                            .with_type_gain_interval(interval)
                            .encode_with_report()
                            .trace
                            .iter()
                            .any(|&(size, _)| size == 4)
                    });
                    assert!(
                        selected,
                        "no quantizer selected TX_4X4 on {name} at {width}x{height} with a \
                         sampling interval of {interval}, so the per-size correction reaching the \
                         smallest transform is back to depending on which coding blocks the \
                         stride happens to sample"
                    );
                }
            }
        }
    }

    /// What bounds `TYPE_GAIN_SAMPLE_INTERVAL` from above.
    ///
    /// This replaces `the_type_gain_sampling_intervals_upper_bound_is_what_a_longer_one_buys`,
    /// which held the constant by asserting that no longer interval had anything left to buy.
    /// That was true while `estimate_rate` charged a level `2 + 2 * bit_length(level)`: with the
    /// rate model mispricing large levels, the sampled estimator's error swamped the sampling
    /// rate, every interval from `1` to `64` landed within +3.5% of the unsampled estimator, and
    /// the only thing left to argue from was the candidate saving. #299 replaced that model with
    /// the symbol-counting one §5.11.39 actually codes, and the ordinary upper bound came back:
    /// the interval is now bounded from above by the distortion the shortcuts are allowed to
    /// cost, which is the bound it was originally chosen against.
    ///
    /// So this asserts that directly, on the frame
    /// `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` asserts on. The step is
    /// sharp and it is not a stride's phase: against the exhaustive search the shipped interval
    /// of `2` reconstructs within 0.033 dB at its worst quantizer, and *every* longer interval
    /// measured - `3`, `4`, `6`, `8`, `16`, `32` and `64` - sits at 0.203 dB, four times the
    /// 0.05 dB bound and flat across the whole range rather than drifting into it. A change that
    /// made a longer interval affordable would fail here rather than pass unnoticed, and a
    /// regression that made the shipped one unaffordable fails in the bound test itself.
    #[test]
    fn a_longer_type_gain_sampling_interval_costs_more_distortion_than_the_bound_allows() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let quality = |report: &tile::SearchReport| {
            let reconstruction: Vec<u8> = (0..height)
                .flat_map(|row| report.reconstruction[row * report.coded_width..][..width].to_vec())
                .collect();
            psnr(&pixels, &reconstruction)
        };
        // The bound `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` holds the
        // shipped interval to, restated here so the two move together.
        const BOUND: f64 = 0.05;
        for interval in [3_usize, 4, 6, 8, 16, 32, 64] {
            let mut worst = f64::INFINITY;
            let mut worst_qindex = 0_u8;
            for qindex in DETERMINISM_QINDEXES {
                let exhaustive = tile::FrameEncoder::new(&pixels, width, height, qindex)
                    .without_search_shortcuts()
                    .encode_with_report();
                let sampled = tile::FrameEncoder::new(&pixels, width, height, qindex)
                    .with_type_gain_interval(interval)
                    .encode_with_report();
                let delta = quality(&sampled) - quality(&exhaustive);
                if delta < worst {
                    worst = delta;
                    worst_qindex = qindex;
                }
            }
            assert!(
                worst < -BOUND,
                "a sampling interval of {interval} reconstructs within {worst:+.3} dB of the                  exhaustive search at its worst quantizer ({worst_qindex}), inside the {BOUND} dB                  the shortcuts are allowed - so the distortion bound no longer holds the shipped                  interval of {} from above and something else has to",
                tile::TYPE_GAIN_SAMPLE_INTERVAL
            );
        }
    }

    /// What each of the four shortcut bounds actually measures, at every quantizer and on more
    /// than the one frame the bounds are asserted on.
    ///
    /// `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` asserts a single
    /// number per quantizer on 96x80 `test_pattern`; this prints the whole surface so a bound is
    /// re-derived from a measurement rather than from whichever quantizer happened to fail.
    #[test]
    #[ignore = "measurement sweep, not an assertion"]
    fn measure_search_shortcut_bounds() {
        for (width, height) in [(96_usize, 80_usize), (128, 96), (192, 160)] {
            let mut frames = content_frames(width as u32, height as u32);
            frames.push(("test_pattern", test_pattern(width as u32, height as u32)));
            println!(
                "frame,width,height,qindex,fast_psnr,exh_psnr,d_psnr,fast_bytes,exh_bytes,rate_growth,fast_candidates,exh_candidates,reduction"
            );
            for (name, pixels) in &frames {
                for qindex in [1_u8, 8, 32, 80, 160, 200] {
                    let fast =
                        tile::FrameEncoder::new(pixels, width, height, qindex).encode_with_report();
                    let exhaustive = tile::FrameEncoder::new(pixels, width, height, qindex)
                        .without_search_shortcuts()
                        .encode_with_report();
                    let quality = |report: &tile::SearchReport| {
                        let reconstruction: Vec<u8> = (0..height)
                            .flat_map(|row| {
                                report.reconstruction[row * report.coded_width..][..width].to_vec()
                            })
                            .collect();
                        psnr(pixels, &reconstruction)
                    };
                    let (fast_psnr, exh_psnr) = (quality(&fast), quality(&exhaustive));
                    println!(
                        "{name},{width},{height},{qindex},{fast_psnr:.4},{exh_psnr:.4},{:+.4},{},{},{:+.4},{},{},{:.2}",
                        fast_psnr - exh_psnr,
                        fast.tile.len(),
                        exhaustive.tile.len(),
                        fast.tile.len() as f64 / exhaustive.tile.len() as f64 - 1.0,
                        fast.candidates_evaluated,
                        exhaustive.candidates_evaluated,
                        exhaustive.candidates_evaluated as f64 / fast.candidates_evaluated as f64,
                    );
                }
            }
        }
    }

    /// The shipped size trial is bounded by the incumbent size's cost, and the bound is exact.
    ///
    /// #388 gave the trial cost bound to the context-consistent size trial only, and recorded
    /// why: the shipped trial does not rank on the sum `code_block_transforms` accumulates, it
    /// ranks on `corrected_trial_cost`, which subtracts a transform-gain credit the trial has not
    /// finished measuring, so a partial sum above the incumbent proves nothing. #398 asked
    /// whether that reason holds for the shipped estimator. It does not, and this is the
    /// measurement of what the difference is worth.
    ///
    /// **Why the shipped trial's corrected cost is monotone in the sum after all.** Under the
    /// shipped `GainModel::Linear`, a trial that does *not* probe reads `(dct, best, probes)`
    /// back from the per-size accumulator, which is fixed before the trial starts and which
    /// nothing the trial does can move - a non-probing trial measures nothing and accumulates
    /// nothing. Its credit is then `measured * trial_searched_cost / dct` with `measured` a
    /// constant, so a block that adds `c >= 0` to the sum adds at most `c` to
    /// `trial_searched_cost` - the searched cost is the same per-block cost, summed over a subset
    /// of the same blocks - and so moves the corrected cost by at least
    /// `c - ceil(measured * c / dct)`. That is non-negative exactly when the credit fraction
    /// `measured / dct` is at most one. It always is: `best` is `cheapest.min(dct)` so
    /// `dct - best` is at most `dct`, and `TYPE_GAIN_TRUST` only shrinks it further. At the
    /// fraction's ceiling of one the step is zero rather than negative, so the corrected cost
    /// stops rising but never falls and the bound stays exact - it merely stops abandoning
    /// anything. `FrameEncoder::shipped_trial_credit` states the conditions and checks the
    /// fraction rather than assuming it, and refuses the bound on the two cases where the
    /// argument genuinely fails: a *probing* trial, whose credit is measured as it goes, and the
    /// per-block `GainModel`s, which credit a zero-cost block a whole block's worth of gain and
    /// so can make the corrected cost fall. Only every `TYPE_GAIN_SAMPLE_INTERVAL`-th size search
    /// probes and only `Linear` ships, so this is the majority of shipped trials rather than a
    /// corner of them.
    ///
    /// The tie-break survives unchanged. The incumbent's cost is reachable only by a size that
    /// also wins the `(cost, larger transform)` tie, so the ceiling is the incumbent's own cost
    /// for a larger transform and one below it for a smaller one - the same ceiling the
    /// context-consistent arm takes, because it is a property of the ranking's total order and
    /// not of which cost is being ranked.
    ///
    /// **What it buys, and that it is exact.** Both are asserted here on the frame
    /// `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` states its candidate
    /// reduction on, at the same six quantizers. What it buys there is **0.14-1.00% of the
    /// transform-type candidates**, on 18-26 abandoned trials per frame, and 0.03-6.60% across
    /// the tuning set at 128x96 (0.01-6.45% at 192x160, on up to 120 abandoned trials). That is
    /// an order of magnitude less than the 42-67 abandonments the context-consistent arm reports
    /// on the same frame, and the arithmetic of the difference is the point: a context-consistent
    /// trial searches five types on every block it reaches, so a block it never reaches is five
    /// candidates saved, where the shipped trial ranks on `DCT_DCT` alone and a block it never
    /// reaches is one. The bound is the same bound; there is simply an order of magnitude less
    /// behind it to skip. Exactness is asserted as identity against
    /// `with_unbounded_size_trials`, which is the same encode with the bound switched off:
    /// identical bytes, identical transform trace, identical reconstruction and identical size
    /// decisions, at every quantizer. An exact bound skips work, it does not change an answer.
    /// `abandoned_trials` is asserted non-zero so the saving is measured rather than assumed.
    /// #412 widened the `GainModel::Linear` credit's `measured * trial_searched_cost` from a
    /// `saturating_mul` in `i64` to a product in `i128`, and the fourth thing that issue asks for
    /// is that no frame's bitstream moves. This is that demonstration, and it is an identity
    /// rather than a comparison: the two expressions differ *only* where the product leaves
    /// `i64`, so a frame whose largest product is inside `i64` is a frame the old code computed
    /// exactly the same credit for, on every trial, and therefore emitted the same bytes for.
    ///
    /// Asserted over the whole tuning set at both sizes and every quantizer, with the observed
    /// maximum recorded as a ratio of `i64::MAX` so the headroom is a number rather than a claim.
    /// The largest product any of these frames forms is **1_619_126_546_051**, or `5_696_510x`
    /// under `i64::MAX` - about `2^22` of headroom. The maximum is asserted non-zero as well, so
    /// a set that stopped forming the credit at all could not pass by never entering the arm.
    ///
    /// The second assertion is the one that says why the frame size is not the thing to bound.
    /// Neither factor is frame-wide: `trial_searched_cost` is one coding block's sum, and `dct`
    /// is one probe block, because `type_gain_memory()` is `TYPE_GAIN_MEMORY` = 1 outside tests
    /// and `decay` zeroes the accumulator ahead of every `accumulate`. So 2.5x the area buys no
    /// more than 2x the product here, and 8192x8192 - the largest `Limits::default` admits - is
    /// the same answer as 192x160. That is what makes the shipped encoder safe; it is not what
    /// makes the expression safe, since `with_type_gain_memory` reaches the frame-wide
    /// accumulator and the `i16` reconstruction clamp leaves a coding block's own ceiling near
    /// `2^43`, whose square does not fit. Hence the widening rather than a `debug_assert!`.
    #[test]
    fn the_linear_credit_never_saturated_on_the_tuning_set() {
        let mut by_size = Vec::new();
        for (width, height, frames) in tuning_set() {
            let mut worst = 0i128;
            for (name, pixels) in &frames {
                for qindex in DETERMINISM_QINDEXES {
                    let report =
                        tile::FrameEncoder::new(pixels, width, height, qindex).encode_with_report();
                    let product = report.linear_credit_product;
                    assert!(
                        i64::try_from(product).is_ok(),
                        "the Linear credit's product left i64 on {name} at {width}x{height} \
                         qindex {qindex}: {product}, so the saturating_mul #412 replaced would \
                         have under-credited a trial and the bitstream is not unchanged"
                    );
                    worst = worst.max(product);
                }
            }
            by_size.push((width * height, worst));
        }
        let worst = by_size.iter().map(|&(_, w)| w).max().unwrap_or(0);
        assert!(
            worst > 0,
            "no frame in the tuning set formed a Linear credit at all, so this asserts nothing"
        );
        let headroom = i128::from(i64::MAX) / worst;
        assert!(
            headroom >= 1 << 20,
            "the tuning set's largest Linear credit product is {worst}, only {headroom}x under \
             i64::MAX; the recorded headroom was 5_696_510x, over 2^22"
        );

        // Neither factor is a frame-wide quantity, and this is what says so. `dct` is one probe
        // block and `trial_searched_cost` is one coding block's sum, so the product is bounded by
        // the coding block rather than by the picture: 2.5x the area must not buy anything like
        // 2.5x the product, or the frame size would be the thing to bound and 8192x8192 - the
        // largest `Limits::default` allows - would be a different answer from 192x160.
        let (small_area, small) = by_size[0];
        let (large_area, large) = by_size[by_size.len() - 1];
        assert!(large_area > small_area, "the tuning set has two sizes");
        assert!(
            large <= small * 2,
            "the largest Linear credit product grew from {small} at {small_area} pixels to \
             {large} at {large_area}; it is supposed to be bounded by a coding block, not by the \
             frame"
        );
    }

    #[test]
    fn the_shipped_size_trial_is_bounded_by_the_incumbents_cost_and_the_bound_is_exact() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let mut worst = f64::MAX;
        for qindex in DETERMINISM_QINDEXES {
            let bounded =
                tile::FrameEncoder::new(&pixels, width, height, qindex).encode_with_report();
            let unbounded = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .with_unbounded_size_trials()
                .encode_with_report();
            assert_eq!(
                bounded.tile, unbounded.tile,
                "qindex {qindex}: bounding the shipped size trial by the incumbent's cost                  changed the emitted bytes, so the bound is not exact"
            );
            assert_eq!(
                bounded.trace, unbounded.trace,
                "qindex {qindex}: bounding the shipped size trial changed which transform types                  the emitting pass chose"
            );
            assert_eq!(
                bounded.reconstruction, unbounded.reconstruction,
                "qindex {qindex}: bounding the shipped size trial changed the reconstruction"
            );
            assert_eq!(
                bounded.size_choices, unbounded.size_choices,
                "qindex {qindex}: bounding the shipped size trial changed a transform-size                  decision, so a trial was abandoned that would have won"
            );
            assert!(
                bounded.abandoned_trials > 0,
                "qindex {qindex}: no shipped size trial was ever abandoned by the incumbent's                  cost, so the bound buys nothing on this frame"
            );
            assert!(
                bounded.candidates_evaluated <= unbounded.candidates_evaluated,
                "qindex {qindex}: the bounded search evaluated {} transform-type candidates                  against the unbounded search's {}, so abandoning a trial early cost work                  instead of saving it",
                bounded.candidates_evaluated,
                unbounded.candidates_evaluated
            );
            let saving =
                1.0 - bounded.candidates_evaluated as f64 / unbounded.candidates_evaluated as f64;
            println!(
                "qindex {qindex}: {} candidates against {} unbounded ({:.2}% saved),                  {} trials abandoned",
                bounded.candidates_evaluated,
                unbounded.candidates_evaluated,
                saving * 100.0,
                bounded.abandoned_trials
            );
            worst = worst.min(saving);
        }
        assert!(
            worst > 0.0,
            "the bound saved nothing at its worst quantizer, so it is not worth the arithmetic"
        );
    }

    /// The stated bound on what the search shortcuts cost.
    ///
    /// Two of the three are exact - a block whose residual cannot pay for one coefficient, and a
    /// partition whose unsplit cost is already below the split's header charge, are decided by
    /// the cost function itself rather than by a trial. The third ranks transform sizes and
    /// partitions on the set's DCT alone, corrected by what the type search measures out to be
    /// worth on a probe block of each size, instead of on all five types everywhere - which is an
    /// approximation, so this is the assertion that says how large an approximation it is allowed
    /// to be. Both bounds were loosened for the DCT-only ranking and tightened again once the
    /// per-size correction landed. The distortion bound is 0.1 dB since the reconstruction became
    /// the specification's own inverse transform (issue #738): at `qindex` 1 the fast search
    /// lands 0.08 dB under the exhaustive one, about 61 dB, and within 0.04 dB everywhere else.
    #[test]
    fn the_search_shortcuts_stay_within_their_rate_and_distortion_bound() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        for qindex in [1_u8, 8, 32, 80, 160, 200] {
            let fast = tile::FrameEncoder::new(&pixels, width, height, qindex).encode_with_report();
            let exhaustive = tile::FrameEncoder::new(&pixels, width, height, qindex)
                .without_search_shortcuts()
                .encode_with_report();
            let quality = |report: &tile::SearchReport| {
                let reconstruction: Vec<u8> = (0..height)
                    .flat_map(|row| {
                        report.reconstruction[row * report.coded_width..][..width].to_vec()
                    })
                    .collect();
                psnr(&pixels, &reconstruction)
            };
            let (fast_psnr, exhaustive_psnr) = (quality(&fast), quality(&exhaustive));
            assert!(
                fast_psnr >= exhaustive_psnr - 0.1,
                "qindex {qindex} reconstructed at {fast_psnr:.3} dB against the exhaustive \
                 search's {exhaustive_psnr:.3} dB"
            );
            let growth = fast.tile.len() as f64 / exhaustive.tile.len() as f64 - 1.0;
            assert!(
                growth <= 0.015,
                "qindex {qindex} spent {} bytes against the exhaustive search's {} ({:+.2}%)",
                fast.tile.len(),
                exhaustive.tile.len(),
                growth * 100.0
            );
            assert!(
                fast.candidates_evaluated * 4 < exhaustive.candidates_evaluated,
                "qindex {qindex} evaluated {} transform-type candidates against the exhaustive \
                 search's {}, which is not the reduction the shortcuts exist for",
                fast.candidates_evaluated,
                exhaustive.candidates_evaluated
            );
        }
    }

    /// Neither the transform-type nor the transform-size search may depend on the order it walks
    /// its candidates in: both settle an exact `sse + lambda * bits` tie by a total order over
    /// the candidate itself - the smaller `tx_type` symbol, the larger transform - so evaluating
    /// the same candidates backwards has to produce the same bitstream, the same trace and the
    /// same reconstruction. With the strict `<` this replaces, a tied block kept whichever
    /// candidate came first and this test fails.
    #[test]
    fn the_search_is_independent_of_the_order_candidates_are_evaluated_in() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        for qindex in [1_u8, 8, 32, 80, 160, 200] {
            for exhaustive in [false, true] {
                let build = || {
                    let encoder = tile::FrameEncoder::new(&pixels, width, height, qindex);
                    if exhaustive {
                        encoder.without_search_shortcuts()
                    } else {
                        encoder
                    }
                };
                let forward = build().encode_with_report();
                let reversed = build().with_reversed_candidate_order().encode_with_report();
                assert_eq!(
                    forward.tile, reversed.tile,
                    "qindex {qindex} (exhaustive {exhaustive}) emitted different bytes when the \
                     candidates were evaluated in reverse order"
                );
                assert_eq!(
                    forward.trace, reversed.trace,
                    "qindex {qindex} (exhaustive {exhaustive}) chose different transforms when \
                     the candidates were evaluated in reverse order"
                );
                assert_eq!(
                    forward.reconstruction, reversed.reconstruction,
                    "qindex {qindex} (exhaustive {exhaustive}) reconstructed differently when \
                     the candidates were evaluated in reverse order"
                );
            }
        }
    }

    /// The tie-break above is reached on ordinary content, so the order-independence it buys is
    /// not the vacuous kind that holds because nothing ever ties. Issue #249 measured exactly
    /// zero margin between `ADST_ADST` and `DCT_DCT` on a 4x4 block of this pattern.
    #[test]
    fn equal_cost_ties_are_reached_by_a_normal_encode() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let ties: u64 = [1_u8, 8, 32, 80, 160, 200]
            .into_iter()
            .map(|qindex| {
                tile::FrameEncoder::new(&pixels, width, height, qindex)
                    .encode_with_report()
                    .cost_ties
            })
            .sum();
        assert!(
            ties > 0,
            "no transform search on this pattern ever had to settle an exact cost tie, so \
             the_search_is_independent_of_the_order_candidates_are_evaluated_in proves nothing"
        );
    }

    /// `TX_4X4` is a size the shipped search *selects*, not just one the emitting path could
    /// write.
    ///
    /// Ranking size trials on the set's DCT alone made the smallest size unreachable: coding a
    /// block as sixteen 4x4 transforms is worth its extra header bits because the type search
    /// gets sixteen chances to beat DCT instead of one, and a DCT-only ranking cannot see that.
    /// The per-size correction in `tile.rs` measures the gain on a probe block and extrapolates
    /// it over the trial, so the advantage scales with block count again.
    #[test]
    fn the_size_search_selects_the_smallest_transform() {
        let (width, height) = (96_usize, 80_usize);
        let pixels = test_pattern(width as u32, height as u32);
        let mut selected_at = Vec::new();
        for qindex in [1_u8, 8, 32, 80, 160, 200] {
            let report =
                tile::FrameEncoder::new(&pixels, width, height, qindex).encode_with_report();
            if report.trace.iter().any(|&(size, _)| size == 4) {
                selected_at.push(qindex);
            }
        }
        assert!(
            !selected_at.is_empty(),
            "no quantizer selected TX_4X4, so the smallest transform's emit path gets no \
             coverage from a normal encode"
        );
    }

    /// A frame flat enough that no transform can pay for a single coefficient is coded without
    /// running any transform at all: the residual is dropped, every block is skipped, and the
    /// decoder reconstructs the DC prediction it predicted from.
    #[test]
    fn a_flat_frame_skips_the_transform_search_entirely() {
        let (width, height) = (64_usize, 64_usize);
        let pixels = vec![128_u8; width * height];
        let report = tile::FrameEncoder::new(&pixels, width, height, 160).encode_with_report();
        assert_eq!(
            report.candidates_evaluated, 0,
            "a flat frame still evaluated {} transform-type candidates",
            report.candidates_evaluated
        );
        let data = encode(width as u32, height as u32, 160, &pixels);
        assert_eq!(decode_luma(&data, width as u32, height as u32), pixels);
    }

    #[test]
    fn lossless_output_is_unchanged_by_the_quantizer_plumbing() {
        let (width, height) = (33_u32, 17_u32);
        let pixels = test_pattern(width, height);
        let data = encode(width, height, 0, &pixels);
        assert_eq!(decode_luma(&data, width, height), pixels);
    }

    #[test]
    fn the_configuration_surface_is_empty_one_byte_three_bytes_or_four() {
        let settings = |base_q_idx, key_frame_interval| {
            Some(Settings {
                base_q_idx,
                key_frame_interval,
                bit_depth: None,
            })
        };
        assert_eq!(parse_configuration(&[]), settings(0, 1));
        assert_eq!(parse_configuration(&[40]), settings(40, 1));
        assert_eq!(parse_configuration(&[40, 1, 2]), settings(40, 258));
        assert_eq!(parse_configuration(&[0, 0, 30]), settings(0, 30));
        assert_eq!(parse_configuration(&[40, 0, 0]), None);
        assert_eq!(parse_configuration(&[1, 2]), None);
        assert_eq!(parse_configuration(&[1, 2, 3, 4]), None);
        assert_eq!(parse_configuration(&[1, 0, 3, 12]), None);
        assert_eq!(parse_configuration(&[1, 0, 0, 10]), None);
        assert_eq!(parse_configuration(&[1, 2, 3, 4, 5]), None);
        for depth in [8, 10] {
            assert_eq!(
                parse_configuration(&[40, 0, 30, depth]),
                Some(Settings {
                    base_q_idx: 40,
                    key_frame_interval: 30,
                    bit_depth: Some(depth),
                })
            );
        }
        let factory = native_av1_video_encoder_factory();
        let mut configuration = super::tests::configuration();
        for invalid in [
            vec![1, 2],
            vec![1, 0, 0],
            vec![1, 2, 3, 4],
            vec![1, 0, 1, 10],
        ] {
            configuration.configuration = invalid;
            assert!(matches!(
                factory.capability(&configuration),
                CodecSupport::InvalidConfiguration { .. }
            ));
        }
        configuration.configuration = vec![1, 0, 30];
        assert!(factory.capability(&configuration).is_supported());
        // A Gray8 stream may say 8 bits; 10 is rejected above.
        configuration.configuration = vec![1, 0, 30, 8];
        assert!(factory.capability(&configuration).is_supported());
    }
}
