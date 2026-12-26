//! Native VP9 encoding: a dependency-free software encoder, and the
//! platform's hardware encoder where the host has one.
//!
//! The software backend encodes VP9 profile 0 (8-bit 4:2:0) and profile 2
//! (10-bit 4:2:0) with key frames and inter frames. The frame encoder is
//! generic over the sample type (see `sample`), and an 8-bit stream codes
//! exactly as it did before 10-bit input was supported. A key frame starts every group of pictures, and each inter
//! frame predicts from the frame before it, so every sample after a key frame
//! up to the next one depends on the samples before it. See `frame` for the
//! coding tools.
//!
//! The encoder buffers the start of each group, up to 60 frames or the whole
//! group if shorter, before coding any of it. It decides from those frames
//! whether the key frame keeps detail for the frames after it (see
//! `lookahead`). So [`VideoEncoder::encode`] returns no samples while a group
//! starts, then all of the buffered ones at once, and
//! [`VideoEncoder::finish`] returns whatever is still buffered.
//!
//! [`VideoEncoderConfig::configuration`] is either empty, which encodes at
//! [`DEFAULT_BASE_Q_IDX`] with a key frame every [`DEFAULT_KEYFRAME_INTERVAL`]
//! frames, a single nonzero `base_q_idx` byte, that byte followed by the key
//! frame interval in frames as a big-endian `u16`, or those three bytes
//! followed by a flags byte whose bit 0 ([`FLAG_ERROR_RESILIENT`]) makes every
//! frame error resilient. See `parse_configuration`. A hardware encoder
//! takes the same configuration without that flag: it is rate controlled by
//! quality, which `base_q_idx` maps onto, instead of to a bitrate.

#[cfg(not(target_arch = "wasm32"))]
pub mod bench;
mod bitwriter;
mod context;
mod dsp;
mod frame;
mod lookahead;
mod sample;
#[doc(hidden)]
pub mod simd;
mod tables;

#[allow(unused_imports)]
use zvidlib_core::*;
// The containers and conformance harness the tests read their fixtures with.
#[cfg(test)]
#[allow(unused_imports)]
use zvidlib_container::*;
#[cfg(test)]
#[allow(unused_imports)]
use zvidlib_vp9_syntax::{key_frame_vpcc, vpcc_from_key_frame};
pub(crate) use zvidlib_vp9_syntax::{pick_level, vpcc_box, vpcc_box_with};

use crate::{
    Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange, EncodedSample,
    EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, FrameSource, HardwarePreference,
    Limits, Orientation, PixelFormat, Result, SampleDependency, VideoDimensions, VideoEncoder,
    VideoEncoderConfig, VideoEncoderFactory, VideoEncoderFormat, VideoFrame,
};
use frame::{CodingTools, Geometry, Picture, SignaledColor};
use lookahead::{CodedFrame, StreamSettings, StreamState};
use sample::Sample;

/// The quantizer index an empty configuration encodes at.
pub const DEFAULT_BASE_Q_IDX: u8 = 80;
/// The key frame interval, in frames, an empty or one-byte configuration uses.
pub const DEFAULT_KEYFRAME_INTERVAL: u16 = 60;
/// The configuration flag that codes every frame error resilient: with the
/// default probabilities, and without the probabilities or motion vectors
/// earlier frames adapted to, so a frame decodes from its reference picture
/// alone.
pub const FLAG_ERROR_RESILIENT: u8 = 1;
/// The widest frame the single-tile-column encoder accepts. VP9 requires more
/// than one tile column above this width.
const MAX_WIDTH: u32 = 4096;

/// Returns the native VP9 profile 0 and profile 2 encoder backend.
///
/// `Avoid` always selects the software encoder, entirely in Rust, for frames
/// up to 4096 pixels wide. For [`CodecProfile::Vp9Profile0`] it encodes 8-bit
/// 4:2:0 from `Yuv420p8`, `Rgba8`, `Bgra8` or `Gray8` frames, converting RGB
/// input to 4:2:0 with the BT.601 matrix in the configured range, and signals
/// BT.601. For [`CodecProfile::Vp9Profile2`] it encodes 10-bit 4:2:0 from
/// `Yuv420p10` frames, or from limited-range `Rgba8` or `Bgra8` converted to
/// 10 bits, with the same key frames, inter frames and configuration. A
/// profile 2 stream signals [`VideoEncoderConfig::color_description`] when
/// it has one: its `vpcC` declares it whole, the bitstream signals the VP9
/// color space of its matrix, and RGB input is converted with that matrix,
/// which has to be BT.601, BT.709 or BT.2020 non-constant luminance.
///
/// `Prefer` and `Require` ask for a hardware encoder: on Windows the GPU
/// vendor's Media Foundation VP9 encoder (for example Intel Quick Sync), which
/// takes `Rgba8`, `Bgra8` or `Yuv420p8` for profile 0 and `Rgba8`, `Bgra8` or
/// `Yuv420p10` for profile 2, and on macOS VideoToolbox's, which takes
/// `Rgba8` or `Bgra8` for profile 0 and `Yuv420p10` for profile 2, in every
/// case limited-range input at even dimensions and no color description for
/// profile 2. Its output is a VP9 stream of the profile asked for, with a
/// `vpcC` built from its first key frame; an encoder whose first key frame is
/// another profile or bit depth is not used. `Prefer` falls back to the
/// software encoder when no hardware encoder is usable, and `Require` reports
/// [`CodecSupport::HardwareUnavailable`] instead. Linux has no hardware
/// encoder yet. [`VideoEncoder::implementation`] and
/// [`VideoEncoder::backend_name`] report which one a created encoder is.
pub fn native_vp9_video_encoder_factory() -> impl VideoEncoderFactory {
    NativeVp9EncoderFactory
}

struct NativeVp9EncoderFactory;

impl VideoEncoderFactory for NativeVp9EncoderFactory {
    fn capability(&self, configuration: &VideoEncoderConfig) -> CodecSupport {
        if configuration.codec != Codec::Vp9 {
            return CodecSupport::UnsupportedCodec;
        }
        if !matches!(
            configuration.profile,
            CodecProfile::Vp9Profile0 | CodecProfile::Vp9Profile2
        ) {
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
        if configuration.codec != Codec::Vp9
            || !matches!(
                configuration.profile,
                CodecProfile::Vp9Profile0 | CodecProfile::Vp9Profile2
            )
        {
            return Err(self.capability(configuration).into_error(&SUPPORT_MESSAGES));
        }
        if configuration.hardware != HardwarePreference::Avoid {
            match platform::create(configuration, limits).and_then(|encoder| {
                hardware_profile_matches(configuration, encoder.config()).map(|()| encoder)
            }) {
                Ok(encoder) => return Ok(encoder),
                Err(error) if configuration.hardware == HardwarePreference::Require => {
                    return Err(error);
                }
                Err(_) => {}
            }
        }
        if configuration.profile == CodecProfile::Vp9Profile2 {
            return Ok(Box::new(NativeVp9Encoder::<u16>::new(
                configuration,
                limits,
            )?));
        }
        Ok(Box::new(NativeVp9Encoder::<u8>::new(
            configuration,
            limits,
        )?))
    }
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
        return Err("VP9 coded dimensions must be nonzero".into());
    }
    if dimensions.width % 2 != 0 || dimensions.height % 2 != 0 {
        return Err("hardware VP9 encoding requires even dimensions".into());
    }
    if configuration.color_range != ColorRange::Limited {
        return Err("hardware VP9 encoding requires limited-range input".into());
    }
    if configuration.timescale == 0 || configuration.frame_duration == 0 {
        return Err("VP9 timescale and frame duration must be nonzero".into());
    }
    let settings = parse_configuration(&configuration.configuration).ok_or(CONFIGURATION_SHAPE)?;
    if settings.error_resilient {
        return Err("hardware VP9 encoders cannot code every frame error resilient".into());
    }
    pick_level(
        dimensions,
        configuration.timescale,
        configuration.frame_duration,
    )
    .ok_or("VP9 dimensions and frame rate exceed level 6.2 limits")?;
    // `base_q_idx` 1 is the finest quantizer and 255 the coarsest.
    let quality = f64::from(255 - settings.base_q_idx) / 254.0;
    // About 0.17 bits a pixel at the default quantizer, rising steeply toward
    // the finest one: 1080p30 at the default declares roughly 10 Mbit/s.
    let bits_per_pixel = 0.05 + 0.25 * quality * quality;
    let pixels_per_second = f64::from(dimensions.width)
        * f64::from(dimensions.height)
        * f64::from(configuration.timescale)
        / f64::from(configuration.frame_duration);
    Ok(HardwareRequest {
        quality,
        nominal_bits_per_second: (pixels_per_second * bits_per_pixel)
            .clamp(100_000.0, f64::from(i32::MAX)) as u32,
        keyframe_interval: u32::from(settings.keyframe_interval),
    })
}

/// Refuses a hardware stream whose `vpcC`, read from its first key frame,
/// is not the profile and bit depth `configuration` asks for: an encoder
/// that takes 10-bit input may still code 8 bits.
fn hardware_profile_matches(
    configuration: &VideoEncoderConfig,
    declared: &EncoderConfig,
) -> Result<()> {
    let (profile, bit_depth) = match configuration.profile {
        CodecProfile::Vp9Profile2 => (2, 10),
        _ => (0, 8),
    };
    let vpcc = &declared.decoder_config;
    if vpcc.get(12) == Some(&profile) && vpcc.get(14).map(|byte| byte >> 4) == Some(bit_depth) {
        return Ok(());
    }
    Err(Error::new(
        ErrorKind::Unsupported,
        format!(
            "hardware VP9 encoding is unavailable (the encoder does not code {bit_depth}-bit \
             profile {profile})"
        ),
    ))
}

/// The hardware encoders, behind one interface so the factory reads the same
/// on every target.
#[cfg(all(feature = "hardware", windows))]
mod platform {
    use crate::{
        CodecProfile, CodecSupport, Error, ErrorKind, Limits, Result, VideoEncoder,
        VideoEncoderConfig,
    };
    use zvidlib_hardware::windows_mf_encoder::{self, MftClass, OutputFormat, Settings};

    /// The Media Foundation request `c` resolves to, or why it cannot be one.
    fn settings(c: &VideoEncoderConfig) -> std::result::Result<Settings, String> {
        let request = super::hardware_request(c)?;
        let profile_2 = c.profile == CodecProfile::Vp9Profile2;
        let settings = Settings {
            format: if profile_2 {
                OutputFormat::Vp9Profile2
            } else {
                OutputFormat::Vp9
            },
            width: c.coded_dimensions.width,
            height: c.coded_dimensions.height,
            input_format: c.input_format,
            timescale: c.timescale,
            frame_duration: c.frame_duration,
            bits_per_second: request.nominal_bits_per_second,
            quality: Some((request.quality * 100.0).round() as u32),
            keyframe_interval: request.keyframe_interval,
            // Profile 0 signals BT.601 whatever it is asked for, as the
            // software encoder does; a profile 2 description the MFT cannot
            // signal leaves the stream to the software encoder.
            color_description: c.color_description.filter(|_| profile_2),
        };
        match settings.unsupported_reason() {
            Some(reason) => Err(reason),
            None => Ok(settings),
        }
    }

    /// Whether a hardware VP9 MFT accepts `c`. Microsoft ships no software
    /// VP9 encoder, and the native one is the fallback in any case.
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
                format!("hardware VP9 encoding is unavailable ({})", error.message()),
            )
        })
    }
}

#[cfg(all(feature = "hardware", target_os = "macos"))]
mod platform {
    use crate::{
        Codec, CodecProfile, CodecSupport, Error, ErrorKind, Limits, PixelFormat, Result,
        VideoEncoder, VideoEncoderConfig,
    };
    use zvidlib_hardware::videotoolbox_encoder::{self, Settings};

    /// The VideoToolbox request `c` resolves to, or why it cannot be one.
    ///
    /// Profile 2 feeds the encoder 10-bit `Yuv420p10` input as P010 pixel
    /// buffers, which a VP9 encoder that codes 10 bits takes; one that does
    /// not opens its stream with a profile 0 key frame, which `create`
    /// refuses.
    fn settings(c: &VideoEncoderConfig) -> std::result::Result<Settings, String> {
        let request = super::hardware_request(c)?;
        if c.profile == CodecProfile::Vp9Profile2 {
            if c.input_format != PixelFormat::Yuv420p10 {
                return Err("VideoToolbox VP9 profile 2 encoding requires Yuv420p10 input".into());
            }
            if c.color_description.is_some() {
                return Err("VideoToolbox VP9 encoding cannot signal a color description".into());
            }
        } else if !matches!(c.input_format, PixelFormat::Rgba8 | PixelFormat::Bgra8) {
            return Err("VideoToolbox VP9 encoding requires Rgba8 or Bgra8 input".into());
        }
        if i32::try_from(c.timescale).is_err() {
            return Err("VideoToolbox VP9 encoding requires a timescale below 2^31".into());
        }
        Ok(Settings {
            bits_per_second: request.nominal_bits_per_second,
            quality: Some(request.quality),
            keyframe_interval: request.keyframe_interval,
        })
    }

    pub(super) fn capability(c: &VideoEncoderConfig) -> bool {
        settings(c).is_ok() && videotoolbox_encoder::is_available(Codec::Vp9, c.coded_dimensions)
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
        if !videotoolbox_encoder::is_available(Codec::Vp9, c.coded_dimensions) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "hardware VP9 encoding is unavailable (VideoToolbox has no hardware VP9 \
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
            "hardware VP9 encoding is unavailable (no platform encoder exists for this target)",
        ))
    }
}

const CONFIGURATION_SHAPE: &str = "the native VP9 encoder's configuration is empty, a nonzero \
                                   base_q_idx byte, that byte and a nonzero big-endian u16 key \
                                   frame interval, or those and a flags byte with only bit 0 \
                                   (error resilient) defined";

fn validate_configuration(configuration: &VideoEncoderConfig) -> CodecSupport {
    if configuration.codec != Codec::Vp9 {
        return CodecSupport::UnsupportedCodec;
    }
    let ten_bit = match configuration.profile {
        CodecProfile::Vp9Profile0 => false,
        CodecProfile::Vp9Profile2 => true,
        _ => return CodecSupport::UnsupportedProfile,
    };
    let dimensions = configuration.coded_dimensions;
    if dimensions.width == 0 || dimensions.height == 0 {
        return invalid_support("VP9 coded dimensions must be nonzero");
    }
    if dimensions.width > MAX_WIDTH || dimensions.height > 65_536 {
        return invalid_support("the native VP9 encoder supports frames up to 4096 pixels wide");
    }
    if ten_bit {
        if !matches!(
            configuration.input_format,
            PixelFormat::Yuv420p10 | PixelFormat::Rgba8 | PixelFormat::Bgra8
        ) {
            return invalid_support(
                "the native VP9 profile 2 encoder requires Yuv420p10, Rgba8 or Bgra8 input",
            );
        }
        if let Err(reason) = stream_color(configuration) {
            return invalid_support(reason);
        }
    } else if !matches!(
        configuration.input_format,
        PixelFormat::Yuv420p8 | PixelFormat::Rgba8 | PixelFormat::Bgra8 | PixelFormat::Gray8
    ) {
        return invalid_support(
            "the native VP9 encoder requires Yuv420p8, Rgba8, Bgra8 or Gray8 input",
        );
    }
    if configuration.timescale == 0 || configuration.frame_duration == 0 {
        return invalid_support("VP9 timescale and frame duration must be nonzero");
    }
    if parse_configuration(&configuration.configuration).is_none() {
        return invalid_support(CONFIGURATION_SHAPE);
    }
    if pick_level(
        dimensions,
        configuration.timescale,
        configuration.frame_duration,
    )
    .is_none()
    {
        return invalid_support("VP9 dimensions and frame rate exceed level 6.2 limits");
    }
    CodecSupport::Supported {
        implementation: CodecImplementation::Software,
    }
}

/// The color a stream signals and converts RGB input with.
#[derive(Clone, Copy, Debug, PartialEq)]
struct StreamColor {
    /// The VP9 `color_space` key frames signal.
    color_space: u8,
    /// The `vpcC`'s ISO/IEC 23091-2 color primaries, transfer
    /// characteristics and matrix coefficients.
    description: (u8, u8, u8),
    /// The luma weights (`Kr`, `Kb`) RGB input is converted with, or `None`
    /// for BT.601.
    weights: Option<(f32, f32)>,
}

/// The color `configuration` signals, or why it cannot be signaled.
///
/// Profile 0 always signals BT.601, which its RGB conversion uses. Profile 2
/// signals [`VideoEncoderConfig::color_description`] when there is one: the
/// `vpcC` (and through it the MP4 `colr` box and the WebM `Colour` element)
/// declares it whole, and the bitstream the VP9 color space of its matrix.
/// Its RGB input is converted with that matrix, which has to be BT.601,
/// BT.709 or BT.2020 non-constant luminance, and has to be limited range.
fn stream_color(
    configuration: &VideoEncoderConfig,
) -> std::result::Result<StreamColor, &'static str> {
    const BT601: StreamColor = StreamColor {
        color_space: SignaledColor::BT601,
        description: (6, 6, 6),
        weights: None,
    };
    if configuration.profile != CodecProfile::Vp9Profile2 {
        return Ok(BT601);
    }
    let rgb = matches!(
        configuration.input_format,
        PixelFormat::Rgba8 | PixelFormat::Bgra8
    );
    if rgb && configuration.color_range != ColorRange::Limited {
        return Err("the native VP9 profile 2 encoder converts only limited-range RGB input");
    }
    let Some(color) = configuration.color_description else {
        return Ok(BT601);
    };
    let matrix = color.matrix_coefficients;
    // ISO/IEC 23091-2 matrix coefficients to the VP9 color space (section
    // 7.2.2) that names them.
    let color_space = match matrix {
        1 => 2, // CS_BT_709
        2 => 0, // CS_UNKNOWN
        5 => 1, // CS_BT_601
        6 => 3, // CS_SMPTE_170
        7 => 4, // CS_SMPTE_240
        9 => 5, // CS_BT_2020
        _ => {
            return Err(
                "VP9 signals only the BT.601, BT.709, SMPTE 170M, SMPTE 240M or BT.2020 \
                        non-constant-luminance matrix coefficients",
            );
        }
    };
    let weights = match zvidlib_color::colorconv::matrix_weights(matrix) {
        Some(weights) => weights,
        None if rgb => {
            return Err(
                "the native VP9 profile 2 encoder converts RGB input only with the \
                        BT.601, BT.709 or BT.2020 non-constant-luminance matrix coefficients",
            );
        }
        None => None,
    };
    Ok(StreamColor {
        color_space,
        description: (
            color.color_primaries,
            color.transfer_characteristics,
            matrix,
        ),
        weights,
    })
}

/// The settings a backend-private configuration selects.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Settings {
    /// The frame header's quantizer index (VP9 section 7.2.9); higher is
    /// smaller and blurrier. Zero, which would select VP9's lossless mode, is
    /// not supported.
    base_q_idx: u8,
    /// A key frame every this many frames; 1 makes every frame a key frame.
    keyframe_interval: u16,
    /// Code every frame error resilient instead of adapting probabilities
    /// from frame to frame.
    error_resilient: bool,
}

/// The backend-private configuration's settings, or `None` when the blob is
/// not one this backend understands.
fn parse_configuration(configuration: &[u8]) -> Option<Settings> {
    let (base_q_idx, keyframe_interval, flags) = match *configuration {
        [] => (DEFAULT_BASE_Q_IDX, DEFAULT_KEYFRAME_INTERVAL, 0),
        [base_q_idx] => (base_q_idx, DEFAULT_KEYFRAME_INTERVAL, 0),
        [base_q_idx, high, low] => (base_q_idx, u16::from_be_bytes([high, low]), 0),
        [base_q_idx, high, low, flags] => (base_q_idx, u16::from_be_bytes([high, low]), flags),
        _ => return None,
    };
    (base_q_idx != 0 && keyframe_interval != 0 && flags & !FLAG_ERROR_RESILIENT == 0).then_some(
        Settings {
            base_q_idx,
            keyframe_interval,
            error_resilient: flags & FLAG_ERROR_RESILIENT != 0,
        },
    )
}

fn invalid_support(reason: &str) -> CodecSupport {
    CodecSupport::InvalidConfiguration {
        reason: reason.into(),
    }
}

const SUPPORT_MESSAGES: CodecSupportMessages = CodecSupportMessages {
    unsupported_codec: "unsupported encoder codec",
    unsupported_profile: "unsupported VP9 encoder profile",
    hardware_unavailable: "no hardware VP9 encoder is available",
};

/// Checks a stream's working memory, at `sample_bytes` a sample, against
/// `limits`.
fn validate_limits(
    dimensions: VideoDimensions,
    limits: &Limits,
    sample_bytes: usize,
) -> Result<()> {
    if dimensions.width > limits.max_width || dimensions.height > limits.max_height {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "VP9 dimensions exceed the configured limits",
        ));
    }
    let aligned =
        u64::from(dimensions.width.div_ceil(8) * 8) * u64::from(dimensions.height.div_ceil(8) * 8);
    // The source, reconstruction and reference pictures at 1.5 bytes a pixel,
    // the filtered copy and superblock-padded copy the loop filter search
    // holds alongside them, plus per-block mode information.
    let working = aligned
        .checked_mul(8 * sample_bytes as u64)
        .and_then(|bytes| bytes.checked_add(64 * 1024))
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "VP9 allocation size overflow"))?;
    if working > limits.max_allocation_bytes {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "VP9 frame exceeds the configured allocation limit",
        ));
    }
    Ok(())
}

/// The most frames the encoder buffers at the start of a group to decide how
/// its key frame is coded: a whole group at the default interval.
const LOOKAHEAD_FRAMES: usize = DEFAULT_KEYFRAME_INTERVAL as usize;

struct NativeVp9Encoder<P: InputSample = u8> {
    declared: EncoderConfig,
    format: VideoEncoderFormat,
    color_range: ColorRange,
    /// The color key frames signal and RGB input is converted with.
    color: StreamColor,
    frame_duration: u32,
    limits: Limits,
    geometry: Geometry,
    base_q_idx: u8,
    keyframe_interval: u64,
    error_resilient: bool,
    /// The partition and transform sizes the frame encoder searches.
    tools: CodingTools,
    /// What the next frame codes from.
    stream: StreamState<P>,
    /// How many frames at the start of a group are buffered before any of
    /// them is coded.
    lookahead: usize,
    /// The buffered start of the current group, from its key frame, with
    /// each picture's frame index.
    pending: Vec<(u64, Picture<P>)>,
    /// The reconstruction of every frame emitted so far, in order.
    #[cfg(test)]
    reconstructions: Vec<Picture<P>>,
    next_index: u64,
    finished: bool,
}

impl<P: InputSample> VideoEncoder for NativeVp9Encoder<P> {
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
            if self.finished {
                return Ok(Vec::new());
            }
            self.finished = true;
            let samples = self.code_pending();
            self.stream = StreamState::default();
            samples
        })
    }
}

impl<P: InputSample> NativeVp9Encoder<P> {
    fn new(configuration: &VideoEncoderConfig, limits: &Limits) -> Result<Self> {
        validate_configuration(configuration).into_result(&SUPPORT_MESSAGES)?;
        if configuration.profile != P::PROFILE {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "the VP9 profile does not match the encoder's bit depth",
            ));
        }
        validate_limits(
            configuration.coded_dimensions,
            limits,
            std::mem::size_of::<P>(),
        )?;
        let color = stream_color(configuration)
            .map_err(|reason| Error::new(ErrorKind::InvalidInput, reason))?;
        let settings = parse_configuration(&configuration.configuration)
            .ok_or_else(|| Error::new(ErrorKind::InvalidInput, CONFIGURATION_SHAPE))?;
        let level = pick_level(
            configuration.coded_dimensions,
            configuration.timescale,
            configuration.frame_duration,
        )
        .ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidInput,
                "VP9 dimensions and frame rate exceed level 6.2 limits",
            )
        })?;
        let full_range = configuration.color_range == ColorRange::Full;
        let geometry = Geometry::new(
            configuration.coded_dimensions.width as usize,
            configuration.coded_dimensions.height as usize,
        );
        Ok(Self {
            declared: EncoderConfig {
                codec: Codec::Vp9,
                timescale: configuration.timescale,
                decoder_config: if P::BIT_DEPTH == 8 {
                    // The bitstream signals CS_BT_601.
                    vpcc_box(level, 1, full_range)
                } else {
                    vpcc_box_with(level, 2, P::BIT_DEPTH, full_range, color.description)
                },
            },
            format: VideoEncoderFormat {
                dimensions: configuration.coded_dimensions,
                pixel_format: configuration.input_format,
            },
            color_range: configuration.color_range,
            color,
            frame_duration: configuration.frame_duration,
            limits: *limits,
            geometry,
            base_q_idx: settings.base_q_idx,
            keyframe_interval: u64::from(settings.keyframe_interval),
            error_resilient: settings.error_resilient,
            tools: CodingTools::ALL,
            stream: StreamState::default(),
            lookahead: lookahead_frames(
                &geometry,
                u64::from(settings.keyframe_interval),
                limits,
                std::mem::size_of::<P>(),
            ),
            pending: Vec::new(),
            #[cfg(test)]
            reconstructions: Vec::new(),
            next_index: 0,
            finished: false,
        })
    }

    fn encode_frame(
        &mut self,
        index: FrameIndex,
        source: FrameSource<'_>,
    ) -> Result<Vec<EncodedSample>> {
        if self.finished {
            return Err(Error::new(
                ErrorKind::InvalidState,
                "cannot encode VP9 frames after finish",
            ));
        }
        if index.0 != self.next_index {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "VP9 input frame indexes must be zero-based and consecutive",
            ));
        }
        let FrameSource::Cpu(source) = source else {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "the native VP9 backend requires CPU frames",
            ));
        };
        let frame = source.frame;
        if frame.dimensions != self.format.dimensions
            || frame.pixel_format != self.format.pixel_format
            || frame.color_range != self.color_range
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "VP9 input frame does not match the configured dimensions, format, and range",
            ));
        }
        let picture = P::picture(
            &self.geometry,
            frame,
            source.orientation,
            self.color.weights,
        )?;
        self.next_index = self
            .next_index
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "VP9 frame index overflow"))?;

        // A group's first frames are buffered until the lookahead is full,
        // then coded together; later frames code as they arrive.
        let key = index.0 % self.keyframe_interval == 0;
        if key || !self.pending.is_empty() {
            let mut samples = if key {
                self.code_pending()?
            } else {
                Vec::new()
            };
            self.pending.push((index.0, picture));
            if self.pending.len() >= self.lookahead {
                samples.extend(self.code_pending()?);
            }
            return Ok(samples);
        }
        let coded = self.stream.code(&self.settings(), &picture, false, false);
        Ok(vec![self.sample(index.0, coded)?])
    }

    fn settings(&self) -> StreamSettings {
        StreamSettings {
            geometry: self.geometry,
            base_q_idx: self.base_q_idx,
            tools: self.tools,
            error_resilient: self.error_resilient,
            full_range: self.color_range == ColorRange::Full,
            color_space: self.color.color_space,
            loop_filter: true,
        }
    }

    /// Codes the buffered start of the group, if any.
    fn code_pending(&mut self) -> Result<Vec<EncodedSample>> {
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }
        let (indexes, pictures): (Vec<u64>, Vec<Picture<P>>) =
            std::mem::take(&mut self.pending).into_iter().unzip();
        let coded = self.stream.code_group_start(&self.settings(), &pictures);
        indexes
            .into_iter()
            .zip(coded)
            .map(|(index, coded)| self.sample(index, coded))
            .collect()
    }

    /// The sample for frame `index`, coded as `coded`.
    fn sample(&mut self, index: u64, coded: CodedFrame<P>) -> Result<EncodedSample> {
        if u64::try_from(coded.data.len()).unwrap_or(u64::MAX) > self.limits.max_allocation_bytes {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "encoded VP9 frame exceeds the configured allocation limit",
            ));
        }
        #[cfg(test)]
        self.reconstructions.push(coded.reconstruction);
        let timestamp = i64::try_from(index)
            .ok()
            .and_then(|value| value.checked_mul(i64::from(self.frame_duration)))
            .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "VP9 timestamp overflow"))?;
        Ok(EncodedSample {
            data: coded.data,
            dts: timestamp,
            pts: timestamp,
            duration: self.frame_duration,
            is_sync: coded.key,
            dependency: if coded.key {
                SampleDependency::INDEPENDENT
            } else {
                SampleDependency::DEPENDENT
            },
        })
    }
}

/// How many frames to buffer at the start of a group: the whole group up to
/// [`LOOKAHEAD_FRAMES`], and no more source pictures than the allocation
/// limit holds.
fn lookahead_frames(
    geometry: &Geometry,
    keyframe_interval: u64,
    limits: &Limits,
    sample_bytes: usize,
) -> usize {
    let picture_bytes =
        (geometry.aligned_width * geometry.aligned_height * 3 / 2 * sample_bytes).max(1) as u64;
    let affordable = (limits.max_allocation_bytes / picture_bytes).max(1);
    LOOKAHEAD_FRAMES
        .min(usize::try_from(keyframe_interval.min(affordable)).unwrap_or(usize::MAX))
        .max(1)
}

/// Checks that a frame's planes hold every row its format and dimensions
/// need.
fn check_planes(frame: &VideoFrame) -> Result<()> {
    let layouts = crate::media::required_plane_layouts(frame.dimensions, frame.pixel_format)?;
    if frame.planes.len() != layouts.len() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "VP9 input frame has the wrong number of planes",
        ));
    }
    for (plane, &(row_bytes, rows)) in frame.planes.iter().zip(&layouts) {
        let required = rows
            .checked_sub(1)
            .and_then(|last| last.checked_mul(plane.stride))
            .and_then(|bytes| bytes.checked_add(row_bytes))
            .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "VP9 plane size overflow"))?;
        if plane.stride < row_bytes || plane.data.len() < required {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "a VP9 input plane is shorter than its stride and height",
            ));
        }
    }
    Ok(())
}

/// The stored row of logical row `row` in a plane `rows` tall.
fn stored_row(orientation: Orientation, row: usize, rows: usize) -> usize {
    match orientation {
        Orientation::TopLeft => row,
        Orientation::BottomLeft => rows - 1 - row,
    }
}

/// Converts a frame to an 8-aligned 4:2:0 picture, replicating the last row
/// and column into the alignment padding.
fn source_picture(
    geometry: &Geometry,
    frame: &VideoFrame,
    orientation: Orientation,
) -> Result<Picture> {
    let (width, height) = (geometry.width, geometry.height);
    let (chroma_width, chroma_height) = (geometry.chroma_width(), geometry.chroma_height());
    check_planes(frame)?;
    let stored = |row: usize, rows: usize| stored_row(orientation, row, rows);

    let mut picture = Picture::new(geometry);
    let full = frame.color_range == ColorRange::Full;
    match frame.pixel_format {
        PixelFormat::Yuv420p8 => {
            for (index, (plane_width, plane_height)) in [
                (width, height),
                (chroma_width, chroma_height),
                (chroma_width, chroma_height),
            ]
            .into_iter()
            .enumerate()
            {
                let input = &frame.planes[index];
                let stride = picture.strides[index];
                for row in 0..plane_height {
                    let start = stored(row, plane_height) * input.stride;
                    picture.planes[index][row * stride..row * stride + plane_width]
                        .copy_from_slice(&input.data[start..start + plane_width]);
                }
            }
        }
        PixelFormat::Gray8 => {
            let input = &frame.planes[0];
            let stride = picture.strides[0];
            for row in 0..height {
                let start = stored(row, height) * input.stride;
                picture.planes[0][row * stride..row * stride + width]
                    .copy_from_slice(&input.data[start..start + width]);
            }
            picture.planes[1].fill(128);
            picture.planes[2].fill(128);
        }
        PixelFormat::Rgba8 | PixelFormat::Bgra8 => {
            let input = &frame.planes[0];
            let bgra = frame.pixel_format == PixelFormat::Bgra8;
            // The BT.601 rows, reordered to the pixels' byte order.
            let order = |mut coefficients: [i32; 3]| {
                if bgra {
                    coefficients.swap(0, 2);
                }
                coefficients
            };
            let (luma, luma_offset, cb, cr) = if full {
                ([77, 150, 29], 0, [-43, -85, 128], [128, -107, -21])
            } else {
                ([66, 129, 25], 16, [-38, -74, 112], [112, -94, -18])
            };
            let (luma, cb, cr) = (order(luma), order(cb), order(cr));
            let row = |y: usize| {
                let start = stored(y, height) * input.stride;
                &input.data[start..start + width * 4]
            };
            let stride = picture.strides[0];
            for y in 0..height {
                simd::luma_row(
                    row(y),
                    luma,
                    luma_offset,
                    &mut picture.planes[0][y * stride..y * stride + width],
                );
            }
            // An odd width's last chroma sample averages the last column with
            // itself, and an odd height's last row averages the last row with
            // itself.
            let mut padded = [Vec::new(), Vec::new()];
            let chroma_stride = picture.strides[1];
            let [_, cb_plane, cr_plane] = &mut picture.planes;
            for y in 0..chroma_height {
                let mut rows = [row(y * 2), row((y * 2 + 1).min(height - 1))];
                if width % 2 == 1 {
                    for (padded, row) in padded.iter_mut().zip(&mut rows) {
                        padded.clear();
                        padded.extend_from_slice(row);
                        padded.extend_from_slice(&row[row.len() - 4..]);
                        *row = padded;
                    }
                }
                let range = y * chroma_stride..y * chroma_stride + chroma_width;
                simd::chroma_row(
                    rows[0],
                    rows[1],
                    cb,
                    cr,
                    &mut cb_plane[range.clone()],
                    &mut cr_plane[range],
                );
            }
        }
        PixelFormat::Rgb8 => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "the native VP9 backend does not accept Rgb8 input",
            ));
        }
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "the native VP9 backend does not accept this pixel format",
            ));
        }
    }

    pad_edges(geometry, &mut picture);
    Ok(picture)
}

/// Replicates a picture's last visible column and row into its 8-aligned
/// padding, so the padding codes cheaply.
fn pad_edges<P: Sample>(geometry: &Geometry, picture: &mut Picture<P>) {
    let (width, height) = (geometry.width, geometry.height);
    let (chroma_width, chroma_height) = (geometry.chroma_width(), geometry.chroma_height());
    for (index, (plane_width, plane_height)) in [
        (width, height),
        (chroma_width, chroma_height),
        (chroma_width, chroma_height),
    ]
    .into_iter()
    .enumerate()
    {
        let stride = picture.strides[index];
        let rows = picture.planes[index].len() / stride;
        let plane = &mut picture.planes[index];
        for row in 0..plane_height {
            let edge = plane[row * stride + plane_width - 1];
            plane[row * stride + plane_width..(row + 1) * stride].fill(edge);
        }
        for row in plane_height..rows {
            plane.copy_within(
                (plane_height - 1) * stride..plane_height * stride,
                row * stride,
            );
        }
    }
}

/// Converts a frame to an 8-aligned 10-bit 4:2:0 picture for profile 2,
/// replicating the last row and column into the alignment padding.
///
/// `Yuv420p10` samples are the low ten bits of little-endian 16-bit words,
/// with anything above 1023 clipped to it. Limited-range RGBA and BGRA input
/// is converted with the BT.601 studio-swing coefficients the 8-bit
/// conversion uses, kept two more bits of, or with `weights`, the luma
/// weights (`Kr`, `Kb`) of the matrix the stream signals: luma spans 64
/// through 940 and chroma 64 through 960. Each chroma sample averages the
/// 2x2 pixels it covers, the last column or row of an odd size averaged with
/// itself.
fn source_picture_10(
    geometry: &Geometry,
    frame: &VideoFrame,
    orientation: Orientation,
    weights: Option<(f32, f32)>,
) -> Result<Picture<u16>> {
    let (width, height) = (geometry.width, geometry.height);
    let (chroma_width, chroma_height) = (geometry.chroma_width(), geometry.chroma_height());
    check_planes(frame)?;
    let stored = |row: usize, rows: usize| stored_row(orientation, row, rows);
    let mut picture = Picture::<u16>::new(geometry);
    match frame.pixel_format {
        PixelFormat::Yuv420p10 => {
            for (index, (plane_width, plane_height)) in [
                (width, height),
                (chroma_width, chroma_height),
                (chroma_width, chroma_height),
            ]
            .into_iter()
            .enumerate()
            {
                let input = &frame.planes[index];
                let stride = picture.strides[index];
                for row in 0..plane_height {
                    let start = stored(row, plane_height) * input.stride;
                    let samples = input.data[start..start + plane_width * 2].chunks_exact(2);
                    for (output, bytes) in picture.planes[index][row * stride..][..plane_width]
                        .iter_mut()
                        .zip(samples)
                    {
                        *output = u16::from_le_bytes([bytes[0], bytes[1]]).min(1023);
                    }
                }
            }
        }
        PixelFormat::Rgba8 | PixelFormat::Bgra8 => {
            let input = &frame.planes[0];
            let order = if frame.pixel_format == PixelFormat::Bgra8 {
                [2, 1, 0]
            } else {
                [0, 1, 2]
            };
            let pixel = |x: usize, y: usize| {
                let start = stored(y, height) * input.stride + x * 4;
                let pixel = &input.data[start..start + 4];
                order.map(|channel| i32::from(pixel[channel]))
            };
            let stride = picture.strides[0];
            let chroma_stride = picture.strides[1];
            let [luma, cb, cr] = &mut picture.planes;
            match weights {
                None => {
                    for y in 0..height {
                        for x in 0..width {
                            let [r, g, b] = pixel(x, y);
                            luma[y * stride + x] = (((66 * r + 129 * g + 25 * b + 32) >> 6) + 64)
                                .clamp(64, 940)
                                as u16;
                        }
                    }
                }
                Some((kr, kb)) => {
                    let kg = 1.0 - kr - kb;
                    for y in 0..height {
                        for x in 0..width {
                            let [r, g, b] = pixel(x, y).map(|value| value as f32);
                            luma[y * stride + x] =
                                (64.0 + (kr * r + kg * g + kb * b) * 876.0 / 255.0)
                                    .round()
                                    .clamp(64.0, 940.0) as u16;
                        }
                    }
                }
            }
            for y in 0..chroma_height {
                for x in 0..chroma_width {
                    // The 2x2 pixels' sums, an odd size's last column or row
                    // counted twice.
                    let mut sums = [0; 3];
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let rgb = pixel((x * 2 + dx).min(width - 1), (y * 2 + dy).min(height - 1));
                        for (sum, value) in sums.iter_mut().zip(rgb) {
                            *sum += value;
                        }
                    }
                    let [r, g, b] = sums;
                    let at = y * chroma_stride + x;
                    match weights {
                        // The sums carry four pixels, so `>> 8` is the
                        // per-pixel `>> 6` of the luma path; `512 << 8`
                        // centers it.
                        None => {
                            cb[at] = ((-38 * r - 74 * g + 112 * b + (512 << 8) + 128) >> 8)
                                .clamp(64, 960) as u16;
                            cr[at] = ((112 * r - 94 * g - 18 * b + (512 << 8) + 128) >> 8)
                                .clamp(64, 960) as u16;
                        }
                        Some((kr, kb)) => {
                            let [r, g, b] = [r, g, b].map(|sum| sum as f32 / 4.0);
                            let value = kr * r + (1.0 - kr - kb) * g + kb * b;
                            let scale = 896.0 / 255.0;
                            cb[at] = (512.0 + (b - value) / (2.0 * (1.0 - kb)) * scale)
                                .round()
                                .clamp(64.0, 960.0) as u16;
                            cr[at] = (512.0 + (r - value) / (2.0 * (1.0 - kr)) * scale)
                                .round()
                                .clamp(64.0, 960.0) as u16;
                        }
                    }
                }
            }
        }
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "the native VP9 profile 2 backend accepts Yuv420p10, Rgba8 or Bgra8 input",
            ));
        }
    }
    pad_edges(geometry, &mut picture);
    Ok(picture)
}

/// The sample types the encoder converts its input frames to.
trait InputSample: Sample {
    /// The VP9 profile a stream of these samples codes.
    const PROFILE: CodecProfile;

    /// `frame` as an encoder picture; `weights` is the luma weights RGB
    /// input is converted with, or `None` for BT.601.
    fn picture(
        geometry: &Geometry,
        frame: &VideoFrame,
        orientation: Orientation,
        weights: Option<(f32, f32)>,
    ) -> Result<Picture<Self>>;
}

impl InputSample for u8 {
    const PROFILE: CodecProfile = CodecProfile::Vp9Profile0;

    fn picture(
        geometry: &Geometry,
        frame: &VideoFrame,
        orientation: Orientation,
        _weights: Option<(f32, f32)>,
    ) -> Result<Picture> {
        source_picture(geometry, frame, orientation)
    }
}

impl InputSample for u16 {
    const PROFILE: CodecProfile = CodecProfile::Vp9Profile2;

    fn picture(
        geometry: &Geometry,
        frame: &VideoFrame,
        orientation: Orientation,
        weights: Option<(f32, f32)>,
    ) -> Result<Picture<u16>> {
        source_picture_10(geometry, frame, orientation, weights)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod profile2_tests;

/// The SIMD dispatch sites in this crate, each with the instruction set it
/// resolves to right now. `zvidlib::simd::active_by_site` reports every crate's
/// sites together and documents what each one covers.
#[doc(hidden)]
#[must_use]
pub fn simd_sites() -> Vec<(&'static str, zvidlib_core::SimdIsa)> {
    vec![("vp9_encode", from_vp9_encode_isa(simd::isa()))]
}

fn from_vp9_encode_isa(isa: simd::Isa) -> zvidlib_core::SimdIsa {
    use simd::Isa;
    use zvidlib_core::SimdIsa;
    match isa {
        Isa::Scalar => SimdIsa::Scalar,
        #[cfg(target_arch = "x86_64")]
        Isa::Sse41 => SimdIsa::Sse41,
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => SimdIsa::Avx2,
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => SimdIsa::Neon,
    }
}
