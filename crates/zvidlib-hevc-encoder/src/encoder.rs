#[cfg(test)]
use super::engine::encoder::rdo::DistortionBackend;
use super::engine::{
    encoder::{
        lossy::{
            Prediction, ReferencePicture, encode_idr_residual_au_reordered,
            encode_inter_residual_au,
        },
        pcm::encode_idr_pcm_au,
        ratecontrol::{PictureKind, RateController},
        rdo::{DecisionConfig, decide_picture},
        recon::{ReconConfig, ReconstructedPicture, SourcePlanes, reconstruct_picture},
        sample::{RextSample, Sample},
    },
    nal::collect_nal_units,
    sps::SeqParameterSet,
};
use crate::video_signal::{VideoSignal, matrix_weights, rgba_to_yuv420_with, with_video_signal};
use crate::{
    Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange, EncodedSample,
    EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, FrameSource, HardwarePreference,
    Limits, PixelFormat, Result, SampleDependency, VideoEncoder, VideoEncoderConfig,
    VideoEncoderFactory, VideoEncoderFormat,
};
use zvidlib_hevc_syntax::encoder::nal::nal_unit;

/// Returns the HEVC Main, Main 10 and Range Extensions encoder factory.
///
/// [`VideoEncoderConfig::configuration`] selects the operating point: empty
/// for lossless PCM, one `SliceQpY` byte in `0..=51` for a fixed quantizer, or
/// four big-endian bytes of target bitrate in bits a second. Either lossy form
/// may be followed by four big-endian bytes of keyframe interval in frames
/// (zero, or leaving them out, meaning one second). The software encoder
/// codes an IDR picture at each keyframe and motion-compensated P and B
/// pictures between them; an interval of one makes every picture an IDR
/// picture.
///
/// Lossy streams put two B pictures between consecutive anchor (I or P)
/// pictures. Each anchor is coded before the B pictures shown ahead of it, so
/// samples come out in decoding order: their decode times count up one frame
/// duration a sample from zero and their presentation times are the input
/// frames' own, so `Mp4Muxer` writes a `ctts` box of signed composition
/// offsets and the track starts at time zero, alongside its audio. The
/// encoder holds up to two frames back until the anchor after them arrives,
/// a keyframe starts, or [`VideoEncoder::finish`]; only IDR pictures are sync
/// samples.
///
/// `Avoid` always selects the dependency-free software encoder, which takes
/// every operating point. `Prefer` and `Require` ask for a platform encoder,
/// which serves the target-bitrate configurations: on Windows that is the GPU
/// vendor's hardware Media Foundation encoder (NVENC, Quick Sync or AMF), and on macOS VideoToolbox's
/// hardware encoder, which takes limited-range `Rgba8` or `Bgra8` input at
/// even dimensions and converts it to YCbCr on the media engine. `Prefer`
/// falls back - on Windows to Microsoft's software Media Foundation encoder
/// first - to the native one; `Require` reports
/// [`CodecSupport::HardwareUnavailable`] instead. Linux has no platform
/// encoder yet, so there `Prefer` is the native encoder and `Require` is
/// unavailable. [`VideoEncoder::implementation`] and
/// [`VideoEncoder::backend_name`] report which one a created encoder is.
///
/// [`CodecProfile::HevcMain10`] codes 10-bit samples, from
/// [`PixelFormat::Yuv420p10`] input or from limited-range `Rgba8` or `Bgra8`
/// input. The software encoder takes it at every operating point, converting
/// RGB input to 10-bit 4:2:0; its streams signal Main 10 and 10-bit depth in
/// their parameter sets and `hvcC`, the lossless PCM point keeps all ten
/// bits, and the target-bitrate point may pick a `SliceQpY` as fine as -12.
/// `Prefer` and `Require` ask the hardware for target-bitrate Main 10:
/// VideoToolbox on Macs whose media engine encodes it, and the hardware Media
/// Foundation encoders that offer it. Without one, `Prefer` falls back to the
/// software encoder (never to Microsoft's software MFT) and `Require` reports
/// [`CodecSupport::HardwareUnavailable`].
///
/// [`CodecProfile::HevcRext`] codes the Format Range Extensions profiles in
/// the software encoder, at every operating point: Main 12 from
/// [`PixelFormat::Yuv420p12`], Main 4:2:2 10 and 12 from `Yuv422p10` and
/// `Yuv422p12`, Main 4:4:4 10 and 12 from `Yuv444p10` and `Yuv444p12`, and
/// 8-bit Main 4:4:4 from limited-range `Rgba8` or `Bgra8`, converted to YCbCr
/// with full-resolution chroma. Its streams declare `general_profile_idc` 4
/// with the profile's constraint flags in their parameter sets and `hvcC`, and
/// the lossless PCM point keeps every sample at the full depth. `Prefer` and
/// `Require` ask the hardware for target-bitrate Main 4:2:2 10 (from
/// `Yuv422p10`), Main 4:4:4 10 (from `Yuv444p10`) and 8-bit Main 4:4:4 (from
/// `Rgba8` or `Bgra8`): VideoToolbox on Macs whose media engine encodes the
/// profile, and the hardware Media Foundation encoders that offer it. A
/// platform stream whose `hvcC` does not declare the requested profile,
/// chroma format and depth is refused, never handed out as Main. Without
/// one, and for the 12-bit profiles and the other operating points, `Prefer`
/// is the software encoder and `Require` reports
/// [`CodecSupport::HardwareUnavailable`]; any other input format is
/// [`CodecSupport::UnsupportedProfile`].
///
/// [`VideoEncoderConfig::color_description`] is written into the SPS VUI
/// with the configuration's range, and RGB input is converted with its
/// matrix: BT.601 (or unspecified), BT.709 or BT.2020 non-constant
/// luminance, any other being an invalid configuration. VideoToolbox signals
/// BT.709 or BT.2020 primaries and the BT.709, PQ or HLG transfer; Media
/// Foundation signals any primaries and transfer, rewriting the SPS VUI its
/// encoder writes, with the same three matrices. `None` leaves the stream
/// unsignaled.
pub fn native_hevc_video_encoder_factory() -> impl VideoEncoderFactory {
    HevcEncoderFactory
}
struct HevcEncoderFactory;

impl VideoEncoderFactory for HevcEncoderFactory {
    fn capability(&self, c: &VideoEncoderConfig) -> CodecSupport {
        if c.codec != Codec::Hevc {
            return CodecSupport::UnsupportedCodec;
        }
        if c.profile == CodecProfile::HevcRext {
            return rext_capability(c);
        }
        if !matches!(c.profile, CodecProfile::HevcMain | CodecProfile::HevcMain10) {
            return CodecSupport::UnsupportedProfile;
        }
        if c.hardware != HardwarePreference::Avoid {
            if let Some(implementation) = platform::capability(c) {
                return CodecSupport::Supported { implementation };
            }
            if c.hardware == HardwarePreference::Require {
                return platform::unavailable(c);
            }
        }
        native_capability(c)
    }
    fn create(&self, c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
        if c.codec == Codec::Hevc && c.profile == CodecProfile::HevcRext {
            return create_rext(c, limits);
        }
        if c.codec != Codec::Hevc
            || !matches!(c.profile, CodecProfile::HevcMain | CodecProfile::HevcMain10)
        {
            return Err(support_error(self.capability(c)));
        }
        if c.hardware != HardwarePreference::Avoid {
            match platform::create(c, limits) {
                Ok(encoder) => return Ok(encoder),
                Err(error) if c.hardware == HardwarePreference::Require => return Err(error),
                Err(_) => {}
            }
        }
        match c.profile {
            CodecProfile::HevcMain10 => create_native::<u16>(c, limits),
            _ => create_native::<u8>(c, limits),
        }
    }
}

/// The Format Range Extensions sample type a [`CodecProfile::HevcRext`]
/// configuration's input format is coded as, by its bit depth and chroma
/// format: Main 12, Main 4:2:2 10 and 12, and Main 4:4:4 10 and 12 from the
/// planar 16-bit YUV formats, and Main 4:4:4 from 8-bit `Rgba8` or `Bgra8`,
/// converted at full chroma resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RextFormat {
    Main12,
    Main422_10,
    Main422_12,
    Main444,
    Main444_10,
    Main444_12,
}

impl RextFormat {
    fn of(format: PixelFormat) -> Option<Self> {
        Some(match format {
            PixelFormat::Yuv420p12 => Self::Main12,
            PixelFormat::Yuv422p10 => Self::Main422_10,
            PixelFormat::Yuv422p12 => Self::Main422_12,
            PixelFormat::Rgba8 | PixelFormat::Bgra8 => Self::Main444,
            PixelFormat::Yuv444p10 => Self::Main444_10,
            PixelFormat::Yuv444p12 => Self::Main444_12,
            _ => return None,
        })
    }
}

type Main12 = RextSample<12, 1>;
type Main422_10 = RextSample<10, 2>;
type Main422_12 = RextSample<12, 2>;
type Main444 = RextSample<8, 3>;
type Main444_10 = RextSample<10, 3>;
type Main444_12 = RextSample<12, 3>;

/// What the factory can do with a [`CodecProfile::HevcRext`] configuration.
///
/// `Prefer` and `Require` ask the platform encoder for target-bitrate Main
/// 4:2:2 10, Main 4:4:4 10 and 8-bit Main 4:4:4 where the host's hardware
/// codes them: VideoToolbox on Macs whose media engine does, and hardware
/// Media Foundation encoders that offer the profile. Without one - and for
/// every other Range Extensions format or operating point - `Prefer` selects
/// the software encoder and `Require` reports
/// [`CodecSupport::HardwareUnavailable`]. An input format that is no Range
/// Extensions profile's - 8-bit or 10-bit 4:2:0, which are Main and Main 10,
/// or any other - is [`CodecSupport::UnsupportedProfile`].
fn rext_capability(c: &VideoEncoderConfig) -> CodecSupport {
    if RextFormat::of(c.input_format).is_none() {
        return CodecSupport::UnsupportedProfile;
    }
    if c.hardware != HardwarePreference::Avoid {
        if let Some(implementation) = platform::capability(c) {
            return CodecSupport::Supported { implementation };
        }
        if c.hardware == HardwarePreference::Require {
            return CodecSupport::HardwareUnavailable;
        }
    }
    native_capability(c)
}

fn create_rext(c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
    let Some(format) = RextFormat::of(c.input_format) else {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "HEVC Range Extensions encoding takes Yuv420p12, Yuv422p10, Yuv422p12, Yuv444p10, \
             Yuv444p12, RGBA8 or BGRA8 input",
        ));
    };
    if c.hardware != HardwarePreference::Avoid {
        match platform::create(c, limits) {
            Ok(encoder) => return Ok(encoder),
            Err(error) if c.hardware == HardwarePreference::Require => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    format!(
                        "hardware HEVC Range Extensions encoding is unavailable ({})",
                        error.message()
                    ),
                ));
            }
            Err(_) => {}
        }
    }
    match format {
        RextFormat::Main12 => create_native::<Main12>(c, limits),
        RextFormat::Main422_10 => create_native::<Main422_10>(c, limits),
        RextFormat::Main422_12 => create_native::<Main422_12>(c, limits),
        RextFormat::Main444 => create_native::<Main444>(c, limits),
        RextFormat::Main444_10 => create_native::<Main444_10>(c, limits),
        RextFormat::Main444_12 => create_native::<Main444_12>(c, limits),
    }
}

/// What the dependency-free software encoder can do with `c`.
fn native_capability(c: &VideoEncoderConfig) -> CodecSupport {
    if c.profile == CodecProfile::HevcRext {
        if c.color_range != ColorRange::Limited {
            return invalid("native HEVC Range Extensions encoding requires limited-range input");
        }
    } else if c.profile == CodecProfile::HevcMain10 {
        if !matches!(
            c.input_format,
            PixelFormat::Yuv420p10 | PixelFormat::Rgba8 | PixelFormat::Bgra8
        ) {
            return invalid(
                "native HEVC Main 10 encoding requires Yuv420p10, RGBA8 or BGRA8 input",
            );
        }
        if c.color_range != ColorRange::Limited {
            return invalid("native HEVC Main 10 encoding requires limited-range input");
        }
    } else {
        if c.input_format != PixelFormat::Rgba8 {
            return invalid("native HEVC Main encoding requires RGBA8 input");
        }
        if c.color_range != ColorRange::Limited {
            return invalid("native HEVC Main encoding requires limited-range input");
        }
    }
    if parse_operating_point(&c.configuration).is_none() {
        return invalid(OPERATING_POINT_HELP);
    }
    if let Some(color) = c.color_description
        && matrix_weights(color.matrix_coefficients).is_none()
    {
        return invalid(
            "native HEVC encoding converts RGBA8 input only with the BT.601, BT.709 or BT.2020 \
             non-constant-luminance matrix coefficients",
        );
    }
    if c.timescale == 0 || c.frame_duration == 0 {
        return invalid("native HEVC encoding requires nonzero timescale and frame duration");
    }
    if c.coded_dimensions.width % 16 != 0 || c.coded_dimensions.height % 16 != 0 {
        return invalid("native HEVC encoding requires dimensions divisible by 16");
    }
    CodecSupport::Supported {
        implementation: CodecImplementation::Software,
    }
}

fn create_native<S: EncoderSample>(
    c: &VideoEncoderConfig,
    limits: &Limits,
) -> Result<Box<dyn VideoEncoder>> {
    let support = native_capability(c);
    if !support.is_supported() {
        return Err(support_error(support));
    }
    let d = c.coded_dimensions;
    let pixels = u64::from(d.width)
        .checked_mul(u64::from(d.height))
        .ok_or_else(|| limit("HEVC frame dimensions overflow"))?;
    // Four pictures' worth of samples: luma and the two chroma planes, 1.5
    // samples a pixel at 4:2:0, 2 at 4:2:2 and 3 at 4:4:4.
    let samples_per_4_pixels = 4 + (8u64 >> (S::CHROMA_SHIFT_X + S::CHROMA_SHIFT_Y));
    if d.width > limits.max_width
        || d.height > limits.max_height
        || pixels
            .checked_mul(samples_per_4_pixels * size_of::<S>() as u64)
            .ok_or_else(|| limit("HEVC frame allocation overflows"))?
            > limits.max_allocation_bytes
    {
        return Err(limit("HEVC frame exceeds configured allocation limit"));
    }
    let operating_point = parse_operating_point(&c.configuration)
        .ok_or_else(|| invalid_input(OPERATING_POINT_HELP))?;
    // A target bitrate leaves the QP to rate control, which needs the
    // frame rate the configuration declares and the picture it is
    // spreading the budget over.
    let keyframe_interval = keyframe_frames(operating_point, c.timescale, c.frame_duration);
    let b_pictures = match operating_point {
        OperatingPoint::LosslessPcm => 0,
        _ => B_PICTURES,
    };
    let mode = EncoderMode::new(
        operating_point,
        c.timescale,
        c.frame_duration,
        pixels,
        keyframe_interval,
        b_pictures,
        S::MIN_QP,
    );
    let (y, cb, cr) = S::blank_planes(d.width as usize, d.height as usize);
    // The declared `hvcC` has to carry the parameter sets the samples
    // actually reference, so probe with the writer this encoder will use
    // rather than always the PCM one. The two writers agree on every
    // parameter set at this fixed geometry today, but that is their
    // coincidence to keep, not something the factory should assume.
    let au = encode_picture::<S>(
        mode.writer(),
        &y,
        &cb,
        &cr,
        d.width as usize,
        d.height as usize,
        CodedPicture::Idr {
            b_pictures: b_pictures as u32,
        },
    )?
    .0;
    Ok(Box::new(HevcEncoder::<S> {
        configuration: c.clone(),
        mode,
        config: EncoderConfig {
            codec: Codec::Hevc,
            timescale: c.timescale,
            decoder_config: hvcc_box_signaling(
                &au,
                c.color_description.map(|color| VideoSignal {
                    color,
                    range: c.color_range,
                }),
            )?,
        },
        next_index: 0,
        next_decode: 0,
        finished: false,
        limits: *limits,
        anchor: None,
        previous_anchor: None,
        pending: Vec::new(),
        keyframe_interval,
        b_pictures,
    }))
}

/// B pictures between consecutive anchor (I or P) pictures of a lossy
/// stream. Two buys more quality per byte than one on the moving sequences
/// `lossy::inter`'s tests measure, while a third adds little and holds back
/// one more frame.
const B_PICTURES: u64 = 2;

/// The keyframe interval `point` asks for, in pictures: what it names, one
/// second (rounded up to a whole picture) for zero, and one for the lossless
/// PCM writer, which codes no P pictures. Held below `2^31` so a picture's
/// `PicOrderCntVal`, counted from its IDR picture, stays in range.
fn keyframe_frames(point: OperatingPoint, timescale: u32, frame_duration: u32) -> u64 {
    let requested = match point {
        OperatingPoint::LosslessPcm => return 1,
        OperatingPoint::Lossy {
            keyframe_interval, ..
        }
        | OperatingPoint::TargetBitrate {
            keyframe_interval, ..
        } => keyframe_interval,
    };
    let frames = match requested {
        0 => timescale.div_ceil(frame_duration.max(1)),
        frames => frames,
    };
    u64::from(frames).clamp(1, i32::MAX as u64)
}

/// The platform encoders, behind one interface so the factory reads the same
/// on every target.
#[cfg(all(feature = "hardware", windows))]
mod platform {
    use super::super::windows_mf_encoder::{self, MftClass, OutputFormat, Settings};
    use super::{OperatingPoint, parse_operating_point};
    use crate::{
        CodecImplementation, CodecProfile, CodecSupport, ColorRange, Error, ErrorKind,
        HardwarePreference, Limits, PixelFormat, Result, VideoEncoder, VideoEncoderConfig,
    };

    /// The Media Foundation request `c` resolves to, or why it cannot be one.
    fn settings(c: &VideoEncoderConfig) -> std::result::Result<Settings, String> {
        let Some(OperatingPoint::TargetBitrate {
            bits_per_second,
            keyframe_interval,
        }) = parse_operating_point(&c.configuration)
        else {
            return Err(
                "hardware HEVC encoding requires a target-bitrate configuration: four \
                 big-endian bytes of bits a second, optionally followed by four big-endian \
                 bytes of keyframe interval in frames"
                    .into(),
            );
        };
        if c.color_range != ColorRange::Limited {
            return Err("Media Foundation HEVC encoding requires limited-range input".into());
        }
        let format = match (c.profile, c.input_format) {
            (CodecProfile::HevcMain10, _) => OutputFormat::HevcMain10,
            (CodecProfile::HevcRext, PixelFormat::Yuv422p10) => OutputFormat::HevcMain422_10,
            (CodecProfile::HevcRext, PixelFormat::Yuv444p10) => OutputFormat::HevcMain444_10,
            (CodecProfile::HevcRext, PixelFormat::Rgba8 | PixelFormat::Bgra8) => {
                OutputFormat::HevcMain444
            }
            (CodecProfile::HevcRext, _) => {
                return Err(
                    "Media Foundation HEVC Range Extensions encoding requires Yuv422p10, \
                     Yuv444p10, Rgba8 or Bgra8 input"
                        .into(),
                );
            }
            _ => OutputFormat::Hevc,
        };
        let settings = Settings {
            format,
            width: c.coded_dimensions.width,
            height: c.coded_dimensions.height,
            input_format: c.input_format,
            timescale: c.timescale,
            frame_duration: c.frame_duration,
            bits_per_second,
            quality: None,
            keyframe_interval: match keyframe_interval {
                // One second, rounded up to a whole frame.
                0 => c.timescale.div_ceil(c.frame_duration.max(1)).max(1),
                frames => frames,
            },
            color_description: c.color_description,
        };
        match settings.unsupported_reason() {
            Some(reason) => Err(reason),
            None => Ok(settings),
        }
    }

    /// The Media Foundation encoders a preference allows, in order. Main 10
    /// and the Range Extensions profiles are only asked of the hardware ones;
    /// without one, `Prefer` falls back to the native encoder.
    fn classes(c: &VideoEncoderConfig) -> &'static [MftClass] {
        if c.hardware == HardwarePreference::Prefer && c.profile == CodecProfile::HevcMain {
            &[MftClass::Hardware, MftClass::Software]
        } else {
            &[MftClass::Hardware]
        }
    }

    pub(super) fn capability(c: &VideoEncoderConfig) -> Option<CodecImplementation> {
        let settings = settings(c).ok()?;
        windows_mf_encoder::first_capable(settings, classes(c))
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
        windows_mf_encoder::create_first(settings, classes(c), limits, "hardware HEVC encoding")
    }
}

#[cfg(all(feature = "hardware", target_os = "macos"))]
mod platform {
    use super::super::videotoolbox_encoder::{self, Settings};
    use super::{OperatingPoint, parse_operating_point};
    use crate::{
        Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange, Error, ErrorKind,
        Limits, PixelFormat, Result, VideoEncoder, VideoEncoderConfig,
    };

    /// The VideoToolbox request `c` resolves to, or why it cannot be one.
    ///
    /// Input must be limited-range `Rgba8` or `Bgra8` - what a camera or a
    /// renderer produces, which the media engine converts to YCbCr itself -
    /// or, for Main 10, `Yuv420p10` as well, at even dimensions for 4:2:0, on a clock and at a rate VideoToolbox's
    /// 32-bit `CMTime` timescale and `SInt32` properties can carry.
    fn settings(c: &VideoEncoderConfig) -> std::result::Result<Settings, &'static str> {
        let Some(OperatingPoint::TargetBitrate {
            bits_per_second,
            keyframe_interval,
        }) = parse_operating_point(&c.configuration)
        else {
            return Err(
                "hardware HEVC encoding requires a target-bitrate configuration: four \
                 big-endian bytes of bits a second, optionally followed by four big-endian \
                 bytes of keyframe interval in frames",
            );
        };
        match (c.profile, c.input_format) {
            (_, PixelFormat::Rgba8 | PixelFormat::Bgra8)
            | (CodecProfile::HevcMain10, PixelFormat::Yuv420p10)
            | (CodecProfile::HevcRext, PixelFormat::Yuv422p10 | PixelFormat::Yuv444p10) => {}
            (CodecProfile::HevcMain10, _) => {
                return Err(
                    "VideoToolbox HEVC Main 10 encoding requires Rgba8, Bgra8 or Yuv420p10 input",
                );
            }
            (CodecProfile::HevcRext, _) => {
                return Err(
                    "VideoToolbox HEVC Range Extensions encoding requires Yuv422p10, Yuv444p10, \
                     Rgba8 or Bgra8 input",
                );
            }
            _ => return Err("VideoToolbox HEVC encoding requires Rgba8 or Bgra8 input"),
        }
        if c.color_range != ColorRange::Limited {
            return Err("VideoToolbox HEVC encoding requires limited-range input");
        }
        if c.timescale == 0 || c.frame_duration == 0 || i32::try_from(c.timescale).is_err() {
            return Err(
                "VideoToolbox HEVC encoding requires a nonzero frame duration and a nonzero \
                 timescale below 2^31",
            );
        }
        if c.coded_dimensions.width % 2 != 0 || c.coded_dimensions.height % 2 != 0 {
            return Err("VideoToolbox HEVC encoding requires even dimensions");
        }
        if let Some(color) = c.color_description
            && !videotoolbox_encoder::supports_color_description(color)
        {
            return Err(
                "VideoToolbox HEVC encoding signals only BT.709 or BT.2020 primaries, the \
                 BT.709, PQ or HLG transfer, and the BT.601, BT.709 or BT.2020 matrix",
            );
        }
        let keyframe_interval = match keyframe_interval {
            // One second, rounded up to a whole frame.
            0 => c.timescale.div_ceil(c.frame_duration).max(1),
            frames => frames,
        };
        if i32::try_from(bits_per_second).is_err() || i32::try_from(keyframe_interval).is_err() {
            return Err("VideoToolbox HEVC bitrate and keyframe interval must be below 2^31");
        }
        Ok(Settings {
            bits_per_second,
            quality: None,
            keyframe_interval,
        })
    }

    /// Whether the host's hardware codes `c`'s profile at its size: for a
    /// Range Extensions configuration, the profile its input format is
    /// coded as.
    fn available(c: &VideoEncoderConfig) -> bool {
        match c.profile {
            CodecProfile::HevcRext => {
                videotoolbox_encoder::is_rext_available(c.input_format, c.coded_dimensions)
            }
            profile => {
                videotoolbox_encoder::is_profile_available(Codec::Hevc, profile, c.coded_dimensions)
            }
        }
    }

    pub(super) fn capability(c: &VideoEncoderConfig) -> Option<CodecImplementation> {
        settings(c).ok()?;
        available(c).then_some(CodecImplementation::Hardware)
    }

    /// Why `Require` cannot be met: a configuration VideoToolbox cannot take
    /// is invalid, and one it would take on a host without the hardware is
    /// unavailable.
    pub(super) fn unavailable(c: &VideoEncoderConfig) -> CodecSupport {
        match settings(c) {
            Err(reason) => CodecSupport::InvalidConfiguration {
                reason: reason.into(),
            },
            Ok(_) => CodecSupport::HardwareUnavailable,
        }
    }

    pub(super) fn create(c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
        let settings = settings(c).map_err(|reason| Error::new(ErrorKind::InvalidInput, reason))?;
        if !available(c) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                match c.profile {
                    CodecProfile::HevcRext => {
                        "hardware HEVC Range Extensions encoding is unavailable (VideoToolbox \
                         has no hardware encoder for this profile and size)"
                    }
                    CodecProfile::HevcMain10 => {
                        "hardware HEVC Main 10 encoding is unavailable (VideoToolbox has no \
                         hardware HEVC Main 10 encoder for this size)"
                    }
                    _ => {
                        "hardware HEVC encoding is unavailable (VideoToolbox has no hardware \
                         HEVC encoder for this size)"
                    }
                },
            ));
        }
        videotoolbox_encoder::create(c, limits, settings)
    }
}

#[cfg(not(all(feature = "hardware", any(windows, target_os = "macos"))))]
mod platform {
    use crate::{
        CodecImplementation, CodecSupport, Error, ErrorKind, Limits, Result, VideoEncoder,
        VideoEncoderConfig,
    };

    pub(super) fn capability(_: &VideoEncoderConfig) -> Option<CodecImplementation> {
        None
    }

    pub(super) fn unavailable(_: &VideoEncoderConfig) -> CodecSupport {
        CodecSupport::HardwareUnavailable
    }

    pub(super) fn create(_: &VideoEncoderConfig, _: &Limits) -> Result<Box<dyn VideoEncoder>> {
        Err(Error::new(
            ErrorKind::Unsupported,
            "hardware HEVC encoding is unavailable (no platform encoder exists for this target)",
        ))
    }
}
struct HevcEncoder<S: EncoderSample> {
    configuration: VideoEncoderConfig,
    /// Which writer every sample goes through and, at the target-bitrate
    /// operating point, the rate control that keeps choosing its QP. Decided
    /// once at creation from [`VideoEncoderConfig::configuration`].
    mode: EncoderMode,
    config: EncoderConfig,
    next_index: u64,
    /// The decoding position of the next coded picture.
    next_decode: u64,
    finished: bool,
    limits: Limits,
    /// The latest anchor (I or P) picture as a *decoder* would hold it:
    /// prediction plus coded residual, with the in-loop filters applied per
    /// [`ReconConfig`], and its `PicOrderCntVal`. The mode search predicts
    /// from this, never from the source picture it was handed — see
    /// [`super::engine::encoder::recon`] — and the next anchor and the B
    /// pictures before it read it.
    anchor: Option<(ReconstructedPicture<S>, i32)>,
    /// The anchor before [`Self::anchor`], which the B pictures between the
    /// two predict from as their list-0 reference.
    previous_anchor: Option<(ReconstructedPicture<S>, i32)>,
    /// Converted input frames waiting for the anchor after them, with their
    /// indexes.
    pending: Vec<(u64, Planes<S>)>,
    /// Pictures from one IDR picture to the next: each picture whose index is
    /// a multiple of this is an IDR picture, and the rest are P and B
    /// pictures.
    keyframe_interval: u64,
    /// The most B pictures between two anchors: [`B_PICTURES`] for a lossy
    /// stream, and 0 for the PCM writer's all-IDR one.
    b_pictures: u64,
}

/// One frame's planar 4:2:0 samples at the stream's depth: Y, Cb, Cr.
type Planes<S> = (Vec<S>, Vec<S>, Vec<S>);

/// How a frame is coded once its turn in decoding order comes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameKind {
    Idr,
    P,
    B,
}

impl<S: EncoderSample> VideoEncoder for HevcEncoder<S> {
    fn config(&self) -> &EncoderConfig {
        &self.config
    }
    fn format(&self) -> VideoEncoderFormat {
        VideoEncoderFormat {
            dimensions: self.configuration.coded_dimensions,
            pixel_format: self.configuration.input_format,
        }
    }
    fn encode<'a>(
        &'a mut self,
        index: FrameIndex,
        source: FrameSource<'a>,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move {
            if self.finished {
                return Err(Error::new(
                    ErrorKind::InvalidState,
                    "cannot encode HEVC frames after finish",
                ));
            }
            if index.0 != self.next_index {
                return Err(invalid_input(
                    "HEVC encoder frame indexes must be consecutive and start at zero",
                ));
            }
            let source = match source {
                FrameSource::Cpu(source) => source,
                FrameSource::Graphics(_) => {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "native HEVC encoder requires a CPU frame source",
                    ));
                }
            };
            let frame = source.frame;
            if frame.dimensions != self.configuration.coded_dimensions
                || frame.pixel_format != self.configuration.input_format
                || frame.color_range != ColorRange::Limited
            {
                return Err(invalid_input(
                    "HEVC input frame does not match the configured limited-range format",
                ));
            }
            // The configured matrix, for RGB input; `None` is BT.601.
            let weights = self
                .configuration
                .color_description
                .and_then(|color| matrix_weights(color.matrix_coefficients).flatten());
            let planes = S::planes(frame, source.orientation, weights)?;
            self.next_index += 1;
            let mut order = Vec::new();
            if index.0 % self.keyframe_interval == 0 {
                // Frames waiting for an anchor take the last one before the
                // key frame: B pictures never predict across an IDR picture.
                order = self.flush();
                order.push((index.0, planes, FrameKind::Idr));
            } else if self.b_pictures == 0 {
                order.push((index.0, planes, FrameKind::P));
            } else {
                self.pending.push((index.0, planes));
                if self.pending.len() as u64 > self.b_pictures {
                    order = self.flush();
                }
            }
            self.code_all(order)
        })
    }
    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move {
            if self.finished {
                return Ok(Vec::new());
            }
            self.finished = true;
            let order = self.flush();
            self.code_all(order)
        })
    }
}

impl<S: EncoderSample> HevcEncoder<S> {
    /// The waiting frames in coding order: the last as a P anchor, then the
    /// others as the B pictures shown before it.
    fn flush(&mut self) -> Vec<(u64, Planes<S>, FrameKind)> {
        let mut pending = std::mem::take(&mut self.pending);
        let Some((index, anchor)) = pending.pop() else {
            return Vec::new();
        };
        let mut order = vec![(index, anchor, FrameKind::P)];
        order.extend(
            pending
                .into_iter()
                .map(|(index, planes)| (index, planes, FrameKind::B)),
        );
        order
    }

    fn code_all(&mut self, order: Vec<(u64, Planes<S>, FrameKind)>) -> Result<Vec<EncodedSample>> {
        order
            .into_iter()
            .map(|(index, planes, kind)| self.code(index, &planes, kind))
            .collect()
    }

    /// Code input frame `index` as the next sample in decoding order.
    fn code(&mut self, index: u64, planes: &Planes<S>, kind: FrameKind) -> Result<EncodedSample> {
        let (y, cb, cr) = planes;
        let d = self.configuration.coded_dimensions;
        // `PicOrderCntVal`, counted from the keyframe interval's IDR picture.
        // `keyframe_frames` holds the interval below 2^31.
        let poc = (index % self.keyframe_interval) as i32;
        fn reference<S: Sample>(
            (picture, poc): &(ReconstructedPicture<S>, i32),
        ) -> ReferencePicture<'_, S> {
            ReferencePicture { picture, poc: *poc }
        }
        let picture = match (kind, &self.anchor, &self.previous_anchor) {
            (FrameKind::P, Some(anchor), _) => CodedPicture::Inter {
                poc,
                prediction: Prediction::P(reference(anchor)),
            },
            (FrameKind::B, Some(future), Some(past)) => CodedPicture::Inter {
                poc,
                prediction: Prediction::B {
                    past: reference(past),
                    future: reference(future),
                },
            },
            (FrameKind::Idr, ..) => CodedPicture::Idr {
                b_pictures: self.b_pictures as u32,
            },
            _ => {
                return Err(Error::new(
                    ErrorKind::Internal,
                    "HEVC inter picture coded without its reference",
                ));
            }
        };
        let (au, reconstruction) = encode_picture(
            self.mode.writer(),
            y,
            cb,
            cr,
            d.width as usize,
            d.height as usize,
            picture,
        )?;
        let data = length_prefixed_vcl(&au)?;
        // Close the loop on what the picture actually cost the stream,
        // which is the sample the muxer writes rather than the whole access
        // unit: the parameter sets ahead of it are declared once in the
        // `hvcC` and are not what a bitrate is spent on.
        self.mode.observe(
            data.len() as u64 * 8,
            match kind {
                FrameKind::Idr => PictureKind::Key,
                FrameKind::P => PictureKind::P,
                FrameKind::B => PictureKind::B,
            },
        );
        if data.len() as u64 > self.limits.max_allocation_bytes {
            return Err(limit(
                "HEVC access unit exceeds configured allocation limit",
            ));
        }
        let timestamp = |position: u64| {
            position
                .checked_mul(u64::from(self.configuration.frame_duration))
                .and_then(|tick| i64::try_from(tick).ok())
                .ok_or_else(|| limit("HEVC timeline overflows"))
        };
        // Decode times count samples, so the track starts at zero alongside
        // its audio; presentation times are the input frames' own, so a B
        // picture shown before the anchor decoded ahead of it carries a
        // negative composition offset.
        let (dts, pts) = (timestamp(self.next_decode)?, timestamp(index)?);
        self.next_decode += 1;
        // The reference for later pictures is the reconstruction of this
        // one, not its source. The residual writer reconstructs as it codes
        // and hands that picture back, because a lossy stream's
        // reconstruction cannot be recovered from the source. The PCM writer
        // does not: its output is the source, so the reconstruction is
        // rebuilt here from the mode decision. Nothing predicts from a B
        // picture, so its reconstruction is dropped.
        if kind != FrameKind::B {
            let reconstruction = match reconstruction {
                Some(reconstruction) => reconstruction,
                None => S::pcm_reconstruction(
                    SourcePlanes {
                        y,
                        cb,
                        cr,
                        width: d.width as usize,
                        height: d.height as usize,
                    },
                    self.anchor.as_ref().map(|(picture, _)| picture),
                ),
            };
            self.previous_anchor = match kind {
                FrameKind::Idr => None,
                _ => self.anchor.take(),
            };
            self.anchor = Some((reconstruction, poc));
        }
        Ok(EncodedSample {
            data,
            dts,
            pts,
            duration: self.configuration.frame_duration,
            is_sync: kind == FrameKind::Idr,
            dependency: match kind {
                FrameKind::Idr => SampleDependency::INDEPENDENT,
                FrameKind::P => SampleDependency::DEPENDENT,
                // Nothing predicts from a B picture.
                FrameKind::B => SampleDependency {
                    is_depended_on: 2,
                    ..SampleDependency::DEPENDENT
                },
            },
        })
    }
}

#[cfg(test)]
fn encode_with_rdo_backend(
    configuration: &VideoEncoderConfig,
    limits: &Limits,
    frame: &crate::VideoFrame,
    backend: DistortionBackend,
) -> Result<Vec<u8>> {
    let source = crate::CpuFrameSource {
        frame,
        orientation: crate::Orientation::TopLeft,
    };
    let (y, cb, cr) = rgba_to_yuv420(frame, source.orientation)?;
    let d = configuration.coded_dimensions;
    let _decision = decide_picture(
        &y,
        d.width as usize,
        d.width as usize,
        d.height as usize,
        None,
        DecisionConfig {
            backend,
            ..DecisionConfig::default()
        },
    );
    let au = encode_idr_pcm_au(&y, &cb, &cr, d.width as usize, d.height as usize)
        .map_err(|e| invalid_input(e.to_string()))?;
    let data = length_prefixed_vcl(&au)?;
    if data.len() as u64 > limits.max_allocation_bytes {
        return Err(limit(
            "HEVC access unit exceeds configured allocation limit",
        ));
    }
    Ok(data)
}
/// Which access-unit writer the public factory routes a stream through.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OperatingPoint {
    /// Every coding unit is a `pcm_flag == 1` PCM block, so the coded picture
    /// is exactly the source. This is the default and what every release
    /// before this one emitted.
    LosslessPcm,
    /// Every coding unit carries §7.3.8.11 quantized residual coded at this
    /// `SliceQpY`.
    Lossy {
        /// `SliceQpY`, in 0..=51.
        qp: i32,
        /// Frames from one keyframe to the next, or zero for the encoder's
        /// default of one second.
        keyframe_interval: u32,
    },
    /// Every coding unit carries §7.3.8.11 quantized residual, at a
    /// `SliceQpY` [`RateController`] picks per picture so the stream tracks
    /// this bitrate, and with the mode decision that charges each candidate
    /// for the residual bits it would cost.
    TargetBitrate {
        /// The target, in bits a second. Nonzero.
        bits_per_second: u32,
        /// Frames from one keyframe to the next, or zero for the encoder's
        /// default of one second.
        keyframe_interval: u32,
    },
}

/// An [`OperatingPoint`] with whatever state it carries between pictures —
/// the resolved form the encoder holds, so that "has a bitrate target" and
/// "has a rate controller" cannot disagree.
#[derive(Clone, Copy, Debug)]
enum EncoderMode {
    /// [`OperatingPoint::LosslessPcm`], which carries nothing.
    Pcm,
    /// [`OperatingPoint::Lossy`], whose QP is the caller's for every picture.
    FixedQp(i32),
    /// [`OperatingPoint::TargetBitrate`], whose QP is the loop's.
    RateControlled(RateController),
}

impl EncoderMode {
    fn new(
        point: OperatingPoint,
        timescale: u32,
        frame_duration: u32,
        pixels: u64,
        keyframe_interval: u64,
        b_pictures: u64,
        min_qp: i32,
    ) -> Self {
        match point {
            OperatingPoint::LosslessPcm => Self::Pcm,
            OperatingPoint::Lossy { qp, .. } => Self::FixedQp(qp),
            OperatingPoint::TargetBitrate {
                bits_per_second, ..
            } => Self::RateControlled(
                RateController::new(bits_per_second, timescale, frame_duration, pixels)
                    .with_keyframe_interval(keyframe_interval)
                    .with_b_pictures(b_pictures)
                    .with_min_qp(min_qp),
            ),
        }
    }

    /// The writer the next picture goes through.
    fn writer(&self) -> PictureWriter {
        match self {
            Self::Pcm => PictureWriter::Pcm,
            Self::FixedQp(qp) => PictureWriter::FixedQp(*qp),
            Self::RateControlled(rate_control) => PictureWriter::RateConstrained(rate_control.qp()),
        }
    }

    /// Fold what a picture cost back into the QP the next one uses, where
    /// there is a loop to close. `kind` is the picture's kind, whose share of
    /// the budget it is judged against.
    fn observe(&mut self, coded_bits: u64, kind: PictureKind) {
        if let Self::RateControlled(rate_control) = self {
            rate_control.observe_kind(coded_bits, kind);
        }
    }
}

/// The writer one picture goes through, once rate control has resolved the QP
/// its operating point leaves open.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PictureWriter {
    /// [`OperatingPoint::LosslessPcm`].
    Pcm,
    /// [`OperatingPoint::Lossy`] — the closest picture at a named QP.
    FixedQp(i32),
    /// [`OperatingPoint::TargetBitrate`] at the QP rate control chose, with
    /// the residual's own rate in the mode decision's cost.
    RateConstrained(i32),
}

/// The `SliceQpY` range this encoder's configuration names, at either depth.
/// Main 10's own range reaches -12 (`QpBdOffsetY == 12`), which the
/// target-bitrate operating point's rate control may use.
const QP_RANGE: core::ops::RangeInclusive<u8> = 0..=51;

const OPERATING_POINT_HELP: &str = "the native HEVC encoder's configuration is either empty \
     (lossless PCM), a single SliceQpY byte in 0..=51 selecting lossy residual coding at that \
     fixed quantizer, or four big-endian bytes giving a nonzero target bitrate in bits a second; \
     either lossy form may be followed by four big-endian bytes giving a keyframe interval in \
     frames";

/// The backend-private configuration this encoder accepts, following the
/// precedent [`crate::native_av1_video_encoder_factory`] set with `base_q_idx`.
///
/// An empty configuration is [`OperatingPoint::LosslessPcm`], the lossless PCM
/// profile every earlier release emitted; it stays the default precisely
/// because changing what an unconfigured caller gets is a policy change, and
/// callers that ask for nothing keep byte-identical output. A one-byte
/// configuration is `SliceQpY`, so `vec![26]` asks for lossy residual coding at
/// QP 26. Unlike AV1's `base_q_idx`, `0` is not a lossless request: HEVC QP 0 is
/// simply the finest quantizer step, and `vec![0]` still takes the residual
/// path, whose reconstruction is close to but not identical to the source.
/// Anything else is rejected, so the whole surface is `configuration.is_empty()`
/// or not.
///
/// A four-byte configuration is a big-endian target bitrate in bits a second,
/// so `1_000_000_u32.to_be_bytes()` asks for a megabit a second and the
/// encoder picks `SliceQpY` per picture to hit it. Zero is rejected rather
/// than treated as "no target", because a caller that reaches for the bitrate
/// form is asking for a rate and there is no rate that means "whatever you
/// like". The two lossy forms differ in more than who picks the QP: the
/// fixed-QP form optimizes each intra decision for the closest picture,
/// because a caller naming a QP is asking for a picture, while the bitrate
/// form charges every candidate for the residual bits it would code, because
/// with a rate to hit the bits a decision saves are bits the next picture's QP
/// can spend where they buy more.
///
/// Eight bytes are the same bitrate followed by a big-endian keyframe
/// interval in frames, and five bytes are the QP byte followed by one; zero
/// means one second, which is also what the four- and one-byte forms use. The
/// native writer codes an IDR picture at every keyframe and P anchor
/// pictures, each predicted from the anchor before it, in between, with two B
/// pictures predicted from the anchors either side between consecutive
/// anchors, so an interval of one keeps every picture an IDR picture.
///
/// The lengths discriminate, so the whole surface is the configuration's
/// length and anything else is rejected.
///
/// Lossy streams decode through [`crate::native_hevc_video_decoder_factory`],
/// the crate's own decoder, with distortion that tracks the requested QP. The
/// writer searches the §8.4.2 intra modes per coding unit and runs the §8.7.2
/// in-loop deblocking filter and the §8.7.3 SAO pass wherever SAO earns the
/// syntax it costs; the bitrate form additionally picks its QP against what the
/// previous picture cost.
fn parse_operating_point(configuration: &[u8]) -> Option<OperatingPoint> {
    match configuration {
        [] => Some(OperatingPoint::LosslessPcm),
        [qp] if QP_RANGE.contains(qp) => Some(OperatingPoint::Lossy {
            qp: i32::from(*qp),
            keyframe_interval: 0,
        }),
        [qp, a, b, c, d] if QP_RANGE.contains(qp) => Some(OperatingPoint::Lossy {
            qp: i32::from(*qp),
            keyframe_interval: u32::from_be_bytes([*a, *b, *c, *d]),
        }),
        [a, b, c, d] => target_bitrate([*a, *b, *c, *d], 0),
        [a, b, c, d, e, f, g, h] => {
            target_bitrate([*a, *b, *c, *d], u32::from_be_bytes([*e, *f, *g, *h]))
        }
        _ => None,
    }
}

fn target_bitrate(bits_per_second: [u8; 4], keyframe_interval: u32) -> Option<OperatingPoint> {
    match u32::from_be_bytes(bits_per_second) {
        0 => None,
        bits_per_second => Some(OperatingPoint::TargetBitrate {
            bits_per_second,
            keyframe_interval,
        }),
    }
}

/// Which picture [`encode_picture`] codes.
#[derive(Clone, Copy)]
enum CodedPicture<'a, S = u8> {
    /// An IDR picture opening a stream with up to `b_pictures` B pictures
    /// between anchors, whose parameter sets it carries.
    Idr { b_pictures: u32 },
    /// A P or B picture at `PicOrderCntVal` `poc`.
    Inter {
        poc: i32,
        prediction: Prediction<'a, S>,
    },
}

/// Encode one access unit through `writer`, with the reconstruction that
/// writer produced when it produces one. The PCM writer only codes IDR
/// pictures and is never handed an inter picture.
fn encode_picture<S: Sample>(
    writer: PictureWriter,
    y: &[S],
    cb: &[S],
    cr: &[S],
    width: usize,
    height: usize,
    picture: CodedPicture<'_, S>,
) -> Result<(Vec<u8>, Option<ReconstructedPicture<S>>)> {
    let (qp, rate_constrained) = match writer {
        PictureWriter::Pcm => {
            return encode_idr_pcm_au(y, cb, cr, width, height)
                .map(|au| (au, None))
                .map_err(|e| invalid_input(e.to_string()));
        }
        PictureWriter::FixedQp(qp) => (qp, false),
        PictureWriter::RateConstrained(qp) => (qp, true),
    };
    let coded = match picture {
        CodedPicture::Idr { b_pictures } => encode_idr_residual_au_reordered(
            y,
            cb,
            cr,
            width,
            height,
            qp,
            rate_constrained,
            b_pictures,
        ),
        CodedPicture::Inter { poc, prediction } => encode_inter_residual_au(
            y,
            cb,
            cr,
            width,
            height,
            qp,
            rate_constrained,
            poc,
            prediction,
        ),
    };
    coded
        .map(|(au, reconstruction)| (au, Some(reconstruction)))
        .map_err(|e| invalid_input(e.to_string()))
}

fn blank_planes(w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    (vec![16; w * h], vec![128; w * h / 4], vec![128; w * h / 4])
}

/// The sample type of a stream the software encoder codes, with what differs
/// between its depths outside the writers: how an input frame becomes planes,
/// and how a PCM picture's reconstruction is rebuilt.
trait EncoderSample: Sample {
    /// A black limited-range picture, which the factory probes the writer's
    /// parameter sets with.
    fn blank_planes(w: usize, h: usize) -> Planes<Self>;

    /// `frame` as planar 4:2:0 samples at this depth, RGB input converted
    /// with the luma weights `weights` (`kr`, `kb`), or BT.601 for `None`.
    fn planes(
        frame: &crate::VideoFrame,
        orientation: crate::Orientation,
        weights: Option<(f32, f32)>,
    ) -> Result<Planes<Self>>;

    /// The picture a decoder holds after a PCM access unit coded from `src`.
    fn pcm_reconstruction(
        src: SourcePlanes<'_, Self>,
        previous: Option<&ReconstructedPicture<Self>>,
    ) -> ReconstructedPicture<Self>;
}

impl EncoderSample for u8 {
    fn blank_planes(w: usize, h: usize) -> Planes<u8> {
        blank_planes(w, h)
    }

    fn planes(
        frame: &crate::VideoFrame,
        orientation: crate::Orientation,
        weights: Option<(f32, f32)>,
    ) -> Result<Planes<u8>> {
        match weights {
            Some(weights) => Ok(rgba_to_yuv420_with(frame, orientation, weights)),
            None => rgba_to_yuv420(frame, orientation),
        }
    }

    fn pcm_reconstruction(
        src: SourcePlanes<'_, u8>,
        previous: Option<&ReconstructedPicture<u8>>,
    ) -> ReconstructedPicture<u8> {
        let decision = decide_picture(
            src.y,
            src.width,
            src.width,
            src.height,
            previous.map(|r| r.y.as_slice()),
            DecisionConfig::default(),
        );
        reconstruct_picture(src, previous, &decision, ReconConfig::default())
    }
}

impl EncoderSample for u16 {
    fn blank_planes(w: usize, h: usize) -> Planes<u16> {
        (vec![64; w * h], vec![512; w * h / 4], vec![512; w * h / 4])
    }

    fn planes(
        frame: &crate::VideoFrame,
        orientation: crate::Orientation,
        weights: Option<(f32, f32)>,
    ) -> Result<Planes<u16>> {
        let rgb = |order| match weights {
            Some(weights) => rgba_to_yuv420_10_with(frame, orientation, order, weights),
            None => rgba_to_yuv420_10(frame, orientation, order),
        };
        match frame.pixel_format {
            PixelFormat::Yuv420p10 => yuv420p10_planes(frame, orientation),
            PixelFormat::Rgba8 => Ok(rgb([0, 1, 2])),
            PixelFormat::Bgra8 => Ok(rgb([2, 1, 0])),
            _ => Err(invalid_input(
                "native HEVC Main 10 encoding requires Yuv420p10, RGBA8 or BGRA8 input",
            )),
        }
    }

    fn pcm_reconstruction(
        src: SourcePlanes<'_, u16>,
        _previous: Option<&ReconstructedPicture<u16>>,
    ) -> ReconstructedPicture<u16> {
        // Every coding unit is a PCM block at the full ten bits with the loop
        // filters off for it, so what a decoder holds is the source exactly.
        ReconstructedPicture {
            y: src.y.to_vec(),
            cb: src.cb.to_vec(),
            cr: src.cr.to_vec(),
            width: src.width,
            height: src.height,
        }
    }
}

impl<const D: u8, const C: u8> EncoderSample for RextSample<D, C> {
    fn blank_planes(w: usize, h: usize) -> Planes<Self> {
        let (cw, ch) = Self::chroma_dims(w, h);
        let shift = D - 8;
        (
            vec![RextSample(16 << shift); w * h],
            vec![RextSample(128 << shift); cw * ch],
            vec![RextSample(128 << shift); cw * ch],
        )
    }

    fn planes(
        frame: &crate::VideoFrame,
        orientation: crate::Orientation,
        weights: Option<(f32, f32)>,
    ) -> Result<Planes<Self>> {
        let format = frame.pixel_format;
        if let Some((depth, sub_x, sub_y)) = format.high_bit_depth_yuv()
            && depth == D
            && (u32::from(sub_x), u32::from(sub_y)) == (Self::CHROMA_SHIFT_X, Self::CHROMA_SHIFT_Y)
        {
            return yuv_le16_planes(frame, orientation);
        }
        match format {
            PixelFormat::Rgba8 if D == 8 && C == 3 => {
                Ok(rgba_to_yuv444(frame, orientation, [0, 1, 2], weights))
            }
            PixelFormat::Bgra8 if D == 8 && C == 3 => {
                Ok(rgba_to_yuv444(frame, orientation, [2, 1, 0], weights))
            }
            _ => Err(invalid_input(
                "HEVC input frame does not match the configured Range Extensions format",
            )),
        }
    }

    fn pcm_reconstruction(
        src: SourcePlanes<'_, Self>,
        _previous: Option<&ReconstructedPicture<Self>>,
    ) -> ReconstructedPicture<Self> {
        // Every coding unit is a PCM block at the full depth with the loop
        // filters off for it, so what a decoder holds is the source exactly.
        ReconstructedPicture {
            y: src.y.to_vec(),
            cb: src.cb.to_vec(),
            cr: src.cr.to_vec(),
            width: src.width,
            height: src.height,
        }
    }
}

/// The rows of a planar 16-bit-word YUV frame's planes (`Yuv422p10`,
/// `Yuv444p12` and the like) in coding order, at `S`'s depth and chroma
/// format, with anything above `S::MAX_VALUE` clipped to it.
fn yuv_le16_planes<S: Sample>(
    frame: &crate::VideoFrame,
    orientation: crate::Orientation,
) -> Result<Planes<S>> {
    let w = frame.dimensions.width as usize;
    let h = frame.dimensions.height as usize;
    let [y, cb, cr] = &frame.planes[..] else {
        return Err(invalid_input("planar YUV frames carry three planes"));
    };
    let read = |plane: &crate::Plane, pw: usize, ph: usize| -> Vec<S> {
        let mut out = Vec::with_capacity(pw * ph);
        for row in 0..ph {
            let row = match orientation {
                crate::Orientation::TopLeft => row,
                crate::Orientation::BottomLeft => ph - 1 - row,
            };
            out.extend(
                plane.data[row * plane.stride..][..pw * 2]
                    .chunks_exact(2)
                    .map(|b| S::clip(i32::from(u16::from_le_bytes([b[0], b[1]])))),
            );
        }
        out
    };
    let (cw, ch) = S::chroma_dims(w, h);
    Ok((read(y, w, h), read(cb, cw, ch), read(cr, cw, ch)))
}

/// Converts an interleaved 8-bit RGBA or BGRA frame to planar 8-bit 4:4:4,
/// chroma at full resolution, with `order` the byte offsets of R, G and B in
/// a pixel: the BT.601 studio-swing integer coefficients of
/// [`rgba_to_yuv420`] without its 2x2 chroma average, or with a configured
/// matrix's luma weights `kr` and `kb`, luma on 16 through 235 and chroma on
/// 16 through 240 around 128.
fn rgba_to_yuv444<S: Sample>(
    frame: &crate::VideoFrame,
    orientation: crate::Orientation,
    order: [usize; 3],
    weights: Option<(f32, f32)>,
) -> Planes<S> {
    debug_assert_eq!((S::BIT_DEPTH, S::CHROMA_FORMAT_IDC), (8, 3));
    let w = frame.dimensions.width as usize;
    let h = frame.dimensions.height as usize;
    let p = &frame.planes[0];
    let mut y = Vec::with_capacity(w * h);
    let mut cb = Vec::with_capacity(w * h);
    let mut cr = Vec::with_capacity(w * h);
    let sample = |v: i32, hi: i32| S::clip(v.clamp(16, hi));
    for row in 0..h {
        let row = match orientation {
            crate::Orientation::TopLeft => row,
            crate::Orientation::BottomLeft => h - 1 - row,
        };
        for px in p.data[row * p.stride..][..w * 4].chunks_exact(4) {
            let (r, g, b) = (px[order[0]], px[order[1]], px[order[2]]);
            let (luma, u, v) = match weights {
                None => {
                    let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
                    (
                        ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16,
                        ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128,
                        ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128,
                    )
                }
                Some((kr, kb)) => {
                    let (r, g, b) = (f32::from(r), f32::from(g), f32::from(b));
                    let value = kr * r + (1.0 - kr - kb) * g + kb * b;
                    let chroma = 224.0 / 255.0;
                    (
                        (16.0 + value * 219.0 / 255.0).round() as i32,
                        (128.0 + (b - value) / (2.0 * (1.0 - kb)) * chroma).round() as i32,
                        (128.0 + (r - value) / (2.0 * (1.0 - kr)) * chroma).round() as i32,
                    )
                }
            };
            y.push(sample(luma, 235));
            cb.push(sample(u, 240));
            cr.push(sample(v, 240));
        }
    }
    (y, cb, cr)
}

/// The rows of a `Yuv420p10` frame's planes in coding order: 10-bit samples
/// in the low bits of little-endian 16-bit words, with anything above 1023
/// clipped to it.
fn yuv420p10_planes(
    frame: &crate::VideoFrame,
    orientation: crate::Orientation,
) -> Result<Planes<u16>> {
    let w = frame.dimensions.width as usize;
    let h = frame.dimensions.height as usize;
    let [y, cb, cr] = &frame.planes[..] else {
        return Err(invalid_input("Yuv420p10 frames carry three planes"));
    };
    let read = |plane: &crate::Plane, pw: usize, ph: usize| -> Vec<u16> {
        let mut out = Vec::with_capacity(pw * ph);
        for row in 0..ph {
            let row = match orientation {
                crate::Orientation::TopLeft => row,
                crate::Orientation::BottomLeft => ph - 1 - row,
            };
            out.extend(
                plane.data[row * plane.stride..][..pw * 2]
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]).min(1023)),
            );
        }
        out
    };
    Ok((
        read(y, w, h),
        read(cb, w / 2, h / 2),
        read(cr, w / 2, h / 2),
    ))
}

/// Converts an interleaved 8-bit RGBA or BGRA frame to planar 10-bit 4:2:0,
/// with `order` the byte offsets of R, G and B in a pixel.
///
/// The BT.601 studio-swing coefficients [`rgba_to_yuv420`] uses, kept two
/// more bits of: luma spans 64 through 940 and chroma 64 through 960, so a
/// converted frame lands on exactly the codes the 8-bit conversion's would
/// once shifted left by two, give or take the rounding the extra bits
/// resolve.
fn rgba_to_yuv420_10(
    frame: &crate::VideoFrame,
    orientation: crate::Orientation,
    order: [usize; 3],
) -> Planes<u16> {
    let w = frame.dimensions.width as usize;
    let h = frame.dimensions.height as usize;
    let p = &frame.planes[0];
    let row = |y: usize| {
        let y = match orientation {
            crate::Orientation::TopLeft => y,
            crate::Orientation::BottomLeft => h - 1 - y,
        };
        &p.data[y * p.stride..][..w * 4]
    };
    let rgb = |px: &[u8]| {
        (
            i32::from(px[order[0]]),
            i32::from(px[order[1]]),
            i32::from(px[order[2]]),
        )
    };
    let mut y = Vec::with_capacity(w * h);
    for py in 0..h {
        y.extend(row(py).chunks_exact(4).map(|px| {
            let (r, g, b) = rgb(px);
            (((66 * r + 129 * g + 25 * b + 32) >> 6) + 64).clamp(64, 940) as u16
        }));
    }
    let (cw, ch) = (w / 2, h / 2);
    let mut cb = Vec::with_capacity(cw * ch);
    let mut cr = Vec::with_capacity(cw * ch);
    for cy in 0..ch {
        let (top, bottom) = (row(cy * 2), row(cy * 2 + 1));
        for cx in 0..cw {
            let (mut r, mut g, mut b) = (0, 0, 0);
            for line in [top, bottom] {
                for dx in 0..2 {
                    let (pr, pg, pb) = rgb(&line[(cx * 2 + dx) * 4..]);
                    r += pr;
                    g += pg;
                    b += pb;
                }
            }
            // The 2x2 sums carry four pixels, so `>> 8` is the per-pixel
            // `>> 6` of the luma path; `512 << 8` centers it.
            cb.push(((-38 * r - 74 * g + 112 * b + (512 << 8) + 128) >> 8).clamp(64, 960) as u16);
            cr.push(((112 * r - 94 * g - 18 * b + (512 << 8) + 128) >> 8).clamp(64, 960) as u16);
        }
    }
    (y, cb, cr)
}

/// [`rgba_to_yuv420_10`] with the luma weights `kr` and `kb` of a configured
/// matrix: the 10-bit form of the 8-bit `rgba_to_yuv420_with`, luma on 64
/// through 940 and chroma on 64 through 960 around 512.
fn rgba_to_yuv420_10_with(
    frame: &crate::VideoFrame,
    orientation: crate::Orientation,
    order: [usize; 3],
    (kr, kb): (f32, f32),
) -> Planes<u16> {
    let w = frame.dimensions.width as usize;
    let h = frame.dimensions.height as usize;
    let p = &frame.planes[0];
    let row = |y: usize| {
        let y = match orientation {
            crate::Orientation::TopLeft => y,
            crate::Orientation::BottomLeft => h - 1 - y,
        };
        &p.data[y * p.stride..][..w * 4]
    };
    let rgb = |px: &[u8]| {
        (
            f32::from(px[order[0]]),
            f32::from(px[order[1]]),
            f32::from(px[order[2]]),
        )
    };
    let kg = 1.0 - kr - kb;
    let luma = |r: f32, g: f32, b: f32| kr * r + kg * g + kb * b;
    let mut y = Vec::with_capacity(w * h);
    for py in 0..h {
        y.extend(row(py).chunks_exact(4).map(|px| {
            let (r, g, b) = rgb(px);
            (64.0 + luma(r, g, b) * 876.0 / 255.0)
                .round()
                .clamp(64.0, 940.0) as u16
        }));
    }
    let (cw, ch) = (w / 2, h / 2);
    let mut cb = Vec::with_capacity(cw * ch);
    let mut cr = Vec::with_capacity(cw * ch);
    let scale = 896.0 / 255.0;
    for cy in 0..ch {
        let (top, bottom) = (row(cy * 2), row(cy * 2 + 1));
        for cx in 0..cw {
            let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
            for line in [top, bottom] {
                for px in line[cx * 8..cx * 8 + 8].chunks_exact(4) {
                    let (pr, pg, pb) = rgb(px);
                    r += pr;
                    g += pg;
                    b += pb;
                }
            }
            let (r, g, b) = (r / 4.0, g / 4.0, b / 4.0);
            let value = luma(r, g, b);
            cb.push(
                (512.0 + (b - value) / (2.0 * (1.0 - kb)) * scale)
                    .round()
                    .clamp(64.0, 960.0) as u16,
            );
            cr.push(
                (512.0 + (r - value) / (2.0 * (1.0 - kr)) * scale)
                    .round()
                    .clamp(64.0, 960.0) as u16,
            );
        }
    }
    (y, cb, cr)
}
/// Converts an interleaved RGBA8 frame to planar 8-bit YUV 4:2:0.
///
/// The per-row arithmetic runs through [`super::engine::encoder::colorconv`], which
/// dispatches it to a vector kernel where the host has one; `orientation` only decides which
/// source row a destination row reads, so a bottom-up frame is vectorized exactly like a
/// top-down one.
pub(super) fn rgba_to_yuv420(
    frame: &crate::VideoFrame,
    orientation: crate::Orientation,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    use super::engine::encoder::colorconv;
    let w = frame.dimensions.width as usize;
    let h = frame.dimensions.height as usize;
    let p = &frame.planes[0];
    let row = |y: usize| {
        let y = match orientation {
            crate::Orientation::TopLeft => y,
            crate::Orientation::BottomLeft => h - 1 - y,
        };
        &p.data[y * p.stride..][..w * 4]
    };
    let mut y = vec![0; w * h];
    let mut cb = vec![0; w * h / 4];
    let mut cr = vec![0; w * h / 4];
    for (py, out) in y.chunks_exact_mut(w).enumerate() {
        colorconv::luma_row(row(py), out);
    }
    let chroma_w = w / 2;
    for (cy, (u, v)) in cb
        .chunks_exact_mut(chroma_w)
        .zip(cr.chunks_exact_mut(chroma_w))
        .enumerate()
    {
        colorconv::chroma_row_pair(row(cy * 2), row(cy * 2 + 1), u, v);
    }
    Ok((y, cb, cr))
}
fn coded(unit: &super::engine::nal::NalUnit) -> Vec<u8> {
    let h = unit.header;
    let mut out = Vec::with_capacity(unit.escaped.len() + 2);
    out.push((h.nal_unit_type << 1) | (h.nuh_layer_id >> 5));
    out.push(((h.nuh_layer_id & 0x1f) << 3) | (h.temporal_id + 1));
    out.extend_from_slice(&unit.escaped);
    out
}
/// Visible to the rest of `hevc` so the decoder-side tests can build a real
/// bitstream with the encoder's own writer rather than a fixture.
#[doc(hidden)]
pub fn hvcc_box(annexb: &[u8]) -> Result<Vec<u8>> {
    hvcc_box_signaling(annexb, None)
}

/// [`hvcc_box`] with its SPS carrying `signal` in a VUI, when there is one.
fn hvcc_box_signaling(annexb: &[u8], signal: Option<VideoSignal>) -> Result<Vec<u8>> {
    let units = collect_nal_units(annexb)
        .map_err(|e| invalid_input(format!("invalid generated HEVC parameter sets: {e}")))?;
    // The SPS's own depth: Main at 8 bits, Main 10 at 10, as the parameter
    // sets' `profile_tier_level( )` declares.
    let sps_unit = units.iter().find(|u| u.header.nal_unit_type == 33);
    let sps = sps_unit.and_then(|u| SeqParameterSet::parse(&u.rbsp).ok());
    let depth_minus8 = sps.as_ref().map_or(0, |sps| sps.bit_depth_luma_minus8);
    let chroma_format_idc = sps.as_ref().map_or(1, |sps| sps.chroma_format_idc);
    let rext = sps
        .as_ref()
        .is_some_and(|sps| sps.ptl.general_profile_idc == 4);
    let (profile_idc, compatibility) = if rext {
        (4, 0x08) // Format Range Extensions only
    } else if depth_minus8 == 0 {
        (1, 0x60) // Main, also decodable as Main 10
    } else {
        (2, 0x20) // Main 10 only
    };
    let mut p = vec![
        1,
        profile_idc,
        compatibility,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        30,
        0xf0,
        0,
        0xfc,
        0xfc | chroma_format_idc,
        0xf8 | depth_minus8,
        0xf8 | depth_minus8,
        0,
        0,
        3,
        3,
    ];
    if rext && let Some(sps) = sps_unit {
        // A Range Extensions profile is told apart by its Table A.2
        // constraint flags, which are the 48 bits after the compatibility
        // flags in the SPS's `profile_tier_level( )`, byte-aligned in both.
        p[6..12].copy_from_slice(&sps.rbsp[6..12]);
    }
    for kind in [32_u8, 33, 34] {
        let u = units
            .iter()
            .find(|u| u.header.nal_unit_type == kind)
            .ok_or_else(|| invalid_input("generated HEVC access unit omitted a parameter set"))?;
        let n = match signal {
            Some(signal) if kind == 33 => {
                let rbsp = with_video_signal(&u.rbsp, signal).ok_or_else(|| {
                    invalid_input("generated HEVC SPS cannot carry a color description")
                })?;
                nal_unit(kind, 0, 0, &rbsp)
            }
            _ => coded(u),
        };
        p.push(0x80 | kind);
        p.extend_from_slice(&1_u16.to_be_bytes());
        p.extend_from_slice(&(n.len() as u16).to_be_bytes());
        p.extend(n);
    }
    let mut out = Vec::with_capacity(p.len() + 8);
    out.extend_from_slice(&((p.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(b"hvcC");
    out.extend(p);
    Ok(out)
}
/// Visible to the rest of `hevc` for the same reason as [`hvcc_box`].
#[doc(hidden)]
pub fn length_prefixed_vcl(annexb: &[u8]) -> Result<Vec<u8>> {
    let units = collect_nal_units(annexb)
        .map_err(|e| invalid_input(format!("invalid generated HEVC access unit: {e}")))?;
    let mut out = Vec::new();
    for u in units.iter().filter(|u| u.header.is_vcl()) {
        let n = coded(u);
        out.extend_from_slice(&(n.len() as u32).to_be_bytes());
        out.extend(n);
    }
    if out.is_empty() {
        Err(invalid_input("generated HEVC access unit omitted VCL data"))
    } else {
        Ok(out)
    }
}
fn invalid(reason: impl Into<String>) -> CodecSupport {
    CodecSupport::InvalidConfiguration {
        reason: reason.into(),
    }
}
fn invalid_input(s: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, s)
}
fn limit(s: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, s)
}
fn support_error(s: CodecSupport) -> Error {
    match s {
        CodecSupport::InvalidConfiguration { reason } => invalid_input(reason),
        CodecSupport::UnsupportedCodec
        | CodecSupport::UnsupportedProfile
        | CodecSupport::HardwareUnavailable => Error::new(
            ErrorKind::Unsupported,
            "native HEVC encoder does not support the requested configuration",
        ),
        CodecSupport::Supported { .. } => Error::new(
            ErrorKind::Internal,
            "encoder capability changed unexpectedly",
        ),
        _ => Error::new(
            ErrorKind::Unsupported,
            "native HEVC encoder does not support the requested configuration",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::super::engine::encoder::lossy::{
        encode_idr_residual_au, encode_idr_residual_au_rate_constrained,
    };
    use super::super::engine::hvcc::parse_hvcc;
    use super::*;
    use crate::{
        CancellationToken, EncodedVideoSample, ExactFrameReader, Plane, VideoDecoderConfig,
        VideoEncoderConformanceVector, VideoFrame, native_hevc_video_decoder_factory,
        verify_video_encoder_conformance,
    };
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    #[test]
    fn generated_configuration_and_sample_are_standardized() {
        let (y, cb, cr) = blank_planes(16, 16);
        let au = encode_idr_pcm_au(&y, &cb, &cr, 16, 16).unwrap();
        let config = hvcc_box(&au).unwrap();
        let record = parse_hvcc(&config[8..]).unwrap();
        assert_eq!(record.length_size, 4);
        assert!(
            record
                .nal_units
                .iter()
                .any(|unit| unit.header.nal_unit_type == 32)
        );
        assert!(
            record
                .nal_units
                .iter()
                .any(|unit| unit.header.nal_unit_type == 33)
        );
        assert!(
            record
                .nal_units
                .iter()
                .any(|unit| unit.header.nal_unit_type == 34)
        );
        let sample = length_prefixed_vcl(&au).unwrap();
        assert!(sample.len() > 4);
        assert_eq!(sample[4] >> 1, 20);
    }

    #[test]
    fn factory_round_trips_a_conformance_vector_with_exact_timing() {
        let limits = Limits::default();
        let dimensions = crate::VideoDimensions::new(16, 16, &limits).unwrap();
        let mut pixels = vec![0_u8; 16 * 16 * 4];
        for (index, pixel) in pixels.chunks_exact_mut(4).enumerate() {
            let value = 32 + (index as u8).wrapping_mul(7) % 192;
            pixel.copy_from_slice(&[value, value, value, 255]);
        }
        let frame = VideoFrame::new(
            dimensions,
            PixelFormat::Rgba8,
            ColorRange::Limited,
            vec![Plane {
                data: pixels,
                stride: 64,
            }],
            &limits,
        )
        .unwrap();
        let configuration = VideoEncoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: dimensions,
            input_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            timescale: 30_000,
            frame_duration: 1_001,
            configuration: Vec::new(),
            color_description: None,
        };
        let vector = VideoEncoderConformanceVector {
            name: "native hevc pcm idr".into(),
            configuration: configuration.clone(),
            decoder_configuration: VideoDecoderConfig {
                codec: Codec::Hevc,
                profile: CodecProfile::HevcMain,
                coded_dimensions: dimensions,
                output_format: PixelFormat::Rgba8,
                color_range: ColorRange::Limited,
                hardware: HardwarePreference::Avoid,
                configuration: Vec::new(),
            },
            frames: vec![frame],
            minimum_psnr_db: 30.0,
        };
        let report = block_on(verify_video_encoder_conformance(
            &native_hevc_video_encoder_factory(),
            &native_hevc_video_decoder_factory(),
            &vector,
            limits,
        ))
        .unwrap();
        assert_eq!(report.frames_encoded, 1);
    }

    #[test]
    fn scalar_and_dispatched_rdo_paths_emit_identical_bitstreams() {
        let limits = Limits::default();
        let dimensions = crate::VideoDimensions::new(32, 32, &limits).unwrap();
        let mut pixels = vec![0_u8; 32 * 32 * 4];
        for (index, pixel) in pixels.chunks_exact_mut(4).enumerate() {
            let x = index % 32;
            let y = index / 32;
            let value = (32 + (x * 5 + y * 9) % 180) as u8;
            pixel.copy_from_slice(&[value, value.saturating_add(7), value / 2, 255]);
        }
        let frame = VideoFrame::new(
            dimensions,
            PixelFormat::Rgba8,
            ColorRange::Limited,
            vec![Plane {
                data: pixels,
                stride: 128,
            }],
            &limits,
        )
        .unwrap();
        let configuration = VideoEncoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: dimensions,
            input_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            timescale: 30_000,
            frame_duration: 1_001,
            configuration: Vec::new(),
            color_description: None,
        };

        let scalar =
            encode_with_rdo_backend(&configuration, &limits, &frame, DistortionBackend::Scalar)
                .unwrap();
        let dispatched = encode_with_rdo_backend(
            &configuration,
            &limits,
            &frame,
            DistortionBackend::Dispatched,
        )
        .unwrap();
        assert_eq!(scalar, dispatched);
    }

    /// Builds a deterministic RGBA8 test frame with structure in both
    /// dimensions, so quantization has something to lose.
    fn test_frame(side: u32) -> (VideoFrame, crate::VideoDimensions, Limits) {
        let limits = Limits::default();
        let dimensions = crate::VideoDimensions::new(side, side, &limits).unwrap();
        let side = side as usize;
        let mut pixels = vec![0_u8; side * side * 4];
        for (index, pixel) in pixels.chunks_exact_mut(4).enumerate() {
            let (x, y) = (index % side, index / side);
            let value = (24 + (x * 11 + y * 5) % 200) as u8;
            pixel.copy_from_slice([value, value.wrapping_add(31), value / 2 + 40, 255].as_slice());
        }
        let frame = VideoFrame::new(
            dimensions,
            PixelFormat::Rgba8,
            ColorRange::Limited,
            vec![Plane {
                data: pixels,
                stride: side * 4,
            }],
            &limits,
        )
        .unwrap();
        (frame, dimensions, limits)
    }

    fn encoder_config(
        dimensions: crate::VideoDimensions,
        configuration: Vec<u8>,
    ) -> VideoEncoderConfig {
        VideoEncoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: dimensions,
            input_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            timescale: 30_000,
            frame_duration: 1_001,
            configuration,
            color_description: None,
        }
    }

    /// Round-trips one frame through the public factory and the crate's own
    /// HEVC decoder, returning the worst observed PSNR.
    fn round_trip_psnr(
        frame: &VideoFrame,
        dimensions: crate::VideoDimensions,
        limits: Limits,
        configuration: Vec<u8>,
    ) -> f64 {
        let vector = VideoEncoderConformanceVector {
            name: "native hevc operating point".into(),
            configuration: encoder_config(dimensions, configuration),
            decoder_configuration: VideoDecoderConfig {
                codec: Codec::Hevc,
                profile: CodecProfile::HevcMain,
                coded_dimensions: dimensions,
                output_format: PixelFormat::Rgba8,
                color_range: ColorRange::Limited,
                hardware: HardwarePreference::Avoid,
                configuration: Vec::new(),
            },
            frames: vec![frame.clone()],
            minimum_psnr_db: 0.0,
        };
        block_on(verify_video_encoder_conformance(
            &native_hevc_video_encoder_factory(),
            &native_hevc_video_decoder_factory(),
            &vector,
            limits,
        ))
        .unwrap()
        .minimum_observed_psnr_db
    }

    #[test]
    fn configuration_selects_the_pcm_or_residual_operating_point() {
        assert_eq!(
            parse_operating_point(&[]),
            Some(OperatingPoint::LosslessPcm),
            "an empty configuration stays the lossless PCM default"
        );
        assert_eq!(
            parse_operating_point(&[0]),
            Some(OperatingPoint::Lossy {
                qp: 0,
                keyframe_interval: 0
            }),
            "QP 0 is the finest residual step, not a lossless request"
        );
        assert_eq!(
            parse_operating_point(&[51]),
            Some(OperatingPoint::Lossy {
                qp: 51,
                keyframe_interval: 0
            })
        );
        assert_eq!(
            parse_operating_point(&[26, 0, 0, 0, 1]),
            Some(OperatingPoint::Lossy {
                qp: 26,
                keyframe_interval: 1
            }),
            "five bytes add a big-endian keyframe interval to the QP"
        );
        assert_eq!(parse_operating_point(&[52, 0, 0, 0, 1]), None);
        assert_eq!(
            parse_operating_point(&[52]),
            None,
            "SliceQpY tops out at 51"
        );
        assert_eq!(parse_operating_point(&[26, 0]), None);
        assert_eq!(
            parse_operating_point(&1_000_000_u32.to_be_bytes()),
            Some(OperatingPoint::TargetBitrate {
                bits_per_second: 1_000_000,
                keyframe_interval: 0,
            }),
            "four bytes are a big-endian target bitrate"
        );
        let mut with_interval = 1_000_000_u32.to_be_bytes().to_vec();
        with_interval.extend_from_slice(&60_u32.to_be_bytes());
        assert_eq!(
            parse_operating_point(&with_interval),
            Some(OperatingPoint::TargetBitrate {
                bits_per_second: 1_000_000,
                keyframe_interval: 60,
            }),
            "eight bytes add a big-endian keyframe interval"
        );
        with_interval[..4].fill(0);
        assert_eq!(parse_operating_point(&with_interval), None);
        assert_eq!(
            parse_operating_point(&0_u32.to_be_bytes()),
            None,
            "there is no bitrate that means no target"
        );
        assert_eq!(parse_operating_point(&[0, 0, 1]), None);
        assert_eq!(parse_operating_point(&[0, 0, 0, 1, 0, 0]), None);
    }

    #[test]
    fn capability_accepts_a_qp_byte_and_rejects_anything_else() {
        let limits = Limits::default();
        let dimensions = crate::VideoDimensions::new(16, 16, &limits).unwrap();
        let factory = native_hevc_video_encoder_factory();
        for configuration in [
            Vec::new(),
            vec![0],
            vec![26],
            vec![51],
            vec![26, 0, 0, 0, 30],
            1_000_000_u32.to_be_bytes().to_vec(),
            [1_000_000_u32.to_be_bytes(), 30_u32.to_be_bytes()].concat(),
        ] {
            assert!(
                factory
                    .capability(&encoder_config(dimensions, configuration.clone()))
                    .is_supported(),
                "{configuration:?} should select an operating point"
            );
        }
        for configuration in [
            vec![52],
            vec![255],
            vec![26, 26],
            0_u32.to_be_bytes().to_vec(),
            vec![52, 0, 0, 0, 1],
            vec![0, 0, 0, 1, 0, 0],
        ] {
            assert!(
                matches!(
                    factory.capability(&encoder_config(dimensions, configuration.clone())),
                    CodecSupport::InvalidConfiguration { .. }
                ),
                "{configuration:?} is not an operating point"
            );
        }
    }

    /// The acceptance criterion that existing callers are untouched: an empty
    /// configuration must still produce exactly the PCM bytes it did before
    /// the residual path became reachable.
    #[test]
    fn an_empty_configuration_still_emits_byte_identical_pcm_output() {
        let (frame, dimensions, limits) = test_frame(32);
        let mut encoder = native_hevc_video_encoder_factory()
            .create(&encoder_config(dimensions, Vec::new()), &limits)
            .unwrap();
        let samples = block_on(encoder.encode(
            FrameIndex(0),
            FrameSource::Cpu(crate::CpuFrameSource {
                frame: &frame,
                orientation: crate::Orientation::TopLeft,
            }),
        ))
        .unwrap();
        let (y, cb, cr) = rgba_to_yuv420(&frame, crate::Orientation::TopLeft).unwrap();
        let expected =
            length_prefixed_vcl(&encode_idr_pcm_au(&y, &cb, &cr, 32, 32).unwrap()).unwrap();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].data, expected);
        let pcm_config = encoder.config().decoder_config.clone();
        let blank = blank_planes(32, 32);
        assert_eq!(
            pcm_config,
            hvcc_box(&encode_idr_pcm_au(&blank.0, &blank.1, &blank.2, 32, 32).unwrap()).unwrap(),
            "the declared hvcC is unchanged for unconfigured callers"
        );
    }

    /// A QP byte reaches the residual writer through the public factory alone,
    /// the output decodes with this crate's own HEVC decoder, and distortion
    /// tracks the requested operating point.
    #[test]
    fn a_qp_byte_encodes_lossy_hevc_whose_distortion_tracks_the_operating_point() {
        let (frame, dimensions, limits) = test_frame(32);
        let fine = round_trip_psnr(&frame, dimensions, limits, vec![12]);
        let coarse = round_trip_psnr(&frame, dimensions, limits, vec![37]);
        assert!(
            fine.is_finite(),
            "QP 12 is lossy, so PSNR against the source is finite: {fine}"
        );
        assert!(
            fine > coarse + 1.0,
            "a finer quantizer must distort less: QP 12 gave {fine:.2} dB, QP 37 gave \
             {coarse:.2} dB"
        );
        // The DC-only residual writer reached 25.00 dB at this operating
        // point; the RDO intra mode decision must not give that back.
        assert!(
            coarse > 25.0,
            "even the coarse operating point should stay recognizable: {coarse:.2} dB"
        );
    }

    /// Decode one access unit through [`native_hevc_video_decoder_factory`] —
    /// the same decoder the conformance round trip uses, reached directly so
    /// the test can hand it a stream from either operating point rather than
    /// only the one the configuration byte selects.
    fn decode_through_the_factory(
        au: &[u8],
        dimensions: crate::VideoDimensions,
        limits: Limits,
    ) -> VideoFrame {
        let configuration = VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: dimensions,
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: hvcc_box(au).unwrap(),
        };
        let samples = vec![EncodedVideoSample {
            presentation_index: FrameIndex(0),
            random_access: true,
            data: length_prefixed_vcl(au).unwrap(),
        }];
        let mut reader = ExactFrameReader::new(
            &native_hevc_video_decoder_factory(),
            configuration,
            samples,
            limits,
        )
        .unwrap();
        reader
            .get(FrameIndex(0), &CancellationToken::new())
            .unwrap()
    }

    /// PSNR of a decoded frame against the source it was encoded from, over
    /// the RGBA samples both carry.
    fn frame_psnr_db(source: &VideoFrame, decoded: &VideoFrame) -> f64 {
        let (a, b) = (&source.planes[0].data, &decoded.planes[0].data);
        assert_eq!(a.len(), b.len(), "the decoder changed the frame geometry");
        let sse: f64 = a
            .iter()
            .zip(b)
            .map(|(&p, &q)| {
                let d = f64::from(p) - f64::from(q);
                d * d
            })
            .sum();
        assert!(sse > 0.0, "a lossy stream reproduced the source exactly");
        10.0 * (255.0f64.powi(2) * a.len() as f64 / sse).log10()
    }

    /// The gain the rate-constrained operating point buys, measured where it
    /// matters: through the crate's own decoder rather than the encoder's
    /// reconstruction.
    ///
    /// Charging each intra candidate for the bins its residual would code
    /// gives up a little distortion at any fixed QP, so the comparison that
    /// means anything is at equal rate: the rate-constrained point must sit
    /// above the fixed-QP writer's curve, interpolated in log-rate against
    /// PSNR between the two fixed-QP encodes that bracket its size.
    #[test]
    fn the_rate_distortion_operating_point_beats_the_fixed_qp_curve_at_equal_rate() {
        let (frame, dimensions, limits) = test_frame(64);
        let (y, cb, cr) = rgba_to_yuv420(&frame, crate::Orientation::TopLeft).unwrap();
        let (w, h) = (64, 64);
        let point = |qp: i32, rate_constrained: bool| -> (f64, f64) {
            let (au, _) = if rate_constrained {
                encode_idr_residual_au_rate_constrained(&y, &cb, &cr, w, h, qp).unwrap()
            } else {
                encode_idr_residual_au(&y, &cb, &cr, w, h, qp).unwrap()
            };
            let decoded = decode_through_the_factory(&au, dimensions, limits);
            (au.len() as f64, frame_psnr_db(&frame, &decoded))
        };

        // The fixed-QP curve to interpolate against, finest first.
        let ladder: Vec<(f64, f64)> = [8i32, 12, 18, 22, 26, 32, 37, 42, 47]
            .iter()
            .map(|&qp| point(qp, false))
            .collect();

        for qp in [12i32, 18, 26, 32, 37] {
            let (bytes, psnr) = point(qp, true);
            let (fixed_bytes, _) = point(qp, false);
            assert!(
                bytes < fixed_bytes,
                "qp {qp}: the rate-constrained decision did not reduce the access unit: \
                 {bytes} against {fixed_bytes} bytes"
            );
            let bracket = ladder
                .windows(2)
                .find(|pair| pair[1].0 <= bytes && bytes <= pair[0].0)
                .unwrap_or_else(|| panic!("qp {qp}: {bytes} bytes is off the measured ladder"));
            let (bigger, smaller) = (bracket[0], bracket[1]);
            let t = (bigger.0.ln() - bytes.ln()) / (bigger.0.ln() - smaller.0.ln());
            let interpolated = bigger.1 + t * (smaller.1 - bigger.1);
            assert!(
                psnr > interpolated,
                "qp {qp}: the rate-constrained point ({bytes} bytes, {psnr:.3} dB) decoded below \
                 the fixed-QP curve's {interpolated:.3} dB at the same rate"
            );
        }
    }

    /// Encodes `count` copies of one frame through the public factory at
    /// `configuration`, returning each coded sample's size in bytes.
    fn coded_sizes(
        frame: &VideoFrame,
        dimensions: crate::VideoDimensions,
        limits: Limits,
        configuration: Vec<u8>,
        count: u64,
    ) -> Vec<usize> {
        let mut encoder = native_hevc_video_encoder_factory()
            .create(&encoder_config(dimensions, configuration), &limits)
            .unwrap();
        (0..count)
            .map(|index| {
                let samples = block_on(encoder.encode(
                    FrameIndex(index),
                    FrameSource::Cpu(crate::CpuFrameSource {
                        frame,
                        orientation: crate::Orientation::TopLeft,
                    }),
                ))
                .unwrap();
                assert_eq!(samples.len(), 1);
                samples[0].data.len()
            })
            .collect()
    }

    /// The bits a picture is allowed at `bits_per_second`, for the timescale
    /// and frame duration [`encoder_config`] declares.
    fn picture_budget_bits(bits_per_second: u64) -> u64 {
        bits_per_second * 1_001 / 30_000
    }

    /// The acceptance criterion for the target-bitrate operating point: a
    /// caller asks the public factory for a rate and the stream tracks it.
    ///
    /// The target is not guessed — it is one picture's actual cost at QP 26,
    /// turned into a bitrate — so the assertion is about the loop converging
    /// rather than about this writer's absolute efficiency. The tolerance is
    /// 25 percent of the per-picture budget: `SliceQpY` is an integer and one
    /// step of it is worth about 12 percent of the rate, so no feedback loop
    /// that picks a QP per picture can promise tighter than a couple of steps
    /// on a source it cannot split.
    ///
    /// Every picture here is the same frame, so the stream is all IDR
    /// pictures (a keyframe interval of one): P pictures of a still frame
    /// cost next to nothing at any QP, and no target above that is reachable.
    /// [`a_bitrate_configuration_with_p_pictures_tracks_the_target`] is the
    /// same check on moving content with P pictures.
    #[test]
    fn a_bitrate_configuration_codes_a_stream_whose_size_tracks_the_target() {
        let (frame, dimensions, limits) = test_frame(64);
        let at_qp_26 = coded_sizes(&frame, dimensions, limits, vec![26], 1)[0];
        let bits_per_second = (at_qp_26 as u64 * 8) * 30_000 / 1_001;
        let budget = picture_budget_bits(bits_per_second);

        let intra_only = |bits_per_second: u64| {
            [(bits_per_second as u32).to_be_bytes(), 1_u32.to_be_bytes()].concat()
        };
        let sizes = coded_sizes(&frame, dimensions, limits, intra_only(bits_per_second), 12);
        // The opening picture is coded before the loop has an observation, so
        // the rate it tracks is the steady state after it.
        let settled = &sizes[6..];
        let mean_bits = settled.iter().map(|&b| b as u64 * 8).sum::<u64>() / settled.len() as u64;
        let ratio = mean_bits as f64 / budget as f64;
        assert!(
            (0.75..=1.25).contains(&ratio),
            "the stream settled at {mean_bits} bits a picture against a {budget}-bit budget \
             ({ratio:.3}x), from {sizes:?}"
        );

        // A target the loop can also reach from the other side: half the rate
        // must code visibly smaller, not merely differently.
        let half = coded_sizes(
            &frame,
            dimensions,
            limits,
            intra_only(bits_per_second / 2),
            12,
        );
        let half_mean = half[6..].iter().sum::<usize>() / half[6..].len();
        let mean = settled.iter().sum::<usize>() / settled.len();
        assert!(
            half_mean < mean,
            "halving the target did not shrink the stream: {half_mean} against {mean} bytes"
        );
        let half_ratio = (half_mean as f64 * 8.0) / picture_budget_bits(bits_per_second / 2) as f64;
        assert!(
            (0.75..=1.25).contains(&half_ratio),
            "the halved target settled at {half_ratio:.3}x its budget, from {half:?}"
        );
    }

    /// A bitrate-configured stream is still a stream: it decodes through
    /// [`native_hevc_video_decoder_factory`] with distortion a lossy encode
    /// should have.
    #[test]
    fn a_bitrate_configured_stream_decodes_through_the_crates_own_decoder() {
        let (frame, dimensions, limits) = test_frame(64);
        let at_qp_26 = coded_sizes(&frame, dimensions, limits, vec![26], 1)[0];
        let bits_per_second = ((at_qp_26 as u64 * 8) * 30_000 / 1_001) as u32;
        let psnr = round_trip_psnr(
            &frame,
            dimensions,
            limits,
            bits_per_second.to_be_bytes().to_vec(),
        );
        assert!(
            psnr.is_finite() && psnr > 25.0,
            "a bitrate-targeted stream should decode recognizably: {psnr:.2} dB"
        );
    }

    /// The other half of the issue: the bitrate path is what puts
    /// `ModeSearch::RateDistortion` into production. Its first picture must be
    /// exactly the rate-constrained writer's at the QP rate control opens on,
    /// and not the fixed-QP writer's at that same QP.
    #[test]
    fn the_bitrate_operating_point_codes_the_rate_constrained_decision() {
        let (frame, dimensions, limits) = test_frame(64);
        let bits_per_second = 400_000_u32;
        let opening_qp = RateController::new(bits_per_second, 30_000, 1_001, 64 * 64).qp();
        let sample = {
            let mut encoder = native_hevc_video_encoder_factory()
                .create(
                    &encoder_config(dimensions, bits_per_second.to_be_bytes().to_vec()),
                    &limits,
                )
                .unwrap();
            block_on(encoder.encode(
                FrameIndex(0),
                FrameSource::Cpu(crate::CpuFrameSource {
                    frame: &frame,
                    orientation: crate::Orientation::TopLeft,
                }),
            ))
            .unwrap()[0]
                .data
                .clone()
        };
        let (y, cb, cr) = rgba_to_yuv420(&frame, crate::Orientation::TopLeft).unwrap();
        let rate_constrained = length_prefixed_vcl(
            &encode_idr_residual_au_rate_constrained(&y, &cb, &cr, 64, 64, opening_qp)
                .unwrap()
                .0,
        )
        .unwrap();
        assert_eq!(
            sample, rate_constrained,
            "the bitrate path did not code the rate-constrained decision at QP {opening_qp}"
        );
        let fixed = length_prefixed_vcl(
            &encode_idr_residual_au(&y, &cb, &cr, 64, 64, opening_qp)
                .unwrap()
                .0,
        )
        .unwrap();
        assert_ne!(
            sample, fixed,
            "the rate-constrained decision made no difference at QP {opening_qp}"
        );
    }

    /// A lossy stream must declare the parameter sets its own writer emits,
    /// because `create` probes with the selected writer rather than the PCM
    /// one — including the decoded picture buffer and output reordering its
    /// B pictures need.
    #[test]
    fn a_lossy_stream_declares_the_parameter_sets_its_own_writer_emits() {
        let (frame, dimensions, limits) = test_frame(16);
        let lossy = native_hevc_video_encoder_factory()
            .create(&encoder_config(dimensions, vec![26]), &limits)
            .unwrap();
        let declared = parse_hvcc(&lossy.config().decoder_config[8..]).unwrap();
        let (y, cb, cr) = rgba_to_yuv420(&frame, crate::Orientation::TopLeft).unwrap();
        let (au, _) =
            encode_idr_residual_au_reordered(&y, &cb, &cr, 16, 16, 26, false, B_PICTURES as u32)
                .unwrap();
        let written = collect_nal_units(&au).unwrap();
        for kind in [32_u8, 33, 34] {
            let declared = declared
                .nal_units
                .iter()
                .find(|unit| unit.header.nal_unit_type == kind)
                .unwrap_or_else(|| panic!("lossy hvcC omitted parameter set {kind}"));
            let written = written
                .iter()
                .find(|unit| unit.header.nal_unit_type == kind)
                .unwrap_or_else(|| panic!("lossy access unit omitted parameter set {kind}"));
            assert_eq!(
                declared.escaped, written.escaped,
                "declared parameter set {kind} differs from the one the residual writer emits"
            );
        }
    }

    /// Frame `index` of a moving test sequence: a texture drifting by a
    /// fractional amount each frame, and a bright square crossing it.
    fn moving_frame(side: u32, index: u64) -> VideoFrame {
        let limits = Limits::default();
        let dimensions = crate::VideoDimensions::new(side, side, &limits).unwrap();
        let side = side as usize;
        let t = index as f64;
        let mut pixels = vec![0_u8; side * side * 4];
        for (i, pixel) in pixels.chunks_exact_mut(4).enumerate() {
            let (x, y) = ((i % side) as f64, (i / side) as f64);
            let (fx, fy) = (x + t * 1.5, y + t * 0.75);
            let texture = 120.0 + 60.0 * (fx * 0.19).sin() * (fy * 0.15).cos();
            let (sx, sy) = (4.0 + t * 2.0, 8.0 + t);
            let inside = x >= sx && x < sx + 12.0 && y >= sy && y < sy + 12.0;
            let v = if inside { 220.0 } else { texture };
            let v = v.round() as u8;
            pixel.copy_from_slice(&[v, v.wrapping_add(25), 255 - v / 2, 255]);
        }
        VideoFrame::new(
            dimensions,
            PixelFormat::Rgba8,
            ColorRange::Limited,
            vec![Plane {
                data: pixels,
                stride: side * 4,
            }],
            &limits,
        )
        .unwrap()
    }

    /// Encode `frames` through the public factory at `configuration`, frames
    /// still waiting for an anchor included.
    fn encode_frames(frames: &[VideoFrame], configuration: Vec<u8>) -> Vec<EncodedSample> {
        let dimensions = frames[0].dimensions;
        let mut encoder = native_hevc_video_encoder_factory()
            .create(
                &encoder_config(dimensions, configuration),
                &Limits::default(),
            )
            .unwrap();
        let mut samples = Vec::new();
        for (index, frame) in frames.iter().enumerate() {
            samples.extend(
                block_on(encoder.encode(
                    FrameIndex(index as u64),
                    FrameSource::Cpu(crate::CpuFrameSource {
                        frame,
                        orientation: crate::Orientation::TopLeft,
                    }),
                ))
                .unwrap(),
            );
        }
        samples.extend(block_on(encoder.finish()).unwrap());
        samples
    }

    #[test]
    fn a_keyframe_interval_codes_p_and_b_pictures_between_idr_pictures() {
        let frames: Vec<VideoFrame> = (0..10).map(|i| moving_frame(64, i)).collect();
        let samples = encode_frames(&frames, vec![26, 0, 0, 0, 4]);
        let sync: Vec<usize> = (0..samples.len()).filter(|&i| samples[i].is_sync).collect();
        assert_eq!(sync, [0, 4, 8], "an IDR picture every four pictures");
        // Each anchor is coded before the two B pictures shown ahead of it;
        // the last picture, with no anchor after it, is coded as one.
        let duration = i64::from(samples[0].duration);
        let shown: Vec<i64> = samples.iter().map(|s| s.pts / duration).collect();
        assert_eq!(shown, [0, 3, 1, 2, 4, 7, 5, 6, 8, 9]);
        for (position, sample) in samples.iter().enumerate() {
            assert_eq!(
                sample.dts,
                position as i64 * duration,
                "decode times count samples"
            );
            let b =
                sample.pts < sample.dts || (position > 0 && sample.pts < samples[position - 1].pts);
            let expected = if sample.is_sync {
                SampleDependency::INDEPENDENT
            } else if b {
                SampleDependency {
                    is_depended_on: 2,
                    ..SampleDependency::DEPENDENT
                }
            } else {
                SampleDependency::DEPENDENT
            };
            assert_eq!(sample.dependency, expected, "sample {position}");
        }
        let (key, inter): (Vec<_>, Vec<_>) = samples.iter().partition(|s| s.is_sync);
        let mean = |s: &[&EncodedSample]| s.iter().map(|s| s.data.len()).sum::<usize>() / s.len();
        assert!(
            mean(&inter) * 2 < mean(&key),
            "P and B pictures should cost well under an IDR picture: {} vs {} bytes",
            mean(&inter),
            mean(&key)
        );

        // An interval of one keeps every picture an IDR picture.
        let intra = encode_frames(&frames[..3], vec![26, 0, 0, 0, 1]);
        assert!(intra.iter().all(|s| s.is_sync));
        // The one-byte form defaults to one second, so inter pictures follow.
        let default = encode_frames(&frames[..3], vec![26]);
        assert_eq!(
            default.iter().map(|s| s.is_sync).collect::<Vec<_>>(),
            [true, false, false]
        );
        assert_eq!(
            default
                .iter()
                .map(|s| s.pts / i64::from(s.duration))
                .collect::<Vec<_>>(),
            [0, 2, 1],
            "a waiting frame is coded on finish"
        );
        // Lossless PCM stays all IDR.
        let pcm = encode_frames(&frames[..3], Vec::new());
        assert!(pcm.iter().all(|s| s.is_sync));
    }

    #[test]
    fn a_stream_with_p_and_b_pictures_decodes_through_the_crates_own_decoder() {
        let frames: Vec<VideoFrame> = (0..9).map(|i| moving_frame(64, i)).collect();
        for configuration in [
            vec![30, 0, 0, 0, 4],
            [300_000_u32.to_be_bytes(), 4_u32.to_be_bytes()].concat(),
        ] {
            let mut encoder = native_hevc_video_encoder_factory()
                .create(
                    &encoder_config(frames[0].dimensions, configuration.clone()),
                    &Limits::default(),
                )
                .unwrap();
            let mut coded = Vec::new();
            for (index, frame) in frames.iter().enumerate() {
                coded.extend(
                    block_on(encoder.encode(
                        FrameIndex(index as u64),
                        FrameSource::Cpu(crate::CpuFrameSource {
                            frame,
                            orientation: crate::Orientation::TopLeft,
                        }),
                    ))
                    .unwrap(),
                );
            }
            coded.extend(block_on(encoder.finish()).unwrap());
            assert!(block_on(encoder.finish()).unwrap().is_empty());
            // The samples in decoding order, each with its presentation
            // position.
            let samples: Vec<EncodedVideoSample> = coded
                .into_iter()
                .map(|sample| EncodedVideoSample {
                    presentation_index: FrameIndex(
                        (sample.pts / i64::from(sample.duration)) as u64,
                    ),
                    random_access: sample.is_sync,
                    data: sample.data,
                })
                .collect();
            let mut reader = ExactFrameReader::new(
                &native_hevc_video_decoder_factory(),
                VideoDecoderConfig {
                    codec: Codec::Hevc,
                    profile: CodecProfile::HevcMain,
                    coded_dimensions: frames[0].dimensions,
                    output_format: PixelFormat::Rgba8,
                    color_range: ColorRange::Limited,
                    hardware: HardwarePreference::Avoid,
                    configuration: encoder.config().decoder_config.clone(),
                },
                samples,
                Limits::default(),
            )
            .unwrap();
            // Every picture, in order, then one in the middle of an interval
            // again, which the reader has to reach from its IDR picture.
            for index in (0..frames.len()).chain([6]) {
                let decoded = reader
                    .get(FrameIndex(index as u64), &crate::CancellationToken::new())
                    .unwrap();
                let psnr = frame_psnr_db(&frames[index], &decoded);
                assert!(
                    psnr > 28.0,
                    "{configuration:?}: picture {index} decoded at {psnr:.2} dB"
                );
            }
        }
    }

    #[test]
    fn a_bitrate_configuration_with_p_pictures_tracks_the_target() {
        // The target is what the fixed-QP stream spends at QP 30 over the
        // same pictures and interval, so it is reachable by construction.
        let frames: Vec<VideoFrame> = (0..30).map(|i| moving_frame(64, i)).collect();
        let interval = 10_u32;
        let fixed = encode_frames(&frames, [&[30][..], &interval.to_be_bytes()].concat());
        let mean_bits = fixed.iter().map(|s| s.data.len() as u64 * 8).sum::<u64>() / 30;
        let bits_per_second = (mean_bits * 30_000 / 1_001) as u32;
        let samples = encode_frames(
            &frames,
            [bits_per_second.to_be_bytes(), interval.to_be_bytes()].concat(),
        );
        // The first interval is the loop finding its feet; judge the rest.
        let settled = &samples[10..];
        let spent = settled.iter().map(|s| s.data.len() as u64 * 8).sum::<u64>();
        let ratio = spent as f64 / (picture_budget_bits(u64::from(bits_per_second)) * 20) as f64;
        let sizes: Vec<usize> = samples.iter().map(|s| s.data.len()).collect();
        assert!(
            (0.7..=1.3).contains(&ratio),
            "the stream settled at {ratio:.3}x its budget, from {sizes:?}"
        );
        let key = samples[20].data.len();
        let p = samples[21..30].iter().map(|s| s.data.len()).sum::<usize>() / 9;
        assert!(
            key > 2 * p,
            "the IDR picture gets the larger share: {key} vs {p}"
        );
    }

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let waker = Waker::noop();
        let mut context = Context::from_waker(waker);
        let mut future = pin!(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
        }
    }
}
