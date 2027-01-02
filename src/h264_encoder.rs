//! H.264/AVC encoding through the platform encoders (#716), VideoToolbox on
//! macOS and Media Foundation on Windows, in the same order the HEVC factory
//! tries them, and then the pure-Rust Baseline, Main, High, High 10 and High
//! 4:2:2 encoder (#718, #747, #959, #1012, #1013) as the last fallback, as the
//! HEVC factory falls back to its software encoder.
//!
//! High 10 and High 4:2:2 reach a platform encoder only when a capability
//! probe, cached for the life of the process, says the host's hardware
//! encodes the profile from the input format asked for (#1014), and only when
//! the stream it writes declares the same profile, chroma format and bit depth
//! in its `avcC` as the pure-Rust encoder's would. Anything else goes to the
//! pure-Rust encoder, so no encode it takes fails for want of hardware.

use std::sync::Mutex;

use crate::{
    Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange, Error, ErrorKind, Limits,
    PixelFormat, Result, VideoEncoder, VideoEncoderConfig, VideoEncoderFactory,
};

/// Returns the H.264 encoder factory.
///
/// Takes [`CodecProfile::H264Baseline`], [`CodecProfile::H264Main`] or
/// [`CodecProfile::H264High`], and [`CodecProfile::H264High10`] and
/// [`CodecProfile::H264High422`], which the pure-Rust encoder writes and a
/// hardware encoder writes only where the host reports it can, described
/// below.
/// [`VideoEncoderConfig::configuration`] is four
/// big-endian bytes of target bitrate in bits a second, optionally followed by
/// four big-endian bytes of keyframe interval in frames (zero meaning one
/// second). Samples are four-byte length-prefixed access units, and the
/// encoder's [`crate::EncoderConfig::decoder_config`] is the `avcC` box an
/// `avc1` MP4 track carries. The platform encoders write no B-frames, so every
/// sample's DTS equals its PTS; the pure-Rust encoder's Main and High streams
/// have B-frames, described below.
///
/// On macOS, `Prefer` and `Require` select VideoToolbox's hardware encoder,
/// which takes limited-range `Rgba8` or `Bgra8` input at even dimensions. On
/// Windows they select the GPU vendor's hardware Media Foundation encoder
/// (NVENC, Quick Sync or AMF), with `Prefer` falling back to the software
/// H.264 encoder Windows ships. Media Foundation also takes `Yuv420p8` input.
///
/// zvidlib's own pure-Rust encoder (`zvidlib-h264-encoder`) is the last
/// fallback: `Prefer` uses it where no platform encoder takes a configuration,
/// as on Linux, and `Avoid` uses it first. It takes
/// [`CodecProfile::H264Baseline`], which it writes as Constrained Baseline
/// with CAVLC, [`CodecProfile::H264Main`], which it writes with CABAC and two
/// B-frames between anchor frames, and [`CodecProfile::H264High`], which it
/// writes like Main with 8x8 transforms and Intra8x8 prediction too, with
/// limited-range `Rgba8` or `Bgra8` input at even dimensions, and
/// [`CodecProfile::H264High10`], which it writes like High with 10-bit
/// samples from limited-range `Yuv420p10` input, and
/// [`CodecProfile::H264High422`], which it writes like High with 4:2:2
/// chroma from `Rgba8` or `Bgra8` input at 8 bits or `Yuv422p10` input at 10,
/// both under every preference but
/// `Require` (which reports [`CodecSupport::HardwareUnavailable`]); besides
/// the target-bitrate forms it takes an empty configuration (QP 26) or one
/// byte of fixed QP from 0 to 51. Main and High samples come in decoding
/// order, with DTS counting up from zero and each frame's own PTS, so an MP4
/// track records signed composition offsets and still starts at zero; the
/// encoder holds up to two frames until the frame they predict from is
/// encoded or [`VideoEncoder::finish`] is called.
/// `Avoid` falls back to Windows' software Media Foundation encoder for what
/// the pure-Rust encoder does not take. Where nothing accepts a
/// configuration, `Require` reports [`CodecSupport::HardwareUnavailable`] and
/// the other preferences [`CodecSupport::UnsupportedCodec`] or why the
/// configuration is invalid.
///
/// High 10 and High 4:2:2 use a hardware encoder for `Prefer` and `Require`
/// target-bitrate configurations only where the host's encoder reports the
/// profile: High 10 from `Yuv420p10` input, and 8-bit High 4:2:2 from
/// limited-range `Rgba8` or `Bgra8`, which the hardware converts to 4:2:2
/// itself. On macOS that is VideoToolbox, where the hardware encoder lists the
/// profile level (`kVTProfileLevel_H264_High422_AutoLevel` on current Macs;
/// no macOS has a High 10 one yet); on Windows a hardware Media Foundation
/// encoder that accepts `eAVEncH264VProfile_High10` with P010 input or
/// `eAVEncH264VProfile_422` with ARGB32. What the host reports is probed once
/// a profile, input format, size and frame rate and kept for the life of the
/// process. A hardware stream whose `avcC` does not declare the profile,
/// chroma format and bit depth the pure-Rust encoder would is not used.
/// Without a hardware encoder, and always for 10-bit 4:2:2 and on Linux,
/// `Prefer` takes the pure-Rust encoder, and `Require` reports
/// [`CodecSupport::HardwareUnavailable`].
/// [`VideoEncoder::implementation`] and [`VideoEncoder::backend_name`] report
/// which encoder a created one is.
pub fn native_h264_video_encoder_factory() -> impl VideoEncoderFactory {
    H264EncoderFactory
}

struct H264EncoderFactory;

/// Which encoder a configuration goes to.
enum Choice {
    Platform,
    Software,
}

impl H264EncoderFactory {
    /// Picks the encoder for `c` with what the factory reports for it: the
    /// platform encoders first, except under `Avoid`, then the pure-Rust one.
    fn choose(c: &VideoEncoderConfig) -> (Choice, CodecSupport) {
        let software = zvidlib_h264_encoder::native_h264_video_encoder_factory().capability(c);
        if c.codec == Codec::H264 && is_probed_profile(c.profile) {
            return route_probed(c, HOST, software, |c| {
                PROBES.get_or_probe(c, platform::probe_profile)
            });
        }
        if c.hardware == crate::HardwarePreference::Avoid && software.is_supported() {
            return (Choice::Software, software);
        }
        let platform = Self::platform_capability(c);
        if platform.is_supported() || c.hardware == crate::HardwarePreference::Require {
            return (Choice::Platform, platform);
        }
        if software.is_supported() {
            return (Choice::Software, software);
        }
        // Neither takes it. Where no platform encoder exists at all and the
        // pure-Rust encoder takes the profile, its reason is the useful one.
        if platform == CodecSupport::UnsupportedCodec
            && matches!(software, CodecSupport::InvalidConfiguration { .. })
        {
            return (Choice::Software, software);
        }
        (Choice::Platform, platform)
    }

    fn platform_capability(c: &VideoEncoderConfig) -> CodecSupport {
        if c.codec != Codec::H264 {
            return CodecSupport::UnsupportedCodec;
        }
        if !is_h264_profile(c.profile) {
            return CodecSupport::UnsupportedProfile;
        }
        if let Err(reason) = parse_target_bitrate(&c.configuration) {
            return CodecSupport::InvalidConfiguration {
                reason: reason.into(),
            };
        }
        if let Some(implementation) = platform::capability(c) {
            return CodecSupport::Supported { implementation };
        }
        match platform::reason(c) {
            Some(reason) => CodecSupport::InvalidConfiguration { reason },
            None if c.hardware == crate::HardwarePreference::Require => {
                CodecSupport::HardwareUnavailable
            }
            None => CodecSupport::UnsupportedCodec,
        }
    }

    fn create_platform(c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
        if c.codec != Codec::H264 || !is_h264_profile(c.profile) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "the H.264 encoder takes Codec::H264 in the Baseline, Main or High profile",
            ));
        }
        parse_target_bitrate(&c.configuration)
            .map_err(|reason| Error::new(ErrorKind::InvalidInput, reason))?;
        platform::create(c, limits)
    }
}

impl VideoEncoderFactory for H264EncoderFactory {
    fn capability(&self, c: &VideoEncoderConfig) -> CodecSupport {
        Self::choose(c).1
    }

    fn create(&self, c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
        let software =
            || zvidlib_h264_encoder::native_h264_video_encoder_factory().create(c, limits);
        match Self::choose(c) {
            (Choice::Platform, support)
                if c.codec == Codec::H264 && is_probed_profile(c.profile) =>
            {
                if !support.is_supported() {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        format!(
                            "hardware H.264 {} encoding is unavailable (no hardware encoder on \
                             this host reports the profile for this input)",
                            probed_profile_name(c.profile)
                        ),
                    ));
                }
                match create_probed(c, limits) {
                    Ok(encoder) => Ok(encoder),
                    Err(error) if c.hardware == crate::HardwarePreference::Require => Err(error),
                    // The probe said yes but the encoder did not deliver: the
                    // pure-Rust encoder takes every configuration the probe
                    // is asked about.
                    Err(_) => software(),
                }
            }
            (Choice::Platform, _) => Self::create_platform(c, limits),
            (Choice::Software, _) => software(),
        }
    }
}

/// The platform whose encoders the factory routes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Host {
    /// VideoToolbox.
    MacOs,
    /// Media Foundation.
    Windows,
    /// No platform encoder: Linux, and any build without `hardware`.
    Other,
}

/// The platform this build routes to.
const HOST: Host = if cfg!(all(feature = "hardware", target_os = "macos")) {
    Host::MacOs
} else if cfg!(all(feature = "hardware", windows)) {
    Host::Windows
} else {
    Host::Other
};

/// The profiles only a capability probe sends to a platform encoder.
fn is_probed_profile(profile: CodecProfile) -> bool {
    matches!(
        profile,
        CodecProfile::H264High10 | CodecProfile::H264High422
    )
}

fn probed_profile_name(profile: CodecProfile) -> &'static str {
    match profile {
        CodecProfile::H264High10 => "High 10",
        _ => "High 4:2:2",
    }
}

/// Whether a hardware encoder could ever be asked for `c`, before any probe:
/// a target bitrate, limited range, and the input the hardware takes for the
/// profile - `Yuv420p10` for High 10, whose ten bits RGB would not carry, and
/// `Rgba8` or `Bgra8` for High 4:2:2, which the hardware converts to 8-bit
/// 4:2:2 itself. 10-bit 4:2:2 is never asked of hardware.
fn hardware_may_take(c: &VideoEncoderConfig) -> bool {
    let input = match c.profile {
        CodecProfile::H264High10 => c.input_format == PixelFormat::Yuv420p10,
        CodecProfile::H264High422 => {
            matches!(c.input_format, PixelFormat::Rgba8 | PixelFormat::Bgra8)
        }
        _ => false,
    };
    input && c.color_range == ColorRange::Limited && parse_target_bitrate(&c.configuration).is_ok()
}

/// Routes a High 10 or High 4:2:2 configuration on `host`: to its platform
/// encoder when the preference allows hardware, the configuration is one a
/// hardware encoder could take and `probe` says the host's does, and to the
/// pure-Rust encoder (whose verdict is `software`) otherwise. `Require`
/// without hardware is [`CodecSupport::HardwareUnavailable`]. `probe` is never
/// asked on a host without platform encoders.
fn route_probed(
    c: &VideoEncoderConfig,
    host: Host,
    software: CodecSupport,
    probe: impl FnOnce(&VideoEncoderConfig) -> bool,
) -> (Choice, CodecSupport) {
    let hardware = host != Host::Other
        && c.hardware != crate::HardwarePreference::Avoid
        && hardware_may_take(c)
        && probe(c);
    if hardware {
        return (
            Choice::Platform,
            CodecSupport::Supported {
                implementation: CodecImplementation::Hardware,
            },
        );
    }
    if c.hardware == crate::HardwarePreference::Require {
        return (Choice::Platform, CodecSupport::HardwareUnavailable);
    }
    (Choice::Software, software)
}

/// What a probe result is kept under: everything about a configuration a
/// platform encoder's answer depends on, but not its bitrate or keyframe
/// interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProbeKey {
    profile: CodecProfile,
    input_format: PixelFormat,
    width: u32,
    height: u32,
    timescale: u32,
    frame_duration: u32,
}

impl ProbeKey {
    fn of(c: &VideoEncoderConfig) -> Self {
        Self {
            profile: c.profile,
            input_format: c.input_format,
            width: c.coded_dimensions.width,
            height: c.coded_dimensions.height,
            timescale: c.timescale,
            frame_duration: c.frame_duration,
        }
    }
}

/// Probe results, kept so a host is asked about each configuration once: a
/// Media Foundation probe opens and configures every hardware encoder, and a
/// VideoToolbox one queries the media engine.
struct ProbeCache(Mutex<Vec<(ProbeKey, bool)>>);

impl ProbeCache {
    const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// The cached answer for `c`, or `probe`'s, which is kept.
    fn get_or_probe(
        &self,
        c: &VideoEncoderConfig,
        probe: impl FnOnce(&VideoEncoderConfig) -> bool,
    ) -> bool {
        let key = ProbeKey::of(c);
        let cached = |results: &[(ProbeKey, bool)]| {
            results
                .iter()
                .find(|(seen, _)| *seen == key)
                .map(|&(_, supported)| supported)
        };
        if let Some(supported) = cached(&self.0.lock().unwrap_or_else(|e| e.into_inner())) {
            return supported;
        }
        // Probed without the lock held, so a slow probe never blocks one for
        // another configuration; two threads racing on the same one both ask
        // and agree.
        let supported = probe(c);
        let mut results = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if cached(&results).is_none() {
            results.push((key, supported));
        }
        supported
    }
}

static PROBES: ProbeCache = ProbeCache::new();

/// The `avcC` fields the pure-Rust encoder declares for a High 10 or High
/// 4:2:2 configuration: `profile_idc`, the constraint flags, the chroma
/// format and the bit depth.
fn expected_record(c: &VideoEncoderConfig) -> (u8, u8, u8, u8) {
    match c.profile {
        CodecProfile::H264High10 => (110, 0, 1, 10),
        _ if c.input_format == PixelFormat::Yuv422p10 => (122, 0, 2, 10),
        _ => (122, 0, 2, 8),
    }
}

/// Why a hardware High 10 or High 4:2:2 stream's `avcC` is not the one the
/// pure-Rust encoder would declare, if it is not: a different profile or
/// constraint flags (and so codec string profile), chroma format or depth.
fn record_mismatch(c: &VideoEncoderConfig, decoder_config: &[u8]) -> Option<String> {
    let record = match crate::AvcConfigurationRecord::parse(decoder_config) {
        Ok(record) => record,
        Err(error) => return Some(error.message().to_owned()),
    };
    let found = (
        record.profile_idc,
        record.constraint_flags,
        record.chroma_format_idc,
        record.bit_depth_luma,
    );
    let expected = expected_record(c);
    (found != expected || record.bit_depth_chroma != record.bit_depth_luma).then(|| {
        format!(
            "the hardware encoder declared profile_idc {}, constraint flags {:#04x}, \
             chroma_format_idc {} and {}-bit samples where {} {:#04x} {} and {}-bit were asked for",
            found.0, found.1, found.2, found.3, expected.0, expected.1, expected.2, expected.3
        )
    })
}

/// A hardware High 10 or High 4:2:2 encoder for `c`, held to the `avcC` the
/// pure-Rust encoder would declare.
fn create_probed(c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
    parse_target_bitrate(&c.configuration)
        .map_err(|reason| Error::new(ErrorKind::InvalidInput, reason))?;
    let encoder = platform::create(c, limits)?;
    match record_mismatch(c, &encoder.config().decoder_config) {
        None => Ok(encoder),
        Some(reason) => Err(Error::new(
            ErrorKind::Unsupported,
            format!(
                "hardware H.264 {} encoding is unavailable ({reason})",
                probed_profile_name(c.profile)
            ),
        )),
    }
}

fn is_h264_profile(profile: CodecProfile) -> bool {
    matches!(
        profile,
        CodecProfile::H264Baseline | CodecProfile::H264Main | CodecProfile::H264High
    )
}

const OPERATING_POINT_HELP: &str = "H.264 encoding requires a target-bitrate configuration: four \
     big-endian bytes of nonzero bits a second, optionally followed by four big-endian bytes of \
     keyframe interval in frames";

/// The target bitrate and keyframe interval (zero for one second) a
/// configuration names.
fn parse_target_bitrate(configuration: &[u8]) -> std::result::Result<(u32, u32), &'static str> {
    let (bits_per_second, keyframe_interval) = match configuration {
        [a, b, c, d] => (u32::from_be_bytes([*a, *b, *c, *d]), 0),
        [a, b, c, d, e, f, g, h] => (
            u32::from_be_bytes([*a, *b, *c, *d]),
            u32::from_be_bytes([*e, *f, *g, *h]),
        ),
        _ => return Err(OPERATING_POINT_HELP),
    };
    if bits_per_second == 0 {
        return Err(OPERATING_POINT_HELP);
    }
    Ok((bits_per_second, keyframe_interval))
}

/// A keyframe interval of zero is one second, rounded up to a whole frame.
#[cfg_attr(
    not(all(feature = "hardware", any(windows, target_os = "macos"))),
    allow(dead_code)
)]
fn keyframe_interval(c: &VideoEncoderConfig, frames: u32) -> u32 {
    match frames {
        0 => c.timescale.div_ceil(c.frame_duration.max(1)).max(1),
        frames => frames,
    }
}

#[cfg(all(feature = "hardware", target_os = "macos"))]
mod platform {
    use super::{keyframe_interval, parse_target_bitrate};
    use crate::{
        Codec, CodecImplementation, CodecProfile, ColorRange, Error, ErrorKind, HardwarePreference,
        Limits, PixelFormat, Result, VideoEncoder, VideoEncoderConfig,
    };
    use zvidlib_hardware::videotoolbox_encoder::{self, Settings};

    /// The VideoToolbox request `c` resolves to, or why it cannot be one.
    fn settings(c: &VideoEncoderConfig) -> std::result::Result<Settings, &'static str> {
        let (bits_per_second, frames) = parse_target_bitrate(&c.configuration)?;
        match (c.profile, c.input_format) {
            (CodecProfile::H264High10, PixelFormat::Yuv420p10) => {}
            (CodecProfile::H264High10, _) => {
                return Err("VideoToolbox H.264 High 10 encoding requires Yuv420p10 input");
            }
            (_, PixelFormat::Rgba8 | PixelFormat::Bgra8) => {}
            _ => return Err("VideoToolbox H.264 encoding requires Rgba8 or Bgra8 input"),
        }
        if c.color_range != ColorRange::Limited {
            return Err("VideoToolbox H.264 encoding requires limited-range input");
        }
        if c.timescale == 0 || c.frame_duration == 0 || i32::try_from(c.timescale).is_err() {
            return Err(
                "VideoToolbox H.264 encoding requires a nonzero frame duration and a nonzero \
                 timescale below 2^31",
            );
        }
        if c.coded_dimensions.width % 2 != 0 || c.coded_dimensions.height % 2 != 0 {
            return Err("VideoToolbox H.264 encoding requires even dimensions");
        }
        let keyframe_interval = keyframe_interval(c, frames);
        if i32::try_from(bits_per_second).is_err() || i32::try_from(keyframe_interval).is_err() {
            return Err("VideoToolbox H.264 bitrate and keyframe interval must be below 2^31");
        }
        Ok(Settings {
            bits_per_second,
            quality: None,
            keyframe_interval,
        })
    }

    pub(super) fn capability(c: &VideoEncoderConfig) -> Option<CodecImplementation> {
        if c.hardware == HardwarePreference::Avoid {
            return None;
        }
        settings(c).ok()?;
        videotoolbox_encoder::is_profile_available(Codec::H264, c.profile, c.coded_dimensions)
            .then_some(CodecImplementation::Hardware)
    }

    /// Whether VideoToolbox's hardware encoder lists the High 10 or High
    /// 4:2:2 profile level `c` asks for at its size.
    pub(super) fn probe_profile(c: &VideoEncoderConfig) -> bool {
        settings(c).is_ok()
            && videotoolbox_encoder::is_profile_available(
                Codec::H264,
                c.profile,
                c.coded_dimensions,
            )
    }

    /// Why VideoToolbox could never take `c`, when that is why it is not
    /// supported. `None` when the host simply has no encoder for it.
    pub(super) fn reason(c: &VideoEncoderConfig) -> Option<String> {
        if c.hardware == HardwarePreference::Avoid {
            return None;
        }
        settings(c).err().map(Into::into)
    }

    pub(super) fn create(c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
        if c.hardware == HardwarePreference::Avoid {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "VideoToolbox does not encode H.264 under HardwarePreference::Avoid",
            ));
        }
        let settings = settings(c).map_err(|reason| Error::new(ErrorKind::InvalidInput, reason))?;
        if !videotoolbox_encoder::is_profile_available(Codec::H264, c.profile, c.coded_dimensions) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "hardware H.264 encoding is unavailable (VideoToolbox has no hardware H.264 \
                 encoder for this profile and size)",
            ));
        }
        videotoolbox_encoder::create(c, limits, settings)
    }
}

#[cfg(all(feature = "hardware", windows))]
mod platform {
    use super::{keyframe_interval, parse_target_bitrate};
    use crate::{
        CodecImplementation, ColorRange, Error, ErrorKind, HardwarePreference, Limits, Result,
        VideoEncoder, VideoEncoderConfig,
    };
    use zvidlib_hardware::windows_mf_encoder::{self, MftClass, OutputFormat, Settings};

    /// The Media Foundation request `c` resolves to, or why it cannot be one.
    fn settings(c: &VideoEncoderConfig) -> std::result::Result<Settings, String> {
        let (bits_per_second, frames) = parse_target_bitrate(&c.configuration)?;
        if c.color_range != ColorRange::Limited {
            return Err("Media Foundation H.264 encoding requires limited-range input".into());
        }
        let settings = Settings {
            format: OutputFormat::H264(c.profile),
            width: c.coded_dimensions.width,
            height: c.coded_dimensions.height,
            input_format: c.input_format,
            timescale: c.timescale,
            frame_duration: c.frame_duration,
            bits_per_second,
            quality: None,
            keyframe_interval: keyframe_interval(c, frames),
            color_description: None,
        };
        match settings.unsupported_reason() {
            Some(reason) => Err(reason),
            None => Ok(settings),
        }
    }

    /// The Media Foundation encoders a preference allows, in order. High 10
    /// and High 4:2:2 are only asked of the hardware ones, which the probe
    /// found, as Windows' software encoder writes neither.
    fn classes(c: &VideoEncoderConfig) -> &'static [MftClass] {
        if super::is_probed_profile(c.profile) {
            return &[MftClass::Hardware];
        }
        match c.hardware {
            HardwarePreference::Require => &[MftClass::Hardware],
            HardwarePreference::Avoid => &[MftClass::Software],
            _ => &[MftClass::Hardware, MftClass::Software],
        }
    }

    pub(super) fn capability(c: &VideoEncoderConfig) -> Option<CodecImplementation> {
        let settings = settings(c).ok()?;
        windows_mf_encoder::first_capable(settings, classes(c))
    }

    pub(super) fn reason(c: &VideoEncoderConfig) -> Option<String> {
        settings(c).err()
    }

    /// Whether a hardware Media Foundation encoder accepts the High 10 or
    /// High 4:2:2 profile and input `c` asks for, by configuring one.
    pub(super) fn probe_profile(c: &VideoEncoderConfig) -> bool {
        settings(c)
            .is_ok_and(|settings| windows_mf_encoder::probe(settings, MftClass::Hardware).is_ok())
    }

    pub(super) fn create(c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
        let settings = settings(c).map_err(|reason| Error::new(ErrorKind::InvalidInput, reason))?;
        windows_mf_encoder::create_first(settings, classes(c), limits, "H.264 encoding")
    }
}

#[cfg(not(all(feature = "hardware", any(windows, target_os = "macos"))))]
mod platform {
    use crate::{
        CodecImplementation, Error, ErrorKind, Limits, Result, VideoEncoder, VideoEncoderConfig,
    };

    pub(super) fn capability(_: &VideoEncoderConfig) -> Option<CodecImplementation> {
        None
    }

    pub(super) fn reason(_: &VideoEncoderConfig) -> Option<String> {
        None
    }

    pub(super) fn probe_profile(_: &VideoEncoderConfig) -> bool {
        false
    }

    pub(super) fn create(_: &VideoEncoderConfig, _: &Limits) -> Result<Box<dyn VideoEncoder>> {
        Err(Error::new(
            ErrorKind::Unsupported,
            "H.264 encoding is unavailable (no platform H.264 encoder exists for this target)",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CodecImplementation, ColorRange, HardwarePreference, PixelFormat, VideoDimensions,
    };

    fn config(hardware: HardwarePreference, configuration: Vec<u8>) -> VideoEncoderConfig {
        VideoEncoderConfig {
            codec: Codec::H264,
            profile: CodecProfile::H264High,
            coded_dimensions: VideoDimensions::new(320, 240, &Limits::default()).unwrap(),
            input_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware,
            timescale: 30,
            frame_duration: 1,
            configuration,
            color_description: None,
        }
    }

    #[test]
    fn the_h264_factory_rejects_other_codecs_profiles_and_operating_points() {
        let factory = native_h264_video_encoder_factory();
        let bitrate = 1_000_000_u32.to_be_bytes().to_vec();
        let mut other = config(HardwarePreference::Prefer, bitrate.clone());
        other.codec = Codec::Hevc;
        assert_eq!(factory.capability(&other), CodecSupport::UnsupportedCodec);
        let mut profile = config(HardwarePreference::Prefer, bitrate);
        profile.profile = CodecProfile::HevcMain;
        assert_eq!(
            factory.capability(&profile),
            CodecSupport::UnsupportedProfile
        );
        for c in [&other, &profile] {
            let error = factory.create(c, &Limits::default()).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Unsupported);
        }
        // No encoder takes a zero bit rate or five bytes. (The empty and
        // one-byte fixed-QP forms go to the pure-Rust encoder.)
        for configuration in [vec![0, 0, 0, 0], vec![0; 5]] {
            let c = config(HardwarePreference::Prefer, configuration);
            assert!(matches!(
                factory.capability(&c),
                CodecSupport::InvalidConfiguration { .. }
            ));
            assert_eq!(
                factory.create(&c, &Limits::default()).err().unwrap().kind(),
                ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            parse_target_bitrate(&[0, 1, 0, 0, 0, 0, 0, 12]),
            Ok((65_536, 12))
        );
    }

    /// Whatever the host, a preference is either met by the implementation it
    /// asks for or reported the way the factory documents.
    #[test]
    fn the_h264_factory_reports_each_preference_consistently() {
        let factory = native_h264_video_encoder_factory();
        let bitrate = 1_000_000_u32.to_be_bytes().to_vec();
        let require = factory.capability(&config(HardwarePreference::Require, bitrate.clone()));
        assert!(matches!(
            require,
            CodecSupport::Supported {
                implementation: CodecImplementation::Hardware
            } | CodecSupport::HardwareUnavailable
        ));
        let prefer = factory.capability(&config(HardwarePreference::Prefer, bitrate.clone()));
        assert!(!require.is_supported() || prefer == require);
        let avoid = factory.capability(&config(HardwarePreference::Avoid, bitrate.clone()));
        assert!(matches!(
            avoid,
            CodecSupport::Supported {
                implementation: CodecImplementation::Software
            } | CodecSupport::UnsupportedCodec
        ));
        for (hardware, support) in [
            (HardwarePreference::Require, require),
            (HardwarePreference::Prefer, prefer),
            (HardwarePreference::Avoid, avoid),
        ] {
            if !support.is_supported() {
                let error = factory
                    .create(&config(hardware, bitrate.clone()), &Limits::default())
                    .err()
                    .unwrap();
                assert_eq!(error.kind(), ErrorKind::Unsupported, "{hardware:?}");
            }
        }
    }

    /// The pure-Rust encoder takes `Avoid` first, and whatever the platform
    /// encoders do not take, such as a fixed QP, under `Prefer`.
    #[test]
    fn the_h264_factory_falls_back_to_the_pure_rust_encoder() {
        let factory = native_h264_video_encoder_factory();
        let software = CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        };
        let baseline = |hardware, configuration| {
            let mut c = config(hardware, configuration);
            c.profile = CodecProfile::H264Baseline;
            c
        };
        for c in [
            baseline(HardwarePreference::Avoid, Vec::new()),
            baseline(
                HardwarePreference::Avoid,
                1_000_000_u32.to_be_bytes().to_vec(),
            ),
            baseline(HardwarePreference::Prefer, vec![30]),
        ] {
            assert_eq!(factory.capability(&c), software, "{:?}", c.configuration);
            let encoder = factory.create(&c, &Limits::default()).unwrap();
            assert_eq!(encoder.backend_name(), "zvidlib");
            assert_eq!(&encoder.config().decoder_config[4..8], b"avcC");
        }
        // Main and High too, with B-frames.
        for (profile, profile_idc) in [
            (CodecProfile::H264Main, 77),
            (CodecProfile::H264High, 100),
            (CodecProfile::H264High422, 122),
        ] {
            let mut c = config(HardwarePreference::Avoid, vec![30]);
            c.profile = profile;
            assert_eq!(factory.capability(&c), software);
            let encoder = factory.create(&c, &Limits::default()).unwrap();
            assert_eq!(encoder.backend_name(), "zvidlib");
            assert_eq!(
                encoder.config().decoder_config[9],
                profile_idc,
                "profile_idc"
            );
        }
        // High 4:2:2 under `Prefer` with a target bit rate reaches it where
        // no hardware encoder reports the profile, and otherwise the hardware
        // writes the same profile.
        let mut high_422 = config(
            HardwarePreference::Prefer,
            1_000_000_u32.to_be_bytes().to_vec(),
        );
        high_422.profile = CodecProfile::H264High422;
        assert!(factory.capability(&high_422).is_supported());
        let encoder = factory.create(&high_422, &Limits::default()).unwrap();
        assert_eq!(
            record_mismatch(&high_422, &encoder.config().decoder_config),
            None
        );
        // A fixed QP, which no platform encoder takes, reaches it for High
        // under `Prefer` too.
        let high = config(HardwarePreference::Prefer, vec![30]);
        assert_eq!(factory.capability(&high), software);
        // Never under `Require`, and never for the profiles it does not write.
        let require = baseline(HardwarePreference::Require, vec![30]);
        assert!(!factory.capability(&require).is_supported());
        let mut hevc = config(HardwarePreference::Prefer, vec![30]);
        hevc.profile = CodecProfile::HevcMain;
        assert!(!factory.capability(&hevc).is_supported());
        // 10-bit High 4:2:2 takes `Yuv422p10`, never from hardware, and so
        // never under `Require`.
        let mut high_422_10 = config(HardwarePreference::Prefer, vec![30]);
        high_422_10.profile = CodecProfile::H264High422;
        high_422_10.input_format = PixelFormat::Yuv422p10;
        assert_eq!(factory.capability(&high_422_10), software);
        let encoder = factory.create(&high_422_10, &Limits::default()).unwrap();
        assert_eq!(encoder.backend_name(), "zvidlib");
        high_422_10.hardware = HardwarePreference::Require;
        assert!(!factory.capability(&high_422_10).is_supported());
    }

    /// High 10 goes to the pure-Rust encoder under `Avoid` and for fixed QP,
    /// and under `Prefer` with a target bitrate unless the host's hardware
    /// reports the profile, only with `Yuv420p10` input.
    #[test]
    fn the_h264_factory_encodes_high_10_in_pure_rust() {
        let factory = native_h264_video_encoder_factory();
        let software = CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        };
        let high10 = |hardware, configuration| {
            let mut c = config(hardware, configuration);
            c.profile = CodecProfile::H264High10;
            c.input_format = PixelFormat::Yuv420p10;
            c
        };
        for c in [
            high10(HardwarePreference::Avoid, vec![30]),
            high10(HardwarePreference::Prefer, vec![30]),
            high10(
                HardwarePreference::Avoid,
                1_000_000_u32.to_be_bytes().to_vec(),
            ),
        ] {
            assert_eq!(factory.capability(&c), software, "{:?}", c.hardware);
            let encoder = factory.create(&c, &Limits::default()).unwrap();
            assert_eq!(encoder.backend_name(), "zvidlib");
            assert_eq!(encoder.config().decoder_config[9], 110, "profile_idc");
        }
        // Whichever encoder `Prefer` picks for a target bitrate declares
        // High 10.
        let bitrate = high10(
            HardwarePreference::Prefer,
            1_000_000_u32.to_be_bytes().to_vec(),
        );
        let encoder = factory.create(&bitrate, &Limits::default()).unwrap();
        assert_eq!(
            record_mismatch(&bitrate, &encoder.config().decoder_config),
            None
        );
        // A fixed QP is never asked of hardware.
        let require = high10(HardwarePreference::Require, vec![30]);
        assert_eq!(
            factory.capability(&require),
            CodecSupport::HardwareUnavailable
        );
        assert!(factory.create(&require, &Limits::default()).is_err());
        let mut rgba = high10(HardwarePreference::Prefer, vec![30]);
        rgba.input_format = PixelFormat::Rgba8;
        assert!(matches!(
            factory.capability(&rgba),
            CodecSupport::InvalidConfiguration { .. }
        ));
    }

    /// A target-bitrate configuration no encoder takes is reported as invalid
    /// on every host: by the platform encoder where one exists, and by the
    /// pure-Rust encoder where none does.
    #[test]
    fn the_h264_factory_reports_why_no_encoder_takes_a_configuration() {
        let factory = native_h264_video_encoder_factory();
        let baseline = |hardware| {
            let mut c = config(hardware, 1_000_000_u32.to_be_bytes().to_vec());
            c.profile = CodecProfile::H264Baseline;
            c
        };
        let mut full_range = baseline(HardwarePreference::Prefer);
        full_range.color_range = ColorRange::Full;
        let mut odd = baseline(HardwarePreference::Prefer);
        odd.coded_dimensions = VideoDimensions::new(321, 241, &Limits::default()).unwrap();
        for c in [&full_range, &odd] {
            let support = factory.capability(c);
            assert!(
                matches!(support, CodecSupport::InvalidConfiguration { .. }),
                "{support:?}"
            );
            let error = factory.create(c, &Limits::default()).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
        }
        // Under `Avoid`, VideoToolbox stands aside and Media Foundation's
        // software encoder may not take the size, so the pure-Rust encoder's
        // reason for refusing YUV input is reported unless Media Foundation
        // takes it.
        let mut yuv = baseline(HardwarePreference::Avoid);
        yuv.input_format = PixelFormat::Yuv420p8;
        yuv.coded_dimensions = VideoDimensions::new(8_192, 8_192, &Limits::default()).unwrap();
        let support = factory.capability(&yuv);
        assert!(
            matches!(
                support,
                CodecSupport::InvalidConfiguration { .. }
                    | CodecSupport::Supported {
                        implementation: CodecImplementation::Software
                    }
            ),
            "{support:?}"
        );
    }

    fn probed(
        profile: CodecProfile,
        input_format: PixelFormat,
        hardware: HardwarePreference,
    ) -> VideoEncoderConfig {
        let mut c = config(hardware, 1_000_000_u32.to_be_bytes().to_vec());
        c.profile = profile;
        c.input_format = input_format;
        c
    }

    /// The configurations a hardware encoder is asked about: High 10 from
    /// `Yuv420p10` and 8-bit High 4:2:2 from RGB.
    fn probed_configs(hardware: HardwarePreference) -> [VideoEncoderConfig; 3] {
        [
            probed(CodecProfile::H264High10, PixelFormat::Yuv420p10, hardware),
            probed(CodecProfile::H264High422, PixelFormat::Rgba8, hardware),
            probed(CodecProfile::H264High422, PixelFormat::Bgra8, hardware),
        ]
    }

    const SOFTWARE: CodecSupport = CodecSupport::Supported {
        implementation: CodecImplementation::Software,
    };
    const HARDWARE: CodecSupport = CodecSupport::Supported {
        implementation: CodecImplementation::Hardware,
    };

    fn route(c: &VideoEncoderConfig, host: Host, probe: bool) -> (bool, CodecSupport, bool) {
        let mut asked = false;
        let (choice, support) = route_probed(c, host, SOFTWARE, |_| {
            asked = true;
            probe
        });
        (matches!(choice, Choice::Platform), support, asked)
    }

    /// On macOS and Windows, a probe that finds the profile sends `Prefer`
    /// and `Require` to the platform encoder, and one that does not sends
    /// `Prefer` to the pure-Rust encoder and leaves `Require` unavailable.
    /// `Avoid` never asks.
    #[test]
    fn high_10_and_422_route_by_the_probe_on_macos_and_windows() {
        for host in [Host::MacOs, Host::Windows] {
            for hardware in [HardwarePreference::Prefer, HardwarePreference::Require] {
                for c in probed_configs(hardware) {
                    let what =
                        format!("{host:?} {hardware:?} {:?} {:?}", c.profile, c.input_format);
                    assert_eq!(route(&c, host, true), (true, HARDWARE, true), "{what}");
                    let expected = match hardware {
                        HardwarePreference::Require => {
                            (true, CodecSupport::HardwareUnavailable, true)
                        }
                        _ => (false, SOFTWARE, true),
                    };
                    assert_eq!(route(&c, host, false), expected, "{what}");
                }
            }
            for c in probed_configs(HardwarePreference::Avoid) {
                assert_eq!(route(&c, host, true), (false, SOFTWARE, false), "{host:?}");
            }
        }
    }

    /// Linux, and any build without platform encoders, always uses the
    /// pure-Rust encoder for these profiles without probing anything.
    #[test]
    fn high_10_and_422_never_probe_on_linux() {
        for hardware in [HardwarePreference::Prefer, HardwarePreference::Avoid] {
            for c in probed_configs(hardware) {
                assert_eq!(route(&c, Host::Other, true), (false, SOFTWARE, false));
            }
        }
        for c in probed_configs(HardwarePreference::Require) {
            assert_eq!(
                route(&c, Host::Other, true),
                (true, CodecSupport::HardwareUnavailable, false)
            );
        }
    }

    /// What no hardware encoder is asked for is never probed, on any host:
    /// 10-bit 4:2:2, High 10 from RGB, full range and a fixed QP.
    #[test]
    fn high_10_and_422_probe_only_what_hardware_takes() {
        let mut full_range = probed(
            CodecProfile::H264High422,
            PixelFormat::Rgba8,
            HardwarePreference::Prefer,
        );
        full_range.color_range = ColorRange::Full;
        let mut fixed_qp = probed(
            CodecProfile::H264High10,
            PixelFormat::Yuv420p10,
            HardwarePreference::Prefer,
        );
        fixed_qp.configuration = vec![26];
        for c in [
            probed(
                CodecProfile::H264High422,
                PixelFormat::Yuv422p10,
                HardwarePreference::Prefer,
            ),
            probed(
                CodecProfile::H264High10,
                PixelFormat::Rgba8,
                HardwarePreference::Prefer,
            ),
            full_range,
            fixed_qp,
        ] {
            for host in [Host::MacOs, Host::Windows, Host::Other] {
                assert_eq!(route(&c, host, true), (false, SOFTWARE, false), "{host:?}");
            }
        }
    }

    /// A probe runs once a profile, input format, size and frame rate; a
    /// different bitrate reuses its answer.
    #[test]
    fn probe_results_are_cached_per_configuration() {
        let cache = ProbeCache::new();
        let mut probes = 0;
        let mut ask = |c: &VideoEncoderConfig, answer| {
            cache.get_or_probe(c, |_| {
                probes += 1;
                answer
            })
        };
        let high10 = probed(
            CodecProfile::H264High10,
            PixelFormat::Yuv420p10,
            HardwarePreference::Prefer,
        );
        assert!(ask(&high10, true));
        let mut other_bitrate = high10.clone();
        other_bitrate.configuration = 5_000_000_u32.to_be_bytes().to_vec();
        assert!(ask(&other_bitrate, false), "the first answer is kept");
        let mut bigger = high10.clone();
        bigger.coded_dimensions = VideoDimensions::new(640, 480, &Limits::default()).unwrap();
        assert!(!ask(&bigger, false));
        let high422 = probed(
            CodecProfile::H264High422,
            PixelFormat::Rgba8,
            HardwarePreference::Prefer,
        );
        assert!(!ask(&high422, false));
        assert!(!ask(&high422, true));
        assert_eq!(probes, 3);
    }

    /// The `avcC` a hardware stream is held to is exactly the pure-Rust
    /// encoder's profile, constraint flags, chroma format and depth, so the
    /// profile part of the codec string matches whichever encoder runs.
    #[test]
    fn hardware_streams_are_held_to_the_pure_rust_avcc() {
        let software = zvidlib_h264_encoder::native_h264_video_encoder_factory();
        let mut high_422_10 = probed(
            CodecProfile::H264High422,
            PixelFormat::Yuv422p10,
            HardwarePreference::Avoid,
        );
        high_422_10.configuration = vec![26];
        let mut configs = probed_configs(HardwarePreference::Avoid).to_vec();
        configs.push(high_422_10);
        for c in &configs {
            let encoder = software.create(c, &Limits::default()).unwrap();
            let avcc = &encoder.config().decoder_config;
            assert_eq!(
                record_mismatch(c, avcc),
                None,
                "{:?} {:?}",
                c.profile,
                c.input_format
            );
            let record = crate::AvcConfigurationRecord::parse(avcc).unwrap();
            assert_eq!(record.codec_profile().unwrap(), c.profile);
        }
        // A High (100) stream, as hardware without the profile might write,
        // is not taken for High 10 or High 4:2:2, nor 4:2:0 for 4:2:2.
        let high = software
            .create(
                &config(HardwarePreference::Avoid, vec![26]),
                &Limits::default(),
            )
            .unwrap();
        let high = &high.config().decoder_config;
        for c in &configs {
            let reason = record_mismatch(c, high).unwrap();
            assert!(reason.contains("profile_idc 100"), "{reason}");
        }
        let high10 = software.create(&configs[0], &Limits::default()).unwrap();
        let reason = record_mismatch(&configs[1], &high10.config().decoder_config).unwrap();
        assert!(reason.contains("chroma_format_idc 1"), "{reason}");
        assert!(record_mismatch(&configs[0], b"not an avcC").is_some());
    }

    /// `Require` without a hardware encoder for the profile fails to create,
    /// and `Prefer` creates whichever encoder capability reports.
    #[test]
    fn high_10_and_422_create_what_capability_reports() {
        let factory = native_h264_video_encoder_factory();
        for c in probed_configs(HardwarePreference::Require) {
            match factory.capability(&c) {
                CodecSupport::HardwareUnavailable => {
                    let error = factory.create(&c, &Limits::default()).err().unwrap();
                    assert_eq!(error.kind(), ErrorKind::Unsupported);
                }
                support => assert_eq!(support, HARDWARE),
            }
        }
        for c in probed_configs(HardwarePreference::Prefer) {
            assert!(factory.capability(&c).is_supported());
            let encoder = factory.create(&c, &Limits::default()).unwrap();
            assert_eq!(record_mismatch(&c, &encoder.config().decoder_config), None);
        }
    }
}
