//! H.264/AVC encoding through the platform encoders (#716), VideoToolbox on
//! macOS and Media Foundation on Windows, in the same order the HEVC factory
//! tries them, and then the pure-Rust Baseline, Main, High and High 10
//! encoder (#718, #747, #959, #1012) as the last fallback, as the HEVC
//! factory falls back to its software encoder.

use crate::{
    Codec, CodecProfile, CodecSupport, Error, ErrorKind, Limits, Result, VideoEncoder,
    VideoEncoderConfig, VideoEncoderFactory,
};

/// Returns the H.264 encoder factory.
///
/// Takes [`CodecProfile::H264Baseline`], [`CodecProfile::H264Main`] or
/// [`CodecProfile::H264High`], and [`CodecProfile::H264High10`] and
/// [`CodecProfile::H264High422`], which only the pure-Rust encoder writes.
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
        // No platform encoder is asked for High 10 yet: only the pure-Rust
        // encoder writes it.
        if c.codec == Codec::H264 && c.profile == CodecProfile::H264High10 {
            return (Choice::Software, software);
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
        match Self::choose(c).0 {
            Choice::Platform => Self::create_platform(c, limits),
            Choice::Software => {
                zvidlib_h264_encoder::native_h264_video_encoder_factory().create(c, limits)
            }
        }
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
        Codec, CodecImplementation, ColorRange, Error, ErrorKind, HardwarePreference, Limits,
        PixelFormat, Result, VideoEncoder, VideoEncoderConfig,
    };
    use zvidlib_hardware::videotoolbox_encoder::{self, Settings};

    /// The VideoToolbox request `c` resolves to, or why it cannot be one.
    fn settings(c: &VideoEncoderConfig) -> std::result::Result<Settings, &'static str> {
        let (bits_per_second, frames) = parse_target_bitrate(&c.configuration)?;
        if !matches!(c.input_format, PixelFormat::Rgba8 | PixelFormat::Bgra8) {
            return Err("VideoToolbox H.264 encoding requires Rgba8 or Bgra8 input");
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
        videotoolbox_encoder::is_available(Codec::H264, c.coded_dimensions)
            .then_some(CodecImplementation::Hardware)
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
        if !videotoolbox_encoder::is_available(Codec::H264, c.coded_dimensions) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "hardware H.264 encoding is unavailable (VideoToolbox has no hardware H.264 \
                 encoder for this size)",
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

    /// The Media Foundation encoders a preference allows, in order.
    fn classes(c: &VideoEncoderConfig) -> &'static [MftClass] {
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
        // High 4:2:2, which no platform encoder takes, reaches it under
        // `Prefer` with a target bit rate too.
        let mut high_422 = config(
            HardwarePreference::Prefer,
            1_000_000_u32.to_be_bytes().to_vec(),
        );
        high_422.profile = CodecProfile::H264High422;
        assert_eq!(factory.capability(&high_422), software);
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
        // 10-bit High 4:2:2 takes `Yuv422p10`, and never under `Require`.
        let mut high_422_10 = config(HardwarePreference::Prefer, vec![30]);
        high_422_10.profile = CodecProfile::H264High422;
        high_422_10.input_format = PixelFormat::Yuv422p10;
        assert_eq!(factory.capability(&high_422_10), software);
        let encoder = factory.create(&high_422_10, &Limits::default()).unwrap();
        assert_eq!(encoder.backend_name(), "zvidlib");
        high_422_10.hardware = HardwarePreference::Require;
        assert!(!factory.capability(&high_422_10).is_supported());
    }

    /// High 10 goes to the pure-Rust encoder under every preference but
    /// `Require`, fixed QP or target bitrate, and only with `Yuv420p10`
    /// input.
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
                HardwarePreference::Prefer,
                1_000_000_u32.to_be_bytes().to_vec(),
            ),
        ] {
            assert_eq!(factory.capability(&c), software, "{:?}", c.hardware);
            let encoder = factory.create(&c, &Limits::default()).unwrap();
            assert_eq!(encoder.backend_name(), "zvidlib");
            assert_eq!(encoder.config().decoder_config[9], 110, "profile_idc");
        }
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
}
