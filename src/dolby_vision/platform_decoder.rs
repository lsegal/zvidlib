//! [`DolbyVisionDecoderFactory`]: the decoder factory for a Dolby Vision
//! track, which opens the platform's Dolby Vision decoder where the platform
//! reports one and the crate's pure-Rust decoder otherwise.

use super::platform::{Candidate, DolbyVisionDecodePath, select};
use crate::codec::{
    CodecImplementation, CodecSupport, VideoDecoder, VideoDecoderConfig, VideoDecoderFactory,
};
use crate::{Codec, DolbyVisionConfig, Error, ErrorKind, HardwarePreference, Limits, Result};

/// Returns the decoder factory for a track whose Dolby Vision configuration
/// record is `config`, such as [`crate::Track::dolby_vision`].
///
/// With `HardwarePreference::Prefer` or `Require`, a profile 8 HEVC track
/// opens on VideoToolbox's Dolby Vision decoder on macOS, or on a Media
/// Foundation Dolby Vision decoder MFT on Windows, where the platform reports
/// one (see [`DolbyVisionDecodePath`]); the platform's pictures are read back
/// as 10-bit 4:2:0 and returned as `Yuv420p10` or `Rgba8`, as the pure-Rust
/// HEVC decoder returns them. Everything else, and any platform decoder that
/// fails to open, falls back to the pure-Rust decoder for the base layer's
/// codec, with profile 5 reconstruction for HEVC; `Require` refuses the track
/// instead. `Avoid` always decodes in pure Rust.
/// [`DolbyVisionDecoderFactory::open`] reports which path a decoder took.
pub fn dolby_vision_video_decoder_factory(config: DolbyVisionConfig) -> DolbyVisionDecoderFactory {
    DolbyVisionDecoderFactory { config }
}

/// The decoder factory [`dolby_vision_video_decoder_factory`] returns.
#[derive(Clone, Copy, Debug)]
pub struct DolbyVisionDecoderFactory {
    config: DolbyVisionConfig,
}

impl DolbyVisionDecoderFactory {
    /// The Dolby Vision configuration record the factory decodes for.
    pub fn config(&self) -> DolbyVisionConfig {
        self.config
    }

    /// Opens a decoder for `configuration` and reports the path it took.
    pub fn open(
        &self,
        configuration: &VideoDecoderConfig,
        limits: &Limits,
    ) -> Result<(DolbyVisionDecodePath, Box<dyn VideoDecoder>)> {
        let selected = select(
            &self.config,
            configuration.codec,
            configuration.hardware,
            platform_candidates(&self.config, configuration, limits),
            || pure_rust(configuration, limits),
        )?;
        Ok((selected.path, selected.decoder))
    }

    /// The path [`Self::open`] would try first for `configuration`: the
    /// first platform path that takes the track and reports Dolby Vision
    /// decoding, or the pure-Rust path. A platform decoder that then fails to
    /// open still falls back.
    pub fn decode_path(&self, configuration: &VideoDecoderConfig) -> DolbyVisionDecodePath {
        if configuration.hardware == HardwarePreference::Avoid {
            return DolbyVisionDecodePath::PureRust;
        }
        let dimensions = configuration.coded_dimensions;
        platform_probes()
            .into_iter()
            .find(|&(path, reports)| {
                path.takes(&self.config, configuration.codec) && reports(dimensions)
            })
            .map_or(DolbyVisionDecodePath::PureRust, |(path, _)| path)
    }
}

impl VideoDecoderFactory for DolbyVisionDecoderFactory {
    fn capability(&self, configuration: &VideoDecoderConfig) -> CodecSupport {
        let software = VideoDecoderConfig {
            hardware: HardwarePreference::Avoid,
            ..configuration.clone()
        };
        let base = match base_factory(configuration.codec) {
            Ok(factory) => factory.capability(&software),
            Err(_) => return CodecSupport::UnsupportedCodec,
        };
        if self.decode_path(configuration).is_platform() {
            if let CodecSupport::Supported { .. } = base {
                return CodecSupport::Supported {
                    implementation: CodecImplementation::Hardware,
                };
            }
        }
        if configuration.hardware == HardwarePreference::Require
            && matches!(base, CodecSupport::Supported { .. })
        {
            return CodecSupport::HardwareUnavailable;
        }
        base
    }

    fn create(
        &self,
        configuration: &VideoDecoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn VideoDecoder>> {
        self.open(configuration, limits).map(|(_, decoder)| decoder)
    }
}

/// The crate's own decoder for the base layer's codec, in pure Rust.
fn pure_rust(configuration: &VideoDecoderConfig, limits: &Limits) -> Result<Box<dyn VideoDecoder>> {
    let software = VideoDecoderConfig {
        hardware: HardwarePreference::Avoid,
        ..configuration.clone()
    };
    base_factory(configuration.codec)?.create(&software, limits)
}

fn base_factory(codec: Codec) -> Result<Box<dyn VideoDecoderFactory>> {
    match codec {
        Codec::Hevc => Ok(Box::new(crate::native_hevc_video_decoder_factory())),
        #[cfg(feature = "av1-decoder")]
        Codec::Av1 => Ok(Box::new(crate::native_av1_video_decoder_factory())),
        #[cfg(feature = "h264-decoder")]
        Codec::H264 => Ok(Box::new(crate::native_h264_video_decoder_factory())),
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "a Dolby Vision base layer is HEVC, AV1 or H.264, each with its <codec>-decoder \
             Cargo feature",
        )),
    }
}

/// Each platform path this target builds, with the probe for whether the
/// platform reports Dolby Vision decoding at a size, in the order they are
/// tried.
type Probe = fn(crate::VideoDimensions) -> bool;

fn platform_probes() -> Vec<(DolbyVisionDecodePath, Probe)> {
    vec![
        #[cfg(all(feature = "hardware", target_os = "macos"))]
        (
            DolbyVisionDecodePath::VideoToolbox,
            zvidlib_hardware::videotoolbox::is_dolby_vision_available as Probe,
        ),
        #[cfg(all(feature = "hardware", windows))]
        (
            DolbyVisionDecodePath::MediaFoundation,
            zvidlib_hardware::windows_mf::is_dolby_vision_available as Probe,
        ),
    ]
}

/// The platform paths this target builds, probed only for a track they
/// take.
#[allow(unused_variables)]
fn platform_candidates<'a>(
    config: &'a DolbyVisionConfig,
    configuration: &'a VideoDecoderConfig,
    limits: &'a Limits,
) -> Vec<Candidate<'a, Box<dyn VideoDecoder>>> {
    platform_probes()
        .into_iter()
        .map(|(path, reports)| {
            // Probing loads the platform decoder, so a track the path never
            // takes, or a preference that rules it out, skips the probe.
            let reported = configuration.hardware != HardwarePreference::Avoid
                && path.takes(config, configuration.codec)
                && reports(configuration.coded_dimensions);
            Candidate {
                path,
                reported,
                open: Box::new(move || open_platform(config, configuration, limits))
                    as Box<dyn FnOnce() -> Result<Box<dyn VideoDecoder>> + 'a>,
            }
        })
        .collect()
}

#[cfg_attr(
    not(all(feature = "hardware", any(target_os = "macos", windows))),
    allow(dead_code)
)]
fn open_platform(
    config: &DolbyVisionConfig,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<Box<dyn VideoDecoder>> {
    if configuration.configuration.len() as u64 > limits.max_allocation_bytes {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "HEVC configuration exceeds the allocation limit",
        ));
    }
    let payload = zvidlib_core::avc_config::configuration_record_payload(
        &configuration.configuration,
        "hvcC",
        "HEVC",
    )?;
    let record = zvidlib_hevc_syntax::hvcc::parse_hvcc(payload).map_err(|error| {
        Error::new(
            ErrorKind::MalformedMedia,
            format!("invalid hvcC configuration: {error}"),
        )
    })?;
    #[cfg(all(feature = "hardware", target_os = "macos"))]
    {
        zvidlib_hardware::videotoolbox::create_dolby_vision(
            configuration,
            limits,
            &record,
            config.box_type(),
            &config.to_record(),
        )
    }
    #[cfg(all(feature = "hardware", windows))]
    {
        let _ = config;
        zvidlib_hardware::windows_mf::create_dolby_vision(configuration, limits, &record)
    }
    #[cfg(not(all(feature = "hardware", any(target_os = "macos", windows))))]
    {
        let _ = (config, record);
        Err(Error::new(
            ErrorKind::Unsupported,
            "this target has no platform Dolby Vision decoder",
        ))
    }
}
