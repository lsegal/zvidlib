//! H.264/AVC decoding through the platform hardware decoders, with the pure-Rust decoder of
//! `zvidlib-h264` behind them.
//!
//! The factory tries the same backends, in the same order, as the HEVC factory: NVIDIA NVDEC on
//! 64-bit Windows and Linux, D3D11-aware Media Foundation on Windows, and VideoToolbox on macOS.
//! Each is configured from the track's `avcC` record. A backend that is unavailable falls
//! through to the next, and the software decoder (#708) takes the track when none is, when
//! hardware is avoided, and in builds without the `hardware` feature. In the browser, WebCodecs
//! decodes H.264 directly from the same `avcC` record and `avc1.*` codec string (see
//! `zvidlib::derive_codec_string`), and the software decoder takes over where it cannot.
//!
//! High 10 and High 4:2:2 streams go to a backend only where it reports support for the
//! stream's bit depth and chroma format; [`routing`] holds that decision for every backend.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib).
//! Depend on `zvidlib` rather than on this crate directly.

#[allow(unused_imports)]
use zvidlib_core::*;

use crate::{
    AvcConfigurationRecord, Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange,
    Error, ErrorKind, HardwarePreference, Limits, PixelFormat, Result, VideoDecoder,
    VideoDecoderConfig, VideoDecoderFactory,
};

#[doc(hidden)]
pub mod routing;

use routing::{H264Backend, routes_to};

/// Returns the H.264 Baseline, Main, High, High 10 and High 4:2:2 decoder backend.
///
/// 8-bit 4:2:0 streams decode on NVIDIA NVDEC on supported 64-bit Windows/Linux hosts,
/// D3D11-aware Media Foundation on Windows, or VideoToolbox on macOS, whichever is available
/// first. 10-bit and 4:2:2 streams decode on NVDEC where the adapter's decode caps report the
/// format, or on VideoToolbox where the Mac creates a hardware session for it, but never on Media
/// Foundation, whose H.264 decoder outputs 8-bit 4:2:0 only. `Prefer` falls back to the pure-Rust
/// decoder when no backend takes the stream, `Require` reports
/// [`CodecSupport::HardwareUnavailable`] there, and `Avoid` always decodes in pure Rust. The
/// software decoder decodes frame-coded and interlaced (field picture and MBAFF) streams alike,
/// returning interlaced pictures as woven frames as the hardware backends do. Every backend
/// returns the same pixels.
pub fn native_h264_video_decoder_factory() -> impl VideoDecoderFactory {
    H264DecoderFactory
}

#[derive(Clone, Copy, Debug)]
struct H264DecoderFactory;

impl VideoDecoderFactory for H264DecoderFactory {
    fn capability(&self, configuration: &VideoDecoderConfig) -> CodecSupport {
        let record = match validate(configuration, &Limits::default()) {
            Ok(record) => record,
            Err(Rejection::Codec) => return CodecSupport::UnsupportedCodec,
            Err(Rejection::Profile) => return CodecSupport::UnsupportedProfile,
            Err(Rejection::Configuration(error)) => {
                return CodecSupport::InvalidConfiguration {
                    reason: error.message().to_owned(),
                };
            }
        };
        if configuration.hardware != HardwarePreference::Avoid
            && !routing::software_only(&record)
            && hardware_available(configuration, &record)
        {
            return CodecSupport::Supported {
                implementation: CodecImplementation::Hardware,
            };
        }
        if configuration.hardware == HardwarePreference::Require {
            return CodecSupport::HardwareUnavailable;
        }
        match zvidlib_h264::supports(configuration) {
            Ok(()) => CodecSupport::Supported {
                implementation: CodecImplementation::Software,
            },
            Err(error) => CodecSupport::InvalidConfiguration {
                reason: error.message().to_owned(),
            },
        }
    }

    fn create(
        &self,
        configuration: &VideoDecoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn VideoDecoder>> {
        let _record = match validate(configuration, limits) {
            Ok(record) => record,
            Err(Rejection::Codec) => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native H.264 decoder requires H.264",
                ));
            }
            Err(Rejection::Profile) => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native H.264 decoder supports the Baseline, Main, High, High 10 and High 4:2:2 profiles",
                ));
            }
            Err(Rejection::Configuration(error)) => return Err(error),
        };
        if configuration.hardware == HardwarePreference::Avoid {
            return zvidlib_h264::create_video_decoder(configuration, limits);
        }
        if routing::software_only(&_record) {
            if configuration.hardware == HardwarePreference::Prefer {
                return zvidlib_h264::create_video_decoder(configuration, limits);
            }
            return Err(Error::new(
                ErrorKind::Unsupported,
                "hardware H.264 decoding is unavailable (no hardware backend has a surface \
                 format for this stream's bit depth and chroma format, so it decodes in pure \
                 Rust only)",
            ));
        }
        #[cfg_attr(
            any(target_arch = "wasm32", not(feature = "hardware")),
            allow(unused_mut)
        )]
        let mut hardware_errors = Vec::<String>::new();
        #[cfg(all(
            feature = "hardware",
            any(windows, target_os = "linux"),
            target_pointer_width = "64"
        ))]
        if routes_to(H264Backend::Nvdec, &_record, true) {
            match zvidlib_hardware::nvdec::create_h264(
                configuration,
                limits,
                &_record,
                convert_picture,
            ) {
                Ok(decoder) => return Ok(decoder),
                Err(error) => hardware_errors.push(format!("NVDEC: {}", error.message())),
            }
        }
        #[cfg(all(feature = "hardware", windows))]
        if routes_to(H264Backend::MediaFoundation, &_record, true) {
            match zvidlib_hardware::windows_mf::create_h264(configuration, limits, &_record) {
                Ok(decoder) => return Ok(decoder),
                Err(error) => {
                    hardware_errors.push(format!("Media Foundation: {}", error.message()));
                }
            }
        }
        #[cfg(all(feature = "hardware", target_os = "macos"))]
        if routes_to(H264Backend::VideoToolbox, &_record, true) {
            match zvidlib_hardware::videotoolbox::create_h264(
                configuration,
                limits,
                &_record,
                convert_picture,
            ) {
                Ok(decoder) => return Ok(decoder),
                Err(error) => hardware_errors.push(format!("VideoToolbox: {}", error.message())),
            }
        }
        if configuration.hardware == HardwarePreference::Prefer {
            return zvidlib_h264::create_video_decoder(configuration, limits);
        }
        let detail = if hardware_errors.is_empty() {
            "no accelerated backend exists for this target".to_owned()
        } else {
            hardware_errors.join("; ")
        };
        Err(Error::new(
            ErrorKind::Unsupported,
            format!("hardware H.264 decoding is unavailable ({detail})"),
        ))
    }
}

/// Why a configuration is refused before any backend is asked.
enum Rejection {
    Codec,
    Profile,
    Configuration(Error),
}

/// Checks everything about `configuration` but the host's hardware, returning its `avcC` record.
fn validate(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> std::result::Result<AvcConfigurationRecord, Rejection> {
    if configuration.codec != Codec::H264 {
        return Err(Rejection::Codec);
    }
    if !matches!(
        configuration.profile,
        CodecProfile::H264Baseline
            | CodecProfile::H264Main
            | CodecProfile::H264High
            | CodecProfile::H264High10
            | CodecProfile::H264High422
    ) {
        return Err(Rejection::Profile);
    }
    let invalid =
        |message: &str| Rejection::Configuration(Error::new(ErrorKind::InvalidInput, message));
    let high10 = configuration.profile == CodecProfile::H264High10;
    let high422 = configuration.profile == CodecProfile::H264High422;
    match configuration.output_format {
        PixelFormat::Rgba8 => {}
        PixelFormat::Yuv420p10 if high10 || high422 => {}
        PixelFormat::Yuv422p10 if high422 => {}
        _ => {
            return Err(invalid(
                "native H.264 decoding outputs RGBA8, Yuv420p10 for 10-bit High 10 or 4:2:0 High \
                 4:2:2 streams, or Yuv422p10 for 10-bit 4:2:2 High 4:2:2 streams",
            ));
        }
    }
    // `Yuv420p10` and `Yuv422p10` return the samples unchanged, so only the
    // RGBA conversion depends on the range.
    if configuration.output_format == PixelFormat::Rgba8
        && configuration.color_range != ColorRange::Limited
    {
        return Err(invalid(
            "native H.264 RGBA output requires limited-range input",
        ));
    }
    if configuration.configuration.len() as u64 > limits.max_allocation_bytes {
        return Err(Rejection::Configuration(Error::new(
            ErrorKind::ResourceLimit,
            "H.264 configuration exceeds the allocation limit",
        )));
    }
    let record = AvcConfigurationRecord::parse(&configuration.configuration)
        .map_err(Rejection::Configuration)?;
    // A decoder opened for a lower profile does not take a stream of a higher one: Main does not
    // decode High's 8x8 transforms, and Baseline does not decode B-slices or CABAC.
    let allowed = match configuration.profile {
        CodecProfile::H264Baseline => record.profile_idc == 66,
        CodecProfile::H264Main => matches!(record.profile_idc, 66 | 77),
        CodecProfile::H264High => matches!(record.profile_idc, 66 | 77 | 100),
        CodecProfile::H264High10 => matches!(record.profile_idc, 66 | 77 | 100 | 110),
        _ => matches!(record.profile_idc, 66 | 77 | 100 | 110 | 122),
    };
    // 4:2:2 chroma is only valid in the High 4:2:2 profile itself.
    let format = if high422 && record.profile_idc == 122 {
        record.is_high422()
    } else if high10 || high422 {
        record.is_high10_420()
    } else {
        record.is_8bit_420()
    };
    if !allowed || !format {
        return Err(Rejection::Configuration(Error::new(
            ErrorKind::Unsupported,
            format!(
                "native H.264 decoder requires a 4:2:0 avcC configuration of 8 bits (or up to 10 \
                 in High 10, and 4:2:2 up to 10 in High 4:2:2) within the {:?} profile",
                configuration.profile
            ),
        )));
    }
    let wanted_chroma = match configuration.output_format {
        PixelFormat::Yuv420p10 => Some(1),
        PixelFormat::Yuv422p10 => Some(2),
        _ => None,
    };
    if let Some(chroma_format_idc) = wanted_chroma
        && ((record.bit_depth_luma, record.bit_depth_chroma) != (10, 10)
            || record.chroma_format_idc != chroma_format_idc)
    {
        // The format carries 10-bit samples unchanged; widening 8- or 9-bit
        // samples would misrepresent them.
        return Err(invalid(if chroma_format_idc == 1 {
            "Yuv420p10 output requires a 10-bit 4:2:0 H.264 stream"
        } else {
            "Yuv422p10 output requires a 10-bit 4:2:2 H.264 stream"
        }));
    }
    Ok(record)
}

/// Whether a backend this target builds takes `record`'s stream for `configuration`, by the
/// format-specific capability each reports, in preference order.
fn hardware_available(configuration: &VideoDecoderConfig, record: &AvcConfigurationRecord) -> bool {
    type Probe = fn(&VideoDecoderConfig, &AvcConfigurationRecord) -> bool;
    // The probes for the backends this target builds, in preference order.
    let backends: &[(H264Backend, Probe)] = &[
        #[cfg(all(
            feature = "hardware",
            any(windows, target_os = "linux"),
            target_pointer_width = "64"
        ))]
        (H264Backend::Nvdec, |configuration, record| {
            zvidlib_hardware::nvdec::is_h264_format_available(
                configuration.coded_dimensions,
                record,
            )
        }),
        #[cfg(all(feature = "hardware", windows))]
        (H264Backend::MediaFoundation, |configuration, _| {
            zvidlib_hardware::windows_mf::is_h264_available(configuration.coded_dimensions)
        }),
        #[cfg(all(feature = "hardware", target_os = "macos"))]
        (
            H264Backend::VideoToolbox,
            zvidlib_hardware::videotoolbox::is_h264_format_available,
        ),
    ];
    // A backend that never takes the format is not probed: its probe can create a session.
    backends
        .iter()
        .any(|&(backend, probe)| routes_to(backend, record, true) && probe(configuration, record))
}

/// Converts a High 10 or High 4:2:2 picture a hardware backend decoded exactly as the pure-Rust
/// decoder converts its own: to RGBA, or unchanged to `Yuv420p10` or `Yuv422p10`.
#[cfg(all(
    feature = "hardware",
    any(
        windows,
        all(target_os = "linux", target_pointer_width = "64"),
        target_os = "macos"
    )
))]
fn convert_picture(
    picture: zvidlib_hardware::h264::H264Picture,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<crate::VideoFrame> {
    let decoded = zvidlib_h264::DecodedPicture {
        width: u32::try_from(picture.width)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "H.264 picture width overflows"))?,
        height: u32::try_from(picture.height)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "H.264 picture height overflows"))?,
        bit_depth: u32::from(picture.format.bit_depth),
        planes: picture.planes,
        chroma_format_idc: picture.format.chroma_format_idc,
        poc: 0,
        full_range: configuration.color_range == ColorRange::Full,
        matrix_coefficients: None,
    };
    match configuration.output_format {
        PixelFormat::Yuv420p10 | PixelFormat::Yuv422p10 => {
            zvidlib_h264::picture_to_yuv420p10(&decoded, configuration.color_range, limits)
        }
        _ => zvidlib_h264::picture_to_rgba(&decoded, limits),
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod profile_tests;
