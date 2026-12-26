//! AC-3 (Dolby Digital, ATSC A/52) encoding: zvidlib's own pure-Rust
//! encoder, and Media Foundation's Dolby Digital encoder on Windows where
//! it is installed.
//!
//! The pure-Rust encoder, in [`software`], runs on every target. It shares
//! its bit allocation, tables and CRC with `zvidlib-ac3-decoder`, so every
//! frame carries exactly the mantissa bits a decoder expects. The Windows
//! backend encodes through the Dolby Digital encoder MFT.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports [`native_ac3_audio_encoder_factory`] and
//! [`ac3_audio_encoder_factory`] from its `ac3` module. Depend on `zvidlib`
//! rather than on this crate directly.

#[allow(unused_imports)]
use zvidlib_core::*;

#[doc(hidden)]
pub mod software;
#[cfg(windows)]
#[doc(hidden)]
pub mod windows_mf;

use crate::codec::parse_audio_bit_rate;
use crate::{
    AudioEncoder, AudioEncoderConfig, AudioEncoderFactory, Codec, CodecImplementation,
    CodecProfile, CodecSupport, Error, ErrorKind, HardwarePreference, Limits, Result,
};

pub use software::SoftwareAc3Encoder;

/// Samples per channel in every AC-3 sync frame.
pub const AC3_FRAME_SAMPLES: u32 = 1536;

/// Returns the AC-3 encoder factory that prefers the platform encoder.
///
/// The same as [`ac3_audio_encoder_factory`] with
/// [`HardwarePreference::Prefer`]: Windows encodes through Media
/// Foundation's Dolby Digital encoder where it is installed and accepts the
/// configuration, and every other target, or a configuration it rejects,
/// encodes with zvidlib's pure-Rust encoder.
///
/// The encoder takes one to six channels at 32, 44.1 or 48 kHz, interleaved
/// in WAVE order: mono; stereo; L R C; L R C and one surround; L R C Ls Rs;
/// and 5.1 as L R C LFE Ls Rs. [`AudioEncoderConfig::configuration`] is
/// either empty, for a default of 96 kb/s mono, 192 kb/s stereo and up to
/// 448 kb/s for 5.1, or four big-endian bytes naming a target bit rate in
/// bits a second, which is rounded to the nearest AC-3 rate from 32 to
/// 640 kb/s. The encoder config's `decoder_config` is the `dac3` box an MP4
/// `ac-3` sample entry carries; Matroska's `A_AC3` has no `CodecPrivate`.
///
/// Every emitted sample is one 1536-sample sync frame. The pure-Rust
/// encoder's delay is 256 samples, reported as [`crate::AudioGapless`]
/// priming, so a muxed track trims to exactly the samples encoded.
pub fn native_ac3_audio_encoder_factory() -> impl AudioEncoderFactory {
    ac3_audio_encoder_factory(HardwarePreference::Prefer)
}

/// Returns an AC-3 encoder factory with an explicit backend preference.
///
/// * [`HardwarePreference::Require`] uses only the platform encoder, Media
///   Foundation's on Windows, and reports
///   [`CodecSupport::HardwareUnavailable`] where there is none.
/// * [`HardwarePreference::Prefer`] uses the platform encoder when it
///   accepts the configuration and zvidlib's pure-Rust encoder otherwise.
/// * [`HardwarePreference::Avoid`] always uses the pure-Rust encoder, so the
///   output is the same on every target.
pub fn ac3_audio_encoder_factory(hardware: HardwarePreference) -> impl AudioEncoderFactory {
    Ac3EncoderFactory { hardware }
}

#[derive(Clone, Copy, Debug)]
struct Ac3EncoderFactory {
    hardware: HardwarePreference,
}

const SOFTWARE: CodecSupport = CodecSupport::Supported {
    implementation: CodecImplementation::Software,
};

/// The bit rate, in bits a second, a configuration asks for: its target
/// rounded to an AC-3 rate, or the channel count's default.
fn requested_bit_rate(configuration: &AudioEncoderConfig) -> u32 {
    let requested = parse_audio_bit_rate(&configuration.configuration)
        .flatten()
        .unwrap_or_else(|| software::default_bit_rate(configuration.channels));
    software::bit_rate(software::bit_rate_code(requested))
}

impl Ac3EncoderFactory {
    /// What the platform encoder says about a configuration that already
    /// passed [`capability_without_backend`].
    fn platform_capability(configuration: &AudioEncoderConfig) -> CodecSupport {
        #[cfg(windows)]
        {
            windows_mf::capability(configuration, requested_bit_rate(configuration))
        }
        #[cfg(not(windows))]
        {
            let _ = configuration;
            CodecSupport::HardwareUnavailable
        }
    }

    fn create_platform(
        configuration: &AudioEncoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn AudioEncoder>> {
        #[cfg(windows)]
        {
            windows_mf::create(configuration, requested_bit_rate(configuration), limits)
        }
        #[cfg(not(windows))]
        {
            let _ = (configuration, limits);
            Err(Error::new(
                ErrorKind::Unsupported,
                "platform AC-3 encoding is only available on Windows",
            ))
        }
    }

    fn create_software(
        configuration: &AudioEncoderConfig,
        limits: &Limits,
    ) -> Box<dyn AudioEncoder> {
        software::create(
            configuration.sample_rate,
            configuration.channels,
            Some(requested_bit_rate(configuration)),
            limits,
        )
    }
}

impl AudioEncoderFactory for Ac3EncoderFactory {
    fn capability(&self, configuration: &AudioEncoderConfig) -> CodecSupport {
        if let unsupported @ (CodecSupport::UnsupportedCodec
        | CodecSupport::UnsupportedProfile
        | CodecSupport::InvalidConfiguration { .. }) = capability_without_backend(configuration)
        {
            return unsupported;
        }
        match self.hardware {
            HardwarePreference::Avoid => SOFTWARE,
            HardwarePreference::Require => Self::platform_capability(configuration),
            _ => match Self::platform_capability(configuration) {
                supported @ CodecSupport::Supported { .. } => supported,
                _ => SOFTWARE,
            },
        }
    }

    fn create(
        &self,
        configuration: &AudioEncoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn AudioEncoder>> {
        match capability_without_backend(configuration) {
            CodecSupport::Supported { .. } => {}
            CodecSupport::InvalidConfiguration { reason } => {
                return Err(Error::new(ErrorKind::InvalidInput, reason));
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "the AC-3 encoder requires the AC-3 codec and profile",
                ));
            }
        }
        match self.hardware {
            HardwarePreference::Avoid => Ok(Self::create_software(configuration, limits)),
            HardwarePreference::Require => match Self::platform_capability(configuration) {
                CodecSupport::Supported { .. } => Self::create_platform(configuration, limits),
                _ => Err(Error::new(
                    ErrorKind::Unsupported,
                    "no platform AC-3 encoder supports this configuration",
                )),
            },
            _ => match Self::platform_capability(configuration) {
                CodecSupport::Supported { .. } => Self::create_platform(configuration, limits)
                    .or_else(|_| Ok(Self::create_software(configuration, limits))),
                _ => Ok(Self::create_software(configuration, limits)),
            },
        }
    }
}

fn capability_without_backend(configuration: &AudioEncoderConfig) -> CodecSupport {
    if configuration.codec != Codec::Ac3 {
        return CodecSupport::UnsupportedCodec;
    }
    if configuration.profile != CodecProfile::Ac3 {
        return CodecSupport::UnsupportedProfile;
    }
    let invalid = |reason: &str| CodecSupport::InvalidConfiguration {
        reason: reason.into(),
    };
    if parse_audio_bit_rate(&configuration.configuration).is_none() {
        return invalid(
            "AC-3 encoder configuration is either empty or four big-endian bytes giving a \
             nonzero target bit rate in bits a second",
        );
    }
    if software::fscod(configuration.sample_rate).is_none() {
        return invalid("AC-3 carries 32, 44.1 and 48 kHz audio");
    }
    if software::Layout::for_channels(configuration.channels).is_none() {
        return invalid("the AC-3 encoder takes one to six channels");
    }
    if configuration.timescale != configuration.sample_rate {
        return invalid("AC-3 encoder timescale must equal the sample rate");
    }
    SOFTWARE
}

#[cfg(test)]
mod tests {
    use super::*;

    fn configuration() -> AudioEncoderConfig {
        AudioEncoderConfig {
            codec: Codec::Ac3,
            profile: CodecProfile::Ac3,
            sample_rate: 48_000,
            channels: 2,
            timescale: 48_000,
            configuration: Vec::new(),
        }
    }

    #[test]
    fn capability_rejects_what_ac3_cannot_carry() {
        let factory = ac3_audio_encoder_factory(HardwarePreference::Avoid);
        assert_eq!(factory.capability(&configuration()), SOFTWARE);
        type Change = fn(&mut AudioEncoderConfig);
        let cases: [(Change, bool); 7] = [
            (|c| c.codec = Codec::Aac, false),
            (|c| c.profile = CodecProfile::AacLowComplexity, false),
            (|c| c.configuration = vec![1], true),
            (|c| c.configuration = 0_u32.to_be_bytes().to_vec(), true),
            (|c| c.sample_rate = 96_000, true),
            (|c| c.channels = 7, true),
            (|c| c.timescale = 1000, true),
        ];
        for (change, invalid) in cases {
            let mut candidate = configuration();
            change(&mut candidate);
            let support = factory.capability(&candidate);
            assert_eq!(
                matches!(support, CodecSupport::InvalidConfiguration { .. }),
                invalid,
                "{support:?}"
            );
            assert_ne!(support, SOFTWARE);
            assert!(factory.create(&candidate, &Limits::default()).is_err());
        }
    }

    #[test]
    fn requested_bit_rates_round_to_ac3_rates() {
        let mut candidate = configuration();
        assert_eq!(requested_bit_rate(&candidate), 192_000);
        candidate.channels = 6;
        assert_eq!(requested_bit_rate(&candidate), 448_000);
        for (requested, expected) in [
            (1, 32_000),
            (100_000, 96_000),
            (104_000, 112_000),
            (700_000, 640_000),
        ] {
            candidate.configuration = u32::to_be_bytes(requested).to_vec();
            assert_eq!(requested_bit_rate(&candidate), expected, "{requested}");
        }
    }

    #[cfg(not(windows))]
    #[test]
    fn require_reports_no_platform_encoder_off_windows() {
        let factory = ac3_audio_encoder_factory(HardwarePreference::Require);
        assert_eq!(
            factory.capability(&configuration()),
            CodecSupport::HardwareUnavailable
        );
        assert!(
            factory
                .create(&configuration(), &Limits::default())
                .is_err()
        );
        let prefer = native_ac3_audio_encoder_factory();
        assert_eq!(prefer.capability(&configuration()), SOFTWARE);
        assert!(prefer.create(&configuration(), &Limits::default()).is_ok());
    }
}
