//! AC-3 (Dolby Digital, ATSC A/52) and E-AC-3 (Dolby Digital Plus, ETSI TS
//! 102 366 Annex E) encoding: zvidlib's own pure-Rust encoder, and Media
//! Foundation's Dolby encoders on Windows where they are installed.
//!
//! The pure-Rust encoder, in [`software`], runs on every target. It shares
//! its bit allocation, tables and CRC with `zvidlib-ac3-decoder`, so every
//! frame carries exactly the mantissa bits a decoder expects. The Windows
//! backend encodes through the Dolby Digital and Dolby Digital Plus encoder
//! MFTs.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports [`native_ac3_audio_encoder_factory`],
//! [`ac3_audio_encoder_factory`], [`native_eac3_audio_encoder_factory`] and
//! [`eac3_audio_encoder_factory`] from its `ac3` module. Depend on `zvidlib`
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

/// Samples per channel in every AC-3 sync frame, and in every E-AC-3
/// packet.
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
    Ac3EncoderFactory {
        hardware,
        format: Format::Ac3,
    }
}

/// Returns the E-AC-3 (Dolby Digital Plus) encoder factory that prefers the
/// platform encoder.
///
/// The same as [`eac3_audio_encoder_factory`] with
/// [`HardwarePreference::Prefer`]: Windows encodes through Media
/// Foundation's Dolby Digital Plus encoder where it is installed and accepts
/// the configuration, and every other target, or a configuration it rejects,
/// encodes with zvidlib's pure-Rust encoder.
///
/// The encoder takes the layouts the AC-3 encoder takes, mono through 5.1,
/// and 7.1 as eight channels in WAVE order: L R C LFE, the back pair, then
/// the side pair. 7.1 is a 5.1 independent substream and a dependent
/// substream carrying the side and back pairs; the independent substream's
/// surrounds mix the two pairs, so a 5.1 decoder still plays every
/// channel. Sample rates are 32, 44.1 and 48 kHz; any other is
/// `Unsupported`. [`AudioEncoderConfig::configuration`] is either empty, for
/// the AC-3 defaults and 768 kb/s for 7.1, or four big-endian bytes naming a
/// target bit rate in bits a second, clamped to 32 to 6144 kb/s (4096 kb/s
/// at 32 kHz and 5644.8 kb/s at 44.1 kHz for one substream, which no
/// E-AC-3 frame can exceed). The encoder config's `decoder_config` is the
/// `dec3` box an MP4 `ec-3` sample entry carries; Matroska's `A_EAC3` has no
/// `CodecPrivate`.
///
/// Every emitted sample is 1536 samples: six-block sync frames, or as many
/// shorter frames as high bit rates need, each independent frame followed
/// by its dependent frame. The pure-Rust encoder's delay is 256 samples,
/// reported as [`crate::AudioGapless`] priming. It codes no spectral
/// extension, coupling or adaptive hybrid transform.
pub fn native_eac3_audio_encoder_factory() -> impl AudioEncoderFactory {
    eac3_audio_encoder_factory(HardwarePreference::Prefer)
}

/// Returns an E-AC-3 encoder factory with an explicit backend preference,
/// which it honors as [`ac3_audio_encoder_factory`] does.
pub fn eac3_audio_encoder_factory(hardware: HardwarePreference) -> impl AudioEncoderFactory {
    Ac3EncoderFactory {
        hardware,
        format: Format::Eac3,
    }
}

/// The bitstream a factory encodes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Format {
    Ac3,
    Eac3,
}

impl Format {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Ac3 => "AC-3",
            Self::Eac3 => "E-AC-3",
        }
    }

    fn codec(self) -> (Codec, CodecProfile) {
        match self {
            Self::Ac3 => (Codec::Ac3, CodecProfile::Ac3),
            Self::Eac3 => (Codec::Eac3, CodecProfile::Eac3),
        }
    }

    fn takes_channels(self, channels: u16) -> bool {
        match self {
            Self::Ac3 => software::Layout::for_channels(channels).is_some(),
            Self::Eac3 => software::eac3_substreams(channels).is_some(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Ac3EncoderFactory {
    hardware: HardwarePreference,
    format: Format,
}

const SOFTWARE: CodecSupport = CodecSupport::Supported {
    implementation: CodecImplementation::Software,
};

/// The bit rate, in bits a second, a configuration asks for: its target, or
/// the channel count's default, rounded to an AC-3 rate or clamped to the
/// E-AC-3 range.
fn requested_bit_rate(format: Format, configuration: &AudioEncoderConfig) -> u32 {
    let requested = parse_audio_bit_rate(&configuration.configuration).flatten();
    let channels = configuration.channels;
    match format {
        Format::Ac3 => software::bit_rate(software::bit_rate_code(
            requested.unwrap_or_else(|| software::default_bit_rate(channels)),
        )),
        Format::Eac3 => software::eac3_bit_rate(
            requested.unwrap_or_else(|| software::eac3_default_bit_rate(channels)),
            channels,
            configuration.sample_rate,
        ),
    }
}

impl Ac3EncoderFactory {
    /// What the platform encoder says about a configuration that already
    /// passed [`capability_without_backend`].
    fn platform_capability(&self, configuration: &AudioEncoderConfig) -> CodecSupport {
        #[cfg(windows)]
        {
            windows_mf::capability(
                self.format,
                configuration,
                requested_bit_rate(self.format, configuration),
            )
        }
        #[cfg(not(windows))]
        {
            let _ = configuration;
            CodecSupport::HardwareUnavailable
        }
    }

    fn create_platform(
        &self,
        configuration: &AudioEncoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn AudioEncoder>> {
        #[cfg(windows)]
        {
            windows_mf::create(
                self.format,
                configuration,
                requested_bit_rate(self.format, configuration),
                limits,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = (configuration, limits);
            Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "platform {} encoding is only available on Windows",
                    self.format.name()
                ),
            ))
        }
    }

    fn create_software(
        &self,
        configuration: &AudioEncoderConfig,
        limits: &Limits,
    ) -> Box<dyn AudioEncoder> {
        let bit_rate = requested_bit_rate(self.format, configuration);
        match self.format {
            Format::Ac3 => software::create(
                configuration.sample_rate,
                configuration.channels,
                Some(bit_rate),
                limits,
            ),
            Format::Eac3 => software::create_eac3(
                configuration.sample_rate,
                configuration.channels,
                bit_rate,
                limits,
            ),
        }
    }
}

impl AudioEncoderFactory for Ac3EncoderFactory {
    fn capability(&self, configuration: &AudioEncoderConfig) -> CodecSupport {
        software_or_platform_capability(
            self.hardware,
            capability_without_backend(self.format, configuration),
            || self.platform_capability(configuration),
        )
    }

    fn create(
        &self,
        configuration: &AudioEncoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn AudioEncoder>> {
        let name = self.format.name();
        match capability_without_backend(self.format, configuration) {
            CodecSupport::Supported { .. } => {}
            CodecSupport::InvalidConfiguration { reason } => {
                // A sample rate the format cannot carry is unsupported
                // rather than malformed.
                let kind = if software::fscod(configuration.sample_rate).is_none() {
                    ErrorKind::Unsupported
                } else {
                    ErrorKind::InvalidInput
                };
                return Err(Error::new(kind, reason));
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    format!("the {name} encoder requires the {name} codec and profile"),
                ));
            }
        }
        match self.hardware {
            HardwarePreference::Avoid => Ok(self.create_software(configuration, limits)),
            HardwarePreference::Require => match self.platform_capability(configuration) {
                CodecSupport::Supported { .. } => self.create_platform(configuration, limits),
                _ => Err(Error::new(
                    ErrorKind::Unsupported,
                    format!("no platform {name} encoder supports this configuration"),
                )),
            },
            _ => match self.platform_capability(configuration) {
                CodecSupport::Supported { .. } => self
                    .create_platform(configuration, limits)
                    .or_else(|_| Ok(self.create_software(configuration, limits))),
                _ => Ok(self.create_software(configuration, limits)),
            },
        }
    }
}

fn capability_without_backend(format: Format, configuration: &AudioEncoderConfig) -> CodecSupport {
    let (codec, profile) = format.codec();
    if configuration.codec != codec {
        return CodecSupport::UnsupportedCodec;
    }
    if configuration.profile != profile {
        return CodecSupport::UnsupportedProfile;
    }
    let name = format.name();
    let invalid = |reason: String| CodecSupport::InvalidConfiguration { reason };
    if parse_audio_bit_rate(&configuration.configuration).is_none() {
        return invalid(format!(
            "{name} encoder configuration is either empty or four big-endian bytes giving a \
             nonzero target bit rate in bits a second"
        ));
    }
    if software::fscod(configuration.sample_rate).is_none() {
        return invalid(format!("{name} carries 32, 44.1 and 48 kHz audio"));
    }
    if !format.takes_channels(configuration.channels) {
        return invalid(match format {
            Format::Ac3 => "the AC-3 encoder takes one to six channels".into(),
            Format::Eac3 => "the E-AC-3 encoder takes one to six channels, or eight".into(),
        });
    }
    if configuration.timescale != configuration.sample_rate {
        return invalid(format!(
            "{name} encoder timescale must equal the sample rate"
        ));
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
        assert_eq!(requested_bit_rate(Format::Ac3, &candidate), 192_000);
        candidate.channels = 6;
        assert_eq!(requested_bit_rate(Format::Ac3, &candidate), 448_000);
        for (requested, expected) in [
            (1, 32_000),
            (100_000, 96_000),
            (104_000, 112_000),
            (700_000, 640_000),
        ] {
            candidate.configuration = u32::to_be_bytes(requested).to_vec();
            assert_eq!(
                requested_bit_rate(Format::Ac3, &candidate),
                expected,
                "{requested}"
            );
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

        let mut eac3 = configuration();
        eac3.codec = Codec::Eac3;
        eac3.profile = CodecProfile::Eac3;
        eac3.channels = 8;
        let factory = eac3_audio_encoder_factory(HardwarePreference::Require);
        assert_eq!(factory.capability(&eac3), CodecSupport::HardwareUnavailable);
        assert!(factory.create(&eac3, &Limits::default()).is_err());
        let prefer = native_eac3_audio_encoder_factory();
        assert_eq!(prefer.capability(&eac3), SOFTWARE);
        assert!(prefer.create(&eac3, &Limits::default()).is_ok());
    }

    #[test]
    fn e_ac_3_bit_rates_clamp_to_the_largest_frames() {
        let mut candidate = configuration();
        candidate.codec = Codec::Eac3;
        candidate.profile = CodecProfile::Eac3;
        assert_eq!(requested_bit_rate(Format::Eac3, &candidate), 192_000);
        candidate.channels = 8;
        assert_eq!(requested_bit_rate(Format::Eac3, &candidate), 768_000);
        candidate.channels = 2;
        // Unlike AC-3, any rate in range is kept as asked.
        candidate.configuration = 100_000_u32.to_be_bytes().to_vec();
        assert_eq!(requested_bit_rate(Format::Eac3, &candidate), 100_000);
        candidate.configuration = u32::MAX.to_be_bytes().to_vec();
        assert_eq!(requested_bit_rate(Format::Eac3, &candidate), 6_144_000);
        candidate.sample_rate = 32_000;
        assert_eq!(requested_bit_rate(Format::Eac3, &candidate), 4_096_000);
    }
}
