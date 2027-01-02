//! AAC encoding: the platform's encoder where there is one, and zvidlib's
//! own pure-Rust encoder everywhere else.
//!
//! macOS encodes through AudioToolbox and Windows through Microsoft's Media
//! Foundation AAC encoder MFT. Every other target, and any caller that asks
//! for [`HardwarePreference::Avoid`], encodes with [`software`], an AAC-LC
//! encoder written for this crate with no dependencies: a sine-window MDCT
//! with block switching, a psychoacoustic model, mid/side stereo, and a rate
//! loop over scalefactors and Huffman codebooks. It handles mono through 5.1.
//!
//! HE-AAC v1 ([`CodecProfile::AacHighEfficiency`]) and v2
//! ([`CodecProfile::AacHighEfficiencyV2`]) encode only on a platform encoder
//! that accepts them: the pure-Rust encoder has no spectral band replication
//! or parametric stereo yet, so it reports them unsupported. Their
//! `AudioSpecificConfig` signals SBR and PS hierarchically, naming object type
//! 5 or 29 ahead of the AAC-LC core and giving the output sample rate, twice
//! the core's, as the extension rate.
//!
//! Every backend reports its own encoder delay as
//! [`crate::AudioGapless::priming`] and measures
//! [`crate::AudioGapless::padding`] from the access units it actually
//! emitted, so a muxed track trims to exactly the samples the caller encoded.

#![cfg(not(target_arch = "wasm32"))]

#[cfg(target_os = "macos")]
#[doc(hidden)]
pub mod audiotoolbox;
#[doc(hidden)]
pub mod software;
#[cfg(windows)]
#[doc(hidden)]
pub mod windows_mf;

#[allow(unused_imports)]
use zvidlib_core::*;

use crate::codec::parse_audio_bit_rate;
use crate::{
    AudioEncoder, AudioEncoderConfig, AudioEncoderFactory, Codec, CodecImplementation,
    CodecSupport, Error, ErrorKind, HardwarePreference, Limits, Result,
};
use zvidlib_container::esds::{
    audio_specific_config, high_efficiency_core_rate, sampling_frequency_index,
};

pub use zvidlib_container::esds::AacProfile;

/// The delay, in output frames, that an HE-AAC decoder's SBR stage adds to
/// the AAC-LC core's: its QMF analysis and synthesis banks, measured as the
/// same 961 frames through FFmpeg and `rusty_aac` at 44.1 and 48 kHz. A
/// backend whose encoder reports only its core's priming adds this to it, so
/// an edit list trims exactly what those decoders output ahead of the input.
#[cfg(any(target_os = "macos", windows))]
const SBR_DECODER_DELAY: u32 = 961;

/// AAC-LC always encodes 1024 samples per frame.
const FRAME_LENGTH: u32 = AacProfile::LowComplexity.frame_length();

/// The profile of a configuration that already passed
/// [`capability_without_backend`].
fn profile_of(configuration: &AudioEncoderConfig) -> AacProfile {
    AacProfile::from_codec_profile(configuration.profile)
        .expect("caller already validated the profile")
}

/// Returns the AAC encoder factory that prefers the platform encoder.
///
/// The same as [`aac_audio_encoder_factory`] with
/// [`HardwarePreference::Prefer`]: macOS encodes through AudioToolbox and
/// Windows through Media Foundation's AAC encoder MFT, and every other target,
/// or a configuration the platform encoder rejects (Media Foundation accepts
/// only 44.1 and 48 kHz, and neither platform encoder is used here for more
/// than two channels), encodes with zvidlib's pure-Rust encoder.
///
/// [`AudioEncoderConfig::configuration`] is either empty, leaving the bit rate
/// to the backend, or four big-endian bytes naming a nonzero target bit rate in
/// bits a second, the same form the native HEVC encoder takes. Each platform
/// backend rounds the request to the nearest rate it offers for the configured
/// sample rate and channel count; Media Foundation's are 96, 128, 160 and
/// 192 kb/s. The pure-Rust encoder aims at the requested average rate,
/// defaulting to 64 kb/s for each full-bandwidth channel.
pub fn native_aac_audio_encoder_factory() -> impl AudioEncoderFactory {
    aac_audio_encoder_factory(HardwarePreference::Prefer)
}

/// Returns an AAC encoder factory with an explicit backend preference.
///
/// * [`HardwarePreference::Require`] uses only the platform encoder
///   (AudioToolbox or Media Foundation) and reports
///   [`CodecSupport::HardwareUnavailable`] where there is none.
/// * [`HardwarePreference::Prefer`] uses the platform encoder when it accepts
///   the configuration and zvidlib's pure-Rust encoder otherwise.
/// * [`HardwarePreference::Avoid`] always uses the pure-Rust encoder, so the
///   output is the same on every target.
///
/// The pure-Rust encoder takes every MPEG-4 audio sampling rate and one to
/// six channels. Input with more than two channels is interleaved in the WAVE
/// order: front left, front right, front center, LFE, back left, back right
/// for 5.1; front left, right and center for three channels, then back
/// center for four, or back left and back right for five.
///
/// HE-AAC v1 ([`CodecProfile::AacHighEfficiency`]) and v2
/// ([`CodecProfile::AacHighEfficiencyV2`]) take mono or stereo input (v2
/// stereo only) at 16, 22.05, 24, 32, 44.1 or 48 kHz, the output rate; the
/// AAC-LC core runs at half of it. Only a platform encoder produces them:
/// AudioToolbox on macOS, and Media Foundation on Windows only where its AAC
/// encoder accepts HE-AAC, which the stock one does not. So
/// [`HardwarePreference::Avoid`], and any target or configuration without
/// one, reports [`CodecSupport::UnsupportedProfile`] or
/// [`CodecSupport::HardwareUnavailable`] rather than falling back.
pub fn aac_audio_encoder_factory(hardware: HardwarePreference) -> impl AudioEncoderFactory {
    AacEncoderFactory { hardware }
}

#[derive(Clone, Copy, Debug)]
struct AacEncoderFactory {
    hardware: HardwarePreference,
}

impl AacEncoderFactory {
    /// What the platform encoder says about a configuration that already
    /// passed [`capability_without_backend`].
    fn platform_capability(configuration: &AudioEncoderConfig) -> CodecSupport {
        if configuration.channels > 2 {
            return CodecSupport::InvalidConfiguration {
                reason: "the platform AAC encoders are used for mono or stereo input".into(),
            };
        }
        let profile = profile_of(configuration);
        let bit_rate = parse_audio_bit_rate(&configuration.configuration).flatten();
        #[cfg(target_os = "macos")]
        {
            audiotoolbox::capability(configuration, profile, bit_rate)
        }
        #[cfg(windows)]
        {
            windows_mf::capability(configuration, profile, bit_rate)
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            let _ = (bit_rate, profile);
            CodecSupport::HardwareUnavailable
        }
    }

    fn create_platform(
        configuration: &AudioEncoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn AudioEncoder>> {
        let bit_rate = parse_audio_bit_rate(&configuration.configuration).flatten();
        let profile = profile_of(configuration);
        #[cfg(target_os = "macos")]
        {
            audiotoolbox::create(configuration, profile, bit_rate, limits)
        }
        #[cfg(windows)]
        {
            windows_mf::create(configuration, profile, bit_rate, limits)
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            let _ = (bit_rate, profile, limits);
            Err(Error::new(
                ErrorKind::Unsupported,
                "platform AAC encoding is only available on macOS and Windows",
            ))
        }
    }

    fn create_software(configuration: &AudioEncoderConfig) -> Box<dyn AudioEncoder> {
        let bit_rate = parse_audio_bit_rate(&configuration.configuration).flatten();
        software::create(configuration, bit_rate)
    }
}

impl AacEncoderFactory {
    /// HE-AAC has no software fallback: it encodes on the platform encoder or
    /// not at all.
    fn create_high_efficiency(
        &self,
        configuration: &AudioEncoderConfig,
        profile: AacProfile,
        limits: &Limits,
    ) -> Result<Box<dyn AudioEncoder>> {
        if self.hardware == HardwarePreference::Avoid {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "zvidlib's pure-Rust AAC encoder does not encode {} yet; \
                     it needs a platform encoder",
                    profile.name()
                ),
            ));
        }
        match Self::platform_capability(configuration) {
            CodecSupport::Supported { .. } => Self::create_platform(configuration, limits),
            CodecSupport::InvalidConfiguration { reason } => Err(Error::new(
                ErrorKind::Unsupported,
                format!("{} cannot be encoded here: {reason}", profile.name()),
            )),
            _ => Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "no platform encoder on this target encodes {} for this configuration, \
                     and zvidlib's pure-Rust AAC encoder does not encode it yet",
                    profile.name()
                ),
            )),
        }
    }
}

fn unsupported_profile_message(configuration: &AudioEncoderConfig) -> String {
    match AacProfile::from_codec_profile(configuration.profile) {
        Some(AacProfile::HighEfficiencyV2) => format!(
            "HE-AAC v2 encodes stereo input only, not {} channels",
            configuration.channels
        ),
        Some(_) => "the AAC encoder does not support this profile".into(),
        None => "the AAC encoder supports the AAC-LC, HE-AAC and HE-AAC v2 profiles".into(),
    }
}

const SOFTWARE: CodecSupport = CodecSupport::Supported {
    implementation: CodecImplementation::Software,
};

impl AudioEncoderFactory for AacEncoderFactory {
    fn capability(&self, configuration: &AudioEncoderConfig) -> CodecSupport {
        let without_backend = capability_without_backend(configuration);
        if without_backend.is_supported() && profile_of(configuration).is_high_efficiency() {
            // The pure-Rust encoder has no SBR or PS, so only a platform
            // encoder can take HE-AAC, whatever the preference.
            return match self.hardware {
                HardwarePreference::Avoid => CodecSupport::UnsupportedProfile,
                _ => Self::platform_capability(configuration),
            };
        }
        software_or_platform_capability(
            self.hardware,
            capability_without_backend(configuration),
            || Self::platform_capability(configuration),
        )
    }

    fn create(
        &self,
        configuration: &AudioEncoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn AudioEncoder>> {
        match capability_without_backend(configuration) {
            CodecSupport::Supported { .. } => {}
            CodecSupport::UnsupportedCodec => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "the AAC encoder requires the AAC codec",
                ));
            }
            CodecSupport::UnsupportedProfile => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    unsupported_profile_message(configuration),
                ));
            }
            CodecSupport::InvalidConfiguration { reason } => {
                return Err(Error::new(ErrorKind::InvalidInput, reason));
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "the AAC encoder does not support this configuration",
                ));
            }
        }
        let profile = profile_of(configuration);
        if profile.is_high_efficiency() {
            return self.create_high_efficiency(configuration, profile, limits);
        }
        match self.hardware {
            HardwarePreference::Avoid => Ok(Self::create_software(configuration)),
            HardwarePreference::Require => match Self::platform_capability(configuration) {
                CodecSupport::Supported { .. } => Self::create_platform(configuration, limits),
                CodecSupport::InvalidConfiguration { reason } => {
                    Err(Error::new(ErrorKind::InvalidInput, reason))
                }
                _ => Err(Error::new(
                    ErrorKind::Unsupported,
                    "no platform AAC encoder supports this configuration",
                )),
            },
            _ => match Self::platform_capability(configuration) {
                CodecSupport::Supported { .. } => Self::create_platform(configuration, limits)
                    .or_else(|_| Ok(Self::create_software(configuration))),
                _ => Ok(Self::create_software(configuration)),
            },
        }
    }
}

fn capability_without_backend(configuration: &AudioEncoderConfig) -> CodecSupport {
    if configuration.codec != Codec::Aac {
        return CodecSupport::UnsupportedCodec;
    }
    let Some(profile) = AacProfile::from_codec_profile(configuration.profile) else {
        return CodecSupport::UnsupportedProfile;
    };
    // Parametric stereo rebuilds a stereo image from a mono core, so v2 has
    // nothing to offer any other channel count.
    if profile == AacProfile::HighEfficiencyV2 && configuration.channels != 2 {
        return CodecSupport::UnsupportedProfile;
    }
    if profile.is_high_efficiency()
        && high_efficiency_core_rate(configuration.sample_rate).is_none()
    {
        return CodecSupport::InvalidConfiguration {
            reason: format!(
                "HE-AAC encodes at 16, 22.05, 24, 32, 44.1 or 48 kHz, not {} Hz",
                configuration.sample_rate
            ),
        };
    }
    if parse_audio_bit_rate(&configuration.configuration).is_none() {
        return CodecSupport::InvalidConfiguration {
            reason: "AAC encoder configuration is either empty or four big-endian bytes \
                     giving a nonzero target bit rate in bits a second"
                .into(),
        };
    }
    if sampling_frequency_index(configuration.sample_rate).is_none() {
        return CodecSupport::InvalidConfiguration {
            reason: format!(
                "{} Hz is not one of the MPEG-4 audio sampling rates",
                configuration.sample_rate
            ),
        };
    }
    if !software::supports_channels(configuration.channels) {
        return CodecSupport::InvalidConfiguration {
            reason: "the AAC encoder supports one to six channels".into(),
        };
    }
    if configuration.timescale != configuration.sample_rate {
        return CodecSupport::InvalidConfiguration {
            reason: "AAC encoder timescale must equal the sample rate".into(),
        };
    }
    SOFTWARE
}

/// The end padding of a stream whose emitted access units cover
/// `encoded_frames` PCM frames, `priming` of them encoder delay ahead of the
/// `input_frames` the caller supplied. An encoder that emitted too few frames
/// to hold every input frame has lost audio, which is an error rather than a
/// padding a caller could correct.
fn gapless_padding(encoded_frames: u64, priming: u32, input_frames: u64) -> Result<u32> {
    let presented = input_frames + u64::from(priming);
    let padding = encoded_frames.checked_sub(presented).ok_or_else(|| {
        Error::new(
            ErrorKind::Codec,
            format!(
                "the AAC encoder emitted {encoded_frames} frames, fewer than the {presented} its \
                 priming and input need"
            ),
        )
    })?;
    u32::try_from(padding)
        .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AAC padding exceeds u32"))
}

/// Builds the complete `esds` MP4 box declaring an AAC track: an
/// `ES_Descriptor` wrapping a `DecoderConfigDescriptor` (object type `0x40`,
/// MPEG-4 audio stream type) whose `DecoderSpecificInfo` is the
/// `AudioSpecificConfig`, followed by the file-format `SLConfigDescriptor`.
fn esds_box(profile: AacProfile, sample_rate: u32, channels: u16) -> Vec<u8> {
    let config = audio_specific_config(profile, sample_rate, channels)
        .expect("caller already validated the configuration");
    zvidlib_container::esds::esds_box(&config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn esds_box_round_trips_descriptor_lengths() {
        let esds = esds_box(AacProfile::LowComplexity, 48_000, 2);
        assert_eq!(&esds[4..8], b"esds");
        let declared_len = u32::from_be_bytes(esds[0..4].try_into().unwrap()) as usize;
        assert_eq!(declared_len, esds.len());
        // ES_Descriptor tag directly follows the 4-byte FullBox version/flags.
        assert_eq!(esds[12], 0x03);
    }

    #[test]
    fn configuration_is_empty_or_a_nonzero_big_endian_bit_rate() {
        assert_eq!(parse_audio_bit_rate(&[]), Some(None));
        assert_eq!(
            parse_audio_bit_rate(&128_000_u32.to_be_bytes()),
            Some(Some(128_000))
        );
        assert_eq!(parse_audio_bit_rate(&0_u32.to_be_bytes()), None);
        assert_eq!(parse_audio_bit_rate(&[1, 2]), None);
    }

    #[test]
    fn gapless_padding_is_what_the_emitted_frames_hold_past_priming_and_input() {
        // 1024 priming + 48_000 input = 49_024 frames; 48 access units hold 49_152.
        assert_eq!(gapless_padding(48 * 1024, 1024, 48_000).unwrap(), 128);
        assert_eq!(gapless_padding(2 * 1024, 1024, 1024).unwrap(), 0);
        assert!(gapless_padding(47 * 1024, 1024, 48_000).is_err());
    }

    #[test]
    fn capability_rejects_wrong_codec_profile_and_configuration() {
        let factory = native_aac_audio_encoder_factory();
        let base = AudioEncoderConfig {
            codec: Codec::Aac,
            profile: CodecProfile::AacLowComplexity,
            sample_rate: 48_000,
            channels: 2,
            timescale: 48_000,
            configuration: Vec::new(),
        };
        let mut candidate = base.clone();
        candidate.codec = Codec::Av1;
        assert_eq!(
            factory.capability(&candidate),
            CodecSupport::UnsupportedCodec
        );

        candidate = base.clone();
        candidate.profile = CodecProfile::Av1Main;
        assert_eq!(
            factory.capability(&candidate),
            CodecSupport::UnsupportedProfile
        );

        candidate = base.clone();
        candidate.configuration = vec![0];
        assert!(matches!(
            factory.capability(&candidate),
            CodecSupport::InvalidConfiguration { .. }
        ));

        candidate = base.clone();
        candidate.configuration = 0_u32.to_be_bytes().to_vec();
        assert!(matches!(
            factory.capability(&candidate),
            CodecSupport::InvalidConfiguration { .. }
        ));

        candidate = base.clone();
        candidate.sample_rate = 44_101;
        assert!(matches!(
            factory.capability(&candidate),
            CodecSupport::InvalidConfiguration { .. }
        ));

        candidate = base.clone();
        candidate.channels = 7;
        assert!(matches!(
            factory.capability(&candidate),
            CodecSupport::InvalidConfiguration { .. }
        ));

        candidate = base;
        candidate.timescale = 44_100;
        assert!(matches!(
            factory.capability(&candidate),
            CodecSupport::InvalidConfiguration { .. }
        ));
    }

    fn he_aac(profile: CodecProfile, sample_rate: u32, channels: u16) -> AudioEncoderConfig {
        AudioEncoderConfig {
            codec: Codec::Aac,
            profile,
            sample_rate,
            channels,
            timescale: sample_rate,
            configuration: Vec::new(),
        }
    }

    /// Issue #1000: HE-AAC v2 with anything but two channels is refused as
    /// unsupported by every backend preference.
    #[test]
    fn he_aac_v2_is_unsupported_for_anything_but_stereo() {
        for hardware in [
            HardwarePreference::Prefer,
            HardwarePreference::Require,
            HardwarePreference::Avoid,
        ] {
            let factory = aac_audio_encoder_factory(hardware);
            for channels in [1, 3, 6] {
                let configuration = he_aac(CodecProfile::AacHighEfficiencyV2, 48_000, channels);
                assert_eq!(
                    factory.capability(&configuration),
                    CodecSupport::UnsupportedProfile
                );
                let error = factory
                    .create(&configuration, &Limits::default())
                    .err()
                    .unwrap();
                assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
                assert!(error.to_string().contains("stereo"), "{error}");
            }
        }
    }

    /// The pure-Rust encoder has no SBR or PS, so `Avoid` reports HE-AAC
    /// unsupported instead of quietly encoding AAC-LC.
    #[test]
    fn the_pure_rust_encoder_reports_he_aac_unsupported() {
        let factory = aac_audio_encoder_factory(HardwarePreference::Avoid);
        for profile in [
            CodecProfile::AacHighEfficiency,
            CodecProfile::AacHighEfficiencyV2,
        ] {
            let configuration = he_aac(profile, 48_000, 2);
            assert_eq!(
                factory.capability(&configuration),
                CodecSupport::UnsupportedProfile
            );
            let error = factory
                .create(&configuration, &Limits::default())
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
        }
    }

    #[test]
    fn he_aac_takes_16_to_48_khz() {
        let factory = native_aac_audio_encoder_factory();
        for sample_rate in [8_000, 11_025, 12_000, 64_000, 96_000] {
            assert!(matches!(
                factory.capability(&he_aac(CodecProfile::AacHighEfficiency, sample_rate, 2)),
                CodecSupport::InvalidConfiguration { .. }
            ));
        }
    }

    /// Without a platform encoder, HE-AAC is unsupported rather than AAC-LC.
    #[cfg(not(any(target_os = "macos", windows)))]
    #[test]
    fn he_aac_needs_a_platform_encoder() {
        let configuration = he_aac(CodecProfile::AacHighEfficiency, 48_000, 2);
        assert_eq!(
            native_aac_audio_encoder_factory().capability(&configuration),
            CodecSupport::HardwareUnavailable
        );
        let error = native_aac_audio_encoder_factory()
            .create(&configuration, &Limits::default())
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
    }

    /// AudioToolbox encodes both HE-AAC profiles, in 2048-frame access units
    /// under an explicit hierarchical `esds`.
    #[cfg(target_os = "macos")]
    #[test]
    fn audiotoolbox_encodes_he_aac() {
        for (profile, first_byte) in [
            (CodecProfile::AacHighEfficiency, 0x2b),
            (CodecProfile::AacHighEfficiencyV2, 0xeb),
        ] {
            let encoder = native_aac_audio_encoder_factory()
                .create(&he_aac(profile, 48_000, 2), &Limits::default())
                .unwrap();
            let esds = &encoder.config().decoder_config;
            assert_eq!(esds[esds.len() - 7], first_byte, "{profile:?}");
        }
    }
}
