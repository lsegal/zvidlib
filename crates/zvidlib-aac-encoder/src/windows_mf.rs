//! Windows Media Foundation AAC backend for [`crate::AudioEncoder`].
//!
//! Encodes through Microsoft's AAC encoder MFT, a synchronous transform that
//! takes 16-bit interleaved PCM at 44.1 or 48 kHz, mono or stereo, and returns
//! one raw access unit per output sample: 1024 PCM frames for AAC-LC, and
//! 2048 for HE-AAC v1 and v2 when its `MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION`
//! names an HE-AAC profile and the MFT accepts it. The stock MFT on current
//! Windows (the `windows-latest` CI runners) rejects those output types, so
//! HE-AAC normally reports `HardwareUnavailable` here. The crate's `f32`
//! input is converted to 16-bit on the way in.

use windows::Win32::Media::MediaFoundation::{
    IMFMediaType, MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION, MF_MT_AAC_PAYLOAD_TYPE,
    MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MFAudioFormat_AAC,
    MFCreateMediaType, MFMediaType_Audio,
};
use zvidlib_core::media_foundation::{AudioEncoderSpec, AudioEncoderTransform};
pub use zvidlib_core::media_foundation::{ensure_media_foundation, windows_error};

use crate::{
    AudioBuffer, AudioDrain, AudioEncoder, AudioEncoderConfig, AudioEncoderFormat, AudioGapless,
    Codec, CodecImplementation, CodecSupport, EncodedSample, EncoderConfig, EncoderFuture, Error,
    ErrorKind, FrameIndex, Limits, Result, SampleDependency,
};

use super::{AacProfile, SBR_DECODER_DELAY, esds_box, gapless_padding};

/// The average output rates, in bytes a second, the encoder MFT accepts for
/// `MF_MT_AUDIO_AVG_BYTES_PER_SECOND`: 96, 128, 160 and 192 kb/s.
const SUPPORTED_BYTES_PER_SECOND: [u32; 4] = [12_000, 16_000, 20_000, 24_000];

/// 192 kb/s, the highest rate the MFT offers, when the caller names none.
const DEFAULT_BYTES_PER_SECOND: u32 = 24_000;

/// `MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION` for AAC Profile, level 2
/// (ISO/IEC 14496-3 `audioProfileLevelIndication` `0x29`), the MFT's own
/// default; named explicitly so the output is AAC-LC however the default moves.
const AAC_PROFILE_L2: u32 = 0x29;

/// High Efficiency AAC Profile, level 2 (`0x2C`): HE-AAC v1 up to 48 kHz
/// stereo.
const HE_AAC_PROFILE_L2: u32 = 0x2C;

/// High Efficiency AAC v2 Profile, level 2 (`0x30`): HE-AAC v2 up to 48 kHz
/// stereo.
const HE_AAC_V2_PROFILE_L2: u32 = 0x30;

/// The profile and level indication the MFT is configured with for
/// `profile`.
const fn profile_level_indication(profile: AacProfile) -> u32 {
    match profile {
        AacProfile::LowComplexity => AAC_PROFILE_L2,
        AacProfile::HighEfficiency => HE_AAC_PROFILE_L2,
        AacProfile::HighEfficiencyV2 => HE_AAC_V2_PROFILE_L2,
    }
}

/// The MFT's encoder delay, in PCM frames, as a standard AAC decoder sees it.
///
/// The MFT exposes no property for this because it trims its own priming: it
/// emits exactly one access unit per 1024 input frames, rounded up, and a
/// decoder's output starts at input frame zero, so there is nothing ahead of
/// the caller's audio for the track to cut. `tests/native_aac_encoder.rs` pins
/// this with an impulse through a full mux and demux.
const PRIMING_FRAMES: u32 = 0;

/// The delay a standard decoder's output shows ahead of the input, in output
/// frames. The MFT trims its own core priming for HE-AAC as it does for
/// AAC-LC, but the SBR decoder's delay is the decoder's, not the encoder's,
/// so an HE-AAC track has [`SBR_DECODER_DELAY`] to trim.
const fn priming_frames(profile: AacProfile) -> u32 {
    if profile.is_high_efficiency() {
        PRIMING_FRAMES + SBR_DECODER_DELAY
    } else {
        PRIMING_FRAMES
    }
}

pub fn capability(
    configuration: &AudioEncoderConfig,
    profile: AacProfile,
    bit_rate: Option<u32>,
) -> CodecSupport {
    match open_transform(configuration, profile, bit_rate) {
        Ok(_) => CodecSupport::Supported {
            implementation: CodecImplementation::Hardware,
        },
        Err(_) => CodecSupport::HardwareUnavailable,
    }
}

pub fn create(
    configuration: &AudioEncoderConfig,
    profile: AacProfile,
    bit_rate: Option<u32>,
    limits: &Limits,
) -> Result<Box<dyn AudioEncoder>> {
    let _ = limits;
    let transform = AudioEncoderTransform::start(&spec(configuration, profile, bit_rate)?)?;
    Ok(Box::new(AacEncoder {
        transform,
        config: EncoderConfig {
            codec: Codec::Aac,
            timescale: configuration.sample_rate,
            decoder_config: esds_box(profile, configuration.sample_rate, configuration.channels),
        },
        format: AudioEncoderFormat {
            sample_rate: configuration.sample_rate,
            channels: configuration.channels,
        },
        profile,
        frame_length: profile.frame_length(),
        encoded_position: 0,
        finished: false,
    }))
}

/// Finds and configures the AAC encoder MFT for `configuration`.
fn open_transform(
    configuration: &AudioEncoderConfig,
    profile: AacProfile,
    bit_rate: Option<u32>,
) -> Result<AudioEncoderTransform> {
    AudioEncoderTransform::open(&spec(configuration, profile, bit_rate)?)
}

/// The AAC encoder MFT for `configuration`, which must be at 44.1 or 48 kHz.
fn spec(
    configuration: &AudioEncoderConfig,
    profile: AacProfile,
    bit_rate: Option<u32>,
) -> Result<AudioEncoderSpec<'_>> {
    if !matches!(configuration.sample_rate, 44_100 | 48_000) {
        return Err(unsupported(format!(
            "the Media Foundation AAC encoder takes 44.1 or 48 kHz input, not {} Hz",
            configuration.sample_rate
        )));
    }
    let bytes_per_second = nearest_bytes_per_second(bit_rate);
    Ok(AudioEncoderSpec {
        subtype: MFAudioFormat_AAC,
        name: "AAC",
        sample_rate: configuration.sample_rate,
        channels: configuration.channels,
        channel_mask: None,
        output: Box::new(move || aac_type(configuration, profile, bytes_per_second)),
        min_output_size: 8192,
    })
}

fn aac_type(
    configuration: &AudioEncoderConfig,
    profile: AacProfile,
    bytes_per_second: u32,
) -> Result<IMFMediaType> {
    unsafe {
        let media_type = MFCreateMediaType()
            .map_err(|error| windows_error("could not create a media type", error))?;
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .and_then(|()| media_type.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_AAC))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 16))
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, configuration.sample_rate)
            })
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, u32::from(configuration.channels))
            })
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, bytes_per_second)
            })
            // Payload type 0 is raw access units, which is what an MP4 sample
            // carries; the `AudioSpecificConfig` travels in the `esds` instead.
            .and_then(|()| media_type.SetUINT32(&MF_MT_AAC_PAYLOAD_TYPE, 0))
            .and_then(|()| {
                media_type.SetUINT32(
                    &MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION,
                    profile_level_indication(profile),
                )
            })
            .map_err(|error| windows_error("could not describe the AAC output", error))?;
        Ok(media_type)
    }
}

/// The MFT accepts only four output rates, so a requested bit rate is rounded
/// to the nearest of them; `None` takes [`DEFAULT_BYTES_PER_SECOND`].
fn nearest_bytes_per_second(bit_rate: Option<u32>) -> u32 {
    let Some(bits_per_second) = bit_rate else {
        return DEFAULT_BYTES_PER_SECOND;
    };
    let requested = bits_per_second / 8;
    SUPPORTED_BYTES_PER_SECOND
        .into_iter()
        .min_by_key(|supported| supported.abs_diff(requested))
        .unwrap_or(DEFAULT_BYTES_PER_SECOND)
}

pub struct AacEncoder {
    transform: AudioEncoderTransform,
    config: EncoderConfig,
    format: AudioEncoderFormat,
    profile: AacProfile,
    /// Output PCM frames per access unit: 1024 for AAC-LC, 2048 for HE-AAC.
    frame_length: u32,
    /// Total PCM frames covered by the access units emitted so far, in
    /// `timescale` (= sample rate) ticks; every [`EncodedSample`] is
    /// timestamped from this running clock.
    encoded_position: u64,
    finished: bool,
}

impl AacEncoder {
    /// Turns each access unit the MFT returns into an [`EncodedSample`],
    /// timestamped from `encoded_position`.
    fn emit<'a>(
        frame_length: u32,
        encoded_position: &'a mut u64,
        out: &'a mut Vec<EncodedSample>,
    ) -> impl FnMut(Vec<u8>) -> Result<()> + 'a {
        move |packet| {
            let dts = i64::try_from(*encoded_position).map_err(|_| {
                Error::new(ErrorKind::ResourceLimit, "AAC sample position overflowed")
            })?;
            out.push(EncodedSample {
                data: packet,
                dts,
                pts: dts,
                duration: frame_length,
                is_sync: true,
                dependency: SampleDependency::INDEPENDENT,
            });
            *encoded_position += u64::from(frame_length);
            Ok(())
        }
    }
}

impl AudioEncoder for AacEncoder {
    fn config(&self) -> &EncoderConfig {
        &self.config
    }

    fn format(&self) -> AudioEncoderFormat {
        self.format
    }

    fn encode<'a>(
        &'a mut self,
        _index: FrameIndex,
        buffer: AudioBuffer,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move {
            if buffer.sample_rate != self.format.sample_rate
                || buffer.channels != self.format.channels
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "audio buffer format does not match the AAC encoder",
                ));
            }
            let mut samples = Vec::new();
            self.transform.submit(
                &buffer.samples,
                &mut Self::emit(self.frame_length, &mut self.encoded_position, &mut samples),
            )?;
            Ok(samples)
        })
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, AudioDrain> {
        Box::pin(async move {
            if self.finished {
                return Ok(AudioDrain {
                    samples: Vec::new(),
                    gapless: AudioGapless::default(),
                });
            }
            self.finished = true;
            // Draining makes the MFT encode whatever it still holds, silence
            // filling out the final partial frame, so the emitted access units
            // are the whole stream and the padding is measured from them.
            let mut samples = Vec::new();
            // The SBR decoder's delay is not the encoder's, so the MFT does
            // not flush it: silence covering it goes in ahead of the end, or
            // a decoder would never reach the input's last frames.
            let mut tail_frames = 0;
            if self.profile.is_high_efficiency() {
                tail_frames = SBR_DECODER_DELAY;
                let silence =
                    vec![0.0; SBR_DECODER_DELAY as usize * usize::from(self.format.channels)];
                self.transform.submit(
                    &silence,
                    &mut Self::emit(self.frame_length, &mut self.encoded_position, &mut samples),
                )?;
            }
            self.transform.drain(&mut Self::emit(
                self.frame_length,
                &mut self.encoded_position,
                &mut samples,
            ))?;
            let priming = priming_frames(self.profile);
            let padding = gapless_padding(
                self.encoded_position,
                priming,
                self.transform.input_frames() - u64::from(tail_frames),
            )?;
            Ok(AudioDrain {
                samples,
                gapless: AudioGapless { priming, padding },
            })
        })
    }
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_rates_round_to_the_nearest_rate_the_mft_offers() {
        assert_eq!(nearest_bytes_per_second(None), 24_000);
        assert_eq!(nearest_bytes_per_second(Some(96_000)), 12_000);
        assert_eq!(nearest_bytes_per_second(Some(64_000)), 12_000);
        assert_eq!(nearest_bytes_per_second(Some(130_000)), 16_000);
        assert_eq!(nearest_bytes_per_second(Some(320_000)), 24_000);
    }
}
