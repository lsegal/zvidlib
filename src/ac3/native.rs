//! The [`NativeAc3Decoder`] front end, over the platform backend or the
//! pure-Rust decoder.

#[cfg(target_os = "macos")]
use super::audiotoolbox;
use super::{Ac3Config, Eac3Config, ac3_packet_samples};
use crate::{
    AudioBuffer, AudioDecoder, CancellationToken, Codec, EncodedAudioSample, Error, ErrorKind,
    Limits, Result, Track,
};
use zvidlib_ac3_decoder::SoftwareAc3Decoder;

/// AC-3 and E-AC-3 decoder: AudioToolbox on macOS, and zvidlib's own
/// pure-Rust AC-3 decoder everywhere else and wherever AudioToolbox refuses
/// a stream.
///
/// Decodes a track's main program, its dependent substreams' extra channels
/// included, at the stream's own sample rate and channel count, up to 5.1 for
/// AC-3 and 7.1 for E-AC-3. E-AC-3 decodes only through AudioToolbox, so off
/// macOS creating an E-AC-3 decoder reports [`ErrorKind::Unsupported`].
pub struct NativeAc3Decoder {
    backend: Backend,
    sample_rate: u32,
    channels: u16,
    /// For the AudioToolbox backend's buffers; the pure-Rust decoder keeps
    /// its own.
    #[cfg(target_os = "macos")]
    limits: Limits,
}

enum Backend {
    #[cfg(target_os = "macos")]
    AudioToolbox(audiotoolbox::Decoder),
    Software(SoftwareAc3Decoder),
}

impl NativeAc3Decoder {
    /// A decoder for an AC-3 track.
    pub fn new(config: &Ac3Config, limits: Limits) -> Result<Self> {
        Self::create(false, config.sample_rate(), config.channels(), limits)
    }

    /// A decoder for an E-AC-3 track.
    pub fn new_enhanced(config: &Eac3Config, limits: Limits) -> Result<Self> {
        Self::create(true, config.sample_rate(), config.channels(), limits)
    }

    /// A decoder for an AC-3 or E-AC-3 track, from its `dac3` or `dec3`
    /// configuration.
    pub fn for_track(track: &Track, limits: Limits) -> Result<Self> {
        match track.codec {
            Codec::Ac3 => Self::new(&track.ac3_config()?, limits),
            Codec::Eac3 => Self::new_enhanced(&track.eac3_config()?, limits),
            _ => Err(Error::new(
                ErrorKind::Unsupported,
                "the AC-3 decoder requires an AC-3 or E-AC-3 audio track",
            )),
        }
    }

    /// The channels each decoded frame carries.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// The sample rate the decoder produces.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Whether this decoder runs zvidlib's pure-Rust AC-3 decoder rather
    /// than the platform's.
    pub fn is_software(&self) -> bool {
        matches!(self.backend, Backend::Software(_))
    }

    fn create(enhanced: bool, sample_rate: u32, channels: u16, limits: Limits) -> Result<Self> {
        check_limits(sample_rate, channels, &limits)?;
        let backend = Self::backend(enhanced, sample_rate, channels, limits)?;
        Ok(Self {
            backend,
            sample_rate,
            channels,
            #[cfg(target_os = "macos")]
            limits,
        })
    }

    /// AudioToolbox where it takes the stream, and the pure-Rust decoder for
    /// AC-3 otherwise.
    fn backend(enhanced: bool, sample_rate: u32, channels: u16, limits: Limits) -> Result<Backend> {
        #[cfg(target_os = "macos")]
        let platform = match audiotoolbox::Decoder::new(enhanced, sample_rate, channels) {
            Ok(decoder) => return Ok(Backend::AudioToolbox(decoder)),
            Err(error) => error,
        };
        #[cfg(not(target_os = "macos"))]
        let platform = Error::new(
            ErrorKind::Unsupported,
            "E-AC-3 decodes only on macOS, through AudioToolbox",
        );
        if enhanced {
            return Err(platform);
        }
        Ok(Backend::Software(SoftwareAc3Decoder::new(
            channels,
            sample_rate,
            limits,
        )?))
    }
}

fn check_limits(sample_rate: u32, channels: u16, limits: &Limits) -> Result<()> {
    if sample_rate > limits.max_sample_rate || channels > limits.max_audio_channels {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "AC-3 channels or sample rate exceed the configured limits",
        ));
    }
    Ok(())
}

impl AudioDecoder for NativeAc3Decoder {
    fn decode(
        &mut self,
        sample: &EncodedAudioSample,
        cancellation: &CancellationToken,
    ) -> Result<AudioBuffer> {
        if cancellation.is_canceled() {
            return Err(Error::new(ErrorKind::Canceled, "AC-3 decode canceled"));
        }
        let frames = sample.decoded_range.len();
        let packet_frames = ac3_packet_samples(&sample.data)?;
        if u64::from(packet_frames) != frames {
            return Err(Error::new(
                ErrorKind::MalformedMedia,
                format!(
                    "AC-3 packet decodes to {packet_frames} frames, not its indexed \
                     {frames}-frame interval"
                ),
            ));
        }
        match &mut self.backend {
            #[cfg(target_os = "macos")]
            Backend::AudioToolbox(decoder) => {
                let mut samples = Vec::with_capacity(frames as usize * usize::from(self.channels));
                decoder.decode(&sample.data, frames as usize, &mut samples)?;
                AudioBuffer::new(
                    sample.decoded_range,
                    self.sample_rate,
                    self.channels,
                    samples,
                    &self.limits,
                )
            }
            Backend::Software(decoder) => decoder.decode(sample, cancellation),
        }
    }

    fn reset(&mut self) -> Result<()> {
        match &mut self.backend {
            #[cfg(target_os = "macos")]
            Backend::AudioToolbox(decoder) => decoder.reset(),
            Backend::Software(decoder) => decoder.reset(),
        }
    }
}
