//! The [`NativeAc3Decoder`] front end, over the platform backend.

#[cfg(target_os = "macos")]
use super::audiotoolbox as backend;
#[cfg(windows)]
use super::windows_mf as backend;
use super::{Ac3Config, Eac3Config, ac3_packet_samples};
use crate::{
    AudioBuffer, AudioDecoder, CancellationToken, Codec, EncodedAudioSample, Error, ErrorKind,
    Limits, Result, Track,
};

/// AC-3 and E-AC-3 decoder: AudioToolbox on macOS, Media Foundation's Dolby
/// decoder on Windows.
///
/// Decodes a track's main program, its dependent substreams' extra channels
/// included, at the stream's own sample rate and channel count, up to 5.1 for
/// AC-3 and 7.1 for E-AC-3.
pub struct NativeAc3Decoder {
    #[cfg(any(target_os = "macos", windows))]
    backend: backend::Decoder,
    sample_rate: u32,
    channels: u16,
    limits: Limits,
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

    #[cfg(any(target_os = "macos", windows))]
    fn create(enhanced: bool, sample_rate: u32, channels: u16, limits: Limits) -> Result<Self> {
        check_limits(sample_rate, channels, &limits)?;
        Ok(Self {
            backend: backend::Decoder::new(enhanced, sample_rate, channels)?,
            sample_rate,
            channels,
            limits,
        })
    }

    #[cfg(not(any(target_os = "macos", windows)))]
    fn create(enhanced: bool, sample_rate: u32, channels: u16, limits: Limits) -> Result<Self> {
        check_limits(sample_rate, channels, &limits)?;
        let _ = enhanced;
        Err(Error::new(
            ErrorKind::Unsupported,
            "AC-3 and E-AC-3 decode only on macOS, through AudioToolbox, and on Windows, through Media Foundation",
        ))
    }
}

impl NativeAc3Decoder {
    #[cfg(any(target_os = "macos", windows))]
    fn decode_pcm(&mut self, data: &[u8], frames: usize) -> Result<Vec<f32>> {
        let mut samples = Vec::with_capacity(frames * usize::from(self.channels));
        self.backend.decode(data, frames, &mut samples)?;
        Ok(samples)
    }

    /// Never reached: without a backend no decoder is ever created.
    #[cfg(not(any(target_os = "macos", windows)))]
    fn decode_pcm(&mut self, _data: &[u8], _frames: usize) -> Result<Vec<f32>> {
        Err(Error::new(
            ErrorKind::Unsupported,
            "AC-3 and E-AC-3 decode only on macOS, through AudioToolbox, and on Windows, through Media Foundation",
        ))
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
        let samples = self.decode_pcm(&sample.data, frames as usize)?;
        AudioBuffer::new(
            sample.decoded_range,
            self.sample_rate,
            self.channels,
            samples,
            &self.limits,
        )
    }

    fn reset(&mut self) -> Result<()> {
        #[cfg(any(target_os = "macos", windows))]
        self.backend.reset()?;
        Ok(())
    }
}
