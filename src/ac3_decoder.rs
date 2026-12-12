//! Native AC-3 (Dolby Digital) and E-AC-3 (Dolby Digital Plus) decoding.
//!
//! zvidlib decodes Dolby audio through the operating system's decoder: on
//! Windows, Media Foundation's Dolby Digital decoder MFT. Where there is no
//! backend, or the platform's decoder is not installed (the Windows N
//! editions), [`NativeAc3Decoder::new`] reports [`ErrorKind::Unsupported`].

#[cfg(windows)]
mod windows_mf;

use crate::{
    AudioBuffer, AudioDecoder, CancellationToken, EncodedAudioSample, Error, ErrorKind, Limits,
    Result,
};

#[cfg(windows)]
use windows_mf::Decoder as Backend;

/// Which Dolby bitstream a track carries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Ac3Format {
    /// AC-3, Dolby Digital: up to 5.1 channels.
    Ac3,
    /// E-AC-3, Dolby Digital Plus: up to 7.1 channels.
    Eac3,
}

impl Ac3Format {
    fn name(self) -> &'static str {
        match self {
            Self::Ac3 => "AC-3",
            Self::Eac3 => "E-AC-3",
        }
    }

    fn max_channels(self) -> u16 {
        match self {
            Self::Ac3 => 6,
            Self::Eac3 => 8,
        }
    }
}

/// AC-3 and E-AC-3 access-unit decoder producing interleaved `f32` PCM in the
/// decoder's native channel order (WAVE order: L, R, C, LFE, then the
/// surrounds), or mixed down to fewer channels by the platform decoder with
/// the stream's own downmix coefficients.
///
/// Every access unit decodes to its whole 1536-frame interval (E-AC-3 units
/// carrying fewer audio blocks to fewer). A backend that holds each unit's PCM
/// back until the next unit arrives is driven so that each call still returns
/// its own unit's PCM; see [`NativeAc3Decoder::decode_trailing`].
// Only the platforms with a backend construct one.
#[cfg_attr(not(windows), allow(dead_code))]
pub struct NativeAc3Decoder {
    #[cfg(windows)]
    backend: Backend,
    format: Ac3Format,
    sample_rate: u32,
    channels: u16,
    limits: Limits,
    /// Whether the backend has been seen to trail its input by one access
    /// unit.
    trailing: bool,
    /// The access unit last decoded and its position, whose overlap the next
    /// one needs; `None` when the backend is fresh or was just reset.
    previous: Option<(Vec<u8>, u64)>,
}

impl NativeAc3Decoder {
    /// A decoder for a `format` track of `channels` channels at `sample_rate`,
    /// the values its configuration record declares, that outputs
    /// `output_channels` channels: the track's own count for its native
    /// layout, or fewer for a downmix.
    pub fn new(
        format: Ac3Format,
        sample_rate: u32,
        channels: u16,
        output_channels: u16,
        limits: Limits,
    ) -> Result<Self> {
        let name = format.name();
        if !(1..=format.max_channels()).contains(&channels)
            || !(1..=channels).contains(&output_channels)
        {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "{name} tracks have 1 to {} channels and decode to at most their own count",
                    format.max_channels()
                ),
            ));
        }
        if sample_rate == 0
            || sample_rate > limits.max_sample_rate
            || output_channels > limits.max_audio_channels
        {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                format!("{name} channel count or sample rate is outside configured limits"),
            ));
        }
        #[cfg(not(windows))]
        return Err(no_backend(format));
        #[cfg(windows)]
        Ok(Self {
            #[cfg(windows)]
            backend: Backend::new(format, sample_rate, channels, output_channels)?,
            format,
            sample_rate,
            channels: output_channels,
            limits,
            trailing: false,
            previous: None,
        })
    }

    /// A decoder for an AC-3 or E-AC-3 track that outputs every channel its
    /// `dac3` or `dec3` describes, in the decoder's native layout. An E-AC-3
    /// track's main program is decoded; further independent substreams, such
    /// as a second language, are skipped.
    pub fn for_track(track: &crate::Track, limits: Limits) -> Result<Self> {
        let (format, sample_rate, channels) = match track.codec {
            crate::Codec::Ac3 => {
                let config = track.ac3_config()?;
                (Ac3Format::Ac3, config.sample_rate(), config.channels())
            }
            crate::Codec::Eac3 => {
                let config = track.eac3_config()?;
                (Ac3Format::Eac3, config.sample_rate(), config.channels())
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "the AC-3 decoder requires an AC-3 or E-AC-3 audio track",
                ));
            }
        };
        Self::new(format, sample_rate, channels, channels, limits)
    }

    /// The channel count of the decoded PCM.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Decodes `data` through a backend that emits each access unit's PCM only
    /// once the next unit arrives.
    ///
    /// An AC-3 frame's PCM depends only on its own access unit and the overlap
    /// of the one before it, so this starts the backend clean, feeds that pair,
    /// and pushes the current frame out by repeating its unit. The repeat's
    /// own PCM is never emitted: the next call starts clean again.
    #[cfg(windows)]
    fn decode_trailing(&mut self, data: &[u8], position: u64, out: &mut Vec<f32>) -> Result<()> {
        self.backend.reset()?;
        let mut discarded = Vec::new();
        if let Some((previous, previous_position)) = &self.previous {
            self.backend
                .decode(previous, *previous_position, &mut discarded)?;
        }
        self.backend.decode(data, position, &mut discarded)?;
        self.backend.decode(data, position, out)
    }

    #[cfg(windows)]
    fn decode_unit(&mut self, data: &[u8], position: u64, out: &mut Vec<f32>) -> Result<()> {
        if self.trailing {
            return self.decode_trailing(data, position, out);
        }
        self.backend.decode(data, position, out)?;
        // A backend that emits nothing for the first unit it is given is
        // holding that unit's frame back until the next one arrives.
        if out.is_empty() && self.previous.is_none() {
            self.trailing = true;
            self.decode_trailing(data, position, out)?;
        }
        Ok(())
    }

    #[cfg(not(windows))]
    fn decode_unit(&mut self, _data: &[u8], _position: u64, _out: &mut Vec<f32>) -> Result<()> {
        Err(no_backend(self.format))
    }
}

impl AudioDecoder for NativeAc3Decoder {
    fn decode(
        &mut self,
        sample: &EncodedAudioSample,
        cancellation: &CancellationToken,
    ) -> Result<AudioBuffer> {
        let name = self.format.name();
        if cancellation.is_canceled() {
            return Err(Error::new(
                ErrorKind::Canceled,
                format!("{name} decode canceled"),
            ));
        }
        let channels = usize::from(self.channels);
        let expected = usize::try_from(sample.decoded_range.len()).unwrap_or(usize::MAX);
        let mut samples = Vec::with_capacity(expected.saturating_mul(channels));
        let position = sample.decoded_range.start;
        self.decode_unit(&sample.data, position, &mut samples)?;
        let mut previous = self
            .previous
            .take()
            .map(|(previous, _)| previous)
            .unwrap_or_default();
        previous.clear();
        previous.extend_from_slice(&sample.data);
        self.previous = Some((previous, position));
        let frames = (samples.len() / channels) as u64;
        if frames != sample.decoded_range.len() {
            return Err(Error::new(
                ErrorKind::Codec,
                format!(
                    "{name} decoder produced {frames} frames for an indexed {}-frame interval",
                    sample.decoded_range.len()
                ),
            ));
        }
        AudioBuffer::new(
            sample.decoded_range,
            self.sample_rate,
            self.channels,
            samples,
            &self.limits,
        )
    }

    fn reset(&mut self) -> Result<()> {
        self.previous = None;
        #[cfg(windows)]
        self.backend.reset()?;
        Ok(())
    }
}

#[cfg(not(windows))]
fn no_backend(format: Ac3Format) -> Error {
    Error::new(
        ErrorKind::Unsupported,
        format!("{} decoding has no backend on this platform", format.name()),
    )
}
