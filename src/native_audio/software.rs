//! The pure-Rust AAC backend for [`super::NativeAacDecoder`], on the native
//! targets whose operating system has no AAC decoder of its own: everything
//! but macOS and Windows.
//!
//! AAC-LC decodes through Symphonia's decoder. Symphonia has no spectral band
//! replication or parametric stereo, so HE-AAC v1 and v2 decode through
//! `rusty_aac`'s, which reconstructs both.

use rusty_aac::config::StreamConfig;
use rusty_aac::decode::Decoder as HeAacDecoder;

use super::symphonia::Decoder as LcDecoder;
use crate::{AacTrackConfig, Error, ErrorKind, Result};

pub(super) enum Decoder {
    Lc(LcDecoder),
    He(HeAac),
}

impl Decoder {
    pub(super) fn new(config: &AacTrackConfig) -> Result<Self> {
        if config.has_sbr() {
            HeAac::new(config).map(Self::He)
        } else {
            LcDecoder::new(config).map(Self::Lc)
        }
    }

    /// Decodes one access unit starting at media sample `position`, appending
    /// its interleaved PCM to `out`.
    pub(super) fn decode(&mut self, data: &[u8], position: u64, out: &mut Vec<f32>) -> Result<()> {
        match self {
            Self::Lc(decoder) => decoder.decode(data, position, out),
            Self::He(decoder) => decoder.decode(data, out),
        }
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        match self {
            Self::Lc(decoder) => decoder.reset(),
            Self::He(decoder) => decoder.reset(),
        }
    }
}

/// HE-AAC v1 and v2 through `rusty_aac`.
pub(super) struct HeAac {
    stream: StreamConfig,
    decoder: HeAacDecoder,
    sample_rate: u32,
    channels: u16,
}

impl HeAac {
    fn new(config: &AacTrackConfig) -> Result<Self> {
        let stream = rusty_aac::config::parse(&config.audio_specific_config).map_err(|error| {
            Error::new(
                ErrorKind::Unsupported,
                format!("native HE-AAC configuration is unavailable: {error}"),
            )
        })?;
        let decoder = Self::open(&stream)?;
        Ok(Self {
            stream,
            decoder,
            sample_rate: config.sample_rate,
            channels: config.channels,
        })
    }

    fn open(stream: &StreamConfig) -> Result<HeAacDecoder> {
        HeAacDecoder::with_stream_config(stream.clone()).map_err(|error| {
            Error::new(
                ErrorKind::Unsupported,
                format!("native HE-AAC configuration is unavailable: {error}"),
            )
        })
    }

    fn decode(&mut self, data: &[u8], out: &mut Vec<f32>) -> Result<()> {
        let decoded = self.decoder.decode(data, None).map_err(|error| {
            Error::new(
                ErrorKind::Codec,
                format!("malformed AAC access unit: {error}"),
            )
        })?;
        if decoded.sample_rate != self.sample_rate || decoded.channels != self.channels {
            return Err(Error::new(
                ErrorKind::Codec,
                "AAC decoder output format changed unexpectedly",
            ));
        }
        out.extend_from_slice(&decoded.samples);
        Ok(())
    }

    /// `rusty_aac`'s decoder has no reset of its own, so a fresh one is made.
    fn reset(&mut self) -> Result<()> {
        self.decoder = Self::open(&self.stream)?;
        Ok(())
    }
}
