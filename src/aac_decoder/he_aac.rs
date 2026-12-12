//! The [`super::NativeAacDecoder`] backend everywhere but macOS: AAC-LC
//! through Media Foundation on Windows and Symphonia's decoder elsewhere, and
//! HE-AAC v1 and v2 through `rusty_aac`'s pure-Rust decoder, which
//! reconstructs spectral band replication and parametric stereo.
//!
//! Symphonia has neither. Media Foundation's decoder has both, but emits each
//! access unit's PCM only once the next one arrives, so `NativeAacDecoder`
//! restarts it for every unit and replays the one before. AAC-LC comes out
//! exact that way, but SBR fills the high band partly from noise and sinusoid
//! generators that run on from wherever decoding started, so a restarted
//! decoder's high band never matches an in-order decode, and Media Foundation
//! returned silence for HE-AAC v2 outright.

use rusty_aac::config::StreamConfig;
use rusty_aac::decode::Decoder as HeAacDecoder;

#[cfg(not(windows))]
use super::symphonia::Decoder as LcDecoder;
#[cfg(windows)]
use super::windows_mf::Decoder as LcDecoder;
use crate::{AacTrackConfig, Error, ErrorKind, Result};

// Both decoders hold their filter-bank state inline, Symphonia's alone some
// 22 KB, so each is boxed to keep the enum small whichever one is used.
pub(super) enum Decoder {
    Lc(Box<LcDecoder>),
    He(Box<HeAac>),
}

impl Decoder {
    pub(super) fn new(config: &AacTrackConfig) -> Result<Self> {
        if config.has_sbr() {
            HeAac::new(config).map(|decoder| Self::He(Box::new(decoder)))
        } else {
            LcDecoder::new(config).map(|decoder| Self::Lc(Box::new(decoder)))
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
