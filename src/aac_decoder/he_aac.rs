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
        // A mono SBR core can carry implicit PS, so rusty_aac expands it
        // to stereo even when the track explicitly requests mono.
        if self.channels == 1
            && self.stream.channel_config == 1
            && !self.stream.ps
            && decoded.channels == 2
            && decoded.sample_rate == self.sample_rate
        {
            out.extend(
                decoded
                    .samples
                    .chunks_exact(2)
                    .map(|pair| (pair[0] + pair[1]) * 0.5),
            );
            return Ok(());
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::MemorySource;
    use crate::{Limits, Mp4Demuxer, Mp4DemuxerOptions, TrackKind};
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    /// The HE-AAC v1 fixture's configuration and its first access units.
    fn he_aac_fixture() -> (AacTrackConfig, Vec<Vec<u8>>) {
        let source = MemorySource::new(
            include_bytes!("../../tests/fixtures/codec/aac_he_v1_stereo_44k.m4a").to_vec(),
        );
        let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = movie
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Audio)
            .unwrap();
        let packets =
            block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
        let config = track.aac_config().unwrap();
        assert!(config.has_sbr());
        let units = packets
            .iter()
            .take(4)
            .map(|packet| packet.data.to_vec())
            .collect();
        (config, units)
    }

    fn he_config(audio_specific_config: Vec<u8>) -> AacTrackConfig {
        AacTrackConfig {
            audio_object_type: 5,
            sample_rate: 48_000,
            channels: 2,
            audio_specific_config,
        }
    }

    fn error_of<T>(result: Result<T>) -> Error {
        result.err().expect("expected an error")
    }

    #[test]
    fn he_aac_decodes_in_order_and_again_after_a_reset() {
        let (config, units) = he_aac_fixture();
        let mut decoder = Decoder::new(&config).unwrap();
        assert!(matches!(decoder, Decoder::He(_)));
        let mut first = Vec::new();
        for unit in &units {
            let mut out = Vec::new();
            decoder.decode(unit, 0, &mut out).unwrap();
            assert_eq!(out.len(), 2 * 2048);
            if first.is_empty() {
                first = out;
            }
        }
        decoder.reset().unwrap();
        let mut again = Vec::new();
        decoder.decode(&units[0], 0, &mut again).unwrap();
        assert_eq!(again, first, "a reset decoder starts over");
    }

    #[test]
    fn an_unparseable_he_aac_configuration_is_unsupported() {
        for audio_specific_config in [Vec::new(), vec![0x2b], vec![0xff, 0xff]] {
            let error = error_of(Decoder::new(&he_config(audio_specific_config.clone())));
            assert_eq!(
                error.kind(),
                ErrorKind::Unsupported,
                "{audio_specific_config:02x?}"
            );
            assert!(
                error
                    .message()
                    .contains("native HE-AAC configuration is unavailable"),
                "{error}"
            );
        }
    }

    #[test]
    fn an_he_aac_core_the_decoder_refuses_is_unsupported() {
        // SBR (object type 5) at 24 kHz stereo extended to 48 kHz, over an
        // AAC-LTP core with 960-sample frames: the configuration parses, but
        // `rusty_aac`'s decoder builds LTP only for 1024-sample frames.
        let error = error_of(Decoder::new(&he_config(vec![0x2b, 0x11, 0x92, 0x00])));
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(
            error
                .message()
                .contains("native HE-AAC configuration is unavailable"),
            "{error}"
        );
    }

    #[test]
    fn a_corrupt_or_truncated_he_aac_access_unit_is_a_codec_error() {
        let (config, units) = he_aac_fixture();
        // A unit cut short, an empty one, and one of zeros, which reads as a
        // second single-channel element with the first one's tag.
        let truncated = &units[0][..units[0].len() / 4];
        for unit in [truncated, &[][..], &[0; 64][..]] {
            let mut decoder = Decoder::new(&config).unwrap();
            let mut out = Vec::new();
            let error = error_of(decoder.decode(unit, 0, &mut out));
            assert_eq!(error.kind(), ErrorKind::Codec, "{error}");
            assert!(
                error.message().contains("malformed AAC access unit"),
                "{error}"
            );
            assert!(out.is_empty());
        }
    }

    #[test]
    fn he_aac_output_that_disagrees_with_the_track_is_a_codec_error() {
        let (config, units) = he_aac_fixture();
        for mismatched in [
            AacTrackConfig {
                sample_rate: config.sample_rate / 2,
                ..config.clone()
            },
            AacTrackConfig {
                channels: 1,
                ..config.clone()
            },
        ] {
            let mut decoder = Decoder::new(&mismatched).unwrap();
            let mut out = Vec::new();
            let error = error_of(decoder.decode(&units[0], 0, &mut out));
            assert_eq!(error.kind(), ErrorKind::Codec);
            assert!(
                error
                    .message()
                    .contains("output format changed unexpectedly"),
                "{error}"
            );
            assert!(out.is_empty());
        }
    }

    fn block_on<F: Future>(future: F) -> F::Output {
        let mut future = std::pin::pin!(future);
        let mut context = Context::from_waker(Waker::noop());
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("memory-backed future unexpectedly suspended"),
        }
    }
}
