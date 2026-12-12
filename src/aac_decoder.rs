//! AAC access-unit decoding (AAC-LC, HE-AAC v1 and HE-AAC v2).
//!
//! Where the operating system has an AAC decoder, zvidlib decodes through it,
//! as it encodes (see [`crate::AudioEncoder`]): macOS through AudioToolbox and
//! Windows through Media Foundation's AAC decoder MFT. Linux, the other native
//! targets and the browser build have none, and decode AAC-LC through
//! Symphonia's pure-Rust decoder; in the browser that is the fallback for an
//! AAC track `WebCodecs` cannot decode. HE-AAC decodes through AudioToolbox on
//! macOS and through the pure-Rust `rusty_aac` everywhere else: Media
//! Foundation's decoder holds each access unit back until the next one
//! arrives, which [`NativeAacDecoder`] can only undo by restarting it for every
//! unit, and a restarted SBR decoder does not reproduce an in-order decode (see
//! `he_aac`).

#[cfg(target_os = "macos")]
mod audiotoolbox;
#[cfg(not(target_os = "macos"))]
mod he_aac;
#[cfg(not(any(target_os = "macos", windows)))]
mod symphonia;
#[cfg(windows)]
mod windows_mf;

use crate::{
    AacTrackConfig, AudioBuffer, AudioDecoder, CancellationToken, Error, ErrorKind, Limits, Result,
};

#[cfg(target_os = "macos")]
use audiotoolbox::Decoder as Backend;
#[cfg(not(target_os = "macos"))]
use he_aac::Decoder as Backend;

/// AAC access-unit decoder: AudioToolbox on macOS; elsewhere Media Foundation
/// on Windows and Symphonia's decoder on the targets with no platform AAC
/// decoder, such as Linux and the browser build, for AAC-LC, and `rusty_aac`'s
/// for HE-AAC.
///
/// Mono and stereo AAC-LC, HE-AAC v1 (SBR) and HE-AAC v2 (SBR and parametric
/// stereo, a mono core decoded to stereo) are accepted. HE-AAC decodes at its
/// SBR output rate, 2048 frames per access unit.
pub struct NativeAacDecoder {
    backend: Backend,
    sample_rate: u32,
    channels: u16,
    limits: Limits,
    /// Whether the backend has been seen to trail its input by one access
    /// unit; see [`NativeAacDecoder::decode_trailing`].
    trailing: bool,
    /// The access unit last decoded and its position, whose overlap the next
    /// one needs; `None` when the backend is fresh or was just reset.
    previous: Option<(Vec<u8>, u64)>,
}

impl NativeAacDecoder {
    pub fn new(config: &AacTrackConfig, limits: Limits) -> Result<Self> {
        if !matches!(config.audio_object_type, 2 | 5 | 29) || !matches!(config.channels, 1 | 2) {
            return Err(unsupported(
                "the native AAC backend supports AAC-LC, HE-AAC and HE-AAC v2 mono and stereo \
                 streams",
            ));
        }
        Ok(Self {
            backend: Backend::new(config)?,
            sample_rate: config.sample_rate,
            channels: config.channels,
            limits,
            trailing: false,
            previous: None,
        })
    }

    /// Decodes `data` through a backend that emits each access unit's PCM only
    /// once the next unit arrives, as Media Foundation's decoder does.
    ///
    /// An AAC-LC frame's PCM depends only on its own access unit and the one
    /// before it, so this starts the backend clean, feeds that pair, and pushes
    /// the current frame out by repeating its unit. The repeat's own PCM is
    /// never emitted: the next call starts clean again. After a reset there is
    /// no previous unit, and the frame overlaps silence, as a clean decoder's
    /// first frame does.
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
}

impl AudioDecoder for NativeAacDecoder {
    fn decode(
        &mut self,
        sample: &crate::EncodedAudioSample,
        cancellation: &CancellationToken,
    ) -> Result<AudioBuffer> {
        if cancellation.is_canceled() {
            return Err(Error::new(ErrorKind::Canceled, "AAC decode canceled"));
        }
        let channels = usize::from(self.channels);
        let expected = usize::try_from(sample.decoded_range.len()).unwrap_or(usize::MAX);
        let mut samples = Vec::with_capacity(expected.saturating_mul(channels));
        let position = sample.decoded_range.start;
        if self.trailing {
            self.decode_trailing(&sample.data, position, &mut samples)?;
        } else {
            self.backend.decode(&sample.data, position, &mut samples)?;
            // A backend that emits nothing for the first unit it is given is
            // holding that unit's frame back until the next one arrives.
            if samples.is_empty() && self.previous.is_none() {
                self.trailing = true;
                self.decode_trailing(&sample.data, position, &mut samples)?;
            }
        }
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
            return Err(codec(format!(
                "AAC decoder produced {frames} frames for an indexed {}-frame interval",
                sample.decoded_range.len()
            )));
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
        self.backend.reset()
    }
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::MemorySource;
    use crate::{Mp4Demuxer, Mp4DemuxerOptions, TrackKind};
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    #[test]
    fn native_decoder_consumes_demuxed_aac_access_units_as_exact_f32_intervals() {
        let source =
            MemorySource::new(include_bytes!("../examples/media/BigBuckBunny.mp4").to_vec());
        let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = movie
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Audio)
            .unwrap();
        let packets =
            block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
        let mut decoder =
            NativeAacDecoder::new(&track.aac_config().unwrap(), Limits::default()).unwrap();
        let cancellation = CancellationToken::new();
        for packet in packets.iter().take(3) {
            let decoded = decoder.decode(packet, &cancellation).unwrap();
            assert_eq!(decoded.range, packet.decoded_range);
            assert_eq!(decoded.sample_rate, 48_000);
            assert_eq!(decoded.channels, 2);
            assert_eq!(decoded.samples.len(), 2_048);
        }
        decoder.reset().unwrap();
        assert_eq!(
            decoder.decode(&packets[0], &cancellation).unwrap().range,
            packets[0].decoded_range
        );
    }

    fn block_on<F: Future>(future: F) -> F::Output {
        let mut future = Box::pin(future);
        let waker = Waker::noop();
        let mut context = Context::from_waker(waker);
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("memory-backed future unexpectedly suspended"),
        }
    }
}
