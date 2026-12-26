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
pub struct NativeAacDecoder(Decoder<Backend>);

impl NativeAacDecoder {
    pub fn new(config: &AacTrackConfig, limits: Limits) -> Result<Self> {
        if !matches!(config.audio_object_type, 2 | 5 | 29) || !matches!(config.channels, 1 | 2) {
            return Err(unsupported(
                "the native AAC backend supports AAC-LC, HE-AAC and HE-AAC v2 mono and stereo \
                 streams",
            ));
        }
        Ok(Self(Decoder::new(Backend::new(config)?, config, limits)))
    }
}

impl AudioDecoder for NativeAacDecoder {
    fn decode(
        &mut self,
        sample: &crate::EncodedAudioSample,
        cancellation: &CancellationToken,
    ) -> Result<AudioBuffer> {
        self.0.decode(sample, cancellation)
    }

    fn reset(&mut self) -> Result<()> {
        self.0.reset()
    }
}

/// The access-unit decode a [`NativeAacDecoder`] backend provides: the
/// platform's decoder, or a scripted one in tests.
trait AccessUnitDecoder {
    fn decode(&mut self, data: &[u8], position: u64, out: &mut Vec<f32>) -> Result<()>;
    fn reset(&mut self) -> Result<()>;
}

impl AccessUnitDecoder for Backend {
    fn decode(&mut self, data: &[u8], position: u64, out: &mut Vec<f32>) -> Result<()> {
        Backend::decode(self, data, position, out)
    }

    fn reset(&mut self) -> Result<()> {
        Backend::reset(self)
    }
}

/// [`NativeAacDecoder`]'s state over any [`AccessUnitDecoder`].
struct Decoder<B> {
    backend: B,
    sample_rate: u32,
    channels: u16,
    limits: Limits,
    /// Whether the backend has been seen to trail its input by one access
    /// unit; see [`Decoder::decode_trailing`].
    trailing: bool,
    /// The access unit last decoded and its position, whose overlap the next
    /// one needs; `None` when the backend is fresh or was just reset.
    previous: Option<(Vec<u8>, u64)>,
}

impl<B: AccessUnitDecoder> Decoder<B> {
    fn new(backend: B, config: &AacTrackConfig, limits: Limits) -> Self {
        Self {
            backend,
            sample_rate: config.sample_rate,
            channels: config.channels,
            limits,
            trailing: false,
            previous: None,
        }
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

    #[test]
    fn native_decoder_rejects_unsupported_object_types_and_channel_counts() {
        for (audio_object_type, channels) in [(1, 2), (23, 1), (2, 0), (2, 6), (5, 3)] {
            let config = AacTrackConfig {
                audio_object_type,
                channels,
                ..lc_config()
            };
            let error = NativeAacDecoder::new(&config, Limits::default())
                .err()
                .expect("unsupported stream accepted");
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
            assert!(error.to_string().contains("mono and stereo"), "{error}");
        }
    }

    #[test]
    fn decode_after_cancellation_fails_without_touching_the_backend() {
        let mut decoder = scripted(ScriptedBackend::default());
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let error = decoder.decode(&unit(1, 0), &cancellation).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Canceled);
        assert!(decoder.backend.calls.is_empty());
        assert!(decoder.previous.is_none());
    }

    #[test]
    fn backend_that_emits_each_unit_immediately_is_fed_each_unit_once() {
        let mut decoder = scripted(ScriptedBackend::default());
        let cancellation = CancellationToken::new();
        for (tag, start) in [(1, 0), (2, FRAMES)] {
            let decoded = decoder.decode(&unit(tag, start), &cancellation).unwrap();
            assert_eq!(decoded.samples, frame(tag));
        }
        assert!(!decoder.trailing);
        assert_eq!(
            decoder.backend.calls,
            [Call::Decode(1, 0), Call::Decode(2, FRAMES)]
        );
    }

    #[test]
    fn backend_that_holds_a_unit_back_is_restarted_around_each_unit() {
        let mut decoder = scripted(ScriptedBackend {
            holds_back: true,
            ..ScriptedBackend::default()
        });
        let cancellation = CancellationToken::new();

        // The first unit emits nothing, so the decoder switches to restarting
        // the backend and pushing the unit out with a repeat.
        let first = decoder.decode(&unit(1, 0), &cancellation).unwrap();
        assert_eq!(first.samples, frame(1));
        assert!(decoder.trailing);
        assert_eq!(
            decoder.backend.take_calls(),
            [
                Call::Decode(1, 0),
                Call::Reset,
                Call::Decode(1, 0),
                Call::Decode(1, 0),
            ]
        );

        // Later units are preceded by the unit before them for its overlap.
        let second = decoder.decode(&unit(2, FRAMES), &cancellation).unwrap();
        assert_eq!(second.samples, frame(2));
        assert_eq!(second.range, unit(2, FRAMES).decoded_range);
        assert_eq!(
            decoder.backend.take_calls(),
            [
                Call::Reset,
                Call::Decode(1, 0),
                Call::Decode(2, FRAMES),
                Call::Decode(2, FRAMES),
            ]
        );

        // A reset drops the previous unit, so the next one overlaps silence.
        decoder.reset().unwrap();
        let after_reset = decoder.decode(&unit(3, 0), &cancellation).unwrap();
        assert_eq!(after_reset.samples, frame(3));
        assert_eq!(
            decoder.backend.take_calls(),
            [
                Call::Reset,
                Call::Reset,
                Call::Decode(3, 0),
                Call::Decode(3, 0),
            ]
        );
    }

    #[test]
    fn backend_decode_errors_propagate_from_both_decode_paths() {
        let cancellation = CancellationToken::new();

        let mut immediate = scripted(ScriptedBackend {
            corrupt: Some(2),
            ..ScriptedBackend::default()
        });
        immediate.decode(&unit(1, 0), &cancellation).unwrap();
        let error = immediate
            .decode(&unit(2, FRAMES), &cancellation)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec);
        assert!(
            error.to_string().contains("corrupt access unit 2"),
            "{error}"
        );

        // In the trailing path the failing unit is the previous one, replayed
        // for its overlap before the current unit.
        let mut trailing = scripted(ScriptedBackend {
            holds_back: true,
            ..ScriptedBackend::default()
        });
        trailing.decode(&unit(1, 0), &cancellation).unwrap();
        trailing.backend.corrupt = Some(1);
        let error = trailing
            .decode(&unit(2, FRAMES), &cancellation)
            .unwrap_err();
        assert!(
            error.to_string().contains("corrupt access unit 1"),
            "{error}"
        );
        assert_eq!(
            trailing.backend.calls.last(),
            Some(&Call::Decode(1, 0)),
            "the current unit was fed after its predecessor failed"
        );
    }

    #[test]
    fn backend_output_that_misses_the_indexed_interval_is_a_codec_error() {
        let mut decoder = scripted(ScriptedBackend {
            frames: FRAMES as usize - 1,
            ..ScriptedBackend::default()
        });
        let error = decoder
            .decode(&unit(1, 0), &CancellationToken::new())
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec);
        assert!(
            error
                .to_string()
                .contains("produced 1023 frames for an indexed 1024-frame interval"),
            "{error}"
        );
        // The unit still counts as the previous one for the next unit's
        // overlap.
        assert_eq!(decoder.previous, Some((vec![1], 0)));
    }

    #[test]
    #[should_panic(expected = "memory-backed future unexpectedly suspended")]
    fn block_on_rejects_a_future_that_suspends() {
        block_on(std::future::pending::<()>());
    }

    /// AAC-LC frames per access unit.
    const FRAMES: u64 = 1_024;

    fn lc_config() -> AacTrackConfig {
        AacTrackConfig {
            audio_object_type: 2,
            sample_rate: 48_000,
            channels: 2,
            audio_specific_config: vec![0x11, 0x90],
        }
    }

    fn scripted(backend: ScriptedBackend) -> Decoder<ScriptedBackend> {
        Decoder::new(backend, &lc_config(), Limits::default())
    }

    /// A one-byte access unit tagged `tag`, covering one AAC-LC frame.
    fn unit(tag: u8, start: u64) -> crate::EncodedAudioSample {
        crate::EncodedAudioSample {
            decoded_range: crate::SampleRange::new(start, start + FRAMES).unwrap(),
            data: vec![tag],
        }
    }

    /// The stereo PCM [`ScriptedBackend`] emits for the unit tagged `tag`.
    fn frame(tag: u8) -> Vec<f32> {
        vec![f32::from(tag); FRAMES as usize * 2]
    }

    #[derive(Debug, PartialEq)]
    enum Call {
        Decode(u8, u64),
        Reset,
    }

    /// An [`AccessUnitDecoder`] that emits a constant frame per access unit,
    /// valued by the unit's tag byte, and records what it was asked to do.
    struct ScriptedBackend {
        /// Frames emitted per unit.
        frames: usize,
        /// Emit each unit's frame only once the next unit arrives, as Media
        /// Foundation's decoder does.
        holds_back: bool,
        /// The unit fed since the last reset whose frame is held back.
        held: Option<u8>,
        /// The tag of a unit that fails to decode.
        corrupt: Option<u8>,
        calls: Vec<Call>,
    }

    impl Default for ScriptedBackend {
        fn default() -> Self {
            Self {
                frames: FRAMES as usize,
                holds_back: false,
                held: None,
                corrupt: None,
                calls: Vec::new(),
            }
        }
    }

    impl ScriptedBackend {
        fn take_calls(&mut self) -> Vec<Call> {
            std::mem::take(&mut self.calls)
        }
    }

    impl AccessUnitDecoder for ScriptedBackend {
        fn decode(&mut self, data: &[u8], position: u64, out: &mut Vec<f32>) -> Result<()> {
            let tag = data[0];
            self.calls.push(Call::Decode(tag, position));
            if self.corrupt == Some(tag) {
                return Err(codec(format!("corrupt access unit {tag}")));
            }
            let emitted = if self.holds_back {
                self.held.replace(tag)
            } else {
                Some(tag)
            };
            if let Some(emitted) = emitted {
                out.extend(std::iter::repeat_n(f32::from(emitted), self.frames * 2));
            }
            Ok(())
        }

        fn reset(&mut self) -> Result<()> {
            self.calls.push(Call::Reset);
            self.held = None;
            Ok(())
        }
    }

    fn block_on<F: Future>(future: F) -> F::Output {
        let mut future = std::pin::pin!(future);
        let waker = Waker::noop();
        let mut context = Context::from_waker(waker);
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("memory-backed future unexpectedly suspended"),
        }
    }
}
