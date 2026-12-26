//! Browser audio decoding for the `web` target: exact sample reads over an
//! input MP4's AAC, Opus, FLAC, MP3, PCM, AC-3 or E-AC-3 track or an input
//! WebM or Matroska file's Opus, Vorbis, FLAC, MP3 or PCM track, or a
//! Matroska file's AC-3 or E-AC-3 track.
//!
//! Reads go through the same [`AudioSampleReader`] native callers use, so
//! priming, padding, edits and preroll are handled identically. What decodes
//! the packets it asks for is the browser's `WebCodecs` `AudioDecoder` when it
//! supports the track, and the crate's own software decoder otherwise - the
//! same arrangement [`crate::web_decoder`] has for video. Opus, Vorbis, FLAC and
//! MP3 have software decoders on every target, and AAC does with the
//! `aac-decoder` feature; AC-3 and E-AC-3 have none in the browser build, nor
//! does AAC without that feature, so such a track the browser cannot decode is
//! unsupported: the input still opens and lists it, and its reads report
//! [`ErrorKind::Unsupported`].
//!
//! A `WebCodecs` decoder may reset its state when it is flushed, so each read
//! decodes from a freshly configured decoder, preroll included, rather than
//! continuing the last one. Its output is checked against the packets'
//! indexed intervals, and a browser whose output does not line up - one that
//! trims samples itself, say - is not used again: the session falls back to
//! software for that read and every one after it.

use crate::audio::{AudioDecoder, AudioSampleReader, EncodedAudioSample};
use crate::codec::CancellationToken;
use crate::io::MemorySource;
use crate::media::{AudioBuffer, Codec};
use crate::timeline::SampleRange;
use crate::track::Track;
use crate::web_decoder::{js_to_promise, normalize_js_error};
use crate::{Error, ErrorKind, Limits, Result};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    AudioData, AudioDataCopyToOptions, AudioDecoder as JsAudioDecoder,
    AudioDecoderConfig as JsAudioDecoderConfig, AudioDecoderInit, AudioDecoderSupport,
    AudioSampleFormat, EncodedAudioChunk, EncodedAudioChunkInit, EncodedAudioChunkType,
};

pub(crate) use crate::on_demand::{AAC_PREROLL_PACKETS, AC3_PREROLL_PACKETS};

/// The `WebCodecs` decoder configuration for an input audio track: its codec
/// string, sample rate and channel count, and the `description` the codec
/// needs, if any.
#[derive(Clone, Debug, PartialEq)]
pub struct WebAudioDecoderConfig {
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub description: Option<Vec<u8>>,
}

impl WebAudioDecoderConfig {
    /// The configuration for `track`, an AAC, Opus, Vorbis, FLAC, MP3, PCM,
    /// AC-3 or E-AC-3 track.
    pub fn for_track(track: &Track) -> Result<Self> {
        match track.codec {
            Codec::Aac => {
                let config = track.aac_config()?;
                Ok(Self {
                    codec: format!("mp4a.40.{}", config.audio_object_type),
                    sample_rate: config.sample_rate,
                    channels: config.channels,
                    description: Some(config.audio_specific_config),
                })
            }
            Codec::Opus => {
                let head = track.opus_config()?;
                // A mono or stereo stream needs no description, and leaving
                // it out keeps the browser from trimming the pre-skip itself:
                // that is the reader's job, from the track's edit list. A
                // surround stream cannot be described without one.
                let description =
                    (head.channel_mapping_family != 0).then(|| head.to_identification_header());
                Ok(Self {
                    codec: "opus".to_owned(),
                    sample_rate: crate::OPUS_SAMPLE_RATE,
                    channels: u16::from(head.channels),
                    description,
                })
            }
            // WebCodecs takes Vorbis's three headers Xiph-laced, exactly as a
            // WebM track's CodecPrivate stores them.
            Codec::Vorbis => {
                let config = track.vorbis_config()?;
                Ok(Self {
                    codec: "vorbis".to_owned(),
                    sample_rate: config.sample_rate,
                    channels: u16::from(config.channels),
                    description: Some(config.to_codec_private()),
                })
            }
            // The WebCodecs FLAC registration takes the `fLaC` marker and the
            // stream's metadata blocks, STREAMINFO first: a Matroska `A_FLAC`
            // track's CodecPrivate, which an MP4 `dfLa` box's blocks become.
            Codec::Flac => {
                let config = track.flac_config()?;
                Ok(Self {
                    codec: "flac".to_owned(),
                    sample_rate: config.sample_rate,
                    channels: u16::from(config.channels),
                    description: Some(config.to_codec_private()),
                })
            }
            // ALAC has no WebCodecs registration; a browser that decodes it
            // through FFmpeg takes the complete `alac` box as its
            // description, as an MP4 sample entry carries it.
            Codec::Alac => {
                let config = track.alac_config()?;
                Ok(Self {
                    codec: "alac".to_owned(),
                    sample_rate: config.sample_rate,
                    channels: u16::from(config.channels),
                    description: Some(config.to_mp4_box()),
                })
            }
            // MPEG audio needs no description: every frame header describes
            // itself. WebCodecs names the whole family `mp3`, Layers I and II
            // included.
            Codec::Mp3 => Ok(Self {
                codec: "mp3".to_owned(),
                sample_rate: track.audio_sample_rate()?,
                channels: track.channels.ok_or_else(|| {
                    Error::new(ErrorKind::MalformedMedia, "MP3 track has no channel count")
                })?,
                description: None,
            }),
            // WebCodecs registers little-endian 8-bit unsigned, 16-, 24- and
            // 32-bit signed and 32-bit float PCM. Any other format is given
            // the bare `pcm`, which no browser accepts, so it decodes in
            // software.
            Codec::Pcm => {
                let config = track.pcm_config()?;
                Ok(Self {
                    codec: config.webcodecs_codec().unwrap_or("pcm").to_owned(),
                    sample_rate: config.sample_rate,
                    channels: config.channels,
                    description: None,
                })
            }
            // The WebCodecs AC-3 and E-AC-3 registrations take no
            // description: every sync frame describes itself. Channels and
            // sample rate come from the track's `dac3` or `dec3`, which the
            // demuxers derive from the first sync frames when the container
            // stores none.
            Codec::Ac3 => {
                let config = track.ac3_config()?;
                Ok(Self {
                    codec: "ac-3".to_owned(),
                    sample_rate: config.sample_rate(),
                    channels: config.channels(),
                    description: None,
                })
            }
            Codec::Eac3 => {
                let config = track.eac3_config()?;
                Ok(Self {
                    codec: "ec-3".to_owned(),
                    sample_rate: config.sample_rate(),
                    channels: config.channels(),
                    description: None,
                })
            }
            _ => Err(Error::new(
                ErrorKind::Unsupported,
                "browser audio decoding supports AAC, Opus, Vorbis, FLAC, ALAC, MP3, PCM, AC-3 and \
                 E-AC-3 tracks",
            )),
        }
    }

    pub(crate) fn to_js(&self) -> JsAudioDecoderConfig {
        let config =
            JsAudioDecoderConfig::new(&self.codec, u32::from(self.channels), self.sample_rate);
        if let Some(description) = &self.description {
            config.set_description_u8_array(&js_sys::Uint8Array::from(description.as_slice()));
        }
        config
    }
}

/// Whether `track` decodes through the crate's software decoder whenever the
/// build has one, rather than through `WebCodecs` where the browser takes it.
///
/// PCM converts exactly in software. Opus channel mapping families other than
/// 0 and 1 (ambisonics and discrete channels) have no `WebCodecs` channel
/// order to rely on, and a browser that accepts a family 3 description can
/// decode it without applying its demixing matrix, which plays the wrong
/// audio with no error to fall back on.
pub(crate) fn prefers_software(track: &Track) -> bool {
    match track.codec {
        Codec::Pcm => true,
        Codec::Opus => track
            .opus_config()
            .is_ok_and(|head| !matches!(head.channel_mapping_family, 0 | 1)),
        _ => false,
    }
}

/// Which decoders [`WebAudioDecodeSession::open_with`] may choose between.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BackendChoice {
    /// `WebCodecs` when the browser supports the config, software otherwise.
    Automatic,
    /// Software whatever the browser supports, so a test covers the fallback
    /// even in a browser that decodes the codec itself.
    #[cfg(all(test, feature = "all"))]
    SoftwareOnly,
}

/// An exact-sample read session for one input audio track.
pub struct WebAudioDecodeSession {
    reader: AudioSampleReader<Box<dyn AudioDecoder>>,
    /// Whether the reader's own decoder is a real software decoder rather
    /// than [`NoSoftwareDecoder`].
    has_software: bool,
    webcodecs: Option<WebCodecsAudioDecoder>,
}

impl WebAudioDecodeSession {
    pub async fn open(bytes: &[u8], track_index: u32, limits: &Limits) -> Result<Self> {
        Self::open_with(bytes, track_index, limits, BackendChoice::Automatic).await
    }

    async fn open_with(
        bytes: &[u8],
        track_index: u32,
        limits: &Limits,
        choice: BackendChoice,
    ) -> Result<Self> {
        let source = MemorySource::new(bytes.to_vec());
        let (track, timing) =
            crate::container::open_audio_track(&source, track_index as usize, limits).await?;
        let config = WebAudioDecoderConfig::for_track(&track)?;
        let packets = track.to_encoded_audio_samples(&source, limits).await?;
        let (software, preroll): (Option<Box<dyn AudioDecoder>>, usize) = match track.codec {
            #[cfg(feature = "opus-decoder")]
            Codec::Opus => (
                Some(Box::new(crate::NativeOpusDecoder::new(
                    &track.opus_config()?,
                    *limits,
                )?)),
                crate::opus_preroll_packets(&packets),
            ),
            // A build without the codec's feature has only WebCodecs to decode
            // it with.
            #[cfg(not(feature = "opus-decoder"))]
            Codec::Opus => (None, crate::opus_preroll_packets(&packets)),
            #[cfg(feature = "vorbis-decoder")]
            Codec::Vorbis => (
                Some(Box::new(crate::NativeVorbisDecoder::new(
                    &track.vorbis_config()?,
                    *limits,
                )?)),
                crate::VORBIS_PREROLL_PACKETS,
            ),
            #[cfg(not(feature = "vorbis-decoder"))]
            Codec::Vorbis => (None, crate::VORBIS_PREROLL_PACKETS),
            #[cfg(feature = "flac-decoder")]
            Codec::Flac => (
                Some(Box::new(crate::NativeFlacDecoder::new(
                    &track.flac_config()?,
                    *limits,
                )?)),
                crate::FLAC_PREROLL_PACKETS,
            ),
            #[cfg(not(feature = "flac-decoder"))]
            Codec::Flac => (None, crate::FLAC_PREROLL_PACKETS),
            #[cfg(feature = "alac-decoder")]
            Codec::Alac => (
                Some(Box::new(crate::NativeAlacDecoder::for_track(
                    &track, *limits,
                )?)),
                crate::ALAC_PREROLL_PACKETS,
            ),
            #[cfg(not(feature = "alac-decoder"))]
            Codec::Alac => (None, crate::ALAC_PREROLL_PACKETS),
            #[cfg(feature = "mp3-decoder")]
            Codec::Mp3 => (
                Some(Box::new(crate::NativeMp3Decoder::for_track(
                    &track, *limits,
                )?)),
                track.mp3_preroll_packets(),
            ),
            #[cfg(not(feature = "mp3-decoder"))]
            Codec::Mp3 => (None, track.mp3_preroll_packets()),
            #[cfg(feature = "pcm-decoder")]
            Codec::Pcm => (
                Some(Box::new(crate::NativePcmDecoder::new(
                    &track.pcm_config()?,
                    *limits,
                )?)),
                crate::PCM_PREROLL_PACKETS,
            ),
            #[cfg(not(feature = "pcm-decoder"))]
            Codec::Pcm => (None, crate::PCM_PREROLL_PACKETS),
            // AC-3 and E-AC-3 fall back to the crate's pure-Rust decoders
            // where the browser's WebCodecs has no `ac-3` or `ec-3`.
            #[cfg(feature = "ac3-decoder")]
            Codec::Ac3 | Codec::Eac3 => (
                Some(Box::new(crate::NativeAc3Decoder::for_track(
                    &track, *limits,
                )?)),
                AC3_PREROLL_PACKETS,
            ),
            #[cfg(not(feature = "ac3-decoder"))]
            Codec::Ac3 | Codec::Eac3 => (None, AC3_PREROLL_PACKETS),
            #[cfg(feature = "aac-decoder")]
            Codec::Aac => (
                Some(Box::new(crate::NativeAacDecoder::new(
                    &track.aac_config()?,
                    *limits,
                )?)),
                AAC_PREROLL_PACKETS,
            ),
            _ => (None, AAC_PREROLL_PACKETS),
        };

        let webcodecs_supported = match choice {
            // PCM converts exactly in software, and ambisonic and discrete
            // Opus decode correctly only there, so the browser is only asked
            // when the build has no software decoder for them.
            BackendChoice::Automatic if prefers_software(&track) && software.is_some() => false,
            BackendChoice::Automatic => {
                let support: AudioDecoderSupport = JsFuture::from(js_to_promise(
                    JsAudioDecoder::is_config_supported(&config.to_js()),
                ))
                .await
                .map_err(|error| {
                    normalize_js_error(error, "querying WebCodecs audio decoder support")
                })?
                .unchecked_into();
                support.get_supported().unwrap_or(false)
            }
            #[cfg(all(test, feature = "all"))]
            BackendChoice::SoftwareOnly => false,
        };
        if !webcodecs_supported && software.is_none() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "this browser cannot decode {} via WebCodecs, and the browser build has no \
                     software decoder for it",
                    config.codec
                ),
            ));
        }
        let webcodecs = if webcodecs_supported {
            Some(WebCodecsAudioDecoder::open(config.clone(), *limits)?)
        } else {
            None
        };
        let has_software = software.is_some();
        let reader = AudioSampleReader::new(
            software.unwrap_or_else(|| Box::new(NoSoftwareDecoder)),
            packets,
            config.sample_rate,
            config.channels,
            timing,
            preroll,
            *limits,
        )?;
        Ok(Self {
            reader,
            has_software,
            webcodecs,
        })
    }

    /// The number of samples the track presents, after priming, padding and
    /// edits.
    pub fn presentation_length(&self) -> u64 {
        self.reader.presentation_length()
    }

    /// Whether reads go through the software decoder because `WebCodecs`
    /// cannot decode the track, or decoded it wrongly.
    #[cfg(all(test, feature = "all"))]
    pub(crate) fn is_software(&self) -> bool {
        self.webcodecs.is_none()
    }

    /// Drops the `WebCodecs` decoder, so reads go through software.
    #[cfg(all(test, feature = "all"))]
    pub(crate) fn reset_to_software(&mut self) {
        self.webcodecs = None;
    }

    /// Returns exactly the requested half-open range of presentation samples.
    pub async fn get_range(
        &mut self,
        range: SampleRange,
        cancellation: &CancellationToken,
    ) -> Result<AudioBuffer> {
        if let Some(webcodecs) = self.webcodecs.as_mut() {
            // Every read starts a fresh decode, preroll included; see the
            // module documentation.
            self.reader.reset()?;
            let result = self
                .reader
                .get_range_with(range, cancellation, async |_, packets| {
                    webcodecs.decode(packets).await
                })
                .await;
            match result {
                Ok(buffer) => return Ok(buffer),
                Err(error) if error.kind() == ErrorKind::Canceled => return Err(error),
                Err(error) if !self.has_software => return Err(error),
                Err(_) => {
                    // The browser's decode does not line up with the track.
                    // The software decoder does, so it takes over for good.
                    self.webcodecs = None;
                }
            }
        }
        self.reader.reset()?;
        self.reader.get_range(range, cancellation)
    }
}

/// The reader's decoder when the browser build has no software decoder for a
/// track's codec, so every packet is decoded through `WebCodecs`.
pub(crate) struct NoSoftwareDecoder;

impl AudioDecoder for NoSoftwareDecoder {
    fn decode(&mut self, _: &EncodedAudioSample, _: &CancellationToken) -> Result<AudioBuffer> {
        Err(Error::new(
            ErrorKind::Unsupported,
            "the browser build has no software decoder for this audio codec",
        ))
    }

    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A `WebCodecs` `AudioDecoder` reconfigured for every batch of packets.
pub(crate) struct WebCodecsAudioDecoder {
    config: WebAudioDecoderConfig,
    decoder: JsAudioDecoder,
    outputs: Rc<RefCell<Vec<AudioData>>>,
    error: Rc<RefCell<Option<String>>>,
    limits: Limits,
    // Kept alive for the lifetime of `decoder`, which retains only the raw
    // `js_sys::Function` handles produced by `as_ref().unchecked_ref()`.
    _output_closure: Closure<dyn FnMut(AudioData)>,
    _error_closure: Closure<dyn FnMut(JsValue)>,
}

impl WebCodecsAudioDecoder {
    pub(crate) fn open(config: WebAudioDecoderConfig, limits: Limits) -> Result<Self> {
        let outputs: Rc<RefCell<Vec<AudioData>>> = Rc::new(RefCell::new(Vec::new()));
        let error: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
        let output_sink = Rc::clone(&outputs);
        let output_closure = Closure::new(move |data: AudioData| {
            output_sink.borrow_mut().push(data);
        });
        let error_state = Rc::clone(&error);
        let error_closure = Closure::new(move |value: JsValue| {
            let message = js_sys::Reflect::get(&value, &JsValue::from_str("message"))
                .ok()
                .and_then(|value| value.as_string())
                .unwrap_or_else(|| "WebCodecs audio decoder reported an error".to_owned());
            *error_state.borrow_mut() = Some(message);
        });
        let init = AudioDecoderInit::new(
            error_closure.as_ref().unchecked_ref(),
            output_closure.as_ref().unchecked_ref(),
        );
        let decoder = JsAudioDecoder::new(&init)
            .map_err(|error| normalize_js_error(error, "constructing a WebCodecs AudioDecoder"))?;
        Ok(Self {
            config,
            decoder,
            outputs,
            error,
            limits,
            _output_closure: output_closure,
            _error_closure: error_closure,
        })
    }

    /// Decodes `packets` in order from a freshly configured decoder, returning
    /// one buffer per packet.
    pub(crate) async fn decode(
        &mut self,
        packets: &[EncodedAudioSample],
    ) -> Result<Vec<AudioBuffer>> {
        let rate = f64::from(self.config.sample_rate);
        self.close_outputs();
        *self.error.borrow_mut() = None;
        // `reset()` returns a configured decoder to the unconfigured state;
        // on one that was never configured it is a no-op.
        let _ = self.decoder.reset();
        self.decoder
            .configure(&self.config.to_js())
            .map_err(|error| normalize_js_error(error, "configuring the WebCodecs AudioDecoder"))?;
        for packet in packets {
            let data = js_sys::Uint8Array::from(packet.data.as_slice());
            let init =
                EncodedAudioChunkInit::new_with_u8_array(&data, 0, EncodedAudioChunkType::Key);
            init.set_timestamp_f64(packet.decoded_range.start as f64 * 1_000_000.0 / rate);
            init.set_duration_f64(packet.decoded_range.len() as f64 * 1_000_000.0 / rate);
            let chunk = EncodedAudioChunk::new(&init)
                .map_err(|error| normalize_js_error(error, "constructing an audio chunk"))?;
            self.decoder
                .decode(&chunk)
                .map_err(|error| normalize_js_error(error, "decoding an audio chunk"))?;
        }
        let flushed = JsFuture::from(js_to_promise(self.decoder.flush())).await;
        let error = self.error.borrow_mut().take();
        if let Some(message) = error {
            self.close_outputs();
            return Err(Error::new(ErrorKind::Codec, message));
        }
        flushed
            .map_err(|error| normalize_js_error(error, "flushing the WebCodecs AudioDecoder"))?;
        let samples = self.take_samples()?;
        split_into_packets(
            samples,
            packets,
            self.config.sample_rate,
            self.config.channels,
            &self.limits,
        )
    }

    /// Every decoded sample so far, interleaved, in output order.
    fn take_samples(&mut self) -> Result<Vec<f32>> {
        let outputs = std::mem::take(&mut *self.outputs.borrow_mut());
        let channels = usize::from(self.config.channels);
        let mut interleaved = Vec::new();
        let mut result = Ok(());
        for data in &outputs {
            if result.is_ok() {
                result =
                    append_interleaved(data, channels, self.config.sample_rate, &mut interleaved);
            }
            data.close();
        }
        result.map(|()| interleaved)
    }

    fn close_outputs(&self) {
        for data in self.outputs.borrow_mut().drain(..) {
            data.close();
        }
    }
}

impl Drop for WebCodecsAudioDecoder {
    fn drop(&mut self) {
        self.close_outputs();
        let _ = self.decoder.close();
    }
}

/// Appends one `AudioData`'s frames to `out`, interleaved, as `f32`.
fn append_interleaved(
    data: &AudioData,
    channels: usize,
    sample_rate: u32,
    out: &mut Vec<f32>,
) -> Result<()> {
    if data.number_of_channels() as usize != channels
        || (f64::from(data.sample_rate()) - f64::from(sample_rate)).abs() > 0.5
    {
        return Err(Error::new(
            ErrorKind::Codec,
            "WebCodecs decoded audio in a different format than the track's",
        ));
    }
    let frames = data.number_of_frames() as usize;
    let start = out.len();
    out.resize(start + frames * channels, 0.0);
    let plane = js_sys::Float32Array::new_with_length(frames as u32);
    for channel in 0..channels {
        let options = AudioDataCopyToOptions::new(channel as u32);
        options.set_format(AudioSampleFormat::F32Planar);
        data.copy_to_with_buffer_source(&plane, &options)
            .map_err(|error| normalize_js_error(error, "copying decoded audio"))?;
        for (frame, value) in plane.to_vec().into_iter().enumerate() {
            out[start + frame * channels + channel] = value;
        }
    }
    Ok(())
}

/// Splits a batch's decoded samples into one buffer per packet by the
/// packets' indexed intervals, which they must fill exactly.
///
/// The one exception is the batch's first packet, which a Vorbis decoder
/// configured afresh decodes to nothing, having no block before it to overlap.
/// It is the read's preroll, which is never kept, so it is given silence.
fn split_into_packets(
    mut samples: Vec<f32>,
    packets: &[EncodedAudioSample],
    sample_rate: u32,
    channels: u16,
    limits: &Limits,
) -> Result<Vec<AudioBuffer>> {
    let expected: u64 = packets
        .iter()
        .map(|packet| packet.decoded_range.len())
        .sum();
    let channel_count = usize::from(channels);
    let first = packets
        .first()
        .map_or(0, |packet| packet.decoded_range.len());
    if packets.len() > 1
        && first > 0
        && samples.len() as u64 == (expected - first) * u64::from(channels)
    {
        let silence = first as usize * channel_count;
        samples.splice(0..0, std::iter::repeat_n(0.0, silence));
    }
    if samples.len() as u64 != expected * u64::from(channels) {
        return Err(Error::new(
            ErrorKind::Codec,
            format!(
                "WebCodecs decoded {} frames where the packets index {expected}",
                samples.len() / channel_count
            ),
        ));
    }
    let mut buffers = Vec::with_capacity(packets.len());
    let mut at = 0;
    for packet in packets {
        let count = packet.decoded_range.len() as usize * channel_count;
        buffers.push(AudioBuffer::new(
            packet.decoded_range,
            sample_rate,
            channels,
            samples[at..at + count].to_vec(),
            limits,
        )?);
        at += count;
    }
    Ok(buffers)
}

// The browser tests round-trip media through every native codec, so they
// build with the whole codec matrix.
#[cfg(all(test, feature = "all"))]
pub(crate) mod tests {
    use super::*;
    use crate::io::MemorySink;
    use crate::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
    use crate::{AudioEncoderConfig, CodecProfile, FrameIndex};
    use wasm_bindgen_test::*;

    wasm_bindgen_test_configure!(run_in_browser);

    /// `frames` samples of 48 kHz stereo encoded by the native Opus encoder:
    /// the MP4 track that holds them, its packets and gapless trim, and the PCM
    /// they were made from.
    pub(crate) async fn opus_packets(
        frames: u64,
    ) -> (
        Mp4TrackConfig,
        Vec<crate::EncodedSample>,
        crate::AudioGapless,
        Vec<f32>,
    ) {
        let input: Vec<f32> = (0..frames)
            .flat_map(|i| {
                let t = i as f32 / 48_000.0;
                [
                    0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin(),
                    0.3 * (2.0 * std::f32::consts::PI * 660.0 * t).sin(),
                ]
            })
            .collect();
        let factory = crate::native_opus_audio_encoder_factory();
        let mut encoder = crate::AudioEncoderFactory::create(
            &factory,
            &AudioEncoderConfig {
                codec: Codec::Opus,
                profile: CodecProfile::Opus,
                sample_rate: 48_000,
                channels: 2,
                timescale: 48_000,
                configuration: 128_000_u32.to_be_bytes().to_vec(),
            },
            &Limits::default(),
        )
        .unwrap();
        let buffer = AudioBuffer::new(
            SampleRange::new(0, frames).unwrap(),
            48_000,
            2,
            input.clone(),
            &Limits::default(),
        )
        .unwrap();
        let mut samples = encoder.encode(FrameIndex(0), buffer).await.unwrap();
        let drain = encoder.finish().await.unwrap();
        samples.extend(drain.samples);
        let track = Mp4TrackConfig {
            encoder: encoder.config().clone(),
            format: Mp4TrackFormat::Audio { channels: 2 },
        };
        (track, samples, drain.gapless, input)
    }

    /// A second of 48 kHz stereo encoded by the native Opus encoder, muxed
    /// into an MP4 with its pre-skip and end trim, and the PCM it was made
    /// from.
    pub(crate) async fn opus_mp4() -> (Vec<u8>, Vec<f32>) {
        let (track, samples, gapless, input) = opus_packets(48_000).await;
        let mut muxer = Mp4Muxer::new(MemorySink::new(), vec![track], 100_000)
            .await
            .unwrap();
        for sample in samples {
            muxer.write_sample(0, sample).await.unwrap();
        }
        muxer.set_audio_gapless(0, gapless).unwrap();
        (muxer.finish().await.unwrap().into_inner(), input)
    }

    async fn read(session: &mut WebAudioDecodeSession, start: u64, end: u64) -> Vec<f32> {
        session
            .get_range(
                SampleRange::new(start, end).unwrap(),
                &CancellationToken::new(),
            )
            .await
            .unwrap()
            .samples
    }

    #[wasm_bindgen_test]
    async fn software_and_webcodecs_reads_agree_on_an_opus_track() {
        let (bytes, input) = opus_mp4().await;
        let mut software = WebAudioDecodeSession::open_with(
            &bytes,
            0,
            &Limits::default(),
            BackendChoice::SoftwareOnly,
        )
        .await
        .unwrap();
        assert!(software.is_software());
        assert_eq!(software.presentation_length(), 48_000);
        let all = read(&mut software, 0, 48_000).await;
        assert_eq!(all.len(), input.len());
        let noise: f32 = all.iter().zip(&input).map(|(a, b)| (a - b).powi(2)).sum();
        let signal: f32 = input.iter().map(|v| v * v).sum();
        assert!(
            10.0 * (signal / noise).log10() > 15.0,
            "the decode is not the input"
        );

        let mut session = WebAudioDecodeSession::open(&bytes, 0, &Limits::default())
            .await
            .unwrap();
        for (start, end) in [
            (12_345, 13_000),
            (0, 960),
            (47_000, 48_000),
            (20_000, 20_001),
        ] {
            let got = read(&mut session, start, end).await;
            let expected = &all[start as usize * 2..end as usize * 2];
            assert_eq!(got.len(), expected.len());
            // libopus and opus-pure agree to within a few 16-bit steps, and
            // the session may be either.
            let largest = got
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(largest < 1e-3, "[{start}, {end}) differs by {largest}");
        }
    }

    /// Issue #961: ambisonic (mapping families 2 and 3) and discrete (255)
    /// Opus tracks decode through the software decoder even where the
    /// browser accepts their description, and give libopus's samples.
    #[wasm_bindgen_test]
    async fn ambisonic_and_discrete_opus_decode_in_software() {
        let fixtures: [(&str, &[u8], &[u8]); 3] = [
            (
                "opus_foa_family2.mp4",
                include_bytes!("../crates/zvidlib-opus/tests/fixtures/opus_foa_family2.mp4"),
                include_bytes!(
                    "../crates/zvidlib-opus/tests/fixtures/opus_foa_family2_libopus.s16"
                ),
            ),
            (
                "opus_foa_family3.mp4",
                include_bytes!("../crates/zvidlib-opus/tests/fixtures/opus_foa_family3.mp4"),
                include_bytes!(
                    "../crates/zvidlib-opus/tests/fixtures/opus_foa_family3_libopus.s16"
                ),
            ),
            (
                "opus_discrete_family255.webm",
                include_bytes!(
                    "../crates/zvidlib-opus/tests/fixtures/opus_discrete_family255.webm"
                ),
                include_bytes!(
                    "../crates/zvidlib-opus/tests/fixtures/opus_discrete_family255_libopus.s16"
                ),
            ),
        ];
        for (name, bytes, reference) in fixtures {
            let mut session = WebAudioDecodeSession::open(bytes, 0, &Limits::default())
                .await
                .unwrap();
            assert!(session.is_software(), "{name}");
            let length = session.presentation_length();
            let got = read(&mut session, 0, length).await;
            let reference: Vec<f32> = reference
                .chunks_exact(2)
                .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])))
                .collect();
            assert_eq!(got.len(), reference.len(), "{name}");
            let largest = got
                .iter()
                .zip(&reference)
                .map(|(a, b)| ((a * 32_768.0).round() - b).abs())
                .fold(0.0, f32::max);
            assert!(largest <= 2.0, "{name} differs from libopus by {largest}");
        }
    }

    /// FFmpeg-made FLAC files from issue #775's fixtures, MP4 `fLaC` and
    /// Matroska `A_FLAC`, with their bit depth.
    const FLAC_FIXTURES: [(&str, &[u8], u32); 4] = [
        (
            "flac_s16_stereo_44k.mp4",
            include_bytes!("../crates/zvidlib-flac-decoder/tests/fixtures/flac_s16_stereo_44k.mp4"),
            16,
        ),
        (
            "flac_s16_stereo_44k.mkv",
            include_bytes!("../crates/zvidlib-flac-decoder/tests/fixtures/flac_s16_stereo_44k.mkv"),
            16,
        ),
        (
            "flac_s24_5_1_48k.mp4",
            include_bytes!("../crates/zvidlib-flac-decoder/tests/fixtures/flac_s24_5_1_48k.mp4"),
            24,
        ),
        (
            "flac_s24_5_1_48k.mkv",
            include_bytes!("../crates/zvidlib-flac-decoder/tests/fixtures/flac_s24_5_1_48k.mkv"),
            24,
        ),
    ];

    /// Whether this is a Chromium browser, whose `WebCodecs` decodes FLAC.
    fn is_chromium() -> bool {
        js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("navigator"))
            .and_then(|navigator| js_sys::Reflect::get(&navigator, &JsValue::from_str("userAgent")))
            .ok()
            .and_then(|agent| agent.as_string())
            .is_some_and(|agent| agent.contains("Chrome/"))
    }

    /// Issue #777: an MP4 `fLaC` track and a Matroska `A_FLAC` track decode
    /// through `WebCodecs` in Chromium, configured with the stream's metadata
    /// blocks as its description, and give the pure-Rust decoder's samples to
    /// within the float conversion of one integer step. With `WebCodecs` out
    /// of the picture the same files decode through the pure-Rust fallback.
    #[wasm_bindgen_test]
    async fn flac_tracks_decode_through_webcodecs_and_match_the_software_fallback() {
        for (name, bytes, bits) in FLAC_FIXTURES {
            let mut software = WebAudioDecodeSession::open_with(
                bytes,
                0,
                &Limits::default(),
                BackendChoice::SoftwareOnly,
            )
            .await
            .unwrap();
            assert!(software.is_software(), "{name}");
            let length = software.presentation_length();
            assert!(length > 0, "{name}");
            let all = read(&mut software, 0, length).await;
            let channels = all.len() / length as usize;
            assert!(
                all.iter().any(|sample| sample.abs() > 0.01),
                "{name} decoded to silence"
            );

            let mut session = WebAudioDecodeSession::open(bytes, 0, &Limits::default())
                .await
                .unwrap();
            assert_eq!(session.presentation_length(), length, "{name}");
            if is_chromium() {
                assert!(!session.is_software(), "Chromium cannot decode {name}");
            }
            let step = 1.0 / (1_u32 << (bits - 1)) as f32;
            for (start, end) in [
                (0, length),
                (length / 3, length / 3 + 1_000),
                (length - 777, length),
                (length / 2, length / 2 + 1),
            ] {
                let got = read(&mut session, start, end).await;
                let expected = &all[start as usize * channels..end as usize * channels];
                assert_eq!(got.len(), expected.len(), "{name}");
                let largest = got
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(
                    largest <= step,
                    "{name} [{start}, {end}) differs by {largest}"
                );
            }
            if is_chromium() {
                assert!(
                    !session.is_software(),
                    "{name} fell back to software in Chromium"
                );
            }
        }
    }

    /// An AAC fixture for the software fallback (#820): its presentation
    /// length, its output channels, the native tests' reference file and the
    /// offset of its windows there, and the signal-to-noise ratio those tests
    /// hold the native decoder to.
    struct AacFixture {
        name: &'static str,
        bytes: &'static [u8],
        length: u64,
        channels: usize,
        reference: &'static [u8],
        /// Samples in `reference` before this fixture's windows.
        reference_offset: usize,
        /// Where the three reference windows start.
        window_starts: [u64; 3],
        min_snr_db: f32,
        /// Whether the track is HE-AAC, whose spectral band replication a
        /// mid-stream read does not reproduce sample for sample.
        sbr: bool,
    }

    /// Frames in each native reference window.
    const AAC_WINDOW: u64 = 1024;

    const AAC_LC_REFERENCE: &[u8] = include_bytes!("../tests/fixtures/codec/aac_reference.bin");
    const AAC_HE_REFERENCE: &[u8] = include_bytes!("../tests/fixtures/codec/aac_he_reference.bin");

    /// The AAC-LC windows in `aac_reference.bin` follow the bundled stereo
    /// track's three.
    const AAC_LC_MONO_OFFSET: usize = 3 * AAC_WINDOW as usize * 2;

    const AAC_LC_LENGTH: u64 = 98_304;
    const AAC_HE_V1_LENGTH: u64 = 93_939;

    const AAC_FIXTURES: [AacFixture; 4] = [
        AacFixture {
            name: "aac_lc_mono_48k.m4a",
            bytes: include_bytes!("../tests/fixtures/codec/aac_lc_mono_48k.m4a"),
            length: AAC_LC_LENGTH,
            channels: 1,
            reference: AAC_LC_REFERENCE,
            reference_offset: AAC_LC_MONO_OFFSET,
            window_starts: [0, AAC_LC_LENGTH / 2 + 333, AAC_LC_LENGTH - AAC_WINDOW],
            min_snr_db: 12.0,
            sbr: false,
        },
        // The same track copied into Matroska, which presents the same PCM.
        AacFixture {
            name: "aac_lc_h264_48k.mkv",
            bytes: include_bytes!("../tests/fixtures/codec/aac_lc_h264_48k.mkv"),
            length: AAC_LC_LENGTH,
            channels: 1,
            reference: AAC_LC_REFERENCE,
            reference_offset: AAC_LC_MONO_OFFSET,
            window_starts: [0, AAC_LC_LENGTH / 2 + 333, AAC_LC_LENGTH - AAC_WINDOW],
            min_snr_db: 12.0,
            sbr: false,
        },
        AacFixture {
            name: "aac_he_v1_stereo_44k.m4a",
            bytes: include_bytes!("../tests/fixtures/codec/aac_he_v1_stereo_44k.m4a"),
            length: AAC_HE_V1_LENGTH,
            channels: 2,
            reference: AAC_HE_REFERENCE,
            reference_offset: 0,
            window_starts: [
                2048,
                AAC_HE_V1_LENGTH / 2 + 333,
                AAC_HE_V1_LENGTH - AAC_WINDOW,
            ],
            min_snr_db: 20.0,
            sbr: true,
        },
        AacFixture {
            name: "aac_he_v1_stereo_44k.mkv",
            bytes: include_bytes!("../tests/fixtures/codec/aac_he_v1_stereo_44k.mkv"),
            length: AAC_HE_V1_LENGTH,
            channels: 2,
            reference: AAC_HE_REFERENCE,
            reference_offset: 0,
            window_starts: [
                2048,
                AAC_HE_V1_LENGTH / 2 + 333,
                AAC_HE_V1_LENGTH - AAC_WINDOW,
            ],
            min_snr_db: 20.0,
            sbr: true,
        },
    ];

    /// `reference`'s energy over that of its difference from `decoded`, in dB.
    fn snr_db(decoded: &[f32], reference: &[f32]) -> f32 {
        let signal: f32 = reference.iter().map(|sample| sample * sample).sum();
        let noise: f32 = decoded
            .iter()
            .zip(reference)
            .map(|(decoded, reference)| (decoded - reference) * (decoded - reference))
            .sum();
        10.0 * (signal / noise.max(f32::MIN_POSITIVE)).log10()
    }

    /// The mono sum of a 44.1 kHz interleaved stereo window, low-passed at
    /// 4 kHz, under the HE-AAC fixtures' SBR crossover, with a 127-tap
    /// Hamming-windowed sinc. Only the samples the filter sees whole are kept.
    fn core_band(stereo: &[f32]) -> Vec<f32> {
        const TAPS: usize = 127;
        let mono: Vec<f32> = stereo
            .chunks_exact(2)
            .map(|frame| frame[0] + frame[1])
            .collect();
        let cutoff = 4_000.0 / 44_100.0;
        let taps: Vec<f32> = (0..TAPS)
            .map(|index| {
                let n = index as f32 - (TAPS - 1) as f32 / 2.0;
                let sinc = if n == 0.0 {
                    2.0 * cutoff
                } else {
                    (2.0 * std::f32::consts::PI * cutoff * n).sin() / (std::f32::consts::PI * n)
                };
                let phase = 2.0 * std::f32::consts::PI * index as f32 / (TAPS - 1) as f32;
                sinc * (0.54 - 0.46 * phase.cos())
            })
            .collect();
        mono.windows(TAPS)
            .map(|window| {
                window
                    .iter()
                    .zip(&taps)
                    .map(|(sample, tap)| sample * tap)
                    .sum()
            })
            .collect()
    }

    /// One channel's energy in an interleaved stereo window, in dB.
    fn energy_db(stereo: &[f32], channel: usize) -> f32 {
        let energy: f32 = stereo
            .iter()
            .skip(channel)
            .step_by(2)
            .map(|sample| sample * sample)
            .sum();
        10.0 * energy.max(f32::MIN_POSITIVE).log10()
    }

    /// AAC-LC and HE-AAC v1 from MP4 and Matroska decode through the software
    /// AAC decoder when `WebCodecs` is not used (#820), presenting the native
    /// decoder's length and, read in order from the start, its PCM: each
    /// reference window to the native tests' signal-to-noise ratio, and at
    /// least 5 dB closer aligned than a sample early or late. The browser's
    /// own decoder, where it decodes the track, reads within the same bounds.
    #[wasm_bindgen_test]
    async fn aac_tracks_decode_through_the_software_fallback_as_natively() {
        for fixture in &AAC_FIXTURES {
            let name = fixture.name;
            let mut software = WebAudioDecodeSession::open_with(
                fixture.bytes,
                0,
                &Limits::default(),
                BackendChoice::SoftwareOnly,
            )
            .await
            .unwrap();
            assert!(software.is_software(), "{name}");
            assert_eq!(software.presentation_length(), fixture.length, "{name}");
            let all = read(&mut software, 0, fixture.length).await;
            assert_eq!(all.len(), fixture.length as usize * fixture.channels);

            let window = AAC_WINDOW as usize * fixture.channels;
            let reference: Vec<f32> = fixture.reference
                [fixture.reference_offset * 4..(fixture.reference_offset + 3 * window) * 4]
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            for (index, &start) in fixture.window_starts.iter().enumerate() {
                let at = start as usize * fixture.channels;
                let decoded = &all[at..at + window];
                let expected = &reference[index * window..(index + 1) * window];
                let step = fixture.channels;
                let aligned = snr_db(decoded, expected);
                let early = snr_db(&decoded[step..], &expected[..window - step]);
                let late = snr_db(&decoded[..window - step], &expected[step..]);
                assert!(
                    aligned >= fixture.min_snr_db && aligned - early.max(late) >= 5.0,
                    "{name} window at {start} is {aligned:.1} dB from the native reference \
                     ({early:.1} dB a sample early, {late:.1} dB a sample late)"
                );
            }

            // A read that starts mid-stream decodes its preroll and lines up
            // with the in-order decode. SBR's noise and sinusoid generators run
            // on from wherever decoding started, so HE-AAC is held, as the
            // native tests hold it, to the waveform below the SBR band and to
            // each channel's energy.
            let start = fixture.length / 2 + 333;
            let middle = read(&mut software, start, start + AAC_WINDOW).await;
            let at = start as usize * fixture.channels;
            let in_order = &all[at..at + window];
            if fixture.sbr {
                let core = snr_db(&core_band(&middle), &core_band(in_order));
                assert!(
                    core >= 20.0,
                    "{name}: core band at {start} is {core:.1} dB off"
                );
                for channel in 0..2 {
                    let difference = energy_db(&middle, channel) - energy_db(in_order, channel);
                    assert!(
                        difference.abs() <= 3.0,
                        "{name}: channel {channel} energy at {start} is {difference:.2} dB off"
                    );
                }
            } else {
                assert!(
                    snr_db(&middle, in_order) >= fixture.min_snr_db,
                    "{name}: a read at {start} differs from the in-order decode"
                );
            }
        }
    }

    /// Issue #800: an MP4 `alac` track and a Matroska `A_ALAC` track decode
    /// through the pure-Rust fallback to integer samples at their bit depth,
    /// and through `WebCodecs` instead when the browser decodes ALAC, to the
    /// same samples within the float conversion of one integer step.
    #[wasm_bindgen_test]
    async fn alac_tracks_decode_through_the_software_fallback_or_webcodecs() {
        let fixtures: [(&str, &[u8], u32); 3] = [
            (
                "alac_s16_stereo_44k.m4a",
                include_bytes!("../tests/fixtures/codec/alac_s16_stereo_44k.m4a"),
                16,
            ),
            (
                "alac_s16_stereo_44k.mkv",
                include_bytes!("../tests/fixtures/codec/alac_s16_stereo_44k.mkv"),
                16,
            ),
            (
                "alac_s24_5_1_48k.mkv",
                include_bytes!("../tests/fixtures/codec/alac_s24_5_1_48k.mkv"),
                24,
            ),
        ];
        for (name, bytes, bits) in fixtures {
            let mut software = WebAudioDecodeSession::open_with(
                bytes,
                0,
                &Limits::default(),
                BackendChoice::SoftwareOnly,
            )
            .await
            .unwrap();
            assert!(software.is_software(), "{name}");
            let length = software.presentation_length();
            assert!(length > 0, "{name}");
            let all = read(&mut software, 0, length).await;
            let channels = all.len() / length as usize;
            let scale = (1_u32 << (bits - 1)) as f32;
            assert!(
                all.iter().all(|sample| (sample * scale).fract() == 0.0),
                "{name} decoded to a non-integer sample"
            );
            assert!(
                all.iter().any(|sample| sample.abs() > 0.01),
                "{name} decoded to silence"
            );

            let mut session = WebAudioDecodeSession::open(bytes, 0, &Limits::default())
                .await
                .unwrap();
            assert_eq!(session.presentation_length(), length, "{name}");
            for (start, end) in [
                (0, length),
                (length / 3, length / 3 + 1_000),
                (length - 777, length),
                (length / 2, length / 2 + 1),
            ] {
                let got = read(&mut session, start, end).await;
                let expected = &all[start as usize * channels..end as usize * channels];
                assert_eq!(got.len(), expected.len(), "{name}");
                let largest = got
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(
                    largest <= 1.0 / scale,
                    "{name} [{start}, {end}) differs by {largest}"
                );
            }
        }
    }

    /// MP3 in an MP4 `mp4a` entry and in Matroska (#771): the browser's
    /// `WebCodecs` decoder, when it decodes MP3 in line with the track, and
    /// the software decoder return the same trimmed presentation, at any
    /// range.
    #[wasm_bindgen_test]
    async fn software_and_webcodecs_reads_agree_on_mp3_tracks() {
        let fixtures: [(&[u8], u64, usize); 2] = [
            (
                include_bytes!("../tests/fixtures/codec/mp3_stereo_44k.mp4"),
                44_100,
                2,
            ),
            (
                include_bytes!("../tests/fixtures/codec/mp3_mono_22k.mkv"),
                22_050,
                1,
            ),
        ];
        for (bytes, length, channels) in fixtures {
            let mut software = WebAudioDecodeSession::open_with(
                bytes,
                0,
                &Limits::default(),
                BackendChoice::SoftwareOnly,
            )
            .await
            .unwrap();
            assert!(software.is_software());
            assert_eq!(software.presentation_length(), length);
            let all = read(&mut software, 0, length).await;
            assert_eq!(all.len(), length as usize * channels);
            assert!(all.iter().any(|&sample| sample.abs() > 0.01));

            let mut session = WebAudioDecodeSession::open(bytes, 0, &Limits::default())
                .await
                .unwrap();
            assert_eq!(session.presentation_length(), length);
            for (start, end) in [
                (0, 1_000),
                (length / 2 + 7, length / 2 + 3_000),
                (length - 500, length),
            ] {
                let got = read(&mut session, start, end).await;
                let expected = &all[start as usize * channels..end as usize * channels];
                assert_eq!(got.len(), expected.len());
                // MP3 decoders are not bit-exact; the browser's and Symphonia's
                // agree far closer than this.
                let largest = got
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(largest < 1e-3, "[{start}, {end}) differs by {largest}");
            }
        }
    }

    /// FFmpeg-made AC-3 and E-AC-3 files from issue #806's fixtures, MP4
    /// `ac-3` / `ec-3` and Matroska `A_AC3` / `A_EAC3`, with the WebCodecs
    /// codec, sample rate, channels and presentation length each has, and the
    /// RMS level in dBFS of all its channels together as FFmpeg decodes it.
    pub(crate) struct Ac3Fixture {
        pub name: &'static str,
        pub bytes: &'static [u8],
        pub codec: &'static str,
        pub sample_rate: u32,
        pub channels: u16,
        pub length: u64,
        pub rms_db: f32,
    }

    pub(crate) const AC3_FIXTURES: [Ac3Fixture; 6] = [
        Ac3Fixture {
            name: "ac3_stereo_48k.mp4",
            bytes: include_bytes!(
                "../crates/zvidlib-container/tests/fixtures/dolby/ac3_stereo_48k.mp4"
            ),
            codec: "ac-3",
            sample_rate: 48_000,
            channels: 2,
            length: 24_000,
            rms_db: -24.08,
        },
        Ac3Fixture {
            name: "ac3_stereo_48k.mkv",
            bytes: include_bytes!(
                "../crates/zvidlib-container/tests/fixtures/dolby/ac3_stereo_48k.mkv"
            ),
            codec: "ac-3",
            sample_rate: 48_000,
            channels: 2,
            length: 24_000,
            rms_db: -24.08,
        },
        Ac3Fixture {
            name: "ac3_5.1_44k.mp4",
            bytes: include_bytes!(
                "../crates/zvidlib-container/tests/fixtures/dolby/ac3_5.1_44k.mp4"
            ),
            codec: "ac-3",
            sample_rate: 44_100,
            channels: 6,
            length: 22_050,
            rms_db: -28.86,
        },
        Ac3Fixture {
            name: "ac3_5.1_44k.mkv",
            bytes: include_bytes!(
                "../crates/zvidlib-container/tests/fixtures/dolby/ac3_5.1_44k.mkv"
            ),
            codec: "ac-3",
            sample_rate: 44_100,
            channels: 6,
            length: 22_050,
            rms_db: -28.86,
        },
        Ac3Fixture {
            name: "eac3_5.1_48k.mp4",
            bytes: include_bytes!(
                "../crates/zvidlib-container/tests/fixtures/dolby/eac3_5.1_48k.mp4"
            ),
            codec: "ec-3",
            sample_rate: 48_000,
            channels: 6,
            length: 24_000,
            rms_db: -28.86,
        },
        Ac3Fixture {
            name: "eac3_5.1_48k.mkv",
            bytes: include_bytes!(
                "../crates/zvidlib-container/tests/fixtures/dolby/eac3_5.1_48k.mkv"
            ),
            codec: "ec-3",
            sample_rate: 48_000,
            channels: 6,
            length: 24_000,
            rms_db: -28.86,
        },
    ];

    /// Whether the crate decodes WebCodecs codec `codec` in software when the
    /// browser does not: AC-3 and E-AC-3 with the `ac3-decoder` feature.
    pub(crate) fn software_decodes(codec: &str) -> bool {
        matches!(codec, "ac-3" | "ec-3") && cfg!(feature = "ac3-decoder")
    }

    /// Whether this browser's `WebCodecs` decodes `config`.
    pub(crate) async fn browser_decodes(config: &WebAudioDecoderConfig) -> bool {
        let support: AudioDecoderSupport = JsFuture::from(js_to_promise(
            JsAudioDecoder::is_config_supported(&config.to_js()),
        ))
        .await
        .unwrap()
        .unchecked_into();
        support.get_supported().unwrap_or(false)
    }

    /// Issue #810: an MP4 `ac-3` / `ec-3` track and a Matroska `A_AC3` /
    /// `A_EAC3` track configure WebCodecs with codec `ac-3` or `ec-3` and no
    /// description. Where the browser's WebCodecs decodes them (some Chromium
    /// builds with platform AC-3 do), reads go through it, give FFmpeg's
    /// level, and a partial read is the same samples as a whole one. Where
    /// it does not, AC-3 and E-AC-3 tracks fall back to the crate's pure-Rust
    /// decoders (#809, #883) and pass the same checks; without the
    /// `ac3-decoder` feature they report `Unsupported` when the session opens.
    #[wasm_bindgen_test]
    async fn ac3_tracks_decode_through_webcodecs_or_report_unsupported() {
        for Ac3Fixture {
            name,
            bytes,
            codec,
            sample_rate,
            channels,
            length,
            rms_db,
        } in AC3_FIXTURES
        {
            let source = MemorySource::new(bytes.to_vec());
            let (track, _) = crate::container::open_audio_track(&source, 0, &Limits::default())
                .await
                .unwrap();
            let config = WebAudioDecoderConfig::for_track(&track).unwrap();
            assert_eq!(
                config,
                WebAudioDecoderConfig {
                    codec: codec.to_owned(),
                    sample_rate,
                    channels,
                    description: None,
                },
                "{name}"
            );

            let opened = WebAudioDecodeSession::open(bytes, 0, &Limits::default()).await;
            let software = !browser_decodes(&config).await;
            if software && !software_decodes(codec) {
                let error = opened.err().unwrap_or_else(|| panic!("{name} opened"));
                assert_eq!(error.kind(), ErrorKind::Unsupported, "{name}: {error}");
                continue;
            }
            let mut session = opened.unwrap();
            assert_eq!(session.is_software(), software, "{name}");
            assert_eq!(session.presentation_length(), length, "{name}");
            let all = read(&mut session, 0, length).await;
            assert_eq!(all.len(), length as usize * usize::from(channels), "{name}");
            let mean_square =
                all.iter().map(|sample| sample * sample).sum::<f32>() / all.len() as f32;
            let level = 10.0 * mean_square.log10();
            assert!(
                (level - rms_db).abs() < 1.0,
                "{name} decoded at {level} dBFS, not {rms_db}"
            );
            let channels = usize::from(channels);
            for (start, end) in [
                (length / 3, length / 3 + 1_000),
                (length - 777, length),
                (length / 2, length / 2 + 1),
            ] {
                let got = read(&mut session, start, end).await;
                let expected = &all[start as usize * channels..end as usize * channels];
                assert_eq!(got.len(), expected.len(), "{name}");
                let largest = got
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(
                    largest < 1e-3,
                    "{name} [{start}, {end}) differs by {largest}"
                );
            }
            assert_eq!(session.is_software(), software, "{name}");
        }
    }

    #[wasm_bindgen_test]
    fn a_decode_that_does_not_fill_its_packets_is_refused() {
        let packets: Vec<EncodedAudioSample> = (0..2)
            .map(|index| EncodedAudioSample {
                decoded_range: SampleRange::new(index * 960, index * 960 + 960).unwrap(),
                data: vec![0],
            })
            .collect();
        let limits = Limits::default();
        assert_eq!(
            split_into_packets(vec![0.0; 1_920], &packets, 48_000, 1, &limits)
                .unwrap()
                .len(),
            2
        );
        // A browser that trimmed a pre-skip of its own decodes fewer frames
        // than the packets index.
        assert!(split_into_packets(vec![0.0; 1_608], &packets, 48_000, 1, &limits).is_err());
    }
}
