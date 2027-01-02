//! Browser `WebCodecs`-backed video encoding for the `web` target.
//!
//! This bridges the browser's asynchronous `VideoEncoder`/output-callback
//! model to a simple exact-frame `put` used by [`crate::WasmVideoStream`].
//! Because encode is inherently asynchronous here, this does not implement
//! the portable, synchronous [`crate::codec::VideoEncoder`] trait: that
//! trait's `config()` must return a complete MP4 sample-entry `decoder_config`
//! before any frame is encoded, but `WebCodecs` only reveals the real
//! `av1C`/`avcC`/`hvcC`/`vpcC` description once the encoder emits its first chunk. Callers
//! ([`crate::WasmMediaOutput`]) instead buffer chunks from this session and
//! build the MP4 track configuration once that first chunk arrives.
//!
//! Scope for this bridge: AV1 Main, H.264 (High, Main or Constrained
//! Baseline, whichever the browser offers), HEVC Main and Main 10, VP8 and VP9
//! profile 0 output from RGBA8, BGRA8, and YUV 4:2:0 planar 8-bit input frames
//! (and 10-bit ones for HEVC Main 10), and AAC-LC audio
//! output from interleaved f32 PCM. Broader video codec and pixel-format
//! coverage is tracked as follow-up work.

use crate::av1::{Av1Obu, Av1Parser};
use crate::codec::{CodecImplementation, CodecSupport, SampleDependency};
use crate::media::required_plane_layouts;
use crate::web_decoder::{js_to_promise, normalize_js_error, schedule_event_loop_tick};
use crate::{
    Codec, CodecProfile, Error, ErrorKind, HardwarePreference, Limits, PixelFormat, Result,
    VideoFrame,
};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    AudioData as JsAudioData, AudioDataInit, AudioEncoder as JsAudioEncoder,
    AudioEncoderConfig as JsAudioEncoderConfig, AudioEncoderInit, AudioEncoderSupport,
    AudioSampleFormat, EncodedAudioChunk, EncodedAudioChunkMetadata, EncodedAudioChunkType,
    EncodedVideoChunk, EncodedVideoChunkMetadata, PlaneLayout, VideoEncoder as JsVideoEncoder,
    VideoEncoderConfig as JsVideoEncoderConfig, VideoEncoderEncodeOptions, VideoEncoderInit,
    VideoEncoderSupport, VideoFrame as JsVideoFrame, VideoFrameBufferInit, VideoPixelFormat,
};
use zvidlib_container::esds::{AacProfile, audio_specific_config};

/// One encoded output from a [`WebVideoEncodeSession`].
pub struct WebEncodedVideoChunk {
    pub data: Vec<u8>,
    pub is_sync: bool,
    /// Complete `av1C`/`avcC`/`hvcC`/`vpcC` configuration box (size + fourcc + payload),
    /// present only on the first chunk a session ever emits.
    pub decoder_config: Option<Vec<u8>>,
}

/// Best-effort, synchronous support check for the `WebCodecs` video encoder
/// bridge.
///
/// `WebCodecs`' own `VideoEncoder.isConfigSupported()` is asynchronous, which
/// the portable [`crate::codec::VideoEncoderFactory::capability`] contract
/// cannot express, so this checks only what a caller can know before
/// attempting to configure a real session: that the browser exposes a
/// `VideoEncoder` constructor at all, and that the requested codec/profile is
/// one this bridge implements.
pub fn video_encode_capability(
    codec: Codec,
    profile: CodecProfile,
    hardware: HardwarePreference,
) -> CodecSupport {
    let supported = matches!(
        (codec, profile),
        (Codec::Av1, CodecProfile::Av1Main)
            | (
                Codec::H264,
                CodecProfile::H264Baseline | CodecProfile::H264Main | CodecProfile::H264High
            )
            | (
                Codec::Hevc,
                CodecProfile::HevcMain | CodecProfile::HevcMain10
            )
            | (Codec::Vp8, CodecProfile::Vp8)
            | (Codec::Vp9, CodecProfile::Vp9Profile0)
    );
    if !supported {
        return CodecSupport::UnsupportedProfile;
    }
    if hardware == HardwarePreference::Require {
        // Whether the browser honors a hardware encoder is only knowable
        // asynchronously (and per-configuration), so a caller that requires
        // it cannot be promised support here.
        return CodecSupport::HardwareUnavailable;
    }
    let global = js_sys::global();
    let has_constructor =
        js_sys::Reflect::has(&global, &JsValue::from_str("VideoEncoder")).unwrap_or(false);
    if !has_constructor {
        return CodecSupport::UnsupportedCodec;
    }
    CodecSupport::Supported {
        implementation: CodecImplementation::Software,
    }
}

/// A lazily-driven `WebCodecs` encode session producing AV1 Main, H.264, HEVC
/// Main or Main 10, VP8 or VP9 profile 0 chunks from RGBA8, BGRA8 or YUV 4:2:0
/// frames, 10-bit ones included for HEVC Main 10.
pub struct WebVideoEncodeSession {
    encoder: JsVideoEncoder,
    codec: Codec,
    profile: CodecProfile,
    /// The VP9 level the session's codec string names, for its `vpcC`.
    vp9_level: u8,
    width: u32,
    height: u32,
    pending_chunks: Rc<RefCell<VecDeque<(EncodedVideoChunk, EncodedVideoChunkMetadata)>>>,
    encode_error: Rc<RefCell<Option<String>>>,
    waker: Rc<RefCell<Option<js_sys::Function>>>,
    emitted_config: bool,
    finished: bool,
    // Kept alive for the lifetime of `encoder`.
    _output_closure: Closure<dyn FnMut(EncodedVideoChunk, EncodedVideoChunkMetadata)>,
    _error_closure: Closure<dyn FnMut(JsValue)>,
}

impl WebVideoEncodeSession {
    /// Opens a session targeting `codec` (AV1 Main, H.264, HEVC Main, VP8 or
    /// VP9 profile 0) at `width`x`height` and `timescale / frame_duration` frames
    /// a second, timestamps and durations given in microseconds. `profile`
    /// matters only for HEVC, where [`CodecProfile::HevcMain10`] asks for an
    /// `hvc1.2.4.*` Main 10 encoder; every other codec's profile is the one
    /// its codec string names.
    ///
    /// A browser that cannot encode the configuration, including one with no
    /// `VideoEncoder` at all, is reported as [`ErrorKind::Unsupported`].
    pub async fn open(
        codec: Codec,
        profile: CodecProfile,
        width: u32,
        height: u32,
        timescale: u32,
        frame_duration: u32,
        bitrate_bits_per_second: Option<u32>,
    ) -> Result<Self> {
        // VP9's level is not read back from the encoder's output, so the codec
        // string names the real one up front.
        let vp9_level = zvidlib_vp9_syntax::pick_level(
            crate::VideoDimensions { width, height },
            timescale,
            frame_duration,
        )
        .unwrap_or(62);
        let vp9_codec_string = format!("vp09.00.{vp9_level:02}.08");
        let candidates: Vec<String> = match codec {
            Codec::Av1 => vec!["av01.0.00M.08".to_owned()],
            // High, Main, then Constrained Baseline at the level the frame
            // size and rate need: the first one the browser can encode wins,
            // and the `avcC` it emits records which that was.
            Codec::H264 => {
                let level = crate::avc_level::pick_level(width, height, timescale, frame_duration)
                    .ok_or_else(|| {
                        Error::new(
                            ErrorKind::Unsupported,
                            "the frame size and rate exceed every H.264 level",
                        )
                    })?;
                crate::avc_level::codec_strings(level).into()
            }
            // Main profile, tier L, level 3.1, no constraint flags. Only a
            // starting point for `configure()`: like AV1, the real profile
            // and level are read back from what the encoder actually emits.
            // Main 10 at the level the picture size and rate need, which the
            // browser has to support as asked: profile 2 is the point.
            Codec::Hevc if profile == CodecProfile::HevcMain10 => {
                let level = crate::hevc_web::pick_level(width, height, timescale, frame_duration)
                    .ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unsupported,
                        "the frame size and rate exceed every HEVC level",
                    )
                })?;
                vec![crate::hevc_web::main10_codec_string(level)]
            }
            Codec::Hevc => vec!["hev1.1.6.L93.B0".to_owned()],
            Codec::Vp8 => vec!["vp8".to_owned()],
            Codec::Vp9 => vec![vp9_codec_string],
            // Uncompressed video, the audio codecs, and any codec a later
            // zvidlib-core adds.
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "the WebCodecs video encoder bridge only supports AV1, H.264, HEVC, VP8 and VP9",
                ));
            }
        };

        // `configure()` only ever synchronously validates the shape of the
        // config; a codec/profile the browser cannot actually encode is
        // reported asynchronously by closing the encoder and invoking the
        // error callback. Checking `isConfigSupported()` first means an
        // unsupported codec (e.g. no HEVC software encoder) surfaces here as
        // a normal error rather than as a "closed codec" failure on the
        // first `encode()` call.
        let has_constructor =
            js_sys::Reflect::has(&js_sys::global(), &JsValue::from_str("VideoEncoder"))
                .unwrap_or(false);
        if !has_constructor {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "this browser has no WebCodecs VideoEncoder",
            ));
        }
        let mut supported_config = None;
        for codec_string in &candidates {
            let config = JsVideoEncoderConfig::new(codec_string, height, width);
            if let Some(bitrate) = bitrate_bits_per_second {
                config.set_bitrate(bitrate);
            }
            if codec == Codec::H264 {
                set_avc_bitstream_format(&config)?;
            }
            let support: VideoEncoderSupport =
                JsFuture::from(js_to_promise(JsVideoEncoder::is_config_supported(&config)))
                    .await
                    .map_err(|error| {
                        normalize_js_error(error, "querying WebCodecs encoder support")
                    })?
                    .unchecked_into();
            if support.get_supported().unwrap_or(false) {
                supported_config = Some(config);
                break;
            }
        }
        let Some(config) = supported_config else {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "this browser cannot encode {} via WebCodecs",
                    candidates.join(" or ")
                ),
            ));
        };

        let pending_chunks: Rc<RefCell<VecDeque<(EncodedVideoChunk, EncodedVideoChunkMetadata)>>> =
            Rc::new(RefCell::new(VecDeque::new()));
        let encode_error: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
        let waker: Rc<RefCell<Option<js_sys::Function>>> = Rc::new(RefCell::new(None));

        let output_chunks = Rc::clone(&pending_chunks);
        let output_waker = Rc::clone(&waker);
        // AV1's sequence header travels in-band in the chunk's own bytes
        // (see `av1c_from_bitstream`), but H.264's and HEVC's parameter sets are
        // genuinely out-of-band, so `metadata` is kept alongside the chunk
        // for `take_ready_chunk` to read `decoderConfig.description` from.
        // It is typed here rather than checked later: a WebIDL dictionary
        // has no constructor, so `dyn_ref` on it always fails (issue #653).
        let output_closure = Closure::new(
            move |chunk: EncodedVideoChunk, metadata: EncodedVideoChunkMetadata| {
                output_chunks.borrow_mut().push_back((chunk, metadata));
                if let Some(resolve) = output_waker.borrow_mut().take() {
                    let _ = resolve.call0(&JsValue::NULL);
                }
            },
        );
        let error_state = Rc::clone(&encode_error);
        let error_waker = Rc::clone(&waker);
        let error_closure = Closure::new(move |error: JsValue| {
            let message = js_sys::Reflect::get(&error, &JsValue::from_str("message"))
                .ok()
                .and_then(|value| value.as_string())
                .unwrap_or_else(|| "WebCodecs encoder reported an error".to_owned());
            *error_state.borrow_mut() = Some(message);
            if let Some(resolve) = error_waker.borrow_mut().take() {
                let _ = resolve.call0(&JsValue::NULL);
            }
        });

        let init = VideoEncoderInit::new(
            error_closure.as_ref().unchecked_ref(),
            output_closure.as_ref().unchecked_ref(),
        );
        let encoder = JsVideoEncoder::new(&init)
            .map_err(|error| normalize_js_error(error, "constructing a WebCodecs VideoEncoder"))?;

        encoder
            .configure(&config)
            .map_err(|error| normalize_js_error(error, "configuring the WebCodecs VideoEncoder"))?;

        Ok(Self {
            encoder,
            codec,
            profile,
            vp9_level,
            width,
            height,
            pending_chunks,
            encode_error,
            waker,
            emitted_config: false,
            finished: false,
            _output_closure: output_closure,
            _error_closure: error_closure,
        })
    }

    /// Encodes one input frame and returns the chunk it produces.
    ///
    /// `frame` must match the session's configured width/height and carry a
    /// pixel format this bridge supports (RGBA8, BGRA8, or YUV 4:2:0 planar
    /// 8-bit, or 10-bit for an HEVC Main 10 session); see
    /// [`web_pixel_format`].
    ///
    /// Blocks until exactly one output chunk is available, which keeps
    /// ordering trivial: `WebCodecs` never reorders a video encoder's output
    /// relative to submission.
    pub async fn encode(
        &mut self,
        frame: &VideoFrame,
        timestamp_micros: u64,
        duration_micros: u32,
        key_frame: bool,
    ) -> Result<WebEncodedVideoChunk> {
        if self.finished {
            return Err(Error::new(
                ErrorKind::InvalidState,
                "the WebCodecs video encoder session has already finished",
            ));
        }
        if frame.dimensions.width != self.width || frame.dimensions.height != self.height {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "video frame dimensions do not match the configured width/height",
            ));
        }
        let format = web_pixel_format(frame.pixel_format, self.profile)?;
        let (bytes, layout) = pack_planes_tightly(frame)?;

        let data = js_sys::Uint8Array::from(bytes.as_slice());
        let init = VideoFrameBufferInit::new_with_f64(
            self.height,
            self.width,
            format,
            timestamp_micros as f64,
        );
        init.set_duration_f64(f64::from(duration_micros));
        if let Some(layout) = layout.as_deref() {
            init.set_layout(layout);
        }
        let js_frame =
            JsVideoFrame::new_with_buffer_source_and_video_frame_buffer_init(&data, &init)
                .map_err(|error| normalize_js_error(error, "constructing a VideoFrame"))?;

        let options = VideoEncoderEncodeOptions::new();
        options.set_key_frame(key_frame);
        let result = self.encoder.encode_with_options(&js_frame, &options);
        js_frame.close();
        result.map_err(|error| normalize_js_error(error, "encoding a video frame"))?;

        self.wait_for_chunk().await
    }

    /// Flushes the encoder and returns any chunks still pending.
    pub async fn finish(&mut self) -> Result<Vec<WebEncodedVideoChunk>> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        JsFuture::from(js_to_promise(self.encoder.flush()))
            .await
            .map_err(|error| normalize_js_error(error, "flushing the WebCodecs VideoEncoder"))?;
        let mut chunks = Vec::new();
        while let Some(chunk) = self.take_ready_chunk()? {
            chunks.push(chunk);
        }
        let _ = self.encoder.close();
        Ok(chunks)
    }

    async fn wait_for_chunk(&mut self) -> Result<WebEncodedVideoChunk> {
        loop {
            if let Some(message) = self.encode_error.borrow_mut().take() {
                return Err(Error::new(ErrorKind::Codec, message));
            }
            if let Some(chunk) = self.take_ready_chunk()? {
                return Ok(chunk);
            }
            self.wait_for_output().await;
        }
    }

    fn take_ready_chunk(&mut self) -> Result<Option<WebEncodedVideoChunk>> {
        let Some((chunk, metadata)) = self.pending_chunks.borrow_mut().pop_front() else {
            return Ok(None);
        };
        let destination = js_sys::Uint8Array::new_with_length(chunk.byte_length());
        chunk
            .copy_to_with_u8_array(&destination)
            .map_err(|error| normalize_js_error(error, "copying an encoded video chunk"))?;
        let data = destination.to_vec();
        let is_sync = chunk.type_() == web_sys::EncodedVideoChunkType::Key;

        // AV1's sequence header travels in-band in the bitstream, so the
        // real `av1C` is derived from the key chunk's own bytes, and so is
        // VP9's color description for its `vpcC`. H.264's and HEVC's
        // parameter sets are genuinely out-of-band in the `avc`/`hevc`
        // bitstream formats, so their `avcC`/`hvcC` are instead read from
        // `EncodedVideoChunkMetadata.decoderConfig.description`.
        // VP8 has no configuration record at all: its key frames carry
        // everything a decoder needs.
        let decoder_config = if !self.emitted_config && is_sync {
            let config = match self.codec {
                Codec::Av1 => av1c_from_bitstream(&data),
                Codec::H264 => config_box_from_metadata(&metadata, b"avcC"),
                Codec::Hevc => config_box_from_metadata(&metadata, b"hvcC"),
                Codec::Vp8 => Some(Vec::new()),
                Codec::Vp9 => zvidlib_vp9_syntax::vpcc_from_key_frame(&data, self.vp9_level),
                // The encoder is only ever configured for the five above.
                _ => None,
            };
            if self.profile == CodecProfile::HevcMain10
                && let Some(config) = &config
                && !crate::hevc_web::hvcc_reports_main10(config)
            {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "the browser's HEVC encoder was asked for Main 10 but produced a stream \
                     that is not 10-bit Main 10",
                ));
            }
            config.inspect(|_| {
                self.emitted_config = true;
            })
        } else {
            None
        };

        Ok(Some(WebEncodedVideoChunk {
            data,
            is_sync,
            decoder_config,
        }))
    }

    async fn wait_for_output(&self) {
        let waker = Rc::clone(&self.waker);
        let promise = js_sys::Promise::new(&mut |resolve, _reject| {
            schedule_event_loop_tick(&resolve);
            *waker.borrow_mut() = Some(resolve);
        });
        let _ = JsFuture::from(promise).await;
    }
}

impl Drop for WebVideoEncodeSession {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.encoder.close();
        }
    }
}

/// Maps a portable [`PixelFormat`] to the `WebCodecs` pixel format this
/// bridge feeds it as.
///
/// Only formats `WebCodecs` accepts as a `VideoFrameBufferInit.format` and
/// this bridge has been wired up for are supported; other formats are
/// rejected rather than silently reinterpreted. 10-bit 4:2:0 frames go only
/// to an HEVC Main 10 session (`I420P10`): the 8-bit profiles would have the
/// browser quietly drop the two low bits.
fn web_pixel_format(pixel_format: PixelFormat, profile: CodecProfile) -> Result<VideoPixelFormat> {
    match pixel_format {
        PixelFormat::Rgba8 => Ok(VideoPixelFormat::Rgba),
        PixelFormat::Bgra8 => Ok(VideoPixelFormat::Bgra),
        PixelFormat::Yuv420p8 => Ok(VideoPixelFormat::I420),
        PixelFormat::Yuv420p10 if profile == CodecProfile::HevcMain10 => {
            Ok(VideoPixelFormat::I420p10)
        }
        PixelFormat::Yuv420p10 => Err(Error::new(
            ErrorKind::Unsupported,
            "10-bit frames need a 10-bit profile; set CreateOptions.videoCodec to \"hevc-main10\"",
        )),
        // `Rgb8`, `Gray8`, and any format a later zvidlib-core adds.
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "this pixel format is not supported by the WebCodecs export bridge",
        )),
    }
}

/// Packs `frame`'s planes into one contiguous, tightly-packed buffer for
/// `VideoFrame`'s `BufferSource` constructor, plus an explicit `PlaneLayout`
/// describing each plane's offset and stride when there is more than one
/// plane (a single-plane buffer uses the format's own default layout).
///
/// A plane's own `stride` may be wider than its pixel data (e.g. row
/// padding); this copies out just the pixel bytes of each row so the
/// resulting buffer has no gaps `WebCodecs` would otherwise need a
/// `PlaneLayout` to skip over.
fn pack_planes_tightly(frame: &VideoFrame) -> Result<(Vec<u8>, Option<Vec<PlaneLayout>>)> {
    let layouts = required_plane_layouts(frame.dimensions, frame.pixel_format)?;
    let mut bytes = Vec::new();
    let mut plane_layout = Vec::with_capacity(layouts.len());
    for (plane, (row_bytes, rows)) in frame.planes.iter().zip(&layouts) {
        let offset = u32::try_from(bytes.len())
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "video plane offset overflow"))?;
        for row in 0..*rows {
            let start = row
                .checked_mul(plane.stride)
                .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "video plane row overflow"))?;
            let end = start
                .checked_add(*row_bytes)
                .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "video plane row overflow"))?;
            let row_data = plane.data.get(start..end).ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "a video plane is shorter than its stride and height",
                )
            })?;
            bytes.extend_from_slice(row_data);
        }
        let stride = u32::try_from(*row_bytes)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "video row size overflow"))?;
        plane_layout.push(PlaneLayout::new(offset, stride));
    }
    let layout = (layouts.len() > 1).then_some(plane_layout);
    Ok((bytes, layout))
}

/// The dependency an encoded sample declares in the MP4 sample dependency
/// table, from whether `WebCodecs` marked it a key frame.
pub fn sample_dependency(is_sync: bool) -> SampleDependency {
    if is_sync {
        SampleDependency::INDEPENDENT
    } else {
        SampleDependency::DEPENDENT
    }
}

/// One encoded output from a [`WebAudioEncodeSession`].
pub struct WebEncodedAudioChunk {
    pub data: Vec<u8>,
    pub is_sync: bool,
    pub timestamp_micros: f64,
    pub duration_micros: Option<f64>,
    /// Complete MP4 codec configuration box - `esds` for AAC, `dOps` for
    /// Opus - present only on the first chunk a session ever emits.
    pub decoder_config: Option<Vec<u8>>,
}

/// Best-effort, synchronous support check for the `WebCodecs` audio encoder
/// bridge. See [`video_encode_capability`] for why this cannot be more than a
/// best effort: `isConfigSupported()` is asynchronous.
pub fn audio_encode_capability(
    codec: Codec,
    profile: CodecProfile,
    hardware: HardwarePreference,
) -> CodecSupport {
    match (codec, profile) {
        (
            Codec::Aac,
            CodecProfile::AacLowComplexity
            | CodecProfile::AacHighEfficiency
            | CodecProfile::AacHighEfficiencyV2,
        )
        | (Codec::Opus, CodecProfile::Opus)
        | (Codec::Vorbis, CodecProfile::Vorbis)
        | (Codec::Flac, CodecProfile::Flac)
        | (Codec::Pcm, CodecProfile::Pcm) => {}
        _ => return CodecSupport::UnsupportedProfile,
    }
    if hardware == HardwarePreference::Require {
        return CodecSupport::HardwareUnavailable;
    }
    // zvidlib's own encoders cover Opus where the browser has no
    // `AudioEncoder`, and Vorbis, FLAC and PCM, which browsers do not encode.
    if codec != Codec::Aac {
        return CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        };
    }
    let global = js_sys::global();
    let has_constructor =
        js_sys::Reflect::has(&global, &JsValue::from_str("AudioEncoder")).unwrap_or(false);
    if !has_constructor {
        return CodecSupport::UnsupportedCodec;
    }
    CodecSupport::Supported {
        implementation: CodecImplementation::Software,
    }
}

/// Whether the browser's `WebCodecs` `AudioEncoder` says it encodes `codec`
/// at `sample_rate` and `channels`, asked through `isConfigSupported()`.
/// A browser without an `AudioEncoder`, or one whose query fails, does not.
pub async fn webcodecs_audio_encoder_supports(
    codec: Codec,
    sample_rate: u32,
    channels: u16,
) -> bool {
    let codec_string = match codec {
        Codec::Aac => "mp4a.40.2",
        Codec::Opus => "opus",
        _ => return false,
    };
    let global = js_sys::global();
    if !js_sys::Reflect::has(&global, &JsValue::from_str("AudioEncoder")).unwrap_or(false) {
        return false;
    }
    let config = JsAudioEncoderConfig::new(codec_string, u32::from(channels), sample_rate);
    match JsFuture::from(js_to_promise(JsAudioEncoder::is_config_supported(&config))).await {
        Ok(support) => support
            .unchecked_into::<AudioEncoderSupport>()
            .get_supported()
            .unwrap_or(false),
        Err(_) => false,
    }
}

/// A lazily-driven `WebCodecs` encode session producing AAC (LC, HE-AAC or
/// HE-AAC v2) or Opus chunks from interleaved `f32` PCM.
///
/// Unlike [`WebVideoEncodeSession`], `encode()` here does not wait for an
/// output chunk before returning: an `AudioEncoder` buffers encoder
/// look-ahead/priming across several input buffers before it emits its first
/// fixed-size AAC frame (mirroring the priming the native AudioToolbox AAC-LC
/// backend has to handle explicitly), so waiting inside `encode()` for a
/// chunk that only a *later* `encode()` call would elicit would deadlock the
/// session against itself. `encode()` instead submits input and returns
/// whatever chunks already happen to be ready (often none); `finish()`
/// awaits `flush()`, which the spec guarantees does not resolve until every
/// submitted input's output has been delivered, and only then drains the
/// rest.
pub struct WebAudioEncodeSession {
    codec: Codec,
    /// The AAC profile, when `codec` is AAC.
    aac_profile: Option<AacProfile>,
    encoder: JsAudioEncoder,
    sample_rate: u32,
    channels: u16,
    pending_chunks: Rc<RefCell<VecDeque<(EncodedAudioChunk, EncodedAudioChunkMetadata)>>>,
    encode_error: Rc<RefCell<Option<String>>>,
    emitted_config: bool,
    finished: bool,
    // Kept alive for the lifetime of `encoder`.
    _output_closure: Closure<dyn FnMut(EncodedAudioChunk, EncodedAudioChunkMetadata)>,
    _error_closure: Closure<dyn FnMut(JsValue)>,
}

impl WebAudioEncodeSession {
    /// Opens a session targeting AAC or Opus at `sample_rate`/`channels`,
    /// timestamps and durations given in microseconds. `profile` picks AAC-LC,
    /// HE-AAC or HE-AAC v2 for AAC and is ignored for Opus.
    ///
    /// HE-AAC (`mp4a.40.5`) and HE-AAC v2 (`mp4a.40.29`) are opened only
    /// when the browser's `isConfigSupported()` accepts the configuration,
    /// so a browser without an HE-AAC encoder fails here with `Unsupported`
    /// rather than on its first `encode()`.
    pub async fn open(
        codec: Codec,
        profile: CodecProfile,
        sample_rate: u32,
        channels: u16,
        bitrate_bits_per_second: Option<u32>,
    ) -> Result<Self> {
        let aac_profile = match codec {
            Codec::Aac => Some(AacProfile::from_codec_profile(profile).ok_or_else(|| {
                Error::new(
                    ErrorKind::Unsupported,
                    "the WebCodecs AAC encoder takes AAC-LC, HE-AAC or HE-AAC v2",
                )
            })?),
            _ => None,
        };
        if let Some(aac) = aac_profile
            && aac.is_high_efficiency()
        {
            if audio_specific_config(aac, sample_rate, channels).is_none() {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    format!(
                        "{} cannot be encoded from {channels}-channel audio at {sample_rate} Hz: \
                         it takes 16 to 48 kHz, mono or stereo (HE-AAC v2 stereo only)",
                        aac.name()
                    ),
                ));
            }
            let config =
                JsAudioEncoderConfig::new(aac.codec_string(), u32::from(channels), sample_rate);
            if let Some(bitrate) = bitrate_bits_per_second {
                config.set_bitrate(bitrate);
            }
            let supported =
                js_sys::Reflect::has(&js_sys::global(), &JsValue::from_str("AudioEncoder"))
                    .unwrap_or(false)
                    && JsFuture::from(js_to_promise(JsAudioEncoder::is_config_supported(&config)))
                        .await
                        .map_err(|error| {
                            normalize_js_error(error, "querying WebCodecs encoder support")
                        })?
                        .unchecked_into::<AudioEncoderSupport>()
                        .get_supported()
                        .unwrap_or(false);
            if !supported {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    format!(
                        "this browser cannot encode {} ({}) via WebCodecs",
                        aac.name(),
                        aac.codec_string()
                    ),
                ));
            }
        }
        let pending_chunks: Rc<RefCell<VecDeque<(EncodedAudioChunk, EncodedAudioChunkMetadata)>>> =
            Rc::new(RefCell::new(VecDeque::new()));
        let encode_error: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));

        let output_chunks = Rc::clone(&pending_chunks);
        let output_closure = Closure::new(
            move |chunk: EncodedAudioChunk, metadata: EncodedAudioChunkMetadata| {
                output_chunks.borrow_mut().push_back((chunk, metadata));
            },
        );
        let error_state = Rc::clone(&encode_error);
        let error_closure = Closure::new(move |error: JsValue| {
            let message = js_sys::Reflect::get(&error, &JsValue::from_str("message"))
                .ok()
                .and_then(|value| value.as_string())
                .unwrap_or_else(|| "WebCodecs encoder reported an error".to_owned());
            *error_state.borrow_mut() = Some(message);
        });

        let init = AudioEncoderInit::new(
            error_closure.as_ref().unchecked_ref(),
            output_closure.as_ref().unchecked_ref(),
        );
        let encoder = JsAudioEncoder::new(&init)
            .map_err(|error| normalize_js_error(error, "constructing a WebCodecs AudioEncoder"))?;

        let codec_string = match (codec, aac_profile) {
            (Codec::Aac, Some(aac)) => aac.codec_string(),
            (Codec::Opus, _) => "opus",
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "the WebCodecs audio encoder bridge supports AAC and Opus",
                ));
            }
        };
        let config = JsAudioEncoderConfig::new(codec_string, u32::from(channels), sample_rate);
        if let Some(bitrate) = bitrate_bits_per_second {
            config.set_bitrate(bitrate);
        }
        encoder
            .configure(&config)
            .map_err(|error| normalize_js_error(error, "configuring the WebCodecs AudioEncoder"))?;

        Ok(Self {
            codec,
            aac_profile,
            encoder,
            sample_rate,
            channels,
            pending_chunks,
            encode_error,
            emitted_config: false,
            finished: false,
            _output_closure: output_closure,
            _error_closure: error_closure,
        })
    }

    /// Encodes one buffer of interleaved `f32` PCM and returns every chunk
    /// already ready, which is often empty: an `AudioEncoder` typically
    /// buffers several buffers' worth of input before emitting its first
    /// fixed-size AAC frame.
    pub async fn encode(
        &mut self,
        samples: &[f32],
        timestamp_micros: f64,
    ) -> Result<Vec<WebEncodedAudioChunk>> {
        if self.finished {
            return Err(Error::new(
                ErrorKind::InvalidState,
                "the WebCodecs audio encoder session has already finished",
            ));
        }
        let channels = usize::from(self.channels);
        if channels == 0 || samples.len() % channels != 0 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "interleaved audio sample count is not a multiple of the channel count",
            ));
        }
        let number_of_frames = u32::try_from(samples.len() / channels).map_err(|_| {
            Error::new(
                ErrorKind::ResourceLimit,
                "audio buffer frame count overflow",
            )
        })?;

        let bytes: &[u8] = bytemuck_cast_f32_slice(samples);
        let data_array = js_sys::Uint8Array::from(bytes);
        let init = AudioDataInit::new_with_u8_array(
            &data_array,
            AudioSampleFormat::F32,
            u32::from(self.channels),
            number_of_frames,
            self.sample_rate as f32,
            0,
        );
        init.set_timestamp_f64(timestamp_micros);
        let audio_data = JsAudioData::new(&init)
            .map_err(|error| normalize_js_error(error, "constructing an AudioData"))?;

        let result = self.encoder.encode(&audio_data);
        audio_data.close();
        result.map_err(|error| normalize_js_error(error, "encoding an audio buffer"))?;

        if let Some(message) = self.encode_error.borrow_mut().take() {
            return Err(Error::new(ErrorKind::Codec, message));
        }
        self.take_ready_chunks()
    }

    /// Flushes the encoder - which the spec guarantees does not resolve until
    /// every chunk from every prior `encode()` call has been delivered to the
    /// output callback - and returns every chunk still pending.
    pub async fn finish(&mut self) -> Result<Vec<WebEncodedAudioChunk>> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        // `flush()` itself rejects with a generic "closed codec" error when an
        // earlier `encode()` call's failure has already closed the encoder
        // (per the `WebCodecs` spec), which would otherwise mask the real
        // reason. That failure surfaces to `encode_error` no later than
        // `flush()`'s own settling, so it is checked first and preferred over
        // `flush()`'s own (less informative) rejection.
        let flush_result = JsFuture::from(js_to_promise(self.encoder.flush())).await;
        if let Some(message) = self.encode_error.borrow_mut().take() {
            let _ = self.encoder.close();
            return Err(Error::new(ErrorKind::Codec, message));
        }
        flush_result
            .map_err(|error| normalize_js_error(error, "flushing the WebCodecs AudioEncoder"))?;
        let chunks = self.take_ready_chunks()?;
        let _ = self.encoder.close();
        Ok(chunks)
    }

    fn take_ready_chunks(&mut self) -> Result<Vec<WebEncodedAudioChunk>> {
        let mut chunks = Vec::new();
        while let Some((chunk, metadata)) = self.pending_chunks.borrow_mut().pop_front() {
            let destination = js_sys::Uint8Array::new_with_length(chunk.byte_length());
            chunk
                .copy_to_with_buffer_source(&destination)
                .map_err(|error| normalize_js_error(error, "copying an encoded audio chunk"))?;
            let data = destination.to_vec();
            let is_sync = chunk.type_() == EncodedAudioChunkType::Key;

            let decoder_config = if !self.emitted_config {
                let description = metadata
                    .get_decoder_config()
                    .and_then(|config| config.get_description())
                    .map(|description| js_sys::Uint8Array::new(&description).to_vec());
                match (self.codec, self.aac_profile) {
                    (Codec::Opus, _) => Some(opus_dops(description.as_deref(), self.channels)?),
                    // A browser may signal HE-AAC implicitly, as a plain
                    // AAC-LC configuration, or with the backward-compatible
                    // extension; zvidlib writes its own explicit,
                    // hierarchical `AudioSpecificConfig` instead, so every
                    // decoder learns the SBR output rate (and PS) up front.
                    (Codec::Aac, Some(aac)) if aac.is_high_efficiency() => {
                        audio_specific_config(aac, self.sample_rate, self.channels)
                            .map(|config| zvidlib_container::esds::esds_box(&config))
                    }
                    // AAC's `AudioSpecificConfig` is genuinely out-of-band
                    // (unlike AV1's, see `av1c_from_bitstream`), so the
                    // `esds` trusts `WebCodecs`' own report of it.
                    _ => description.map(|bytes| zvidlib_container::esds::esds_box(&bytes)),
                }
                .inspect(|_| {
                    self.emitted_config = true;
                })
            } else {
                None
            };

            chunks.push(WebEncodedAudioChunk {
                data,
                is_sync,
                timestamp_micros: chunk.timestamp(),
                duration_micros: chunk.duration(),
                decoder_config,
            });
        }
        Ok(chunks)
    }
}

impl Drop for WebAudioEncodeSession {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.encoder.close();
        }
    }
}

/// The `dOps` box for a `WebCodecs` Opus encoder's stream, from the `OpusHead`
/// its first chunk's `decoderConfig.description` carries.
///
/// The header is what holds the encoder's delay, the stream's pre-skip. A
/// browser that reports no description is assumed to delay as libopus does
/// in its general-audio mode, 312 samples at 48 kHz, which is what browsers
/// encode Opus with.
fn opus_dops(description: Option<&[u8]>, channels: u16) -> Result<Vec<u8>> {
    const LIBOPUS_AUDIO_PRE_SKIP: u16 = 312;
    let head = match description {
        Some(description) => crate::OpusHead::from_identification_header(description)?,
        None => crate::OpusHead::vorbis_surround(
            u8::try_from(channels)
                .map_err(|_| Error::new(ErrorKind::Unsupported, "too many Opus channels"))?,
            LIBOPUS_AUDIO_PRE_SKIP,
            crate::OPUS_SAMPLE_RATE,
        )?,
    };
    Ok(head.to_dops())
}

/// Reinterprets an `f32` PCM slice as its little-endian byte representation,
/// which is what `AudioSampleFormat::F32` expects `AudioDataInit`'s buffer to
/// contain.
fn bytemuck_cast_f32_slice(samples: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding and every bit pattern is valid, so viewing
    // it as `u8` is always sound; the returned slice borrows `samples` and
    // cannot outlive it.
    unsafe {
        std::slice::from_raw_parts(
            samples.as_ptr().cast::<u8>(),
            std::mem::size_of_val(samples),
        )
    }
}

/// Wraps a raw box payload with its 32-bit size and fourcc header.
fn wrap_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut boxed = Vec::with_capacity(8 + payload.len());
    let size = (8 + payload.len()) as u32;
    boxed.extend_from_slice(&size.to_be_bytes());
    boxed.extend_from_slice(fourcc);
    boxed.extend_from_slice(payload);
    boxed
}

/// Builds a complete `av1C` box from a key chunk's raw AV1 OBU bitstream.
///
/// `WebCodecs` does not hand back a separate decoder configuration for AV1:
/// its sequence header is one of the OBUs already in the chunk's own bytes
/// (the "low overhead bitstream format" AV1's ISO Media binding also uses for
/// `configOBUs`), so this scans for it directly rather than trusting
/// out-of-band metadata AV1 doesn't populate.
fn av1c_from_bitstream(data: &[u8]) -> Option<Vec<u8>> {
    let sequence_header_obu = extract_sequence_header_obu(data)?;
    let mut parser = Av1Parser::new(Limits::default()).ok()?;
    let parsed = parser.parse_low_overhead(sequence_header_obu).ok()?;
    let sequence = parsed.iter().find_map(|obu| match obu {
        Av1Obu::SequenceHeader { sequence, .. } => Some(sequence),
        _ => None,
    })?;
    let operating_point = sequence.operating_points.first()?;
    let color = &sequence.color_config;

    let mut payload = Vec::with_capacity(4 + sequence_header_obu.len());
    payload.push(0x81);
    payload.push((sequence.seq_profile << 5) | (operating_point.level & 0x1f));
    payload.push(
        (u8::from(operating_point.tier) << 7)
            | (u8::from(color.bit_depth > 8) << 6)
            | (u8::from(color.bit_depth == 12) << 5)
            | (u8::from(color.monochrome) << 4)
            | (u8::from(color.subsampling_x) << 3)
            | (u8::from(color.subsampling_y) << 2)
            | (color.chroma_sample_position & 3),
    );
    payload.push(0); // no initial presentation delay
    payload.extend_from_slice(sequence_header_obu);
    Some(wrap_box(b"av1C", &payload))
}

/// Builds a complete `avcC` or `hvcC` box from a key chunk's
/// `EncodedVideoChunkMetadata`.
///
/// Unlike AV1, `WebCodecs` gives H.264's and HEVC's parameter sets to the
/// caller out-of-band: in the `avc`/`hevc` bitstream formats the first key
/// chunk's metadata carries a `decoderConfig` whose `description` is exactly
/// the `AVCDecoderConfigurationRecord` or `HEVCDecoderConfigurationRecord`
/// payload (see `codec_config::derive_codec_string`'s `hvcC` parse), so this
/// wraps that payload with its box header rather than scanning the
/// bitstream.
fn config_box_from_metadata(
    metadata: &EncodedVideoChunkMetadata,
    fourcc: &[u8; 4],
) -> Option<Vec<u8>> {
    let decoder_config = metadata.get_decoder_config()?;
    let description = decoder_config.get_description()?;
    let bytes = js_sys::Uint8Array::new(&description).to_vec();
    Some(wrap_box(fourcc, &bytes))
}

/// Asks the H.264 encoder for the `avc` bitstream format: length-prefixed NAL
/// units with the SPS and PPS in `decoderConfig.description`, which is what an
/// MP4 `avc1` track stores, rather than Annex B start codes with in-band
/// parameter sets. web-sys has no binding for `VideoEncoderConfig.avc`, so the
/// dictionary member is set directly.
fn set_avc_bitstream_format(config: &JsVideoEncoderConfig) -> Result<()> {
    let avc = js_sys::Object::new();
    js_sys::Reflect::set(
        &avc,
        &JsValue::from_str("format"),
        &JsValue::from_str("avc"),
    )
    .and_then(|_| js_sys::Reflect::set(config, &JsValue::from_str("avc"), &avc))
    .map(|_| ())
    .map_err(|error| normalize_js_error(error, "setting the H.264 bitstream format"))
}

/// Scans a raw "low overhead bitstream format" OBU stream (AV1 §5.2) for its
/// first Sequence Header OBU and returns that OBU's exact bytes (header, size
/// field, and payload), which is what `av1C`'s `configOBUs` embeds verbatim.
fn extract_sequence_header_obu(bytes: &[u8]) -> Option<&[u8]> {
    const SEQUENCE_HEADER_OBU_TYPE: u8 = 1;
    let mut offset = 0;
    while offset < bytes.len() {
        let header_byte = *bytes.get(offset)?;
        let obu_type = (header_byte >> 3) & 0b1111;
        let has_extension = header_byte & 0b0000_0100 != 0;
        let has_size_field = header_byte & 0b0000_0010 != 0;
        if !has_size_field {
            // Every OBU emitted by a `WebCodecs` encoder carries a size
            // field; one that doesn't cannot be bounded without decoding it.
            return None;
        }
        let size_offset = offset + 1 + usize::from(has_extension);
        let (payload_len, leb_len) = read_leb128(bytes.get(size_offset..)?)?;
        let payload_start = size_offset + leb_len;
        let obu_len = (payload_start - offset).checked_add(usize::try_from(payload_len).ok()?)?;
        let obu = bytes.get(offset..offset.checked_add(obu_len)?)?;
        if obu_type == SEQUENCE_HEADER_OBU_TYPE {
            return Some(obu);
        }
        offset = offset.checked_add(obu_len)?;
    }
    None
}

/// Reads an AV1 `leb128()` value, returning it with the number of bytes read.
fn read_leb128(bytes: &[u8]) -> Option<(u64, usize)> {
    let mut value: u64 = 0;
    for (index, &byte) in bytes.iter().enumerate().take(8) {
        value |= u64::from(byte & 0x7f) << (index * 7);
        if byte & 0x80 == 0 {
            return Some((value, index + 1));
        }
    }
    None
}
