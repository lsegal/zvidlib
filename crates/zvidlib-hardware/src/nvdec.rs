//! NVIDIA NVDEC backend for Windows and Linux, loaded from the display driver at runtime.
//!
//! It decodes H.264 for the H.264 factory, HEVC Main for the HEVC factory, VP8 for the VP8
//! factory and VP9 profile 0 and profile 2 (10- and 12-bit, read back from P016 surfaces) for the
//! VP9 factory, and AV1 Main (8- and 10-bit 4:2:0) for the AV1 factory. H.264 High 10 and High
//! 4:2:2 decode here only on adapters whose decode caps report the stream's bit depth and chroma
//! format, read back from P016, NV16 or P216 surfaces. They share the driver
//! loading, the worker thread that owns the CUDA context, and the parser callbacks; a `Bitstream`
//! holds what differs between them.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::ffi::{c_char, c_int, c_void};
use std::ptr;

use libloading::Library;

use super::av1::{Av1Color, Av1Converter, Av1Decode, Av1Picture};
use super::decode_worker::{
    LengthPrefixed, WorkerCore, WorkerDecoder, WorkerNames, probe_on_thread,
};
use super::engine::hvcc::HvccRecord;
use super::h264::{H264Converter, H264Format, biplanar_to_picture};
use super::nv12::nv12_row_to_rgba;
use super::p016::p016_to_planar;
use super::planar::{
    PlanarConverter, nv12_to_planar, vp8_frame_is_shown, vp8_sample, vp9_dimensions, vp9_frame,
};
use super::readback;
use crate::{
    AvcConfigurationRecord, CancellationToken, DecodedVideoFrame, EncodedVideoSample, Error,
    ErrorKind, FrameIndex, Limits, PixelFormat, Plane, Result, VideoDecoder, VideoDecoderConfig,
    VideoDimensions, VideoFrame,
};
use zvidlib_vp9_syntax::{ChunkInspector, FrameShape, chunk_frames, configured_bit_depth};

const CUDA_SUCCESS: i32 = 0;
const CUDA_VIDEO_CODEC_H264: u32 = 4;
const CUDA_VIDEO_CODEC_HEVC: u32 = 8;
const CUDA_VIDEO_CODEC_VP8: u32 = 9;
const CUDA_VIDEO_CODEC_VP9: u32 = 10;
const CUDA_VIDEO_CODEC_AV1: u32 = 11;
const CUDA_VIDEO_CHROMA_420: u32 = 1;
const CUDA_VIDEO_CHROMA_422: u32 = 2;
const CUDA_VIDEO_SURFACE_NV12: u32 = 0;
const CUDA_VIDEO_SURFACE_P016: u32 = 1;
const CUDA_VIDEO_SURFACE_NV16: u32 = 4;
const CUDA_VIDEO_SURFACE_P216: u32 = 5;
const CUDA_VIDEO_DEINTERLACE_WEAVE: u32 = 0;
const CUDA_VIDEO_CREATE_PREFER_CUVID: u32 = 4;
const CUVID_PKT_ENDOFSTREAM: u32 = 0x01;
const CUVID_PKT_TIMESTAMP: u32 = 0x02;
const CUVID_PKT_ENDOFPICTURE: u32 = 0x08;

#[cfg(windows)]
const CUDA_DRIVER_LIBRARY: &str = "nvcuda.dll";
#[cfg(windows)]
const NVDEC_DRIVER_LIBRARY: &str = "nvcuvid.dll";
#[cfg(target_os = "linux")]
const CUDA_DRIVER_LIBRARY: &str = "libcuda.so.1";
#[cfg(target_os = "linux")]
const NVDEC_DRIVER_LIBRARY: &str = "libnvcuvid.so.1";

type CuInit = unsafe extern "system" fn(u32) -> i32;
type CuDeviceGet = unsafe extern "system" fn(*mut c_int, c_int) -> i32;
type CuCtxCreate = unsafe extern "system" fn(*mut *mut c_void, u32, c_int) -> i32;
type CuCtxDestroy = unsafe extern "system" fn(*mut c_void) -> i32;
type CuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
type CuGetErrorName = unsafe extern "system" fn(i32, *mut *const c_char) -> i32;
type CuvidGetDecoderCaps = unsafe extern "system" fn(*mut CuvidDecodeCaps) -> i32;
type CuvidCreateDecoder =
    unsafe extern "system" fn(*mut *mut c_void, *mut CuvidDecodeCreateInfo) -> i32;
type CuvidDestroyDecoder = unsafe extern "system" fn(*mut c_void) -> i32;
type CuvidDecodePicture = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
type CuvidMapVideoFrame =
    unsafe extern "system" fn(*mut c_void, c_int, *mut u64, *mut u32, *mut CuvidProcParams) -> i32;
type CuvidUnmapVideoFrame = unsafe extern "system" fn(*mut c_void, u64) -> i32;
type CuvidCreateVideoParser =
    unsafe extern "system" fn(*mut *mut c_void, *mut CuvidParserParams) -> i32;
type CuvidParseVideoData =
    unsafe extern "system" fn(*mut c_void, *mut CuvidSourceDataPacket) -> i32;
type CuvidDestroyVideoParser = unsafe extern "system" fn(*mut c_void) -> i32;

pub fn is_available(dimensions: VideoDimensions) -> bool {
    probe(CUDA_VIDEO_CODEC_HEVC, dimensions, 8)
}

/// Whether NVDEC can decode 8-bit 4:2:0 H.264 at `dimensions` on this host.
pub fn is_h264_available(dimensions: VideoDimensions) -> bool {
    probe(CUDA_VIDEO_CODEC_H264, dimensions, 8)
}

/// Whether NVDEC can decode the H.264 stream `record` describes at `dimensions` on this host:
/// 8-bit 4:2:0 wherever H.264 decodes at all, and High 10 or High 4:2:2 only where the decode
/// caps query reports that bit depth and chroma format, as few adapters do.
pub fn is_h264_format_available(
    dimensions: VideoDimensions,
    record: &AvcConfigurationRecord,
) -> bool {
    H264Format::of(record).is_some_and(|format| {
        probe_format(
            CUDA_VIDEO_CODEC_H264,
            dimensions,
            format.bit_depth,
            chroma_format_for(format),
        )
    })
}

/// Whether NVDEC can decode VP8 at `dimensions` on this host.
pub fn is_vp8_available(dimensions: VideoDimensions) -> bool {
    probe(CUDA_VIDEO_CODEC_VP8, dimensions, 8)
}

/// Whether NVDEC can decode VP9 at `dimensions` and `bit_depth` on this host: 8 bits for profile
/// 0, and 10 or 12 for profile 2, which are read back from P016 surfaces.
pub fn is_vp9_available(dimensions: VideoDimensions, bit_depth: u8) -> bool {
    probe(CUDA_VIDEO_CODEC_VP9, dimensions, bit_depth)
}

/// Whether NVDEC can decode `bit_depth`-bit (8 or 10) 4:2:0 AV1 Main at `dimensions` on this
/// host, as Ampere and later adapters do; 10-bit pictures are read back from P016 surfaces.
pub fn is_av1_available(dimensions: VideoDimensions, bit_depth: u8) -> bool {
    matches!(bit_depth, 8 | 10) && probe(CUDA_VIDEO_CODEC_AV1, dimensions, bit_depth)
}

fn probe(codec_type: u32, dimensions: VideoDimensions, bit_depth: u8) -> bool {
    probe_format(codec_type, dimensions, bit_depth, CUDA_VIDEO_CHROMA_420)
}

fn probe_format(
    codec_type: u32,
    dimensions: VideoDimensions,
    bit_depth: u8,
    chroma_format: u32,
) -> bool {
    probe_on_thread("zvidlib-nvdec-probe", move || {
        NvRuntime::start().and_then(|runtime| {
            runtime.require_codec(codec_type, dimensions, bit_depth, chroma_format)
        })
    })
}

/// The `cudaVideoChromaFormat` of an H.264 format.
fn chroma_format_for(format: H264Format) -> u32 {
    if format.chroma_format_idc == 2 {
        CUDA_VIDEO_CHROMA_422
    } else {
        CUDA_VIDEO_CHROMA_420
    }
}

pub fn create(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    record: &HvccRecord,
) -> Result<Box<dyn VideoDecoder>> {
    spawn(
        configuration,
        limits,
        Bitstream::Hevc(LengthPrefixed::hevc(record)),
    )
}

/// Creates an NVDEC H.264 decoder configured from `record`'s parameter sets.
///
/// 8-bit 4:2:0 pictures are read back as NV12 and converted to RGBA here. High 10 and High 4:2:2
/// pictures are read back from P016, NV16 or P216 surfaces and converted by `convert`, the
/// pure-Rust decoder's own conversion; an adapter whose decode caps do not report the format
/// refuses the stream.
pub fn create_h264(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    record: &AvcConfigurationRecord,
    convert: H264Converter,
) -> Result<Box<dyn VideoDecoder>> {
    let format = H264Format::of(record)
        .ok_or_else(|| unsupported("NVDEC decodes only 8- and 10-bit 4:2:0 and 4:2:2 H.264"))?;
    spawn(
        configuration,
        limits,
        Bitstream::H264 {
            source: LengthPrefixed::h264(record),
            format,
            convert,
        },
    )
}

/// Creates an NVDEC VP8 decoder whose pictures are converted by `convert`, so the hardware
/// decoder's output goes through exactly the conversion the software decoder's does.
pub fn create_vp8(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    convert: PlanarConverter,
) -> Result<Box<dyn VideoDecoder>> {
    spawn(configuration, limits, Bitstream::Vp8 { convert })
}

/// Creates an NVDEC VP9 decoder for profile 0, or for profile 2 at the bit depth the track's
/// configuration names. Its pictures are converted by the software decoder's own conversion, with
/// the color and bit depth each frame's header names, so both return the same frames.
pub fn create_vp9(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<Box<dyn VideoDecoder>> {
    let bit_depth = configured_bit_depth(configuration.profile, &configuration.configuration)
        .ok_or_else(|| {
            unsupported(
                "NVDEC decodes VP9 profile 2 only when the track's configuration names its bit \
                 depth",
            )
        })?;
    spawn(
        configuration,
        limits,
        Bitstream::Vp9 {
            bit_depth,
            inspector: Box::default(),
            shown: VecDeque::new(),
            slots: [None; 8],
        },
    )
}

/// Creates an NVDEC AV1 decoder for the 8- or 10-bit 4:2:0 Main-profile stream the track's
/// `av1C` record describes. Its pictures are converted by `convert`, the software decoder's own
/// conversion, with the color each sequence header names.
pub fn create_av1(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    convert: Av1Converter,
) -> Result<Box<dyn VideoDecoder>> {
    let decode = Av1Decode::new(configuration, limits, convert)?;
    spawn(configuration, limits, Bitstream::Av1(decode))
}

/// Starts the worker thread that owns the CUDA context and decodes `bitstream`.
fn spawn(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    bitstream: Bitstream,
) -> Result<Box<dyn VideoDecoder>> {
    let names = WorkerNames {
        thread: format!("zvidlib-nvdec-{}", bitstream.name().to_ascii_lowercase()),
        startup: "NVDEC worker",
        requests: "NVDEC worker",
    };
    let (configuration, limits) = (configuration.clone(), *limits);
    WorkerDecoder::spawn(names, move || {
        NvDecoderCore::new(configuration, limits, bitstream)
    })
}

/// What differs between the codecs this backend decodes.
enum Bitstream {
    /// Length-prefixed H.264 access units. Like HEVC's, pictures are cropped to the configured
    /// dimensions by the decoder. 8-bit 4:2:0 pictures are converted with [`nv12_to_rgba`], and
    /// the High 10 and High 4:2:2 formats with `convert`.
    H264 {
        source: LengthPrefixed,
        format: H264Format,
        convert: H264Converter,
    },
    /// Length-prefixed HEVC access units. Pictures are scaled to the configured dimensions by the
    /// decoder and converted with [`nv12_to_rgba`].
    Hevc(LengthPrefixed),
    /// One VP8 frame per sample, passed through unchanged. VP8 never reorders, so pictures are
    /// displayed as soon as they are decoded. They are decoded at the coded (macroblock-aligned)
    /// size and cropped on readback, which keeps odd dimensions exact.
    Vp8 { convert: PlanarConverter },
    /// One VP9 chunk per sample, its frames passed to the parser one packet each. Every sample
    /// shows exactly one frame, possibly after hidden ones or by `show_existing_frame`, and VP9
    /// never reorders, so pictures are displayed as soon as they are decoded; they are cropped
    /// on readback like VP8's. `inspector` reads each chunk's headers for the size and color
    /// of the frame it shows, which `shown` holds until that frame is displayed.
    ///
    /// The cuvid parser decodes a `show_existing_frame` header but never displays it, so the
    /// backend shows it itself: `slots` follows which decode surface each of VP9's eight
    /// reference slots holds, and the surface a shown slot names is read back directly. The
    /// parser keeps a surface while any slot still references it.
    ///
    /// The decoder is created for `bit_depth`, which every frame must have: 8 for profile 0,
    /// and 10 or 12 for profile 2, decoded to P016 surfaces.
    Vp9 {
        bit_depth: u8,
        inspector: Box<ChunkInspector>,
        shown: VecDeque<FrameShape>,
        slots: [Option<c_int>; 8],
    },
    /// One AV1 temporal unit per sample, passed to the parser as one packet, with the track's
    /// sequence header in front of the first one when it has none of its own. A temporal unit
    /// shows exactly one frame and AV1 output is never delayed, so pictures are displayed as
    /// soon as they are decoded, and they are cropped on readback like VP9's. `colors` holds the
    /// color of each submitted unit's frame until it is displayed.
    Av1(Av1Decode<VecDeque<Av1Color>>),
}

impl Bitstream {
    fn codec_type(&self) -> u32 {
        match self {
            Self::H264 { .. } => CUDA_VIDEO_CODEC_H264,
            Self::Hevc(_) => CUDA_VIDEO_CODEC_HEVC,
            Self::Vp8 { .. } => CUDA_VIDEO_CODEC_VP8,
            Self::Vp9 { .. } => CUDA_VIDEO_CODEC_VP9,
            Self::Av1(_) => CUDA_VIDEO_CODEC_AV1,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::H264 { .. } => "H.264",
            Self::Hevc(_) => "HEVC",
            Self::Vp8 { .. } => "VP8",
            Self::Vp9 { .. } => "VP9",
            Self::Av1(_) => "AV1",
        }
    }

    fn bit_depth(&self) -> u8 {
        match self {
            Self::Vp9 { bit_depth, .. } => *bit_depth,
            Self::Av1(Av1Decode { stream, .. }) => stream.bit_depth(),
            Self::H264 { format, .. } => format.bit_depth,
            Self::Hevc(_) | Self::Vp8 { .. } => 8,
        }
    }

    /// The `cudaVideoChromaFormat` the decoder is created for: 4:2:0, or 4:2:2 for a High 4:2:2
    /// stream.
    fn chroma_format(&self) -> u32 {
        match self {
            Self::H264 { format, .. } => chroma_format_for(*format),
            _ => CUDA_VIDEO_CHROMA_420,
        }
    }
}

struct NvDecoderCore {
    runtime: NvRuntime,
    parser: *mut c_void,
    callback_state: Box<CallbackState>,
    configuration: VideoDecoderConfig,
    limits: Limits,
    bitstream: Bitstream,
    presentation_indexes: BinaryHeap<Reverse<FrameIndex>>,
    next_timestamp: i64,
}

impl NvDecoderCore {
    fn new(
        configuration: VideoDecoderConfig,
        limits: Limits,
        bitstream: Bitstream,
    ) -> Result<Self> {
        let runtime = NvRuntime::start()?;
        runtime.require_codec(
            bitstream.codec_type(),
            configuration.coded_dimensions,
            bitstream.bit_depth(),
            bitstream.chroma_format(),
        )?;
        let callback_api = CallbackApi::from_api(&runtime.api);
        let mut callback_state = Box::new(CallbackState {
            api: callback_api,
            decoder: ptr::null_mut(),
            codec_type: bitstream.codec_type(),
            codec_name: bitstream.name(),
            bit_depth: bitstream.bit_depth(),
            chroma_format: bitstream.chroma_format(),
            crop_on_readback: !matches!(bitstream, Bitstream::H264 { .. } | Bitstream::Hevc(_)),
            surface_height: 0,
            dimensions: configuration.coded_dimensions,
            max_allocation_bytes: limits.max_allocation_bytes,
            output_wanted: true,
            discard_displays: false,
            decoded_picture: None,
            frames: Vec::new(),
            error: None,
        });
        let parser = create_parser(&runtime.api, &mut callback_state)?;
        Ok(Self {
            runtime,
            parser,
            callback_state,
            configuration,
            limits,
            bitstream,
            presentation_indexes: BinaryHeap::new(),
            next_timestamp: 1,
        })
    }

    fn submit_vp9(&mut self, sample: &EncodedVideoSample) -> Result<()> {
        if sample.data.len() as u64 > self.limits.max_allocation_bytes {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "VP9 sample exceeds the allocation limit",
            ));
        }
        let Bitstream::Vp9 {
            bit_depth,
            inspector,
            shown,
            slots,
        } = &mut self.bitstream
        else {
            unreachable!("only VP9 samples are submitted here");
        };
        if sample.data.is_empty() {
            return Err(Error::new(ErrorKind::MalformedMedia, "VP9 sample is empty"));
        }
        // Every header is read before anything reaches the driver, so a sample the software
        // decoder would refuse is refused here too, with the same error.
        let frames = chunk_frames(&sample.data)?;
        let mut infos = Vec::with_capacity(frames.len());
        for frame in &frames {
            let info = inspector.inspect_frame(frame)?;
            if !(info.shape.subsampling_x && info.shape.subsampling_y) {
                return Err(unsupported(
                    "VP9 frame is not 4:2:0, which the NVDEC decoder does not decode",
                ));
            }
            if info.shape.bit_depth != *bit_depth {
                return Err(unsupported(format!(
                    "VP9 frame is {}-bit, but the track's configuration and the NVDEC decoder are \
                     {bit_depth}-bit",
                    info.shape.bit_depth
                )));
            }
            infos.push(info);
        }
        let last = *infos.last().expect("a chunk has a frame");
        if !last.shown {
            return Err(Error::new(
                ErrorKind::MalformedMedia,
                "VP9 sample does not show a frame",
            ));
        }
        shown.push_back(last.shape);
        self.presentation_indexes
            .push(Reverse(sample.presentation_index));
        let count = frames.len();
        for (position, (frame, info)) in frames.into_iter().zip(infos).enumerate() {
            // Like the software decoder, a chunk shows only its last frame.
            let is_last = position + 1 == count;
            if let Some(slot) = info.existing {
                if is_last {
                    let picture_index = slots[slot].ok_or_else(|| {
                        codec("NVDEC holds no surface for the VP9 frame shown again")
                    })?;
                    let processing = CuvidProcParams {
                        progressive_frame: 1,
                        ..CuvidProcParams::zeroed()
                    };
                    read_back(&mut self.callback_state, picture_index, processing)
                        .map_err(codec)?;
                }
                continue;
            }
            self.callback_state.discard_displays = !is_last;
            self.callback_state.decoded_picture = None;
            let mut packet = CuvidSourceDataPacket {
                flags: CUVID_PKT_ENDOFPICTURE,
                payload_size: u32::try_from(frame.len())
                    .map_err(|_| Error::new(ErrorKind::ResourceLimit, "VP9 frame is too large"))?,
                payload: frame.as_ptr(),
                timestamp: 0,
            };
            let result =
                unsafe { (self.runtime.api.cuvid_parse_video_data)(self.parser, &mut packet) };
            self.callback_state.discard_displays = false;
            if let Some(message) = self.callback_state.error.take() {
                return Err(codec(message));
            }
            self.runtime
                .api
                .check(result, "NVDEC could not parse VP9 data")?;
            let picture_index = self
                .callback_state
                .decoded_picture
                .take()
                .ok_or_else(|| codec("NVDEC decoded no picture for a VP9 frame"))?;
            for (index, slot) in slots.iter_mut().enumerate() {
                if info.refresh_frame_flags & (1 << index) != 0 {
                    *slot = Some(picture_index);
                }
            }
        }
        Ok(())
    }

    fn parse(&mut self, packet: &mut CuvidSourceDataPacket) -> Result<()> {
        let result = unsafe { (self.runtime.api.cuvid_parse_video_data)(self.parser, packet) };
        if let Some(message) = self.callback_state.error.take() {
            return Err(codec(message));
        }
        self.runtime.api.check(
            result,
            &format!("NVDEC could not parse {} data", self.bitstream.name()),
        )
    }

    fn take_frames(&mut self) -> Result<Vec<DecodedVideoFrame>> {
        let raw_frames = std::mem::take(&mut self.callback_state.frames);
        // Each displayed VP9 picture, read back or not, is the frame of the oldest sample still
        // waiting for one, so it takes that sample's shape as it takes its identity.
        let mut shapes = Vec::new();
        if let Bitstream::Vp9 { shown, .. } = &mut self.bitstream {
            for raw in &raw_frames {
                let shape = shown
                    .pop_front()
                    .ok_or_else(|| codec("NVDEC displayed a VP9 frame no sample showed"))?;
                if raw.is_some() {
                    shapes.push(shape);
                }
            }
        }
        let mut colors = Vec::new();
        if let Bitstream::Av1(Av1Decode {
            colors: submitted, ..
        }) = &mut self.bitstream
        {
            for raw in &raw_frames {
                let color = submitted
                    .pop_front()
                    .ok_or_else(|| codec("NVDEC displayed an AV1 frame no sample showed"))?;
                if raw.is_some() {
                    colors.push(color);
                }
            }
        }
        let mut shapes = shapes.into_iter();
        let mut colors = colors.into_iter();
        let wanted = claim_identities(raw_frames, &mut self.presentation_indexes)?;
        wanted
            .into_iter()
            .map(|(presentation_index, raw)| {
                let frame = match &self.bitstream {
                    Bitstream::H264 {
                        format, convert, ..
                    } if !format.is_8bit_420() => convert(
                        biplanar_to_picture(
                            &raw.data,
                            raw.pitch,
                            raw.surface_height,
                            self.configuration.coded_dimensions,
                            *format,
                        )?,
                        &self.configuration,
                        &self.limits,
                    )?,
                    Bitstream::H264 { .. } | Bitstream::Hevc(_) => {
                        nv12_to_rgba(raw, &self.configuration, &self.limits)?
                    }
                    Bitstream::Vp8 { convert } => convert(
                        nv12_to_planar(
                            &raw.data,
                            raw.pitch,
                            raw.surface_height,
                            self.configuration.coded_dimensions,
                        )?,
                        &self.configuration,
                        &self.limits,
                    )?,
                    Bitstream::Vp9 { .. } => {
                        let shape = shapes.next().expect("one shape per read-back frame");
                        let dimensions = vp9_dimensions(shape, &self.limits)?;
                        let planes = if shape.bit_depth > 8 {
                            p016_to_planar(
                                &raw.data,
                                raw.pitch,
                                raw.surface_height,
                                dimensions,
                                shape.bit_depth,
                            )?
                        } else {
                            nv12_to_planar(&raw.data, raw.pitch, raw.surface_height, dimensions)?
                        };
                        vp9_frame(planes, shape, &self.limits)?
                    }
                    Bitstream::Av1(Av1Decode { convert, .. }) => {
                        let color = colors.next().expect("one color per read-back frame");
                        let dimensions = self.configuration.coded_dimensions;
                        let planes = if color.bit_depth > 8 {
                            p016_to_planar(
                                &raw.data,
                                raw.pitch,
                                raw.surface_height,
                                dimensions,
                                color.bit_depth,
                            )?
                        } else {
                            nv12_to_planar(&raw.data, raw.pitch, raw.surface_height, dimensions)?
                        };
                        let picture = Av1Picture {
                            width: dimensions.width as usize,
                            height: dimensions.height as usize,
                            planes,
                            color,
                        };
                        convert(picture, &self.configuration, &self.limits)?
                    }
                };
                Ok(DecodedVideoFrame {
                    presentation_index,
                    frame,
                })
            })
            .collect()
    }

    fn destroy_parser_and_decoder(&mut self) {
        if !self.parser.is_null() {
            unsafe { (self.runtime.api.cuvid_destroy_video_parser)(self.parser) };
            self.parser = ptr::null_mut();
        }
        if !self.callback_state.decoder.is_null() {
            unsafe { (self.runtime.api.cuvid_destroy_decoder)(self.callback_state.decoder) };
            self.callback_state.decoder = ptr::null_mut();
        }
    }
}

impl WorkerCore for NvDecoderCore {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        if matches!(self.bitstream, Bitstream::Vp9 { .. }) {
            self.submit_vp9(sample)?;
            check_canceled(cancellation)?;
            return self.take_frames();
        }
        let (data, displayed) = match &mut self.bitstream {
            Bitstream::H264 { source, .. } => (
                source.h264_sample(sample, self.limits.max_allocation_bytes)?,
                true,
            ),
            Bitstream::Hevc(source) => (
                source.hevc_sample(sample, self.limits.max_allocation_bytes)?,
                true,
            ),
            Bitstream::Vp8 { .. } => (
                vp8_sample(sample, self.limits.max_allocation_bytes)?.to_vec(),
                vp8_frame_is_shown(&sample.data),
            ),
            Bitstream::Av1(Av1Decode { stream, colors, .. }) => {
                let (data, color) = stream.prepare(&sample.data)?;
                let data = data.into_owned();
                colors.push_back(color);
                (data, true)
            }
            Bitstream::Vp9 { .. } => unreachable!("VP9 samples are submitted above"),
        };
        let timestamp = self.next_timestamp;
        self.next_timestamp = self
            .next_timestamp
            .checked_add(1)
            .ok_or_else(|| codec("NVDEC timestamp identity overflow"))?;
        // A hidden VP8 frame is decoded but never displayed, so it must not leave an identity
        // behind for the next displayed picture to claim.
        if displayed {
            self.presentation_indexes
                .push(Reverse(sample.presentation_index));
        }
        let mut packet = CuvidSourceDataPacket {
            flags: CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE,
            payload_size: u32::try_from(data.len()).map_err(|_| {
                Error::new(
                    ErrorKind::ResourceLimit,
                    format!("{} sample is too large", self.bitstream.name()),
                )
            })?,
            payload: data.as_ptr(),
            timestamp,
        };
        self.parse(&mut packet)?;
        check_canceled(cancellation)?;
        self.take_frames()
    }

    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        let mut packet = CuvidSourceDataPacket {
            flags: CUVID_PKT_ENDOFSTREAM,
            ..CuvidSourceDataPacket::zeroed()
        };
        self.parse(&mut packet)?;
        check_canceled(cancellation)?;
        self.take_frames()
    }

    fn set_output_wanted(&mut self, wanted: bool) {
        self.callback_state.output_wanted = wanted;
    }

    fn reset(&mut self) -> Result<()> {
        self.destroy_parser_and_decoder();
        self.callback_state.frames.clear();
        self.callback_state.error = None;
        self.parser = create_parser(&self.runtime.api, &mut self.callback_state)?;
        self.presentation_indexes.clear();
        self.next_timestamp = 1;
        if let Bitstream::Vp9 {
            inspector,
            shown,
            slots,
            ..
        } = &mut self.bitstream
        {
            inspector.reset();
            shown.clear();
            *slots = [None; 8];
        }
        if let Bitstream::Av1(Av1Decode { stream, colors, .. }) = &mut self.bitstream {
            stream.reset();
            colors.clear();
        }
        Ok(())
    }
}

impl Drop for NvDecoderCore {
    fn drop(&mut self) {
        self.destroy_parser_and_decoder();
    }
}

struct NvRuntime {
    api: NvApi,
    context: *mut c_void,
}

impl NvRuntime {
    fn start() -> Result<Self> {
        let api = NvApi::load()?;
        api.check(unsafe { (api.cu_init)(0) }, "could not initialize CUDA")?;
        let mut device = 0;
        api.check(
            unsafe { (api.cu_device_get)(&mut device, 0) },
            "could not select CUDA device",
        )?;
        let mut context = ptr::null_mut();
        api.check(
            unsafe { (api.cu_ctx_create)(&mut context, 0, device) },
            "could not create CUDA context",
        )?;
        Ok(Self { api, context })
    }

    fn require_codec(
        &self,
        codec_type: u32,
        dimensions: VideoDimensions,
        bit_depth: u8,
        chroma_format: u32,
    ) -> Result<()> {
        let name = match (codec_type, bit_depth) {
            (CUDA_VIDEO_CODEC_H264, 8) if chroma_format == CUDA_VIDEO_CHROMA_420 => {
                "H.264".to_owned()
            }
            (CUDA_VIDEO_CODEC_H264, _) => format!(
                "H.264 {bit_depth}-bit {}",
                if chroma_format == CUDA_VIDEO_CHROMA_422 {
                    "4:2:2"
                } else {
                    "4:2:0"
                }
            ),
            (CUDA_VIDEO_CODEC_VP8, _) => "VP8".to_owned(),
            (CUDA_VIDEO_CODEC_VP9, 8) => "VP9 profile 0".to_owned(),
            (CUDA_VIDEO_CODEC_VP9, _) => format!("VP9 profile 2 {bit_depth}-bit"),
            (CUDA_VIDEO_CODEC_AV1, _) => format!("AV1 Main {bit_depth}-bit"),
            _ => "HEVC Main".to_owned(),
        };
        let mut caps = CuvidDecodeCaps {
            codec_type,
            chroma_format,
            bit_depth_minus8: u32::from(bit_depth - 8),
            ..CuvidDecodeCaps::zeroed()
        };
        self.api.check(
            unsafe { (self.api.cuvid_get_decoder_caps)(&mut caps) },
            &format!("could not query NVDEC {name} capabilities"),
        )?;
        let macroblocks =
            u64::from(dimensions.width.div_ceil(16)) * u64::from(dimensions.height.div_ceil(16));
        // Drivers older than the mask report it as zero; the decoder's creation is then what
        // finds out whether the surface format is supported.
        let output_format = output_format_for(bit_depth, chroma_format);
        let format_unsupported =
            caps.output_format_mask != 0 && caps.output_format_mask & (1 << output_format) == 0;
        let width_fits = (u32::from(caps.min_width)..=caps.max_width).contains(&dimensions.width);
        let height_fits =
            (u32::from(caps.min_height)..=caps.max_height).contains(&dimensions.height);
        let size_fits = width_fits && height_fits && macroblocks <= u64::from(caps.max_mb_count);
        if caps.is_supported == 0 || format_unsupported || !size_fits {
            return Err(unsupported(format!(
                "NVIDIA adapter does not support this {name} configuration"
            )));
        }
        Ok(())
    }
}

impl Drop for NvRuntime {
    fn drop(&mut self) {
        if !self.context.is_null() {
            unsafe { (self.api.cu_ctx_destroy)(self.context) };
        }
    }
}

struct NvApi {
    _cuda: Library,
    _cuvid: Library,
    cu_init: CuInit,
    cu_device_get: CuDeviceGet,
    cu_ctx_create: CuCtxCreate,
    cu_ctx_destroy: CuCtxDestroy,
    cu_memcpy_dtoh: CuMemcpyDtoH,
    cu_get_error_name: CuGetErrorName,
    cuvid_get_decoder_caps: CuvidGetDecoderCaps,
    cuvid_create_decoder: CuvidCreateDecoder,
    cuvid_destroy_decoder: CuvidDestroyDecoder,
    cuvid_decode_picture: CuvidDecodePicture,
    cuvid_map_video_frame: CuvidMapVideoFrame,
    cuvid_unmap_video_frame: CuvidUnmapVideoFrame,
    cuvid_create_video_parser: CuvidCreateVideoParser,
    cuvid_parse_video_data: CuvidParseVideoData,
    cuvid_destroy_video_parser: CuvidDestroyVideoParser,
}

impl NvApi {
    fn load() -> Result<Self> {
        let cuda = unsafe { Library::new(CUDA_DRIVER_LIBRARY) }
            .map_err(|error| unsupported(format!("NVIDIA CUDA driver is unavailable: {error}")))?;
        let cuvid = unsafe { Library::new(NVDEC_DRIVER_LIBRARY) }
            .map_err(|error| unsupported(format!("NVIDIA NVDEC driver is unavailable: {error}")))?;
        unsafe {
            Ok(Self {
                cu_init: load_symbol(&cuda, b"cuInit\0")?,
                cu_device_get: load_symbol(&cuda, b"cuDeviceGet\0")?,
                cu_ctx_create: load_symbol(&cuda, b"cuCtxCreate_v2\0")?,
                cu_ctx_destroy: load_symbol(&cuda, b"cuCtxDestroy_v2\0")?,
                cu_memcpy_dtoh: load_symbol(&cuda, b"cuMemcpyDtoH_v2\0")?,
                cu_get_error_name: load_symbol(&cuda, b"cuGetErrorName\0")?,
                cuvid_get_decoder_caps: load_symbol(&cuvid, b"cuvidGetDecoderCaps\0")?,
                cuvid_create_decoder: load_symbol(&cuvid, b"cuvidCreateDecoder\0")?,
                cuvid_destroy_decoder: load_symbol(&cuvid, b"cuvidDestroyDecoder\0")?,
                cuvid_decode_picture: load_symbol(&cuvid, b"cuvidDecodePicture\0")?,
                cuvid_map_video_frame: load_symbol(&cuvid, b"cuvidMapVideoFrame64\0")?,
                cuvid_unmap_video_frame: load_symbol(&cuvid, b"cuvidUnmapVideoFrame64\0")?,
                cuvid_create_video_parser: load_symbol(&cuvid, b"cuvidCreateVideoParser\0")?,
                cuvid_parse_video_data: load_symbol(&cuvid, b"cuvidParseVideoData\0")?,
                cuvid_destroy_video_parser: load_symbol(&cuvid, b"cuvidDestroyVideoParser\0")?,
                _cuda: cuda,
                _cuvid: cuvid,
            })
        }
    }

    fn check(&self, result: i32, context: &str) -> Result<()> {
        if result == CUDA_SUCCESS {
            return Ok(());
        }
        let mut name = ptr::null();
        let named = unsafe { (self.cu_get_error_name)(result, &mut name) } == CUDA_SUCCESS
            && !name.is_null();
        let detail = if named {
            unsafe { std::ffi::CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        } else {
            format!("CUDA error {result}")
        };
        Err(codec(format!("{context}: {detail}")))
    }
}

unsafe fn load_symbol<T: Copy>(library: &Library, symbol: &[u8]) -> Result<T> {
    unsafe { library.get::<T>(symbol) }
        .map(|value| *value)
        .map_err(|error| unsupported(format!("NVIDIA driver symbol is unavailable: {error}")))
}

#[derive(Clone, Copy)]
struct CallbackApi {
    cu_memcpy_dtoh: CuMemcpyDtoH,
    cuvid_create_decoder: CuvidCreateDecoder,
    cuvid_decode_picture: CuvidDecodePicture,
    cuvid_map_video_frame: CuvidMapVideoFrame,
    cuvid_unmap_video_frame: CuvidUnmapVideoFrame,
}

impl CallbackApi {
    fn from_api(api: &NvApi) -> Self {
        Self {
            cu_memcpy_dtoh: api.cu_memcpy_dtoh,
            cuvid_create_decoder: api.cuvid_create_decoder,
            cuvid_decode_picture: api.cuvid_decode_picture,
            cuvid_map_video_frame: api.cuvid_map_video_frame,
            cuvid_unmap_video_frame: api.cuvid_unmap_video_frame,
        }
    }
}

struct CallbackState {
    api: CallbackApi,
    decoder: *mut c_void,
    codec_type: u32,
    codec_name: &'static str,
    /// The sample bit depth the sequence must have and the decoder is created for: 8, or 10
    /// or 12 for VP9 profile 2, whose pictures are output to P016 surfaces.
    bit_depth: u8,
    /// The `cudaVideoChromaFormat` the sequence must have and the decoder is created for: 4:2:0,
    /// or 4:2:2 for H.264 High 4:2:2, whose pictures are output to NV16 or P216 surfaces.
    chroma_format: u32,
    /// Whether the decoder outputs the whole coded surface, to be cropped to `dimensions` on
    /// readback, rather than a picture already scaled to them.
    crop_on_readback: bool,
    /// The height of the output surface, whose chroma plane starts that many rows down.
    surface_height: u32,
    dimensions: VideoDimensions,
    max_allocation_bytes: u64,
    /// Whether the pictures arriving at the display callback are wanted as frames. A suppressed
    /// picture is still decoded, and still reaches the callback; what it skips is the readback.
    output_wanted: bool,
    /// Whether pictures arriving at the display callback are dropped without a trace, as a
    /// shown VP9 frame that is not the last of its chunk is.
    discard_displays: bool,
    /// The decode surface of the last picture the decode callback decoded.
    decoded_picture: Option<c_int>,
    /// One entry per displayed picture, in display order. A suppressed picture leaves `None`,
    /// which `take_frames` needs in order to consume that picture's presentation identity: the
    /// identities are popped one per displayed picture, so dropping an entry outright would
    /// hand every later frame the index of the one before it.
    frames: Vec<Option<RawNv12Frame>>,
    error: Option<String>,
}

/// A read-back NV12 surface, or a P016 one for a VP9 profile 2 decoder; `pitch` is in bytes.
struct RawNv12Frame {
    pitch: usize,
    /// Rows from the start of the luma plane to the start of the interleaved chroma plane.
    surface_height: usize,
    data: Vec<u8>,
}

/// The surface format a decoder outputs `bit_depth`-bit pictures of `chroma_format` to: NV12 or
/// NV16, or above 8 bits P016 or P216, which hold each sample at the top of a 16-bit word.
fn output_format_for(bit_depth: u8, chroma_format: u32) -> u32 {
    match (bit_depth > 8, chroma_format == CUDA_VIDEO_CHROMA_422) {
        (false, false) => CUDA_VIDEO_SURFACE_NV12,
        (true, false) => CUDA_VIDEO_SURFACE_P016,
        (false, true) => CUDA_VIDEO_SURFACE_NV16,
        (true, true) => CUDA_VIDEO_SURFACE_P216,
    }
}

fn create_parser(api: &NvApi, state: &mut Box<CallbackState>) -> Result<*mut c_void> {
    let mut parser = ptr::null_mut();
    // VP8 and VP9 never reorder, so a frame is displayed by the packet that codes it.
    let max_display_delay = if matches!(
        state.codec_type,
        CUDA_VIDEO_CODEC_H264 | CUDA_VIDEO_CODEC_HEVC
    ) {
        4
    } else {
        0
    };
    let mut params = CuvidParserParams {
        codec_type: state.codec_type,
        max_num_decode_surfaces: 20,
        clock_rate: 10_000_000,
        max_display_delay,
        user_data: (&mut **state as *mut CallbackState).cast(),
        sequence_callback: Some(sequence_callback),
        decode_callback: Some(decode_callback),
        display_callback: Some(display_callback),
        ..CuvidParserParams::zeroed()
    };
    api.check(
        unsafe { (api.cuvid_create_video_parser)(&mut parser, &mut params) },
        &format!("could not create NVDEC {} parser", state.codec_name),
    )?;
    if parser.is_null() {
        return Err(codec(format!(
            "NVDEC {} parser was not returned",
            state.codec_name
        )));
    }
    Ok(parser)
}

unsafe extern "system" fn sequence_callback(
    user: *mut c_void,
    format: *mut CuVideoFormat,
) -> c_int {
    let state = unsafe { &mut *user.cast::<CallbackState>() };
    let result = (|| {
        let format = unsafe { format.as_ref() }.ok_or("NVDEC sequence format was null")?;
        if format.codec != state.codec_type
            || format.chroma_format != state.chroma_format
            || format.bit_depth_luma_minus8 != state.bit_depth - 8
            || format.bit_depth_chroma_minus8 != state.bit_depth - 8
        {
            return Err(format!(
                "NVDEC sequence is not {}-bit {} {}",
                state.bit_depth,
                state.codec_name,
                if state.chroma_format == CUDA_VIDEO_CHROMA_422 {
                    "4:2:2"
                } else {
                    "4:2:0"
                }
            ));
        }
        let display_width = format.display_area.right - format.display_area.left;
        let display_height = format.display_area.bottom - format.display_area.top;
        let (width, height) = (state.dimensions.width, state.dimensions.height);
        let matches = if state.codec_type == CUDA_VIDEO_CODEC_AV1 {
            // The AV1 parser's display area is the render size, which a stream may signal apart
            // from the frame size the software decoder outputs; the coded surface holds the
            // frame, which is what is cropped.
            format.coded_width >= width && format.coded_height >= height
        } else if state.crop_on_readback {
            // The VP8 parser rounds an odd display size down to even, but the coded surface it
            // decodes still holds every row and column of the frame, which is what is cropped.
            let display_matches =
                |display: i32, size: u32| display == size as i32 || display == (size & !1) as i32;
            let coded_covers = format.coded_width >= width && format.coded_height >= height;
            display_matches(display_width, width)
                && display_matches(display_height, height)
                && coded_covers
        } else {
            display_width == width as i32 && display_height == height as i32
        };
        if !matches {
            return Err(
                "NVDEC sequence dimensions differ from the decoder configuration".to_owned(),
            );
        }
        if !state.decoder.is_null() {
            return Ok(());
        }
        let (target_width, target_height) = if state.crop_on_readback {
            (format.coded_width, format.coded_height)
        } else {
            (state.dimensions.width, state.dimensions.height)
        };
        let display_area = if state.crop_on_readback {
            CuvidRect {
                left: 0,
                top: 0,
                right: i16::try_from(format.coded_width).map_err(|_| "coded width overflows")?,
                bottom: i16::try_from(format.coded_height).map_err(|_| "coded height overflows")?,
            }
        } else {
            CuvidRect {
                left: i16::try_from(format.display_area.left)
                    .map_err(|_| "display left overflows")?,
                top: i16::try_from(format.display_area.top).map_err(|_| "display top overflows")?,
                right: i16::try_from(format.display_area.right)
                    .map_err(|_| "display right overflows")?,
                bottom: i16::try_from(format.display_area.bottom)
                    .map_err(|_| "display bottom overflows")?,
            }
        };
        let mut info = CuvidDecodeCreateInfo {
            width: format.coded_width,
            height: format.coded_height,
            num_decode_surfaces: 20,
            codec_type: state.codec_type,
            chroma_format: state.chroma_format,
            creation_flags: CUDA_VIDEO_CREATE_PREFER_CUVID,
            bit_depth_minus8: u32::from(state.bit_depth - 8),
            max_width: format.coded_width,
            max_height: format.coded_height,
            display_area,
            output_format: output_format_for(state.bit_depth, state.chroma_format),
            deinterlace_mode: CUDA_VIDEO_DEINTERLACE_WEAVE,
            target_width,
            target_height,
            num_output_surfaces: 2,
            target_rect: CuvidRect {
                left: 0,
                top: 0,
                right: i16::try_from(target_width).map_err(|_| "target width overflows")?,
                bottom: i16::try_from(target_height).map_err(|_| "target height overflows")?,
            },
            ..CuvidDecodeCreateInfo::zeroed()
        };
        let result = unsafe { (state.api.cuvid_create_decoder)(&mut state.decoder, &mut info) };
        if result != CUDA_SUCCESS || state.decoder.is_null() {
            return Err(format!(
                "NVDEC could not create {} decoder: CUDA error {result}",
                state.codec_name
            ));
        }
        state.surface_height = target_height;
        Ok(())
    })();
    match result {
        Ok(()) => 1,
        Err(message) => {
            state.error = Some(message.to_string());
            0
        }
    }
}

unsafe extern "system" fn decode_callback(user: *mut c_void, picture: *mut c_void) -> c_int {
    let state = unsafe { &mut *user.cast::<CallbackState>() };
    if state.decoder.is_null() || picture.is_null() {
        state.error = Some("NVDEC decode callback received invalid state".into());
        return 0;
    }
    // `CUVIDPICPARAMS` opens with `PicWidthInMbs`, `FrameHeightInMbs` and `CurrPicIdx`.
    state.decoded_picture = Some(unsafe { *picture.cast::<c_int>().add(2) });
    let result = unsafe { (state.api.cuvid_decode_picture)(state.decoder, picture) };
    if result == CUDA_SUCCESS {
        1
    } else {
        state.error = Some(format!(
            "NVDEC could not decode {} picture: CUDA error {result}",
            state.codec_name
        ));
        0
    }
}

unsafe extern "system" fn display_callback(
    user: *mut c_void,
    display: *mut CuvidParserDispInfo,
) -> c_int {
    let state = unsafe { &mut *user.cast::<CallbackState>() };
    let result = (|| {
        let display = unsafe { display.as_ref() }.ok_or("NVDEC display info was null")?;
        if state.decoder.is_null() {
            return Err("NVDEC display callback has no decoder".to_owned());
        }
        if state.discard_displays {
            return Ok(());
        }
        let processing = CuvidProcParams {
            progressive_frame: display.progressive_frame,
            second_field: 0,
            top_field_first: display.top_field_first,
            unpaired_field: i32::from(display.repeat_first_field < 0),
            ..CuvidProcParams::zeroed()
        };
        read_back(state, display.picture_index, processing)
    })();
    match result {
        Ok(()) => 1,
        Err(message) => {
            state.error = Some(message.to_string());
            0
        }
    }
}

/// Reads the decoded picture on surface `picture_index` back as a displayed frame.
fn read_back(
    state: &mut CallbackState,
    picture_index: c_int,
    mut processing: CuvidProcParams,
) -> std::result::Result<(), String> {
    // The picture was decoded and remains a reference for the frames after it; skipping the
    // map/copy-back/convert below is the whole saving. The placeholder still records that a
    // picture was displayed, which is what keeps the presentation identities aligned.
    if !state.output_wanted {
        state.frames.push(None);
        return Ok(());
    }
    let mut device_pointer = 0_u64;
    let mut pitch = 0_u32;
    // NVDEC's surface-copy phase is the whole map/`cuMemcpyDtoH`/unmap
    // sequence: on a discrete GPU this is the PCIe transfer, and it is the
    // half of readback the color conversion below cannot account for.
    let surface_copy = readback::Timer::start();
    let mapped = unsafe {
        (state.api.cuvid_map_video_frame)(
            state.decoder,
            picture_index,
            &mut device_pointer,
            &mut pitch,
            &mut processing,
        )
    };
    if mapped != CUDA_SUCCESS {
        return Err(format!(
            "NVDEC could not map {} frame: CUDA error {mapped}",
            state.codec_name
        ));
    }
    let byte_count = usize::try_from(pitch)
        .ok()
        .and_then(|pitch| pitch.checked_mul(state.surface_height as usize))
        .and_then(|luma| {
            // A 4:2:2 surface's interleaved chroma plane has as many rows as its luma plane.
            luma.checked_add(if state.chroma_format == CUDA_VIDEO_CHROMA_422 {
                luma
            } else {
                luma / 2
            })
        })
        .ok_or_else(|| "NVDEC frame size overflows".to_owned())?;
    if byte_count as u64 > state.max_allocation_bytes {
        unsafe { (state.api.cuvid_unmap_video_frame)(state.decoder, device_pointer) };
        return Err("NVDEC frame exceeds the allocation limit".to_owned());
    }
    let mut data = vec![0_u8; byte_count];
    let copied =
        unsafe { (state.api.cu_memcpy_dtoh)(data.as_mut_ptr().cast(), device_pointer, byte_count) };
    let unmapped = unsafe { (state.api.cuvid_unmap_video_frame)(state.decoder, device_pointer) };
    if copied != CUDA_SUCCESS {
        return Err(format!("NVDEC frame readback failed: CUDA error {copied}"));
    }
    if unmapped != CUDA_SUCCESS {
        return Err(format!("NVDEC frame unmap failed: CUDA error {unmapped}"));
    }
    surface_copy.record(readback::Phase::SurfaceCopy);
    state.frames.push(Some(RawNv12Frame {
        pitch: pitch as usize,
        surface_height: state.surface_height as usize,
        data,
    }));
    Ok(())
}

/// Pairs each displayed picture with the presentation identity it owns, dropping the suppressed
/// ones.
///
/// Identities are popped one per *displayed* picture, not one per delivered frame, because that
/// is the order NVDEC displays them in. A suppressed picture was displayed - the callback saw it
/// and chose not to read it back - so it consumes the identity at the front of the heap just as a
/// converted one does. Dropping the entry instead would shift every later frame onto the identity
/// of the picture before it, which is silent corruption rather than an error: the frames would
/// still be well-formed, just labeled wrong.
fn claim_identities(
    displayed: Vec<Option<RawNv12Frame>>,
    identities: &mut BinaryHeap<Reverse<FrameIndex>>,
) -> Result<Vec<(FrameIndex, RawNv12Frame)>> {
    let mut wanted = Vec::new();
    for picture in displayed {
        let Some(Reverse(presentation_index)) = identities.pop() else {
            return Err(codec("NVDEC produced a frame without a submitted identity"));
        };
        if let Some(raw) = picture {
            wanted.push((presentation_index, raw));
        }
    }
    Ok(wanted)
}

fn nv12_to_rgba(
    raw: RawNv12Frame,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<VideoFrame> {
    let width = configuration.coded_dimensions.width as usize;
    let height = configuration.coded_dimensions.height as usize;
    if raw.pitch < width {
        return Err(codec("NVDEC output pitch is smaller than the frame width"));
    }
    let required = raw
        .pitch
        .checked_mul(height)
        .and_then(|luma| luma.checked_add(luma / 2))
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "NVDEC output size overflows"))?;
    if raw.data.len() < required {
        return Err(codec("NVDEC output buffer is truncated"));
    }
    let stride = width
        .checked_mul(4)
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "NVDEC RGBA stride overflows"))?;
    let length = stride
        .checked_mul(height)
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "NVDEC RGBA allocation overflows"))?;
    if length as u64 > limits.max_allocation_bytes {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "NVDEC RGBA output exceeds the allocation limit",
        ));
    }
    let color_convert = readback::Timer::start();
    let mut rgba = vec![0_u8; length];
    for y in 0..height {
        let luma = &raw.data[y * raw.pitch..y * raw.pitch + width];
        let chroma_start = (height + y / 2) * raw.pitch;
        let chroma = &raw.data[chroma_start..chroma_start + width];
        nv12_row_to_rgba(luma, chroma, width, &mut rgba[y * stride..]);
    }
    color_convert.record(readback::Phase::ColorConvert);
    readback::count_frame();
    VideoFrame::new(
        configuration.coded_dimensions,
        PixelFormat::Rgba8,
        configuration.color_range,
        vec![Plane { data: rgba, stride }],
        limits,
    )
}

fn check_canceled(cancellation: &CancellationToken) -> Result<()> {
    if cancellation.is_canceled() {
        Err(Error::new(ErrorKind::Canceled, "codec operation canceled"))
    } else {
        Ok(())
    }
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

#[repr(C)]
struct CuvidDecodeCaps {
    codec_type: u32,
    chroma_format: u32,
    bit_depth_minus8: u32,
    reserved1: [u32; 3],
    is_supported: u8,
    num_nvdecs: u8,
    /// One bit per `cudaVideoSurfaceFormat` the decoder can output.
    output_format_mask: u16,
    max_width: u32,
    max_height: u32,
    max_mb_count: u32,
    min_width: u16,
    min_height: u16,
    reserved3: [u32; 11],
}

impl CuvidDecodeCaps {
    fn zeroed() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuvidRect {
    left: i16,
    top: i16,
    right: i16,
    bottom: i16,
}

#[repr(C)]
struct CuvidDecodeCreateInfo {
    width: u32,
    height: u32,
    num_decode_surfaces: u32,
    codec_type: u32,
    chroma_format: u32,
    creation_flags: u32,
    bit_depth_minus8: u32,
    intra_decode_only: u32,
    max_width: u32,
    max_height: u32,
    reserved1: u32,
    display_area: CuvidRect,
    output_format: u32,
    deinterlace_mode: u32,
    target_width: u32,
    target_height: u32,
    num_output_surfaces: u32,
    video_context_lock: *mut c_void,
    target_rect: CuvidRect,
    reserved2: [u32; 5],
}

impl CuvidDecodeCreateInfo {
    fn zeroed() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
struct CuVideoFormat {
    codec: u32,
    frame_rate_numerator: u32,
    frame_rate_denominator: u32,
    progressive_sequence: u8,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    reserved1: u8,
    coded_width: u32,
    coded_height: u32,
    display_area: CuvidDisplayRect,
    chroma_format: u32,
    bitrate: u32,
    aspect_ratio_x: i32,
    aspect_ratio_y: i32,
    video_signal_description: [u8; 4],
    sequence_header_data_length: u32,
}

#[repr(C)]
struct CuvidDisplayRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

type SequenceCallback = Option<unsafe extern "system" fn(*mut c_void, *mut CuVideoFormat) -> c_int>;
type DecodeCallback = Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> c_int>;
type DisplayCallback =
    Option<unsafe extern "system" fn(*mut c_void, *mut CuvidParserDispInfo) -> c_int>;

#[repr(C)]
struct CuvidParserParams {
    codec_type: u32,
    max_num_decode_surfaces: u32,
    clock_rate: u32,
    error_threshold: u32,
    max_display_delay: u32,
    reserved1: [u32; 5],
    user_data: *mut c_void,
    sequence_callback: SequenceCallback,
    decode_callback: DecodeCallback,
    display_callback: DisplayCallback,
    reserved2: [*mut c_void; 7],
    extended_video_info: *mut c_void,
}

impl CuvidParserParams {
    fn zeroed() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
struct CuvidSourceDataPacket {
    flags: u32,
    payload_size: u32,
    payload: *const u8,
    timestamp: i64,
}

impl CuvidSourceDataPacket {
    fn zeroed() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
struct CuvidParserDispInfo {
    picture_index: c_int,
    progressive_frame: c_int,
    top_field_first: c_int,
    repeat_first_field: c_int,
    timestamp: i64,
}

#[repr(C)]
struct CuvidProcParams {
    progressive_frame: c_int,
    second_field: c_int,
    top_field_first: c_int,
    unpaired_field: c_int,
    reserved_flags: u32,
    reserved_zero: u32,
    raw_input_device_pointer: u64,
    raw_input_pitch: u32,
    raw_input_format: u32,
    raw_output_device_pointer: u64,
    raw_output_pitch: u32,
    reserved1: u32,
    output_stream: *mut c_void,
    reserved: [u32; 46],
    reserved2: [*mut c_void; 2],
}

impl CuvidProcParams {
    fn zeroed() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identities(indexes: &[u64]) -> BinaryHeap<Reverse<FrameIndex>> {
        indexes.iter().map(|&i| Reverse(FrameIndex(i))).collect()
    }

    fn picture(byte: u8) -> RawNv12Frame {
        RawNv12Frame {
            pitch: 2,
            surface_height: 2,
            data: vec![byte; 6],
        }
    }

    /// The hazard the suppressed path introduces: a picture that was displayed but not read back
    /// still owns an identity, so the frames after it must keep their own rather than sliding
    /// onto the identity of the picture before them.
    #[test]
    fn a_suppressed_picture_consumes_its_own_identity() {
        let mut heap = identities(&[0, 1, 2, 3]);
        let displayed = vec![Some(picture(10)), None, None, Some(picture(40))];

        let wanted = claim_identities(displayed, &mut heap).unwrap();

        let pairs = wanted
            .iter()
            .map(|(index, raw)| (index.0, raw.data[0]))
            .collect::<Vec<_>>();
        assert_eq!(
            pairs,
            vec![(0, 10), (3, 40)],
            "the frames after a suppressed picture must keep their own identities"
        );
        assert!(
            heap.is_empty(),
            "every displayed picture claims an identity"
        );
    }

    #[test]
    fn every_picture_wanted_pairs_in_display_order() {
        let mut heap = identities(&[0, 1, 2]);
        let displayed = vec![Some(picture(1)), Some(picture(2)), Some(picture(3))];

        let wanted = claim_identities(displayed, &mut heap).unwrap();

        assert_eq!(
            wanted
                .iter()
                .map(|(index, raw)| (index.0, raw.data[0]))
                .collect::<Vec<_>>(),
            vec![(0, 1), (1, 2), (2, 3)]
        );
    }

    /// A whole walk suppressed: nothing is delivered, and the identities are still all consumed,
    /// so the next request starts from an empty heap rather than a stale one.
    #[test]
    fn a_fully_suppressed_walk_delivers_nothing_and_leaves_no_identities() {
        let mut heap = identities(&[0, 1, 2]);

        let wanted = claim_identities(vec![None, None, None], &mut heap).unwrap();

        assert!(wanted.is_empty());
        assert!(heap.is_empty());
    }

    #[test]
    fn a_picture_without_a_submitted_identity_is_an_error() {
        let mut heap = identities(&[0]);

        let error = claim_identities(vec![Some(picture(1)), Some(picture(2))], &mut heap);

        assert!(error.is_err());
    }
}
