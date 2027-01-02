//! macOS VideoToolbox HEVC and H.264 backend.
//!
//! Both codecs are handed over as the length-prefixed access units MP4 stores, under a format
//! description built from the configuration record's parameter sets; everything after that -
//! the session, its asynchronous submission, the NV12 readback and conversion - is shared.
//!
//! H.264 High 10 and High 4:2:2 streams decode here only where this Mac creates a hardware
//! session for their format, read back from 10-bit or 4:2:2 biplanar pixel buffers and converted
//! by the pure-Rust decoder's own conversion.

use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use apple_cf::cf::{AsCFType, CFData, CFDictionary, CFNumber, CFString, CFType};
use apple_cf::cm::{CMBlockBuffer, CMFormatDescription, CMSampleBuffer};
use apple_cf::raw;
use videotoolbox::{Codec as VtCodec, DecompressionSession};

use super::engine::hvcc::HvccRecord;
use super::h264::{H264Converter, H264Format, RowReader};
use super::nv12::nv12_row_to_rgba;
use super::readback;
use crate::{
    AvcConfigurationRecord, CancellationToken, DecodedVideoFrame, EncodedVideoSample, Error,
    ErrorKind, FrameIndex, Limits, PixelFormat, Plane, Result, VideoDecoder, VideoDecoderConfig,
    VideoDimensions, VideoFrame,
};

type OutputQueue = Arc<Mutex<Vec<Result<DecodedVideoFrame>>>>;

/// Whether the pictures being decoded are wanted, shared with the decompression callback that
/// would otherwise convert each one to RGBA.
type OutputWanted = Arc<AtomicBool>;

#[doc(hidden)]
pub fn is_available(_dimensions: VideoDimensions) -> bool {
    DecompressionSession::is_hardware_decode_supported(VtCodec::HEVC)
}

#[doc(hidden)]
pub fn create(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    record: &HvccRecord,
) -> Result<Box<dyn VideoDecoder>> {
    if !is_available(configuration.coded_dimensions) {
        return Err(unsupported(
            "VideoToolbox does not advertise hardware HEVC decoding",
        ));
    }
    let format = create_format_description(record)?;
    VideoToolboxDecoder::new(
        configuration.clone(),
        *limits,
        format,
        "HEVC",
        Readback::Nv12Rgba,
    )
    .map(|decoder| Box::new(decoder) as Box<dyn VideoDecoder>)
}

/// VideoToolbox's codec type for Dolby Vision over HEVC (`kCMVideoCodecType_DolbyVisionHEVC`).
const CODEC_TYPE_DOLBY_VISION_HEVC: videotoolbox::ffi::CMVideoCodecType =
    u32::from_be_bytes(*b"dvh1");

/// Whether this Mac advertises a hardware Dolby Vision HEVC decoder.
#[doc(hidden)]
pub fn is_dolby_vision_available(_dimensions: VideoDimensions) -> bool {
    unsafe { videotoolbox::ffi::VTIsHardwareDecodeSupported(CODEC_TYPE_DOLBY_VISION_HEVC) != 0 }
}

/// Creates a VideoToolbox Dolby Vision HEVC decoder: a `dvh1` format description carrying the
/// track's `hvcC` record and its Dolby Vision configuration record (`dolby_vision_record`, the
/// payload of a box of type `dolby_vision_box`) as sample description extensions, so that
/// VideoToolbox decodes the stream through its Dolby Vision path. Pictures are read back as
/// 10-bit 4:2:0 and converted as [`crate::dolby_vision::convert_picture`] describes; a Mac
/// without a hardware session for the stream refuses it.
#[doc(hidden)]
pub fn create_dolby_vision(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    record: &HvccRecord,
    dolby_vision_box: [u8; 4],
    dolby_vision_record: &[u8],
) -> Result<Box<dyn VideoDecoder>> {
    crate::dolby_vision::takes(configuration, record)?;
    if !is_dolby_vision_available(configuration.coded_dimensions) {
        return Err(unsupported(
            "VideoToolbox does not advertise hardware Dolby Vision HEVC decoding",
        ));
    }
    let hvcc = zvidlib_core::avc_config::configuration_record_payload(
        &configuration.configuration,
        "hvcC",
        "HEVC",
    )?;
    let format = create_dolby_vision_format_description(
        configuration.coded_dimensions,
        hvcc,
        dolby_vision_box,
        dolby_vision_record,
    )?;
    VideoToolboxDecoder::new(
        configuration.clone(),
        *limits,
        format,
        "Dolby Vision HEVC",
        Readback::H264 {
            format: crate::dolby_vision::FORMAT,
            convert: crate::dolby_vision::convert_picture,
        },
    )
    .map(|decoder| Box::new(decoder) as Box<dyn VideoDecoder>)
}

/// Whether this Mac advertises a hardware H.264 decoder.
#[doc(hidden)]
pub fn is_h264_available(_dimensions: VideoDimensions) -> bool {
    DecompressionSession::is_hardware_decode_supported(VtCodec::H264)
}

/// Whether this Mac decodes the stream `record` describes in hardware, for `configuration`.
///
/// VideoToolbox advertises H.264 as one codec, so for a High 10 or High 4:2:2 format the only way
/// to find out is to create a session for it: one VideoToolbox would decode in software does not
/// count.
#[doc(hidden)]
pub fn is_h264_format_available(
    configuration: &VideoDecoderConfig,
    record: &AvcConfigurationRecord,
) -> bool {
    let Some(format) = H264Format::of(record) else {
        return false;
    };
    if !is_h264_available(configuration.coded_dimensions) {
        return false;
    }
    if format.is_8bit_420() {
        return true;
    }
    let Ok(description) = create_h264_format_description(record) else {
        return false;
    };
    create_session(
        &description,
        configuration,
        Limits::default(),
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(AtomicBool::new(false)),
        "H.264",
        Readback::H264 {
            format,
            convert: |_, _, _| Err(codec("a probe session returns no pictures")),
        },
    )
    .is_ok()
}

/// Creates a VideoToolbox H.264 decoder configured from `record`'s parameter sets.
///
/// 8-bit 4:2:0 pictures are read back as NV12 and converted to RGBA here. High 10 and High 4:2:2
/// pictures are read back from the matching biplanar format and converted by `convert`, the
/// pure-Rust decoder's own conversion; a Mac without a hardware decoder for that format refuses
/// the stream rather than decoding it in software.
#[doc(hidden)]
pub fn create_h264(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    record: &AvcConfigurationRecord,
    convert: H264Converter,
) -> Result<Box<dyn VideoDecoder>> {
    if !is_h264_available(configuration.coded_dimensions) {
        return Err(unsupported(
            "VideoToolbox does not advertise hardware H.264 decoding",
        ));
    }
    let readback = match H264Format::of(record) {
        Some(format) if format.is_8bit_420() => Readback::Nv12Rgba,
        Some(format) => Readback::H264 { format, convert },
        None => {
            return Err(unsupported(
                "VideoToolbox decodes only 8- and 10-bit 4:2:0 and 4:2:2 H.264",
            ));
        }
    };
    let format = create_h264_format_description(record)?;
    VideoToolboxDecoder::new(configuration.clone(), *limits, format, "H.264", readback)
        .map(|decoder| Box::new(decoder) as Box<dyn VideoDecoder>)
}

/// How a session's pictures are read back and converted.
#[derive(Clone, Copy)]
enum Readback {
    /// 8-bit 4:2:0, read back as NV12 and converted to RGBA here.
    Nv12Rgba,
    /// An H.264 High 10 or High 4:2:2 format, read back from its biplanar pixel format and
    /// converted by `convert`.
    H264 {
        format: H264Format,
        convert: H264Converter,
    },
}

impl Readback {
    /// The CoreVideo pixel format the session decodes into: biplanar, of the format's bit depth
    /// and chroma, and of the configured range so VideoToolbox returns the samples unchanged.
    fn pixel_format(self, configuration: &VideoDecoderConfig) -> u32 {
        let Self::H264 { format, .. } = self else {
            return raw::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        };
        let full = configuration.color_range == crate::ColorRange::Full;
        match (format.bit_depth > 8, format.chroma_format_idc == 2, full) {
            (false, false, false) => raw::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            (false, false, true) => raw::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            (false, true, false) => raw::kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange,
            (false, true, true) => raw::kCVPixelFormatType_422YpCbCr8BiPlanarFullRange,
            (true, false, false) => raw::kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
            (true, false, true) => raw::kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
            (true, true, false) => raw::kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
            (true, true, true) => raw::kCVPixelFormatType_422YpCbCr10BiPlanarFullRange,
        }
    }
}

struct VideoToolboxDecoder {
    configuration: VideoDecoderConfig,
    /// The codec's name, for messages.
    name: &'static str,
    limits: Limits,
    format: CMFormatDescription,
    readback: Readback,
    output: OutputQueue,
    output_wanted: OutputWanted,
    session: Option<DecompressionSession>,
    /// Whether samples have been handed to the session that nothing has waited for yet.
    ///
    /// A reference-only sample is submitted and not waited on, so the session decodes it while
    /// the caller is already building the next one. Anything that needs the session quiet again -
    /// a picture that is actually wanted, a drain, a reset - waits once for the whole backlog
    /// rather than once per sample.
    pending_async: bool,
}

impl VideoToolboxDecoder {
    fn new(
        configuration: VideoDecoderConfig,
        limits: Limits,
        format: CMFormatDescription,
        name: &'static str,
        readback: Readback,
    ) -> Result<Self> {
        let output = Arc::new(Mutex::new(Vec::new()));
        let output_wanted = Arc::new(AtomicBool::new(true));
        let session = create_session(
            &format,
            &configuration,
            limits,
            Arc::clone(&output),
            Arc::clone(&output_wanted),
            name,
            readback,
        )?;
        Ok(Self {
            configuration,
            name,
            limits,
            format,
            readback,
            output,
            output_wanted,
            session: Some(session),
            pending_async: false,
        })
    }

    fn session(&self) -> Result<&DecompressionSession> {
        self.session
            .as_ref()
            .ok_or_else(|| codec("VideoToolbox decoder session is not initialized"))
    }

    fn take_output(&self) -> Result<Vec<DecodedVideoFrame>> {
        let mut queue = self
            .output
            .lock()
            .map_err(|_| codec("VideoToolbox output queue is unavailable"))?;
        std::mem::take(&mut *queue).into_iter().collect()
    }

    /// Waits out every sample handed to the session that nothing has waited for yet.
    fn wait_for_pending(&mut self) -> Result<()> {
        if !self.pending_async {
            return Ok(());
        }
        self.pending_async = false;
        self.session()?.wait_for_async_frames().map_err(|error| {
            codec(format!(
                "VideoToolbox did not finish {} input: {error}",
                self.name
            ))
        })
    }

    fn clear_output(&self) -> Result<()> {
        self.output
            .lock()
            .map_err(|_| codec("VideoToolbox output queue is unavailable"))?
            .clear();
        Ok(())
    }
}

impl VideoDecoder for VideoToolboxDecoder {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        if sample.data.len() as u64 > self.limits.max_allocation_bytes {
            return Err(limit(format!(
                "{} access unit exceeds the allocation limit",
                self.name
            )));
        }
        let sample_buffer = create_sample_buffer(sample, &self.format, self.name)?;
        // `kVTDecodeFrame_DoNotOutputFrame` is VideoToolbox's own name for this: the sample is
        // decoded, and stays a reference for the frames after it, but no picture comes back and
        // the callback has nothing to lock or convert.
        //
        // `kVTDecodeFrame_EnableAsynchronousDecompression` is the permission to return before the
        // picture is ready. Without it the session is entitled to decode synchronously, and the
        // wait below made it do so on every sample regardless: a submit / block round trip per
        // frame, which is the whole of a long walk when none of those pictures is wanted.
        let wanted = self.output_wanted.load(Ordering::Acquire);
        let mut flags = videotoolbox::ffi::kVTDecodeFrame_EnableAsynchronousDecompression;
        if !wanted {
            flags |= videotoolbox::ffi::kVTDecodeFrame_DoNotOutputFrame;
        }
        self.session()?
            .decode_with_options(&sample_buffer, flags, None)
            .map_err(|error| {
                codec(format!(
                    "VideoToolbox rejected {} input: {error}",
                    self.name
                ))
            })?;
        self.pending_async = true;
        // A picture nobody will look at is worth nothing until the one that was asked for
        // arrives, so a suppressed sample returns to the caller with the session still working.
        // A wanted one has to be waited for - it is the frame the caller is asking about - and
        // that wait covers every suppressed sample still in flight behind it.
        if !wanted {
            return Ok(Vec::new());
        }
        self.wait_for_pending()?;
        check_canceled(cancellation)?;
        self.take_output()
    }

    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        self.session()?.finish_delayed_frames().map_err(|error| {
            codec(format!(
                "VideoToolbox could not drain {} output: {error}",
                self.name
            ))
        })?;
        self.pending_async = true;
        self.wait_for_pending()?;
        check_canceled(cancellation)?;
        self.take_output()
    }

    fn reset(&mut self) -> Result<()> {
        // Tearing a session down under frames it has not finished is undefined; the backlog a
        // suppressed walk leaves behind has to be waited out first, even though every picture in
        // it is about to be discarded.
        self.wait_for_pending()?;
        self.session.take();
        self.clear_output()?;
        self.session = Some(create_session(
            &self.format,
            &self.configuration,
            self.limits,
            Arc::clone(&self.output),
            Arc::clone(&self.output_wanted),
            self.name,
            self.readback,
        )?);
        Ok(())
    }

    fn set_output_wanted(&mut self, wanted: bool) {
        // The callback reads this flag, and a suppressed sample still in flight would read the
        // new value rather than the one it was submitted under - a picture the reader has already
        // written off, or worse a callback with no image buffer taken down the conversion path.
        // Turning output back on therefore waits the backlog out first, so every frame in flight
        // is one submitted under the flag it is about to be judged by. Turning it off needs no
        // barrier: the frames behind it were wanted and are already queued.
        if wanted && !self.output_wanted.load(Ordering::Acquire) {
            // Nothing here can report a failure, and a wait that fails leaves the session in the
            // state the next `submit` will fail on anyway.
            let _ = self.wait_for_pending();
        }
        self.output_wanted.store(wanted, Ordering::Release);
    }
}

impl Drop for VideoToolboxDecoder {
    fn drop(&mut self) {
        // Same rule as `reset`: the session must not be torn down under frames it has not
        // finished, and a walk that was canceled part-way leaves exactly that.
        let _ = self.wait_for_pending();
    }
}

fn create_session(
    format: &CMFormatDescription,
    configuration: &VideoDecoderConfig,
    limits: Limits,
    output: OutputQueue,
    output_wanted: OutputWanted,
    name: &'static str,
    readback: Readback,
) -> Result<DecompressionSession> {
    let pixel_format = CFNumber::from_u64(u64::from(readback.pixel_format(configuration)));
    let pixel_format_key = unsafe {
        CFType::from_raw_retained(raw::kCVPixelBufferPixelFormatTypeKey.cast_mut().cast())
    }
    .ok_or_else(|| codec("CoreVideo pixel-format key is unavailable"))?;
    let attributes = CFDictionary::from_pairs(&[(
        &pixel_format_key as &dyn AsCFType,
        &pixel_format as &dyn AsCFType,
    )]);
    let callback_configuration = configuration.clone();
    let session = DecompressionSession::new_with_image_buffer_attributes(
        format,
        Some(&attributes),
        move |decoded| {
            // A frame decoded with `kVTDecodeFrame_DoNotOutputFrame` still reaches the callback,
            // with no image buffer to convert. Dropping it here is the whole saving.
            if !output_wanted.load(Ordering::Acquire) {
                return;
            }
            let result = match readback {
                Readback::Nv12Rgba => {
                    decoded_frame(decoded, &callback_configuration, &limits, name)
                }
                Readback::H264 { format, convert } => {
                    decoded_h264_frame(decoded, &callback_configuration, &limits, format, convert)
                }
            };
            if let Ok(mut queue) = output.lock() {
                queue.push(result);
            }
        },
    )
    .map_err(|error| {
        unsupported(format!(
            "could not create VideoToolbox {name} decoder: {error}"
        ))
    })?;

    let using_hardware = unsafe {
        session.copy_property(
            videotoolbox::ffi::kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
        )
    }
    .map_err(|error| {
        codec(format!(
            "could not inspect VideoToolbox {name} decoder: {error}"
        ))
    })?
    .is_some_and(|value| {
        value.as_ptr().cast_const() == unsafe { videotoolbox::ffi::kCFBooleanTrue }.cast()
    });
    if !using_hardware {
        return Err(unsupported(
            "VideoToolbox created a software decoder instead of a hardware decoder",
        ));
    }
    Ok(session)
}

fn create_format_description(record: &HvccRecord) -> Result<CMFormatDescription> {
    let parameter_sets: Vec<Vec<u8>> = record
        .nal_units
        .iter()
        .filter(|unit| matches!(unit.header.nal_unit_type, 32..=34))
        .map(coded_nal)
        .collect();
    if !(32..=34).all(|kind| {
        record
            .nal_units
            .iter()
            .any(|unit| unit.header.nal_unit_type == kind)
    }) {
        return Err(codec(
            "VideoToolbox HEVC configuration requires VPS, SPS, and PPS parameter sets",
        ));
    }
    let pointers: Vec<*const u8> = parameter_sets.iter().map(|set| set.as_ptr()).collect();
    let sizes: Vec<usize> = parameter_sets.iter().map(Vec::len).collect();
    let mut format: raw::CMFormatDescriptionRef = ptr::null_mut();
    let status = unsafe {
        raw::CMVideoFormatDescriptionCreateFromHEVCParameterSets(
            raw::kCFAllocatorDefault,
            parameter_sets.len(),
            pointers.as_ptr(),
            sizes.as_ptr(),
            i32::try_from(record.length_size)
                .map_err(|_| codec("HEVC NAL length size overflows"))?,
            ptr::null(),
            &mut format,
        )
    };
    if status != 0 || format.is_null() {
        return Err(unsupported(format!(
            "VideoToolbox rejected the HEVC format description (OSStatus {status})"
        )));
    }
    CMFormatDescription::from_raw(format.cast_mut().cast())
        .ok_or_else(|| codec("VideoToolbox did not return an HEVC format description"))
}

/// The `dvh1` format description of a Dolby Vision HEVC stream: its `hvcC` record and its
/// Dolby Vision configuration record, each without its box header, as the sample description
/// extension atoms an MP4 `dvh1` sample entry would carry.
fn create_dolby_vision_format_description(
    dimensions: VideoDimensions,
    hvcc: &[u8],
    dolby_vision_box: [u8; 4],
    dolby_vision_record: &[u8],
) -> Result<CMFormatDescription> {
    let hvcc_name = CFString::new("hvcC");
    let hvcc_atom = CFData::from_bytes(hvcc);
    let dolby_vision_name = CFString::new(
        std::str::from_utf8(&dolby_vision_box)
            .map_err(|_| codec("Dolby Vision configuration box type is not ASCII"))?,
    );
    let dolby_vision_atom = CFData::from_bytes(dolby_vision_record);
    let atoms = CFDictionary::from_pairs(&[
        (&hvcc_name as &dyn AsCFType, &hvcc_atom as &dyn AsCFType),
        (
            &dolby_vision_name as &dyn AsCFType,
            &dolby_vision_atom as &dyn AsCFType,
        ),
    ]);
    let atoms_key = unsafe {
        CFType::from_raw_retained(
            raw::kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms
                .cast_mut()
                .cast(),
        )
    }
    .ok_or_else(|| codec("CoreMedia sample description extension key is unavailable"))?;
    let extensions =
        CFDictionary::from_pairs(&[(&atoms_key as &dyn AsCFType, &atoms as &dyn AsCFType)]);
    let mut format: raw::CMVideoFormatDescriptionRef = ptr::null_mut();
    let status = unsafe {
        raw::CMVideoFormatDescriptionCreate(
            raw::kCFAllocatorDefault,
            CODEC_TYPE_DOLBY_VISION_HEVC,
            i32::try_from(dimensions.width).map_err(|_| limit("Dolby Vision width overflows"))?,
            i32::try_from(dimensions.height)
                .map_err(|_| limit("Dolby Vision height overflows"))?,
            extensions.as_ptr().cast_const().cast(),
            &mut format,
        )
    };
    if status != 0 || format.is_null() {
        return Err(unsupported(format!(
            "VideoToolbox rejected the Dolby Vision HEVC format description (OSStatus {status})"
        )));
    }
    CMFormatDescription::from_raw(format.cast_mut().cast())
        .ok_or_else(|| codec("VideoToolbox did not return a Dolby Vision HEVC format description"))
}

/// The format description for an H.264 stream: its sequence and picture parameter sets, and the
/// length of each sample's NAL unit size prefix.
fn create_h264_format_description(record: &AvcConfigurationRecord) -> Result<CMFormatDescription> {
    let parameter_sets: Vec<&[u8]> = record
        .sequence_parameter_sets
        .iter()
        .chain(&record.picture_parameter_sets)
        .map(Vec::as_slice)
        .collect();
    let pointers: Vec<*const u8> = parameter_sets.iter().map(|set| set.as_ptr()).collect();
    let sizes: Vec<usize> = parameter_sets.iter().map(|set| set.len()).collect();
    let mut format: raw::CMFormatDescriptionRef = ptr::null_mut();
    let status = unsafe {
        raw::CMVideoFormatDescriptionCreateFromH264ParameterSets(
            raw::kCFAllocatorDefault,
            parameter_sets.len(),
            pointers.as_ptr(),
            sizes.as_ptr(),
            i32::try_from(record.length_size)
                .map_err(|_| codec("H.264 NAL length size overflows"))?,
            &mut format,
        )
    };
    if status != 0 || format.is_null() {
        return Err(unsupported(format!(
            "VideoToolbox rejected the H.264 format description (OSStatus {status})"
        )));
    }
    CMFormatDescription::from_raw(format.cast_mut().cast())
        .ok_or_else(|| codec("VideoToolbox did not return an H.264 format description"))
}

fn create_sample_buffer(
    sample: &EncodedVideoSample,
    format: &CMFormatDescription,
    name: &str,
) -> Result<CMSampleBuffer> {
    let presentation = i64::try_from(sample.presentation_index.0).map_err(|_| {
        limit(format!(
            "{name} presentation index exceeds VideoToolbox timestamp range"
        ))
    })?;
    let block = CMBlockBuffer::create(&sample.data).ok_or_else(|| {
        codec(format!(
            "could not allocate a CoreMedia {name} block buffer"
        ))
    })?;
    let valid_time = |value| raw::CMTime {
        value,
        timescale: 1,
        flags: raw::kCMTimeFlags_Valid,
        epoch: 0,
    };
    let timing = raw::CMSampleTimingInfo {
        duration: valid_time(1),
        presentationTimeStamp: valid_time(presentation),
        decodeTimeStamp: raw::CMTime {
            value: 0,
            timescale: 0,
            flags: 0,
            epoch: 0,
        },
    };
    let sample_size = sample.data.len();
    let mut sample_buffer: raw::CMSampleBufferRef = ptr::null_mut();
    let status = unsafe {
        raw::CMSampleBufferCreateReady(
            raw::kCFAllocatorDefault,
            block.as_ptr().cast(),
            format.as_ptr().cast(),
            1,
            1,
            &timing,
            1,
            &sample_size,
            &mut sample_buffer,
        )
    };
    if status != 0 || sample_buffer.is_null() {
        return Err(codec(format!(
            "could not create a CoreMedia {name} sample (OSStatus {status})"
        )));
    }
    CMSampleBuffer::from_raw(sample_buffer.cast())
        .ok_or_else(|| codec(format!("CoreMedia did not return a {name} sample buffer")))
}

fn decoded_frame(
    decoded: videotoolbox::DecodedFrame,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    name: &str,
) -> Result<DecodedVideoFrame> {
    if decoded.status != 0 {
        return Err(codec(format!(
            "VideoToolbox {name} decode failed with OSStatus {}",
            decoded.status
        )));
    }
    let buffer = decoded.image_buffer.ok_or_else(|| {
        codec(format!(
            "VideoToolbox completed {name} decode without an image"
        ))
    })?;
    let (presentation, timescale) = decoded.presentation_time;
    if presentation < 0 || timescale != 1 {
        return Err(codec(format!(
            "VideoToolbox returned an unexpected {name} timestamp"
        )));
    }
    if buffer.pixel_format() != raw::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
        return Err(codec(format!(
            "VideoToolbox returned unexpected pixel format 0x{:08x}",
            buffer.pixel_format()
        )));
    }
    let width = configuration.coded_dimensions.width as usize;
    let height = configuration.coded_dimensions.height as usize;
    if buffer.width() != width || buffer.height() != height {
        return Err(codec(format!(
            "VideoToolbox returned unexpected {name} dimensions"
        )));
    }
    if buffer.plane_count() != 2 {
        return Err(codec("VideoToolbox NV12 output does not have two planes"));
    }
    let stride = width
        .checked_mul(4)
        .ok_or_else(|| limit("VideoToolbox RGBA stride overflows"))?;
    let length = stride
        .checked_mul(height)
        .ok_or_else(|| limit("VideoToolbox RGBA allocation overflows"))?;
    if length as u64 > limits.max_allocation_bytes {
        return Err(limit(
            "VideoToolbox RGBA output exceeds the allocation limit",
        ));
    }
    // The surface-copy phase for VideoToolbox is the base-address lock: the
    // decoded `CVPixelBuffer` is already in memory the CPU can address on a
    // unified-memory host, so this is a lock rather than a transfer, and the
    // seam is what says so rather than assuming it.
    let surface_copy = readback::Timer::start();
    let guard = buffer
        .lock_read_only()
        .map_err(|status| codec(format!("could not lock VideoToolbox output ({status})")))?;
    surface_copy.record(readback::Phase::SurfaceCopy);
    let color_convert = readback::Timer::start();
    let mut rgba = vec![0_u8; length];
    for y in 0..height {
        let luma = guard
            .plane_row(0, y)
            .ok_or_else(|| codec("VideoToolbox luma row is unavailable"))?;
        let chroma = guard
            .plane_row(1, y / 2)
            .ok_or_else(|| codec("VideoToolbox chroma row is unavailable"))?;
        if luma.len() < width || chroma.len() < width {
            return Err(codec("VideoToolbox NV12 row is shorter than expected"));
        }
        nv12_row_to_rgba(luma, chroma, width, &mut rgba[y * stride..]);
    }
    color_convert.record(readback::Phase::ColorConvert);
    readback::count_frame();
    Ok(DecodedVideoFrame {
        presentation_index: FrameIndex(presentation as u64),
        frame: VideoFrame::new(
            configuration.coded_dimensions,
            PixelFormat::Rgba8,
            configuration.color_range,
            vec![Plane { data: rgba, stride }],
            limits,
        )?,
    })
}

/// Reads back a High 10 or High 4:2:2 picture from its biplanar pixel buffer, cropped to the
/// configured dimensions, and converts it with `convert`.
fn decoded_h264_frame(
    decoded: videotoolbox::DecodedFrame,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    format: H264Format,
    convert: H264Converter,
) -> Result<DecodedVideoFrame> {
    if decoded.status != 0 {
        return Err(codec(format!(
            "VideoToolbox H.264 decode failed with OSStatus {}",
            decoded.status
        )));
    }
    let buffer = decoded
        .image_buffer
        .ok_or_else(|| codec("VideoToolbox completed H.264 decode without an image"))?;
    let (presentation, timescale) = decoded.presentation_time;
    if presentation < 0 || timescale != 1 {
        return Err(codec("VideoToolbox returned an unexpected H.264 timestamp"));
    }
    let expected = Readback::H264 { format, convert }.pixel_format(configuration);
    if buffer.pixel_format() != expected || buffer.plane_count() != 2 {
        return Err(codec(format!(
            "VideoToolbox returned pixel format 0x{:08x} for {} H.264, not 0x{expected:08x}",
            buffer.pixel_format(),
            format.name()
        )));
    }
    let width = configuration.coded_dimensions.width as usize;
    let height = configuration.coded_dimensions.height as usize;
    // The buffer may be the coded size, a whole number of macroblocks, with the frame at its
    // top left; anything smaller is not the configured frame.
    if buffer.width() < width || buffer.height() < height {
        return Err(codec("VideoToolbox returned unexpected H.264 dimensions"));
    }
    let chroma_height = format.chroma_height(height);
    let bytes = width
        .checked_mul(height)
        .and_then(|luma| luma.checked_add(2 * width.div_ceil(2) * chroma_height))
        .and_then(|samples| samples.checked_mul(format.bytes_per_sample()))
        .ok_or_else(|| limit("VideoToolbox H.264 picture size overflows"))?;
    if bytes as u64 > limits.max_allocation_bytes {
        return Err(limit(
            "VideoToolbox H.264 picture exceeds the allocation limit",
        ));
    }
    let surface_copy = readback::Timer::start();
    let guard = buffer
        .lock_read_only()
        .map_err(|status| codec(format!("could not lock VideoToolbox output ({status})")))?;
    surface_copy.record(readback::Phase::SurfaceCopy);
    let color_convert = readback::Timer::start();
    let mut rows = RowReader::new(format, width, height);
    for y in 0..height {
        let row = guard
            .plane_row(0, y)
            .filter(|row| row.len() >= rows.luma_bytes())
            .ok_or_else(|| codec("VideoToolbox luma row is unavailable"))?;
        rows.luma_row(row);
    }
    for y in 0..chroma_height {
        let row = guard
            .plane_row(1, y)
            .filter(|row| row.len() >= rows.chroma_bytes())
            .ok_or_else(|| codec("VideoToolbox chroma row is unavailable"))?;
        rows.chroma_row(row);
    }
    drop(guard);
    let frame = convert(rows.finish(), configuration, limits)?;
    color_convert.record(readback::Phase::ColorConvert);
    readback::count_frame();
    Ok(DecodedVideoFrame {
        presentation_index: FrameIndex(presentation as u64),
        frame,
    })
}

fn coded_nal(unit: &super::engine::nal::NalUnit) -> Vec<u8> {
    let mut output = Vec::with_capacity(unit.escaped.len() + 2);
    output.push((unit.header.nal_unit_type << 1) | (unit.header.nuh_layer_id >> 5));
    output.push(((unit.header.nuh_layer_id & 0x1f) << 3) | (unit.header.temporal_id + 1));
    output.extend_from_slice(&unit.escaped);
    output
}

fn check_canceled(cancellation: &CancellationToken) -> Result<()> {
    if cancellation.is_canceled() {
        Err(Error::new(ErrorKind::Canceled, "codec operation canceled"))
    } else {
        Ok(())
    }
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}

fn limit(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}
