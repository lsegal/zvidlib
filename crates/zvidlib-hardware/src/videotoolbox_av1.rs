//! macOS VideoToolbox AV1 backend, for 8- and 10-bit 4:2:0 Main-profile streams on Macs whose
//! media engine decodes AV1 (Apple M3 and later).
//!
//! The format description carries the track's `av1C` record as a sample description extension,
//! and each sample is handed over as the whole temporal unit, which shows exactly one frame, so
//! every sample is waited for and returns one picture. A session decodes one bit depth, which the
//! `av1C` record names: 8-bit streams into NV12 pixel buffers and 10-bit ones into 10-bit
//! biplanar ones, whose samples are read out as the two-byte little-endian samples of a software
//! picture. The pictures are converted by the software decoder's own conversion.

use std::sync::{Arc, Mutex, Once};

use apple_cf::cf::{AsCFType, CFData, CFDictionary, CFNumber, CFString, CFType};
use apple_cf::cm::CMFormatDescription;
use apple_cf::raw;
use videotoolbox::DecompressionSession;

use crate::av1::{Av1Converter, Av1Picture, Av1Stream, configured_bit_depth};
use crate::videotoolbox_vp9::{
    RawPicture, create_sample_buffer, crop, pixel_format_for, read_picture,
};
use crate::{
    CancellationToken, DecodedVideoFrame, EncodedVideoSample, Error, ErrorKind, Limits, Result,
    VideoDecoder, VideoDecoderConfig, VideoDimensions,
};

const CODEC_TYPE_AV1: videotoolbox::ffi::CMVideoCodecType = u32::from_be_bytes(*b"av01");

type OutputQueue = Arc<Mutex<Vec<Result<RawPicture>>>>;

fn register_decoder() {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| unsafe {
        videotoolbox::ffi::VTRegisterSupplementalVideoDecoderIfAvailable(CODEC_TYPE_AV1);
    });
}

/// Whether this Mac advertises a hardware AV1 decoder. VideoToolbox's AV1 decoder decodes both
/// 8- and 10-bit Main-profile streams.
#[doc(hidden)]
pub fn is_av1_available(_dimensions: VideoDimensions, bit_depth: u8) -> bool {
    register_decoder();
    matches!(bit_depth, 8 | 10)
        && unsafe { videotoolbox::ffi::VTIsHardwareDecodeSupported(CODEC_TYPE_AV1) } != 0
}

/// Creates a VideoToolbox AV1 decoder whose pictures are converted by `convert`.
#[doc(hidden)]
pub fn create_av1(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    convert: Av1Converter,
) -> Result<Box<dyn VideoDecoder>> {
    let bit_depth = configured_bit_depth(configuration, limits).ok_or_else(|| {
        unsupported(
            "VideoToolbox decodes AV1 only for an 8- or 10-bit 4:2:0 Main-profile av1C \
             configuration",
        )
    })?;
    if !is_av1_available(configuration.coded_dimensions, bit_depth) {
        return Err(unsupported(
            "VideoToolbox does not advertise hardware AV1 decoding",
        ));
    }
    let stream = Av1Stream::new(configuration, limits)?;
    let dimensions = configuration.coded_dimensions;
    let format = create_format_description(
        &configuration.configuration,
        dimensions.width,
        dimensions.height,
    )?;
    let full_range = stream.configured_full_range();
    let output = Arc::new(Mutex::new(Vec::new()));
    let session = create_session(&format, bit_depth, full_range, *limits, Arc::clone(&output))?;
    Ok(Box::new(Av1Decoder {
        configuration: configuration.clone(),
        limits: *limits,
        bit_depth,
        full_range,
        format,
        output,
        session: Some(session),
        stream,
        convert,
        output_wanted: true,
    }))
}

struct Av1Decoder {
    configuration: VideoDecoderConfig,
    limits: Limits,
    /// The bit depth the session decodes, which every sequence must have.
    bit_depth: u8,
    /// Whether the track's sequence header declares full-range samples, which are then asked
    /// for in a full-range pixel buffer so that VideoToolbox does not rescale them.
    full_range: bool,
    format: CMFormatDescription,
    output: OutputQueue,
    session: Option<DecompressionSession>,
    stream: Av1Stream,
    convert: Av1Converter,
    output_wanted: bool,
}

impl Av1Decoder {
    fn session(&self) -> Result<&DecompressionSession> {
        self.session
            .as_ref()
            .ok_or_else(|| codec("VideoToolbox decoder session is not initialized"))
    }

    /// Decodes a temporal unit and returns the one picture it outputs.
    fn decode(&self, sample: &EncodedVideoSample, data: &[u8]) -> Result<RawPicture> {
        let sample_buffer = create_sample_buffer(sample, data, &self.format, "AV1")?;
        let session = self.session()?;
        session
            .decode_with_options(&sample_buffer, 0, None)
            .map_err(|error| codec(format!("VideoToolbox rejected AV1 input: {error}")))?;
        session
            .wait_for_async_frames()
            .map_err(|error| codec(format!("VideoToolbox did not finish AV1 input: {error}")))?;
        let outputs = std::mem::take(
            &mut *self
                .output
                .lock()
                .map_err(|_| codec("VideoToolbox output queue is unavailable"))?,
        );
        let mut pictures = outputs.into_iter().collect::<Result<Vec<_>>>()?;
        let picture = pictures
            .pop()
            .ok_or_else(|| codec("VideoToolbox output no picture for an AV1 temporal unit"))?;
        if !pictures.is_empty() {
            return Err(codec(
                "VideoToolbox output several pictures for an AV1 temporal unit",
            ));
        }
        Ok(picture)
    }
}

impl VideoDecoder for Av1Decoder {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        // Every sequence header is read before anything reaches VideoToolbox.
        let (data, color) = self.stream.prepare(&sample.data)?;
        let data = data.into_owned();
        let picture = self.decode(sample, &data)?;
        check_canceled(cancellation)?;
        if !self.output_wanted {
            return Ok(Vec::new());
        }
        let width = self.configuration.coded_dimensions.width as usize;
        let height = self.configuration.coded_dimensions.height as usize;
        if picture.width < width || picture.height < height {
            return Err(codec(
                "VideoToolbox returned an AV1 picture smaller than the frame",
            ));
        }
        let picture = Av1Picture {
            width,
            height,
            planes: crop(&picture, width, height, self.bit_depth),
            color,
        };
        Ok(vec![DecodedVideoFrame {
            presentation_index: sample.presentation_index,
            frame: (self.convert)(picture, &self.configuration, &self.limits)?,
        }])
    }

    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        // Every sample is waited for as it is submitted; nothing is held back.
        Ok(Vec::new())
    }

    fn reset(&mut self) -> Result<()> {
        drop(self.session.take());
        self.output
            .lock()
            .map_err(|_| codec("VideoToolbox output queue is unavailable"))?
            .clear();
        self.stream.reset();
        self.session = Some(create_session(
            &self.format,
            self.bit_depth,
            self.full_range,
            self.limits,
            Arc::clone(&self.output),
        )?);
        Ok(())
    }

    fn set_output_wanted(&mut self, wanted: bool) {
        // Every picture is still decoded and waited for; only the conversion is skipped.
        self.output_wanted = wanted;
    }
}

fn create_session(
    format: &CMFormatDescription,
    bit_depth: u8,
    full_range: bool,
    limits: Limits,
    output: OutputQueue,
) -> Result<DecompressionSession> {
    let pixel_format = CFNumber::from_u64(u64::from(pixel_format_for(bit_depth, full_range)));
    let pixel_format_key = unsafe {
        CFType::from_raw_retained(raw::kCVPixelBufferPixelFormatTypeKey.cast_mut().cast())
    }
    .ok_or_else(|| codec("CoreVideo pixel-format key is unavailable"))?;
    let attributes = CFDictionary::from_pairs(&[(
        &pixel_format_key as &dyn AsCFType,
        &pixel_format as &dyn AsCFType,
    )]);
    let session = DecompressionSession::new_with_image_buffer_attributes(
        format,
        Some(&attributes),
        move |decoded| {
            let result = read_picture(decoded, bit_depth, &limits, "AV1");
            if let Ok(mut queue) = output.lock() {
                queue.push(result);
            }
        },
    )
    .map_err(|error| {
        unsupported(format!(
            "could not create VideoToolbox AV1 decoder: {error}"
        ))
    })?;

    let using_hardware = unsafe {
        session.copy_property(
            videotoolbox::ffi::kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
        )
    }
    .map_err(|error| {
        codec(format!(
            "could not inspect VideoToolbox AV1 decoder: {error}"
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

/// The format description of an AV1 track: its `av1C` record, without the box's size and type,
/// as the sample description extension VideoToolbox reads the sequence from.
fn create_format_description(
    configuration: &[u8],
    width: u32,
    height: u32,
) -> Result<CMFormatDescription> {
    let record = av1c_record(configuration)?;
    let atom_name = CFString::new("av1C");
    let atom = CFData::from_bytes(record);
    let atoms = CFDictionary::from_pairs(&[(&atom_name as &dyn AsCFType, &atom as &dyn AsCFType)]);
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
    let mut format: raw::CMVideoFormatDescriptionRef = std::ptr::null_mut();
    let status = unsafe {
        raw::CMVideoFormatDescriptionCreate(
            raw::kCFAllocatorDefault,
            CODEC_TYPE_AV1,
            i32::try_from(width).map_err(|_| limit("AV1 width overflows"))?,
            i32::try_from(height).map_err(|_| limit("AV1 height overflows"))?,
            extensions.as_ptr().cast_const().cast(),
            &mut format,
        )
    };
    if status != 0 || format.is_null() {
        return Err(unsupported(format!(
            "VideoToolbox rejected the AV1 format description (OSStatus {status})"
        )));
    }
    CMFormatDescription::from_raw(format.cast_mut().cast())
        .ok_or_else(|| codec("VideoToolbox did not return an AV1 format description"))
}

/// The record a complete `av1C` box holds after its size and type.
fn av1c_record(configuration: &[u8]) -> Result<&[u8]> {
    let large = configuration.get(..4) == Some(&[0, 0, 0, 1]);
    let start = if large { 16 } else { 8 };
    configuration
        .get(start..)
        .filter(|record| !record.is_empty())
        .ok_or_else(|| Error::new(ErrorKind::MalformedMedia, "av1C record is truncated"))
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
