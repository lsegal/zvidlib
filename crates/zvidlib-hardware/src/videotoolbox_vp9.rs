//! macOS VideoToolbox VP9 backend, for profile 0 (8-bit) and 10-bit profile 2.
//!
//! VideoToolbox decodes VP9 through a supplemental decoder that has to be registered before a
//! session can use it, and only on Macs whose media engine decodes VP9. A sample is handed over
//! as the whole chunk, so a superframe's hidden frames are decoded on the way to the frame it
//! shows, and each sample is waited for, since every VP9 sample shows exactly one frame.
//!
//! A session decodes one bit depth, which the track's profile and configuration name: profile 0
//! into NV12 pixel buffers, and 10-bit profile 2 into 10-bit biplanar ones, whose samples are read
//! out as the two-byte little-endian samples of a software picture. CoreVideo has no 12-bit 4:2:0
//! format, so 12-bit profile 2 is left to the software decoder.
//!
//! A `show_existing_frame` chunk decodes nothing, so it is not handed over at all: the backend
//! keeps the picture each reference slot holds, as the slots' frames are output, and shows the
//! named slot's picture again. A hidden frame is never output, so for a slot holding one the
//! chunks since the last key frame, which the backend keeps, are replayed through the software
//! decoder, which gives the same picture since VP9 decoding is exact. Encoders show a hidden
//! frame again rarely, so the replay is rare too.
//!
//! On a virtual Mac, VideoToolbox's VP9 decoder fails a decode with OSStatus -12909 or -19092
//! while another session in the process is decoding, so there every session's creation, decode
//! and teardown take turns (#580). Physical Macs decode in every session at once.

use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard, Once, OnceLock, PoisonError};

use apple_cf::cf::{AsCFType, CFData, CFDictionary, CFNumber, CFString, CFType};
use apple_cf::cm::{CMBlockBuffer, CMFormatDescription, CMSampleBuffer};
use apple_cf::raw;
use videotoolbox::DecompressionSession;

use crate::p016::{append_chroma_row, append_row};
use crate::{
    CancellationToken, DecodedVideoFrame, EncodedVideoSample, Error, ErrorKind, Limits, Result,
    VideoDecoder, VideoDecoderConfig, VideoDimensions, Vp9CodecConfig,
};
use zvidlib_vp9_syntax::{ChunkInspector, DecodedPicture, chunk_frames, configured_bit_depth};

const CODEC_TYPE_VP9: videotoolbox::ffi::CMVideoCodecType = u32::from_be_bytes(*b"vp09");

/// A decoded picture at the size VideoToolbox returned it, as three tightly packed 4:2:0 planes,
/// with two little-endian bytes per sample above 8 bits.
pub(crate) struct RawPicture {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) planes: [Vec<u8>; 3],
}

type OutputQueue = Arc<Mutex<Vec<Result<RawPicture>>>>;

fn register_decoder() {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| unsafe {
        videotoolbox::ffi::VTRegisterSupplementalVideoDecoderIfAvailable(CODEC_TYPE_VP9);
    });
}

unsafe extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        old_length: *mut usize,
        new: *mut c_void,
        new_length: usize,
    ) -> c_int;
}

/// Whether this Mac runs under a hypervisor, as the `macos-latest` GitHub runner does.
fn is_virtual_machine() -> bool {
    static VIRTUAL: OnceLock<bool> = OnceLock::new();
    *VIRTUAL.get_or_init(|| {
        let mut present: c_int = 0;
        let mut length = size_of::<c_int>();
        let status = unsafe {
            sysctlbyname(
                c"kern.hv_vmm_present".as_ptr(),
                (&raw mut present).cast(),
                &mut length,
                ptr::null_mut(),
                0,
            )
        };
        status == 0 && present != 0
    })
}

/// Holds every other VP9 session's VideoToolbox calls off on a virtual Mac, whose VP9 decoder
/// fails a decode while another session decodes; `None` on a physical Mac, which needs no turns.
fn exclusive() -> Option<MutexGuard<'static, ()>> {
    static SESSIONS: Mutex<()> = Mutex::new(());
    is_virtual_machine().then(|| SESSIONS.lock().unwrap_or_else(PoisonError::into_inner))
}

/// Whether this Mac has a hardware VP9 decoder for `bit_depth`-bit 4:2:0 pictures: one that
/// VideoToolbox advertises for 8 bits, and that also creates a 10-bit session for 10 bits.
#[doc(hidden)]
pub fn is_vp9_available(_dimensions: VideoDimensions, bit_depth: u8) -> bool {
    register_decoder();
    if unsafe { videotoolbox::ffi::VTIsHardwareDecodeSupported(CODEC_TYPE_VP9) } == 0 {
        return false;
    }
    match bit_depth {
        8 => true,
        10 => decodes_ten_bit(),
        _ => false,
    }
}

/// Whether VideoToolbox creates a hardware session for 10-bit profile 2, which it does not
/// advertise separately from profile 0. Asked once, with a small session.
fn decodes_ten_bit() -> bool {
    static TEN_BIT: OnceLock<bool> = OnceLock::new();
    *TEN_BIT.get_or_init(|| {
        // A profile 2, level 1, 10-bit 4:2:0 `vpcC` box.
        let configuration = [
            0, 0, 0, 20, b'v', b'p', b'c', b'C', 1, 0, 0, 0, 2, 10, 0xa2, 2, 2, 2, 0, 0,
        ];
        let Ok(format) = create_format_description(&configuration, 64, 64) else {
            return false;
        };
        let output = Arc::new(Mutex::new(Vec::new()));
        let session = create_session(&format, 10, false, Limits::default(), output);
        let created = session.is_ok();
        drop_session(session.ok());
        created
    })
}

/// Decodes the chunks since the last key frame and then `chunk` in software,
/// returning the picture `chunk` outputs. This is how a hidden frame
/// VideoToolbox never output is shown again; the software decoder that does it
/// lives in the VP9 decoder crate, which passes it in.
pub type Replay = fn(&Limits, &[Vec<u8>], &[u8]) -> Result<DecodedPicture>;

#[doc(hidden)]
pub fn create_vp9(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
    replay: Replay,
) -> Result<Box<dyn VideoDecoder>> {
    let bit_depth = configured_bit_depth(configuration.profile, &configuration.configuration)
        .ok_or_else(|| {
            unsupported(
                "VideoToolbox decodes VP9 profile 2 only when the track's configuration names its \
                 bit depth",
            )
        })?;
    if !is_vp9_available(configuration.coded_dimensions, bit_depth) {
        return Err(unsupported(format!(
            "VideoToolbox does not advertise hardware {bit_depth}-bit VP9 decoding"
        )));
    }
    let dimensions = configuration.coded_dimensions;
    let format = create_format_description(
        &configuration.configuration,
        dimensions.width,
        dimensions.height,
    )?;
    let full_range = vp9_record(&configuration.configuration)?.video_full_range;
    let output = Arc::new(Mutex::new(Vec::new()));
    let session = create_session(&format, bit_depth, full_range, *limits, Arc::clone(&output))?;
    Ok(Box::new(Vp9Decoder {
        limits: *limits,
        bit_depth,
        full_range,
        format,
        output,
        session: Some(session),
        inspector: ChunkInspector::default(),
        slots: Default::default(),
        history: Vec::new(),
        replay,
        output_wanted: true,
    }))
}

struct Vp9Decoder {
    limits: Limits,
    /// The bit depth the session decodes, which every frame must have.
    bit_depth: u8,
    /// Whether the track declares full-range samples, which are then asked for in a full-range
    /// pixel buffer so that VideoToolbox does not rescale them.
    full_range: bool,
    format: CMFormatDescription,
    output: OutputQueue,
    session: Option<DecompressionSession>,
    inspector: ChunkInspector,
    /// The picture each reference slot holds, or `None` when it holds a frame that was never
    /// output.
    slots: [Option<Arc<RawPicture>>; 8],
    /// Every chunk decoded since the last key frame, for showing a hidden frame again.
    history: Vec<Vec<u8>>,
    replay: Replay,
    output_wanted: bool,
}

impl Vp9Decoder {
    fn session(&self) -> Result<&DecompressionSession> {
        self.session
            .as_ref()
            .ok_or_else(|| codec("VideoToolbox decoder session is not initialized"))
    }

    /// Decodes a chunk and returns the one picture it outputs.
    fn decode(&mut self, sample: &EncodedVideoSample) -> Result<RawPicture> {
        let sample_buffer = create_sample_buffer(sample, &sample.data, &self.format, "VP9")?;
        let session = self.session()?;
        let _exclusive = exclusive();
        session
            .decode_with_options(&sample_buffer, 0, None)
            .map_err(|error| codec(format!("VideoToolbox rejected VP9 input: {error}")))?;
        session
            .wait_for_async_frames()
            .map_err(|error| codec(format!("VideoToolbox did not finish VP9 input: {error}")))?;
        let outputs = std::mem::take(
            &mut *self
                .output
                .lock()
                .map_err(|_| codec("VideoToolbox output queue is unavailable"))?,
        );
        let mut pictures = outputs.into_iter().collect::<Result<Vec<_>>>()?;
        let picture = pictures
            .pop()
            .ok_or_else(|| codec("VideoToolbox output no picture for a VP9 sample"))?;
        if !pictures.is_empty() {
            return Err(codec(
                "VideoToolbox output several pictures for a VP9 sample",
            ));
        }
        Ok(picture)
    }

    /// Shows a hidden frame again by replaying the chunks since the last key frame through the
    /// software decoder, then `chunk`, the `show_existing_frame` that names it.
    fn replay(&self, chunk: &[u8]) -> Result<RawPicture> {
        let picture = (self.replay)(&self.limits, &self.history, chunk)?;
        Ok(RawPicture {
            width: picture.width,
            height: picture.height,
            planes: picture.planes,
        })
    }
}

impl VideoDecoder for Vp9Decoder {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        if sample.data.len() as u64 > self.limits.max_allocation_bytes {
            return Err(limit("VP9 sample exceeds the allocation limit"));
        }
        if sample.data.is_empty() {
            return Err(malformed("VP9 sample is empty"));
        }
        // Every header is read before anything reaches VideoToolbox, so a sample the software
        // decoder would refuse is refused here too, with the same error.
        let frames = chunk_frames(&sample.data)?;
        let mut infos = Vec::with_capacity(frames.len());
        for frame in &frames {
            let info = self.inspector.inspect_frame(frame)?;
            if !(info.shape.subsampling_x && info.shape.subsampling_y) {
                return Err(unsupported(
                    "VP9 frame is not 4:2:0, which the VideoToolbox decoder does not decode",
                ));
            }
            if info.shape.bit_depth != self.bit_depth {
                return Err(unsupported(format!(
                    "VP9 frame is {}-bit, but the track's configuration and the VideoToolbox \
                     session are {}-bit",
                    info.shape.bit_depth, self.bit_depth
                )));
            }
            infos.push(info);
        }
        let last = *infos.last().expect("a chunk has a frame");
        if !last.shown {
            return Err(malformed("VP9 sample does not show a frame"));
        }
        let picture = match last.existing {
            Some(slot) => {
                if infos.len() > 1 {
                    return Err(unsupported(
                        "VideoToolbox VP9 decoding does not support a superframe that ends by \
                         showing an existing frame",
                    ));
                }
                match self.slots[slot].clone() {
                    Some(picture) => picture,
                    None => {
                        let picture = Arc::new(self.replay(&sample.data)?);
                        self.slots[slot] = Some(Arc::clone(&picture));
                        picture
                    }
                }
            }
            None => {
                let picture = Arc::new(self.decode(sample)?);
                if infos[0].key_frame {
                    self.history.clear();
                }
                self.history.push(sample.data.clone());
                // Only the chunk's last frame is output; the hidden ones before it are not.
                let count = infos.len();
                for (position, info) in infos.iter().enumerate() {
                    let held = (position + 1 == count).then(|| Arc::clone(&picture));
                    for (index, slot) in self.slots.iter_mut().enumerate() {
                        if info.refresh_frame_flags & (1 << index) != 0 {
                            *slot = held.clone();
                        }
                    }
                }
                picture
            }
        };
        check_canceled(cancellation)?;
        if !self.output_wanted {
            return Ok(Vec::new());
        }
        let shape = last.shape;
        if picture.width < shape.width || picture.height < shape.height {
            return Err(codec(
                "VideoToolbox returned a VP9 picture smaller than the frame",
            ));
        }
        let picture = DecodedPicture {
            width: shape.width,
            height: shape.height,
            planes: crop(&picture, shape.width, shape.height, self.bit_depth),
            color_space: shape.color_space,
            full_range: shape.full_range,
            bit_depth: shape.bit_depth,
            subsampling_x: true,
            subsampling_y: true,
        };
        Ok(vec![DecodedVideoFrame {
            presentation_index: sample.presentation_index,
            frame: zvidlib_vp9_syntax::picture_to_rgba(&picture, &self.limits)?,
        }])
    }

    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        // Every sample is waited for as it is submitted; nothing is held back.
        Ok(Vec::new())
    }

    fn reset(&mut self) -> Result<()> {
        drop_session(self.session.take());
        self.output
            .lock()
            .map_err(|_| codec("VideoToolbox output queue is unavailable"))?
            .clear();
        self.inspector.reset();
        self.slots = Default::default();
        self.history.clear();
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
        // Every picture is still read back, because a later `show_existing_frame` may show it
        // again; only the RGBA conversion is skipped.
        self.output_wanted = wanted;
    }
}

impl Drop for Vp9Decoder {
    fn drop(&mut self) {
        drop_session(self.session.take());
    }
}

/// Invalidates a session, in turn with the other sessions on a virtual Mac.
fn drop_session(session: Option<DecompressionSession>) {
    let _exclusive = exclusive();
    drop(session);
}

/// Crops a picture's planes to `width` x `height`.
pub(crate) fn crop(
    picture: &RawPicture,
    width: usize,
    height: usize,
    bit_depth: u8,
) -> [Vec<u8>; 3] {
    let bytes = if bit_depth > 8 { 2 } else { 1 };
    let plane = |index: usize, plane_width: usize, plane_height: usize, stride: usize| {
        picture.planes[index]
            .chunks(stride * bytes)
            .take(plane_height)
            .flat_map(|row| &row[..plane_width * bytes])
            .copied()
            .collect::<Vec<u8>>()
    };
    let chroma_stride = picture.width.div_ceil(2);
    [
        plane(0, width, height, picture.width),
        plane(1, width.div_ceil(2), height.div_ceil(2), chroma_stride),
        plane(2, width.div_ceil(2), height.div_ceil(2), chroma_stride),
    ]
}

/// The biplanar 4:2:0 pixel format a session decodes `bit_depth`-bit pictures into.
pub(crate) fn pixel_format_for(bit_depth: u8, full_range: bool) -> u32 {
    match (bit_depth > 8, full_range) {
        (false, false) => raw::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        (false, true) => raw::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        (true, false) => raw::kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
        (true, true) => raw::kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
    }
}

fn create_session(
    format: &CMFormatDescription,
    bit_depth: u8,
    full_range: bool,
    limits: Limits,
    output: OutputQueue,
) -> Result<DecompressionSession> {
    let _exclusive = exclusive();
    create_decompression_session(format, bit_depth, full_range, limits, output, "VP9")
}

/// A VideoToolbox session that decodes `format` in hardware into `output`, or an error when
/// VideoToolbox would only decode it in software. `codec` names the codec in errors.
pub(crate) fn create_decompression_session(
    format: &CMFormatDescription,
    bit_depth: u8,
    full_range: bool,
    limits: Limits,
    output: OutputQueue,
    codec_name: &'static str,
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
            let result = read_picture(decoded, bit_depth, &limits, codec_name);
            if let Ok(mut queue) = output.lock() {
                queue.push(result);
            }
        },
    )
    .map_err(|error| {
        unsupported(format!(
            "could not create VideoToolbox {codec_name} decoder: {error}"
        ))
    })?;

    let using_hardware = unsafe {
        session.copy_property(
            videotoolbox::ffi::kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
        )
    }
    .map_err(|error| {
        codec(format!(
            "could not inspect VideoToolbox {codec_name} decoder: {error}"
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

/// The `vpcC` sample description extension VideoToolbox needs: the track's own box without its
/// size and type, or one built from its WebM `CodecPrivate`, which describes a profile 0, 8-bit
/// 4:2:0 stream when the track has none.
fn vpcc_atom(configuration: &[u8]) -> Result<Vec<u8>> {
    if configuration.len() >= 8 && &configuration[4..8] == b"vpcC" {
        return Ok(configuration[8..].to_vec());
    }
    let record = vp9_record(configuration)?;
    Ok(vec![
        1,
        0,
        0,
        0,
        record.profile,
        record.level,
        (record.bit_depth << 4) | (record.chroma_subsampling << 1),
        record.color_primaries,
        record.transfer_characteristics,
        record.matrix_coefficients,
        0,
        0,
    ])
}

fn vp9_record(configuration: &[u8]) -> Result<Vp9CodecConfig> {
    Vp9CodecConfig::parse(configuration)
        .map_err(|error| malformed(format!("invalid VP9 configuration: {error}")))
}

fn create_format_description(
    configuration: &[u8],
    width: u32,
    height: u32,
) -> Result<CMFormatDescription> {
    let atom_name = CFString::new("vpcC");
    let atom = CFData::from_bytes(vpcc_atom(configuration)?);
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
    let mut format: raw::CMVideoFormatDescriptionRef = ptr::null_mut();
    let status = unsafe {
        raw::CMVideoFormatDescriptionCreate(
            raw::kCFAllocatorDefault,
            CODEC_TYPE_VP9,
            i32::try_from(width).map_err(|_| limit("VP9 width overflows"))?,
            i32::try_from(height).map_err(|_| limit("VP9 height overflows"))?,
            extensions.as_ptr().cast_const().cast(),
            &mut format,
        )
    };
    if status != 0 || format.is_null() {
        return Err(unsupported(format!(
            "VideoToolbox rejected the VP9 format description (OSStatus {status})"
        )));
    }
    CMFormatDescription::from_raw(format.cast_mut().cast())
        .ok_or_else(|| codec("VideoToolbox did not return a VP9 format description"))
}

pub(crate) fn create_sample_buffer(
    sample: &EncodedVideoSample,
    data: &[u8],
    format: &CMFormatDescription,
    name: &str,
) -> Result<CMSampleBuffer> {
    let presentation = i64::try_from(sample.presentation_index.0).map_err(|_| {
        limit(format!(
            "{name} presentation index exceeds VideoToolbox timestamp range"
        ))
    })?;
    let block = CMBlockBuffer::create(data).ok_or_else(|| {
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
    let sample_size = data.len();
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

/// Copies a decoded NV12, or for `bit_depth` 10 a 10-bit biplanar, picture out of its pixel
/// buffer as three 4:2:0 planes.
pub(crate) fn read_picture(
    decoded: videotoolbox::DecodedFrame,
    bit_depth: u8,
    limits: &Limits,
    name: &str,
) -> Result<RawPicture> {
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
    if buffer.pixel_format() != pixel_format_for(bit_depth, false)
        && buffer.pixel_format() != pixel_format_for(bit_depth, true)
    {
        return Err(codec(format!(
            "VideoToolbox returned unexpected pixel format 0x{:08x}",
            buffer.pixel_format()
        )));
    }
    if buffer.plane_count() != 2 {
        return Err(codec("VideoToolbox 4:2:0 output does not have two planes"));
    }
    let bytes_per_sample = if bit_depth > 8 { 2 } else { 1 };
    let width = buffer.width();
    let height = buffer.height();
    let chroma_width = width.div_ceil(2);
    let chroma_height = height.div_ceil(2);
    let bytes = width
        .checked_mul(height)
        .and_then(|luma| luma.checked_add(2 * chroma_width * chroma_height))
        .and_then(|samples| samples.checked_mul(bytes_per_sample))
        .ok_or_else(|| limit(format!("VideoToolbox {name} picture size overflows")))?;
    if bytes as u64 > limits.max_allocation_bytes {
        return Err(limit(format!(
            "VideoToolbox {name} picture exceeds the allocation limit"
        )));
    }
    let guard = buffer
        .lock_read_only()
        .map_err(|status| codec(format!("could not lock VideoToolbox output ({status})")))?;
    let mut luma = Vec::with_capacity(width * height * bytes_per_sample);
    for y in 0..height {
        let row = guard
            .plane_row(0, y)
            .filter(|row| row.len() >= width * bytes_per_sample)
            .ok_or_else(|| codec("VideoToolbox luma row is unavailable"))?;
        if bit_depth > 8 {
            append_row(row, width, bit_depth, &mut luma);
        } else {
            luma.extend_from_slice(&row[..width]);
        }
    }
    let mut u = Vec::with_capacity(chroma_width * chroma_height * bytes_per_sample);
    let mut v = Vec::with_capacity(chroma_width * chroma_height * bytes_per_sample);
    for y in 0..chroma_height {
        let row = guard
            .plane_row(1, y)
            .filter(|row| row.len() >= chroma_width * 2 * bytes_per_sample)
            .ok_or_else(|| codec("VideoToolbox chroma row is unavailable"))?;
        if bit_depth > 8 {
            append_chroma_row(row, chroma_width, bit_depth, &mut u, &mut v);
        } else {
            for pair in row[..chroma_width * 2].chunks_exact(2) {
                u.push(pair[0]);
                v.push(pair[1]);
            }
        }
    }
    Ok(RawPicture {
        width,
        height,
        planes: [luma, u, v],
    })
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

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}

fn limit(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}
