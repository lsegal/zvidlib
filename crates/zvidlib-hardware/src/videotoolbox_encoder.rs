//! macOS VideoToolbox hardware HEVC Main, Main 10 and Range Extensions, H.264, VP9 profile 0 and
//! AV1 Main encoder.
//!
//! H.264 High 10 and High 4:2:2 are asked for only through profile-level constants looked up at
//! run time, since the SDK headers declare neither: `kVTProfileLevel_H264_High422_AutoLevel` is
//! exported by recent VideoToolbox releases, and a High 10 one by none so far. A Mac without the
//! constant, or whose hardware encoder does not list it, is reported as not encoding the profile.
//!
//! A `VTCompressionSession` that is required to be hardware-backed, in real-time mode, with frame
//! reordering off so decode order is presentation order and every sample's DTS equals its PTS.
//! Frames are copied into BGRA pixel buffers from the session's own pool - a straight row copy for
//! `Bgra8` input and a byte swizzle for `Rgba8` - and VideoToolbox does the conversion to YCbCr on
//! the media engine, so no CPU color conversion runs.
//!
//! HEVC Main 10 takes the same RGBA or BGRA input, which the media engine converts straight to
//! 10-bit YCbCr, or `Yuv420p10`, which is copied into 10-bit 4:2:0 biplanar pixel buffers
//! (`x420`, the P010 layout: each sample in the high ten bits of a little-endian 16-bit word, with
//! Cb and Cr interleaved) so it reaches the encoder without passing through 8 bits.
//!
//! The HEVC Format Range Extensions profiles the media engine lists are taken the same way, on
//! hosts where a hardware session for them prepares: Main 4:2:2 10 from `Yuv422p10` and Main
//! 4:4:4 10 from `Yuv444p10`, copied into `x422` and `x444` biplanar buffers, and 8-bit Main
//! 4:4:4 from RGBA or BGRA, converted at full chroma resolution on the media engine. The `hvcC`
//! built from the priming frame has to declare the profile, chroma format and depth asked for,
//! so a session that accepted the profile but coded Main is an error.
//!
//! # The `hvcC` or `avcC` has to exist before the first frame
//!
//! [`VideoEncoder::config`] is read before any frame is written, and VideoToolbox only reveals the
//! parameter sets it chose once it has encoded something. So creation encodes one black priming
//! frame, one frame duration *before* the stream starts, and builds the `hvcC` (or for H.264 the
//! `avcC`) from the parameter sets that frame came out with; its sample is discarded. Every caller frame is then submitted
//! one frame duration later than its own timestamp, so the priming frame never collides with
//! frame zero, and frame zero is forced to be a keyframe so the stream still opens on one. Any
//! later sample that references a parameter set the decoder configuration does not declare is an
//! error rather than a stream that would not decode. H.264 is framed exactly as HEVC is: four-byte
//! length-prefixed samples with the parameter sets moved out of band.
//!
//! A VP9 stream's `vpcC` is built the same way, from the color space and range the priming key
//! frame signals, and every later key frame has to signal the same. VP9 is rate controlled by
//! quality rather than to a bitrate, and its samples are already one chunk each.
//!
//! An AV1 stream, on a media engine that has an AV1 encoder, is declared the same way: its `av1C`
//! comes from the sequence header the priming key frame carries, which every later one has to
//! repeat. It is rate controlled by quality as VP9 is, and each sample is its temporal unit
//! without the temporal delimiter.
//!
//! # Dropped frames
//!
//! Real-time mode lets VideoToolbox drop a frame it cannot keep up with. An MP4 track's decode
//! timestamps must be contiguous, so a sample is held back until the next one arrives and its
//! duration is stretched over any gap, and the last one is stretched to the end of the input at
//! [`VideoEncoder::finish`]. The stream's length is always exactly what was submitted.
//!
//! # Cancellation
//!
//! `finish` completes every submitted frame. Dropping the encoder without finishing it - which is
//! what an abandoned `crate::MediaOutput` or a dropped encode future amounts to - cancels
//! instead: the session is invalidated at once, and VideoToolbox discards what it had not yet
//! emitted rather than being waited on.

use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::{Arc, Mutex};

use super::annexb::{NalCodec, ParameterSets, reframe_length_prefixed};
use super::av1::Av1EncodedTrack;
use crate::{
    Codec, CodecImplementation, CodecProfile, ColorDescription, ColorRange, EncodedSample,
    EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, FrameSource, Limits, Orientation,
    PixelFormat, Result, SampleDependency, VideoDimensions, VideoEncoder, VideoEncoderConfig,
    VideoEncoderFormat, VideoFrame,
};

type OSStatus = i32;
type CFTypeRef = *const c_void;
type CFStringRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFMutableDictionaryRef = *mut c_void;
type CFArrayRef = *const c_void;
type CFBooleanRef = *const c_void;
type CMSampleBufferRef = *mut c_void;
type CMBlockBufferRef = *mut c_void;
type CMFormatDescriptionRef = *mut c_void;
type CVPixelBufferRef = *mut c_void;
type CVPixelBufferPoolRef = *mut c_void;
type VTCompressionSessionRef = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct CMTime {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

const CM_TIME_VALID: u32 = 1;
const CM_TIME_INVALID: CMTime = CMTime {
    value: 0,
    timescale: 0,
    flags: 0,
    epoch: 0,
};
/// `kCMVideoCodecType_HEVC`.
const HEVC: u32 = u32::from_be_bytes(*b"hvc1");
/// `kCMVideoCodecType_H264`.
const H264: u32 = u32::from_be_bytes(*b"avc1");
/// `kCMVideoCodecType_VP9`.
const VP9: u32 = u32::from_be_bytes(*b"vp09");
/// `kCMVideoCodecType_AV1`.
const AV1: u32 = u32::from_be_bytes(*b"av01");
/// `kCVPixelFormatType_32BGRA`.
const BGRA: u32 = u32::from_be_bytes(*b"BGRA");
/// `kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange`: P010.
const X420: u32 = u32::from_be_bytes(*b"x420");
/// `kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange`: P210.
const X422: u32 = u32::from_be_bytes(*b"x422");
/// `kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange`: P410.
const X444: u32 = u32::from_be_bytes(*b"x444");
/// `kCFStringEncodingUTF8`.
const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
/// `kCFNumberSInt32Type`.
const CF_NUMBER_SINT32: isize = 3;
/// `kCFNumberFloat64Type`.
const CF_NUMBER_FLOAT64: isize = 6;
/// `kVTEncodeInfo_FrameDropped`.
const FRAME_DROPPED: u32 = 1 << 1;

/// `RTLD_DEFAULT` on Apple platforms: search every image loaded into the process.
const RTLD_DEFAULT: *mut c_void = -2_isize as *mut c_void;

unsafe extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type OutputCallback = unsafe extern "C" fn(
    refcon: *mut c_void,
    frame_refcon: *mut c_void,
    status: OSStatus,
    flags: u32,
    sample: CMSampleBufferRef,
);

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    // Only their addresses are used.
    static kCFTypeDictionaryKeyCallBacks: u8;
    static kCFTypeDictionaryValueCallBacks: u8;
    static kCFBooleanTrue: CFBooleanRef;
    static kCFBooleanFalse: CFBooleanRef;
    fn CFDictionaryCreateMutable(
        allocator: *const c_void,
        capacity: isize,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFMutableDictionaryRef;
    fn CFDictionarySetValue(
        dictionary: CFMutableDictionaryRef,
        key: *const c_void,
        value: *const c_void,
    );
    fn CFDictionaryGetValue(dictionary: CFDictionaryRef, key: *const c_void) -> *const c_void;
    fn CFNumberCreate(allocator: *const c_void, kind: isize, value: *const c_void) -> CFTypeRef;
    fn CFArrayGetCount(array: CFArrayRef) -> isize;
    fn CFArrayGetValueAtIndex(array: CFArrayRef, index: isize) -> *const c_void;
    fn CFBooleanGetValue(boolean: CFBooleanRef) -> u8;
    fn CFEqual(a: CFTypeRef, b: CFTypeRef) -> u8;
    fn CFStringCreateWithBytes(
        allocator: *const c_void,
        bytes: *const u8,
        length: isize,
        encoding: u32,
        is_external_representation: u8,
    ) -> CFStringRef;
    fn CFRelease(value: CFTypeRef);
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    static kCVPixelBufferPixelFormatTypeKey: CFStringRef;
    static kCVPixelBufferWidthKey: CFStringRef;
    static kCVPixelBufferHeightKey: CFStringRef;
    static kCVPixelBufferIOSurfacePropertiesKey: CFStringRef;
    static kCVImageBufferYCbCrMatrix_ITU_R_601_4: CFStringRef;
    static kCVImageBufferYCbCrMatrix_ITU_R_709_2: CFStringRef;
    static kCVImageBufferYCbCrMatrix_ITU_R_2020: CFStringRef;
    static kCVImageBufferColorPrimaries_ITU_R_709_2: CFStringRef;
    static kCVImageBufferColorPrimaries_ITU_R_2020: CFStringRef;
    static kCVImageBufferTransferFunction_ITU_R_709_2: CFStringRef;
    static kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ: CFStringRef;
    static kCVImageBufferTransferFunction_ITU_R_2100_HLG: CFStringRef;
    fn CVPixelBufferPoolCreatePixelBuffer(
        allocator: *const c_void,
        pool: CVPixelBufferPoolRef,
        out: *mut CVPixelBufferRef,
    ) -> i32;
    fn CVPixelBufferLockBaseAddress(buffer: CVPixelBufferRef, flags: u64) -> i32;
    fn CVPixelBufferUnlockBaseAddress(buffer: CVPixelBufferRef, flags: u64) -> i32;
    fn CVPixelBufferGetBaseAddress(buffer: CVPixelBufferRef) -> *mut u8;
    fn CVPixelBufferGetBytesPerRow(buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetWidth(buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetHeight(buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetPlaneCount(buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetBaseAddressOfPlane(buffer: CVPixelBufferRef, plane: usize) -> *mut u8;
    fn CVPixelBufferGetBytesPerRowOfPlane(buffer: CVPixelBufferRef, plane: usize) -> usize;
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    static kCMSampleAttachmentKey_NotSync: CFStringRef;
    fn CMSampleBufferGetDataBuffer(sample: CMSampleBufferRef) -> CMBlockBufferRef;
    fn CMSampleBufferGetFormatDescription(sample: CMSampleBufferRef) -> CMFormatDescriptionRef;
    fn CMSampleBufferGetPresentationTimeStamp(sample: CMSampleBufferRef) -> CMTime;
    fn CMSampleBufferGetSampleAttachmentsArray(sample: CMSampleBufferRef, create: u8)
    -> CFArrayRef;
    fn CMBlockBufferGetDataLength(buffer: CMBlockBufferRef) -> usize;
    fn CMBlockBufferCopyDataBytes(
        buffer: CMBlockBufferRef,
        offset: usize,
        length: usize,
        destination: *mut c_void,
    ) -> OSStatus;
    fn CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
        description: CMFormatDescriptionRef,
        index: usize,
        set_out: *mut *const u8,
        size_out: *mut usize,
        count_out: *mut usize,
        header_length_out: *mut i32,
    ) -> OSStatus;
    fn CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
        description: CMFormatDescriptionRef,
        index: usize,
        set_out: *mut *const u8,
        size_out: *mut usize,
        count_out: *mut usize,
        header_length_out: *mut i32,
    ) -> OSStatus;
}

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    static kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: CFStringRef;
    static kVTCompressionPropertyKey_RealTime: CFStringRef;
    static kVTCompressionPropertyKey_AllowFrameReordering: CFStringRef;
    static kVTCompressionPropertyKey_ProfileLevel: CFStringRef;
    static kVTProfileLevel_HEVC_Main_AutoLevel: CFStringRef;
    static kVTProfileLevel_HEVC_Main10_AutoLevel: CFStringRef;
    static kVTPropertySupportedValueListKey: CFStringRef;
    static kVTProfileLevel_H264_Baseline_AutoLevel: CFStringRef;
    static kVTProfileLevel_H264_Main_AutoLevel: CFStringRef;
    static kVTProfileLevel_H264_High_AutoLevel: CFStringRef;
    static kVTCompressionPropertyKey_AverageBitRate: CFStringRef;
    static kVTCompressionPropertyKey_Quality: CFStringRef;
    static kVTCompressionPropertyKey_ExpectedFrameRate: CFStringRef;
    static kVTCompressionPropertyKey_MaxKeyFrameInterval: CFStringRef;
    static kVTCompressionPropertyKey_YCbCrMatrix: CFStringRef;
    static kVTCompressionPropertyKey_ColorPrimaries: CFStringRef;
    static kVTCompressionPropertyKey_TransferFunction: CFStringRef;
    static kVTCompressionPropertyKey_PixelTransferProperties: CFStringRef;
    static kVTPixelTransferPropertyKey_DestinationYCbCrMatrix: CFStringRef;
    static kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder: CFStringRef;
    static kVTEncodeFrameOptionKey_ForceKeyFrame: CFStringRef;
    fn VTCopySupportedPropertyDictionaryForEncoder(
        width: i32,
        height: i32,
        codec: u32,
        encoder_specification: CFDictionaryRef,
        encoder_id_out: *mut CFStringRef,
        supported_properties_out: *mut CFDictionaryRef,
    ) -> OSStatus;
    fn VTCompressionSessionCreate(
        allocator: *const c_void,
        width: i32,
        height: i32,
        codec: u32,
        encoder_specification: CFDictionaryRef,
        source_attributes: CFDictionaryRef,
        compressed_allocator: *const c_void,
        callback: OutputCallback,
        refcon: *mut c_void,
        out: *mut VTCompressionSessionRef,
    ) -> OSStatus;
    fn VTSessionSetProperty(
        session: VTCompressionSessionRef,
        key: CFStringRef,
        value: CFTypeRef,
    ) -> OSStatus;
    fn VTSessionCopyProperty(
        session: VTCompressionSessionRef,
        key: CFStringRef,
        allocator: *const c_void,
        out: *mut CFTypeRef,
    ) -> OSStatus;
    fn VTCompressionSessionPrepareToEncodeFrames(session: VTCompressionSessionRef) -> OSStatus;
    fn VTCompressionSessionGetPixelBufferPool(
        session: VTCompressionSessionRef,
    ) -> CVPixelBufferPoolRef;
    fn VTCompressionSessionEncodeFrame(
        session: VTCompressionSessionRef,
        image: CVPixelBufferRef,
        pts: CMTime,
        duration: CMTime,
        frame_properties: CFDictionaryRef,
        frame_refcon: *mut c_void,
        info_out: *mut u32,
    ) -> OSStatus;
    fn VTCompressionSessionCompleteFrames(
        session: VTCompressionSessionRef,
        until: CMTime,
    ) -> OSStatus;
    fn VTCompressionSessionInvalidate(session: VTCompressionSessionRef);
}

/// The CoreVideo color primaries, transfer function and YCbCr matrix a color description names,
/// or `None` when one of its code points has no CoreVideo constant this encoder sets.
fn color_properties(color: ColorDescription) -> Option<[CFStringRef; 3]> {
    // SAFETY: the constants are immutable framework statics.
    unsafe {
        let primaries = match color.color_primaries {
            1 => kCVImageBufferColorPrimaries_ITU_R_709_2,
            9 => kCVImageBufferColorPrimaries_ITU_R_2020,
            _ => return None,
        };
        let transfer = match color.transfer_characteristics {
            1 => kCVImageBufferTransferFunction_ITU_R_709_2,
            16 => kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ,
            18 => kCVImageBufferTransferFunction_ITU_R_2100_HLG,
            _ => return None,
        };
        let matrix = match color.matrix_coefficients {
            1 => kCVImageBufferYCbCrMatrix_ITU_R_709_2,
            6 => kCVImageBufferYCbCrMatrix_ITU_R_601_4,
            9 => kCVImageBufferYCbCrMatrix_ITU_R_2020,
            _ => return None,
        };
        Some([primaries, transfer, matrix])
    }
}

/// Whether VideoToolbox can signal `color`: BT.709 or BT.2020 primaries, the BT.709, PQ or HLG
/// transfer, and the BT.601, BT.709 or BT.2020 non-constant-luminance matrix, which the encoder
/// also converts its RGB input with.
#[doc(hidden)]
pub fn supports_color_description(color: ColorDescription) -> bool {
    color_properties(color).is_some()
}

/// What the HEVC, H.264, VP9 or AV1 factory resolved from a configuration for the hardware path.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc(hidden)]
pub struct Settings {
    /// The target bitrate, or for a stream rate controlled by quality a nominal one.
    pub bits_per_second: u32,
    /// `kVTCompressionPropertyKey_Quality` in `0.0..=1.0`, for a stream rate controlled by
    /// quality rather than to [`Self::bits_per_second`].
    pub quality: Option<f64>,
    pub keyframe_interval: u32,
}

/// The `CMVideoCodecType` VideoToolbox encodes `codec` as.
fn codec_type(codec: Codec) -> Option<u32> {
    match codec {
        Codec::Hevc => Some(HEVC),
        Codec::H264 => Some(H264),
        Codec::Vp9 => Some(VP9),
        Codec::Av1 => Some(AV1),
        _ => None,
    }
}

fn codec_name(codec: Codec) -> &'static str {
    match codec {
        Codec::Vp9 => "VP9",
        Codec::Av1 => "AV1",
        Codec::H264 => "H.264",
        _ => "HEVC",
    }
}

/// The NAL unit syntax a codec's samples use, for the codecs whose format descriptions carry
/// parameter sets.
fn nal_codec(codec: Codec) -> Option<NalCodec> {
    match codec {
        Codec::Hevc => Some(NalCodec::Hevc),
        Codec::H264 => Some(NalCodec::H264),
        _ => None,
    }
}

/// Whether VideoToolbox has a hardware `codec` encoder for pictures of this size.
///
/// Asks for the encoder's supported properties under the same "hardware required" specification
/// the session is created with, which answers without creating a session.
#[doc(hidden)]
pub fn is_available(codec: Codec, dimensions: VideoDimensions) -> bool {
    supports(codec, None, dimensions)
}

/// Whether VideoToolbox has a hardware `codec` encoder for pictures of this size that encodes
/// `profile`.
///
/// HEVC Main 10 is checked against the profile levels the hardware encoder lists as supported,
/// which older media engines leave it out of. H.264 High 10 and High 4:2:2 have to be listed:
/// their profile-level constant has to exist in this VideoToolbox (see
/// [`h264_profile_level`]) and the hardware encoder has to name it.
/// For HEVC range extensions, use [`is_rext_available`] instead.
#[doc(hidden)]
pub fn is_profile_available(
    codec: Codec,
    profile: CodecProfile,
    dimensions: VideoDimensions,
) -> bool {
    match (codec, profile) {
        // SAFETY: a framework constant.
        (Codec::Hevc, CodecProfile::HevcMain10) => supports(
            codec,
            Some((
                unsafe { kVTProfileLevel_HEVC_Main10_AutoLevel },
                Listing::Optional,
            )),
            dimensions,
        ),
        (Codec::H264, CodecProfile::H264High10 | CodecProfile::H264High422) => {
            match h264_profile_level(profile) {
                Some(level) => supports(codec, Some((level, Listing::Required)), dimensions),
                None => false,
            }
        }
        (Codec::Hevc, CodecProfile::HevcRext) => false,
        _ => is_available(codec, dimensions),
    }
}

/// Whether [`supports`] takes an encoder that lists no profile levels at all at its word.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Listing {
    /// An encoder that lists no values is taken to encode the profile; session creation still
    /// checks it.
    Optional,
    /// The encoder has to list the profile level.
    Required,
}

/// The `kVTCompressionPropertyKey_ProfileLevel` value an H.264 `profile` is asked for with, or
/// `None` when this VideoToolbox has none for it.
///
/// Baseline, Main and High are linked constants. High 10 and High 4:2:2 are looked up by name at
/// run time, so a build runs on macOS releases that lack them.
fn h264_profile_level(profile: CodecProfile) -> Option<CFStringRef> {
    // SAFETY: framework constants.
    unsafe {
        match profile {
            CodecProfile::H264Baseline => Some(kVTProfileLevel_H264_Baseline_AutoLevel),
            CodecProfile::H264Main => Some(kVTProfileLevel_H264_Main_AutoLevel),
            CodecProfile::H264High10 => runtime_constant(c"kVTProfileLevel_H264_High10_AutoLevel"),
            CodecProfile::H264High422 => {
                runtime_constant(c"kVTProfileLevel_H264_High422_AutoLevel")
            }
            _ => Some(kVTProfileLevel_H264_High_AutoLevel),
        }
    }
}

/// The `CFStringRef` constant a loaded framework exports as `symbol`, if one does.
fn runtime_constant(symbol: &CStr) -> Option<CFStringRef> {
    // SAFETY: `dlsym` only reads the name; a non-null result is the address of the exported
    // constant, a `CFStringRef` the framework keeps alive for the life of the process.
    unsafe {
        let address = dlsym(RTLD_DEFAULT, symbol.as_ptr());
        if address.is_null() {
            return None;
        }
        let value = *address.cast::<CFStringRef>();
        (!value.is_null()).then_some(value)
    }
}

/// A Format Range Extensions profile the hardware HEVC encoder can be asked for, by the input
/// format it is coded from: Main 4:2:2 10 from `Yuv422p10`, Main 4:4:4 10 from `Yuv444p10`, and
/// 8-bit Main 4:4:4 from `Rgba8` or `Bgra8`, which the media engine converts to YCbCr at full
/// chroma resolution. VideoToolbox has no 12-bit profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RextProfile {
    Main422_10,
    Main444,
    Main444_10,
}

impl RextProfile {
    fn of(format: PixelFormat) -> Option<Self> {
        match format {
            PixelFormat::Yuv422p10 => Some(Self::Main422_10),
            PixelFormat::Rgba8 | PixelFormat::Bgra8 => Some(Self::Main444),
            PixelFormat::Yuv444p10 => Some(Self::Main444_10),
            _ => None,
        }
    }

    /// The `kVTProfileLevel_HEVC_*_AutoLevel` value. The 4:4:4 constants are exported by the
    /// framework but not declared by every SDK, and Main 4:2:2 10 only exists from macOS 12.3, so
    /// each is built from its value rather than linked against.
    fn profile_level(self) -> Owned {
        let name: &[u8] = match self {
            Self::Main422_10 => b"HEVC_Main42210_AutoLevel",
            Self::Main444 => b"HEVC_Main444_AutoLevel",
            Self::Main444_10 => b"HEVC_Main44410_AutoLevel",
        };
        // SAFETY: the bytes are valid UTF-8 for the length given, and are copied.
        Owned(unsafe {
            CFStringCreateWithBytes(
                ptr::null(),
                name.as_ptr(),
                name.len() as isize,
                CF_STRING_ENCODING_UTF8,
                0,
            )
        })
    }

    fn chroma_format_idc(self) -> u8 {
        match self {
            Self::Main422_10 => 2,
            Self::Main444 | Self::Main444_10 => 3,
        }
    }

    fn bit_depth(self) -> u8 {
        match self {
            Self::Main444 => 8,
            Self::Main422_10 | Self::Main444_10 => 10,
        }
    }
}

/// The pixel buffer format frames of `input` are handed to the session in.
fn buffer_format(input: PixelFormat) -> u32 {
    match input {
        PixelFormat::Yuv420p10 => X420,
        PixelFormat::Yuv422p10 => X422,
        PixelFormat::Yuv444p10 => X444,
        _ => BGRA,
    }
}

/// Whether VideoToolbox has a hardware HEVC encoder for pictures of this size that codes the
/// Format Range Extensions profile `input_format` is coded as: Main 4:2:2 10 from `Yuv422p10`,
/// Main 4:4:4 10 from `Yuv444p10`, or 8-bit Main 4:4:4 from `Rgba8` or `Bgra8`.
///
/// The profile level has to be one the hardware encoder lists, and a hardware session taking
/// that input has to accept the profile and prepare to encode, since a listed profile is not
/// a promise the media engine can code it at this size.
#[doc(hidden)]
pub fn is_rext_available(input_format: PixelFormat, dimensions: VideoDimensions) -> bool {
    let Some(profile) = RextProfile::of(input_format) else {
        return false;
    };
    let level = profile.profile_level();
    !level.0.is_null()
        && supports_listed(Codec::Hevc, level.0, dimensions)
        && rext_session_prepares(input_format, level.0, dimensions)
}

/// Whether a hardware HEVC session for `input_format` pictures of this size accepts
/// `profile_level` and prepares to encode on the hardware. The session is torn down at once.
fn rext_session_prepares(
    input_format: PixelFormat,
    profile_level: CFStringRef,
    dimensions: VideoDimensions,
) -> bool {
    let (Ok(width), Ok(height)) = (
        i32::try_from(dimensions.width),
        i32::try_from(dimensions.height),
    ) else {
        return false;
    };
    // SAFETY: every object passed is valid for the call. The session has no refcon and no
    // frames are submitted, so its callback never runs; it is invalidated and released here.
    unsafe {
        let specification = hardware_specification();
        let format = number_i32(buffer_format(input_format) as i32);
        let attributes = dictionary(&[(kCVPixelBufferPixelFormatTypeKey, format.0)]);
        let mut session: VTCompressionSessionRef = ptr::null_mut();
        let status = VTCompressionSessionCreate(
            ptr::null(),
            width,
            height,
            HEVC,
            specification.0,
            attributes.0,
            ptr::null(),
            on_output,
            ptr::null_mut(),
            &mut session,
        );
        if status != 0 || session.is_null() {
            return false;
        }
        let prepared = VTSessionSetProperty(
            session,
            kVTCompressionPropertyKey_ProfileLevel,
            profile_level,
        ) == 0
            && VTCompressionSessionPrepareToEncodeFrames(session) == 0
            && {
                let mut using: CFTypeRef = ptr::null();
                let status = VTSessionCopyProperty(
                    session,
                    kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder,
                    ptr::null(),
                    &mut using,
                );
                let using = Owned(using);
                status == 0 && !using.0.is_null() && CFBooleanGetValue(using.0) != 0
            };
        VTCompressionSessionInvalidate(session);
        CFRelease(session.cast_const());
        prepared
    }
}

/// Whether a hardware `codec` encoder exists for this size and lists `profile_level` among its
/// supported profile levels. Unlike [`supports`], an encoder that lists none is not taken at its
/// word.
fn supports_listed(codec: Codec, profile_level: CFStringRef, dimensions: VideoDimensions) -> bool {
    supports(codec, Some((profile_level, Listing::Required)), dimensions)
}

/// Whether a hardware `codec` encoder exists for this size and, when `profile_level` is given,
/// does not leave that `kVTCompressionPropertyKey_ProfileLevel` value out of the ones it lists.
/// An encoder that lists no values is taken at its word that it has the codec unless the
/// [`Listing`] requires the value to be listed; session creation still checks the profile.
fn supports(
    codec: Codec,
    profile_level: Option<(CFStringRef, Listing)>,
    dimensions: VideoDimensions,
) -> bool {
    supported_profile_levels(codec, dimensions, |values| {
        let Some((profile_level, listing)) = profile_level else {
            return true;
        };
        let Some(values) = values else {
            return listing == Listing::Optional;
        };
        // SAFETY: values is borrowed for this call.
        unsafe {
            (0..CFArrayGetCount(values))
                .any(|index| CFEqual(CFArrayGetValueAtIndex(values, index), profile_level) != 0)
        }
    })
    .unwrap_or(false)
}

/// Asks for the supported properties of the hardware `codec` encoder for this size and hands
/// `check` the profile levels it lists, if it lists any. `None` when there is no such encoder.
fn supported_profile_levels<R>(
    codec: Codec,
    dimensions: VideoDimensions,
    check: impl FnOnce(Option<CFArrayRef>) -> R,
) -> Option<R> {
    let codec = codec_type(codec)?;
    let (Ok(width), Ok(height)) = (
        i32::try_from(dimensions.width),
        i32::try_from(dimensions.height),
    ) else {
        return None;
    };
    // SAFETY: the specification outlives the call, and both outputs are released when set.
    unsafe {
        let specification = hardware_specification();
        let mut encoder_id: CFStringRef = ptr::null();
        let mut properties: CFDictionaryRef = ptr::null();
        let status = VTCopySupportedPropertyDictionaryForEncoder(
            width,
            height,
            codec,
            specification.0,
            &mut encoder_id,
            &mut properties,
        );
        drop(Owned(encoder_id));
        let properties = Owned(properties);
        if status != 0 {
            return None;
        }
        Some(check(supported_values(
            properties.0,
            kVTCompressionPropertyKey_ProfileLevel,
        )))
    }
}

/// The supported value list a supported-property dictionary gives `key`, if it gives one.
///
/// # Safety
///
/// `properties` must be null or a valid supported-property dictionary; the array returned is
/// borrowed from it.
unsafe fn supported_values(properties: CFDictionaryRef, key: CFStringRef) -> Option<CFArrayRef> {
    if properties.is_null() {
        return None;
    }
    // SAFETY: the caller vouches for the dictionary; every value read is borrowed from it.
    unsafe {
        let entry = CFDictionaryGetValue(properties, key);
        if entry.is_null() {
            return None;
        }
        let values = CFDictionaryGetValue(entry, kVTPropertySupportedValueListKey);
        (!values.is_null()).then_some(values)
    }
}

#[doc(hidden)]
pub fn create(
    configuration: &VideoEncoderConfig,
    limits: &Limits,
    settings: Settings,
) -> Result<Box<dyn VideoEncoder>> {
    VideoToolboxEncoder::new(configuration.clone(), *limits, settings)
        .map(|encoder| Box::new(encoder) as Box<dyn VideoEncoder>)
}

/// One encoded picture as the output callback saw it.
struct Picture {
    /// The sample as VideoToolbox emitted it: an HEVC or H.264 access unit, four-byte
    /// length-prefixed, or a VP9 chunk.
    data: Vec<u8>,
    pts: CMTime,
    is_sync: bool,
    /// The parameter sets the sample's format description declares. Empty for VP9.
    parameter_sets: ParameterSets,
}

/// What the output callback hands back, in submission order.
enum Output {
    Picture(Picture),
    Dropped,
    Failed(String),
}

/// What the output callback shares with the encoder.
struct Shared {
    /// The NAL syntax of a session encoding HEVC or H.264, whose format descriptions carry
    /// parameter sets. `None` for VP9.
    nal: Option<NalCodec>,
    outputs: Mutex<Vec<Output>>,
}

/// What the track's decoder configuration declares, which every sample is held to.
enum Declared {
    /// The parameter sets the `hvcC` or `avcC` carries.
    Nal(ParameterSets),
    /// The `vpcC`, and the level it names, as the priming key frame signaled them.
    Vp9 { vpcc: Vec<u8>, level: u8 },
    /// The `av1C`, from the sequence header the priming key frame carried.
    Av1(Av1EncodedTrack),
}

struct VideoToolboxEncoder {
    configuration: VideoEncoderConfig,
    /// The Format Range Extensions profile an HEVC `HevcRext` session codes.
    rext: Option<RextProfile>,
    limits: Limits,
    session: VTCompressionSessionRef,
    /// The callback's queue. The session holds a strong reference through its refcon, released
    /// in `Drop` once the session can no longer call back.
    shared: Arc<Shared>,
    config: EncoderConfig,
    /// What the decoder configuration in [`Self::config`] declares.
    declared: Declared,
    next_index: u64,
    /// The last sample out of the session, held until the next one says how long it lasts.
    pending: Option<EncodedSample>,
    /// Whether any sample has been returned to the caller yet.
    emitted: bool,
    finished: bool,
}

impl VideoToolboxEncoder {
    fn new(configuration: VideoEncoderConfig, limits: Limits, settings: Settings) -> Result<Self> {
        let dimensions = configuration.coded_dimensions;
        let width = i32::try_from(dimensions.width)
            .map_err(|_| limit("frame width exceeds VideoToolbox's range"))?;
        let height = i32::try_from(dimensions.height)
            .map_err(|_| limit("frame height exceeds VideoToolbox's range"))?;
        let codec_type = codec_type(configuration.codec)
            .ok_or_else(|| unsupported("VideoToolbox encodes HEVC, H.264, VP9 or AV1 only"))?;
        let name = codec_name(configuration.codec);
        let rext = match (configuration.codec, configuration.profile) {
            (Codec::Hevc, CodecProfile::HevcRext) => {
                Some(RextProfile::of(configuration.input_format).ok_or_else(|| {
                    unsupported(
                        "VideoToolbox HEVC Range Extensions encoding takes Yuv422p10, Yuv444p10, \
                         Rgba8 or Bgra8 input",
                    )
                })?)
            }
            _ => None,
        };
        let shared = Arc::new(Shared {
            nal: nal_codec(configuration.codec),
            outputs: Mutex::default(),
        });
        let refcon = Arc::into_raw(Arc::clone(&shared))
            .cast_mut()
            .cast::<c_void>();
        let mut session: VTCompressionSessionRef = ptr::null_mut();
        // SAFETY: every object passed is valid for the call. The refcon is a strong reference to
        // `shared` that the encoder releases only after invalidating the session.
        let status = unsafe {
            let specification = hardware_specification();
            let format = number_i32(buffer_format(configuration.input_format) as i32);
            let pixel_width = number_i32(width);
            let pixel_height = number_i32(height);
            let surface = dictionary(&[]);
            let attributes = dictionary(&[
                (kCVPixelBufferPixelFormatTypeKey, format.0),
                (kCVPixelBufferWidthKey, pixel_width.0),
                (kCVPixelBufferHeightKey, pixel_height.0),
                (kCVPixelBufferIOSurfacePropertiesKey, surface.0),
            ]);
            VTCompressionSessionCreate(
                ptr::null(),
                width,
                height,
                codec_type,
                specification.0,
                attributes.0,
                ptr::null(),
                on_output,
                refcon,
                &mut session,
            )
        };
        if status != 0 || session.is_null() {
            // SAFETY: the session was never created, so nothing else holds this reference.
            drop(unsafe { Arc::from_raw(refcon.cast_const().cast::<Shared>()) });
            return Err(unsupported(format!(
                "could not create a hardware VideoToolbox {name} encoder (OSStatus {status})"
            )));
        }
        // From here on `Drop` owns the session and the refcon.
        let mut encoder = Self {
            config: EncoderConfig {
                codec: configuration.codec,
                timescale: 0,
                decoder_config: Vec::new(),
            },
            configuration,
            rext,
            limits,
            session,
            shared,
            declared: Declared::Nal(ParameterSets::default()),
            next_index: 0,
            pending: None,
            emitted: false,
            finished: false,
        };
        encoder.configure(settings)?;
        encoder.prime()?;
        Ok(encoder)
    }

    fn name(&self) -> &'static str {
        codec_name(self.configuration.codec)
    }

    fn configure(&mut self, settings: Settings) -> Result<()> {
        let label = self.name();
        let bits_per_second = i32::try_from(settings.bits_per_second)
            .map_err(|_| invalid_input("target bitrate exceeds VideoToolbox's range"))?;
        let keyframe_interval = i32::try_from(settings.keyframe_interval)
            .map_err(|_| invalid_input("keyframe interval exceeds VideoToolbox's range"))?;
        let frame_rate =
            f64::from(self.configuration.timescale) / f64::from(self.configuration.frame_duration);
        // SAFETY: the session is valid and every value is a live CF object for the call.
        unsafe {
            let average = number_i32(bits_per_second);
            let interval = number_i32(keyframe_interval);
            let rate = number_f64(frame_rate);
            let quality = settings.quality.map(number_f64);
            // An HEVC configuration's color description is signaled in the stream's VUI, and
            // its matrix is the one the input is converted with.
            let color = match (
                self.configuration.codec,
                self.configuration.color_description,
            ) {
                (Codec::Hevc, Some(color)) => Some(color_properties(color).ok_or_else(|| {
                    unsupported(format!(
                        "VideoToolbox cannot signal the {label} color description {color:?}"
                    ))
                })?),
                _ => None,
            };
            let matrix = color.map_or(kCVImageBufferYCbCrMatrix_ITU_R_601_4, |[_, _, m]| m);
            // The BGRA-to-YCbCr conversion VideoToolbox runs on the way in takes its matrix from
            // here, not from `YCbCrMatrix`, and defaults to BT.709. The crate's decoders convert
            // back with BT.601, so without a color description anything else shifts color on a
            // round trip.
            let transfer =
                dictionary(&[(kVTPixelTransferPropertyKey_DestinationYCbCrMatrix, matrix)]);
            let mut required = vec![
                (
                    kVTCompressionPropertyKey_AllowFrameReordering,
                    kCFBooleanFalse,
                    "frame reordering",
                ),
                (
                    kVTCompressionPropertyKey_RealTime,
                    kCFBooleanTrue,
                    "real-time mode",
                ),
                (
                    kVTCompressionPropertyKey_MaxKeyFrameInterval,
                    interval.0,
                    "keyframe interval",
                ),
                (
                    kVTCompressionPropertyKey_PixelTransferProperties,
                    transfer.0,
                    "BT.601 color conversion",
                ),
            ];
            // Hints the encoder may decline. The matrix signaled in the stream matches the one
            // the conversion above used.
            let mut hints = vec![(kVTCompressionPropertyKey_ExpectedFrameRate, rate.0)];
            match color {
                // A requested color description is required, so the stream never silently
                // signals something else.
                Some([primaries, transfer_function, matrix]) => required.extend([
                    (
                        kVTCompressionPropertyKey_ColorPrimaries,
                        primaries,
                        "color primaries",
                    ),
                    (
                        kVTCompressionPropertyKey_TransferFunction,
                        transfer_function,
                        "transfer function",
                    ),
                    (
                        kVTCompressionPropertyKey_YCbCrMatrix,
                        matrix,
                        "YCbCr matrix",
                    ),
                ]),
                None => hints.push((
                    kVTCompressionPropertyKey_YCbCrMatrix,
                    kCVImageBufferYCbCrMatrix_ITU_R_601_4,
                )),
            }
            // Held until the properties are set.
            let rext_level = self.rext.map(RextProfile::profile_level);
            let profile = match (self.configuration.codec, self.configuration.profile) {
                (Codec::Hevc, CodecProfile::HevcRext) => match &rext_level {
                    Some(level) if !level.0.is_null() => Some(level.0),
                    _ => {
                        return Err(unsupported(
                            "VideoToolbox HEVC Range Extensions encoding takes Yuv422p10, \
                             Yuv444p10, Rgba8 or Bgra8 input",
                        ));
                    }
                },
                (Codec::Hevc, CodecProfile::HevcMain10) => {
                    Some(kVTProfileLevel_HEVC_Main10_AutoLevel)
                }
                (Codec::Hevc, _) => Some(kVTProfileLevel_HEVC_Main_AutoLevel),
                (Codec::H264, profile) => Some(h264_profile_level(profile).ok_or_else(|| {
                    unsupported(format!(
                        "this VideoToolbox has no H.264 {profile:?} profile level to ask for"
                    ))
                })?),
                _ => None,
            };
            if let Some(profile) = profile {
                required.push((kVTCompressionPropertyKey_ProfileLevel, profile, "profile"));
            }
            match &quality {
                // A stream rate controlled by quality still declares its nominal bitrate, but
                // only as a hint.
                Some(quality) => hints.extend([
                    (kVTCompressionPropertyKey_Quality, quality.0),
                    (kVTCompressionPropertyKey_AverageBitRate, average.0),
                ]),
                None => required.push((
                    kVTCompressionPropertyKey_AverageBitRate,
                    average.0,
                    "target bitrate",
                )),
            }
            for (key, value, name) in required {
                let status = VTSessionSetProperty(self.session, key, value);
                if status != 0 {
                    return Err(unsupported(format!(
                        "VideoToolbox rejected the {label} {name} (OSStatus {status})"
                    )));
                }
            }
            for (key, value) in hints {
                VTSessionSetProperty(self.session, key, value);
            }
            let status = VTCompressionSessionPrepareToEncodeFrames(self.session);
            if status != 0 {
                return Err(unsupported(format!(
                    "VideoToolbox could not prepare the {label} encoder (OSStatus {status})"
                )));
            }
            let mut using: CFTypeRef = ptr::null();
            let status = VTSessionCopyProperty(
                self.session,
                kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder,
                ptr::null(),
                &mut using,
            );
            let using = Owned(using);
            if status != 0 || using.0.is_null() || CFBooleanGetValue(using.0) == 0 {
                return Err(unsupported(format!(
                    "VideoToolbox created a software {label} encoder instead of a hardware one"
                )));
            }
        }
        Ok(())
    }

    /// Encodes the black priming frame and declares the parameter sets, or for VP9 the color
    /// signaling, it came out with.
    fn prime(&mut self) -> Result<()> {
        let dimensions = self.configuration.coded_dimensions;
        let (width, height) = (dimensions.width as usize, dimensions.height as usize);
        let black = match self.configuration.input_format {
            format @ (PixelFormat::Yuv420p10 | PixelFormat::Yuv422p10 | PixelFormat::Yuv444p10) => {
                // Video-range black: Y 64 and Cb, Cr 512, as little-endian 16-bit words.
                let plane = |value: u16, width: usize, height: usize| crate::Plane {
                    data: value.to_le_bytes().repeat(width * height),
                    stride: width * 2,
                };
                let (chroma_width, chroma_height) = chroma_size(format, width, height);
                VideoFrame::new(
                    dimensions,
                    format,
                    ColorRange::Limited,
                    vec![
                        plane(64, width, height),
                        plane(512, chroma_width, chroma_height),
                        plane(512, chroma_width, chroma_height),
                    ],
                    &self.limits,
                )?
            }
            _ => VideoFrame::new(
                dimensions,
                PixelFormat::Bgra8,
                ColorRange::Limited,
                vec![crate::Plane {
                    data: [0, 0, 0, 255].repeat(width * height),
                    stride: width * 4,
                }],
                &self.limits,
            )?,
        };
        let buffer = self.pixel_buffer(&black, Orientation::TopLeft)?;
        self.submit(&buffer, 0, true)?;
        self.complete()?;
        match self.configuration.codec {
            Codec::Vp9 => return self.prime_vp9(),
            Codec::Av1 => return self.prime_av1(),
            _ => {}
        }
        let name = self.name();
        let nal = nal_codec(self.configuration.codec).unwrap_or_default();
        let mut declared = ParameterSets::new(nal);
        for output in self.take_outputs() {
            match output {
                Output::Picture(picture) => {
                    reframe_length_prefixed(&picture.data, &mut declared).ok_or_else(|| {
                        codec(format!("VideoToolbox primed with no {name} picture"))
                    })?;
                    for set in [
                        &picture.parameter_sets.vps,
                        &picture.parameter_sets.sps,
                        &picture.parameter_sets.pps,
                    ]
                    .into_iter()
                    .flatten()
                    {
                        declared.collect(set);
                    }
                }
                Output::Dropped => {}
                Output::Failed(error) => return Err(codec(error)),
            }
        }
        let decoder_config = declared.decoder_config().ok_or_else(|| {
            codec(format!(
                "VideoToolbox did not produce a complete set of {name} parameter sets"
            ))
        })?;
        // A Range Extensions request never gets a Main or Main 10 stream, whatever the
        // session accepted.
        if let Some(rext) = self.rext
            && !super::annexb::hvcc_declares_rext(
                &decoder_config,
                rext.chroma_format_idc(),
                rext.bit_depth(),
            )
        {
            return Err(unsupported(format!(
                "VideoToolbox did not code the HEVC Range Extensions profile it was asked for \
                 ({rext:?})"
            )));
        }
        self.config = EncoderConfig {
            codec: self.configuration.codec,
            timescale: self.configuration.timescale,
            decoder_config,
        };
        self.declared = Declared::Nal(declared);
        Ok(())
    }

    /// Declares the `vpcC` the priming key frame signals.
    fn prime_vp9(&mut self) -> Result<()> {
        let level = zvidlib_vp9_syntax::pick_level(
            self.configuration.coded_dimensions,
            self.configuration.timescale,
            self.configuration.frame_duration,
        )
        .ok_or_else(|| invalid_input("VP9 dimensions and frame rate exceed level 6.2 limits"))?;
        let mut vpcc = None;
        for output in self.take_outputs() {
            match output {
                Output::Picture(picture) if vpcc.is_none() => {
                    vpcc = Some(
                        zvidlib_vp9_syntax::key_frame_vpcc(&picture.data, level).ok_or_else(
                            || codec("VideoToolbox primed with no VP9 profile 0 or 2 key frame"),
                        )?,
                    );
                }
                Output::Picture(_) | Output::Dropped => {}
                Output::Failed(error) => return Err(codec(error)),
            }
        }
        let vpcc = vpcc.ok_or_else(|| codec("VideoToolbox dropped its VP9 priming frame"))?;
        self.config = EncoderConfig {
            codec: Codec::Vp9,
            timescale: self.configuration.timescale,
            decoder_config: vpcc.clone(),
        };
        self.declared = Declared::Vp9 { vpcc, level };
        Ok(())
    }

    /// Declares the `av1C` the priming key frame's sequence header describes.
    fn prime_av1(&mut self) -> Result<()> {
        let mut track = None;
        for output in self.take_outputs() {
            match output {
                Output::Picture(picture) if track.is_none() => {
                    track = Some(
                        Av1EncodedTrack::from_key_frame(&picture.data, &self.limits).map_err(
                            |error| {
                                codec(format!(
                                    "VideoToolbox primed with no usable AV1 key frame ({})",
                                    error.message()
                                ))
                            },
                        )?,
                    );
                }
                Output::Picture(_) | Output::Dropped => {}
                Output::Failed(error) => return Err(codec(error)),
            }
        }
        let track = track.ok_or_else(|| codec("VideoToolbox dropped its AV1 priming frame"))?;
        self.config = EncoderConfig {
            codec: Codec::Av1,
            timescale: self.configuration.timescale,
            decoder_config: track.av1c().to_vec(),
        };
        self.declared = Declared::Av1(track);
        Ok(())
    }

    /// A pixel buffer from the session's pool holding `frame` as BGRA, or for `Yuv420p10`,
    /// `Yuv422p10` or `Yuv444p10` input as 10-bit biplanar YCbCr, top row first.
    fn pixel_buffer(&self, frame: &VideoFrame, orientation: Orientation) -> Result<Owned> {
        if matches!(
            frame.pixel_format,
            PixelFormat::Yuv420p10 | PixelFormat::Yuv422p10 | PixelFormat::Yuv444p10
        ) {
            return self.biplanar_10_bit_pixel_buffer(frame, orientation);
        }
        let width = frame.dimensions.width as usize;
        let height = frame.dimensions.height as usize;
        let plane = frame
            .planes
            .first()
            .ok_or_else(|| invalid_input("input frame has no pixel plane"))?;
        let row_bytes = width * 4;
        if plane.stride < row_bytes || plane.data.len() < plane.stride * (height - 1) + row_bytes {
            return Err(invalid_input("input frame plane is shorter than its size"));
        }
        let swizzle = match frame.pixel_format {
            PixelFormat::Bgra8 => false,
            PixelFormat::Rgba8 => true,
            _ => {
                return Err(invalid_input(
                    "VideoToolbox encoding accepts Rgba8, Bgra8, Yuv420p10, Yuv422p10 or Yuv444p10",
                ));
            }
        };
        // SAFETY: the buffer is locked while it is written, each row write stays inside the row
        // the buffer reports, and the buffer's size is checked against the frame's first.
        unsafe {
            let (owned, buffer) = self.locked_buffer(width, height)?;
            let base = CVPixelBufferGetBaseAddress(buffer);
            let stride = CVPixelBufferGetBytesPerRow(buffer);
            if base.is_null() || stride < row_bytes {
                CVPixelBufferUnlockBaseAddress(buffer, 0);
                return Err(codec("the VideoToolbox pixel buffer is not addressable"));
            }
            for row in 0..height {
                let source_row = match orientation {
                    Orientation::TopLeft => row,
                    Orientation::BottomLeft => height - 1 - row,
                };
                let source = &plane.data[source_row * plane.stride..][..row_bytes];
                let target = std::slice::from_raw_parts_mut(base.add(row * stride), row_bytes);
                if swizzle {
                    for (to, from) in target.chunks_exact_mut(4).zip(source.chunks_exact(4)) {
                        to.copy_from_slice(&[from[2], from[1], from[0], from[3]]);
                    }
                } else {
                    target.copy_from_slice(source);
                }
            }
            CVPixelBufferUnlockBaseAddress(buffer, 0);
            Ok(owned)
        }
    }

    /// A pixel buffer from the session's pool holding a `Yuv420p10`, `Yuv422p10` or `Yuv444p10`
    /// frame as P010, P210 or P410: each sample moved to the high ten bits of its word, and Cb
    /// and Cr interleaved into one plane at the frame's chroma resolution.
    fn biplanar_10_bit_pixel_buffer(
        &self,
        frame: &VideoFrame,
        orientation: Orientation,
    ) -> Result<Owned> {
        let width = frame.dimensions.width as usize;
        let height = frame.dimensions.height as usize;
        let [luma, cb, cr] = frame.planes.as_slice() else {
            return Err(invalid_input("planar YUV input needs three planes"));
        };
        let (chroma_width, chroma_height) = chroma_size(frame.pixel_format, width, height);
        for (plane, row_bytes, rows) in [
            (luma, width * 2, height),
            (cb, chroma_width * 2, chroma_height),
            (cr, chroma_width * 2, chroma_height),
        ] {
            if plane.stride < row_bytes || plane.data.len() < plane.stride * (rows - 1) + row_bytes
            {
                return Err(invalid_input("input frame plane is shorter than its size"));
            }
        }
        let source_row = |row: usize, rows: usize| match orientation {
            Orientation::TopLeft => row,
            Orientation::BottomLeft => rows - 1 - row,
        };
        let sample = |plane: &crate::Plane, row: usize, column: usize| {
            let offset = row * plane.stride + column * 2;
            (u16::from_le_bytes([plane.data[offset], plane.data[offset + 1]]) & 0x3ff) << 6
        };
        let chroma_row_bytes = chroma_width * 4;
        // SAFETY: the buffer is locked while it is written, each row write stays inside the row
        // its plane reports, and the buffer's size and planes are checked first.
        unsafe {
            let (owned, buffer) = self.locked_buffer(width, height)?;
            let planes = [0, 1].map(|plane| {
                (
                    CVPixelBufferGetBaseAddressOfPlane(buffer, plane),
                    CVPixelBufferGetBytesPerRowOfPlane(buffer, plane),
                )
            });
            let [(luma_base, luma_stride), (chroma_base, chroma_stride)] = planes;
            if CVPixelBufferGetPlaneCount(buffer) != 2
                || luma_base.is_null()
                || chroma_base.is_null()
                || luma_stride < width * 2
                || chroma_stride < chroma_row_bytes
            {
                CVPixelBufferUnlockBaseAddress(buffer, 0);
                return Err(codec(
                    "the VideoToolbox pixel buffer is not 10-bit biplanar YCbCr",
                ));
            }
            for row in 0..height {
                let from = source_row(row, height);
                let target =
                    std::slice::from_raw_parts_mut(luma_base.add(row * luma_stride), width * 2);
                for (column, to) in target.chunks_exact_mut(2).enumerate() {
                    to.copy_from_slice(&sample(luma, from, column).to_le_bytes());
                }
            }
            for row in 0..chroma_height {
                let from = source_row(row, chroma_height);
                let target = std::slice::from_raw_parts_mut(
                    chroma_base.add(row * chroma_stride),
                    chroma_row_bytes,
                );
                for (column, to) in target.chunks_exact_mut(4).enumerate() {
                    to[..2].copy_from_slice(&sample(cb, from, column).to_le_bytes());
                    to[2..].copy_from_slice(&sample(cr, from, column).to_le_bytes());
                }
            }
            CVPixelBufferUnlockBaseAddress(buffer, 0);
            Ok(owned)
        }
    }

    /// A `width` by `height` pixel buffer from the session's pool, locked for writing.
    ///
    /// # Safety
    ///
    /// The caller unlocks the buffer before returning it.
    unsafe fn locked_buffer(
        &self,
        width: usize,
        height: usize,
    ) -> Result<(Owned, CVPixelBufferRef)> {
        // SAFETY: the session is valid, and the buffer is owned before anything can fail.
        unsafe {
            let pool = VTCompressionSessionGetPixelBufferPool(self.session);
            if pool.is_null() {
                return Err(codec("the VideoToolbox encoder has no pixel buffer pool"));
            }
            let mut buffer: CVPixelBufferRef = ptr::null_mut();
            let status = CVPixelBufferPoolCreatePixelBuffer(ptr::null(), pool, &mut buffer);
            if status != 0 || buffer.is_null() {
                return Err(codec(format!(
                    "could not allocate a VideoToolbox pixel buffer (CVReturn {status})"
                )));
            }
            let owned = Owned(buffer.cast_const());
            if CVPixelBufferGetWidth(buffer) != width || CVPixelBufferGetHeight(buffer) != height {
                return Err(codec("the VideoToolbox pixel buffer has the wrong size"));
            }
            if CVPixelBufferLockBaseAddress(buffer, 0) != 0 {
                return Err(codec("could not lock the VideoToolbox pixel buffer"));
            }
            Ok((owned, buffer))
        }
    }

    /// Hands one pixel buffer to the session at `tick`, in the configured timescale.
    fn submit(&self, buffer: &Owned, tick: i64, key_frame: bool) -> Result<()> {
        let timescale = i32::try_from(self.configuration.timescale)
            .map_err(|_| limit("timescale exceeds VideoToolbox's range"))?;
        let pts = CMTime {
            value: tick,
            timescale,
            flags: CM_TIME_VALID,
            epoch: 0,
        };
        let duration = CMTime {
            value: i64::from(self.configuration.frame_duration),
            ..pts
        };
        // SAFETY: the session and buffer are valid; the session retains the buffer for as long
        // as it needs it, and the frame options only for the call.
        let status = unsafe {
            let options = key_frame
                .then(|| dictionary(&[(kVTEncodeFrameOptionKey_ForceKeyFrame, kCFBooleanTrue)]));
            VTCompressionSessionEncodeFrame(
                self.session,
                buffer.0.cast_mut(),
                pts,
                duration,
                options.as_ref().map_or(ptr::null(), |options| options.0),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if status != 0 {
            return Err(codec(format!(
                "VideoToolbox rejected a frame (OSStatus {status})"
            )));
        }
        Ok(())
    }

    /// Blocks until every submitted frame has been through the output callback.
    fn complete(&self) -> Result<()> {
        // SAFETY: the session is valid.
        let status = unsafe { VTCompressionSessionCompleteFrames(self.session, CM_TIME_INVALID) };
        if status != 0 {
            return Err(codec(format!(
                "VideoToolbox could not finish frames (OSStatus {status})"
            )));
        }
        Ok(())
    }

    fn take_outputs(&self) -> Vec<Output> {
        std::mem::take(
            &mut *self
                .shared
                .outputs
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        )
    }

    /// Turns whatever the callback has queued into samples, returning every one whose duration
    /// is now known.
    fn collect(&mut self) -> Result<Vec<EncodedSample>> {
        let mut samples = Vec::new();
        for output in self.take_outputs() {
            let picture = match output {
                Output::Picture(picture) => picture,
                // Its time is covered by the sample before it; see the module notes.
                Output::Dropped => continue,
                Output::Failed(error) => return Err(codec(error)),
            };
            let (data, is_sync) = match &self.declared {
                Declared::Nal(declared) => {
                    let name = codec_name(self.configuration.codec);
                    let mut sets = picture.parameter_sets;
                    let data = reframe_length_prefixed(&picture.data, &mut sets)
                        .ok_or_else(|| {
                            codec(format!(
                                "VideoToolbox returned a malformed {name} access unit"
                            ))
                        })?
                        .data;
                    if !declared.contains_all(&sets) {
                        return Err(codec(format!(
                            "VideoToolbox changed its {name} parameter sets after the stream was declared"
                        )));
                    }
                    (data, picture.is_sync)
                }
                Declared::Vp9 { vpcc, level } => {
                    // Only a key frame makes a VP9 sample a sync sample.
                    let key = zvidlib_vp9_syntax::key_frame_vpcc(&picture.data, *level);
                    if key.as_ref().is_some_and(|key| key != vpcc) {
                        return Err(codec(
                            "VideoToolbox changed its VP9 color signaling after the stream was declared",
                        ));
                    }
                    (picture.data, key.is_some())
                }
                Declared::Av1(track) => match track.sample(&picture.data)? {
                    // Only a shown key frame makes an AV1 sample a sync sample.
                    Some(sample) => (sample.data, sample.is_sync),
                    // A unit with no frame in it still covers its time; see the module notes.
                    None => continue,
                },
            };
            if data.len() as u64 > self.limits.max_allocation_bytes {
                return Err(limit(format!(
                    "{} sample exceeds configured allocation limit",
                    self.name()
                )));
            }
            // The stream timestamp, undoing the one-frame offset every frame was submitted at.
            let mut tick = self.ticks(picture.pts)? - i64::from(self.configuration.frame_duration);
            if tick < 0 {
                // The priming frame's own sample, already accounted for.
                continue;
            }
            if !self.emitted && self.pending.is_none() {
                // The stream opens at zero even if its first frame was dropped; this picture
                // covers the gap.
                tick = 0;
            }
            if let Some(mut previous) = self.pending.take() {
                previous.duration = u32::try_from(tick - previous.dts)
                    .ok()
                    .filter(|duration| *duration > 0)
                    .ok_or_else(|| codec("VideoToolbox returned frames out of order"))?;
                samples.push(previous);
            }
            self.pending = Some(EncodedSample {
                data,
                dts: tick,
                pts: tick,
                duration: self.configuration.frame_duration,
                is_sync,
                dependency: if is_sync {
                    SampleDependency::INDEPENDENT
                } else {
                    SampleDependency::DEPENDENT
                },
            });
        }
        self.emitted |= !samples.is_empty();
        Ok(samples)
    }

    /// `time` in the configured timescale.
    fn ticks(&self, time: CMTime) -> Result<i64> {
        let timescale = i64::from(self.configuration.timescale);
        if time.flags & CM_TIME_VALID == 0 || time.timescale <= 0 {
            return Err(codec("VideoToolbox returned a frame without a timestamp"));
        }
        if i64::from(time.timescale) == timescale {
            return Ok(time.value);
        }
        let scaled = i128::from(time.value) * i128::from(timescale) / i128::from(time.timescale);
        i64::try_from(scaled).map_err(|_| limit("timeline overflows"))
    }

    fn check_frame(&self, frame: &VideoFrame) -> Result<()> {
        if frame.dimensions != self.configuration.coded_dimensions
            || frame.pixel_format != self.configuration.input_format
            || frame.color_range != self.configuration.color_range
        {
            return Err(invalid_input(
                "input frame does not match the configured size and format",
            ));
        }
        Ok(())
    }
}

impl VideoEncoder for VideoToolboxEncoder {
    fn config(&self) -> &EncoderConfig {
        &self.config
    }

    fn implementation(&self) -> CodecImplementation {
        // Session creation required a hardware encoder and checked it got one.
        CodecImplementation::Hardware
    }

    fn backend_name(&self) -> &str {
        match self.configuration.codec {
            Codec::Vp9 => "VideoToolbox VP9",
            Codec::Av1 => "VideoToolbox AV1",
            Codec::H264 => "VideoToolbox H.264",
            _ => "VideoToolbox HEVC",
        }
    }

    fn format(&self) -> VideoEncoderFormat {
        VideoEncoderFormat {
            dimensions: self.configuration.coded_dimensions,
            pixel_format: self.configuration.input_format,
        }
    }

    fn encode<'a>(
        &'a mut self,
        index: FrameIndex,
        source: FrameSource<'a>,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move {
            if self.finished {
                return Err(Error::new(
                    ErrorKind::InvalidState,
                    format!("{} encoder has already been finished", self.name()),
                ));
            }
            if index.0 != self.next_index {
                return Err(invalid_input(format!(
                    "{} encoder frame indexes must be consecutive and start at zero",
                    self.name()
                )));
            }
            let source = match source {
                FrameSource::Cpu(source) => source,
                FrameSource::Graphics(_) => {
                    return Err(unsupported(format!(
                        "the VideoToolbox {} encoder requires a CPU frame source",
                        self.name()
                    )));
                }
            };
            self.check_frame(source.frame)?;
            let buffer = self.pixel_buffer(source.frame, source.orientation)?;
            // One frame duration later than the stream timestamp; see the module notes.
            let tick = index
                .0
                .checked_add(1)
                .and_then(|frames| frames.checked_mul(u64::from(self.configuration.frame_duration)))
                .and_then(|tick| i64::try_from(tick).ok())
                .ok_or_else(|| limit("timeline overflows"))?;
            self.submit(&buffer, tick, index.0 == 0)?;
            self.next_index += 1;
            self.collect()
        })
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move {
            if self.finished {
                return Ok(Vec::new());
            }
            self.complete()?;
            let mut samples = self.collect()?;
            self.finished = true;
            if let Some(mut last) = self.pending.take() {
                // Stretched to the end of the input, over any frames dropped after it.
                let end = self
                    .next_index
                    .checked_mul(u64::from(self.configuration.frame_duration))
                    .and_then(|end| i64::try_from(end).ok())
                    .ok_or_else(|| limit("timeline overflows"))?;
                last.duration = u32::try_from(end - last.dts)
                    .ok()
                    .filter(|duration| *duration > 0)
                    .ok_or_else(|| codec("VideoToolbox returned a frame past the end"))?;
                samples.push(last);
            }
            if self.next_index > 0 && !self.emitted && samples.is_empty() {
                return Err(codec("VideoToolbox dropped every frame"));
            }
            self.emitted |= !samples.is_empty();
            Ok(samples)
        })
    }
}

impl Drop for VideoToolboxEncoder {
    fn drop(&mut self) {
        // SAFETY: invalidating tears the session down without waiting for frames it has not
        // emitted - the cancellation path - and no callback runs after it returns, so the refcon's
        // reference to `shared` can be released.
        unsafe {
            VTCompressionSessionInvalidate(self.session);
            CFRelease(self.session.cast_const());
            drop(Arc::from_raw(Arc::as_ptr(&self.shared)));
        }
    }
}

unsafe extern "C" fn on_output(
    refcon: *mut c_void,
    _frame_refcon: *mut c_void,
    status: OSStatus,
    flags: u32,
    sample: CMSampleBufferRef,
) {
    // SAFETY: `refcon` is the encoder's strong reference to its queue, alive while the session is.
    let shared = unsafe { &*refcon.cast_const().cast::<Shared>() };
    let output = if status != 0 {
        Output::Failed(format!("VideoToolbox encode failed (OSStatus {status})"))
    } else if sample.is_null() || flags & FRAME_DROPPED != 0 {
        Output::Dropped
    } else {
        // SAFETY: the sample buffer is valid for the duration of the callback.
        unsafe { read_sample(sample, shared.nal) }
    };
    shared
        .outputs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(output);
}

/// Copies an encoded sample, and for HEVC or H.264 the parameter sets it declares, out of its
/// buffer.
unsafe fn read_sample(sample: CMSampleBufferRef, nal: Option<NalCodec>) -> Output {
    // SAFETY: the caller passes a valid sample buffer, and everything read from it is copied
    // before the callback returns.
    unsafe {
        let parameter_sets = match nal {
            Some(nal) => match read_parameter_sets(sample, nal) {
                Ok(sets) => sets,
                Err(error) => return Output::Failed(error),
            },
            None => ParameterSets::default(),
        };
        let block = CMSampleBufferGetDataBuffer(sample);
        if block.is_null() {
            return Output::Failed("VideoToolbox returned a sample without data".into());
        }
        let length = CMBlockBufferGetDataLength(block);
        let mut data = vec![0_u8; length];
        let status = CMBlockBufferCopyDataBytes(block, 0, length, data.as_mut_ptr().cast());
        if status != 0 {
            return Output::Failed(format!(
                "could not copy VideoToolbox output (OSStatus {status})"
            ));
        }
        let mut is_sync = true;
        let attachments = CMSampleBufferGetSampleAttachmentsArray(sample, 0);
        if !attachments.is_null() && CFArrayGetCount(attachments) > 0 {
            let first = CFArrayGetValueAtIndex(attachments, 0);
            let not_sync = CFDictionaryGetValue(first, kCMSampleAttachmentKey_NotSync);
            is_sync = not_sync.is_null() || CFBooleanGetValue(not_sync) == 0;
        }
        Output::Picture(Picture {
            data,
            pts: CMSampleBufferGetPresentationTimeStamp(sample),
            is_sync,
            parameter_sets,
        })
    }
}

/// The HEVC or H.264 parameter sets an encoded sample's format description declares.
unsafe fn read_parameter_sets(
    sample: CMSampleBufferRef,
    nal: NalCodec,
) -> std::result::Result<ParameterSets, String> {
    let (get_parameter_set, name): (ParameterSetGetter, &str) = match nal {
        NalCodec::Hevc => (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex, "HEVC"),
        NalCodec::H264 => (CMVideoFormatDescriptionGetH264ParameterSetAtIndex, "H.264"),
    };
    // SAFETY: the caller passes a valid sample buffer, and every set is copied out of it.
    unsafe {
        let mut parameter_sets = ParameterSets::new(nal);
        let description = CMSampleBufferGetFormatDescription(sample);
        if description.is_null() {
            return Err(format!("VideoToolbox returned {name} without a format"));
        }
        let mut count = 0_usize;
        let mut header_length = 0_i32;
        let status = get_parameter_set(
            description,
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut count,
            &mut header_length,
        );
        if status != 0 {
            return Err(format!(
                "VideoToolbox {name} format has no parameter sets (OSStatus {status})"
            ));
        }
        if header_length != 4 {
            return Err(format!(
                "VideoToolbox {name} uses {header_length}-byte NAL lengths instead of 4"
            ));
        }
        for index in 0..count {
            let mut set = ptr::null();
            let mut size = 0_usize;
            if get_parameter_set(
                description,
                index,
                &mut set,
                &mut size,
                ptr::null_mut(),
                ptr::null_mut(),
            ) == 0
                && !set.is_null()
            {
                parameter_sets.collect(std::slice::from_raw_parts(set, size));
            }
        }
        Ok(parameter_sets)
    }
}

/// `CMVideoFormatDescriptionGetHEVCParameterSetAtIndex` or its H.264 counterpart, which share a
/// signature.
type ParameterSetGetter = unsafe extern "C" fn(
    CMFormatDescriptionRef,
    usize,
    *mut *const u8,
    *mut usize,
    *mut usize,
    *mut i32,
) -> OSStatus;

/// The chroma plane size of a `width` by `height` frame of the planar YUV `format`: half width
/// and height for 4:2:0, half width for 4:2:2, and full size for 4:4:4.
fn chroma_size(format: PixelFormat, width: usize, height: usize) -> (usize, usize) {
    let (_, sub_x, sub_y) = format.high_bit_depth_yuv().unwrap_or((10, true, true));
    (width >> usize::from(sub_x), height >> usize::from(sub_y))
}

/// An owned Core Foundation object, released on drop.
struct Owned(CFTypeRef);

impl Drop for Owned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: this holds the only reference it was created with.
            unsafe { CFRelease(self.0) };
        }
    }
}

fn number_i32(value: i32) -> Owned {
    // SAFETY: CFNumberCreate copies the value.
    Owned(unsafe { CFNumberCreate(ptr::null(), CF_NUMBER_SINT32, (&raw const value).cast()) })
}

fn number_f64(value: f64) -> Owned {
    // SAFETY: CFNumberCreate copies the value.
    Owned(unsafe { CFNumberCreate(ptr::null(), CF_NUMBER_FLOAT64, (&raw const value).cast()) })
}

/// # Safety
///
/// Every key and value must be a valid CF object.
unsafe fn dictionary(entries: &[(CFStringRef, CFTypeRef)]) -> Owned {
    // SAFETY: the dictionary retains its keys and values; the caller vouches for them.
    unsafe {
        let dictionary = CFDictionaryCreateMutable(
            ptr::null(),
            0,
            (&raw const kCFTypeDictionaryKeyCallBacks).cast(),
            (&raw const kCFTypeDictionaryValueCallBacks).cast(),
        );
        for &(key, value) in entries {
            CFDictionarySetValue(dictionary, key, value);
        }
        Owned(dictionary.cast_const())
    }
}

/// `{ RequireHardwareAcceleratedVideoEncoder: true }`, so VideoToolbox never substitutes its
/// software encoder for a caller that was told it would get hardware.
unsafe fn hardware_specification() -> Owned {
    // SAFETY: both are framework constants.
    unsafe {
        dictionary(&[(
            kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder,
            kCFBooleanTrue,
        )])
    }
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}

fn invalid_input(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

fn limit(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dimensions(width: u32, height: u32) -> VideoDimensions {
        VideoDimensions::new(width, height, &Limits::default()).unwrap()
    }

    #[test]
    fn range_extensions_availability_depends_on_the_input_format() {
        let size = dimensions(256, 144);
        // A Range Extensions profile is only ever answered by input format.
        assert!(!is_profile_available(
            Codec::Hevc,
            CodecProfile::HevcRext,
            size
        ));
        // VideoToolbox has no 12-bit profile, and 4:2:0 is Main or Main 10.
        for format in [
            PixelFormat::Yuv420p12,
            PixelFormat::Yuv422p12,
            PixelFormat::Yuv444p12,
            PixelFormat::Yuv420p10,
            PixelFormat::Yuv420p8,
        ] {
            assert_eq!(RextProfile::of(format), None, "{format:?}");
            assert!(!is_rext_available(format, size), "{format:?}");
        }
        for (format, profile, chroma, depth, buffer) in [
            (PixelFormat::Yuv422p10, RextProfile::Main422_10, 2, 10, X422),
            (PixelFormat::Yuv444p10, RextProfile::Main444_10, 3, 10, X444),
            (PixelFormat::Rgba8, RextProfile::Main444, 3, 8, BGRA),
            (PixelFormat::Bgra8, RextProfile::Main444, 3, 8, BGRA),
        ] {
            assert_eq!(RextProfile::of(format), Some(profile));
            assert_eq!(
                (profile.chroma_format_idc(), profile.bit_depth()),
                (chroma, depth)
            );
            assert_eq!(buffer_format(format), buffer);
            assert!(!profile.profile_level().0.is_null());
        }
        assert_eq!(chroma_size(PixelFormat::Yuv420p10, 8, 4), (4, 2));
        assert_eq!(chroma_size(PixelFormat::Yuv422p10, 8, 4), (4, 4));
        assert_eq!(chroma_size(PixelFormat::Yuv444p10, 8, 4), (8, 4));
    }

    /// The Main 4:2:2 10 level built at runtime is the framework's own
    /// constant, so a hardware encoder that lists it is matched.
    #[test]
    fn the_runtime_profile_level_equals_the_framework_constant() {
        let level = RextProfile::Main422_10.profile_level();
        // SAFETY: a framework constant and a live string.
        assert_ne!(
            unsafe { CFEqual(level.0, kVTProfileLevel_HEVC_Main10_AutoLevel) },
            1
        );
        let main10 = {
            let name = b"HEVC_Main10_AutoLevel";
            // SAFETY: valid UTF-8 for the length given.
            Owned(unsafe {
                CFStringCreateWithBytes(
                    ptr::null(),
                    name.as_ptr(),
                    name.len() as isize,
                    CF_STRING_ENCODING_UTF8,
                    0,
                )
            })
        };
        // SAFETY: as above.
        assert_eq!(
            unsafe { CFEqual(main10.0, kVTProfileLevel_HEVC_Main10_AutoLevel) },
            1
        );
    }
}
