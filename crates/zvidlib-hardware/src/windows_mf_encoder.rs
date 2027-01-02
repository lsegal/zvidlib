//! Windows Media Foundation HEVC Main, Main 10 and Range Extensions, H.264, VP9 profile 0 and AV1
//! Main encode: the GPU
//! vendor's hardware MFT when one is registered (NVENC, Quick Sync, AMF), else,
//! for HEVC, Microsoft's software HEVC MFT from the HEVC Video Extensions, and
//! for H.264, the software H.264 MFT Windows ships.
//!
//! Each encoder runs on its own worker thread, as the Media Foundation decoder
//! in [`super::windows_mf`] does, so the MFT lives in a multithreaded COM
//! apartment of its own whatever apartment the caller's thread is in.
//!
//! The MFT is set up for real-time capture: constant frame rate, a target
//! bitrate, a caller-chosen keyframe interval, no B-frames (so output order is
//! input order and every sample's DTS equals its PTS) and low latency. Hardware
//! MFTs are asynchronous and are driven through their event queue; software
//! ones are synchronous. HEVC and H.264 output is Annex B, so each access unit
//! is reframed with four-byte lengths and its parameter sets are moved into the
//! `hvcC` or `avcC`, which has to exist before the first frame is submitted and is
//! therefore taken from the MFT's sequence header or, for an MFT that does not
//! publish one, from a one-frame probe encode. VP9 output is already one chunk
//! a sample, and its `vpcC` always comes from a probe encode's key frame, since
//! only the bitstream says which color space the MFT signals. VP9 is rate
//! controlled by quality, from the `base_q_idx` the native VP9 encoder takes,
//! rather than to a bitrate.
//!
//! AV1 (8-bit 4:2:0 Main, from the hardware MFTs of NVENC, Quick Sync and AMF)
//! is rate controlled by quality the same way, from the native AV1 encoder's
//! `base_q_idx`. Its `av1C` is built from the sequence header of a probe
//! encode's key frame, since an MFT need not publish one on its output type,
//! and every temporal unit loses its temporal delimiter on the way to the
//! track and is held to that sequence header.
//!
//! RGBA and BGRA input is handed to a hardware MFT as ARGB32 when it accepts
//! that, so the color conversion runs on the GPU; everything else is
//! converted to NV12 on the CPU with the same BT.601 studio-swing kernels the
//! native encoder uses.
//!
//! HEVC Main 10 is asked of an MFT as `eAVEncH265VProfile_Main_420_10`, and an
//! MFT that does not offer it refuses that output type, so only the ones that
//! do are used. Its YUV input is P010: `Yuv420p10` keeps its ten bits, moved to
//! the high bits of each word, and RGBA or BGRA the hardware does not convert
//! itself goes through the same 8-bit kernels and is widened. VP9 profile 2
//! is asked for as `eAVEncVP9VProfile_420_10` and fed the same way, and its
//! probe encode's key frame has to be a 10-bit profile 2 one.
//!
//! H.264 High 10 is asked for as `eAVEncH264VProfile_High10` and fed
//! `Yuv420p10` as P010 the same way, and High 4:2:2 as `eAVEncH264VProfile_422`
//! from RGBA or BGRA handed to a hardware MFT as ARGB32, which converts it to
//! 4:2:2 itself; an MFT without the profile refuses the output type.
//! The HEVC Format Range Extensions profiles Main 4:2:2 10, 8-bit Main 4:4:4
//! and Main 4:4:4 10 are asked of the hardware MFTs only, as
//! `eAVEncH265VProfile_Main_422_10`, `_Main_444_8` and `_Main_444_10`, fed
//! `Yuv422p10` as Y210, RGBA or BGRA converted on the CPU at full chroma
//! resolution as AYUV, and `Yuv444p10` as Y410. An MFT that takes the profile
//! but writes a stream whose SPS does not declare it - Main or Main 10, or the
//! wrong chroma format or depth - is refused rather than used.
//!
//! An HEVC stream configured with a [`ColorDescription`] converts RGB input
//! with its matrix instead (BT.709 and BT.2020 non-constant luminance on the
//! CPU, so the samples never depend on which matrix an MFT honors), declares
//! the color on both media types, and rewrites every SPS in the `hvcC` to
//! signal it in the VUI, keeping whatever else the MFT's own VUI carries.
//! Samples carry no parameter sets, so the `hvcC` is the only place a
//! decoder reads the color from.

use std::ffi::c_void;
use std::future::Future;
use std::mem::ManuallyDrop;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use windows::Win32::Media::MediaFoundation::{
    CODECAPI_AVEncCommonMaxBitRate, CODECAPI_AVEncCommonMeanBitRate, CODECAPI_AVEncCommonQuality,
    CODECAPI_AVEncCommonRateControlMode, CODECAPI_AVEncMPVDefaultBPictureCount,
    CODECAPI_AVEncMPVGOPSize, CODECAPI_AVLowLatencyMode, ICodecAPI, IMFActivate, IMFMediaEvent,
    IMFMediaEventGenerator, IMFMediaType, IMFSample, IMFShutdown, IMFTransform, MEError,
    METransformDrainComplete, METransformHaveOutput, METransformNeedInput,
    MF_E_NO_EVENTS_AVAILABLE, MF_E_NOTACCEPTING, MF_E_TRANSFORM_NEED_MORE_INPUT,
    MF_E_TRANSFORM_STREAM_CHANGE, MF_EVENT_FLAG_NO_WAIT, MF_LOW_LATENCY, MF_MT_AVG_BITRATE,
    MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE, MF_MT_INTERLACE_MODE,
    MF_MT_MAJOR_TYPE, MF_MT_MPEG_SEQUENCE_HEADER, MF_MT_MPEG2_PROFILE, MF_MT_PIXEL_ASPECT_RATIO,
    MF_MT_SUBTYPE, MF_MT_TRANSFER_FUNCTION, MF_MT_VIDEO_NOMINAL_RANGE, MF_MT_VIDEO_PRIMARIES,
    MF_MT_YUV_MATRIX, MF_TRANSFORM_ASYNC, MF_TRANSFORM_ASYNC_UNLOCK, MF_VERSION, MFCreateMediaType,
    MFCreateMemoryBuffer, MFCreateSample, MFMediaType_Video, MFNominalRange_16_235,
    MFSampleExtension_CleanPoint, MFShutdown, MFStartup, MFT_CATEGORY_VIDEO_ENCODER, MFT_ENUM_FLAG,
    MFT_ENUM_FLAG_HARDWARE, MFT_ENUM_FLAG_SORTANDFILTER, MFT_ENUM_FLAG_SYNCMFT,
    MFT_FRIENDLY_NAME_Attribute, MFT_MESSAGE_COMMAND_DRAIN, MFT_MESSAGE_COMMAND_FLUSH,
    MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, MFT_MESSAGE_NOTIFY_END_OF_STREAM,
    MFT_MESSAGE_NOTIFY_END_STREAMING, MFT_MESSAGE_NOTIFY_START_OF_STREAM, MFT_OUTPUT_DATA_BUFFER,
    MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES, MFT_OUTPUT_STREAM_PROVIDES_SAMPLES,
    MFT_REGISTER_TYPE_INFO, MFTEnumEx, MFVideoFormat_ARGB32, MFVideoFormat_AV1, MFVideoFormat_AYUV,
    MFVideoFormat_H264, MFVideoFormat_HEVC, MFVideoFormat_NV12, MFVideoFormat_P010,
    MFVideoFormat_VP90, MFVideoFormat_Y210, MFVideoFormat_Y410, MFVideoInterlace_Progressive,
    MFVideoPrimaries_BT470_2_SysBG, MFVideoPrimaries_BT709, MFVideoPrimaries_BT2020,
    MFVideoPrimaries_SMPTE170M, MFVideoTransFunc_709, MFVideoTransFunc_2020, MFVideoTransFunc_2084,
    MFVideoTransFunc_HLG, MFVideoTransferMatrix_BT601, MFVideoTransferMatrix_BT709,
    MFVideoTransferMatrix_BT2020_10, eAVEncAV1VProfile_Main_420_8,
    eAVEncCommonRateControlMode_PeakConstrainedVBR, eAVEncCommonRateControlMode_Quality,
    eAVEncH264VProfile_422, eAVEncH264VProfile_Base, eAVEncH264VProfile_High,
    eAVEncH264VProfile_High10, eAVEncH264VProfile_Main, eAVEncH265VProfile_Main_420_8,
    eAVEncH265VProfile_Main_420_10, eAVEncH265VProfile_Main_422_10, eAVEncH265VProfile_Main_444_8,
    eAVEncH265VProfile_Main_444_10, eAVEncVP9VProfile_420_8, eAVEncVP9VProfile_420_10,
};
use windows::Win32::System::Com::{
    COINIT_MULTITHREADED, CoInitializeEx, CoTaskMemFree, CoUninitialize,
};
use windows::Win32::System::Variant::VARIANT;
use windows::core::{GUID, HRESULT, Interface, PWSTR};

use super::annexb::{self, NalCodec, ParameterSets};
use super::av1::Av1EncodedTrack;
use crate::{
    Codec, CodecImplementation, CodecProfile, ColorDescription, ColorRange, EncodedSample,
    EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, FrameSource, Limits, Orientation,
    PixelFormat, Result, SampleDependency, VideoEncoder, VideoEncoderFormat,
};
use zvidlib_color::colorconv;

/// How long an asynchronous MFT may go without raising an event while this
/// backend is waiting on one before the encoder is reported as lost. A
/// healthy hardware encoder answers within a frame; the allowance is for the
/// first frame of a session, which can include driver initialization.
const STALL_TIMEOUT: Duration = Duration::from_secs(10);

/// How often a wait on an asynchronous MFT looks for its next event and for
/// cancellation.
const POLL_INTERVAL: Duration = Duration::from_micros(500);

/// Media Foundation sample times are in 100-nanosecond units.
const HNS_PER_SECOND: i128 = 10_000_000;

/// Which class of registered MFT to use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MftClass {
    /// The GPU vendor's asynchronous hardware encoder.
    Hardware,
    /// Microsoft's synchronous software encoder.
    Software,
}

impl MftClass {
    fn enum_flags(self) -> MFT_ENUM_FLAG {
        match self {
            Self::Hardware => MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER,
            Self::Software => MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_SORTANDFILTER,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Hardware => "hardware",
            Self::Software => "software",
        }
    }
}

/// The compressed format an MFT is asked to produce.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputFormat {
    /// HEVC Main, rate controlled to [`Settings::bits_per_second`].
    Hevc,
    /// HEVC Main 10, rate controlled to [`Settings::bits_per_second`].
    HevcMain10,
    /// H.264 in the given Baseline, Main, High, High 10 or High 4:2:2
    /// profile, rate controlled to [`Settings::bits_per_second`].
    H264(CodecProfile),
    /// VP9 profile 0, rate controlled to [`Settings::quality`].
    Vp9,
    /// AV1 Main, 8-bit 4:2:0, rate controlled to [`Settings::quality`].
    Av1,
    /// VP9 profile 2 at 10 bits, rate controlled to [`Settings::quality`].
    Vp9Profile2,
    /// HEVC Main 4:2:2 10, a Format Range Extensions profile, rate controlled
    /// to [`Settings::bits_per_second`].
    HevcMain422_10,
    /// 8-bit HEVC Main 4:4:4, rate controlled to [`Settings::bits_per_second`].
    HevcMain444,
    /// HEVC Main 4:4:4 10, rate controlled to [`Settings::bits_per_second`].
    HevcMain444_10,
}

impl OutputFormat {
    fn subtype(self) -> GUID {
        match self {
            Self::Hevc
            | Self::HevcMain10
            | Self::HevcMain422_10
            | Self::HevcMain444
            | Self::HevcMain444_10 => MFVideoFormat_HEVC,
            Self::H264(_) => MFVideoFormat_H264,
            Self::Vp9 | Self::Vp9Profile2 => MFVideoFormat_VP90,
            Self::Av1 => MFVideoFormat_AV1,
        }
    }

    /// `MF_MT_MPEG2_PROFILE`.
    fn profile(self) -> u32 {
        match self {
            Self::Hevc => eAVEncH265VProfile_Main_420_8.0 as u32,
            Self::HevcMain10 => eAVEncH265VProfile_Main_420_10.0 as u32,
            Self::H264(CodecProfile::H264Baseline) => eAVEncH264VProfile_Base.0 as u32,
            Self::H264(CodecProfile::H264Main) => eAVEncH264VProfile_Main.0 as u32,
            Self::H264(CodecProfile::H264High10) => eAVEncH264VProfile_High10.0 as u32,
            Self::H264(CodecProfile::H264High422) => eAVEncH264VProfile_422.0 as u32,
            Self::H264(_) => eAVEncH264VProfile_High.0 as u32,
            Self::Vp9 => eAVEncVP9VProfile_420_8.0 as u32,
            Self::Av1 => eAVEncAV1VProfile_Main_420_8.0 as u32,
            Self::Vp9Profile2 => eAVEncVP9VProfile_420_10.0 as u32,
            Self::HevcMain422_10 => eAVEncH265VProfile_Main_422_10.0 as u32,
            Self::HevcMain444 => eAVEncH265VProfile_Main_444_8.0 as u32,
            Self::HevcMain444_10 => eAVEncH265VProfile_Main_444_10.0 as u32,
        }
    }

    fn codec(self) -> Codec {
        match self {
            Self::Hevc
            | Self::HevcMain10
            | Self::HevcMain422_10
            | Self::HevcMain444
            | Self::HevcMain444_10 => Codec::Hevc,
            Self::H264(_) => Codec::H264,
            Self::Vp9 | Self::Vp9Profile2 => Codec::Vp9,
            Self::Av1 => Codec::Av1,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Hevc => "HEVC",
            Self::HevcMain10 => "HEVC Main 10",
            Self::H264(CodecProfile::H264High10) => "H.264 High 10",
            Self::H264(CodecProfile::H264High422) => "H.264 High 4:2:2",
            Self::H264(_) => "H.264",
            Self::Vp9 => "VP9",
            Self::Av1 => "AV1",
            Self::Vp9Profile2 => "VP9 profile 2",
            Self::HevcMain422_10 => "HEVC Main 4:2:2 10",
            Self::HevcMain444 => "HEVC Main 4:4:4",
            Self::HevcMain444_10 => "HEVC Main 4:4:4 10",
        }
    }

    /// For a Format Range Extensions profile, the `chroma_format_idc` and
    /// bit depth its stream has to declare.
    fn rext(self) -> Option<(u8, u8)> {
        match self {
            Self::HevcMain422_10 => Some((2, 10)),
            Self::HevcMain444 => Some((3, 8)),
            Self::HevcMain444_10 => Some((3, 10)),
            _ => None,
        }
    }

    /// The NAL unit syntax of the formats framed as NAL units.
    fn nal(self) -> Option<NalCodec> {
        match self {
            Self::Hevc
            | Self::HevcMain10
            | Self::HevcMain422_10
            | Self::HevcMain444
            | Self::HevcMain444_10 => Some(NalCodec::Hevc),
            Self::H264(_) => Some(NalCodec::H264),
            Self::Vp9 | Self::Vp9Profile2 | Self::Av1 => None,
        }
    }
}

/// The encode an MFT is asked for, resolved from a
/// [`crate::VideoEncoderConfig`] by the factory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Settings {
    pub format: OutputFormat,
    pub width: u32,
    pub height: u32,
    pub input_format: PixelFormat,
    pub timescale: u32,
    pub frame_duration: u32,
    /// The target bitrate, or for a stream rate controlled by quality the
    /// nominal bitrate its output type declares.
    pub bits_per_second: u32,
    /// `CODECAPI_AVEncCommonQuality` in `0..=100`, for a stream rate
    /// controlled by quality rather than to [`Self::bits_per_second`].
    pub quality: Option<u32>,
    /// Frames from one keyframe to the next. Nonzero.
    pub keyframe_interval: u32,
    /// The color an HEVC stream signals in its SPS VUI, whose matrix RGB
    /// input is converted with; `None` leaves the stream as the MFT writes
    /// it, converted with BT.601.
    pub color_description: Option<ColorDescription>,
}

impl Settings {
    /// Why this backend cannot take `self`, if it cannot.
    pub fn unsupported_reason(&self) -> Option<String> {
        let name = self.format.name();
        let rgb = &[PixelFormat::Rgba8, PixelFormat::Bgra8][..];
        let (accepted, accepted_name): (&[PixelFormat], &str) = match self.format {
            OutputFormat::H264(CodecProfile::H264High10) => {
                (&[PixelFormat::Yuv420p10], "Yuv420p10")
            }
            OutputFormat::H264(CodecProfile::H264High422) => (rgb, "Rgba8 or Bgra8"),
            OutputFormat::HevcMain10 | OutputFormat::Vp9Profile2 => (
                &[
                    PixelFormat::Rgba8,
                    PixelFormat::Bgra8,
                    PixelFormat::Yuv420p10,
                ],
                "Rgba8, Bgra8 or Yuv420p10",
            ),
            OutputFormat::HevcMain422_10 => (&[PixelFormat::Yuv422p10], "Yuv422p10"),
            OutputFormat::HevcMain444 => (rgb, "Rgba8 or Bgra8"),
            OutputFormat::HevcMain444_10 => (&[PixelFormat::Yuv444p10], "Yuv444p10"),
            _ => (
                &[
                    PixelFormat::Rgba8,
                    PixelFormat::Bgra8,
                    PixelFormat::Yuv420p8,
                ],
                "Rgba8, Bgra8 or Yuv420p8",
            ),
        };
        if !accepted.contains(&self.input_format) {
            return Some(format!(
                "Media Foundation {name} encoding accepts {accepted_name} input"
            ));
        }
        if self.width % 2 != 0 || self.height % 2 != 0 {
            return Some(format!(
                "Media Foundation {name} encoding requires even dimensions"
            ));
        }
        if self.timescale == 0 || self.frame_duration == 0 {
            return Some(format!(
                "{name} encoding requires a nonzero timescale and frame duration"
            ));
        }
        if let Some(color) = self.color_description {
            if self.format.codec() != Codec::Hevc {
                return Some(format!(
                    "Media Foundation {name} encoding cannot signal a color description"
                ));
            }
            if colorconv::matrix_weights(color.matrix_coefficients).is_none() {
                return Some(
                    "Media Foundation HEVC encoding converts RGB input only with the BT.601, \
                     BT.709 or BT.2020 non-constant-luminance matrix coefficients"
                        .into(),
                );
            }
        }
        // A frame shorter than two 100 ns ticks cannot be told apart from its
        // neighbor once Media Foundation rounds its timestamp.
        if i128::from(self.frame_duration) * HNS_PER_SECOND < 2 * i128::from(self.timescale) {
            return Some(format!(
                "Media Foundation {name} encoding requires frames of at least 200 ns"
            ));
        }
        None
    }

    /// `MF_MT_FRAME_RATE`: the frame rate in lowest terms.
    fn frame_rate(&self) -> u64 {
        let divisor = gcd(self.timescale, self.frame_duration);
        (u64::from(self.timescale / divisor) << 32) | u64::from(self.frame_duration / divisor)
    }

    fn frame_size(&self) -> u64 {
        (u64::from(self.width) << 32) | u64::from(self.height)
    }

    /// The Media Foundation time of frame `index`.
    fn sample_time(&self, index: u64) -> i64 {
        let ticks = i128::from(index) * i128::from(self.frame_duration) * HNS_PER_SECOND;
        i64::try_from(ticks / i128::from(self.timescale)).unwrap_or(i64::MAX)
    }

    /// The luma weights RGB input is converted with when they are not
    /// BT.601's: those of a color description's BT.709 or BT.2020 matrix.
    fn matrix_weights(&self) -> Option<(f32, f32)> {
        self.color_description
            .and_then(|color| colorconv::matrix_weights(color.matrix_coefficients).flatten())
    }

    /// The frame a Media Foundation time belongs to, rounding to the nearest.
    fn frame_at(&self, time: i64) -> u64 {
        let per_frame = i128::from(self.frame_duration) * HNS_PER_SECOND;
        let scaled = i128::from(time.max(0)) * i128::from(self.timescale);
        u64::try_from((scaled + per_frame / 2) / per_frame).unwrap_or(u64::MAX)
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

/// The layout the MFT was given for its input, which decides the conversion
/// every frame takes on the caller's thread before it is handed over.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Feed {
    /// 8-bit 4:2:0 with interleaved chroma, converted on the CPU.
    Nv12,
    /// 10-bit 4:2:0 with interleaved chroma, each sample in the high ten bits
    /// of a little-endian word, for Main 10.
    P010,
    /// 32-bit BGRA in memory, converted to YUV by the MFT on the GPU.
    Argb32,
    /// 10-bit packed 4:2:2: Y0, Cb, Y1, Cr little-endian words for each
    /// pair of pixels, each sample in the high ten bits, for Main 4:2:2 10.
    Y210,
    /// 10-bit packed 4:4:4: one little-endian 32-bit word a pixel with Cb in
    /// bits 0-9, Y in 10-19, Cr in 20-29 and alpha in 30-31, for Main 4:4:4
    /// 10.
    Y410,
    /// 8-bit packed 4:4:4: Cr, Cb, Y and alpha bytes a pixel, converted from
    /// RGB on the CPU, for 8-bit Main 4:4:4.
    Ayuv,
}

impl Feed {
    fn subtype(self) -> GUID {
        match self {
            Self::Nv12 => MFVideoFormat_NV12,
            Self::P010 => MFVideoFormat_P010,
            Self::Argb32 => MFVideoFormat_ARGB32,
            Self::Y210 => MFVideoFormat_Y210,
            Self::Y410 => MFVideoFormat_Y410,
            Self::Ayuv => MFVideoFormat_AYUV,
        }
    }

    fn stride(self, width: u32) -> u32 {
        match self {
            Self::Nv12 => width,
            Self::P010 => width * 2,
            Self::Argb32 | Self::Y210 | Self::Y410 | Self::Ayuv => width * 4,
        }
    }

    /// One video-range black frame in this layout.
    fn black(self, width: u32, height: u32) -> Vec<u8> {
        let luma = width as usize * height as usize;
        match self {
            Self::Nv12 => {
                let mut frame = vec![16; luma];
                frame.resize(luma * 3 / 2, 128);
                frame
            }
            // 64 and 512 in the high ten bits of little-endian words.
            Self::P010 => {
                let mut frame = (64_u16 << 6).to_le_bytes().repeat(luma);
                frame.extend((512_u16 << 6).to_le_bytes().repeat(luma / 2));
                frame
            }
            Self::Argb32 => [0, 0, 0, 255].repeat(luma),
            Self::Y210 => [64_u16 << 6, 512 << 6, 64 << 6, 512 << 6]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
                .repeat(luma / 2),
            Self::Y410 => y410(64, 512, 512).to_le_bytes().repeat(luma),
            Self::Ayuv => [128, 128, 16, 255].repeat(luma),
        }
    }

    fn frame_len(self, width: u32, height: u32) -> usize {
        let (width, height) = (width as usize, height as usize);
        match self {
            Self::Nv12 => width * height * 3 / 2,
            Self::P010 => width * height * 3,
            Self::Argb32 | Self::Y210 | Self::Y410 | Self::Ayuv => width * height * 4,
        }
    }
}

/// One Y410 pixel: Cb in bits 0-9, Y in 10-19, Cr in 20-29, opaque alpha in
/// 30-31.
fn y410(y: u16, cb: u16, cr: u16) -> u32 {
    u32::from(cb & 0x3ff) | u32::from(y & 0x3ff) << 10 | u32::from(cr & 0x3ff) << 20 | 3 << 30
}

/// The input layouts to offer an MFT of `class` for `settings`, in order: ARGB32
/// first where a hardware encoder may convert RGB itself, then the 4:2:0 layout
/// of the output's bit depth. H.264 High 4:2:2 has no YUV layout to fall back
/// on, so only a hardware MFT converting RGB itself takes it. Only a BT.601 conversion is left to the MFT: the
/// CPU converts with any other matrix, so the samples match what the stream
/// signals whichever matrix an MFT honors.
fn feeds(settings: &Settings, class: MftClass) -> &'static [Feed] {
    let rgb = matches!(
        settings.input_format,
        PixelFormat::Rgba8 | PixelFormat::Bgra8
    );
    let gpu_rgb = rgb && class == MftClass::Hardware && settings.matrix_weights().is_none();
    match (settings.format, gpu_rgb) {
        (OutputFormat::H264(CodecProfile::H264High422), true) => &[Feed::Argb32],
        (OutputFormat::H264(CodecProfile::H264High422), false) => &[],
        (
            OutputFormat::HevcMain10
            | OutputFormat::Vp9Profile2
            | OutputFormat::H264(CodecProfile::H264High10),
            true,
        ) => &[Feed::Argb32, Feed::P010],
        (
            OutputFormat::HevcMain10
            | OutputFormat::Vp9Profile2
            | OutputFormat::H264(CodecProfile::H264High10),
            false,
        ) => &[Feed::P010],
        // The Range Extensions layouts are always converted on the CPU, so
        // the chroma is never subsampled by an MFT that took ARGB32.
        (OutputFormat::HevcMain422_10, _) => &[Feed::Y210],
        (OutputFormat::HevcMain444, _) => &[Feed::Ayuv],
        (OutputFormat::HevcMain444_10, _) => &[Feed::Y410],
        (_, true) => &[Feed::Argb32, Feed::Nv12],
        (_, false) => &[Feed::Nv12],
    }
}

/// Sets `transform`'s output type for `settings`, profile included, and then
/// the first input layout from [`feeds`] it accepts, returning that layout.
/// An MFT that does not offer the profile refuses the output type here.
fn negotiate(transform: &IMFTransform, class: MftClass, settings: &Settings) -> Result<Feed> {
    let output = video_type(settings, settings.format.subtype())?;
    // SAFETY: plain Media Foundation calls on objects this thread owns.
    unsafe {
        set(
            output.SetUINT32(&MF_MT_AVG_BITRATE, settings.bits_per_second),
            "bitrate",
        )?;
        set(
            output.SetUINT32(&MF_MT_MPEG2_PROFILE, settings.format.profile()),
            "profile",
        )?;
        if settings.color_description.is_some() {
            set_color(&output, settings)?;
        }
        transform
            .SetOutputType(0, &output, 0)
            .map_err(|error| windows_error("encoder rejected the output format", error))?;
    }
    let mut last = None;
    for &feed in feeds(settings, class) {
        let input = video_type(settings, feed.subtype())?;
        // SAFETY: plain Media Foundation calls on objects this thread owns.
        let result = unsafe {
            // Positive: top-down rows, packed with no padding.
            set(
                input.SetUINT32(&MF_MT_DEFAULT_STRIDE, feed.stride(settings.width)),
                "input stride",
            )?;
            // The crate's decoder, like its encoder, is BT.601 studio
            // swing throughout, so an encoder converting RGB itself has
            // to be asked for the same matrix. A color description's
            // matrix replaces it.
            set_color(&input, settings)?;
            transform.SetInputType(0, &input, 0)
        };
        match result {
            Ok(()) => return Ok(feed),
            Err(error) => last = Some(error),
        }
    }
    match last {
        Some(error) => Err(windows_error("encoder rejected the input format", error)),
        None => Err(Error::new(
            ErrorKind::Unsupported,
            format!(
                "no input layout can feed a {} {} encoder this input",
                class.label(),
                settings.format.name()
            ),
        )),
    }
}

/// Whether an MFT of `class` can take `settings`, by configuring one.
pub fn probe(settings: Settings, class: MftClass) -> Result<()> {
    run_on_mf_thread("zvidlib-mf-encode-probe", move || {
        let mut reasons = Vec::new();
        for activate in candidates(class, settings.format)? {
            let name = friendly_name(&activate);
            match Mft::open(activate, class, &settings) {
                Ok(_) => return Ok(()),
                Err(error) => reasons.push(format!("{name}: {}", error.message())),
            }
        }
        Err(unavailable(class, settings.format, reasons))
    })
}

/// Creates an encoder on the first MFT of `class` that accepts `settings`.
pub fn create(
    settings: Settings,
    class: MftClass,
    limits: &Limits,
) -> Result<Box<dyn VideoEncoder>> {
    let payload = u64::from(settings.width) * u64::from(settings.height) * 4;
    if settings.width > limits.max_width
        || settings.height > limits.max_height
        || payload > limits.max_allocation_bytes
    {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            format!(
                "{} frame exceeds configured allocation limit",
                settings.format.name()
            ),
        ));
    }
    MfVideoEncoder::spawn(settings, class, *limits)
        .map(|encoder| Box::new(encoder) as Box<dyn VideoEncoder>)
}

/// The implementation of the first of `classes`, in order, whose MFT can take `settings`.
pub fn first_capable(settings: Settings, classes: &[MftClass]) -> Option<CodecImplementation> {
    classes
        .iter()
        .find(|&&class| probe(settings, class).is_ok())
        .map(|class| match class {
            MftClass::Hardware => CodecImplementation::Hardware,
            MftClass::Software => CodecImplementation::Software,
        })
}

/// Creates an encoder on the first of `classes`, in order, that accepts `settings`. When none
/// does, the error says `what` is unavailable and why each class refused.
pub fn create_first(
    settings: Settings,
    classes: &[MftClass],
    limits: &Limits,
    what: &str,
) -> Result<Box<dyn VideoEncoder>> {
    let mut reasons = Vec::new();
    for &class in classes {
        match create(settings, class, limits) {
            Ok(encoder) => return Ok(encoder),
            Err(error) => reasons.push(error.message().to_owned()),
        }
    }
    Err(Error::new(
        ErrorKind::Unsupported,
        format!("{what} is unavailable ({})", reasons.join("; ")),
    ))
}

/// Runs `work` on a fresh thread with COM and Media Foundation started.
fn run_on_mf_thread<T: Send + 'static>(
    name: &str,
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    let (done_tx, done_rx) = sync_channel(1);
    thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let result = MfRuntime::start().and_then(|_runtime| work());
            let _ = done_tx.send(result);
        })
        .map_err(|error| codec(format!("could not start Media Foundation thread: {error}")))?;
    done_rx
        .recv()
        .map_err(|_| codec("Media Foundation thread stopped unexpectedly"))?
}

fn unavailable(class: MftClass, format: OutputFormat, reasons: Vec<String>) -> Error {
    let detail = if reasons.is_empty() {
        "none is installed".to_owned()
    } else {
        reasons.join("; ")
    };
    Error::new(
        ErrorKind::Unsupported,
        format!(
            "no {} Media Foundation {} encoder accepts this configuration ({detail})",
            class.label(),
            format.name()
        ),
    )
}

/// Registered encoders of `class` that produce `format`, best first.
fn candidates(class: MftClass, format: OutputFormat) -> Result<Vec<IMFActivate>> {
    let output = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: format.subtype(),
    };
    let mut list: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut count = 0u32;
    // SAFETY: the out pointers are valid, and the array MFTEnumEx allocates is
    // read within its reported length and then freed.
    unsafe {
        MFTEnumEx(
            MFT_CATEGORY_VIDEO_ENCODER,
            class.enum_flags(),
            None,
            Some(&output),
            &mut list,
            &mut count,
        )
        .map_err(|error| windows_error("could not enumerate encoders", error))?;
        if list.is_null() {
            return Ok(Vec::new());
        }
        let found = (0..count as usize)
            .filter_map(|index| (*list.add(index)).take())
            .collect();
        CoTaskMemFree(Some(list as *const c_void));
        Ok(found)
    }
}

fn friendly_name(activate: &IMFActivate) -> String {
    let mut value = PWSTR::null();
    let mut len = 0;
    // SAFETY: the out pointers are valid; the string is freed after copying.
    unsafe {
        if activate
            .GetAllocatedString(&MFT_FRIENDLY_NAME_Attribute, &mut value, &mut len)
            .is_err()
        {
            return "unnamed encoder".to_owned();
        }
        let name = value.to_string().unwrap_or_default();
        CoTaskMemFree(Some(value.0 as *const c_void));
        name
    }
}

/// One configured encoder MFT.
struct Mft {
    transform: IMFTransform,
    activate: IMFActivate,
    /// The event queue of an asynchronous MFT.
    events: Option<IMFMediaEventGenerator>,
    /// `METransformNeedInput` events not yet answered.
    need_input: u32,
    provides_samples: bool,
    output_size: u32,
    feed: Feed,
    class: MftClass,
    name: String,
    streaming: bool,
}

/// One compressed output buffer as the MFT produced it.
struct RawOutput {
    stream: Vec<u8>,
    time: Option<i64>,
    clean_point: bool,
}

impl Mft {
    /// Activates and configures `activate`, without starting to stream.
    fn open(activate: IMFActivate, class: MftClass, settings: &Settings) -> Result<Self> {
        let name = friendly_name(&activate);
        // SAFETY: plain Media Foundation calls on objects this thread owns.
        let transform: IMFTransform = unsafe { activate.ActivateObject() }
            .map_err(|error| windows_error("could not activate the encoder", error))?;
        let mut mft = Self {
            transform,
            activate,
            events: None,
            need_input: 0,
            provides_samples: false,
            output_size: 0,
            feed: Feed::Nv12,
            class,
            name,
            streaming: false,
        };
        mft.configure(settings)?;
        Ok(mft)
    }

    fn configure(&mut self, settings: &Settings) -> Result<()> {
        // SAFETY: plain Media Foundation calls on objects this thread owns.
        unsafe {
            let attributes = self.transform.GetAttributes().ok();
            let is_async = attributes
                .as_ref()
                .and_then(|attributes| attributes.GetUINT32(&MF_TRANSFORM_ASYNC).ok())
                .unwrap_or(0)
                != 0;
            if is_async {
                let attributes = attributes
                    .as_ref()
                    .ok_or_else(|| codec("asynchronous encoder has no attributes"))?;
                attributes
                    .SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1)
                    .map_err(|error| windows_error("could not unlock the encoder", error))?;
                self.events = Some(
                    self.transform
                        .cast::<IMFMediaEventGenerator>()
                        .map_err(|error| windows_error("encoder has no event queue", error))?,
                );
            }
            if let Some(attributes) = &attributes {
                let _ = attributes.SetUINT32(&MF_LOW_LATENCY, 1);
            }

            // Rate control and GOP structure go in before the media types:
            // several encoders only read them when the output type is set.
            self.set_codec_values(settings);

            self.feed = negotiate(&self.transform, self.class, settings)?;
            // Some encoders settle their final values only once both types
            // are known, so the settings are applied again.
            self.set_codec_values(settings);

            let info = self
                .transform
                .GetOutputStreamInfo(0)
                .map_err(|error| windows_error("could not read the output stream", error))?;
            self.provides_samples = info.dwFlags
                & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32
                    | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0 as u32)
                != 0;
            self.output_size = info.cbSize.max(
                settings
                    .width
                    .saturating_mul(settings.height)
                    .saturating_mul(3)
                    / 2,
            );
        }
        Ok(())
    }

    /// Applies the encoder settings that are not media type attributes. Each
    /// is best effort, since encoders differ in which they expose; the one
    /// that matters for correctness, no B-frames, is checked on the output
    /// instead, where a reordered picture is reported as an error.
    fn set_codec_values(&self, settings: &Settings) {
        let Ok(api) = self.transform.cast::<ICodecAPI>() else {
            return;
        };
        let rate_control = match settings.quality {
            Some(quality) => vec![
                (
                    CODECAPI_AVEncCommonRateControlMode,
                    VARIANT::from(eAVEncCommonRateControlMode_Quality.0 as u32),
                ),
                (CODECAPI_AVEncCommonQuality, VARIANT::from(quality)),
            ],
            None => vec![
                (
                    CODECAPI_AVEncCommonRateControlMode,
                    VARIANT::from(eAVEncCommonRateControlMode_PeakConstrainedVBR.0 as u32),
                ),
                (
                    CODECAPI_AVEncCommonMeanBitRate,
                    VARIANT::from(settings.bits_per_second),
                ),
                (
                    CODECAPI_AVEncCommonMaxBitRate,
                    VARIANT::from(settings.bits_per_second.saturating_mul(2)),
                ),
            ],
        };
        let values = std::iter::once((CODECAPI_AVLowLatencyMode, VARIANT::from(true)))
            .chain(rate_control)
            .chain([
                (
                    CODECAPI_AVEncMPVGOPSize,
                    VARIANT::from(settings.keyframe_interval),
                ),
                (CODECAPI_AVEncMPVDefaultBPictureCount, VARIANT::from(0u32)),
            ]);
        for (property, value) in values {
            // SAFETY: both pointers are valid for the call.
            let _ = unsafe { api.SetValue(&property, &value) };
        }
    }

    /// Parameter sets the MFT publishes on its output type, if it does.
    fn sequence_header(&self, nal: NalCodec) -> ParameterSets {
        let mut sets = ParameterSets::new(nal);
        // SAFETY: the blob is copied and then freed.
        unsafe {
            let Ok(kind) = self.transform.GetOutputCurrentType(0) else {
                return sets;
            };
            let mut data = std::ptr::null_mut();
            let mut len = 0;
            if kind
                .GetAllocatedBlob(&MF_MT_MPEG_SEQUENCE_HEADER, &mut data, &mut len)
                .is_ok()
            {
                let header = std::slice::from_raw_parts(data, len as usize).to_vec();
                CoTaskMemFree(Some(data as *const c_void));
                for nal in annexb::split_annex_b(&header) {
                    sets.collect(nal);
                }
            }
        }
        sets
    }

    fn start(&mut self) -> Result<()> {
        // SAFETY: plain Media Foundation calls on objects this thread owns.
        unsafe {
            self.transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)
                .map_err(|error| mf_error("could not start the encoder", error))?;
            self.streaming = true;
            self.transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0)
                .map_err(|error| mf_error("could not start the encoder", error))?;
        }
        Ok(())
    }

    /// Submits one frame and collects whatever output is ready.
    fn submit(
        &mut self,
        sample: &IMFSample,
        canceled: &AtomicBool,
        out: &mut Vec<RawOutput>,
    ) -> Result<()> {
        if self.events.is_some() {
            while self.need_input == 0 {
                self.next_event(true, canceled, out)?;
            }
            // SAFETY: plain Media Foundation call.
            unsafe { self.transform.ProcessInput(0, sample, 0) }
                .map_err(|error| mf_error("encoder rejected a frame", error))?;
            self.need_input -= 1;
            while self.next_event(false, canceled, out)?.is_some() {}
        } else {
            // SAFETY: plain Media Foundation call.
            match unsafe { self.transform.ProcessInput(0, sample, 0) } {
                Ok(()) => {}
                Err(error) if error.code() == MF_E_NOTACCEPTING => {
                    self.drain_sync(out)?;
                    // SAFETY: plain Media Foundation call.
                    unsafe { self.transform.ProcessInput(0, sample, 0) }
                        .map_err(|error| mf_error("encoder rejected a frame", error))?;
                }
                Err(error) => return Err(mf_error("encoder rejected a frame", error)),
            }
            self.drain_sync(out)?;
        }
        Ok(())
    }

    /// Ends the stream and collects every output still inside the MFT.
    fn drain(&mut self, canceled: &AtomicBool, out: &mut Vec<RawOutput>) -> Result<()> {
        // SAFETY: plain Media Foundation calls.
        unsafe {
            let _ = self
                .transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
            self.transform
                .ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0)
                .map_err(|error| mf_error("could not drain the encoder", error))?;
        }
        if self.events.is_some() {
            while self.next_event(true, canceled, out)? != Some(METransformDrainComplete.0 as u32) {
            }
        } else {
            self.drain_sync(out)?;
        }
        Ok(())
    }

    /// Discards everything inside the MFT, for a canceled stream.
    fn flush(&mut self) {
        // SAFETY: plain Media Foundation call.
        let _ = unsafe { self.transform.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0) };
    }

    /// Pulls every output a synchronous MFT has ready.
    fn drain_sync(&mut self, out: &mut Vec<RawOutput>) -> Result<()> {
        while let Some(output) = self.process_output()? {
            out.extend(output);
        }
        Ok(())
    }

    /// One `ProcessOutput` call: `None` when the MFT needs more input.
    fn process_output(&mut self) -> Result<Option<Option<RawOutput>>> {
        // SAFETY: the output buffer array lives across the call, and the
        // sample and event collection it may hold are released below.
        unsafe {
            let sample = if self.provides_samples {
                None
            } else {
                let sample = MFCreateSample().map_err(|error| mf_error("output sample", error))?;
                let buffer = MFCreateMemoryBuffer(self.output_size)
                    .map_err(|error| mf_error("output buffer", error))?;
                sample
                    .AddBuffer(&buffer)
                    .map_err(|error| mf_error("output buffer", error))?;
                Some(sample)
            };
            let mut buffers = [MFT_OUTPUT_DATA_BUFFER {
                dwStreamID: 0,
                pSample: ManuallyDrop::new(sample),
                dwStatus: 0,
                pEvents: ManuallyDrop::new(None),
            }];
            let mut status = 0;
            let result = self.transform.ProcessOutput(0, &mut buffers, &mut status);
            let sample = ManuallyDrop::take(&mut buffers[0].pSample);
            drop(ManuallyDrop::take(&mut buffers[0].pEvents));
            match result {
                Ok(()) => {}
                Err(error) if error.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(None),
                Err(error) if error.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                    let kind = self
                        .transform
                        .GetOutputAvailableType(0, 0)
                        .map_err(|error| mf_error("encoder output changed", error))?;
                    self.transform
                        .SetOutputType(0, &kind, 0)
                        .map_err(|error| mf_error("encoder output changed", error))?;
                    let info = self
                        .transform
                        .GetOutputStreamInfo(0)
                        .map_err(|error| mf_error("encoder output changed", error))?;
                    self.output_size = info.cbSize.max(self.output_size);
                    return Ok(Some(None));
                }
                Err(error) => return Err(mf_error("encoder failed to produce output", error)),
            }
            let Some(sample) = sample else {
                return Ok(Some(None));
            };
            let buffer = sample
                .ConvertToContiguousBuffer()
                .map_err(|error| mf_error("encoder output", error))?;
            let mut data = std::ptr::null_mut();
            let mut len = 0;
            buffer
                .Lock(&mut data, None, Some(&mut len))
                .map_err(|error| mf_error("encoder output", error))?;
            let stream = std::slice::from_raw_parts(data, len as usize).to_vec();
            buffer
                .Unlock()
                .map_err(|error| mf_error("encoder output", error))?;
            Ok(Some(Some(RawOutput {
                stream,
                time: sample.GetSampleTime().ok(),
                clean_point: sample.GetUINT32(&MFSampleExtension_CleanPoint).unwrap_or(0) != 0,
            })))
        }
    }

    /// Waits for (or, with `wait` false, polls for) the next event of an
    /// asynchronous MFT and handles it, returning its type.
    fn next_event(
        &mut self,
        wait: bool,
        canceled: &AtomicBool,
        out: &mut Vec<RawOutput>,
    ) -> Result<Option<u32>> {
        let events = self
            .events
            .clone()
            .expect("only asynchronous MFTs have events");
        let deadline = Instant::now() + STALL_TIMEOUT;
        loop {
            // The blocking form of `GetEvent` cannot be interrupted, so a
            // wait polls instead, which is what lets it notice cancellation
            // and an encoder that has stopped answering.
            // SAFETY: plain Media Foundation call.
            match unsafe { events.GetEvent(MF_EVENT_FLAG_NO_WAIT) } {
                Ok(event) => return self.on_event(&event, out).map(Some),
                Err(error) if error.code() == MF_E_NO_EVENTS_AVAILABLE => {
                    if !wait {
                        return Ok(None);
                    }
                    if canceled.load(Ordering::Acquire) {
                        return Err(canceled_error());
                    }
                    if Instant::now() >= deadline {
                        return Err(device_lost(format!(
                            "{} stopped responding for {} s",
                            self.name,
                            STALL_TIMEOUT.as_secs()
                        )));
                    }
                    thread::sleep(POLL_INTERVAL);
                }
                Err(error) => return Err(mf_error("encoder event queue failed", error)),
            }
        }
    }

    fn on_event(&mut self, event: &IMFMediaEvent, out: &mut Vec<RawOutput>) -> Result<u32> {
        // SAFETY: plain Media Foundation calls.
        let (kind, status) = unsafe {
            (
                event
                    .GetType()
                    .map_err(|error| mf_error("encoder event", error))?,
                event
                    .GetStatus()
                    .map_err(|error| mf_error("encoder event", error))?,
            )
        };
        if status.is_err() || kind == MEError.0 as u32 {
            let status = if status.is_err() {
                status
            } else {
                HRESULT(0x8000_4005_u32 as i32) // E_FAIL
            };
            return Err(mf_error(
                "encoder reported an error",
                windows::core::Error::from_hresult(status),
            ));
        }
        if kind == METransformNeedInput.0 as u32 {
            self.need_input += 1;
        } else if kind == METransformHaveOutput.0 as u32
            && let Some(output) = self.process_output()?
        {
            out.extend(output);
        }
        Ok(kind)
    }
}

impl Drop for Mft {
    fn drop(&mut self) {
        // SAFETY: plain Media Foundation calls; the MFT is released afterwards.
        unsafe {
            if self.streaming {
                let _ = self
                    .transform
                    .ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
            }
            if let Ok(shutdown) = self.transform.cast::<IMFShutdown>() {
                let _ = shutdown.Shutdown();
            }
            let _ = self.activate.ShutdownObject();
        }
    }
}

/// A progressive, square-pixel video media type of `subtype` at the
/// configured size and rate.
fn video_type(settings: &Settings, subtype: GUID) -> Result<IMFMediaType> {
    // SAFETY: plain Media Foundation calls on a type this thread owns.
    unsafe {
        let kind = MFCreateMediaType().map_err(|error| windows_error("media type", error))?;
        set(
            kind.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video),
            "major type",
        )?;
        set(kind.SetGUID(&MF_MT_SUBTYPE, &subtype), "subtype")?;
        set(
            kind.SetUINT64(&MF_MT_FRAME_SIZE, settings.frame_size()),
            "frame size",
        )?;
        set(
            kind.SetUINT64(&MF_MT_FRAME_RATE, settings.frame_rate()),
            "frame rate",
        )?;
        set(
            kind.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, (1 << 32) | 1),
            "pixel aspect ratio",
        )?;
        set(
            kind.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32),
            "interlace mode",
        )?;
        Ok(kind)
    }
}

/// Declares the YUV matrix and nominal range on `kind`, plus, for a stream
/// with a color description, its primaries and transfer function. A code
/// point Media Foundation has no constant for is left unset: the SPS VUI
/// the `hvcC` carries signals it either way.
fn set_color(kind: &IMFMediaType, settings: &Settings) -> Result<()> {
    let color = settings.color_description;
    let matrix = match color.map(|color| color.matrix_coefficients) {
        Some(1) => Some(MFVideoTransferMatrix_BT709),
        Some(9) => Some(MFVideoTransferMatrix_BT2020_10),
        None | Some(5 | 6) => Some(MFVideoTransferMatrix_BT601),
        Some(_) => None,
    };
    let primaries = color.and_then(|color| match color.color_primaries {
        1 => Some(MFVideoPrimaries_BT709),
        5 => Some(MFVideoPrimaries_BT470_2_SysBG),
        6 => Some(MFVideoPrimaries_SMPTE170M),
        9 => Some(MFVideoPrimaries_BT2020),
        _ => None,
    });
    let transfer = color.and_then(|color| match color.transfer_characteristics {
        1 | 6 => Some(MFVideoTransFunc_709),
        14 | 15 => Some(MFVideoTransFunc_2020),
        16 => Some(MFVideoTransFunc_2084),
        18 => Some(MFVideoTransFunc_HLG),
        _ => None,
    });
    // SAFETY: plain Media Foundation calls on a type this thread owns.
    unsafe {
        if let Some(matrix) = matrix {
            set(
                kind.SetUINT32(&MF_MT_YUV_MATRIX, matrix.0 as u32),
                "color matrix",
            )?;
        }
        if let Some(primaries) = primaries {
            set(
                kind.SetUINT32(&MF_MT_VIDEO_PRIMARIES, primaries.0 as u32),
                "color primaries",
            )?;
        }
        if let Some(transfer) = transfer {
            set(
                kind.SetUINT32(&MF_MT_TRANSFER_FUNCTION, transfer.0 as u32),
                "transfer function",
            )?;
        }
        set(
            kind.SetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235.0 as u32),
            "nominal range",
        )
    }
}

fn set(result: windows::core::Result<()>, what: &str) -> Result<()> {
    result.map_err(|error| windows_error(&format!("could not set the {what}"), error))
}

/// What the track's decoder configuration declares, which every sample is
/// held to.
#[derive(Clone, Debug, Eq, PartialEq)]
enum Declared {
    /// The parameter sets the `hvcC` or `avcC` carries.
    Nal(ParameterSets),
    /// The `vpcC`, and the level it names, as the probe's key frame signaled
    /// them.
    Vp9 { vpcc: Vec<u8>, level: u8 },
    /// The `av1C`, from the sequence header the probe's key frame opened with.
    Av1(Av1EncodedTrack),
}

impl Declared {
    /// The track's decoder configuration. An HEVC stream with a color
    /// description declares its parameter sets with every SPS rewritten to
    /// signal it, while samples are still held to the sets the MFT wrote.
    fn decoder_config(&self, settings: &Settings) -> Option<Vec<u8>> {
        match (self, settings.color_description) {
            (Self::Nal(sets), Some(color)) => sets
                .with_hevc_color(color, ColorRange::Limited)?
                .decoder_config(),
            (Self::Nal(sets), None) => sets.decoder_config(),
            (Self::Vp9 { vpcc, .. }, _) => Some(vpcc.clone()),
            (Self::Av1(track), _) => Some(track.av1c().to_vec()),
        }
    }
}

/// The encoder as the worker thread holds it.
struct Core {
    mft: Mft,
    settings: Settings,
    limits: Limits,
    declared: Declared,
    /// Frames submitted, in order, not yet matched to an output.
    pending: std::collections::VecDeque<u64>,
    /// The last frame an output was emitted for.
    last_emitted: Option<u64>,
    /// Set once the stream has failed, been canceled or been finished; every
    /// later request answers with it.
    failure: Option<Error>,
    // Declared last so COM and Media Foundation outlive the MFT.
    _runtime: MfRuntime,
}

impl Core {
    fn open(settings: Settings, class: MftClass, limits: Limits) -> Result<Self> {
        let runtime = MfRuntime::start()?;
        let mut reasons = Vec::new();
        for activate in candidates(class, settings.format)? {
            let name = friendly_name(&activate);
            match Self::open_with(activate, class, settings, &limits) {
                Ok((mft, declared)) => {
                    return Ok(Self {
                        mft,
                        settings,
                        limits,
                        declared,
                        pending: Default::default(),
                        last_emitted: None,
                        failure: None,
                        _runtime: runtime,
                    });
                }
                Err(error) => reasons.push(format!("{name}: {}", error.message())),
            }
        }
        Err(unavailable(class, settings.format, reasons))
    }

    /// Opens and starts one candidate, with the decoder configuration its
    /// stream will need.
    fn open_with(
        activate: IMFActivate,
        class: MftClass,
        settings: Settings,
        limits: &Limits,
    ) -> Result<(Mft, Declared)> {
        let mut mft = Mft::open(activate.clone(), class, &settings)?;
        let declared = match settings.format.nal() {
            Some(nal) => {
                let mut sets = mft.sequence_header(nal);
                if !sets.is_complete() {
                    // This MFT only writes its parameter sets in-band, so
                    // encode one throwaway frame to learn them. The probe has
                    // to be a separate instance: the real stream must start
                    // with its own first frame.
                    drop(mft);
                    sets = probe_parameter_sets(activate.clone(), class, &settings, nal)?;
                    mft = Mft::open(activate, class, &settings)?;
                }
                let declared = Declared::Nal(sets);
                let Some(decoder_config) = declared.decoder_config(&settings) else {
                    return Err(codec(format!(
                        "encoder parameter sets do not describe an {} stream{}",
                        settings.format.name(),
                        if settings.color_description.is_some() {
                            " whose SPS can signal a color description"
                        } else {
                            ""
                        }
                    )));
                };
                // A Range Extensions request never gets a Main or Main 10
                // stream, whatever profile the MFT accepted.
                if let Some((chroma_format_idc, bit_depth)) = settings.format.rext()
                    && !annexb::hvcc_declares_rext(&decoder_config, chroma_format_idc, bit_depth)
                {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        format!(
                            "encoder did not code the {} profile it accepted",
                            settings.format.name()
                        ),
                    ));
                }
                declared
            }
            None => {
                // VP9 and AV1 carry everything in band, so what the `vpcC`
                // or `av1C` declares is whatever the encoder's key frames
                // signal.
                drop(mft);
                let declared = match settings.format {
                    OutputFormat::Av1 => probe_av1c(activate.clone(), class, &settings, limits)?,
                    _ => probe_vpcc(activate.clone(), class, &settings)?,
                };
                mft = Mft::open(activate, class, &settings)?;
                declared
            }
        };
        mft.start()?;
        Ok((mft, declared))
    }

    fn encode(
        &mut self,
        index: u64,
        payload: &[u8],
        canceled: &AtomicBool,
    ) -> Result<Vec<EncodedSample>> {
        self.guard(canceled, |core| {
            let sample = input_sample(payload, &core.settings, index)?;
            let mut out = Vec::new();
            core.mft.submit(&sample, canceled, &mut out)?;
            core.pending.push_back(index);
            core.samples(out)
        })
    }

    fn finish(&mut self, canceled: &AtomicBool) -> Result<Vec<EncodedSample>> {
        let samples = self.guard(canceled, |core| {
            let mut out = Vec::new();
            core.mft.drain(canceled, &mut out)?;
            core.samples(out)
        })?;
        self.failure = Some(Error::new(
            ErrorKind::InvalidState,
            format!(
                "the {} encoder has already been finished",
                self.settings.format.name()
            ),
        ));
        Ok(samples)
    }

    /// Runs `work` unless the stream has already stopped, and stops it if
    /// `work` fails or is canceled.
    fn guard(
        &mut self,
        canceled: &AtomicBool,
        work: impl FnOnce(&mut Self) -> Result<Vec<EncodedSample>>,
    ) -> Result<Vec<EncodedSample>> {
        if let Some(failure) = &self.failure {
            return Err(failure.clone());
        }
        let result = if canceled.load(Ordering::Acquire) {
            Err(canceled_error())
        } else {
            work(self)
        };
        if let Err(error) = &result {
            if error.kind() == ErrorKind::Canceled {
                self.mft.flush();
            }
            self.failure = Some(error.clone());
        }
        result
    }

    fn samples(&mut self, outputs: Vec<RawOutput>) -> Result<Vec<EncodedSample>> {
        let name = self.settings.format.name();
        let mut samples = Vec::with_capacity(outputs.len());
        for output in outputs {
            let (data, is_sync) = match &self.declared {
                Declared::Nal(declared) => {
                    let mut seen = ParameterSets::new(declared.codec);
                    let Some(unit) = annexb::reframe_access_unit(&output.stream, &mut seen) else {
                        continue;
                    };
                    if !declared.contains_all(&seen) {
                        return Err(codec(format!(
                            "encoder changed its parameter sets mid-stream, which an {} track cannot carry",
                            match declared.codec {
                                NalCodec::Hevc => "hvc1",
                                NalCodec::H264 => "avc1",
                            }
                        )));
                    }
                    (unit.data, unit.is_irap || output.clean_point)
                }
                Declared::Vp9 { vpcc, level } => {
                    if output.stream.is_empty() {
                        continue;
                    }
                    // Only a key frame makes a VP9 sample a sync sample,
                    // whatever the MFT marks as a clean point.
                    let key = zvidlib_vp9_syntax::key_frame_vpcc(&output.stream, *level);
                    if key.as_ref().is_some_and(|key| key != vpcc) {
                        return Err(codec(
                            "encoder changed its color signaling mid-stream, which a vp09 track cannot carry",
                        ));
                    }
                    (output.stream, key.is_some())
                }
                Declared::Av1(track) => match track.sample(&output.stream)? {
                    // Only a shown key frame makes an AV1 sample a sync
                    // sample, whatever the MFT marks as a clean point.
                    Some(sample) => (sample.data, sample.is_sync),
                    None => continue,
                },
            };
            if data.len() as u64 > self.limits.max_allocation_bytes {
                return Err(Error::new(
                    ErrorKind::ResourceLimit,
                    format!("{name} sample exceeds configured allocation limit"),
                ));
            }
            let index = self.output_index(output.time)?;
            let tick = index
                .checked_mul(u64::from(self.settings.frame_duration))
                .and_then(|tick| i64::try_from(tick).ok())
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::ResourceLimit,
                        format!("{name} timeline overflows"),
                    )
                })?;
            samples.push(EncodedSample {
                data,
                dts: tick,
                pts: tick,
                duration: self.settings.frame_duration,
                is_sync,
                dependency: if is_sync {
                    SampleDependency::INDEPENDENT
                } else {
                    SampleDependency::DEPENDENT
                },
            });
        }
        Ok(samples)
    }

    /// Which submitted frame an output is. The MFT's timestamp says, where
    /// it gives one, which keeps a frame the encoder chose to drop from
    /// shifting every later one; without a timestamp outputs are matched to
    /// inputs in order.
    fn output_index(&mut self, time: Option<i64>) -> Result<u64> {
        let index = match time {
            Some(time) => {
                let index = self.settings.frame_at(time);
                while self.pending.front().is_some_and(|&pending| pending < index) {
                    self.pending.pop_front();
                }
                if self.pending.front() != Some(&index) {
                    return Err(codec(format!(
                        "encoder emitted a picture at {time} (frame {index}) that was not submitted"
                    )));
                }
                self.pending.pop_front();
                index
            }
            None => self
                .pending
                .pop_front()
                .ok_or_else(|| codec("encoder emitted more pictures than it was given"))?,
        };
        if self.last_emitted.is_some_and(|last| index <= last) {
            return Err(codec(
                "encoder reordered its output; B-frames could not be disabled",
            ));
        }
        self.last_emitted = Some(index);
        Ok(index)
    }
}

/// Encodes one black frame on a throwaway instance to learn the parameter
/// sets an MFT writes only in-band.
fn probe_parameter_sets(
    activate: IMFActivate,
    class: MftClass,
    settings: &Settings,
    nal: NalCodec,
) -> Result<ParameterSets> {
    let mut sets = ParameterSets::new(nal);
    for output in &probe_encode(activate, class, settings)? {
        for nal in annexb::split_annex_b(&output.stream) {
            sets.collect(nal);
        }
    }
    if sets.is_complete() {
        Ok(sets)
    } else {
        Err(codec("encoder did not emit its parameter sets"))
    }
}

/// Encodes one black frame on a throwaway instance to learn the color space
/// and range a VP9 MFT's key frames signal, as the `vpcC` declaring them.
fn probe_vpcc(activate: IMFActivate, class: MftClass, settings: &Settings) -> Result<Declared> {
    let level = zvidlib_vp9_syntax::pick_level(
        crate::VideoDimensions {
            width: settings.width,
            height: settings.height,
        },
        settings.timescale,
        settings.frame_duration,
    )
    .ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidInput,
            "VP9 dimensions and frame rate exceed level 6.2 limits",
        )
    })?;
    let outputs = probe_encode(activate, class, settings)?;
    let first = outputs
        .iter()
        .find(|output| !output.stream.is_empty())
        .ok_or_else(|| codec("encoder emitted nothing for its first VP9 frame"))?;
    // An MFT that takes the profile 2 media type but codes 8 bits anyway
    // would be a profile 0 stream behind a profile 2 configuration.
    let (profile, bit_depth) = match settings.format {
        OutputFormat::Vp9Profile2 => (2, 10),
        _ => (0, 8),
    };
    let vpcc = zvidlib_vp9_syntax::key_frame_vpcc(&first.stream, level)
        .filter(|vpcc| vpcc[12] == profile && vpcc[14] >> 4 == bit_depth)
        .ok_or_else(|| {
            codec(format!(
                "encoder did not open its stream with a {bit_depth}-bit VP9 profile {profile} \
                 key frame"
            ))
        })?;
    Ok(Declared::Vp9 { vpcc, level })
}

/// Encodes one black frame on a throwaway instance to learn the sequence
/// header an AV1 MFT's key frames carry, as the `av1C` declaring it.
fn probe_av1c(
    activate: IMFActivate,
    class: MftClass,
    settings: &Settings,
    limits: &Limits,
) -> Result<Declared> {
    let outputs = probe_encode(activate, class, settings)?;
    let first = outputs
        .iter()
        .find(|output| !output.stream.is_empty())
        .ok_or_else(|| codec("encoder emitted nothing for its first AV1 frame"))?;
    Av1EncodedTrack::from_key_frame(&first.stream, limits)
        .map(Declared::Av1)
        .map_err(|error| codec(format!("encoder's first AV1 frame: {}", error.message())))
}

/// Encodes one black frame on a throwaway instance of `activate`, returning
/// everything it emitted.
fn probe_encode(
    activate: IMFActivate,
    class: MftClass,
    settings: &Settings,
) -> Result<Vec<RawOutput>> {
    let mut mft = Mft::open(activate, class, settings)?;
    mft.start()?;
    let payload = mft.feed.black(settings.width, settings.height);
    let sample = input_sample(&payload, settings, 0)?;
    let never = AtomicBool::new(false);
    let mut out = Vec::new();
    mft.submit(&sample, &never, &mut out)?;
    mft.drain(&never, &mut out)?;
    Ok(out)
}

fn input_sample(payload: &[u8], settings: &Settings, index: u64) -> Result<IMFSample> {
    let len = u32::try_from(payload.len())
        .map_err(|_| Error::new(ErrorKind::ResourceLimit, "input frame is too large"))?;
    // SAFETY: the buffer is locked for the copy and holds `len` bytes.
    unsafe {
        let buffer = MFCreateMemoryBuffer(len).map_err(|error| mf_error("input buffer", error))?;
        let mut data = std::ptr::null_mut();
        buffer
            .Lock(&mut data, None, None)
            .map_err(|error| mf_error("input buffer", error))?;
        std::ptr::copy_nonoverlapping(payload.as_ptr(), data, payload.len());
        buffer
            .Unlock()
            .map_err(|error| mf_error("input buffer", error))?;
        buffer
            .SetCurrentLength(len)
            .map_err(|error| mf_error("input buffer", error))?;
        let sample = MFCreateSample().map_err(|error| mf_error("input sample", error))?;
        sample
            .AddBuffer(&buffer)
            .map_err(|error| mf_error("input sample", error))?;
        let time = settings.sample_time(index);
        sample
            .SetSampleTime(time)
            .map_err(|error| mf_error("input sample", error))?;
        sample
            .SetSampleDuration(settings.sample_time(index + 1) - time)
            .map_err(|error| mf_error("input sample", error))?;
        Ok(sample)
    }
}

enum Command {
    Encode {
        index: u64,
        payload: Vec<u8>,
        reply: Arc<Reply>,
    },
    Finish {
        reply: Arc<Reply>,
    },
}

/// Where the worker leaves one request's result for the future awaiting it.
#[derive(Default)]
struct Reply {
    state: Mutex<ReplyState>,
}

#[derive(Default)]
struct ReplyState {
    result: Option<Result<Vec<EncodedSample>>>,
    waker: Option<Waker>,
}

impl Reply {
    fn complete(&self, result: Result<Vec<EncodedSample>>) {
        let waker = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            state.result = Some(result);
            state.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// Awaits one request. Dropping it before it resolves cancels the stream:
/// the worker stops waiting on the MFT, flushes it, and every later call on
/// the encoder reports [`ErrorKind::Canceled`], since the caller can no
/// longer know which frames were encoded.
struct Pending {
    reply: Arc<Reply>,
    canceled: Arc<AtomicBool>,
    done: bool,
}

impl Future for Pending {
    type Output = Result<Vec<EncodedSample>>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self
            .reply
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match state.result.take() {
            Some(result) => {
                drop(state);
                self.done = true;
                Poll::Ready(result)
            }
            None => {
                state.waker = Some(context.waker().clone());
                Poll::Pending
            }
        }
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if !self.done {
            self.canceled.store(true, Ordering::Release);
        }
    }
}

struct MfVideoEncoder {
    commands: Option<Sender<Command>>,
    worker: Option<JoinHandle<()>>,
    canceled: Arc<AtomicBool>,
    config: EncoderConfig,
    settings: Settings,
    feed: Feed,
    class: MftClass,
    name: String,
    next_index: u64,
    finished: bool,
}

impl MfVideoEncoder {
    fn spawn(settings: Settings, class: MftClass, limits: Limits) -> Result<Self> {
        let (command_tx, command_rx) = channel();
        let (ready_tx, ready_rx) = sync_channel(1);
        let canceled = Arc::new(AtomicBool::new(false));
        let worker_canceled = Arc::clone(&canceled);
        let worker = thread::Builder::new()
            .name("zvidlib-mf-encode".into())
            .spawn(move || match Core::open(settings, class, limits) {
                Ok(core) => {
                    let ready = (
                        core.declared.decoder_config(&core.settings),
                        core.mft.feed,
                        core.mft.name.clone(),
                    );
                    if ready_tx.send(Ok(ready)).is_ok() {
                        run_worker(core, &command_rx, &worker_canceled);
                    }
                }
                Err(error) => {
                    let _ = ready_tx.send(Err(error));
                }
            })
            .map_err(|error| codec(format!("could not start Media Foundation worker: {error}")))?;
        let ready = ready_rx.recv().unwrap_or_else(|_| {
            Err(codec(
                "Media Foundation worker stopped during initialization",
            ))
        });
        let (decoder_config, feed, name) = match ready {
            Ok(ready) => ready,
            Err(error) => {
                let _ = worker.join();
                return Err(error);
            }
        };
        Ok(Self {
            commands: Some(command_tx),
            worker: Some(worker),
            canceled,
            config: EncoderConfig {
                codec: settings.format.codec(),
                timescale: settings.timescale,
                decoder_config: decoder_config.expect("checked when the encoder was opened"),
            },
            settings,
            feed,
            class,
            name,
            next_index: 0,
            finished: false,
        })
    }

    fn request(&self, command: impl FnOnce(Arc<Reply>) -> Command) -> Pending {
        let reply = Arc::new(Reply::default());
        let sent = self
            .commands
            .as_ref()
            .is_some_and(|commands| commands.send(command(Arc::clone(&reply))).is_ok());
        if !sent {
            reply.complete(Err(codec("Media Foundation encoder worker is not running")));
        }
        Pending {
            reply,
            canceled: Arc::clone(&self.canceled),
            done: false,
        }
    }

    fn ready(&self) -> Result<()> {
        if self.canceled.load(Ordering::Acquire) {
            return Err(canceled_error());
        }
        if self.finished {
            return Err(Error::new(
                ErrorKind::InvalidState,
                format!(
                    "the {} encoder has already been finished",
                    self.settings.format.name()
                ),
            ));
        }
        Ok(())
    }

    /// Converts a source frame to the layout the MFT was given.
    fn payload(feed: Feed, settings: &Settings, source: FrameSource<'_>) -> Result<Vec<u8>> {
        let name = settings.format.name();
        let FrameSource::Cpu(source) = source else {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!("Media Foundation {name} encoder requires a CPU frame source"),
            ));
        };
        let frame = source.frame;
        let (width, height) = (settings.width, settings.height);
        if frame.dimensions.width != width
            || frame.dimensions.height != height
            || frame.pixel_format != settings.input_format
            || frame.color_range != ColorRange::Limited
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!("{name} input frame does not match the configured format"),
            ));
        }
        let (width, height) = (width as usize, height as usize);
        let chroma_rows = match frame.pixel_format {
            PixelFormat::Yuv422p10 | PixelFormat::Yuv444p10 => height,
            _ => height / 2,
        };
        let row = |plane: usize, y: usize, bytes: usize| {
            let y = match source.orientation {
                Orientation::TopLeft => y,
                Orientation::BottomLeft => {
                    let rows = if plane == 0 { height } else { chroma_rows };
                    rows - 1 - y
                }
            };
            let plane = &frame.planes[plane];
            &plane.data[y * plane.stride..][..bytes]
        };
        if feed == Feed::P010
            && matches!(frame.pixel_format, PixelFormat::Rgba8 | PixelFormat::Bgra8)
        {
            // The 8-bit conversion, widened to ten bits in the high bits of
            // each word.
            let nv12 = Self::payload(Feed::Nv12, settings, FrameSource::Cpu(source))?;
            return Ok(nv12.iter().flat_map(|&value| [0, value]).collect());
        }
        let mut out = vec![0; feed.frame_len(settings.width, settings.height)];
        match (feed, frame.pixel_format) {
            (Feed::Argb32, PixelFormat::Bgra8) => {
                for (y, dst) in out.chunks_exact_mut(width * 4).enumerate() {
                    dst.copy_from_slice(row(0, y, width * 4));
                }
            }
            (Feed::Argb32, PixelFormat::Rgba8) => {
                for (y, dst) in out.chunks_exact_mut(width * 4).enumerate() {
                    swap_red_blue(row(0, y, width * 4), dst);
                }
            }
            (Feed::Nv12, PixelFormat::Yuv420p8) => {
                let (luma, chroma) = out.split_at_mut(width * height);
                for (y, dst) in luma.chunks_exact_mut(width).enumerate() {
                    dst.copy_from_slice(row(0, y, width));
                }
                for (y, dst) in chroma.chunks_exact_mut(width).enumerate() {
                    let (cb, cr) = (row(1, y, width / 2), row(2, y, width / 2));
                    for ((pair, &cb), &cr) in dst.chunks_exact_mut(2).zip(cb).zip(cr) {
                        pair[0] = cb;
                        pair[1] = cr;
                    }
                }
            }
            (Feed::P010, PixelFormat::Yuv420p10) => {
                let word = |bytes: &[u8]| (u16::from_le_bytes([bytes[0], bytes[1]]) & 0x3ff) << 6;
                let (luma, chroma) = out.split_at_mut(width * height * 2);
                for (y, dst) in luma.chunks_exact_mut(width * 2).enumerate() {
                    for (to, from) in dst
                        .chunks_exact_mut(2)
                        .zip(row(0, y, width * 2).chunks_exact(2))
                    {
                        to.copy_from_slice(&word(from).to_le_bytes());
                    }
                }
                for (y, dst) in chroma.chunks_exact_mut(width * 2).enumerate() {
                    let (cb, cr) = (row(1, y, width), row(2, y, width));
                    for ((pair, cb), cr) in dst
                        .chunks_exact_mut(4)
                        .zip(cb.chunks_exact(2))
                        .zip(cr.chunks_exact(2))
                    {
                        pair[..2].copy_from_slice(&word(cb).to_le_bytes());
                        pair[2..].copy_from_slice(&word(cr).to_le_bytes());
                    }
                }
            }
            (Feed::Y210, PixelFormat::Yuv422p10) => {
                let word = |bytes: &[u8]| (u16::from_le_bytes([bytes[0], bytes[1]]) & 0x3ff) << 6;
                for (y, dst) in out.chunks_exact_mut(width * 4).enumerate() {
                    let (luma, cb, cr) = (row(0, y, width * 2), row(1, y, width), row(2, y, width));
                    for (((pair, luma), cb), cr) in dst
                        .chunks_exact_mut(8)
                        .zip(luma.chunks_exact(4))
                        .zip(cb.chunks_exact(2))
                        .zip(cr.chunks_exact(2))
                    {
                        for (to, from) in
                            pair.chunks_exact_mut(2)
                                .zip([&luma[..2], cb, &luma[2..], cr])
                        {
                            to.copy_from_slice(&word(from).to_le_bytes());
                        }
                    }
                }
            }
            (Feed::Y410, PixelFormat::Yuv444p10) => {
                let sample = |bytes: &[u8]| u16::from_le_bytes([bytes[0], bytes[1]]);
                for (y, dst) in out.chunks_exact_mut(width * 4).enumerate() {
                    let planes = [0, 1, 2].map(|plane| row(plane, y, width * 2));
                    for (x, to) in dst.chunks_exact_mut(4).enumerate() {
                        let [luma, cb, cr] = planes.map(|plane| sample(&plane[x * 2..]));
                        to.copy_from_slice(&y410(luma, cb, cr).to_le_bytes());
                    }
                }
            }
            (Feed::Ayuv, format @ (PixelFormat::Rgba8 | PixelFormat::Bgra8)) => {
                let order = match format {
                    PixelFormat::Bgra8 => [2, 1, 0],
                    _ => [0, 1, 2],
                };
                let weights = settings.matrix_weights();
                for (y, dst) in out.chunks_exact_mut(width * 4).enumerate() {
                    for (to, from) in dst
                        .chunks_exact_mut(4)
                        .zip(row(0, y, width * 4).chunks_exact(4))
                    {
                        let (luma, cb, cr) = rgb_to_ycbcr_444(
                            [from[order[0]], from[order[1]], from[order[2]]],
                            weights,
                        );
                        to.copy_from_slice(&[cr, cb, luma, 255]);
                    }
                }
            }
            (Feed::Nv12, format @ (PixelFormat::Rgba8 | PixelFormat::Bgra8)) => {
                let bgra = format == PixelFormat::Bgra8;
                let weights = settings.matrix_weights();
                let mut top = vec![0; if bgra { width * 4 } else { 0 }];
                let mut bottom = top.clone();
                let mut cb = vec![0; width / 2];
                let mut cr = vec![0; width / 2];
                let (luma, chroma) = out.split_at_mut(width * height);
                for (pair, dst) in chroma.chunks_exact_mut(width).enumerate() {
                    let (upper, lower) = if bgra {
                        swap_red_blue(row(0, pair * 2, width * 4), &mut top);
                        swap_red_blue(row(0, pair * 2 + 1, width * 4), &mut bottom);
                        (&top[..], &bottom[..])
                    } else {
                        (row(0, pair * 2, width * 4), row(0, pair * 2 + 1, width * 4))
                    };
                    let upper_luma = &mut luma[pair * 2 * width..][..width];
                    match weights {
                        Some(weights) => {
                            colorconv::luma_row_weighted(upper, upper_luma, weights);
                            let lower_luma = &mut luma[(pair * 2 + 1) * width..][..width];
                            colorconv::luma_row_weighted(lower, lower_luma, weights);
                            colorconv::chroma_row_pair_weighted(
                                upper, lower, &mut cb, &mut cr, weights,
                            );
                        }
                        None => {
                            colorconv::luma_row(upper, upper_luma);
                            let lower_luma = &mut luma[(pair * 2 + 1) * width..][..width];
                            colorconv::luma_row(lower, lower_luma);
                            colorconv::chroma_row_pair(upper, lower, &mut cb, &mut cr);
                        }
                    }
                    for ((pair, &cb), &cr) in dst.chunks_exact_mut(2).zip(&cb).zip(&cr) {
                        pair[0] = cb;
                        pair[1] = cr;
                    }
                }
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    format!("Media Foundation {name} encoder cannot take this pixel format"),
                ));
            }
        }
        Ok(out)
    }
}

/// One RGB pixel as studio-swing 8-bit Y, Cb and Cr, without chroma
/// subsampling: the native HEVC encoder's Main 4:4:4 conversion, BT.601's
/// integer coefficients or, with a color description's matrix, its luma
/// weights `kr` and `kb`.
fn rgb_to_ycbcr_444([r, g, b]: [u8; 3], weights: Option<(f32, f32)>) -> (u8, u8, u8) {
    let (luma, cb, cr) = match weights {
        None => {
            let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
            (
                ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16,
                ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128,
                ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128,
            )
        }
        Some((kr, kb)) => {
            let (r, g, b) = (f32::from(r), f32::from(g), f32::from(b));
            let value = kr * r + (1.0 - kr - kb) * g + kb * b;
            let chroma = 224.0 / 255.0;
            (
                (16.0 + value * 219.0 / 255.0).round() as i32,
                (128.0 + (b - value) / (2.0 * (1.0 - kb)) * chroma).round() as i32,
                (128.0 + (r - value) / (2.0 * (1.0 - kr)) * chroma).round() as i32,
            )
        }
    };
    (
        luma.clamp(16, 235) as u8,
        cb.clamp(16, 240) as u8,
        cr.clamp(16, 240) as u8,
    )
}

/// Copies RGBA pixels to BGRA or back; the swap is its own inverse.
fn swap_red_blue(src: &[u8], dst: &mut [u8]) {
    for (from, to) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        to.copy_from_slice(&[from[2], from[1], from[0], from[3]]);
    }
}

impl VideoEncoder for MfVideoEncoder {
    fn config(&self) -> &EncoderConfig {
        &self.config
    }

    fn format(&self) -> VideoEncoderFormat {
        VideoEncoderFormat {
            dimensions: crate::VideoDimensions {
                width: self.settings.width,
                height: self.settings.height,
            },
            pixel_format: self.settings.input_format,
        }
    }

    fn implementation(&self) -> CodecImplementation {
        match self.class {
            MftClass::Hardware => CodecImplementation::Hardware,
            MftClass::Software => CodecImplementation::Software,
        }
    }

    fn backend_name(&self) -> &str {
        &self.name
    }

    fn encode<'a>(
        &'a mut self,
        index: FrameIndex,
        source: FrameSource<'a>,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        let prepared = self.ready().and_then(|()| {
            if index.0 != self.next_index {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "{} encoder frame indexes must be consecutive and start at zero",
                        self.settings.format.name()
                    ),
                ));
            }
            Self::payload(self.feed, &self.settings, source)
        });
        match prepared {
            Ok(payload) => {
                self.next_index += 1;
                Box::pin(self.request(|reply| Command::Encode {
                    index: index.0,
                    payload,
                    reply,
                }))
            }
            Err(error) => Box::pin(async move { Err(error) }),
        }
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, Vec<EncodedSample>> {
        if let Err(error) = self.ready() {
            return Box::pin(async move { Err(error) });
        }
        self.finished = true;
        Box::pin(self.request(|reply| Command::Finish { reply }))
    }
}

impl Drop for MfVideoEncoder {
    fn drop(&mut self) {
        // Closing the channel stops the worker once any request it is still
        // on returns, which a canceled one does within a poll interval.
        self.commands.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn run_worker(mut core: Core, commands: &Receiver<Command>, canceled: &AtomicBool) {
    while let Ok(command) = commands.recv() {
        match command {
            Command::Encode {
                index,
                payload,
                reply,
            } => reply.complete(core.encode(index, &payload, canceled)),
            Command::Finish { reply } => reply.complete(core.finish(canceled)),
        }
    }
}

struct MfRuntime;

impl MfRuntime {
    fn start() -> Result<Self> {
        // SAFETY: balanced by `Drop`, on the same thread.
        unsafe {
            CoInitializeEx(None, COINIT_MULTITHREADED)
                .ok()
                .map_err(|error| windows_error("could not initialize COM", error))?;
            if let Err(error) = MFStartup(MF_VERSION, 0) {
                CoUninitialize();
                return Err(windows_error(
                    "could not initialize Media Foundation",
                    error,
                ));
            }
        }
        Ok(Self)
    }
}

impl Drop for MfRuntime {
    fn drop(&mut self) {
        // SAFETY: balances `start`, on the same thread.
        unsafe {
            let _ = MFShutdown();
            CoUninitialize();
        }
    }
}

/// HRESULTs that mean the GPU behind a hardware encoder is gone, rather than
/// that the encoder rejected something.
const DEVICE_LOST: [(u32, &str); 6] = [
    (0x887A_0005, "DXGI_ERROR_DEVICE_REMOVED"),
    (0x887A_0006, "DXGI_ERROR_DEVICE_HUNG"),
    (0x887A_0007, "DXGI_ERROR_DEVICE_RESET"),
    (0x887A_0020, "DXGI_ERROR_DRIVER_INTERNAL_ERROR"),
    (0x8876_0868, "D3DERR_DEVICELOST"),
    (0x8876_0870, "D3DDDIERR_DEVICEREMOVED"),
];

/// Classifies a Media Foundation failure while streaming: a lost device is
/// [`ErrorKind::Graphics`], so a caller can tell it apart from a bad frame and
/// knows to create a new encoder; anything else is [`ErrorKind::Codec`].
fn mf_error(context: &str, error: windows::core::Error) -> Error {
    let code = error.code().0 as u32;
    match DEVICE_LOST.iter().find(|(lost, _)| *lost == code) {
        Some((_, name)) => device_lost(format!("{context}: {name} ({error})")),
        None => windows_error(context, error),
    }
}

fn device_lost(detail: impl std::fmt::Display) -> Error {
    Error::new(
        ErrorKind::Graphics,
        format!(
            "the Media Foundation encoder lost its device ({detail}); \
             create a new encoder to continue"
        ),
    )
}

fn canceled_error() -> Error {
    Error::new(ErrorKind::Canceled, "encoding was canceled")
}

fn windows_error(context: &str, error: windows::core::Error) -> Error {
    codec(format!("{context}: {error}"))
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use windows::Win32::Foundation::E_NOTIMPL;
    use windows::Win32::Media::MediaFoundation::{
        IMFAttributes, IMFTransform_Impl, MF_E_INVALIDMEDIATYPE, MFT_INPUT_STREAM_INFO,
        MFT_MESSAGE_TYPE, MFT_OUTPUT_STREAM_INFO, eAVEncAV1VProfile_Main_420_10,
        eAVEncH265VProfile,
    };
    use windows::core::{Ref, implement};

    use super::*;
    use crate::{
        CancellationToken, CpuFrameSource, EncodedVideoSample, ExactFrameReader, Plane,
        VideoDecoderConfig, VideoDimensions, VideoFrame, native_hevc_video_decoder_factory,
    };

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let mut context = Context::from_waker(Waker::noop());
        let mut future = std::pin::pin!(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
            thread::yield_now();
        }
    }

    /// Frame `index` of a moving diagonal gradient with a flat red block, in
    /// `format`. The YUV form is converted with the native encoder's kernels,
    /// so every format describes the same picture.
    fn frame(width: u32, height: u32, index: u64, format: PixelFormat) -> VideoFrame {
        let limits = Limits::default();
        let dimensions = VideoDimensions::new(width, height, &limits).unwrap();
        let (width, height) = (width as usize, height as usize);
        let shift = index as usize * 4;
        let rgba = |x: usize, y: usize| -> [u8; 4] {
            if (width / 4..width / 2).contains(&x) && (height / 4..height / 2).contains(&y) {
                [200, 60, 40, 255]
            } else {
                [
                    ((x + shift) * 255 / width) as u8,
                    (y * 255 / height) as u8,
                    ((x + y + shift) * 255 / (width + height)) as u8,
                    255,
                ]
            }
        };
        let row = |y: usize| -> Vec<u8> { (0..width).flat_map(|x| rgba(x, y)).collect() };
        let planes = match format {
            PixelFormat::Rgba8 => vec![Plane {
                data: (0..height).flat_map(row).collect(),
                stride: width * 4,
            }],
            PixelFormat::Bgra8 => {
                let mut data: Vec<u8> = (0..height).flat_map(row).collect();
                data.chunks_exact_mut(4).for_each(|pixel| pixel.swap(0, 2));
                vec![Plane {
                    data,
                    stride: width * 4,
                }]
            }
            PixelFormat::Yuv420p8 => {
                let mut luma = vec![0; width * height];
                for (y, out) in luma.chunks_exact_mut(width).enumerate() {
                    colorconv::luma_row(&row(y), out);
                }
                let mut cb = vec![0; width / 2 * height / 2];
                let mut cr = cb.clone();
                for pair in 0..height / 2 {
                    colorconv::chroma_row_pair(
                        &row(pair * 2),
                        &row(pair * 2 + 1),
                        &mut cb[pair * width / 2..][..width / 2],
                        &mut cr[pair * width / 2..][..width / 2],
                    );
                }
                vec![
                    Plane {
                        data: luma,
                        stride: width,
                    },
                    Plane {
                        data: cb,
                        stride: width / 2,
                    },
                    Plane {
                        data: cr,
                        stride: width / 2,
                    },
                ]
            }
            _ => unreachable!("not an input this backend takes"),
        };
        VideoFrame::new(dimensions, format, ColorRange::Limited, planes, &limits).unwrap()
    }

    fn psnr(reference: &VideoFrame, decoded: &VideoFrame) -> f64 {
        let (a, b) = (&reference.planes[0].data, &decoded.planes[0].data);
        let mut squared = 0.0;
        let mut count = 0.0;
        for (a, b) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            for channel in 0..3 {
                squared += (f64::from(a[channel]) - f64::from(b[channel])).powi(2);
                count += 1.0;
            }
        }
        10.0 * (255.0_f64.powi(2) / (squared / count).max(1e-9)).log10()
    }

    fn round_trip_settings(input_format: PixelFormat) -> Settings {
        Settings {
            format: OutputFormat::Hevc,
            width: 320,
            height: 240,
            input_format,
            timescale: 30_000,
            frame_duration: 1_001,
            bits_per_second: 4_000_000,
            quality: None,
            keyframe_interval: 5,
            color_description: None,
        }
    }

    /// Every class this host has, fed every input format, encodes a stream
    /// the crate's own software decoder reads back close to the source, with
    /// a keyframe exactly where the interval puts one and the constant-rate
    /// clock on every sample. A class the host does not have is skipped,
    /// which on a CI runner without a GPU is the hardware one and, without
    /// the HEVC Video Extensions, the software one too.
    #[test]
    fn each_media_foundation_class_round_trips_through_the_native_decoder() {
        const FRAMES: u64 = 12;
        let limits = Limits::default();
        for class in [MftClass::Hardware, MftClass::Software] {
            for input_format in [
                PixelFormat::Rgba8,
                PixelFormat::Bgra8,
                PixelFormat::Yuv420p8,
            ] {
                let settings = round_trip_settings(input_format);
                let mut encoder = match create(settings, class, &limits) {
                    Ok(encoder) => encoder,
                    Err(error) => {
                        eprintln!("skipping {class:?} {input_format:?}: {error}");
                        continue;
                    }
                };
                let label = format!("{class:?} {input_format:?} via {}", encoder.backend_name());
                assert_eq!(
                    encoder.implementation(),
                    match class {
                        MftClass::Hardware => CodecImplementation::Hardware,
                        MftClass::Software => CodecImplementation::Software,
                    }
                );
                let mut samples = Vec::new();
                for index in 0..FRAMES {
                    let source = frame(320, 240, index, input_format);
                    samples.extend(
                        block_on(encoder.encode(
                            FrameIndex(index),
                            FrameSource::Cpu(CpuFrameSource {
                                frame: &source,
                                orientation: Orientation::TopLeft,
                            }),
                        ))
                        .unwrap(),
                    );
                }
                samples.extend(block_on(encoder.finish()).unwrap());
                assert_eq!(samples.len() as u64, FRAMES, "{label}");
                for (index, sample) in samples.iter().enumerate() {
                    let tick = index as i64 * 1_001;
                    assert_eq!((sample.dts, sample.pts), (tick, tick), "{label}");
                    assert_eq!(sample.duration, 1_001, "{label}");
                    assert_eq!(sample.is_sync, index % 5 == 0, "{label} frame {index}");
                }

                let decoder_config = VideoDecoderConfig {
                    codec: settings.format.codec(),
                    profile: crate::CodecProfile::HevcMain,
                    coded_dimensions: VideoDimensions::new(320, 240, &limits).unwrap(),
                    output_format: PixelFormat::Rgba8,
                    color_range: ColorRange::Limited,
                    hardware: crate::HardwarePreference::Avoid,
                    configuration: encoder.config().decoder_config.clone(),
                };
                let samples = samples
                    .into_iter()
                    .enumerate()
                    .map(|(index, sample)| EncodedVideoSample {
                        presentation_index: FrameIndex(index as u64),
                        random_access: sample.is_sync,
                        data: sample.data,
                    })
                    .collect();
                let mut reader = ExactFrameReader::new(
                    &native_hevc_video_decoder_factory(),
                    decoder_config,
                    samples,
                    limits,
                )
                .unwrap();
                let mut worst = f64::INFINITY;
                for index in 0..FRAMES {
                    let decoded = reader
                        .get(FrameIndex(index), &CancellationToken::new())
                        .unwrap();
                    let reference = frame(320, 240, index, PixelFormat::Rgba8);
                    worst = worst.min(psnr(&reference, &decoded));
                }
                eprintln!("{label}: worst PSNR {worst:.1} dB");
                assert!(worst > 32.0, "{label}: worst PSNR {worst:.1} dB");
            }
        }
    }

    /// A hardware VP9 MFT, where this host has one, encodes every input
    /// format into a stream that opens on a key frame, carries a profile 0
    /// `vpcC` taken from that key frame, keeps the constant-rate clock, and
    /// decodes through the crate's own VP9 decoder close to the source.
    /// Microsoft ships no software VP9 encoder, so only the hardware class is
    /// tried, and a host without one skips.
    #[test]
    fn a_hardware_vp9_mft_round_trips_through_the_native_decoder() {
        const FRAMES: u64 = 12;
        let limits = Limits::default();
        for input_format in [
            PixelFormat::Rgba8,
            PixelFormat::Bgra8,
            PixelFormat::Yuv420p8,
        ] {
            let settings = Settings {
                format: OutputFormat::Vp9,
                quality: Some(70),
                ..round_trip_settings(input_format)
            };
            let mut encoder = match create(settings, MftClass::Hardware, &limits) {
                Ok(encoder) => encoder,
                Err(error) => {
                    eprintln!("skipping VP9 {input_format:?}: {error}");
                    continue;
                }
            };
            let label = format!("VP9 {input_format:?} via {}", encoder.backend_name());
            assert_eq!(encoder.implementation(), CodecImplementation::Hardware);
            assert_eq!(encoder.config().codec, Codec::Vp9);
            let vpcc = encoder.config().decoder_config.clone();
            let derived = crate::derive_codec_string(Codec::Vp9, &vpcc).unwrap();
            assert_eq!(derived.profile, crate::CodecProfile::Vp9Profile0, "{label}");
            let mut samples = Vec::new();
            for index in 0..FRAMES {
                let source = frame(320, 240, index, input_format);
                samples.extend(encode_frame(encoder.as_mut(), &source, index).unwrap());
            }
            samples.extend(block_on(encoder.finish()).unwrap());
            assert_eq!(samples.len() as u64, FRAMES, "{label}");
            assert!(samples[0].is_sync, "{label}");
            for (index, sample) in samples.iter().enumerate() {
                let tick = index as i64 * 1_001;
                assert_eq!((sample.dts, sample.pts), (tick, tick), "{label}");
                assert_eq!(
                    zvidlib_vp9_syntax::key_frame_vpcc(&sample.data, derived_level(&vpcc))
                        .is_some(),
                    sample.is_sync,
                    "{label} frame {index}"
                );
            }

            let decoder_config = VideoDecoderConfig {
                codec: Codec::Vp9,
                profile: crate::CodecProfile::Vp9Profile0,
                coded_dimensions: VideoDimensions::new(320, 240, &limits).unwrap(),
                output_format: PixelFormat::Rgba8,
                color_range: ColorRange::Limited,
                hardware: crate::HardwarePreference::Avoid,
                configuration: vpcc,
            };
            let samples = samples
                .into_iter()
                .enumerate()
                .map(|(index, sample)| EncodedVideoSample {
                    presentation_index: FrameIndex(index as u64),
                    random_access: sample.is_sync,
                    data: sample.data,
                })
                .collect();
            let mut reader = ExactFrameReader::new(
                &crate::native_vp9_video_decoder_factory(),
                decoder_config,
                samples,
                limits,
            )
            .unwrap();
            let mut worst = f64::INFINITY;
            for index in 0..FRAMES {
                let decoded = reader
                    .get(FrameIndex(index), &CancellationToken::new())
                    .unwrap();
                let reference = frame(320, 240, index, PixelFormat::Rgba8);
                worst = worst.min(psnr(&reference, &decoded));
            }
            eprintln!("{label}: worst PSNR {worst:.1} dB");
            assert!(worst > 30.0, "{label}: worst PSNR {worst:.1} dB");
        }
    }

    /// The level a `vpcC` names.
    fn derived_level(vpcc: &[u8]) -> u8 {
        vpcc[13]
    }

    /// What a VP9 request asks Media Foundation for, and what it refuses,
    /// names VP9 rather than HEVC, on every Windows host.
    #[test]
    fn vp9_settings_ask_for_vp9_profile_0() {
        assert_eq!(OutputFormat::Vp9.subtype(), MFVideoFormat_VP90);
        assert_eq!(
            OutputFormat::Vp9.profile(),
            eAVEncVP9VProfile_420_8.0 as u32
        );
        assert_eq!(OutputFormat::Vp9.codec(), Codec::Vp9);
        assert_eq!(OutputFormat::Hevc.subtype(), MFVideoFormat_HEVC);
        let mut odd = Settings {
            format: OutputFormat::Vp9,
            ..settings(30, 1)
        };
        odd.width = 63;
        let reason = odd.unsupported_reason().unwrap();
        assert!(reason.contains("VP9"), "{reason}");
        let error = unavailable(MftClass::Hardware, OutputFormat::Vp9, Vec::new());
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(error.message().contains("VP9"), "{}", error.message());
    }

    #[test]
    fn vp9_profile_2_settings_ask_for_10_bits_and_feed_p010() {
        let format = OutputFormat::Vp9Profile2;
        assert_eq!(format.subtype(), MFVideoFormat_VP90);
        assert_eq!(format.profile(), eAVEncVP9VProfile_420_10.0 as u32);
        assert_eq!((format.codec(), format.nal()), (Codec::Vp9, None));
        let with = |input_format| Settings {
            format,
            input_format,
            quality: Some(70),
            ..settings(30, 1)
        };
        for input in [
            PixelFormat::Yuv420p10,
            PixelFormat::Rgba8,
            PixelFormat::Bgra8,
        ] {
            assert_eq!(with(input).unsupported_reason(), None, "{input:?}");
        }
        let reason = with(PixelFormat::Yuv420p8).unsupported_reason().unwrap();
        assert!(reason.contains("Yuv420p10"), "{reason}");
        let described = Settings {
            color_description: Some(ColorDescription::HDR10),
            ..with(PixelFormat::Yuv420p10)
        };
        assert!(described.unsupported_reason().is_some());
        // 10-bit input is fed as P010, never as 8-bit NV12.
        assert_eq!(
            feeds(&with(PixelFormat::Yuv420p10), MftClass::Hardware),
            &[Feed::P010]
        );
        assert_eq!(
            feeds(&with(PixelFormat::Rgba8), MftClass::Software),
            &[Feed::P010]
        );
    }

    /// The first class of MFT this host has, as an encoder, or `None` to skip.
    fn any_encoder(settings: Settings) -> Option<Box<dyn VideoEncoder>> {
        [MftClass::Hardware, MftClass::Software]
            .into_iter()
            .find_map(|class| create(settings, class, &Limits::default()).ok())
            .or_else(|| {
                eprintln!("skipping: this host has no Media Foundation HEVC encoder");
                None
            })
    }

    fn encode_frame(
        encoder: &mut dyn VideoEncoder,
        source: &VideoFrame,
        index: u64,
    ) -> Result<Vec<EncodedSample>> {
        block_on(encoder.encode(
            FrameIndex(index),
            FrameSource::Cpu(CpuFrameSource {
                frame: source,
                orientation: Orientation::TopLeft,
            }),
        ))
    }

    /// Dropping a request before it resolves is how a caller cancels: the
    /// stream stops, every later call says so, and the encoder still shuts
    /// down promptly rather than draining a stream nobody wants.
    #[test]
    fn dropping_a_pending_request_cancels_the_stream() {
        let settings = round_trip_settings(PixelFormat::Rgba8);
        let source = frame(320, 240, 0, PixelFormat::Rgba8);
        for pending in ["encode", "finish"] {
            let Some(mut encoder) = any_encoder(settings) else {
                return;
            };
            encode_frame(encoder.as_mut(), &source, 0).unwrap();
            // Built and dropped without being awaited to completion.
            if pending == "encode" {
                drop(encoder.encode(
                    FrameIndex(1),
                    FrameSource::Cpu(CpuFrameSource {
                        frame: &source,
                        orientation: Orientation::TopLeft,
                    }),
                ));
            } else {
                drop(encoder.finish());
            }
            let error = encode_frame(encoder.as_mut(), &source, 2).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Canceled, "{pending}: {error}");
            let error = block_on(encoder.finish()).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Canceled, "{pending}: {error}");
            let started = Instant::now();
            drop(encoder);
            assert!(
                started.elapsed() < STALL_TIMEOUT,
                "{pending}: shutdown waited"
            );
        }
    }

    #[test]
    fn a_finished_encoder_rejects_further_work_and_frames_must_be_consecutive() {
        let settings = round_trip_settings(PixelFormat::Rgba8);
        let Some(mut encoder) = any_encoder(settings) else {
            return;
        };
        let source = frame(320, 240, 0, PixelFormat::Rgba8);
        let error = encode_frame(encoder.as_mut(), &source, 1).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let wrong = frame(320, 240, 0, PixelFormat::Bgra8);
        let error = encode_frame(encoder.as_mut(), &wrong, 0).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);

        encode_frame(encoder.as_mut(), &source, 0).unwrap();
        let drained = block_on(encoder.finish()).unwrap();
        assert!(drained.len() <= 1);
        let error = encode_frame(encoder.as_mut(), &source, 1).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidState);
        let error = block_on(encoder.finish()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidState);
    }

    /// An MFT that does not publish its parameter sets on its output type is
    /// probed with a throwaway frame instead. Where an MFT does publish them,
    /// the probe has to agree, which is what keeps the probe path honest on a
    /// host whose encoder never needs it.
    #[test]
    fn the_probe_encode_finds_the_parameter_sets_the_sequence_header_declares() {
        let checked = run_on_mf_thread("zvidlib-mf-hevc-test", move || {
            let mut checked = 0;
            for format in [
                OutputFormat::Hevc,
                OutputFormat::H264(CodecProfile::H264High),
            ] {
                let settings = Settings {
                    format,
                    ..round_trip_settings(PixelFormat::Rgba8)
                };
                let nal = format.nal().unwrap();
                for class in [MftClass::Hardware, MftClass::Software] {
                    for activate in candidates(class, format)? {
                        let Ok(mft) = Mft::open(activate.clone(), class, &settings) else {
                            continue;
                        };
                        let header = mft.sequence_header(nal);
                        drop(mft);
                        let probed = probe_parameter_sets(activate, class, &settings, nal)?;
                        assert!(probed.decoder_config().is_some(), "{format:?}");
                        if header.is_complete() {
                            assert_eq!(probed, header, "{format:?}");
                            checked += 1;
                        }
                    }
                }
            }
            Ok(checked)
        })
        .unwrap();
        eprintln!("compared {checked} encoder(s)");
    }

    /// `frame` with each plane's rows reversed, or padded to a wider stride.
    fn relaid(frame: &VideoFrame, flip: bool, padding: usize) -> VideoFrame {
        let planes = frame
            .planes
            .iter()
            .enumerate()
            .map(|(index, plane)| {
                let bytes = if frame.pixel_format == PixelFormat::Yuv420p8 {
                    frame.dimensions.width as usize / if index == 0 { 1 } else { 2 }
                } else {
                    frame.dimensions.width as usize * 4
                };
                let mut rows: Vec<&[u8]> = plane.data.chunks_exact(plane.stride).collect();
                if flip {
                    rows.reverse();
                }
                let stride = bytes + padding;
                let mut data = Vec::with_capacity(rows.len() * stride);
                for row in rows {
                    data.extend_from_slice(&row[..bytes]);
                    data.resize(data.len() + padding, 0xa5);
                }
                Plane { data, stride }
            })
            .collect();
        VideoFrame::new(
            frame.dimensions,
            frame.pixel_format,
            frame.color_range,
            planes,
            &Limits::default(),
        )
        .unwrap()
    }

    /// The per-frame conversion on the caller's thread, which runs on every
    /// Windows host whether or not it has an encoder: orientation and stride
    /// never change the bytes handed over, and every input format of one
    /// picture arrives as the same NV12 - which also pins the BGRA swizzle
    /// and the chroma interleave against the native encoder's own kernels.
    #[test]
    fn every_input_layout_converts_to_the_same_encoder_input() {
        let convert = |feed, format, frame: &VideoFrame, orientation| {
            let settings = round_trip_settings(format);
            MfVideoEncoder::payload(
                feed,
                &settings,
                FrameSource::Cpu(CpuFrameSource { frame, orientation }),
            )
            .unwrap()
        };
        let mut by_feed: Vec<(Feed, Vec<u8>)> = Vec::new();
        for (feed, format) in [
            (Feed::Argb32, PixelFormat::Rgba8),
            (Feed::Argb32, PixelFormat::Bgra8),
            (Feed::Nv12, PixelFormat::Rgba8),
            (Feed::Nv12, PixelFormat::Bgra8),
            (Feed::Nv12, PixelFormat::Yuv420p8),
        ] {
            let source = frame(320, 240, 3, format);
            let expected = convert(feed, format, &source, Orientation::TopLeft);
            assert_eq!(expected.len(), feed.frame_len(320, 240));
            let padded = relaid(&source, false, 12);
            assert_eq!(
                convert(feed, format, &padded, Orientation::TopLeft),
                expected,
                "{feed:?} from padded {format:?}"
            );
            let flipped = relaid(&source, true, 12);
            assert_eq!(
                convert(feed, format, &flipped, Orientation::BottomLeft),
                expected,
                "{feed:?} from bottom-up {format:?}"
            );
            match by_feed.iter().find(|(known, _)| *known == feed) {
                Some((_, first)) => assert!(*first == expected, "{feed:?} from {format:?}"),
                None => by_feed.push((feed, expected)),
            }
        }
        // ARGB32 is BGRA in memory.
        let rgba = frame(320, 240, 3, PixelFormat::Rgba8);
        let bgra = frame(320, 240, 3, PixelFormat::Bgra8);
        assert_eq!(
            convert(
                Feed::Argb32,
                PixelFormat::Rgba8,
                &rgba,
                Orientation::TopLeft
            ),
            bgra.planes[0].data
        );
        // A frame that is not the configured format is refused, not converted.
        let error = MfVideoEncoder::payload(
            Feed::Nv12,
            &round_trip_settings(PixelFormat::Rgba8),
            FrameSource::Cpu(CpuFrameSource {
                frame: &bgra,
                orientation: Orientation::TopLeft,
            }),
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    fn settings(timescale: u32, frame_duration: u32) -> Settings {
        Settings {
            format: OutputFormat::Hevc,
            width: 64,
            height: 64,
            input_format: PixelFormat::Rgba8,
            timescale,
            frame_duration,
            bits_per_second: 1_000_000,
            quality: None,
            keyframe_interval: 30,
            color_description: None,
        }
    }

    #[test]
    fn frame_times_round_trip_through_media_foundation_units() {
        for (timescale, frame_duration) in [(30, 1), (30_000, 1_001), (90_000, 3_003), (600, 25)] {
            let settings = settings(timescale, frame_duration);
            for index in [0, 1, 2, 29, 30, 1_000, 123_456] {
                assert_eq!(
                    settings.frame_at(settings.sample_time(index)),
                    index,
                    "{timescale}/{frame_duration} frame {index}"
                );
            }
        }
        assert_eq!(settings(30_000, 1_001).frame_rate(), (30_000 << 32) | 1_001);
        assert_eq!(settings(60, 2).frame_rate(), (30 << 32) | 1);
    }

    #[test]
    fn settings_reject_what_media_foundation_cannot_take() {
        assert_eq!(settings(30, 1).unsupported_reason(), None);
        let mut odd = settings(30, 1);
        odd.width = 63;
        assert!(odd.unsupported_reason().is_some());
        let mut gray = settings(30, 1);
        gray.input_format = PixelFormat::Gray8;
        assert!(gray.unsupported_reason().is_some());
        assert!(settings(10_000_000, 1).unsupported_reason().is_some());

        let mut hdr10 = settings(30, 1);
        hdr10.color_description = Some(ColorDescription::HDR10);
        assert_eq!(hdr10.unsupported_reason(), None);
        // BT.2020 constant luminance is not a matrix the input is converted with.
        let mut constant_luminance = hdr10;
        constant_luminance.color_description = Some(ColorDescription {
            matrix_coefficients: 10,
            ..ColorDescription::HDR10
        });
        assert!(constant_luminance.unsupported_reason().is_some());
        // Only HEVC rewrites its SPS to signal one.
        for format in [
            OutputFormat::H264(CodecProfile::H264High),
            OutputFormat::Vp9,
        ] {
            let other = Settings { format, ..hdr10 };
            assert!(other.unsupported_reason().is_some(), "{format:?}");
        }
    }

    /// A color description's BT.709 or BT.2020 matrix converts RGB input on
    /// the CPU with that matrix; a BT.601 one converts as no description
    /// does.
    #[test]
    fn rgb_input_is_converted_with_the_signaled_matrix() {
        let (width, height) = (320, 240);
        let convert = |format, color| {
            let settings = Settings {
                color_description: color,
                ..round_trip_settings(format)
            };
            let source = frame(width, height, 3, format);
            MfVideoEncoder::payload(
                Feed::Nv12,
                &settings,
                FrameSource::Cpu(CpuFrameSource {
                    frame: &source,
                    orientation: Orientation::TopLeft,
                }),
            )
            .unwrap()
        };
        let plain = convert(PixelFormat::Rgba8, None);
        let smpte170m = ColorDescription {
            color_primaries: 6,
            transfer_characteristics: 6,
            matrix_coefficients: 6,
        };
        assert!(convert(PixelFormat::Rgba8, Some(smpte170m)) == plain);

        let rgba = frame(width, height, 3, PixelFormat::Rgba8);
        let (w, h) = (width as usize, height as usize);
        for (color, weights) in [
            (ColorDescription::BT709, (0.2126, 0.0722)),
            (ColorDescription::HDR10, (0.2627, 0.0593)),
        ] {
            let mut expected = vec![0; w * h * 3 / 2];
            let (luma, chroma) = expected.split_at_mut(w * h);
            let row = |y: usize| &rgba.planes[0].data[y * w * 4..][..w * 4];
            for (y, out) in luma.chunks_exact_mut(w).enumerate() {
                colorconv::luma_row_weighted(row(y), out, weights);
            }
            let (mut cb, mut cr) = (vec![0; w / 2], vec![0; w / 2]);
            for (pair, out) in chroma.chunks_exact_mut(w).enumerate() {
                colorconv::chroma_row_pair_weighted(
                    row(pair * 2),
                    row(pair * 2 + 1),
                    &mut cb,
                    &mut cr,
                    weights,
                );
                for ((out, &cb), &cr) in out.chunks_exact_mut(2).zip(&cb).zip(&cr) {
                    out.copy_from_slice(&[cb, cr]);
                }
            }
            for format in [PixelFormat::Rgba8, PixelFormat::Bgra8] {
                let converted = convert(format, Some(color));
                assert!(converted == expected, "{color:?} from {format:?}");
                assert!(converted != plain, "{color:?} from {format:?}");
            }
        }
    }

    #[test]
    fn a_lost_device_is_a_graphics_error_and_anything_else_is_a_codec_error() {
        for (code, name) in DEVICE_LOST {
            let error = mf_error(
                "encoder rejected a frame",
                windows::core::Error::from_hresult(HRESULT(code as i32)),
            );
            assert_eq!(error.kind(), ErrorKind::Graphics, "{name}");
            assert!(error.message().contains(name), "{}", error.message());
            assert!(error.message().contains("create a new encoder"));
        }
        let error = mf_error(
            "encoder rejected a frame",
            windows::core::Error::from_hresult(MF_E_NOTACCEPTING),
        );
        assert_eq!(error.kind(), ErrorKind::Codec);
    }

    #[test]
    fn rgb_input_is_swizzled_and_nv12_interleaves_chroma() {
        let mut dst = [0; 8];
        swap_red_blue(&[1, 2, 3, 4, 5, 6, 7, 8], &mut dst);
        assert_eq!(dst, [3, 2, 1, 4, 7, 6, 5, 8]);
        assert_eq!(Feed::Nv12.frame_len(64, 32), 64 * 32 * 3 / 2);
        assert_eq!(Feed::Argb32.stride(64), 256);
    }

    fn main10_settings(input_format: PixelFormat) -> Settings {
        Settings {
            format: OutputFormat::HevcMain10,
            ..round_trip_settings(input_format)
        }
    }

    /// What a [`FakeTransform`] was asked for, in order.
    #[derive(Debug, Default, PartialEq)]
    struct Negotiation {
        /// The `MF_MT_MPEG2_PROFILE` of each output type offered.
        profiles: Vec<u32>,
        /// The subtype of each input type offered.
        inputs: Vec<GUID>,
    }

    /// An encoder MFT that only negotiates: it takes the output profiles and
    /// input subtypes it is given and records every type it is offered,
    /// standing in for the vendor MFTs CI's runners lack.
    #[implement(IMFTransform)]
    struct FakeTransform {
        profiles: Vec<u32>,
        inputs: Vec<GUID>,
        seen: Rc<RefCell<Negotiation>>,
    }

    /// `IMFTransform` methods the fake does not model, each failing with
    /// `E_NOTIMPL`. A macro keeps them to one line of the file.
    macro_rules! not_implemented {
        ($($name:ident($($argument:ty),*) -> $output:ty;)*) => {$(
            fn $name(&self, $(_: $argument),*) -> windows::core::Result<$output> { Err(E_NOTIMPL.into()) }
        )*};
    }

    impl IMFTransform_Impl for FakeTransform_Impl {
        not_implemented! {
            GetStreamLimits(*mut u32, *mut u32, *mut u32, *mut u32) -> ();
            GetStreamCount(*mut u32, *mut u32) -> ();
            GetStreamIDs(u32, *mut u32, u32, *mut u32) -> ();
            GetInputStreamInfo(u32, *mut MFT_INPUT_STREAM_INFO) -> ();
            GetOutputStreamInfo(u32) -> MFT_OUTPUT_STREAM_INFO;
            GetAttributes() -> IMFAttributes;
            GetInputStreamAttributes(u32) -> IMFAttributes;
            GetOutputStreamAttributes(u32) -> IMFAttributes;
            DeleteInputStream(u32) -> ();
            AddInputStreams(u32, *const u32) -> ();
            GetInputAvailableType(u32, u32) -> IMFMediaType;
            GetOutputAvailableType(u32, u32) -> IMFMediaType;
            GetInputCurrentType(u32) -> IMFMediaType;
            GetOutputCurrentType(u32) -> IMFMediaType;
            GetInputStatus(u32) -> u32;
            GetOutputStatus() -> u32;
            SetOutputBounds(i64, i64) -> ();
            ProcessEvent(u32, Ref<IMFMediaEvent>) -> ();
            ProcessMessage(MFT_MESSAGE_TYPE, usize) -> ();
            ProcessInput(u32, Ref<IMFSample>, u32) -> ();
            ProcessOutput(u32, u32, *mut MFT_OUTPUT_DATA_BUFFER, *mut u32) -> ();
        }
        fn SetOutputType(
            &self,
            _: u32,
            media_type: Ref<IMFMediaType>,
            _: u32,
        ) -> windows::core::Result<()> {
            // SAFETY: a plain attribute read on a live media type.
            let profile = unsafe { media_type.ok()?.GetUINT32(&MF_MT_MPEG2_PROFILE)? };
            self.seen.borrow_mut().profiles.push(profile);
            if !self.profiles.contains(&profile) {
                return Err(MF_E_INVALIDMEDIATYPE.into());
            }
            Ok(())
        }
        fn SetInputType(
            &self,
            _: u32,
            media_type: Ref<IMFMediaType>,
            _: u32,
        ) -> windows::core::Result<()> {
            // SAFETY: a plain attribute read on a live media type.
            let subtype = unsafe { media_type.ok()?.GetGUID(&MF_MT_SUBTYPE)? };
            self.seen.borrow_mut().inputs.push(subtype);
            if !self.inputs.contains(&subtype) {
                return Err(MF_E_INVALIDMEDIATYPE.into());
            }
            Ok(())
        }
    }

    /// Negotiates `settings` with a fake MFT of `class` that takes `profiles`
    /// and `inputs`, returning the layout chosen and what the fake was offered.
    fn negotiate_with(
        settings: Settings,
        class: MftClass,
        profiles: &[eAVEncH265VProfile],
        inputs: &[GUID],
    ) -> (std::result::Result<Feed, String>, Negotiation) {
        let profiles: Vec<u32> = profiles.iter().map(|profile| profile.0 as u32).collect();
        negotiate_with_profiles(settings, class, profiles, inputs)
    }

    /// [`negotiate_with`] for `MF_MT_MPEG2_PROFILE` values of any codec.
    fn negotiate_with_profiles(
        settings: Settings,
        class: MftClass,
        profiles: Vec<u32>,
        inputs: &[GUID],
    ) -> (std::result::Result<Feed, String>, Negotiation) {
        let inputs = inputs.to_vec();
        run_on_mf_thread("zvidlib-mf-encode-negotiation-test", move || {
            let seen = Rc::<RefCell<Negotiation>>::default();
            let transform: IMFTransform = FakeTransform {
                profiles,
                inputs,
                seen: Rc::clone(&seen),
            }
            .into();
            let chosen =
                negotiate(&transform, class, &settings).map_err(|error| error.message().to_owned());
            drop(transform);
            Ok((chosen, seen.take()))
        })
        .unwrap()
    }

    fn av1_settings(input_format: PixelFormat) -> Settings {
        Settings {
            format: OutputFormat::Av1,
            quality: Some(70),
            ..round_trip_settings(input_format)
        }
    }

    fn h264_settings(profile: CodecProfile, input_format: PixelFormat) -> Settings {
        Settings {
            format: OutputFormat::H264(profile),
            ..round_trip_settings(input_format)
        }
    }

    /// H.264 High 10 is asked for as `eAVEncH264VProfile_High10` and fed
    /// `Yuv420p10` as P010, never 8-bit NV12; an MFT without the profile is
    /// not used.
    #[test]
    fn h264_high_10_asks_for_its_profile_and_feeds_p010() {
        let high10 = vec![eAVEncH264VProfile_High10.0 as u32];
        let settings = h264_settings(CodecProfile::H264High10, PixelFormat::Yuv420p10);
        assert_eq!(settings.unsupported_reason(), None);
        assert_eq!(settings.format.name(), "H.264 High 10");
        let (chosen, seen) = negotiate_with_profiles(
            settings,
            MftClass::Hardware,
            high10.clone(),
            &[MFVideoFormat_NV12, MFVideoFormat_P010],
        );
        assert_eq!(chosen, Ok(Feed::P010));
        assert_eq!(seen.profiles, high10);
        assert_eq!(seen.inputs, [MFVideoFormat_P010]);
        let (chosen, _) = negotiate_with_profiles(
            settings,
            MftClass::Hardware,
            vec![eAVEncH264VProfile_High.0 as u32],
            &[MFVideoFormat_P010],
        );
        assert!(chosen.is_err());
        // RGB would lose its ten bits on the way, so only `Yuv420p10` is taken.
        for format in [PixelFormat::Rgba8, PixelFormat::Yuv420p8] {
            let reason = h264_settings(CodecProfile::H264High10, format)
                .unsupported_reason()
                .unwrap();
            assert!(reason.contains("Yuv420p10"), "{reason}");
        }
    }

    /// H.264 High 4:2:2 is asked for as `eAVEncH264VProfile_422` and fed only
    /// ARGB32 to a hardware MFT, which converts it to 4:2:2 itself: no 4:2:0
    /// layout is offered, and a software MFT gets nothing to negotiate.
    #[test]
    fn h264_high_422_asks_for_its_profile_and_feeds_argb32_only() {
        let high422 = vec![eAVEncH264VProfile_422.0 as u32];
        let settings = h264_settings(CodecProfile::H264High422, PixelFormat::Bgra8);
        assert_eq!(settings.unsupported_reason(), None);
        assert_eq!(settings.format.name(), "H.264 High 4:2:2");
        let (chosen, seen) = negotiate_with_profiles(
            settings,
            MftClass::Hardware,
            high422.clone(),
            &[MFVideoFormat_NV12, MFVideoFormat_ARGB32],
        );
        assert_eq!(chosen, Ok(Feed::Argb32));
        assert_eq!(seen.profiles, high422);
        assert_eq!(seen.inputs, [MFVideoFormat_ARGB32]);
        let (chosen, seen) = negotiate_with_profiles(
            settings,
            MftClass::Hardware,
            high422.clone(),
            &[MFVideoFormat_NV12],
        );
        assert!(chosen.is_err());
        assert_eq!(seen.inputs, [MFVideoFormat_ARGB32]);
        let (chosen, seen) = negotiate_with_profiles(
            settings,
            MftClass::Software,
            high422,
            &[MFVideoFormat_NV12, MFVideoFormat_ARGB32],
        );
        let reason = chosen.unwrap_err();
        assert!(reason.contains("no input layout"), "{reason}");
        assert!(seen.inputs.is_empty());
        for format in [PixelFormat::Yuv422p10, PixelFormat::Yuv420p8] {
            let reason = h264_settings(CodecProfile::H264High422, format)
                .unsupported_reason()
                .unwrap();
            assert!(reason.contains("Rgba8 or Bgra8"), "{reason}");
        }
    }

    /// AV1 is asked for as 8-bit 4:2:0 Main, and takes NV12, or ARGB32 where a
    /// hardware MFT converts RGB itself, as the other 8-bit formats do.
    #[test]
    fn av1_asks_for_the_main_420_8_profile_and_feeds_nv12_or_argb32() {
        let main = vec![eAVEncAV1VProfile_Main_420_8.0 as u32];
        let (chosen, seen) = negotiate_with_profiles(
            av1_settings(PixelFormat::Rgba8),
            MftClass::Hardware,
            main.clone(),
            &[MFVideoFormat_ARGB32, MFVideoFormat_NV12],
        );
        assert_eq!(chosen, Ok(Feed::Argb32));
        assert_eq!(seen.profiles, main);
        let (chosen, seen) = negotiate_with_profiles(
            av1_settings(PixelFormat::Yuv420p8),
            MftClass::Hardware,
            main.clone(),
            &[MFVideoFormat_NV12],
        );
        assert_eq!(chosen, Ok(Feed::Nv12));
        assert_eq!(seen.inputs, [MFVideoFormat_NV12]);
        // An MFT without Main 4:2:0 8-bit is not used.
        let (chosen, _) = negotiate_with_profiles(
            av1_settings(PixelFormat::Yuv420p8),
            MftClass::Hardware,
            vec![eAVEncAV1VProfile_Main_420_10.0 as u32],
            &[MFVideoFormat_NV12],
        );
        assert!(chosen.is_err());

        assert_eq!(OutputFormat::Av1.subtype(), MFVideoFormat_AV1);
        assert_eq!(OutputFormat::Av1.codec(), Codec::Av1);
        assert_eq!(OutputFormat::Av1.nal(), None);
        assert_eq!(av1_settings(PixelFormat::Bgra8).unsupported_reason(), None);
        let gray = av1_settings(PixelFormat::Gray8)
            .unsupported_reason()
            .unwrap();
        assert!(gray.contains("AV1") && gray.contains("Yuv420p8"), "{gray}");
        let colored = Settings {
            color_description: Some(ColorDescription::HDR10),
            ..av1_settings(PixelFormat::Yuv420p8)
        };
        assert!(colored.unsupported_reason().is_some());
    }

    #[test]
    fn main10_asks_for_the_main10_profile_and_feeds_p010() {
        let both = [
            eAVEncH265VProfile_Main_420_8,
            eAVEncH265VProfile_Main_420_10,
        ];
        // A hardware MFT that converts RGB itself gets ARGB32.
        let (chosen, seen) = negotiate_with(
            main10_settings(PixelFormat::Rgba8),
            MftClass::Hardware,
            &both,
            &[MFVideoFormat_ARGB32, MFVideoFormat_P010],
        );
        assert_eq!(chosen, Ok(Feed::Argb32));
        assert_eq!(
            seen.profiles,
            [eAVEncH265VProfile_Main_420_10.0 as u32],
            "Main 10 is the profile asked for"
        );
        // One that does not falls back to P010, never to 8-bit NV12.
        let (chosen, seen) = negotiate_with(
            main10_settings(PixelFormat::Bgra8),
            MftClass::Hardware,
            &both,
            &[MFVideoFormat_NV12, MFVideoFormat_P010],
        );
        assert_eq!(chosen, Ok(Feed::P010));
        assert_eq!(seen.inputs, [MFVideoFormat_ARGB32, MFVideoFormat_P010]);
        // 10-bit input goes straight to P010.
        let (chosen, seen) = negotiate_with(
            main10_settings(PixelFormat::Yuv420p10),
            MftClass::Hardware,
            &both,
            &[MFVideoFormat_ARGB32, MFVideoFormat_P010],
        );
        assert_eq!(chosen, Ok(Feed::P010));
        assert_eq!(seen.inputs, [MFVideoFormat_P010]);
        // HEVC Main is still 8-bit Main with NV12.
        let (chosen, seen) = negotiate_with(
            round_trip_settings(PixelFormat::Yuv420p8),
            MftClass::Hardware,
            &both,
            &[MFVideoFormat_NV12, MFVideoFormat_P010],
        );
        assert_eq!(chosen, Ok(Feed::Nv12));
        assert_eq!(
            seen,
            Negotiation {
                profiles: vec![eAVEncH265VProfile_Main_420_8.0 as u32],
                inputs: vec![MFVideoFormat_NV12],
            }
        );
    }

    /// HDR10 is Main 10 with BT.2020: RGB input is converted with that matrix
    /// on the CPU, so it reaches the MFT as P010 rather than as ARGB32 the MFT
    /// might convert with another matrix, and the settings are accepted.
    #[test]
    fn hdr10_main10_converts_rgb_on_the_cpu_and_feeds_p010() {
        let hdr10 = Settings {
            color_description: Some(ColorDescription::HDR10),
            ..main10_settings(PixelFormat::Rgba8)
        };
        assert_eq!(hdr10.unsupported_reason(), None);
        let (chosen, seen) = negotiate_with(
            hdr10,
            MftClass::Hardware,
            &[eAVEncH265VProfile_Main_420_10],
            &[MFVideoFormat_ARGB32, MFVideoFormat_P010],
        );
        assert_eq!(chosen, Ok(Feed::P010));
        assert_eq!(seen.inputs, [MFVideoFormat_P010]);
    }

    #[test]
    fn an_mft_without_main10_or_p010_is_refused() {
        let (chosen, seen) = negotiate_with(
            main10_settings(PixelFormat::Yuv420p10),
            MftClass::Hardware,
            &[eAVEncH265VProfile_Main_420_8],
            &[MFVideoFormat_NV12, MFVideoFormat_P010],
        );
        let error = chosen.expect_err("an MFT without Main 10 is not used for it");
        assert!(error.contains("output format"), "{error}");
        assert!(
            seen.inputs.is_empty(),
            "no input type follows a refused output"
        );

        let (chosen, seen) = negotiate_with(
            main10_settings(PixelFormat::Rgba8),
            MftClass::Software,
            &[eAVEncH265VProfile_Main_420_10],
            &[MFVideoFormat_ARGB32, MFVideoFormat_NV12],
        );
        let error = chosen.expect_err("Main 10 input is P010 or nothing");
        assert!(error.contains("input format"), "{error}");
        assert_eq!(
            seen.inputs,
            [MFVideoFormat_P010],
            "software MFTs get no ARGB32"
        );
    }

    #[test]
    fn main10_takes_10_bit_or_rgb_input_and_names_itself() {
        for input_format in [
            PixelFormat::Rgba8,
            PixelFormat::Bgra8,
            PixelFormat::Yuv420p10,
        ] {
            assert_eq!(main10_settings(input_format).unsupported_reason(), None);
        }
        let reason = main10_settings(PixelFormat::Yuv420p8)
            .unsupported_reason()
            .unwrap();
        assert!(
            reason.contains("HEVC Main 10") && reason.contains("Yuv420p10"),
            "{reason}"
        );
        assert!(
            round_trip_settings(PixelFormat::Yuv420p10)
                .unsupported_reason()
                .is_some()
        );
        assert_eq!(OutputFormat::HevcMain10.codec(), Codec::Hevc);
        assert_eq!(OutputFormat::HevcMain10.nal(), Some(NalCodec::Hevc));
        assert_eq!(OutputFormat::HevcMain10.subtype(), MFVideoFormat_HEVC);
        assert_eq!(
            OutputFormat::HevcMain10.profile(),
            eAVEncH265VProfile_Main_420_10.0 as u32
        );
        assert_eq!(Feed::P010.stride(64), 128);
        assert_eq!(Feed::P010.frame_len(64, 32), 64 * 32 * 3);
        let black = Feed::P010.black(4, 2);
        assert_eq!(black.len(), Feed::P010.frame_len(4, 2));
        assert_eq!(&black[..2], &(64_u16 << 6).to_le_bytes());
        assert_eq!(&black[16..18], &(512_u16 << 6).to_le_bytes());
    }

    /// A 10-bit picture whose every sample is distinct in its low bits, so a
    /// lost bit or a misplaced plane shows.
    fn yuv420p10_frame(width: u32, height: u32, index: u64) -> VideoFrame {
        let limits = Limits::default();
        let (w, h) = (width as usize, height as usize);
        let words = |count: usize, base: usize, step: usize| -> Vec<u8> {
            (0..count)
                .flat_map(|offset| {
                    let value = 64 + (base + offset * step + index as usize * 5) % 876;
                    (value as u16).to_le_bytes()
                })
                .collect()
        };
        VideoFrame::new(
            VideoDimensions::new(width, height, &limits).unwrap(),
            PixelFormat::Yuv420p10,
            ColorRange::Limited,
            vec![
                Plane {
                    data: words(w * h, 0, 3),
                    stride: w * 2,
                },
                Plane {
                    data: words(w * h / 4, 300, 1),
                    stride: w,
                },
                Plane {
                    data: words(w * h / 4, 500, 2),
                    stride: w,
                },
            ],
            &limits,
        )
        .unwrap()
    }

    #[test]
    fn p010_keeps_10_bit_input_and_widens_8_bit_conversions() {
        let settings = Settings {
            width: 8,
            height: 4,
            ..main10_settings(PixelFormat::Yuv420p10)
        };
        let source = yuv420p10_frame(8, 4, 1);
        let word = |bytes: &[u8]| u16::from_le_bytes([bytes[0], bytes[1]]);
        let sample = |plane: usize, x: usize, y: usize| {
            let plane = &source.planes[plane];
            word(&plane.data[y * plane.stride + x * 2..])
        };
        for (orientation, flip) in [
            (Orientation::TopLeft, false),
            (Orientation::BottomLeft, true),
        ] {
            let p010 = MfVideoEncoder::payload(
                Feed::P010,
                &settings,
                FrameSource::Cpu(CpuFrameSource {
                    frame: &source,
                    orientation,
                }),
            )
            .unwrap();
            assert_eq!(p010.len(), Feed::P010.frame_len(8, 4));
            let (luma, chroma) = p010.split_at(8 * 4 * 2);
            for y in 0..4 {
                let from = if flip { 3 - y } else { y };
                for x in 0..8 {
                    assert_eq!(word(&luma[(y * 8 + x) * 2..]), sample(0, x, from) << 6);
                }
            }
            for y in 0..2 {
                let from = if flip { 1 - y } else { y };
                for x in 0..4 {
                    let pair = &chroma[(y * 8 + x * 2) * 2..];
                    assert_eq!(word(pair), sample(1, x, from) << 6);
                    assert_eq!(word(&pair[2..]), sample(2, x, from) << 6);
                }
            }
        }

        let rgba = frame(320, 240, 2, PixelFormat::Rgba8);
        let rgb_settings = main10_settings(PixelFormat::Rgba8);
        let source = FrameSource::Cpu(CpuFrameSource {
            frame: &rgba,
            orientation: Orientation::TopLeft,
        });
        let nv12 = MfVideoEncoder::payload(Feed::Nv12, &rgb_settings, source).unwrap();
        let p010 = MfVideoEncoder::payload(Feed::P010, &rgb_settings, source).unwrap();
        assert_eq!(p010.len(), nv12.len() * 2);
        for (word, &value) in p010.chunks_exact(2).zip(&nv12) {
            assert_eq!(
                u16::from_le_bytes([word[0], word[1]]),
                u16::from(value) << 8
            );
        }
    }

    /// On a host with a hardware MFT that offers Main 10, a `Yuv420p10`
    /// stream keeps its ten bits through the crate's own decoder; elsewhere,
    /// including CI's GPU-less runners, it is skipped.
    #[test]
    fn a_hardware_main10_mft_round_trips_10_bit_input() {
        const FRAMES: u64 = 8;
        let limits = Limits::default();
        let settings = main10_settings(PixelFormat::Yuv420p10);
        let mut encoder = match create(settings, MftClass::Hardware, &limits) {
            Ok(encoder) => encoder,
            Err(error) => {
                eprintln!("skipping hardware HEVC Main 10: {error}");
                return;
            }
        };
        let hvcc = encoder.config().decoder_config.clone();
        assert_eq!(hvcc[9] & 0x1f, 2, "general_profile_idc is Main 10");
        assert_eq!(hvcc[8 + 17] & 7, 2, "10-bit luma");
        let frames: Vec<VideoFrame> = (0..FRAMES)
            .map(|index| yuv420p10_frame(320, 240, index))
            .collect();
        let mut samples = Vec::new();
        for (index, source) in frames.iter().enumerate() {
            samples.extend(
                block_on(encoder.encode(
                    FrameIndex(index as u64),
                    FrameSource::Cpu(CpuFrameSource {
                        frame: source,
                        orientation: Orientation::TopLeft,
                    }),
                ))
                .unwrap(),
            );
        }
        samples.extend(block_on(encoder.finish()).unwrap());
        assert_eq!(samples.len() as u64, FRAMES);
        let mut reader = ExactFrameReader::new(
            &native_hevc_video_decoder_factory(),
            VideoDecoderConfig {
                codec: Codec::Hevc,
                profile: CodecProfile::HevcMain10,
                coded_dimensions: VideoDimensions::new(320, 240, &limits).unwrap(),
                output_format: PixelFormat::Yuv420p10,
                color_range: ColorRange::Limited,
                hardware: crate::HardwarePreference::Avoid,
                configuration: hvcc,
            },
            samples
                .into_iter()
                .enumerate()
                .map(|(index, sample)| EncodedVideoSample {
                    presentation_index: FrameIndex(index as u64),
                    random_access: sample.is_sync,
                    data: sample.data,
                })
                .collect(),
            limits,
        )
        .unwrap();
        for (index, source) in frames.iter().enumerate() {
            let decoded = reader
                .get(FrameIndex(index as u64), &CancellationToken::new())
                .unwrap();
            let (a, b) = (&source.planes[0].data, &decoded.planes[0].data);
            let squared: f64 = a
                .chunks_exact(2)
                .zip(b.chunks_exact(2))
                .map(|(a, b)| {
                    let a = f64::from(u16::from_le_bytes([a[0], a[1]]));
                    let b = f64::from(u16::from_le_bytes([b[0], b[1]]));
                    (a - b).powi(2)
                })
                .sum();
            let psnr =
                10.0 * (1023.0_f64.powi(2) / (squared / (a.len() / 2) as f64).max(1e-9)).log10();
            assert!(psnr > 30.0, "frame {index}: luma PSNR {psnr:.1} dB");
        }
    }

    /// A planar 10-bit frame of `format` (`Yuv422p10` or `Yuv444p10`) whose
    /// every sample differs from its neighbors.
    fn planar10_frame(width: u32, height: u32, format: PixelFormat) -> VideoFrame {
        let chroma_width = match format {
            PixelFormat::Yuv422p10 => width / 2,
            _ => width,
        };
        let plane = |w: u32, seed: u32| Plane {
            data: (0..w * height)
                .flat_map(|i| (((i * 37 + seed) % 876 + 64) as u16).to_le_bytes())
                .collect(),
            stride: w as usize * 2,
        };
        VideoFrame::new(
            VideoDimensions::new(width, height, &Limits::default()).unwrap(),
            format,
            ColorRange::Limited,
            vec![
                plane(width, 0),
                plane(chroma_width, 300),
                plane(chroma_width, 600),
            ],
            &Limits::default(),
        )
        .unwrap()
    }

    fn rext_settings(format: OutputFormat, input_format: PixelFormat) -> Settings {
        Settings {
            format,
            width: 8,
            height: 4,
            ..round_trip_settings(input_format)
        }
    }

    #[test]
    fn range_extensions_settings_take_their_own_input_and_ask_for_their_profile() {
        for (format, input, feed, profile, rext) in [
            (
                OutputFormat::HevcMain422_10,
                PixelFormat::Yuv422p10,
                Feed::Y210,
                eAVEncH265VProfile_Main_422_10,
                (2, 10),
            ),
            (
                OutputFormat::HevcMain444,
                PixelFormat::Rgba8,
                Feed::Ayuv,
                eAVEncH265VProfile_Main_444_8,
                (3, 8),
            ),
            (
                OutputFormat::HevcMain444_10,
                PixelFormat::Yuv444p10,
                Feed::Y410,
                eAVEncH265VProfile_Main_444_10,
                (3, 10),
            ),
        ] {
            assert_eq!(format.codec(), Codec::Hevc);
            assert_eq!(format.nal(), Some(NalCodec::Hevc));
            assert_eq!(format.subtype(), MFVideoFormat_HEVC);
            assert_eq!(format.profile(), profile.0 as u32);
            assert_eq!(format.rext(), Some(rext));
            let settings = rext_settings(format, input);
            assert_eq!(settings.unsupported_reason(), None, "{format:?}");
            // Always converted on the CPU, whatever the MFT class.
            for class in [MftClass::Hardware, MftClass::Software] {
                assert_eq!(feeds(&settings, class), &[feed], "{format:?}");
            }
            // Main 10's input, or any other 4:2:0, is not this profile's.
            for other in [PixelFormat::Yuv420p10, PixelFormat::Yuv420p8] {
                let reason = rext_settings(format, other).unsupported_reason().unwrap();
                assert!(reason.contains(format.name()), "{reason}");
            }
            // An MFT that offers the profile and the layout takes it.
            let (chosen, seen) = negotiate_with(
                settings,
                MftClass::Hardware,
                &[profile],
                &[MFVideoFormat_NV12, feed.subtype()],
            );
            assert_eq!(chosen, Ok(feed), "{format:?}");
            assert_eq!(seen.inputs, [feed.subtype()]);
            // One without the profile refuses the output type, and one
            // without the layout is never offered another.
            let (chosen, _) = negotiate_with(
                settings,
                MftClass::Hardware,
                &[eAVEncH265VProfile_Main_420_10],
                &[feed.subtype()],
            );
            assert!(chosen.is_err(), "{format:?}");
            let (chosen, seen) = negotiate_with(
                settings,
                MftClass::Hardware,
                &[profile],
                &[MFVideoFormat_NV12, MFVideoFormat_P010, MFVideoFormat_ARGB32],
            );
            assert!(chosen.is_err(), "{format:?}");
            assert_eq!(seen.inputs, [feed.subtype()]);
        }
        assert_eq!(OutputFormat::Hevc.rext(), None);
        assert_eq!(OutputFormat::HevcMain10.rext(), None);
        // 10-bit 4:2:2 and 4:4:4 are not 8-bit Main 4:4:4's input, nor RGB
        // the 10-bit profiles'.
        let reason = rext_settings(OutputFormat::HevcMain444, PixelFormat::Yuv444p10)
            .unsupported_reason()
            .unwrap();
        assert!(reason.contains("Rgba8 or Bgra8"), "{reason}");
        assert!(
            rext_settings(OutputFormat::HevcMain422_10, PixelFormat::Rgba8)
                .unsupported_reason()
                .is_some()
        );
        // Range Extensions streams signal a color description as Main does.
        let described = Settings {
            color_description: Some(ColorDescription::HDR10),
            ..rext_settings(OutputFormat::HevcMain444_10, PixelFormat::Yuv444p10)
        };
        assert_eq!(described.unsupported_reason(), None);
    }

    #[test]
    fn packed_range_extensions_layouts_keep_every_sample() {
        let word = |bytes: &[u8]| u16::from_le_bytes([bytes[0], bytes[1]]);
        for feed in [Feed::Y210, Feed::Y410, Feed::Ayuv] {
            assert_eq!(feed.stride(8), 32);
            assert_eq!(feed.frame_len(8, 4), 8 * 4 * 4);
            assert_eq!(feed.black(8, 4).len(), feed.frame_len(8, 4));
        }
        assert_eq!(Feed::Y210.black(2, 1), [0, 16, 0, 128, 0, 16, 0, 128]);
        assert_eq!(Feed::Y410.black(1, 1), y410(64, 512, 512).to_le_bytes());
        assert_eq!(y410(64, 512, 512), 512 | 64 << 10 | 512 << 20 | 3 << 30);
        assert_eq!(Feed::Ayuv.black(1, 1), [128, 128, 16, 255]);

        for (format, input, feed) in [
            (
                OutputFormat::HevcMain422_10,
                PixelFormat::Yuv422p10,
                Feed::Y210,
            ),
            (
                OutputFormat::HevcMain444_10,
                PixelFormat::Yuv444p10,
                Feed::Y410,
            ),
        ] {
            let settings = rext_settings(format, input);
            let source = planar10_frame(8, 4, input);
            let sample = |plane: usize, x: usize, y: usize| {
                let plane = &source.planes[plane];
                word(&plane.data[y * plane.stride + x * 2..])
            };
            for (orientation, flip) in [
                (Orientation::TopLeft, false),
                (Orientation::BottomLeft, true),
            ] {
                let packed = MfVideoEncoder::payload(
                    feed,
                    &settings,
                    FrameSource::Cpu(CpuFrameSource {
                        frame: &source,
                        orientation,
                    }),
                )
                .unwrap();
                assert_eq!(packed.len(), feed.frame_len(8, 4));
                for y in 0..4 {
                    let from = if flip { 3 - y } else { y };
                    let row = &packed[y * 32..][..32];
                    for x in 0..8 {
                        let (luma, cb, cr) = match feed {
                            Feed::Y210 => {
                                let pair = &row[x / 2 * 8..];
                                let luma = word(&pair[(x % 2) * 4..]) >> 6;
                                (luma, word(&pair[2..]) >> 6, word(&pair[6..]) >> 6)
                            }
                            _ => {
                                let pixel =
                                    u32::from_le_bytes(row[x * 4..][..4].try_into().unwrap());
                                assert_eq!(pixel >> 30, 3, "opaque");
                                (
                                    (pixel >> 10 & 0x3ff) as u16,
                                    (pixel & 0x3ff) as u16,
                                    (pixel >> 20 & 0x3ff) as u16,
                                )
                            }
                        };
                        let chroma_x = if feed == Feed::Y210 { x / 2 } else { x };
                        assert_eq!(luma, sample(0, x, from), "{feed:?} Y {x},{y}");
                        assert_eq!(cb, sample(1, chroma_x, from), "{feed:?} Cb {x},{y}");
                        assert_eq!(cr, sample(2, chroma_x, from), "{feed:?} Cr {x},{y}");
                    }
                }
            }
        }

        // RGBA and BGRA are the same picture, converted per pixel.
        let rgba = frame(8, 4, 3, PixelFormat::Rgba8);
        let bgra = frame(8, 4, 3, PixelFormat::Bgra8);
        let convert = |frame: &VideoFrame| {
            MfVideoEncoder::payload(
                Feed::Ayuv,
                &rext_settings(OutputFormat::HevcMain444, frame.pixel_format),
                FrameSource::Cpu(CpuFrameSource {
                    frame,
                    orientation: Orientation::TopLeft,
                }),
            )
            .unwrap()
        };
        let ayuv = convert(&rgba);
        assert_eq!(ayuv, convert(&bgra));
        for (to, from) in ayuv
            .chunks_exact(4)
            .zip(rgba.planes[0].data.chunks_exact(4))
        {
            let (luma, cb, cr) = rgb_to_ycbcr_444([from[0], from[1], from[2]], None);
            assert_eq!(to, [cr, cb, luma, 255]);
        }
        // Full-resolution chroma: neighbors of different color keep
        // different Cb, which 4:2:0 would have merged.
        assert!(ayuv.chunks_exact(8).any(|pair| pair[1] != pair[5]));
        assert_eq!(rgb_to_ycbcr_444([0, 0, 0], None), (16, 128, 128));
        assert_eq!(rgb_to_ycbcr_444([255, 255, 255], None), (235, 128, 128));
        let bt709 = colorconv::matrix_weights(1).flatten();
        assert_eq!(rgb_to_ycbcr_444([255, 255, 255], bt709), (235, 128, 128));
        assert_eq!(rgb_to_ycbcr_444([0, 0, 255], bt709).1, 240);
    }

    /// On a host with a hardware MFT that offers a Range Extensions profile,
    /// the stream it declares is that profile and no other.
    #[test]
    fn a_hardware_rext_mft_declares_the_profile_it_was_asked_for() {
        let limits = Limits::default();
        for (format, input) in [
            (OutputFormat::HevcMain422_10, PixelFormat::Yuv422p10),
            (OutputFormat::HevcMain444, PixelFormat::Rgba8),
            (OutputFormat::HevcMain444_10, PixelFormat::Yuv444p10),
        ] {
            let settings = Settings {
                format,
                ..round_trip_settings(input)
            };
            let encoder = match create(settings, MftClass::Hardware, &limits) {
                Ok(encoder) => encoder,
                Err(error) => {
                    eprintln!("skipping hardware {}: {error}", format.name());
                    continue;
                }
            };
            let (chroma_format_idc, bit_depth) = format.rext().unwrap();
            assert!(annexb::hvcc_declares_rext(
                &encoder.config().decoder_config,
                chroma_format_idc,
                bit_depth
            ));
        }
    }
}
