//! The native H.264 encoder backend, registered as a [`VideoEncoderFactory`].

use crate::frame::{FrameEncoder, Picture, PictureType, qp_bd_offset};
use crate::params::{MAX_FRAME_MACROBLOCKS, StreamParameters, level_idc};
use zvidlib_color::colorconv;
use zvidlib_core::codec::{VideoOperatingPoint as OperatingPoint, parse_video_operating_point};
use zvidlib_core::{
    Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange, EncodedSample,
    EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, FrameSource, HardwarePreference,
    Limits, Orientation, PixelFormat, Result, SampleDependency, VideoEncoder, VideoEncoderConfig,
    VideoEncoderFactory, VideoEncoderFormat, VideoFrame,
};

/// The quantizer an empty configuration encodes at: visually close to the
/// source at a moderate bit rate.
const DEFAULT_QP: u8 = 26;

/// B pictures between consecutive anchors of a Main or High stream.
const B_PICTURES: usize = 2;

/// How many steps coarser B pictures are quantized than anchors: nothing
/// predicts from them, so their bits are better spent on the anchors.
const B_QP_OFFSET: i32 = 2;

/// The sample bit depth of High 10 streams.
const HIGH10_DEPTH: u32 = 10;

/// The widest or tallest picture any level allows: `sqrt(8 * MaxFS)`
/// macroblocks at level 6.2, rounded down.
const MAX_DIMENSION: u32 = 1055 * 16;

const CONFIGURATION_HELP: &str = "the native H.264 encoder's configuration is empty (the default \
     quality), one QP byte from 0 to 51, or four big-endian bytes of target bits a second \
     optionally followed by four big-endian bytes of keyframe interval in frames";

/// Returns the native H.264 encoder backend.
///
/// The encoder accepts [`Codec::H264`] with [`CodecProfile::H264Baseline`],
/// [`CodecProfile::H264Main`], [`CodecProfile::H264High`] or
/// [`CodecProfile::H264High422`] and limited-range [`PixelFormat::Rgba8`] or
/// [`PixelFormat::Bgra8`] CPU frames, with [`CodecProfile::H264High10`]
/// limited-range [`PixelFormat::Yuv420p10`] ones, or with
/// [`CodecProfile::H264High422`] limited-range [`PixelFormat::Yuv422p10`]
/// ones too, of even dimensions up to 16880 pixels a
/// side (and at most 139264 macroblocks, level 6.2's largest frame), top-down
/// or bottom-up. It emits one four-byte length-prefixed slice NAL unit per
/// sample, with the sequence and picture parameter sets in the `avcC` box of
/// [`EncoderConfig::decoder_config`], ready for `crate::mp4::Mp4Muxer`'s
/// `avc1` track. Frames are converted to YCbCr with the BT.601 matrix, which
/// the stream signals.
///
/// Baseline configurations get a Constrained Baseline stream with CAVLC
/// entropy coding, which every H.264 decoder plays, coded in the order frames
/// are given, so every sample's decode and presentation times are equal.
/// Main configurations get a Main stream entropy coded with CABAC, which
/// costs fewer bits at the same quality, with two B pictures between
/// consecutive anchor (I or P) pictures: each anchor is coded before the B pictures shown ahead of it,
/// so samples come out in decoding order. Their decode times count up one
/// frame duration a sample from zero and their presentation times are the
/// input frames' own, so the MP4 muxer writes a `ctts` box of signed
/// composition offsets and the track starts at time zero, alongside its
/// audio. A Main encoder holds up to two frames back until the anchor after
/// them arrives, a key frame starts, or [`VideoEncoder::finish`]. High
/// configurations get a High stream, coded like a Main one but with 8x8
/// transforms and Intra8x8 prediction too (flat scaling matrices), which
/// cost fewer bits again at the same quality; its `avcC` record declares
/// High 4:2:0 at 8 bits. High 10 configurations get a High 10 stream, coded
/// like a High one with 10-bit samples taken as they are from
/// `Yuv420p10` frames (values above 1023 clip to it), whose sequence
/// parameter set and `avcC` record declare 4:2:0 at 10 bits, so its WebCodecs
/// codec string is `avc1.6E00xx`; its quantizers take the QP a configuration
/// names as `QPY`, scaling samples four times as fine as an 8-bit stream's
/// do at the same QP, and a target bit rate may steer it down to QP -12.
/// High 4:2:2 configurations get a High 4:2:2 stream (`profile_idc` 122,
/// codec string `avc1.7A00xx`), coded like a High one with 4:2:2 chroma,
/// which keeps every row of chroma that 4:2:0 halves: at 8 bits from `Rgba8`
/// or `Bgra8` frames, converted to 4:2:2, or at 10 bits, like High 10, from
/// `Yuv422p10` frames' samples as they are.
///
/// It is a dependency-free, pure-Rust implementation: CAVLC or CABAC entropy
/// coding, IDR key frames of intra macroblocks, each predicted as one 16x16
/// block, as sixteen 4x4 blocks in nine directions or, in High streams, as
/// four 8x8 blocks in nine directions, whichever costs less in rate and
/// distortion, P pictures predicted from the previous anchor, and B
/// pictures predicted from the anchors either side, with skipped macroblocks,
/// spatial direct prediction, 16x16 partitions with quarter-sample motion
/// compensation from either anchor or both, and intra macroblocks where they
/// are cheaper. High streams code each inter macroblock's luma residual with
/// 4x4 or 8x8 transforms, whichever costs less in rate and distortion. The
/// in-loop deblocking filter is on, and the encoder filters
/// its own reconstruction the same way, so decoders reconstruct exactly the
/// pictures the encoder predicts from.
///
/// [`VideoEncoderConfig::configuration`] selects the operating point, as for
/// the native VP8 encoder:
///
/// * empty: a fixed quantizer (QP 26) giving good quality at a moderate bit
///   rate;
/// * one byte: a fixed QP from 0 (finest) to 51 (coarsest);
/// * four big-endian bytes: a target bit rate in bits a second, which the
///   encoder meets on average by adjusting the quantizer from frame to frame;
/// * eight big-endian bytes: a target bit rate followed by a keyframe interval
///   in frames.
///
/// Without an explicit interval a key frame starts every second, rounded up
/// to a whole frame.
///
/// This is the last fallback of zvidlib's H.264 encoder factory, after the
/// platform encoders, and the whole factory in WebAssembly builds. On its own
/// it always runs in software: `Prefer` and `Avoid` select it, and `Require`
/// reports [`CodecSupport::HardwareUnavailable`]. Like the other software
/// encoders it runs on the calling thread.
pub fn native_h264_video_encoder_factory() -> impl VideoEncoderFactory {
    H264EncoderFactory
}

struct H264EncoderFactory;

/// How the encoder chooses each frame's quantizer: QP 0 to 51.
fn parse_operating_point(configuration: &[u8]) -> Option<OperatingPoint> {
    parse_video_operating_point(configuration, DEFAULT_QP, 51)
}

fn invalid(reason: &str) -> CodecSupport {
    CodecSupport::InvalidConfiguration {
        reason: reason.into(),
    }
}

impl VideoEncoderFactory for H264EncoderFactory {
    fn capability(&self, c: &VideoEncoderConfig) -> CodecSupport {
        if c.codec != Codec::H264 {
            return CodecSupport::UnsupportedCodec;
        }
        if !matches!(
            c.profile,
            CodecProfile::H264Baseline
                | CodecProfile::H264Main
                | CodecProfile::H264High
                | CodecProfile::H264High10
                | CodecProfile::H264High422
        ) {
            return CodecSupport::UnsupportedProfile;
        }
        if c.hardware == HardwarePreference::Require {
            return CodecSupport::HardwareUnavailable;
        }
        if c.profile == CodecProfile::H264High10 {
            if c.input_format != PixelFormat::Yuv420p10 {
                return invalid("native H.264 High 10 encoding requires Yuv420p10 input");
            }
        } else if c.profile == CodecProfile::H264High422 {
            if !matches!(
                c.input_format,
                PixelFormat::Rgba8 | PixelFormat::Bgra8 | PixelFormat::Yuv422p10
            ) {
                return invalid(
                    "native H.264 High 4:2:2 encoding requires RGBA8, BGRA8 or Yuv422p10 input",
                );
            }
        } else if !matches!(c.input_format, PixelFormat::Rgba8 | PixelFormat::Bgra8) {
            return invalid("native H.264 encoding requires RGBA8 or BGRA8 input");
        }
        if c.color_range != ColorRange::Limited {
            return invalid("native H.264 encoding requires limited-range input");
        }
        let dimensions = c.coded_dimensions;
        if dimensions.width == 0 || dimensions.height == 0 {
            return invalid("H.264 coded dimensions must be nonzero");
        }
        if dimensions.width % 2 != 0 || dimensions.height % 2 != 0 {
            return invalid("H.264 frames must have even dimensions");
        }
        if dimensions.width > MAX_DIMENSION || dimensions.height > MAX_DIMENSION {
            return invalid("H.264 frames are at most 16880 pixels wide and high");
        }
        let macroblocks =
            u64::from(dimensions.width.div_ceil(16)) * u64::from(dimensions.height.div_ceil(16));
        if macroblocks > MAX_FRAME_MACROBLOCKS {
            return invalid("H.264 frames are at most 139264 macroblocks");
        }
        if c.timescale == 0 || c.frame_duration == 0 {
            return invalid("H.264 timescale and frame duration must be nonzero");
        }
        if parse_operating_point(&c.configuration).is_none() {
            return invalid(CONFIGURATION_HELP);
        }
        CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        }
    }

    fn create(&self, c: &VideoEncoderConfig, limits: &Limits) -> Result<Box<dyn VideoEncoder>> {
        match self.capability(c) {
            CodecSupport::Supported { .. } => {}
            CodecSupport::UnsupportedCodec => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native H.264 encoder requires H.264",
                ));
            }
            CodecSupport::UnsupportedProfile => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native H.264 encoder requires the Baseline, Main, High, High 10 or High 4:2:2 \
                     profile",
                ));
            }
            CodecSupport::HardwareUnavailable => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "hardware H.264 encoding is unavailable; the native H.264 encoder is \
                     software-only",
                ));
            }
            CodecSupport::InvalidConfiguration { reason } => {
                return Err(Error::new(ErrorKind::InvalidInput, reason));
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native H.264 encoder does not support this configuration",
                ));
            }
        }
        let dimensions = c.coded_dimensions;
        if dimensions.width > limits.max_width || dimensions.height > limits.max_height {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "H.264 dimensions exceed the configured limits",
            ));
        }
        let mb_width = dimensions.width.div_ceil(16);
        let mb_height = dimensions.height.div_ceil(16);
        let chroma_422 = c.profile == CodecProfile::H264High422;
        // High 4:2:2 takes 10-bit samples from `Yuv422p10` frames.
        let ten_bit = c.profile == CodecProfile::H264High10
            || (chroma_422 && c.input_format == PixelFormat::Yuv422p10);
        let depth = if ten_bit { HIGH10_DEPTH } else { 8 };
        // High 10 is High with 10-bit samples, High 4:2:2 High with 4:2:2
        // chroma, and High is Main with 8x8 transforms.
        let high = ten_bit || chroma_422 || c.profile == CodecProfile::H264High;
        let main = high || c.profile == CodecProfile::H264Main;
        // The source, the picture being coded and the reference, each 4:2:0
        // (384 samples a macroblock) or 4:2:2 (512) with two bytes a sample;
        // Main and High also hold a second reference and the frames waiting
        // for the anchor after them.
        let macroblock_bytes = if chroma_422 { 1024 } else { 768 };
        let frame_bytes = u64::from(mb_width) * u64::from(mb_height) * macroblock_bytes;
        let frames = if main { 4 + B_PICTURES as u64 } else { 3 };
        if frame_bytes.saturating_mul(frames) > limits.max_allocation_bytes {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "H.264 frame exceeds the allocation limit",
            ));
        }
        let operating_point =
            parse_operating_point(&c.configuration).expect("capability checked the configuration");
        let frames_per_second = f64::from(c.timescale) / f64::from(c.frame_duration);
        let (rate, keyframe_interval, target) = match operating_point {
            OperatingPoint::FixedQuantizer(qp) => (RateControl::Fixed(i32::from(qp)), 0, None),
            OperatingPoint::TargetBitrate {
                bits_per_second,
                keyframe_interval,
            } => (
                RateControl::target(
                    bits_per_second,
                    c.timescale,
                    c.frame_duration,
                    u64::from(dimensions.width) * u64::from(dimensions.height),
                    -qp_bd_offset(depth),
                ),
                keyframe_interval,
                Some(bits_per_second),
            ),
        };
        let keyframe_interval = match keyframe_interval {
            // One second, rounded up to a whole frame.
            0 => c.timescale.div_ceil(c.frame_duration).max(1),
            frames => frames,
        };
        let parameters = StreamParameters {
            width: dimensions.width,
            height: dimensions.height,
            level_idc: level_idc(
                u64::from(mb_width),
                u64::from(mb_height),
                frames_per_second,
                target,
                cpb_br_vcl_factor(c.profile),
            ),
            cabac: main,
            b_pictures: main,
            transform_8x8: high,
            bit_depth: depth as u8,
            chroma_422,
        };
        Ok(Box::new(H264Encoder {
            declared: EncoderConfig {
                codec: Codec::H264,
                timescale: c.timescale,
                decoder_config: parameters.avcc_box(),
            },
            format: VideoEncoderFormat {
                dimensions,
                pixel_format: c.input_format,
            },
            color_range: c.color_range,
            frame_duration: c.frame_duration,
            limits: *limits,
            next_index: 0,
            next_decode: 0,
            finished: false,
            frames: FrameEncoder::new(mb_width as usize, mb_height as usize, main, main)
                .with_level(parameters.level_idc)
                .with_transform_8x8(high)
                .with_bit_depth(depth),
            main,
            depth,
            chroma_422,
            pending: Vec::new(),
            rate,
            keyframe_interval: u64::from(keyframe_interval),
        }))
    }
}

/// `cpbBrVclFactor` (table A-2): how many bits a second each kbit/s of a
/// level's MaxBR allows a profile.
fn cpb_br_vcl_factor(profile: CodecProfile) -> u64 {
    match profile {
        CodecProfile::H264High422 => 4000,
        CodecProfile::H264High10 => 3000,
        CodecProfile::H264High => 1250,
        _ => 1000,
    }
}

/// The quantizer (`QPY`) each frame is coded at.
#[derive(Clone, Copy, Debug)]
enum RateControl {
    Fixed(i32),
    /// Steers QP towards `target_bits` a frame, carrying the accumulated
    /// surplus or deficit in `buffer` so the average converges, from
    /// `min_qp` (`-QpBdOffsetY`) to 51.
    Target {
        target_bits: f64,
        qp: f64,
        buffer: f64,
        min_qp: f64,
    },
}

impl RateControl {
    fn target(
        bits_per_second: u32,
        timescale: u32,
        frame_duration: u32,
        pixels: u64,
        min_qp: i32,
    ) -> Self {
        let target_bits =
            f64::from(bits_per_second) * f64::from(frame_duration) / f64::from(timescale);
        let bits_per_pixel = target_bits / pixels.max(1) as f64;
        // A starting QP from the budget, which the feedback then corrects
        // within a few frames: each six steps of QP halve the bits.
        let qp = (30.0 - 6.0 * (bits_per_pixel / 0.1).log2()).clamp(10.0, 51.0);
        Self::Target {
            target_bits: target_bits.max(1.0),
            qp,
            buffer: 0.0,
            min_qp: f64::from(min_qp),
        }
    }

    fn qp(&self) -> i32 {
        match *self {
            Self::Fixed(qp) => qp,
            Self::Target { qp, .. } => qp.round() as i32,
        }
    }

    fn update(&mut self, bytes: usize, kind: PictureType, frames_per_second: f64) {
        let Self::Target {
            target_bits,
            qp,
            buffer,
            min_qp,
        } = self
        else {
            return;
        };
        let bits = (bytes * 8) as f64;
        // Hold at most two seconds of surplus or deficit.
        let limit = *target_bits * frames_per_second.max(1.0) * 2.0;
        *buffer = (*buffer + bits - *target_bits).clamp(-limit, limit);
        // A key frame is expected to cost several inter frames, and a B
        // picture less than a P picture; judging the quantizer by their sizes
        // alone would starve the frames after a key frame and swing it
        // between anchors and B pictures.
        let observed = match kind {
            PictureType::Idr => bits / 4.0,
            PictureType::P => bits,
            PictureType::B => bits * 1.5,
        };
        let ratio = ((observed + *buffer * 0.1) / *target_bits).max(1.0 / 64.0);
        *qp = (*qp + (3.0 * ratio.log2()).clamp(-4.0, 4.0)).clamp(*min_qp, 51.0);
    }
}

struct H264Encoder {
    declared: EncoderConfig,
    format: VideoEncoderFormat,
    color_range: ColorRange,
    frame_duration: u32,
    limits: Limits,
    next_index: u64,
    /// The decoding position of the next coded picture.
    next_decode: u64,
    finished: bool,
    frames: FrameEncoder,
    main: bool,
    /// The sample bit depth: 8, or 10 for High 10 and 10-bit High 4:2:2.
    depth: u32,
    /// Whether frames are coded with 4:2:2 chroma, as High 4:2:2 streams are.
    chroma_422: bool,
    /// Input frames of a Main stream waiting for the anchor after them, with
    /// their indexes.
    pending: Vec<(u64, Picture)>,
    rate: RateControl,
    keyframe_interval: u64,
}

impl VideoEncoder for H264Encoder {
    fn config(&self) -> &EncoderConfig {
        &self.declared
    }

    fn format(&self) -> VideoEncoderFormat {
        self.format
    }

    fn encode<'a>(
        &'a mut self,
        index: FrameIndex,
        frame: FrameSource<'a>,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move { self.encode_frame(index, frame) })
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move {
            if self.finished {
                return Ok(Vec::new());
            }
            self.finished = true;
            let order = self.flush();
            self.code_all(order)
        })
    }
}

impl H264Encoder {
    fn encode_frame(
        &mut self,
        index: FrameIndex,
        source: FrameSource<'_>,
    ) -> Result<Vec<EncodedSample>> {
        if self.finished {
            return Err(Error::new(
                ErrorKind::InvalidState,
                "cannot encode H.264 frames after finish",
            ));
        }
        if index.0 != self.next_index {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "H.264 input frame indexes must be zero-based and consecutive",
            ));
        }
        let FrameSource::Cpu(source) = source else {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "the native H.264 encoder requires CPU frames",
            ));
        };
        let frame = source.frame;
        if frame.dimensions != self.format.dimensions
            || frame.pixel_format != self.format.pixel_format
            || frame.color_range != self.color_range
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "H.264 input frame does not match the configured dimensions, format, and range",
            ));
        }
        let picture = source_picture(frame, source.orientation, self.depth, self.chroma_422)?;
        self.next_index += 1;

        let mut order = Vec::new();
        if index.0 % self.keyframe_interval == 0 {
            // Frames waiting for an anchor take the last one before the key
            // frame: B pictures never predict across an IDR picture.
            order = self.flush();
            order.push((index.0, picture, PictureType::Idr));
        } else if !self.main {
            order.push((index.0, picture, PictureType::P));
        } else {
            self.pending.push((index.0, picture));
            if self.pending.len() > B_PICTURES {
                order = self.flush();
            }
        }
        self.code_all(order)
    }

    /// The waiting frames in coding order: the last as a P picture, then the
    /// others as the B pictures before it.
    fn flush(&mut self) -> Vec<(u64, Picture, PictureType)> {
        let mut pending = std::mem::take(&mut self.pending);
        let Some((index, anchor)) = pending.pop() else {
            return Vec::new();
        };
        let mut order = vec![(index, anchor, PictureType::P)];
        order.extend(
            pending
                .into_iter()
                .map(|(index, picture)| (index, picture, PictureType::B)),
        );
        order
    }

    fn code_all(&mut self, order: Vec<(u64, Picture, PictureType)>) -> Result<Vec<EncodedSample>> {
        order
            .into_iter()
            .map(|(index, picture, kind)| self.code(index, &picture, kind))
            .collect()
    }

    /// Codes input frame `index` as the next sample in decoding order.
    fn code(&mut self, index: u64, picture: &Picture, kind: PictureType) -> Result<EncodedSample> {
        let qp = match kind {
            PictureType::B => (self.rate.qp() + B_QP_OFFSET).min(51),
            _ => self.rate.qp(),
        };
        let (nal, kind) = self.frames.encode(picture, kind, index, qp);
        let mut data = Vec::with_capacity(nal.len() + 4);
        data.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        data.extend_from_slice(&nal);
        if data.len() as u64 > self.limits.max_allocation_bytes {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "encoded H.264 frame exceeds the configured allocation limit",
            ));
        }
        let frames_per_second = f64::from(self.declared.timescale) / f64::from(self.frame_duration);
        self.rate.update(data.len(), kind, frames_per_second);

        let timestamp = |position: u64| {
            i64::try_from(position)
                .ok()
                .and_then(|value| value.checked_mul(i64::from(self.frame_duration)))
                .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "H.264 timestamp overflow"))
        };
        let (dts, pts) = (timestamp(self.next_decode)?, timestamp(index)?);
        self.next_decode += 1;
        Ok(EncodedSample {
            data,
            dts,
            pts,
            duration: self.frame_duration,
            is_sync: kind == PictureType::Idr,
            dependency: match kind {
                PictureType::Idr => SampleDependency::INDEPENDENT,
                PictureType::P => SampleDependency::DEPENDENT,
                // Nothing predicts from a B picture.
                PictureType::B => SampleDependency {
                    is_depended_on: 2,
                    ..SampleDependency::DEPENDENT
                },
            },
        })
    }
}

/// Converts an `Rgba8` or `Bgra8` frame to a BT.601 limited-range 4:2:0 or,
/// when `chroma_422`, 4:2:2 picture of whole macroblocks, or at `depth` 10
/// takes a `Yuv420p10` or `Yuv422p10` frame's planes, padded by repeating the
/// last column and row.
fn source_picture(
    frame: &VideoFrame,
    orientation: Orientation,
    depth: u32,
    chroma_422: bool,
) -> Result<Picture> {
    let width = frame.dimensions.width as usize;
    let height = frame.dimensions.height as usize;
    if depth > 8 {
        return ten_bit_picture(frame, orientation, chroma_422);
    }
    let plane = frame
        .planes
        .first()
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "H.264 input requires one plane"))?;
    let row_bytes = width * 4;
    if plane.stride < row_bytes || plane.data.len() < plane.stride * (height - 1) + row_bytes {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "H.264 input plane is smaller than its stride and dimensions",
        ));
    }
    let mut picture = Picture::with_chroma_rows(
        width.div_ceil(16),
        height.div_ceil(16),
        chroma_rows(chroma_422),
    );
    let (padded_width, padded_height) = (picture.y.width, picture.y.height);
    let mut planes = [
        vec![0u8; picture.y.data.len()],
        vec![0u8; picture.cb.data.len()],
        vec![0u8; picture.cr.data.len()],
    ];
    let [luma, cb, cr] = &mut planes;
    let convert = if chroma_422 {
        colorconv::frame_to_yuv422
    } else {
        colorconv::frame_to_yuv420
    };
    convert(
        frame,
        orientation,
        (padded_width, padded_height),
        [luma, cb, cr],
    );
    for (plane, converted) in [&mut picture.y, &mut picture.cb, &mut picture.cr]
        .into_iter()
        .zip(&planes)
    {
        for (sample, &value) in plane.data.iter_mut().zip(converted) {
            *sample = u16::from(value);
        }
    }
    Ok(picture)
}

/// The rows of chroma in a macroblock: 16 for 4:2:2, 8 for 4:2:0.
fn chroma_rows(chroma_422: bool) -> usize {
    if chroma_422 { 16 } else { 8 }
}

/// A `Yuv420p10` frame's planes as a 4:2:0 picture, or when `chroma_422` a
/// `Yuv422p10` frame's as a 4:2:2 one, of whole macroblocks, padded by
/// repeating the last column and row: 10-bit samples in the low bits of
/// little-endian 16-bit words, with anything above 1023 clipped to it.
fn ten_bit_picture(
    frame: &VideoFrame,
    orientation: Orientation,
    chroma_422: bool,
) -> Result<Picture> {
    let width = frame.dimensions.width as usize;
    let height = frame.dimensions.height as usize;
    let [y, cb, cr] = &frame.planes[..] else {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "H.264 10-bit YUV input requires three planes",
        ));
    };
    let mut picture = Picture::with_chroma_rows(
        width.div_ceil(16),
        height.div_ceil(16),
        chroma_rows(chroma_422),
    );
    let chroma_height = if chroma_422 { height } else { height / 2 };
    for (source, plane, (w, h)) in [
        (y, &mut picture.y, (width, height)),
        (cb, &mut picture.cb, (width / 2, chroma_height)),
        (cr, &mut picture.cr, (width / 2, chroma_height)),
    ] {
        let row_bytes = w * 2;
        if source.stride < row_bytes || source.data.len() < source.stride * (h - 1) + row_bytes {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "H.264 input plane is smaller than its stride and dimensions",
            ));
        }
        for row in 0..plane.height {
            let stored = match orientation {
                Orientation::TopLeft => row.min(h - 1),
                Orientation::BottomLeft => h - 1 - row.min(h - 1),
            };
            let words = &source.data[stored * source.stride..][..row_bytes];
            let out = &mut plane.data[row * plane.width..][..plane.width];
            for (sample, word) in out.iter_mut().zip(words.chunks_exact(2)) {
                *sample = u16::from_le_bytes([word[0], word[1]]).min(1023);
            }
            let last = out[w - 1];
            out[w..].fill(last);
        }
    }
    Ok(picture)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};
    use zvidlib_core::{CpuFrameSource, Plane as FramePlane, VideoDimensions};

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let mut context = Context::from_waker(Waker::noop());
        let mut future = pin!(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
        }
    }

    fn configuration(width: u32, height: u32, configuration: Vec<u8>) -> VideoEncoderConfig {
        VideoEncoderConfig {
            codec: Codec::H264,
            profile: CodecProfile::H264Baseline,
            coded_dimensions: VideoDimensions { width, height },
            input_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            timescale: 30,
            frame_duration: 1,
            configuration,
            color_description: None,
        }
    }

    /// A moving textured frame in RGBA, or BGRA when `bgra`, stored bottom-up
    /// when `bottom_up`.
    fn frame(width: u32, height: u32, index: u32, bgra: bool, bottom_up: bool) -> VideoFrame {
        let mut data = vec![0u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let stored = if bottom_up { height - 1 - y } else { y };
                let at = ((stored * width + x) * 4) as usize;
                let shifted = x + index * 3;
                let (r, g, b) = (
                    (shifted * 255 / (width + 90)) as u8,
                    (y * 255 / height) as u8,
                    ((shifted / 4 + y / 4) % 2 * 60 + 80) as u8,
                );
                let pixel = if bgra { [b, g, r, 255] } else { [r, g, b, 255] };
                data[at..at + 4].copy_from_slice(&pixel);
            }
        }
        VideoFrame::new(
            VideoDimensions { width, height },
            if bgra {
                PixelFormat::Bgra8
            } else {
                PixelFormat::Rgba8
            },
            ColorRange::Limited,
            vec![FramePlane {
                data,
                stride: (width * 4) as usize,
            }],
            &Limits::default(),
        )
        .unwrap()
    }

    fn encode_all(
        config: &VideoEncoderConfig,
        frames: u32,
        bgra: bool,
        bottom_up: bool,
    ) -> Vec<EncodedSample> {
        let mut encoder = native_h264_video_encoder_factory()
            .create(config, &Limits::default())
            .unwrap();
        let (width, height) = (
            config.coded_dimensions.width,
            config.coded_dimensions.height,
        );
        let mut samples = Vec::new();
        for index in 0..frames {
            let frame = frame(width, height, index, bgra, bottom_up);
            let source = FrameSource::Cpu(CpuFrameSource {
                frame: &frame,
                orientation: if bottom_up {
                    Orientation::BottomLeft
                } else {
                    Orientation::TopLeft
                },
            });
            samples.extend(block_on(encoder.encode(FrameIndex(u64::from(index)), source)).unwrap());
        }
        samples.extend(block_on(encoder.finish()).unwrap());
        samples
    }

    #[test]
    fn capability_reports_what_the_encoder_takes() {
        let factory = native_h264_video_encoder_factory();
        let supported = CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        };
        assert_eq!(
            factory.capability(&configuration(64, 48, vec![])),
            supported
        );
        let mut prefer = configuration(64, 48, vec![30]);
        prefer.hardware = HardwarePreference::Prefer;
        assert_eq!(factory.capability(&prefer), supported);

        let mut c = configuration(64, 48, vec![]);
        c.hardware = HardwarePreference::Require;
        assert_eq!(factory.capability(&c), CodecSupport::HardwareUnavailable);
        let mut c = configuration(64, 48, vec![]);
        c.codec = Codec::Hevc;
        assert_eq!(factory.capability(&c), CodecSupport::UnsupportedCodec);
        let mut main = configuration(64, 48, vec![]);
        main.profile = CodecProfile::H264Main;
        assert_eq!(factory.capability(&main), supported);
        let mut high = configuration(64, 48, vec![]);
        high.profile = CodecProfile::H264High;
        assert_eq!(factory.capability(&high), supported);
        let mut high10 = configuration(64, 48, vec![]);
        high10.profile = CodecProfile::H264High10;
        high10.input_format = PixelFormat::Yuv420p10;
        assert_eq!(factory.capability(&high10), supported);
        // High 4:2:2 takes RGBA or BGRA at 8 bits and Yuv422p10 at 10.
        let mut high_422 = configuration(64, 48, vec![]);
        high_422.profile = CodecProfile::H264High422;
        assert_eq!(factory.capability(&high_422), supported);
        let high_422_10 = high422_10_configuration(64, 48, vec![]);
        assert_eq!(factory.capability(&high_422_10), supported);
        let mut c = configuration(64, 48, vec![]);
        c.profile = CodecProfile::HevcMain;
        assert_eq!(factory.capability(&c), CodecSupport::UnsupportedProfile);

        let invalid = |c: &VideoEncoderConfig| {
            matches!(
                factory.capability(c),
                CodecSupport::InvalidConfiguration { .. }
            )
        };
        assert!(invalid(&configuration(63, 48, vec![])), "odd width");
        assert!(invalid(&configuration(64, 0, vec![])), "zero height");
        assert!(invalid(&configuration(16_896, 16, vec![])), "too wide");
        assert!(invalid(&configuration(64, 48, vec![52])), "QP beyond 51");
        assert!(
            invalid(&configuration(64, 48, vec![0, 0, 0, 0])),
            "zero bit rate"
        );
        assert!(invalid(&configuration(64, 48, vec![1, 2])), "two bytes");
        let mut c = configuration(64, 48, vec![]);
        c.input_format = PixelFormat::Gray8;
        assert!(invalid(&c), "gray input");
        let mut c = configuration(64, 48, vec![]);
        c.color_range = ColorRange::Full;
        assert!(invalid(&c), "full range");
        let mut c = configuration(64, 48, vec![]);
        c.frame_duration = 0;
        assert!(invalid(&c), "zero frame duration");
        // High 10 takes 10-bit YUV and nothing else; the 8-bit profiles take
        // RGBA or BGRA.
        let mut c = high10.clone();
        c.input_format = PixelFormat::Rgba8;
        assert!(invalid(&c), "8-bit input to High 10");
        let mut c = high.clone();
        c.input_format = PixelFormat::Yuv420p10;
        assert!(invalid(&c), "10-bit input to High");
        let mut c = high10.clone();
        c.color_range = ColorRange::Full;
        assert!(invalid(&c), "full-range High 10");
        let mut c = high_422.clone();
        c.input_format = PixelFormat::Yuv420p10;
        assert!(invalid(&c), "4:2:0 input to High 4:2:2");
        let mut c = high10.clone();
        c.input_format = PixelFormat::Yuv422p10;
        assert!(invalid(&c), "4:2:2 input to High 10");

        let error = factory
            .create(&configuration(63, 48, vec![]), &Limits::default())
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn samples_are_length_prefixed_slices_with_key_frames_each_second() {
        let samples = encode_all(&configuration(48, 32, vec![]), 61, false, false);
        assert_eq!(samples.len(), 61);
        for (index, sample) in samples.iter().enumerate() {
            let length = u32::from_be_bytes(sample.data[..4].try_into().unwrap()) as usize;
            assert_eq!(length + 4, sample.data.len(), "one NAL unit per sample");
            let key = index % 30 == 0;
            assert_eq!(sample.is_sync, key, "frame {index}");
            assert_eq!(sample.data[4] & 0x1F, if key { 5 } else { 1 });
            assert_eq!(sample.dts, index as i64);
            assert_eq!(sample.pts, sample.dts);
            assert_eq!(sample.duration, 1);
        }
        // An explicit keyframe interval of 7 frames.
        let mut interval = 8_000u32.to_be_bytes().to_vec();
        interval.extend_from_slice(&7u32.to_be_bytes());
        let samples = encode_all(&configuration(48, 32, interval), 15, false, false);
        let keys: Vec<usize> = samples
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.is_sync.then_some(i))
            .collect();
        assert_eq!(keys, [0, 7, 14]);
    }

    #[test]
    fn the_main_profile_declares_main_and_spends_fewer_bits() {
        let baseline = configuration(64, 48, vec![26]);
        let mut main = baseline.clone();
        main.profile = CodecProfile::H264Main;
        let encoder = native_h264_video_encoder_factory()
            .create(&main, &Limits::default())
            .unwrap();
        assert_eq!(&encoder.config().decoder_config[8..11], &[1, 77, 0x40]);
        let size = |config: &VideoEncoderConfig| -> usize {
            encode_all(config, 10, false, false)
                .iter()
                .map(|s| s.data.len())
                .sum()
        };
        let (cavlc, cabac) = (size(&baseline), size(&main));
        assert!(cabac < cavlc, "CABAC {cabac} bytes, CAVLC {cavlc}");
    }

    #[test]
    fn the_high_profile_declares_high_and_reorders_like_main() {
        let mut main = configuration(64, 48, vec![26]);
        main.profile = CodecProfile::H264Main;
        let mut high = main.clone();
        high.profile = CodecProfile::H264High;
        let encoder = native_h264_video_encoder_factory()
            .create(&high, &Limits::default())
            .unwrap();
        let avcc = &encoder.config().decoder_config;
        assert_eq!(&avcc[8..11], &[1, 100, 0], "High profile");
        assert_eq!(
            &avcc[avcc.len() - 4..],
            &[0xFD, 0xF8, 0xF8, 0],
            "4:2:0, 8 bits"
        );
        // The same pictures in the same order, with the same timestamps.
        let (main, high) = (
            encode_all(&main, 10, false, false),
            encode_all(&high, 10, false, false),
        );
        assert_eq!(main.len(), high.len());
        for (main, high) in main.iter().zip(&high) {
            assert_eq!(
                (main.pts, main.dts, main.is_sync),
                (high.pts, high.dts, high.is_sync)
            );
        }
    }

    #[test]
    fn the_high_422_profile_declares_high_422_and_codes_422_chroma() {
        let mut config = configuration(64, 48, vec![26]);
        config.profile = CodecProfile::H264High422;
        let encoder = native_h264_video_encoder_factory()
            .create(&config, &Limits::default())
            .unwrap();
        let avcc = encoder.config().decoder_config.clone();
        let record = zvidlib_core::AvcConfigurationRecord::parse(&avcc).unwrap();
        assert_eq!((record.profile_idc, record.constraint_flags), (122, 0));
        assert_eq!(record.chroma_format_idc, 2);
        assert_eq!((record.bit_depth_luma, record.bit_depth_chroma), (8, 8));
        assert_eq!(
            record.codec_string(),
            format!("avc1.7A00{:02X}", record.level_idc)
        );
        assert_eq!(record.codec_profile().unwrap(), CodecProfile::H264High422);
        assert_eq!(
            &avcc[avcc.len() - 4..],
            &[0xFE, 0xF8, 0xF8, 0],
            "4:2:2, 8 bits"
        );
        // zvidlib's decoder outputs every frame with 4:2:2 chroma, at both
        // operating points, and finer quantizers spend more bits.
        let mut sizes = Vec::new();
        for configuration_bytes in [vec![20], vec![34], 200_000u32.to_be_bytes().to_vec()] {
            config.configuration = configuration_bytes;
            let samples = encode_all(&config, 8, false, false);
            let pictures = decode_pictures(&avcc, &samples);
            assert_eq!(pictures.len(), 8);
            for picture in &pictures {
                assert_eq!((picture.chroma_format_idc, picture.bit_depth), (2, 8));
                assert_eq!(picture.planes[1].len(), 32 * 48);
            }
            sizes.push(samples.iter().map(|s| s.data.len()).sum::<usize>());
        }
        assert!(
            sizes[0] > sizes[1],
            "QP 20 spends more than QP 34: {sizes:?}"
        );
    }

    #[test]
    fn main_samples_come_in_decoding_order_with_b_pictures_between_anchors() {
        // Key frames every 8 frames, 19 frames: each GOP's last frame and the
        // stream's last two have no anchor after them within their GOP.
        let mut interval = 400_000u32.to_be_bytes().to_vec();
        interval.extend_from_slice(&8u32.to_be_bytes());
        let mut config = configuration(48, 32, interval);
        config.profile = CodecProfile::H264Main;
        let decoder_config = native_h264_video_encoder_factory()
            .create(&config, &Limits::default())
            .unwrap()
            .config()
            .decoder_config
            .clone();
        assert_eq!(&decoder_config[8..11], &[1, 77, 0x40], "Main profile");
        let samples = encode_all(&config, 19, false, false);
        let order: Vec<i64> = samples.iter().map(|s| s.pts).collect();
        assert_eq!(
            order,
            [
                0, 3, 1, 2, 6, 4, 5, 7, 8, 11, 9, 10, 14, 12, 13, 15, 16, 18, 17
            ]
        );
        for (position, sample) in samples.iter().enumerate() {
            let pts = sample.pts;
            assert_eq!(sample.dts, position as i64, "decode times count samples");
            assert_eq!(sample.duration, 1);
            let length = u32::from_be_bytes(sample.data[..4].try_into().unwrap()) as usize;
            assert_eq!(length + 4, sample.data.len(), "one NAL unit per sample");
            let header = sample.data[4];
            let key = pts % 8 == 0;
            assert_eq!(sample.is_sync, key, "frame {pts}");
            assert_eq!(header & 0x1F, if key { 5 } else { 1 }, "frame {pts}");
            // B pictures are the frames shown before the sample decoded
            // ahead of them; they are not references.
            let b = samples[..position].iter().any(|s| s.pts > pts);
            assert_eq!(header >> 5 == 0, b, "frame {pts}: nal_ref_idc");
            assert_eq!(sample.dependency.is_depended_on == 2, b, "frame {pts}");
        }
    }

    #[test]
    fn main_encoders_return_waiting_frames_on_finish() {
        let mut config = configuration(32, 32, vec![]);
        config.profile = CodecProfile::H264Main;
        let mut encoder = native_h264_video_encoder_factory()
            .create(&config, &Limits::default())
            .unwrap();
        let mut returned = Vec::new();
        for index in 0..3 {
            let frame = frame(32, 32, index, false, false);
            let source = FrameSource::Cpu(CpuFrameSource {
                frame: &frame,
                orientation: Orientation::TopLeft,
            });
            let samples = block_on(encoder.encode(FrameIndex(u64::from(index)), source)).unwrap();
            returned.push(samples.len());
        }
        assert_eq!(returned, [1, 0, 0], "frames 1 and 2 wait for an anchor");
        let rest = block_on(encoder.finish()).unwrap();
        let pts: Vec<i64> = rest.iter().map(|s| s.pts).collect();
        assert_eq!(pts, [2, 1]);
        assert!(block_on(encoder.finish()).unwrap().is_empty());
    }

    #[test]
    fn bgra_and_bottom_up_frames_encode_like_top_down_rgba() {
        let config = configuration(40, 24, vec![28]);
        let reference = encode_all(&config, 3, false, false);
        let mut bgra = config.clone();
        bgra.input_format = PixelFormat::Bgra8;
        assert_eq!(encode_all(&bgra, 3, true, false), reference);
        assert_eq!(encode_all(&config, 3, false, true), reference);
    }

    #[test]
    fn finer_quantizers_spend_more_bits() {
        let size = |qp: u8| -> usize {
            encode_all(&configuration(64, 48, vec![qp]), 4, false, false)
                .iter()
                .map(|s| s.data.len())
                .sum()
        };
        let (fine, default, coarse) = (size(10), size(26), size(45));
        assert!(
            fine > default && default > coarse,
            "{fine} {default} {coarse}"
        );
    }

    #[test]
    fn target_bitrate_is_met_on_average() {
        // 160x96 at 30 frames a second for three seconds, 4:2:0 and 4:2:2.
        for (profile, bits_per_second) in [
            (CodecProfile::H264Baseline, 100_000u32),
            (CodecProfile::H264Baseline, 400_000),
            (CodecProfile::H264High422, 100_000),
            (CodecProfile::H264High422, 400_000),
        ] {
            let mut config = configuration(160, 96, bits_per_second.to_be_bytes().to_vec());
            config.profile = profile;
            let samples = encode_all(&config, 90, false, false);
            let bits: usize = samples.iter().map(|s| s.data.len() * 8).sum();
            let rate = bits as f64 / 3.0;
            let ratio = rate / f64::from(bits_per_second);
            assert!(
                (0.6..1.5).contains(&ratio),
                "{profile:?}: {bits_per_second} b/s target produced {rate:.0} b/s"
            );
        }
    }

    #[test]
    fn rejects_out_of_order_and_mismatched_frames() {
        let config = configuration(32, 32, vec![]);
        let mut encoder = native_h264_video_encoder_factory()
            .create(&config, &Limits::default())
            .unwrap();
        let good = frame(32, 32, 0, false, false);
        let source = |frame| {
            FrameSource::Cpu(CpuFrameSource {
                frame,
                orientation: Orientation::TopLeft,
            })
        };
        let error = block_on(encoder.encode(FrameIndex(1), source(&good))).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let wrong_size = frame(48, 32, 0, false, false);
        let error = block_on(encoder.encode(FrameIndex(0), source(&wrong_size))).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        block_on(encoder.encode(FrameIndex(0), source(&good))).unwrap();
        block_on(encoder.finish()).unwrap();
        let error = block_on(encoder.encode(FrameIndex(1), source(&good))).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidState);
        assert_eq!(encoder.config().codec, Codec::H264);
        assert_eq!(&encoder.config().decoder_config[4..8], b"avcC");
    }

    fn high10_configuration(width: u32, height: u32, configuration: Vec<u8>) -> VideoEncoderConfig {
        VideoEncoderConfig {
            profile: CodecProfile::H264High10,
            input_format: PixelFormat::Yuv420p10,
            ..self::configuration(width, height, configuration)
        }
    }

    /// The 10-bit samples of a moving frame's three planes, top-down, with
    /// detail in the two low bits and values up to 1023.
    fn ten_bit_planes(width: u32, height: u32, index: u32) -> [Vec<u16>; 3] {
        let (w, h) = (width as usize, height as usize);
        let plane = |pw: usize, ph: usize, base: f64, swing: f64| -> Vec<u16> {
            (0..pw * ph)
                .map(|at| {
                    let (x, y) = ((at % pw) as f64, (at / pw) as f64);
                    let fx = x + f64::from(index) * 1.25;
                    let value =
                        base + swing * (fx * 0.21).sin() * (y * 0.13).cos() + ((at * 7) % 4) as f64;
                    value.clamp(0.0, 1023.0) as u16
                })
                .collect()
        };
        [
            plane(w, h, 560.0, 460.0),
            plane(w / 2, h / 2, 512.0, 200.0),
            plane(w / 2, h / 2, 480.0, 150.0),
        ]
    }

    /// `planes` as a `Yuv420p10` frame, stored bottom-up when `bottom_up`.
    fn yuv420p10_frame(
        width: u32,
        height: u32,
        planes: &[Vec<u16>; 3],
        bottom_up: bool,
    ) -> VideoFrame {
        let planes = planes
            .iter()
            .enumerate()
            .map(|(index, samples)| {
                let (pw, ph) = if index == 0 {
                    (width as usize, height as usize)
                } else {
                    (width as usize / 2, height as usize / 2)
                };
                // Rows padded past their samples, to exercise the stride.
                let stride = pw * 2 + 6;
                let mut data = vec![0xFFu8; stride * ph];
                for row in 0..ph {
                    let stored = if bottom_up { ph - 1 - row } else { row };
                    for (x, sample) in samples[row * pw..][..pw].iter().enumerate() {
                        data[stored * stride + x * 2..][..2].copy_from_slice(&sample.to_le_bytes());
                    }
                }
                FramePlane { data, stride }
            })
            .collect();
        VideoFrame::new(
            VideoDimensions { width, height },
            PixelFormat::Yuv420p10,
            ColorRange::Limited,
            planes,
            &Limits::default(),
        )
        .unwrap()
    }

    /// Encodes `frames` frames of [`ten_bit_planes`], returning the encoder's
    /// `avcC` box and its samples.
    fn encode_high10(
        config: &VideoEncoderConfig,
        frames: u32,
        bottom_up: bool,
    ) -> (Vec<u8>, Vec<EncodedSample>) {
        let mut encoder = native_h264_video_encoder_factory()
            .create(config, &Limits::default())
            .unwrap();
        let (width, height) = (
            config.coded_dimensions.width,
            config.coded_dimensions.height,
        );
        let mut samples = Vec::new();
        for index in 0..frames {
            let frame = yuv420p10_frame(
                width,
                height,
                &ten_bit_planes(width, height, index),
                bottom_up,
            );
            let source = FrameSource::Cpu(CpuFrameSource {
                frame: &frame,
                orientation: if bottom_up {
                    Orientation::BottomLeft
                } else {
                    Orientation::TopLeft
                },
            });
            samples.extend(block_on(encoder.encode(FrameIndex(u64::from(index)), source)).unwrap());
        }
        samples.extend(block_on(encoder.finish()).unwrap());
        (encoder.config().decoder_config.clone(), samples)
    }

    /// Decodes an encoder's output with zvidlib's H.264 decoder, returning
    /// each picture's bit depth and 16-bit samples in output order.
    fn decode(avcc: &[u8], samples: &[EncodedSample]) -> Vec<(u32, Vec<u16>)> {
        let mut decoder = zvidlib_h264::H264Decoder::new();
        let (_, units) = zvidlib_h264::parse_avcc(&avcc[8..]).unwrap();
        for unit in &units {
            decoder.decode_nal(unit).unwrap();
        }
        for sample in samples {
            decoder.decode_nal(&sample.data[4..]).unwrap();
            decoder.end_access_unit().unwrap();
        }
        decoder.flush().unwrap();
        decoder
            .take_output()
            .into_iter()
            .map(|picture| {
                let samples = picture
                    .planes
                    .concat()
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect();
                (picture.bit_depth, samples)
            })
            .collect()
    }

    #[test]
    fn high10_streams_declare_high_10_and_decode_at_ten_bits() {
        // A cropped size, whose padding repeats the last column and row.
        let config = high10_configuration(70, 38, vec![22]);
        let (avcc, samples) = encode_high10(&config, 8, false);
        assert_eq!(&avcc[8..11], &[1, 110, 0], "High 10 profile");
        assert_eq!(
            &avcc[avcc.len() - 4..],
            &[0xFD, 0xFA, 0xFA, 0],
            "4:2:0, 10 bits"
        );
        let record = zvidlib_core::AvcConfigurationRecord::parse(&avcc).unwrap();
        assert!(
            record.codec_string().starts_with("avc1.6E00"),
            "{}",
            record.codec_string()
        );
        assert_eq!(record.codec_profile().unwrap(), CodecProfile::H264High10);
        // Coded like High, with B pictures between anchors.
        let pts: Vec<i64> = samples.iter().map(|s| s.pts).collect();
        assert_eq!(pts, [0, 3, 1, 2, 6, 4, 5, 7]);
        let decoded = decode(&avcc, &samples);
        assert_eq!(decoded.len(), 8);
        for (index, (depth, decoded)) in decoded.iter().enumerate() {
            assert_eq!(*depth, 10);
            let source = ten_bit_planes(70, 38, index as u32).concat();
            assert_eq!(decoded.len(), source.len());
            let error = decoded
                .iter()
                .zip(&source)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
                / source.len() as f64;
            let psnr = 10.0 * (1023.0 * 1023.0 / error.max(1e-9)).log10();
            assert!(psnr > 40.0, "frame {index}: {psnr:.2} dB");
        }
        // Bottom-up frames code the same pictures.
        assert_eq!(encode_high10(&config, 8, true).1, samples);
    }

    #[test]
    fn high10_target_bitrate_is_met_on_average() {
        // 160x96 at 30 frames a second for three seconds, including a rate
        // high enough to steer the quantizer below QP 0.
        for bits_per_second in [150_000u32, 600_000, 1_500_000] {
            let config = high10_configuration(160, 96, bits_per_second.to_be_bytes().to_vec());
            let (avcc, samples) = encode_high10(&config, 90, false);
            assert_eq!(decode(&avcc, &samples).len(), 90);
            let bits: usize = samples.iter().map(|s| s.data.len() * 8).sum();
            let rate = bits as f64 / 3.0;
            let ratio = rate / f64::from(bits_per_second);
            assert!(
                (0.6..1.5).contains(&ratio),
                "{bits_per_second} b/s target produced {rate:.0} b/s"
            );
        }
    }

    #[test]
    fn high10_quantizers_reach_below_zero_under_a_target_bitrate() {
        let mut rate = RateControl::target(50_000_000, 30, 1, 64 * 48, -12);
        for _ in 0..40 {
            rate.update(100, PictureType::P, 30.0);
        }
        assert_eq!(rate.qp(), -12);
        // 8-bit streams stop at 0.
        let mut rate = RateControl::target(50_000_000, 30, 1, 64 * 48, 0);
        for _ in 0..40 {
            rate.update(100, PictureType::P, 30.0);
        }
        assert_eq!(rate.qp(), 0);
    }

    #[test]
    fn high10_rejects_frames_without_three_planes() {
        let config = high10_configuration(32, 32, vec![]);
        let mut encoder = native_h264_video_encoder_factory()
            .create(&config, &Limits::default())
            .unwrap();
        let mut frame = yuv420p10_frame(32, 32, &ten_bit_planes(32, 32, 0), false);
        frame.planes.truncate(2);
        let source = FrameSource::Cpu(CpuFrameSource {
            frame: &frame,
            orientation: Orientation::TopLeft,
        });
        let error = block_on(encoder.encode(FrameIndex(0), source)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let mut frame = yuv420p10_frame(32, 32, &ten_bit_planes(32, 32, 0), false);
        frame.planes[1].data.truncate(10);
        let source = FrameSource::Cpu(CpuFrameSource {
            frame: &frame,
            orientation: Orientation::TopLeft,
        });
        let error = block_on(encoder.encode(FrameIndex(0), source)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    fn high422_10_configuration(
        width: u32,
        height: u32,
        configuration: Vec<u8>,
    ) -> VideoEncoderConfig {
        VideoEncoderConfig {
            profile: CodecProfile::H264High422,
            input_format: PixelFormat::Yuv422p10,
            ..self::configuration(width, height, configuration)
        }
    }

    /// [`ten_bit_planes`] with 4:2:2 chroma: each chroma row twice, the
    /// second copy offset so that the rows differ.
    fn ten_bit_422_planes(width: u32, height: u32, index: u32) -> [Vec<u16>; 3] {
        let [y, cb, cr] = ten_bit_planes(width, height, index);
        let chroma_width = width as usize / 2;
        let taller = |plane: Vec<u16>| -> Vec<u16> {
            plane
                .chunks_exact(chroma_width)
                .flat_map(|row| {
                    let odd: Vec<u16> = row.iter().map(|&v| (v + 37).min(1023)).collect();
                    [row.to_vec(), odd]
                })
                .flatten()
                .collect()
        };
        [y, taller(cb), taller(cr)]
    }

    /// `planes` as a `Yuv422p10` frame, top-down.
    fn yuv422p10_frame(width: u32, height: u32, planes: &[Vec<u16>; 3]) -> VideoFrame {
        let planes = planes
            .iter()
            .enumerate()
            .map(|(index, samples)| {
                let pw = if index == 0 {
                    width as usize
                } else {
                    width as usize / 2
                };
                let data = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
                FramePlane {
                    data,
                    stride: pw * 2,
                }
            })
            .collect();
        VideoFrame::new(
            VideoDimensions { width, height },
            PixelFormat::Yuv422p10,
            ColorRange::Limited,
            planes,
            &Limits::default(),
        )
        .unwrap()
    }

    /// Encodes `frames` frames of [`ten_bit_422_planes`], returning the
    /// encoder's `avcC` box and its samples.
    fn encode_high422_10(
        config: &VideoEncoderConfig,
        frames: u32,
    ) -> (Vec<u8>, Vec<EncodedSample>) {
        let mut encoder = native_h264_video_encoder_factory()
            .create(config, &Limits::default())
            .unwrap();
        let (width, height) = (
            config.coded_dimensions.width,
            config.coded_dimensions.height,
        );
        let mut samples = Vec::new();
        for index in 0..frames {
            let frame = yuv422p10_frame(width, height, &ten_bit_422_planes(width, height, index));
            let source = FrameSource::Cpu(CpuFrameSource {
                frame: &frame,
                orientation: Orientation::TopLeft,
            });
            samples.extend(block_on(encoder.encode(FrameIndex(u64::from(index)), source)).unwrap());
        }
        samples.extend(block_on(encoder.finish()).unwrap());
        (encoder.config().decoder_config.clone(), samples)
    }

    /// Decodes an encoder's output with zvidlib's H.264 decoder into its
    /// pictures in output order.
    fn decode_pictures(
        avcc: &[u8],
        samples: &[EncodedSample],
    ) -> Vec<zvidlib_h264::DecodedPicture> {
        let mut decoder = zvidlib_h264::H264Decoder::new();
        let (_, units) = zvidlib_h264::parse_avcc(&avcc[8..]).unwrap();
        for unit in &units {
            decoder.decode_nal(unit).unwrap();
        }
        for sample in samples {
            decoder.decode_nal(&sample.data[4..]).unwrap();
            decoder.end_access_unit().unwrap();
        }
        decoder.flush().unwrap();
        decoder.take_output()
    }

    #[test]
    fn ten_bit_high_422_streams_declare_10_bits_and_decode_at_ten_bits() {
        // A cropped size, whose padding repeats the last column and row.
        let config = high422_10_configuration(70, 38, vec![22]);
        let (avcc, samples) = encode_high422_10(&config, 8);
        let record = zvidlib_core::AvcConfigurationRecord::parse(&avcc).unwrap();
        assert_eq!((record.profile_idc, record.chroma_format_idc), (122, 2));
        assert_eq!((record.bit_depth_luma, record.bit_depth_chroma), (10, 10));
        assert!(record.codec_string().starts_with("avc1.7A00"));
        assert_eq!(
            &avcc[avcc.len() - 4..],
            &[0xFE, 0xFA, 0xFA, 0],
            "4:2:2, 10 bits"
        );
        let decoded = decode(&avcc, &samples);
        assert_eq!(decoded.len(), 8);
        for (index, (depth, decoded)) in decoded.iter().enumerate() {
            assert_eq!(*depth, 10);
            let source = ten_bit_422_planes(70, 38, index as u32).concat();
            assert_eq!(decoded.len(), source.len(), "4:2:2 planes");
            let error = decoded
                .iter()
                .zip(&source)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
                / source.len() as f64;
            let psnr = 10.0 * (1023.0 * 1023.0 / error.max(1e-9)).log10();
            assert!(psnr > 40.0, "frame {index}: {psnr:.2} dB");
        }
    }

    #[test]
    fn ten_bit_high_422_target_bitrate_is_met_on_average() {
        for bits_per_second in [150_000u32, 600_000] {
            let config = high422_10_configuration(160, 96, bits_per_second.to_be_bytes().to_vec());
            let (avcc, samples) = encode_high422_10(&config, 90);
            assert_eq!(decode(&avcc, &samples).len(), 90);
            let bits: usize = samples.iter().map(|s| s.data.len() * 8).sum();
            let ratio = bits as f64 / 3.0 / f64::from(bits_per_second);
            assert!(
                (0.6..1.5).contains(&ratio),
                "{bits_per_second} b/s target gave {ratio:.2} of it"
            );
        }
    }
}
