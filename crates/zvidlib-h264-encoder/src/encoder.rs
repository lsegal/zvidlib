//! The native H.264 encoder backend, registered as a [`VideoEncoderFactory`].

use crate::frame::{FrameEncoder, Picture};
use crate::params::{MAX_FRAME_MACROBLOCKS, StreamParameters, level_idc};
use zvidlib_color::colorconv;
use zvidlib_core::{
    Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange, EncodedSample,
    EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, FrameSource, HardwarePreference,
    Limits, Orientation, PixelFormat, Result, SampleDependency, VideoEncoder, VideoEncoderConfig,
    VideoEncoderFactory, VideoEncoderFormat, VideoFrame,
};

/// The quantizer an empty configuration encodes at: visually close to the
/// source at a moderate bit rate.
const DEFAULT_QP: u8 = 26;

/// The widest or tallest picture any level allows: `sqrt(8 * MaxFS)`
/// macroblocks at level 6.2, rounded down.
const MAX_DIMENSION: u32 = 1055 * 16;

const CONFIGURATION_HELP: &str = "the native H.264 encoder's configuration is empty (the default \
     quality), one QP byte from 0 to 51, or four big-endian bytes of target bits a second \
     optionally followed by four big-endian bytes of keyframe interval in frames";

/// Returns the native H.264 encoder backend.
///
/// The encoder accepts [`Codec::H264`] with [`CodecProfile::H264Baseline`]
/// and limited-range [`PixelFormat::Rgba8`] or [`PixelFormat::Bgra8`] CPU
/// frames of even dimensions up to 16880 pixels a side (and at most 139264
/// macroblocks, level 6.2's largest frame), top-down or bottom-up. It emits a
/// Constrained Baseline stream, which every H.264 decoder plays: one
/// four-byte length-prefixed slice NAL unit per sample, with the sequence and
/// picture parameter sets in the `avcC` box of
/// [`EncoderConfig::decoder_config`], ready for `crate::mp4::Mp4Muxer`'s
/// `avc1` track. Frames are converted to YCbCr with the BT.601 matrix, which
/// the stream signals, and coded in the order they are given, so every
/// sample's decode and presentation times are equal.
///
/// It is a dependency-free, pure-Rust implementation: CAVLC entropy coding,
/// IDR key frames of Intra16x16 macroblocks, and P frames predicted from the
/// previous frame with skipped macroblocks, 16x16 partitions with
/// quarter-sample motion compensation, and intra macroblocks where they are
/// cheaper. The in-loop deblocking filter is turned off in the stream, so
/// decoders reconstruct exactly the pictures the encoder predicts from.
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
/// This is the last fallback of zvidlib's H.264 encoders. zvidlib has no
/// hardware H.264 encoder backend yet, so this factory always runs in
/// software: `Prefer` and `Avoid` select it, and `Require` reports
/// [`CodecSupport::HardwareUnavailable`]. Like the other software encoders it
/// runs on the calling thread.
pub fn native_h264_video_encoder_factory() -> impl VideoEncoderFactory {
    H264EncoderFactory
}

struct H264EncoderFactory;

/// How the encoder chooses each frame's quantizer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OperatingPoint {
    FixedQp(u8),
    TargetBitrate {
        bits_per_second: u32,
        /// Zero for the default interval.
        keyframe_interval: u32,
    },
}

fn parse_operating_point(configuration: &[u8]) -> Option<OperatingPoint> {
    let bitrate = |bytes: [u8; 4], keyframe_interval: u32| match u32::from_be_bytes(bytes) {
        0 => None,
        bits_per_second => Some(OperatingPoint::TargetBitrate {
            bits_per_second,
            keyframe_interval,
        }),
    };
    match *configuration {
        [] => Some(OperatingPoint::FixedQp(DEFAULT_QP)),
        [qp] if qp <= 51 => Some(OperatingPoint::FixedQp(qp)),
        [a, b, c, d] => bitrate([a, b, c, d], 0),
        [a, b, c, d, e, f, g, h] => bitrate([a, b, c, d], u32::from_be_bytes([e, f, g, h])),
        _ => None,
    }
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
        if c.profile != CodecProfile::H264Baseline {
            return CodecSupport::UnsupportedProfile;
        }
        if c.hardware == HardwarePreference::Require {
            return CodecSupport::HardwareUnavailable;
        }
        if !matches!(c.input_format, PixelFormat::Rgba8 | PixelFormat::Bgra8) {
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
            return invalid("4:2:0 H.264 frames must have even dimensions");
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
                    "native H.264 encoder requires the Baseline profile",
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
        // The source, the picture being coded and the reference, each 4:2:0.
        let frame_bytes = u64::from(mb_width) * u64::from(mb_height) * 384;
        if frame_bytes.saturating_mul(3) > limits.max_allocation_bytes {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "H.264 frame exceeds the allocation limit",
            ));
        }
        let operating_point =
            parse_operating_point(&c.configuration).expect("capability checked the configuration");
        let frames_per_second = f64::from(c.timescale) / f64::from(c.frame_duration);
        let (rate, keyframe_interval, target) = match operating_point {
            OperatingPoint::FixedQp(qp) => (RateControl::Fixed(qp), 0, None),
            OperatingPoint::TargetBitrate {
                bits_per_second,
                keyframe_interval,
            } => (
                RateControl::target(
                    bits_per_second,
                    c.timescale,
                    c.frame_duration,
                    u64::from(dimensions.width) * u64::from(dimensions.height),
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
            ),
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
            finished: false,
            frames: FrameEncoder::new(mb_width as usize, mb_height as usize),
            rate,
            keyframe_interval: u64::from(keyframe_interval),
        }))
    }
}

/// The quantizer each frame is coded at.
#[derive(Clone, Copy, Debug)]
enum RateControl {
    Fixed(u8),
    /// Steers QP towards `target_bits` a frame, carrying the accumulated
    /// surplus or deficit in `buffer` so the average converges.
    Target {
        target_bits: f64,
        qp: f64,
        buffer: f64,
    },
}

impl RateControl {
    fn target(bits_per_second: u32, timescale: u32, frame_duration: u32, pixels: u64) -> Self {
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
        }
    }

    fn qp(&self) -> u8 {
        match *self {
            Self::Fixed(qp) => qp,
            Self::Target { qp, .. } => qp.round().clamp(0.0, 51.0) as u8,
        }
    }

    fn update(&mut self, bytes: usize, key_frame: bool, frames_per_second: f64) {
        let Self::Target {
            target_bits,
            qp,
            buffer,
        } = self
        else {
            return;
        };
        let bits = (bytes * 8) as f64;
        // Hold at most two seconds of surplus or deficit.
        let limit = *target_bits * frames_per_second.max(1.0) * 2.0;
        *buffer = (*buffer + bits - *target_bits).clamp(-limit, limit);
        // A key frame is expected to cost several inter frames; judging the
        // quantizer by its size alone would starve the frames after it.
        let observed = if key_frame { bits / 4.0 } else { bits };
        let ratio = ((observed + *buffer * 0.1) / *target_bits).max(1.0 / 64.0);
        *qp = (*qp + (3.0 * ratio.log2()).clamp(-4.0, 4.0)).clamp(0.0, 51.0);
    }
}

struct H264Encoder {
    declared: EncoderConfig,
    format: VideoEncoderFormat,
    color_range: ColorRange,
    frame_duration: u32,
    limits: Limits,
    next_index: u64,
    finished: bool,
    frames: FrameEncoder,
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
            // Every frame is emitted as it is encoded.
            self.finished = true;
            Ok(Vec::new())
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
        let picture = source_picture(frame, source.orientation)?;

        let key_frame = index.0 % self.keyframe_interval == 0;
        let (nal, key_frame) = self.frames.encode(&picture, key_frame, self.rate.qp());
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
        self.rate.update(data.len(), key_frame, frames_per_second);

        let timestamp = i64::try_from(index.0)
            .ok()
            .and_then(|value| value.checked_mul(i64::from(self.frame_duration)))
            .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "H.264 timestamp overflow"))?;
        self.next_index += 1;
        Ok(vec![EncodedSample {
            data,
            dts: timestamp,
            pts: timestamp,
            duration: self.frame_duration,
            is_sync: key_frame,
            dependency: if key_frame {
                SampleDependency::INDEPENDENT
            } else {
                SampleDependency::DEPENDENT
            },
        }])
    }
}

/// Converts an `Rgba8` or `Bgra8` frame to a BT.601 limited-range 4:2:0
/// picture of whole macroblocks, padded by repeating the last column and row.
fn source_picture(frame: &VideoFrame, orientation: Orientation) -> Result<Picture> {
    let width = frame.dimensions.width as usize;
    let height = frame.dimensions.height as usize;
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
    let mut picture = Picture::new(width.div_ceil(16), height.div_ceil(16));
    let (padded_width, padded_height) = (picture.y.width, picture.y.height);
    let bgra = frame.pixel_format == PixelFormat::Bgra8;
    // One padded RGBA row of the source, for row `y` of the padded picture.
    let fill_row = |y: usize, row: &mut [u8]| {
        let y = y.min(height - 1);
        let stored = match orientation {
            Orientation::TopLeft => y,
            Orientation::BottomLeft => height - 1 - y,
        };
        let start = stored * plane.stride;
        row[..row_bytes].copy_from_slice(&plane.data[start..start + row_bytes]);
        if bgra {
            for pixel in row[..row_bytes].chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        let (filled, rest) = row.split_at_mut(row_bytes);
        let last = &filled[row_bytes - 4..];
        for pixel in rest.chunks_exact_mut(4) {
            pixel.copy_from_slice(last);
        }
    };
    let Picture { y: luma, cb, cr } = &mut picture;
    let mut top = vec![0u8; padded_width * 4];
    let mut bottom = vec![0u8; padded_width * 4];
    let chroma_width = padded_width / 2;
    for pair in 0..padded_height / 2 {
        fill_row(pair * 2, &mut top);
        fill_row(pair * 2 + 1, &mut bottom);
        let y = pair * 2 * padded_width;
        colorconv::luma_row(&top, &mut luma.data[y..y + padded_width]);
        colorconv::luma_row(
            &bottom,
            &mut luma.data[y + padded_width..y + 2 * padded_width],
        );
        let c = pair * chroma_width;
        colorconv::chroma_row_pair(
            &top,
            &bottom,
            &mut cb.data[c..c + chroma_width],
            &mut cr.data[c..c + chroma_width],
        );
    }
    Ok(picture)
}
