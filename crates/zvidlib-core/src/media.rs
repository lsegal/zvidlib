use crate::{Error, ErrorKind, Limits, Result, SampleRange};

/// Container formats understood by capability discovery.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum Container {
    Mp4,
    /// The WebM subset of Matroska, read by `crate::WebmDemuxer` and
    /// written by `crate::webm::WebmMuxer`.
    WebM,
    /// An MPEG-2 transport stream (ISO/IEC 13818-1), as `.ts`, `.m2ts` and
    /// HLS segments carry, read by `crate::MpegTsDemuxer`. zvidlib reads it
    /// but does not write it.
    MpegTs,
}

impl Container {
    /// Every container, in the order capability discovery reports them.
    pub const ALL: [Self; 3] = [Self::Mp4, Self::WebM, Self::MpegTs];

    /// The lowercase name the browser API uses: `"mp4"`, `"webm"` or
    /// `"mpegts"`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::WebM => "webm",
            Self::MpegTs => "mpegts",
        }
    }

    /// The MIME type of a file in this container.
    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Mp4 => "video/mp4",
            Self::WebM => "video/webm",
            Self::MpegTs => "video/mp2t",
        }
    }

    /// Looks a container up by [`Self::name`], ignoring ASCII case.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|container| container.name().eq_ignore_ascii_case(name))
    }
}

/// Normalized codec identifiers used across containers and backends.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum Codec {
    UncompressedVideo,
    /// H.264/AVC video. `crate::Mp4Demuxer` reads `avc1`/`avc3` sample
    /// entries and `crate::mp4::Mp4Muxer` writes `avc1`, with an `avcC` box
    /// (see [`crate::AvcConfigurationRecord`]) as the decoder configuration.
    /// `crate::native_h264_video_decoder_factory` decodes it through the
    /// platform's hardware decoder or in pure Rust, and
    /// `crate::native_h264_video_encoder_factory` encodes it.
    H264,
    Hevc,
    Av1,
    /// VP8 video, as carried in WebM (`V_VP8`). It has no decoder
    /// configuration record. `crate::native_vp8_video_decoder_factory`
    /// decodes it; no encoder factory accepts it.
    Vp8,
    /// VP9 video, carried in MP4 as a `vp09` sample entry whose decoder
    /// configuration is the complete `vpcC` box (see
    /// [`crate::Vp9CodecConfig`]).
    Vp9,
    Aac,
    /// Opus audio (RFC 6716). MP4 carries it in an `Opus` sample entry whose
    /// decoder configuration is a `dOps` box; Matroska and WebM carry the
    /// RFC 7845 `OpusHead` identification header as `CodecPrivate`. See
    /// `crate::OpusHead`.
    Opus,
    /// Vorbis I audio. There is no widely supported MP4 mapping for Vorbis, so
    /// it has no MP4 sample entry; Matroska and WebM carry its three setup
    /// headers Xiph-laced as `CodecPrivate`. See `crate::VorbisConfig`.
    Vorbis,
    /// FLAC audio (RFC 9639). MP4 carries it in an `fLaC` sample entry whose
    /// decoder configuration is a `dfLa` box holding the stream's metadata
    /// blocks; Matroska and WebM carry the `fLaC` marker and the same blocks
    /// as an `A_FLAC` track's `CodecPrivate`. See `crate::FlacConfig`.
    Flac,
    /// MPEG audio: MPEG-1, MPEG-2 and MPEG-2.5 Layer III (MP3), and the
    /// Layer I and II streams the same MP4 mappings carry. MP4 carries it in
    /// an `mp4a` sample entry whose `esds` names object type `0x6B` (MPEG-1
    /// audio) or `0x69` (MPEG-2 audio), with no decoder-specific information,
    /// or in a `.mp3` sample entry with no configuration box at all; Matroska
    /// and WebM carry Layer III as `A_MPEG/L3` with no `CodecPrivate`. Every
    /// packet is one MPEG audio frame. See `crate::NativeMp3Decoder`, built
    /// with the `mp3-decoder` feature; tracks encode with
    /// `native_mp3_audio_encoder_factory`, built with `mp3-encoder`.
    Mp3,
    /// Apple Lossless (ALAC) audio. MP4 carries it in an `alac` sample entry
    /// whose decoder configuration is an `alac` full box holding the stream's
    /// magic cookie (`ALACSpecificConfig`, optionally followed by a `chan`
    /// channel layout); Matroska carries the cookie as an `A_ALAC` track's
    /// `CodecPrivate`. Every packet is one ALAC frame. See `crate::AlacConfig`.
    Alac,
    /// Uncompressed linear PCM audio: 8-, 16-, 24- and 32-bit integers and
    /// 32- and 64-bit floats. MP4 carries it in ISO/IEC 23003-5 `ipcm` and
    /// `fpcm` sample entries and the QuickTime `lpcm`, `sowt`, `twos`,
    /// `raw `, `in24`, `in32`, `fl32` and `fl64` ones; Matroska as
    /// `A_PCM/INT/LIT`, `A_PCM/INT/BIG` and `A_PCM/FLOAT/IEEE`. Every packet
    /// is a whole number of interleaved frames. A track's decoder
    /// configuration is the record `crate::PcmConfig::to_bytes` writes.
    Pcm,
    /// AC-3 (Dolby Digital) audio. MP4 carries it in an `ac-3` sample entry
    /// whose decoder configuration is a `dac3` box, or in an `mp4a` entry
    /// whose `esds` names object type `0xA5`; Matroska carries it as `A_AC3`
    /// with no `CodecPrivate`. The demuxers give every AC-3 track a `dac3`
    /// configuration, read from its first sync frame when the container has
    /// none. See `crate::Ac3Config`. Tracks decode with `NativeAc3Decoder`,
    /// built with the `ac3-decoder` feature, and encode with
    /// `native_ac3_audio_encoder_factory`, built with `ac3-encoder`.
    Ac3,
    /// E-AC-3 (Dolby Digital Plus) audio. MP4 carries it in an `ec-3` sample
    /// entry whose decoder configuration is a `dec3` box, or in an `mp4a`
    /// entry whose `esds` names object type `0xA6`; Matroska carries it as
    /// `A_EAC3` with no `CodecPrivate`. The demuxers give every E-AC-3 track
    /// a `dec3` configuration, read from its first packet's sync frames when
    /// the container has none. See `crate::Eac3Config`. Tracks decode with
    /// `NativeAc3Decoder`, built with the `ac3-decoder` feature, and encode
    /// with `native_eac3_audio_encoder_factory`, built with `ac3-encoder`.
    Eac3,
}

/// CPU video pixel formats supported by the portable media layer.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum PixelFormat {
    Rgba8,
    Bgra8,
    Rgb8,
    Gray8,
    Yuv420p8,
    /// Planar 4:2:0 Y, U and V with 10-bit samples, each stored in the low
    /// bits of a little-endian 16-bit word: FFmpeg's `yuv420p10le` layout.
    /// Each plane's row is two bytes per sample, and `Plane::stride` is in
    /// bytes.
    Yuv420p10,
    /// Planar 4:2:2 Y, U and V with 10-bit samples in little-endian 16-bit
    /// words (FFmpeg's `yuv422p10le`): chroma is half width, full height.
    Yuv422p10,
    /// Planar 4:4:4 Y, U and V with 10-bit samples in little-endian 16-bit
    /// words (FFmpeg's `yuv444p10le`): chroma is full resolution.
    Yuv444p10,
    /// Planar 4:2:0 Y, U and V with 12-bit samples in little-endian 16-bit
    /// words (FFmpeg's `yuv420p12le`).
    Yuv420p12,
    /// Planar 4:2:2 Y, U and V with 12-bit samples in little-endian 16-bit
    /// words (FFmpeg's `yuv422p12le`).
    Yuv422p12,
    /// Planar 4:4:4 Y, U and V with 12-bit samples in little-endian 16-bit
    /// words (FFmpeg's `yuv444p12le`).
    Yuv444p12,
}

impl PixelFormat {
    /// For a planar YUV format whose samples are stored in little-endian
    /// 16-bit words, its bit depth and whether its chroma is subsampled
    /// horizontally and vertically; `None` for every other format.
    pub fn high_bit_depth_yuv(self) -> Option<(u8, bool, bool)> {
        match self {
            Self::Yuv420p10 => Some((10, true, true)),
            Self::Yuv422p10 => Some((10, true, false)),
            Self::Yuv444p10 => Some((10, false, false)),
            Self::Yuv420p12 => Some((12, true, true)),
            Self::Yuv422p12 => Some((12, true, false)),
            Self::Yuv444p12 => Some((12, false, false)),
            _ => None,
        }
    }

    /// The planar 16-bit-word YUV format with `bit_depth` (10 or 12) and the
    /// given chroma subsampling, if there is one.
    pub fn from_high_bit_depth_yuv(
        bit_depth: u8,
        subsampling_x: bool,
        subsampling_y: bool,
    ) -> Option<Self> {
        Some(match (bit_depth, subsampling_x, subsampling_y) {
            (10, true, true) => Self::Yuv420p10,
            (10, true, false) => Self::Yuv422p10,
            (10, false, false) => Self::Yuv444p10,
            (12, true, true) => Self::Yuv420p12,
            (12, true, false) => Self::Yuv422p12,
            (12, false, false) => Self::Yuv444p12,
            _ => return None,
        })
    }
}

/// Whether component values use the full numeric range or video range.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum ColorRange {
    Full,
    Limited,
}

/// The color description an encoder signals for its output: ITU-T H.273
/// (ISO/IEC 23091-2) code points for the color primaries, the transfer
/// characteristics and the matrix coefficients.
///
/// An encoder that takes one writes it into the bitstream (the HEVC SPS VUI,
/// for example) and a muxer copies it into the container (an MP4 `colr`
/// box of type `nclx`). Whether samples use full or limited range is the
/// configuration's [`ColorRange`], which completes the description.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ColorDescription {
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
}

impl ColorDescription {
    /// `color_primaries` 1: ITU-R BT.709.
    pub const PRIMARIES_BT709: u8 = 1;
    /// `color_primaries` 9: ITU-R BT.2020 and BT.2100.
    pub const PRIMARIES_BT2020: u8 = 9;
    /// `transfer_characteristics` 1: ITU-R BT.709.
    pub const TRANSFER_BT709: u8 = 1;
    /// `transfer_characteristics` 16: SMPTE ST 2084 perceptual quantizer
    /// (PQ), as HDR10 uses.
    pub const TRANSFER_PQ: u8 = 16;
    /// `transfer_characteristics` 18: ARIB STD-B67 hybrid log-gamma (HLG).
    pub const TRANSFER_HLG: u8 = 18;
    /// `matrix_coefficients` 1: ITU-R BT.709.
    pub const MATRIX_BT709: u8 = 1;
    /// `matrix_coefficients` 9: ITU-R BT.2020 non-constant luminance.
    pub const MATRIX_BT2020_NCL: u8 = 9;

    /// ITU-R BT.709 primaries, transfer and matrix: standard-dynamic-range
    /// HD video.
    pub const BT709: Self = Self {
        color_primaries: Self::PRIMARIES_BT709,
        transfer_characteristics: Self::TRANSFER_BT709,
        matrix_coefficients: Self::MATRIX_BT709,
    };
    /// HDR10: BT.2020 primaries, the PQ transfer and the BT.2020
    /// non-constant-luminance matrix.
    pub const HDR10: Self = Self {
        color_primaries: Self::PRIMARIES_BT2020,
        transfer_characteristics: Self::TRANSFER_PQ,
        matrix_coefficients: Self::MATRIX_BT2020_NCL,
    };
    /// HLG: BT.2020 primaries, the hybrid log-gamma transfer and the
    /// BT.2020 non-constant-luminance matrix.
    pub const HLG: Self = Self {
        color_primaries: Self::PRIMARIES_BT2020,
        transfer_characteristics: Self::TRANSFER_HLG,
        matrix_coefficients: Self::MATRIX_BT2020_NCL,
    };

    /// The color a Dolby Vision stream's cross-compatible base layer is
    /// coded in, from the `dv_profile` and `dv_bl_signal_compatibility_id`
    /// of its decoder configuration record (`dvcC`, `dvvC` or `dvwC`), or
    /// `None` when the base layer is not one a non-Dolby Vision decoder can
    /// show as it is.
    ///
    /// Only profile 8 (HEVC) and profile 10 (AV1) are covered. Their
    /// compatibility ID 1 is HDR10 ([`Self::HDR10`]), 2 is SDR
    /// ([`Self::BT709`]) and 4 is HLG ([`Self::HLG`]), so 8.1 and 10.1 are
    /// PQ, 8.2 and 10.2 BT.709, and 8.4 and 10.4 HLG. Compatibility ID 0
    /// (10.0, and profile 5) means the base layer is coded in Dolby's own
    /// IPT-PQ-c2 signal, which only its RPU reshapes into something
    /// displayable, and every other profile or ID is not one this library
    /// decodes through the base layer alone.
    ///
    /// The ID is what the stream was mastered for, so it wins over the
    /// bitstream's own signal: an HLG base layer commonly signals
    /// `transfer_characteristics` 14 (BT.2020) in its VUI for older
    /// decoders and carries HLG only in an alternative transfer
    /// characteristics SEI message.
    pub const fn dolby_vision_base_layer(profile: u8, compatibility_id: u8) -> Option<Self> {
        match (profile, compatibility_id) {
            (8 | 10, 1) => Some(Self::HDR10),
            (8 | 10, 2) => Some(Self::BT709),
            (8 | 10, 4) => Some(Self::HLG),
            _ => None,
        }
    }
}

/// Validated coded dimensions for a video frame.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct VideoDimensions {
    pub width: u32,
    pub height: u32,
}

impl VideoDimensions {
    pub fn new(width: u32, height: u32, limits: &Limits) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(invalid_media("video dimensions must be nonzero"));
        }
        if width > limits.max_width || height > limits.max_height {
            return Err(resource_limit("video dimensions exceed configured limits"));
        }
        Ok(Self { width, height })
    }
}

/// One owned CPU image plane with an explicit row stride.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Plane {
    pub data: Vec<u8>,
    pub stride: usize,
}

/// A validated, owned CPU video frame.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VideoFrame {
    pub dimensions: VideoDimensions,
    pub pixel_format: PixelFormat,
    pub color_range: ColorRange,
    pub planes: Vec<Plane>,
    /// The color primaries, transfer characteristics and matrix
    /// coefficients the frame's samples are coded in, or `None` when the
    /// stream does not say. [`crate::codec::ExactFrameReader`] tags the
    /// frames it returns with the description it is given (see
    /// [`crate::codec::ExactFrameReader::with_color_description`]); a frame
    /// made by [`VideoFrame::new`] has none.
    pub color_description: Option<ColorDescription>,
}

impl VideoFrame {
    pub fn new(
        dimensions: VideoDimensions,
        pixel_format: PixelFormat,
        color_range: ColorRange,
        planes: Vec<Plane>,
        limits: &Limits,
    ) -> Result<Self> {
        let layouts = required_plane_layouts(dimensions, pixel_format)?;
        if planes.len() != layouts.len() {
            return Err(invalid_media("plane count does not match the pixel format"));
        }

        let mut allocation = 0_u64;
        for (plane, (row_bytes, rows)) in planes.iter().zip(layouts) {
            if plane.stride < row_bytes {
                return Err(invalid_media("a video plane stride is too small"));
            }
            let required = plane
                .stride
                .checked_mul(rows)
                .ok_or_else(|| resource_limit("video plane size overflow"))?;
            if plane.data.len() < required {
                return Err(invalid_media(
                    "a video plane is shorter than its stride and height",
                ));
            }
            allocation =
                allocation
                    .checked_add(u64::try_from(plane.data.len()).map_err(|_| {
                        resource_limit("video frame allocation cannot be represented")
                    })?)
                    .ok_or_else(|| resource_limit("video frame allocation overflow"))?;
        }
        if allocation > limits.max_allocation_bytes {
            return Err(resource_limit("video frame exceeds the allocation limit"));
        }

        Ok(Self {
            dimensions,
            pixel_format,
            color_range,
            planes,
            color_description: None,
        })
    }

    /// This frame tagged with `color_description`.
    #[must_use]
    pub fn with_color_description(mut self, color_description: Option<ColorDescription>) -> Self {
        self.color_description = color_description;
        self
    }
}

/// Interleaved, normalized `f32` audio samples for an exact sample interval.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioBuffer {
    pub range: SampleRange,
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl AudioBuffer {
    pub fn new(
        range: SampleRange,
        sample_rate: u32,
        channels: u16,
        samples: Vec<f32>,
        limits: &Limits,
    ) -> Result<Self> {
        if sample_rate == 0 || sample_rate > limits.max_sample_rate {
            return Err(resource_limit(
                "audio sample rate is outside configured limits",
            ));
        }
        if channels == 0 || channels > limits.max_audio_channels {
            return Err(resource_limit(
                "audio channel count is outside configured limits",
            ));
        }
        let expected = range
            .len()
            .checked_mul(u64::from(channels))
            .ok_or_else(|| resource_limit("audio sample count overflow"))?;
        if u64::try_from(samples.len()).ok() != Some(expected) {
            return Err(invalid_media(
                "audio data length does not match its range and channels",
            ));
        }
        let bytes = expected
            .checked_mul(std::mem::size_of::<f32>() as u64)
            .ok_or_else(|| resource_limit("audio allocation size overflow"))?;
        if bytes > limits.max_allocation_bytes {
            return Err(resource_limit("audio buffer exceeds the allocation limit"));
        }
        Ok(Self {
            range,
            sample_rate,
            channels,
            samples,
        })
    }
}

#[doc(hidden)]
pub fn required_plane_layouts(
    dimensions: VideoDimensions,
    pixel_format: PixelFormat,
) -> Result<Vec<(usize, usize)>> {
    let width = usize::try_from(dimensions.width)
        .map_err(|_| resource_limit("video width cannot be represented"))?;
    let height = usize::try_from(dimensions.height)
        .map_err(|_| resource_limit("video height cannot be represented"))?;
    let packed = |bytes_per_pixel: usize| -> Result<Vec<(usize, usize)>> {
        Ok(vec![(
            width
                .checked_mul(bytes_per_pixel)
                .ok_or_else(|| resource_limit("video row size overflow"))?,
            height,
        )])
    };
    match pixel_format {
        PixelFormat::Rgba8 | PixelFormat::Bgra8 => packed(4),
        PixelFormat::Rgb8 => packed(3),
        PixelFormat::Gray8 => packed(1),
        PixelFormat::Yuv420p8 => Ok(vec![
            (width, height),
            (width.div_ceil(2), height.div_ceil(2)),
            (width.div_ceil(2), height.div_ceil(2)),
        ]),
        PixelFormat::Yuv420p10
        | PixelFormat::Yuv422p10
        | PixelFormat::Yuv444p10
        | PixelFormat::Yuv420p12
        | PixelFormat::Yuv422p12
        | PixelFormat::Yuv444p12 => {
            let (_, subsampling_x, subsampling_y) = pixel_format
                .high_bit_depth_yuv()
                .expect("a 16-bit planar YUV format");
            let luma_row = width
                .checked_mul(2)
                .ok_or_else(|| resource_limit("video row size overflow"))?;
            let chroma_width = if subsampling_x {
                width.div_ceil(2)
            } else {
                width
            };
            let chroma_height = if subsampling_y {
                height.div_ceil(2)
            } else {
                height
            };
            let chroma_row = chroma_width
                .checked_mul(2)
                .ok_or_else(|| resource_limit("video row size overflow"))?;
            Ok(vec![
                (luma_row, height),
                (chroma_row, chroma_height),
                (chroma_row, chroma_height),
            ])
        }
    }
}

fn invalid_media(message: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

fn resource_limit(message: &str) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_apply_resource_limits() {
        let limits = Limits {
            max_width: 1_920,
            max_height: 1_080,
            ..Limits::default()
        };
        assert!(VideoDimensions::new(1_920, 1_080, &limits).is_ok());
        assert_eq!(
            VideoDimensions::new(3_840, 2_160, &limits)
                .unwrap_err()
                .kind(),
            ErrorKind::ResourceLimit
        );
    }

    #[test]
    fn packed_frame_validates_stride_and_length() {
        let limits = Limits::default();
        let dimensions = VideoDimensions::new(2, 2, &limits).unwrap();
        let frame = VideoFrame::new(
            dimensions,
            PixelFormat::Rgba8,
            ColorRange::Full,
            vec![Plane {
                data: vec![0; 16],
                stride: 8,
            }],
            &limits,
        );
        assert!(frame.is_ok());

        let error = VideoFrame::new(
            dimensions,
            PixelFormat::Rgba8,
            ColorRange::Full,
            vec![Plane {
                data: vec![0; 14],
                stride: 8,
            }],
            &limits,
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn planar_frame_supports_odd_chroma_dimensions() {
        let limits = Limits::default();
        let dimensions = VideoDimensions::new(3, 3, &limits).unwrap();
        let frame = VideoFrame::new(
            dimensions,
            PixelFormat::Yuv420p8,
            ColorRange::Limited,
            vec![
                Plane {
                    data: vec![0; 9],
                    stride: 3,
                },
                Plane {
                    data: vec![0; 4],
                    stride: 2,
                },
                Plane {
                    data: vec![0; 4],
                    stride: 2,
                },
            ],
            &limits,
        );
        assert!(frame.is_ok());
    }

    #[test]
    fn ten_bit_planar_rows_hold_two_bytes_per_sample() {
        let limits = Limits::default();
        let dimensions = VideoDimensions::new(3, 3, &limits).unwrap();
        let planes = |luma_stride: usize, chroma_stride: usize| {
            vec![
                Plane {
                    data: vec![0; luma_stride * 3],
                    stride: luma_stride,
                },
                Plane {
                    data: vec![0; chroma_stride * 2],
                    stride: chroma_stride,
                },
                Plane {
                    data: vec![0; chroma_stride * 2],
                    stride: chroma_stride,
                },
            ]
        };
        let frame = |planes| {
            VideoFrame::new(
                dimensions,
                PixelFormat::Yuv420p10,
                ColorRange::Limited,
                planes,
                &limits,
            )
        };
        assert!(frame(planes(6, 4)).is_ok());
        assert_eq!(
            frame(planes(3, 4)).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            frame(planes(6, 2)).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn audio_length_must_match_range_and_channels() {
        let limits = Limits::default();
        let range = SampleRange::new(100, 103).unwrap();
        assert!(AudioBuffer::new(range, 48_000, 2, vec![0.0; 6], &limits).is_ok());
        let error = AudioBuffer::new(range, 48_000, 2, vec![0.0; 5], &limits).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn dolby_vision_base_layers_map_their_compatibility_id_to_a_color() {
        for profile in [8, 10] {
            assert_eq!(
                ColorDescription::dolby_vision_base_layer(profile, 1),
                Some(ColorDescription::HDR10)
            );
            assert_eq!(
                ColorDescription::dolby_vision_base_layer(profile, 2),
                Some(ColorDescription::BT709)
            );
            assert_eq!(
                ColorDescription::dolby_vision_base_layer(profile, 4),
                Some(ColorDescription::HLG)
            );
            for unknown in [0, 3, 5, 6, 7, 15] {
                assert_eq!(
                    ColorDescription::dolby_vision_base_layer(profile, unknown),
                    None
                );
            }
        }
        // Profile 5's base layer is IPT-PQ-c2 and profile 7's needs its
        // enhancement layer, whatever ID they carry.
        for profile in [4, 5, 7, 9] {
            for id in [0, 1, 2, 4, 6] {
                assert_eq!(ColorDescription::dolby_vision_base_layer(profile, id), None);
            }
        }
    }

    #[test]
    fn a_new_frame_has_no_color_description_until_tagged() {
        let limits = Limits::default();
        let dimensions = VideoDimensions::new(1, 1, &limits).unwrap();
        let frame = VideoFrame::new(
            dimensions,
            PixelFormat::Rgba8,
            ColorRange::Limited,
            vec![Plane {
                data: vec![0; 4],
                stride: 4,
            }],
            &limits,
        )
        .unwrap();
        assert_eq!(frame.color_description, None);
        let tagged = frame.with_color_description(Some(ColorDescription::HLG));
        assert_eq!(tagged.color_description, Some(ColorDescription::HLG));
    }
}
