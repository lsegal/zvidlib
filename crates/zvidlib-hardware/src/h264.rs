//! What the NVDEC, Media Foundation and VideoToolbox H.264 backends share for the High 10 and
//! High 4:2:2 profiles: the sample format an `avcC` record describes, and turning the biplanar
//! surface a decoder writes for it into the planes the pure-Rust decoder produces, so both go
//! through the same conversion.
//!
//! 8-bit 4:2:0 pictures keep the NV12 path every backend already has. The other formats are read
//! back as planar samples and handed to an [`H264Converter`], which the H.264 decoder crate fills
//! in with the pure-Rust decoder's own RGBA and `Yuv420p10`/`Yuv422p10` output.

use crate::p016::{append_chroma_row, append_row};
use crate::{
    AvcConfigurationRecord, Error, ErrorKind, Limits, Result, VideoDecoderConfig, VideoDimensions,
    VideoFrame,
};

/// The sample format of an H.264 stream, from its `avcC` record's first sequence parameter set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H264Format {
    /// Bits per luma and chroma sample, which are the same.
    pub bit_depth: u8,
    /// 1 for 4:2:0, 2 for 4:2:2.
    pub chroma_format_idc: u8,
}

impl H264Format {
    /// The format `record` describes, or `None` for one no hardware backend is ever given: 4:0:0
    /// or 4:4:4 chroma, luma and chroma of different depths, or a depth other than 8 or 10 (a
    /// 9-bit sample has no surface format of its own).
    pub fn of(record: &AvcConfigurationRecord) -> Option<Self> {
        let format = Self {
            bit_depth: record.bit_depth_luma,
            chroma_format_idc: record.chroma_format_idc,
        };
        (record.bit_depth_luma == record.bit_depth_chroma
            && matches!(format.bit_depth, 8 | 10)
            && matches!(format.chroma_format_idc, 1 | 2))
        .then_some(format)
    }

    /// Whether this is 8-bit 4:2:0, which every backend reads back as NV12.
    pub fn is_8bit_420(self) -> bool {
        self == Self::EIGHT_BIT_420
    }

    /// 8-bit 4:2:0: the Baseline, Main and High profiles' only format.
    pub const EIGHT_BIT_420: Self = Self {
        bit_depth: 8,
        chroma_format_idc: 1,
    };

    /// Rows of chroma per row of luma, halved: 4:2:0 has half as many chroma rows as luma rows,
    /// 4:2:2 as many.
    pub fn chroma_height(self, height: usize) -> usize {
        if self.chroma_format_idc == 2 {
            height
        } else {
            height.div_ceil(2)
        }
    }

    /// Bytes per sample: one at 8 bits, two above.
    pub fn bytes_per_sample(self) -> usize {
        if self.bit_depth > 8 { 2 } else { 1 }
    }

    /// The format's name, for messages: "10-bit 4:2:2".
    pub fn name(self) -> String {
        let chroma = if self.chroma_format_idc == 2 {
            "4:2:2"
        } else {
            "4:2:0"
        };
        format!("{}-bit {chroma}", self.bit_depth)
    }
}

/// A decoded High 10 or High 4:2:2 picture, cropped to the configured dimensions: Y, Cb and Cr
/// planes, tightly packed, chroma `width.div_ceil(2)` wide and as high as
/// [`H264Format::chroma_height`]. 8-bit samples take a byte each; 10-bit ones two,
/// little-endian, at the bottom of each word (FFmpeg's `yuv420p10le` and `yuv422p10le`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H264Picture {
    pub width: usize,
    pub height: usize,
    pub format: H264Format,
    pub planes: [Vec<u8>; 3],
}

/// Converts a hardware-decoded [`H264Picture`] to the frame the decoder returns, exactly as the
/// pure-Rust decoder converts its own pictures.
pub type H264Converter = fn(H264Picture, &VideoDecoderConfig, &Limits) -> Result<VideoFrame>;

/// Crops a biplanar surface (NV12 or NV16 at 8 bits; P010, P016, P210 or P216 above, each
/// sample at the top of a 16-bit word) to `dimensions` and splits its interleaved chroma, giving
/// the [`H264Picture`] a software decoder would have produced.
///
/// `data` starts at the first luma row; rows are `pitch` bytes apart, and the interleaved chroma
/// plane starts `surface_height` rows in.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn biplanar_to_picture(
    data: &[u8],
    pitch: usize,
    surface_height: usize,
    dimensions: VideoDimensions,
    format: H264Format,
) -> Result<H264Picture> {
    let width = dimensions.width as usize;
    let height = dimensions.height as usize;
    let chroma_width = width.div_ceil(2);
    let chroma_height = format.chroma_height(height);
    let bytes = format.bytes_per_sample();
    let chroma_start = pitch.checked_mul(surface_height).ok_or_else(|| {
        Error::new(
            ErrorKind::ResourceLimit,
            "decoded H.264 surface size overflows",
        )
    })?;
    let chroma_end = pitch
        .checked_mul(chroma_height)
        .and_then(|chroma| chroma.checked_add(chroma_start))
        .ok_or_else(|| {
            Error::new(
                ErrorKind::ResourceLimit,
                "decoded H.264 surface size overflows",
            )
        })?;
    if pitch < width * bytes
        || pitch < chroma_width * 2 * bytes
        || surface_height < height
        || data.len() < chroma_end
    {
        return Err(Error::new(
            ErrorKind::Codec,
            "decoded H.264 surface is smaller than the frame",
        ));
    }
    let mut rows = RowReader::new(format, width, height);
    for row in data.chunks(pitch).take(height) {
        rows.luma_row(row);
    }
    for row in data[chroma_start..].chunks(pitch).take(chroma_height) {
        rows.chroma_row(row);
    }
    Ok(rows.finish())
}

/// Collects a biplanar picture's rows into an [`H264Picture`], one luma or interleaved chroma
/// row at a time, for backends whose rows are not in one buffer.
pub struct RowReader {
    format: H264Format,
    width: usize,
    height: usize,
    planes: [Vec<u8>; 3],
}

impl RowReader {
    pub fn new(format: H264Format, width: usize, height: usize) -> Self {
        let bytes = format.bytes_per_sample();
        let chroma = width.div_ceil(2) * format.chroma_height(height) * bytes;
        Self {
            format,
            width,
            height,
            planes: [
                Vec::with_capacity(width * height * bytes),
                Vec::with_capacity(chroma),
                Vec::with_capacity(chroma),
            ],
        }
    }

    /// Bytes a luma row has to hold.
    pub fn luma_bytes(&self) -> usize {
        self.width * self.format.bytes_per_sample()
    }

    /// Bytes an interleaved chroma row has to hold.
    pub fn chroma_bytes(&self) -> usize {
        self.width.div_ceil(2) * 2 * self.format.bytes_per_sample()
    }

    /// Appends the next luma row, which holds at least [`Self::luma_bytes`].
    pub fn luma_row(&mut self, row: &[u8]) {
        if self.format.bit_depth > 8 {
            append_row(row, self.width, self.format.bit_depth, &mut self.planes[0]);
        } else {
            self.planes[0].extend_from_slice(&row[..self.width]);
        }
    }

    /// Appends the next interleaved chroma row, which holds at least [`Self::chroma_bytes`].
    pub fn chroma_row(&mut self, row: &[u8]) {
        let pairs = self.width.div_ceil(2);
        let [_, u, v] = &mut self.planes;
        if self.format.bit_depth > 8 {
            append_chroma_row(row, pairs, self.format.bit_depth, u, v);
        } else {
            for pair in row[..pairs * 2].chunks_exact(2) {
                u.push(pair[0]);
                v.push(pair[1]);
            }
        }
    }

    pub fn finish(self) -> H264Picture {
        H264Picture {
            width: self.width,
            height: self.height,
            format: self.format,
            planes: self.planes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(chroma_format_idc: u8, luma: u8, chroma: u8) -> AvcConfigurationRecord {
        AvcConfigurationRecord {
            profile_idc: 122,
            constraint_flags: 0,
            level_idc: 31,
            length_size: 4,
            sequence_parameter_sets: Vec::new(),
            picture_parameter_sets: Vec::new(),
            chroma_format_idc,
            bit_depth_luma: luma,
            bit_depth_chroma: chroma,
        }
    }

    fn le(samples: &[u16]) -> Vec<u8> {
        samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect()
    }

    fn top_aligned(samples: &[u16]) -> Vec<u8> {
        samples
            .iter()
            .flat_map(|sample| (sample << 6).to_le_bytes())
            .collect()
    }

    #[test]
    fn only_8_and_10_bit_4_2_0_and_4_2_2_have_a_hardware_format() {
        assert_eq!(
            H264Format::of(&record(1, 8, 8)),
            Some(H264Format::EIGHT_BIT_420)
        );
        assert!(H264Format::of(&record(1, 8, 8)).unwrap().is_8bit_420());
        let ten_422 = H264Format::of(&record(2, 10, 10)).unwrap();
        assert!(!ten_422.is_8bit_420());
        assert_eq!(ten_422.name(), "10-bit 4:2:2");
        assert_eq!(
            H264Format::of(&record(1, 10, 10)).unwrap().name(),
            "10-bit 4:2:0"
        );
        for (chroma, luma, chroma_depth) in [(0, 8, 8), (3, 8, 8), (1, 9, 9), (1, 10, 8)] {
            assert_eq!(H264Format::of(&record(chroma, luma, chroma_depth)), None);
        }
    }

    #[test]
    fn a_p216_surface_is_cropped_deinterleaved_and_shifted_down() {
        // A 3x2 10-bit 4:2:2 picture on a 4x3 surface with a pitch of 12 bytes (6 samples): one
        // chroma row per luma row, each sample at the top of its word.
        let mut data = Vec::new();
        for row in 0..3u16 {
            let samples: Vec<u16> = (0..6).map(|column| 100 * row + column + 64).collect();
            data.extend(top_aligned(&samples));
        }
        for row in 0..3u16 {
            data.extend(top_aligned(&[
                500 + row,
                600 + row,
                510 + row,
                610 + row,
                1,
                1,
            ]));
        }
        let format = H264Format {
            bit_depth: 10,
            chroma_format_idc: 2,
        };
        let dimensions = VideoDimensions::new(3, 2, &Limits::default()).unwrap();
        let picture = biplanar_to_picture(&data, 12, 3, dimensions, format).unwrap();
        assert_eq!((picture.width, picture.height), (3, 2));
        assert_eq!(picture.planes[0], le(&[64, 65, 66, 164, 165, 166]));
        assert_eq!(picture.planes[1], le(&[500, 510, 501, 511]));
        assert_eq!(picture.planes[2], le(&[600, 610, 601, 611]));
    }

    #[test]
    fn an_nv16_surface_keeps_8_bit_samples() {
        // 2x2 8-bit 4:2:2 on a pitch of 4: luma rows then two interleaved chroma rows.
        let data = [1, 2, 9, 9, 3, 4, 9, 9, 10, 20, 9, 9, 11, 21, 9, 9];
        let format = H264Format {
            bit_depth: 8,
            chroma_format_idc: 2,
        };
        let dimensions = VideoDimensions::new(2, 2, &Limits::default()).unwrap();
        let picture = biplanar_to_picture(&data, 4, 2, dimensions, format).unwrap();
        assert_eq!(
            picture.planes,
            [vec![1, 2, 3, 4], vec![10, 11], vec![20, 21]]
        );
    }

    #[test]
    fn a_surface_smaller_than_the_frame_is_an_error() {
        let format = H264Format {
            bit_depth: 10,
            chroma_format_idc: 2,
        };
        let dimensions = VideoDimensions::new(4, 4, &Limits::default()).unwrap();
        // 4:2:2 needs four chroma rows, not the two 4:2:0 would.
        let error = biplanar_to_picture(&[0; 8 * 6], 8, 4, dimensions, format).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec);
        // A pitch too narrow for a 10-bit luma row.
        let error = biplanar_to_picture(&[0; 64], 6, 4, dimensions, format).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec);
    }
}
