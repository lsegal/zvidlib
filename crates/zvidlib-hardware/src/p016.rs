//! Reading the high-bit-depth surfaces hardware VP9 profile 2 decoders write (P010 and P016 from
//! NVDEC and Media Foundation, and VideoToolbox's 10-bit biplanar pixel buffers) into the three
//! 4:2:0 planes the software decoder produces.
//!
//! These surfaces hold each sample in a little-endian 16-bit word with its bits at the top: a
//! 10-bit sample is shifted left by 6, a 12-bit one by 4. The software decoder's planes hold the
//! same samples at the bottom of each two-byte little-endian word, as libvpx writes them out, so
//! each word is shifted back down by `16 - bit_depth`.

use crate::{Error, ErrorKind, Result, VideoDimensions};

/// Appends the first `samples` samples of a row of most-significant-bit-aligned 16-bit samples
/// to `out`, as little-endian samples of `bit_depth` bits.
pub fn append_row(row: &[u8], samples: usize, bit_depth: u8, out: &mut Vec<u8>) {
    let shift = 16 - u32::from(bit_depth);
    for word in row[..samples * 2].chunks_exact(2) {
        let sample = u16::from_le_bytes([word[0], word[1]]) >> shift;
        out.extend_from_slice(&sample.to_le_bytes());
    }
}

/// Appends the first `pairs` interleaved chroma pairs of a row of most-significant-bit-aligned
/// 16-bit samples to `u` and `v`, as little-endian samples of `bit_depth` bits.
pub fn append_chroma_row(
    row: &[u8],
    pairs: usize,
    bit_depth: u8,
    u: &mut Vec<u8>,
    v: &mut Vec<u8>,
) {
    let shift = 16 - u32::from(bit_depth);
    for pair in row[..pairs * 4].chunks_exact(4) {
        let first = u16::from_le_bytes([pair[0], pair[1]]) >> shift;
        let second = u16::from_le_bytes([pair[2], pair[3]]) >> shift;
        u.extend_from_slice(&first.to_le_bytes());
        v.extend_from_slice(&second.to_le_bytes());
    }
}

/// Crops a P010 or P016 surface to `dimensions` and splits its interleaved chroma, giving the
/// three 4:2:0 planes of two-byte little-endian `bit_depth`-bit samples a software decoder
/// would have produced.
///
/// `data` starts at the first luma row; rows are `pitch` bytes apart, and the interleaved chroma
/// plane starts `surface_height` rows in.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn p016_to_planar(
    data: &[u8],
    pitch: usize,
    surface_height: usize,
    dimensions: VideoDimensions,
    bit_depth: u8,
) -> Result<[Vec<u8>; 3]> {
    let width = dimensions.width as usize;
    let height = dimensions.height as usize;
    let chroma_width = width.div_ceil(2);
    let chroma_height = height.div_ceil(2);
    let chroma_start = pitch.checked_mul(surface_height).ok_or_else(|| {
        Error::new(
            ErrorKind::ResourceLimit,
            "decoded P016 surface size overflows",
        )
    })?;
    if pitch < width * 2
        || pitch < chroma_width * 4
        || surface_height < height
        || data.len() < chroma_start + pitch * chroma_height
    {
        return Err(Error::new(
            ErrorKind::Codec,
            "decoded P016 surface is smaller than the frame",
        ));
    }
    let mut luma = Vec::with_capacity(width * height * 2);
    for row in data.chunks(pitch).take(height) {
        append_row(row, width, bit_depth, &mut luma);
    }
    let mut u = Vec::with_capacity(chroma_width * chroma_height * 2);
    let mut v = Vec::with_capacity(chroma_width * chroma_height * 2);
    for row in data[chroma_start..].chunks(pitch).take(chroma_height) {
        append_chroma_row(row, chroma_width, bit_depth, &mut u, &mut v);
    }
    Ok([luma, u, v])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Limits;

    fn words(samples: &[u16], shift: u32) -> Vec<u8> {
        samples
            .iter()
            .flat_map(|sample| (sample << shift).to_le_bytes())
            .collect()
    }

    fn le(samples: &[u16]) -> Vec<u8> {
        samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect()
    }

    #[test]
    fn p010_is_cropped_deinterleaved_and_shifted_down() {
        // A 3x3 10-bit picture on a 4x4 surface with a pitch of 12 bytes (6 samples): luma
        // samples are 100 * row + column + 700, chroma pairs (1000 + n, 1020 + n), all shifted
        // up by 6 as P010 stores them, with padding samples that must be dropped.
        let mut data = Vec::new();
        for row in 0..4u16 {
            let samples: Vec<u16> = (0..6).map(|column| 100 * row + column + 700).collect();
            data.extend(words(&samples, 6));
        }
        for row in 0..2u16 {
            let n = row * 2;
            data.extend(words(&[1000 + n, 1020 + n, 1001 + n, 1021 + n, 1, 1], 6));
        }
        let dimensions = VideoDimensions::new(3, 3, &Limits::default()).unwrap();

        let [luma, u, v] = p016_to_planar(&data, 12, 4, dimensions, 10).unwrap();

        assert_eq!(luma, le(&[700, 701, 702, 800, 801, 802, 900, 901, 902]));
        assert_eq!(u, le(&[1000, 1001, 1002, 1003]));
        assert_eq!(v, le(&[1020, 1021, 1022, 1023]));
    }

    #[test]
    fn twelve_bit_samples_shift_down_by_four() {
        let mut luma = Vec::new();
        append_row(&words(&[4095, 0, 2048], 4), 3, 12, &mut luma);
        assert_eq!(luma, le(&[4095, 0, 2048]));
        let (mut u, mut v) = (Vec::new(), Vec::new());
        append_chroma_row(&words(&[1, 4094], 4), 1, 12, &mut u, &mut v);
        assert_eq!((u, v), (le(&[1]), le(&[4094])));
    }

    #[test]
    fn a_p016_surface_smaller_than_the_frame_is_an_error() {
        let dimensions = VideoDimensions::new(4, 4, &Limits::default()).unwrap();
        let error = p016_to_planar(&[0; 8 * 2 + 8], 8, 2, dimensions, 10).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec);
        // A pitch too narrow for the luma row.
        let error = p016_to_planar(&[0; 64], 6, 4, dimensions, 10).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec);
    }
}
