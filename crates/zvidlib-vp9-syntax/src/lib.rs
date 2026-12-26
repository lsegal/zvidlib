//! VP9 bitstream inspection shared by zvidlib's VP9 decoder and encoder and its
//! platform hardware backends: the uncompressed-header reader, superframe and
//! frame inspection, the decoded picture and its `Rgba8` conversion, and VP9
//! level and `vpcC` selection.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib).
//! Depend on `zvidlib` rather than on this crate directly.

// The processes below follow libvpx's C, which indexes several parallel
// arrays with one loop variable; keeping that shape makes each function
// checkable line by line against the code it reproduces.
#![allow(clippy::needless_range_loop)]

#[doc(hidden)]
pub mod bits;
#[doc(hidden)]
pub mod chunk;
mod level;
mod picture;

pub use chunk::{ChunkInspector, FrameShape, chunk_frames};
pub use level::{
    color_space_description, key_frame_vpcc, pick_level, vpcc_box, vpcc_box_with,
    vpcc_from_key_frame,
};
pub use picture::{matrix_for, picture_to_rgba};

use bits::BitReader;
use zvidlib_core::{CodecProfile, Error, ErrorKind, Result, Vp9CodecConfig};

/// The sample bit depth every frame of a track is decoded at, as its profile
/// and configuration commit it: 8 for profile 0, and for profile 2 the 10 or
/// 12 bits its `vpcC` box or WebM `CodecPrivate` declares. `None` when the
/// track does not say, which is a profile 2 track without a configuration,
/// or for anything else.
///
/// A hardware session is created for one bit depth, so the hardware
/// backends decode a track only when this names it.
#[doc(hidden)]
pub fn configured_bit_depth(profile: CodecProfile, configuration: &[u8]) -> Option<u8> {
    match profile {
        CodecProfile::Vp9Profile0 => Some(8),
        CodecProfile::Vp9Profile2 if !configuration.is_empty() => {
            let record = Vp9CodecConfig::parse(configuration).ok()?;
            (record.profile == 2 && matches!(record.bit_depth, 10 | 12) && record.is_420())
                .then_some(record.bit_depth)
        }
        _ => None,
    }
}

#[doc(hidden)]
pub fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

#[doc(hidden)]
pub fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

#[doc(hidden)]
pub fn limit(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

/// A shown picture, as the output process produces it.
#[derive(Clone, Debug)]
pub struct DecodedPicture {
    pub width: usize,
    pub height: usize,
    /// Y, U and V (G, B and R for [`CS_RGB`]), tightly packed; the chroma
    /// planes are subsampled as `subsampling_x` and `subsampling_y` say.
    /// Above 8 bits each sample takes two bytes, little-endian, as libvpx
    /// writes high-bit-depth pictures out.
    pub planes: [Vec<u8>; 3],
    /// `color_space` of the uncompressed header (`CS_BT_601` is 1,
    /// `CS_BT_709` 2 and so on).
    pub color_space: u8,
    pub full_range: bool,
    /// The sample bit depth: 8, or 10 or 12 for a profile 2 or 3 picture.
    pub bit_depth: u8,
    /// Whether the chroma planes have half the luma width, rounded up.
    pub subsampling_x: bool,
    /// Whether the chroma planes have half the luma height, rounded up.
    pub subsampling_y: bool,
}

#[doc(hidden)]
pub fn read_sync_code(reader: &mut BitReader) -> Result<()> {
    if reader.literal(24)? != 0x49_83_42 {
        return Err(malformed("VP9 frame sync code is invalid"));
    }
    Ok(())
}

#[doc(hidden)]
pub fn read_render_size(reader: &mut BitReader) -> Result<()> {
    // The render size is presentation metadata; decoding ignores it.
    if reader.bit()? {
        reader.literal(32)?;
    }
    Ok(())
}

/// `color_space` value of `CS_RGB` (libvpx's `VPX_CS_SRGB`): the planes are
/// G, B and R, at full resolution and full range. Only profiles 1 and 3 may
/// code it.
pub const CS_RGB: u8 = 7;

/// The color configuration `read_bitdepth_colorspace_sampling` codes.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorConfig {
    pub bit_depth: u8,
    pub color_space: u8,
    pub full_range: bool,
    /// Whether the chroma planes have half the luma width (4:2:0 and 4:2:2).
    pub subsampling_x: bool,
    /// Whether the chroma planes have half the luma height (4:2:0 and 4:4:0).
    pub subsampling_y: bool,
}

impl ColorConfig {
    /// The chroma subsampling as shifts, 1 or 0 for each direction:
    /// (`subsampling_x`, `subsampling_y`).
    pub fn subsampling(&self) -> (usize, usize) {
        (
            usize::from(self.subsampling_x),
            usize::from(self.subsampling_y),
        )
    }
}

/// `read_bitdepth_colorspace_sampling`: profiles 2 and 3 start with the bit
/// depth; profiles 1 and 3 code the chroma subsampling (any but 4:2:0) and a
/// reserved bit, or are 4:4:4 when the color space is RGB; profiles 0 and 2
/// are 4:2:0 and cannot be RGB. The software decoder and [`ChunkInspector`]
/// both read it here.
#[doc(hidden)]
pub fn read_color_config(reader: &mut BitReader, profile: u32) -> Result<ColorConfig> {
    let bit_depth = if profile >= 2 {
        if reader.bit()? { 12 } else { 10 }
    } else {
        8
    };
    let odd_profile = profile == 1 || profile == 3;
    let color_space = reader.literal(3)? as u8;
    let (full_range, subsampling_x, subsampling_y) = if color_space != CS_RGB {
        let full_range = reader.bit()?;
        if odd_profile {
            let subsampling_x = reader.bit()?;
            let subsampling_y = reader.bit()?;
            if subsampling_x && subsampling_y {
                return Err(unsupported(format!(
                    "VP9 4:2:0 color is not supported in profile {profile}"
                )));
            }
            if reader.bit()? {
                return Err(unsupported("VP9 color configuration sets its reserved bit"));
            }
            (full_range, subsampling_x, subsampling_y)
        } else {
            (full_range, true, true)
        }
    } else {
        if !odd_profile {
            return Err(unsupported(format!(
                "VP9 RGB (4:4:4) color is not supported in profile {profile}"
            )));
        }
        if reader.bit()? {
            return Err(unsupported("VP9 color configuration sets its reserved bit"));
        }
        (true, false, false)
    };
    Ok(ColorConfig {
        bit_depth,
        color_space,
        full_range,
        subsampling_x,
        subsampling_y,
    })
}

/// The color range a chunk's first frame signals: `Some(full_range)` when
/// that frame is a key frame, or an intra-only frame (which profile 0 makes
/// studio range and the other profiles signal), and `None` for any other
/// frame or for data that does not parse. An RGB frame is full range. A
/// track's first sample is a key frame, so this is the range of its first
/// picture, read without decoding it.
#[doc(hidden)]
pub fn chunk_full_range(data: &[u8]) -> Option<bool> {
    let first = first_frame(data)?;
    let mut reader = BitReader::new(first);
    if reader.literal(2).ok()? != 2 {
        return None;
    }
    let mut profile = reader.literal(1).ok()? | (reader.literal(1).ok()? << 1);
    if profile > 2 {
        profile += reader.literal(1).ok()?;
    }
    if profile > 3 || reader.bit().ok()? {
        // An invalid profile, or show_existing_frame.
        return None;
    }
    let key_frame = !reader.bit().ok()?;
    let show_frame = reader.bit().ok()?;
    let error_resilient = reader.bit().ok()?;
    let intra_only = !key_frame && !show_frame && reader.bit().ok()?;
    if !key_frame {
        if !error_resilient {
            reader.literal(2).ok()?;
        }
        if !intra_only {
            return None;
        }
        if profile == 0 {
            return Some(false);
        }
    }
    if reader.literal(24).ok()? != 0x49_83_42 {
        return None;
    }
    read_color_config(&mut reader, profile)
        .ok()
        .map(|config| config.full_range)
}

/// The profile a chunk's first frame names (0 to 3), or `None` for data
/// that does not start with a frame marker.
#[doc(hidden)]
pub fn chunk_profile(data: &[u8]) -> Option<u8> {
    let mut reader = BitReader::new(first_frame(data)?);
    if reader.literal(2).ok()? != 2 {
        return None;
    }
    let mut profile = reader.literal(1).ok()? | (reader.literal(1).ok()? << 1);
    if profile > 2 {
        profile += reader.literal(1).ok()?;
    }
    u8::try_from(profile).ok()
}

/// The first frame of a chunk: the whole chunk, or a superframe's first.
fn first_frame(data: &[u8]) -> Option<&[u8]> {
    match superframe_index(data).ok()? {
        Some(sizes) => data.get(..*sizes.first()?),
        None => Some(data),
    }
}

/// Parses a superframe index (Annex B.3), returning the frame sizes it
/// lists, or `None` when the chunk holds a single frame.
#[doc(hidden)]
pub fn superframe_index(data: &[u8]) -> Result<Option<Vec<usize>>> {
    if data.is_empty() {
        return Ok(None);
    }
    let marker = data[data.len() - 1];
    if marker & 0xe0 != 0xc0 {
        return Ok(None);
    }
    let frames = usize::from(marker & 0x7) + 1;
    let magnitude = usize::from((marker >> 3) & 0x3) + 1;
    let index_size = 2 + magnitude * frames;
    if data.len() < index_size || data[data.len() - index_size] != marker {
        return Err(malformed("VP9 superframe index is invalid"));
    }
    let mut bytes = &data[data.len() - index_size + 1..];
    let mut sizes = Vec::with_capacity(frames);
    for _ in 0..frames {
        let mut size = 0usize;
        for j in 0..magnitude {
            size |= usize::from(bytes[j]) << (j * 8);
        }
        bytes = &bytes[magnitude..];
        sizes.push(size);
    }
    Ok(Some(sizes))
}
