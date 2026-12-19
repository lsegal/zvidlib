//! What a hardware decoder needs to know about a VP9 chunk before handing it to the platform:
//! whether it shows a frame, and that frame's size and color.
//!
//! The platform decoders decode the chunk; this reads only the start of each frame's
//! uncompressed header (section 6.2), as far as the frame size, and follows the reference slots
//! so that `show_existing_frame` and a size taken from a reference resolve as the software
//! decoder resolves them. It accepts and refuses exactly the streams the VP9 decoder does at that
//! depth, and follows each frame's bit depth and chroma subsampling as the decoder does.

use super::bits::BitReader;
use super::{malformed, read_render_size, read_sync_code, superframe_index};
use crate::Result;

/// The size and color of a decoded frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameShape {
    pub width: usize,
    pub height: usize,
    /// `color_space` of the uncompressed header, as [`DecodedPicture`](super::DecodedPicture)
    /// reports it.
    pub color_space: u8,
    pub full_range: bool,
    /// The sample bit depth: 8, or 10 or 12 for a profile 2 or 3 frame.
    pub bit_depth: u8,
    /// Whether the chroma planes have half the luma width (4:2:0 and 4:2:2).
    pub subsampling_x: bool,
    /// Whether the chroma planes have half the luma height (4:2:0 and 4:4:0).
    pub subsampling_y: bool,
}

/// What the start of one frame's header says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameInfo {
    /// The frame's size and color, or for `show_existing_frame` those of the frame it shows.
    pub shape: FrameShape,
    pub shown: bool,
    /// Whether the frame is a key frame, which refreshes every reference slot.
    pub key_frame: bool,
    /// The reference slot a `show_existing_frame` header shows again. Such a header decodes
    /// nothing and refreshes no slot.
    pub existing: Option<usize>,
    /// The reference slots the decoded frame replaces.
    pub refresh_frame_flags: u8,
}

/// Follows a VP9 stream chunk by chunk, as the VP9 decoder would, without
/// decoding it.
#[derive(Debug)]
pub struct ChunkInspector {
    refs: [Option<FrameShape>; 8],
    color_space: u8,
    full_range: bool,
    bit_depth: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    have_key_frame: bool,
}

impl Default for ChunkInspector {
    fn default() -> Self {
        Self {
            refs: [None; 8],
            color_space: 0,
            full_range: false,
            bit_depth: 8,
            subsampling_x: true,
            subsampling_y: true,
            have_key_frame: false,
        }
    }
}

impl ChunkInspector {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Reads one chunk (a frame or a superframe) and returns the shape of the frame it shows,
    /// which is that of its last frame when that frame is shown.
    #[doc(hidden)]
    pub fn inspect(&mut self, data: &[u8]) -> Result<Option<FrameShape>> {
        if data.is_empty() {
            return Err(malformed("VP9 sample is empty"));
        }
        let mut shown = None;
        for frame in chunk_frames(data)? {
            let info = self.inspect_frame(frame)?;
            shown = info.shown.then_some(info.shape);
        }
        Ok(shown)
    }

    /// Reads one frame of a chunk and records the reference slots it refreshes.
    pub fn inspect_frame(&mut self, data: &[u8]) -> Result<FrameInfo> {
        let mut reader = BitReader::new(data);
        if reader.literal(2)? != 2 {
            return Err(malformed("VP9 frame marker is invalid"));
        }
        let mut profile = reader.literal(1)? | (reader.literal(1)? << 1);
        if profile > 2 {
            profile += reader.literal(1)?;
        }
        if profile > 3 {
            return Err(malformed("VP9 frame names an invalid profile"));
        }
        if reader.bit()? {
            // show_existing_frame
            let index = reader.literal(3)? as usize;
            let shape = self.refs[index].ok_or_else(|| {
                malformed("VP9 show_existing_frame names an empty reference slot")
            })?;
            return Ok(FrameInfo {
                shape,
                shown: true,
                key_frame: false,
                existing: Some(index),
                refresh_frame_flags: 0,
            });
        }
        let key_frame = !reader.bit()?;
        let show_frame = reader.bit()?;
        let error_resilient = reader.bit()?;
        let (refresh_frame_flags, width, height) = if key_frame {
            read_sync_code(&mut reader)?;
            self.read_color_config(&mut reader, profile)?;
            let (width, height) = read_frame_size(&mut reader)?;
            self.have_key_frame = true;
            (0xff, width, height)
        } else {
            let intra_only = !show_frame && reader.bit()?;
            if !error_resilient {
                reader.literal(2)?; // reset_frame_context
            }
            if intra_only {
                read_sync_code(&mut reader)?;
                if profile > 0 {
                    self.read_color_config(&mut reader, profile)?;
                } else {
                    // Profile 0 intra-only frames are 8-bit BT.601 studio-range 4:2:0.
                    self.color_space = 1;
                    self.full_range = false;
                    self.bit_depth = 8;
                    self.subsampling_x = true;
                    self.subsampling_y = true;
                }
                let refresh_frame_flags = reader.literal(8)? as u8;
                let (width, height) = read_frame_size(&mut reader)?;
                self.have_key_frame = true;
                (refresh_frame_flags, width, height)
            } else {
                if !self.have_key_frame {
                    return Err(malformed(
                        "VP9 inter frame received before a key frame or intra-only frame",
                    ));
                }
                let refresh_frame_flags = reader.literal(8)? as u8;
                let mut references = [FrameShape {
                    width: 0,
                    height: 0,
                    color_space: 0,
                    full_range: false,
                    bit_depth: 0,
                    subsampling_x: false,
                    subsampling_y: false,
                }; 3];
                for reference in &mut references {
                    let index = reader.literal(3)? as usize;
                    *reference = self.refs[index]
                        .ok_or_else(|| malformed("VP9 frame references an empty reference slot"))?;
                    reader.bit()?; // ref_frame_sign_bias
                }
                let mut size = None;
                for reference in &references {
                    if reader.bit()? {
                        size = Some((reference.width, reference.height));
                        break;
                    }
                }
                let (width, height) = match size {
                    Some(size) => {
                        read_render_size(&mut reader)?;
                        size
                    }
                    None => read_frame_size(&mut reader)?,
                };
                // `valid_ref_frame_img_fmt` of `setup_frame_size_with_refs`.
                if references.iter().any(|reference| {
                    reference.bit_depth != self.bit_depth
                        || reference.subsampling_x != self.subsampling_x
                        || reference.subsampling_y != self.subsampling_y
                }) {
                    return Err(malformed(
                        "VP9 frame references a frame of another bit depth or chroma subsampling",
                    ));
                }
                (refresh_frame_flags, width, height)
            }
        };
        let shape = FrameShape {
            width,
            height,
            color_space: self.color_space,
            full_range: self.full_range,
            bit_depth: self.bit_depth,
            subsampling_x: self.subsampling_x,
            subsampling_y: self.subsampling_y,
        };
        for (slot, reference) in self.refs.iter_mut().enumerate() {
            if refresh_frame_flags & (1 << slot) != 0 {
                *reference = Some(shape);
            }
        }
        Ok(FrameInfo {
            shape,
            shown: show_frame,
            key_frame,
            existing: None,
            refresh_frame_flags,
        })
    }

    /// `read_bitdepth_colorspace_sampling` (see [`super::read_color_config`]).
    fn read_color_config(&mut self, reader: &mut BitReader, profile: u32) -> Result<()> {
        let config = super::read_color_config(reader, profile)?;
        self.bit_depth = config.bit_depth;
        self.color_space = config.color_space;
        self.full_range = config.full_range;
        self.subsampling_x = config.subsampling_x;
        self.subsampling_y = config.subsampling_y;
        Ok(())
    }
}

/// The frames of a chunk: those its superframe index lists, or the whole chunk when it has none.
pub fn chunk_frames(data: &[u8]) -> Result<Vec<&[u8]>> {
    let Some(sizes) = superframe_index(data)? else {
        return Ok(vec![data]);
    };
    let mut frames = Vec::with_capacity(sizes.len());
    let mut offset = 0;
    for size in sizes {
        let end = offset + size;
        if size == 0 || end > data.len() {
            return Err(malformed(
                "VP9 superframe index names an invalid frame size",
            ));
        }
        frames.push(&data[offset..end]);
        offset = end;
    }
    Ok(frames)
}

fn read_frame_size(reader: &mut BitReader) -> Result<(usize, usize)> {
    let width = reader.literal(16)? as usize + 1;
    let height = reader.literal(16)? as usize + 1;
    read_render_size(reader)?;
    Ok((width, height))
}
