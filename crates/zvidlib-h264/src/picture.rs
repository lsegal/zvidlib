//! Decoded sample planes and the per-macroblock state kept for prediction,
//! deblocking and co-located motion.

use std::sync::Arc;

/// The storage of one decoded sample: `u8` for 8-bit pictures, `u16` for
/// deeper ones, so 8-bit decoding keeps its compact planes while every
/// kernel serves both.
pub(crate) trait Pixel: Copy + Default + 'static {
    fn get(self) -> i32;
    /// `value`, which the caller has clipped to the bit depth.
    fn from_clipped(value: i32) -> Self;
    /// `Clip1`: `value` clipped to `depth` bits. 8-bit storage only ever
    /// holds 8-bit samples, so it clips to a constant.
    fn clip(value: i32, depth: u32) -> Self;
}

impl Pixel for u8 {
    #[inline(always)]
    fn get(self) -> i32 {
        i32::from(self)
    }

    #[inline(always)]
    fn from_clipped(value: i32) -> Self {
        value as u8
    }

    #[inline(always)]
    fn clip(value: i32, _depth: u32) -> Self {
        value.clamp(0, 255) as u8
    }
}

impl Pixel for u16 {
    #[inline(always)]
    fn get(self) -> i32 {
        i32::from(self)
    }

    #[inline(always)]
    fn from_clipped(value: i32) -> Self {
        value as u16
    }

    #[inline(always)]
    fn clip(value: i32, depth: u32) -> Self {
        value.clamp(0, (1 << depth) - 1) as u16
    }
}

/// A frame's Y, Cb and Cr sample planes at its storage width.
#[derive(Clone, Debug)]
pub(crate) enum Planes {
    /// 8-bit samples.
    Narrow([Vec<u8>; 3]),
    /// 9- and 10-bit samples.
    Wide([Vec<u16>; 3]),
}

/// Evaluates `$body` with `$planes` bound to the sample planes of
/// `$frame_planes` (a [`Planes`] place), whichever their storage.
macro_rules! with_planes {
    ($frame_planes:expr, $planes:ident => $body:expr) => {
        match $frame_planes {
            $crate::picture::Planes::Narrow($planes) => $body,
            $crate::picture::Planes::Wide($planes) => $body,
        }
    };
}
pub(crate) use with_planes;

/// A decoded 4:2:0 or 4:2:2 frame, uncropped: `planes[0]` is `width` x
/// `height` luma, `planes[1]` and `planes[2]` half its width and, for 4:2:0,
/// half its height. A 4:0:0 picture is stored as 4:2:0 and leaves its chroma
/// planes at their initial neutral value.
#[derive(Clone, Debug)]
pub(crate) struct Frame {
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// `BitDepthY` and `BitDepthC`.
    pub(crate) depth: [u32; 2],
    /// log2 of `SubHeightC`: 1 for 4:2:0, 0 for 4:2:2.
    pub(crate) chroma_shift_y: usize,
    pub(crate) planes: Planes,
}

impl Frame {
    /// A frame of `chroma_format_idc` 1 (4:2:0) or 2 (4:2:2).
    pub(crate) fn new(
        width: usize,
        height: usize,
        depth: [u32; 2],
        chroma_format_idc: u32,
    ) -> Self {
        let chroma_shift_y = usize::from(chroma_format_idc != 2);
        let chroma = (width / 2) * (height >> chroma_shift_y);
        let gray = 1 << (depth[1] - 1);
        let planes = if depth == [8; 2] {
            Planes::Narrow([
                vec![0; width * height],
                vec![gray as u8; chroma],
                vec![gray as u8; chroma],
            ])
        } else {
            Planes::Wide([
                vec![0; width * height],
                vec![gray; chroma],
                vec![gray; chroma],
            ])
        };
        Self {
            width,
            height,
            depth,
            chroma_shift_y,
            planes,
        }
    }

    /// The bit depth of `plane`.
    pub(crate) fn depth(&self, plane: usize) -> u32 {
        self.depth[usize::from(plane != 0)]
    }

    pub(crate) fn stride(&self, plane: usize) -> usize {
        if plane == 0 {
            self.width
        } else {
            self.width / 2
        }
    }

    /// The height of `plane` in samples.
    pub(crate) fn plane_height(&self, plane: usize) -> usize {
        if plane == 0 {
            self.height
        } else {
            self.height >> self.chroma_shift_y
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum MbKind {
    /// Not decoded (yet) in this picture.
    #[default]
    None,
    I4x4,
    I8x8,
    I16x16,
    IPcm,
    PSkip,
    BSkip,
    BDirect,
    Inter,
}

impl MbKind {
    pub(crate) fn is_intra(self) -> bool {
        matches!(self, Self::I4x4 | Self::I8x8 | Self::I16x16 | Self::IPcm)
    }

    pub(crate) fn is_skip(self) -> bool {
        matches!(self, Self::PSkip | Self::BSkip)
    }
}

/// What a picture is: a frame or one of its fields. The values are the
/// field bits it covers (1 top, 2 bottom).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Structure {
    Top = 1,
    Bottom = 2,
    Frame = 3,
}

impl Structure {
    /// The field parity, 0 for top and 1 for bottom; frames give 0.
    pub(crate) fn parity(self) -> usize {
        usize::from(self == Self::Bottom)
    }

    pub(crate) fn is_field(self) -> bool {
        self != Self::Frame
    }

    pub(crate) fn field(parity: usize) -> Self {
        if parity == 0 { Self::Top } else { Self::Bottom }
    }
}

/// What later macroblocks of the same picture read about a macroblock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MbInfo {
    /// The 1-based number of the slice that coded it; 0 when not decoded.
    pub(crate) slice: u32,
    /// A field macroblock: every macroblock of a field picture, and the
    /// field macroblock pairs of an MBAFF frame.
    pub(crate) field: bool,
    pub(crate) kind: MbKind,
    pub(crate) transform8x8: bool,
    /// `coded_block_pattern`: luma in bits 0-3, chroma in bits 4-5.
    pub(crate) cbp: u8,
    /// `QPY`, which is negative below 0 at high bit depths, and 0 for
    /// I_PCM macroblocks.
    pub(crate) qp: i8,
    pub(crate) chroma_pred_mode: u8,
    /// Intra 4x4/8x8 prediction modes per 4x4 block, in raster order.
    pub(crate) intra_modes: [u8; 16],
    /// `TotalCoeff` per 4x4 block: 16 luma (raster), then Cb and Cr, each
    /// eight chroma blocks in raster order of their 2-wide grid (the first
    /// four for 4:2:0).
    pub(crate) total_coeff: [u8; 32],
    /// `coded_block_flag` of the DC blocks: bit 0 luma, bits 1-2 Cb, Cr.
    pub(crate) cbf_dc: u8,
    /// Luma 4x4 blocks (raster bits) whose transform block has coefficients,
    /// for deblocking.
    pub(crate) nonzero: u16,
    /// |mvd| per 4x4 block and list, saturated, for CABAC contexts.
    pub(crate) mvd: [[[u8; 2]; 16]; 2],
    /// 8x8 blocks predicted in direct mode (bits 0-3).
    pub(crate) direct: u8,
}

impl Default for MbInfo {
    fn default() -> Self {
        Self {
            slice: 0,
            field: false,
            kind: MbKind::None,
            transform8x8: false,
            cbp: 0,
            qp: 0,
            chroma_pred_mode: 0,
            intra_modes: [2; 16],
            total_coeff: [0; 32],
            cbf_dc: 0,
            nonzero: 0,
            mvd: [[[0; 2]; 16]; 2],
            direct: 0,
        }
    }
}

/// The motion of one macroblock, kept with its picture for temporal direct
/// prediction and used by deblocking.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MbMotion {
    pub(crate) intra: bool,
    /// A field macroblock, whose vectors and references are in field units.
    pub(crate) field: bool,
    /// `refIdxLX` per 8x8 block, -1 when the list is unused.
    pub(crate) ref_idx: [[i8; 4]; 2],
    /// The picture each 8x8 block references per list (see [`RefPic::id`]),
    /// -1 when unused.
    pub(crate) ref_id: [[i32; 4]; 2],
    /// Motion vectors per 4x4 block (raster) and list, quarter samples.
    pub(crate) mv: [[[i16; 2]; 16]; 2],
}

impl Default for MbMotion {
    fn default() -> Self {
        Self {
            intra: true,
            field: false,
            ref_idx: [[-1; 4]; 2],
            ref_id: [[-1; 4]; 2],
            mv: [[[0; 2]; 16]; 2],
        }
    }
}

/// A reference picture as one list entry sees it: a frame or one field of a
/// stored frame.
#[derive(Clone, Debug)]
pub(crate) struct RefPic {
    /// The picture's identity: four times its frame store's id plus its
    /// [`Structure`] bits, so the two fields of a frame and the frame itself
    /// are different pictures.
    pub(crate) id: i32,
    pub(crate) structure: Structure,
    /// `PicOrderCnt` of the frame or field.
    pub(crate) poc: i32,
    /// The POCs of the frame's top and bottom fields.
    pub(crate) field_poc: [i32; 2],
    pub(crate) long_term: bool,
    pub(crate) frame: Arc<Frame>,
    /// The stored motion, indexed like the current picture's macroblocks
    /// (field macroblock rows interleaved, see `SliceDecoder`).
    pub(crate) motion: Arc<Vec<MbMotion>>,
    /// The frame was decoded as two field pictures.
    pub(crate) field_picture: bool,
}

impl RefPic {
    /// The field of parity `parity` of this frame.
    pub(crate) fn field(&self, parity: usize) -> RefPic {
        let structure = Structure::field(parity);
        RefPic {
            id: (self.id & !3) | structure as i32,
            structure,
            poc: self.field_poc[parity],
            ..self.clone()
        }
    }
}

/// The deblocking parameters of one slice.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SliceParams {
    pub(crate) disable_deblocking_filter_idc: u32,
    pub(crate) alpha_offset: i32,
    pub(crate) beta_offset: i32,
    pub(crate) chroma_qp_offset: [i32; 2],
    /// The number of chroma planes to filter: 2, or 0 for 4:0:0.
    pub(crate) chroma_planes: usize,
}
