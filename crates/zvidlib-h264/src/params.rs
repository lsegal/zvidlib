//! Sequence and picture parameter sets (clauses 7.3.2.1 and 7.3.2.2), their
//! scaling matrices (clause 7.4.2.1.1.1) and the VUI fields the decoder uses
//! (Annex E).

use crate::bitreader::BitReader;
use crate::error::{Res, malformed, unsupported};
use crate::tables::{ZIGZAG4, ZIGZAG8};

pub(crate) const FLAT4: [u8; 16] = [16; 16];
pub(crate) const FLAT8: [u8; 64] = [16; 64];

/// `Default_4x4_Intra` and `Default_4x4_Inter` of Table 7-3, in zigzag order.
const DEFAULT4: [[u8; 16]; 2] = [
    [
        6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
    ],
    [
        10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
    ],
];

/// `Default_8x8_Intra` and `Default_8x8_Inter` of Table 7-4, in zigzag order.
const DEFAULT8: [[u8; 64]; 2] = [
    [
        6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25,
        25, 25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31,
        31, 31, 31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
    ],
    [
        9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22,
        22, 22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27,
        27, 27, 27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
    ],
];

fn zigzag_to_raster4(list: &[u8; 16]) -> [u8; 16] {
    let mut out = [0; 16];
    for (k, &value) in list.iter().enumerate() {
        out[ZIGZAG4[k] as usize] = value;
    }
    out
}

fn zigzag_to_raster8(list: &[u8; 64]) -> [u8; 64] {
    let mut out = [0; 64];
    for (k, &value) in list.iter().enumerate() {
        out[ZIGZAG8[k] as usize] = value;
    }
    out
}

/// The final weight scales a picture dequantizes with, in raster order:
/// six 4x4 lists (intra Y, Cb, Cr, inter Y, Cb, Cr) and two 8x8 lists (intra
/// Y, inter Y).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ScalingMatrix {
    pub(crate) list4: [[u8; 16]; 6],
    pub(crate) list8: [[u8; 64]; 2],
}

impl ScalingMatrix {
    pub(crate) fn flat() -> Self {
        Self {
            list4: [FLAT4; 6],
            list8: [FLAT8; 2],
        }
    }
}

/// One parsed `scaling_list()`: `None` when absent, otherwise the list in
/// zigzag order (the default list when `useDefaultScalingMatrixFlag` is set).
fn scaling_list<const N: usize>(reader: &mut BitReader<'_>, default: &[u8; N]) -> Res<[u8; N]> {
    let mut list = [0u8; N];
    let mut last = 8i32;
    let mut next = 8i32;
    for j in 0..N {
        if next != 0 {
            let delta = reader.se_range(-128, 127, "delta_scale")?;
            next = (last + delta + 256) % 256;
            if j == 0 && next == 0 {
                return Ok(*default);
            }
        }
        list[j] = if next == 0 { last as u8 } else { next as u8 };
        last = i32::from(list[j]);
    }
    Ok(list)
}

/// Parses the scaling lists of an SPS (`fallback` = `None`, rule A) or of a
/// PPS (`fallback` = the SPS matrix when the SPS carries one, rule B).
fn parse_scaling_matrix(
    reader: &mut BitReader<'_>,
    fallback: Option<&ScalingMatrix>,
    with_8x8: bool,
) -> Res<ScalingMatrix> {
    let mut matrix = ScalingMatrix::flat();
    for i in 0..6 {
        let default = &DEFAULT4[usize::from(i >= 3)];
        if reader.flag()? {
            matrix.list4[i] = zigzag_to_raster4(&scaling_list(reader, default)?);
        } else {
            matrix.list4[i] = match (i, fallback) {
                (0 | 3, None) => zigzag_to_raster4(default),
                (0 | 3, Some(sps)) => sps.list4[i],
                _ => matrix.list4[i - 1],
            };
        }
    }
    if with_8x8 {
        for i in 0..2 {
            let default = &DEFAULT8[i];
            if reader.flag()? {
                matrix.list8[i] = zigzag_to_raster8(&scaling_list(reader, default)?);
            } else {
                matrix.list8[i] = match fallback {
                    None => zigzag_to_raster8(default),
                    Some(sps) => sps.list8[i],
                };
            }
        }
    } else if let Some(sps) = fallback {
        matrix.list8 = sps.list8;
    } else {
        matrix.list8 = [
            zigzag_to_raster8(&DEFAULT8[0]),
            zigzag_to_raster8(&DEFAULT8[1]),
        ];
    }
    Ok(matrix)
}

/// The color description the VUI signals, used for the RGBA conversion.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ColorDescription {
    pub(crate) full_range: bool,
    pub(crate) matrix_coefficients: Option<u8>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Sps {
    pub(crate) profile_idc: u8,
    pub(crate) constraint_set_flags: u8,
    pub(crate) level_idc: u8,
    pub(crate) id: u32,
    /// `BitDepthY`, which equals `BitDepthC` (8 to 10).
    pub(crate) bit_depth: u32,
    /// `chroma_format_idc`: 0 for 4:0:0, 1 for 4:2:0, 2 for 4:2:2.
    pub(crate) chroma_format_idc: u32,
    pub(crate) scaling: Option<ScalingMatrix>,
    pub(crate) log2_max_frame_num: u32,
    pub(crate) poc_type: u32,
    pub(crate) log2_max_poc_lsb: u32,
    pub(crate) delta_pic_order_always_zero: bool,
    pub(crate) offset_for_non_ref_pic: i32,
    pub(crate) offset_for_top_to_bottom_field: i32,
    pub(crate) offset_for_ref_frame: Vec<i32>,
    pub(crate) max_num_ref_frames: u32,
    pub(crate) gaps_in_frame_num_allowed: bool,
    pub(crate) width_mbs: u32,
    /// The frame height in macroblocks (twice the map units when fields
    /// can be coded).
    pub(crate) height_mbs: u32,
    /// `frame_mbs_only_flag`: every picture is a frame of frame macroblocks.
    pub(crate) frame_mbs_only: bool,
    /// `mb_adaptive_frame_field_flag`: frames may switch between frame and
    /// field macroblock pairs (MBAFF).
    pub(crate) mbaff: bool,
    pub(crate) direct_8x8_inference: bool,
    /// `chroma_format_idc` 0: the stream codes luma only (4:0:0). The decoded
    /// frames keep neutral (128) chroma planes, so they convert to gray.
    pub(crate) monochrome: bool,
    /// Frame cropping in luma samples: left, right, top, bottom.
    pub(crate) crop: [u32; 4],
    pub(crate) color: ColorDescription,
    pub(crate) max_num_reorder_frames: Option<u32>,
    pub(crate) max_dec_frame_buffering: Option<u32>,
}

impl Sps {
    /// `QpBdOffsetY`, which is also `QpBdOffsetC`.
    pub(crate) fn qp_bd_offset(&self) -> i32 {
        6 * (self.bit_depth as i32 - 8)
    }

    pub(crate) fn parse(rbsp: &[u8]) -> Res<Self> {
        let mut r = BitReader::new(rbsp);
        let profile_idc = r.u(8)? as u8;
        let constraint_set_flags = r.u(8)? as u8;
        let level_idc = r.u(8)? as u8;
        let id = r.ue_max(31, "seq_parameter_set_id")?;
        let mut scaling = None;
        let mut bit_depth = 8;
        let mut monochrome = false;
        let mut chroma_format_idc = 1;
        if matches!(
            profile_idc,
            100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
        ) {
            chroma_format_idc = r.ue_max(3, "chroma_format_idc")?;
            if chroma_format_idc == 3 {
                r.flag()?; // separate_color_plane_flag
            }
            let bit_depth_luma = r.ue_max(6, "bit_depth_luma_minus8")? + 8;
            let bit_depth_chroma = r.ue_max(6, "bit_depth_chroma_minus8")? + 8;
            let transform_bypass = r.flag()?;
            monochrome = chroma_format_idc == 0;
            if chroma_format_idc == 3 {
                return Err(unsupported(
                    "4:4:4 chroma is not supported; only 4:0:0, 4:2:0 and 4:2:2 are",
                ));
            }
            // 4:0:0 has no chroma samples, so only its luma depth matters.
            if (bit_depth_luma != bit_depth_chroma && !monochrome) || bit_depth_luma > 10 {
                return Err(unsupported(format!(
                    "{bit_depth_luma}-bit luma / {bit_depth_chroma}-bit chroma is not supported; only 8- to 10-bit with equal luma and chroma depths is"
                )));
            }
            bit_depth = bit_depth_luma;
            if transform_bypass {
                return Err(unsupported("lossless transform bypass is not supported"));
            }
            if r.flag()? {
                scaling = Some(parse_scaling_matrix(&mut r, None, true)?);
            }
        }
        let log2_max_frame_num = r.ue_max(12, "log2_max_frame_num_minus4")? + 4;
        let poc_type = r.ue_max(2, "pic_order_cnt_type")?;
        let mut log2_max_poc_lsb = 0;
        let mut delta_pic_order_always_zero = false;
        let mut offset_for_non_ref_pic = 0;
        let mut offset_for_top_to_bottom_field = 0;
        let mut offset_for_ref_frame = Vec::new();
        match poc_type {
            0 => log2_max_poc_lsb = r.ue_max(12, "log2_max_pic_order_cnt_lsb_minus4")? + 4,
            1 => {
                delta_pic_order_always_zero = r.flag()?;
                offset_for_non_ref_pic = r.se()?;
                offset_for_top_to_bottom_field = r.se()?;
                let count = r.ue_max(255, "num_ref_frames_in_pic_order_cnt_cycle")?;
                for _ in 0..count {
                    offset_for_ref_frame.push(r.se()?);
                }
            }
            _ => {}
        }
        let max_num_ref_frames = r.ue_max(16, "max_num_ref_frames")?;
        let gaps_in_frame_num_allowed = r.flag()?;
        let width_mbs = r.ue_max(1023, "pic_width_in_mbs_minus1")? + 1;
        let height_map_units = r.ue_max(1023, "pic_height_in_map_units_minus1")? + 1;
        let frame_mbs_only = r.flag()?;
        let mbaff = !frame_mbs_only && r.flag()?;
        let height_mbs = if frame_mbs_only {
            height_map_units
        } else {
            height_map_units * 2
        };
        let direct_8x8_inference = r.flag()?;
        let mut crop = [0u32; 4];
        if r.flag()? {
            // CropUnitX is 2 for 4:2:0 and 4:2:2 and 1 for 4:0:0; CropUnitY
            // is SubHeightC (2 for 4:2:0, 1 for 4:2:2 and 4:0:0) for frames
            // and twice that when fields can be coded (equations 7-19 to
            // 7-22).
            let unit_x = if monochrome { 1 } else { 2 };
            let sub_height = if monochrome || chroma_format_idc == 2 {
                1
            } else {
                2
            };
            let unit_y = if frame_mbs_only {
                sub_height
            } else {
                2 * sub_height
            };
            for (k, value) in crop.iter_mut().enumerate() {
                let unit = if k < 2 { unit_x } else { unit_y };
                *value = r.ue_max(8192, "frame_crop_offset")? * unit;
            }
        }
        if crop[0] + crop[1] >= width_mbs * 16 || crop[2] + crop[3] >= height_mbs * 16 {
            return Err(malformed("frame cropping removes the whole picture"));
        }
        let mut sps = Self {
            profile_idc,
            constraint_set_flags,
            level_idc,
            id,
            bit_depth,
            chroma_format_idc,
            scaling,
            log2_max_frame_num,
            poc_type,
            log2_max_poc_lsb,
            delta_pic_order_always_zero,
            offset_for_non_ref_pic,
            offset_for_top_to_bottom_field,
            offset_for_ref_frame,
            max_num_ref_frames,
            gaps_in_frame_num_allowed,
            width_mbs,
            height_mbs,
            frame_mbs_only,
            mbaff,
            direct_8x8_inference,
            monochrome,
            crop,
            color: ColorDescription::default(),
            max_num_reorder_frames: None,
            max_dec_frame_buffering: None,
        };
        if r.flag()? {
            // A damaged or truncated VUI does not stop decoding: it only
            // loses the color description and the reorder hints.
            let _ = sps.parse_vui(&mut r);
        }
        Ok(sps)
    }

    fn parse_vui(&mut self, r: &mut BitReader<'_>) -> Res<()> {
        if r.flag()? && r.u(8)? == 255 {
            r.u(16)?;
            r.u(16)?;
        }
        if r.flag()? {
            r.flag()?; // overscan_appropriate_flag
        }
        if r.flag()? {
            r.u(3)?; // video_format
            self.color.full_range = r.flag()?;
            if r.flag()? {
                r.u(8)?; // color_primaries
                r.u(8)?; // transfer_characteristics
                self.color.matrix_coefficients = Some(r.u(8)? as u8);
            }
        }
        if r.flag()? {
            r.ue()?;
            r.ue()?;
        }
        if r.flag()? {
            r.u(32)?;
            r.u(32)?;
            r.flag()?;
        }
        let nal_hrd = r.flag()?;
        if nal_hrd {
            skip_hrd(r)?;
        }
        let vcl_hrd = r.flag()?;
        if vcl_hrd {
            skip_hrd(r)?;
        }
        if nal_hrd || vcl_hrd {
            r.flag()?; // low_delay_hrd_flag
        }
        r.flag()?; // pic_struct_present_flag
        if r.flag()? {
            r.flag()?; // motion_vectors_over_pic_boundaries_flag
            r.ue()?;
            r.ue()?;
            r.ue()?;
            r.ue()?;
            let reorder = r.ue_max(16, "max_num_reorder_frames")?;
            let buffering = r.ue_max(16, "max_dec_frame_buffering")?;
            self.max_num_reorder_frames = Some(reorder);
            self.max_dec_frame_buffering = Some(buffering);
        }
        Ok(())
    }

    pub(crate) fn max_frame_num(&self) -> u32 {
        1 << self.log2_max_frame_num
    }

    pub(crate) fn coded_width(&self) -> u32 {
        self.width_mbs * 16
    }

    pub(crate) fn coded_height(&self) -> u32 {
        self.height_mbs * 16
    }

    /// `MbHeightC`: the chroma rows of a macroblock, 8 for 4:2:0 and 16
    /// for 4:2:2.
    pub(crate) fn mb_height_c(&self) -> usize {
        if self.chroma_format_idc == 2 { 16 } else { 8 }
    }

    pub(crate) fn display_width(&self) -> u32 {
        self.coded_width() - self.crop[0] - self.crop[1]
    }

    pub(crate) fn display_height(&self) -> u32 {
        self.coded_height() - self.crop[2] - self.crop[3]
    }

    /// `MaxDpbFrames` of clause A.3.1, capped at 16.
    pub(crate) fn max_dpb_frames(&self) -> u32 {
        // Level 1b is signaled as level 11 with constraint_set3_flag in
        // Baseline and Main; it has level 1's limits either way.
        let max_dpb_mbs: u32 = match self.level_idc {
            9 | 10 => 396,
            11 => {
                if self.constraint_set_flags & 0x10 != 0 && self.profile_idc != 100 {
                    396
                } else {
                    900
                }
            }
            12 | 13 | 20 => 2376,
            21 => 4752,
            22 | 30 => 8100,
            31 => 18000,
            32 => 20480,
            40 | 41 => 32768,
            42 => 34816,
            50 => 110400,
            51 | 52 => 184320,
            _ => 696320,
        };
        let frame_mbs = self.width_mbs * self.height_mbs;
        let level_frames = (max_dpb_mbs / frame_mbs).clamp(1, 16);
        let frames = match self.max_dec_frame_buffering {
            Some(buffering) => buffering.max(1),
            None => level_frames,
        };
        frames.max(self.max_num_ref_frames).clamp(1, 16)
    }
}

fn skip_hrd(r: &mut BitReader<'_>) -> Res<()> {
    let count = r.ue_max(31, "cpb_cnt_minus1")? + 1;
    r.u(4)?;
    r.u(4)?;
    for _ in 0..count {
        r.ue()?;
        r.ue()?;
        r.flag()?;
    }
    r.u(20)?;
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Pps {
    pub(crate) id: u32,
    pub(crate) sps_id: u32,
    pub(crate) entropy_coding_mode: bool,
    pub(crate) bottom_field_pic_order_in_frame_present: bool,
    pub(crate) num_ref_idx_l0_default: u32,
    pub(crate) num_ref_idx_l1_default: u32,
    pub(crate) weighted_pred: bool,
    pub(crate) weighted_bipred_idc: u32,
    pub(crate) pic_init_qp: i32,
    pub(crate) chroma_qp_index_offset: i32,
    pub(crate) second_chroma_qp_index_offset: i32,
    pub(crate) deblocking_filter_control_present: bool,
    pub(crate) constrained_intra_pred: bool,
    pub(crate) redundant_pic_cnt_present: bool,
    pub(crate) transform_8x8_mode: bool,
    /// The weight scales this PPS's pictures use, resolved against its SPS.
    pub(crate) scaling: ScalingMatrix,
}

impl Pps {
    /// Parses a PPS; `sps_lookup` returns the SPS a PPS references, whose
    /// scaling lists the PPS's own fall back to.
    pub(crate) fn parse<'s>(rbsp: &[u8], sps_lookup: impl Fn(u32) -> Option<&'s Sps>) -> Res<Self> {
        let mut r = BitReader::new(rbsp);
        let id = r.ue_max(255, "pic_parameter_set_id")?;
        let sps_id = r.ue_max(31, "seq_parameter_set_id")?;
        let sps = sps_lookup(sps_id)
            .ok_or_else(|| malformed(format!("PPS {id} references missing SPS {sps_id}")))?;
        let entropy_coding_mode = r.flag()?;
        let bottom_field_pic_order_in_frame_present = r.flag()?;
        let num_slice_groups = r.ue_max(7, "num_slice_groups_minus1")? + 1;
        if num_slice_groups > 1 {
            return Err(unsupported(
                "flexible macroblock ordering (slice groups) is not supported",
            ));
        }
        let num_ref_idx_l0_default = r.ue_max(31, "num_ref_idx_l0_default_active_minus1")? + 1;
        let num_ref_idx_l1_default = r.ue_max(31, "num_ref_idx_l1_default_active_minus1")? + 1;
        let weighted_pred = r.flag()?;
        let weighted_bipred_idc = r.u(2)?;
        if weighted_bipred_idc == 3 {
            return Err(malformed("weighted_bipred_idc 3 is reserved"));
        }
        // The lower bound is -(26 + QpBdOffsetY); the slice header checks
        // SliceQPY against the bit depth of its sequence.
        let pic_init_qp = 26 + r.se_range(-38, 25, "pic_init_qp_minus26")?;
        r.se_range(-26, 25, "pic_init_qs_minus26")?;
        let chroma_qp_index_offset = r.se_range(-12, 12, "chroma_qp_index_offset")?;
        let deblocking_filter_control_present = r.flag()?;
        let constrained_intra_pred = r.flag()?;
        let redundant_pic_cnt_present = r.flag()?;
        let mut transform_8x8_mode = false;
        let mut second_chroma_qp_index_offset = chroma_qp_index_offset;
        let sps_scaling = sps.scaling.clone().unwrap_or_else(ScalingMatrix::flat);
        let mut scaling = sps_scaling.clone();
        if r.more_rbsp_data() {
            transform_8x8_mode = r.flag()?;
            if r.flag()? {
                let fallback = sps.scaling.as_ref();
                scaling = parse_scaling_matrix(&mut r, fallback, transform_8x8_mode)?;
            }
            second_chroma_qp_index_offset = r.se_range(-12, 12, "second_chroma_qp_index_offset")?;
        }
        Ok(Self {
            id,
            sps_id,
            entropy_coding_mode,
            bottom_field_pic_order_in_frame_present,
            num_ref_idx_l0_default,
            num_ref_idx_l1_default,
            weighted_pred,
            weighted_bipred_idc,
            pic_init_qp,
            chroma_qp_index_offset,
            second_chroma_qp_index_offset,
            deblocking_filter_control_present,
            constrained_intra_pred,
            redundant_pic_cnt_present,
            transform_8x8_mode,
            scaling,
        })
    }
}
