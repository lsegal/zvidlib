//! Slice headers (clause 7.3.3) with their reference list modifications,
//! prediction weight tables and reference picture marking.

use crate::bitreader::BitReader;
use crate::error::{Res, malformed, unsupported};
use crate::params::{Pps, Sps};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SliceType {
    P,
    B,
    I,
}

/// One `memory_management_control_operation` (clause 7.4.3.3).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mmco {
    /// 1: mark a short-term picture unused, `difference_of_pic_nums_minus1`.
    ForgetShort(u32),
    /// 2: mark a long-term picture unused, `long_term_pic_num`.
    ForgetLong(u32),
    /// 3: convert a short-term picture to long-term:
    /// (`difference_of_pic_nums_minus1`, `long_term_frame_idx`).
    ShortToLong(u32, u32),
    /// 4: `max_long_term_frame_idx_plus1`.
    MaxLongTermIdx(u32),
    /// 5: mark everything unused.
    ForgetAll,
    /// 6: mark the current picture long-term with `long_term_frame_idx`.
    CurrentToLong(u32),
}

/// Explicit weighted-prediction parameters for one reference: luma (weight,
/// offset) and chroma [(weight, offset); 2].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Weight {
    pub(crate) luma: (i32, i32),
    pub(crate) chroma: [(i32, i32); 2],
    /// Whether the luma or chroma weights were sent (otherwise default).
    pub(crate) luma_flag: bool,
    pub(crate) chroma_flag: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct WeightTable {
    pub(crate) luma_log2_denom: u32,
    pub(crate) chroma_log2_denom: u32,
    pub(crate) lists: [Vec<Weight>; 2],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SliceHeader {
    pub(crate) nal_unit_type: u8,
    pub(crate) nal_ref_idc: u8,
    pub(crate) first_mb: u32,
    pub(crate) slice_type: SliceType,
    pub(crate) pps_id: u32,
    pub(crate) frame_num: u32,
    /// `field_pic_flag`: the slice belongs to a field picture.
    pub(crate) field_pic: bool,
    /// `bottom_field_flag`: that field is the bottom one.
    pub(crate) bottom_field: bool,
    /// `MbaffFrameFlag`: a frame of adaptive frame/field macroblock pairs.
    pub(crate) mbaff: bool,
    pub(crate) idr_pic_id: u32,
    pub(crate) poc_lsb: u32,
    pub(crate) delta_poc_bottom: i32,
    pub(crate) delta_poc: [i32; 2],
    pub(crate) redundant_pic_cnt: u32,
    pub(crate) direct_spatial_mv_pred: bool,
    pub(crate) num_ref_idx_active: [u32; 2],
    /// `(modification_of_pic_nums_idc, value)` for each list.
    pub(crate) ref_list_modification: [Vec<(u32, u32)>; 2],
    pub(crate) weights: Option<WeightTable>,
    pub(crate) no_output_of_prior_pics: bool,
    pub(crate) long_term_reference: bool,
    /// `Some` when `adaptive_ref_pic_marking_mode_flag` is set.
    pub(crate) mmcos: Option<Vec<Mmco>>,
    pub(crate) cabac_init_idc: u32,
    pub(crate) slice_qp: i32,
    pub(crate) disable_deblocking_filter_idc: u32,
    pub(crate) alpha_offset: i32,
    pub(crate) beta_offset: i32,
    /// The bit position of `slice_data()` in the RBSP.
    pub(crate) data_bit_offset: usize,
}

impl SliceHeader {
    pub(crate) fn is_idr(&self) -> bool {
        self.nal_unit_type == 5
    }

    pub(crate) fn has_mmco5(&self) -> bool {
        self.mmcos
            .as_ref()
            .is_some_and(|ops| ops.contains(&Mmco::ForgetAll))
    }

    /// Reads the fields that come before the PPS is known.
    pub(crate) fn peek_pps_id(rbsp: &[u8]) -> Res<u32> {
        let mut r = BitReader::new(rbsp);
        r.ue()?;
        r.ue()?;
        r.ue_max(255, "pic_parameter_set_id")
    }

    pub(crate) fn parse(
        rbsp: &[u8],
        nal_unit_type: u8,
        nal_ref_idc: u8,
        sps: &Sps,
        pps: &Pps,
    ) -> Res<Self> {
        let mut r = BitReader::new(rbsp);
        let first_mb = r.ue()?;
        let raw_type = r.ue_max(9, "slice_type")?;
        let slice_type = match raw_type % 5 {
            0 => SliceType::P,
            1 => SliceType::B,
            2 => SliceType::I,
            _ => {
                return Err(unsupported(
                    "SP and SI slices (Extended profile) are not supported",
                ));
            }
        };
        let pps_id = r.ue_max(255, "pic_parameter_set_id")?;
        let frame_num = r.u(sps.log2_max_frame_num)?;
        let mut field_pic = false;
        let mut bottom_field = false;
        if !sps.frame_mbs_only {
            field_pic = r.flag()?;
            if field_pic {
                bottom_field = r.flag()?;
            }
        }
        let mbaff = sps.mbaff && !field_pic;
        let idr = nal_unit_type == 5;
        let idr_pic_id = if idr {
            r.ue_max(65535, "idr_pic_id")?
        } else {
            0
        };
        let mut poc_lsb = 0;
        let mut delta_poc_bottom = 0;
        let mut delta_poc = [0; 2];
        if sps.poc_type == 0 {
            poc_lsb = r.u(sps.log2_max_poc_lsb)?;
            if pps.bottom_field_pic_order_in_frame_present && !field_pic {
                delta_poc_bottom = r.se()?;
            }
        }
        if sps.poc_type == 1 && !sps.delta_pic_order_always_zero {
            delta_poc[0] = r.se()?;
            if pps.bottom_field_pic_order_in_frame_present && !field_pic {
                delta_poc[1] = r.se()?;
            }
        }
        let redundant_pic_cnt = if pps.redundant_pic_cnt_present {
            r.ue_max(127, "redundant_pic_cnt")?
        } else {
            0
        };
        let mut direct_spatial_mv_pred = false;
        if slice_type == SliceType::B {
            direct_spatial_mv_pred = r.flag()?;
        }
        let mut num_ref_idx_active = [pps.num_ref_idx_l0_default, pps.num_ref_idx_l1_default];
        if slice_type != SliceType::I && r.flag()? {
            num_ref_idx_active[0] = r.ue_max(31, "num_ref_idx_l0_active_minus1")? + 1;
            if slice_type == SliceType::B {
                num_ref_idx_active[1] = r.ue_max(31, "num_ref_idx_l1_active_minus1")? + 1;
            }
        }
        match slice_type {
            SliceType::I => num_ref_idx_active = [0, 0],
            SliceType::P => num_ref_idx_active[1] = 0,
            SliceType::B => {}
        }
        // A frame's lists hold at most 16 references, a field's 32.
        let max_refs = if field_pic { 32 } else { 16 };
        if num_ref_idx_active.iter().any(|&n| n > max_refs) {
            return Err(malformed(format!(
                "more than {max_refs} active references in a picture"
            )));
        }
        let mut ref_list_modification = [Vec::new(), Vec::new()];
        for list in 0..2 {
            if num_ref_idx_active[list] == 0 || !r.flag()? {
                continue;
            }
            loop {
                let idc = r.ue_max(5, "modification_of_pic_nums_idc")?;
                if idc == 3 {
                    break;
                }
                if idc > 2 {
                    return Err(unsupported(
                        "MVC reference list modifications are not supported",
                    ));
                }
                let value = r.ue()?;
                ref_list_modification[list].push((idc, value));
                if ref_list_modification[list].len() > 64 {
                    return Err(malformed("too many reference list modifications"));
                }
            }
        }
        let weights = if (pps.weighted_pred && slice_type == SliceType::P)
            || (pps.weighted_bipred_idc == 1 && slice_type == SliceType::B)
        {
            Some(parse_weights(
                &mut r,
                slice_type,
                num_ref_idx_active,
                sps.monochrome,
            )?)
        } else {
            None
        };
        let mut no_output_of_prior_pics = false;
        let mut long_term_reference = false;
        let mut mmcos = None;
        if nal_ref_idc != 0 {
            if idr {
                no_output_of_prior_pics = r.flag()?;
                long_term_reference = r.flag()?;
            } else if r.flag()? {
                let mut ops = Vec::new();
                loop {
                    let op = match r.ue_max(6, "memory_management_control_operation")? {
                        0 => break,
                        1 => Mmco::ForgetShort(r.ue()?),
                        2 => Mmco::ForgetLong(r.ue()?),
                        3 => {
                            let difference = r.ue()?;
                            Mmco::ShortToLong(difference, r.ue()?)
                        }
                        4 => Mmco::MaxLongTermIdx(r.ue()?),
                        5 => Mmco::ForgetAll,
                        _ => Mmco::CurrentToLong(r.ue()?),
                    };
                    ops.push(op);
                    if ops.len() > 66 {
                        return Err(malformed("too many memory management operations"));
                    }
                }
                mmcos = Some(ops);
            }
        }
        let mut cabac_init_idc = 0;
        if pps.entropy_coding_mode && slice_type != SliceType::I {
            cabac_init_idc = r.ue_max(2, "cabac_init_idc")?;
        }
        let slice_qp = pps.pic_init_qp + r.se()?;
        if !(-sps.qp_bd_offset()..=51).contains(&slice_qp) {
            return Err(malformed(format!("SliceQPY {slice_qp} is out of range")));
        }
        let mut disable_deblocking_filter_idc = 0;
        let mut alpha_offset = 0;
        let mut beta_offset = 0;
        if pps.deblocking_filter_control_present {
            disable_deblocking_filter_idc = r.ue_max(2, "disable_deblocking_filter_idc")?;
            if disable_deblocking_filter_idc != 1 {
                alpha_offset = r.se_range(-6, 6, "slice_alpha_c0_offset_div2")? * 2;
                beta_offset = r.se_range(-6, 6, "slice_beta_offset_div2")? * 2;
            }
        }
        Ok(Self {
            nal_unit_type,
            nal_ref_idc,
            first_mb,
            slice_type,
            pps_id,
            frame_num,
            field_pic,
            bottom_field,
            mbaff,
            idr_pic_id,
            poc_lsb,
            delta_poc_bottom,
            delta_poc,
            redundant_pic_cnt,
            direct_spatial_mv_pred,
            num_ref_idx_active,
            ref_list_modification,
            weights,
            no_output_of_prior_pics,
            long_term_reference,
            mmcos,
            cabac_init_idc,
            slice_qp,
            disable_deblocking_filter_idc,
            alpha_offset,
            beta_offset,
            data_bit_offset: r.bit_pos(),
        })
    }
}

fn parse_weights(
    r: &mut BitReader<'_>,
    slice_type: SliceType,
    num_ref_idx_active: [u32; 2],
    monochrome: bool,
) -> Res<WeightTable> {
    let luma_log2_denom = r.ue_max(7, "luma_log2_weight_denom")?;
    // A 4:0:0 stream (ChromaArrayType 0) codes no chroma weights.
    let chroma_log2_denom = if monochrome {
        0
    } else {
        r.ue_max(7, "chroma_log2_weight_denom")?
    };
    let mut table = WeightTable {
        luma_log2_denom,
        chroma_log2_denom,
        lists: [Vec::new(), Vec::new()],
    };
    let lists = if slice_type == SliceType::B { 2 } else { 1 };
    for list in 0..lists {
        for _ in 0..num_ref_idx_active[list] {
            let mut weight = Weight {
                luma: (1 << luma_log2_denom, 0),
                chroma: [(1 << chroma_log2_denom, 0); 2],
                luma_flag: false,
                chroma_flag: false,
            };
            if r.flag()? {
                weight.luma_flag = true;
                weight.luma = (
                    r.se_range(-128, 127, "luma_weight")?,
                    r.se_range(-128, 127, "luma_offset")?,
                );
            }
            if !monochrome && r.flag()? {
                weight.chroma_flag = true;
                for chroma in &mut weight.chroma {
                    *chroma = (
                        r.se_range(-128, 127, "chroma_weight")?,
                        r.se_range(-128, 127, "chroma_offset")?,
                    );
                }
            }
            table.lists[list].push(weight);
        }
    }
    Ok(table)
}
