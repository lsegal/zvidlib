//! Sequence and picture parameter sets (H.264 sections 7.3.2.1 and 7.3.2.2),
//! the level they declare, and the `avcC` record that carries them.

use crate::bitstream::{BitWriter, NalType, nal_unit};

/// Constrained Baseline: `profile_idc` 66 with `constraint_set0_flag` and
/// `constraint_set1_flag` set, the profile of CAVLC streams.
const BASELINE_PROFILE_IDC: u8 = 66;
const BASELINE_CONSTRAINT_FLAGS: u8 = 0xC0;

/// Main: `profile_idc` 77 with `constraint_set1_flag` set, the profile of
/// CABAC streams and of streams with B pictures.
const MAIN_PROFILE_IDC: u8 = 77;
const MAIN_CONSTRAINT_FLAGS: u8 = 0x40;

/// High: `profile_idc` 100 with no constraint flags, the profile of streams
/// with 8x8 transforms.
const HIGH_PROFILE_IDC: u8 = 100;
const HIGH_CONSTRAINT_FLAGS: u8 = 0;

/// High 10: `profile_idc` 110 with no constraint flags, the profile of High
/// streams with 10-bit samples.
const HIGH10_PROFILE_IDC: u8 = 110;

/// High 4:2:2: `profile_idc` 122 with no constraint flags, the profile of
/// High streams with 4:2:2 chroma, at 8 or 10 bits.
const HIGH_422_PROFILE_IDC: u8 = 122;

/// `log2_max_frame_num_minus4`: `frame_num` counts modulo 16.
pub(crate) const LOG2_MAX_FRAME_NUM: u32 = 4;

/// `log2_max_pic_order_cnt_lsb_minus4` of a stream with B pictures:
/// `pic_order_cnt_lsb` counts modulo 256, twice the frames since the last
/// IDR picture.
pub(crate) const LOG2_MAX_POC_LSB: u32 = 8;

/// Per level (table A-1): `level_idc`, MaxMBPS, MaxFS, and MaxBR in kbit/s.
const LEVELS: [(u8, u64, u64, u64); 19] = [
    (10, 1_485, 99, 64),
    (11, 3_000, 396, 192),
    (12, 6_000, 396, 384),
    (13, 11_880, 396, 768),
    (20, 11_880, 396, 2_000),
    (21, 19_800, 792, 4_000),
    (22, 20_250, 1_620, 4_000),
    (30, 40_500, 1_620, 10_000),
    (31, 108_000, 3_600, 14_000),
    (32, 216_000, 5_120, 20_000),
    (40, 245_760, 8_192, 20_000),
    (41, 245_760, 8_192, 50_000),
    (42, 522_240, 8_704, 50_000),
    (50, 589_824, 22_080, 135_000),
    (51, 983_040, 36_864, 240_000),
    (52, 2_073_600, 36_864, 240_000),
    (60, 4_177_920, 139_264, 240_000),
    (61, 8_355_840, 139_264, 480_000),
    (62, 16_711_680, 139_264, 800_000),
];

/// The largest frame, in macroblocks, any level allows.
pub(crate) const MAX_FRAME_MACROBLOCKS: u64 = 139_264;

/// The lowest level whose frame size, macroblock rate and (when a target is
/// known) bit rate cover the stream, or the highest level when none does.
/// Every level's limit on either picture dimension, `sqrt(8 * MaxFS)`
/// macroblocks, is checked too. Each kbit/s of MaxBR allows the profile's
/// `cpb_br_vcl_factor` bits a second (`cpbBrVclFactor`, table A-2): 1000 for
/// Baseline and Main, 1250 for High, 3000 for High 10 and 4000 for High
/// 4:2:2.
pub(crate) fn level_idc(
    mb_width: u64,
    mb_height: u64,
    frames_per_second: f64,
    bits_per_second: Option<u32>,
    cpb_br_vcl_factor: u64,
) -> u8 {
    let bits_per_kbit = cpb_br_vcl_factor;
    let frame = mb_width * mb_height;
    let rate = frame as f64 * frames_per_second;
    for &(idc, max_mbps, max_fs, max_br) in &LEVELS {
        let edge = (8 * max_fs) as f64;
        let fits_size = frame <= max_fs
            && (mb_width * mb_width) as f64 <= edge
            && (mb_height * mb_height) as f64 <= edge;
        let fits_rate = rate <= max_mbps as f64
            && bits_per_second.is_none_or(|bits| u64::from(bits) <= max_br * bits_per_kbit);
        if fits_size && fits_rate {
            return idc;
        }
    }
    LEVELS[LEVELS.len() - 1].0
}

/// What the parameter sets describe.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StreamParameters {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) level_idc: u8,
    /// CABAC entropy coding, which makes the stream Main profile.
    pub(crate) cabac: bool,
    /// B pictures with output reordering, which make the stream Main
    /// profile too.
    pub(crate) b_pictures: bool,
    /// 8x8 transforms and Intra8x8 prediction, which make the stream High
    /// profile.
    pub(crate) transform_8x8: bool,
    /// The bit depth of luma and chroma samples: 8, or 10 for a High stream,
    /// which makes it High 10.
    pub(crate) bit_depth: u8,
    /// 4:2:2 chroma, which makes a High stream High 4:2:2.
    pub(crate) chroma_422: bool,
}

impl StreamParameters {
    pub(crate) fn mb_width(&self) -> u32 {
        self.width.div_ceil(16)
    }

    pub(crate) fn mb_height(&self) -> u32 {
        self.height.div_ceil(16)
    }

    /// `profile_idc` and the byte of constraint flags after it.
    fn profile(&self) -> (u8, u8) {
        if self.chroma_422 {
            (HIGH_422_PROFILE_IDC, HIGH_CONSTRAINT_FLAGS)
        } else if self.bit_depth > 8 {
            (HIGH10_PROFILE_IDC, HIGH_CONSTRAINT_FLAGS)
        } else if self.transform_8x8 {
            (HIGH_PROFILE_IDC, HIGH_CONSTRAINT_FLAGS)
        } else if self.cabac || self.b_pictures {
            (MAIN_PROFILE_IDC, MAIN_CONSTRAINT_FLAGS)
        } else {
            (BASELINE_PROFILE_IDC, BASELINE_CONSTRAINT_FLAGS)
        }
    }

    /// The sequence parameter set NAL unit.
    pub(crate) fn sps(&self) -> Vec<u8> {
        let (profile_idc, constraint_flags) = self.profile();
        let mut w = BitWriter::new();
        w.bits(8, u32::from(profile_idc));
        w.bits(8, u32::from(constraint_flags));
        w.bits(8, u32::from(self.level_idc));
        w.ue(0); // seq_parameter_set_id
        if self.high_family() {
            w.ue(self.chroma_format_idc());
            w.ue(u32::from(self.bit_depth - 8)); // bit_depth_luma_minus8
            w.ue(u32::from(self.bit_depth - 8)); // bit_depth_chroma_minus8
            w.flag(false); // qpprime_y_zero_transform_bypass_flag
            w.flag(false); // seq_scaling_matrix_present_flag: flat scaling
        }
        w.ue(LOG2_MAX_FRAME_NUM - 4);
        if self.b_pictures {
            w.ue(0); // pic_order_cnt_type: each slice carries its output order
            w.ue(LOG2_MAX_POC_LSB - 4);
            w.ue(2); // max_num_ref_frames: the anchors either side of B pictures
        } else {
            w.ue(2); // pic_order_cnt_type: output order is decoding order
            w.ue(1); // max_num_ref_frames
        }
        w.flag(false); // gaps_in_frame_num_value_allowed_flag
        w.ue(self.mb_width() - 1);
        w.ue(self.mb_height() - 1);
        w.flag(true); // frame_mbs_only_flag
        w.flag(true); // direct_8x8_inference_flag
        // Cropping counts chroma samples: CropUnitY is 1 for 4:2:2, whose
        // chroma is as tall as the luma.
        let crop_right = (self.mb_width() * 16 - self.width) / 2;
        let crop_unit_y = if self.chroma_422 { 1 } else { 2 };
        let crop_bottom = (self.mb_height() * 16 - self.height) / crop_unit_y;
        let cropped = crop_right > 0 || crop_bottom > 0;
        w.flag(cropped);
        if cropped {
            w.ue(0);
            w.ue(crop_right);
            w.ue(0);
            w.ue(crop_bottom);
        }
        w.flag(true); // vui_parameters_present_flag
        self.vui(&mut w);
        nal_unit(NalType::Sps, 3, &w.finish_rbsp())
    }

    /// Video usability information (Annex E): square samples, BT.601
    /// limited-range color, and how far the stream reorders frames: not at
    /// all without B pictures, and by the one anchor picture held back for
    /// the B pictures before it with them.
    fn vui(&self, w: &mut BitWriter) {
        w.flag(true); // aspect_ratio_info_present_flag
        w.bits(8, 1); // aspect_ratio_idc: 1:1
        w.flag(false); // overscan_info_present_flag
        w.flag(true); // video_signal_type_present_flag
        w.bits(3, 5); // video_format: unspecified
        w.flag(false); // video_full_range_flag
        w.flag(true); // colour_description_present_flag
        w.bits(8, 6); // colour_primaries: SMPTE 170M
        w.bits(8, 6); // transfer_characteristics: SMPTE 170M
        w.bits(8, 6); // matrix_coefficients: SMPTE 170M (BT.601)
        w.flag(false); // chroma_loc_info_present_flag
        w.flag(false); // timing_info_present_flag: the container times frames
        w.flag(false); // nal_hrd_parameters_present_flag
        w.flag(false); // vcl_hrd_parameters_present_flag
        w.flag(false); // pic_struct_present_flag
        w.flag(true); // bitstream_restriction_flag
        w.flag(true); // motion_vectors_over_pic_boundaries_flag
        w.ue(0); // max_bytes_per_pic_denom
        w.ue(0); // max_bits_per_mb_denom
        w.ue(16); // log2_max_mv_length_horizontal
        w.ue(16); // log2_max_mv_length_vertical
        w.ue(u32::from(self.b_pictures)); // max_num_reorder_frames
        w.ue(if self.b_pictures { 2 } else { 1 }); // max_dec_frame_buffering
    }

    /// The picture parameter set NAL unit.
    pub(crate) fn pps(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.ue(0); // pic_parameter_set_id
        w.ue(0); // seq_parameter_set_id
        w.flag(self.cabac); // entropy_coding_mode_flag
        w.flag(false); // bottom_field_pic_order_in_frame_present_flag
        w.ue(0); // num_slice_groups_minus1
        w.ue(0); // num_ref_idx_l0_default_active_minus1
        w.ue(0); // num_ref_idx_l1_default_active_minus1
        w.flag(false); // weighted_pred_flag
        w.bits(2, 0); // weighted_bipred_idc
        w.se(0); // pic_init_qp_minus26
        w.se(0); // pic_init_qs_minus26
        w.se(0); // chroma_qp_index_offset
        w.flag(true); // deblocking_filter_control_present_flag
        w.flag(false); // constrained_intra_pred_flag
        w.flag(false); // redundant_pic_cnt_present_flag
        if self.transform_8x8 {
            w.flag(true); // transform_8x8_mode_flag
            w.flag(false); // pic_scaling_matrix_present_flag
            w.se(0); // second_chroma_qp_index_offset
        }
        nal_unit(NalType::Pps, 3, &w.finish_rbsp())
    }

    /// Whether the profile is High, High 10 or High 4:2:2, whose sequence
    /// parameter set and `avcC` record carry the chroma format and bit
    /// depths.
    fn high_family(&self) -> bool {
        matches!(
            self.profile().0,
            HIGH_PROFILE_IDC | HIGH10_PROFILE_IDC | HIGH_422_PROFILE_IDC
        )
    }

    /// `chroma_format_idc`: 1 for 4:2:0, 2 for 4:2:2.
    fn chroma_format_idc(&self) -> u32 {
        if self.chroma_422 { 2 } else { 1 }
    }

    /// The complete `avcC` box (ISO/IEC 14496-15 section 5.3.3.1) with
    /// four-byte NAL unit lengths; a High profile record ends with its
    /// chroma format and bit depths.
    pub(crate) fn avcc_box(&self) -> Vec<u8> {
        let sps = self.sps();
        let pps = self.pps();
        let (profile_idc, constraint_flags) = self.profile();
        let mut record = vec![
            1, // configurationVersion
            profile_idc,
            constraint_flags,
            self.level_idc,
            0xFF, // lengthSizeMinusOne = 3
            0xE1, // one sequence parameter set
        ];
        record.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        record.extend_from_slice(&sps);
        record.push(1); // one picture parameter set
        record.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        record.extend_from_slice(&pps);
        if self.high_family() {
            let depth = self.bit_depth - 8;
            record.extend_from_slice(&[
                0xFC | self.chroma_format_idc() as u8, // chroma_format
                0xF8 | depth,                          // bit_depth_luma_minus8
                0xF8 | depth,                          // bit_depth_chroma_minus8
                0,                                     // numOfSequenceParameterSetExt
            ]);
        }
        let mut boxed = Vec::with_capacity(record.len() + 8);
        boxed.extend_from_slice(&((record.len() + 8) as u32).to_be_bytes());
        boxed.extend_from_slice(b"avcC");
        boxed.extend_from_slice(&record);
        boxed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_follows_frame_size_and_rate() {
        // QCIF at 15 fps fits level 1; 720p30 needs 3.1; 1080p30 needs 4.
        assert_eq!(level_idc(11, 9, 15.0, None, 1000), 10);
        assert_eq!(level_idc(80, 45, 30.0, None, 1000), 31);
        assert_eq!(level_idc(120, 68, 30.0, None, 1000), 40);
        // A bit rate above level 4's limit moves 1080p30 up to 4.1.
        assert_eq!(level_idc(120, 68, 30.0, Some(30_000_000), 1000), 41);
        // High profile allows a quarter more: 24 Mbit/s fits level 4.
        assert_eq!(level_idc(120, 68, 30.0, Some(24_000_000), 1000), 41);
        assert_eq!(level_idc(120, 68, 30.0, Some(24_000_000), 1250), 40);
        // High 10 allows three times as much: 45 Mbit/s fits level 4 too.
        assert_eq!(level_idc(120, 68, 30.0, Some(45_000_000), 1250), 41);
        assert_eq!(level_idc(120, 68, 30.0, Some(45_000_000), 3000), 40);

        // A frame too narrow and tall for level 1's square-root bound.
        assert_eq!(level_idc(1, 99, 1.0, None, 1000), 22);
    }

    #[test]
    fn avcc_record_declares_constrained_baseline() {
        let params = StreamParameters {
            width: 100,
            height: 60,
            level_idc: 12,
            cabac: false,
            b_pictures: false,
            transform_8x8: false,
            bit_depth: 8,
            chroma_422: false,
        };
        let avcc = params.avcc_box();
        assert_eq!(&avcc[4..8], b"avcC");
        assert_eq!(
            u32::from_be_bytes(avcc[..4].try_into().unwrap()) as usize,
            avcc.len()
        );
        assert_eq!(&avcc[8..12], &[1, 66, 0xC0, 12]);
        assert_eq!(avcc[16] & 0x1F, 7, "the record's first unit is the SPS");
        assert_eq!(&avcc[17..19], &[66, 0xC0], "the SPS agrees");
    }

    #[test]
    fn cabac_streams_declare_main_profile() {
        let params = StreamParameters {
            width: 64,
            height: 48,
            level_idc: 30,
            cabac: true,
            b_pictures: false,
            transform_8x8: false,
            bit_depth: 8,
            chroma_422: false,
        };
        let avcc = params.avcc_box();
        assert_eq!(&avcc[8..12], &[1, 77, 0x40, 30]);
        assert_eq!(&avcc[17..19], &[77, 0x40], "the SPS agrees");
        // The PPS's first bits: pic_parameter_set_id and
        // seq_parameter_set_id are both ue(0) "1", then
        // entropy_coding_mode_flag.
        let pps = params.pps();
        assert_eq!(pps[1] >> 5, 0b111);
        let cavlc = StreamParameters {
            cabac: false,
            ..params
        };
        assert_eq!(cavlc.pps()[1] >> 5, 0b110);
    }

    #[test]
    fn b_pictures_declare_main_profile_and_reordering() {
        let params = StreamParameters {
            width: 64,
            height: 48,
            level_idc: 30,
            cabac: false,
            b_pictures: true,
            transform_8x8: false,
            bit_depth: 8,
            chroma_422: false,
        };
        let avcc = params.avcc_box();
        assert_eq!(&avcc[8..12], &[1, 77, 0x40, 30]);
        assert_eq!(&avcc[17..19], &[77, 0x40], "the SPS agrees");
        let without = StreamParameters {
            b_pictures: false,
            ..params
        };
        assert_ne!(params.sps(), without.sps());
        assert_eq!(params.pps(), without.pps(), "the PPS does not change");
    }

    #[test]
    fn transform_8x8_streams_declare_high_profile() {
        let main = StreamParameters {
            width: 64,
            height: 48,
            level_idc: 30,
            cabac: true,
            b_pictures: true,
            transform_8x8: false,
            bit_depth: 8,
            chroma_422: false,
        };
        let high = StreamParameters {
            transform_8x8: true,
            ..main
        };
        let avcc = high.avcc_box();
        assert_eq!(&avcc[8..12], &[1, 100, 0, 30]);
        assert_eq!(&avcc[17..19], &[100, 0], "the SPS agrees");
        // The record ends with 4:2:0, 8-bit luma and chroma, and no SPS
        // extensions.
        assert_eq!(&avcc[avcc.len() - 4..], &[0xFD, 0xF8, 0xF8, 0]);
        assert_eq!(
            u32::from_be_bytes(avcc[..4].try_into().unwrap()) as usize,
            avcc.len()
        );
        // The High SPS carries the chroma format and bit depths and the PPS
        // three more elements.
        assert!(high.sps().len() > main.sps().len());
        assert_ne!(high.pps(), main.pps());
        let main_avcc = main.avcc_box();
        assert_eq!(&main_avcc[8..12], &[1, 77, 0x40, 30]);
    }

    #[test]
    fn ten_bit_high_streams_declare_high_10() {
        let high = StreamParameters {
            width: 64,
            height: 48,
            level_idc: 30,
            cabac: true,
            b_pictures: true,
            transform_8x8: true,
            bit_depth: 8,
            chroma_422: false,
        };
        let high10 = StreamParameters {
            bit_depth: 10,
            ..high
        };
        let avcc = high10.avcc_box();
        assert_eq!(&avcc[8..12], &[1, 110, 0, 30]);
        assert_eq!(&avcc[17..19], &[110, 0], "the SPS agrees");
        // The record ends with 4:2:0, 10-bit luma and chroma.
        assert_eq!(&avcc[avcc.len() - 4..], &[0xFD, 0xFA, 0xFA, 0]);
        let record = zvidlib_core::AvcConfigurationRecord::parse(&avcc[8..]).unwrap();
        assert_eq!(record.codec_string(), "avc1.6E001E");
        assert_eq!((record.bit_depth_luma, record.bit_depth_chroma), (10, 10));
        // The bit depths differ from the High SPS; the PPS is the same.
        assert_ne!(high.sps(), high10.sps());

        assert_eq!(high.pps(), high10.pps());
    }

    #[test]
    fn chroma_422_streams_declare_high_422_profile() {
        let high = StreamParameters {
            width: 64,
            height: 48,
            level_idc: 30,
            cabac: true,
            b_pictures: true,
            transform_8x8: true,
            bit_depth: 8,
            chroma_422: false,
        };
        let high_422 = StreamParameters {
            chroma_422: true,
            ..high
        };
        let avcc = high_422.avcc_box();
        assert_eq!(&avcc[8..12], &[1, 122, 0, 30]);
        assert_eq!(&avcc[17..19], &[122, 0], "the SPS agrees");
        // The record ends with 4:2:2, 8-bit luma and chroma, and no SPS
        // extensions.
        assert_eq!(&avcc[avcc.len() - 4..], &[0xFE, 0xF8, 0xF8, 0]);
        // Only chroma_format_idc changes in the SPS: ue(1) "010" becomes
        // ue(2) "011", right after seq_parameter_set_id's "1".
        let (sps, sps_422) = (high.sps(), high_422.sps());
        assert_eq!(sps[4] >> 4, 0b1010);
        assert_eq!(sps_422[4] >> 4, 0b1011);
        assert_eq!(high.pps(), high_422.pps(), "the PPS does not change");
        // At 10 bits the record declares High 4:2:2 still, with 10-bit
        // depths.
        let high_422_10 = StreamParameters {
            bit_depth: 10,
            ..high_422
        };
        let avcc = high_422_10.avcc_box();
        assert_eq!(&avcc[8..12], &[1, 122, 0, 30]);
        assert_eq!(&avcc[avcc.len() - 4..], &[0xFE, 0xFA, 0xFA, 0]);
        let record = zvidlib_core::AvcConfigurationRecord::parse(&avcc[8..]).unwrap();
        assert_eq!(record.codec_string(), "avc1.7A001E");
        assert_eq!(record.chroma_format_idc, 2);
        assert_eq!((record.bit_depth_luma, record.bit_depth_chroma), (10, 10));
        // High 4:2:2 allows four times MaxBR: 80 Mbit/s fits level 4.
        assert_eq!(level_idc(120, 68, 30.0, Some(80_000_000), 4000), 40);
        assert_eq!(level_idc(120, 68, 30.0, Some(80_000_000), 3000), 41);
    }
}
