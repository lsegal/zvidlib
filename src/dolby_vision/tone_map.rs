//! The display-management metadata of an RPU, as [`crate::tone_map`] takes it.

use super::dm::DmData;
use crate::tone_map::{DisplayMetadata, Level1, Level6, Trim};

/// The content mapping version 4.0 target display index of the predefined
/// 100-nit BT.709 (SDR) target.
const SDR_TARGET_DISPLAY_INDEX: u8 = 1;
/// The 12-bit PQ code of 100 nits.
const SDR_TARGET_MAX_PQ: u16 = 2081;

impl DmData {
    /// This payload's levels 1, 2, 6 and 8 for [`crate::tone_map`].
    ///
    /// A level 8 trim names its target by display index. Index 1 is the
    /// predefined 100-nit SDR target; any other index is resolved through
    /// the RPU's level 10 block for that index, and a level 8 trim whose
    /// target neither resolves is left out.
    #[must_use]
    pub fn tone_map_metadata(&self) -> DisplayMetadata {
        let level8 = self
            .level8()
            .into_iter()
            .filter_map(|trim| {
                Some(Trim {
                    target_max_pq: self.target_display_max_pq(trim.target_display_index)?,
                    slope: trim.trim_slope,
                    offset: trim.trim_offset,
                    power: trim.trim_power,
                    chroma_weight: trim.trim_chroma_weight,
                    saturation_gain: trim.trim_saturation_gain,
                })
            })
            .collect();
        DisplayMetadata {
            source_min_pq: self.source_min_pq,
            source_max_pq: self.source_max_pq,
            level1: self.level1().map(|level| Level1 {
                min_pq: level.min_pq,
                max_pq: level.max_pq,
                avg_pq: level.avg_pq,
            }),
            level2: self
                .level2()
                .into_iter()
                .map(|trim| Trim {
                    target_max_pq: trim.target_max_pq,
                    slope: trim.trim_slope,
                    offset: trim.trim_offset,
                    power: trim.trim_power,
                    chroma_weight: trim.trim_chroma_weight,
                    saturation_gain: trim.trim_saturation_gain,
                })
                .collect(),
            level6: self.level6().map(|level| Level6 {
                max_display_mastering_luminance: level.max_display_mastering_luminance,
                min_display_mastering_luminance: level.min_display_mastering_luminance,
                max_content_light_level: level.max_content_light_level,
                max_frame_average_light_level: level.max_frame_average_light_level,
            }),
            level8,
        }
    }

    /// The peak of content mapping version 4.0 target display `index`, as a
    /// 12-bit PQ code: from a level 10 block (`target_display_index` u(8),
    /// `target_max_pq` u(12), `target_min_pq` u(12), ...), or the predefined
    /// SDR target.
    fn target_display_max_pq(&self, index: u8) -> Option<u16> {
        self.ext_blocks()
            .filter(|block| block.level() == 10)
            .find_map(|block| match block.payload() {
                [target, high, low, ..] if *target == index => {
                    Some(u16::from(*high) << 4 | u16::from(*low >> 4))
                }
                _ => None,
            })
            .or((index == SDR_TARGET_DISPLAY_INDEX).then_some(SDR_TARGET_MAX_PQ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::dm::{
        DmLevel, ExtBlock, Level1 as RpuLevel1, Level2, Level6 as RpuLevel6, Level8,
    };
    use super::*;
    use crate::tone_map::TrimLevel;

    fn dm(cmv29: Vec<DmLevel>, cmv40: Option<Vec<ExtBlock>>) -> DmData {
        DmData {
            affected_dm_metadata_id: 0,
            current_dm_metadata_id: 0,
            scene_refresh_flag: 0,
            ycc_to_rgb_coef: [0; 9],
            ycc_to_rgb_offset: [0; 3],
            rgb_to_lms_coef: [0; 9],
            signal_eotf: 0,
            signal_eotf_param0: 0,
            signal_eotf_param1: 0,
            signal_eotf_param2: 0,
            signal_bit_depth: 12,
            signal_color_space: 0,
            signal_chroma_format: 0,
            signal_full_range_flag: 1,
            source_min_pq: 62,
            source_max_pq: 3696,
            source_diagonal: 42,
            cmv29_blocks: cmv29
                .iter()
                .map(|level| ExtBlock::from_metadata(level).unwrap())
                .collect(),
            cmv40_blocks: cmv40,
        }
    }

    fn level8(index: u8, slope: u16) -> ExtBlock {
        ExtBlock::from_metadata(&DmLevel::Level8(Level8 {
            target_display_index: index,
            trim_slope: slope,
            trim_offset: 2048,
            trim_power: 2048,
            trim_chroma_weight: 2048,
            trim_saturation_gain: 2048,
            ms_weight: 2048,
            ..Level8::default()
        }))
        .unwrap()
    }

    #[test]
    fn carries_levels_1_2_and_6() {
        let data = dm(
            vec![
                DmLevel::Level1(RpuLevel1 {
                    min_pq: 7,
                    max_pq: 3079,
                    avg_pq: 1500,
                }),
                DmLevel::Level2(Level2 {
                    target_max_pq: 2081,
                    trim_slope: 2400,
                    trim_offset: 2000,
                    trim_power: 2100,
                    trim_chroma_weight: 2048,
                    trim_saturation_gain: 2200,
                    ms_weight: 0,
                }),
                DmLevel::Level6(RpuLevel6 {
                    max_display_mastering_luminance: 4000,
                    min_display_mastering_luminance: 50,
                    max_content_light_level: 1000,
                    max_frame_average_light_level: 300,
                }),
            ],
            None,
        );
        let metadata = data.tone_map_metadata();
        assert_eq!((metadata.source_min_pq, metadata.source_max_pq), (62, 3696));
        assert_eq!(
            metadata.level1,
            Some(Level1 {
                min_pq: 7,
                max_pq: 3079,
                avg_pq: 1500
            })
        );
        assert_eq!(
            metadata.level2,
            [Trim {
                target_max_pq: 2081,
                slope: 2400,
                offset: 2000,
                power: 2100,
                chroma_weight: 2048,
                saturation_gain: 2200,
            }]
        );
        assert_eq!(metadata.level6.unwrap().max_content_light_level, 1000);
        assert!(metadata.level8.is_empty());
    }

    #[test]
    fn resolves_level8_targets_through_level10_and_the_sdr_index() {
        // A level 10 block for index 48: 1000 nits (PQ 3079 = 0xC07), black
        // 0.005 nits (PQ 62 = 0x03E), P3 primaries.
        let level10 = ExtBlock::new(10, vec![48, 0xC0, 0x70, 0x3E, 0x02]);
        let data = dm(
            vec![],
            Some(vec![
                level8(1, 1638),
                level8(48, 2458),
                level8(27, 3000),
                level10,
            ]),
        );
        let metadata = data.tone_map_metadata();
        let targets: Vec<(u16, u16)> = metadata
            .level8
            .iter()
            .map(|trim| (trim.target_max_pq, trim.slope))
            .collect();
        assert_eq!(targets, [(2081, 1638), (3079, 2458)]);
        let (trim, level) = metadata.trim_for(2081).unwrap();
        assert_eq!((trim.slope, level), (1638, TrimLevel::Level8));
    }
}
