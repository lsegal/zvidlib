//! H.264 level selection and `avc1.*` codec strings for the browser's
//! `WebCodecs` H.264 encoder (issue #717).
//!
//! Kept out of `web_encoder` so the table lookups are unit tested natively.

/// The lowest level the browser encoder is asked for. Levels below 3 cap the
/// bitrate at 4 Mbit/s or less (H.264 Table A-1), and the browser picks its own
/// default bitrate, so a small frame at a low level could be refused or
/// mislabeled. Level 3 allows 10 Mbit/s, and every H.264 decoder in use takes
/// it.
const MINIMUM_LEVEL_IDC: u8 = 30;

/// H.264 Table A-1: `level_idc`, `MaxMBPS` (macroblocks a second) and `MaxFS`
/// (macroblocks a frame), in increasing order. Level 1b is skipped: it is never
/// the smallest level that fits.
const LEVELS: [(u8, u64, u64); 19] = [
    (10, 1_485, 99),
    (11, 3_000, 396),
    (12, 6_000, 396),
    (13, 11_880, 396),
    (20, 11_880, 396),
    (21, 19_800, 792),
    (22, 20_250, 1_620),
    (30, 40_500, 1_620),
    (31, 108_000, 3_600),
    (32, 216_000, 5_120),
    (40, 245_760, 8_192),
    (41, 245_760, 8_192),
    (42, 522_240, 8_704),
    (50, 589_824, 22_080),
    (51, 983_040, 36_864),
    (52, 2_073_600, 36_864),
    (60, 4_177_920, 139_264),
    (61, 8_355_840, 139_264),
    (62, 16_711_680, 139_264),
];

/// The smallest `level_idc` (at least [`MINIMUM_LEVEL_IDC`]) whose frame-size
/// and macroblock-rate limits admit `width`x`height` at
/// `timescale / frame_duration` frames a second, or `None` when not even level
/// 6.2 does.
///
/// Besides `MaxFS`, Annex A.3.1 bounds each frame side at `sqrt(8 * MaxFS)`
/// macroblocks, so a very wide or very tall frame needs a higher level than its
/// area alone would.
pub(crate) fn pick_level(
    width: u32,
    height: u32,
    timescale: u32,
    frame_duration: u32,
) -> Option<u8> {
    if width == 0 || height == 0 || timescale == 0 || frame_duration == 0 {
        return None;
    }
    let width_mbs = u64::from(width.div_ceil(16));
    let height_mbs = u64::from(height.div_ceil(16));
    let frame_mbs = width_mbs * height_mbs;
    let longest_side = width_mbs.max(height_mbs);
    LEVELS
        .iter()
        .filter(|(level, ..)| *level >= MINIMUM_LEVEL_IDC)
        .find(|(_, max_mbps, max_fs)| {
            // MaxMBPS >= frame_mbs * timescale / frame_duration, kept integral.
            frame_mbs <= *max_fs
                && longest_side * longest_side <= 8 * max_fs
                && frame_mbs * u64::from(timescale) <= max_mbps * u64::from(frame_duration)
        })
        .map(|(level, ..)| *level)
}

/// The `avc1.PPCCLL` codec strings to offer the browser encoder at
/// `level_idc`, most capable profile first: High, Main, then Constrained
/// Baseline (`constraint_set0_flag` and `constraint_set1_flag` set), which is
/// the profile every `WebCodecs` H.264 encoder takes. The encoder's own `avcC`
/// records which one it actually produced.
pub(crate) fn codec_strings(level_idc: u8) -> [String; 3] {
    [
        format!("avc1.6400{level_idc:02x}"),
        format!("avc1.4d00{level_idc:02x}"),
        format!("avc1.42c0{level_idc:02x}"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_follow_frame_size_and_rate() {
        // Small frames still ask for level 3.
        assert_eq!(pick_level(16, 16, 30, 1), Some(30));
        assert_eq!(pick_level(640, 360, 30, 1), Some(30));
        // 720x576 at 25 fps is 1620 macroblocks, exactly level 3's MaxFS, and
        // 40 500 macroblocks a second, exactly its MaxMBPS.
        assert_eq!(pick_level(720, 576, 25, 1), Some(30));
        assert_eq!(pick_level(720, 576, 30, 1), Some(31));
        assert_eq!(pick_level(1280, 720, 30, 1), Some(31));
        assert_eq!(pick_level(1280, 720, 60, 1), Some(32));
        assert_eq!(pick_level(1920, 1080, 30, 1), Some(40));
        assert_eq!(pick_level(1920, 1080, 60, 1), Some(42));
        // NTSC rates are timescale / frame_duration.
        assert_eq!(pick_level(1920, 1080, 30_000, 1_001), Some(40));
        assert_eq!(pick_level(3840, 2160, 30, 1), Some(51));
        assert_eq!(pick_level(3840, 2160, 60, 1), Some(52));
        assert_eq!(pick_level(7680, 4320, 60, 1), Some(61));
    }

    #[test]
    fn a_long_thin_frame_needs_a_level_whose_side_limit_admits_it() {
        // 4096x16 is 256 macroblocks, within level 3's MaxFS of 1620, but its
        // 256-macroblock side exceeds sqrt(8 * 1620) ~ 113. sqrt(8 * 8192) is
        // exactly 256, so level 4 is the first that admits it.
        assert_eq!(pick_level(4096, 16, 30, 1), Some(40));
    }

    #[test]
    fn frames_beyond_level_six_two_and_degenerate_inputs_have_no_level() {
        assert_eq!(pick_level(8192, 8192, 120, 1), None);
        assert_eq!(pick_level(0, 16, 30, 1), None);
        assert_eq!(pick_level(16, 16, 0, 1), None);
        assert_eq!(pick_level(16, 16, 30, 0), None);
    }

    #[test]
    fn codec_strings_name_high_main_then_constrained_baseline() {
        assert_eq!(
            codec_strings(31),
            ["avc1.64001f", "avc1.4d001f", "avc1.42c01f"]
        );
        assert_eq!(
            codec_strings(40),
            ["avc1.640028", "avc1.4d0028", "avc1.42c028"]
        );
    }
}
