//! HEVC Main 10 level selection, `hvc1.2.4.*` codec strings, and the
//! software-fallback rule for the browser's `WebCodecs` HEVC encoder
//! (issue #897).
//!
//! Kept out of `web_encoder` so the table lookups and the fallback decision
//! are unit tested natively.

use crate::{Codec, CodecProfile};

/// The lowest level the browser encoder is asked for: level 3.1, which the
/// HEVC Main bridge has always started from. Lower levels cap the bitrate at
/// 6 Mbit/s or less (Table A.9), and the browser picks its own default
/// bitrate, so a small frame at a low level could be refused or mislabeled.
const MINIMUM_LEVEL_IDC: u8 = 93;

/// H.265 Tables A.8 and A.9 (Main tier): `general_level_idc` (30 times the
/// level number), `MaxLumaPs` (luma samples a picture) and `MaxLumaSr` (luma
/// samples a second), in increasing order.
const LEVELS: [(u8, u64, u64); 13] = [
    (30, 36_864, 552_960),
    (60, 122_880, 3_686_400),
    (63, 245_760, 7_372_800),
    (90, 552_960, 16_588_800),
    (93, 983_040, 33_177_600),
    (120, 2_228_224, 66_846_720),
    (123, 2_228_224, 133_693_440),
    (150, 8_912_896, 267_386_880),
    (153, 8_912_896, 534_773_760),
    (156, 8_912_896, 1_069_547_520),
    (180, 35_651_584, 1_069_547_520),
    (183, 35_651_584, 2_139_095_040),
    (186, 35_651_584, 4_278_190_080),
];

/// The smallest `general_level_idc` (at least [`MINIMUM_LEVEL_IDC`]) whose
/// picture-size and luma-sample-rate limits admit `width`x`height` at
/// `timescale / frame_duration` frames a second, or `None` when not even level
/// 6.2 does.
///
/// Besides `MaxLumaPs`, Annex A.4.1 bounds each picture side at
/// `sqrt(8 * MaxLumaPs)` luma samples, so a very wide or very tall picture
/// needs a higher level than its area alone would.
pub(crate) fn pick_level(
    width: u32,
    height: u32,
    timescale: u32,
    frame_duration: u32,
) -> Option<u8> {
    if width == 0 || height == 0 || timescale == 0 || frame_duration == 0 {
        return None;
    }
    let picture = u64::from(width) * u64::from(height);
    let longest_side = u64::from(width.max(height));
    LEVELS
        .iter()
        .filter(|(level, _, _)| *level >= MINIMUM_LEVEL_IDC)
        .find(|(_, max_luma_ps, max_luma_sr)| {
            picture <= *max_luma_ps
                && longest_side * longest_side <= 8 * max_luma_ps
                // picture * fps <= MaxLumaSr, kept in integers.
                && u128::from(picture) * u128::from(timescale)
                    <= u128::from(*max_luma_sr) * u128::from(frame_duration)
        })
        .map(|(level, _, _)| *level)
}

/// The `WebCodecs` codec string for HEVC Main 10 at `level_idc`: profile space
/// 0, `general_profile_idc` 2, the Main 10 compatibility flag (bit 2, written
/// as the bit-reversed hex `4`), Main tier, and no constraint flags beyond the
/// progressive-source flag the browsers' own strings carry.
pub(crate) fn main10_codec_string(level_idc: u8) -> String {
    format!("hvc1.2.4.L{level_idc}.B0")
}

/// Whether a browser video track asking for `codec`/`profile` that `WebCodecs`
/// cannot encode falls back to zvidlib's own encoder instead of failing.
///
/// Only HEVC Main 10 does, and only in a build with the `hevc-encoder`
/// feature: Chrome on Linux, for one, has no HEVC encoder at all, and the
/// pure-Rust encoder covers every Main 10 operating point. The other codecs
/// keep reporting the browser's refusal, as they always have.
pub(crate) fn falls_back_to_software(codec: Codec, profile: CodecProfile) -> bool {
    cfg!(feature = "hevc-encoder") && codec == Codec::Hevc && profile == CodecProfile::HevcMain10
}

/// Whether a complete `hvcC` box (size, fourcc and payload) declares HEVC
/// Main 10: `general_profile_idc` 2, or the Main 10 compatibility flag a
/// higher profile also sets, with 10-bit luma and chroma.
///
/// A browser asked for `hvc1.2.4.*` could still hand back an 8-bit Main
/// stream; the bridge checks the record its first key chunk carries rather
/// than mux a track labeled with a profile it does not have.
pub(crate) fn hvcc_reports_main10(hvcc_box: &[u8]) -> bool {
    let Some(payload) = hvcc_box.get(8..) else {
        return false;
    };
    if hvcc_box.get(4..8) != Some(b"hvcC") {
        return false;
    }
    let Ok(record) = zvidlib_hevc_syntax::parse_hvcc(payload) else {
        return false;
    };
    // `general_profile_compatibility_flag[j]` is bit `31 - j`.
    let main10_compatible = record.general_profile_compatibility_flags & (1 << (31 - 2)) != 0;
    (record.general_profile_idc == 2 || main10_compatible)
        && record.bit_depth_luma_minus8 == 2
        && record.bit_depth_chroma_minus8 == 2
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A complete `hvcC` box with no parameter-set arrays.
    fn hvcc_box(profile_idc: u8, compatibility: u32, bit_depth_minus8: u8) -> Vec<u8> {
        let mut payload = vec![1, profile_idc & 0x1f];
        payload.extend_from_slice(&compatibility.to_be_bytes());
        payload.extend_from_slice(&[0x90, 0, 0, 0, 0, 0]); // progressive, frame-only
        payload.push(93);
        payload.extend_from_slice(&[0xf0, 0x00, 0xfc, 0xfd]);
        payload.push(0xf8 | bit_depth_minus8);
        payload.push(0xf8 | bit_depth_minus8);
        payload.extend_from_slice(&[0, 0, 0x0f, 0]);
        let mut hvcc = (u32::try_from(payload.len()).unwrap() + 8)
            .to_be_bytes()
            .to_vec();
        hvcc.extend_from_slice(b"hvcC");
        hvcc.extend_from_slice(&payload);
        hvcc
    }

    #[test]
    fn a_main10_hvcc_reports_main10() {
        assert!(hvcc_reports_main10(&hvcc_box(2, 0x2000_0000, 2)));
        // A Main 10 stream that only says so through its compatibility flag.
        assert!(hvcc_reports_main10(&hvcc_box(4, 0x2000_0000, 2)));
    }

    #[test]
    fn main_or_8_bit_or_malformed_hvcc_does_not_report_main10() {
        assert!(!hvcc_reports_main10(&hvcc_box(1, 0x6000_0000, 0)));
        // Main 10 labeled, but 8-bit samples.
        assert!(!hvcc_reports_main10(&hvcc_box(2, 0x2000_0000, 0)));
        let mut wrong_fourcc = hvcc_box(2, 0x2000_0000, 2);
        wrong_fourcc[4..8].copy_from_slice(b"avcC");
        assert!(!hvcc_reports_main10(&wrong_fourcc));
        assert!(!hvcc_reports_main10(&hvcc_box(2, 0x2000_0000, 2)[..12]));
        assert!(!hvcc_reports_main10(&[]));
    }

    #[test]
    fn small_and_hd_pictures_start_at_level_3_1() {
        assert_eq!(pick_level(16, 16, 30, 1), Some(93));
        assert_eq!(pick_level(640, 360, 30, 1), Some(93));
        assert_eq!(pick_level(1280, 720, 30, 1), Some(93));
    }

    #[test]
    fn picture_size_and_rate_raise_the_level() {
        // 1080p fits level 4 at 30 fps and needs 4.1 at 60.
        assert_eq!(pick_level(1920, 1080, 30, 1), Some(120));
        assert_eq!(pick_level(1920, 1080, 60, 1), Some(123));
        // 720p at 60 fps is over level 3.1's 33.2 Msamples/s.
        assert_eq!(pick_level(1280, 720, 60, 1), Some(120));
        // 4K needs level 5 at 30 fps, 5.1 at 60 and 5.2 at 120.
        assert_eq!(pick_level(3840, 2160, 30, 1), Some(150));
        assert_eq!(pick_level(3840, 2160, 60, 1), Some(153));
        assert_eq!(pick_level(3840, 2160, 120, 1), Some(156));
        // 8K at 30 fps is level 6.
        assert_eq!(pick_level(7680, 4320, 30, 1), Some(180));
    }

    #[test]
    fn rational_frame_rates_are_exact() {
        // 1080p at 60000/1001 is under level 4.1's limit, as at 60.
        assert_eq!(pick_level(1920, 1080, 60_000, 1_001), Some(123));
        // 720p at 30000/1001 stays at 3.1.
        assert_eq!(pick_level(1280, 720, 30_000, 1_001), Some(93));
    }

    #[test]
    fn a_long_thin_picture_needs_a_higher_level_than_its_area() {
        // 4096x16 is only 65 536 samples, but its long side exceeds level
        // 3.1's sqrt(8 * 983 040) = 2 804 and needs level 4.
        assert_eq!(pick_level(4096, 16, 30, 1), Some(120));
    }

    #[test]
    fn pictures_beyond_level_6_2_or_with_zero_sizes_have_no_level() {
        assert_eq!(pick_level(16_384, 16_384, 30, 1), None);
        assert_eq!(pick_level(7680, 4320, 300, 1), None);
        assert_eq!(pick_level(0, 16, 30, 1), None);
        assert_eq!(pick_level(16, 0, 30, 1), None);
        assert_eq!(pick_level(16, 16, 0, 1), None);
        assert_eq!(pick_level(16, 16, 30, 0), None);
    }

    #[test]
    fn main10_codec_strings_name_profile_2_and_the_level() {
        assert_eq!(main10_codec_string(93), "hvc1.2.4.L93.B0");
        assert_eq!(main10_codec_string(153), "hvc1.2.4.L153.B0");
        let level = pick_level(1920, 1080, 30, 1).unwrap();
        assert_eq!(main10_codec_string(level), "hvc1.2.4.L120.B0");
    }

    #[test]
    fn only_hevc_main10_falls_back_to_software() {
        assert_eq!(
            falls_back_to_software(Codec::Hevc, CodecProfile::HevcMain10),
            cfg!(feature = "hevc-encoder")
        );
        assert!(!falls_back_to_software(Codec::Hevc, CodecProfile::HevcMain));
        assert!(!falls_back_to_software(Codec::Av1, CodecProfile::Av1Main));
        assert!(!falls_back_to_software(Codec::H264, CodecProfile::H264High));
        assert!(!falls_back_to_software(
            Codec::Vp9,
            CodecProfile::Vp9Profile0
        ));
    }
}
