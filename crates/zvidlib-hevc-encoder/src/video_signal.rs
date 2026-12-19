//! The §E.2.1 VUI video signal type the software encoder signals when its
//! configuration carries a [`ColorDescription`].
//!
//! The encoder's samples hold only VCL NAL units; its parameter sets travel
//! out of band in the `hvcC` record. So the color description only has to
//! reach the SPS that record carries: [`with_video_signal`] rewrites that
//! SPS, whose fixed writer always ends with `vui_parameters_present_flag`
//! and `sps_extension_present_flag` both 0, to carry a `vui_parameters()`
//! body in their place. Without a color description nothing is rewritten,
//! so the stream is byte-for-byte what it was before.

use zvidlib_core::{ColorDescription, ColorRange};
use zvidlib_hevc_syntax::SeqParameterSet;
use zvidlib_hevc_syntax::encoder::bitwriter::BitWriter;

/// §E.3.1 Table E.2: `video_format` 5, unspecified.
const VIDEO_FORMAT_UNSPECIFIED: u32 = 5;

/// The video signal type to write into the SPS VUI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct VideoSignal {
    pub(crate) color: ColorDescription,
    pub(crate) range: ColorRange,
}

/// Returns `sps_rbsp` with a §E.2.1 `vui_parameters()` body signaling
/// `signal`, or `None` when `sps_rbsp` is not an SPS this can rewrite: one
/// that does not parse, already has a VUI or an extension, or does not end
/// in the trailing bits its writer emits.
pub(crate) fn with_video_signal(sps_rbsp: &[u8], signal: VideoSignal) -> Option<Vec<u8>> {
    let sps = SeqParameterSet::parse(sps_rbsp).ok()?;
    if sps.vui_parameters_present_flag || sps.sps_extension_present_flag {
        return None;
    }
    // §7.3.2.11 `rbsp_trailing_bits()`: the last 1 bit is the stop bit,
    // and the two flags just checked are the two bits before it.
    let last = sps_rbsp.iter().rposition(|&b| b != 0)?;
    let stop = last * 8 + 7 - sps_rbsp[last].trailing_zeros() as usize;
    let body_bits = stop.checked_sub(2)?;
    let bit = |i: usize| (sps_rbsp[i / 8] >> (7 - i % 8)) & 1;
    if bit(body_bits) != 0 || bit(body_bits + 1) != 0 {
        return None;
    }
    let mut w = BitWriter::new();
    for i in 0..body_bits {
        w.put_bit(bit(i));
    }
    w.put_bit(1); // vui_parameters_present_flag
    write_vui(&mut w, signal);
    w.put_bit(0); // sps_extension_present_flag
    w.rbsp_trailing_bits();
    Some(w.finish())
}

/// §E.2.1 `vui_parameters()` carrying only the video signal type.
fn write_vui(w: &mut BitWriter, signal: VideoSignal) {
    w.put_bit(0); // aspect_ratio_info_present_flag
    w.put_bit(0); // overscan_info_present_flag
    w.put_bit(1); // video_signal_type_present_flag
    w.put_bits(VIDEO_FORMAT_UNSPECIFIED, 3); // video_format
    w.put_bit(u8::from(signal.range == ColorRange::Full)); // video_full_range_flag
    w.put_bit(1); // color_description_present_flag
    w.put_bits(u32::from(signal.color.color_primaries), 8);
    w.put_bits(u32::from(signal.color.transfer_characteristics), 8);
    w.put_bits(u32::from(signal.color.matrix_coefficients), 8);
    w.put_bit(0); // chroma_loc_info_present_flag
    w.put_bit(0); // neutral_chroma_indication_flag
    w.put_bit(0); // field_seq_flag
    w.put_bit(0); // frame_field_info_present_flag
    w.put_bit(0); // default_display_window_flag
    w.put_bit(0); // vui_timing_info_present_flag
    w.put_bit(0); // bitstream_restriction_flag
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::encoder::pcm::encode_idr_pcm_au;
    use zvidlib_hevc_syntax::collect_nal_units;

    fn sps_rbsp() -> Vec<u8> {
        let (y, c) = (vec![16; 32 * 32], vec![128; 16 * 16]);
        let au = encode_idr_pcm_au(&y, &c, &c, 32, 32).unwrap();
        collect_nal_units(&au)
            .unwrap()
            .into_iter()
            .find(|u| u.header.nal_unit_type == 33)
            .unwrap()
            .rbsp
    }

    #[test]
    fn rewritten_sps_parses_with_the_signaled_color_and_keeps_everything_else() {
        let original = sps_rbsp();
        let before = SeqParameterSet::parse(&original).unwrap();
        for (color, range) in [
            (ColorDescription::HDR10, ColorRange::Limited),
            (ColorDescription::HLG, ColorRange::Full),
        ] {
            let rewritten = with_video_signal(&original, VideoSignal { color, range }).unwrap();
            let after = SeqParameterSet::parse(&rewritten).unwrap();
            let vui = after.vui_parameters.as_ref().unwrap();
            let signal = vui.video_signal_type.unwrap();
            assert_eq!(signal.video_format, 5);
            assert_eq!(signal.video_full_range_flag, range == ColorRange::Full);
            let described = signal.color_description.unwrap();
            assert_eq!(described.color_primaries, color.color_primaries);
            assert_eq!(
                described.transfer_characteristics,
                color.transfer_characteristics
            );
            assert_eq!(described.matrix_coeffs, color.matrix_coefficients);
            assert!(!vui.vui_timing_info_present_flag && !vui.bitstream_restriction_flag);
            assert!(!after.sps_extension_present_flag);
            let mut unchanged = after.clone();
            unchanged.vui_parameters_present_flag = false;
            unchanged.vui_parameters = None;
            assert_eq!(unchanged, before);
        }
    }

    #[test]
    fn an_sps_that_already_has_a_vui_is_not_rewritten() {
        let signal = VideoSignal {
            color: ColorDescription::HDR10,
            range: ColorRange::Limited,
        };
        let once = with_video_signal(&sps_rbsp(), signal).unwrap();
        assert_eq!(with_video_signal(&once, signal), None);
        assert_eq!(with_video_signal(&[], signal), None);
    }
}
