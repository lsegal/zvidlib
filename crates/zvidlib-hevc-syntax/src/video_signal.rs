//! Rewrites the §E.2.1 video signal type an SPS carries, for encoders that
//! signal a color description in a stream whose SPS was written without it:
//! zvidlib's own HEVC encoder, whose SPS has no VUI, and platform encoders,
//! whose SPS may already carry one with timing or bitstream restrictions.

use crate::encoder::bitwriter::BitWriter;
use crate::sps::SeqParameterSet;
use crate::vui::VideoSignalType;

/// Returns `sps_rbsp` with its `vui_parameters()` signaling `signal`, or
/// `None` when `sps_rbsp` is not an SPS that parses, before or after.
///
/// An SPS without a VUI gains one carrying only the video signal type. An
/// SPS with a VUI keeps every other field of it bit for bit, and has only
/// its video signal type replaced. Everything after the VUI, extensions
/// included, is copied unchanged, so the rewrite is idempotent.
pub fn sps_with_video_signal(sps_rbsp: &[u8], signal: VideoSignalType) -> Option<Vec<u8>> {
    let (sps, vui_flag) = SeqParameterSet::parse_locating_vui(sps_rbsp).ok()?;
    // §7.3.2.11 `rbsp_trailing_bits()`: everything before the last 1 bit,
    // the stop bit, is the SPS body.
    let last = sps_rbsp.iter().rposition(|&b| b != 0)?;
    let stop = last * 8 + 7 - sps_rbsp[last].trailing_zeros() as usize;
    let bit = |i: usize| (sps_rbsp[i / 8] >> (7 - i % 8)) & 1;
    let mut w = BitWriter::new();
    let copy = |w: &mut BitWriter, bits: std::ops::Range<usize>| {
        for i in bits {
            w.put_bit(bit(i));
        }
    };
    copy(&mut w, 0..vui_flag);
    w.put_bit(1); // vui_parameters_present_flag
    let rest = match &sps.vui_parameters {
        None => {
            w.put_bit(0); // aspect_ratio_info_present_flag
            w.put_bit(0); // overscan_info_present_flag
            write_video_signal(&mut w, signal);
            w.put_bit(0); // chroma_loc_info_present_flag
            w.put_bit(0); // neutral_chroma_indication_flag
            w.put_bit(0); // field_seq_flag
            w.put_bit(0); // frame_field_info_present_flag
            w.put_bit(0); // default_display_window_flag
            w.put_bit(0); // vui_timing_info_present_flag
            w.put_bit(0); // bitstream_restriction_flag
            vui_flag + 1
        }
        Some(vui) => {
            // The aspect ratio and overscan fields ahead of the video
            // signal type are kept as they were.
            let mut start = vui_flag + 2;
            if vui.aspect_ratio_info_present_flag {
                start += 8;
                if vui.aspect_ratio_idc == crate::vui::EXTENDED_SAR {
                    start += 32;
                }
            }
            start += 1 + usize::from(vui.overscan_info_present_flag);
            copy(&mut w, vui_flag + 1..start);
            write_video_signal(&mut w, signal);
            let old = match vui.video_signal_type {
                None => 1,
                Some(old) if old.color_description.is_some() => 1 + 5 + 24,
                Some(_) => 1 + 5,
            };
            start + old
        }
    };
    copy(&mut w, rest..stop);
    w.rbsp_trailing_bits();
    let rewritten = w.finish();
    let parsed = SeqParameterSet::parse(&rewritten).ok()?;
    (parsed.vui_parameters?.video_signal_type == Some(signal)).then_some(rewritten)
}

/// The §E.2.1 `video_signal_type_present_flag` block, signaled.
fn write_video_signal(w: &mut BitWriter, signal: VideoSignalType) {
    w.put_bit(1); // video_signal_type_present_flag
    w.put_bits(u32::from(signal.video_format), 3);
    w.put_bit(u8::from(signal.video_full_range_flag));
    match signal.color_description {
        Some(color) => {
            w.put_bit(1); // color_description_present_flag
            w.put_bits(u32::from(color.color_primaries), 8);
            w.put_bits(u32::from(color.transfer_characteristics), 8);
            w.put_bits(u32::from(color.matrix_coeffs), 8);
        }
        None => w.put_bit(0),
    }
}
