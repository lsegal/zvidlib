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

use zvidlib_core::{ColorDescription, ColorRange, Orientation, VideoFrame};
use zvidlib_hevc_syntax::SeqParameterSet;
use zvidlib_hevc_syntax::encoder::bitwriter::BitWriter;

/// §E.3.1 Table E.2: `video_format` 5, unspecified.
const VIDEO_FORMAT_UNSPECIFIED: u32 = 5;

/// The luma weights (`Kr`, `Kb`) of the H.273 `matrix_coefficients` the
/// encoder can convert `Rgba8` input with, or `None` for a matrix it cannot.
/// BT.601 (5 and 6) and unspecified (2) use the encoder's own BT.601
/// conversion; BT.709 (1) and BT.2020 non-constant luminance (9) use
/// [`rgba_to_yuv420_with`], so the samples are what the VUI says they are.
pub(crate) fn matrix_weights(matrix_coefficients: u8) -> Option<Option<(f32, f32)>> {
    match matrix_coefficients {
        2 | 5 | 6 => Some(None),
        1 => Some(Some((0.2126, 0.0722))),
        9 => Some(Some((0.2627, 0.0593))),
        _ => None,
    }
}

/// Converts an interleaved RGBA8 frame to planar studio-swing YUV 4:2:0
/// with the luma weights `kr` and `kb`, each chroma sample from the average
/// of the 2x2 block it subsamples. This is the scalar form of the encoder's
/// BT.601 conversion for the other matrices a color description can name.
pub(crate) fn rgba_to_yuv420_with(
    frame: &VideoFrame,
    orientation: Orientation,
    (kr, kb): (f32, f32),
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let w = frame.dimensions.width as usize;
    let h = frame.dimensions.height as usize;
    let p = &frame.planes[0];
    let row = |y: usize| {
        let y = match orientation {
            Orientation::TopLeft => y,
            Orientation::BottomLeft => h - 1 - y,
        };
        &p.data[y * p.stride..][..w * 4]
    };
    let kg = 1.0 - kr - kb;
    let luma = |r: f32, g: f32, b: f32| kr * r + kg * g + kb * b;
    let mut y = vec![0; w * h];
    for (py, out) in y.chunks_exact_mut(w).enumerate() {
        for (x, sample) in out.iter_mut().enumerate() {
            let px = &row(py)[x * 4..];
            let value = luma(f32::from(px[0]), f32::from(px[1]), f32::from(px[2]));
            *sample = (16.0 + value * 219.0 / 255.0).round().clamp(16.0, 235.0) as u8;
        }
    }
    let chroma_w = w / 2;
    let mut cb = vec![0; chroma_w * (h / 2)];
    let mut cr = vec![0; chroma_w * (h / 2)];
    for (cy, (u, v)) in cb
        .chunks_exact_mut(chroma_w)
        .zip(cr.chunks_exact_mut(chroma_w))
        .enumerate()
    {
        let (top, bottom) = (row(cy * 2), row(cy * 2 + 1));
        for (x, (u, v)) in u.iter_mut().zip(v.iter_mut()).enumerate() {
            let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
            for source in [top, bottom] {
                for px in source[x * 8..x * 8 + 8].chunks_exact(4) {
                    r += f32::from(px[0]);
                    g += f32::from(px[1]);
                    b += f32::from(px[2]);
                }
            }
            let (r, g, b) = (r / 4.0, g / 4.0, b / 4.0);
            let value = luma(r, g, b);
            let scale = 224.0 / 255.0;
            *u = (128.0 + (b - value) / (2.0 * (1.0 - kb)) * scale)
                .round()
                .clamp(16.0, 240.0) as u8;
            *v = (128.0 + (r - value) / (2.0 * (1.0 - kr)) * scale)
                .round()
                .clamp(16.0, 240.0) as u8;
        }
    }
    (y, cb, cr)
}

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
        let (y, c) = (vec![16u8; 32 * 32], vec![128u8; 16 * 16]);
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
    fn the_matrix_conversion_maps_the_rgb_cube_to_studio_swing() {
        let limits = zvidlib_core::Limits::default();
        let frame = |rgb: [u8; 3]| {
            VideoFrame::new(
                zvidlib_core::VideoDimensions::new(2, 2, &limits).unwrap(),
                zvidlib_core::PixelFormat::Rgba8,
                ColorRange::Limited,
                vec![zvidlib_core::Plane {
                    data: [rgb[0], rgb[1], rgb[2], 255].repeat(4),
                    stride: 8,
                }],
                &limits,
            )
            .unwrap()
        };
        for matrix in [1, 9] {
            let weights = matrix_weights(matrix).unwrap().unwrap();
            let convert = |rgb| {
                let (y, cb, cr) = rgba_to_yuv420_with(&frame(rgb), Orientation::TopLeft, weights);
                (y[0], cb[0], cr[0])
            };
            assert_eq!(convert([0, 0, 0]), (16, 128, 128));
            assert_eq!(convert([255, 255, 255]), (235, 128, 128));
            assert_eq!(convert([0, 0, 255]).1, 240);
            assert_eq!(convert([255, 0, 0]).2, 240);
            assert_eq!(convert([255, 255, 0]).1, 16);
            assert_eq!(convert([0, 255, 255]).2, 16);
        }
        // BT.2020 weighs red more than BT.709 does.
        let red = |matrix| {
            let weights = matrix_weights(matrix).unwrap().unwrap();
            rgba_to_yuv420_with(&frame([255, 0, 0]), Orientation::TopLeft, weights).0[0]
        };
        assert_eq!((red(1), red(9)), (63, 74));
        assert_eq!(matrix_weights(5), Some(None));
        assert_eq!(matrix_weights(0), None);
        assert_eq!(matrix_weights(10), None);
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
