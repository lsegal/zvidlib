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

use zvidlib_color::colorconv::{chroma_row_pair_weighted, luma_row_weighted};
use zvidlib_core::{ColorDescription, ColorRange, Orientation, VideoFrame};
use zvidlib_hevc_syntax::{VideoSignalType, sps_with_video_signal};

/// §E.3.1 Table E.2: `video_format` 5, unspecified.
const VIDEO_FORMAT_UNSPECIFIED: u8 = 5;

/// The luma weights (`Kr`, `Kb`) of the H.273 `matrix_coefficients` the
/// encoder can convert `Rgba8` input with, or `None` for a matrix it cannot.
/// BT.601 (5 and 6) and unspecified (2) use the encoder's own BT.601
/// conversion; BT.709 (1) and BT.2020 non-constant luminance (9) use
/// [`rgba_to_yuv420_with`], so the samples are what the VUI says they are.
pub(crate) use zvidlib_color::colorconv::matrix_weights;

/// Converts an interleaved RGBA8 frame to planar studio-swing YUV 4:2:0
/// with the luma weights `kr` and `kb`, each chroma sample from the average
/// of the 2x2 block it subsamples. This is the scalar form of the encoder's
/// BT.601 conversion for the other matrices a color description can name.
pub(crate) fn rgba_to_yuv420_with(
    frame: &VideoFrame,
    orientation: Orientation,
    weights: (f32, f32),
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
    let mut y = vec![0; w * h];
    for (py, out) in y.chunks_exact_mut(w).enumerate() {
        luma_row_weighted(row(py), out, weights);
    }
    let chroma_w = w / 2;
    let mut cb = vec![0; chroma_w * (h / 2)];
    let mut cr = vec![0; chroma_w * (h / 2)];
    for (cy, (u, v)) in cb
        .chunks_exact_mut(chroma_w)
        .zip(cr.chunks_exact_mut(chroma_w))
        .enumerate()
    {
        chroma_row_pair_weighted(row(cy * 2), row(cy * 2 + 1), u, v, weights);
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
/// `signal`, or `None` when `sps_rbsp` is not an SPS that parses. The
/// encoder's own SPS has no VUI, so it gains one carrying only the video
/// signal type.
pub(crate) fn with_video_signal(sps_rbsp: &[u8], signal: VideoSignal) -> Option<Vec<u8>> {
    sps_with_video_signal(
        sps_rbsp,
        VideoSignalType {
            video_format: VIDEO_FORMAT_UNSPECIFIED,
            video_full_range_flag: signal.range == ColorRange::Full,
            color_description: Some(zvidlib_hevc_syntax::ColorDescription {
                color_primaries: signal.color.color_primaries,
                transfer_characteristics: signal.color.transfer_characteristics,
                matrix_coeffs: signal.color.matrix_coefficients,
            }),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::encoder::pcm::encode_idr_pcm_au;
    use zvidlib_hevc_syntax::{SeqParameterSet, collect_nal_units};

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
    fn rewriting_an_sps_that_already_has_a_vui_replaces_its_video_signal() {
        let signal = |color| VideoSignal {
            color,
            range: ColorRange::Limited,
        };
        let hdr10 = with_video_signal(&sps_rbsp(), signal(ColorDescription::HDR10)).unwrap();
        assert_eq!(
            with_video_signal(&hdr10, signal(ColorDescription::HDR10)).as_ref(),
            Some(&hdr10)
        );
        assert_eq!(
            with_video_signal(&hdr10, signal(ColorDescription::HLG)),
            with_video_signal(&sps_rbsp(), signal(ColorDescription::HLG))
        );
        assert_eq!(
            with_video_signal(&[], signal(ColorDescription::HDR10)),
            None
        );
    }
}
