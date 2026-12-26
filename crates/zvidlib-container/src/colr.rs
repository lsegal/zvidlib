//! The ISO/IEC 14496-12 §12.1.5 `colr` box of a video sample entry, in its
//! `nclx` form: the ITU-T H.273 color primaries, transfer characteristics,
//! matrix coefficients and full-range flag.
//!
//! [`crate::mp4::Mp4Muxer`] writes one for an HEVC track whose `hvcC` SPS
//! signals a color description in its VUI, for an AV1 track whose `av1C`
//! sequence header signals one in its `color_config`, and for a
//! high-bit-depth VP9 track whose `vpcC` declares one (see
//! [`signaled_color`]), so a player that reads color from the container
//! rather than the bitstream sees the same values, and [`crate::Mp4Demuxer`]
//! reads one back into [`crate::Track`].

use zvidlib_av1_syntax::{Av1CodecConfigurationRecord, Av1Obu};
use zvidlib_core::{Codec, ColorDescription, ColorRange, Limits};
use zvidlib_hevc_syntax::{SeqParameterSet, parse_hvcc};

/// The color a video track's codec configuration box signals, which an MP4
/// sample entry repeats in a `colr` box: an HEVC `hvcC`'s VUI, an AV1
/// `av1C`'s `color_config`, or a high-bit-depth VP9 `vpcC`. `None` for any
/// other codec, or a configuration that signals no color.
pub(crate) fn signaled_color(
    codec: Codec,
    decoder_config: &[u8],
) -> Option<(ColorDescription, ColorRange)> {
    match codec {
        Codec::Hevc => hevc_signaled_color(decoder_config),
        Codec::Av1 => av1_signaled_color(decoder_config).map(|(color, range, _)| (color, range)),
        Codec::Vp9 => vp9_signaled_color(decoder_config),
        _ => None,
    }
}

/// The color, range and bit depth an AV1 `av1C` box's sequence header OBU
/// signals in its `color_config` (AV1 §5.5.2), or `None` when the record
/// does not parse, carries no sequence header, or its sequence header has no
/// color description.
pub(crate) fn av1_signaled_color(av1c_box: &[u8]) -> Option<(ColorDescription, ColorRange, u8)> {
    let record = Av1CodecConfigurationRecord::parse(av1c_box, &Limits::default()).ok()?;
    let sequence = record.config_obus.iter().find_map(|obu| match obu {
        Av1Obu::SequenceHeader { sequence, .. } => Some(sequence),
        _ => None,
    })?;
    let color = &sequence.color_config;
    let (color_primaries, transfer_characteristics, matrix_coefficients) =
        color.color_description?;
    Some((
        ColorDescription {
            color_primaries,
            transfer_characteristics,
            matrix_coefficients,
        },
        if color.color_range {
            ColorRange::Full
        } else {
            ColorRange::Limited
        },
        color.bit_depth,
    ))
}

/// The color an HEVC `hvcC` box's SPS signals in its §E.2.1 VUI, or `None`
/// when the record has no SPS, the SPS does not parse, or its VUI carries no
/// color description.
pub(crate) fn hevc_signaled_color(hvcc_box: &[u8]) -> Option<(ColorDescription, ColorRange)> {
    let record = parse_hvcc(hvcc_box.get(8..)?).ok()?;
    let sps = record
        .nal_units
        .iter()
        .find(|unit| unit.header.nal_unit_type == 33)?;
    let sps = SeqParameterSet::parse(&sps.rbsp).ok()?;
    let signal = sps.vui_parameters?.video_signal_type?;
    let color = signal.color_description?;
    Some((
        ColorDescription {
            color_primaries: color.color_primaries,
            transfer_characteristics: color.transfer_characteristics,
            matrix_coefficients: color.matrix_coeffs,
        },
        if signal.video_full_range_flag {
            ColorRange::Full
        } else {
            ColorRange::Limited
        },
    ))
}

/// The color a VP9 profile 2 or 3 track's `vpcC` box declares, or `None`
/// for an 8-bit track, a box that does not parse, or one whose primaries,
/// transfer and matrix are all unspecified.
///
/// HDR players take a 10-bit track's transfer characteristics from the
/// container, and the VP9 bitstream has no field for them. An 8-bit track
/// writes no `colr` box, as it did before 10-bit tracks were written.
pub(crate) fn vp9_signaled_color(vpcc_box: &[u8]) -> Option<(ColorDescription, ColorRange)> {
    let vpcc = crate::Vp9CodecConfig::parse_vpcc(vpcc_box).ok()?;
    let color = ColorDescription {
        color_primaries: vpcc.color_primaries,
        transfer_characteristics: vpcc.transfer_characteristics,
        matrix_coefficients: vpcc.matrix_coefficients,
    };
    let unspecified = [
        color.color_primaries,
        color.transfer_characteristics,
        color.matrix_coefficients,
    ] == [2; 3];
    (vpcc.bit_depth > 8 && !unspecified).then_some((
        color,
        if vpcc.video_full_range {
            ColorRange::Full
        } else {
            ColorRange::Limited
        },
    ))
}

/// A complete `colr` box of type `nclx`.
pub(crate) fn nclx_box(color: ColorDescription, range: ColorRange) -> Vec<u8> {
    let mut out = Vec::with_capacity(19);
    out.extend_from_slice(&19_u32.to_be_bytes());
    out.extend_from_slice(b"colr");
    out.extend_from_slice(b"nclx");
    out.extend_from_slice(&u16::from(color.color_primaries).to_be_bytes());
    out.extend_from_slice(&u16::from(color.transfer_characteristics).to_be_bytes());
    out.extend_from_slice(&u16::from(color.matrix_coefficients).to_be_bytes());
    out.push(if range == ColorRange::Full { 0x80 } else { 0 });
    out
}

/// Reads a `colr` box's payload. An `nclx` box gives the description and
/// its range; QuickTime's `nclc`, which has no range flag, gives the
/// description alone. Code points above 255, which ITU-T H.273 leaves
/// reserved, and the ICC profile forms (`rICC`, `prof`) give `None`.
pub(crate) fn parse_colr(payload: &[u8]) -> Option<(ColorDescription, Option<ColorRange>)> {
    let (kind, rest) = payload.split_first_chunk::<4>()?;
    let range = match kind {
        b"nclx" => {
            let flags = *rest.get(6)?;
            Some(if flags & 0x80 != 0 {
                ColorRange::Full
            } else {
                ColorRange::Limited
            })
        }
        b"nclc" => None,
        _ => return None,
    };
    let code =
        |at: usize| u8::try_from(u16::from_be_bytes([*rest.get(at)?, *rest.get(at + 1)?])).ok();
    Some((
        ColorDescription {
            color_primaries: code(0)?,
            transfer_characteristics: code(2)?,
            matrix_coefficients: code(4)?,
        },
        range,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_nclx_box_reads_back_as_written() {
        for (color, range) in [
            (ColorDescription::HDR10, ColorRange::Limited),
            (ColorDescription::HLG, ColorRange::Full),
        ] {
            let colr = nclx_box(color, range);
            assert_eq!(&colr[4..8], b"colr");
            assert_eq!(
                u32::from_be_bytes(colr[..4].try_into().unwrap()) as usize,
                colr.len()
            );
            assert_eq!(parse_colr(&colr[8..]), Some((color, Some(range))));
        }
    }

    #[test]
    fn nclc_has_no_range_and_other_forms_are_ignored() {
        let mut nclc = b"nclc".to_vec();
        nclc.extend_from_slice(&[0, 9, 0, 16, 0, 9]);
        assert_eq!(parse_colr(&nclc), Some((ColorDescription::HDR10, None)));
        assert_eq!(parse_colr(b"rICCxxxx"), None);
        assert_eq!(parse_colr(b"nclx\0\x09\0\x10"), None);
        let mut reserved = b"nclx".to_vec();
        reserved.extend_from_slice(&[1, 0, 0, 16, 0, 9, 0]);
        assert_eq!(parse_colr(&reserved), None);
    }

    #[test]
    fn only_a_high_bit_depth_vpcc_signals_color() {
        let vpcc = |profile: u8, depth: u8, range: u8, color: [u8; 3]| {
            let mut whole = vec![0, 0, 0, 20];
            whole.extend_from_slice(b"vpcC");
            whole.extend_from_slice(&[1, 0, 0, 0, profile, 31, (depth << 4) | 2 | range]);
            whole.extend_from_slice(&color);
            whole.extend_from_slice(&[0, 0]);
            whole
        };
        assert_eq!(
            vp9_signaled_color(&vpcc(2, 10, 0, [9, 16, 9])),
            Some((ColorDescription::HDR10, ColorRange::Limited))
        );
        assert_eq!(
            vp9_signaled_color(&vpcc(2, 10, 1, [1, 1, 1])),
            Some((ColorDescription::BT709, ColorRange::Full))
        );
        assert_eq!(vp9_signaled_color(&vpcc(0, 8, 0, [6, 6, 6])), None);
        assert_eq!(vp9_signaled_color(&vpcc(2, 10, 0, [2, 2, 2])), None);
        assert_eq!(vp9_signaled_color(&[]), None);
    }

    #[test]
    fn an_hvcc_without_a_vui_signals_no_color() {
        assert_eq!(hevc_signaled_color(&[]), None);
        assert_eq!(hevc_signaled_color(b"\0\0\0\x08hvcC"), None);
    }
}
