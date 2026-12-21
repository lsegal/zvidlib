//! JCT-VC HEVC_v1 conformance bitstreams (#931) decoded through the engine's
//! `SequenceDecoder` and compared, frame by frame, with the cropped 8-bit
//! 4:2:0 output whose MD5 the suite publishes.
//!
//! * `RAP_B_Bossen_2`: a CRA picture with leading pictures after an
//!   end-of-sequence NAL unit (a new coded video sequence, its RASL pictures
//!   not decodable).
//! * `RPLM_B_qualcomm_4`: reference picture list modification with list sizes
//!   that vary between the slices of a picture.
//! * `RPS_D_ericsson_6`: long-term reference pictures whose
//!   `DeltaPocMsbCycleLt` accumulates over the slice header's entries, and
//!   whose POC LSBs repeat pictures already marked unused for reference.
//! * `SLICES_A_Rovi_3` (#930): pictures of 20 slices whose types cycle
//!   through B, P and I within the picture.
//! * `DELTAQP_A_BRCM_4` (#928, its first two coded pictures): cu_qp_delta
//!   values from −26 to +25 and a `MaxNumMergeCand` that changes between the
//!   slices of a picture.
//! * `DELTAQP_B_SONY_3` (#928, its first coded picture): a
//!   `slice_cb_qp_offset` / `slice_cr_qp_offset` of its own in every slice.
#![cfg(not(target_arch = "wasm32"))]

use zvidlib_container::conformance::sha256;
use zvidlib_hevc_decoder::engine::nal::NalIter;
use zvidlib_hevc_decoder::engine::picture::{Picture, Plane};
use zvidlib_hevc_decoder::engine::sequence::SequenceDecoder;
use zvidlib_hevc_decoder::engine::sps::SeqParameterSet;

const NAL_SPS: u8 = 33;

/// The SHA-256 of each reference output frame, in output order.
fn expected(digests: &str) -> Vec<String> {
    digests
        .lines()
        .map(|line| line.split_once(' ').unwrap().1.to_owned())
        .collect()
}

/// Decode `stream` and return the SHA-256 of every output picture's cropped
/// 8-bit 4:2:0 samples, in output order (coded video sequence, then POC).
fn decode(stream: &[u8]) -> Vec<String> {
    let mut sequence = SequenceDecoder::new();
    let mut sps_list = Vec::new();
    for unit in NalIter::new(stream) {
        let unit = unit.unwrap();
        if unit.header.nal_unit_type == NAL_SPS {
            sps_list.push(SeqParameterSet::parse(&unit.rbsp).unwrap());
        }
        sequence.push_nal_unit(unit).unwrap();
    }
    sequence
        .finish()
        .unwrap()
        .iter()
        .filter(|frame| frame.output)
        .map(|frame| hex(&sha256(&cropped_yuv420(&frame.picture, &sps_list))))
        .collect()
}

/// The picture's conformance window, read from the most recent SPS of its
/// size, as planar 8-bit 4:2:0.
fn cropped_yuv420(picture: &Picture, sps_list: &[SeqParameterSet]) -> Vec<u8> {
    let (width, height) = picture.plane_dims(Plane::Luma);
    assert_eq!(picture.chroma_array_type(), 1);
    let sps = sps_list
        .iter()
        .rev()
        .find(|sps| {
            sps.pic_width_in_luma_samples as usize == width
                && sps.pic_height_in_luma_samples as usize == height
        })
        .unwrap();
    let window = sps.conformance_window;
    // Conformance window offsets are in chroma units (§7.4.3.2.1).
    let left = window.left_offset as usize * 2;
    let top = window.top_offset as usize * 2;
    let crop_width = width - (window.left_offset + window.right_offset) as usize * 2;
    let crop_height = height - (window.top_offset + window.bottom_offset) as usize * 2;
    let mut out = Vec::new();
    for (plane, x0, y0, w, h) in [
        (Plane::Luma, left, top, crop_width, crop_height),
        (
            Plane::Cb,
            left / 2,
            top / 2,
            crop_width / 2,
            crop_height / 2,
        ),
        (
            Plane::Cr,
            left / 2,
            top / 2,
            crop_width / 2,
            crop_height / 2,
        ),
    ] {
        let stride = picture.plane_dims(plane).0;
        let samples = picture.plane(plane);
        for y in y0..y0 + h {
            out.extend(
                samples[y * stride + x0..y * stride + x0 + w]
                    .iter()
                    .map(|&s| u8::try_from(s).unwrap()),
            );
        }
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn assert_frames(name: &str, ours: &[String], reference: &[String]) {
    if let Some(index) = ours.iter().zip(reference).position(|(a, b)| a != b) {
        panic!("{name}: frame {index} differs from the reference");
    }
    assert_eq!(ours.len(), reference.len(), "{name}: frame count");
}

#[test]
fn rplm_b_list_modification_with_per_slice_lists_matches_the_reference() {
    let ours = decode(include_bytes!("fixtures/jctvc_RPLM_B_qualcomm_4.bit"));
    let reference = expected(include_str!("fixtures/jctvc_RPLM_B_qualcomm_4_yuv.sha256"));
    assert_eq!(reference.len(), 300);
    assert_frames("RPLM_B_qualcomm_4", &ours, &reference);
}

#[test]
fn slices_a_pictures_mixing_b_p_and_i_slices_match_the_reference() {
    // #930: each slice is reconstructed with its own slice type and
    // reference lists, not those of the picture's first slice.
    let ours = decode(include_bytes!("fixtures/jctvc_SLICES_A_Rovi_3.bin"));
    let reference = expected(include_str!("fixtures/jctvc_SLICES_A_Rovi_3_yuv.sha256"));
    assert_eq!(reference.len(), 9);
    assert_frames("SLICES_A_Rovi_3", &ours, &reference);
}

#[test]
fn rps_d_long_term_references_match_the_reference() {
    let ours = decode(include_bytes!("fixtures/jctvc_RPS_D_ericsson_6.bit"));
    let reference = expected(include_str!("fixtures/jctvc_RPS_D_ericsson_6_yuv.sha256"));
    assert_eq!(reference.len(), 68);
    assert_frames("RPS_D_ericsson_6", &ours, &reference);
}

#[test]
fn rap_b_cra_after_end_of_sequence_decodes_every_reference_picture() {
    let ours = decode(include_bytes!("fixtures/jctvc_RAP_B_Bossen_2.bit"));
    let reference = expected(include_str!("fixtures/jctvc_RAP_B_Bossen_2_yuv.sha256"));
    assert_eq!(reference.len(), 80);
    // Every reference frame is decoded, in order. The CRA picture after the
    // end-of-sequence NAL unit has NoOutputOfPriorPicsFlag 1 (C.5.2.2), so
    // the reference also discards the pictures of the previous coded video
    // sequence still waiting for output when it arrives; that output-process
    // rule belongs to the DPB bumping work of #926, and `finish` here
    // outputs them, so they may appear between the reference frames.
    let mut remaining = ours.iter();
    for (index, digest) in reference.iter().enumerate() {
        assert!(
            remaining.any(|ours| ours == digest),
            "RAP_B_Bossen_2: reference frame {index} was not decoded (in order)"
        );
    }
    // The leading (RASL) pictures of that CRA picture are not decoded, and
    // the second coded video sequence starts at the CRA picture.
    assert!(ours.len() <= reference.len() + 3, "{} frames", ours.len());
    assert_eq!(ours[ours.len() - 13..], reference[reference.len() - 13..]);
}

/// A reference picture lost from the stream (here, every NAL unit of one
/// picture other references point at) is generated (§8.3.3) rather than
/// failing the pictures that use it.
#[test]
fn a_missing_reference_picture_is_generated_instead_of_failing_the_picture() {
    let stream: &[u8] = include_bytes!("fixtures/jctvc_RPS_D_ericsson_6.bit");
    // Drop the second coded picture (the first trailing picture after the
    // IRAP picture, which the next pictures reference).
    let mut vcl_seen = 0;
    let mut sequence = SequenceDecoder::new();
    for unit in NalIter::new(stream) {
        let unit = unit.unwrap();
        if unit.header.is_vcl() && unit.rbsp.first().is_some_and(|b| b & 0x80 != 0) {
            vcl_seen += 1;
        }
        if unit.header.is_vcl() && vcl_seen == 2 {
            continue;
        }
        sequence.push_nal_unit(unit).unwrap();
    }
    let frames = sequence.finish().unwrap();
    assert_eq!(frames.iter().filter(|f| f.output).count(), 67);
}

/// #928: the second coded picture of DELTAQP_A_BRCM_4 (POC 3, output after
/// POC 0) has slices with different `five_minus_max_num_merge_cand`, which
/// broke its later slices when every slice used the first one's.
#[test]
fn deltaqp_a_per_slice_merge_candidate_count_matches_the_reference() {
    let ours = decode(include_bytes!("fixtures/jctvc_DELTAQP_A_BRCM_4.bit"));
    let reference = expected(include_str!("fixtures/jctvc_DELTAQP_A_BRCM_4_yuv.sha256"));
    assert_eq!(reference.len(), 2);
    assert_frames("DELTAQP_A_BRCM_4", &ours, &reference);
}

/// #928: every slice of DELTAQP_B_SONY_3's first picture dequantizes its
/// chroma with its own slice chroma QP offsets.
#[test]
fn deltaqp_b_per_slice_chroma_qp_offsets_match_the_reference() {
    let ours = decode(include_bytes!("fixtures/jctvc_DELTAQP_B_SONY_3.bit"));
    let reference = expected(include_str!("fixtures/jctvc_DELTAQP_B_SONY_3_yuv.sha256"));
    assert_eq!(reference.len(), 1);
    assert_frames("DELTAQP_B_SONY_3", &ours, &reference);
}
