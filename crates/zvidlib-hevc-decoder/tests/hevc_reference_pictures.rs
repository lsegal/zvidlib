//! Reference-picture handling against the JCT-VC HEVC_v1 conformance streams
//! LTRPSPS_A_Qualcomm_1, RPLM_A_qualcomm_4 and RPS_E_qualcomm_5 (#929):
//! long-term references signaled in the SPS and the slice header, reference
//! picture list modification, and the collocated picture's long-term status
//! in temporal motion-vector prediction. Each fixture is a prefix of the
//! stream, cut at an access-unit boundary; see `fixtures/README.md`.
#![cfg(not(target_arch = "wasm32"))]

use zvidlib_container::conformance::sha256;
use zvidlib_hevc_decoder::engine::picture::{Picture, Plane};
use zvidlib_hevc_decoder::engine::sequence::decode_annexb_sequence;
use zvidlib_hevc_decoder::engine::{
    Dpb, DpbEntry, Marking, MotionField, RpsPocLists, accumulate_delta_poc_msb_cycle_lt,
};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 of one 8-bit 4:2:0 picture laid out as FFmpeg's `yuv420p`.
fn yuv420p_digest(picture: &Picture) -> String {
    let mut bytes = Vec::new();
    for plane in [Plane::Luma, Plane::Cb, Plane::Cr] {
        bytes.extend(
            picture
                .plane(plane)
                .iter()
                .map(|&sample| u8::try_from(sample).expect("8-bit sample")),
        );
    }
    hex(&sha256(&bytes))
}

fn assert_matches_reference(name: &str, stream: &[u8], expected: &str) {
    let expected: Vec<&str> = expected
        .lines()
        .map(|line| line.split_once(' ').unwrap().1)
        .collect();
    let frames = decode_annexb_sequence(stream).unwrap();
    let digests: Vec<String> = frames
        .iter()
        .filter(|frame| frame.output)
        .map(|frame| {
            assert_eq!(frame.picture.plane_dims(Plane::Luma), (416, 240));
            yuv420p_digest(&frame.picture)
        })
        .collect();
    assert_eq!(digests.len(), expected.len(), "{name}: output frame count");
    for (index, (digest, expected)) in digests.iter().zip(&expected).enumerate() {
        assert_eq!(digest, expected, "{name}: frame {index}");
    }
}

#[test]
fn long_term_references_from_the_sps_match_the_reference_decode() {
    assert_matches_reference(
        "LTRPSPS_A_Qualcomm_1",
        include_bytes!("fixtures/LTRPSPS_A_Qualcomm_1_first128.bit"),
        include_str!("fixtures/LTRPSPS_A_Qualcomm_1_first128_yuv420p.sha256"),
    );
}

#[test]
fn reference_picture_list_modification_matches_the_reference_decode() {
    assert_matches_reference(
        "RPLM_A_qualcomm_4",
        include_bytes!("fixtures/RPLM_A_qualcomm_4_first16.bit"),
        include_str!("fixtures/RPLM_A_qualcomm_4_first16_yuv420p.sha256"),
    );
}

#[test]
fn slice_header_long_term_references_match_the_reference_decode() {
    assert_matches_reference(
        "RPS_E_qualcomm_5",
        include_bytes!("fixtures/RPS_E_qualcomm_5_first48.bit"),
        include_str!("fixtures/RPS_E_qualcomm_5_first48_yuv420p.sha256"),
    );
}

#[test]
fn delta_poc_msb_cycle_lt_accumulates_within_each_long_term_group() {
    // Two SPS-indexed entries, then three in-slice entries: the cycle
    // restarts at i == 0 and at i == num_long_term_sps (equation 7-52).
    assert_eq!(
        accumulate_delta_poc_msb_cycle_lt(&[1, 2, 3, 0, 4], 2),
        vec![1, 3, 3, 3, 7]
    );
    // No SPS-indexed entries: a single group starting at i == 0.
    assert_eq!(
        accumulate_delta_poc_msb_cycle_lt(&[2, 1, 1], 0),
        vec![2, 3, 4]
    );
    assert!(accumulate_delta_poc_msb_cycle_lt(&[], 0).is_empty());
}

fn entry(poc: i32, marking: Marking) -> DpbEntry {
    DpbEntry {
        poc,
        layer_id: 0,
        marking,
        picture: Picture::new(16, 16, 1, 8, 8),
        motion: MotionField::new(16, 16),
    }
}

#[test]
fn long_term_lsb_lookup_skips_pictures_no_longer_used_for_reference() {
    // POC 0 is only waiting for output; POC 16 is a reference picture with
    // the same POC LSBs (MaxPicOrderCntLsb 16). The §8.3.2 LSB-only lookup
    // must pick the reference picture.
    let mut dpb = Dpb::new();
    dpb.insert(entry(0, Marking::Unused));
    dpb.insert(entry(16, Marking::ShortTerm));
    let lists = RpsPocLists {
        lt_curr: vec![0],
        curr_delta_poc_msb_present: vec![false],
        ..RpsPocLists::default()
    };
    let resolved = dpb.apply_rps(false, 0, &lists, 16);
    assert_eq!(resolved.lt_curr, vec![Some(1)]);
    assert_eq!(dpb.entries()[1].marking, Marking::LongTerm);
    assert_eq!(dpb.entries()[0].marking, Marking::Unused);
}
