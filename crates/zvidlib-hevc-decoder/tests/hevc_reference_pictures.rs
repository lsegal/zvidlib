//! §8.3 reference-picture handling behind the JCT-VC streams of #931:
//! the long-term lookup only matches reference pictures, missing references
//! are generated (§8.3.3), and each slice applies its own
//! `ref_pic_lists_modification()`.
#![cfg(not(target_arch = "wasm32"))]

use zvidlib_hevc_decoder::engine::decode::{
    PictureHeaderInfo, PictureSequenceState, SliceRefParams,
};
use zvidlib_hevc_decoder::engine::dpb::{
    Dpb, DpbEntry, LongTermEntry, Marking, build_rps_poc_lists,
};
use zvidlib_hevc_decoder::engine::motion::MotionField;
use zvidlib_hevc_decoder::engine::picture::{Picture, Plane};
use zvidlib_hevc_decoder::engine::poc::NalKind;
use zvidlib_hevc_decoder::engine::sps::MaterializedShortTermRefPicSet;

fn entry(poc: i32, marking: Marking) -> DpbEntry {
    DpbEntry {
        poc,
        layer_id: 0,
        marking,
        picture: Picture::new(16, 16, 1, 8, 8),
        motion: MotionField::new(16, 16),
    }
}

fn short_term(before: &[i32], after: &[i32]) -> MaterializedShortTermRefPicSet {
    MaterializedShortTermRefPicSet {
        delta_poc_s0: before.to_vec(),
        used_by_curr_pic_s0: vec![true; before.len()],
        delta_poc_s1: after.to_vec(),
        used_by_curr_pic_s1: vec![true; after.len()],
    }
}

#[test]
fn a_long_term_lsb_lookup_skips_pictures_no_longer_used_for_reference() {
    // POC 80 is no longer a reference picture; POC 336 (the same LSBs with
    // MaxPicOrderCntLsb 256) still is. §8.3.2 only matches reference
    // pictures, so the long-term entry resolves to POC 336. POC 80 has to
    // sit *before* POC 336 in the store, or the first-match lookup finds
    // 336 whether or not unused pictures are skipped. `insert` drops
    // pictures already unused for reference (#936), so both go in as
    // short-term references and the RPS of POC 350 (which keeps only 336)
    // marks POC 80 unused in place.
    let mut dpb = Dpb::new();
    dpb.insert(entry(80, Marking::ShortTerm));
    dpb.insert(entry(336, Marking::ShortTerm));
    let lists = build_rps_poc_lists(false, 350, 256, &short_term(&[-14], &[]), &[]);
    dpb.apply_rps(false, 0, &lists, 256);
    assert_eq!(dpb.entries()[0].poc, 80);
    assert_eq!(dpb.entries()[0].marking, Marking::Unused);
    assert_eq!(dpb.entries()[1].poc, 336);
    assert_eq!(dpb.entries()[1].marking, Marking::ShortTerm);

    let lists = build_rps_poc_lists(
        false,
        400,
        256,
        &short_term(&[], &[]),
        &[LongTermEntry {
            poc_lsb_lt: 80,
            used_by_curr_pic_lt: true,
            delta_poc_msb_present: false,
            delta_poc_msb_cycle_lt: 0,
        }],
    );
    let rps = dpb.apply_rps(false, 0, &lists, 256);
    assert_eq!(rps.lt_curr, vec![Some(1)]);
    assert_eq!(dpb.entries()[0].marking, Marking::Unused);
    assert_eq!(dpb.entries()[1].marking, Marking::LongTerm);
}

#[test]
fn missing_current_references_are_generated_as_mid_gray_intra_pictures() {
    let mut dpb = Dpb::new();
    dpb.insert(entry(4, Marking::ShortTerm));
    // StCurrBefore {4, 2}, StCurrAfter {12}: only POC 4 is held.
    let lists = build_rps_poc_lists(false, 8, 256, &short_term(&[-4, -6], &[4]), &[]);
    let mut rps = dpb.apply_rps(false, 0, &lists, 256);
    assert_eq!(rps.st_curr_before, vec![Some(0), None]);
    assert_eq!(rps.st_curr_after, vec![None]);

    let generated = dpb.generate_unavailable_references(&mut rps, &lists, 0, || {
        let mut picture = Picture::new(16, 16, 1, 10, 10);
        for plane in [Plane::Luma, Plane::Cb, Plane::Cr] {
            picture.plane_mut(plane).0.fill(512);
        }
        (picture, MotionField::new(16, 16))
    });
    assert_eq!(generated, 2);
    let st_before_1 = rps.st_curr_before[1].unwrap();
    let st_after_0 = rps.st_curr_after[0].unwrap();
    assert_eq!(dpb.entries()[st_before_1].poc, 2);
    assert_eq!(dpb.entries()[st_after_0].poc, 12);
    assert_eq!(dpb.entries()[st_after_0].marking, Marking::ShortTerm);
}

fn header(
    nal_unit_type: u8,
    poc_lsb: u32,
    rps: MaterializedShortTermRefPicSet,
) -> PictureHeaderInfo {
    PictureHeaderInfo {
        nal_kind: NalKind::new(nal_unit_type),
        temporal_id: 0,
        layer_id: 0,
        no_rasl_output: nal_unit_type != NalKind::TRAIL_R,
        poc_lsb,
        max_poc_lsb: 256,
        short_term_rps: rps,
        long_term: Vec::new(),
    }
}

fn p_slice(num_pic_total_curr: u32, num_ref_idx_l0_active_minus1: u32) -> SliceRefParams {
    SliceRefParams {
        is_inter: true,
        is_b: false,
        num_ref_idx_l0_active_minus1,
        num_ref_idx_l1_active_minus1: 0,
        num_pic_total_curr,
        temporal_mvp_enabled: false,
        collocated_from_l0_flag: true,
        collocated_ref_idx: 0,
        curr_pic_ref_enabled: false,
    }
}

#[test]
fn the_sequence_state_generates_a_missing_reference_in_the_picture_format() {
    let mut state = PictureSequenceState::new();
    let cra = header(NalKind::CRA_NUT, 0, short_term(&[], &[]));
    let i_slice = SliceRefParams {
        is_inter: false,
        ..p_slice(0, 0)
    };
    let cra_state = state.begin_picture(&cra, &i_slice);
    state.store_picture(
        cra_state.poc,
        0,
        Picture::new(16, 16, 1, 8, 8),
        MotionField::new(16, 16),
    );
    // A trailing picture referencing POC 0 and POC −4, which was never
    // decoded.
    let trail = header(NalKind::TRAIL_R, 4, short_term(&[-4, -8], &[]));
    let slice = p_slice(2, 1);
    let mut ref_state = state.begin_picture(&trail, &slice);
    assert_eq!(ref_state.rps.st_curr_before[1], None);
    let generated = state
        .generate_unavailable_references(&trail, &mut ref_state, || Picture::new(16, 16, 1, 8, 8));
    assert_eq!(generated, 1);
    let missing = ref_state.rps.st_curr_before[1].unwrap();
    let picture = &state.dpb().entries()[missing].picture;
    assert_eq!(state.dpb().entries()[missing].poc, -4);
    assert!(picture.plane(Plane::Luma).iter().all(|&s| s == 128));
    assert!(picture.plane(Plane::Cr).iter().all(|&s| s == 128));

    // The slice's lists now resolve both references.
    let lists = state
        .slice_ref_state(&ref_state.rps, ref_state.poc.val, &slice, None, None)
        .ref_pic_lists
        .unwrap();
    assert_eq!(lists.list0, vec![Some(0), Some(missing)]);
}

#[test]
fn each_slice_applies_its_own_list_modification() {
    let mut state = PictureSequenceState::new();
    let idr = header(NalKind::IDR_N_LP, 0, short_term(&[], &[]));
    let i_slice = SliceRefParams {
        is_inter: false,
        ..p_slice(0, 0)
    };
    for (nal, lsb, rps) in [
        (NalKind::IDR_N_LP, 0, short_term(&[], &[])),
        (NalKind::TRAIL_R, 1, short_term(&[-1], &[])),
    ] {
        let h = PictureHeaderInfo {
            nal_kind: NalKind::new(nal),
            poc_lsb: lsb,
            no_rasl_output: nal == NalKind::IDR_N_LP,
            short_term_rps: rps,
            ..idr.clone()
        };
        let slice = if nal == NalKind::IDR_N_LP {
            i_slice
        } else {
            p_slice(1, 0)
        };
        let s = state.begin_picture(&h, &slice);
        state.store_picture(
            s.poc,
            0,
            Picture::new(16, 16, 1, 8, 8),
            MotionField::new(16, 16),
        );
    }
    // POC 2 references POC 1 (DPB index 1) and POC 0 (index 0).
    let trail = PictureHeaderInfo {
        nal_kind: NalKind::new(NalKind::TRAIL_R),
        poc_lsb: 2,
        no_rasl_output: false,
        short_term_rps: short_term(&[-1, -2], &[]),
        ..idr
    };
    let first = p_slice(2, 1);
    let ref_state = state.begin_picture(&trail, &first);
    let poc = ref_state.poc.val;
    let unmodified = state
        .slice_ref_state(&ref_state.rps, poc, &first, None, None)
        .ref_pic_lists
        .unwrap();
    assert_eq!(unmodified.list0, vec![Some(1), Some(0)]);
    // A second slice with three active entries and list_entry_l0 {1, 1, 0}.
    let second = p_slice(2, 2);
    let modified = state
        .slice_ref_state(&ref_state.rps, poc, &second, Some(&[1, 1, 0]), None)
        .ref_pic_lists
        .unwrap();
    assert_eq!(modified.list0, vec![Some(0), Some(0), Some(1)]);
}
