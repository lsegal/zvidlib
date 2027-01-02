use super::color::{invert, pq_eotf, pq_inverse_eotf, tables};
use super::curves::Curves;
use super::*;
use crate::dolby_vision::{
    BitDepths, Coefficient, DmData, MappingComponent, MappingPiece, RawBits, RpuHeader, RpuMapping,
    SequenceInfo,
};

const DENOM: u32 = 16;

fn c(value: f64) -> Coefficient {
    let scaled = (value * f64::from(1u32 << DENOM)).round() as i64;
    Coefficient {
        int: (scaled >> DENOM) as i32,
        frac: (scaled & ((1 << DENOM) - 1)) as u32,
    }
}

fn polynomial(coefficients: &[f64]) -> MappingPiece {
    MappingPiece::Polynomial {
        coefficients: coefficients.iter().map(|v| c(*v)).collect(),
    }
}

fn component(pivots: &[u32], pieces: Vec<MappingPiece>) -> MappingComponent {
    let mut previous = 0;
    MappingComponent {
        pivot_deltas: pivots
            .iter()
            .map(|pivot| {
                let delta = pivot - previous;
                previous = *pivot;
                delta
            })
            .collect(),
        pieces,
    }
}

/// An identity IPT to LMS matrix with no offsets, and an identity RGB to
/// LMS matrix: reconstruction is then the PQ round trip alone.
fn identity_dm() -> DmData {
    DmData {
        affected_dm_metadata_id: 0,
        current_dm_metadata_id: 0,
        scene_refresh_flag: 0,
        ycc_to_rgb_coef: [8192, 0, 0, 0, 8192, 0, 0, 0, 8192],
        ycc_to_rgb_offset: [0; 3],
        rgb_to_lms_coef: [16384, 0, 0, 0, 16384, 0, 0, 0, 16384],
        signal_eotf: 65535,
        signal_eotf_param0: 0,
        signal_eotf_param1: 0,
        signal_eotf_param2: 0,
        signal_bit_depth: 12,
        signal_color_space: 0,
        signal_chroma_format: 0,
        signal_full_range_flag: 1,
        source_min_pq: 0,
        source_max_pq: 4095,
        source_diagonal: 42,
        cmv29_blocks: Vec::new(),
        cmv40_blocks: None,
    }
}

fn header(profile: u8, prev: Option<u32>) -> RpuHeader {
    RpuHeader {
        rpu_type: 2,
        rpu_format: 18,
        vdr_rpu_profile: profile,
        vdr_rpu_level: 0,
        sequence_info: Some(SequenceInfo {
            chroma_resampling_explicit_filter_flag: false,
            coefficient_data_type: 0,
            coefficient_log2_denom: DENOM,
            vdr_rpu_normalized_idc: 1,
            bl_video_full_range_flag: true,
            bit_depths: Some(BitDepths {
                bl_bit_depth_minus8: 2,
                el_bit_depth_minus8: 2,
                vdr_bit_depth_minus8: 4,
                spatial_resampling_filter_flag: false,
                reserved_zero_3bits: 0,
                el_spatial_resampling_filter_flag: false,
                disable_residual_flag: true,
            }),
        }),
        vdr_dm_metadata_present: true,
        prev_vdr_rpu_id: prev,
    }
}

/// An RPU mapping every component through `components`, with `dm`.
fn rpu(id: u32, components: [MappingComponent; 3], dm: Option<DmData>) -> Rpu {
    let mut header = header(0, None);
    header.vdr_dm_metadata_present = dm.is_some();
    Rpu {
        header,
        mapping: Some(RpuMapping {
            vdr_rpu_id: id,
            mapping_color_space: 0,
            mapping_chroma_format_idc: 0,
            components,
            nlq_method_idc: None,
            num_x_partitions_minus1: 0,
            num_y_partitions_minus1: 0,
            nlq: None,
        }),
        dm,
        trailing_bits: RawBits::default(),
    }
}

fn identity_components() -> [MappingComponent; 3] {
    std::array::from_fn(|_| component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]))
}

fn reuse(prev: u32, dm: Option<DmData>) -> Rpu {
    let mut header = header(0, Some(prev));
    header.vdr_dm_metadata_present = dm.is_some();
    Rpu {
        header,
        mapping: None,
        dm,
        trailing_bits: RawBits::default(),
    }
}

fn curves(components: [MappingComponent; 3]) -> Curves {
    let rpu = rpu(0, components, None);
    Curves::new(&rpu, &rpu.mapping.as_ref().unwrap().components).unwrap()
}

/// A flat `Yuv420p10` frame.
fn frame(width: u32, height: u32, [y, u, v]: [u16; 3]) -> VideoFrame {
    let (w, h) = (width as usize, height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let fill = |value: u16, count: usize| value.to_le_bytes().repeat(count);
    VideoFrame::new(
        VideoDimensions::new(width, height, &Limits::default()).unwrap(),
        PixelFormat::Yuv420p10,
        ColorRange::Full,
        vec![
            Plane {
                data: fill(y, w * h),
                stride: w * 2,
            },
            Plane {
                data: fill(u, cw * ch),
                stride: cw * 2,
            },
            Plane {
                data: fill(v, cw * ch),
                stride: cw * 2,
            },
        ],
        &Limits::default(),
    )
    .unwrap()
}

fn samples(frame: &VideoFrame, plane: usize) -> Vec<u16> {
    frame.planes[plane]
        .data
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

#[test]
fn a_polynomial_curve_picks_its_piece_by_pivot_and_clamps() {
    let curve = &curves([
        component(
            &[100, 512, 900],
            vec![polynomial(&[0.1, 0.5]), polynomial(&[0.0, 0.2, 0.5])],
        ),
        component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
        component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
    ])
    .luma;
    let at = |code: u16| f64::from(curve[usize::from(code)]);
    let x = |code: f64| code / 1023.0;
    // Below the first pivot, the value is the first pivot's.
    assert!((at(0) - (0.1 + 0.5 * x(100.0))).abs() < 1e-5);
    assert!((at(300) - (0.1 + 0.5 * x(300.0))).abs() < 1e-5);
    // From the middle pivot on, the second piece.
    let second = |v: f64| 0.2 * x(v) + 0.5 * x(v) * x(v);
    assert!((at(512) - second(512.0)).abs() < 1e-5);
    assert!((at(700) - second(700.0)).abs() < 1e-5);
    // Above the last pivot, the last pivot's value.
    assert!((at(1023) - second(900.0)).abs() < 1e-5);
}

#[test]
fn mapped_values_are_clamped_to_the_signal_range() {
    let curve = &curves([
        component(&[0, 1023], vec![polynomial(&[-0.5, 3.0])]),
        component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
        component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
    ])
    .luma;
    assert_eq!(curve[0], 0.0);
    assert_eq!(curve[1023], 1.0);
}

#[test]
fn mmr_sums_every_order_of_the_seven_cross_terms() {
    let rows = [
        [0.01, 0.5, 0.02, 0.03, 0.04, 0.05, 0.06],
        [0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13],
        [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07],
    ];
    let mmr = MappingPiece::Mmr {
        order_minus1: 2,
        constant: c(0.1),
        coefficients: rows.iter().map(|row| row.map(c)).collect(),
    };
    let chroma = component(&[0, 1023], vec![mmr]);
    let curves = curves([
        component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
        chroma.clone(),
        chroma,
    ]);
    let (y, u, v) = (0.4f64, 0.6f64, 0.3f64);
    let terms = [y, u, v, y * u, y * v, u * v, y * u * v];
    let mut expected = 0.1;
    for (order, row) in rows.iter().enumerate() {
        for (coefficient, term) in row.iter().zip(terms) {
            expected += coefficient * term.powi(order as i32 + 1);
        }
    }
    let got = curves.chroma[0].map(u as f32, [y as f32, u as f32, v as f32]);
    assert!(
        (f64::from(got) - expected).abs() < 1e-4,
        "{got} for {expected}"
    );
}

#[test]
fn floating_point_coefficients_are_read_as_ieee_754_bits() {
    let mut rpu = rpu(0, identity_components(), None);
    let sequence = rpu.header.sequence_info.as_mut().unwrap();
    sequence.coefficient_data_type = 1;
    sequence.coefficient_log2_denom = 0;
    let float = |v: f32| Coefficient {
        int: 0,
        frac: v.to_bits(),
    };
    rpu.mapping.as_mut().unwrap().components[0] = component(
        &[0, 1023],
        vec![MappingPiece::Polynomial {
            coefficients: vec![float(0.25), float(0.5)],
        }],
    );
    let curves = Curves::new(&rpu, &rpu.mapping.as_ref().unwrap().components).unwrap();
    assert!((curves.luma[1023] - 0.75).abs() < 1e-6);
}

#[test]
fn negative_fixed_point_coefficients_keep_their_fraction_positive() {
    assert_eq!(c(-0.25).int, -1);
    let curves = curves([
        component(&[0, 1023], vec![polynomial(&[0.5, -0.25])]),
        component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
        component(&[0, 1023], vec![polynomial(&[0.0, 1.0])]),
    ]);
    assert!((curves.luma[1023] - 0.25).abs() < 1e-5);
}

#[test]
fn luma_mapped_by_mmr_and_other_base_layers_are_unsupported() {
    let mut components = identity_components();
    components[0] = component(
        &[0, 1023],
        vec![MappingPiece::Mmr {
            order_minus1: 0,
            constant: c(0.0),
            coefficients: vec![[c(1.0); 7]],
        }],
    );
    let error = Profile5Reshaping::from_rpu(&rpu(0, components, Some(identity_dm()))).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);

    let mut eight_bit = rpu(0, identity_components(), Some(identity_dm()));
    let depths = eight_bit.header.sequence_info.as_mut().unwrap();
    depths.bit_depths.as_mut().unwrap().bl_bit_depth_minus8 = 0;
    assert!(!is_profile5_rpu(&eight_bit));
    let error = Profile5Reshaping::from_rpu(&eight_bit).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);

    let mut residual = rpu(0, identity_components(), Some(identity_dm()));
    let depths = residual.header.sequence_info.as_mut().unwrap();
    depths.bit_depths.as_mut().unwrap().disable_residual_flag = false;
    assert!(!is_profile5_rpu(&residual));
    assert_eq!(
        Profile5Reshaping::from_rpu(&residual).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
}

#[test]
fn profile_5_is_told_apart_from_profile_8() {
    let mut rpu = rpu(0, identity_components(), Some(identity_dm()));
    assert!(is_profile5_rpu(&rpu));
    rpu.header.vdr_rpu_profile = 1;
    assert!(!is_profile5_rpu(&rpu));
    rpu.header.vdr_rpu_profile = 0;
    rpu.header
        .sequence_info
        .as_mut()
        .unwrap()
        .bl_video_full_range_flag = false;
    assert!(!is_profile5_rpu(&rpu));
    rpu.header.sequence_info = None;
    assert!(!is_profile5_rpu(&rpu));
}

#[test]
fn a_reused_rpu_takes_the_named_mapping_and_the_last_matrices() {
    let mut reshaper = Profile5Reshaper::new();
    // Nothing to reuse yet.
    let error = reshaper.resolve(&reuse(3, None)).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    let error = reshaper
        .resolve(&rpu(0, identity_components(), None))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);

    let mut halved = identity_components();
    halved[0] = component(&[0, 1023], vec![polynomial(&[0.0, 0.5])]);
    let first = reshaper
        .resolve(&rpu(3, halved, Some(identity_dm())))
        .unwrap();
    reshaper
        .resolve(&rpu(4, identity_components(), None))
        .unwrap();
    let reused = reshaper.resolve(&reuse(3, None)).unwrap();
    assert!(Arc::ptr_eq(&first.curves, &reused.curves));
    assert!(Arc::ptr_eq(&first.matrices, &reused.matrices));

    let error = reshaper.resolve(&reuse(16, None)).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    let error = reshaper
        .resolve(&rpu(16, identity_components(), Some(identity_dm())))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    let mut neither = reuse(0, None);
    neither.header.prev_vdr_rpu_id = None;
    assert_eq!(
        reshaper.resolve(&neither).unwrap_err().kind(),
        ErrorKind::MalformedMedia
    );
}

#[test]
fn a_singular_rgb_to_lms_matrix_is_malformed() {
    let mut dm = identity_dm();
    dm.rgb_to_lms_coef = [16384, 0, 0, 16384, 0, 0, 0, 0, 16384];
    let error = Profile5Reshaping::from_rpu(&rpu(0, identity_components(), Some(dm))).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
}

#[test]
fn matrix_inversion_inverts() {
    let m = [2.0, 1.0, 0.5, 0.25, 3.0, 1.0, 0.0, 0.5, 4.0];
    let inverse = invert(m).unwrap();
    for row in 0..3 {
        for column in 0..3 {
            let product: f64 = (0..3)
                .map(|k| m[row * 3 + k] * inverse[k * 3 + column])
                .sum();
            let identity = if row == column { 1.0 } else { 0.0 };
            assert!((product - identity).abs() < 1e-12);
        }
    }
}

#[test]
fn the_pq_tables_follow_st_2084() {
    let tables = tables();
    for step in 0..=1000 {
        let code = f64::from(step) / 1000.0;
        let linear = pq_eotf(code);
        let table = f64::from(tables.eotf(code as f32));
        assert!(
            (table - linear).abs() <= 2e-4 * linear.max(1e-3),
            "EOTF at {code}"
        );
        let back = f64::from(tables.inverse_eotf(linear as f32));
        assert!((back - code).abs() < 2e-4, "inverse EOTF at {code}: {back}");
    }
    // 100 cd/m² is PQ code value 0.508.
    assert!((pq_inverse_eotf(0.01) - 0.508).abs() < 1e-3);
}

#[test]
fn identity_curves_and_matrices_round_trip_the_pq_signal() {
    let reshaping =
        Profile5Reshaping::from_rpu(&rpu(0, identity_components(), Some(identity_dm()))).unwrap();
    // A gray of PQ code value 0.5, and 0.5 chroma: all three LMS = RGB components 0.5.
    let gray = (0.5f32 * 1023.0).round() as u16;
    for (width, height) in [(4, 2), (5, 3)] {
        let input = frame(width, height, [gray, gray, gray]);
        let yuv = reshaping
            .apply(
                &input,
                PixelFormat::Yuv420p10,
                ColorRange::Limited,
                &Limits::default(),
            )
            .unwrap();
        assert_eq!(yuv.color_range, ColorRange::Limited);
        let expected_y = (64.0 + 876.0 * f32::from(gray) / 1023.0).round() as u16;
        assert!(samples(&yuv, 0).iter().all(|y| y.abs_diff(expected_y) <= 1));
        assert!(samples(&yuv, 1).iter().all(|c| c.abs_diff(512) <= 1));
        assert!(samples(&yuv, 2).iter().all(|c| c.abs_diff(512) <= 1));
        assert_eq!(yuv.planes[1].stride, width.div_ceil(2) as usize * 2);

        let full = reshaping
            .apply(
                &input,
                PixelFormat::Yuv420p10,
                ColorRange::Full,
                &Limits::default(),
            )
            .unwrap();
        assert_eq!(full.color_range, ColorRange::Full);
        assert!(samples(&full, 0).iter().all(|y| y.abs_diff(gray) <= 1));
        assert!(samples(&full, 1).iter().all(|c| c.abs_diff(512) <= 1));

        let rgba = reshaping
            .apply(
                &input,
                PixelFormat::Rgba8,
                ColorRange::Limited,
                &Limits::default(),
            )
            .unwrap();
        assert_eq!(rgba.color_range, ColorRange::Full);
        for pixel in rgba.planes[0].data.chunks_exact(4) {
            assert!(pixel[..3].iter().all(|v| v.abs_diff(128) <= 1), "{pixel:?}");
            assert_eq!(pixel[3], 255);
        }
    }
}

#[test]
fn apply_refuses_other_formats_and_oversized_work() {
    let reshaping =
        Profile5Reshaping::from_rpu(&rpu(0, identity_components(), Some(identity_dm()))).unwrap();
    let input = frame(4, 4, [512, 512, 512]);
    let error = reshaping
        .apply(
            &input,
            PixelFormat::Bgra8,
            ColorRange::Limited,
            &Limits::default(),
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    let rgba = reshaping
        .apply(
            &input,
            PixelFormat::Rgba8,
            ColorRange::Limited,
            &Limits::default(),
        )
        .unwrap();
    let error = reshaping
        .apply(
            &rgba,
            PixelFormat::Rgba8,
            ColorRange::Limited,
            &Limits::default(),
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    let limits = Limits {
        max_allocation_bytes: 16,
        ..Limits::default()
    };
    let error = reshaping
        .apply(&input, PixelFormat::Yuv420p10, ColorRange::Limited, &limits)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}

#[test]
fn a_mapping_without_sequence_info_or_bit_depths_is_malformed() {
    let components = identity_components();
    let mut no_depths = rpu(0, identity_components(), None);
    no_depths.header.sequence_info.as_mut().unwrap().bit_depths = None;
    let error = Curves::new(&no_depths, &components).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);

    let mut no_sequence = no_depths;
    no_sequence.header.sequence_info = None;
    let error = Curves::new(&no_sequence, &components).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
}

#[test]
fn a_curve_needs_one_piece_per_pair_of_pivots() {
    let rpu = rpu(0, identity_components(), None);
    let bad = [
        || component(&[0], Vec::new()),
        || component(&[0, 512, 1023], vec![polynomial(&[0.0, 1.0])]),
    ];
    // Luma and both chroma components are checked.
    for make in bad {
        for slot in 0..3 {
            let mut components = identity_components();
            components[slot] = make();
            let error = Curves::new(&rpu, &components).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::MalformedMedia);
        }
    }
}
