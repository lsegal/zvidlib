use super::*;
use crate::ErrorKind;

fn coefficient(int: i32, frac: u32) -> Coefficient {
    Coefficient { int, frac }
}

fn unsigned(int: u32, frac: u32) -> UnsignedCoefficient {
    UnsignedCoefficient { int, frac }
}

fn dm(cmv29: Vec<ExtBlock>, cmv40: Option<Vec<ExtBlock>>) -> DmData {
    DmData {
        affected_dm_metadata_id: 0,
        current_dm_metadata_id: 0,
        scene_refresh_flag: 1,
        ycc_to_rgb_coef: [9574, 0, 13802, 9574, -1540, -5348, 9574, 17610, 0],
        ycc_to_rgb_offset: [1 << 24, 1 << 27, 1 << 27],
        rgb_to_lms_coef: [7222, 8771, 390, 2654, 12430, 1300, 0, 422, 15962],
        signal_eotf: 65535,
        signal_eotf_param0: 0,
        signal_eotf_param1: 0,
        signal_eotf_param2: 0,
        signal_bit_depth: 12,
        signal_color_space: 0,
        signal_chroma_format: 0,
        signal_full_range_flag: 1,
        source_min_pq: 7,
        source_max_pq: 3079,
        source_diagonal: 42,
        cmv29_blocks: cmv29,
        cmv40_blocks: cmv40,
    }
}

fn header(data_type: u8, residual: bool) -> RpuHeader {
    RpuHeader {
        rpu_type: 2,
        rpu_format: 18,
        vdr_rpu_profile: 1,
        vdr_rpu_level: 0,
        sequence_info: Some(SequenceInfo {
            chroma_resampling_explicit_filter_flag: false,
            coefficient_data_type: data_type,
            coefficient_log2_denom: if data_type == 0 { 23 } else { 0 },
            vdr_rpu_normalized_idc: 1,
            bl_video_full_range_flag: false,
            bit_depths: Some(BitDepths {
                bl_bit_depth_minus8: 2,
                // Extended mapping IDC 1 above a 10-bit enhancement layer.
                el_bit_depth_minus8: (1 << 8) | 2,
                vdr_bit_depth_minus8: 4,
                spatial_resampling_filter_flag: false,
                reserved_zero_3bits: 0,
                el_spatial_resampling_filter_flag: residual,
                disable_residual_flag: !residual,
            }),
        }),
        vdr_dm_metadata_present: true,
        prev_vdr_rpu_id: None,
    }
}

/// A dual-layer RPU with a residual: a two-piece polynomial luma curve,
/// MMR chroma and linear dead-zone NLQ, as profile 7 streams carry.
fn profile7_rpu(data_type: u8) -> Rpu {
    let frac = |v: u32| if data_type == 0 { v & 0x7F_FFFF } else { v };
    let c = |int: i32, f: u32| coefficient(if data_type == 0 { int } else { 0 }, frac(f));
    let u = |int: u32, f: u32| unsigned(if data_type == 0 { int } else { 0 }, frac(f));
    let luma = MappingComponent {
        pivot_deltas: vec![63, 400, 500],
        pieces: vec![
            MappingPiece::Polynomial {
                coefficients: vec![c(0, 12345), c(1, 0), c(-1, 777)],
            },
            MappingPiece::Polynomial {
                coefficients: vec![c(0, 3), c(1, 0x3F_0000)],
            },
        ],
    };
    let chroma = |seed: u32| MappingComponent {
        pivot_deltas: vec![0, 1023],
        pieces: vec![MappingPiece::Mmr {
            order_minus1: 2,
            constant: c(0, seed),
            coefficients: (0..3)
                .map(|row| {
                    let mut coefficients = [Coefficient::default(); 7];
                    for (i, coefficient) in coefficients.iter_mut().enumerate() {
                        *coefficient = c(i as i32 - 3, seed + row * 7 + i as u32);
                    }
                    coefficients
                })
                .collect(),
        }],
    };
    let nlq = NlqParams {
        nlq_offset: 512,
        vdr_in_max: u(1, 0x10_0000),
        linear_deadzone_slope: u(0, 0x40_0000),
        linear_deadzone_threshold: u(0, 0),
    };
    Rpu {
        header: header(data_type, true),
        mapping: Some(RpuMapping {
            vdr_rpu_id: 0,
            mapping_color_space: 0,
            mapping_chroma_format_idc: 0,
            components: [luma, chroma(100), chroma(200)],
            nlq_method_idc: Some(0),
            num_x_partitions_minus1: 0,
            num_y_partitions_minus1: 0,
            nlq: Some([nlq; 3]),
        }),
        dm: Some(dm(
            vec![
                ExtBlock::from_metadata(&DmLevel::Level1(Level1 {
                    min_pq: 0,
                    max_pq: 2828,
                    avg_pq: 1000,
                }))
                .unwrap(),
                // Level 4, which zvidlib keeps raw.
                ExtBlock::new(4, vec![0xAB, 0xCD, 0xE0]),
            ],
            None,
        )),
        trailing_bits: RawBits::default(),
    }
}

#[test]
fn profile7_mapping_and_nlq_round_trip() {
    for data_type in [0, 1] {
        let rpu = profile7_rpu(data_type);
        let bytes = rpu.to_bytes().unwrap();
        let parsed = Rpu::parse(&bytes).unwrap();
        assert_eq!(parsed, rpu, "coefficient_data_type {data_type}");
        assert_eq!(parsed.to_bytes().unwrap(), bytes);
        let mapping = parsed.mapping.unwrap();
        assert_eq!(mapping.components[0].pivots(), [63, 463, 963]);
        let depths = parsed.header.sequence_info.unwrap().bit_depths.unwrap();
        assert_eq!(depths.el_bit_depth(), 10);
    }
}

#[test]
fn an_rpu_reusing_the_previous_mapping_has_none() {
    let mut rpu = profile7_rpu(0);
    rpu.header.prev_vdr_rpu_id = Some(3);
    rpu.mapping = None;
    let parsed = Rpu::parse(&rpu.to_bytes().unwrap()).unwrap();
    assert_eq!(parsed.header.prev_vdr_rpu_id, Some(3));
    assert!(parsed.mapping.is_none());
    assert_eq!(parsed, rpu);
}

#[test]
fn an_rpu_without_display_management_round_trips() {
    let mut rpu = profile7_rpu(0);
    rpu.header.vdr_dm_metadata_present = false;
    rpu.dm = None;
    assert_eq!(Rpu::parse(&rpu.to_bytes().unwrap()).unwrap(), rpu);
}

#[test]
fn mismatched_structures_are_refused_on_write() {
    let mut rpu = profile7_rpu(0);
    rpu.header.prev_vdr_rpu_id = Some(0);
    assert_eq!(rpu.to_bytes().unwrap_err().kind(), ErrorKind::InvalidInput);
    let mut rpu = profile7_rpu(0);
    rpu.dm = None;
    assert_eq!(rpu.to_bytes().unwrap_err().kind(), ErrorKind::InvalidInput);
    let mut rpu = profile7_rpu(0);
    rpu.mapping.as_mut().unwrap().components[1].pieces.clear();
    assert_eq!(rpu.to_bytes().unwrap_err().kind(), ErrorKind::InvalidInput);
    let mut rpu = profile7_rpu(0);
    rpu.mapping.as_mut().unwrap().nlq = None;
    assert_eq!(rpu.to_bytes().unwrap_err().kind(), ErrorKind::InvalidInput);
}

#[test]
fn level8_optional_fields_follow_the_block_length() {
    let base = Level8 {
        target_display_index: 48,
        trim_slope: 2048,
        trim_offset: 2048,
        trim_power: 2048,
        trim_chroma_weight: 2048,
        trim_saturation_gain: 2048,
        ms_weight: 2048,
        ..Level8::default()
    };
    let steps = [
        (base, 10),
        (
            Level8 {
                target_mid_contrast: Some(2048),
                ..base
            },
            12,
        ),
        (
            Level8 {
                target_mid_contrast: Some(2048),
                clip_trim: Some(1000),
                ..base
            },
            13,
        ),
        (
            Level8 {
                target_mid_contrast: Some(2048),
                clip_trim: Some(1000),
                saturation_vector_field: Some([1, 2, 3, 4, 5, 6]),
                ..base
            },
            19,
        ),
        (
            Level8 {
                target_mid_contrast: Some(2048),
                clip_trim: Some(1000),
                saturation_vector_field: Some([1, 2, 3, 4, 5, 6]),
                hue_vector_field: Some([9, 8, 7, 6, 5, 4]),
                ..base
            },
            25,
        ),
    ];
    for (level8, length) in steps {
        let block = ExtBlock::from_metadata(&DmLevel::Level8(level8)).unwrap();
        assert_eq!(block.payload().len(), length);
        assert_eq!(block.metadata().unwrap(), DmLevel::Level8(level8));
    }
    let gap = Level8 {
        clip_trim: Some(1),
        ..base
    };
    assert_eq!(
        ExtBlock::from_metadata(&DmLevel::Level8(gap))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn setting_a_missing_level_appends_it_to_its_payload() {
    let mut rpu = profile7_rpu(0);
    let dm = rpu.dm.as_mut().unwrap();
    assert!(dm.level6().is_none() && dm.cmv40_blocks.is_none());
    let l6 = Level6 {
        max_display_mastering_luminance: 4000,
        min_display_mastering_luminance: 50,
        max_content_light_level: 0,
        max_frame_average_light_level: 0,
    };
    dm.set(DmLevel::Level6(l6)).unwrap();
    let l8 = Level8 {
        target_display_index: 1,
        ..Level8::default()
    };
    dm.set(DmLevel::Level8(l8)).unwrap();
    // A level 2 trim for a second target display is a second block.
    let trim = |target_max_pq| Level2 {
        target_max_pq,
        trim_slope: 2048,
        trim_offset: 2048,
        trim_power: 2048,
        trim_chroma_weight: 2048,
        trim_saturation_gain: 2048,
        ms_weight: -4096,
    };
    dm.set(DmLevel::Level2(trim(2081))).unwrap();
    dm.set(DmLevel::Level2(trim(2851))).unwrap();
    dm.set(DmLevel::Level2(Level2 {
        trim_power: 7,
        ..trim(2081)
    }))
    .unwrap();

    let parsed = Rpu::parse(&rpu.to_bytes().unwrap()).unwrap();
    let dm = parsed.dm.as_ref().unwrap();
    assert_eq!(dm.level6(), Some(l6));
    assert_eq!(dm.level8(), vec![l8]);
    assert_eq!(dm.cmv40_blocks.as_ref().unwrap().len(), 1);
    assert_eq!(
        dm.level2(),
        vec![
            Level2 {
                trim_power: 7,
                ..trim(2081)
            },
            trim(2851)
        ]
    );
    // The raw level 4 block is untouched.
    let raw = dm.ext_blocks().find(|b| b.level() == 4).unwrap();
    assert_eq!(raw.payload(), [0xAB, 0xCD, 0xE0]);
    assert_eq!(raw.metadata().unwrap(), DmLevel::Other);
}

#[test]
fn values_that_do_not_fit_their_fields_are_refused() {
    let mut dm = profile7_rpu(0).dm.unwrap();
    let too_big = DmLevel::Level1(Level1 {
        min_pq: 0,
        max_pq: 4096,
        avg_pq: 0,
    });
    assert_eq!(dm.set(too_big).unwrap_err().kind(), ErrorKind::InvalidInput);
    let l5 = DmLevel::Level5(Level5 {
        active_area_left_offset: 1 << 13,
        ..Level5::default()
    });
    assert_eq!(dm.set(l5).unwrap_err().kind(), ErrorKind::InvalidInput);
    let l2 = DmLevel::Level2(Level2 {
        ms_weight: 4096,
        ..Level2::default()
    });
    assert_eq!(dm.set(l2).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(
        dm.set(DmLevel::Other).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let mut block = ExtBlock::new(1, vec![0; 5]);
    assert_eq!(
        block
            .set_metadata(&DmLevel::Level6(Level6::default()))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn editing_a_block_in_place_keeps_its_padding_bits() {
    // A level 1 block of 5 bytes has 4 padding bits after its 36; set them.
    let mut block = ExtBlock::new(1, vec![0, 0, 0, 0, 0x0F]);
    let l1 = Level1 {
        min_pq: 1,
        max_pq: 2,
        avg_pq: 3,
    };
    block.set_metadata(&DmLevel::Level1(l1)).unwrap();
    assert_eq!(block.metadata().unwrap(), DmLevel::Level1(l1));
    assert_eq!(block.payload()[4] & 0x0F, 0x0F);
}

#[test]
fn level8_blocks_are_rewritten_at_every_length() {
    let base = Level8 {
        target_display_index: 1,
        trim_slope: 100,
        ms_weight: 200,
        ..Level8::default()
    };
    let mid = Level8 {
        target_mid_contrast: Some(300),
        ..base
    };
    let clip = Level8 {
        clip_trim: Some(400),
        ..mid
    };
    let saturation = Level8 {
        saturation_vector_field: Some([1, 2, 3, 4, 5, 6]),
        ..clip
    };
    let hue = Level8 {
        hue_vector_field: Some([6, 5, 4, 3, 2, 1]),
        ..saturation
    };
    let steps = [
        (base, 10),
        (mid, 12),
        (clip, 13),
        (saturation, 19),
        (hue, 25),
    ];
    for (from, _) in steps {
        for (to, length) in steps {
            let mut block = ExtBlock::from_metadata(&DmLevel::Level8(from)).unwrap();
            block.set_metadata(&DmLevel::Level8(to)).unwrap();
            assert_eq!(block.payload().len(), length);
            assert_eq!(block.metadata().unwrap(), DmLevel::Level8(to));
        }
    }
    // Rewriting a block of the same length keeps the bits after its fields.
    let mut padded = ExtBlock::from_metadata(&DmLevel::Level8(mid)).unwrap();
    let mut payload = padded.payload().to_vec();
    payload[11] |= 0x0F;
    padded = ExtBlock::new(8, payload);
    let edited = Level8 {
        target_mid_contrast: Some(301),
        ..mid
    };
    padded.set_metadata(&DmLevel::Level8(edited)).unwrap();
    assert_eq!(padded.metadata().unwrap(), DmLevel::Level8(edited));
    assert_eq!(padded.payload()[11] & 0x0F, 0x0F);
}

#[test]
fn other_levels_have_no_encoding() {
    let typed = [
        (DmLevel::Level1(Level1::default()), 1),
        (DmLevel::Level2(Level2::default()), 2),
        (DmLevel::Level5(Level5::default()), 5),
        (DmLevel::Level6(Level6::default()), 6),
        (DmLevel::Level8(Level8::default()), 8),
    ];
    for (metadata, level) in typed {
        assert_eq!(metadata.level(), Some(level));
        assert_eq!(ExtBlock::from_metadata(&metadata).unwrap().level(), level);
    }
    assert_eq!(DmLevel::Other.level(), None);
    assert_eq!(
        ExtBlock::from_metadata(&DmLevel::Other).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let mut block = ExtBlock::new(4, vec![0xAB]);
    assert_eq!(
        block.set_metadata(&DmLevel::Other).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(block.payload(), [0xAB]);
}

#[test]
fn setting_a_level_past_a_malformed_block_of_it_appends_a_new_one() {
    let short = ExtBlock::new(1, vec![0xFF]);
    let mut dm = dm(vec![short.clone()], None);
    let l1 = Level1 {
        min_pq: 1,
        max_pq: 2,
        avg_pq: 3,
    };
    dm.set(DmLevel::Level1(l1)).unwrap();
    assert_eq!(dm.cmv29_blocks.len(), 2);
    assert_eq!(dm.cmv29_blocks[0], short);
    assert_eq!(dm.level1(), Some(l1));
}

#[test]
fn a_short_typed_block_is_malformed() {
    let block = ExtBlock::new(6, vec![0; 7]);
    assert_eq!(
        block.metadata().unwrap_err().kind(),
        ErrorKind::MalformedMedia
    );
}

#[test]
fn trailing_bits_after_the_payloads_are_kept() {
    let mut rpu = profile7_rpu(0);
    rpu.dm.as_mut().unwrap().cmv40_blocks = Some(Vec::new());
    let aligned = rpu.to_bytes().unwrap();
    let mut parsed = Rpu::parse(&aligned).unwrap();
    // Whatever alignment the payloads left is kept as trailing bits, and a
    // stray byte after it survives too.
    let keep = parsed.trailing_bits.clone();
    let mut with_extra = keep.clone();
    let pad = (8 - keep.bit_len % 8) % 8;
    with_extra.bit_len = keep.bit_len + pad + 16;
    with_extra.bytes.resize(with_extra.bit_len.div_ceil(8), 0);
    let last = with_extra.bytes.len() - 1;
    with_extra.bytes[last] = 0x5A;
    parsed.trailing_bits = with_extra;
    let bytes = parsed.to_bytes().unwrap();
    assert_eq!(Rpu::parse(&bytes).unwrap().to_bytes().unwrap(), bytes);
}

#[test]
fn hevc_nal_units_escape_zero_runs() {
    // Long zero runs (the zero coefficients and offsets) need
    // emulation-prevention bytes in the NAL unit.
    let mut rpu = profile7_rpu(0);
    rpu.dm.as_mut().unwrap().ycc_to_rgb_offset = [0; 3];
    let nal = rpu.to_hevc_nal().unwrap();
    assert_eq!(&nal[..3], [0x7C, 0x01, 0x19]);
    assert!(nal.windows(3).all(|w| w[..2] != [0, 0] || w[2] >= 3));
    assert!(nal.windows(3).any(|w| w == [0, 0, 3]));
    assert_eq!(Rpu::from_hevc_nal(&nal).unwrap(), rpu);
    // Trailing zero bytes after the RBSP trailing bits are allowed.
    let mut padded = nal.clone();
    padded.extend([0, 0]);
    assert_eq!(Rpu::from_hevc_nal(&padded).unwrap(), rpu);

    let mut annex_b = vec![0, 0, 0, 1, 0x40, 0x01, 0x0C];
    annex_b.extend([0, 0, 1]);
    annex_b.extend(&nal);
    assert_eq!(hevc_annex_b_rpu(&annex_b).unwrap(), Some(rpu.clone()));
    let mut sample = Vec::new();
    for unit in [&[0x26, 0x01, 0xAF][..], &nal] {
        sample.extend((unit.len() as u16).to_be_bytes());
        sample.extend(unit);
    }
    assert_eq!(hevc_sample_rpu(&sample, 2).unwrap(), Some(rpu));
    assert_eq!(hevc_sample_rpu(&sample[..5], 2).unwrap(), None);
    assert_eq!(
        hevc_sample_rpu(&sample[..4], 2).unwrap_err().kind(),
        ErrorKind::MalformedMedia
    );
    assert_eq!(
        hevc_sample_rpu(&sample, 3).unwrap_err().kind(),
        ErrorKind::MalformedMedia
    );
}

#[test]
fn av1_metadata_obus_round_trip() {
    let rpu = profile7_rpu(0);
    let obu = rpu.to_av1_metadata_obu().unwrap();
    // A temporal delimiter before it, as a temporal unit starts.
    let mut temporal_unit = vec![0x12, 0x00];
    temporal_unit.extend(&obu);
    assert_eq!(
        av1_temporal_unit_rpu(&temporal_unit).unwrap(),
        Some(rpu.clone())
    );
    assert_eq!(av1_temporal_unit_rpu(&[0x12, 0x00]).unwrap(), None);

    let t35 = rpu.to_av1_t35().unwrap();
    assert_eq!(Rpu::from_av1_t35(&t35).unwrap(), rpu);
    // The OBU's trailing bits may come along.
    let mut with_trailing = t35.clone();
    with_trailing.push(0x80);
    assert_eq!(Rpu::from_av1_t35(&with_trailing).unwrap(), rpu);
}

#[test]
fn foreign_carriage_is_malformed() {
    let rpu = profile7_rpu(0);
    let mut nal = rpu.to_hevc_nal().unwrap();
    nal[0] = 39 << 1; // a prefix SEI
    assert_eq!(
        Rpu::from_hevc_nal(&nal).unwrap_err().kind(),
        ErrorKind::MalformedMedia
    );
    let mut t35 = rpu.to_av1_t35().unwrap();
    t35[2] = 0x3C; // another provider
    assert_eq!(
        Rpu::from_av1_t35(&t35).unwrap_err().kind(),
        ErrorKind::MalformedMedia
    );
    let mut t35 = rpu.to_av1_t35().unwrap();
    t35[7] ^= 0x08; // another EMDF key_id
    assert_eq!(
        Rpu::from_av1_t35(&t35).unwrap_err().kind(),
        ErrorKind::MalformedMedia
    );
    // An EMDF payload ID short of the extended range: 00 110 00010.
    let t35 = [
        0xB5,
        0x00,
        0x3B,
        0x00,
        0x00,
        0x08,
        0x00,
        0b0011_0000,
        0b1000_0000,
    ];
    assert_eq!(
        Rpu::from_av1_t35(&t35).unwrap_err().kind(),
        ErrorKind::MalformedMedia
    );
    assert!(Rpu::parse(&[]).is_err());
    assert!(Rpu::from_hevc_nal(&[0x7C]).is_err());
}

#[test]
fn unsupported_syntax_is_reported_as_such() {
    let bytes = |rpu: &Rpu| rpu.to_bytes().unwrap();
    let mut rpu = profile7_rpu(0);
    rpu.header.rpu_type = 1;
    assert_eq!(
        Rpu::parse(&bytes(&rpu)).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    let mut rpu = profile7_rpu(0);
    rpu.mapping.as_mut().unwrap().nlq_method_idc = Some(1);
    assert_eq!(
        Rpu::parse(&bytes(&rpu)).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
}

#[test]
fn truncations_and_bad_counts_fail_without_panicking() {
    let bytes = profile7_rpu(0).to_bytes().unwrap();
    for len in 0..bytes.len() {
        let mut truncated = bytes[..len].to_vec();
        if truncated.len() > 4 {
            let body = truncated.len() - 4;
            let crc = bits::crc32(&truncated[..body]);
            truncated[body..].copy_from_slice(&crc.to_be_bytes());
        }
        let _ = Rpu::parse(&truncated);
    }
    let mut rpu = profile7_rpu(0);
    rpu.mapping.as_mut().unwrap().components[0].pivot_deltas = vec![1; 10];
    rpu.mapping.as_mut().unwrap().components[0].pieces = (0..9)
        .map(|_| MappingPiece::Polynomial {
            coefficients: vec![Coefficient::default(); 2],
        })
        .collect();
    assert_eq!(rpu.to_bytes().unwrap_err().kind(), ErrorKind::InvalidInput);
}

/// EMDF `variable_bits(n)`, written the way the specification codes it.
fn write_variable_bits(w: &mut bits::BitWriter, n: u32, value: u32) {
    let mut groups = vec![value & ((1 << n) - 1)];
    let mut v = value >> n;
    while v > 0 {
        v -= 1;
        groups.push(v & ((1 << n) - 1));
        v >>= n;
    }
    for (i, group) in groups.iter().rev().enumerate() {
        w.u(n, *group);
        w.flag(i + 1 < groups.len());
    }
}

/// A Dolby Vision T.35 payload whose EMDF container codes
/// `emdf_payload_config()` with `config` and the payload size with `size`.
fn emdf_t35(
    config: impl FnOnce(&mut bits::BitWriter),
    size: impl FnOnce(&mut bits::BitWriter),
    payload: &[u8],
) -> Vec<u8> {
    let mut w = bits::BitWriter::new();
    w.u(2, 0); // emdf_version
    w.u(3, 6); // key_id
    w.u(5, 0x1F);
    write_variable_bits(&mut w, 5, 256 - 0x1F);
    config(&mut w);
    size(&mut w);
    w.bytes_bits(payload, payload.len() * 8);
    w.align();
    let mut t35 = vec![0xB5, 0x00, 0x3B, 0x00, 0x00, 0x08, 0x00];
    t35.extend(w.into_bytes());
    t35
}

fn payload_size(len: usize) -> impl FnOnce(&mut bits::BitWriter) {
    move |w: &mut bits::BitWriter| write_variable_bits(w, 8, len as u32)
}

#[test]
fn emdf_payload_config_optional_fields_are_skipped() {
    let rpu = profile7_rpu(0);
    let mut payload = rpu.to_bytes().unwrap();
    payload.push(0x80);

    // smploffste with its offset, duration, group ID and codec data, and
    // a payload that is not discarded: priority and proc_allowed follow.
    let t35 = emdf_t35(
        |w| {
            w.flag(true); // smploffste
            w.u(11, 0x5A5);
            w.flag(false);
            w.flag(true); // duratione
            write_variable_bits(w, 11, 3000);
            w.flag(true); // groupide
            write_variable_bits(w, 2, 6);
            w.flag(true); // codecdatae
            w.u(8, 0xC3);
            w.flag(false); // discard_unknown_payload
            w.u(7, 0x55);
        },
        payload_size(payload.len()),
        &payload,
    );
    assert_eq!(Rpu::from_av1_t35(&t35).unwrap(), rpu);

    // A frame-aligned payload without smploffste.
    let t35 = emdf_t35(
        |w| {
            w.u(4, 0);
            w.flag(false); // discard_unknown_payload
            w.flag(true); // payload_frame_aligned
            w.u(2, 0b11); // create_duplicate, remove_duplicate
            w.u(7, 0x2A);
        },
        payload_size(payload.len()),
        &payload,
    );
    assert_eq!(Rpu::from_av1_t35(&t35).unwrap(), rpu);

    // Neither: nothing follows payload_frame_aligned.
    let t35 = emdf_t35(
        |w| {
            w.u(4, 0);
            w.flag(false); // discard_unknown_payload
            w.flag(false); // payload_frame_aligned
        },
        payload_size(payload.len()),
        &payload,
    );
    assert_eq!(Rpu::from_av1_t35(&t35).unwrap(), rpu);
}

#[test]
fn emdf_payload_without_the_nal_trailing_byte_parses() {
    let rpu = profile7_rpu(0);
    let payload = rpu.to_bytes().unwrap();
    let config = |w: &mut bits::BitWriter| {
        w.u(4, 0);
        w.flag(true);
    };
    if payload.last() != Some(&0x80) {
        let t35 = emdf_t35(config, payload_size(payload.len()), &payload);
        assert_eq!(Rpu::from_av1_t35(&t35).unwrap(), rpu);
    }
    // A short payload, and one that ends in 0x80 but is no RPU either way.
    for junk in [&[0x80][..], &[1, 2, 3, 4, 5, 0x80]] {
        let t35 = emdf_t35(config, payload_size(junk.len()), junk);
        assert_eq!(
            Rpu::from_av1_t35(&t35).unwrap_err().kind(),
            ErrorKind::MalformedMedia
        );
    }
}

type SizeWriter = Box<dyn FnOnce(&mut bits::BitWriter)>;

#[test]
fn malformed_emdf_sizes_are_refused() {
    let config = |w: &mut bits::BitWriter| {
        w.u(4, 0);
        w.flag(true);
    };
    let payload = [0u8; 8];
    let cases: [(&str, SizeWriter); 3] = [
        (
            "EMDF payload is longer than the T.35 payload",
            Box::new(payload_size(payload.len() + 1)),
        ),
        (
            // More variable_bits groups than zvidlib reads.
            "EMDF value is too large",
            Box::new(|w: &mut bits::BitWriter| {
                for _ in 0..4 {
                    w.u(8, 0);
                    w.flag(true);
                }
            }),
        ),
        (
            // A value past u32.
            "EMDF value is too large",
            Box::new(|w: &mut bits::BitWriter| {
                for _ in 0..3 {
                    w.u(8, 0xFF);
                    w.flag(true);
                }
                w.u(8, 0);
                w.flag(false);
            }),
        ),
    ];
    for (message, size) in cases {
        let t35 = emdf_t35(config, size, &payload);
        let error = Rpu::from_av1_t35(&t35).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[test]
fn hevc_carriage_framing_errors() {
    // Type 62 units whose payload is not 0x19, RPU, 0x80.
    for nal in [
        &[0x7C, 0x01][..],
        &[0x7C, 0x01, 0x00, 0x80],
        &[0x7C, 0x01, 0x19, 0x7F],
    ] {
        assert_eq!(
            Rpu::from_hevc_nal(nal).unwrap_err().kind(),
            ErrorKind::MalformedMedia
        );
    }
    // A sample that ends inside a four-byte NAL length.
    assert_eq!(
        hevc_sample_rpu(&[0, 0, 0], 4).unwrap_err().kind(),
        ErrorKind::MalformedMedia
    );
    assert_eq!(hevc_sample_rpu(&[1, 0x26], 1).unwrap(), None);
    // Annex B access units without a type 62 unit.
    assert_eq!(hevc_annex_b_rpu(&[]).unwrap(), None);
    assert_eq!(
        hevc_annex_b_rpu(&[0, 0, 0, 1, 0x40, 0x01, 0x0C, 0, 0, 1, 0x26, 0x01]).unwrap(),
        None
    );
}

#[test]
fn av1_obu_walking() {
    let rpu = profile7_rpu(0);
    // A metadata OBU without a size field runs to the end of the unit.
    let mut unsized_obu = vec![5 << 3, 4];
    unsized_obu.extend(rpu.to_av1_t35().unwrap());
    unsized_obu.push(0x80);
    assert_eq!(av1_temporal_unit_rpu(&unsized_obu).unwrap(), Some(rpu));

    // Metadata OBUs that are not Dolby Vision T.35 payloads are skipped,
    // including one with an extension header.
    let others = [
        0x2A, 0x02, 0x01, 0x00, // HDR CLL metadata
        0x2E, 0x00, 0x03, 0x04, 0xB5, 0x00, // another T.35 provider
    ];
    assert_eq!(av1_temporal_unit_rpu(&others).unwrap(), None);

    for malformed in [
        &[0x2A, 0x10, 0x04][..], // size past the end of the unit
        &[0x2A, 0x80],           // size ends mid-leb128
        &[0x2A, 0x00],           // metadata OBU without a metadata_type
    ] {
        assert_eq!(
            av1_temporal_unit_rpu(malformed).unwrap_err().kind(),
            ErrorKind::MalformedMedia,
            "{malformed:02X?}"
        );
    }
}
