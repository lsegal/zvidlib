//! The H.264 software decoder against FFmpeg, frame for frame.
//!
//! Each `tests/fixtures/*.264` stream was encoded with x264 from an FFmpeg
//! test source, and its `.sha256` file lists the SHA-256 of every picture
//! FFmpeg decodes from it, as packed I420 (I422 for the 4:2:2 streams) in
//! output order:
//!
//! ```text
//! ffmpeg -i NAME.264 -fps_mode passthrough -pix_fmt yuv420p -f framehash -hash sha256 -
//! ```
//!
//! The `high10_*` streams are 10-bit High 10 and High 10 Intra streams
//! (`x264 --output-depth 10 --profile high10`), hashed the same way with
//! `-pix_fmt yuv420p10le`: their pictures' planes are little-endian 16-bit
//! samples, as FFmpeg's are. The `high422_*` and `mbaff422_*` streams
//! (`x264 --profile high422 --output-csp i422`) are 8-bit 4:2:2 streams
//! hashed with `-pix_fmt yuv422p`, and the `high422p10_*` streams 10-bit
//! 4:2:2 ones hashed with `-pix_fmt yuv422p10le`.
//!
//! Together they cover CAVLC and CABAC; Baseline, Main and High; P and B
//! slices with up to six references; spatial and temporal direct prediction;
//! explicit and implicit weighted prediction; the 8x8 transform; scaling
//! matrices; multiple slices with deblocking offsets; constrained intra
//! prediction with periodic intra refresh; frame cropping; and interlaced
//! MBAFF frames (`x264 --tff`) with CAVLC and CABAC, B-frames, temporal and
//! spatial direct prediction, weighted prediction and the 8x8 transform. The
//! 10-bit streams cover the same tools at the higher bit depth, including
//! very low QPs whose `QPY` is negative (`--qp 2` and `--qp 3`) and a high
//! QP with scaling matrices, slices and deblocking offsets.
//!
//! The `*mono*` fixtures are monochrome (4:0:0) High-profile streams,
//! encoded with `x264 --output-csp i400`. Their `.sha256` files hash FFmpeg's
//! luma alone, since FFmpeg's `gray` conversion rescales the range:
//!
//! ```text
//! ffmpeg -i NAME.264 -fps_mode passthrough -vf extractplanes=y -f framehash -hash sha256 -
//! ```
//!
//! and the decoder's chroma planes must be neutral (128), as FFmpeg's are.
//!
//! Set `ZVIDLIB_H264_CONFORMANCE_DIR` to a directory of `NAME.264` bitstreams
//! with `NAME.yuv` reference decodes (such as the ITU-T H.264.1 conformance
//! suite with its reference YUV files) to check those too; that is what covers
//! field pictures, which x264 does not encode. 10-bit references are
//! `yuv420p10le`, such as FFmpeg's decode of the suite's 10-bit 4:2:0
//! streams: `FREH10-1` and `FREH10-2` (High 10) in its FRExt set and
//! `PPH10I1` to `PPH10I7` (High 10 Intra) in its professional profiles set.
//! 4:2:2 references are `yuv422p` or `yuv422p10le`, such as FFmpeg's decode
//! of the suite's `Hi422` and `PPH422` streams.
#![cfg(not(target_arch = "wasm32"))]

use zvidlib_container::conformance::sha256;
use zvidlib_h264::{DecodedPicture, H264Decoder, H264Error};

/// The NAL units of an Annex B byte stream.
fn nal_units(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i..i + 3] == [0, 0, 1] {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    starts
        .iter()
        .enumerate()
        .map(|(k, &start)| {
            let mut end = starts.get(k + 1).map_or(data.len(), |&next| next - 3);
            while end > start && data[end - 1] == 0 {
                end -= 1;
            }
            &data[start..end]
        })
        .collect()
}

fn decode(units: &[&[u8]]) -> Result<Vec<DecodedPicture>, H264Error> {
    let mut decoder = H264Decoder::new();
    let mut pictures = Vec::new();
    for unit in units {
        decoder.decode_nal(unit)?;
        pictures.extend(decoder.take_output());
    }
    decoder.flush()?;
    pictures.extend(decoder.take_output());
    Ok(pictures)
}

fn digest(picture: &DecodedPicture) -> String {
    hex(&sha256(&picture.planes.concat()))
}

fn check(name: &str, stream: &[u8], expected: &str) {
    check_with(name, stream, expected, digest);
}

/// Checks a monochrome stream: its luma against FFmpeg's, and its chroma
/// planes for the neutral value that makes it convert to gray.
fn check_monochrome(name: &str, stream: &[u8], expected: &str) {
    check_with(name, stream, expected, |picture| {
        assert!(
            picture.planes[1..]
                .iter()
                .flatten()
                .all(|&sample| sample == 128),
            "{name}: chroma is not neutral"
        );
        hex(&sha256(&picture.planes[0]))
    });
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn check_with(
    name: &str,
    stream: &[u8],
    expected: &str,
    digest: impl Fn(&DecodedPicture) -> String,
) {
    let expected: Vec<&str> = expected.lines().collect();
    let pictures = decode(&nal_units(stream)).unwrap_or_else(|error| panic!("{name}: {error}"));
    assert_eq!(pictures.len(), expected.len(), "{name}: picture count");
    for (index, (picture, want)) in pictures.iter().zip(&expected).enumerate() {
        assert_eq!(
            digest(picture),
            *want,
            "{name}: picture {index} differs from FFmpeg"
        );
    }
}

macro_rules! reference_test {
    ($test:ident, $name:literal) => {
        reference_test!($test, $name, check);
    };
    ($test:ident, $name:literal, $check:ident) => {
        #[test]
        fn $test() {
            $check(
                $name,
                include_bytes!(concat!("fixtures/", $name, ".264")),
                include_str!(concat!("fixtures/", $name, ".sha256")),
            );
        }
    };
}

reference_test!(
    baseline_cavlc_with_multiple_references,
    "baseline_cavlc_multiref"
);
reference_test!(
    main_cavlc_with_b_frames_and_temporal_direct,
    "main_cavlc_bframes"
);
reference_test!(
    main_cabac_with_b_pyramid_and_spatial_direct,
    "main_cabac_spatial_direct"
);
reference_test!(
    main_cabac_with_temporal_direct_and_implicit_weights,
    "main_cabac_temporal_implicit"
);
reference_test!(
    high_cabac_with_8x8_transform_and_explicit_weights,
    "high_cabac_8x8_weighted"
);
reference_test!(high_cavlc_with_8x8_transform, "high_cavlc_8x8");
reference_test!(
    high_with_scaling_matrices_slices_and_deblocking_offsets,
    "high_cqm_slices_deblock"
);
reference_test!(
    main_with_constrained_intra_and_intra_refresh,
    "main_constrained_intra_refresh"
);
reference_test!(high_with_frame_cropping, "high_cropped_318x182");
reference_test!(
    mbaff_main_cavlc_with_b_frames_and_temporal_direct,
    "mbaff_main_cavlc_bframes"
);
reference_test!(
    mbaff_main_cabac_with_b_pyramid_temporal_direct_and_weights,
    "mbaff_main_cabac_temporal_weighted"
);
reference_test!(
    mbaff_high_cabac_with_spatial_direct_and_8x8_transform,
    "mbaff_high_cabac_spatial_8x8"
);
reference_test!(
    monochrome_high_cabac_with_b_pyramid_weights_and_odd_cropping,
    "high_mono_cabac_175x143",
    check_monochrome
);
reference_test!(
    monochrome_high_cavlc_with_temporal_direct_and_weights,
    "high_mono_cavlc_175x143",
    check_monochrome
);
reference_test!(
    monochrome_mbaff_high_cabac_with_temporal_direct,
    "mbaff_high_mono_cabac",
    check_monochrome
);

// One non-reference B-frame between P-frames that keep three references: the
// decoded picture buffer is full of reference frames when each B-frame is
// stored, so the B-frame must leave for output rather than evict one.
reference_test!(
    high_with_single_b_frames_and_a_full_picture_buffer,
    "high_single_bframe_full_dpb"
);
reference_test!(
    high10_cavlc_with_b_frames_weights_and_8x8_transform,
    "high10_cavlc_bframes"
);
reference_test!(
    high10_cabac_with_b_pyramid_and_a_negative_luma_qp,
    "high10_cabac_low_qp"
);
reference_test!(high10_cavlc_with_a_negative_luma_qp, "high10_cavlc_low_qp");
reference_test!(
    high10_cabac_with_scaling_matrices_slices_and_deblocking_offsets,
    "high10_cabac_cqm_slices"
);
reference_test!(high10_intra_cavlc, "high10_intra_cavlc");
reference_test!(high10_mbaff_cabac_with_spatial_direct, "high10_mbaff_cabac");
reference_test!(
    high10_mbaff_cavlc_with_temporal_direct,
    "high10_mbaff_cavlc"
);

reference_test!(
    high422_cavlc_with_8x8_transform_b_frames_and_temporal_direct,
    "high422_cavlc_8x8_bframes"
);
reference_test!(
    high422_cabac_with_spatial_direct_and_weighted_prediction,
    "high422_cabac_spatial_weighted"
);
reference_test!(
    high422_with_scaling_matrices_slices_deblocking_offsets_and_chroma_qp_offset,
    "high422_cqm_slices_deblock"
);
reference_test!(
    high422_with_constrained_intra_and_intra_refresh,
    "high422_constrained_intra_refresh"
);
reference_test!(high422_with_frame_cropping, "high422_cropped_318x180");
reference_test!(
    mbaff422_cavlc_with_b_frames_and_temporal_direct,
    "mbaff422_cavlc_bframes"
);
reference_test!(
    mbaff422_cabac_with_8x8_transform_and_weighted_prediction,
    "mbaff422_cabac_8x8_weighted"
);

reference_test!(
    high422p10_cavlc_with_b_frames_and_temporal_direct,
    "high422p10_cavlc_bframes"
);
reference_test!(
    high422p10_mbaff_cabac_with_weighted_prediction,
    "high422p10_mbaff_cabac"
);
reference_test!(high422p10_intra_cabac, "high422p10_intra_cabac");

#[test]
fn high10_pictures_carry_their_bit_depth_and_16_bit_planes() {
    let units = nal_units(include_bytes!("fixtures/high10_intra_cavlc.264"));
    let pictures = decode(&units).unwrap();
    let picture = &pictures[0];
    assert_eq!(picture.bit_depth, 10);
    let (width, height) = (picture.width as usize, picture.height as usize);
    assert_eq!(picture.planes[0].len(), width * height * 2);
    assert_eq!(
        picture.planes[1].len(),
        width.div_ceil(2) * height.div_ceil(2) * 2
    );
    // Every sample fits in 10 bits, and some use more than 8.
    let samples: Vec<u16> = picture.planes[0]
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    assert!(samples.iter().all(|&sample| sample < 1024));
    assert!(samples.iter().any(|&sample| sample > 255));
    let eight_bit = decode(&nal_units(include_bytes!("fixtures/high_cavlc_8x8.264"))).unwrap();
    assert_eq!(eight_bit[0].bit_depth, 8);
}

#[test]
fn decoding_from_a_later_idr_picture_matches_decoding_from_the_start() {
    // The stream has an IDR picture every 12 frames and no B-frames.
    let units = nal_units(include_bytes!("fixtures/baseline_cavlc_multiref.264"));
    let full = decode(&units).unwrap();
    let parameter_sets: Vec<&[u8]> = units
        .iter()
        .copied()
        .filter(|unit| matches!(unit[0] & 0x1F, 7 | 8))
        .collect();
    let second_idr = units
        .iter()
        .enumerate()
        .filter(|(_, unit)| unit[0] & 0x1F == 5)
        .nth(1)
        .map(|(index, _)| index)
        .unwrap();
    let mut resumed = parameter_sets;
    resumed.extend_from_slice(&units[second_idr..]);
    let tail = decode(&resumed).unwrap();
    assert_eq!(tail.len(), 12);
    assert_eq!(tail, full[12..]);
}

fn refusal(stream: &[u8]) -> String {
    match decode(&nal_units(stream)) {
        Err(H264Error::Unsupported(message)) => message,
        other => panic!("expected an unsupported-stream error, got {other:?}"),
    }
}

#[test]
fn chroma_formats_other_than_4_2_0_4_2_2_and_4_0_0_are_refused() {
    assert!(refusal(include_bytes!("fixtures/refuse_444.264")).contains("4:4:4"));
}

#[test]
fn conformance_directory_matches_its_reference_decodes() {
    let Some(dir) = std::env::var_os("ZVIDLIB_H264_CONFORMANCE_DIR") else {
        return;
    };
    let mut checked = 0;
    let mut entries: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().collect();
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let path = entry.path();
        if path.extension().is_none_or(|ext| ext != "264") {
            continue;
        }
        let reference = path.with_extension("yuv");
        let Ok(expected) = std::fs::read(&reference) else {
            continue;
        };
        let stream = std::fs::read(&path).unwrap();
        let name = path.display();
        let pictures = match decode(&nal_units(&stream)) {
            Ok(pictures) => pictures,
            // 4:4:4, bit depths above 10, FMO and similar streams are out of
            // scope.
            Err(H264Error::Unsupported(_)) => continue,
            Err(error) => panic!("{name}: {error}"),
        };
        let decoded: Vec<u8> = pictures.iter().flat_map(|p| p.planes.concat()).collect();
        assert!(
            decoded == expected,
            "{name} differs from its reference decode"
        );
        checked += 1;
    }
    assert!(
        checked > 0,
        "no conformance bitstreams with references were found"
    );
}
