//! The H.264 software decoder against FFmpeg, frame for frame.
//!
//! Each `tests/fixtures/*.264` stream was encoded with x264 from an FFmpeg
//! test source, and its `.sha256` file lists the SHA-256 of every picture
//! FFmpeg decodes from it, as packed I420 in output order:
//!
//! ```text
//! ffmpeg -i NAME.264 -fps_mode passthrough -pix_fmt yuv420p -f framehash -hash sha256 -
//! ```
//!
//! Together they cover CAVLC and CABAC; Baseline, Main and High; P and B
//! slices with up to six references; spatial and temporal direct prediction;
//! explicit and implicit weighted prediction; the 8x8 transform; scaling
//! matrices; multiple slices with deblocking offsets; constrained intra
//! prediction with periodic intra refresh; frame cropping; and interlaced
//! MBAFF frames (`x264 --tff`) with CAVLC and CABAC, B-frames, temporal and
//! spatial direct prediction, weighted prediction and the 8x8 transform.
//!
//! Set `ZVIDLIB_H264_CONFORMANCE_DIR` to a directory of `NAME.264` bitstreams
//! with `NAME.yuv` reference decodes (such as the ITU-T H.264.1 conformance
//! suite with its reference YUV files) to check those too; that is what covers
//! field pictures, which x264 does not encode.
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
    let bytes: Vec<u8> = picture.planes.concat();
    sha256(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn check(name: &str, stream: &[u8], expected: &str) {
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
        #[test]
        fn $test() {
            check(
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
fn chroma_formats_other_than_4_2_0_are_refused() {
    assert!(refusal(include_bytes!("fixtures/refuse_422.264")).contains("4:2:2"));
}

#[test]
fn high_bit_depth_streams_are_refused() {
    assert!(refusal(include_bytes!("fixtures/refuse_10bit.264")).contains("10-bit"));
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
            // 4:2:2, high bit depth, FMO and similar streams are out of scope.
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
