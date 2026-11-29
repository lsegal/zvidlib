//! The native AV1 inter decoder against a standardized vector: an inter stream
//! with `show_existing_frame` matches its canonical digest, and the reference
//! store stays bounded by `Limits`.

use zvidlib_av1::Av1InterDecoder;
use zvidlib_container::FrameDigest;
use zvidlib_core::{ErrorKind, Limits};

fn vector() -> Vec<u8> {
    let hex = include_str!("fixtures/av1_inter_show_existing_16x16.hex").trim();
    hex.as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

#[path = "support/obu.rs"]
mod obu;
use obu::temporal_units;

#[test]
fn standardized_inter_and_show_existing_vector_matches_canonical_digest() {
    // This low-overhead OBU sequence is generated from the normative AV1
    // syntax tables and independently decoded by FFmpeg/libdav1d. It contains
    // a key frame, two refreshed inter references, LAST/LAST2 average compound
    // prediction, and a show-existing header for the retained compound frame.
    let stream = vector();
    let units = temporal_units(&stream);
    assert_eq!(units.len(), 5);
    let expected =
        FrameDigest::from_hex(include_str!("fixtures/av1_inter_show_existing_16x16.sha256").trim())
            .unwrap();

    let mut decoder = Av1InterDecoder::new(Limits::default()).unwrap();
    let mut outputs = Vec::new();
    for unit in &units {
        outputs.push(decoder.decode_temporal_unit(unit).unwrap());
    }
    assert_eq!(FrameDigest::from_frame(&outputs[3]).unwrap(), expected);
    assert_eq!(FrameDigest::from_frame(&outputs[4]).unwrap(), expected);

    decoder.reset();
    for unit in &units[..4] {
        decoder.decode_temporal_unit(unit).unwrap();
    }
    let replay = decoder.decode_temporal_unit(units[4]).unwrap();
    assert_eq!(FrameDigest::from_frame(&replay).unwrap(), expected);
}

#[test]
fn retained_reference_memory_is_bounded_by_limits() {
    let stream = vector();
    let units = temporal_units(&stream);
    let limits = Limits {
        max_allocation_bytes: 1_024,
        ..Limits::default()
    };
    let mut decoder = Av1InterDecoder::new(limits).unwrap();
    assert_eq!(
        decoder.decode_temporal_unit(units[0]).unwrap_err().kind(),
        ErrorKind::ResourceLimit
    );
}
