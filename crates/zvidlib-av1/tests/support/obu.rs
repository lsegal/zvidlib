//! Test support shared by the AV1 crates' integration tests. It lives under
//! `tests/support/` so Cargo does not build it as a test target of its own;
//! test files include it with `#[path]`.

/// Splits a low-overhead AV1 byte stream into temporal units, delimited by
/// (and including) each `TemporalDelimiter` OBU (`obu_type == 2`).
pub fn temporal_units(stream: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut cursor = 0usize;
    while cursor < stream.len() {
        let header = stream[cursor];
        assert_ne!(header & 0x02, 0, "fixture OBU must carry a size field");
        if (header >> 3) & 0x0f == 2 {
            starts.push(cursor);
        }
        let (payload_len, size_len) = leb128(&stream[cursor + 1..]);
        cursor += 1 + size_len + payload_len;
        assert!(cursor <= stream.len(), "fixture OBU length is in bounds");
    }
    starts.push(stream.len());
    starts
        .windows(2)
        .map(|bounds| &stream[bounds[0]..bounds[1]])
        .collect()
}

/// Decodes a `leb128()` value (AV1 spec §4.10.5), returning it and the
/// number of bytes it occupied.
fn leb128(bytes: &[u8]) -> (usize, usize) {
    let mut value = 0usize;
    for (index, &byte) in bytes.iter().enumerate() {
        value |= usize::from(byte & 0x7f) << (7 * index);
        if byte & 0x80 == 0 {
            return (value, index + 1);
        }
    }
    panic!("fixture leb128 value is truncated");
}
