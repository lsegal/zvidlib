//! Test support shared by the AV1 crates' integration tests. It lives under
//! `tests/support/` so Cargo does not build it as a test target of its own;
//! test files include it with `#[path]`.

/// Splits a low-overhead AV1 byte stream into temporal units, delimited by
/// (and including) each `TemporalDelimiter` OBU (`obu_type == 2`).
pub fn temporal_units(stream: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut cursor = 0usize;
    while cursor < stream.len() {
        let start = cursor;
        let header = stream[cursor];
        cursor += 1;
        let obu_type = (header >> 3) & 0x0f;
        assert_ne!(header & 0x02, 0, "fixture OBU must carry a size field");
        let mut payload_len = 0usize;
        let mut shift = 0usize;
        loop {
            let byte = stream[cursor];
            cursor += 1;
            payload_len |= usize::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        cursor += payload_len;
        assert!(cursor <= stream.len(), "fixture OBU length is in bounds");
        if obu_type == 2 {
            starts.push(start);
        }
    }
    starts
        .iter()
        .enumerate()
        .map(|(index, &start)| {
            let end = starts.get(index + 1).copied().unwrap_or(stream.len());
            &stream[start..end]
        })
        .collect()
}
