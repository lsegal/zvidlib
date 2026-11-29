//! Intra edge selection processes shared by the AV1 decoders (AV1 spec
//! §7.11.2.9 and §7.11.2.10).

/// The intra edge filter strength selection process (§7.11.2.9): the filter
/// strength for a `w`x`h` block whose prediction angle differs from the
/// nominal by `delta`, with `filter_type` set when a neighbor uses a smooth
/// mode.
#[must_use]
pub fn intra_edge_filter_strength(w: usize, h: usize, filter_type: bool, delta: i32) -> usize {
    // The spec's nested conditions as the smallest `d` that reaches strength
    // 1, 2 and 3 for each block size; the strength is how many are reached.
    const NEVER: u32 = u32::MAX;
    let d = delta.unsigned_abs();
    let thresholds: [u32; 3] = match (filter_type, w + h) {
        (false, 0..=8) => [56, NEVER, NEVER],
        (false, 9..=16) => [40, NEVER, NEVER],
        (false, 17..=24) => [8, 16, 32],
        (false, 25..=32) => [0, 4, 32],
        (true, 0..=8) => [40, 64, NEVER],
        (true, 9..=16) => [20, 48, NEVER],
        (true, 17..=24) => [4, 4, 4],
        _ => [0, 0, 0],
    };
    thresholds
        .iter()
        .filter(|&&threshold| d >= threshold)
        .count()
}

/// The intra edge upsample selection process (§7.11.2.10): whether the edge
/// of a `w`x`h` block predicted at angle offset `delta` is upsampled.
#[must_use]
pub fn intra_edge_upsample(w: usize, h: usize, filter_type: bool, delta: i32) -> bool {
    let d = delta.unsigned_abs();
    if d == 0 || d >= 40 {
        false
    } else if filter_type {
        w + h <= 8
    } else {
        w + h <= 16
    }
}
