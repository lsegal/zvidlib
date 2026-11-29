//! Intra edge selection processes shared by the AV1 decoders (AV1 spec
//! §7.11.2.9 and §7.11.2.10).

/// The intra edge filter strength selection process (§7.11.2.9): the filter
/// strength for a `w`x`h` block whose prediction angle differs from the
/// nominal by `delta`, with `filter_type` set when a neighbor uses a smooth
/// mode.
#[must_use]
pub fn intra_edge_filter_strength(w: usize, h: usize, filter_type: bool, delta: i32) -> usize {
    let d = delta.unsigned_abs();
    let blk_wh = w + h;
    let mut strength = 0;
    if !filter_type {
        if blk_wh <= 8 {
            if d >= 56 {
                strength = 1;
            }
        } else if blk_wh <= 16 {
            if d >= 40 {
                strength = 1;
            }
        } else if blk_wh <= 24 {
            if d >= 8 {
                strength = 1;
            }
            if d >= 16 {
                strength = 2;
            }
            if d >= 32 {
                strength = 3;
            }
        } else if blk_wh <= 32 {
            strength = 1;
            if d >= 4 {
                strength = 2;
            }
            if d >= 32 {
                strength = 3;
            }
        } else {
            strength = 3;
        }
    } else if blk_wh <= 8 {
        if d >= 40 {
            strength = 1;
        }
        if d >= 64 {
            strength = 2;
        }
    } else if blk_wh <= 16 {
        if d >= 20 {
            strength = 1;
        }
        if d >= 48 {
            strength = 2;
        }
    } else if blk_wh <= 24 {
        if d >= 4 {
            strength = 3;
        }
    } else {
        strength = 3;
    }
    strength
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
