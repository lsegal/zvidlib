//! The fixed-point BT.601 limited-range NV12 to RGBA conversion the NVDEC, Media Foundation and
//! VideoToolbox backends apply to their 8-bit H.264 and HEVC pictures.

/// Converts the first `width` pixels of one NV12 row, its `luma` samples and the interleaved
/// `chroma` row it shares with its neighbor, into `rgba`, four bytes per pixel.
#[inline(always)]
pub(crate) fn nv12_row_to_rgba(luma: &[u8], chroma: &[u8], width: usize, rgba: &mut [u8]) {
    for x in 0..width {
        let y_scaled = i32::from(luma[x]) * 8 - 128;
        let u_scaled = i32::from(chroma[x & !1]) * 8 - 1024;
        let v_scaled = i32::from(chroma[(x & !1) + 1]) * 8 - 1024;
        let y_term = multiply_high(y_scaled, 9_539);
        let at = x * 4;
        rgba[at] = clip_u8(y_term.saturating_add(multiply_high(v_scaled, 13_075)));
        rgba[at + 1] = clip_u8(
            y_term
                .saturating_add(multiply_high(u_scaled, -3_209))
                .saturating_add(multiply_high(v_scaled, -6_660)),
        );
        rgba[at + 2] = clip_u8(y_term.saturating_add(multiply_high(u_scaled, 16_525)));
        rgba[at + 3] = 255;
    }
}

#[inline(always)]
fn multiply_high(left: i32, right: i32) -> i32 {
    left.saturating_mul(right) >> 16
}

#[inline(always)]
fn clip_u8(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}
