//! The H.264 8x8 inverse transform the decoder and the encoder's
//! reconstruction share.

/// The 8x8 inverse transform's two passes (ITU-T H.264 section 8.5.13.2),
/// row then column, on a block of scaled coefficients in raster order. The
/// result is each sample's `h`; the residual is `(h + 32) >> 6`, which the
/// caller applies (the decoder adds it to the prediction and clips it).
#[doc(hidden)]
pub fn inverse_8x8(coeffs: &[i32; 64]) -> [i32; 64] {
    fn transform(input: [i32; 8]) -> [i32; 8] {
        let [d0, d1, d2, d3, d4, d5, d6, d7] = input;
        let e0 = d0 + d4;
        let e1 = -d3 + d5 - d7 - (d7 >> 1);
        let e2 = d0 - d4;
        let e3 = d1 + d7 - d3 - (d3 >> 1);
        let e4 = (d2 >> 1) - d6;
        let e5 = -d1 + d7 + d5 + (d5 >> 1);
        let e6 = d2 + (d6 >> 1);
        let e7 = d3 + d5 + d1 + (d1 >> 1);
        let f0 = e0 + e6;
        let f1 = e1 + (e7 >> 2);
        let f2 = e2 + e4;
        let f3 = e3 + (e5 >> 2);
        let f4 = e2 - e4;
        let f5 = (e3 >> 2) - e5;
        let f6 = e0 - e6;
        let f7 = e7 - (e1 >> 2);
        [
            f0 + f7,
            f2 + f5,
            f4 + f3,
            f6 + f1,
            f6 - f1,
            f4 - f3,
            f2 - f5,
            f0 - f7,
        ]
    }
    let mut block = [0i32; 64];
    for y in 0..8 {
        let row: [i32; 8] = std::array::from_fn(|x| coeffs[y * 8 + x]);
        block[y * 8..y * 8 + 8].copy_from_slice(&transform(row));
    }
    for x in 0..8 {
        let column: [i32; 8] = std::array::from_fn(|y| block[y * 8 + x]);
        for (y, value) in transform(column).into_iter().enumerate() {
            block[y * 8 + x] = value;
        }
    }
    block
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dc_coefficient_spreads_evenly() {
        let mut coeffs = [0; 64];
        coeffs[0] = 64;
        assert_eq!(inverse_8x8(&coeffs), [64; 64]);
    }

    #[test]
    fn a_zero_block_stays_zero() {
        assert_eq!(inverse_8x8(&[0; 64]), [0; 64]);
    }
}
