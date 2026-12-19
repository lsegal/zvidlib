//! E-AC-3's adaptive hybrid transform (Annex E section E.2.4): a channel's
//! six blocks of mantissas per coefficient, read in the first block through
//! vector or gain-adaptive quantization and turned back into the six blocks'
//! coefficients by an inverse DCT.

use crate::Result;
use crate::bits::BitReader;
use crate::block::{MAX_BLOCKS, codec};
use crate::dither::Dither;
use crate::eac3_tables::{
    GAQ_REMAP_GAIN_1, GAQ_REMAP_NEGATIVE_OFFSET, GAQ_REMAP_SLOPE, HEBAP_BITS, vector,
};
use std::sync::OnceLock;

/// Reads one channel's gain-adaptive quantization mode, gains and
/// mantissas for every bin whose hebap is `hebaps`, writing each bin's six
/// blocks of mantissas, after the inverse DCT, at 24-bit scale.
pub(crate) fn read_mantissas(
    bits: &mut BitReader<'_>,
    dither: &mut Dither,
    hebaps: &[u8],
    out: &mut [[f32; MAX_BLOCKS]],
) -> Result<()> {
    let mode = bits.read(2)?;
    // Gains, as log2 of 1, 2 or 4, apply to hebap 8 up to this.
    let end = if mode < 2 { 12 } else { 17 };
    let gained = |hebap: u8| mode != 0 && (8..end).contains(&hebap);
    let mut gains = Vec::new();
    match mode {
        1 | 2 => {
            for _ in hebaps.iter().filter(|&&hebap| gained(hebap)) {
                gains.push(bits.read(1)? << (mode - 1));
            }
        }
        3 => {
            let count = hebaps.iter().filter(|&&hebap| gained(hebap)).count();
            for _ in 0..count.div_ceil(3) {
                let group = bits.read(5)?;
                if group > 26 {
                    return Err(codec("E-AC-3 GAQ gain group is out of range"));
                }
                gains.extend([group / 9, group % 9 / 3, group % 3]);
            }
        }
        _ => {}
    }
    let mut gains = gains.into_iter();

    for (&hebap, out) in hebaps.iter().zip(out) {
        let mut mantissas = [0_i32; MAX_BLOCKS];
        let bits_per = HEBAP_BITS[usize::from(hebap)];
        match hebap {
            0 => {
                for mantissa in &mut mantissas {
                    *mantissa = dither.aht_mantissa();
                }
            }
            1..=7 => {
                let index = bits.read(bits_per)? as usize;
                for (mantissa, &value) in mantissas.iter_mut().zip(vector(hebap, index)) {
                    *mantissa = i32::from(value) << 8;
                }
            }
            _ => {
                let gain = if gained(hebap) {
                    gains.next().unwrap_or(0)
                } else {
                    0
                };
                for mantissa in &mut mantissas {
                    *mantissa = gaq_mantissa(bits, hebap, bits_per, gain)?;
                }
            }
        }
        *out = inverse_dct(&mantissas);
    }
    Ok(())
}

/// One gain-adaptive quantized mantissa at 24-bit scale (Annex E section
/// E.2.4.4.2): with gain 2 or 4, a small mantissa attenuated by the gain or,
/// after the tag, a large one; with gain 1, a plain symmetric mantissa.
fn gaq_mantissa(bits: &mut BitReader<'_>, hebap: u8, length: u32, gain: u32) -> Result<i32> {
    let small_length = length - gain;
    let small = bits.read_signed(small_length)?;
    let row = usize::from(hebap - 8);
    if gain != 0 && small == -(1 << (small_length - 1)) {
        // The tag: a large mantissa follows.
        let large_length = length - (2 - gain);
        let large = bits.read_signed(large_length)? << (24 - large_length);
        let column = gain as usize - 1;
        let offset = if large >= 0 {
            1 << (23 - gain)
        } else {
            i32::from(GAQ_REMAP_NEGATIVE_OFFSET[row][column]) << 8
        };
        let slope = i64::from(GAQ_REMAP_SLOPE[row][column]);
        return Ok(large + ((slope * i64::from(large)) >> 15) as i32 + offset);
    }
    // Scaling by the full length rather than the small one divides a gained
    // mantissa by its gain.
    let value = small << (24 - length);
    if gain != 0 {
        return Ok(value);
    }
    let slope = i64::from(GAQ_REMAP_GAIN_1[row]);
    Ok(value + ((slope * i64::from(value)) >> 15) as i32)
}

/// The inverse of the AHT's 6-point DCT (Annex E section E.2.4.5):
/// `C(m) = sqrt(2) * sum_j R(j) X(j) cos(j (2m + 1) pi / 12)`, with
/// `R(0) = 1 / sqrt(2)` and `R(j) = 1` otherwise.
fn inverse_dct(input: &[i32; MAX_BLOCKS]) -> [f32; MAX_BLOCKS] {
    static BASIS: OnceLock<[[f64; MAX_BLOCKS]; MAX_BLOCKS]> = OnceLock::new();
    let basis = BASIS.get_or_init(|| {
        let mut basis = [[0.0; MAX_BLOCKS]; MAX_BLOCKS];
        for (m, row) in basis.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = if j == 0 {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                        * (j as f64 * (2 * m + 1) as f64 * std::f64::consts::PI / 12.0).cos()
                };
            }
        }
        basis
    });
    let mut output = [0.0; MAX_BLOCKS];
    for (out, row) in output.iter_mut().zip(basis) {
        *out = row
            .iter()
            .zip(input)
            .map(|(&b, &x)| b * f64::from(x))
            .sum::<f64>() as f32;
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads one bin of hebap 4, gain mode 0, coded as vector `index`.
    fn hebap_4(index: u8) -> [f32; MAX_BLOCKS] {
        // Two bits of gain mode 0, then the 5-bit index.
        let data = [index << 1, 0];
        let mut bits = BitReader::new(&data);
        let mut out = [[0.0; MAX_BLOCKS]];
        read_mantissas(&mut bits, &mut Dither::from_frame(&data), &[4], &mut out).unwrap();
        out[0]
    }

    /// Hebap 4's vectors are Table E.3.4's, from its first row to its last.
    /// FFmpeg 9.1's copy of the table lacks the first row, so it decodes
    /// index `i` as row `i + 1` and index 31 as zeros.
    #[test]
    fn hebap_4_vectors_follow_table_e_3_4() {
        let row = |values: [i16; 6]| inverse_dct(&values.map(|value| i32::from(value) << 8));
        assert_eq!(
            hebap_4(0),
            row([
                0x5903,
                0x15c0,
                0xe9e6_u16 as i16,
                0xff64_u16 as i16,
                0xfe06_u16 as i16,
                0xffdf_u16 as i16
            ])
        );
        assert_eq!(hebap_4(1), row([6636, -4593, 14173, -17297, -16523, 864]));
        assert_eq!(hebap_4(31), row([7788, 1462, 18395, 15296, -15763, -1131]));
    }

    /// The inverse DCT of a lone coefficient is the scaled cosine the
    /// standard's equation gives.
    #[test]
    fn inverse_dct_follows_section_e_2_4_5() {
        let dc = inverse_dct(&[1 << 20, 0, 0, 0, 0, 0]);
        assert!(dc.iter().all(|&value| value == (1 << 20) as f32));
        let third = inverse_dct(&[0, 0, 0, 1 << 20, 0, 0]);
        let expected = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0];
        for (value, sign) in third.iter().zip(expected) {
            assert!((value - sign * (1 << 20) as f32).abs() < 1.0, "{third:?}");
        }
    }

    /// A gained mantissa equal to the tag is followed by a large mantissa.
    #[test]
    fn gaq_tag_introduces_a_large_mantissa() {
        // hebap 8: 3 bits; gain 2 makes the small mantissa 2 bits, whose
        // tag is 0b10, and the large one 2 bits too.
        let data = [0b1001_0000];
        let mut bits = BitReader::new(&data);
        let large = gaq_mantissa(&mut bits, 8, 3, 1).unwrap();
        // The large mantissa 0b01 is +0.5, remapped by Table E.2.6.
        let x = 1 << 22;
        let slope = i64::from(GAQ_REMAP_SLOPE[0][0]);
        assert_eq!(large, x + ((slope * i64::from(x)) >> 15) as i32 + (1 << 22));
        let data = [0b0100_0000];
        let small = gaq_mantissa(&mut BitReader::new(&data), 8, 3, 1).unwrap();
        // 0b01 at 2 bits is +0.5, attenuated by the gain to +0.25.
        assert_eq!(small, 1 << 21);
    }
}
