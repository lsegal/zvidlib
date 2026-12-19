//! CAVLC residual decoding (clause 9.2).

use std::sync::OnceLock;

use crate::bitreader::BitReader;
use crate::error::{Res, malformed};
use crate::tables::{
    CHROMA_DC_COEFF_TOKEN_BITS, CHROMA_DC_COEFF_TOKEN_LEN, CHROMA_DC_TOTAL_ZEROS_BITS,
    CHROMA_DC_TOTAL_ZEROS_LEN, CHROMA_DC422_COEFF_TOKEN_BITS, CHROMA_DC422_COEFF_TOKEN_LEN,
    CHROMA_DC422_TOTAL_ZEROS_BITS, CHROMA_DC422_TOTAL_ZEROS_LEN, COEFF_TOKEN_BITS, COEFF_TOKEN_LEN,
    RUN_BITS, RUN_LEN, TOTAL_ZEROS_BITS, TOTAL_ZEROS_LEN,
};

/// A prefix-code lookup table: indexed by the next `bits` bits, each entry is
/// `(value, length)`, with length 0 for an invalid code.
struct Vlc {
    bits: u32,
    entries: Vec<(u8, u8)>,
}

impl Vlc {
    fn new(lens: &[u8], codes: &[u8]) -> Self {
        let bits = u32::from(*lens.iter().max().unwrap_or(&1)).max(1);
        let mut entries = vec![(0u8, 0u8); 1 << bits];
        for (value, (&len, &code)) in lens.iter().zip(codes).enumerate() {
            if len == 0 {
                continue;
            }
            let shift = bits - u32::from(len);
            let start = (usize::from(code)) << shift;
            for entry in &mut entries[start..start + (1 << shift)] {
                *entry = (value as u8, len);
            }
        }
        Self { bits, entries }
    }

    #[inline]
    fn read(&self, reader: &mut BitReader<'_>, what: &str) -> Res<u8> {
        let (value, len) = self.entries[reader.peek(self.bits) as usize];
        if len == 0 {
            return Err(malformed(format!("invalid {what} code")));
        }
        reader.skip(usize::from(len))?;
        Ok(value)
    }
}

struct Tables {
    coeff_token: [Vlc; 4],
    chroma_dc_coeff_token: Vlc,
    chroma_dc422_coeff_token: Vlc,
    total_zeros: Vec<Vlc>,
    chroma_dc_total_zeros: Vec<Vlc>,
    chroma_dc422_total_zeros: Vec<Vlc>,
    run_before: Vec<Vlc>,
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| Tables {
        coeff_token: std::array::from_fn(|i| Vlc::new(&COEFF_TOKEN_LEN[i], &COEFF_TOKEN_BITS[i])),
        chroma_dc_coeff_token: Vlc::new(&CHROMA_DC_COEFF_TOKEN_LEN, &CHROMA_DC_COEFF_TOKEN_BITS),
        chroma_dc422_coeff_token: Vlc::new(
            &CHROMA_DC422_COEFF_TOKEN_LEN,
            &CHROMA_DC422_COEFF_TOKEN_BITS,
        ),
        total_zeros: (0..15)
            .map(|i| Vlc::new(&TOTAL_ZEROS_LEN[i], &TOTAL_ZEROS_BITS[i]))
            .collect(),
        chroma_dc_total_zeros: (0..3)
            .map(|i| {
                Vlc::new(
                    &CHROMA_DC_TOTAL_ZEROS_LEN[i],
                    &CHROMA_DC_TOTAL_ZEROS_BITS[i],
                )
            })
            .collect(),
        chroma_dc422_total_zeros: (0..7)
            .map(|i| {
                Vlc::new(
                    &CHROMA_DC422_TOTAL_ZEROS_LEN[i],
                    &CHROMA_DC422_TOTAL_ZEROS_BITS[i],
                )
            })
            .collect(),
        run_before: (0..7)
            .map(|i| Vlc::new(&RUN_LEN[i], &RUN_BITS[i]))
            .collect(),
    })
}

/// Decodes one `residual_block_cavlc()` into `coeffs`, indexed by scan
/// position from `start` (so the first coded coefficient lands at
/// `coeffs[start]`). `n_c` is the coeff_token table selector, -1 for 4:2:0
/// chroma DC and -2 for 4:2:2 chroma DC. Returns `TotalCoeff`.
pub(crate) fn residual_block(
    reader: &mut BitReader<'_>,
    n_c: i32,
    start: usize,
    end: usize,
    max_coeff: usize,
    coeffs: &mut [i32],
) -> Res<u32> {
    let tables = tables();
    let token = if n_c == -2 {
        tables
            .chroma_dc422_coeff_token
            .read(reader, "coeff_token")?
    } else if n_c < 0 {
        tables.chroma_dc_coeff_token.read(reader, "coeff_token")?
    } else {
        let table = match n_c {
            0..=1 => 0,
            2..=3 => 1,
            4..=7 => 2,
            _ => 3,
        };
        tables.coeff_token[table].read(reader, "coeff_token")?
    };
    let total_coeff = usize::from(token >> 2);
    let trailing_ones = usize::from(token & 3);
    if total_coeff == 0 {
        return Ok(0);
    }
    let coded = end - start + 1;
    if total_coeff > coded || total_coeff > max_coeff {
        return Err(malformed("TotalCoeff exceeds the block size"));
    }
    let mut levels = [0i32; 16];
    let mut suffix_length: u32 = if total_coeff > 10 && trailing_ones < 3 {
        1
    } else {
        0
    };
    for (i, level) in levels.iter_mut().enumerate().take(total_coeff) {
        if i < trailing_ones {
            *level = if reader.flag()? { -1 } else { 1 };
            continue;
        }
        let mut prefix = 0u32;
        while !reader.flag()? {
            prefix += 1;
            if prefix > 32 {
                return Err(malformed("level_prefix is too long"));
            }
        }
        let mut level_code = (prefix.min(15) << suffix_length) as i64;
        if suffix_length > 0 || prefix >= 14 {
            let size = if prefix == 14 && suffix_length == 0 {
                4
            } else if prefix >= 15 {
                prefix - 3
            } else {
                suffix_length
            };
            if size > 0 {
                level_code += i64::from(reader.u(size)?);
            }
        }
        if prefix >= 15 && suffix_length == 0 {
            level_code += 15;
        }
        if prefix >= 16 {
            level_code += (1i64 << (prefix - 3)) - 4096;
        }
        if i == trailing_ones && trailing_ones < 3 {
            level_code += 2;
        }
        let value = if level_code % 2 == 0 {
            (level_code + 2) >> 1
        } else {
            (-level_code - 1) >> 1
        };
        *level = i32::try_from(value).map_err(|_| malformed("coefficient level overflows"))?;
        if suffix_length == 0 {
            suffix_length = 1;
        }
        if value.abs() > (3 << (suffix_length - 1)) && suffix_length < 6 {
            suffix_length += 1;
        }
    }
    let mut zeros_left = if total_coeff < coded {
        let table = if n_c == -2 {
            &tables.chroma_dc422_total_zeros[total_coeff - 1]
        } else if max_coeff == 4 {
            &tables.chroma_dc_total_zeros[total_coeff - 1]
        } else {
            &tables.total_zeros[total_coeff - 1]
        };
        usize::from(table.read(reader, "total_zeros")?)
    } else {
        0
    };
    if zeros_left + total_coeff > coded {
        return Err(malformed("total_zeros exceeds the block size"));
    }
    let mut runs = [0usize; 16];
    for run in runs.iter_mut().take(total_coeff - 1) {
        if zeros_left > 0 {
            let value =
                usize::from(tables.run_before[zeros_left.min(7) - 1].read(reader, "run_before")?);
            if value > zeros_left {
                return Err(malformed("run_before exceeds zerosLeft"));
            }
            *run = value;
            zeros_left -= value;
        }
    }
    runs[total_coeff - 1] = zeros_left;
    let mut position: isize = -1;
    for i in (0..total_coeff).rev() {
        position += runs[i] as isize + 1;
        coeffs[start + position as usize] = levels[i];
    }
    Ok(total_coeff as u32)
}
