//! RBSP extraction and the fixed- and variable-length readers of clause 7.2
//! and clause 9.1 (Exp-Golomb codes).

use crate::error::{H264Error, Res, malformed};

/// Removes the emulation-prevention bytes (`0x000003`) from a NAL unit
/// payload, returning its raw byte sequence payload (clause 7.4.1).
pub(crate) fn unescape_rbsp(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0usize;
    for &byte in nal {
        if zeros >= 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        if byte == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
        out.push(byte);
    }
    out
}

/// A big-endian bit reader over an RBSP.
#[derive(Clone, Debug)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// The bit position of the next bit to read.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn bit_pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }

    pub(crate) fn byte_aligned(&self) -> bool {
        self.pos % 8 == 0
    }

    /// The byte offset of the next byte, which must be byte aligned.
    pub(crate) fn byte_pos(&self) -> usize {
        self.pos / 8
    }

    pub(crate) fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Reads up to 32 bits without consuming them; bits past the end read as
    /// zero.
    #[inline]
    pub(crate) fn peek(&self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        if n == 0 {
            return 0;
        }
        let byte = self.pos / 8;
        let mut word: u64 = 0;
        for i in 0..8 {
            word <<= 8;
            if let Some(&b) = self.data.get(byte + i) {
                word |= u64::from(b);
            }
        }
        let shifted = word << (self.pos % 8);
        (shifted >> (64 - n)) as u32
    }

    #[inline]
    pub(crate) fn skip(&mut self, n: usize) -> Res<()> {
        if n > self.bits_left() {
            return Err(malformed("bitstream ended early"));
        }
        self.pos += n;
        Ok(())
    }

    #[inline]
    pub(crate) fn u(&mut self, n: u32) -> Res<u32> {
        if n as usize > self.bits_left() {
            return Err(malformed("bitstream ended early"));
        }
        let value = self.peek(n);
        self.pos += n as usize;
        Ok(value)
    }

    #[inline]
    pub(crate) fn flag(&mut self) -> Res<bool> {
        Ok(self.u(1)? == 1)
    }

    /// `ue(v)`: an unsigned Exp-Golomb code.
    pub(crate) fn ue(&mut self) -> Res<u32> {
        let mut leading = 0u32;
        while !self.flag()? {
            leading += 1;
            if leading > 31 {
                return Err(H264Error::Malformed("Exp-Golomb code is too long".into()));
            }
        }
        if leading == 0 {
            return Ok(0);
        }
        let rest = self.u(leading)?;
        Ok(((1u64 << leading) - 1 + u64::from(rest)).min(u64::from(u32::MAX)) as u32)
    }

    /// `ue(v)` limited to `max`, as every syntax element read this way has a
    /// range.
    pub(crate) fn ue_max(&mut self, max: u32, what: &str) -> Res<u32> {
        let value = self.ue()?;
        if value > max {
            return Err(malformed(format!("{what} {value} is out of range")));
        }
        Ok(value)
    }

    /// `se(v)`: a signed Exp-Golomb code.
    pub(crate) fn se(&mut self) -> Res<i32> {
        let code = i64::from(self.ue()?);
        let value = if code % 2 == 1 {
            (code + 1) / 2
        } else {
            -(code / 2)
        };
        Ok(value as i32)
    }

    pub(crate) fn se_range(&mut self, min: i32, max: i32, what: &str) -> Res<i32> {
        let value = self.se()?;
        if value < min || value > max {
            return Err(malformed(format!("{what} {value} is out of range")));
        }
        Ok(value)
    }

    /// `more_rbsp_data()` of clause 7.2: whether anything but the RBSP
    /// trailing bits remains.
    pub(crate) fn more_rbsp_data(&self) -> bool {
        // Find the last set bit of the payload, which is the stop bit.
        let Some(last) = self.data.iter().rposition(|&b| b != 0) else {
            return false;
        };
        let stop_bit = last * 8 + 7 - self.data[last].trailing_zeros() as usize;
        self.pos < stop_bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_golomb_codes_decode() {
        // 1 | 010 | 011 | 00100 | 00101
        let data = [0b1010_0110, 0b0100_0010, 0b1000_0000];
        let mut reader = BitReader::new(&data);
        assert_eq!(reader.ue().unwrap(), 0);
        assert_eq!(reader.ue().unwrap(), 1);
        assert_eq!(reader.ue().unwrap(), 2);
        assert_eq!(reader.se().unwrap(), 2);
        assert_eq!(reader.se().unwrap(), -2);
    }

    #[test]
    fn emulation_prevention_is_removed() {
        assert_eq!(
            unescape_rbsp(&[0, 0, 3, 1, 0, 0, 3, 0, 0, 3]),
            vec![0, 0, 1, 0, 0, 0, 0]
        );
    }

    #[test]
    fn more_rbsp_data_stops_at_the_trailing_bits() {
        let data = [0b1100_0000];
        let mut reader = BitReader::new(&data);
        assert!(reader.more_rbsp_data());
        reader.u(1).unwrap();
        assert!(!reader.more_rbsp_data());
    }
}
