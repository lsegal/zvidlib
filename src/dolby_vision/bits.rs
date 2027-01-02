//! MSB-first bit reading and writing for RPU syntax, with the Exp-Golomb
//! codes and CRC the RPU uses.

use crate::{Error, ErrorKind, Result};

pub(super) fn malformed(message: &str) -> Error {
    Error::new(
        ErrorKind::MalformedMedia,
        format!("Dolby Vision RPU: {message}"),
    )
}

pub(super) fn unsupported(message: &str) -> Error {
    Error::new(
        ErrorKind::Unsupported,
        format!("Dolby Vision RPU: {message}"),
    )
}

/// Reads bits most significant first from a byte slice, never past `end`
/// bits.
#[derive(Debug, Clone)]
pub(super) struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> BitReader<'a> {
    /// A reader over the first `end_bits` bits of `bytes`.
    pub(super) fn new(bytes: &'a [u8], end_bits: usize) -> Self {
        Self {
            bytes,
            pos: 0,
            end: end_bits.min(bytes.len() * 8),
        }
    }

    pub(super) fn position(&self) -> usize {
        self.pos
    }

    pub(super) fn remaining(&self) -> usize {
        self.end - self.pos
    }

    pub(super) fn bit(&mut self) -> Result<bool> {
        if self.pos >= self.end {
            return Err(malformed("data ends early"));
        }
        let byte = self.bytes[self.pos / 8];
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Ok(bit == 1)
    }

    /// An `n`-bit unsigned value, `n <= 32`.
    pub(super) fn u(&mut self, n: u32) -> Result<u32> {
        debug_assert!(n <= 32);
        if self.remaining() < n as usize {
            return Err(malformed("data ends early"));
        }
        let mut value = 0u64;
        for _ in 0..n {
            value = (value << 1) | u64::from(self.bit()?);
        }
        Ok(value as u32)
    }

    pub(super) fn flag(&mut self) -> Result<bool> {
        self.bit()
    }

    /// An `n`-bit two's-complement value, `1 <= n <= 32`.
    pub(super) fn s(&mut self, n: u32) -> Result<i32> {
        let raw = self.u(n)?;
        let shift = 32 - n;
        Ok(((raw << shift) as i32) >> shift)
    }

    /// An unsigned Exp-Golomb value of at most 32 bits.
    pub(super) fn ue(&mut self) -> Result<u32> {
        let mut zeros = 0u32;
        while !self.bit()? {
            zeros += 1;
            if zeros > 32 {
                return Err(malformed("Exp-Golomb value is too large"));
            }
        }
        let suffix = u64::from(self.u(zeros)?);
        let value = (1u64 << zeros) - 1 + suffix;
        u32::try_from(value).map_err(|_| malformed("Exp-Golomb value is too large"))
    }

    /// A signed Exp-Golomb value.
    pub(super) fn se(&mut self) -> Result<i32> {
        let code = i64::from(self.ue()?);
        let value = if code % 2 == 1 {
            (code + 1) / 2
        } else {
            -(code / 2)
        };
        i32::try_from(value).map_err(|_| malformed("Exp-Golomb value is too large"))
    }

    /// Skips to the next byte boundary.
    pub(super) fn align(&mut self) -> Result<()> {
        let pad = (8 - self.pos % 8) % 8;
        if self.remaining() < pad {
            return Err(malformed("data ends early"));
        }
        self.pos += pad;
        Ok(())
    }

    /// `bits` bits packed most significant first into `bits.div_ceil(8)`
    /// bytes, the last one padded with zeros.
    pub(super) fn bits_to_bytes(&mut self, bits: usize) -> Result<Vec<u8>> {
        if self.remaining() < bits {
            return Err(malformed("data ends early"));
        }
        let mut out = Vec::with_capacity(bits.div_ceil(8));
        let mut left = bits;
        while left > 0 {
            let take = left.min(8) as u32;
            out.push((self.u(take)? << (8 - take)) as u8);
            left -= take as usize;
        }
        Ok(out)
    }
}

/// Writes bits most significant first.
#[derive(Debug, Default, Clone)]
pub(super) struct BitWriter {
    bytes: Vec<u8>,
    bits: usize,
}

impl BitWriter {
    pub(super) fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub(super) fn bit_len(&self) -> usize {
        self.bits
    }

    pub(super) fn bit(&mut self, bit: bool) {
        if self.bits % 8 == 0 {
            self.bytes.push(0);
        }
        if bit {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1 << (7 - self.bits % 8);
        }
        self.bits += 1;
    }

    /// The low `n` bits of `value`, `n <= 32`.
    pub(super) fn u(&mut self, n: u32, value: u32) {
        for i in (0..n).rev() {
            self.bit((u64::from(value) >> i) & 1 == 1);
        }
    }

    pub(super) fn flag(&mut self, value: bool) {
        self.bit(value);
    }

    /// The low `n` bits of a two's-complement value.
    pub(super) fn s(&mut self, n: u32, value: i32) {
        self.u(n, value as u32);
    }

    pub(super) fn ue(&mut self, value: u32) {
        let code = u64::from(value) + 1;
        let len = 64 - code.leading_zeros();
        for _ in 1..len {
            self.bit(false);
        }
        for i in (0..len).rev() {
            self.bit((code >> i) & 1 == 1);
        }
    }

    pub(super) fn se(&mut self, value: i32) {
        let value = i64::from(value);
        let code = if value > 0 { 2 * value - 1 } else { -2 * value };
        // A value whose code does not fit 32 bits never came from `se`.
        self.ue(u32::try_from(code).unwrap_or(u32::MAX));
    }

    /// Pads with `bit` to the next byte boundary.
    pub(super) fn align_with(&mut self, bit: bool) {
        while self.bits % 8 != 0 {
            self.bit(bit);
        }
    }

    pub(super) fn align(&mut self) {
        self.align_with(false);
    }

    /// The first `bits` bits of `bytes`, most significant first.
    pub(super) fn bytes_bits(&mut self, bytes: &[u8], bits: usize) {
        for i in 0..bits {
            self.bit((bytes[i / 8] >> (7 - i % 8)) & 1 == 1);
        }
    }

    pub(super) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// CRC-32 with polynomial `0x04C11DB7`, initial value `0xFFFFFFFF`, no
/// reflection and no final XOR (the MPEG-2 CRC), which `rpu_data_crc32`
/// carries over the RPU's bytes.
pub(super) fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut crc = (i as u32) << 24;
            let mut bit = 0;
            while bit < 8 {
                crc = if crc & 0x8000_0000 != 0 {
                    (crc << 1) ^ 0x04C1_1DB7
                } else {
                    crc << 1
                };
                bit += 1;
            }
            table[i] = crc;
            i += 1;
        }
        table
    };
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc = (crc << 8) ^ TABLE[((crc >> 24) as u8 ^ byte) as usize];
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_golomb_and_signed_values_round_trip() {
        let mut w = BitWriter::new();
        for v in [0u32, 1, 2, 7, 255, 65_535, u32::MAX] {
            w.ue(v);
        }
        for v in [0i32, 1, -1, 1000, -1000, i32::MAX] {
            w.se(v);
        }
        w.s(13, -1);
        w.u(12, 0xABC);
        let bits = w.bit_len();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes, bits);
        for v in [0u32, 1, 2, 7, 255, 65_535, u32::MAX] {
            assert_eq!(r.ue().unwrap(), v);
        }
        for v in [0i32, 1, -1, 1000, -1000, i32::MAX] {
            assert_eq!(r.se().unwrap(), v);
        }
        assert_eq!(r.s(13).unwrap(), -1);
        assert_eq!(r.u(12).unwrap(), 0xABC);
        assert_eq!(r.remaining(), 0);
        assert!(r.bit().is_err());
    }

    #[test]
    fn overlong_exp_golomb_prefix_is_rejected() {
        let bytes = [0u8; 8];
        assert!(BitReader::new(&bytes, 64).ue().is_err());
    }

    #[test]
    fn crc_matches_the_mpeg2_check_value() {
        assert_eq!(crc32(b"123456789"), 0x0376_E6E7);
    }
}
