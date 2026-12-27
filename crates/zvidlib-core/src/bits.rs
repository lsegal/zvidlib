//! The MSB-first bit writer the FLAC and ALAC encoders code their frames
//! with.

/// Writes bits most significant first, as every FLAC and ALAC field is coded.
#[doc(hidden)]
#[derive(Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    accumulator: u64,
    /// Bits held in `accumulator`, always fewer than eight between calls.
    pending: u32,
}

impl BitWriter {
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes),
            ..Self::default()
        }
    }

    /// Writes the low `count` bits of `value`, `count` at most 32.
    pub fn write(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32);
        if count == 0 {
            return;
        }
        let mask = if count == 32 {
            u32::MAX
        } else {
            (1 << count) - 1
        };
        self.accumulator = self.accumulator << count | u64::from(value & mask);
        self.pending += count;
        while self.pending >= 8 {
            self.pending -= 8;
            self.bytes.push((self.accumulator >> self.pending) as u8);
        }
    }

    /// Writes the low `count` bits of a two's-complement `value`, `count` at
    /// most 64.
    pub fn write_signed(&mut self, value: impl Into<i64>, count: u32) {
        let value = value.into();
        if count > 32 {
            self.write((value >> 32) as u32, count - 32);
            self.write(value as u32, 32);
        } else {
            self.write(value as u32, count);
        }
    }

    /// Writes `zeros` zero bits and then a one.
    pub fn write_unary(&mut self, mut zeros: u64) {
        while zeros >= 32 {
            self.write(0, 32);
            zeros -= 32;
        }
        self.write(1, zeros as u32 + 1);
    }

    /// Writes a folded residual as a Rice code with `parameter` low bits.
    pub fn write_rice(&mut self, folded: u64, parameter: u32) {
        self.write_unary(folded >> parameter);
        if parameter > 0 {
            self.write(folded as u32, parameter);
        }
    }

    /// Appends every bit `other` holds.
    pub fn append(&mut self, other: &Self) {
        for &byte in &other.bytes {
            self.write(u32::from(byte), 8);
        }
        self.write(other.accumulator as u32, other.pending);
    }

    /// The number of bits written so far.
    pub fn bit_len(&self) -> u64 {
        self.bytes.len() as u64 * 8 + u64::from(self.pending)
    }

    /// Pads with zero bits to the next byte boundary.
    pub fn align(&mut self) {
        if self.pending > 0 {
            self.write(0, 8 - self.pending);
        }
    }

    /// The bytes written so far; the writer must be byte aligned.
    pub fn bytes(&self) -> &[u8] {
        debug_assert_eq!(self.pending, 0);
        &self.bytes
    }

    pub fn into_bytes(self) -> Vec<u8> {
        debug_assert_eq!(self.pending, 0);
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_fields_msb_first_across_byte_boundaries() {
        let mut writer = BitWriter::default();
        writer.write(0b101, 3);
        writer.write(0x1ff, 9);
        writer.write_signed(-1, 4);
        writer.write_unary(2);
        writer.write_rice(5, 1);
        assert_eq!(writer.bit_len(), 23);
        writer.align();
        // 101, 111111111, 1111, 001, then 001 1 (quotient two, low bit one) and
        // one padding bit.
        assert_eq!(writer.into_bytes(), [0b1011_1111, 0b1111_1111, 0b0010_0110]);
    }

    #[test]
    fn writes_signed_values_wider_than_32_bits() {
        let mut writer = BitWriter::default();
        writer.write_signed(-2_i64, 40);
        assert_eq!(writer.into_bytes(), [0xff, 0xff, 0xff, 0xff, 0xfe]);
    }

    #[test]
    fn writes_long_unary_runs() {
        let mut writer = BitWriter::default();
        writer.write_unary(39);
        assert_eq!(writer.into_bytes(), [0, 0, 0, 0, 1]);
    }

    #[test]
    fn appends_an_unaligned_writer() {
        let mut first = BitWriter::default();
        first.write(1, 1);
        let mut second = BitWriter::with_capacity(2);
        second.write(0xabcd, 16);
        second.write(0b11, 2);
        first.append(&second);
        assert_eq!(first.bit_len(), 19);
        first.align();
        assert_eq!(first.bytes(), [0xd5, 0xe6, 0xe0]);
    }

    #[test]
    fn writes_full_32_bit_values() {
        let mut writer = BitWriter::default();
        writer.write(0xdead_beef, 32);
        assert_eq!(writer.into_bytes(), [0xde, 0xad, 0xbe, 0xef]);
    }
}
