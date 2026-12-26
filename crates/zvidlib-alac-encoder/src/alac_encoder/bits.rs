//! The MSB-first bit writer ALAC frames are coded with.

/// Writes bits most significant first, as every ALAC field is coded.
#[derive(Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    accumulator: u64,
    /// Bits held in `accumulator`, always fewer than eight between calls.
    pending: u32,
}

impl BitWriter {
    pub(crate) fn with_capacity(bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes),
            ..Self::default()
        }
    }

    /// Writes the low `count` bits of `value`, `count` at most 32.
    pub(crate) fn write(&mut self, value: u32, count: u32) {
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

    /// Writes the low `count` bits of a two's-complement `value`.
    pub(crate) fn write_signed(&mut self, value: i32, count: u32) {
        self.write(value as u32, count);
    }

    /// Appends every bit `other` holds.
    pub(crate) fn append(&mut self, other: &Self) {
        for &byte in &other.bytes {
            self.write(u32::from(byte), 8);
        }
        self.write(other.accumulator as u32, other.pending);
    }

    /// The number of bits written so far.
    pub(crate) fn bit_len(&self) -> u64 {
        self.bytes.len() as u64 * 8 + u64::from(self.pending)
    }

    /// Pads with zero bits to the next byte boundary.
    pub(crate) fn align(&mut self) {
        if self.pending > 0 {
            self.write(0, 8 - self.pending);
        }
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        debug_assert_eq!(self.pending, 0);
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_most_significant_bit_first() {
        let mut bits = BitWriter::default();
        bits.write(0b101, 3);
        bits.write(0x1f, 5);
        bits.write_signed(-1, 4);
        assert_eq!(bits.bit_len(), 12);
        bits.align();
        assert_eq!(bits.into_bytes(), [0b1011_1111, 0b1111_0000]);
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
        assert_eq!(first.into_bytes(), [0xd5, 0xe6, 0xe0]);
    }

    #[test]
    fn writes_full_32_bit_values() {
        let mut bits = BitWriter::default();
        bits.write(0xdead_beef, 32);
        assert_eq!(bits.into_bytes(), [0xde, 0xad, 0xbe, 0xef]);
    }
}
