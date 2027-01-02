//! A most-significant-bit-first bit writer for AAC raw data blocks.

#[derive(Clone, Debug, Default)]
pub(super) struct BitWriter {
    bytes: Vec<u8>,
    /// Bits accumulated but not yet flushed to `bytes`, right-aligned.
    accumulator: u64,
    /// How many bits of `accumulator` are live.
    pending: u32,
}

impl BitWriter {
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Clears the writer while keeping its allocation.
    pub(super) fn clear(&mut self) {
        self.bytes.clear();
        self.accumulator = 0;
        self.pending = 0;
    }

    /// Writes the low `count` bits of `value`, most significant first.
    /// `count` is at most 32.
    pub(super) fn write(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32);
        if count == 0 {
            return;
        }
        let masked = u64::from(value) & ((1_u64 << count) - 1);
        self.accumulator = (self.accumulator << count) | masked;
        self.pending += count;
        while self.pending >= 8 {
            self.pending -= 8;
            self.bytes.push((self.accumulator >> self.pending) as u8);
        }
        self.accumulator &= (1_u64 << self.pending) - 1;
    }

    pub(super) fn write_bool(&mut self, value: bool) {
        self.write(u32::from(value), 1);
    }

    /// Total bits written so far.
    pub(super) fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + self.pending as usize
    }

    /// Appends everything `other` holds.
    pub(super) fn append(&mut self, other: &Self) {
        for &byte in &other.bytes {
            self.write(u32::from(byte), 8);
        }
        self.write(other.accumulator as u32, other.pending);
    }

    /// Pads with zero bits up to the next byte boundary.
    pub(super) fn byte_align(&mut self) {
        let remainder = self.pending % 8;
        if remainder != 0 {
            self.write(0, 8 - remainder);
        }
    }

    /// The written bytes, padding a partial final byte with zero bits.
    pub(super) fn into_bytes(mut self) -> Vec<u8> {
        self.byte_align();
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_most_significant_bit_first_across_byte_boundaries() {
        let mut writer = BitWriter::new();
        writer.write(0b101, 3);
        writer.write(0x1ff, 9);
        writer.write_bool(true);
        assert_eq!(writer.bit_len(), 13);
        // 101 111111111 1 -> 1011_1111 1111_1000
        assert_eq!(writer.into_bytes(), vec![0xbf, 0xf8]);
    }

    #[test]
    fn appends_another_writer_s_bits() {
        let mut other = BitWriter::new();
        other.write(0x1ff, 9);
        let mut writer = BitWriter::new();
        writer.write(0b10, 2);
        writer.append(&other);
        assert_eq!(writer.bit_len(), 11);
        assert_eq!(writer.into_bytes(), vec![0xbf, 0xe0]);
    }

    #[test]
    fn writes_full_32_bit_values() {
        let mut writer = BitWriter::new();
        writer.write(1, 1);
        writer.write(0xdead_beef, 32);
        writer.byte_align();
        assert_eq!(writer.bit_len(), 40);
        assert_eq!(writer.into_bytes(), vec![0xef, 0x56, 0xdf, 0x77, 0x80]);
    }
}
