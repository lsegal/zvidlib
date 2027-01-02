//! A most-significant-bit-first bit writer.

/// Appends bits most significant first, as every MPEG audio field is read.
#[derive(Debug, Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    /// Bits not yet a whole byte, in the low `pending` bits.
    accumulator: u64,
    pending: u32,
}

impl BitWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Writes the low `bits` bits of `value`; `bits` is at most 32.
    pub(crate) fn put(&mut self, value: u32, bits: u32) {
        debug_assert!(bits <= 32);
        if bits == 0 {
            return;
        }
        let mask = (1_u64 << bits) - 1;
        self.accumulator = (self.accumulator << bits) | (u64::from(value) & mask);
        self.pending += bits;
        while self.pending >= 8 {
            self.pending -= 8;
            self.bytes.push((self.accumulator >> self.pending) as u8);
        }
        self.accumulator &= (1_u64 << self.pending) - 1;
    }

    /// The bits written so far.
    pub(crate) fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + self.pending as usize
    }

    /// The bytes written, the last one padded with zero bits.
    pub(crate) fn into_bytes(mut self) -> Vec<u8> {
        if self.pending > 0 {
            let shift = 8 - self.pending;
            self.bytes.push((self.accumulator << shift) as u8);
        }
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::BitWriter;

    #[test]
    fn writes_fields_most_significant_bit_first() {
        let mut writer = BitWriter::new();
        writer.put(0x7ff, 11);
        writer.put(0b11, 2);
        writer.put(0b01, 2);
        writer.put(1, 1);
        writer.put(0, 0);
        assert_eq!(writer.bit_len(), 16);
        writer.put(0xdead_beef, 32);
        writer.put(0b101, 3);
        assert_eq!(writer.bit_len(), 51);
        assert_eq!(
            writer.into_bytes(),
            [0xff, 0xfb, 0xde, 0xad, 0xbe, 0xef, 0xa0]
        );
    }
}
