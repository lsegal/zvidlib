//! The MSB-first bit writer and the two CRCs a FLAC frame carries.

/// Writes bits most significant first, as every FLAC field is coded.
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
    pub(crate) fn write_signed(&mut self, value: i64, count: u32) {
        if count > 32 {
            self.write((value >> 32) as u32, count - 32);
            self.write(value as u32, 32);
        } else {
            self.write(value as u32, count);
        }
    }

    /// Writes `zeros` zero bits and then a one.
    pub(crate) fn write_unary(&mut self, mut zeros: u64) {
        while zeros >= 32 {
            self.write(0, 32);
            zeros -= 32;
        }
        self.write(1, zeros as u32 + 1);
    }

    /// Writes a folded residual as a Rice code with `parameter` low bits.
    pub(crate) fn write_rice(&mut self, folded: u64, parameter: u32) {
        self.write_unary(folded >> parameter);
        if parameter > 0 {
            self.write(folded as u32, parameter);
        }
    }

    /// Pads with zero bits to the next byte boundary.
    pub(crate) fn align(&mut self) {
        if self.pending > 0 {
            self.write(0, 8 - self.pending);
        }
    }

    /// The bytes written so far; the writer must be byte aligned.
    pub(crate) fn bytes(&self) -> &[u8] {
        debug_assert_eq!(self.pending, 0);
        &self.bytes
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        debug_assert_eq!(self.pending, 0);
        self.bytes
    }
}

/// The frame header's CRC-8: polynomial `x^8 + x^2 + x + 1`, zero initial value.
pub(crate) fn crc8(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0u8, |crc, &byte| {
        (0..8).fold(crc ^ byte, |crc, _| {
            if crc & 0x80 != 0 {
                crc << 1 ^ 0x07
            } else {
                crc << 1
            }
        })
    })
}

/// The frame footer's CRC-16: polynomial `x^16 + x^15 + x^2 + 1`, zero initial
/// value.
pub(crate) fn crc16(bytes: &[u8]) -> u16 {
    bytes.iter().fold(0u16, |crc, &byte| {
        (0..8).fold(crc ^ u16::from(byte) << 8, |crc, _| {
            if crc & 0x8000 != 0 {
                crc << 1 ^ 0x8005
            } else {
                crc << 1
            }
        })
    })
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
        writer.align();
        // 101, 111111111, 1111, 001, then 001 1 (quotient two, low bit one) and
        // one padding bit.
        assert_eq!(writer.into_bytes(), [0b1011_1111, 0b1111_1111, 0b0010_0110]);
    }

    #[test]
    fn crcs_match_the_reference_check_values() {
        // The standard "123456789" check values for CRC-8 (SMBus) and
        // CRC-16/UMTS, the parameters FLAC uses.
        assert_eq!(crc8(b"123456789"), 0xf4);
        assert_eq!(crc16(b"123456789"), 0xfee8);
    }
}
