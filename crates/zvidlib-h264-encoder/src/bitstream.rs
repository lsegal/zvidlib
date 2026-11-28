//! The RBSP bit writer and NAL unit framing (H.264 sections 7.2 and 7.4.1).

/// Writes the fixed-length and Exp-Golomb codes of an RBSP, most significant
/// bit first.
#[derive(Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    /// Bits collected for the next byte, left-aligned in the low `filled` bits.
    current: u32,
    filled: u32,
}

impl BitWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Writes the low `count` bits of `value`, `count` at most 32.
    pub(crate) fn bits(&mut self, count: u32, value: u32) {
        debug_assert!(count <= 32);
        debug_assert!(count == 32 || value >> count == 0);
        let mut remaining = count;
        while remaining > 0 {
            let take = remaining.min(8 - self.filled);
            let shift = remaining - take;
            let chunk = (value >> shift) & ((1 << take) - 1);
            self.current = (self.current << take) | chunk;
            self.filled += take;
            remaining -= take;
            if self.filled == 8 {
                self.bytes.push(self.current as u8);
                self.current = 0;
                self.filled = 0;
            }
        }
    }

    pub(crate) fn flag(&mut self, value: bool) {
        self.bits(1, u32::from(value));
    }

    /// `ue(v)`: unsigned Exp-Golomb (section 9.1).
    pub(crate) fn ue(&mut self, value: u32) {
        let coded = u64::from(value) + 1;
        let length = 64 - coded.leading_zeros();
        // `length - 1` leading zeros, then the `length` bits of `value + 1`.
        let zeros = length - 1;
        if zeros > 0 {
            self.zeros(zeros);
        }
        if length > 32 {
            self.bits(length - 32, (coded >> 32) as u32);
            self.bits(32, coded as u32);
        } else {
            self.bits(length, coded as u32);
        }
    }

    /// `se(v)`: signed Exp-Golomb (section 9.1.1).
    pub(crate) fn se(&mut self, value: i32) {
        let mapped = if value > 0 {
            (value as u32) * 2 - 1
        } else {
            value.unsigned_abs() * 2
        };
        self.ue(mapped);
    }

    fn zeros(&mut self, mut count: u32) {
        while count > 0 {
            let take = count.min(32);
            self.bits(take, 0);
            count -= take;
        }
    }

    /// Writes `count` zero bits followed by a one: CAVLC's `level_prefix`.
    pub(crate) fn unary_zeros_then_one(&mut self, count: u32) {
        self.zeros(count);
        self.bits(1, 1);
    }

    /// Number of bits written so far.
    #[cfg(test)]
    pub(crate) fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + self.filled as usize
    }

    /// `cabac_alignment_one_bit`s up to the next byte boundary.
    pub(crate) fn align_with_ones(&mut self) {
        if self.filled > 0 {
            let pad = 8 - self.filled;
            self.bits(pad, (1 << pad) - 1);
        }
    }

    /// The bytes written, zero-padded to a byte boundary: CABAC slice data,
    /// whose flush already wrote the `rbsp_stop_one_bit`.
    pub(crate) fn finish_aligned(mut self) -> Vec<u8> {
        if self.filled > 0 {
            let pad = 8 - self.filled;
            self.bits(pad, 0);
        }
        self.bytes
    }

    /// `rbsp_trailing_bits()`: a one bit, then zeros to the byte boundary.
    pub(crate) fn finish_rbsp(mut self) -> Vec<u8> {
        self.bits(1, 1);
        self.finish_aligned()
    }
}

/// The NAL unit types the encoder writes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NalType {
    NonIdrSlice = 1,
    IdrSlice = 5,
    Sps = 7,
    Pps = 8,
}

/// Wraps an RBSP in a NAL unit: the one-byte header, then the payload with
/// emulation-prevention bytes inserted so no `0x000000`-`0x000003` sequence
/// appears (section 7.4.1).
pub(crate) fn nal_unit(nal_type: NalType, ref_idc: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 64 + 2);
    out.push((ref_idc << 5) | nal_type as u8);
    let mut zeros = 0usize;
    for &byte in rbsp {
        if zeros >= 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_golomb_codes_match_the_specification_table() {
        // Table 9-2: 0 -> 1, 1 -> 010, 2 -> 011, 3 -> 00100, 7 -> 0001000.
        let mut writer = BitWriter::new();
        for value in [0, 1, 2, 3, 7] {
            writer.ue(value);
        }
        // 1 010 011 00100 0001000 = 19 bits, then the trailing one and padding.
        let bytes = writer.finish_rbsp();
        assert_eq!(bytes, vec![0b1010_0110, 0b0100_0001, 0b0001_0000]);
    }

    #[test]
    fn signed_exp_golomb_alternates_signs() {
        // Table 9-3: codeNum 1 -> +1, 2 -> -1, 3 -> +2, 4 -> -2.
        for (value, code) in [(0, 0u32), (1, 1), (-1, 2), (2, 3), (-2, 4)] {
            let mut a = BitWriter::new();
            a.se(value);
            let mut b = BitWriter::new();
            b.ue(code);
            assert_eq!(a.finish_rbsp(), b.finish_rbsp());
        }
    }

    #[test]
    fn large_exp_golomb_values_use_more_than_32_bits() {
        let mut writer = BitWriter::new();
        writer.ue(u32::MAX);
        // 32 zeros then the 33 bits of 2^32.
        assert_eq!(writer.bit_len(), 65);
    }

    #[test]
    fn emulation_prevention_escapes_start_code_prefixes() {
        let nal = nal_unit(NalType::Sps, 3, &[0, 0, 1, 0, 0, 0, 5, 0, 0]);
        assert_eq!(nal, vec![0x67, 0, 0, 3, 1, 0, 0, 3, 0, 5, 0, 0]);
    }
}
