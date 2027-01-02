//! The bit writer and the sync frame CRCs (A/52 section 7.10.1): the two
//! of AC-3 and the one of E-AC-3.

use zvidlib_ac3_decoder::shared::crc16;

/// An MSB-first bit writer whose fields can be filled in after later ones
/// are written, as grouped mantissas are.
#[derive(Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    bits: usize,
}

impl BitWriter {
    pub(crate) fn with_capacity(bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes),
            bits: 0,
        }
    }

    /// Bits written so far.
    pub(crate) fn position(&self) -> usize {
        self.bits
    }

    /// Writes the low `count` bits of `value`.
    pub(crate) fn put(&mut self, count: u32, value: u32) {
        debug_assert!(
            count == 32 || value >> count == 0,
            "{value} overflows {count} bits"
        );
        for bit in (0..count).rev() {
            if self.bits % 8 == 0 {
                self.bytes.push(0);
            }
            if value >> bit & 1 == 1 {
                self.bytes[self.bits / 8] |= 0x80 >> (self.bits % 8);
            }
            self.bits += 1;
        }
    }

    pub(crate) fn flag(&mut self, value: bool) {
        self.put(1, u32::from(value));
    }

    /// Overwrites the `count` bits at `position`, which were written as
    /// zeros, with `value`.
    pub(crate) fn patch(&mut self, position: usize, count: u32, value: u32) {
        for bit in 0..count as usize {
            if value >> (count as usize - 1 - bit) & 1 == 1 {
                let at = position + bit;
                self.bytes[at / 8] |= 0x80 >> (at % 8);
            }
        }
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Fills in a sync frame's `crc1` (bytes 2 and 3) and `crc2` (the last two
/// bytes), which are zero on entry, so that the CRC of everything after the
/// sync word up to five-eighths of the frame comes out zero, and so does
/// the CRC of everything after the sync word.
pub(crate) fn write_crcs(frame: &mut [u8]) {
    let words = frame.len() / 2;
    let five_eighths = ((words >> 1) + (words >> 3)) * 2;
    // `crc1` leads the bytes it protects. The CRC is linear with a zero
    // initial value, so the `crc1` that zeroes it is the one whose own CRC,
    // shifted through the zero bytes after it, equals the CRC of the rest.
    let target = crc16(&frame[4..five_eighths]);
    let zeros = five_eighths - 4;
    let crc1 = solve_leading_crc(target, zeros);
    frame[2..4].copy_from_slice(&crc1.to_be_bytes());
    let end = frame.len() - 2;
    let crc2 = crc16(&frame[2..end]);
    frame[end..].copy_from_slice(&crc2.to_be_bytes());
}

/// Fills in an E-AC-3 sync frame's `crc2`, its last two bytes, which are
/// zero on entry, so that the CRC of everything after the sync word comes
/// out zero. E-AC-3 has no `crc1`.
pub(crate) fn write_crc2(frame: &mut [u8]) {
    let end = frame.len() - 2;
    let crc2 = crc16(&frame[2..end]);
    frame[end..].copy_from_slice(&crc2.to_be_bytes());
}

/// The 16-bit value `c` for which `crc16(c ++ [0; zeros]) == target`.
fn solve_leading_crc(target: u16, zeros: usize) -> u16 {
    // The map from `c` to that CRC is linear over GF(2) and invertible (it
    // multiplies by a power of x modulo a polynomial with a nonzero constant
    // term), so Gaussian elimination over its sixteen basis images finds it.
    let mut message = vec![0_u8; 2 + zeros];
    let mut rows: Vec<(u16, u16)> = (0..16)
        .map(|bit| {
            let basis = 1_u16 << bit;
            message[..2].copy_from_slice(&basis.to_be_bytes());
            (crc16(&message), basis)
        })
        .collect();
    let mut rank = 0;
    for bit in (0..16).rev() {
        let Some(pivot) = (rank..16).find(|&row| rows[row].0 >> bit & 1 == 1) else {
            continue;
        };
        rows.swap(rank, pivot);
        for row in 0..16 {
            if row != rank && rows[row].0 >> bit & 1 == 1 {
                rows[row].0 ^= rows[rank].0;
                rows[row].1 ^= rows[rank].1;
            }
        }
        rank += 1;
    }
    debug_assert_eq!(rank, 16, "the CRC shift is invertible");
    // Row `r` now maps the input `rows[r].1` to the single bit `15 - r`.
    (0..16)
        .filter(|&row| target >> (15 - row) & 1 == 1)
        .fold(0, |value, row| value ^ rows[row].1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_puts_and_patches_msb_first() {
        let mut writer = BitWriter::default();
        writer.put(3, 0b101);
        let slot = writer.position();
        writer.put(7, 0);
        writer.put(6, 0b11_0011);
        writer.patch(slot, 7, 0b100_0001);
        assert_eq!(writer.position(), 16);
        assert_eq!(writer.into_bytes(), [0b1011_0000, 0b0111_0011]);
    }

    #[test]
    fn written_crcs_check_out() {
        for words in [64_usize, 69, 70, 1920] {
            let mut frame: Vec<u8> = (0..words * 2).map(|i| (i * 37 + 11) as u8).collect();
            frame[..2].copy_from_slice(&[0x0b, 0x77]);
            frame[2..4].fill(0);
            let end = frame.len() - 2;
            frame[end..].fill(0);
            write_crcs(&mut frame);
            let five_eighths = ((words >> 1) + (words >> 3)) * 2;
            assert_eq!(crc16(&frame[2..five_eighths]), 0, "{words} words");
            assert_eq!(crc16(&frame[2..]), 0, "{words} words");
        }
    }
}
