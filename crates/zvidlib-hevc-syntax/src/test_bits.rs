//! Bit-string helpers for building RBSP fixtures in unit tests.

/// Helper that turns a sequence of `'0'`/`'1'` bit strings into a
/// packed RBSP byte buffer. Bits run MSB-first per H.265 §7.2.
pub(crate) fn bits_to_bytes(parts: &[&str]) -> Vec<u8> {
    let mut bits = Vec::<u8>::new();
    for s in parts {
        for c in s.chars() {
            if c == '0' || c == '1' {
                bits.push((c as u8) - b'0');
            }
        }
    }
    while bits.len() % 8 != 0 {
        bits.push(0);
    }
    let mut bytes = Vec::with_capacity(bits.len() / 8);
    for chunk in bits.chunks(8) {
        let mut b = 0u8;
        for &bit in chunk {
            b = (b << 1) | bit;
        }
        bytes.push(b);
    }
    bytes
}
