//! The pseudo-random generator behind dither (A/52 section 7.3.4) and
//! E-AC-3's spectral extension noise (Annex E section E.2.6.4.2).

use std::sync::OnceLock;

/// An additive lagged Fibonacci generator, `x[n] = x[n - 24] + x[n - 55]`,
/// seeded from the bytes it decodes. A frame therefore dithers the same
/// however it was reached, so a seek decodes exactly what a decode from the
/// start does. The seeding and the generator are FFmpeg's "consistent noise
/// generation" (`-cons_noisegen 1`), so the output matches FFmpeg's to within
/// float rounding.
pub(crate) struct Dither {
    state: [u32; 64],
    index: usize,
}

impl Dither {
    /// Seeds the 64 lags with a running CRC-32 over 64 equal segments of
    /// `data`: an AC-3 sync frame, or an E-AC-3 independent frame with the
    /// dependent frames after it.
    pub(crate) fn from_frame(data: &[u8]) -> Self {
        let table = crc32_table();
        let mut state = [0_u32; 64];
        let mut crc = 1_u32;
        let mut begin = 0;
        for (segment, lag) in state.iter_mut().enumerate() {
            let end = (segment + 1) * data.len() / 64;
            for &byte in &data[begin..end] {
                crc = table[usize::from(crc as u8 ^ byte)] ^ (crc >> 8);
            }
            *lag = crc;
            begin = end;
        }
        Self { state, index: 0 }
    }

    /// The generator's next 32-bit output.
    pub(crate) fn next(&mut self) -> u32 {
        let value = self.state[self.index.wrapping_sub(24) & 63]
            .wrapping_add(self.state[self.index.wrapping_sub(55) & 63]);
        self.state[self.index & 63] = value;
        self.index = self.index.wrapping_add(1);
        value
    }

    /// A uniformly distributed AC-3 dither mantissa of about ±0.707 of full
    /// scale at 24-bit precision.
    pub(crate) fn mantissa(&mut self) -> i32 {
        (((self.next() >> 8) * 181) >> 8) as i32 - 5_931_008
    }

    /// A uniformly distributed AHT dither mantissa of ±0.5 of full scale at
    /// 24-bit precision.
    pub(crate) fn aht_mantissa(&mut self) -> i32 {
        (self.next() & 0x7f_ffff) as i32 - 0x40_0000
    }
}

/// The CRC-32 (`0x04C11DB7`, unreflected) table in the byte-swapped,
/// shift-right form FFmpeg's `av_crc` runs, so the register holds the CRC
/// byte-swapped.
fn crc32_table() -> &'static [u32; 256] {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0_u32; 256];
        for (i, entry) in table.iter_mut().enumerate() {
            let mut c = (i as u32) << 24;
            for _ in 0..8 {
                c = (c << 1) ^ if c & 0x8000_0000 != 0 { 0x04C1_1DB7 } else { 0 };
            }
            *entry = c.swap_bytes();
        }
        table
    })
}
