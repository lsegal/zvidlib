//! The Layer III hybrid filterbank, forward: the polyphase analysis
//! filterbank (ISO/IEC 11172-3 Annex C.1.3), then per subband the MDCT, and
//! the alias-reduction butterflies a decoder undoes.
//!
//! Each stage is the transpose of what a decoder runs, in the same
//! conventions: a decoder inverts every odd sample of every odd subband after
//! its IMDCT, so the encoder does the same before its MDCT; a decoder's alias
//! reduction is a rotation per pair of lines, so the encoder rotates them
//! back; and the MDCT is scaled so that the decoder's unscaled IMDCT and
//! overlap-add reconstruct the subband samples exactly.

use std::sync::OnceLock;

use crate::tables::SYNTHESIS_WINDOW;

/// Samples per channel in one granule.
pub(crate) const GRANULE: usize = 576;

/// One granule of subband samples: 18 slots of each of the 32 subbands.
pub(crate) type Subbands = [[f32; 18]; 32];

/// A Layer III block type (ISO/IEC 11172-3 2.4.2.7 `block_type`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum BlockType {
    #[default]
    Long = 0,
    Start = 1,
    Short = 2,
    Stop = 3,
}

impl BlockType {
    pub(crate) fn is_short(self) -> bool {
        self == Self::Short
    }
}

/// The alias-reduction coefficients of ISO/IEC 11172-3 Table B.9.
const ALIAS: [f64; 8] = [
    -0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037,
];

struct Constants {
    /// The analysis window C: the synthesis window D over 32.
    window: [f32; 512],
    /// The analysis matrix `cos((2k + 1)(i - 16) pi / 64)`.
    matrix: [[f32; 64]; 32],
    /// The long MDCT's kernel, `cos(pi / 72 (2i + 19)(2k + 1)) / 9`.
    long: [[f32; 36]; 18],
    /// The short MDCT's kernel, `cos(pi / 24 (2i + 7)(2k + 1)) / 3`.
    short: [[f32; 12]; 6],
    /// The long, start and stop windows, as a decoder applies them.
    windows: [[f32; 36]; 4],
    /// The short window.
    short_window: [f32; 12],
    /// `cs` and `ca` of the alias-reduction butterflies.
    cs: [f32; 8],
    ca: [f32; 8],
}

fn constants() -> &'static Constants {
    static CONSTANTS: OnceLock<Box<Constants>> = OnceLock::new();
    CONSTANTS.get_or_init(|| {
        use std::f64::consts::PI;
        let mut constants = Box::new(Constants {
            window: [0.0; 512],
            matrix: [[0.0; 64]; 32],
            long: [[0.0; 36]; 18],
            short: [[0.0; 12]; 6],
            windows: [[0.0; 36]; 4],
            short_window: [0.0; 12],
            cs: [0.0; 8],
            ca: [0.0; 8],
        });
        for (c, &d) in constants.window.iter_mut().zip(&SYNTHESIS_WINDOW) {
            *c = d / 32.0;
        }
        for (k, row) in constants.matrix.iter_mut().enumerate() {
            for (i, value) in row.iter_mut().enumerate() {
                *value = ((2 * k + 1) as f64 * (i as f64 - 16.0) * PI / 64.0).cos() as f32;
            }
        }
        for (k, row) in constants.long.iter_mut().enumerate() {
            for (i, value) in row.iter_mut().enumerate() {
                let angle = PI / 72.0 * (2 * i + 19) as f64 * (2 * k + 1) as f64;
                *value = (angle.cos() / 9.0) as f32;
            }
        }
        for (k, row) in constants.short.iter_mut().enumerate() {
            for (i, value) in row.iter_mut().enumerate() {
                let angle = PI / 24.0 * (2 * i + 7) as f64 * (2 * k + 1) as f64;
                *value = (angle.cos() / 3.0) as f32;
            }
        }
        let long = |i: usize| (PI / 36.0 * (i as f64 + 0.5)).sin() as f32;
        let short = |i: usize| (PI / 12.0 * (i as f64 + 0.5)).sin() as f32;
        for i in 0..36 {
            constants.windows[BlockType::Long as usize][i] = long(i);
            constants.windows[BlockType::Start as usize][i] = match i {
                0..18 => long(i),
                18..24 => 1.0,
                24..30 => short(i - 18),
                _ => 0.0,
            };
            constants.windows[BlockType::Stop as usize][i] = match i {
                0..6 => 0.0,
                6..12 => short(i - 6),
                12..18 => 1.0,
                _ => long(i),
            };
        }
        for i in 0..12 {
            constants.short_window[i] = short(i);
        }
        for (i, &c) in ALIAS.iter().enumerate() {
            let norm = (1.0 + c * c).sqrt();
            constants.cs[i] = (1.0 / norm) as f32;
            constants.ca[i] = (c / norm) as f32;
        }
        constants
    })
}

/// The polyphase analysis filterbank of one channel.
#[derive(Clone)]
pub(crate) struct Analysis {
    /// The last 512 input samples, newest first.
    history: [f32; 512],
}

impl Analysis {
    pub(crate) fn new() -> Self {
        Self {
            history: [0.0; 512],
        }
    }

    /// Filters one granule of `pcm` into subband samples, with every odd
    /// slot of every odd subband inverted as the MDCT expects.
    pub(crate) fn granule(&mut self, pcm: &[f32], out: &mut Subbands) {
        debug_assert_eq!(pcm.len(), GRANULE);
        let constants = constants();
        for (slot, input) in pcm.chunks_exact(32).enumerate() {
            self.history.copy_within(0..480, 32);
            for (i, &sample) in input.iter().enumerate() {
                self.history[31 - i] = sample;
            }
            let mut partial = [0.0_f32; 64];
            for (i, value) in partial.iter_mut().enumerate() {
                *value = (0..8)
                    .map(|j| constants.window[i + 64 * j] * self.history[i + 64 * j])
                    .sum();
            }
            for (subband, row) in constants.matrix.iter().enumerate() {
                let value: f32 = row.iter().zip(&partial).map(|(m, y)| m * y).sum();
                out[subband][slot] = if subband % 2 == 1 && slot % 2 == 1 {
                    -value
                } else {
                    value
                };
            }
        }
    }
}

/// The MDCT stage of one channel: the previous granule's subband samples,
/// which each block's window overlaps.
#[derive(Clone)]
pub(crate) struct Mdct {
    previous: Subbands,
}

impl Mdct {
    pub(crate) fn new() -> Self {
        Self {
            previous: [[0.0; 18]; 32],
        }
    }

    /// Transforms the block spanning the previous granule and `current`
    /// into 576 lines in subband order: each subband's 18 lines, or for a
    /// short block its three windows' six lines interleaved (line `3k + w`
    /// of a subband is window `w`'s line `k`), which is the order a decoder
    /// reorders short blocks into.
    pub(crate) fn transform(&mut self, current: &Subbands, block: BlockType, out: &mut [f32; 576]) {
        let constants = constants();
        for subband in 0..32 {
            let mut input = [0.0_f32; 36];
            input[..18].copy_from_slice(&self.previous[subband]);
            input[18..].copy_from_slice(&current[subband]);
            let lines = &mut out[18 * subband..18 * subband + 18];
            if block.is_short() {
                for window in 0..3 {
                    let segment = &input[6 + 6 * window..18 + 6 * window];
                    let mut windowed = [0.0_f32; 12];
                    for (i, value) in windowed.iter_mut().enumerate() {
                        *value = segment[i] * constants.short_window[i];
                    }
                    for (k, row) in constants.short.iter().enumerate() {
                        lines[3 * k + window] = row.iter().zip(&windowed).map(|(c, x)| c * x).sum();
                    }
                }
            } else {
                let window = &constants.windows[block as usize];
                let mut windowed = [0.0_f32; 36];
                for (i, value) in windowed.iter_mut().enumerate() {
                    *value = input[i] * window[i];
                }
                for (k, row) in constants.long.iter().enumerate() {
                    lines[k] = row.iter().zip(&windowed).map(|(c, x)| c * x).sum();
                }
            }
        }
        if !block.is_short() {
            // A decoder's butterfly is (l, u) -> (l cs - u ca, u cs + l ca),
            // a rotation; its transpose undoes it.
            for boundary in (18..576).step_by(18) {
                for i in 0..8 {
                    let (lower, upper) = (out[boundary - 1 - i], out[boundary + i]);
                    out[boundary - 1 - i] = lower * constants.cs[i] + upper * constants.ca[i];
                    out[boundary + i] = upper * constants.cs[i] - lower * constants.ca[i];
                }
            }
        }
        self.previous = *current;
    }
}

/// Reorders a short block's lines from subband order into bitstream order:
/// by scalefactor band, then window, then frequency.
pub(crate) fn short_to_bitstream(subband_order: &[f32; 576], bands: &[u16; 14]) -> [f32; 576] {
    let mut out = [0.0; 576];
    for band in bands.windows(2) {
        let (start, end) = (usize::from(band[0]), usize::from(band[1]));
        let width = end - start;
        for window in 0..3 {
            for line in start..end {
                out[3 * start + window * width + line - start] = subband_order[3 * line + window];
            }
        }
    }
    out
}

/// Finds attacks for block switching: the energy above the lowest two
/// subbands in each third of a granule (192 samples), against the thirds
/// before it.
#[derive(Clone)]
pub(crate) struct AttackDetector {
    history: [f32; 3],
}

/// How much louder than the segments before it a segment has to be to be
/// an attack.
const ATTACK_RATIO: f32 = 10.0;

/// The quietest segment energy an attack can reach: below it, a jump is
/// inaudible anyway.
const ATTACK_FLOOR: f32 = 1e-6;

impl AttackDetector {
    pub(crate) fn new() -> Self {
        Self { history: [0.0; 3] }
    }

    /// Which thirds of `subbands` have an attack in them: bit 0 for the
    /// first, bit 2 for the last.
    pub(crate) fn detect(&mut self, subbands: &Subbands) -> u8 {
        let mut attack = 0;
        for segment in 0..3 {
            let energy: f32 = subbands[2..]
                .iter()
                .flat_map(|slots| &slots[6 * segment..6 * segment + 6])
                .map(|value| value * value)
                .sum();
            let before = self.history.iter().sum::<f32>() / 3.0;
            if energy > ATTACK_FLOOR && energy > ATTACK_RATIO * before.max(ATTACK_FLOOR / 10.0) {
                attack |= 1 << segment;
            }
            self.history.rotate_left(1);
            self.history[2] = energy;
        }
        attack
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// The synthesis filterbank of ISO/IEC 11172-3 2.4.3.2, as written
    /// there.
    struct Synthesis {
        v: Vec<f64>,
    }

    impl Synthesis {
        fn new() -> Self {
            Self { v: vec![0.0; 1024] }
        }

        fn slot(&mut self, subbands: &[f32; 32]) -> [f64; 32] {
            self.v.copy_within(0..960, 64);
            for i in 0..64 {
                self.v[i] = (0..32)
                    .map(|k| {
                        f64::from(subbands[k])
                            * ((16 + i) as f64 * (2 * k + 1) as f64 * PI / 64.0).cos()
                    })
                    .sum();
            }
            let mut u = [0.0; 512];
            for i in 0..8 {
                for j in 0..32 {
                    u[64 * i + j] = self.v[128 * i + j];
                    u[64 * i + 32 + j] = self.v[128 * i + 96 + j];
                }
            }
            let mut out = [0.0; 32];
            for (j, value) in out.iter_mut().enumerate() {
                *value = (0..16)
                    .map(|i| u[j + 32 * i] * f64::from(SYNTHESIS_WINDOW[j + 32 * i]))
                    .sum();
            }
            out
        }
    }

    /// A decoder's IMDCT, window and overlap-add of one subband, as ISO/IEC
    /// 11172-3 2.4.3.4.10 writes it.
    fn imdct(lines: &[f32], block: BlockType, overlap: &mut [f64; 18]) -> [f64; 18] {
        let c = constants();
        let mut y = [0.0_f64; 36];
        if block.is_short() {
            for window in 0..3 {
                for i in 0..12 {
                    let value: f64 = (0..6)
                        .map(|k| {
                            f64::from(lines[3 * k + window])
                                * (PI / 24.0 * (2 * i + 7) as f64 * (2 * k + 1) as f64).cos()
                        })
                        .sum();
                    y[6 + 6 * window + i] += value * f64::from(c.short_window[i]);
                }
            }
        } else {
            for (i, value) in y.iter_mut().enumerate() {
                let sum: f64 = (0..18)
                    .map(|k| {
                        f64::from(lines[k])
                            * (PI / 72.0 * (2 * i + 19) as f64 * (2 * k + 1) as f64).cos()
                    })
                    .sum();
                *value = sum * f64::from(c.windows[block as usize][i]);
            }
        }
        let mut out = [0.0; 18];
        for i in 0..18 {
            out[i] = y[i] + overlap[i];
            overlap[i] = y[i + 18];
        }
        out
    }

    fn undo_alias(lines: &mut [f32; 576]) {
        let c = constants();
        for boundary in (18..576).step_by(18) {
            for i in 0..8 {
                let (lower, upper) = (lines[boundary - 1 - i], lines[boundary + i]);
                lines[boundary - 1 - i] = lower * c.cs[i] - upper * c.ca[i];
                lines[boundary + i] = upper * c.cs[i] + lower * c.ca[i];
            }
        }
    }

    fn signal(length: usize) -> Vec<f32> {
        (0..length)
            .map(|n| {
                let t = n as f64 / 44_100.0;
                (0.4 * (2.0 * PI * 440.0 * t).sin()
                    + 0.2 * (2.0 * PI * 5_123.0 * t).sin()
                    + 0.1 * (2.0 * PI * 15_000.0 * t).sin()
                    + if n % 3_000 == 1_500 { 0.5 } else { 0.0 }) as f32
            })
            .collect()
    }

    /// Analysis, the MDCT of every block type in a legal sequence, and then
    /// what a decoder runs reconstruct the input, delayed by one granule and
    /// the polyphase pair's 481 samples.
    #[test]
    fn the_decoder_reconstructs_the_forward_filterbank() {
        let granules = 12;
        let input = signal(GRANULE * granules);
        let blocks = [
            BlockType::Long,
            BlockType::Long,
            BlockType::Start,
            BlockType::Short,
            BlockType::Short,
            BlockType::Stop,
            BlockType::Long,
            BlockType::Start,
            BlockType::Short,
            BlockType::Stop,
            BlockType::Long,
            BlockType::Long,
        ];
        let mut analysis = Analysis::new();
        let mut mdct = Mdct::new();
        let mut synthesis = Synthesis::new();
        let mut overlap = [[0.0_f64; 18]; 32];
        let mut output = Vec::new();
        for (granule, &block) in blocks.iter().enumerate() {
            let mut subbands = [[0.0; 18]; 32];
            analysis.granule(
                &input[GRANULE * granule..GRANULE * (granule + 1)],
                &mut subbands,
            );
            let mut lines = [0.0; 576];
            mdct.transform(&subbands, block, &mut lines);
            if !block.is_short() {
                undo_alias(&mut lines);
            }
            let mut reconstructed = [[0.0_f64; 18]; 32];
            for subband in 0..32 {
                reconstructed[subband] = imdct(
                    &lines[18 * subband..18 * subband + 18],
                    block,
                    &mut overlap[subband],
                );
                if subband % 2 == 1 {
                    for slot in (1..18).step_by(2) {
                        reconstructed[subband][slot] = -reconstructed[subband][slot];
                    }
                }
            }
            for slot in 0..18 {
                let samples: [f32; 32] =
                    std::array::from_fn(|subband| reconstructed[subband][slot] as f32);
                output.extend(synthesis.slot(&samples));
            }
        }
        let delay = GRANULE + 481;
        let mut signal_energy = 0.0;
        let mut noise = 0.0;
        for n in delay..output.len() {
            let expected = f64::from(input[n - delay]);
            signal_energy += expected * expected;
            noise += (output[n] - expected).powi(2);
        }
        let snr = 10.0 * (signal_energy / noise).log10();
        assert!(snr > 70.0, "SNR {snr} dB");
    }

    #[test]
    fn short_blocks_reorder_by_band_then_window() {
        let bands = &crate::tables::SHORT_BANDS[0];
        let subband_order: [f32; 576] = std::array::from_fn(|i| i as f32);
        let bitstream = short_to_bitstream(&subband_order, bands);
        // Band 0 is lines 0-3 of each window: window 0's four, then window 1's.
        assert_eq!(&bitstream[..8], &[0.0, 3.0, 6.0, 9.0, 1.0, 4.0, 7.0, 10.0]);
        let mut sorted = bitstream.to_vec();
        sorted.sort_by(f32::total_cmp);
        assert_eq!(sorted, subband_order.to_vec());
    }

    #[test]
    fn detects_a_click_after_quiet_but_not_a_steady_tone() {
        let mut analysis = Analysis::new();
        let mut detector = AttackDetector::new();
        let mut subbands = [[0.0; 18]; 32];
        let tone: Vec<f32> = (0..GRANULE * 4)
            .map(|n| (0.5 * (2.0 * PI * 3_000.0 * n as f64 / 44_100.0).sin()) as f32)
            .collect();
        let mut attacks = Vec::new();
        for granule in tone.chunks_exact(GRANULE) {
            analysis.granule(granule, &mut subbands);
            attacks.push(detector.detect(&subbands));
        }
        // The tone's onset is an attack; its steady state is not.
        assert_ne!(attacks[0], 0);
        assert_eq!((attacks[2], attacks[3]), (0, 0));
        let mut click = vec![0.0; GRANULE];
        click[300] = 0.9;
        analysis.granule(&vec![0.0; GRANULE], &mut subbands);
        detector.detect(&subbands);
        let mut quiet = [[0.0; 18]; 32];
        analysis.granule(&vec![0.0; GRANULE], &mut quiet);
        detector.detect(&quiet);
        analysis.granule(&click, &mut subbands);
        assert_ne!(detector.detect(&subbands), 0);
    }
}
