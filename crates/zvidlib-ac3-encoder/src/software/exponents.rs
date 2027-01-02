//! Exponent extraction, strategy selection and coding (A/52 sections 7.1
//! and 8.2.5).

/// `chexpstr`/`lfeexpstr` values.
pub(crate) const REUSE: u8 = 0;
pub(crate) const D15: u8 = 1;
pub(crate) const D25: u8 = 2;
pub(crate) const D45: u8 = 3;

/// The largest exponent: a coefficient of `2^-24` or less is coded as zero.
const MAX_EXPONENT: u8 = 24;
/// The largest exponent the 4-bit absolute first exponent can carry.
const MAX_FIRST_EXPONENT: u8 = 15;
/// How far a block's exponents may drift from the previous block's,
/// summed over the channel's bins, before they are sent again rather than
/// reused. FFmpeg's AC-3 encoder uses the same threshold.
const REUSE_THRESHOLD: u32 = 500;

/// The exponent of a coefficient value `v` in `(-1, 1)`: the largest
/// `e <= 24` with `|v| * 2^e < 1`, so the mantissa `v * 2^e` is normalized
/// to `[0.5, 1)` unless the value is too small for any exponent.
pub(crate) fn exponent(value: f32) -> u8 {
    let magnitude = value.abs();
    if magnitude.is_nan() || magnitude == 0.0 {
        return MAX_EXPONENT;
    }
    let mut exponent = 0;
    let mut scaled = magnitude;
    while exponent < MAX_EXPONENT && scaled * 2.0 < 1.0 {
        scaled *= 2.0;
        exponent += 1;
    }
    exponent
}

/// Chooses the exponent strategy of each of a frame's `blocks` blocks for
/// one channel, as FFmpeg's encoder does: block 0 and any block whose
/// exponents moved too far from the previous block's, or that switches to
/// short transforms, sends new exponents, and each run of blocks sharing
/// them is coded more coarsely the fewer blocks it spans. `lfe` channels
/// only have D15.
pub(crate) fn strategies(
    exponents: &[[u8; 256]; 6],
    blocks: usize,
    end: usize,
    short: &[bool; 6],
    lfe: bool,
) -> [u8; 6] {
    let mut strategy = [REUSE; 6];
    strategy[0] = D15;
    for block in 1..blocks {
        let difference: u32 = exponents[block][..end]
            .iter()
            .zip(&exponents[block - 1][..end])
            .map(|(&a, &b)| u32::from(a.abs_diff(b)))
            .sum();
        if difference > REUSE_THRESHOLD || short[block] {
            strategy[block] = D15;
        }
    }
    if lfe {
        return strategy;
    }
    let mut block = 0;
    while block < blocks {
        let mut next = block + 1;
        while next < blocks && strategy[next] == REUSE {
            next += 1;
        }
        strategy[block] = match next - block {
            1 => D45,
            2 | 3 => D25,
            _ => D15,
        };
        block = next;
    }
    strategy
}

/// One channel's exponents as one block codes them: the absolute first
/// exponent, the 7-bit groups of three deltas, and the exponents a decoder
/// rebuilds from them.
pub(crate) struct CodedExponents {
    pub(crate) first: u8,
    pub(crate) groups: Vec<u8>,
    pub(crate) decoded: [u8; 256],
}

/// The number of 7-bit exponent groups a channel of `end` bins codes with
/// `strategy` (A/52 section 7.1.3); the LFE channel's 7 bins make 2.
pub(crate) fn group_count(strategy: u8, end: usize) -> usize {
    let size = 3 << (strategy - 1);
    (end + size - 4) / size
}

/// Codes `exponents[..end]` with `strategy`: each group of 1, 2 or 4 bins
/// takes the smallest exponent among them, so no mantissa overflows, and the
/// differences between neighboring groups are limited to ±2, again by
/// lowering exponents.
pub(crate) fn code(exponents: &[u8; 256], end: usize, strategy: u8) -> CodedExponents {
    let repeat = match strategy {
        D15 => 1,
        D25 => 2,
        _ => 4,
    };
    let groups = group_count(strategy, end);
    // values[0] is bin 0; values[1 + j] covers bins 1 + j * repeat onward.
    let mut values = vec![0_u8; 1 + 3 * groups];
    values[0] = exponents[0].min(MAX_FIRST_EXPONENT);
    for j in 0..3 * groups {
        let start = 1 + j * repeat;
        let stop = (start + repeat).min(end);
        values[j + 1] = if start < end {
            exponents[start..stop]
                .iter()
                .copied()
                .min()
                .unwrap_or(MAX_EXPONENT)
        } else {
            values[j]
        };
    }
    for i in 1..values.len() {
        values[i] = values[i].min(values[i - 1] + 2);
    }
    for i in (0..values.len() - 1).rev() {
        values[i] = values[i].min(values[i + 1] + 2);
    }

    let mut decoded = [0_u8; 256];
    decoded[0] = values[0];
    for (j, &value) in values[1..].iter().enumerate() {
        let start = 1 + j * repeat;
        let stop = (start + repeat).min(256);
        decoded[start..stop].fill(value);
    }
    let coded = values
        .windows(2)
        .map(|pair| pair[1] + 2 - pair[0])
        .collect::<Vec<_>>()
        .chunks(3)
        .map(|deltas| deltas[0] * 25 + deltas[1] * 5 + deltas[2])
        .collect();
    CodedExponents {
        first: values[0],
        groups: coded,
        decoded,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponent_normalizes_the_mantissa() {
        assert_eq!(exponent(0.75), 0);
        assert_eq!(exponent(-0.5), 0);
        assert_eq!(exponent(0.4999), 1);
        assert_eq!(exponent(0.25), 1);
        assert_eq!(exponent(0.0), 24);
        assert_eq!(exponent(f32::NAN), 24);
        assert_eq!(exponent(1e-12), 24);
    }

    /// Rebuilds exponents the way the decoder does.
    fn decode(coded: &CodedExponents, strategy: u8) -> Vec<u8> {
        let repeat = [0, 1, 2, 4][usize::from(strategy)];
        let mut out = vec![coded.first];
        let mut previous = i32::from(coded.first);
        for &group in &coded.groups {
            for delta in [group / 25, group % 25 / 5, group % 5] {
                previous += i32::from(delta) - 2;
                assert!((0..=24).contains(&previous));
                out.extend(std::iter::repeat_n(previous as u8, repeat));
            }
        }
        out
    }

    #[test]
    fn coded_exponents_decode_to_no_more_than_the_input() {
        let mut exponents = [0_u8; 256];
        for (i, exponent) in exponents.iter_mut().enumerate() {
            *exponent = ((i * 7 + i * i) % 25) as u8;
        }
        for end in [7, 73, 100, 253] {
            for strategy in [D15, D25, D45] {
                if end == 7 && strategy != D15 {
                    continue;
                }
                let coded = code(&exponents, end, strategy);
                assert_eq!(coded.groups.len(), group_count(strategy, end));
                let decoded = decode(&coded, strategy);
                assert!(decoded.len() >= end);
                for bin in 0..end {
                    assert_eq!(decoded[bin], coded.decoded[bin]);
                    assert!(decoded[bin] <= exponents[bin], "bin {bin}");
                }
            }
        }
    }

    #[test]
    fn runs_of_reused_blocks_pick_coarser_strategies_when_short() {
        let flat = [[10_u8; 256]; 6];
        let short = [false; 6];
        assert_eq!(
            strategies(&flat, 6, 253, &short, false),
            [D15, 0, 0, 0, 0, 0]
        );
        let mut switched = short;
        switched[3] = true;
        assert_eq!(
            strategies(&flat, 6, 253, &switched, false),
            [D25, 0, 0, D25, 0, 0]
        );
        switched[4] = true;
        assert_eq!(
            strategies(&flat, 6, 253, &switched, false),
            [D25, 0, 0, D45, D25, 0]
        );
        assert_eq!(
            strategies(&flat, 6, 7, &switched, true),
            [D15, 0, 0, D15, D15, 0]
        );
    }
}
