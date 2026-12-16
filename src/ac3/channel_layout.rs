//! AudioToolbox channel layouts in WAVE order: which of a decoder's output
//! channels, named by `AudioChannelLabel`, goes where in the WAVE
//! (`WAVEFORMATEXTENSIBLE`) channel order FFmpeg's decoders and
//! [`super::NativeAc3Decoder`] use. Pure data handling, so it is built and
//! tested on every target, not just macOS.

/// The bytes of an `AudioChannelLayout` before its descriptions: the tag, the
/// bitmap and the description count.
pub(super) const CHANNEL_LAYOUT_HEADER: usize = 12;
/// The bytes of one `AudioChannelDescription`: label, flags and three
/// coordinates.
pub(super) const CHANNEL_DESCRIPTION: usize = 20;

/// The labels of an `AudioChannelLayout` read as 32-bit words.
pub(super) fn layout_labels(layout: &[u32]) -> Vec<u32> {
    let count = layout.get(2).copied().unwrap_or(0) as usize;
    (0..count)
        .map_while(|index| {
            layout
                .get((CHANNEL_LAYOUT_HEADER + index * CHANNEL_DESCRIPTION) / 4)
                .copied()
        })
        .collect()
}

/// For each channel in WAVE order, which of the channels labeled `labels`
/// (AudioToolbox `AudioChannelLabel`s) it is; `None` unless every label is
/// one AC-3 or E-AC-3 can carry and appears once.
pub(super) fn wave_order(labels: &[u32]) -> Option<Vec<usize>> {
    let mut ranked = labels
        .iter()
        .enumerate()
        .map(|(index, &label)| wave_rank(label).map(|rank| (rank, index)))
        .collect::<Option<Vec<_>>>()?;
    ranked.sort_unstable();
    if ranked.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return None;
    }
    Some(ranked.into_iter().map(|(_, index)| index).collect())
}

/// Where a channel goes in WAVE (`WAVEFORMATEXTENSIBLE`) channel order, which
/// FFmpeg's decoders follow: front left, right and center, LFE, back left and
/// right, front left and right of center, back center, side left and right.
fn wave_rank(label: u32) -> Option<u8> {
    Some(match label {
        1 => 0,       // Left
        2 => 1,       // Right
        3 => 2,       // Center
        4 => 3,       // LFEScreen
        33 => 4,      // RearSurroundLeft
        34 => 5,      // RearSurroundRight
        7 => 6,       // LeftCenter
        8 => 7,       // RightCenter
        9 => 8,       // CenterSurround
        5 | 10 => 9,  // LeftSurround, LeftSurroundDirect
        6 | 11 => 10, // RightSurround, RightSurroundDirect
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_order_moves_the_center_and_lfe_ahead_of_the_surrounds() {
        // AudioToolbox's AC-3 5.1 layout, MPEG_5_1_C: L C R Ls Rs LFE.
        assert_eq!(
            wave_order(&[1, 3, 2, 5, 6, 4]),
            Some(vec![0, 2, 1, 5, 3, 4])
        );
        // E-AC-3 7.1: L C R Ls Rs Lrs Rrs LFE.
        assert_eq!(
            wave_order(&[1, 3, 2, 5, 6, 33, 34, 4]),
            Some(vec![0, 2, 1, 7, 5, 6, 3, 4])
        );
        assert_eq!(wave_order(&[1, 2]), Some(vec![0, 1]));
    }

    #[test]
    fn wave_order_places_the_center_pair_and_back_center_after_the_rears() {
        // Lc C Cs R Rc L LFE: the front-of-center pair and the back center go
        // after the front channels and LFE, in that order.
        assert_eq!(
            wave_order(&[7, 3, 9, 2, 8, 1, 4]),
            Some(vec![5, 3, 1, 6, 0, 4, 2])
        );
        // The direct surrounds rank as the side pair, after the back center.
        assert_eq!(wave_order(&[11, 9, 10, 1, 2]), Some(vec![3, 4, 1, 2, 0]));
        // A direct and a plain surround on the same side collide.
        assert_eq!(wave_order(&[5, 10]), None);
    }

    #[test]
    fn wave_order_refuses_unknown_and_repeated_labels() {
        assert_eq!(wave_order(&[1, 2, 42]), None);
        assert_eq!(wave_order(&[1, 1]), None);
    }

    #[test]
    fn layout_labels_reads_each_description_label() {
        let mut layout = vec![0u32, 0, 2];
        layout.extend([3, 0, 0, 0, 0]);
        layout.extend([4, 0, 0, 0, 0]);
        assert_eq!(layout_labels(&layout), [3, 4]);
    }
}
