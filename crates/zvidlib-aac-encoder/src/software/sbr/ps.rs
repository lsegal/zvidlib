//! Parametric stereo parameters for HE-AAC v2 (ISO/IEC 14496-3 subclause
//! 8.6.4): inter-channel intensity differences (IID) and coherence (ICC) in
//! the 20-band configuration with coarse IID steps, one envelope per frame.

use super::super::bits::BitWriter;
use super::qmf::{BANDS, Slot};
use super::tables;
use super::write_code;

/// `bs_extension_id` of `ps_data()` inside SBR's extended data.
pub(super) const EXTENSION_ID: u32 = 2;

/// Stereo parameter bands in the 20-band configuration.
const PARAMETER_BANDS: usize = 20;
/// `bs_iid_mode` and `bs_icc_mode` 1: 20 bands, coarse IID steps.
const MODE_20_BANDS: u32 = 1;

/// Coarse IID steps, in dB, for indices -7 through 7.
const IID_DB: [f32; 15] = [
    -25.0, -18.0, -14.0, -10.0, -7.0, -4.0, -2.0, 0.0, 2.0, 4.0, 7.0, 10.0, 14.0, 18.0, 25.0,
];
/// Coherence values for ICC indices 0 through 7.
const ICC: [f32; 8] = [1.0, 0.937, 0.841_18, 0.600_92, 0.367_64, 0.0, -0.589, -1.0];

/// The parameter band each QMF subband from 3 up belongs to (the 20-band
/// mapping of the hybrid bank's outputs past its low split).
const SUBBAND_TO_PARAMETER: [u8; BANDS - 3] = [
    8, 9, 10, 11, 12, 13, 14, 14, 15, 15, 15, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18,
    18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
];

/// The parameter bands QMF subband `k` feeds. The decoder splits subbands 0
/// to 2 further with its hybrid bank: 0 into bands 0 to 3, 1 into 4 and 5,
/// and 2 into 6 and 7. This analysis has no such split, so each of those
/// bands takes its whole subband's parameters.
fn parameter_bands(k: usize) -> std::ops::Range<usize> {
    match k {
        0 => 0..4,
        1 => 4..6,
        2 => 6..8,
        _ => {
            let band = usize::from(SUBBAND_TO_PARAMETER[k - 3]);
            band..band + 1
        }
    }
}

/// One frame's quantized stereo parameters.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct Parameters {
    /// IID indices, -7 (right louder) through 7 (left louder).
    pub(super) iid: [i32; PARAMETER_BANDS],
    /// ICC indices, 0 (fully coherent) through 7 (opposite phase).
    pub(super) icc: [i32; PARAMETER_BANDS],
}

/// Measures one frame of `slots` QMF slots, where `left_right(l)` returns
/// slot `l`'s left and right analyses.
///
/// The decoder interpolates a frame's parameters toward the values of its
/// envelope at the end of the frame, so they are measured over its second
/// half.
pub(super) fn estimate<'a>(
    left_right: impl Fn(i64) -> (&'a Slot, &'a Slot),
    slots: i64,
) -> Parameters {
    let mut left = [0.0_f64; PARAMETER_BANDS];
    let mut right = [0.0_f64; PARAMETER_BANDS];
    let mut cross = [0.0_f64; PARAMETER_BANDS];
    for l in slots / 2..slots {
        let (l_slot, r_slot) = left_right(l);
        for k in 0..BANDS {
            let [a_re, a_im] = l_slot[k].map(f64::from);
            let [b_re, b_im] = r_slot[k].map(f64::from);
            for band in parameter_bands(k) {
                left[band] += a_re * a_re + a_im * a_im;
                right[band] += b_re * b_re + b_im * b_im;
                cross[band] += a_re * b_re + a_im * b_im;
            }
        }
    }
    let mut iid = [0_i32; PARAMETER_BANDS];
    let mut icc = [0_i32; PARAMETER_BANDS];
    for band in 0..PARAMETER_BANDS {
        let (l, r) = (left[band], right[band]);
        // Silence in both channels is simply mono.
        let floor = 1e-3;
        let db = (10.0 * ((l + floor) / (r + floor)).log10()) as f32;
        iid[band] = nearest(&IID_DB, db) as i32 - 7;
        let coherence = if l > floor && r > floor {
            (cross[band] / (l * r).sqrt()) as f32
        } else {
            1.0
        };
        icc[band] = nearest(&ICC, coherence) as i32;
    }
    Parameters { iid, icc }
}

/// Writes `ps_data()` for one frame's parameters.
pub(super) fn write(parameters: &Parameters, writer: &mut BitWriter) {
    writer.write(1, 1); // enable_ps_header
    writer.write(1, 1); // enable_iid
    writer.write(MODE_20_BANDS, 3);
    writer.write(1, 1); // enable_icc
    writer.write(MODE_20_BANDS, 3);
    writer.write(0, 1); // enable_ext
    writer.write(0, 1); // frame_class: fixed borders
    writer.write(1, 2); // num_env_idx: one envelope
    writer.write(0, 1); // iid_dt: coded across frequency
    let mut previous = 0;
    for &value in &parameters.iid {
        write_code(&tables::IID_COARSE_FREQUENCY, value - previous, writer);
        previous = value;
    }
    writer.write(0, 1); // icc_dt
    previous = 0;
    for &value in &parameters.icc {
        write_code(&tables::ICC_FREQUENCY, value - previous, writer);
        previous = value;
    }
}

/// The index of the entry of `table` nearest `value`.
fn nearest(table: &[f32], value: f32) -> usize {
    (0..table.len())
        .min_by(|a, b| {
            (table[*a] - value)
                .abs()
                .total_cmp(&(table[*b] - value).abs())
        })
        .unwrap_or(0)
}
