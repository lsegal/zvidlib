//! The display-management color matrices and the PQ transfer.

use std::sync::OnceLock;

use super::malformed;
use crate::Result;
use crate::dolby_vision::DmData;

/// The display-management payload's color matrices: reshaped IPT to
/// PQ-coded LMS, and linear LMS to linear BT.2020 RGB.
#[derive(Debug)]
pub(super) struct Matrices {
    ipt_to_lms: [f32; 9],
    ipt_offset: [f32; 3],
    lms_to_rgb: [f32; 9],
}

impl Matrices {
    pub(super) fn new(dm: &DmData) -> Result<Self> {
        let ipt_to_lms = dm.ycc_to_rgb_coef.map(|c| f32::from(c) / 8192.0);
        let ipt_offset = dm
            .ycc_to_rgb_offset
            .map(|o| (f64::from(o) / f64::from(1u32 << 28)) as f32);
        let rgb_to_lms = dm.rgb_to_lms_coef.map(|c| f64::from(c) / 16384.0);
        let lms_to_rgb = invert(rgb_to_lms)
            .ok_or_else(|| malformed("the RPU's RGB to LMS matrix cannot be inverted"))?
            .map(|c| c as f32);
        Ok(Self {
            ipt_to_lms,
            ipt_offset,
            lms_to_rgb,
        })
    }

    /// PQ-coded BT.2020 R'G'B', each 0 to 1, of one reshaped IPT sample.
    pub(super) fn ipt_to_pq_rgb(&self, ipt: [f32; 3], tables: &PqTables) -> [f32; 3] {
        let d = [
            ipt[0] - self.ipt_offset[0],
            ipt[1] - self.ipt_offset[1],
            ipt[2] - self.ipt_offset[2],
        ];
        let lms = multiply(&self.ipt_to_lms, d).map(|v| tables.eotf(v));
        multiply(&self.lms_to_rgb, lms).map(|v| tables.inverse_eotf(v))
    }
}

fn multiply(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// The inverse of a row-major 3x3 matrix, or `None` when it is singular.
pub(super) fn invert(m: [f64; 9]) -> Option<[f64; 9]> {
    let cofactor = [
        m[4] * m[8] - m[5] * m[7],
        m[5] * m[6] - m[3] * m[8],
        m[3] * m[7] - m[4] * m[6],
        m[2] * m[7] - m[1] * m[8],
        m[0] * m[8] - m[2] * m[6],
        m[1] * m[6] - m[0] * m[7],
        m[1] * m[5] - m[2] * m[4],
        m[2] * m[3] - m[0] * m[5],
        m[0] * m[4] - m[1] * m[3],
    ];
    let determinant = m[0] * cofactor[0] + m[1] * cofactor[1] + m[2] * cofactor[2];
    if determinant.abs() < 1e-9 {
        return None;
    }
    // The adjugate is the transposed cofactor matrix.
    Some([
        cofactor[0] / determinant,
        cofactor[3] / determinant,
        cofactor[6] / determinant,
        cofactor[1] / determinant,
        cofactor[4] / determinant,
        cofactor[7] / determinant,
        cofactor[2] / determinant,
        cofactor[5] / determinant,
        cofactor[8] / determinant,
    ])
}

/// SMPTE ST 2084 constants.
const M1: f64 = 2610.0 / 16384.0;
const M2: f64 = 2523.0 / 4096.0 * 128.0;
const C1: f64 = 3424.0 / 4096.0;
const C2: f64 = 2413.0 / 4096.0 * 32.0;
const C3: f64 = 2392.0 / 4096.0 * 32.0;

/// The PQ EOTF: a code value 0 to 1 to linear light, 1 being 10,000 cd/m².
pub(super) fn pq_eotf(code: f64) -> f64 {
    let p = code.clamp(0.0, 1.0).powf(1.0 / M2);
    ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1)
}

/// The PQ inverse EOTF: linear light 0 to 1 to a code value.
pub(super) fn pq_inverse_eotf(linear: f64) -> f64 {
    let l = linear.clamp(0.0, 1.0).powf(M1);
    ((C1 + C2 * l) / (1.0 + C3 * l)).powf(M2)
}

/// How many intervals the PQ tables divide their input into.
const TABLE_STEPS: usize = 4096;

/// Tables of the PQ EOTF and its inverse, linearly interpolated. The
/// inverse EOTF is steep near black, so its table is indexed by the fourth
/// root of linear light, over which it is close to linear.
pub(super) struct PqTables {
    eotf: Vec<f32>,
    inverse_eotf: Vec<f32>,
}

pub(super) fn tables() -> &'static PqTables {
    static TABLES: OnceLock<PqTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let steps = TABLE_STEPS as f64;
        PqTables {
            eotf: (0..=TABLE_STEPS)
                .map(|i| pq_eotf(i as f64 / steps) as f32)
                .collect(),
            inverse_eotf: (0..=TABLE_STEPS)
                .map(|i| pq_inverse_eotf((i as f64 / steps).powi(4)) as f32)
                .collect(),
        }
    })
}

impl PqTables {
    pub(super) fn eotf(&self, code: f32) -> f32 {
        lerp(&self.eotf, code.clamp(0.0, 1.0))
    }

    pub(super) fn inverse_eotf(&self, linear: f32) -> f32 {
        lerp(&self.inverse_eotf, linear.clamp(0.0, 1.0).sqrt().sqrt())
    }
}

fn lerp(table: &[f32], t: f32) -> f32 {
    let position = t * TABLE_STEPS as f32;
    let index = (position as usize).min(TABLE_STEPS - 1);
    let fraction = position - index as f32;
    table[index] + (table[index + 1] - table[index]) * fraction
}
