//! The RPU's mapping curves, prepared for evaluation.

use super::{BL_MAX, malformed, unsupported};
use crate::Result;
use crate::dolby_vision::{Coefficient, MappingComponent, MappingPiece, Rpu};

/// One RPU's mapping curves, prepared for evaluation: luma as a table over
/// every 10-bit code value, chroma as pieces.
#[derive(Debug)]
pub(super) struct Curves {
    pub(super) luma: Vec<f32>,
    pub(super) chroma: [Curve; 2],
}

impl Curves {
    pub(super) fn new(rpu: &Rpu, components: &[MappingComponent; 3]) -> Result<Self> {
        let sequence = rpu
            .header
            .sequence_info
            .as_ref()
            .ok_or_else(|| malformed("the RPU's mapping has no sequence information"))?;
        let bit_depths = sequence
            .bit_depths
            .as_ref()
            .ok_or_else(|| malformed("the RPU's mapping has no bit depths"))?;
        if bit_depths.bl_bit_depth() != 10 {
            return Err(unsupported(
                "profile 5 reconstruction needs a 10-bit base layer",
            ));
        }
        if !bit_depths.disable_residual_flag {
            return Err(unsupported(
                "profile 5 reconstruction has no enhancement layer to add",
            ));
        }
        // `coefficient_log2_denom` is at most 32, which the parser checks.
        let denominator = 2f64.powi(sequence.coefficient_log2_denom as i32);
        let value = |c: &Coefficient| -> f32 {
            if sequence.coefficient_data_type == 0 {
                (f64::from(c.int) + f64::from(c.frac) / denominator) as f32
            } else {
                f32::from_bits(c.frac)
            }
        };
        let luma_curve = Curve::new(&components[0], &value)?;
        if luma_curve
            .pieces
            .iter()
            .any(|piece| matches!(piece, Piece::Mmr { .. }))
        {
            return Err(unsupported("luma mapped by MMR"));
        }
        let luma = (0..=1023u16)
            .map(|code| {
                let x = f32::from(code) / BL_MAX;
                luma_curve.map(x, [x, 0.0, 0.0])
            })
            .collect();
        Ok(Self {
            luma,
            chroma: [
                Curve::new(&components[1], &value)?,
                Curve::new(&components[2], &value)?,
            ],
        })
    }
}

/// One component's curve: its pivots, normalized to 0 to 1, and a piece
/// between each pair of them.
#[derive(Debug)]
pub(super) struct Curve {
    pub(super) pivots: Vec<f32>,
    pub(super) pieces: Vec<Piece>,
}

#[derive(Debug)]
pub(super) enum Piece {
    /// `coefficients[i]` multiplies `x^i`.
    Polynomial { coefficients: [f32; 3] },
    /// A constant, then per order the seven coefficients of `y`, `u`, `v`,
    /// `yu`, `yv`, `uv` and `yuv` raised to that order.
    Mmr {
        constant: f32,
        coefficients: Vec<[f32; 7]>,
    },
}

impl Curve {
    fn new(component: &MappingComponent, value: &dyn Fn(&Coefficient) -> f32) -> Result<Self> {
        let pivots: Vec<f32> = component
            .pivots()
            .iter()
            .map(|pivot| *pivot as f32 / BL_MAX)
            .collect();
        if pivots.len() < 2 || component.pieces.len() + 1 != pivots.len() {
            return Err(malformed(
                "a mapping curve needs one piece per pair of pivots",
            ));
        }
        let pieces = component
            .pieces
            .iter()
            .map(|piece| match piece {
                MappingPiece::Polynomial { coefficients } => {
                    let mut c = [0f32; 3];
                    for (slot, coefficient) in c.iter_mut().zip(coefficients) {
                        *slot = value(coefficient);
                    }
                    Piece::Polynomial { coefficients: c }
                }
                MappingPiece::Mmr {
                    constant,
                    coefficients,
                    ..
                } => Piece::Mmr {
                    constant: value(constant),
                    coefficients: coefficients
                        .iter()
                        .map(|row| row.map(|coefficient| value(&coefficient)))
                        .collect(),
                },
            })
            .collect();
        Ok(Self { pivots, pieces })
    }

    /// The output value of `x`, this component's own base-layer value, with
    /// `yuv` the three base-layer components MMR reads. Values outside the
    /// pivots are clamped to them, and the result to 0 to 1.
    pub(super) fn map(&self, x: f32, yuv: [f32; 3]) -> f32 {
        let last = self.pivots.len() - 1;
        let x = x.clamp(self.pivots[0], self.pivots[last]);
        let piece = self.pivots[1..last]
            .iter()
            .take_while(|pivot| x >= **pivot)
            .count();
        let out = match &self.pieces[piece] {
            Piece::Polynomial { coefficients: c } => c[0] + x * (c[1] + x * c[2]),
            Piece::Mmr {
                constant,
                coefficients,
            } => {
                let [y, u, v] = yuv;
                let terms = [y, u, v, y * u, y * v, u * v, y * u * v];
                let mut power = terms;
                let mut sum = *constant;
                for (order, row) in coefficients.iter().enumerate() {
                    if order > 0 {
                        for (p, t) in power.iter_mut().zip(terms) {
                            *p *= t;
                        }
                    }
                    sum += row.iter().zip(power).map(|(c, p)| c * p).sum::<f32>();
                }
                sum
            }
        };
        out.clamp(0.0, 1.0)
    }
}
