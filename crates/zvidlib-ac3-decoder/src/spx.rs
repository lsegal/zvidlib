//! E-AC-3 spectral extension (Annex E section E.2.6): synthesizing a
//! channel's high-frequency coefficients from its own lower ones, blended
//! with noise and scaled to the coded band energies.

use crate::block::{BlockState, FrameSyntax};
use crate::dither::Dither;
use crate::eac3_tables::spx_attenuation;

/// Fills each spectral extension channel's coefficients from
/// [`crate::block::SpectralExtension::begin`] to its end. Runs on scaled
/// coefficients, after rematrixing.
pub(crate) fn extend(block: &mut BlockState, syntax: &FrameSyntax, noise: &mut Dither) {
    let spx = block.spx;
    let wraps = wrap_points(&spx.band_sizes[..spx.bands], spx.copy_start, spx.begin);
    for channel in 1..=block.full_bandwidth {
        if !spx.channel[channel] {
            continue;
        }
        let coefficients = &mut block.coefficients[channel];

        // Translation: copy the coefficients from `copy_start` up, wrapping
        // back to `copy_start` whenever a band would run into the extension
        // range or the copy reaches it.
        let mut copy = spx.copy_start;
        let mut insert = spx.begin;
        for (band, &size) in spx.band_sizes[..spx.bands].iter().enumerate() {
            if wraps[band] {
                copy = spx.copy_start;
            }
            for _ in 0..size {
                if copy == spx.begin {
                    copy = spx.copy_start;
                }
                coefficients[insert] = coefficients[copy];
                insert += 1;
                copy += 1;
            }
        }

        let mut energy = [0.0_f32; 17];
        let mut bin = spx.begin;
        for (band, &size) in spx.band_sizes[..spx.bands].iter().enumerate() {
            let sum: f32 = coefficients[bin..bin + size].iter().map(|c| c * c).sum();
            energy[band] = (sum / size as f32).sqrt();
            bin += size;
        }

        // A notch at the start of the extension range and at each wrap.
        if let Some(code) = syntax.spx_attenuation[channel] {
            let notch = [0, 1, 2, 1, 0].map(|bin| spx_attenuation(code, bin));
            let mut bin = spx.begin - 2;
            for (band, &size) in spx.band_sizes[..spx.bands].iter().enumerate() {
                if wraps[band] {
                    for (value, gain) in coefficients[bin..bin + 5].iter_mut().zip(notch) {
                        *value *= gain;
                    }
                }
                bin += size;
            }
        }

        let mut bin = spx.begin;
        for (band, &size) in spx.band_sizes[..spx.bands].iter().enumerate() {
            // The generator's signed 32-bit output scaled to ±1.
            let noise_scale =
                spx.noise_blend[channel][band] * energy[band] * (-1.0 / 2_147_483_648.0);
            let signal_scale = spx.signal_blend[channel][band];
            for value in &mut coefficients[bin..bin + size] {
                let sample = noise_scale * noise.next() as i32 as f32;
                *value = *value * signal_scale + sample;
            }
            bin += size;
        }
    }
}

/// Which bands restart the copy at `copy_start`: the first, and any that
/// would otherwise copy from inside the extension range.
fn wrap_points(sizes: &[usize], copy_start: usize, begin: usize) -> [bool; 17] {
    let mut wraps = [false; 17];
    let mut copy = copy_start;
    for (band, &size) in sizes.iter().enumerate() {
        if band == 0 || copy + size > begin {
            copy = copy_start;
            wraps[band] = true;
        }
        for _ in 0..size {
            if copy == begin {
                copy = copy_start;
            }
            copy += 1;
        }
    }
    wraps
}
