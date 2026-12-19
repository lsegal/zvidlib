//! Decoding one audio block into scaled transform coefficients: AC-3's
//! `audblk` (A/52 sections 5.4.3 and 7) and E-AC-3's (Annex E section
//! E.1.2.4), which keeps AC-3's syntax and adds spectral extension, enhanced
//! coupling and the adaptive hybrid transform.

use crate::allocation::{AllocationParameters, ChannelAllocation, DeltaAllocation, allocate};
use crate::bits::BitReader;
use crate::dither::Dither;
use crate::eac3_tables::{
    DEFAULT_COUPLING_BAND_STRUCTURE, DEFAULT_ECPL_BAND_STRUCTURE, DEFAULT_SPX_BAND_STRUCTURE,
    ECPL_SUBBAND_START, ecpl_amplitude,
};
use crate::tables::{
    ASYMMETRIC_BITS, DB_PER_BIT, FAST_DECAY, FAST_GAIN, FLOOR, REMATRIX_BANDS, SLOW_DECAY,
    SLOW_GAIN,
};
use crate::{Error, ErrorKind, Result, aht, spx};

/// Index of the coupling channel in the per-channel arrays; the
/// full-bandwidth channels follow from 1, then the LFE channel.
pub(crate) const COUPLING: usize = 0;
/// The coupling channel, five full-bandwidth channels and the LFE channel.
pub(crate) const MAX_CHANNELS: usize = 7;
pub(crate) const MAX_BLOCKS: usize = 6;
/// Exponent strategies (A/52 Table 5.21).
pub(crate) const REUSE: u8 = 0;
pub(crate) const D15: u8 = 1;
pub(crate) const D25: u8 = 2;
pub(crate) const D45: u8 = 3;

/// Spectral extension sub-bands (Table E.2.11), the last one included for
/// `spxendf` 7.
const SPX_SUBBANDS: usize = 17;
/// Coupling sub-bands (A/52 Table 7.24).
const COUPLING_SUBBANDS: usize = 18;
/// Enhanced coupling sub-bands (Table E.2.7).
const ECPL_SUBBANDS: usize = 22;

/// What a frame's header says about how its audio blocks are coded. AC-3
/// signals all of this in each block, and E-AC-3 once per frame in `audfrm`.
pub(crate) struct FrameSyntax {
    pub(crate) eac3: bool,
    /// An E-AC-3 independent substream (`strmtyp` 0), which carries the
    /// converter's SNR offsets.
    pub(crate) independent: bool,
    pub(crate) block_switch: bool,
    pub(crate) dither_flags: bool,
    pub(crate) bit_allocation: bool,
    pub(crate) snr_offset_strategy: u8,
    /// The frame's SNR offset under strategy 0.
    pub(crate) frame_snr_offset: i32,
    pub(crate) fast_gain: bool,
    pub(crate) delta: bool,
    pub(crate) skip: bool,
    pub(crate) coupling_strategy: [bool; MAX_BLOCKS],
    pub(crate) coupling_in_use: [bool; MAX_BLOCKS],
    pub(crate) exponent_strategy: [[u8; MAX_CHANNELS]; MAX_BLOCKS],
    /// Channels whose six blocks of mantissas the first block carries,
    /// through the adaptive hybrid transform.
    pub(crate) aht: [bool; MAX_CHANNELS],
    /// Each channel's spectral extension attenuation code, if it has one.
    pub(crate) spx_attenuation: [Option<usize>; MAX_CHANNELS],
}

impl FrameSyntax {
    /// AC-3's syntax, which reads everything from the blocks themselves.
    pub(crate) fn ac3() -> Self {
        Self {
            eac3: false,
            independent: false,
            block_switch: true,
            dither_flags: true,
            bit_allocation: true,
            snr_offset_strategy: 2,
            frame_snr_offset: 0,
            fast_gain: false,
            delta: true,
            skip: true,
            coupling_strategy: [false; MAX_BLOCKS],
            coupling_in_use: [false; MAX_BLOCKS],
            exponent_strategy: [[REUSE; MAX_CHANNELS]; MAX_BLOCKS],
            aht: [false; MAX_CHANNELS],
            spx_attenuation: [None; MAX_CHANNELS],
        }
    }
}

/// Spectral extension state (Annex E section E.2.6).
#[derive(Clone, Copy)]
pub(crate) struct SpectralExtension {
    pub(crate) in_use: bool,
    pub(crate) channel: [bool; MAX_CHANNELS],
    /// `spxbegf`, which the coupling and rematrixing ranges derive from.
    pub(crate) begin_code: usize,
    /// The first coefficient copied.
    pub(crate) copy_start: usize,
    /// The first coefficient synthesized.
    pub(crate) begin: usize,
    /// One past the last coefficient synthesized.
    pub(crate) end: usize,
    band_structure: [bool; SPX_SUBBANDS],
    pub(crate) band_sizes: [usize; SPX_SUBBANDS],
    pub(crate) bands: usize,
    first_coordinates: [bool; MAX_CHANNELS],
    pub(crate) noise_blend: [[f32; SPX_SUBBANDS]; MAX_CHANNELS],
    pub(crate) signal_blend: [[f32; SPX_SUBBANDS]; MAX_CHANNELS],
}

/// Everything parsed from the audio blocks that later blocks of the same
/// frame may reuse.
pub(crate) struct BlockState {
    pub(crate) full_bandwidth: usize,
    /// Highest channel index: the LFE channel when present.
    pub(crate) last_channel: usize,
    pub(crate) lfe_channel: Option<usize>,
    pub(crate) acmod: u8,
    pub(crate) short_block: [bool; MAX_CHANNELS],
    pub(crate) dither: [bool; MAX_CHANNELS],
    pub(crate) dynamic_range: [f32; 2],
    pub(crate) spx: SpectralExtension,
    coupling: bool,
    enhanced_coupling: bool,
    /// `ecplbegf`, which the rematrixing range derives from.
    ecpl_begin_code: usize,
    in_coupling: [bool; MAX_CHANNELS],
    phase_flags_in_use: bool,
    coupling_band_structure: [bool; COUPLING_SUBBANDS],
    ecpl_band_structure: [bool; ECPL_SUBBANDS],
    /// Coupling band sizes in bins, for standard and enhanced coupling.
    coupling_band_sizes: [usize; ECPL_SUBBANDS],
    coupling_bands: usize,
    first_coupling_coordinates: [bool; MAX_CHANNELS],
    first_coupling_leak: bool,
    /// Coupling coordinates as 24-bit fixed-point fractions.
    coupling_coordinates: [[i32; COUPLING_SUBBANDS]; MAX_CHANNELS],
    /// Enhanced coupling amplitudes per band.
    ecpl_amplitudes: [[f32; ECPL_SUBBANDS]; MAX_CHANNELS],
    phase_flags: [bool; COUPLING_SUBBANDS],
    rematrix_bands: usize,
    rematrix_flags: [bool; 4],
    exponent_strategy: [u8; MAX_CHANNELS],
    pub(crate) start: [usize; MAX_CHANNELS],
    pub(crate) end: [usize; MAX_CHANNELS],
    exponents: [[i8; 256]; MAX_CHANNELS],
    parameters: AllocationParameters,
    snr_offset: [i32; MAX_CHANNELS],
    fast_gain: [i32; MAX_CHANNELS],
    delta: [DeltaAllocation; MAX_CHANNELS],
    pub(crate) bap: [[u8; 256]; MAX_CHANNELS],
    /// An AHT channel's six blocks of mantissas per coefficient, after the
    /// inverse DCT, at 24-bit scale.
    aht_mantissas: Box<[[[f32; MAX_BLOCKS]; 256]; MAX_CHANNELS]>,
    /// Coefficients: during decoding, mantissa times `2^-exponent` at 24-bit
    /// scale; once [`decode_block`] returns, with the dynamic range gain and
    /// the transform's scale applied.
    pub(crate) coefficients: [[f32; 256]; MAX_CHANNELS],
}

impl BlockState {
    /// A frame's block state before its first block is read.
    pub(crate) fn new(acmod: u8, lfe: bool, fscod: usize, syntax: &FrameSyntax) -> Self {
        let full_bandwidth = crate::tables::FULL_BANDWIDTH_CHANNELS[usize::from(acmod)];
        let lfe_channel = lfe.then_some(full_bandwidth + 1);
        let mut block = Self {
            full_bandwidth,
            last_channel: full_bandwidth + usize::from(lfe),
            lfe_channel,
            acmod,
            short_block: [false; MAX_CHANNELS],
            dither: [false; MAX_CHANNELS],
            dynamic_range: [1.0; 2],
            spx: SpectralExtension {
                in_use: false,
                channel: [false; MAX_CHANNELS],
                begin_code: 0,
                copy_start: 0,
                begin: 0,
                end: 0,
                band_structure: DEFAULT_SPX_BAND_STRUCTURE,
                band_sizes: [0; SPX_SUBBANDS],
                bands: 0,
                first_coordinates: [true; MAX_CHANNELS],
                noise_blend: [[0.0; SPX_SUBBANDS]; MAX_CHANNELS],
                signal_blend: [[0.0; SPX_SUBBANDS]; MAX_CHANNELS],
            },
            coupling: false,
            enhanced_coupling: false,
            ecpl_begin_code: 0,
            in_coupling: [false; MAX_CHANNELS],
            phase_flags_in_use: false,
            coupling_band_structure: DEFAULT_COUPLING_BAND_STRUCTURE,
            ecpl_band_structure: DEFAULT_ECPL_BAND_STRUCTURE,
            coupling_band_sizes: [0; ECPL_SUBBANDS],
            coupling_bands: 0,
            first_coupling_coordinates: [true; MAX_CHANNELS],
            first_coupling_leak: syntax.eac3,
            coupling_coordinates: [[0; COUPLING_SUBBANDS]; MAX_CHANNELS],
            ecpl_amplitudes: [[0.0; ECPL_SUBBANDS]; MAX_CHANNELS],
            phase_flags: [false; COUPLING_SUBBANDS],
            rematrix_bands: 0,
            rematrix_flags: [false; 4],
            exponent_strategy: [REUSE; MAX_CHANNELS],
            start: [0; MAX_CHANNELS],
            end: [0; MAX_CHANNELS],
            exponents: [[0; 256]; MAX_CHANNELS],
            parameters: AllocationParameters {
                fscod,
                ..AllocationParameters::default()
            },
            snr_offset: [0; MAX_CHANNELS],
            fast_gain: [0; MAX_CHANNELS],
            delta: [DeltaAllocation::default(); MAX_CHANNELS],
            bap: [[0; 256]; MAX_CHANNELS],
            aht_mantissas: Box::new([[[0.0; MAX_BLOCKS]; 256]; MAX_CHANNELS]),
            coefficients: [[0.0; 256]; MAX_CHANNELS],
        };
        if let Some(lfe) = lfe_channel {
            block.end[lfe] = 7;
        }
        if !syntax.bit_allocation {
            // The defaults of Annex E section E.1.2.4 when `bamode` is 0.
            block.parameters.slow_decay = SLOW_DECAY[2];
            block.parameters.fast_decay = FAST_DECAY[1];
            block.parameters.slow_gain = SLOW_GAIN[1];
            block.parameters.db_per_bit = DB_PER_BIT[2];
            block.parameters.floor = FLOOR[7];
        }
        block
    }

    /// The first channel with exponents and mantissas: the coupling channel
    /// when coupling is in use.
    fn first_channel(&self) -> usize {
        usize::from(!self.coupling)
    }
}

/// Decodes audio block `index`, leaving each channel's scaled transform
/// coefficients in [`BlockState::coefficients`].
pub(crate) fn decode_block(
    block: &mut BlockState,
    syntax: &FrameSyntax,
    dither: &mut Dither,
    bits: &mut BitReader<'_>,
    index: usize,
) -> Result<()> {
    let full_bandwidth = block.full_bandwidth;
    let first = index == 0;

    if syntax.block_switch {
        for short in &mut block.short_block[1..=full_bandwidth] {
            *short = bits.flag()?;
        }
    }
    if syntax.dither_flags {
        for dither in &mut block.dither[1..=full_bandwidth] {
            *dither = bits.flag()?;
        }
    } else {
        block.dither[1..=full_bandwidth].fill(true);
    }
    let programs = if block.acmod == 0 { 2 } else { 1 };
    for gain in &mut block.dynamic_range[..programs] {
        if bits.flag()? {
            *gain = dynamic_range(bits.read(8)? as u8);
        } else if first {
            *gain = 1.0;
        }
    }

    if syntax.eac3 {
        if first || bits.flag()? {
            if bits.flag()? {
                spx_strategy(block, bits)?;
            } else {
                block.spx.in_use = false;
                block.spx.channel = [false; MAX_CHANNELS];
                block.spx.first_coordinates = [true; MAX_CHANNELS];
            }
        }
        if block.spx.in_use {
            spx_coordinates(block, bits)?;
        }
    }

    let coupling_strategy = if syntax.eac3 {
        syntax.coupling_strategy[index]
    } else {
        bits.flag()?
    };
    if coupling_strategy {
        let in_use = if syntax.eac3 {
            syntax.coupling_in_use[index]
        } else {
            bits.flag()?
        };
        read_coupling_strategy(block, syntax.eac3, in_use, bits)?;
    } else if first && !syntax.eac3 {
        return Err(codec("AC-3 block 0 has no coupling strategy"));
    }
    if block.coupling {
        if block.enhanced_coupling {
            ecpl_coordinates(block, bits)?;
        } else {
            coupling_coordinates(block, syntax.eac3, bits, first)?;
        }
    }

    if block.acmod == 2 {
        if (syntax.eac3 && first) || bits.flag()? {
            block.rematrix_bands = rematrix_band_count(block);
            for band in 0..block.rematrix_bands {
                block.rematrix_flags[band] = bits.flag()?;
            }
        } else if first {
            block.rematrix_bands = 0;
        }
    }

    let first_channel = block.first_channel();
    for channel in first_channel..=block.last_channel {
        block.exponent_strategy[channel] = if syntax.eac3 {
            syntax.exponent_strategy[index][channel]
        } else {
            let width = if Some(channel) == block.lfe_channel {
                1
            } else {
                2
            };
            bits.read(width)? as u8
        };
        if first && block.exponent_strategy[channel] == REUSE {
            return Err(codec("AC-3 block 0 reuses exponents"));
        }
    }

    for channel in 1..=full_bandwidth {
        if block.exponent_strategy[channel] != REUSE {
            block.start[channel] = 0;
            block.end[channel] = if block.in_coupling[channel] {
                block.start[COUPLING]
            } else if block.spx.channel[channel] {
                block.spx.begin
            } else {
                let code = bits.read(6)? as usize;
                if code > 60 {
                    return Err(codec("AC-3 channel bandwidth code is out of range"));
                }
                code * 3 + 73
            };
        }
    }

    read_exponents(block, bits, first_channel)?;
    read_allocation(block, syntax, bits, first)?;

    for channel in first_channel..=block.last_channel {
        allocate(
            &block.parameters,
            &ChannelAllocation {
                exponents: &block.exponents[channel],
                start: block.start[channel],
                end: block.end[channel],
                fast_gain: block.fast_gain[channel],
                snr_offset: block.snr_offset[channel],
                lfe: Some(channel) == block.lfe_channel,
                delta: &block.delta[channel],
                high_efficiency: syntax.aht[channel],
            },
            &mut block.bap[channel],
        )?;
    }

    if syntax.skip && bits.flag()? {
        let length = bits.read(9)? as usize;
        bits.skip(length * 8)?;
    }

    decode_mantissas(block, syntax, dither, bits, index)?;

    if block.acmod == 2 {
        rematrix(block);
    }
    scale(block);
    if block.spx.in_use {
        spx::extend(block, syntax, dither);
    }
    Ok(())
}

/// Dynamic range gain word to a linear gain (A/52 section 7.7.1.2).
fn dynamic_range(code: u8) -> f32 {
    let exponent = i32::from(code >> 5) - (i32::from(code >> 7) << 3) - 5;
    2.0_f32.powi(exponent) * f32::from((code & 0x1f) | 0x20)
}

/// Reads the spectral extension strategy (Annex E section E.1.3.3).
fn spx_strategy(block: &mut BlockState, bits: &mut BitReader<'_>) -> Result<()> {
    let spx = &mut block.spx;
    spx.in_use = true;
    if block.acmod == 1 {
        spx.channel[1] = true;
    } else {
        for channel in &mut spx.channel[1..=block.full_bandwidth] {
            *channel = bits.flag()?;
        }
    }
    let copy_code = bits.read(2)? as usize;
    let begin_code = bits.read(3)? as usize;
    let end_code = bits.read(3)? as usize;
    let begin = if begin_code < 6 {
        begin_code + 2
    } else {
        begin_code * 2 - 3
    };
    let end = if end_code < 3 {
        end_code + 5
    } else {
        end_code * 2 + 3
    };
    if begin >= end {
        return Err(codec("E-AC-3 spectral extension range is empty"));
    }
    spx.begin_code = begin_code;
    spx.copy_start = copy_code * 12 + 25;
    spx.begin = begin * 12 + 25;
    spx.end = end * 12 + 25;
    if spx.copy_start >= spx.begin {
        return Err(codec("E-AC-3 spectral extension copies from its own range"));
    }
    if bits.flag()? {
        for structure in &mut spx.band_structure[begin + 1..end] {
            *structure = bits.flag()?;
        }
    }
    spx.bands = band_sizes(&spx.band_structure[begin..end], |_| 12, &mut spx.band_sizes);
    Ok(())
}

/// Groups `structure.len()` sub-bands into bands, a set flag merging a
/// sub-band into the band before; the first sub-band always starts a band.
/// Returns the band count, with each band's size in bins in `sizes`.
fn band_sizes(
    structure: &[bool],
    subband_size: impl Fn(usize) -> usize,
    sizes: &mut [usize],
) -> usize {
    let mut bands = 0;
    for (subband, &merge) in structure.iter().enumerate() {
        if subband == 0 || !merge {
            sizes[bands] = 0;
            bands += 1;
        }
        sizes[bands - 1] += subband_size(subband);
    }
    bands
}

/// Reads each channel's spectral extension coordinates and blending
/// factors (Annex E sections E.2.6.3 and E.2.6.4.2.1).
fn spx_coordinates(block: &mut BlockState, bits: &mut BitReader<'_>) -> Result<()> {
    let spx = &mut block.spx;
    for channel in 1..=block.full_bandwidth {
        if !spx.channel[channel] {
            spx.first_coordinates[channel] = true;
            continue;
        }
        if !spx.first_coordinates[channel] && !bits.flag()? {
            continue;
        }
        spx.first_coordinates[channel] = false;
        let blend = bits.read(5)? as f32 * (1.0 / 32.0);
        let master = bits.read(2)? * 3;
        let mut bin = spx.begin;
        for band in 0..spx.bands {
            let size = spx.band_sizes[band];
            let ratio = ((bin + (size >> 1)) as f32 / spx.end as f32 - blend).clamp(0.0, 1.0);
            // The noise is uniform over ±1, so `sqrt(3)` gives it unit
            // variance.
            let noise = (3.0 * ratio).sqrt();
            let signal = (1.0 - ratio).sqrt();
            bin += size;
            let exponent = bits.read(4)?;
            let mantissa = bits.read(2)?;
            let mantissa = if exponent == 15 {
                mantissa << 1
            } else {
                mantissa + 4
            };
            // The coordinate times the 32 of section E.2.6.4.3.
            let coordinate = (mantissa << (25 - exponent - master)) as f32 * (1.0 / 8_388_608.0);
            spx.noise_blend[channel][band] = noise * coordinate;
            spx.signal_blend[channel][band] = signal * coordinate;
        }
    }
    Ok(())
}

fn read_coupling_strategy(
    block: &mut BlockState,
    eac3: bool,
    in_use: bool,
    bits: &mut BitReader<'_>,
) -> Result<()> {
    block.coupling = in_use;
    if !in_use {
        block.in_coupling = [false; MAX_CHANNELS];
        block.first_coupling_coordinates = [true; MAX_CHANNELS];
        block.first_coupling_leak = eac3;
        block.phase_flags_in_use = false;
        block.enhanced_coupling = false;
        return Ok(());
    }
    if block.acmod < 2 {
        return Err(codec("AC-3 coupling needs at least two channels"));
    }
    block.enhanced_coupling = eac3 && bits.flag()?;
    if eac3 && block.acmod == 2 {
        block.in_coupling[1] = true;
        block.in_coupling[2] = true;
    } else {
        for channel in 1..=block.full_bandwidth {
            block.in_coupling[channel] = bits.flag()?;
        }
    }
    if block.enhanced_coupling {
        return read_ecpl_strategy(block, bits);
    }
    if block.acmod == 2 {
        block.phase_flags_in_use = bits.flag()?;
    }
    let begin = bits.read(4)? as usize;
    let end = if block.spx.in_use {
        // The coupling range ends where spectral extension begins.
        (block.spx.begin - 37) / 12
    } else {
        bits.read(4)? as usize + 3
    };
    if begin >= end {
        return Err(codec("AC-3 coupling range is empty"));
    }
    block.start[COUPLING] = begin * 12 + 37;
    block.end[COUPLING] = end * 12 + 37;
    if !eac3 || bits.flag()? {
        for structure in &mut block.coupling_band_structure[begin + 1..end] {
            *structure = bits.flag()?;
        }
    }
    block.coupling_bands = band_sizes(
        &block.coupling_band_structure[begin..end],
        |_| 12,
        &mut block.coupling_band_sizes,
    );
    Ok(())
}

/// Reads the enhanced coupling range and band structure (Annex E section
/// E.2.5.2).
fn read_ecpl_strategy(block: &mut BlockState, bits: &mut BitReader<'_>) -> Result<()> {
    let begin_code = bits.read(4)? as usize;
    let begin = match begin_code {
        0..3 => begin_code * 2,
        3..13 => begin_code + 2,
        _ => begin_code * 2 - 10,
    };
    let end = if block.spx.in_use {
        if block.spx.begin_code < 6 {
            block.spx.begin_code + 5
        } else {
            block.spx.begin_code * 2
        }
    } else {
        bits.read(4)? as usize + 7
    };
    if begin >= end || end > ECPL_SUBBANDS {
        return Err(codec("E-AC-3 enhanced coupling range is empty"));
    }
    block.ecpl_begin_code = begin_code;
    if bits.flag()? {
        // Sub-bands up to the first and up to 8 never merge, so carry no flag.
        let first = (begin + 1).max(9).min(end);
        for structure in &mut block.ecpl_band_structure[first..end] {
            *structure = bits.flag()?;
        }
    }
    block.start[COUPLING] = ECPL_SUBBAND_START[begin];
    block.end[COUPLING] = ECPL_SUBBAND_START[end];
    // Sub-bands up to 8 never merge.
    let structure: Vec<bool> = (begin..end)
        .map(|subband| subband > 8 && block.ecpl_band_structure[subband])
        .collect();
    block.coupling_bands = band_sizes(
        &structure,
        |offset| ECPL_SUBBAND_START[begin + offset + 1] - ECPL_SUBBAND_START[begin + offset],
        &mut block.coupling_band_sizes,
    );
    Ok(())
}

fn coupling_coordinates(
    block: &mut BlockState,
    eac3: bool,
    bits: &mut BitReader<'_>,
    first: bool,
) -> Result<()> {
    let mut any = false;
    for channel in 1..=block.full_bandwidth {
        if !block.in_coupling[channel] {
            block.first_coupling_coordinates[channel] = true;
            continue;
        }
        if (eac3 && block.first_coupling_coordinates[channel]) || bits.flag()? {
            block.first_coupling_coordinates[channel] = false;
            any = true;
            let master = 3 * bits.read(2)?;
            for band in 0..block.coupling_bands {
                let exponent = bits.read(4)?;
                let mantissa = bits.read(4)? as i32;
                let coordinate = if exponent == 15 {
                    mantissa << 22
                } else {
                    (mantissa + 16) << 21
                };
                block.coupling_coordinates[channel][band] = coordinate >> (exponent + master);
            }
        } else if first {
            return Err(codec("AC-3 block 0 has no coupling coordinates"));
        }
    }
    if block.acmod == 2 && any {
        for band in 0..block.coupling_bands {
            block.phase_flags[band] = block.phase_flags_in_use && bits.flag()?;
        }
    }
    Ok(())
}

/// Reads each coupled channel's enhanced coupling amplitudes (Annex E
/// section E.2.5.4), skipping the fields the standard now reserves.
fn ecpl_coordinates(block: &mut BlockState, bits: &mut BitReader<'_>) -> Result<()> {
    bits.skip(1)?;
    let mut first_coupled = None;
    for channel in 1..=block.full_bandwidth {
        if !block.in_coupling[channel] {
            block.first_coupling_coordinates[channel] = true;
            continue;
        }
        let later = *first_coupled.get_or_insert(channel) < channel;
        let (parameters, reserved) = if block.first_coupling_coordinates[channel] {
            block.first_coupling_coordinates[channel] = false;
            (true, later)
        } else {
            (bits.flag()?, later && bits.flag()?)
        };
        if parameters {
            for band in 0..block.coupling_bands {
                block.ecpl_amplitudes[channel][band] = ecpl_amplitude(bits.read(5)?);
            }
        }
        if reserved {
            bits.skip(9 * (block.coupling_bands - 1))?;
        }
        if later {
            bits.skip(1)?;
        }
    }
    Ok(())
}

/// How many rematrixing bands the block has (A/52 section 7.5.2 and Annex E
/// section E.2.3.2).
fn rematrix_band_count(block: &BlockState) -> usize {
    if block.coupling {
        if block.enhanced_coupling {
            match block.ecpl_begin_code {
                0..3 => block.ecpl_begin_code,
                3..5 => 3,
                _ => 4,
            }
        } else {
            match block.start[COUPLING] {
                37 => 2,
                49 | 61 => 3,
                _ => 4,
            }
        }
    } else if block.spx.in_use && block.spx.begin_code < 2 {
        3
    } else {
        4
    }
}

fn read_exponents(
    block: &mut BlockState,
    bits: &mut BitReader<'_>,
    first_channel: usize,
) -> Result<()> {
    for channel in first_channel..=block.last_channel {
        let strategy = block.exponent_strategy[channel];
        if strategy == REUSE {
            continue;
        }
        let group_size = 3 << (strategy - 1);
        let (start, end) = (block.start[channel], block.end[channel]);
        let groups = if channel == COUPLING {
            (end - start) / group_size
        } else {
            (end + group_size - 4) / group_size
        };
        let absolute = bits.read(4)? as i32;
        let exponents = &mut block.exponents[channel];
        if channel == COUPLING {
            decode_exponents(
                bits,
                strategy,
                groups,
                absolute << 1,
                &mut exponents[start..],
            )?;
        } else {
            exponents[0] = absolute as i8;
            decode_exponents(bits, strategy, groups, absolute, &mut exponents[1..])?;
        }
        if channel != COUPLING && Some(channel) != block.lfe_channel {
            bits.skip(2)?; // gainrng
        }
    }
    Ok(())
}

/// Reads the bit allocation parameters, SNR offsets, fast gains, coupling
/// leaks and delta bit allocation.
fn read_allocation(
    block: &mut BlockState,
    syntax: &FrameSyntax,
    bits: &mut BitReader<'_>,
    first: bool,
) -> Result<()> {
    let first_channel = block.first_channel();
    let last_channel = block.last_channel;
    if syntax.bit_allocation {
        if bits.flag()? {
            let parameters = &mut block.parameters;
            parameters.slow_decay = SLOW_DECAY[bits.read(2)? as usize];
            parameters.fast_decay = FAST_DECAY[bits.read(2)? as usize];
            parameters.slow_gain = SLOW_GAIN[bits.read(2)? as usize];
            parameters.db_per_bit = DB_PER_BIT[bits.read(2)? as usize];
            parameters.floor = FLOOR[bits.read(3)? as usize];
        } else if first {
            return Err(codec("AC-3 block 0 has no bit allocation parameters"));
        }
    }

    if !syntax.eac3 {
        if bits.flag()? {
            let coarse = (bits.read(6)? as i32 - 15) << 4;
            for channel in first_channel..=last_channel {
                block.snr_offset[channel] = (coarse + bits.read(4)? as i32) << 2;
                block.fast_gain[channel] = FAST_GAIN[bits.read(3)? as usize];
            }
        } else if first {
            return Err(codec("AC-3 block 0 has no SNR offsets"));
        }
    } else {
        if syntax.snr_offset_strategy == 0 {
            block.snr_offset = [syntax.frame_snr_offset; MAX_CHANNELS];
        } else if first || bits.flag()? {
            let coarse = (bits.read(6)? as i32 - 15) << 4;
            let mut offset = 0;
            for (position, snr_offset) in block.snr_offset[first_channel..=last_channel]
                .iter_mut()
                .enumerate()
            {
                if position == 0 || syntax.snr_offset_strategy == 2 {
                    offset = (coarse + bits.read(4)? as i32) << 2;
                }
                *snr_offset = offset;
            }
        }
        let codes = syntax.fast_gain && bits.flag()?;
        for fast_gain in &mut block.fast_gain[first_channel..=last_channel] {
            *fast_gain = FAST_GAIN[if codes { bits.read(3)? as usize } else { 4 }];
        }
        if syntax.independent && bits.flag()? {
            bits.skip(10)?; // convsnroffst
        }
    }

    if block.coupling {
        if block.first_coupling_leak || bits.flag()? {
            block.parameters.coupling_fast_leak = bits.read(3)? as i32;
            block.parameters.coupling_slow_leak = bits.read(3)? as i32;
        } else if first && !syntax.eac3 {
            return Err(codec("AC-3 block 0 has no coupling leak values"));
        }
        block.first_coupling_leak = false;
    }

    let full_bandwidth = block.full_bandwidth;
    if syntax.delta && bits.flag()? {
        for delta in &mut block.delta[first_channel..=full_bandwidth] {
            delta.mode = bits.read(2)? as u8;
            if delta.mode == 3 {
                return Err(codec(
                    "AC-3 block uses the reserved delta bit allocation mode",
                ));
            }
        }
        for delta in &mut block.delta[first_channel..=full_bandwidth] {
            if delta.mode == 1 {
                delta.segments = bits.read(3)? as usize + 1;
                for segment in 0..delta.segments {
                    delta.offsets[segment] = bits.read(5)? as u8;
                    delta.lengths[segment] = bits.read(4)? as u8;
                    delta.values[segment] = bits.read(3)? as u8;
                }
            }
        }
    } else if first {
        for delta in &mut block.delta {
            delta.mode = 2;
        }
    }
    Ok(())
}

/// Unpacks grouped exponent deltas (A/52 section 7.1.3) into `out`, each
/// repeated by the strategy's group size.
fn decode_exponents(
    bits: &mut BitReader<'_>,
    strategy: u8,
    groups: usize,
    absolute: i32,
    out: &mut [i8],
) -> Result<()> {
    let repeat = match strategy {
        D15 => 1,
        D25 => 2,
        _ => 4,
    };
    if groups * 3 * repeat > out.len() {
        return Err(codec("AC-3 exponents run past the last coefficient"));
    }
    let mut previous = absolute;
    let mut position = 0;
    for _ in 0..groups {
        let packed = bits.read(7)?;
        if packed >= 125 {
            return Err(codec("AC-3 exponent group is out of range"));
        }
        for delta in [packed / 25, (packed % 25) / 5, packed % 5] {
            previous += delta as i32 - 2;
            if !(0..=24).contains(&previous) {
                return Err(codec("AC-3 exponent is out of range"));
            }
            out[position..position + repeat].fill(previous as i8);
            position += repeat;
        }
    }
    Ok(())
}

/// The pending values of grouped mantissas, shared across channels within
/// one block (A/52 section 7.3.5).
#[derive(Default)]
struct MantissaGroups {
    bap1: Vec<i32>,
    bap2: Vec<i32>,
    bap4: Vec<i32>,
}

fn symmetric(code: i32, levels: i32) -> i32 {
    ((code - (levels >> 1)) << 24) / levels
}

fn grouped(
    bits: &mut BitReader<'_>,
    pending: &mut Vec<i32>,
    width: u32,
    levels: i32,
    count: usize,
) -> Result<i32> {
    if let Some(value) = pending.pop() {
        return Ok(value);
    }
    let mut packed = bits.read(width)? as i32;
    let mut codes = [0_i32; 3];
    for code in codes[..count].iter_mut().rev() {
        *code = packed % levels;
        packed /= levels;
    }
    if packed != 0 {
        return Err(codec("AC-3 grouped mantissa is out of range"));
    }
    // Pending values pop from the back, so push them in reverse.
    for &code in codes[1..count].iter().rev() {
        pending.push(symmetric(code, levels));
    }
    Ok(symmetric(codes[0], levels))
}

fn decode_mantissas(
    block: &mut BlockState,
    syntax: &FrameSyntax,
    dither: &mut Dither,
    bits: &mut BitReader<'_>,
    index: usize,
) -> Result<()> {
    let mut groups = MantissaGroups::default();
    let mut coupling_done = false;
    for channel in 1..=block.last_channel {
        channel_mantissas(block, syntax, dither, bits, &mut groups, channel, index)?;
        let end = if block.in_coupling[channel] {
            if !coupling_done {
                channel_mantissas(block, syntax, dither, bits, &mut groups, COUPLING, index)?;
                uncouple(block);
                coupling_done = true;
            }
            block.end[COUPLING]
        } else {
            block.end[channel]
        };
        block.coefficients[channel][end..].fill(0.0);
    }
    Ok(())
}

fn channel_mantissas(
    block: &mut BlockState,
    syntax: &FrameSyntax,
    generator: &mut Dither,
    bits: &mut BitReader<'_>,
    groups: &mut MantissaGroups,
    channel: usize,
    index: usize,
) -> Result<()> {
    let (start, end) = (block.start[channel], block.end[channel]);
    if syntax.aht[channel] {
        if index == 0 {
            aht::read_mantissas(
                bits,
                generator,
                &block.bap[channel][start..end],
                &mut block.aht_mantissas[channel][start..end],
            )?;
        }
        for bin in start..end {
            let exponent = block.exponents[channel][bin];
            block.coefficients[channel][bin] =
                block.aht_mantissas[channel][bin][index] * 2.0_f32.powi(-i32::from(exponent));
        }
        return Ok(());
    }
    // The coupling channel's zero-allocation mantissas are always dithered;
    // uncoupling zeroes them again in the channels that ask for no dither.
    let dither = channel == COUPLING || block.dither[channel];
    for bin in start..end {
        let exponent = block.exponents[channel][bin];
        let mantissa = match block.bap[channel][bin] {
            0 if dither => generator.mantissa(),
            0 => 0,
            1 => grouped(bits, &mut groups.bap1, 5, 3, 3)?,
            2 => grouped(bits, &mut groups.bap2, 7, 5, 3)?,
            3 => symmetric(bits.read(3)? as i32, 7),
            4 => grouped(bits, &mut groups.bap4, 7, 11, 2)?,
            5 => symmetric(bits.read(4)? as i32, 15),
            bap => {
                let width = ASYMMETRIC_BITS[usize::from(bap)];
                bits.read_signed(width)? << (24 - width)
            }
        };
        block.coefficients[channel][bin] = mantissa as f32 * 2.0_f32.powi(-i32::from(exponent));
    }
    Ok(())
}

/// Rebuilds each coupled channel's coupling-range coefficients from the
/// coupling channel and its coordinates (A/52 section 7.4) or enhanced
/// coupling amplitudes (Annex E section E.2.5.5).
fn uncouple(block: &mut BlockState) {
    let mut bin = block.start[COUPLING];
    for band in 0..block.coupling_bands {
        let band_end = bin + block.coupling_band_sizes[band];
        for channel in 1..=block.full_bandwidth {
            if !block.in_coupling[channel] {
                continue;
            }
            let coordinate = if block.enhanced_coupling {
                block.ecpl_amplitudes[channel][band]
            } else {
                block.coupling_coordinates[channel][band] as f32 * (1.0 / 8_388_608.0)
            };
            let undither = !block.dither[channel];
            for i in bin..band_end {
                let value = if undither && block.bap[COUPLING][i] == 0 {
                    0.0
                } else {
                    block.coefficients[COUPLING][i]
                };
                block.coefficients[channel][i] = value * coordinate;
            }
            if channel == 2 && !block.enhanced_coupling && block.phase_flags[band] {
                for value in &mut block.coefficients[2][bin..band_end] {
                    *value = -*value;
                }
            }
        }
        bin = band_end;
    }
}

/// Undoes stereo rematrixing (A/52 section 7.5.4).
fn rematrix(block: &mut BlockState) {
    let end = block.end[1].min(block.end[2]);
    for band in 0..block.rematrix_bands {
        if !block.rematrix_flags[band] {
            continue;
        }
        for i in REMATRIX_BANDS[band]..end.min(REMATRIX_BANDS[band + 1]) {
            let left = block.coefficients[1][i];
            let right = block.coefficients[2][i];
            block.coefficients[1][i] = left + right;
            block.coefficients[2][i] = left - right;
        }
    }
}

/// Applies each channel's dynamic range gain and the scale the inverse
/// transform expects.
fn scale(block: &mut BlockState) {
    for channel in 1..=block.last_channel {
        let program = if block.acmod == 0 && channel <= 2 {
            channel - 1
        } else {
            0
        };
        let gain = block.dynamic_range[program] / 4_194_304.0;
        for value in &mut block.coefficients[channel] {
            *value *= gain;
        }
    }
}

pub(crate) fn codec(message: &str) -> Error {
    Error::new(ErrorKind::Codec, message)
}
