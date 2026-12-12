//! Decoding one AC-3 sync frame's six audio blocks (A/52 sections 5.4.3
//! and 7) into PCM.

use crate::allocation::{AllocationParameters, ChannelAllocation, DeltaAllocation, allocate};
use crate::bits::BitReader;
use crate::header::{Ac3FrameHeader, check_crc, read_frame_header};
use crate::tables::{
    ASYMMETRIC_BITS, CHANNEL_MAP, DB_PER_BIT, FAST_DECAY, FAST_GAIN, FLOOR, REMATRIX_BANDS,
    SLOW_DECAY, SLOW_GAIN,
};
use crate::transform::ChannelTransform;
use crate::{Error, ErrorKind, Result};
use std::sync::OnceLock;

/// Index of the coupling channel in the per-channel arrays; the
/// full-bandwidth channels follow from 1, then the LFE channel.
const COUPLING: usize = 0;
/// The coupling channel, five full-bandwidth channels and the LFE channel.
const MAX_CHANNELS: usize = 7;
const BLOCKS: usize = 6;
const BLOCK_SAMPLES: usize = 256;
const REUSE: u8 = 0;

/// Decoder state that carries from one frame to the next: the transform
/// overlap.
pub(crate) struct DecoderState {
    transforms: Vec<ChannelTransform>,
}

impl DecoderState {
    pub(crate) fn new() -> Self {
        Self {
            transforms: vec![ChannelTransform::new(); MAX_CHANNELS - 1],
        }
    }

    pub(crate) fn reset(&mut self) {
        for transform in &mut self.transforms {
            transform.reset();
        }
    }
}

/// The dither generator (A/52 section 7.3.4): an additive lagged Fibonacci
/// generator, `x[n] = x[n - 24] + x[n - 55]`, seeded from the frame's own
/// bytes. A frame therefore dithers the same however it was reached, so a
/// seek decodes exactly what a decode from the start does. The seeding and
/// the generator are FFmpeg's "consistent noise generation"
/// (`-cons_noisegen 1`), so the output matches FFmpeg's to within float
/// rounding.
struct Dither {
    state: [u32; 64],
    index: usize,
}

impl Dither {
    /// Seeds the 64 lags with a running CRC-32 over 64 equal segments of
    /// `data`.
    fn from_frame(data: &[u8]) -> Self {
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

    /// A uniformly distributed dither mantissa of about ±0.354 of full scale
    /// at 24-bit precision.
    fn mantissa(&mut self) -> i32 {
        let value = self.state[self.index.wrapping_sub(24) & 63]
            .wrapping_add(self.state[self.index.wrapping_sub(55) & 63]);
        self.state[self.index & 63] = value;
        self.index = self.index.wrapping_add(1);
        (((value >> 8) * 181) >> 8) as i32 - 5_931_008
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

/// Everything parsed from the audio blocks that later blocks of the same
/// frame may reuse.
struct BlockState {
    full_bandwidth: usize,
    /// Highest channel index: the LFE channel when present.
    last_channel: usize,
    lfe_channel: Option<usize>,
    acmod: u8,
    short_block: [bool; MAX_CHANNELS],
    dither: [bool; MAX_CHANNELS],
    dynamic_range: [f32; 2],
    coupling: bool,
    in_coupling: [bool; MAX_CHANNELS],
    phase_flags_in_use: bool,
    coupling_band_sizes: [usize; 18],
    coupling_bands: usize,
    /// Coupling coordinates as 24-bit fixed-point fractions.
    coupling_coordinates: [[i32; 18]; MAX_CHANNELS],
    phase_flags: [bool; 18],
    rematrix_bands: usize,
    rematrix_flags: [bool; 4],
    exponent_strategy: [u8; MAX_CHANNELS],
    start: [usize; MAX_CHANNELS],
    end: [usize; MAX_CHANNELS],
    exponents: [[i8; 256]; MAX_CHANNELS],
    parameters: AllocationParameters,
    snr_offset: [i32; MAX_CHANNELS],
    fast_gain: [i32; MAX_CHANNELS],
    delta: [DeltaAllocation; MAX_CHANNELS],
    bap: [[u8; 256]; MAX_CHANNELS],
    /// Dequantized coefficients, mantissa times `2^-exponent` at 24-bit
    /// scale.
    coefficients: [[f32; 256]; MAX_CHANNELS],
}

impl BlockState {
    /// A frame's block state before its first block is read.
    fn new(header: &Ac3FrameHeader, fscod: usize) -> Self {
        let full_bandwidth = header.full_bandwidth_channels();
        let lfe_channel = header.lfe.then_some(full_bandwidth + 1);
        let mut block = Self {
            full_bandwidth,
            last_channel: full_bandwidth + usize::from(header.lfe),
            lfe_channel,
            acmod: header.acmod,
            short_block: [false; MAX_CHANNELS],
            dither: [false; MAX_CHANNELS],
            dynamic_range: [1.0; 2],
            coupling: false,
            in_coupling: [false; MAX_CHANNELS],
            phase_flags_in_use: false,
            coupling_band_sizes: [0; 18],
            coupling_bands: 0,
            coupling_coordinates: [[0; 18]; MAX_CHANNELS],
            phase_flags: [false; 18],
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
            coefficients: [[0.0; 256]; MAX_CHANNELS],
        };
        if let Some(lfe) = lfe_channel {
            block.end[lfe] = 7;
        }
        block
    }
}

/// Decodes one complete sync frame into `1536 * channels` interleaved
/// samples in [`CHANNEL_MAP`] order.
pub(crate) fn decode_frame(
    state: &mut DecoderState,
    frame: &[u8],
) -> Result<(Ac3FrameHeader, Vec<f32>)> {
    let mut dither = Dither::from_frame(frame);
    let mut bits = BitReader::new(frame);
    let parsed = read_frame_header(frame, &mut bits)?;
    let header = parsed.header;
    if frame.len() < header.frame_bytes {
        return Err(codec("AC-3 packet is shorter than its sync frame"));
    }
    let frame = &frame[..header.frame_bytes];
    check_crc(frame)?;

    let mut block = BlockState::new(&header, parsed.fscod);

    let channels = usize::from(header.channels);
    let map = CHANNEL_MAP[usize::from(header.acmod)][usize::from(header.lfe)];
    let mut output = vec![0.0_f32; BLOCKS * BLOCK_SAMPLES * channels];
    let mut pcm = [0.0_f32; BLOCK_SAMPLES];
    for index in 0..BLOCKS {
        decode_block(&mut block, &mut dither, &mut bits, index)?;
        for (out_channel, &decoded) in map.iter().enumerate() {
            let channel = decoded + 1;
            let gain_program = if header.acmod == 0 && decoded < 2 {
                decoded
            } else {
                0
            };
            let gain = block.dynamic_range[gain_program] / 4_194_304.0;
            let mut coefficients = [0.0_f32; 256];
            for (scaled, &value) in coefficients.iter_mut().zip(&block.coefficients[channel]) {
                *scaled = value * gain;
            }
            state.transforms[decoded].block(&coefficients, block.short_block[channel], &mut pcm);
            let base = index * BLOCK_SAMPLES * channels + out_channel;
            for (i, &sample) in pcm.iter().enumerate() {
                output[base + i * channels] = sample;
            }
        }
    }
    Ok((header, output))
}

fn decode_block(
    block: &mut BlockState,
    dither: &mut Dither,
    bits: &mut BitReader<'_>,
    index: usize,
) -> Result<()> {
    let full_bandwidth = block.full_bandwidth;
    let first = index == 0;

    for short in &mut block.short_block[1..=full_bandwidth] {
        *short = bits.flag()?;
    }
    for dither in &mut block.dither[1..=full_bandwidth] {
        *dither = bits.flag()?;
    }
    let programs = if block.acmod == 0 { 2 } else { 1 };
    for gain in &mut block.dynamic_range[..programs] {
        if bits.flag()? {
            *gain = dynamic_range(bits.read(8)? as u8);
        } else if first {
            *gain = 1.0;
        }
    }

    if bits.flag()? {
        coupling_strategy(block, bits)?;
    } else if first {
        return Err(codec("AC-3 block 0 has no coupling strategy"));
    }
    if block.coupling {
        coupling_coordinates(block, bits, first)?;
    }

    if block.acmod == 2 {
        if bits.flag()? {
            block.rematrix_bands = 4;
            if block.coupling && block.start[COUPLING] <= 61 {
                block.rematrix_bands -= 1 + usize::from(block.start[COUPLING] == 37);
            }
            for band in 0..block.rematrix_bands {
                block.rematrix_flags[band] = bits.flag()?;
            }
        } else if first {
            block.rematrix_bands = 0;
        }
    }

    let first_channel = usize::from(!block.coupling);
    for channel in first_channel..=block.last_channel {
        let width = if Some(channel) == block.lfe_channel {
            1
        } else {
            2
        };
        block.exponent_strategy[channel] = bits.read(width)? as u8;
        if first && block.exponent_strategy[channel] == REUSE {
            return Err(codec("AC-3 block 0 reuses exponents"));
        }
    }

    for channel in 1..=full_bandwidth {
        if block.exponent_strategy[channel] != REUSE {
            block.start[channel] = 0;
            block.end[channel] = if block.in_coupling[channel] {
                block.start[COUPLING]
            } else {
                let code = bits.read(6)? as usize;
                if code > 60 {
                    return Err(codec("AC-3 channel bandwidth code is out of range"));
                }
                code * 3 + 73
            };
        }
    }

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

    if bits.flag()? {
        let coarse = (bits.read(6)? as i32 - 15) << 4;
        for channel in first_channel..=block.last_channel {
            block.snr_offset[channel] = (coarse + bits.read(4)? as i32) << 2;
            block.fast_gain[channel] = FAST_GAIN[bits.read(3)? as usize];
        }
    } else if first {
        return Err(codec("AC-3 block 0 has no SNR offsets"));
    }

    if block.coupling {
        if bits.flag()? {
            block.parameters.coupling_fast_leak = bits.read(3)? as i32;
            block.parameters.coupling_slow_leak = bits.read(3)? as i32;
        } else if first {
            return Err(codec("AC-3 block 0 has no coupling leak values"));
        }
    }

    if bits.flag()? {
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
            },
            &mut block.bap[channel],
        )?;
    }

    if bits.flag()? {
        let length = bits.read(9)? as usize;
        bits.skip(length * 8)?;
    }

    decode_mantissas(block, dither, bits)?;

    if block.acmod == 2 {
        rematrix(block);
    }
    Ok(())
}

/// Dynamic range gain word to a linear gain (A/52 section 7.7.1.2).
fn dynamic_range(code: u8) -> f32 {
    let exponent = i32::from(code >> 5) - (i32::from(code >> 7) << 3) - 5;
    2.0_f32.powi(exponent) * f32::from((code & 0x1f) | 0x20)
}

fn coupling_strategy(block: &mut BlockState, bits: &mut BitReader<'_>) -> Result<()> {
    block.coupling = bits.flag()?;
    if !block.coupling {
        block.in_coupling = [false; MAX_CHANNELS];
        block.phase_flags_in_use = false;
        return Ok(());
    }
    if block.acmod < 2 {
        return Err(codec("AC-3 coupling needs at least two channels"));
    }
    for channel in 1..=block.full_bandwidth {
        block.in_coupling[channel] = bits.flag()?;
    }
    if block.acmod == 2 {
        block.phase_flags_in_use = bits.flag()?;
    }
    let begin = bits.read(4)? as usize;
    let end = bits.read(4)? as usize + 3;
    if begin >= end {
        return Err(codec("AC-3 coupling range is empty"));
    }
    block.start[COUPLING] = begin * 12 + 37;
    block.end[COUPLING] = end * 12 + 37;
    let subbands = end - begin;
    let mut bands = 0;
    block.coupling_band_sizes[0] = 12;
    for _ in 1..subbands {
        if bits.flag()? {
            block.coupling_band_sizes[bands] += 12;
        } else {
            bands += 1;
            block.coupling_band_sizes[bands] = 12;
        }
    }
    block.coupling_bands = bands + 1;
    Ok(())
}

fn coupling_coordinates(
    block: &mut BlockState,
    bits: &mut BitReader<'_>,
    first: bool,
) -> Result<()> {
    let mut any = false;
    for channel in 1..=block.full_bandwidth {
        if !block.in_coupling[channel] {
            continue;
        }
        if bits.flag()? {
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
        1 => 1,
        2 => 2,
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
    dither: &mut Dither,
    bits: &mut BitReader<'_>,
) -> Result<()> {
    let mut groups = MantissaGroups::default();
    let mut coupling_done = false;
    for channel in 1..=block.last_channel {
        channel_mantissas(block, dither, bits, &mut groups, channel)?;
        let end = if block.in_coupling[channel] {
            if !coupling_done {
                channel_mantissas(block, dither, bits, &mut groups, COUPLING)?;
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
    generator: &mut Dither,
    bits: &mut BitReader<'_>,
    groups: &mut MantissaGroups,
    channel: usize,
) -> Result<()> {
    // The coupling channel's zero-allocation mantissas are dithered once,
    // when any coupled channel asks for dither (A/52 section 7.3.4);
    // uncoupling then zeroes them again in the channels that do not.
    let dither = if channel == COUPLING {
        (1..=block.full_bandwidth).any(|c| block.in_coupling[c] && block.dither[c])
    } else {
        block.dither[channel]
    };
    for bin in block.start[channel]..block.end[channel] {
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
/// coupling channel and its coordinates (A/52 section 7.4).
fn uncouple(block: &mut BlockState) {
    let mut bin = block.start[COUPLING];
    for band in 0..block.coupling_bands {
        let band_end = bin + block.coupling_band_sizes[band];
        for channel in 1..=block.full_bandwidth {
            if !block.in_coupling[channel] {
                continue;
            }
            let coordinate = block.coupling_coordinates[channel][band] as f32 * (1.0 / 8_388_608.0);
            let undither = !block.dither[channel];
            for i in bin..band_end {
                let value = if undither && block.bap[COUPLING][i] == 0 {
                    0.0
                } else {
                    block.coefficients[COUPLING][i]
                };
                block.coefficients[channel][i] = value * coordinate;
            }
            if channel == 2 && block.phase_flags[band] {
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

fn codec(message: &str) -> Error {
    Error::new(ErrorKind::Codec, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a stream's audio blocks signal, read block by block.
    #[derive(Default)]
    struct BlockSummary {
        blocks: usize,
        /// Blocks with `blksw` set on at least one channel.
        short_blocks: usize,
        /// Blocks in which the two dual-mono programs' gains differ.
        distinct_program_gains: usize,
    }

    fn summarize(mut stream: &[u8]) -> BlockSummary {
        let mut summary = BlockSummary::default();
        while !stream.is_empty() {
            let mut bits = BitReader::new(stream);
            let parsed = read_frame_header(stream, &mut bits).expect("frame header");
            let frame = &stream[..parsed.header.frame_bytes];
            let mut dither = Dither::from_frame(frame);
            let mut block = BlockState::new(&parsed.header, parsed.fscod);
            for index in 0..BLOCKS {
                decode_block(&mut block, &mut dither, &mut bits, index).expect("block");
                summary.blocks += 1;
                summary.short_blocks += usize::from(block.short_block.contains(&true));
                summary.distinct_program_gains +=
                    usize::from(block.dynamic_range[0] != block.dynamic_range[1]);
            }
            stream = &stream[parsed.header.frame_bytes..];
        }
        summary
    }

    /// The block-switching fixture switches some blocks, not all, to the
    /// 256-point transform, so it covers the short transform, the overlap
    /// into and out of short blocks, and long blocks between them.
    #[test]
    fn blksw_fixture_mixes_short_and_long_blocks() {
        let summary = summarize(include_bytes!("../tests/fixtures/ac3_stereo_blksw_48k.ac3"));
        assert!(summary.short_blocks > 0, "no block sets blksw");
        assert!(
            summary.short_blocks < summary.blocks,
            "every block sets blksw"
        );
    }

    /// The dual-mono fixture's second program carries its own `dynrng2`
    /// gains, which differ from the first program's.
    #[test]
    fn dual_mono_fixture_carries_its_own_second_program_gains() {
        let stream = include_bytes!("../tests/fixtures/ac3_dual_mono_44k.ac3");
        let header = crate::parse_ac3_frame_header(stream).expect("header");
        assert_eq!(header.acmod, 0);
        let summary = summarize(stream);
        assert!(
            summary.distinct_program_gains > 0,
            "dynrng2 always equals dynrng"
        );
    }
}
