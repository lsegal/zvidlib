//! A test-only E-AC-3 bitstream writer: valid sync frames of random
//! exponents and mantissas exercising the syntax FFmpeg's E-AC-3 encoder never
//! writes (AHT, spectral extension, enhanced coupling, short frames,
//! dependent substreams). The bit allocation runs through the decoder's own
//! [`allocate`], so a frame carries exactly the mantissa bits a decoder
//! expects; FFmpeg, which decodes these frames with its own allocation,
//! checks both.
//!
//! `tests/fixtures/README.md` lists how the committed `eac3_*.eac3`
//! fixtures were written with [`fixture_streams`].

use crate::allocation::{AllocationParameters, ChannelAllocation, DeltaAllocation, allocate};
use crate::block::{COUPLING, D15, D25, D45, MAX_CHANNELS, REUSE};
use crate::eac3_tables::{FRAME_EXPONENT_STRATEGY, HEBAP_BITS};
use crate::header::crc16;
use crate::tables::{
    DB_PER_BIT, FAST_DECAY, FAST_GAIN, FLOOR, FULL_BANDWIDTH_CHANNELS, SLOW_DECAY, SLOW_GAIN,
};

/// A deterministic xorshift generator.
#[derive(Clone)]
pub(crate) struct Random(u64);

impl Random {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in `0..n`.
    pub(crate) fn below(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }

    fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }
}

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bits: usize,
}

impl BitWriter {
    fn put(&mut self, count: u32, value: u32) {
        for bit in (0..count).rev() {
            if self.bits % 8 == 0 {
                self.bytes.push(0);
            }
            if value >> bit & 1 == 1 {
                let last = self.bytes.len() - 1;
                self.bytes[last] |= 0x80 >> (self.bits % 8);
            }
            self.bits += 1;
        }
    }

    fn flag(&mut self, value: bool) -> bool {
        self.put(1, u32::from(value));
        value
    }
}

/// Spectral extension codes: `spxstrtf`, `spxbegf` and `spxendf`.
#[derive(Clone, Copy)]
pub(crate) struct Spx {
    pub(crate) copy: u32,
    pub(crate) begin: u32,
    pub(crate) end: u32,
    pub(crate) attenuation: bool,
}

thread_local! {
    /// Which frame of its stream [`write_frame`] is writing.
    static FRAME_NUMBER: std::cell::RefCell<usize> = const { std::cell::RefCell::new(0) };
}

/// What kind of frames to write.
#[derive(Clone, Copy)]
pub(crate) struct Config {
    pub(crate) acmod: u8,
    pub(crate) lfe: bool,
    pub(crate) fscod: u32,
    pub(crate) blocks: usize,
    pub(crate) frame_bytes: usize,
    pub(crate) dependent: Option<u16>,
    /// Coupling begin and end codes (`cplbegf`, `cplendf`, or `ecplbegf`,
    /// `ecplendf` when enhanced); the end is unused with spectral extension.
    pub(crate) coupling: Option<(u32, u32)>,
    pub(crate) enhanced_coupling: bool,
    pub(crate) spx: Option<Spx>,
    pub(crate) aht: bool,
    /// Frame exponent strategy codes rather than per-block strategies.
    pub(crate) frame_exponents: bool,
    /// Every optional syntax element and metadata field on.
    pub(crate) everything: bool,
    /// The frame's coarse SNR offset, which sets how many mantissa bits it
    /// takes.
    pub(crate) coarse_snr: u32,
    /// No dither, unit coupling coordinates, and the same random draws for
    /// standard and enhanced coupling, so that the two decode alike.
    pub(crate) no_dither: bool,
}

impl Config {
    pub(crate) fn new(acmod: u8, lfe: bool) -> Self {
        Self {
            acmod,
            lfe,
            fscod: 0,
            blocks: 6,
            frame_bytes: 2048,
            dependent: None,
            coupling: None,
            enhanced_coupling: false,
            spx: None,
            aht: false,
            frame_exponents: false,
            everything: false,
            coarse_snr: 20,
            no_dither: false,
        }
    }

    fn full_bandwidth(&self) -> usize {
        FULL_BANDWIDTH_CHANNELS[usize::from(self.acmod)]
    }
}

/// A channel's exponents and bit allocation as a decoder sees them.
#[derive(Clone, Copy)]
struct Channel {
    exponents: [i8; 256],
    start: usize,
    end: usize,
    fast_gain: i32,
    bap: [u8; 256],
    delta: DeltaAllocation,
}

impl Default for Channel {
    fn default() -> Self {
        Self {
            exponents: [0; 256],
            start: 0,
            end: 0,
            fast_gain: FAST_GAIN[4],
            bap: [0; 256],
            delta: DeltaAllocation {
                mode: 2,
                ..DeltaAllocation::default()
            },
        }
    }
}

/// Why [`write_frame`] wrote no frame.
enum Retry {
    /// The frame needs more than `frame_bytes`.
    TooLong,
    /// An AHT channel allocates hebap 4, whose vector table FFmpeg 9.1
    /// misreads: its copy of Table E.3.4 lacks the first row, so it decodes
    /// index `i` as the standard's `i + 1`. A fixture FFmpeg's decode is the
    /// reference for draws again instead.
    Hebap4,
}

/// Writes `frames` sync frames of one substream, each in the smallest
/// multiple of 256 bytes from `config.frame_bytes` up that holds it.
pub(crate) fn write_frames(config: &Config, frames: usize, random: &mut Random) -> Vec<Vec<u8>> {
    FRAME_NUMBER.with(|number| *number.borrow_mut() = 0);
    (0..frames)
        .map(|_| {
            let mut config = *config;
            loop {
                let start = random.clone();
                match write_frame(&config, random) {
                    Ok(frame) => {
                        FRAME_NUMBER.with(|number| *number.borrow_mut() += 1);
                        return frame;
                    }
                    Err(Retry::TooLong) => {
                        assert!(
                            config.frame_bytes < 4096,
                            "frame does not fit in 4096 bytes"
                        );
                        *random = start;
                        config.frame_bytes += 256;
                    }
                    Err(Retry::Hebap4) => {}
                }
            }
        })
        .collect()
}

fn write_frame(config: &Config, random: &mut Random) -> Result<Vec<u8>, Retry> {
    let mut w = BitWriter::default();
    let full_bandwidth = config.full_bandwidth();
    let lfe = full_bandwidth + 1;
    let last = full_bandwidth + usize::from(config.lfe);
    let independent = config.dependent.is_none();
    let blocks = config.blocks;
    let everything = config.everything;

    // bsi
    w.put(16, 0x0b77);
    w.put(2, u32::from(!independent));
    w.put(3, 0);
    w.put(11, (config.frame_bytes / 2 - 1) as u32);
    w.put(2, config.fscod);
    w.put(2, [0, 0, 1, 2, 2, 2, 3][blocks]);
    w.put(3, u32::from(config.acmod));
    w.put(1, u32::from(config.lfe));
    w.put(5, 16);
    let programs = if config.acmod == 0 { 2 } else { 1 };
    for _ in 0..programs {
        w.put(5, 27);
        if w.flag(everything) {
            w.put(8, random.below(256));
        }
    }
    if let Some(map) = config.dependent {
        w.put(1, 1);
        w.put(16, u32::from(map));
    }
    if w.flag(everything) {
        if config.acmod > 2 {
            w.put(2, 1);
        }
        if config.acmod & 1 != 0 && config.acmod > 2 {
            w.put(6, 0b100_100);
        }
        if config.acmod & 4 != 0 {
            w.put(6, 0b100_100);
        }
        if config.lfe && w.flag(true) {
            w.put(5, 10);
        }
        if independent {
            for _ in 0..programs {
                if w.flag(true) {
                    w.put(6, 33);
                }
            }
            if w.flag(true) {
                w.put(6, 33);
            }
            w.put(2, 3);
            w.put(5, 1);
            w.put(24, 0);
            if config.acmod < 2 {
                for _ in 0..programs {
                    if w.flag(true) {
                        w.put(14, 0);
                    }
                }
            }
            if w.flag(true) {
                for _ in 0..blocks {
                    if blocks == 1 || w.flag(true) {
                        w.put(5, 3);
                    }
                }
            }
        }
    }
    if w.flag(everything) {
        w.put(5, 0);
        if config.acmod == 2 {
            w.put(4, 0);
        }
        if config.acmod >= 6 {
            w.put(2, 0);
        }
        for _ in 0..programs {
            if w.flag(true) {
                w.put(8, 0x55);
            }
        }
        w.put(1, 0);
    }
    if independent && blocks != 6 {
        w.put(1, 1);
    }
    if w.flag(everything) {
        w.put(6, 1);
        w.put(16, 0);
    }

    // audfrm
    let frame_exponents = blocks == 6 && (config.frame_exponents || config.aht);
    if blocks == 6 {
        w.flag(!frame_exponents);
        w.flag(config.aht);
    }
    w.put(2, 0); // snroffststr: one SNR offset per frame
    let transient = w.flag(everything);
    let stream_start = FRAME_NUMBER.with(|number| *number.borrow()) == 0;
    let block_switch = w.flag(stream_start || everything || random.chance(50));
    let dither_flags = w.flag(everything || config.no_dither);
    let bit_allocation = w.flag(everything || random.chance(50));
    let fast_gain = w.flag(everything);
    let delta = w.flag(everything);
    let skip = w.flag(true);
    let attenuation = w.flag(config.spx.is_some_and(|spx| spx.attenuation));

    let coupled = config.acmod > 1 && config.coupling.is_some();
    let mut coupling_strategy = [false; 6];
    if config.acmod > 1 {
        for (index, strategy) in coupling_strategy[..blocks].iter_mut().enumerate() {
            *strategy = index == 0 || w.flag(!config.aht && random.chance(30));
            if *strategy {
                w.put(1, u32::from(coupled));
            }
        }
    }

    let mut strategies = [[REUSE; MAX_CHANNELS]; 6];
    if frame_exponents {
        let first = usize::from(!coupled);
        for channel in first..=full_bandwidth {
            let code = if config.aht { 0 } else { random.below(32) };
            w.put(5, code);
            for (block, strategy) in strategies
                .iter_mut()
                .zip(FRAME_EXPONENT_STRATEGY[code as usize])
            {
                block[channel] = strategy;
            }
        }
    } else {
        for (index, strategies) in strategies[..blocks].iter_mut().enumerate() {
            for strategy_slot in &mut strategies[usize::from(!coupled)..=full_bandwidth] {
                let strategy = if index == 0 {
                    [D15, D25, D45][random.below(3) as usize]
                } else {
                    [REUSE, REUSE, D15, D25, D45][random.below(5) as usize]
                };
                *strategy_slot = strategy;
                w.put(2, u32::from(strategy));
            }
        }
    }
    if config.lfe {
        for (index, strategies) in strategies[..blocks].iter_mut().enumerate() {
            strategies[lfe] = if index == 0 || (!config.aht && random.chance(30)) {
                D15
            } else {
                REUSE
            };
            w.put(1, u32::from(strategies[lfe]));
        }
    }
    if independent && (blocks == 6 || w.flag(everything)) {
        w.put(5 * full_bandwidth as u32, 0);
    }
    let mut aht = [false; MAX_CHANNELS];
    if config.aht {
        if coupled {
            aht[COUPLING] = w.flag(true);
        }
        for (channel, aht) in aht.iter_mut().enumerate().take(last + 1).skip(1) {
            // Leave the second channel on the ordinary quantizers.
            *aht = w.flag(channel != 2);
        }
    }
    let snr = ((config.coarse_snr as i32 - 15) << 4) + 8;
    w.put(6, config.coarse_snr);
    w.put(4, 8);
    if transient {
        for _ in 0..full_bandwidth {
            if w.flag(true) {
                w.put(10, random.below(1024));
                w.put(8, random.below(256));
            }
        }
    }
    let mut spx_attenuation = [false; MAX_CHANNELS];
    if attenuation {
        for flag in &mut spx_attenuation[1..=full_bandwidth] {
            *flag = w.flag(true);
            if *flag {
                w.put(5, random.below(32));
            }
        }
    }
    if blocks > 1 && w.flag(everything) {
        let words = config.frame_bytes / 2;
        let width = 4 + words.next_power_of_two().trailing_zeros();
        for _ in 0..(blocks as u32 - 1) * width {
            w.put(1, 0);
        }
    }

    let mut parameters = AllocationParameters {
        fscod: config.fscod as usize,
        slow_decay: SLOW_DECAY[2],
        fast_decay: FAST_DECAY[1],
        slow_gain: SLOW_GAIN[1],
        db_per_bit: DB_PER_BIT[2],
        floor: FLOOR[7],
        ..AllocationParameters::default()
    };
    let mut channels = [Channel::default(); MAX_CHANNELS];
    channels[lfe].end = 7;
    let mut in_spx = [false; MAX_CHANNELS];
    let mut spx_in_use = false;
    let mut spx_structure = crate::eac3_tables::DEFAULT_SPX_BAND_STRUCTURE;
    let mut spx_bands = 0;
    let mut spx_begin = 0;
    let mut first_spx = [true; MAX_CHANNELS];
    let mut in_coupling = [false; MAX_CHANNELS];
    let mut first_coupling = [true; MAX_CHANNELS];
    let mut first_leak = true;
    let mut coupling_bands = 0;
    let mut hebap_4 = false;
    for index in 0..blocks {
        let first = index == 0;
        if block_switch {
            // FFmpeg's decoder starts out as if its overlap were downmixed,
            // so the first block in which channels switch transforms
            // differently "upmixes" the overlap, copying or clearing some
            // channels'. Making that the stream's first block, whose overlap
            // is all zero anyway, keeps FFmpeg's decode a valid reference.
            for channel in 0..full_bandwidth {
                w.flag(if stream_start && first {
                    channel == 0
                } else {
                    random.chance(25)
                });
            }
        }
        if dither_flags {
            for _ in 0..full_bandwidth {
                w.flag(!config.no_dither && random.chance(60));
            }
        }
        for _ in 0..programs {
            if w.flag(random.chance(30)) {
                w.put(8, [0x00, 0x20, 0x40, 0xe0, 0xf8][random.below(5) as usize]);
            }
        }

        // Spectral extension. A new strategy can change the band count, so
        // new coordinates follow it.
        let new_spx = first || w.flag(random.chance(30));
        if new_spx {
            spx_in_use = w.flag(config.spx.is_some());
            if spx_in_use {
                let spx = config.spx.expect("spectral extension");
                for (channel, used) in in_spx
                    .iter_mut()
                    .enumerate()
                    .take(full_bandwidth + 1)
                    .skip(1)
                {
                    *used = config.acmod == 1 || w.flag(channel != 2 || everything);
                }
                w.put(2, spx.copy);
                w.put(3, spx.begin);
                w.put(3, spx.end);
                let begin = if spx.begin < 6 {
                    spx.begin + 2
                } else {
                    spx.begin * 2 - 3
                } as usize;
                let end = if spx.end < 3 {
                    spx.end + 5
                } else {
                    spx.end * 2 + 3
                } as usize;
                spx_begin = begin * 12 + 25;
                if w.flag(!first || random.chance(50)) {
                    for structure in &mut spx_structure[begin + 1..end] {
                        *structure = w.flag(random.chance(50));
                    }
                }
                spx_bands = 1 + spx_structure[begin + 1..end]
                    .iter()
                    .filter(|&&merge| !merge)
                    .count();
            }
        }
        if spx_in_use {
            for channel in 1..=full_bandwidth {
                if !in_spx[channel] {
                    first_spx[channel] = true;
                    continue;
                }
                if first_spx[channel] || w.flag(new_spx || random.chance(50)) {
                    first_spx[channel] = false;
                    w.put(5, random.below(32));
                    w.put(2, random.below(2));
                    for _ in 0..spx_bands {
                        w.put(4, random.below(4));
                        w.put(2, random.below(4));
                    }
                }
            }
        }

        // Coupling.
        if coupling_strategy[index] && coupled {
            let (begin, end) = config.coupling.expect("coupling");
            w.flag(config.enhanced_coupling);
            if config.acmod != 2 {
                for (channel, coupled) in in_coupling
                    .iter_mut()
                    .enumerate()
                    .take(full_bandwidth + 1)
                    .skip(1)
                {
                    *coupled = w.flag(channel != 2);
                }
            } else {
                in_coupling[1] = true;
                in_coupling[2] = true;
            }
            let (start_bin, end_bin);
            if config.enhanced_coupling {
                use crate::eac3_tables::ECPL_SUBBAND_START;
                w.put(4, begin);
                let begin_subband = match begin {
                    0..3 => begin * 2,
                    3..13 => begin + 2,
                    _ => begin * 2 - 10,
                } as usize;
                let end_subband = if let Some(spx) = config.spx {
                    let code = spx.begin;
                    (if code < 6 { code + 5 } else { code * 2 }) as usize
                } else {
                    w.put(4, end);
                    end as usize + 7
                };
                w.flag(false);
                start_bin = ECPL_SUBBAND_START[begin_subband];
                end_bin = ECPL_SUBBAND_START[end_subband];
                coupling_bands = (begin_subband..end_subband)
                    .filter(|&subband| {
                        subband == begin_subband
                            || !(subband > 8
                                && crate::eac3_tables::DEFAULT_ECPL_BAND_STRUCTURE[subband])
                    })
                    .count();
            } else {
                if config.acmod == 2 {
                    w.flag(true);
                }
                w.put(4, begin);
                let end_subband = if config.spx.is_some() {
                    (spx_begin - 37) / 12
                } else {
                    w.put(4, end);
                    end as usize + 3
                };
                start_bin = begin as usize * 12 + 37;
                end_bin = end_subband * 12 + 37;
                coupling_bands = 1;
                if w.flag(true) {
                    for _ in begin as usize + 1..end_subband {
                        coupling_bands +=
                            usize::from(!w.flag(!config.no_dither && random.chance(50)));
                    }
                }
            }
            channels[COUPLING].start = start_bin;
            channels[COUPLING].end = end_bin;
        }
        if coupled {
            if config.enhanced_coupling {
                w.put(1, 0);
                let mut first_coupled = None;
                for channel in 1..=full_bandwidth {
                    if !in_coupling[channel] {
                        continue;
                    }
                    let later = *first_coupled.get_or_insert(channel) < channel;
                    let (parameters, reserved) = if first_coupling[channel] {
                        first_coupling[channel] = false;
                        (true, later)
                    } else {
                        let parameters = w.flag(coupling_strategy[index] || random.chance(50));
                        (
                            parameters,
                            later && w.flag(!config.no_dither && random.chance(50)),
                        )
                    };
                    if parameters {
                        for _ in 0..coupling_bands {
                            // Gain 1, matching the standard coupling stream
                            // the enhanced one is compared with.
                            w.put(5, 0);
                        }
                    }
                    if reserved {
                        for _ in 0..9 * (coupling_bands - 1) {
                            w.put(1, u32::from(!config.no_dither && random.chance(50)));
                        }
                    }
                    if later {
                        w.put(1, u32::from(!config.no_dither && random.chance(50)));
                    }
                }
            } else {
                let mut any = false;
                for channel in 1..=full_bandwidth {
                    if !in_coupling[channel] {
                        continue;
                    }
                    if first_coupling[channel]
                        || w.flag(coupling_strategy[index] || random.chance(50))
                    {
                        first_coupling[channel] = false;
                        any = true;
                        let unit = config.no_dither;
                        w.put(2, if unit { 0 } else { random.below(2) });
                        for _ in 0..coupling_bands {
                            // Exponent 2 and mantissa 0 code a coordinate of
                            // exactly 1.
                            w.put(4, if unit { 2 } else { random.below(6) });
                            w.put(4, if unit { 0 } else { random.below(16) });
                        }
                    }
                }
                if config.acmod == 2 && any {
                    for _ in 0..coupling_bands {
                        w.flag(!config.no_dither && random.chance(30));
                    }
                }
            }
        }

        if config.acmod == 2 {
            let bands = rematrix_bands(coupled, config, spx_begin, channels[COUPLING].start);
            if first || w.flag(random.chance(50)) {
                for _ in 0..bands {
                    w.flag(random.chance(50));
                }
            }
        }

        let first_channel = usize::from(!coupled);
        for channel in 1..=full_bandwidth {
            if strategies[index][channel] == REUSE {
                continue;
            }
            channels[channel].end = if in_coupling[channel] {
                channels[COUPLING].start
            } else if in_spx[channel] {
                spx_begin
            } else {
                let code = 30 + random.below(31);
                w.put(6, code);
                code as usize * 3 + 73
            };
        }
        for channel in first_channel..=last {
            let strategy = strategies[index][channel];
            if strategy != REUSE {
                write_exponents(
                    &mut w,
                    random,
                    &mut channels[channel],
                    channel,
                    strategy,
                    channel == lfe,
                );
            }
        }

        if bit_allocation && w.flag(first || random.chance(40)) {
            let codes = [
                random.below(4),
                random.below(4),
                random.below(4),
                random.below(4),
                random.below(7),
            ];
            parameters.slow_decay = SLOW_DECAY[codes[0] as usize];
            parameters.fast_decay = FAST_DECAY[codes[1] as usize];
            parameters.slow_gain = SLOW_GAIN[codes[2] as usize];
            parameters.db_per_bit = DB_PER_BIT[codes[3] as usize];
            parameters.floor = FLOOR[codes[4] as usize];
            for (code, width) in codes.into_iter().zip([2, 2, 2, 2, 3]) {
                w.put(width, code);
            }
        }
        if fast_gain {
            w.put(1, 1);
            for state in &mut channels[first_channel..=last] {
                let code = random.below(8);
                state.fast_gain = FAST_GAIN[code as usize];
                w.put(3, code);
            }
        }
        if independent && w.flag(everything) {
            w.put(10, random.below(1024));
        }
        if coupled && (first_leak || w.flag(random.chance(50))) {
            first_leak = false;
            parameters.coupling_fast_leak = random.below(8) as i32;
            parameters.coupling_slow_leak = random.below(8) as i32;
            w.put(3, parameters.coupling_fast_leak as u32);
            w.put(3, parameters.coupling_slow_leak as u32);
        }
        if delta && w.flag(true) {
            for state in &mut channels[first_channel..=full_bandwidth] {
                let mode = if random.chance(50) { 1 } else { 2 };
                state.delta.mode = mode;
                w.put(2, u32::from(mode));
            }
            for state in &mut channels[first_channel..=full_bandwidth] {
                let delta = &mut state.delta;
                if delta.mode == 1 {
                    delta.segments = 1 + random.below(2) as usize;
                    w.put(3, delta.segments as u32 - 1);
                    for segment in 0..delta.segments {
                        delta.offsets[segment] = random.below(4) as u8;
                        delta.lengths[segment] = 1 + random.below(3) as u8;
                        delta.values[segment] = random.below(8) as u8;
                        w.put(5, u32::from(delta.offsets[segment]));
                        w.put(4, u32::from(delta.lengths[segment]));
                        w.put(3, u32::from(delta.values[segment]));
                    }
                }
            }
        }
        if skip && w.flag(random.chance(30)) {
            let length = random.below(4);
            w.put(9, length);
            w.put(8 * length, 0);
        }

        for channel in first_channel..=last {
            let state = &mut channels[channel];
            allocate(
                &parameters,
                &ChannelAllocation {
                    exponents: &state.exponents,
                    start: state.start,
                    end: state.end,
                    fast_gain: state.fast_gain,
                    snr_offset: snr << 2,
                    lfe: channel == lfe,
                    delta: &state.delta,
                    high_efficiency: aht[channel],
                },
                &mut state.bap,
            )
            .expect("allocation");
        }

        let mut groups = [0_u32; 3];
        let mut coupling_written = false;
        for channel in 1..=last {
            write_mantissas(
                &mut w,
                random,
                &channels[channel],
                aht[channel],
                index,
                &mut groups,
            );
            if coupled && in_coupling[channel] && !coupling_written {
                write_mantissas(
                    &mut w,
                    random,
                    &channels[COUPLING],
                    aht[COUPLING],
                    index,
                    &mut groups,
                );
                coupling_written = true;
            }
        }
        if index == 0 {
            hebap_4 |= (first_channel..=last).any(|channel| {
                let state = &channels[channel];
                aht[channel] && state.bap[state.start..state.end].contains(&4)
            });
        }
    }

    // auxdata and errorcheck: auxdatae, encinfo and crc2 end the frame.
    let end = config.frame_bytes * 8 - 18;
    if w.bits > end {
        return Err(Retry::TooLong);
    }
    if hebap_4 {
        return Err(Retry::Hebap4);
    }
    while w.bits < end {
        w.put(1, 0);
    }
    w.put(2, 0);
    let crc = crc16(&w.bytes[2..]);
    w.put(16, u32::from(crc));
    Ok(w.bytes)
}

fn rematrix_bands(
    coupled: bool,
    config: &Config,
    spx_begin: usize,
    coupling_start: usize,
) -> usize {
    if coupled && config.enhanced_coupling {
        let code = config.coupling.expect("coupling").0 as usize;
        match code {
            0..3 => code,
            3..5 => 3,
            _ => 4,
        }
    } else if coupled {
        match coupling_start {
            37 => 2,
            49 | 61 => 3,
            _ => 4,
        }
    } else if config.spx.is_some() && spx_begin <= 61 {
        3
    } else {
        4
    }
}

/// Writes random exponents for `state.start..state.end`, recording them as a
/// decoder unpacks them.
fn write_exponents(
    w: &mut BitWriter,
    random: &mut Random,
    state: &mut Channel,
    channel: usize,
    strategy: u8,
    lfe: bool,
) {
    let group_size = 3 << (strategy - 1);
    let repeat = [0, 1, 2, 4][usize::from(strategy)];
    let (groups, mut previous, mut position) = if channel == COUPLING {
        let absolute = 3 + random.below(4);
        w.put(4, absolute);
        (
            (state.end - state.start) / group_size,
            absolute as i32 * 2,
            state.start,
        )
    } else {
        let absolute = 2 + random.below(6);
        w.put(4, absolute);
        state.exponents[0] = absolute as i8;
        (
            (state.end + group_size - 4) / group_size,
            absolute as i32,
            1,
        )
    };
    for _ in 0..groups {
        let mut packed = 0;
        for _ in 0..3 {
            let low = if previous < 4 { 2 } else { 0 };
            let high = if previous > 16 { 2 } else { 4 };
            let delta = low + random.below(high - low + 1);
            previous += delta as i32 - 2;
            packed = packed * 5 + delta;
            state.exponents[position..position + repeat].fill(previous as i8);
            position += repeat;
        }
        w.put(7, packed);
    }
    if channel != COUPLING && !lfe {
        w.put(2, random.below(4));
    }
}

/// Writes one channel's mantissas for its bit allocation, or for an AHT
/// channel in the first block, all six blocks' worth.
fn write_mantissas(
    w: &mut BitWriter,
    random: &mut Random,
    state: &Channel,
    aht: bool,
    index: usize,
    groups: &mut [u32; 3],
) {
    let bins = state.start..state.end;
    if aht {
        if index == 0 {
            write_aht_mantissas(w, random, &state.bap[bins]);
        }
        return;
    }
    for bin in bins {
        match state.bap[bin] {
            0 => {}
            1 => grouped(w, random, &mut groups[0], 5, 27, 2),
            2 => grouped(w, random, &mut groups[1], 7, 125, 2),
            3 => w.put(3, random.below(7)),
            4 => grouped(w, random, &mut groups[2], 7, 121, 1),
            5 => w.put(4, random.below(15)),
            bap => {
                let width = crate::tables::ASYMMETRIC_BITS[usize::from(bap)];
                w.put(width, random.below(1 << width));
            }
        }
    }
}

fn grouped(
    w: &mut BitWriter,
    random: &mut Random,
    pending: &mut u32,
    width: u32,
    codes: u32,
    rest: u32,
) {
    if *pending > 0 {
        *pending -= 1;
    } else {
        w.put(width, random.below(codes));
        *pending = rest;
    }
}

fn write_aht_mantissas(w: &mut BitWriter, random: &mut Random, hebaps: &[u8]) {
    let mode = random.below(4);
    w.put(2, mode);
    let end = if mode < 2 { 12 } else { 17 };
    let gained: Vec<bool> = hebaps
        .iter()
        .map(|&h| mode != 0 && (8..end).contains(&h))
        .collect();
    let count = gained.iter().filter(|&&g| g).count();
    let mut gains = Vec::new();
    match mode {
        1 | 2 => {
            for _ in 0..count {
                let bit = random.below(2);
                w.put(1, bit);
                gains.push(bit << (mode - 1));
            }
        }
        3 => {
            for _ in 0..count.div_ceil(3) {
                let group = random.below(27);
                w.put(5, group);
                gains.extend([group / 9, group % 9 / 3, group % 3]);
            }
        }
        _ => {}
    }
    let mut gains = gains.into_iter();
    for (&hebap, &gained) in hebaps.iter().zip(&gained) {
        let length = HEBAP_BITS[usize::from(hebap)];
        match hebap {
            0 => {}
            1..=7 => w.put(length, random.below(1 << length)),
            _ => {
                let gain = if gained { gains.next().unwrap_or(0) } else { 0 };
                let small = length - gain;
                for _ in 0..6 {
                    let tag = 1 << (small - 1);
                    // A large mantissa now and then, after its tag.
                    let value = if gain != 0 && random.chance(20) {
                        tag
                    } else {
                        random.below(1 << small)
                    };
                    w.put(small, value);
                    if gain != 0 && value == tag {
                        let large = length - (2 - gain);
                        w.put(large, random.below(1 << large));
                    }
                }
            }
        }
    }
}

/// Interleaves an independent substream's frames with a dependent
/// substream's, each independent frame followed by its dependent one.
fn with_dependent(independent: Vec<Vec<u8>>, dependent: Vec<Vec<u8>>) -> Vec<u8> {
    independent
        .into_iter()
        .zip(dependent)
        .flat_map(|(independent, dependent)| [independent, dependent])
        .flatten()
        .collect()
}

/// The synthetic fixtures `tests/ffmpeg_reference.rs` holds to FFmpeg's
/// decode, by file name, each 12288 samples per channel long.
pub(crate) fn fixture_streams() -> Vec<(&'static str, Vec<u8>)> {
    const SAMPLES: usize = 12_288;
    let mut random = Random::new(883);
    let mut streams = Vec::new();

    // Coupled stereo whose channels, coupling channel included, use the AHT.
    let mut aht = Config::new(2, false);
    aht.coupling = Some((2, 9));
    aht.aht = true;
    aht.frame_bytes = 3072;
    streams.push((
        "eac3_aht_stereo_48k.eac3",
        write_frames(&aht, SAMPLES / 1536, &mut random).concat(),
    ));

    // 5.1 with spectral extension above coupling, its attenuation notch,
    // and every optional syntax element and metadata field.
    let mut spx = Config::new(7, true);
    spx.coupling = Some((0, 0));
    spx.spx = Some(Spx {
        copy: 1,
        begin: 3,
        end: 6,
        attenuation: true,
    });
    spx.everything = true;
    spx.frame_bytes = 4096;
    spx.coarse_snr = 17;
    streams.push((
        "eac3_spx_5_1_48k.eac3",
        write_frames(&spx, SAMPLES / 1536, &mut random).concat(),
    ));

    // 7.1: AHT 5.1 with frame exponent strategies, then a dependent
    // substream carrying the surround channels, Ls and Rs replacing the
    // independent substream's and the back pair (Lrs/Rrs) added, with
    // spectral extension. This is the layout of the standard's own example
    // and of 7.1 streams in the wild.
    let mut main = Config::new(7, true);
    main.coupling = Some((1, 8));
    main.aht = true;
    main.frame_bytes = 4096;
    main.coarse_snr = 16;
    let mut back = Config::new(6, false);
    back.dependent = Some(1 << (15 - 3) | 1 << (15 - 4) | 1 << (15 - 6));
    back.spx = Some(Spx {
        copy: 0,
        begin: 5,
        end: 7,
        attenuation: false,
    });
    back.frame_exponents = true;
    back.frame_bytes = 2048;
    let frames = SAMPLES / 1536;
    streams.push((
        "eac3_7_1_48k.eac3",
        with_dependent(
            write_frames(&main, frames, &mut random),
            write_frames(&back, frames, &mut random),
        ),
    ));

    // Mono at 44.1 kHz in one-block frames with spectral extension.
    let mut mono = Config::new(1, false);
    mono.fscod = 1;
    mono.blocks = 1;
    mono.frame_bytes = 384;
    mono.spx = Some(Spx {
        copy: 2,
        begin: 6,
        end: 7,
        attenuation: true,
    });
    streams.push((
        "eac3_mono_1blk_44k.eac3",
        write_frames(&mono, SAMPLES / 256, &mut random).concat(),
    ));

    // 2/1 with LFE at 32 kHz in three-block frames, coupled, with every
    // optional syntax element.
    let mut short = Config::new(4, true);
    short.fscod = 2;
    short.blocks = 3;
    short.coupling = Some((3, 10));
    short.everything = true;
    short.frame_bytes = 1536;
    streams.push((
        "eac3_2_1_lfe_3blk_32k.eac3",
        write_frames(&short, SAMPLES / 768, &mut random).concat(),
    ));

    // Dual mono in two-block frames.
    let mut dual = Config::new(0, false);
    dual.blocks = 2;
    dual.frame_bytes = 768;
    streams.push((
        "eac3_dual_mono_2blk_48k.eac3",
        write_frames(&dual, SAMPLES / 512, &mut random).concat(),
    ));
    streams
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes the synthetic fixtures into `ZVIDLIB_EAC3_FIXTURES` (see
    /// `tests/fixtures/README.md`).
    #[test]
    #[ignore = "writes fixture files"]
    fn write_eac3_fixtures() {
        let directory = std::env::var("ZVIDLIB_EAC3_FIXTURES").expect("ZVIDLIB_EAC3_FIXTURES");
        for (name, bytes) in fixture_streams() {
            std::fs::write(std::path::Path::new(&directory).join(name), bytes).expect("write");
        }
    }

    /// Enhanced coupling, which FFmpeg cannot decode, against standard
    /// coupling over the same range: with unit coordinates and amplitudes and
    /// no dither, both rebuild each coupled channel as the coupling channel
    /// itself, so the two streams decode to the same samples.
    #[test]
    fn enhanced_coupling_decodes_like_standard_coupling() {
        use crate::SoftwareEac3Decoder;
        use zvidlib_core::{
            AudioDecoder, CancellationToken, EncodedAudioSample, Limits, SampleRange,
        };

        for acmod in [2, 7] {
            let decode = |enhanced: bool| {
                let mut config = Config::new(acmod, false);
                config.no_dither = true;
                config.enhanced_coupling = enhanced;
                // Standard coupling from bin 37 to 133 is enhanced coupling's
                // sub-bands 4 to 12.
                config.coupling = Some((if enhanced { 2 } else { 0 }, 2));
                let frames = write_frames(&config, 4, &mut Random::new(7));
                let channels = FULL_BANDWIDTH_CHANNELS[usize::from(acmod)] as u16;
                let mut decoder =
                    SoftwareEac3Decoder::new(channels, 48_000, Limits::default()).expect("decoder");
                let mut pcm = Vec::new();
                for (index, frame) in frames.into_iter().enumerate() {
                    let start = index as u64 * 1536;
                    let sample = EncodedAudioSample {
                        decoded_range: SampleRange::new(start, start + 1536).expect("range"),
                        data: frame,
                    };
                    let buffer = decoder
                        .decode(&sample, &CancellationToken::new())
                        .expect("decode");
                    pcm.extend(buffer.samples);
                }
                pcm
            };
            let standard = decode(false);
            assert!(standard.iter().any(|&sample| sample != 0.0));
            assert_eq!(decode(true), standard, "acmod {acmod}");
        }
    }

    /// The committed fixtures are exactly what the writer writes, so they can
    /// be regenerated.
    #[test]
    fn fixtures_match_the_writer() {
        for (name, bytes) in fixture_streams() {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(name);
            assert_eq!(std::fs::read(&path).expect(name), bytes, "{name}");
        }
    }
}
