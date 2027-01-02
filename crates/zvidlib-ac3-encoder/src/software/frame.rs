//! Coding one sync frame (A/52 sections 5.3 and 5.4, and for E-AC-3 ETSI
//! TS 102 366 Annex E): six audio blocks of 256 samples per channel, or one,
//! two or three for E-AC-3, sized exactly to the frame the bit rate gives.

use zvidlib_ac3_decoder::shared::{
    ASYMMETRIC_BITS, AllocationParameters, BIT_RATES, CHANNEL_MAP, ChannelAllocation, DB_PER_BIT,
    DeltaAllocation, FAST_DECAY, FAST_GAIN, FLOOR, FRAME_SIZE_WORDS, FULL_BANDWIDTH_CHANNELS,
    REMATRIX_BANDS, SAMPLE_RATES, SLOW_DECAY, SLOW_GAIN, allocate,
};

use super::analysis::{BLOCK, TransientDetector, WINDOW, forward};
use super::bits::{BitWriter, write_crc2, write_crcs};
use super::eac3;
use super::exponents::{self, REUSE};

/// The most audio blocks a sync frame holds, and the only count AC-3 has.
pub(crate) const BLOCKS: usize = 6;
/// Samples per channel one AC-3 frame, or one packet of E-AC-3 frames,
/// decodes to.
pub(crate) const FRAME_SAMPLES: usize = BLOCKS * BLOCK;
/// Samples per channel one packet's analysis reads: its six blocks and the
/// half window past the last.
pub(crate) const FRAME_INPUT: usize = FRAME_SAMPLES + BLOCK;
/// The bins of the LFE channel.
const LFE_END: usize = 7;
/// The `bsid` of A/52 AC-3.
pub(crate) const BSID: u8 = 8;
/// The most 16-bit words an E-AC-3 sync frame holds (its 11-bit `frmsiz`).
pub(crate) const EAC3_MAX_WORDS: u64 = 2048;

/// Which bitstream a [`FrameEncoder`] writes.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Syntax {
    /// AC-3 frames at an A/52 bit rate table index.
    Ac3 { bit_rate_code: u8 },
    /// E-AC-3 frames of `blocks` audio blocks at `bit_rate` bits a second,
    /// an independent substream or, with its channel map, a dependent one.
    Eac3 {
        blocks: usize,
        bit_rate: u32,
        dependent: Option<u16>,
    },
}

/// The bit allocation parameter codes every frame sends: FFmpeg's AC-3
/// encoder defaults (`sdcycod` 2, `fdcycod` 1, `sgaincod` 1, `dbpbcod` 2,
/// `floorcod` 7, `fgaincod` 4).
const SLOW_DECAY_CODE: u32 = 2;
const FAST_DECAY_CODE: u32 = 1;
const SLOW_GAIN_CODE: u32 = 1;
const DB_PER_BIT_CODE: u32 = 2;
const FLOOR_CODE: u32 = 7;
const FAST_GAIN_CODE: u32 = 4;
/// `dialnorm` 31: -31 dBFS, which tells a decoder to apply no dialogue
/// normalization gain.
const DIALNORM: u32 = 31;
/// The largest SNR offset the 6-bit coarse and 4-bit fine codes give.
const MAX_SNR_CODE: u32 = 1023;

/// The channel layout of a stream: its `acmod` and LFE flag, and which
/// interleaved input channel each coded channel reads, full-bandwidth
/// channels in A/52 order and the LFE channel last.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    pub(crate) acmod: u8,
    pub(crate) lfe: bool,
    pub(crate) input: Vec<usize>,
}

impl Layout {
    /// The layout of `channels` interleaved in WAVE order: mono (1/0),
    /// stereo (2/0), L R C (3/0), L R C S (3/1), L R C Ls Rs (3/2), and
    /// 5.1 as L R C LFE Ls Rs (3/2 with LFE), the order zvidlib's AC-3
    /// decoders produce.
    pub(crate) fn for_channels(channels: u16) -> Option<Self> {
        let (acmod, lfe) = match channels {
            1 => (1, false),
            2 => (2, false),
            3 => (3, false),
            4 => (5, false),
            5 => (7, false),
            6 => (7, true),
            _ => return None,
        };
        let map = CHANNEL_MAP[usize::from(acmod)][usize::from(lfe)];
        let mut input = vec![0; map.len()];
        for (output, &coded) in map.iter().enumerate() {
            input[coded] = output;
        }
        Some(Self { acmod, lfe, input })
    }

    pub(crate) fn full_bandwidth(&self) -> usize {
        FULL_BANDWIDTH_CHANNELS[usize::from(self.acmod)]
    }
}

/// The `fscod` of a sample rate AC-3 carries.
pub(crate) fn fscod(sample_rate: u32) -> Option<u8> {
    SAMPLE_RATES
        .iter()
        .position(|&rate| rate == sample_rate)
        .map(|code| code as u8)
}

/// The index into the AC-3 bit rate table nearest `bit_rate` bits a
/// second, ties going to the higher rate.
pub(crate) fn bit_rate_code(bit_rate: u32) -> u8 {
    let kbps = f64::from(bit_rate) / 1000.0;
    let mut best = 0;
    for (code, &rate) in BIT_RATES.iter().enumerate() {
        if (f64::from(rate) - kbps).abs() <= (f64::from(BIT_RATES[best]) - kbps).abs() {
            best = code;
        }
    }
    best as u8
}

/// The bit rate, in bits a second, of a table index.
pub(crate) fn bit_rate(code: u8) -> u32 {
    BIT_RATES[usize::from(code)] * 1000
}

/// A default bit rate for a channel count, as FFmpeg's encoder chooses:
/// 96 kb/s mono, 192 kb/s stereo, up to 448 kb/s for 5.1.
pub(crate) fn default_bit_rate(channels: u16) -> u32 {
    match channels {
        1 => 96_000,
        2 => 192_000,
        3 => 256_000,
        4 => 320_000,
        5 => 384_000,
        _ => 448_000,
    }
}

/// The largest coefficient value a mantissa of exponent 0 holds.
const MAX_VALUE: f32 = 1.0 - 1.0 / 16_777_216.0;

/// One coded channel's transform output for a frame: its coefficients,
/// halved so that a mantissa times `2^-exponent` reproduces them, and its
/// block switching.
struct ChannelAnalysis {
    end: usize,
    lfe: bool,
    values: [[f32; BLOCK]; BLOCKS],
    short: [bool; BLOCKS],
}

/// A channel's exponents for a frame: each block's strategy, the exponents
/// it decodes with, and the coded exponents of the blocks that send them.
struct ChannelExponents {
    strategy: [u8; BLOCKS],
    decoded: [[i8; BLOCK]; BLOCKS],
    coded: [Option<exponents::CodedExponents>; BLOCKS],
}

/// A frame's transform output, rematrixed.
struct Analysis {
    channels: Vec<ChannelAnalysis>,
    /// Stereo rematrixing flags per block and rematrixing band.
    rematrix: [[bool; 4]; BLOCKS],
}

/// The stream-wide state of the frame encoder.
pub(crate) struct FrameEncoder {
    layout: Layout,
    fscod: u8,
    sample_rate: u32,
    syntax: Syntax,
    /// Audio blocks per frame.
    blocks: usize,
    /// Whether every full-bandwidth channel switches to short transforms
    /// in a block where any does.
    uniform_switching: bool,
    /// The full-bandwidth channels' end bin and its `chbwcod`.
    end: usize,
    bandwidth_code: u32,
    detectors: Vec<TransientDetector>,
    frames: u64,
    bytes: u64,
}

impl FrameEncoder {
    pub(crate) fn new(layout: Layout, sample_rate: u32, syntax: Syntax) -> Option<Self> {
        let fscod = fscod(sample_rate)?;
        let (blocks, rate) = match syntax {
            Syntax::Ac3 { bit_rate_code } => (BLOCKS, bit_rate(bit_rate_code)),
            Syntax::Eac3 {
                blocks, bit_rate, ..
            } => (blocks, bit_rate),
        };
        let bandwidth_code = bandwidth_code(rate, layout.full_bandwidth(), sample_rate);
        let detectors = vec![TransientDetector::new(sample_rate); layout.full_bandwidth()];
        Some(Self {
            layout,
            fscod,
            sample_rate,
            syntax,
            blocks,
            uniform_switching: false,
            end: 73 + 3 * bandwidth_code as usize,
            bandwidth_code,
            detectors,
            frames: 0,
            bytes: 0,
        })
    }

    pub(crate) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Switches every full-bandwidth channel to short transforms in each
    /// block where any channel switches. FFmpeg's decoder, reading an E-AC-3
    /// independent substream that has a dependent one, treats its overlap as
    /// a downmix in each block whose channels switch differently and
    /// "upmixes" it, copying the center channel's overlap into the right
    /// channel's and clearing the center's; switching together never makes
    /// such a block.
    pub(crate) fn with_uniform_switching(mut self) -> Self {
        self.uniform_switching = true;
        self
    }

    /// Audio blocks per frame.
    pub(crate) fn blocks(&self) -> usize {
        self.blocks
    }

    /// The size of the next frame: its AC-3 frame size code and its length
    /// in words. At 44.1 kHz, AC-3 frames alternate between two sizes a word
    /// apart, and E-AC-3 frames, which can take any length, vary by a word,
    /// so that the stream averages the nominal bit rate.
    fn next_frame_size(&self) -> (usize, usize) {
        let samples = (self.blocks * BLOCK) as u64;
        match self.syntax {
            Syntax::Ac3 { bit_rate_code } => {
                let code = usize::from(bit_rate_code) * 2;
                let fscod = usize::from(self.fscod);
                if self.fscod != 1 {
                    return (code, usize::from(FRAME_SIZE_WORDS[code][fscod]));
                }
                let short_bytes = u64::from(FRAME_SIZE_WORDS[code][1]) * 2;
                let ideal = (self.frames + 1) * u64::from(bit_rate(bit_rate_code)) * samples
                    / (u64::from(self.sample_rate) * 8);
                let code = if self.bytes + short_bytes < ideal {
                    code + 1
                } else {
                    code
                };
                (code, usize::from(FRAME_SIZE_WORDS[code][fscod]))
            }
            Syntax::Eac3 { bit_rate, .. } => {
                let ideal = (self.frames + 1) * u64::from(bit_rate) * samples
                    / (u64::from(self.sample_rate) * 16);
                let words = ideal.saturating_sub(self.bytes / 2);
                (0, words.clamp(1, EAC3_MAX_WORDS) as usize)
            }
        }
    }

    /// Encodes one sync frame from `blocks() * 256 + 256` samples per coded
    /// channel, starting at the frame's first block's window.
    pub(crate) fn encode(&mut self, input: &[&[f32]]) -> Vec<u8> {
        let (frame_size_code, mut words) = self.next_frame_size();
        let analysis = self.analyze(input);
        let mut exponents = plan_exponents(&analysis, self.blocks, false);
        let mut side = self
            .write(&analysis, &exponents, frame_size_code, words, 0)
            .position();
        // auxdatae, crcrsv or encinfo, and crc2 end the frame.
        let mut budget = words * 16 - 18;
        if side > budget {
            // Even with no mantissas the side information overflows: send
            // each channel's exponents once a frame, as coarsely as possible.
            exponents = plan_exponents(&analysis, self.blocks, true);
            side = self
                .write(&analysis, &exponents, frame_size_code, words, 0)
                .position();
            if matches!(self.syntax, Syntax::Eac3 { .. }) && side > budget {
                // An E-AC-3 frame can grow to hold it; the frames after it
                // shrink to bring the stream back to its bit rate.
                words = (side + 18).div_ceil(16).min(EAC3_MAX_WORDS as usize);
                budget = words * 16 - 18;
            }
        }
        let snr = best_snr_code(
            &analysis,
            &exponents,
            self.fscod,
            self.blocks,
            budget.saturating_sub(side),
        );
        let w = self.write(&analysis, &exponents, frame_size_code, words, snr);
        debug_assert!(w.position() <= budget, "the frame overflows its size");
        // Zero auxbits fill the frame up to auxdatae and crcrsv (encinfo),
        // both zero, and crc2, filled in below.
        let mut frame = w.into_bytes();
        frame.resize(words * 2, 0);
        match self.syntax {
            Syntax::Ac3 { .. } => write_crcs(&mut frame),
            Syntax::Eac3 { .. } => write_crc2(&mut frame),
        }
        self.frames += 1;
        self.bytes += frame.len() as u64;
        frame
    }

    /// Runs the transient detectors and the forward transform, then
    /// rematrixes a stereo pair.
    fn analyze(&mut self, input: &[&[f32]]) -> Analysis {
        let full_bandwidth = self.layout.full_bandwidth();
        let mut channels = Vec::with_capacity(input.len());
        for (index, samples) in input.iter().enumerate() {
            let lfe = index >= full_bandwidth;
            let end = if lfe { LFE_END } else { self.end };
            let mut channel = ChannelAnalysis {
                end,
                lfe,
                values: [[0.0; BLOCK]; BLOCKS],
                short: [false; BLOCKS],
            };
            for block in 0..self.blocks {
                let window = &samples[block * BLOCK..block * BLOCK + WINDOW];
                // The LFE channel never switches (A/52 section 5.4.3.1).
                if !lfe {
                    channel.short[block] = self.detectors[index].detect(&window[BLOCK..]);
                }
                let mut coefficients = [0.0_f32; BLOCK];
                forward(window, channel.short[block], &mut coefficients);
                for (value, coefficient) in
                    channel.values[block][..end].iter_mut().zip(coefficients)
                {
                    *value = (coefficient * 0.5).clamp(-MAX_VALUE, MAX_VALUE);
                }
            }
            channels.push(channel);
        }
        if self.uniform_switching {
            for block in 0..self.blocks {
                if channels[..full_bandwidth]
                    .iter()
                    .any(|channel| channel.short[block])
                {
                    for channel in &mut channels[..full_bandwidth] {
                        channel.short[block] = true;
                    }
                }
            }
        }
        let rematrix = if self.layout.acmod == 2 {
            rematrix(&mut channels, self.blocks)
        } else {
            [[false; 4]; BLOCKS]
        };
        Analysis { channels, rematrix }
    }

    /// Writes the frame of `words` words with SNR offset code `snr`
    /// (`csnroffst * 16 + fsnroffst`), everything but the trailing CRC and
    /// padding.
    fn write(
        &self,
        analysis: &Analysis,
        exponents: &[ChannelExponents],
        frame_size_code: usize,
        words: usize,
        snr: u32,
    ) -> BitWriter {
        let mut w = BitWriter::with_capacity(words * 2);
        let eac3 = match self.syntax {
            Syntax::Ac3 { .. } => {
                self.write_header(&mut w, frame_size_code);
                None
            }
            Syntax::Eac3 { dependent, .. } => {
                let frame = eac3::Frame {
                    layout: &self.layout,
                    fscod: self.fscod,
                    blocks: self.blocks,
                    words,
                    dependent,
                };
                frame.write_bsi(&mut w);
                let strategies: Vec<[u8; BLOCKS]> =
                    exponents.iter().map(|channel| channel.strategy).collect();
                frame.write_audio_frame(&mut w, &strategies, snr);
                Some(dependent.is_none())
            }
        };
        let parameters = allocation_parameters(self.fscod);
        let full_bandwidth = self.layout.full_bandwidth();
        let mut baps = vec![[0_u8; BLOCK]; analysis.channels.len()];
        for block in 0..self.blocks {
            let first = block == 0;
            for channel in &analysis.channels[..full_bandwidth] {
                w.flag(channel.short[block]); // blksw
            }
            if eac3.is_none() {
                for _ in 0..full_bandwidth {
                    w.flag(true); // dithflag
                }
            }
            w.flag(false); // dynrnge
            if eac3.is_some() {
                // Block 0 always has a spectral extension strategy, the
                // others a flag for whether they send one.
                w.flag(false); // spxinu or spxstre
            } else {
                w.flag(first); // cplstre
                if first {
                    w.flag(false); // cplinu
                }
            }
            if self.layout.acmod == 2 {
                let flags = analysis.rematrix[block];
                let send = first || flags != analysis.rematrix[block - 1];
                // E-AC-3's block 0 always sends them.
                if !(first && eac3.is_some()) {
                    w.flag(send); // rematstr
                }
                if send {
                    for flag in flags {
                        w.flag(flag);
                    }
                }
            }
            if eac3.is_none() {
                for (channel, exponents) in analysis.channels.iter().zip(exponents) {
                    let strategy = exponents.strategy[block];
                    if channel.lfe {
                        w.flag(strategy != REUSE); // lfeexpstr: reuse or D15
                    } else {
                        w.put(2, u32::from(strategy)); // chexpstr
                    }
                }
            }
            for exponents in &exponents[..full_bandwidth] {
                if exponents.strategy[block] != REUSE {
                    w.put(6, self.bandwidth_code); // chbwcod
                }
            }
            for (channel, exponents) in analysis.channels.iter().zip(exponents) {
                if let Some(coded) = &exponents.coded[block] {
                    w.put(4, u32::from(coded.first));
                    for &group in &coded.groups {
                        w.put(7, u32::from(group));
                    }
                    if !channel.lfe {
                        w.put(2, 0); // gainrng
                    }
                }
            }
            match eac3 {
                None => {
                    w.flag(first); // baie
                    if first {
                        w.put(2, SLOW_DECAY_CODE);
                        w.put(2, FAST_DECAY_CODE);
                        w.put(2, SLOW_GAIN_CODE);
                        w.put(2, DB_PER_BIT_CODE);
                        w.put(3, FLOOR_CODE);
                    }
                    w.flag(first); // snroffste
                    if first {
                        w.put(6, snr >> 4); // csnroffst
                        for _ in &analysis.channels {
                            w.put(4, snr & 15); // fsnroffst
                            w.put(3, FAST_GAIN_CODE);
                        }
                    }
                    w.flag(false); // deltbaie
                    w.flag(false); // skiple
                }
                // E-AC-3 takes the default bit allocation parameters and
                // fast gain, and the frame's SNR offset, from `audfrm`.
                Some(independent) => {
                    if independent {
                        w.flag(false); // convsnroffste
                    }
                }
            }
            for ((channel, exponents), bap) in
                analysis.channels.iter().zip(exponents).zip(&mut baps)
            {
                if first || exponents.strategy[block] != REUSE {
                    channel_baps(&parameters, channel, &exponents.decoded[block], snr, bap);
                }
            }
            write_mantissas(&mut w, analysis, exponents, &baps, block);
        }
        w
    }

    /// `syncinfo` with a zero `crc1`, and `bsi`.
    fn write_header(&self, w: &mut BitWriter, frame_size_code: usize) {
        let acmod = self.layout.acmod;
        w.put(16, 0x0b77);
        w.put(16, 0); // crc1
        w.put(2, u32::from(self.fscod));
        w.put(6, frame_size_code as u32);
        w.put(5, u32::from(BSID));
        w.put(3, 0); // bsmod: complete main
        w.put(3, u32::from(acmod));
        if acmod & 1 != 0 && acmod != 1 {
            w.put(2, 0); // cmixlev: -3 dB
        }
        if acmod & 4 != 0 {
            w.put(2, 0); // surmixlev: -3 dB
        }
        if acmod == 2 {
            w.put(2, 0); // dsurmod: not indicated
        }
        w.flag(self.layout.lfe);
        w.put(5, DIALNORM);
        w.flag(false); // compre
        w.flag(false); // langcode
        w.flag(false); // audprodie
        w.flag(false); // copyrightb
        w.flag(true); // origbs
        w.flag(false); // timecod1e
        w.flag(false); // timecod2e
        w.flag(false); // addbsie
    }
}

/// The `chbwcod` for a bit rate shared by `full_bandwidth` channels: the
/// audio bandwidth grows with the bit rate per channel from about 5 kHz to
/// 20 kHz, and is never less than the 73 bins the smallest code gives.
fn bandwidth_code(bit_rate: u32, full_bandwidth: usize, sample_rate: u32) -> u32 {
    let per_channel = f64::from(bit_rate) / 1000.0 / full_bandwidth as f64;
    let cutoff = (4_000.0 + 165.0 * per_channel).clamp(5_000.0, 20_000.0);
    let end = cutoff * 512.0 / f64::from(sample_rate);
    ((end - 73.0) / 3.0).round().clamp(0.0, 60.0) as u32
}

fn allocation_parameters(fscod: u8) -> AllocationParameters {
    AllocationParameters {
        fscod: usize::from(fscod),
        slow_decay: SLOW_DECAY[SLOW_DECAY_CODE as usize],
        fast_decay: FAST_DECAY[FAST_DECAY_CODE as usize],
        slow_gain: SLOW_GAIN[SLOW_GAIN_CODE as usize],
        db_per_bit: DB_PER_BIT[DB_PER_BIT_CODE as usize],
        floor: FLOOR[FLOOR_CODE as usize],
        coupling_fast_leak: 0,
        coupling_slow_leak: 0,
    }
}

/// The `snroffst` the decoder computes from an SNR offset code.
fn snr_offset(snr: u32) -> i32 {
    ((((snr >> 4) as i32 - 15) << 4) + (snr & 15) as i32) << 2
}

/// A channel's bit allocation pointers for one block.
fn channel_baps(
    parameters: &AllocationParameters,
    channel: &ChannelAnalysis,
    exponents: &[i8; BLOCK],
    snr: u32,
    bap: &mut [u8; BLOCK],
) {
    bap.fill(0);
    let none = DeltaAllocation {
        mode: 2,
        ..DeltaAllocation::default()
    };
    allocate(
        parameters,
        &ChannelAllocation {
            exponents,
            start: 0,
            end: channel.end,
            fast_gain: FAST_GAIN[FAST_GAIN_CODE as usize],
            snr_offset: snr_offset(snr),
            lfe: channel.lfe,
            delta: &none,
            high_efficiency: false,
        },
        bap,
    )
    .expect("the encoder's bandwidths are in range");
}

/// The bits one block's mantissas take: the grouped quantizers pack three,
/// three and two values into 5, 7 and 7 bits across the block's channels.
fn block_mantissa_bits(baps: &[[u8; BLOCK]], channels: &[ChannelAnalysis]) -> usize {
    let mut counts = [0_usize; 16];
    for (bap, channel) in baps.iter().zip(channels) {
        for &value in &bap[..channel.end] {
            counts[usize::from(value)] += 1;
        }
    }
    let mut bits = counts[1].div_ceil(3) * 5
        + counts[2].div_ceil(3) * 7
        + counts[3] * 3
        + counts[4].div_ceil(2) * 7
        + counts[5] * 4;
    for (bap, &count) in counts.iter().enumerate().skip(6) {
        bits += count * ASYMMETRIC_BITS[bap] as usize;
    }
    bits
}

/// The bits every block's mantissas take at SNR offset code `snr`.
fn mantissa_bits(
    analysis: &Analysis,
    exponents: &[ChannelExponents],
    parameters: &AllocationParameters,
    blocks: usize,
    snr: u32,
) -> usize {
    let mut baps = vec![[0_u8; BLOCK]; analysis.channels.len()];
    let mut bits = 0;
    for block in 0..blocks {
        for ((channel, exponents), bap) in analysis.channels.iter().zip(exponents).zip(&mut baps) {
            if block == 0 || exponents.strategy[block] != REUSE {
                channel_baps(parameters, channel, &exponents.decoded[block], snr, bap);
            }
        }
        bits += block_mantissa_bits(&baps, &analysis.channels);
    }
    bits
}

/// The largest SNR offset code whose mantissas fit in `budget` bits: the
/// constant-bit-rate loop. Bits grow with the offset, so a binary search
/// finds it, and a step back covers the few offsets where packing makes
/// them dip.
fn best_snr_code(
    analysis: &Analysis,
    exponents: &[ChannelExponents],
    fscod: u8,
    blocks: usize,
    budget: usize,
) -> u32 {
    let parameters = allocation_parameters(fscod);
    let fits = |snr| mantissa_bits(analysis, exponents, &parameters, blocks, snr) <= budget;
    let (mut low, mut high) = (0, MAX_SNR_CODE + 1);
    while high - low > 1 {
        let middle = (low + high) / 2;
        if fits(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    while low > 0 && !fits(low) {
        low -= 1;
    }
    low
}

/// Chooses and codes one channel's exponents for a frame of `blocks`
/// blocks.
fn choose_exponents(channel: &ChannelAnalysis, blocks: usize, coarse: bool) -> ChannelExponents {
    let mut raw = [[0_u8; BLOCK]; BLOCKS];
    for (raw, values) in raw.iter_mut().zip(&channel.values) {
        for (exponent, &value) in raw.iter_mut().zip(values) {
            *exponent = exponents::exponent(value);
        }
    }
    let mut strategy = if coarse {
        [REUSE; BLOCKS]
    } else {
        exponents::strategies(&raw, blocks, channel.end, &channel.short, channel.lfe)
    };
    if coarse {
        strategy[0] = if channel.lfe {
            exponents::D15
        } else {
            exponents::D45
        };
    }
    let mut result = ChannelExponents {
        strategy,
        decoded: [[0; BLOCK]; BLOCKS],
        coded: Default::default(),
    };
    let mut block = 0;
    while block < blocks {
        let mut next = block + 1;
        while next < blocks && strategy[next] == REUSE {
            next += 1;
        }
        // A run shares the smallest exponent of each bin across its blocks.
        let mut shared = raw[block];
        for other in &raw[block + 1..next] {
            for (shared, &exponent) in shared.iter_mut().zip(other) {
                *shared = (*shared).min(exponent);
            }
        }
        let coded = exponents::code(&shared, channel.end, strategy[block]);
        let mut decoded = [0_i8; BLOCK];
        for (out, &exponent) in decoded.iter_mut().zip(&coded.decoded) {
            *out = exponent as i8;
        }
        for target in &mut result.decoded[block..next] {
            *target = decoded;
        }
        result.coded[block] = Some(coded);
        block = next;
    }
    result
}

fn plan_exponents(analysis: &Analysis, blocks: usize, coarse: bool) -> Vec<ChannelExponents> {
    analysis
        .channels
        .iter()
        .map(|channel| choose_exponents(channel, blocks, coarse))
        .collect()
}

/// Chooses each block's rematrixing flags for a stereo pair and applies
/// them: a band is coded as sum and difference, halved, when the quieter
/// of those is quieter than the quieter of left and right (A/52 section
/// 7.5).
fn rematrix(channels: &mut [ChannelAnalysis], blocks: usize) -> [[bool; 4]; BLOCKS] {
    let mut flags = [[false; 4]; BLOCKS];
    let end = channels[0].end.min(channels[1].end);
    let (left, right) = channels.split_at_mut(1);
    let (left, right) = (&mut left[0], &mut right[0]);
    for (block, flags) in flags.iter_mut().enumerate().take(blocks) {
        for (band, flag) in flags.iter_mut().enumerate() {
            let range = REMATRIX_BANDS[band]..REMATRIX_BANDS[band + 1].min(end);
            if range.is_empty() {
                continue;
            }
            let mut energy = [0.0_f64; 4];
            for bin in range.clone() {
                let (l, r) = (left.values[block][bin], right.values[block][bin]);
                let (m, s) = ((l + r) * 0.5, (l - r) * 0.5);
                for (energy, value) in energy.iter_mut().zip([l, r, m, s]) {
                    *energy += f64::from(value * value);
                }
            }
            *flag = energy[2].min(energy[3]) < energy[0].min(energy[1]);
            if *flag {
                for bin in range {
                    let (l, r) = (left.values[block][bin], right.values[block][bin]);
                    left.values[block][bin] = (l + r) * 0.5;
                    right.values[block][bin] = (l - r) * 0.5;
                }
            }
        }
    }
    flags
}

/// Grouped mantissas pending within one block: the bit position of the
/// group's word, the codes so far, and how many.
#[derive(Default)]
struct Group {
    position: usize,
    value: u32,
    count: u32,
}

/// Writes a grouped mantissa code: the group's word goes where its first
/// member falls, and is filled in once it holds `size` codes.
fn put_grouped(
    w: &mut BitWriter,
    group: &mut Option<Group>,
    code: u32,
    levels: u32,
    size: u32,
    width: u32,
) {
    let open = group.get_or_insert_with(|| {
        let position = w.position();
        w.put(width, 0);
        Group {
            position,
            ..Group::default()
        }
    });
    open.value = open.value * levels + code;
    open.count += 1;
    if open.count == size {
        w.patch(open.position, width, open.value);
        *group = None;
    }
}

/// Fills in a group left open at the end of a block, its missing codes 0.
fn close_group(w: &mut BitWriter, group: Option<Group>, levels: u32, size: u32, width: u32) {
    if let Some(group) = group {
        let value = group.value * levels.pow(size - group.count);
        w.patch(group.position, width, value);
    }
}

/// The code of a symmetric quantizer with `levels` levels, whose values
/// are `2 * (code - levels / 2) / levels`.
fn symmetric(mantissa: f32, levels: u32) -> u32 {
    let half = (levels / 2) as f32;
    (mantissa * levels as f32 * 0.5 + half)
        .round()
        .clamp(0.0, (levels - 1) as f32) as u32
}

/// One block's mantissas, channel by channel in coding order.
fn write_mantissas(
    w: &mut BitWriter,
    analysis: &Analysis,
    exponents: &[ChannelExponents],
    baps: &[[u8; BLOCK]],
    block: usize,
) {
    let (mut group1, mut group2, mut group4) = (None, None, None);
    for ((channel, exponents), bap) in analysis.channels.iter().zip(exponents).zip(baps) {
        let decoded = &exponents.decoded[block];
        for bin in 0..channel.end {
            let mantissa = channel.values[block][bin] * 2.0_f32.powi(i32::from(decoded[bin]));
            match bap[bin] {
                0 => {}
                1 => put_grouped(w, &mut group1, symmetric(mantissa, 3), 3, 3, 5),
                2 => put_grouped(w, &mut group2, symmetric(mantissa, 5), 5, 3, 7),
                3 => w.put(3, symmetric(mantissa, 7)),
                4 => put_grouped(w, &mut group4, symmetric(mantissa, 11), 11, 2, 7),
                5 => w.put(4, symmetric(mantissa, 15)),
                bap => {
                    let width = ASYMMETRIC_BITS[usize::from(bap)];
                    let scale = (1_i32 << (width - 1)) as f32;
                    let code = (mantissa * scale).round().clamp(-scale, scale - 1.0) as i32;
                    w.put(width, code as u32 & ((1 << width) - 1));
                }
            }
        }
    }
    close_group(w, group1, 3, 3, 5);
    close_group(w, group2, 5, 3, 7);
    close_group(w, group4, 11, 2, 7);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ac3(bit_rate: u32) -> Syntax {
        Syntax::Ac3 {
            bit_rate_code: bit_rate_code(bit_rate),
        }
    }

    #[test]
    fn layouts_map_wave_order_to_a52_order() {
        let surround = Layout::for_channels(6).unwrap();
        assert_eq!((surround.acmod, surround.lfe), (7, true));
        // Coded L C R Ls Rs LFE read WAVE L R C LFE Ls Rs.
        assert_eq!(surround.input, [0, 2, 1, 4, 5, 3]);
        let four = Layout::for_channels(4).unwrap();
        assert_eq!((four.acmod, four.input.as_slice()), (5, &[0, 2, 1, 3][..]));
        assert!(Layout::for_channels(0).is_none());
        assert!(Layout::for_channels(7).is_none());
    }

    #[test]
    fn a_click_switches_its_block_to_short_transforms() {
        let layout = Layout::for_channels(2).unwrap();
        let mut encoder = FrameEncoder::new(layout, 48_000, ac3(192_000)).unwrap();
        let silence = vec![0.0_f32; FRAME_INPUT];
        let mut click = silence.clone();
        // Block 3's window reads samples 768..1280; the click lands in the
        // half it shares with block 4.
        click[1_200] = 0.9;
        let analysis = encoder.analyze(&[&click, &silence]);
        assert_eq!(
            analysis.channels[0].short,
            [false, false, false, true, false, false]
        );
        assert_eq!(analysis.channels[1].short, [false; BLOCKS]);
        // A switched block sends new exponents.
        let exponents = choose_exponents(&analysis.channels[0], BLOCKS, false);
        assert_ne!(exponents.strategy[3], REUSE);
    }

    #[test]
    fn bandwidth_grows_with_the_bit_rate_per_channel() {
        assert_eq!(bandwidth_code(32_000, 5, 48_000), 0);
        let low = bandwidth_code(96_000, 2, 48_000);
        let high = bandwidth_code(192_000, 2, 48_000);
        assert!(low < high, "{low} {high}");
        // 20 kHz at most: 213 bins at 48 kHz.
        assert_eq!(bandwidth_code(640_000, 1, 48_000), 47);
        assert_eq!(bandwidth_code(640_000, 1, 32_000), 60);
    }

    #[test]
    fn bit_rates_and_frame_sizes_follow_the_a52_table() {
        assert_eq!(bit_rate(bit_rate_code(448_000)), 448_000);
        assert_eq!(fscod(44_100), Some(1));
        assert_eq!(fscod(22_050), None);
        let layout = Layout::for_channels(1).unwrap();
        let mut encoder = FrameEncoder::new(layout, 32_000, ac3(32_000)).unwrap();
        let silence = vec![0.0_f32; FRAME_INPUT];
        // 32 kb/s at 32 kHz is 96 words a frame.
        assert_eq!(encoder.encode(&[&silence]).len(), 192);
    }
}
