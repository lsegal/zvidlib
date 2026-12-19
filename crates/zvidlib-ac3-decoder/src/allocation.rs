//! The parametric bit allocation (A/52 section 7.2): from a channel's
//! exponents and the frame's allocation parameters to a bit allocation
//! pointer per transform coefficient.

use crate::eac3_tables::HEBAP;
use crate::tables::{BAND_START, BAP, BIN_TO_BAND, HEARING_THRESHOLD, LOG_ADD};
use crate::{Error, ErrorKind, Result};

/// The 50 critical bands of A/52 Table 7.12.
pub(crate) const BANDS: usize = 50;

/// The frame-wide bit allocation parameters.
#[derive(Clone, Copy, Default)]
pub(crate) struct AllocationParameters {
    pub(crate) fscod: usize,
    pub(crate) slow_decay: i32,
    pub(crate) fast_decay: i32,
    pub(crate) slow_gain: i32,
    pub(crate) db_per_bit: i32,
    pub(crate) floor: i32,
    pub(crate) coupling_fast_leak: i32,
    pub(crate) coupling_slow_leak: i32,
}

/// A channel's delta bit allocation (A/52 section 7.2.2.6).
#[derive(Clone, Copy, Default)]
pub(crate) struct DeltaAllocation {
    /// `deltbae`: 0 reuse, 1 new, 2 none; 3 is reserved and rejected.
    pub(crate) mode: u8,
    pub(crate) segments: usize,
    pub(crate) offsets: [u8; 8],
    pub(crate) lengths: [u8; 8],
    pub(crate) values: [u8; 8],
}

pub(crate) struct ChannelAllocation<'a> {
    pub(crate) exponents: &'a [i8; 256],
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) fast_gain: i32,
    pub(crate) snr_offset: i32,
    pub(crate) lfe: bool,
    pub(crate) delta: &'a DeltaAllocation,
    /// Whether the channel uses the adaptive hybrid transform, whose
    /// pointers come from the high-efficiency table (Annex E Table E.2.1).
    pub(crate) high_efficiency: bool,
}

/// Computes the bit allocation pointers, or for an AHT channel the
/// high-efficiency ones, for one channel's `start..end`.
pub(crate) fn allocate(
    parameters: &AllocationParameters,
    channel: &ChannelAllocation<'_>,
    bap: &mut [u8; 256],
) -> Result<()> {
    let (start, end) = (channel.start, channel.end);
    if end <= start || end > 253 {
        return Err(codec("AC-3 channel has an empty or oversized bandwidth"));
    }
    // A coarse SNR offset of 0 with every fine offset 0 means no mantissas.
    if channel.snr_offset == -960 {
        bap.fill(0);
        return Ok(());
    }

    // Exponents to power spectral density, integrated per band.
    let mut psd = [0_i32; 256];
    let mut band_psd = [0_i32; BANDS];
    for bin in start..end {
        psd[bin] = 3072 - (i32::from(channel.exponents[bin]) << 7);
    }
    let mut bin = start;
    let mut band = usize::from(BIN_TO_BAND[start]);
    while bin < end {
        let band_end = usize::from(BAND_START[band + 1]).min(end);
        let mut value = psd[bin];
        bin += 1;
        while bin < band_end {
            value = log_add(value, psd[bin]);
            bin += 1;
        }
        band_psd[band] = value;
        band += 1;
    }

    let mask = masking_curve(parameters, channel, &band_psd)?;

    // Bit allocation pointers.
    let table = if channel.high_efficiency {
        &HEBAP
    } else {
        &BAP
    };
    let floor = parameters.floor;
    let mut bin = start;
    let mut band = usize::from(BIN_TO_BAND[start]);
    while bin < end {
        let threshold = ((mask[band] - channel.snr_offset - floor).max(0) & 0x1fe0) + floor;
        let band_end = usize::from(BAND_START[band + 1]).min(end);
        while bin < band_end {
            let address = ((psd[bin] - threshold) >> 5).clamp(0, 63);
            bap[bin] = table[address as usize];
            bin += 1;
        }
        band += 1;
    }
    Ok(())
}

fn log_add(a: i32, b: i32) -> i32 {
    let max = a.max(b);
    let address = (max - ((a + b + 1) >> 1)).min(255);
    max + i32::from(LOG_ADD[address as usize])
}

/// The excitation and masking curve with the delta bit allocation applied
/// (A/52 sections 7.2.2.4 to 7.2.2.6).
fn masking_curve(
    parameters: &AllocationParameters,
    channel: &ChannelAllocation<'_>,
    band_psd: &[i32; BANDS],
) -> Result<[i32; BANDS]> {
    let mut excite = [0_i32; BANDS];
    let band_start = usize::from(BIN_TO_BAND[channel.start]);
    let band_end = usize::from(BIN_TO_BAND[channel.end - 1]) + 1;
    let fast_gain = channel.fast_gain;
    let lfe = channel.lfe;
    let begin;
    let mut fast_leak;
    let mut slow_leak;

    if band_start == 0 {
        let mut low_comp = 0;
        low_comp = low_comp_1(low_comp, band_psd[0], band_psd[1], 384);
        excite[0] = band_psd[0] - fast_gain - low_comp;
        low_comp = low_comp_1(low_comp, band_psd[1], band_psd[2], 384);
        excite[1] = band_psd[1] - fast_gain - low_comp;
        let mut first = 7;
        fast_leak = 0;
        slow_leak = 0;
        for band in 2..7 {
            if !(lfe && band == 6) {
                low_comp = low_comp_1(low_comp, band_psd[band], band_psd[band + 1], 384);
            }
            fast_leak = band_psd[band] - fast_gain;
            slow_leak = band_psd[band] - parameters.slow_gain;
            excite[band] = fast_leak - low_comp;
            if !(lfe && band == 6) && band_psd[band] <= band_psd[band + 1] {
                first = band + 1;
                break;
            }
        }
        for band in first..band_end.min(22) {
            if !(lfe && band == 6) {
                low_comp = low_comp_n(low_comp, band_psd[band], band_psd[band + 1], band);
            }
            fast_leak = (fast_leak - parameters.fast_decay).max(band_psd[band] - fast_gain);
            slow_leak =
                (slow_leak - parameters.slow_decay).max(band_psd[band] - parameters.slow_gain);
            excite[band] = (fast_leak - low_comp).max(slow_leak);
        }
        begin = 22;
    } else {
        // The coupling channel starts its leaks from the coded values.
        begin = band_start;
        fast_leak = (parameters.coupling_fast_leak << 8) + 768;
        slow_leak = (parameters.coupling_slow_leak << 8) + 768;
    }
    for band in begin..band_end {
        fast_leak = (fast_leak - parameters.fast_decay).max(band_psd[band] - fast_gain);
        slow_leak = (slow_leak - parameters.slow_decay).max(band_psd[band] - parameters.slow_gain);
        excite[band] = fast_leak.max(slow_leak);
    }

    let mut mask = [0_i32; BANDS];
    for band in band_start..band_end {
        let headroom = parameters.db_per_bit - band_psd[band];
        if headroom > 0 {
            excite[band] += headroom >> 2;
        }
        mask[band] = HEARING_THRESHOLD[band][parameters.fscod].max(excite[band]);
    }

    let delta = channel.delta;
    if delta.mode == 0 || delta.mode == 1 {
        let mut band = band_start;
        for segment in 0..delta.segments {
            band += usize::from(delta.offsets[segment]);
            let length = usize::from(delta.lengths[segment]);
            if band >= BANDS || length > BANDS - band {
                return Err(codec("AC-3 delta bit allocation runs past the last band"));
            }
            let value = i32::from(delta.values[segment]);
            let adjustment = if value >= 4 { value - 3 } else { value - 4 } * 128;
            for entry in &mut mask[band..band + length] {
                *entry += adjustment;
            }
            band += length;
        }
    }
    Ok(mask)
}

fn low_comp_1(low_comp: i32, psd: i32, next: i32, reset: i32) -> i32 {
    if psd + 256 == next {
        reset
    } else if psd > next {
        (low_comp - 64).max(0)
    } else {
        low_comp
    }
}

fn low_comp_n(low_comp: i32, psd: i32, next: i32, band: usize) -> i32 {
    if band < 7 {
        low_comp_1(low_comp, psd, next, 384)
    } else if band < 20 {
        low_comp_1(low_comp, psd, next, 320)
    } else {
        (low_comp - 128).max(0)
    }
}

fn codec(message: &str) -> Error {
    Error::new(ErrorKind::Codec, message)
}
