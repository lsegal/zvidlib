//! AC-3 (Dolby Digital, ATSC A/52) and E-AC-3 (Dolby Digital Plus, ETSI
//! TS 102 366 Annex E) audio: native, pure-Rust decoding.
//!
//! MP4 carries AC-3 in an `ac-3` sample entry and Matroska and WebM as an
//! `A_AC3` track; in both, a packet is normally one sync frame of 1536
//! samples per channel, which carries its own sample rate and channel layout and
//! decodes on its own apart from the transform overlap with the frame before.
//! E-AC-3 comes in `ec-3` sample entries and `A_EAC3` tracks, a packet holding
//! 1536 samples in one six-block sync frame or several shorter ones, each
//! followed by the dependent substream frames that add channels to it.
//!
//! [`SoftwareAc3Decoder`] covers the whole of A/52's AC-3 syntax: exponents,
//! the parametric bit allocation with delta bit allocation, mantissa
//! dequantization and dither, channel coupling, stereo rematrixing, dynamic
//! range control, and the 512- and 256-point inverse transforms, for every
//! audio coding mode from mono to 3/2 with or without the LFE channel.
//! [`SoftwareEac3Decoder`] adds E-AC-3's syntax on top: one to six blocks per
//! frame, frame-level exponent strategies, spectral extension, enhanced
//! coupling and the adaptive hybrid transform with its vector and
//! gain-adaptive quantization, and up to 7.1 and beyond by combining the main
//! independent substream with its dependent substreams. Output is never
//! downmixed.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports its public items under the paths documented there. Depend
//! on `zvidlib` rather than on this crate directly.

#[allow(unused_imports)]
use zvidlib_core::*;

mod aht;
mod allocation;
mod bits;
mod block;
mod dither;
mod eac3;
mod eac3_tables;
#[cfg(test)]
mod eac3_writer;
mod frame;
mod header;
mod spx;
mod tables;
mod transform;

use crate::{
    AudioBuffer, AudioDecoder, CancellationToken, EncodedAudioSample, Error, ErrorKind, Limits,
    Result,
};

/// The parts of A/52 an encoder shares with this decoder, so that both run
/// the same parametric bit allocation, tables, CRC and window: the bits a
/// frame's mantissas take are exactly the bits a decoder reads. Used by
/// `zvidlib-ac3-encoder`; not part of zvidlib's public API.
#[doc(hidden)]
pub mod shared {
    pub use crate::allocation::{
        AllocationParameters, BANDS, ChannelAllocation, DeltaAllocation, allocate,
    };
    pub use crate::header::crc16;
    pub use crate::tables::{
        ASYMMETRIC_BITS, BAND_START, BAP, BIN_TO_BAND, BIT_RATES, CHANNEL_MAP, DB_PER_BIT,
        FAST_DECAY, FAST_GAIN, FLOOR, FRAME_SIZE_WORDS, FULL_BANDWIDTH_CHANNELS, REMATRIX_BANDS,
        SAMPLE_RATES, SLOW_DECAY, SLOW_GAIN,
    };
    pub use crate::transform::window;
}

pub use eac3::{EAC3_FRAME_HEADER_BYTES, Eac3FrameHeader, parse_eac3_frame_header};
pub use header::{
    AC3_FRAME_HEADER_BYTES, AC3_SAMPLES_PER_FRAME, AC3_SYNC_WORD, Ac3FrameHeader,
    parse_ac3_frame_header,
};

/// How many packets an [`crate::AudioSampleReader`] decodes ahead of the
/// first one a request needs: one frame primes the transform overlap that
/// the next frame's first block adds to.
pub const AC3_PREROLL_PACKETS: usize = 1;

/// Checks the `channels` and `sample_rate` a container describes for a
/// `format` stream: at most `max_channels` channels, at one of the three
/// sample rates both formats carry, and within `limits`.
fn validate_stream(
    format: &str,
    max_channels: u16,
    channels: u16,
    sample_rate: u32,
    limits: &Limits,
) -> Result<()> {
    if channels == 0 || channels > max_channels || !matches!(sample_rate, 32_000 | 44_100 | 48_000)
    {
        return Err(Error::new(
            ErrorKind::Unsupported,
            format!("{format} does not carry {channels} channels at {sample_rate} Hz"),
        ));
    }
    if channels > limits.max_audio_channels || sample_rate > limits.max_sample_rate {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            format!("{format} channel count or sample rate is outside configured limits"),
        ));
    }
    Ok(())
}

/// A native, pure-Rust AC-3 decoder producing interleaved `f32` PCM.
///
/// Channels come out in the WAVE order other zvidlib audio decoders use:
/// L, R, C, LFE, then the surround channels (Ls, Rs, or the single
/// surround), with whichever of these the stream's audio coding mode lacks
/// left out. A mono stream is one channel, and a dual-mono (1+1) stream two.
pub struct SoftwareAc3Decoder {
    state: frame::DecoderState,
    channels: u16,
    sample_rate: u32,
    limits: Limits,
}

impl SoftwareAc3Decoder {
    /// Creates a decoder for a stream the container describes as `channels`
    /// channels, LFE included, at `sample_rate` Hz. Every frame must agree.
    pub fn new(channels: u16, sample_rate: u32, limits: Limits) -> Result<Self> {
        validate_stream("AC-3", 6, channels, sample_rate, &limits)?;
        Ok(Self {
            state: frame::DecoderState::new(),
            channels,
            sample_rate,
            limits,
        })
    }
}

impl AudioDecoder for SoftwareAc3Decoder {
    fn decode(
        &mut self,
        sample: &EncodedAudioSample,
        cancellation: &CancellationToken,
    ) -> Result<AudioBuffer> {
        if cancellation.is_canceled() {
            return Err(Error::new(ErrorKind::Canceled, "AC-3 decode canceled"));
        }
        // A packet is normally one sync frame, but a container may group
        // several; each decodes to its own 1536 samples.
        let mut samples = Vec::new();
        let mut rest = sample.data.as_slice();
        let mut frames = 0_u64;
        while !rest.is_empty() {
            let (header, pcm) = frame::decode_frame(&mut self.state, rest)?;
            if header.channels != self.channels || header.sample_rate != self.sample_rate {
                return Err(codec(format!(
                    "AC-3 frame carries {} channels at {} Hz in a track of {} channels at {} Hz",
                    header.channels, header.sample_rate, self.channels, self.sample_rate
                )));
            }
            samples.extend_from_slice(&pcm);
            rest = &rest[header.frame_bytes..];
            frames += 1;
        }
        let decoded = frames * u64::from(AC3_SAMPLES_PER_FRAME);
        let expected = sample.decoded_range.len();
        if decoded != expected {
            return Err(codec(format!(
                "AC-3 packet decodes to {decoded} samples for an indexed {expected}-sample interval"
            )));
        }
        AudioBuffer::new(
            sample.decoded_range,
            self.sample_rate,
            self.channels,
            samples,
            &self.limits,
        )
    }

    fn reset(&mut self) -> Result<()> {
        self.state.reset();
        Ok(())
    }
}

/// A native, pure-Rust E-AC-3 decoder producing interleaved `f32` PCM.
///
/// Decodes a stream's main program: independent substream 0, with the
/// channels its dependent substreams add or replace, up to 7.1 and the top
/// channels WAVE order has places for. Other independent substreams are
/// skipped, and AC-3 frames in their place decode as AC-3. Channels come out
/// in WAVE order: L, R, C, LFE, the back pair (Lrs, Rrs), the front pair
/// beside center (Lc, Rc), the back center (or the single surround of a 2/1
/// or 3/1 stream), the side pair (Ls, Rs), then the top channels.
///
/// The dither and spectral extension noise are seeded from each packet's
/// bytes, as FFmpeg's `-cons_noisegen 1` seeds them, so a packet decodes the
/// same however it was reached.
pub struct SoftwareEac3Decoder {
    state: eac3::Eac3State,
    channels: u16,
    sample_rate: u32,
    limits: Limits,
}

impl SoftwareEac3Decoder {
    /// Creates a decoder for a stream the container describes as `channels`
    /// channels, LFE included, at `sample_rate` Hz. Every packet's main
    /// program must agree.
    pub fn new(channels: u16, sample_rate: u32, limits: Limits) -> Result<Self> {
        validate_stream("E-AC-3", 16, channels, sample_rate, &limits)?;
        Ok(Self {
            state: eac3::Eac3State::new(),
            channels,
            sample_rate,
            limits,
        })
    }
}

impl AudioDecoder for SoftwareEac3Decoder {
    fn decode(
        &mut self,
        sample: &EncodedAudioSample,
        cancellation: &CancellationToken,
    ) -> Result<AudioBuffer> {
        if cancellation.is_canceled() {
            return Err(Error::new(ErrorKind::Canceled, "E-AC-3 decode canceled"));
        }
        let channels = usize::from(self.channels);
        let mut samples = Vec::new();
        let mut rest = sample.data.as_slice();
        while !rest.is_empty() {
            let (length, program) = eac3::decode_program(&mut self.state, rest)?;
            rest = &rest[length..];
            let Some(program) = program else {
                continue;
            };
            if program.channels.len() != channels || program.sample_rate != self.sample_rate {
                return Err(codec(format!(
                    "E-AC-3 frame carries {} channels at {} Hz in a track of {} channels at {} Hz",
                    program.channels.len(),
                    program.sample_rate,
                    self.channels,
                    self.sample_rate
                )));
            }
            let frames = program.channels[0].len();
            samples.reserve(frames * channels);
            for frame in 0..frames {
                samples.extend(program.channels.iter().map(|channel| channel[frame]));
            }
        }
        let decoded = (samples.len() / channels) as u64;
        let expected = sample.decoded_range.len();
        if decoded != expected {
            return Err(codec(format!(
                "E-AC-3 packet decodes to {decoded} samples for an indexed {expected}-sample \
                 interval"
            )));
        }
        AudioBuffer::new(
            sample.decoded_range,
            self.sample_rate,
            self.channels,
            samples,
            &self.limits,
        )
    }

    fn reset(&mut self) -> Result<()> {
        self.state.reset();
        Ok(())
    }
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}
