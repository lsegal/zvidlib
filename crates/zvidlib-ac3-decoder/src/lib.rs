//! AC-3 (Dolby Digital, ATSC A/52) audio: native, pure-Rust decoding.
//!
//! MP4 carries AC-3 in an `ac-3` sample entry and Matroska and WebM as an
//! `A_AC3` track; in both, a packet is normally one sync frame of 1536
//! samples per channel, which carries its own sample rate and channel layout and
//! decodes on its own apart from the transform overlap with the frame before.
//!
//! The decoder covers the whole of A/52's AC-3 syntax: exponents, the
//! parametric bit allocation with delta bit allocation, mantissa
//! dequantization and dither, channel coupling, stereo rematrixing, dynamic
//! range control, and the 512- and 256-point inverse transforms, for every
//! audio coding mode from mono to 3/2 with or without the LFE channel.
//! Output is never downmixed. E-AC-3 frames report
//! [`ErrorKind::Unsupported`].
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
mod eac3_tables;
mod frame;
mod header;
mod spx;
mod tables;
mod transform;

use crate::{
    AudioBuffer, AudioDecoder, CancellationToken, EncodedAudioSample, Error, ErrorKind, Limits,
    Result,
};

pub use header::{
    AC3_FRAME_HEADER_BYTES, AC3_SAMPLES_PER_FRAME, AC3_SYNC_WORD, Ac3FrameHeader,
    parse_ac3_frame_header,
};

/// How many packets an [`crate::AudioSampleReader`] decodes ahead of the
/// first one a request needs: one frame primes the transform overlap that
/// the next frame's first block adds to.
pub const AC3_PREROLL_PACKETS: usize = 1;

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
        if channels == 0 || channels > 6 || !matches!(sample_rate, 32_000 | 44_100 | 48_000) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!("AC-3 does not carry {channels} channels at {sample_rate} Hz"),
            ));
        }
        if channels > limits.max_audio_channels || sample_rate > limits.max_sample_rate {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "AC-3 channel count or sample rate is outside configured limits",
            ));
        }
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

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}
