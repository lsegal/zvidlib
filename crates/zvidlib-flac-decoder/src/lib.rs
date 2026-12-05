//! FLAC audio: native, pure-Rust decoding.
//!
//! MP4 carries FLAC in an `fLaC` sample entry whose `dfLa` box holds the
//! stream's metadata blocks, and Matroska and WebM as an `A_FLAC` track whose
//! `CodecPrivate` holds them behind the `fLaC` marker; both read into a
//! [`FlacConfig`]. Every container packet is one FLAC frame, which decodes on
//! its own.
//!
//! Decoding runs on Symphonia's pure-Rust FLAC decoder, so it works on every
//! target zvidlib builds for, `wasm32` included.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports its public items under the paths documented there. Depend
//! on `zvidlib` rather than on this crate directly.

#[allow(unused_imports)]
use zvidlib_core::*;

use crate::{
    AudioBuffer, AudioDecoder, CancellationToken, EncodedAudioSample, Error, ErrorKind, Limits,
    Result,
};
use symphonia_bundle_flac::FlacDecoder;
use symphonia_core::audio::{AudioBufferRef, Signal};
use symphonia_core::codecs::{CODEC_TYPE_FLAC, CodecParameters, Decoder, DecoderOptions};
use symphonia_core::formats::Packet;

#[doc(inline)]
pub use zvidlib_flac_syntax::{
    FLAC_FRAME_HEADER_BLOCK_SIZE_BYTES, FLAC_PREROLL_PACKETS, FlacConfig, flac_frame_block_size,
};

/// A native, pure-Rust FLAC decoder for streams of one to eight channels,
/// producing interleaved `f32` PCM in the FLAC channel order (RFC 9639
/// section 9.1.3).
///
/// Every sample of a stream of up to 24 bits is exactly its integer value
/// divided by `2^(bits_per_sample - 1)`, so the integer samples are recovered
/// without loss by multiplying back.
pub struct NativeFlacDecoder {
    decoder: FlacDecoder,
    channels: u16,
    sample_rate: u32,
    limits: Limits,
}

impl NativeFlacDecoder {
    pub fn new(config: &FlacConfig, limits: Limits) -> Result<Self> {
        let channels = u16::from(config.channels);
        if channels > limits.max_audio_channels || config.sample_rate > limits.max_sample_rate {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "FLAC channel count or sample rate is outside configured limits",
            ));
        }
        let mut parameters = CodecParameters::new();
        parameters
            .for_codec(CODEC_TYPE_FLAC)
            .with_extra_data(config.streaminfo().to_vec().into_boxed_slice());
        let decoder =
            FlacDecoder::try_new(&parameters, &DecoderOptions::default()).map_err(|error| {
                Error::new(
                    ErrorKind::Unsupported,
                    format!("FLAC configuration is unsupported: {error}"),
                )
            })?;
        Ok(Self {
            decoder,
            channels,
            sample_rate: config.sample_rate,
            limits,
        })
    }
}

impl AudioDecoder for NativeFlacDecoder {
    fn decode(
        &mut self,
        sample: &EncodedAudioSample,
        cancellation: &CancellationToken,
    ) -> Result<AudioBuffer> {
        if cancellation.is_canceled() {
            return Err(Error::new(ErrorKind::Canceled, "FLAC decode canceled"));
        }
        // Symphonia's decoder searches forward for a frame's sync code, so a
        // packet that does not start with one is rejected here instead of
        // decoding whatever frame-like bytes follow.
        flac_frame_block_size(&sample.data)?;
        let decoded = self
            .decoder
            .decode(&Packet::new_from_slice(
                0,
                sample.decoded_range.start,
                sample.decoded_range.len(),
                &sample.data,
            ))
            .map_err(|error| codec(format!("malformed FLAC frame: {error}")))?;
        let AudioBufferRef::S32(decoded) = decoded else {
            return Err(codec("FLAC decoder produced non-integer samples"));
        };
        let frames = decoded.frames();
        let expected = sample.decoded_range.len();
        if frames as u64 != expected {
            return Err(codec(format!(
                "FLAC frame decodes to {frames} samples for an indexed {expected}-sample interval"
            )));
        }
        let channels = usize::from(self.channels);
        if decoded.spec().channels.count() != channels {
            return Err(codec(
                "FLAC frame's channel count disagrees with its STREAMINFO",
            ));
        }
        // The decoder scales every sample to 32 bits; a 32-bit integer of at
        // most 24 significant bits converts to `f32` exactly.
        const SCALE: f32 = 1.0 / 2_147_483_648.0;
        let mut samples = vec![0.0_f32; frames * channels];
        for channel in 0..channels {
            for (frame, &value) in decoded.chan(channel).iter().enumerate() {
                samples[frame * channels + channel] = value as f32 * SCALE;
            }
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
        // Every FLAC frame decodes on its own, so there is nothing to forget.
        self.decoder.reset();
        Ok(())
    }
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}
