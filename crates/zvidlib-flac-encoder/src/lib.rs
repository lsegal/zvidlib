//! The native FLAC encoder: zvidlib's own pure-Rust FLAC encoder.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports [`native_flac_audio_encoder_factory`] from its `flac`
//! module. Depend on `zvidlib` rather than on this crate directly.

#[doc(hidden)]
pub mod flac_encoder;

use crate::flac_encoder::{BLOCK_SIZE, FlacFrameEncoder};
use crate::{
    AudioEncoder, AudioEncoderConfig, AudioEncoderFactory, Codec, CodecImplementation,
    CodecProfile, CodecSupport, Limits, Result,
};
use zvidlib_core::lossless::{
    LosslessAudioEncoder, LosslessFrameEncoder, lossless_bit_depth, lossless_support_error,
};

#[allow(unused_imports)]
use zvidlib_core::*;
#[allow(unused_imports)]
use zvidlib_flac_syntax::*;

/// Returns the native FLAC encoder.
///
/// It is zvidlib's own pure-Rust FLAC encoder. It runs on every target,
/// `wasm32` included, and reports [`CodecImplementation::Software`]. Each
/// frame holds 4,096 samples per channel (the last one fewer) coded with the
/// smallest of constant, verbatim, fixed polynomial and LPC (up to order
/// eight) prediction, and stereo frames also try left/side, side/right and
/// mid/side decorrelation; the stream stays within FLAC's streamable subset.
///
/// It encodes one to eight channels at any rate FLAC can carry.
/// [`AudioEncoderConfig::configuration`] is either empty, for 16-bit samples,
/// or one byte naming the bit depth: 16 or 24. Input samples are quantized to
/// that depth by rounding `sample * 2^(depth - 1)` and clamping it to the
/// depth's range, so decoded 16- or 24-bit audio encodes back to the same
/// integers. The encoder config's `decoder_config` is the complete `dfLa` box
/// an MP4 `fLaC` sample entry carries ([`FlacConfig::from_dfla`]), with
/// `STREAMINFO`'s frame sizes, sample count and MD5 left unknown.
///
/// Every emitted [`EncodedSample`] is one frame spanning the samples it
/// decodes to, and the drained [`AudioGapless`] is zero: FLAC frames decode
/// to exactly the samples they were given.
pub fn native_flac_audio_encoder_factory() -> impl AudioEncoderFactory {
    FlacEncoderFactory
}

#[derive(Clone, Copy, Debug)]
struct FlacEncoderFactory;

impl FlacEncoderFactory {
    fn validate(
        configuration: &AudioEncoderConfig,
    ) -> std::result::Result<FlacFrameEncoder, CodecSupport> {
        let bits = lossless_bit_depth(configuration, Codec::Flac, CodecProfile::Flac, "FLAC")?;
        FlacFrameEncoder::new(configuration.sample_rate, configuration.channels, bits)
            .map_err(|reason| CodecSupport::InvalidConfiguration { reason })
    }
}

impl AudioEncoderFactory for FlacEncoderFactory {
    fn capability(&self, configuration: &AudioEncoderConfig) -> CodecSupport {
        match Self::validate(configuration) {
            Ok(_) => CodecSupport::Supported {
                implementation: CodecImplementation::Software,
            },
            Err(support) => support,
        }
    }

    fn create(
        &self,
        configuration: &AudioEncoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn AudioEncoder>> {
        let encoder = Self::validate(configuration)
            .map_err(|support| lossless_support_error(support, "FLAC"))?;
        let stream = FlacConfig::from_metadata_blocks(&encoder.streaminfo())?;
        Ok(Box::new(LosslessAudioEncoder::new(
            "FLAC",
            configuration,
            stream.to_dfla(),
            encoder,
            limits,
        )))
    }
}

impl LosslessFrameEncoder for FlacFrameEncoder {
    const FRAME_LENGTH: usize = BLOCK_SIZE as usize;

    fn bit_depth(&self) -> u8 {
        self.bits_per_sample()
    }

    fn encode_frame(&mut self, interleaved: &[i32]) -> Vec<u8> {
        self.encode(interleaved)
    }
}
