//! The native ALAC encoder: zvidlib's own pure-Rust Apple Lossless encoder.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports [`native_alac_audio_encoder_factory`] from its `alac`
//! module. Depend on `zvidlib` rather than on this crate directly.

#[doc(hidden)]
pub mod alac_encoder;

use crate::alac_encoder::{AlacFrameEncoder, FRAME_LENGTH};
use zvidlib_core::lossless::{
    LosslessAudioEncoder, LosslessFrameEncoder, lossless_bit_depth, lossless_support_error,
};
use zvidlib_core::{
    AudioEncoder, AudioEncoderConfig, AudioEncoderFactory, Codec, CodecImplementation,
    CodecProfile, CodecSupport, Limits, Result,
};

/// Returns the native ALAC encoder.
///
/// It is zvidlib's own pure-Rust Apple Lossless encoder. It runs on every
/// target, `wasm32` included, and reports [`CodecImplementation::Software`].
/// Each frame holds 4,096 samples per channel (the last one fewer), coded as
/// Apple's reference encoder lays them out: single channel and channel pair
/// elements, each predicted by ALAC's adaptive LPC (the best of orders 1 to
/// 24) and Rice coded, with mid/side mixing for a pair. An element that
/// prediction does not shrink is stored verbatim.
///
/// It encodes one to eight channels at any sample rate.
/// [`AudioEncoderConfig::configuration`] is either empty, for 16-bit samples,
/// or one byte naming the bit depth: 16 or 24. Input samples are quantized to
/// that depth by rounding `sample * 2^(depth - 1)` and clamping it to the
/// depth's range, so decoded 16- or 24-bit audio encodes back to the same
/// integers. Channels are in the order zvidlib's ALAC decoder outputs: `L R
/// C LFE Ls Rs` for 5.1, with a 6.1 stream's back center and a 7.1 stream's
/// front left and right of center after them.
///
/// The encoder config's `decoder_config` is the complete MP4 `alac` box
/// ([`AlacConfig::from_mp4_box`](zvidlib_container::alac::AlacConfig::from_mp4_box)):
/// the `ALACSpecificConfig` magic cookie, followed for more than two
/// channels by its `chan` channel layout. Every emitted [`EncodedSample`](zvidlib_core::EncodedSample) is
/// one frame spanning the samples it decodes to, and the drained
/// [`AudioGapless`](zvidlib_core::AudioGapless) is zero: ALAC frames decode to exactly the samples they
/// were given.
pub fn native_alac_audio_encoder_factory() -> impl AudioEncoderFactory {
    AlacEncoderFactory
}

#[derive(Clone, Copy, Debug)]
struct AlacEncoderFactory;

impl AlacEncoderFactory {
    fn validate(
        configuration: &AudioEncoderConfig,
    ) -> std::result::Result<AlacFrameEncoder, CodecSupport> {
        let bits = lossless_bit_depth(configuration, Codec::Alac, CodecProfile::Alac, "ALAC")?;
        AlacFrameEncoder::new(configuration.sample_rate, configuration.channels, bits)
            .map_err(|reason| CodecSupport::InvalidConfiguration { reason })
    }
}

impl AudioEncoderFactory for AlacEncoderFactory {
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
            .map_err(|support| lossless_support_error(support, "ALAC"))?;
        let decoder_config = encoder.config().to_mp4_box();
        Ok(Box::new(LosslessAudioEncoder::new(
            "ALAC",
            configuration,
            decoder_config,
            encoder,
            limits,
        )))
    }
}

impl LosslessFrameEncoder for AlacFrameEncoder {
    const FRAME_LENGTH: usize = FRAME_LENGTH as usize;

    fn bit_depth(&self) -> u8 {
        self.config().bit_depth
    }

    fn encode_frame(&mut self, interleaved: &[i32]) -> Vec<u8> {
        self.encode(interleaved)
    }
}
