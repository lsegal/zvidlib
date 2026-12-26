//! The native ALAC encoder: zvidlib's own pure-Rust Apple Lossless encoder.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports [`native_alac_audio_encoder_factory`] from its `alac`
//! module. Depend on `zvidlib` rather than on this crate directly.

#[doc(hidden)]
pub mod alac_encoder;

use crate::alac_encoder::{AlacFrameEncoder, FRAME_LENGTH};
use zvidlib_core::{
    AudioBuffer, AudioDrain, AudioEncoder, AudioEncoderConfig, AudioEncoderFactory,
    AudioEncoderFormat, AudioGapless, Codec, CodecImplementation, CodecProfile, CodecSupport,
    EncodedSample, EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, Limits, Result,
    SampleDependency,
};

/// The bit depth the encoder writes when its configuration names none.
const DEFAULT_BIT_DEPTH: u8 = 16;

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
/// channels by its `chan` channel layout. Every emitted [`EncodedSample`] is
/// one frame spanning the samples it decodes to, and the drained
/// [`AudioGapless`] is zero: ALAC frames decode to exactly the samples they
/// were given.
pub fn native_alac_audio_encoder_factory() -> impl AudioEncoderFactory {
    AlacEncoderFactory
}

#[derive(Clone, Copy, Debug)]
struct AlacEncoderFactory;

impl AlacEncoderFactory {
    /// The bit depth `configuration` asks for, or why it cannot be met.
    fn bit_depth(configuration: &AudioEncoderConfig) -> std::result::Result<u8, String> {
        match *configuration.configuration {
            [] => Ok(DEFAULT_BIT_DEPTH),
            [bits @ (16 | 24)] => Ok(bits),
            _ => Err(
                "native ALAC encoder configuration is either empty or one byte giving \
                 the bit depth, 16 or 24"
                    .into(),
            ),
        }
    }

    fn validate(
        configuration: &AudioEncoderConfig,
    ) -> std::result::Result<AlacFrameEncoder, CodecSupport> {
        if configuration.codec != Codec::Alac {
            return Err(CodecSupport::UnsupportedCodec);
        }
        if configuration.profile != CodecProfile::Alac {
            return Err(CodecSupport::UnsupportedProfile);
        }
        let invalid = |reason: String| CodecSupport::InvalidConfiguration { reason };
        if configuration.timescale != configuration.sample_rate {
            return Err(invalid(
                "native ALAC encoder timescale must equal the sample rate".into(),
            ));
        }
        let bits = Self::bit_depth(configuration).map_err(invalid)?;
        AlacFrameEncoder::new(configuration.sample_rate, configuration.channels, bits)
            .map_err(invalid)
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
        let encoder = match Self::validate(configuration) {
            Ok(encoder) => encoder,
            Err(CodecSupport::InvalidConfiguration { reason }) => {
                return Err(Error::new(ErrorKind::InvalidInput, reason));
            }
            Err(_) => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native ALAC encoder requires the ALAC codec and profile",
                ));
            }
        };
        let bit_depth = encoder.config().bit_depth;
        Ok(Box::new(NativeAlacEncoder {
            config: EncoderConfig {
                codec: Codec::Alac,
                timescale: configuration.sample_rate,
                decoder_config: encoder.config().to_mp4_box(),
            },
            format: AudioEncoderFormat {
                sample_rate: configuration.sample_rate,
                channels: configuration.channels,
            },
            encoder,
            scale: 2f32.powi(i32::from(bit_depth) - 1),
            pending: Vec::new(),
            decoded_frames: 0,
            limits: *limits,
            finished: false,
        }))
    }
}

struct NativeAlacEncoder {
    config: EncoderConfig,
    format: AudioEncoderFormat,
    encoder: AlacFrameEncoder,
    /// `2^(bits - 1)`: a full-scale sample's magnitude at the bit depth.
    scale: f32,
    /// Quantized interleaved samples not yet a whole frame.
    pending: Vec<i32>,
    /// Samples per channel the frames emitted so far decode to.
    decoded_frames: u64,
    limits: Limits,
    finished: bool,
}

impl NativeAlacEncoder {
    fn quantize(&self, sample: f32) -> i32 {
        let largest = self.scale - 1.0;
        // `as` maps NaN to zero.
        (sample * self.scale).round().clamp(-self.scale, largest) as i32
    }

    /// Encodes `interleaved`, one frame's worth of samples.
    fn frame(&mut self, interleaved: &[i32]) -> Result<EncodedSample> {
        let length = interleaved.len() / usize::from(self.format.channels);
        let dts = i64::try_from(self.decoded_frames)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "ALAC timestamp overflow"))?;
        self.decoded_frames += length as u64;
        Ok(EncodedSample {
            data: self.encoder.encode(interleaved),
            dts,
            pts: dts,
            duration: length as u32,
            is_sync: true,
            dependency: SampleDependency::INDEPENDENT,
        })
    }
}

impl AudioEncoder for NativeAlacEncoder {
    fn config(&self) -> &EncoderConfig {
        &self.config
    }

    fn format(&self) -> AudioEncoderFormat {
        self.format
    }

    fn encode<'a>(
        &'a mut self,
        _index: FrameIndex,
        buffer: AudioBuffer,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        Box::pin(async move {
            if self.finished {
                return Err(Error::new(
                    ErrorKind::InvalidState,
                    "the ALAC encoder has already finished",
                ));
            }
            if buffer.sample_rate != self.format.sample_rate
                || buffer.channels != self.format.channels
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "audio buffer format does not match the ALAC encoder",
                ));
            }
            let bytes = (self.pending.len() + buffer.samples.len()) as u64
                * std::mem::size_of::<i32>() as u64;
            if bytes > self.limits.max_allocation_bytes {
                return Err(Error::new(
                    ErrorKind::ResourceLimit,
                    "audio buffer exceeds the allocation limit",
                ));
            }
            let quantized: Vec<i32> = buffer
                .samples
                .iter()
                .map(|&sample| self.quantize(sample))
                .collect();
            self.pending.extend(quantized);
            let frame = FRAME_LENGTH as usize * usize::from(self.format.channels);
            let whole = self.pending.len() / frame * frame;
            let pending: Vec<i32> = self.pending.drain(..whole).collect();
            pending
                .chunks(frame)
                .map(|chunk| self.frame(chunk))
                .collect()
        })
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, AudioDrain> {
        Box::pin(async move {
            if self.finished {
                return Ok(AudioDrain::default());
            }
            self.finished = true;
            let pending = std::mem::take(&mut self.pending);
            let samples = if pending.is_empty() {
                Vec::new()
            } else {
                vec![self.frame(&pending)?]
            };
            Ok(AudioDrain {
                samples,
                gapless: AudioGapless {
                    priming: 0,
                    padding: 0,
                },
            })
        })
    }
}
