//! The native FLAC encoder: zvidlib's own pure-Rust FLAC encoder.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports [`native_flac_audio_encoder_factory`] from its `flac`
//! module. Depend on `zvidlib` rather than on this crate directly.

#[doc(hidden)]
pub mod flac_encoder;

use crate::flac_encoder::{BLOCK_SIZE, FlacFrameEncoder};
use crate::{
    AudioBuffer, AudioDrain, AudioEncoder, AudioEncoderConfig, AudioEncoderFactory,
    AudioEncoderFormat, AudioGapless, Codec, CodecImplementation, CodecProfile, CodecSupport,
    EncodedSample, EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, Limits, Result,
    SampleDependency,
};

#[allow(unused_imports)]
use zvidlib_core::*;
#[allow(unused_imports)]
use zvidlib_flac_syntax::*;

/// The bit depth the encoder writes when its configuration names none.
const DEFAULT_BITS_PER_SAMPLE: u8 = 16;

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
    /// The bit depth `configuration` asks for, or why it cannot be met.
    fn bits_per_sample(configuration: &AudioEncoderConfig) -> std::result::Result<u8, String> {
        match *configuration.configuration {
            [] => Ok(DEFAULT_BITS_PER_SAMPLE),
            [bits @ (16 | 24)] => Ok(bits),
            _ => Err(
                "native FLAC encoder configuration is either empty or one byte giving \
                      the bit depth, 16 or 24"
                    .into(),
            ),
        }
    }

    fn validate(configuration: &AudioEncoderConfig) -> std::result::Result<u8, CodecSupport> {
        if configuration.codec != Codec::Flac {
            return Err(CodecSupport::UnsupportedCodec);
        }
        if configuration.profile != CodecProfile::Flac {
            return Err(CodecSupport::UnsupportedProfile);
        }
        let invalid = |reason: String| CodecSupport::InvalidConfiguration { reason };
        if configuration.timescale != configuration.sample_rate {
            return Err(invalid(
                "native FLAC encoder timescale must equal the sample rate".into(),
            ));
        }
        let bits = Self::bits_per_sample(configuration).map_err(invalid)?;
        FlacFrameEncoder::new(configuration.sample_rate, configuration.channels, bits)
            .map_err(invalid)?;
        Ok(bits)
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
        let bits = match Self::validate(configuration) {
            Ok(bits) => bits,
            Err(CodecSupport::InvalidConfiguration { reason }) => {
                return Err(Error::new(ErrorKind::InvalidInput, reason));
            }
            Err(_) => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "native FLAC encoder requires the FLAC codec and profile",
                ));
            }
        };
        let encoder =
            FlacFrameEncoder::new(configuration.sample_rate, configuration.channels, bits)
                .map_err(|reason| Error::new(ErrorKind::InvalidInput, reason))?;
        let stream = FlacConfig::from_metadata_blocks(&encoder.streaminfo())?;
        Ok(Box::new(NativeFlacEncoder {
            config: EncoderConfig {
                codec: Codec::Flac,
                timescale: configuration.sample_rate,
                decoder_config: stream.to_dfla(),
            },
            format: AudioEncoderFormat {
                sample_rate: configuration.sample_rate,
                channels: configuration.channels,
            },
            encoder,
            scale: 2f32.powi(i32::from(bits) - 1),
            pending: Vec::new(),
            decoded_frames: 0,
            limits: *limits,
            finished: false,
        }))
    }
}

struct NativeFlacEncoder {
    config: EncoderConfig,
    format: AudioEncoderFormat,
    encoder: FlacFrameEncoder,
    /// `2^(bits - 1)`: a full-scale sample's magnitude at the bit depth.
    scale: f32,
    /// Quantized interleaved samples not yet a whole block.
    pending: Vec<i32>,
    /// Samples per channel the frames emitted so far decode to.
    decoded_frames: u64,
    limits: Limits,
    finished: bool,
}

impl NativeFlacEncoder {
    fn quantize(&self, sample: f32) -> i32 {
        let largest = self.scale - 1.0;
        // `as` maps NaN to zero.
        (sample * self.scale).round().clamp(-self.scale, largest) as i32
    }

    /// Encodes `interleaved`, one block, into a frame.
    fn frame(&mut self, interleaved: &[i32]) -> Result<EncodedSample> {
        let length = interleaved.len() / usize::from(self.format.channels);
        let dts = i64::try_from(self.decoded_frames)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "FLAC timestamp overflow"))?;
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

impl AudioEncoder for NativeFlacEncoder {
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
                    "the FLAC encoder has already finished",
                ));
            }
            if buffer.sample_rate != self.format.sample_rate
                || buffer.channels != self.format.channels
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "audio buffer format does not match the FLAC encoder",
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
            let block = usize::from(BLOCK_SIZE) * usize::from(self.format.channels);
            let whole = self.pending.len() / block * block;
            let pending: Vec<i32> = self.pending.drain(..whole).collect();
            pending
                .chunks(block)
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
