//! The [`AudioEncoder`] scaffold the native FLAC and ALAC encoders share:
//! both quantize `f32` input to 16- or 24-bit integers and code it in
//! fixed-length frames that decode to exactly the samples they were given.

use crate::{
    AudioBuffer, AudioDrain, AudioEncoder, AudioEncoderConfig, AudioEncoderFormat, Codec,
    CodecProfile, CodecSupport, EncodedSample, EncoderConfig, EncoderFuture, Error, ErrorKind,
    FrameIndex, Limits, Result, SampleDependency,
};

/// The bit depth a lossless encoder writes when its configuration names none.
const DEFAULT_BIT_DEPTH: u8 = 16;

/// Codes frames of quantized, interleaved samples.
#[doc(hidden)]
pub trait LosslessFrameEncoder: Send {
    /// Samples per channel in every frame but the last.
    const FRAME_LENGTH: usize;

    /// The bit depth samples are quantized to.
    fn bit_depth(&self) -> u8;

    /// Codes one frame, at most [`Self::FRAME_LENGTH`] samples per channel.
    fn encode_frame(&mut self, interleaved: &[i32]) -> Vec<u8>;
}

/// Checks the parts of `configuration` every lossless encoder shares - the
/// codec, its single profile, a timescale equal to the sample rate, and a
/// configuration that is empty (16-bit) or one byte naming the bit depth, 16
/// or 24 - and returns the bit depth. `name` names the codec in the reasons.
#[doc(hidden)]
pub fn lossless_bit_depth(
    configuration: &AudioEncoderConfig,
    codec: Codec,
    profile: CodecProfile,
    name: &str,
) -> std::result::Result<u8, CodecSupport> {
    if configuration.codec != codec {
        return Err(CodecSupport::UnsupportedCodec);
    }
    if configuration.profile != profile {
        return Err(CodecSupport::UnsupportedProfile);
    }
    let invalid = |reason: String| CodecSupport::InvalidConfiguration { reason };
    if configuration.timescale != configuration.sample_rate {
        return Err(invalid(format!(
            "native {name} encoder timescale must equal the sample rate"
        )));
    }
    match *configuration.configuration {
        [] => Ok(DEFAULT_BIT_DEPTH),
        [bits @ (16 | 24)] => Ok(bits),
        _ => Err(invalid(format!(
            "native {name} encoder configuration is either empty or one byte giving the bit \
             depth, 16 or 24"
        ))),
    }
}

/// The error a lossless factory's `create` returns for a configuration its
/// `capability` refuses.
#[doc(hidden)]
pub fn lossless_support_error(support: CodecSupport, name: &str) -> Error {
    match support {
        CodecSupport::InvalidConfiguration { reason } => {
            Error::new(ErrorKind::InvalidInput, reason)
        }
        _ => Error::new(
            ErrorKind::Unsupported,
            format!("native {name} encoder requires the {name} codec and profile"),
        ),
    }
}

/// An [`AudioEncoder`] that quantizes its input to the frame encoder's bit
/// depth and hands it one frame of [`LosslessFrameEncoder::FRAME_LENGTH`]
/// samples per channel at a time, the last one shorter.
#[doc(hidden)]
pub struct LosslessAudioEncoder<E> {
    name: &'static str,
    config: EncoderConfig,
    format: AudioEncoderFormat,
    encoder: E,
    /// `2^(bits - 1)`: a full-scale sample's magnitude at the bit depth.
    scale: f32,
    /// Quantized interleaved samples not yet a whole frame.
    pending: Vec<i32>,
    /// Samples per channel the frames emitted so far decode to.
    decoded_frames: u64,
    limits: Limits,
    finished: bool,
}

impl<E: LosslessFrameEncoder> LosslessAudioEncoder<E> {
    /// An encoder for the stream `configuration` describes, whose encoder
    /// config carries `decoder_config`; `name` names the codec in error
    /// messages.
    pub fn new(
        name: &'static str,
        configuration: &AudioEncoderConfig,
        decoder_config: Vec<u8>,
        encoder: E,
        limits: &Limits,
    ) -> Self {
        Self {
            name,
            config: EncoderConfig {
                codec: configuration.codec,
                timescale: configuration.sample_rate,
                decoder_config,
            },
            format: AudioEncoderFormat {
                sample_rate: configuration.sample_rate,
                channels: configuration.channels,
            },
            scale: 2f32.powi(i32::from(encoder.bit_depth()) - 1),
            encoder,
            pending: Vec::new(),
            decoded_frames: 0,
            limits: *limits,
            finished: false,
        }
    }

    fn quantize(&self, sample: f32) -> i32 {
        let largest = self.scale - 1.0;
        // `as` maps NaN to zero.
        (sample * self.scale).round().clamp(-self.scale, largest) as i32
    }

    /// Encodes `interleaved`, one frame's worth of samples.
    fn frame(&mut self, interleaved: &[i32]) -> Result<EncodedSample> {
        let length = interleaved.len() / usize::from(self.format.channels);
        let dts = i64::try_from(self.decoded_frames).map_err(|_| {
            Error::new(
                ErrorKind::ResourceLimit,
                format!("{} timestamp overflow", self.name),
            )
        })?;
        self.decoded_frames += length as u64;
        Ok(EncodedSample {
            data: self.encoder.encode_frame(interleaved),
            dts,
            pts: dts,
            duration: length as u32,
            is_sync: true,
            dependency: SampleDependency::INDEPENDENT,
        })
    }
}

impl<E: LosslessFrameEncoder> AudioEncoder for LosslessAudioEncoder<E> {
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
                    format!("the {} encoder has already finished", self.name),
                ));
            }
            if buffer.sample_rate != self.format.sample_rate
                || buffer.channels != self.format.channels
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "audio buffer format does not match the {} encoder",
                        self.name
                    ),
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
            let frame = E::FRAME_LENGTH * usize::from(self.format.channels);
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
            // Lossless frames decode to exactly the samples they were given,
            // so there is neither priming nor padding.
            Ok(AudioDrain {
                samples,
                gapless: Default::default(),
            })
        })
    }
}
