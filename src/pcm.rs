//! Uncompressed linear PCM audio: its format, native decoding and native
//! encoding.
//!
//! MP4 carries PCM in ISO/IEC 23003-5 `ipcm` and `fpcm` sample entries and in
//! the QuickTime `lpcm`, `sowt`, `twos`, `raw `, `in24`, `in32`, `fl32` and
//! `fl64` sound descriptions; Matroska as `A_PCM/INT/LIT`, `A_PCM/INT/BIG`
//! and `A_PCM/FLOAT/IEEE`. The demuxers read each into a [`PcmConfig`], and
//! regroup QuickTime's one-sample-per-frame tables into packets of at most
//! [`PCM_PACKET_FRAMES`] frames. The muxers write `ipcm` or `fpcm` with a
//! `pcmC` box to MP4, and `A_PCM/*` to Matroska.
//!
//! Decoding and encoding are pure Rust, so they work on every target zvidlib
//! builds for, `wasm32` included. They are built with the `pcm-decoder` and
//! `pcm-encoder` features.

#[doc(inline)]
pub use zvidlib_container::pcm::{
    MAX_PCM_CHANNELS, PCM_PACKET_FRAMES, PCM_PREROLL_PACKETS, PcmConfig, PcmSampleFormat,
};

#[cfg(feature = "pcm-decoder")]
pub use decoder::NativePcmDecoder;
#[cfg(feature = "pcm-encoder")]
pub use encoder::native_pcm_audio_encoder_factory;

#[cfg(feature = "pcm-decoder")]
mod decoder {
    use super::PcmConfig;
    use crate::{
        AudioBuffer, AudioDecoder, CancellationToken, EncodedAudioSample, Error, ErrorKind, Limits,
        Result,
    };

    /// A native, pure-Rust PCM decoder for tracks of one to eight channels,
    /// producing interleaved `f32` PCM in the track's channel order.
    ///
    /// An integer sample of up to 24 bits becomes exactly `value / 2^(bits -
    /// 1)`, so it is recovered without loss by multiplying back; a 32-bit one
    /// is rounded to the nearest `f32`. A 32-bit float sample is copied, and
    /// a 64-bit one rounded to `f32`. Every packet decodes on its own.
    pub struct NativePcmDecoder {
        config: PcmConfig,
        limits: Limits,
    }

    impl NativePcmDecoder {
        pub fn new(config: &PcmConfig, limits: Limits) -> Result<Self> {
            config.validate()?;
            if config.channels > limits.max_audio_channels
                || config.sample_rate > limits.max_sample_rate
            {
                return Err(Error::new(
                    ErrorKind::ResourceLimit,
                    "PCM channel count or sample rate is outside configured limits",
                ));
            }
            Ok(Self {
                config: *config,
                limits,
            })
        }
    }

    impl AudioDecoder for NativePcmDecoder {
        fn decode(
            &mut self,
            sample: &EncodedAudioSample,
            cancellation: &CancellationToken,
        ) -> Result<AudioBuffer> {
            if cancellation.is_canceled() {
                return Err(Error::new(ErrorKind::Canceled, "PCM decode canceled"));
            }
            let frames = self.config.frames_in(sample.data.len() as u64)?;
            let expected = sample.decoded_range.len();
            if frames != expected {
                return Err(Error::new(
                    ErrorKind::Codec,
                    format!(
                        "PCM packet holds {frames} frames for an indexed {expected}-frame interval"
                    ),
                ));
            }
            let bytes = (sample.data.len() / self.config.bytes_per_sample()) as u64
                * std::mem::size_of::<f32>() as u64;
            if bytes > self.limits.max_allocation_bytes {
                return Err(Error::new(
                    ErrorKind::ResourceLimit,
                    "decoded PCM exceeds the allocation limit",
                ));
            }
            let mut samples = Vec::new();
            self.config.decode_into(&sample.data, &mut samples)?;
            AudioBuffer::new(
                sample.decoded_range,
                self.config.sample_rate,
                self.config.channels,
                samples,
                &self.limits,
            )
        }

        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
    }
}

#[cfg(feature = "pcm-encoder")]
mod encoder {
    use super::{PCM_PACKET_FRAMES, PcmConfig, PcmSampleFormat};
    use crate::{
        AudioBuffer, AudioDrain, AudioEncoder, AudioEncoderConfig, AudioEncoderFactory,
        AudioEncoderFormat, Codec, CodecImplementation, CodecProfile, CodecSupport, EncodedSample,
        EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, Limits, Result,
        SampleDependency,
    };

    /// Returns the native PCM encoder.
    ///
    /// It converts zvidlib's `f32` samples to little-endian linear PCM, in
    /// pure Rust on every target, `wasm32` included, and reports
    /// [`CodecImplementation::Software`]. It takes one to eight channels at
    /// any rate.
    ///
    /// [`AudioEncoderConfig::configuration`] chooses the sample format: empty
    /// for 16-bit integers, one byte naming an integer size (16, 24 or 32),
    /// or that byte followed by a `1` for a float size (`[32, 1]` or `[64,
    /// 1]`). Integer samples are `round(sample * 2^(bits - 1))` clamped to
    /// the size's range, so decoded integer audio encodes back to the same
    /// integers. The encoder config's `decoder_config` is the
    /// [`PcmConfig::to_bytes`] record, from which the MP4 muxer writes an
    /// `ipcm` or `fpcm` sample entry and the WebM muxer a Matroska `A_PCM/*`
    /// track; its timescale is the sample rate.
    ///
    /// Each input buffer is emitted at once, as packets of at most
    /// [`PCM_PACKET_FRAMES`] frames, each lasting as many ticks as it has
    /// frames, and the drained [`crate::AudioGapless`] is zero.
    pub fn native_pcm_audio_encoder_factory() -> impl AudioEncoderFactory {
        PcmEncoderFactory
    }

    #[derive(Clone, Copy, Debug)]
    struct PcmEncoderFactory;

    impl PcmEncoderFactory {
        fn pcm_config(
            configuration: &AudioEncoderConfig,
        ) -> std::result::Result<PcmConfig, String> {
            let (format, bits) = match *configuration.configuration {
                [] => (PcmSampleFormat::Signed, 16),
                [bits @ (16 | 24 | 32)] => (PcmSampleFormat::Signed, bits),
                [bits @ (32 | 64), 1] => (PcmSampleFormat::Float, bits),
                _ => {
                    return Err(
                        "native PCM encoder configuration is empty, an integer size \
                                (16, 24 or 32), or a float size (32 or 64) followed by 1"
                            .into(),
                    );
                }
            };
            PcmConfig::new(
                format,
                bits,
                true,
                configuration.channels,
                configuration.sample_rate,
            )
            .map_err(|error| error.to_string())
        }

        fn validate(
            configuration: &AudioEncoderConfig,
        ) -> std::result::Result<PcmConfig, CodecSupport> {
            if configuration.codec != Codec::Pcm {
                return Err(CodecSupport::UnsupportedCodec);
            }
            if configuration.profile != CodecProfile::Pcm {
                return Err(CodecSupport::UnsupportedProfile);
            }
            let invalid = |reason: String| CodecSupport::InvalidConfiguration { reason };
            if configuration.timescale != configuration.sample_rate {
                return Err(invalid(
                    "native PCM encoder timescale must equal the sample rate".into(),
                ));
            }
            Self::pcm_config(configuration).map_err(invalid)
        }
    }

    impl AudioEncoderFactory for PcmEncoderFactory {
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
            let pcm = match Self::validate(configuration) {
                Ok(pcm) => pcm,
                Err(CodecSupport::InvalidConfiguration { reason }) => {
                    return Err(Error::new(ErrorKind::InvalidInput, reason));
                }
                Err(_) => {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "native PCM encoder requires the PCM codec and profile",
                    ));
                }
            };
            Ok(Box::new(NativePcmEncoder {
                config: EncoderConfig {
                    codec: Codec::Pcm,
                    timescale: pcm.sample_rate,
                    decoder_config: pcm.to_bytes(),
                },
                pcm,
                frames: 0,
                limits: *limits,
                finished: false,
            }))
        }
    }

    struct NativePcmEncoder {
        config: EncoderConfig,
        pcm: PcmConfig,
        /// Frames emitted so far.
        frames: u64,
        limits: Limits,
        finished: bool,
    }

    impl AudioEncoder for NativePcmEncoder {
        fn config(&self) -> &EncoderConfig {
            &self.config
        }

        fn format(&self) -> AudioEncoderFormat {
            AudioEncoderFormat {
                sample_rate: self.pcm.sample_rate,
                channels: self.pcm.channels,
            }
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
                        "the PCM encoder has already finished",
                    ));
                }
                if buffer.sample_rate != self.pcm.sample_rate
                    || buffer.channels != self.pcm.channels
                {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        "audio buffer format does not match the PCM encoder",
                    ));
                }
                let bytes = buffer.samples.len() as u64 * self.pcm.bytes_per_sample() as u64;
                if bytes > self.limits.max_allocation_bytes {
                    return Err(Error::new(
                        ErrorKind::ResourceLimit,
                        "audio buffer exceeds the allocation limit",
                    ));
                }
                let channels = usize::from(self.pcm.channels);
                buffer
                    .samples
                    .chunks(PCM_PACKET_FRAMES as usize * channels)
                    .map(|chunk| {
                        let frames = chunk.len() / channels;
                        let dts = i64::try_from(self.frames).map_err(|_| {
                            Error::new(ErrorKind::ResourceLimit, "PCM timestamp overflow")
                        })?;
                        self.frames += frames as u64;
                        let mut data = Vec::new();
                        self.pcm.encode_into(chunk, &mut data)?;
                        Ok(EncodedSample {
                            data,
                            dts,
                            pts: dts,
                            duration: frames as u32,
                            is_sync: true,
                            dependency: SampleDependency::INDEPENDENT,
                        })
                    })
                    .collect()
            })
        }

        fn finish<'a>(&'a mut self) -> EncoderFuture<'a, AudioDrain> {
            Box::pin(async move {
                self.finished = true;
                Ok(AudioDrain::default())
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::SampleRange;
        use std::task::{Context, Poll, Waker};

        /// A timestamp past `i64::MAX` frames is refused rather than wrapped;
        /// public encoding would need 2^63 frames to get there.
        #[test]
        fn a_timestamp_past_i64_is_refused() {
            let pcm = PcmConfig::new(PcmSampleFormat::Signed, 16, true, 1, 8_000).unwrap();
            let mut encoder = NativePcmEncoder {
                config: EncoderConfig {
                    codec: Codec::Pcm,
                    timescale: 8_000,
                    decoder_config: pcm.to_bytes(),
                },
                pcm,
                frames: i64::MAX as u64 + 1,
                limits: Limits::default(),
                finished: false,
            };
            let buffer = AudioBuffer::new(
                SampleRange::new(0, 2).unwrap(),
                8_000,
                1,
                vec![0.0; 2],
                &Limits::default(),
            )
            .unwrap();
            let mut future = encoder.encode(FrameIndex(0), buffer);
            let mut context = Context::from_waker(Waker::noop());
            let Poll::Ready(result) = future.as_mut().poll(&mut context) else {
                panic!("the PCM encoder never suspends");
            };
            let error = result.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ResourceLimit);
        }
    }
}
