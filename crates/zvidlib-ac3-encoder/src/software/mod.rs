//! zvidlib's own pure-Rust AC-3 (ATSC A/52) encoder.
//!
//! Each sync frame codes six blocks of 256 samples per channel:
//!
//! * **Filter bank:** the 512-point MDCT with the KBD window, switched to
//!   two 256-point transforms in blocks where the A/52 transient detector
//!   (an 8 kHz high-pass and hierarchical peak comparison) finds an onset.
//! * **Exponents:** sent again only when they drift from the previous
//!   block's, or the block switches, and coded D15, D25 or D45 by how many
//!   blocks share them, with stereo rematrixing on the four A/52 bands.
//! * **Bit allocation:** A/52's parametric model, the very code
//!   zvidlib's decoder runs, so the encoder's mantissa bits are exactly the
//!   ones a decoder reads. A constant-bit-rate loop picks the largest SNR
//!   offset whose mantissas fit the frame.
//! * **Quantization:** the symmetric grouped quantizers and the asymmetric
//!   ones, with zero-bit coefficients left to the decoder's dither.
//!
//! Channel coupling, delta bit allocation and dynamic range words are not
//! used. Frames carry `bsid` 8, `dialnorm` -31 dB and no compression
//! words, and both CRCs.
//!
//! The encoder delay is 256 samples: a block's window starts half a block
//! before the samples it decodes, so the first block's window covers 256
//! samples of silence ahead of the input.

mod analysis;
mod bits;
mod exponents;
mod frame;

use crate::{
    AudioBuffer, AudioDrain, AudioEncoder, AudioEncoderFormat, AudioGapless, Codec, EncodedSample,
    EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, Limits, Result, SampleDependency,
};
use zvidlib_container::Ac3Config;

use self::analysis::BLOCK;
pub(crate) use self::frame::{BSID, Layout, bit_rate, bit_rate_code, default_bit_rate, fscod};
use self::frame::{FRAME_INPUT, FRAME_SAMPLES, FrameEncoder};

/// The encoder delay: samples of silence ahead of the input in the first
/// frame, half a window, which is the delay the Matroska muxer declares for
/// every AC-3 track.
pub(crate) const PRIMING: u32 = zvidlib_container::AC3_CODEC_DELAY;
const _: () = assert!(PRIMING as usize == BLOCK);

/// The pure-Rust AC-3 encoder.
pub struct SoftwareAc3Encoder {
    config: EncoderConfig,
    format: AudioEncoderFormat,
    encoder: FrameEncoder,
    /// Input per coded channel not yet behind a whole frame, starting at the
    /// next frame's first window.
    buffers: Vec<Vec<f32>>,
    input_frames: u64,
    frames: u64,
    limits: Limits,
    finished: bool,
}

/// The `dac3` box a stream of these parameters carries.
pub(crate) fn dac3(sample_rate: u32, layout: &Layout, rate_code: u8) -> Vec<u8> {
    Ac3Config {
        fscod: fscod(sample_rate).expect("caller validated the sample rate"),
        bsid: BSID,
        bsmod: 0,
        acmod: layout.acmod,
        lfe: layout.lfe,
        bit_rate_code: rate_code,
    }
    .to_dac3()
}

/// Creates the encoder for a configuration the factory already validated.
pub(crate) fn create(
    sample_rate: u32,
    channels: u16,
    requested_bit_rate: Option<u32>,
    limits: &Limits,
) -> Box<dyn AudioEncoder> {
    let layout = Layout::for_channels(channels).expect("caller validated the channel count");
    let rate_code = bit_rate_code(requested_bit_rate.unwrap_or_else(|| default_bit_rate(channels)));
    let decoder_config = dac3(sample_rate, &layout, rate_code);
    let encoder = FrameEncoder::new(layout, sample_rate, rate_code)
        .expect("caller validated the sample rate");
    let buffers = vec![vec![0.0; PRIMING as usize]; usize::from(channels)];
    Box::new(SoftwareAc3Encoder {
        config: EncoderConfig {
            codec: Codec::Ac3,
            timescale: sample_rate,
            decoder_config,
        },
        format: AudioEncoderFormat {
            sample_rate,
            channels,
        },
        encoder,
        buffers,
        input_frames: 0,
        frames: 0,
        limits: *limits,
        finished: false,
    })
}

impl SoftwareAc3Encoder {
    /// Encodes every frame whose input is complete.
    fn encode_ready(&mut self) -> Result<Vec<EncodedSample>> {
        let mut samples = Vec::new();
        while self.buffers[0].len() >= FRAME_INPUT {
            let input: Vec<&[f32]> = self
                .buffers
                .iter()
                .map(|buffer| &buffer[..FRAME_INPUT])
                .collect();
            let data = self.encoder.encode(&input);
            let dts = i64::try_from(self.frames * FRAME_SAMPLES as u64)
                .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AC-3 timestamp overflow"))?;
            self.frames += 1;
            samples.push(EncodedSample {
                data,
                dts,
                pts: dts,
                duration: FRAME_SAMPLES as u32,
                is_sync: true,
                dependency: SampleDependency::INDEPENDENT,
            });
            for buffer in &mut self.buffers {
                buffer.drain(..FRAME_SAMPLES);
            }
        }
        Ok(samples)
    }
}

impl AudioEncoder for SoftwareAc3Encoder {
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
                    "the AC-3 encoder has already finished",
                ));
            }
            if buffer.sample_rate != self.format.sample_rate
                || buffer.channels != self.format.channels
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "audio buffer format does not match the AC-3 encoder",
                ));
            }
            let channels = usize::from(self.format.channels);
            let frames = buffer.samples.len() / channels;
            let buffered = (self.buffers[0].len() + frames) as u64
                * channels as u64
                * std::mem::size_of::<f32>() as u64;
            if buffered > self.limits.max_allocation_bytes {
                return Err(Error::new(
                    ErrorKind::ResourceLimit,
                    "audio buffer exceeds the allocation limit",
                ));
            }
            let layout = self.encoder.layout().clone();
            for (target, &input) in self.buffers.iter_mut().zip(&layout.input) {
                target.extend(
                    buffer
                        .samples
                        .iter()
                        .skip(input)
                        .step_by(channels)
                        .map(|&sample| {
                            // `clamp` keeps NaN, which `max`/`min` drop.
                            if sample.is_nan() {
                                0.0
                            } else {
                                sample.clamp(-1.0, 1.0)
                            }
                        }),
                );
            }
            self.input_frames += frames as u64;
            self.encode_ready()
        })
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, AudioDrain> {
        Box::pin(async move {
            if self.finished {
                return Ok(AudioDrain::default());
            }
            self.finished = true;
            if self.input_frames == 0 {
                return Ok(AudioDrain::default());
            }
            // Frame k decodes padded input k * 1536 onward, the priming
            // included, and reads half a block past its end.
            let presented = self.input_frames + u64::from(PRIMING);
            let frames = presented.div_ceil(FRAME_SAMPLES as u64);
            let remaining = (frames - self.frames) as usize;
            let needed = if remaining == 0 {
                0
            } else {
                (remaining - 1) * FRAME_SAMPLES + FRAME_INPUT
            };
            for buffer in &mut self.buffers {
                if buffer.len() < needed {
                    buffer.resize(needed, 0.0);
                }
            }
            let samples = self.encode_ready()?;
            let padding = u32::try_from(self.frames * FRAME_SAMPLES as u64 - presented)
                .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AC-3 padding exceeds u32"))?;
            Ok(AudioDrain {
                samples,
                gapless: AudioGapless {
                    priming: PRIMING,
                    padding,
                },
            })
        })
    }
}
