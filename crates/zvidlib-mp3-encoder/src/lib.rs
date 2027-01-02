//! The native MP3 encoder: zvidlib's own pure-Rust MPEG-1 and MPEG-2 Audio
//! Layer III encoder.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports [`native_mp3_audio_encoder_factory`],
//! [`mp3_audio_encoder_factory`] and [`Mp3RateControl`] from its `mp3`
//! module. Depend on `zvidlib` rather than on this crate directly.
//!
//! The encoder is an original design, not a port of LAME, whose license
//! this crate cannot carry. Only the standard's code tables, in `tables`,
//! come from elsewhere: Symphonia's MP3 decoder, under the MPL 2.0.

// The transforms and band loops index several parallel arrays by the same
// line, band or subband, which reads as the standard writes them.
#![allow(clippy::needless_range_loop)]

mod bits;
mod filterbank;
mod frame;
mod huffman;
mod psy;
mod quantize;
mod tables;

use zvidlib_core::codec::parse_audio_bit_rate;
use zvidlib_core::{
    AudioBuffer, AudioDrain, AudioEncoder, AudioEncoderConfig, AudioEncoderFactory,
    AudioEncoderFormat, AudioGapless, Codec, CodecImplementation, CodecProfile, CodecSupport,
    EncodedSample, EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex, Limits, Result,
    SampleDependency,
};

use crate::filterbank::GRANULE;
use crate::frame::{
    FrameEncoder, LEADING_ZEROS, MPEG1_BIT_RATES, MPEG2_BIT_RATES, RateControl, SAMPLE_RATES,
    TOTAL_DELAY,
};

/// How the native MP3 encoder chooses each frame's bit rate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Mp3RateControl {
    /// Every frame at the bit rate [`AudioEncoderConfig::configuration`]
    /// names, or the default.
    Constant,
    /// Each frame at the lowest bit rate that keeps the quality asked for,
    /// from 0, the best (about 240 kb/s for stereo music at 44.1 kHz), to 9,
    /// the smallest, as LAME's `-V` presets run. The configuration must be
    /// empty.
    Variable { quality: u8 },
}

/// Returns the native MP3 encoder at a constant bit rate.
///
/// The same as [`mp3_audio_encoder_factory`] with
/// [`Mp3RateControl::Constant`].
pub fn native_mp3_audio_encoder_factory() -> impl AudioEncoderFactory {
    mp3_audio_encoder_factory(Mp3RateControl::Constant)
}

/// Returns the native MP3 encoder with the given rate control.
///
/// It is zvidlib's own pure-Rust Layer III encoder. It runs on every target,
/// `wasm32` included, and reports [`CodecImplementation::Software`]. It
/// writes MPEG-1 at 32, 44.1 and 48 kHz and MPEG-2 at 16, 22.05 and 24 kHz,
/// mono or stereo, interleaved left then right. Stereo frames are joint
/// stereo, each coded mid/side or left/right, whichever the psychoacoustic
/// model finds cheaper.
///
/// With [`Mp3RateControl::Constant`],
/// [`AudioEncoderConfig::configuration`] is either empty, for 128 kb/s
/// stereo and 64 kb/s mono (64 and 32 kb/s in MPEG-2), or four big-endian
/// bytes naming a target bit rate in bits a second, rounded to the nearest
/// Layer III rate of the version: 32 to 320 kb/s in MPEG-1, 8 to 160 kb/s in
/// MPEG-2. With [`Mp3RateControl::Variable`] it must be empty.
///
/// Each emitted sample is one frame: 1152 samples in MPEG-1 and 576 in
/// MPEG-2. The encoder config's `decoder_config` is the `esds` box an MP4
/// `mp4a` sample entry carries, naming MPEG-1 (`0x6B`) or MPEG-2 (`0x69`)
/// audio; Matroska's `A_MPEG/L3` has no `CodecPrivate`. The drained
/// [`AudioGapless`] primes by [`MP3_CODEC_DELAY`](zvidlib_container::MP3_CODEC_DELAY),
/// LAME's 576 samples of encoder delay and a decoder's 529, so a muxed track,
/// or a raw stream's LAME tag, trims to exactly the samples encoded.
pub fn mp3_audio_encoder_factory(rate_control: Mp3RateControl) -> impl AudioEncoderFactory {
    Mp3EncoderFactory { rate_control }
}

#[derive(Clone, Copy, Debug)]
struct Mp3EncoderFactory {
    rate_control: Mp3RateControl,
}

/// The bit rates of the version `sample_rate` belongs to.
fn rates(sample_rate: u32) -> &'static [u32; 14] {
    if sample_rate >= 32_000 {
        &MPEG1_BIT_RATES
    } else {
        &MPEG2_BIT_RATES
    }
}

/// The `bitrate_index - 1` nearest `bits_per_second`, or the default for
/// `channels`.
fn bit_rate_index(sample_rate: u32, channels: u16, requested: Option<u32>) -> usize {
    let rates = rates(sample_rate);
    let mpeg1 = sample_rate >= 32_000;
    let default = match (mpeg1, channels) {
        (true, 1) => 64,
        (true, _) => 128,
        (false, 1) => 32,
        (false, _) => 64,
    };
    let kbps = requested.map_or(default, |bits| bits.div_ceil(500) / 2);
    rates
        .iter()
        .enumerate()
        .min_by_key(|&(_, &rate)| rate.abs_diff(kbps))
        .map_or(0, |(index, _)| index)
}

impl Mp3EncoderFactory {
    fn validate(
        &self,
        configuration: &AudioEncoderConfig,
    ) -> std::result::Result<RateControl, CodecSupport> {
        if configuration.codec != Codec::Mp3 {
            return Err(CodecSupport::UnsupportedCodec);
        }
        if configuration.profile != CodecProfile::Mp3 {
            return Err(CodecSupport::UnsupportedProfile);
        }
        let invalid = |reason: &str| CodecSupport::InvalidConfiguration {
            reason: reason.into(),
        };
        if !SAMPLE_RATES.contains(&configuration.sample_rate) {
            return Err(invalid(
                "the MP3 encoder writes MPEG-1 at 32, 44.1 and 48 kHz and MPEG-2 at 16, 22.05 \
                 and 24 kHz",
            ));
        }
        if !(1..=2).contains(&configuration.channels) {
            return Err(invalid("the MP3 encoder takes one or two channels"));
        }
        if configuration.timescale != configuration.sample_rate {
            return Err(invalid("MP3 encoder timescale must equal the sample rate"));
        }
        match self.rate_control {
            Mp3RateControl::Constant => {
                let requested =
                    parse_audio_bit_rate(&configuration.configuration).ok_or_else(|| {
                        invalid(
                            "MP3 encoder configuration is either empty or four big-endian bytes \
                         giving a nonzero target bit rate in bits a second",
                        )
                    })?;
                Ok(RateControl::Constant {
                    index: bit_rate_index(
                        configuration.sample_rate,
                        configuration.channels,
                        requested,
                    ),
                })
            }
            Mp3RateControl::Variable { quality } => {
                if quality > 9 {
                    return Err(invalid("MP3 variable bit rate quality runs from 0 to 9"));
                }
                if !configuration.configuration.is_empty() {
                    return Err(invalid(
                        "a variable bit rate MP3 encoder's configuration must be empty; its \
                         quality sets the rate",
                    ));
                }
                Ok(RateControl::Variable { quality })
            }
        }
    }
}

impl AudioEncoderFactory for Mp3EncoderFactory {
    fn capability(&self, configuration: &AudioEncoderConfig) -> CodecSupport {
        match self.validate(configuration) {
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
        let rate = self
            .validate(configuration)
            .map_err(|support| match support {
                CodecSupport::InvalidConfiguration { reason } => {
                    Error::new(ErrorKind::InvalidInput, reason)
                }
                _ => Error::new(
                    ErrorKind::Unsupported,
                    "the MP3 encoder requires the MP3 codec and profile",
                ),
            })?;
        let channels = usize::from(configuration.channels);
        let encoder = FrameEncoder::new(configuration.sample_rate, channels, rate)
            .expect("the configuration was validated");
        Ok(Box::new(SoftwareMp3Encoder {
            config: EncoderConfig {
                codec: Codec::Mp3,
                timescale: configuration.sample_rate,
                decoder_config: zvidlib_container::esds::mpeg_audio_esds_box(
                    configuration.sample_rate >= 32_000,
                ),
            },
            format: AudioEncoderFormat {
                sample_rate: configuration.sample_rate,
                channels: configuration.channels,
            },
            frame_samples: encoder.frame_samples(),
            encoder,
            buffers: vec![vec![0.0; LEADING_ZEROS]; channels],
            input_frames: 0,
            granules: 0,
            frames: 0,
            limits: *limits,
            finished: false,
        }))
    }
}

/// The pure-Rust MP3 encoder.
struct SoftwareMp3Encoder {
    config: EncoderConfig,
    format: AudioEncoderFormat,
    encoder: FrameEncoder,
    frame_samples: usize,
    /// Input per channel not yet analyzed.
    buffers: Vec<Vec<f32>>,
    input_frames: u64,
    /// Granules analyzed.
    granules: u64,
    /// Frames emitted.
    frames: u64,
    limits: Limits,
    finished: bool,
}

impl SoftwareMp3Encoder {
    /// Analyzes every whole granule buffered, and returns the frames that
    /// completes.
    fn analyze(&mut self) -> Result<Vec<EncodedSample>> {
        let whole = self.buffers[0].len() / GRANULE;
        for granule in 0..whole {
            let input: Vec<&[f32]> = self
                .buffers
                .iter()
                .map(|buffer| &buffer[granule * GRANULE..(granule + 1) * GRANULE])
                .collect();
            self.encoder.push(&input);
        }
        for buffer in &mut self.buffers {
            buffer.drain(..whole * GRANULE);
        }
        self.granules += whole as u64;
        self.samples()
    }

    fn samples(&mut self) -> Result<Vec<EncodedSample>> {
        let duration = self.frame_samples as u32;
        self.encoder
            .take_frames()
            .into_iter()
            .map(|data| {
                let dts = i64::try_from(self.frames * u64::from(duration))
                    .map_err(|_| Error::new(ErrorKind::ResourceLimit, "MP3 timestamp overflow"))?;
                self.frames += 1;
                Ok(EncodedSample {
                    data,
                    dts,
                    pts: dts,
                    duration,
                    is_sync: true,
                    dependency: SampleDependency::INDEPENDENT,
                })
            })
            .collect()
    }
}

impl AudioEncoder for SoftwareMp3Encoder {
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
                    "the MP3 encoder has already finished",
                ));
            }
            if buffer.sample_rate != self.format.sample_rate
                || buffer.channels != self.format.channels
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "audio buffer format does not match the MP3 encoder",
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
            for (channel, target) in self.buffers.iter_mut().enumerate() {
                target.extend(buffer.samples.iter().skip(channel).step_by(channels).map(
                    |&sample| {
                        // `clamp` keeps NaN, which `max`/`min` drop.
                        if sample.is_nan() {
                            0.0
                        } else {
                            sample.clamp(-1.0, 1.0)
                        }
                    },
                ));
            }
            self.input_frames += frames as u64;
            self.analyze()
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
            // Frames enough to decode every input sample after the delay,
            // and each block needs the granule after it analyzed too.
            let presented = self.input_frames + u64::from(TOTAL_DELAY);
            let frames = presented.div_ceil(self.frame_samples as u64);
            let blocks = frames * (self.frame_samples / GRANULE) as u64;
            let analyzed_needed = blocks + 1;
            let mut samples = Vec::new();
            while self.granules < analyzed_needed {
                let missing = GRANULE - self.buffers[0].len() % GRANULE;
                for buffer in &mut self.buffers {
                    buffer.resize(buffer.len() + missing, 0.0);
                }
                samples.extend(self.analyze()?);
            }
            self.encoder.flush();
            samples.extend(self.samples()?);
            let padding = u32::try_from(frames * self.frame_samples as u64 - presented)
                .map_err(|_| Error::new(ErrorKind::ResourceLimit, "MP3 padding exceeds u32"))?;
            Ok(AudioDrain {
                samples,
                gapless: AudioGapless {
                    priming: TOTAL_DELAY,
                    padding,
                },
            })
        })
    }
}

#[cfg(test)]
mod tests;
