//! zvidlib's own pure-Rust AC-3 (ATSC A/52) and E-AC-3 (ETSI TS 102 366
//! Annex E) encoder.
//!
//! Each AC-3 sync frame codes six blocks of 256 samples per channel, and
//! each E-AC-3 frame one, two, three or six:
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
//! used. AC-3 frames carry `bsid` 8, `dialnorm` -31 dB and no compression
//! words, and both CRCs.
//!
//! E-AC-3 frames carry `bsid` 16 and the same coding tools; spectral
//! extension, enhanced coupling and the adaptive hybrid transform are not
//! used. A packet is always 1536 samples: six-block frames, or as many
//! shorter frames as the bit rate needs, since no frame exceeds 4096 bytes.
//! 7.1 codes a 5.1 independent substream, whose surround pair is the
//! average of the side and back pairs so that a 5.1 decoder plays all
//! eight, and a dependent substream whose custom channel map carries the
//! side pair, replacing the independent pair, and the back pair, each
//! independent frame followed by its dependent frame.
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
use zvidlib_container::{Ac3Config, Eac3Config, Eac3Substream};

use self::analysis::BLOCK;
pub(crate) use self::frame::{BSID, Layout, bit_rate, bit_rate_code, default_bit_rate, fscod};
use self::frame::{EAC3_MAX_WORDS, FRAME_INPUT, FRAME_SAMPLES, FrameEncoder, Syntax};

mod eac3;

/// The encoder delay: samples of silence ahead of the input in the first
/// frame, half a window, which is the delay the Matroska muxer declares for
/// every AC-3 track.
pub(crate) const PRIMING: u32 = zvidlib_container::AC3_CODEC_DELAY;
const _: () = assert!(PRIMING as usize == BLOCK);

/// The pure-Rust AC-3 and E-AC-3 encoder.
pub struct SoftwareAc3Encoder {
    config: EncoderConfig,
    format: AudioEncoderFormat,
    /// The substreams' frame encoders: AC-3's one, or E-AC-3's independent
    /// substream and, for 7.1, its dependent substream.
    substreams: Vec<FrameEncoder>,
    /// The source channels past the input's own, each the average of two
    /// input channels, which a substream's layout can read.
    downmix: Vec<[usize; 2]>,
    /// Input per source channel not yet behind a whole packet, starting at
    /// the next packet's first window.
    buffers: Vec<Vec<f32>>,
    input_frames: u64,
    frames: u64,
    limits: Limits,
    finished: bool,
    name: &'static str,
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

/// Creates the AC-3 encoder for a configuration the factory already
/// validated.
pub(crate) fn create(
    sample_rate: u32,
    channels: u16,
    requested_bit_rate: Option<u32>,
    limits: &Limits,
) -> Box<dyn AudioEncoder> {
    let layout = Layout::for_channels(channels).expect("caller validated the channel count");
    let rate_code = bit_rate_code(requested_bit_rate.unwrap_or_else(|| default_bit_rate(channels)));
    let decoder_config = dac3(sample_rate, &layout, rate_code);
    let encoder = FrameEncoder::new(
        layout,
        sample_rate,
        Syntax::Ac3 {
            bit_rate_code: rate_code,
        },
    )
    .expect("caller validated the sample rate");
    Box::new(SoftwareAc3Encoder::new(
        Codec::Ac3,
        sample_rate,
        channels,
        decoder_config,
        vec![encoder],
        Vec::new(),
        limits,
    ))
}

/// A dependent substream's custom channel map bit for location `index` of
/// Table E.1.4, numbered from the most significant bit.
const fn location(index: u16) -> u16 {
    1 << (15 - index)
}

/// The E-AC-3 substreams of `channels` interleaved in WAVE order: the
/// layout and channel map of each, and the downmixed source channels they
/// read. One to six channels are one independent substream, as AC-3 codes
/// them; eight are 7.1, L R C LFE, the back pair, then the side pair.
pub(crate) fn eac3_substreams(channels: u16) -> Option<Eac3Plan> {
    if channels != 8 {
        let layout = Layout::for_channels(channels)?;
        return Some(Eac3Plan {
            substreams: vec![(layout, None)],
            downmix: Vec::new(),
        });
    }
    // Sources 8 and 9: the side and back pairs averaged.
    let independent = Layout {
        acmod: 7,
        lfe: true,
        input: vec![0, 2, 1, 8, 9, 3],
    };
    // 2/2 coded L R Ls Rs, placed at Ls, Rs and Lrs/Rrs by the map: the
    // side pair replaces the independent surround pair and the back pair
    // adds to it.
    let dependent = Layout {
        acmod: 6,
        lfe: false,
        input: vec![6, 7, 4, 5],
    };
    Some(Eac3Plan {
        substreams: vec![
            (independent, None),
            (dependent, Some(location(3) | location(4) | location(6))),
        ],
        downmix: vec![[6, 4], [7, 5]],
    })
}

/// How an E-AC-3 stream codes its channels.
pub(crate) struct Eac3Plan {
    pub(crate) substreams: Vec<(Layout, Option<u16>)>,
    pub(crate) downmix: Vec<[usize; 2]>,
}

/// The `dec3` `chan_loc` bit for the back pair, Lrs/Rrs.
const CHAN_LOC_BACK_PAIR: u16 = 1 << 7;

/// The E-AC-3 bit rates from 32 kb/s to 6144 kb/s, and no more than one
/// substream's largest frames carry at `sample_rate`.
pub(crate) fn eac3_bit_rate(requested: u32, channels: u16, sample_rate: u32) -> u32 {
    // A one-block frame of 2048 words carries 128 bits a sample.
    let substream = u64::from(sample_rate) * 128;
    let most = if channels == 8 {
        substream * 9 / 5
    } else {
        substream
    };
    requested.clamp(32_000, most.min(6_144_000) as u32)
}

/// A default E-AC-3 bit rate: the AC-3 defaults through 5.1, and 768 kb/s
/// for 7.1.
pub(crate) fn eac3_default_bit_rate(channels: u16) -> u32 {
    if channels == 8 {
        768_000
    } else {
        default_bit_rate(channels)
    }
}

/// Creates the E-AC-3 encoder for a configuration the factory already
/// validated, at a bit rate [`eac3_bit_rate`] gave.
pub(crate) fn create_eac3(
    sample_rate: u32,
    channels: u16,
    bit_rate: u32,
    limits: &Limits,
) -> Box<dyn AudioEncoder> {
    let plan = eac3_substreams(channels).expect("caller validated the channel count");
    // The independent substream of 7.1 takes five ninths of the rate, by
    // full-bandwidth channels, and the dependent substream the rest.
    let rates: Vec<u32> = if plan.substreams.len() == 1 {
        vec![bit_rate]
    } else {
        let independent = (u64::from(bit_rate) * 5 / 9) as u32;
        vec![independent, bit_rate - independent]
    };
    // The most blocks a frame can have with every substream's frames
    // within 2048 words.
    let blocks = [6, 3, 2, 1]
        .into_iter()
        .find(|&blocks| {
            rates.iter().all(|&rate| {
                (u64::from(rate) * blocks as u64 * BLOCK as u64)
                    .div_ceil(u64::from(sample_rate) * 16)
                    <= EAC3_MAX_WORDS
            })
        })
        .unwrap_or(1);
    let main = &plan.substreams[0].0;
    let decoder_config = Eac3Config {
        data_rate: (bit_rate / 1000) as u16,
        substreams: vec![Eac3Substream {
            fscod: fscod(sample_rate).expect("caller validated the sample rate"),
            bsid: eac3::BSID,
            asvc: false,
            bsmod: 0,
            acmod: main.acmod,
            lfe: main.lfe,
            num_dep_sub: (plan.substreams.len() - 1) as u8,
            chan_loc: if plan.substreams.len() > 1 {
                CHAN_LOC_BACK_PAIR
            } else {
                0
            },
        }],
    }
    .to_dec3();
    let has_dependent = plan.substreams.len() > 1;
    let encoders = plan
        .substreams
        .into_iter()
        .zip(rates)
        .map(|((layout, dependent), bit_rate)| {
            let encoder = FrameEncoder::new(
                layout,
                sample_rate,
                Syntax::Eac3 {
                    blocks,
                    bit_rate,
                    dependent,
                },
            )
            .expect("caller validated the sample rate");
            if has_dependent && dependent.is_none() {
                encoder.with_uniform_switching()
            } else {
                encoder
            }
        })
        .collect();
    Box::new(SoftwareAc3Encoder::new(
        Codec::Eac3,
        sample_rate,
        channels,
        decoder_config,
        encoders,
        plan.downmix,
        limits,
    ))
}

impl SoftwareAc3Encoder {
    fn new(
        codec: Codec,
        sample_rate: u32,
        channels: u16,
        decoder_config: Vec<u8>,
        substreams: Vec<FrameEncoder>,
        downmix: Vec<[usize; 2]>,
        limits: &Limits,
    ) -> Self {
        let sources = usize::from(channels) + downmix.len();
        Self {
            config: EncoderConfig {
                codec,
                timescale: sample_rate,
                decoder_config,
            },
            format: AudioEncoderFormat {
                sample_rate,
                channels,
            },
            substreams,
            downmix,
            buffers: vec![vec![0.0; PRIMING as usize]; sources],
            input_frames: 0,
            frames: 0,
            limits: *limits,
            finished: false,
            name: if codec == Codec::Eac3 {
                "E-AC-3"
            } else {
                "AC-3"
            },
        }
    }

    /// Encodes every packet whose input is complete: one AC-3 sync frame,
    /// or E-AC-3 frames of 1536 samples, each independent frame followed by
    /// its dependent one.
    fn encode_ready(&mut self) -> Result<Vec<EncodedSample>> {
        let mut samples = Vec::new();
        while self.buffers[0].len() >= FRAME_INPUT {
            let mut data = Vec::new();
            let blocks = self.substreams[0].blocks();
            for frame in 0..FRAME_SAMPLES / (blocks * BLOCK) {
                let start = frame * blocks * BLOCK;
                let range = start..start + (blocks + 1) * BLOCK;
                for encoder in &mut self.substreams {
                    let input: Vec<&[f32]> = encoder
                        .layout()
                        .input
                        .iter()
                        .map(|&source| &self.buffers[source][range.clone()])
                        .collect();
                    data.extend(encoder.encode(&input));
                }
            }
            let dts = i64::try_from(self.frames * FRAME_SAMPLES as u64).map_err(|_| {
                Error::new(
                    ErrorKind::ResourceLimit,
                    format!("{} timestamp overflow", self.name),
                )
            })?;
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
            let channels = usize::from(self.format.channels);
            let frames = buffer.samples.len() / channels;
            let buffered = (self.buffers[0].len() + frames) as u64
                * self.buffers.len() as u64
                * std::mem::size_of::<f32>() as u64;
            if buffered > self.limits.max_allocation_bytes {
                return Err(Error::new(
                    ErrorKind::ResourceLimit,
                    "audio buffer exceeds the allocation limit",
                ));
            }
            let clamp = |sample: f32| {
                // `clamp` keeps NaN, which `max`/`min` drop.
                if sample.is_nan() {
                    0.0
                } else {
                    sample.clamp(-1.0, 1.0)
                }
            };
            for frame in buffer.samples.chunks_exact(channels) {
                for (target, &sample) in self.buffers.iter_mut().zip(frame) {
                    target.push(clamp(sample));
                }
                for (target, &[a, b]) in self.buffers[channels..].iter_mut().zip(&self.downmix) {
                    target.push((clamp(frame[a]) + clamp(frame[b])) * 0.5);
                }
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
            // Packet k decodes padded input k * 1536 onward, the priming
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
            let padding =
                u32::try_from(self.frames * FRAME_SAMPLES as u64 - presented).map_err(|_| {
                    Error::new(
                        ErrorKind::ResourceLimit,
                        format!("{} padding exceeds u32", self.name),
                    )
                })?;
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
