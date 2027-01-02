//! Opus audio: decoder configuration, native decoding and native encoding.
//!
//! Decoding and encoding run on [`opus_pure`], a pure-Rust port of libopus,
//! so both work on every target zvidlib builds for, `wasm32` included. Opus
//! always decodes at 48 kHz, which is therefore the sample clock of every Opus
//! track zvidlib reads or writes.
//!
//! The codec's own timing metadata maps onto [`crate::AudioTrackTiming`]: the
//! `OpusHead` pre-skip is the track's priming, and the end trimming an MP4
//! edit list (or a container's discard padding) records is its padding, so an
//! [`crate::AudioSampleReader`] returns exactly the samples that were encoded.
//!
//! The decoder takes every channel mapping family RFC 7845 and RFC 8486
//! define: mono and stereo (0), the Vorbis surround orders (1), ambisonics
//! mapped by a table (2) or mixed by a demixing matrix (3), and discrete
//! channels (255). [`OpusHead::channel_layout`] says which kind of channels a
//! stream decodes to.

mod multistream;

#[allow(unused_imports)]
use zvidlib_core::*;

use crate::codec::parse_audio_bit_rate;
use crate::{
    AudioBuffer, AudioDecoder, AudioDrain, AudioEncoder, AudioEncoderConfig, AudioEncoderFactory,
    AudioEncoderFormat, AudioGapless, CancellationToken, Codec, CodecImplementation, CodecProfile,
    CodecSupport, EncodedAudioSample, EncodedSample, EncoderConfig, EncoderFuture, Error,
    ErrorKind, FrameIndex, Limits, Result, SampleDependency,
};

#[doc(inline)]
pub use zvidlib_opus_syntax::{
    OPUS_PREROLL_SAMPLES, OPUS_SAMPLE_RATE, OpusChannelLayout, OpusHead, opus_packet_samples,
    opus_preroll_packets,
};

/// The longest an Opus packet can last, 120 ms at 48 kHz.
const MAX_PACKET_SAMPLES: usize = 5_760;

/// The frame the native encoder codes, 20 ms at 48 kHz.
const ENCODER_FRAME_SAMPLES: usize = 960;

/// The bit rates an Opus encoder accepts, in bits a second.
const ENCODER_BIT_RATES: std::ops::RangeInclusive<u32> = 6_000..=510_000;

/// The most channels the native encoder codes, a 7.1 layout: mapping family
/// 1 ends at eight.
const ENCODER_MAX_CHANNELS: u16 = 8;

/// The default bit rate of each full-range channel of a surround stream,
/// half the 64 kb/s the encoder gives a stereo stream.
const SURROUND_CHANNEL_BIT_RATE: u32 = 32_000;

/// The default bit rate of a surround stream's LFE channel.
const SURROUND_LFE_BIT_RATE: u32 = 8_000;

enum DecoderBackend {
    /// Mapping family 0: one mono or stereo stream.
    Single(Box<opus_pure::OpusDecoder>),
    /// Mapping family 1: several streams in a Vorbis channel order.
    Multistream(opus_pure::OpusMSDecoder),
    /// Mapping families 2, 3 and 255: any stream counts, routed by a channel
    /// mapping table or mixed by a demixing matrix.
    Mapped(multistream::MappedDecoder),
}

/// A native, pure-Rust Opus decoder producing interleaved `f32` PCM at 48 kHz.
///
/// It applies the header's output gain but not its pre-skip, which is the
/// track's priming and belongs to [`crate::AudioSampleReader`].
pub struct NativeOpusDecoder {
    backend: DecoderBackend,
    channels: u16,
    gain: f32,
    scratch: Vec<f32>,
    limits: Limits,
}

impl NativeOpusDecoder {
    pub fn new(head: &OpusHead, limits: Limits) -> Result<Self> {
        let channels = u16::from(head.channels);
        if channels > limits.max_audio_channels {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "Opus channel count is outside configured limits",
            ));
        }
        let rate = OPUS_SAMPLE_RATE as i32;
        let backend = match head.channel_mapping_family {
            0 => DecoderBackend::Single(Box::new(
                opus_pure::OpusDecoder::new(rate, usize::from(head.channels))
                    .map_err(opus_error)?,
            )),
            1 => {
                let decoder = opus_pure::OpusMSDecoder::new(rate, usize::from(head.channels), 1)
                    .map_err(|error| {
                        unsupported(format!("the Opus channel layout is unsupported: {error}"))
                    })?;
                let layout =
                    opus_pure::multistream::ChannelLayout::surround(usize::from(head.channels), 1)
                        .map_err(opus_error)?;
                if layout.nb_streams != usize::from(head.stream_count)
                    || layout.nb_coupled_streams != usize::from(head.coupled_count)
                    || layout.mapping != head.channel_mapping
                {
                    return Err(unsupported(
                        "the native Opus decoder supports the standard mapping family 1 layouts",
                    ));
                }
                DecoderBackend::Multistream(decoder)
            }
            2 | 3 | 255 => DecoderBackend::Mapped(multistream::MappedDecoder::new(
                head,
                rate,
                MAX_PACKET_SAMPLES,
            )?),
            family => {
                return Err(unsupported(format!(
                    "Opus channel mapping family {family} is unsupported"
                )));
            }
        };
        Ok(Self {
            backend,
            channels,
            gain: head.output_gain_factor(),
            scratch: vec![0.0; MAX_PACKET_SAMPLES * usize::from(channels)],
            limits,
        })
    }
}

impl AudioDecoder for NativeOpusDecoder {
    fn decode(
        &mut self,
        sample: &EncodedAudioSample,
        cancellation: &CancellationToken,
    ) -> Result<AudioBuffer> {
        if cancellation.is_canceled() {
            return Err(Error::new(ErrorKind::Canceled, "Opus decode canceled"));
        }
        let decoded = match &mut self.backend {
            DecoderBackend::Single(decoder) => decoder
                .decode(&sample.data, MAX_PACKET_SAMPLES, &mut self.scratch)
                .map_err(malformed_packet),
            DecoderBackend::Multistream(decoder) => decoder
                .decode(&sample.data, MAX_PACKET_SAMPLES, &mut self.scratch)
                .map_err(malformed_packet),
            DecoderBackend::Mapped(decoder) => {
                decoder.decode(&sample.data, MAX_PACKET_SAMPLES, &mut self.scratch)
            }
        }?;
        self.finish_decode(sample, decoded)
    }

    fn reset(&mut self) -> Result<()> {
        match &mut self.backend {
            DecoderBackend::Single(decoder) => decoder.reset_state(),
            DecoderBackend::Multistream(decoder) => decoder.reset_state(),
            DecoderBackend::Mapped(decoder) => return decoder.reset(),
        }
        .map_err(opus_error)
    }
}

impl NativeOpusDecoder {
    /// Checks a decoded packet's length against its indexed interval and
    /// returns its samples with the output gain applied.
    fn finish_decode(&self, sample: &EncodedAudioSample, decoded: usize) -> Result<AudioBuffer> {
        if decoded as u64 != sample.decoded_range.len() {
            return Err(codec(format!(
                "Opus decoder produced {decoded} frames for an indexed {}-frame interval",
                sample.decoded_range.len()
            )));
        }
        let samples = self.scratch[..decoded * usize::from(self.channels)]
            .iter()
            .map(|value| value * self.gain)
            .collect();
        AudioBuffer::new(
            sample.decoded_range,
            OPUS_SAMPLE_RATE,
            self.channels,
            samples,
            &self.limits,
        )
    }
}

/// Returns the native Opus encoder.
///
/// It is pure Rust ([`opus_pure`], a port of libopus) and so available on
/// every target, reporting [`CodecImplementation::Software`]. It encodes 48
/// kHz PCM, the rate Opus decodes at, so a track written with it reads back on
/// the same sample clock; resample other rates first. It codes 20 ms frames
/// in libopus's general-audio mode, and its delay becomes the stream's
/// pre-skip and the drained [`AudioGapless::priming`].
///
/// Mono and stereo are one Opus stream (channel mapping family 0). Three to
/// eight channels, up to 7.1, are a multistream in mapping family 1: the
/// input is in the Vorbis channel order (for 5.1: front left, center, front
/// right, rear left, rear right, LFE), and each front, side or rear pair is a
/// coupled stereo stream while the center and LFE are mono streams, as RFC
/// 7845 section 5.1.1.2 lays them out. The bit rate is shared the way
/// libopus shares it: a coupled stream gets about twice a mono stream's, and
/// the LFE, which is coded narrowband, far less.
///
/// [`AudioEncoderConfig::configuration`] is either empty, leaving the bit rate
/// to the encoder (64 kb/s for mono or stereo, 32 kb/s a full-range channel
/// and 8 kb/s for the LFE for surround), or four big-endian bytes naming a
/// target bit rate for the whole stream from 6 to 510 kb/s, the same form the
/// native AAC encoder takes.
pub fn native_opus_audio_encoder_factory() -> impl AudioEncoderFactory {
    OpusEncoderFactory
}

#[derive(Clone, Copy, Debug)]
struct OpusEncoderFactory;

impl AudioEncoderFactory for OpusEncoderFactory {
    fn capability(&self, configuration: &AudioEncoderConfig) -> CodecSupport {
        if configuration.codec != Codec::Opus {
            return CodecSupport::UnsupportedCodec;
        }
        if configuration.profile != CodecProfile::Opus {
            return CodecSupport::UnsupportedProfile;
        }
        let bit_rate = parse_audio_bit_rate(&configuration.configuration);
        if bit_rate.is_none()
            || bit_rate
                .flatten()
                .is_some_and(|rate| !ENCODER_BIT_RATES.contains(&rate))
        {
            return CodecSupport::InvalidConfiguration {
                reason: "native Opus encoder configuration is either empty or four big-endian \
                         bytes giving a target bit rate from 6000 to 510000 bits a second"
                    .into(),
            };
        }
        if configuration.sample_rate != OPUS_SAMPLE_RATE {
            return CodecSupport::InvalidConfiguration {
                reason: format!(
                    "the native Opus encoder takes 48000 Hz input, not {} Hz",
                    configuration.sample_rate
                ),
            };
        }
        if configuration.channels == 0 || configuration.channels > ENCODER_MAX_CHANNELS {
            return CodecSupport::InvalidConfiguration {
                reason: format!(
                    "the native Opus encoder codes 1 to {ENCODER_MAX_CHANNELS} channels, not {}",
                    configuration.channels
                ),
            };
        }
        if configuration.timescale != OPUS_SAMPLE_RATE {
            return CodecSupport::InvalidConfiguration {
                reason: "native Opus encoder timescale must be 48000".into(),
            };
        }
        CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        }
    }

    fn create(
        &self,
        configuration: &AudioEncoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn AudioEncoder>> {
        match self.capability(configuration) {
            CodecSupport::Supported { .. } => {}
            CodecSupport::InvalidConfiguration { reason } => {
                let kind = if configuration.channels > ENCODER_MAX_CHANNELS {
                    ErrorKind::Unsupported
                } else {
                    ErrorKind::InvalidInput
                };
                return Err(Error::new(kind, reason));
            }
            _ => {
                return Err(unsupported(
                    "native Opus encoder requires the Opus codec and profile",
                ));
            }
        }
        let channels = configuration.channels;
        let bit_rate = parse_audio_bit_rate(&configuration.configuration)
            .flatten()
            .map(|rate| i32::try_from(rate).expect("checked by capability"));
        let encoder = if channels <= 2 {
            let mut encoder = opus_pure::OpusEncoder::new(
                OPUS_SAMPLE_RATE as i32,
                usize::from(channels),
                opus_pure::Application::Audio,
            )
            .map_err(opus_error)?;
            if let Some(bit_rate) = bit_rate {
                encoder.bitrate_bps = bit_rate;
            }
            EncoderBackend::Single(Box::new(encoder))
        } else {
            EncoderBackend::Multistream(Box::new(surround_encoder(channels, bit_rate)?))
        };
        let pre_skip = u16::try_from(encoder.lookahead())
            .map_err(|_| internal("the Opus encoder delay exceeds a pre-skip"))?;
        let head = OpusHead::vorbis_surround(
            u8::try_from(channels).expect("checked by capability"),
            pre_skip,
            OPUS_SAMPLE_RATE,
        )?;
        Ok(Box::new(NativeOpusEncoder {
            encoder,
            config: EncoderConfig {
                codec: Codec::Opus,
                timescale: OPUS_SAMPLE_RATE,
                decoder_config: head.to_dops(),
            },
            format: AudioEncoderFormat {
                sample_rate: OPUS_SAMPLE_RATE,
                channels,
            },
            pending: Vec::new(),
            packet: vec![0; opus_pure::MAX_PACKET_BYTES * usize::from(channels)],
            pre_skip: u32::from(pre_skip),
            input_frames: 0,
            encoded_frames: 0,
            limits: *limits,
            finished: false,
        }))
    }
}

/// Builds a mapping family 1 encoder for 3 to 8 channels and shares
/// `bit_rate` (or the default for the layout) across its streams.
fn surround_encoder(channels: u16, bit_rate: Option<i32>) -> Result<opus_pure::OpusMSEncoder> {
    let mut encoder = opus_pure::OpusMSEncoder::new(
        OPUS_SAMPLE_RATE as i32,
        usize::from(channels),
        1,
        opus_pure::Application::Audio,
    )
    .map_err(opus_error)?;
    let layout = encoder.layout().clone();
    let lfe = lfe_stream(&layout);
    let bit_rate = bit_rate.unwrap_or_else(|| {
        let full_range = i32::from(channels) - i32::from(lfe.is_some());
        full_range * SURROUND_CHANNEL_BIT_RATE as i32
            + i32::from(lfe.is_some()) * SURROUND_LFE_BIT_RATE as i32
    });
    // The total is kept for reporting; the per-stream rates set below are
    // what the streams code to.
    encoder.set_bitrate(bit_rate);
    let rates = surround_stream_bit_rates(&layout, lfe, bit_rate);
    for (index, (stream, rate)) in encoder.streams_mut().iter_mut().zip(rates).enumerate() {
        stream.bitrate_bps = rate;
        if Some(index) == lfe {
            // An LFE channel carries nothing above 120 Hz.
            stream.max_bandwidth = opus_pure::Bandwidth::Narrowband;
        }
    }
    Ok(encoder)
}

/// The stream carrying the LFE channel: in the Vorbis orders of 5.1 and up,
/// the last channel is the LFE and the last stream is its mono stream.
fn lfe_stream(layout: &opus_pure::ChannelLayout) -> Option<usize> {
    (layout.nb_channels >= 6).then(|| layout.nb_streams - 1)
}

/// Each stream's bit rate out of `total`, as libopus's
/// `surround_rate_allocation` shares it for 20 ms frames: every channel gets
/// a fixed offset, every stream a share that shrinks with the bit rate, and
/// what is left is split 2 : 1 : 1/8 between coupled, mono and LFE streams.
fn surround_stream_bit_rates(
    layout: &opus_pure::ChannelLayout,
    lfe: Option<usize>,
    total: i32,
) -> Vec<i32> {
    const FRAMES_PER_SECOND: i32 = (OPUS_SAMPLE_RATE as usize / ENCODER_FRAME_SAMPLES) as i32;
    const COUPLED_RATIO: i64 = 512;
    const LFE_RATIO: i64 = 32;
    let lfe_count = i32::from(lfe.is_some());
    let coupled = layout.nb_coupled_streams as i32;
    let uncoupled = layout.nb_streams as i32 - coupled - lfe_count;
    let normal = 2 * coupled + uncoupled;
    let channel_offset = 40 * FRAMES_PER_SECOND.max(50);
    let lfe_offset = (total / 20).min(3_000) + 15 * FRAMES_PER_SECOND.max(50);
    let stream_offset =
        ((total - channel_offset * normal - lfe_offset * lfe_count) / normal / 2).clamp(0, 20_000);
    let units = (i64::from(uncoupled) << 8)
        + COUPLED_RATIO * i64::from(coupled)
        + LFE_RATIO * i64::from(lfe_count);
    let channel_rate =
        (256 * i64::from(
            total
                - lfe_offset * lfe_count
                - stream_offset * (coupled + uncoupled)
                - channel_offset * normal,
        ) / units) as i32;
    (0..layout.nb_streams)
        .map(|stream| {
            let rate = if stream < layout.nb_coupled_streams {
                2 * channel_offset
                    + (stream_offset + ((i64::from(channel_rate) * COUPLED_RATIO) >> 8) as i32)
                        .max(0)
            } else if Some(stream) == lfe {
                (lfe_offset + ((i64::from(channel_rate) * LFE_RATIO) >> 8) as i32).max(0)
            } else {
                channel_offset + (stream_offset + channel_rate).max(0)
            };
            // Every stream codes at least the lowest rate Opus takes.
            rate.max(*ENCODER_BIT_RATES.start() as i32 / 3)
        })
        .collect()
}

enum EncoderBackend {
    /// Mapping family 0: one mono or stereo stream.
    Single(Box<opus_pure::OpusEncoder>),
    /// Mapping family 1: a surround multistream.
    Multistream(Box<opus_pure::OpusMSEncoder>),
}

impl EncoderBackend {
    fn lookahead(&self) -> usize {
        match self {
            Self::Single(encoder) => encoder.lookahead(),
            // Every stream runs the same mode and frame size, so each delays
            // its input by the same amount.
            Self::Multistream(encoder) => encoder.streams()[0].lookahead(),
        }
    }

    fn encode(&mut self, input: &[f32], frame: usize, out: &mut [u8]) -> opus_pure::Result<usize> {
        match self {
            // A single stream reads the buffer's length as its byte budget,
            // so it gets exactly one packet's worth.
            Self::Single(encoder) => {
                encoder.encode(input, frame, &mut out[..opus_pure::MAX_PACKET_BYTES])
            }
            Self::Multistream(encoder) => encoder.encode(input, frame, out),
        }
    }
}

struct NativeOpusEncoder {
    encoder: EncoderBackend,
    config: EncoderConfig,
    format: AudioEncoderFormat,
    /// Interleaved input not yet coded because it does not fill a frame.
    pending: Vec<f32>,
    packet: Vec<u8>,
    pre_skip: u32,
    input_frames: u64,
    encoded_frames: u64,
    limits: Limits,
    finished: bool,
}

impl NativeOpusEncoder {
    fn frame_values(&self) -> usize {
        ENCODER_FRAME_SAMPLES * usize::from(self.format.channels)
    }

    /// Codes every whole frame in `pending`.
    fn encode_pending(&mut self, out: &mut Vec<EncodedSample>) -> Result<()> {
        let frame_values = self.frame_values();
        let whole = self.pending.len() / frame_values * frame_values;
        for start in (0..whole).step_by(frame_values) {
            let length = self
                .encoder
                .encode(
                    &self.pending[start..start + frame_values],
                    ENCODER_FRAME_SAMPLES,
                    &mut self.packet,
                )
                .map_err(|error| codec(format!("the Opus encoder failed: {error}")))?;
            let dts = i64::try_from(self.encoded_frames)
                .map_err(|_| Error::new(ErrorKind::ResourceLimit, "Opus timestamp overflow"))?;
            out.push(EncodedSample {
                data: self.packet[..length].to_vec(),
                dts,
                pts: dts,
                duration: ENCODER_FRAME_SAMPLES as u32,
                is_sync: true,
                dependency: SampleDependency::INDEPENDENT,
            });
            self.encoded_frames += ENCODER_FRAME_SAMPLES as u64;
        }
        self.pending.drain(..whole);
        Ok(())
    }
}

impl AudioEncoder for NativeOpusEncoder {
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
                    "the Opus encoder has already finished",
                ));
            }
            if buffer.sample_rate != self.format.sample_rate
                || buffer.channels != self.format.channels
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "audio buffer format does not match the Opus encoder",
                ));
            }
            let pending_bytes = (self.pending.len() + buffer.samples.len()) as u64
                * std::mem::size_of::<f32>() as u64;
            if pending_bytes > self.limits.max_allocation_bytes {
                return Err(Error::new(
                    ErrorKind::ResourceLimit,
                    "pending Opus input exceeds the allocation limit",
                ));
            }
            self.input_frames += buffer.range.len();
            self.pending.extend_from_slice(&buffer.samples);
            let mut samples = Vec::new();
            self.encode_pending(&mut samples)?;
            Ok(samples)
        })
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, AudioDrain> {
        Box::pin(async move {
            if self.finished {
                return Ok(AudioDrain::default());
            }
            self.finished = true;
            // The encoder holds its delay's worth of input back, so silence
            // is coded after the input until the emitted frames cover the
            // pre-skip and every input frame.
            let needed = self.input_frames + u64::from(self.pre_skip);
            let frame = ENCODER_FRAME_SAMPLES as u64;
            let total_frames = needed.div_ceil(frame).max(1) * frame;
            let silence = (total_frames - self.encoded_frames) as usize
                * usize::from(self.format.channels)
                - self.pending.len();
            self.pending.resize(self.pending.len() + silence, 0.0);
            let mut samples = Vec::new();
            self.encode_pending(&mut samples)?;
            let padding = u32::try_from(self.encoded_frames - needed)
                .map_err(|_| internal("Opus padding exceeds u32"))?;
            Ok(AudioDrain {
                samples,
                gapless: AudioGapless {
                    priming: self.pre_skip,
                    padding,
                },
            })
        })
    }
}

fn malformed_packet(error: opus_pure::Error) -> Error {
    codec(format!("malformed Opus packet: {error}"))
}

fn opus_error(error: opus_pure::Error) -> Error {
    codec(format!("Opus: {error}"))
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

fn internal(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Internal, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surround_headers_declare_the_layout_the_encoder_codes() {
        for channels in 1..=8_u8 {
            let head = OpusHead::vorbis_surround(channels, 312, OPUS_SAMPLE_RATE).unwrap();
            let layout = opus_pure::ChannelLayout::surround(
                usize::from(channels),
                head.channel_mapping_family,
            )
            .unwrap();
            assert_eq!(head.channel_mapping_family, u8::from(channels > 2));
            assert_eq!(usize::from(head.stream_count), layout.nb_streams);
            assert_eq!(usize::from(head.coupled_count), layout.nb_coupled_streams);
            assert_eq!(head.channel_mapping, layout.mapping);
            assert_eq!(OpusHead::from_dops(&head.to_dops()).unwrap(), head);
        }
        assert_eq!(
            OpusHead::vorbis_surround(9, 312, OPUS_SAMPLE_RATE)
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
    }

    #[test]
    fn surround_bit_rates_favor_coupled_streams_and_starve_the_lfe() {
        for (channels, total) in [(6, 168_000), (6, 384_000), (8, 232_000), (3, 96_000)] {
            let layout = opus_pure::ChannelLayout::surround(channels, 1).unwrap();
            let lfe = lfe_stream(&layout);
            let rates = surround_stream_bit_rates(&layout, lfe, total);
            let sum: i32 = rates.iter().sum();
            assert!(
                (sum - total).abs() <= layout.nb_streams as i32,
                "{channels} channels at {total}: {rates:?} adds up to {sum}"
            );
            let coupled = &rates[..layout.nb_coupled_streams];
            let mono: Vec<_> = (layout.nb_coupled_streams..layout.nb_streams)
                .filter(|&stream| Some(stream) != lfe)
                .map(|stream| rates[stream])
                .collect();
            assert!(coupled.iter().all(|&rate| mono.iter().all(|&m| rate > m)));
            if let Some(lfe) = lfe {
                assert!(mono.iter().all(|&m| m > rates[lfe]), "{rates:?}");
            }
        }
        // A total too small to share still leaves every stream a rate Opus
        // codes at.
        let layout = opus_pure::ChannelLayout::surround(8, 1).unwrap();
        let rates = surround_stream_bit_rates(&layout, lfe_stream(&layout), 6_000);
        assert!(rates.iter().all(|&rate| rate >= 2_000), "{rates:?}");
    }

    #[test]
    fn only_5_1_and_up_have_an_lfe() {
        for channels in 3..=8 {
            let layout = opus_pure::ChannelLayout::surround(channels, 1).unwrap();
            assert_eq!(lfe_stream(&layout).is_some(), channels >= 6);
        }
    }
}
