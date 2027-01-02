//! Windows Media Foundation AC-3 and E-AC-3 backend for
//! [`crate::AudioEncoder`].
//!
//! Encodes through the Dolby Digital and Dolby Digital Plus encoder MFTs
//! that Windows ships, synchronous transforms that take 16-bit interleaved
//! PCM and return sync frames. The crate's `f32` input is converted to
//! 16-bit on the way in, and the WAVE channel order the crate takes is
//! declared with `MF_MT_AUDIO_CHANNEL_MASK`. AC-3 output is one sync frame
//! (1536 PCM frames) per sample; E-AC-3 output is regrouped into packets of
//! 1536 PCM frames, each independent frame followed by its dependent ones,
//! as the pure-Rust encoder emits them.
//!
//! Microsoft documents neither the transforms' encoder delay nor exactly
//! which `bsid`, `bsmod` and layout their frames declare, so [`create`]
//! measures both: it encodes a short tone burst through a throwaway
//! instance of the transform, reads the `dac3` or `dec3` from the first
//! packet, and finds the delay by decoding the burst with zvidlib's own
//! decoder. A delay under [`AC3_CODEC_DELAY`] is padded up to it with
//! leading silence, so every track zvidlib writes has the delay Matroska's
//! `CodecDelay` declares; a longer delay, or frames whose layout is not the
//! one the input's channel count names, make the backend refuse, and a
//! `Prefer` factory falls back to the pure-Rust encoder.

use windows::Win32::Media::MediaFoundation::{
    IMFMediaType, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_CHANNEL_MASK,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE,
    MFAudioFormat_Dolby_AC3, MFAudioFormat_Dolby_DDPlus, MFCreateMediaType, MFMediaType_Audio,
};
use windows::core::GUID;

use zvidlib_ac3_decoder::{SoftwareAc3Decoder, SoftwareEac3Decoder, parse_eac3_frame_header};
use zvidlib_container::{AC3_CODEC_DELAY, Ac3Config, Eac3Config};
use zvidlib_core::media_foundation::{AudioEncoderSpec, AudioEncoderTransform, windows_error};

use crate::{
    AC3_FRAME_SAMPLES, AudioBuffer, AudioDecoder, AudioDrain, AudioEncoder, AudioEncoderConfig,
    AudioEncoderFormat, AudioGapless, CancellationToken, Codec, CodecImplementation, CodecSupport,
    EncodedAudioSample, EncodedSample, EncoderConfig, EncoderFuture, Error, ErrorKind, Format,
    FrameIndex, Limits, Result, SampleDependency, SampleRange,
};

/// The WAVE channel masks for the layouts the crate takes: mono (front
/// center); stereo; L R C; L R C with a back center; L R C with side
/// surrounds; 5.1 with side surrounds; and, for E-AC-3, 7.1 with back and
/// side pairs.
fn channel_mask(format: Format, channels: u16) -> Option<u32> {
    match channels {
        1 => Some(0x4),
        2 => Some(0x3),
        3 => Some(0x7),
        4 => Some(0x107),
        5 => Some(0x607),
        6 => Some(0x60f),
        8 if format == Format::Eac3 => Some(0x63f),
        _ => None,
    }
}

fn subtype(format: Format) -> GUID {
    match format {
        Format::Ac3 => MFAudioFormat_Dolby_AC3,
        Format::Eac3 => MFAudioFormat_Dolby_DDPlus,
    }
}

pub(crate) fn capability(
    format: Format,
    configuration: &AudioEncoderConfig,
    bit_rate: u32,
) -> CodecSupport {
    match open_transform(format, configuration, bit_rate) {
        Ok(_) => CodecSupport::Supported {
            implementation: CodecImplementation::Hardware,
        },
        Err(_) => CodecSupport::HardwareUnavailable,
    }
}

pub(crate) fn create(
    format: Format,
    configuration: &AudioEncoderConfig,
    bit_rate: u32,
    limits: &Limits,
) -> Result<Box<dyn AudioEncoder>> {
    let (decoder_config, delay) = calibrate(format, configuration, bit_rate, limits)?;
    let name = format.name();
    if delay > AC3_CODEC_DELAY {
        return Err(unsupported(format!(
            "the {name} encoder MFT delays its output by {delay} samples, more than the \
             {AC3_CODEC_DELAY} an {name} track declares"
        )));
    }
    let mut encoder = Ac3MfEncoder::start(format, configuration, bit_rate, decoder_config)?;
    encoder.lead = AC3_CODEC_DELAY.saturating_sub(delay);
    encoder.priming = delay + encoder.lead;
    if encoder.lead > 0 {
        let silence = vec![0.0; encoder.lead as usize * usize::from(configuration.channels)];
        let mut ignored = Vec::new();
        encoder.submit(&silence, &mut ignored)?;
        encoder.pending.extend(ignored);
    }
    Ok(Box::new(encoder))
}

/// Encodes a tone burst through a throwaway transform and returns the
/// stream's `dac3` or `dec3` box and the transform's delay in samples.
fn calibrate(
    format: Format,
    configuration: &AudioEncoderConfig,
    bit_rate: u32,
    limits: &Limits,
) -> Result<(Vec<u8>, u32)> {
    const BURST_AT: usize = 3_000;
    const BURST: usize = 64;
    let channels = usize::from(configuration.channels);
    let frames = 4 * AC3_FRAME_SAMPLES as usize;
    let mut pcm = vec![0.0_f32; frames * channels];
    for i in 0..BURST {
        let envelope = (std::f32::consts::PI * i as f32 / BURST as f32).sin();
        let tone = (std::f32::consts::TAU * i as f32 / 16.0).sin();
        pcm[(BURST_AT + i) * channels] = 0.8 * envelope * tone;
    }
    let name = format.name();
    let mut encoder = Ac3MfEncoder::start(format, configuration, bit_rate, Vec::new())?;
    let mut packets = Vec::new();
    encoder.submit(&pcm, &mut packets)?;
    encoder.drain(&mut packets)?;
    let first = packets
        .first()
        .ok_or_else(|| codec(format!("the {name} encoder MFT emitted no frames")))?;
    let different = || {
        unsupported(format!(
            "the {name} encoder MFT wrote a different channel layout or sample rate"
        ))
    };
    let decoder_config = match format {
        Format::Ac3 => {
            let stream = Ac3Config::from_sync_frame(&first.data)?;
            let layout = crate::software::Layout::for_channels(configuration.channels)
                .ok_or_else(|| unsupported("the AC-3 encoder takes one to six channels"))?;
            if (stream.acmod, stream.lfe) != (layout.acmod, layout.lfe)
                || stream.sample_rate() != configuration.sample_rate
            {
                return Err(different());
            }
            stream.to_dac3()
        }
        Format::Eac3 => {
            let stream = Eac3Config::from_frames(&first.data)?;
            let plan =
                crate::software::eac3_substreams(configuration.channels).ok_or_else(|| {
                    unsupported("the E-AC-3 encoder takes one to six channels, or eight")
                })?;
            let main = &plan.substreams[0].0;
            let substream = stream.substreams[0];
            // The layouts must agree where zvidlib's decoders put channels:
            // the main substream's coding mode and the channels in all.
            if (substream.acmod, substream.lfe) != (main.acmod, main.lfe)
                || stream.channels() != configuration.channels
                || stream.sample_rate() != configuration.sample_rate
            {
                return Err(different());
            }
            stream.to_dec3()
        }
    };
    let mut decoder: Box<dyn AudioDecoder> = match format {
        Format::Ac3 => Box::new(SoftwareAc3Decoder::new(
            configuration.channels,
            configuration.sample_rate,
            *limits,
        )?),
        Format::Eac3 => Box::new(SoftwareEac3Decoder::new(
            configuration.channels,
            configuration.sample_rate,
            *limits,
        )?),
    };
    let mut decoded = Vec::new();
    for (index, packet) in packets.iter().enumerate() {
        let start = index as u64 * u64::from(AC3_FRAME_SAMPLES);
        let sample = EncodedAudioSample {
            decoded_range: SampleRange::new(start, start + u64::from(AC3_FRAME_SAMPLES))?,
            data: packet.data.clone(),
        };
        let buffer = decoder.decode(&sample, &CancellationToken::new())?;
        decoded.extend(buffer.samples.into_iter().step_by(channels));
    }
    // The burst's peak, compared with where it was put, is the delay.
    let peak = |signal: &[f32]| {
        signal
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map_or(0, |(index, _)| index)
    };
    let input: Vec<f32> = pcm.iter().copied().step_by(channels).collect();
    let delay = peak(&decoded)
        .checked_sub(peak(&input))
        .ok_or_else(|| codec(format!("the {name} encoder MFT's output leads its input")))?;
    Ok((decoder_config, delay as u32))
}

/// Finds and configures the encoder MFT for `configuration`.
fn open_transform(
    format: Format,
    configuration: &AudioEncoderConfig,
    bit_rate: u32,
) -> Result<AudioEncoderTransform> {
    AudioEncoderTransform::open(&spec(format, configuration, bit_rate)?)
}

/// The encoder MFT for `configuration`, which must have a layout the format
/// takes.
fn spec(
    format: Format,
    configuration: &AudioEncoderConfig,
    bit_rate: u32,
) -> Result<AudioEncoderSpec<'_>> {
    let mask = channel_mask(format, configuration.channels).ok_or_else(|| {
        unsupported(format!(
            "the {} encoder MFT takes no {}-channel layout",
            format.name(),
            configuration.channels
        ))
    })?;
    Ok(AudioEncoderSpec {
        subtype: subtype(format),
        name: format.name(),
        sample_rate: configuration.sample_rate,
        channels: configuration.channels,
        channel_mask: Some(mask),
        output: Box::new(move || output_type(format, configuration, mask, bit_rate / 8)),
        // The largest AC-3 sync frame is 3840 bytes; an E-AC-3 output
        // sample can hold 1536 samples of two substreams at 6144 kb/s.
        min_output_size: match format {
            Format::Ac3 => 4096,
            Format::Eac3 => 32_768,
        },
    })
}

fn output_type(
    format: Format,
    configuration: &AudioEncoderConfig,
    mask: u32,
    bytes_per_second: u32,
) -> Result<IMFMediaType> {
    unsafe {
        let media_type = MFCreateMediaType()
            .map_err(|error| windows_error("could not create a media type", error))?;
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .and_then(|()| media_type.SetGUID(&MF_MT_SUBTYPE, &subtype(format)))
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, configuration.sample_rate)
            })
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, u32::from(configuration.channels))
            })
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_CHANNEL_MASK, mask))
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, bytes_per_second)
            })
            .map_err(|error| windows_error("could not describe the Dolby output", error))?;
        Ok(media_type)
    }
}

pub struct Ac3MfEncoder {
    transform: AudioEncoderTransform,
    config: EncoderConfig,
    format: AudioEncoderFormat,
    /// Splits the transform's output into packets.
    packetizer: Packetizer,
    /// Leading silence fed ahead of the caller's audio to bring the
    /// transform's delay up to [`AC3_CODEC_DELAY`].
    lead: u32,
    /// The delay `finish` reports: the transform's own plus `lead`.
    priming: u32,
    /// Frames emitted while feeding `lead`, returned with the next call.
    pending: Vec<EncodedSample>,
    finished: bool,
}

impl Ac3MfEncoder {
    fn start(
        format: Format,
        configuration: &AudioEncoderConfig,
        bit_rate: u32,
        decoder_config: Vec<u8>,
    ) -> Result<Self> {
        let transform = AudioEncoderTransform::start(&spec(format, configuration, bit_rate)?)?;
        Ok(Self {
            transform,
            config: EncoderConfig {
                codec: match format {
                    Format::Ac3 => Codec::Ac3,
                    Format::Eac3 => Codec::Eac3,
                },
                timescale: configuration.sample_rate,
                decoder_config,
            },
            format: AudioEncoderFormat {
                sample_rate: configuration.sample_rate,
                channels: configuration.channels,
            },
            packetizer: Packetizer::new(format),
            lead: 0,
            priming: 0,
            pending: Vec::new(),
            finished: false,
        })
    }

    fn submit(&mut self, samples: &[f32], out: &mut Vec<EncodedSample>) -> Result<()> {
        let packetizer = &mut self.packetizer;
        self.transform
            .submit(samples, &mut |data| packetizer.push(&data, out))
    }

    /// Tells the transform the stream ended and collects what it still
    /// holds.
    fn drain(&mut self, out: &mut Vec<EncodedSample>) -> Result<()> {
        let packetizer = &mut self.packetizer;
        self.transform
            .drain(&mut |data| packetizer.push(&data, out))?;
        self.packetizer.flush(out)
    }
}

/// Splits the transform's output into packets of 1536 PCM frames, should
/// it return more or less than one at a time: one AC-3 sync frame each, or
/// E-AC-3 frames whose main independent substream covers 1536 samples, each
/// with the dependent frames after it. Timestamps each from `position`.
struct Packetizer {
    format: Format,
    /// PCM frames the emitted packets cover.
    position: u64,
    /// An E-AC-3 packet's frames so far, and the samples they cover.
    partial: Vec<u8>,
    partial_samples: u32,
}

impl Packetizer {
    fn new(format: Format) -> Self {
        Self {
            format,
            position: 0,
            partial: Vec::new(),
            partial_samples: 0,
        }
    }

    fn push(&mut self, mut data: &[u8], out: &mut Vec<EncodedSample>) -> Result<()> {
        while !data.is_empty() {
            let length = match self.format {
                Format::Ac3 => {
                    let header = zvidlib_ac3_decoder::parse_ac3_frame_header(data)?;
                    let length = header.frame_bytes.min(data.len());
                    self.emit(data[..length].to_vec(), out)?;
                    length
                }
                Format::Eac3 => {
                    let header = parse_eac3_frame_header(data)?;
                    let length = header.frame_bytes.min(data.len());
                    if !header.is_dependent() && header.substream_id == 0 {
                        // The next program's frame: the packet so far, with
                        // its dependent frames, is complete once it covers
                        // 1536 samples.
                        if self.partial_samples >= AC3_FRAME_SAMPLES {
                            self.flush(out)?;
                        }
                        self.partial_samples += header.samples();
                    }
                    self.partial.extend_from_slice(&data[..length]);
                    length
                }
            };
            data = &data[length..];
        }
        Ok(())
    }

    /// Emits an E-AC-3 packet still being gathered.
    fn flush(&mut self, out: &mut Vec<EncodedSample>) -> Result<()> {
        if self.partial.is_empty() {
            return Ok(());
        }
        self.partial_samples = 0;
        let data = std::mem::take(&mut self.partial);
        self.emit(data, out)
    }

    fn emit(&mut self, data: Vec<u8>, out: &mut Vec<EncodedSample>) -> Result<()> {
        let dts = i64::try_from(self.position).map_err(|_| {
            Error::new(
                ErrorKind::ResourceLimit,
                format!("{} timestamp overflow", self.format.name()),
            )
        })?;
        out.push(EncodedSample {
            data,
            dts,
            pts: dts,
            duration: AC3_FRAME_SAMPLES,
            is_sync: true,
            dependency: SampleDependency::INDEPENDENT,
        });
        self.position += u64::from(AC3_FRAME_SAMPLES);
        Ok(())
    }
}

impl AudioEncoder for Ac3MfEncoder {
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
                    format!(
                        "the {} encoder has already finished",
                        self.packetizer.format.name()
                    ),
                ));
            }
            if buffer.sample_rate != self.format.sample_rate
                || buffer.channels != self.format.channels
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "audio buffer format does not match the {} encoder",
                        self.packetizer.format.name()
                    ),
                ));
            }
            let mut samples = std::mem::take(&mut self.pending);
            self.submit(&buffer.samples, &mut samples)?;
            Ok(samples)
        })
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, AudioDrain> {
        Box::pin(async move {
            if self.finished {
                return Ok(AudioDrain::default());
            }
            self.finished = true;
            let mut samples = std::mem::take(&mut self.pending);
            self.drain(&mut samples)?;
            let input = self.transform.input_frames() - u64::from(self.lead);
            let presented = input + u64::from(self.priming);
            let name = self.packetizer.format.name();
            let padding = self
                .packetizer
                .position
                .checked_sub(presented)
                .ok_or_else(|| {
                    codec(format!(
                        "the {name} encoder MFT emitted {} frames, fewer than the {presented} its \
                     delay and input need",
                        self.packetizer.position
                    ))
                })?;
            Ok(AudioDrain {
                samples,
                gapless: AudioGapless {
                    priming: self.priming,
                    padding: u32::try_from(padding).map_err(|_| {
                        Error::new(
                            ErrorKind::ResourceLimit,
                            format!("{name} padding exceeds u32"),
                        )
                    })?,
                },
            })
        })
    }
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_masks_follow_the_wave_order_the_crate_takes() {
        assert_eq!(channel_mask(Format::Ac3, 1), Some(0x4));
        assert_eq!(channel_mask(Format::Ac3, 6), Some(0x60f));
        assert_eq!(channel_mask(Format::Ac3, 7), None);
        assert_eq!(channel_mask(Format::Ac3, 8), None);
        assert_eq!(channel_mask(Format::Eac3, 8), Some(0x63f));
        assert_eq!(channel_mask(Format::Eac3, 7), None);
    }
}
