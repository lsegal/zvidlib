//! Windows Media Foundation AC-3 backend for [`crate::AudioEncoder`].
//!
//! Encodes through the Dolby Digital encoder MFT that Windows ships, a
//! synchronous transform that takes 16-bit interleaved PCM and returns one
//! AC-3 sync frame (1536 PCM frames) per output sample. The crate's `f32`
//! input is converted to 16-bit on the way in, and the WAVE channel order
//! the crate takes is declared with `MF_MT_AUDIO_CHANNEL_MASK`.
//!
//! Microsoft documents neither the transform's encoder delay nor exactly
//! which `bsid`, `bsmod` and layout its frames declare, so [`create`]
//! measures both: it encodes a short tone burst through a throwaway
//! instance of the transform, reads the `dac3` from the first sync frame,
//! and finds the delay by decoding the burst with zvidlib's own decoder.
//! A delay under [`AC3_CODEC_DELAY`] is padded up to it with leading
//! silence, so every AC-3 track zvidlib writes has the delay Matroska's
//! `CodecDelay` declares; a longer delay, or frames whose layout is not the
//! one the input's channel count names, make the backend refuse, and a
//! `Prefer` factory falls back to the pure-Rust encoder.

use windows::Win32::Media::MediaFoundation::{
    IMFMediaType, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_CHANNEL_MASK,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE,
    MFAudioFormat_Dolby_AC3, MFCreateMediaType, MFMediaType_Audio,
};

use zvidlib_ac3_decoder::SoftwareAc3Decoder;
use zvidlib_container::{AC3_CODEC_DELAY, Ac3Config};
use zvidlib_core::media_foundation::{AudioEncoderSpec, AudioEncoderTransform, windows_error};

use crate::{
    AC3_FRAME_SAMPLES, AudioBuffer, AudioDecoder, AudioDrain, AudioEncoder, AudioEncoderConfig,
    AudioEncoderFormat, AudioGapless, CancellationToken, Codec, CodecImplementation, CodecSupport,
    EncodedAudioSample, EncodedSample, EncoderConfig, EncoderFuture, Error, ErrorKind, FrameIndex,
    Limits, Result, SampleDependency, SampleRange,
};

/// The WAVE channel masks for the layouts the crate takes: mono (front
/// center); stereo; L R C; L R C with a back center; L R C with side
/// surrounds; and 5.1 with side surrounds.
fn channel_mask(channels: u16) -> Option<u32> {
    match channels {
        1 => Some(0x4),
        2 => Some(0x3),
        3 => Some(0x7),
        4 => Some(0x107),
        5 => Some(0x607),
        6 => Some(0x60f),
        _ => None,
    }
}

pub fn capability(configuration: &AudioEncoderConfig, bit_rate: u32) -> CodecSupport {
    match open_transform(configuration, bit_rate) {
        Ok(_) => CodecSupport::Supported {
            implementation: CodecImplementation::Hardware,
        },
        Err(_) => CodecSupport::HardwareUnavailable,
    }
}

pub fn create(
    configuration: &AudioEncoderConfig,
    bit_rate: u32,
    limits: &Limits,
) -> Result<Box<dyn AudioEncoder>> {
    let (dac3, delay) = calibrate(configuration, bit_rate, limits)?;
    if delay > AC3_CODEC_DELAY {
        return Err(unsupported(format!(
            "the AC-3 encoder MFT delays its output by {delay} samples, more than the \
             {AC3_CODEC_DELAY} an AC-3 track declares"
        )));
    }
    let mut encoder = Ac3MfEncoder::start(configuration, bit_rate, dac3)?;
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
/// stream's `dac3` box and the transform's delay in samples.
fn calibrate(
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
    let mut encoder = Ac3MfEncoder::start(configuration, bit_rate, Vec::new())?;
    let mut packets = Vec::new();
    encoder.submit(&pcm, &mut packets)?;
    encoder.drain(&mut packets)?;
    let first = packets
        .first()
        .ok_or_else(|| codec("the AC-3 encoder MFT emitted no frames"))?;
    let stream = Ac3Config::from_sync_frame(&first.data)?;
    let layout = crate::software::Layout::for_channels(configuration.channels)
        .ok_or_else(|| unsupported("the AC-3 encoder takes one to six channels"))?;
    if (stream.acmod, stream.lfe) != (layout.acmod, layout.lfe)
        || stream.sample_rate() != configuration.sample_rate
    {
        return Err(unsupported(
            "the AC-3 encoder MFT wrote a different channel layout or sample rate",
        ));
    }
    let mut decoder =
        SoftwareAc3Decoder::new(configuration.channels, configuration.sample_rate, *limits)?;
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
        .ok_or_else(|| codec("the AC-3 encoder MFT's output leads its input"))?;
    Ok((stream.to_dac3(), delay as u32))
}

/// Finds and configures the AC-3 encoder MFT for `configuration`.
fn open_transform(
    configuration: &AudioEncoderConfig,
    bit_rate: u32,
) -> Result<AudioEncoderTransform> {
    AudioEncoderTransform::open(&spec(configuration, bit_rate)?)
}

/// The AC-3 encoder MFT for `configuration`, which must have one to six
/// channels.
fn spec(configuration: &AudioEncoderConfig, bit_rate: u32) -> Result<AudioEncoderSpec<'_>> {
    let mask = channel_mask(configuration.channels)
        .ok_or_else(|| unsupported("the AC-3 encoder MFT takes one to six channels"))?;
    Ok(AudioEncoderSpec {
        subtype: MFAudioFormat_Dolby_AC3,
        name: "AC-3",
        sample_rate: configuration.sample_rate,
        channels: configuration.channels,
        channel_mask: Some(mask),
        output: Box::new(move || ac3_type(configuration, mask, bit_rate / 8)),
        // The largest sync frame is 3840 bytes.
        min_output_size: 4096,
    })
}

fn ac3_type(
    configuration: &AudioEncoderConfig,
    mask: u32,
    bytes_per_second: u32,
) -> Result<IMFMediaType> {
    unsafe {
        let media_type = MFCreateMediaType()
            .map_err(|error| windows_error("could not create a media type", error))?;
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .and_then(|()| media_type.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_Dolby_AC3))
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
            .map_err(|error| windows_error("could not describe the AC-3 output", error))?;
        Ok(media_type)
    }
}

pub struct Ac3MfEncoder {
    transform: AudioEncoderTransform,
    config: EncoderConfig,
    format: AudioEncoderFormat,
    /// Leading silence fed ahead of the caller's audio to bring the
    /// transform's delay up to [`AC3_CODEC_DELAY`].
    lead: u32,
    /// The delay `finish` reports: the transform's own plus `lead`.
    priming: u32,
    /// Frames emitted while feeding `lead`, returned with the next call.
    pending: Vec<EncodedSample>,
    /// PCM frames the emitted sync frames cover.
    encoded_position: u64,
    finished: bool,
}

impl Ac3MfEncoder {
    fn start(configuration: &AudioEncoderConfig, bit_rate: u32, dac3: Vec<u8>) -> Result<Self> {
        let transform = AudioEncoderTransform::start(&spec(configuration, bit_rate)?)?;
        Ok(Self {
            transform,
            config: EncoderConfig {
                codec: Codec::Ac3,
                timescale: configuration.sample_rate,
                decoder_config: dac3,
            },
            format: AudioEncoderFormat {
                sample_rate: configuration.sample_rate,
                channels: configuration.channels,
            },
            lead: 0,
            priming: 0,
            pending: Vec::new(),
            encoded_position: 0,
            finished: false,
        })
    }

    fn submit(&mut self, samples: &[f32], out: &mut Vec<EncodedSample>) -> Result<()> {
        let position = &mut self.encoded_position;
        self.transform
            .submit(samples, &mut |packet| push_frames(position, &packet, out))
    }

    /// Tells the transform the stream ended and collects what it still
    /// holds.
    fn drain(&mut self, out: &mut Vec<EncodedSample>) -> Result<()> {
        let position = &mut self.encoded_position;
        self.transform
            .drain(&mut |packet| push_frames(position, &packet, out))
    }
}

/// Splits an output sample into its sync frames, should the transform ever
/// return more than one at a time, timestamping each from `position`.
fn push_frames(position: &mut u64, mut packet: &[u8], out: &mut Vec<EncodedSample>) -> Result<()> {
    while !packet.is_empty() {
        let header = zvidlib_ac3_decoder::parse_ac3_frame_header(packet)?;
        let length = header.frame_bytes.min(packet.len());
        let dts = i64::try_from(*position)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AC-3 timestamp overflow"))?;
        out.push(EncodedSample {
            data: packet[..length].to_vec(),
            dts,
            pts: dts,
            duration: AC3_FRAME_SAMPLES,
            is_sync: true,
            dependency: SampleDependency::INDEPENDENT,
        });
        *position += u64::from(AC3_FRAME_SAMPLES);
        packet = &packet[length..];
    }
    Ok(())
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
            let padding = self
                .encoded_position
                .checked_sub(presented)
                .ok_or_else(|| {
                    codec(format!(
                        "the AC-3 encoder MFT emitted {} frames, fewer than the {presented} its \
                     delay and input need",
                        self.encoded_position
                    ))
                })?;
            Ok(AudioDrain {
                samples,
                gapless: AudioGapless {
                    priming: self.priming,
                    padding: u32::try_from(padding).map_err(|_| {
                        Error::new(ErrorKind::ResourceLimit, "AC-3 padding exceeds u32")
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
        assert_eq!(channel_mask(1), Some(0x4));
        assert_eq!(channel_mask(6), Some(0x60f));
        assert_eq!(channel_mask(7), None);
    }
}
