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

use std::mem::ManuallyDrop;
use std::ptr;
use std::sync::OnceLock;

use windows::Win32::Media::MediaFoundation::{
    IMFActivate, IMFMediaType, IMFSample, IMFTransform, MF_E_NOTACCEPTING,
    MF_E_TRANSFORM_NEED_MORE_INPUT, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE,
    MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_CHANNEL_MASK, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_VERSION,
    MFAudioFormat_Dolby_AC3, MFAudioFormat_PCM, MFCreateMediaType, MFCreateMemoryBuffer,
    MFCreateSample, MFMediaType_Audio, MFStartup, MFT_CATEGORY_AUDIO_ENCODER,
    MFT_ENUM_FLAG_SORTANDFILTER, MFT_ENUM_FLAG_SYNCMFT, MFT_MESSAGE_COMMAND_DRAIN,
    MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, MFT_MESSAGE_NOTIFY_END_OF_STREAM,
    MFT_MESSAGE_NOTIFY_END_STREAMING, MFT_MESSAGE_NOTIFY_START_OF_STREAM, MFT_OUTPUT_DATA_BUFFER,
    MFT_REGISTER_TYPE_INFO, MFTEnumEx,
};
use windows::Win32::System::Com::{CoIncrementMTAUsage, CoTaskMemFree};

use zvidlib_ac3_decoder::SoftwareAc3Decoder;
use zvidlib_container::{AC3_CODEC_DELAY, Ac3Config};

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

/// Starts Media Foundation once for the process and keeps a multithreaded
/// apartment alive for it, as the AAC encoder's backend does.
fn ensure_media_foundation() -> Result<()> {
    static STARTED: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    STARTED
        .get_or_init(|| unsafe {
            CoIncrementMTAUsage().map_err(|error| format!("could not initialize COM: {error}"))?;
            MFStartup(MF_VERSION, 0)
                .map_err(|error| format!("could not initialize Media Foundation: {error}"))
        })
        .clone()
        .map_err(|message| Error::new(ErrorKind::Unsupported, message))
}

/// Finds and configures the AC-3 encoder MFT for `configuration`, returning
/// it with the output buffer size each sync frame needs.
fn open_transform(
    configuration: &AudioEncoderConfig,
    bit_rate: u32,
) -> Result<(IMFTransform, u32)> {
    let mask = channel_mask(configuration.channels)
        .ok_or_else(|| unsupported("the AC-3 encoder MFT takes one to six channels"))?;
    ensure_media_foundation()?;
    let transform = find_transform()?;
    let input = pcm_type(configuration, mask)?;
    let output = ac3_type(configuration, mask, bit_rate / 8)?;
    unsafe {
        transform.SetOutputType(0, &output, 0).map_err(|error| {
            windows_error("the AC-3 encoder MFT rejected its output type", error)
        })?;
        transform.SetInputType(0, &input, 0).map_err(|error| {
            windows_error("the AC-3 encoder MFT rejected its input type", error)
        })?;
        let info = transform
            .GetOutputStreamInfo(0)
            .map_err(|error| windows_error("the AC-3 encoder MFT has no output stream", error))?;
        // The largest sync frame is 3840 bytes.
        Ok((transform, info.cbSize.max(4096)))
    }
}

fn find_transform() -> Result<IMFTransform> {
    let input = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Audio,
        guidSubtype: MFAudioFormat_PCM,
    };
    let output = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Audio,
        guidSubtype: MFAudioFormat_Dolby_AC3,
    };
    let mut list: *mut Option<IMFActivate> = ptr::null_mut();
    let mut count = 0_u32;
    unsafe {
        MFTEnumEx(
            MFT_CATEGORY_AUDIO_ENCODER,
            MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_SORTANDFILTER,
            Some(&input),
            Some(&output),
            &mut list,
            &mut count,
        )
        .map_err(|error| windows_error("could not enumerate AC-3 encoder MFTs", error))?;
        // Take ownership of every activation object before freeing the array,
        // so each is released whether or not it is the one activated.
        let found = (0..count as usize)
            .filter_map(|index| (*list.add(index)).take())
            .collect::<Vec<_>>();
        CoTaskMemFree(Some(list.cast_const().cast()));
        let activate = found
            .first()
            .ok_or_else(|| unsupported("no Media Foundation AC-3 encoder is installed"))?;
        activate
            .ActivateObject()
            .map_err(|error| windows_error("could not activate the AC-3 encoder MFT", error))
    }
}

fn pcm_type(configuration: &AudioEncoderConfig, mask: u32) -> Result<IMFMediaType> {
    let block_alignment = u32::from(configuration.channels) * 2;
    unsafe {
        let media_type = MFCreateMediaType()
            .map_err(|error| windows_error("could not create a media type", error))?;
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .and_then(|()| media_type.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_PCM))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 16))
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, configuration.sample_rate)
            })
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, u32::from(configuration.channels))
            })
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_CHANNEL_MASK, mask))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_BLOCK_ALIGNMENT, block_alignment))
            .and_then(|()| {
                media_type.SetUINT32(
                    &MF_MT_AUDIO_AVG_BYTES_PER_SECOND,
                    configuration.sample_rate * block_alignment,
                )
            })
            .map_err(|error| windows_error("could not describe the PCM input", error))?;
        Ok(media_type)
    }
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
    transform: IMFTransform,
    config: EncoderConfig,
    format: AudioEncoderFormat,
    output_size: u32,
    /// Leading silence fed ahead of the caller's audio to bring the
    /// transform's delay up to [`AC3_CODEC_DELAY`].
    lead: u32,
    /// The delay `finish` reports: the transform's own plus `lead`.
    priming: u32,
    /// Frames emitted while feeding `lead`, returned with the next call.
    pending: Vec<EncodedSample>,
    /// PCM frames handed to the transform, `lead` included.
    input_frames: u64,
    /// PCM frames the emitted sync frames cover.
    encoded_position: u64,
    finished: bool,
}

// The MFT is a free-threaded COM object living in the process's
// multithreaded apartment (see `ensure_media_foundation`), and it is only
// ever called from the thread driving this encoder's futures, one call at a
// time.
unsafe impl Send for Ac3MfEncoder {}

impl Drop for Ac3MfEncoder {
    fn drop(&mut self) {
        unsafe {
            let _ = self
                .transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
        }
    }
}

impl Ac3MfEncoder {
    fn start(configuration: &AudioEncoderConfig, bit_rate: u32, dac3: Vec<u8>) -> Result<Self> {
        let (transform, output_size) = open_transform(configuration, bit_rate)?;
        unsafe {
            transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)
                .and_then(|()| transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0))
                .map_err(|error| windows_error("the AC-3 encoder MFT would not start", error))?;
        }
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
            output_size,
            lead: 0,
            priming: 0,
            pending: Vec::new(),
            input_frames: 0,
            encoded_position: 0,
            finished: false,
        })
    }

    fn submit(&mut self, samples: &[f32], out: &mut Vec<EncodedSample>) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let channels = usize::from(self.format.channels);
        let frames = (samples.len() / channels) as u64;
        let sample = self.pcm_sample(samples, frames)?;
        self.input_frames += frames;
        match unsafe { self.transform.ProcessInput(0, &sample, 0) } {
            Ok(()) => {}
            Err(error) if error.code() == MF_E_NOTACCEPTING => {
                self.drain_output(out)?;
                unsafe { self.transform.ProcessInput(0, &sample, 0) }
                    .map_err(|error| windows_error("the AC-3 encoder MFT refused input", error))?;
            }
            Err(error) => {
                return Err(windows_error("the AC-3 encoder MFT refused input", error));
            }
        }
        self.drain_output(out)
    }

    /// Tells the transform the stream ended and collects what it still
    /// holds.
    fn drain(&mut self, out: &mut Vec<EncodedSample>) -> Result<()> {
        unsafe {
            self.transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0)
                .and_then(|()| self.transform.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0))
                .map_err(|error| windows_error("the AC-3 encoder MFT would not drain", error))?;
        }
        self.drain_output(out)
    }

    fn pcm_sample(&self, samples: &[f32], frames: u64) -> Result<IMFSample> {
        let bytes = u32::try_from(samples.len() * 2)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "audio buffer is too large"))?;
        let rate = i64::from(self.format.sample_rate);
        let hundred_nanoseconds =
            |frames: u64| i64::try_from(frames).unwrap_or(i64::MAX) * 10_000_000 / rate;
        unsafe {
            let buffer = MFCreateMemoryBuffer(bytes)
                .map_err(|error| windows_error("could not allocate a PCM buffer", error))?;
            let mut data = ptr::null_mut();
            buffer
                .Lock(&mut data, None, None)
                .map_err(|error| windows_error("could not lock a PCM buffer", error))?;
            let destination = std::slice::from_raw_parts_mut(data.cast::<i16>(), samples.len());
            for (destination, &sample) in destination.iter_mut().zip(samples) {
                let sample = if sample.is_nan() { 0.0 } else { sample };
                *destination = (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
            }
            buffer
                .Unlock()
                .map_err(|error| windows_error("could not unlock a PCM buffer", error))?;
            buffer
                .SetCurrentLength(bytes)
                .map_err(|error| windows_error("could not size a PCM buffer", error))?;
            let sample = MFCreateSample()
                .map_err(|error| windows_error("could not create a PCM sample", error))?;
            sample
                .AddBuffer(&buffer)
                .and_then(|()| sample.SetSampleTime(hundred_nanoseconds(self.input_frames)))
                .and_then(|()| sample.SetSampleDuration(hundred_nanoseconds(frames)))
                .map_err(|error| windows_error("could not describe a PCM sample", error))?;
            Ok(sample)
        }
    }

    /// Collects every sync frame the MFT has ready, stopping when it asks
    /// for more input.
    fn drain_output(&mut self, out: &mut Vec<EncodedSample>) -> Result<()> {
        loop {
            let packet = unsafe {
                let buffer = MFCreateMemoryBuffer(self.output_size)
                    .map_err(|error| windows_error("could not allocate an AC-3 buffer", error))?;
                let sample = MFCreateSample()
                    .map_err(|error| windows_error("could not create an AC-3 sample", error))?;
                sample
                    .AddBuffer(&buffer)
                    .map_err(|error| windows_error("could not create an AC-3 sample", error))?;
                let mut buffers = [MFT_OUTPUT_DATA_BUFFER {
                    dwStreamID: 0,
                    pSample: ManuallyDrop::new(Some(sample)),
                    dwStatus: 0,
                    pEvents: ManuallyDrop::new(None),
                }];
                let mut status = 0;
                let result = self.transform.ProcessOutput(0, &mut buffers, &mut status);
                let sample = ManuallyDrop::take(&mut buffers[0].pSample);
                drop(ManuallyDrop::take(&mut buffers[0].pEvents));
                match result {
                    Ok(()) => {}
                    Err(error) if error.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(()),
                    Err(error) => {
                        return Err(windows_error(
                            "the AC-3 encoder MFT failed to encode",
                            error,
                        ));
                    }
                }
                let Some(sample) = sample else { continue };
                let buffer = sample
                    .ConvertToContiguousBuffer()
                    .map_err(|error| windows_error("could not read an AC-3 sample", error))?;
                let mut data = ptr::null_mut();
                let mut length = 0;
                buffer
                    .Lock(&mut data, None, Some(&mut length))
                    .map_err(|error| windows_error("could not lock an AC-3 buffer", error))?;
                let packet = std::slice::from_raw_parts(data, length as usize).to_vec();
                buffer
                    .Unlock()
                    .map_err(|error| windows_error("could not unlock an AC-3 buffer", error))?;
                packet
            };
            self.push_frames(&packet, out)?;
        }
    }

    /// Splits an output sample into its sync frames, should the transform
    /// ever return more than one at a time.
    fn push_frames(&mut self, mut packet: &[u8], out: &mut Vec<EncodedSample>) -> Result<()> {
        while !packet.is_empty() {
            let header = zvidlib_ac3_decoder::parse_ac3_frame_header(packet)?;
            let length = header.frame_bytes.min(packet.len());
            let dts = i64::try_from(self.encoded_position)
                .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AC-3 timestamp overflow"))?;
            out.push(EncodedSample {
                data: packet[..length].to_vec(),
                dts,
                pts: dts,
                duration: AC3_FRAME_SAMPLES,
                is_sync: true,
                dependency: SampleDependency::INDEPENDENT,
            });
            self.encoded_position += u64::from(AC3_FRAME_SAMPLES);
            packet = &packet[length..];
        }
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
            let input = self.input_frames - u64::from(self.lead);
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

fn windows_error(context: &str, error: windows::core::Error) -> Error {
    Error::new(ErrorKind::Codec, format!("{context}: {error}"))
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
