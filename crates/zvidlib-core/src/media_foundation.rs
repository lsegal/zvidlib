//! The Media Foundation plumbing the AAC and AC-3 encoders' Windows backends
//! share: process-wide startup, finding an audio encoder MFT, describing
//! 16-bit PCM input, and feeding and draining a synchronous encoder
//! transform.

use std::mem::ManuallyDrop;
use std::ptr;
use std::sync::OnceLock;

use windows::Win32::Media::MediaFoundation::{
    IMFActivate, IMFMediaType, IMFSample, IMFTransform, MF_E_NOTACCEPTING,
    MF_E_TRANSFORM_NEED_MORE_INPUT, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE,
    MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_CHANNEL_MASK, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_VERSION, MFAudioFormat_PCM,
    MFCreateMediaType, MFCreateMemoryBuffer, MFCreateSample, MFMediaType_Audio, MFStartup,
    MFT_CATEGORY_AUDIO_ENCODER, MFT_ENUM_FLAG_SORTANDFILTER, MFT_ENUM_FLAG_SYNCMFT,
    MFT_MESSAGE_COMMAND_DRAIN, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
    MFT_MESSAGE_NOTIFY_END_OF_STREAM, MFT_MESSAGE_NOTIFY_END_STREAMING,
    MFT_MESSAGE_NOTIFY_START_OF_STREAM, MFT_OUTPUT_DATA_BUFFER, MFT_REGISTER_TYPE_INFO, MFTEnumEx,
};
use windows::Win32::System::Com::{CoIncrementMTAUsage, CoTaskMemFree};
use windows::core::GUID;

use crate::{Error, ErrorKind, Result};

/// Starts Media Foundation once for the process and keeps a multithreaded
/// apartment alive for it, so every thread that drives a transform -
/// including one that never initialized COM itself - can create and call it.
/// Both are deliberately never torn down: an encoder is `Send` and may be
/// dropped on any thread, which rules out pairing them with per-thread
/// uninitialize calls, and Media Foundation's startup is reference-counted
/// process state.
pub fn ensure_media_foundation() -> Result<()> {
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

/// A Media Foundation failure, as a codec error that says what was being
/// done.
pub fn windows_error(context: &str, error: windows::core::Error) -> Error {
    Error::new(ErrorKind::Codec, format!("{context}: {error}"))
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

/// Finds and activates the first synchronous audio encoder MFT that turns
/// PCM into `subtype`; `name` names the codec in errors.
fn find_audio_encoder(subtype: GUID, name: &str) -> Result<IMFTransform> {
    let input = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Audio,
        guidSubtype: MFAudioFormat_PCM,
    };
    let output = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Audio,
        guidSubtype: subtype,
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
        .map_err(|error| {
            windows_error(&format!("could not enumerate {name} encoder MFTs"), error)
        })?;
        // Take ownership of every activation object before freeing the array,
        // so each is released whether or not it is the one activated.
        let found = (0..count as usize)
            .filter_map(|index| (*list.add(index)).take())
            .collect::<Vec<_>>();
        CoTaskMemFree(Some(list.cast_const().cast()));
        let activate = found.first().ok_or_else(|| {
            unsupported(format!("no Media Foundation {name} encoder is installed"))
        })?;
        activate.ActivateObject().map_err(|error| {
            windows_error(&format!("could not activate the {name} encoder MFT"), error)
        })
    }
}

/// Describes interleaved 16-bit PCM input, declaring the WAVE
/// `channel_mask` when there is one.
pub fn pcm_media_type(
    sample_rate: u32,
    channels: u16,
    channel_mask: Option<u32>,
) -> Result<IMFMediaType> {
    let block_alignment = u32::from(channels) * 2;
    unsafe {
        let media_type = MFCreateMediaType()
            .map_err(|error| windows_error("could not create a media type", error))?;
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .and_then(|()| media_type.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_PCM))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 16))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, u32::from(channels)))
            .and_then(|()| match channel_mask {
                Some(mask) => media_type.SetUINT32(&MF_MT_AUDIO_CHANNEL_MASK, mask),
                None => Ok(()),
            })
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_BLOCK_ALIGNMENT, block_alignment))
            .and_then(|()| {
                media_type.SetUINT32(
                    &MF_MT_AUDIO_AVG_BYTES_PER_SECOND,
                    sample_rate * block_alignment,
                )
            })
            .map_err(|error| windows_error("could not describe the PCM input", error))?;
        Ok(media_type)
    }
}

/// A synchronous audio encoder MFT, configured and streaming: it takes
/// `f32` samples, converted to 16-bit, and returns the packets it codes.
pub struct AudioEncoderTransform {
    transform: IMFTransform,
    /// The codec's name in errors, such as `AAC`.
    name: &'static str,
    /// The output buffer size each packet needs.
    output_size: u32,
    sample_rate: u32,
    channels: u16,
    /// PCM frames handed to the transform so far.
    input_frames: u64,
    /// Whether [`Self::start`] began streaming, which `drop` ends.
    streaming: bool,
}

// The MFT is a free-threaded COM object living in the process's
// multithreaded apartment (see `ensure_media_foundation`), and it is only
// ever called from the thread driving its encoder's futures, one call at a
// time.
unsafe impl Send for AudioEncoderTransform {}

impl Drop for AudioEncoderTransform {
    fn drop(&mut self) {
        if !self.streaming {
            return;
        }
        unsafe {
            let _ = self
                .transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
        }
    }
}

/// What [`AudioEncoderTransform::open`] configures.
pub struct AudioEncoderSpec<'a> {
    /// The coded format the encoder MFT turns PCM into.
    pub subtype: GUID,
    /// The codec's name in errors, such as `AAC`.
    pub name: &'static str,
    /// The PCM input's rate, channel count and WAVE channel mask, if any.
    pub sample_rate: u32,
    pub channels: u16,
    pub channel_mask: Option<u32>,
    /// Builds the MFT's output type, once Media Foundation is started.
    pub output: Box<dyn Fn() -> Result<IMFMediaType> + 'a>,
    /// The fewest bytes to allocate for each output packet.
    pub min_output_size: u32,
}

impl AudioEncoderTransform {
    /// Finds and configures the encoder MFT `spec` describes, without
    /// starting it.
    pub fn open(spec: &AudioEncoderSpec) -> Result<Self> {
        let name = spec.name;
        ensure_media_foundation()?;
        let transform = find_audio_encoder(spec.subtype, name)?;
        let input = pcm_media_type(spec.sample_rate, spec.channels, spec.channel_mask)?;
        let output = (spec.output)()?;
        let context = |what: &str| format!("the {name} encoder MFT {what}");
        unsafe {
            transform
                .SetOutputType(0, &output, 0)
                .map_err(|error| windows_error(&context("rejected its output type"), error))?;
            transform
                .SetInputType(0, &input, 0)
                .map_err(|error| windows_error(&context("rejected its input type"), error))?;
            let info = transform
                .GetOutputStreamInfo(0)
                .map_err(|error| windows_error(&context("has no output stream"), error))?;
            Ok(Self {
                transform,
                name,
                output_size: info.cbSize.max(spec.min_output_size),
                sample_rate: spec.sample_rate,
                channels: spec.channels,
                input_frames: 0,
                streaming: false,
            })
        }
    }

    /// Finds, configures and starts the encoder MFT `spec` describes.
    pub fn start(spec: &AudioEncoderSpec) -> Result<Self> {
        let mut encoder = Self::open(spec)?;
        unsafe {
            encoder
                .transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)
                .and_then(|()| {
                    encoder
                        .transform
                        .ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0)
                })
                .map_err(|error| {
                    windows_error(
                        &format!("the {} encoder MFT would not start", encoder.name),
                        error,
                    )
                })?;
        }
        encoder.streaming = true;
        Ok(encoder)
    }

    /// PCM frames handed to the transform so far.
    pub fn input_frames(&self) -> u64 {
        self.input_frames
    }

    /// Feeds interleaved `samples` to the transform and passes every packet
    /// it has ready to `packet`.
    pub fn submit(
        &mut self,
        samples: &[f32],
        packet: &mut dyn FnMut(Vec<u8>) -> Result<()>,
    ) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let frames = (samples.len() / usize::from(self.channels)) as u64;
        let sample = self.pcm_sample(samples, frames)?;
        self.input_frames += frames;
        let name = self.name;
        let refused =
            move |error| windows_error(&format!("the {name} encoder MFT refused input"), error);
        match unsafe { self.transform.ProcessInput(0, &sample, 0) } {
            Ok(()) => {}
            Err(error) if error.code() == MF_E_NOTACCEPTING => {
                self.drain_output(packet)?;
                unsafe { self.transform.ProcessInput(0, &sample, 0) }.map_err(refused)?;
            }
            Err(error) => return Err(refused(error)),
        }
        self.drain_output(packet)
    }

    /// Tells the transform the stream ended, which makes it code whatever
    /// it still holds, and passes every packet that yields to `packet`.
    pub fn drain(&mut self, packet: &mut dyn FnMut(Vec<u8>) -> Result<()>) -> Result<()> {
        unsafe {
            self.transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0)
                .and_then(|()| self.transform.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0))
                .map_err(|error| {
                    windows_error(
                        &format!("the {} encoder MFT would not drain", self.name),
                        error,
                    )
                })?;
        }
        self.drain_output(packet)
    }

    fn pcm_sample(&self, samples: &[f32], frames: u64) -> Result<IMFSample> {
        let bytes = u32::try_from(samples.len() * 2)
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "audio buffer is too large"))?;
        let rate = i64::from(self.sample_rate);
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
                // `as` maps NaN to zero.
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

    /// Passes every nonempty packet the MFT has ready to `packet`, stopping
    /// when it asks for more input.
    fn drain_output(&mut self, packet: &mut dyn FnMut(Vec<u8>) -> Result<()>) -> Result<()> {
        loop {
            match self.output()? {
                None => return Ok(()),
                Some(data) if data.is_empty() => {}
                Some(data) => packet(data)?,
            }
        }
    }

    /// One packet from the MFT, empty when it returned no sample, or `None`
    /// when it needs more input.
    fn output(&mut self) -> Result<Option<Vec<u8>>> {
        let name = self.name;
        let context = |what: &str| format!("could not {what} an {name} buffer");
        let sample_error = |what: &str| format!("could not {what} an {name} sample");
        unsafe {
            let buffer = MFCreateMemoryBuffer(self.output_size)
                .map_err(|error| windows_error(&context("allocate"), error))?;
            let sample =
                MFCreateSample().map_err(|error| windows_error(&sample_error("create"), error))?;
            sample
                .AddBuffer(&buffer)
                .map_err(|error| windows_error(&sample_error("create"), error))?;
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
                Err(error) if error.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(None),
                Err(error) => {
                    return Err(windows_error(
                        &format!("the {name} encoder MFT failed to encode"),
                        error,
                    ));
                }
            }
            let Some(sample) = sample else {
                return Ok(Some(Vec::new()));
            };
            let buffer = sample
                .ConvertToContiguousBuffer()
                .map_err(|error| windows_error(&sample_error("read"), error))?;
            let mut data = ptr::null_mut();
            let mut length = 0;
            buffer
                .Lock(&mut data, None, Some(&mut length))
                .map_err(|error| windows_error(&context("lock"), error))?;
            let packet = std::slice::from_raw_parts(data, length as usize).to_vec();
            buffer
                .Unlock()
                .map_err(|error| windows_error(&context("unlock"), error))?;
            Ok(Some(packet))
        }
    }
}
