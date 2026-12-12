//! Windows Media Foundation backend for [`super::NativeAc3Decoder`].
//!
//! Decodes through Microsoft's Dolby Digital (Plus) decoder MFT, a
//! synchronous transform that takes AC-3 (`MFAudioFormat_Dolby_AC3`) or E-AC-3
//! (`MFAudioFormat_Dolby_DDPlus`) syncframes and returns interleaved integer
//! PCM in WAVE channel order, which is converted to `f32`. Windows editions
//! without the decoder, such as the N editions without the Media Feature
//! Pack, have no such MFT, and Windows Server's only passes the stream through
//! as S/PDIF; there [`Decoder::new`] reports [`ErrorKind::Unsupported`].

use std::mem::ManuallyDrop;
use std::ptr;

use windows::Win32::Media::MediaFoundation::{
    CLSID_MSDDPlusDecMFT, IMFActivate, IMFMediaType, IMFSample, IMFTransform,
    MF_E_TRANSFORM_NEED_MORE_INPUT, MF_E_TRANSFORM_STREAM_CHANGE, MF_MT_ALL_SAMPLES_INDEPENDENT,
    MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_BLOCK_ALIGNMENT,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE,
    MFAudioFormat_Dolby_AC3, MFAudioFormat_Dolby_AC3_SPDIF, MFAudioFormat_Dolby_DDPlus,
    MFAudioFormat_Float, MFAudioFormat_PCM, MFCreateMediaType, MFCreateMemoryBuffer,
    MFCreateSample, MFMediaType_Audio, MFT_CATEGORY_AUDIO_DECODER, MFT_ENUM_FLAG_LOCALMFT,
    MFT_ENUM_FLAG_SORTANDFILTER, MFT_ENUM_FLAG_SYNCMFT, MFT_MESSAGE_COMMAND_FLUSH,
    MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, MFT_MESSAGE_NOTIFY_END_STREAMING,
    MFT_MESSAGE_NOTIFY_START_OF_STREAM, MFT_OUTPUT_DATA_BUFFER, MFT_REGISTER_TYPE_INFO, MFTEnumEx,
};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, CoTaskMemFree};
use windows::core::GUID;

use crate::aac_encoder::windows_mf::{ensure_media_foundation, windows_error};
use crate::{Error, ErrorKind, Result};

/// The output buffer to offer when the MFT names no size: an E-AC-3 access
/// unit of 1536 frames of 7.1 `f32` is 48 KiB, and this leaves room for
/// twice that.
const MIN_OUTPUT_BYTES: u32 = 98_304;

/// The Dolby decoder MFT, fed one access unit at a time.
struct Mft {
    transform: IMFTransform,
    output_size: u32,
    sample_rate: u32,
    output_format: PcmFormat,
}

/// The PCM sample format of the MFT's output, converted to `f32` as it is
/// read. Microsoft's Dolby decoder offers only integer PCM.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PcmFormat {
    Float,
    Int16,
    Int24,
    Int32,
}

impl PcmFormat {
    fn bytes(self) -> usize {
        match self {
            Self::Int16 => 2,
            Self::Int24 => 3,
            Self::Float | Self::Int32 => 4,
        }
    }

    /// How much this format is preferred: float, then the most bits.
    fn rank(self) -> u8 {
        match self {
            Self::Float => 3,
            Self::Int32 => 2,
            Self::Int24 => 1,
            Self::Int16 => 0,
        }
    }

    /// Appends `bytes`, little-endian samples of this format, to `out` as
    /// `f32` scaled to [-1, 1).
    fn append(self, bytes: &[u8], out: &mut Vec<f32>) {
        let samples = bytes.chunks_exact(self.bytes());
        match self {
            Self::Float => out.extend(
                samples.map(|sample| f32::from_le_bytes(sample.try_into().expect("4 bytes"))),
            ),
            Self::Int16 => out.extend(samples.map(|sample| {
                f32::from(i16::from_le_bytes(sample.try_into().expect("2 bytes"))) / 32_768.0
            })),
            Self::Int24 => out.extend(samples.map(|sample| {
                let value = i32::from_le_bytes([0, sample[0], sample[1], sample[2]]) >> 8;
                value as f32 / 8_388_608.0
            })),
            Self::Int32 => out.extend(samples.map(|sample| {
                (f64::from(i32::from_le_bytes(sample.try_into().expect("4 bytes")))
                    / 2_147_483_648.0) as f32
            })),
        }
    }
}

// The MFT is a free-threaded COM object living in the process's multithreaded
// apartment (see `ensure_media_foundation`), and it is only ever called from
// the thread driving this decoder, one call at a time.
unsafe impl Send for Mft {}

impl Drop for Mft {
    fn drop(&mut self) {
        unsafe {
            let _ = self
                .transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
        }
    }
}

/// The backend [`super::NativeAc3Decoder`] drives: each call returns exactly
/// its own access unit's PCM.
pub(super) struct Decoder {
    mft: Mft,
    channels: usize,
    /// Whether the MFT has been seen to hold each unit's PCM back until the
    /// next unit arrives.
    trailing: bool,
    /// The access unit last decoded, whose overlap the next one needs; `None`
    /// when the MFT is fresh or was just reset.
    previous: Option<Vec<u8>>,
    /// The media sample the next unit starts at, which only times the MFT's
    /// input samples.
    position: u64,
}

impl Decoder {
    pub(super) fn new(enhanced: bool, sample_rate: u32, channels: u16) -> Result<Self> {
        Ok(Self {
            mft: Mft::new(enhanced, sample_rate, channels)?,
            channels: usize::from(channels),
            trailing: false,
            previous: None,
            position: 0,
        })
    }

    /// Decodes one access unit of `frames` frames, appending its interleaved
    /// PCM to `out`.
    pub(super) fn decode(&mut self, data: &[u8], frames: usize, out: &mut Vec<f32>) -> Result<()> {
        let start = out.len();
        let position = self.position;
        if self.trailing {
            self.decode_trailing(data, position, out)?;
        } else {
            self.mft.decode(data, position, out)?;
            // An MFT that emits nothing for the first unit it is given is
            // holding that unit's frame back until the next one arrives.
            if out.len() == start && self.previous.is_none() {
                self.trailing = true;
                self.decode_trailing(data, position, out)?;
            }
        }
        let mut previous = self.previous.take().unwrap_or_default();
        previous.clear();
        previous.extend_from_slice(data);
        self.previous = Some(previous);
        self.position = position + frames as u64;
        let decoded = (out.len() - start) / self.channels;
        if decoded != frames {
            return Err(Error::new(
                ErrorKind::Codec,
                format!(
                    "the Dolby decoder MFT produced {decoded} frames for a {frames}-frame unit"
                ),
            ));
        }
        Ok(())
    }

    /// Decodes `data` through an MFT that emits each unit's PCM only once the
    /// next unit arrives.
    ///
    /// A sync frame's PCM depends only on its own unit and the overlap of the
    /// one before it, so this starts the MFT clean, feeds that pair, and
    /// pushes the current frame out by repeating its unit. The repeat's own
    /// PCM is never emitted: the next call starts clean again.
    fn decode_trailing(&mut self, data: &[u8], position: u64, out: &mut Vec<f32>) -> Result<()> {
        self.mft.reset()?;
        let mut discarded = Vec::new();
        if let Some(previous) = &self.previous {
            self.mft.decode(previous, position, &mut discarded)?;
        }
        self.mft.decode(data, position, &mut discarded)?;
        self.mft.decode(data, position, out)
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.previous = None;
        self.mft.reset()
    }
}

impl Mft {
    /// The MFT for an AC-3, or with `enhanced` an E-AC-3, stream of
    /// `channels` channels at `sample_rate`, outputting the same channels.
    fn new(enhanced: bool, sample_rate: u32, channels: u16) -> Result<Self> {
        ensure_media_foundation()?;
        let output_channels = channels;
        let (name, subtype) = if enhanced {
            ("E-AC-3", MFAudioFormat_Dolby_DDPlus)
        } else {
            ("AC-3", MFAudioFormat_Dolby_AC3)
        };
        let transform = find_transform(subtype, name)?;
        let input = input_type(subtype, sample_rate, channels)?;
        unsafe {
            transform.SetInputType(0, &input, 0).map_err(|error| {
                unsupported_error(
                    &format!("the {name} decoder MFT rejected the track's configuration"),
                    error,
                )
            })?;
            let output_format =
                match pcm_output_type(&transform, name, sample_rate, output_channels) {
                    Ok((output, format)) => {
                        transform.SetOutputType(0, &output, 0).map_err(|error| {
                            unsupported_error(
                                &format!("the {name} decoder MFT cannot output PCM"),
                                error,
                            )
                        })?;
                        format
                    }
                    // Some decoders take a complete PCM type they did not
                    // list.
                    Err(error) => set_built_output_type(&transform, sample_rate, output_channels)
                        .ok_or(error)?,
                };
            let info = transform.GetOutputStreamInfo(0).map_err(|error| {
                windows_error(
                    &format!("the {name} decoder MFT has no output stream"),
                    error,
                )
            })?;
            transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)
                .and_then(|()| transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0))
                .map_err(|error| {
                    windows_error(&format!("the {name} decoder MFT would not start"), error)
                })?;
            Ok(Self {
                transform,
                output_size: info.cbSize.max(MIN_OUTPUT_BYTES),
                sample_rate,
                output_format,
            })
        }
    }

    /// Decodes one access unit starting at media sample `position`, appending
    /// whatever interleaved PCM the MFT emits for it to `out`.
    fn decode(&mut self, data: &[u8], position: u64, out: &mut Vec<f32>) -> Result<()> {
        let sample = self.access_unit(data, position)?;
        unsafe { self.transform.ProcessInput(0, &sample, 0) }.map_err(|error| {
            windows_error("the Dolby decoder MFT refused an access unit", error)
        })?;
        self.drain_output(out)
    }

    fn reset(&mut self) -> Result<()> {
        unsafe { self.transform.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0) }
            .map_err(|error| windows_error("the Dolby decoder MFT would not flush", error))
    }

    fn access_unit(&self, data: &[u8], position: u64) -> Result<IMFSample> {
        let bytes = u32::try_from(data.len())
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AC-3 access unit is too large"))?;
        let time = i64::try_from(position).unwrap_or(i64::MAX / 10_000_000) * 10_000_000
            / i64::from(self.sample_rate.max(1));
        unsafe {
            let buffer = MFCreateMemoryBuffer(bytes.max(1))
                .map_err(|error| windows_error("could not allocate an AC-3 buffer", error))?;
            let mut destination = ptr::null_mut();
            buffer
                .Lock(&mut destination, None, None)
                .map_err(|error| windows_error("could not lock an AC-3 buffer", error))?;
            ptr::copy_nonoverlapping(data.as_ptr(), destination, data.len());
            buffer
                .Unlock()
                .map_err(|error| windows_error("could not unlock an AC-3 buffer", error))?;
            buffer
                .SetCurrentLength(bytes)
                .map_err(|error| windows_error("could not size an AC-3 buffer", error))?;
            let sample = MFCreateSample()
                .map_err(|error| windows_error("could not create an AC-3 sample", error))?;
            sample
                .AddBuffer(&buffer)
                .and_then(|()| sample.SetSampleTime(time))
                .map_err(|error| windows_error("could not describe an AC-3 sample", error))?;
            Ok(sample)
        }
    }

    /// Collects every PCM buffer the MFT has ready, stopping when it asks for
    /// more input.
    fn drain_output(&mut self, out: &mut Vec<f32>) -> Result<()> {
        loop {
            unsafe {
                let buffer = MFCreateMemoryBuffer(self.output_size)
                    .map_err(|error| windows_error("could not allocate a PCM buffer", error))?;
                let sample = MFCreateSample()
                    .map_err(|error| windows_error("could not create a PCM sample", error))?;
                sample
                    .AddBuffer(&buffer)
                    .map_err(|error| windows_error("could not create a PCM sample", error))?;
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
                    // The output type is fixed to the track's rate and the
                    // requested channel count, so a stream that wants another
                    // one is not the stream the track described.
                    Err(error) if error.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                        return Err(Error::new(
                            ErrorKind::Codec,
                            "Dolby decoder output format changed unexpectedly",
                        ));
                    }
                    Err(error) => {
                        return Err(Error::new(
                            ErrorKind::Codec,
                            format!("malformed AC-3 access unit: {error}"),
                        ));
                    }
                }
                let Some(sample) = sample else { continue };
                let buffer = sample
                    .ConvertToContiguousBuffer()
                    .map_err(|error| windows_error("could not read a PCM sample", error))?;
                let mut data = ptr::null_mut();
                let mut length = 0;
                buffer
                    .Lock(&mut data, None, Some(&mut length))
                    .map_err(|error| windows_error("could not lock a PCM buffer", error))?;
                let pcm = std::slice::from_raw_parts(data.cast_const(), length as usize);
                self.output_format.append(pcm, out);
                buffer
                    .Unlock()
                    .map_err(|error| windows_error("could not unlock a PCM buffer", error))?;
            }
        }
    }
}

/// Finds the Dolby decoder MFT: through the registry's audio decoders that
/// take `subtype`, whatever output they register, and otherwise by the CLSID
/// of Microsoft's Dolby Digital Plus decoder, which decodes both AC-3 and
/// E-AC-3 but is not enumerated on every Windows edition that ships it.
fn find_transform(subtype: GUID, name: &str) -> Result<IMFTransform> {
    let input = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Audio,
        guidSubtype: subtype,
    };
    let mut list: *mut Option<IMFActivate> = ptr::null_mut();
    let mut count = 0_u32;
    unsafe {
        MFTEnumEx(
            MFT_CATEGORY_AUDIO_DECODER,
            MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT | MFT_ENUM_FLAG_SORTANDFILTER,
            Some(&input),
            None,
            &mut list,
            &mut count,
        )
        .map_err(|error| {
            windows_error(&format!("could not enumerate {name} decoder MFTs"), error)
        })?;
        // Take ownership of every activation object before freeing the array,
        // so each is released whether or not it is the one activated.
        let found = (0..count as usize)
            .filter_map(|index| (*list.add(index)).take())
            .collect::<Vec<_>>();
        if !list.is_null() {
            CoTaskMemFree(Some(list.cast_const().cast()));
        }
        if let Some(transform) = found
            .iter()
            .find_map(|activate| activate.ActivateObject::<IMFTransform>().ok())
        {
            return Ok(transform);
        }
        CoCreateInstance(&CLSID_MSDDPlusDecMFT, None, CLSCTX_INPROC_SERVER).map_err(|error| {
            unsupported_error(
                &format!("no Media Foundation {name} decoder is installed"),
                error,
            )
        })
    }
}

fn input_type(subtype: GUID, sample_rate: u32, channels: u16) -> Result<IMFMediaType> {
    unsafe {
        let media_type = MFCreateMediaType()
            .map_err(|error| windows_error("could not create a media type", error))?;
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .and_then(|()| media_type.SetGUID(&MF_MT_SUBTYPE, &subtype))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, u32::from(channels)))
            .map_err(|error| windows_error("could not describe the AC-3 input", error))?;
        Ok(media_type)
    }
}

/// Picks the PCM type the MFT offers at the track's rate and `channels`,
/// float if it offers it and otherwise integer PCM of the most bits. The MFT
/// completes its offered types with attributes of its own, such as the channel
/// mask, and rejects a hand-built one without them.
fn pcm_output_type(
    transform: &IMFTransform,
    name: &str,
    sample_rate: u32,
    channels: u16,
) -> Result<(IMFMediaType, PcmFormat)> {
    let mut offered = Vec::new();
    let mut pass_through = false;
    let mut best: Option<(IMFMediaType, PcmFormat)> = None;
    for index in 0.. {
        let Ok(media_type) = (unsafe { transform.GetOutputAvailableType(0, index) }) else {
            break;
        };
        let (subtype, rate, count, bits, block) = unsafe {
            (
                media_type.GetGUID(&MF_MT_SUBTYPE).ok(),
                media_type.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND).ok(),
                media_type.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS).ok(),
                media_type.GetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE).ok(),
                media_type.GetUINT32(&MF_MT_AUDIO_BLOCK_ALIGNMENT).ok(),
            )
        };
        // A type that names no sample size still has a block alignment: one
        // sample of every channel.
        let bits = bits.or_else(|| {
            let count = count.filter(|&count| count > 0)?;
            block
                .filter(|block| block % count == 0)
                .map(|block| block / count * 8)
        });
        pass_through |= subtype == Some(MFAudioFormat_Dolby_AC3_SPDIF);
        let format = match (subtype, bits) {
            (Some(subtype), Some(32) | None) if subtype == MFAudioFormat_Float => {
                Some(PcmFormat::Float)
            }
            (Some(subtype), Some(16)) if subtype == MFAudioFormat_PCM => Some(PcmFormat::Int16),
            (Some(subtype), Some(24)) if subtype == MFAudioFormat_PCM => Some(PcmFormat::Int24),
            (Some(subtype), Some(32)) if subtype == MFAudioFormat_PCM => Some(PcmFormat::Int32),
            _ => None,
        };
        offered.push(format!(
            "{} Hz x {} {}",
            rate.unwrap_or(0),
            count.unwrap_or(0),
            format.map_or_else(
                || format!("{subtype:?} at {bits:?} bits"),
                |format| format!("{format:?}")
            ),
        ));
        let Some(format) = format else { continue };
        if rate == Some(sample_rate)
            && count == Some(u32::from(channels))
            && best
                .as_ref()
                .is_none_or(|(_, current)| format.rank() > current.rank())
        {
            best = Some((media_type, format));
        }
    }
    best.ok_or_else(|| {
        // Windows Server's Dolby decoder MFT, among others, does not decode:
        // it only wraps the stream for S/PDIF pass-through.
        if pass_through && offered.len() == 1 {
            return Error::new(
                ErrorKind::Unsupported,
                format!(
                    "the {name} decoder MFT only passes the stream through as S/PDIF; this \
                     Windows edition has no Dolby decoder"
                ),
            );
        }
        Error::new(
            ErrorKind::Unsupported,
            format!(
                "the {name} decoder MFT offers no {sample_rate} Hz {channels}-channel PCM output \
                 (offered: {})",
                offered.join(", ")
            ),
        )
    })
}

/// Sets the first of 16-bit integer and float PCM at `sample_rate` and
/// `channels`, built here rather than offered, that the MFT accepts.
fn set_built_output_type(
    transform: &IMFTransform,
    sample_rate: u32,
    channels: u16,
) -> Option<PcmFormat> {
    [
        (MFAudioFormat_PCM, PcmFormat::Int16),
        (MFAudioFormat_Float, PcmFormat::Float),
    ]
    .into_iter()
    .find(|&(subtype, format)| unsafe {
        let Ok(media_type) = MFCreateMediaType() else {
            return false;
        };
        let bytes = format.bytes() as u32;
        let block = u32::from(channels) * bytes;
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .and_then(|()| media_type.SetGUID(&MF_MT_SUBTYPE, &subtype))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, u32::from(channels)))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, bytes * 8))
            .and_then(|()| media_type.SetUINT32(&MF_MT_AUDIO_BLOCK_ALIGNMENT, block))
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, block * sample_rate)
            })
            .and_then(|()| media_type.SetUINT32(&MF_MT_ALL_SAMPLES_INDEPENDENT, 1))
            .and_then(|()| transform.SetOutputType(0, &media_type, 0))
            .is_ok()
    })
    .map(|(_, format)| format)
}

fn unsupported_error(context: &str, error: windows::core::Error) -> Error {
    Error::new(ErrorKind::Unsupported, format!("{context}: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_pcm_converts_to_float() {
        let mut out = Vec::new();
        PcmFormat::Int16.append(&[0x00, 0x80, 0xff, 0x7f, 0x00, 0x40], &mut out);
        PcmFormat::Int24.append(&[0x00, 0x00, 0x80, 0x00, 0x00, 0xc0], &mut out);
        PcmFormat::Int32.append(&[0x00, 0x00, 0x00, 0x40], &mut out);
        PcmFormat::Float.append(&0.25_f32.to_le_bytes(), &mut out);
        assert_eq!(out, [-1.0, 32_767.0 / 32_768.0, 0.5, -1.0, -0.5, 0.5, 0.25]);
    }

    #[test]
    fn float_and_wider_pcm_are_preferred() {
        assert!(PcmFormat::Float.rank() > PcmFormat::Int32.rank());
        assert!(PcmFormat::Int32.rank() > PcmFormat::Int24.rank());
        assert!(PcmFormat::Int24.rank() > PcmFormat::Int16.rank());
    }
}
