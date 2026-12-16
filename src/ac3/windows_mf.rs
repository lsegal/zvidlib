//! Windows Media Foundation backend for [`super::NativeAc3Decoder`].
//!
//! Decodes through Microsoft's Dolby Digital (Plus) decoder MFT, a
//! synchronous transform that takes AC-3 (`MFAudioFormat_Dolby_AC3`) or E-AC-3
//! (`MFAudioFormat_Dolby_DDPlus`) syncframes and returns interleaved integer
//! PCM in WAVE channel order, which is converted to `f32`. Windows editions
//! without the decoder, such as the N editions without the Media Feature
//! Pack, have no such MFT, and Windows Server's only passes the stream through
//! as S/PDIF; there [`Decoder::new`] reports [`ErrorKind::Unsupported`].

use std::ptr;

use windows::Win32::Media::MediaFoundation::{
    CLSID_MSDDPlusDecMFT, IMFActivate, IMFMediaType, IMFSample, IMFTransform,
    MF_MT_ALL_SAMPLES_INDEPENDENT, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE,
    MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND,
    MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MFAudioFormat_Dolby_AC3, MFAudioFormat_Dolby_AC3_SPDIF,
    MFAudioFormat_Dolby_DDPlus, MFAudioFormat_Float, MFAudioFormat_PCM, MFCreateMediaType,
    MFMediaType_Audio, MFT_CATEGORY_AUDIO_DECODER, MFT_ENUM_FLAG_LOCALMFT,
    MFT_ENUM_FLAG_SORTANDFILTER, MFT_ENUM_FLAG_SYNCMFT, MFT_MESSAGE_COMMAND_FLUSH,
    MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, MFT_MESSAGE_NOTIFY_END_STREAMING,
    MFT_MESSAGE_NOTIFY_START_OF_STREAM, MFT_REGISTER_TYPE_INFO, MFTEnumEx,
};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, CoTaskMemFree};
use windows::core::GUID;

use crate::aac_encoder::windows_mf::{ensure_media_foundation, windows_error};
use crate::media_foundation_audio;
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
        Mft::new(enhanced, sample_rate, channels).map(|mft| Self::with_mft(mft, channels))
    }

    fn with_mft(mft: Mft, channels: u16) -> Self {
        Self {
            mft,
            channels: usize::from(channels),
            trailing: false,
            previous: None,
            position: 0,
        }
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
        let (name, subtype) = if enhanced {
            ("E-AC-3", MFAudioFormat_Dolby_DDPlus)
        } else {
            ("AC-3", MFAudioFormat_Dolby_AC3)
        };
        let transform = find_transform(subtype, name, &CLSID_MSDDPlusDecMFT)?;
        Self::with_transform(transform, name, subtype, sample_rate, channels)
    }

    /// Configures `transform`, the `name` decoder MFT for input `subtype`, and
    /// starts it streaming.
    fn with_transform(
        transform: IMFTransform,
        name: &str,
        subtype: GUID,
        sample_rate: u32,
        channels: u16,
    ) -> Result<Self> {
        let output_channels = channels;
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
        media_foundation_audio::access_unit(data, position, self.sample_rate, "AC-3")
    }

    /// Collects every PCM buffer the MFT has ready, stopping when it asks for
    /// more input.
    fn drain_output(&mut self, out: &mut Vec<f32>) -> Result<()> {
        let output_format = self.output_format;
        media_foundation_audio::drain_output(
            &self.transform,
            self.output_size,
            "Dolby",
            "AC-3",
            |pcm| output_format.append(pcm, out),
        )
    }
}

/// Finds the Dolby decoder MFT: through the registry's audio decoders that
/// take `subtype`, whatever output they register, and otherwise by `fallback`,
/// the CLSID of Microsoft's Dolby Digital Plus decoder, which decodes both
/// AC-3 and E-AC-3 but is not enumerated on every Windows edition that ships
/// it.
fn find_transform(subtype: GUID, name: &str, fallback: &GUID) -> Result<IMFTransform> {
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
        CoCreateInstance(fallback, None, CLSCTX_INPROC_SERVER).map_err(|error| {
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
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::rc::Rc;

    use windows::Win32::Foundation::{E_FAIL, E_NOTIMPL};
    use windows::Win32::Media::MediaFoundation::{
        IMFAttributes, IMFMediaEvent, IMFTransform_Impl, MF_E_INVALIDMEDIATYPE, MF_E_NO_MORE_TYPES,
        MF_E_TRANSFORM_NEED_MORE_INPUT, MFT_INPUT_STREAM_INFO, MFT_MESSAGE_TYPE,
        MFT_OUTPUT_DATA_BUFFER, MFT_OUTPUT_STREAM_INFO,
    };
    use windows::core::{Ref, implement};

    use super::*;

    const RATE: u32 = 48_000;
    const CHANNELS: u16 = 2;
    const FRAMES: usize = 4;

    /// How a [`FakeTransform`] behaves, standing in for the Dolby decoder MFTs
    /// of the Windows editions CI does not run on.
    #[derive(Default)]
    struct Behavior {
        reject_input: bool,
        /// The output types it lists.
        offered: Vec<IMFMediaType>,
        /// The output types it takes, as subtype and bits per sample.
        accepted: Vec<(GUID, u32)>,
        no_output_stream: bool,
        fail_start: bool,
        fail_flush: bool,
        fail_input: bool,
        /// Emits each unit's PCM only once the next unit arrives.
        holds_back: bool,
    }

    /// An MFT that "decodes" each access unit to [`FRAMES`] frames whose
    /// every sample is the unit's first byte over 128, in the PCM format it
    /// was given.
    #[implement(IMFTransform)]
    struct FakeTransform {
        behavior: Behavior,
        output: Cell<Option<(PcmFormat, usize)>>,
        pending: RefCell<VecDeque<u8>>,
        ended: Rc<Cell<bool>>,
    }

    fn format_of(subtype: GUID, bits: u32) -> Option<PcmFormat> {
        match bits {
            32 if subtype == MFAudioFormat_Float => Some(PcmFormat::Float),
            16 if subtype == MFAudioFormat_PCM => Some(PcmFormat::Int16),
            24 if subtype == MFAudioFormat_PCM => Some(PcmFormat::Int24),
            32 if subtype == MFAudioFormat_PCM => Some(PcmFormat::Int32),
            _ => None,
        }
    }

    fn encode(format: PcmFormat, value: f32) -> Vec<u8> {
        match format {
            PcmFormat::Float => value.to_le_bytes().to_vec(),
            PcmFormat::Int16 => ((value * 32_768.0) as i16).to_le_bytes().to_vec(),
            PcmFormat::Int24 => ((value * 8_388_608.0) as i32).to_le_bytes()[..3].to_vec(),
            PcmFormat::Int32 => ((f64::from(value) * 2_147_483_648.0) as i32)
                .to_le_bytes()
                .to_vec(),
        }
    }

    impl IMFTransform_Impl for FakeTransform_Impl {
        fn GetStreamLimits(
            &self,
            _: *mut u32,
            _: *mut u32,
            _: *mut u32,
            _: *mut u32,
        ) -> windows::core::Result<()> {
            Err(E_NOTIMPL.into())
        }
        fn GetStreamCount(&self, _: *mut u32, _: *mut u32) -> windows::core::Result<()> {
            Err(E_NOTIMPL.into())
        }
        fn GetStreamIDs(
            &self,
            _: u32,
            _: *mut u32,
            _: u32,
            _: *mut u32,
        ) -> windows::core::Result<()> {
            Err(E_NOTIMPL.into())
        }
        fn GetInputStreamInfo(
            &self,
            _: u32,
            _: *mut MFT_INPUT_STREAM_INFO,
        ) -> windows::core::Result<()> {
            Err(E_NOTIMPL.into())
        }
        fn GetOutputStreamInfo(&self, _: u32) -> windows::core::Result<MFT_OUTPUT_STREAM_INFO> {
            if self.behavior.no_output_stream {
                return Err(E_FAIL.into());
            }
            Ok(MFT_OUTPUT_STREAM_INFO::default())
        }
        fn GetAttributes(&self) -> windows::core::Result<IMFAttributes> {
            Err(E_NOTIMPL.into())
        }
        fn GetInputStreamAttributes(&self, _: u32) -> windows::core::Result<IMFAttributes> {
            Err(E_NOTIMPL.into())
        }
        fn GetOutputStreamAttributes(&self, _: u32) -> windows::core::Result<IMFAttributes> {
            Err(E_NOTIMPL.into())
        }
        fn DeleteInputStream(&self, _: u32) -> windows::core::Result<()> {
            Err(E_NOTIMPL.into())
        }
        fn AddInputStreams(&self, _: u32, _: *const u32) -> windows::core::Result<()> {
            Err(E_NOTIMPL.into())
        }
        fn GetInputAvailableType(&self, _: u32, _: u32) -> windows::core::Result<IMFMediaType> {
            Err(E_NOTIMPL.into())
        }
        fn GetOutputAvailableType(
            &self,
            _: u32,
            index: u32,
        ) -> windows::core::Result<IMFMediaType> {
            self.behavior
                .offered
                .get(index as usize)
                .cloned()
                .ok_or_else(|| MF_E_NO_MORE_TYPES.into())
        }
        fn SetInputType(&self, _: u32, _: Ref<IMFMediaType>, _: u32) -> windows::core::Result<()> {
            if self.behavior.reject_input {
                return Err(MF_E_INVALIDMEDIATYPE.into());
            }
            Ok(())
        }
        fn SetOutputType(
            &self,
            _: u32,
            media_type: Ref<IMFMediaType>,
            _: u32,
        ) -> windows::core::Result<()> {
            let media_type = media_type.ok()?;
            let (subtype, bits, channels) = unsafe {
                (
                    media_type.GetGUID(&MF_MT_SUBTYPE)?,
                    media_type
                        .GetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE)
                        .unwrap_or(0),
                    media_type.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS)?,
                )
            };
            if !self.behavior.accepted.contains(&(subtype, bits)) {
                return Err(MF_E_INVALIDMEDIATYPE.into());
            }
            self.output
                .set(format_of(subtype, bits).map(|format| (format, channels as usize)));
            Ok(())
        }
        fn GetInputCurrentType(&self, _: u32) -> windows::core::Result<IMFMediaType> {
            Err(E_NOTIMPL.into())
        }
        fn GetOutputCurrentType(&self, _: u32) -> windows::core::Result<IMFMediaType> {
            Err(E_NOTIMPL.into())
        }
        fn GetInputStatus(&self, _: u32) -> windows::core::Result<u32> {
            Err(E_NOTIMPL.into())
        }
        fn GetOutputStatus(&self) -> windows::core::Result<u32> {
            Err(E_NOTIMPL.into())
        }
        fn SetOutputBounds(&self, _: i64, _: i64) -> windows::core::Result<()> {
            Err(E_NOTIMPL.into())
        }
        fn ProcessEvent(&self, _: u32, _: Ref<IMFMediaEvent>) -> windows::core::Result<()> {
            Err(E_NOTIMPL.into())
        }
        fn ProcessMessage(&self, message: MFT_MESSAGE_TYPE, _: usize) -> windows::core::Result<()> {
            match message {
                MFT_MESSAGE_NOTIFY_BEGIN_STREAMING if self.behavior.fail_start => {
                    Err(E_FAIL.into())
                }
                MFT_MESSAGE_COMMAND_FLUSH if self.behavior.fail_flush => Err(E_FAIL.into()),
                MFT_MESSAGE_COMMAND_FLUSH => {
                    self.pending.borrow_mut().clear();
                    Ok(())
                }
                MFT_MESSAGE_NOTIFY_END_STREAMING => {
                    self.ended.set(true);
                    Ok(())
                }
                _ => Ok(()),
            }
        }
        fn ProcessInput(
            &self,
            _: u32,
            sample: Ref<IMFSample>,
            _: u32,
        ) -> windows::core::Result<()> {
            if self.behavior.fail_input {
                return Err(E_FAIL.into());
            }
            let buffer = unsafe { sample.ok()?.ConvertToContiguousBuffer()? };
            let mut data = ptr::null_mut();
            unsafe {
                buffer.Lock(&mut data, None, None)?;
                self.pending.borrow_mut().push_back(*data);
                buffer.Unlock()
            }
        }
        fn ProcessOutput(
            &self,
            _: u32,
            _: u32,
            buffers: *mut MFT_OUTPUT_DATA_BUFFER,
            _: *mut u32,
        ) -> windows::core::Result<()> {
            let mut pending = self.pending.borrow_mut();
            let ready = if self.behavior.holds_back { 2 } else { 1 };
            if pending.len() < ready {
                return Err(MF_E_TRANSFORM_NEED_MORE_INPUT.into());
            }
            let unit = pending.pop_front().expect("a pending unit");
            let (format, channels) = self.output.get().expect("an output type");
            let pcm = encode(format, f32::from(unit) / 128.0).repeat(FRAMES * channels);
            unsafe {
                let sample = (*buffers).pSample.as_ref().expect("an output sample");
                let buffer = sample.GetBufferByIndex(0)?;
                let mut data = ptr::null_mut();
                buffer.Lock(&mut data, None, None)?;
                ptr::copy_nonoverlapping(pcm.as_ptr(), data, pcm.len());
                buffer.Unlock()?;
                buffer.SetCurrentLength(pcm.len() as u32)
            }
        }
    }

    /// An audio media type with whichever of the attributes are given.
    fn audio_type(
        subtype: GUID,
        rate: Option<u32>,
        channels: Option<u32>,
        bits: Option<u32>,
        block: Option<u32>,
    ) -> IMFMediaType {
        ensure_media_foundation().expect("Media Foundation");
        unsafe {
            let media_type = MFCreateMediaType().expect("a media type");
            media_type
                .SetGUID(&MF_MT_SUBTYPE, &subtype)
                .expect("a subtype");
            for (key, value) in [
                (&MF_MT_AUDIO_SAMPLES_PER_SECOND, rate),
                (&MF_MT_AUDIO_NUM_CHANNELS, channels),
                (&MF_MT_AUDIO_BITS_PER_SAMPLE, bits),
                (&MF_MT_AUDIO_BLOCK_ALIGNMENT, block),
            ] {
                if let Some(value) = value {
                    media_type.SetUINT32(key, value).expect("an attribute");
                }
            }
            media_type
        }
    }

    /// PCM of `subtype` and `bits` at the track's rate and channels.
    fn pcm(subtype: GUID, bits: u32) -> IMFMediaType {
        audio_type(
            subtype,
            Some(RATE),
            Some(u32::from(CHANNELS)),
            Some(bits),
            None,
        )
    }

    fn spdif() -> IMFMediaType {
        audio_type(
            MFAudioFormat_Dolby_AC3_SPDIF,
            Some(RATE),
            Some(2),
            Some(16),
            None,
        )
    }

    /// Int16 PCM, offered and taken.
    fn int16() -> Behavior {
        Behavior {
            offered: vec![pcm(MFAudioFormat_PCM, 16)],
            accepted: vec![(MFAudioFormat_PCM, 16)],
            ..Behavior::default()
        }
    }

    /// A decoder over a fake MFT behaving as `behavior`, and whether that MFT
    /// has been told the stream ended.
    fn fake_decoder(behavior: Behavior) -> (Result<Decoder>, Rc<Cell<bool>>) {
        ensure_media_foundation().expect("Media Foundation");
        let ended = Rc::new(Cell::new(false));
        let transform: IMFTransform = FakeTransform {
            behavior,
            output: Cell::new(None),
            pending: RefCell::new(VecDeque::new()),
            ended: Rc::clone(&ended),
        }
        .into();
        let decoder =
            Mft::with_transform(transform, "AC-3", MFAudioFormat_Dolby_AC3, RATE, CHANNELS)
                .map(|mft| Decoder::with_mft(mft, CHANNELS));
        (decoder, ended)
    }

    fn error_of(behavior: Behavior) -> Error {
        match fake_decoder(behavior).0 {
            Ok(_) => panic!("the fake MFT should be refused"),
            Err(error) => error,
        }
    }

    /// Decodes units starting with each of `bytes` and checks each comes back
    /// as its own unit's PCM.
    fn assert_decodes(decoder: &mut Decoder, bytes: &[u8]) {
        for &byte in bytes {
            let mut out = Vec::new();
            decoder
                .decode(&[byte, 0x77, 0x0b], FRAMES, &mut out)
                .expect("a decoded unit");
            let expected = f32::from(byte) / 128.0;
            assert_eq!(out, vec![expected; FRAMES * usize::from(CHANNELS)]);
        }
    }

    #[test]
    fn decodes_each_unit_from_an_mft_that_emits_at_once() {
        let (decoder, ended) = fake_decoder(int16());
        let mut decoder = decoder.expect("a decoder");
        assert_decodes(&mut decoder, &[16, 32, 48]);
        assert!(!decoder.trailing);
        decoder.reset().expect("a reset");
        assert_decodes(&mut decoder, &[64]);
        assert!(!ended.get());
        drop(decoder);
        assert!(ended.get());
    }

    #[test]
    fn decodes_each_unit_from_an_mft_that_holds_pcm_back() {
        let (decoder, _) = fake_decoder(Behavior {
            holds_back: true,
            ..int16()
        });
        let mut decoder = decoder.expect("a decoder");
        assert_decodes(&mut decoder, &[16, 32, 48]);
        assert!(decoder.trailing);
        decoder.reset().expect("a reset");
        assert_decodes(&mut decoder, &[64, 80]);
    }

    #[test]
    fn prefers_float_then_the_widest_offered_pcm() {
        let (decoder, _) = fake_decoder(Behavior {
            offered: vec![
                spdif(),
                audio_type(MFAudioFormat_Float, Some(44_100), Some(2), None, None),
                pcm(MFAudioFormat_PCM, 16),
                // A type naming only its block alignment.
                audio_type(MFAudioFormat_PCM, Some(RATE), Some(2), None, Some(6)),
                pcm(MFAudioFormat_PCM, 16),
                pcm(MFAudioFormat_PCM, 32),
                audio_type(MFAudioFormat_PCM, Some(RATE), Some(6), Some(32), None),
            ],
            accepted: vec![(MFAudioFormat_PCM, 32)],
            ..Behavior::default()
        });
        let mut decoder = decoder.expect("a decoder");
        assert_eq!(decoder.mft.output_format, PcmFormat::Int32);
        assert_eq!(decoder.mft.output_size, MIN_OUTPUT_BYTES);
        assert_decodes(&mut decoder, &[16, 96]);

        let (decoder, _) = fake_decoder(Behavior {
            offered: vec![
                pcm(MFAudioFormat_PCM, 24),
                audio_type(MFAudioFormat_Float, Some(RATE), Some(2), None, None),
            ],
            accepted: vec![(MFAudioFormat_PCM, 24), (MFAudioFormat_Float, 0)],
            ..Behavior::default()
        });
        assert_eq!(
            decoder.expect("a decoder").mft.output_format,
            PcmFormat::Float
        );
    }

    #[test]
    fn falls_back_to_pcm_the_mft_did_not_offer() {
        let (decoder, _) = fake_decoder(Behavior {
            offered: vec![spdif()],
            accepted: vec![(MFAudioFormat_Float, 32)],
            ..Behavior::default()
        });
        let mut decoder = decoder.expect("a decoder");
        assert_eq!(decoder.mft.output_format, PcmFormat::Float);
        assert_decodes(&mut decoder, &[16]);

        let (decoder, _) = fake_decoder(Behavior {
            accepted: vec![(MFAudioFormat_PCM, 16)],
            ..Behavior::default()
        });
        let mut decoder = decoder.expect("a decoder");
        assert_eq!(decoder.mft.output_format, PcmFormat::Int16);
        assert_decodes(&mut decoder, &[16]);
    }

    #[test]
    fn a_pass_through_only_mft_is_unsupported() {
        let error = error_of(Behavior {
            offered: vec![spdif()],
            ..Behavior::default()
        });
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(error.message().contains("S/PDIF"), "{error}");
    }

    #[test]
    fn an_mft_without_matching_pcm_lists_what_it_offers() {
        let error = error_of(Behavior {
            offered: vec![
                spdif(),
                audio_type(MFAudioFormat_Float, Some(44_100), Some(2), Some(32), None),
                audio_type(MFAudioFormat_PCM, None, None, Some(8), None),
                audio_type(MFAudioFormat_PCM, Some(RATE), Some(0), None, Some(4)),
            ],
            ..Behavior::default()
        });
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        let message = error.message();
        assert!(
            message.contains("offers no 48000 Hz 2-channel PCM output"),
            "{message}"
        );
        assert!(message.contains("44100 Hz x 2 Float"), "{message}");
        assert!(message.contains("0 Hz x 0 Some("), "{message}");
        assert!(message.contains("at Some(8) bits"), "{message}");
        assert!(message.contains("48000 Hz x 0 Some("), "{message}");
    }

    #[test]
    fn an_mft_refusing_the_track_is_unsupported() {
        let error = error_of(Behavior {
            reject_input: true,
            ..int16()
        });
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(
            error
                .message()
                .contains("rejected the track's configuration")
        );

        let error = error_of(Behavior {
            accepted: Vec::new(),
            ..int16()
        });
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(error.message().contains("cannot output PCM"), "{error}");
    }

    #[test]
    fn an_mft_that_will_not_stream_is_an_error() {
        let error = error_of(Behavior {
            no_output_stream: true,
            ..int16()
        });
        assert!(error.message().contains("has no output stream"), "{error}");

        let error = error_of(Behavior {
            fail_start: true,
            ..int16()
        });
        assert!(error.message().contains("would not start"), "{error}");
    }

    #[test]
    fn mft_failures_while_decoding_are_errors() {
        let (decoder, _) = fake_decoder(Behavior {
            fail_flush: true,
            ..int16()
        });
        let error = decoder.expect("a decoder").reset().unwrap_err();
        assert!(error.message().contains("would not flush"), "{error}");

        let (decoder, _) = fake_decoder(Behavior {
            fail_input: true,
            ..int16()
        });
        let error = decoder
            .expect("a decoder")
            .decode(&[16], FRAMES, &mut Vec::new())
            .unwrap_err();
        assert!(
            error.message().contains("refused an access unit"),
            "{error}"
        );
    }

    #[test]
    fn a_unit_decoding_to_the_wrong_length_is_a_codec_error() {
        let (decoder, _) = fake_decoder(int16());
        let mut decoder = decoder.expect("a decoder");
        let error = decoder
            .decode(&[16], FRAMES + 1, &mut Vec::new())
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec);
        assert!(
            error
                .message()
                .contains("produced 4 frames for a 5-frame unit"),
            "{error}"
        );
    }

    #[test]
    fn a_missing_decoder_is_unsupported() {
        ensure_media_foundation().expect("Media Foundation");
        let nothing = GUID::from_u128(0x5a76_6964_6c69_6227_7320_6e6f_6e65_0000);
        let error = match find_transform(nothing, "test", &nothing) {
            Ok(_) => panic!("no MFT decodes {nothing:?}"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(
            error
                .message()
                .contains("no Media Foundation test decoder is installed"),
            "{error}"
        );
    }

    #[test]
    fn the_system_decoder_is_created_or_unsupported() {
        for enhanced in [false, true] {
            if let Err(error) = Decoder::new(enhanced, RATE, CHANNELS) {
                assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
            }
        }
    }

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
