//! Windows Media Foundation AAC-LC backend for [`super::NativeAacDecoder`].
//!
//! Decodes through Microsoft's AAC decoder MFT, a synchronous transform that
//! takes raw AAC access units (`MF_MT_AAC_PAYLOAD_TYPE` 0) configured from the
//! track's `AudioSpecificConfig` and returns interleaved 32-bit float PCM.
//! Its output trails its input by one access unit, which
//! [`super::NativeAacDecoder`] compensates for.

use std::ptr;

use windows::Win32::Media::MediaFoundation::{
    IMFActivate, IMFMediaType, IMFSample, IMFTransform, MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION,
    MF_MT_AAC_PAYLOAD_TYPE, MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND,
    MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_MT_USER_DATA, MFAudioFormat_AAC, MFAudioFormat_Float,
    MFCreateMediaType, MFMediaType_Audio, MFT_CATEGORY_AUDIO_DECODER, MFT_ENUM_FLAG_SORTANDFILTER,
    MFT_ENUM_FLAG_SYNCMFT, MFT_MESSAGE_COMMAND_FLUSH, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
    MFT_MESSAGE_NOTIFY_END_STREAMING, MFT_MESSAGE_NOTIFY_START_OF_STREAM, MFT_MESSAGE_TYPE,
    MFT_REGISTER_TYPE_INFO, MFTEnumEx,
};
use windows::Win32::System::Com::CoTaskMemFree;

use crate::aac_encoder::windows_mf::{ensure_media_foundation, windows_error};
use crate::media_foundation_audio::{self, OutputTransform, failure};
use crate::{AacTrackConfig, Error, ErrorKind, Result};

/// `audioProfileLevelIndication` `0xFE`, "no audio profile specified": the
/// `AudioSpecificConfig` in the user data is what describes the stream.
const PROFILE_LEVEL_UNSPECIFIED: u16 = 0xfe;

/// The output buffer to offer when the MFT names no size: a 1024-frame stereo
/// access unit of `f32` is 8 KiB, and this leaves room for twice that.
const MIN_OUTPUT_BYTES: u32 = 16_384;

/// The calls [`Decoder`] makes on the AAC decoder MFT beyond `ProcessOutput`:
/// `IMFTransform`'s, for its single input and output stream, which the tests
/// stand in for to reach the MFT's failures.
pub(super) trait Transform: OutputTransform {
    fn set_input_type(&self, media_type: &IMFMediaType) -> windows::core::Result<()>;
    fn output_available_type(&self, index: u32) -> windows::core::Result<IMFMediaType>;
    fn set_output_type(&self, media_type: &IMFMediaType) -> windows::core::Result<()>;
    /// The output buffer size the MFT asks for, `0` when it names none.
    fn output_size(&self) -> windows::core::Result<u32>;
    fn process_message(&self, message: MFT_MESSAGE_TYPE) -> windows::core::Result<()>;
    fn process_input(&self, sample: &IMFSample) -> windows::core::Result<()>;
}

impl Transform for IMFTransform {
    fn set_input_type(&self, media_type: &IMFMediaType) -> windows::core::Result<()> {
        unsafe { self.SetInputType(0, media_type, 0) }
    }

    fn output_available_type(&self, index: u32) -> windows::core::Result<IMFMediaType> {
        unsafe { self.GetOutputAvailableType(0, index) }
    }

    fn set_output_type(&self, media_type: &IMFMediaType) -> windows::core::Result<()> {
        unsafe { self.SetOutputType(0, media_type, 0) }
    }

    fn output_size(&self) -> windows::core::Result<u32> {
        unsafe { self.GetOutputStreamInfo(0) }.map(|info| info.cbSize)
    }

    fn process_message(&self, message: MFT_MESSAGE_TYPE) -> windows::core::Result<()> {
        unsafe { self.ProcessMessage(message, 0) }
    }

    fn process_input(&self, sample: &IMFSample) -> windows::core::Result<()> {
        unsafe { self.ProcessInput(0, sample, 0) }
    }
}

pub(super) struct Decoder<T: Transform = IMFTransform> {
    transform: T,
    output_size: u32,
    sample_rate: u32,
}

// The MFT is a free-threaded COM object living in the process's multithreaded
// apartment (see `ensure_media_foundation`), and it is only ever called from
// the thread driving this decoder, one call at a time.
unsafe impl Send for Decoder {}

impl<T: Transform> Drop for Decoder<T> {
    fn drop(&mut self) {
        let _ = self
            .transform
            .process_message(MFT_MESSAGE_NOTIFY_END_STREAMING);
    }
}

impl Decoder {
    pub(super) fn new(config: &AacTrackConfig) -> Result<Self> {
        ensure_media_foundation()?;
        Self::with_transform(find_transform()?, config)
    }
}

impl<T: Transform> Decoder<T> {
    /// Configures `transform` for the track and starts it streaming.
    fn with_transform(transform: T, config: &AacTrackConfig) -> Result<Self> {
        let input = aac_type(config)?;
        transform.set_input_type(&input).map_err(|error| {
            unsupported_error(
                "the AAC decoder MFT rejected the track's configuration",
                error,
            )
        })?;
        let output = float_output_type(&transform, config.sample_rate, config.channels)?;
        transform.set_output_type(&output).map_err(|error| {
            unsupported_error("the AAC decoder MFT cannot output float PCM", error)
        })?;
        let output_size = transform
            .output_size()
            .map_err(|error| windows_error("the AAC decoder MFT has no output stream", error))?;
        transform
            .process_message(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING)
            .and_then(|()| transform.process_message(MFT_MESSAGE_NOTIFY_START_OF_STREAM))
            .map_err(|error| windows_error("the AAC decoder MFT would not start", error))?;
        Ok(Self {
            transform,
            output_size: output_size.max(MIN_OUTPUT_BYTES),
            sample_rate: config.sample_rate,
        })
    }

    /// Decodes one access unit starting at media sample `position`, appending
    /// whatever interleaved PCM the MFT emits for it to `out`.
    pub(super) fn decode(&mut self, data: &[u8], position: u64, out: &mut Vec<f32>) -> Result<()> {
        let sample = self.access_unit(data, position)?;
        self.process(&sample, out)
    }

    fn process(&mut self, sample: &IMFSample, out: &mut Vec<f32>) -> Result<()> {
        self.transform
            .process_input(sample)
            .map_err(|error| windows_error("the AAC decoder MFT refused an access unit", error))?;
        self.drain_output(out)
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.transform
            .process_message(MFT_MESSAGE_COMMAND_FLUSH)
            .map_err(|error| windows_error("the AAC decoder MFT would not flush", error))
    }

    fn access_unit(&self, data: &[u8], position: u64) -> Result<IMFSample> {
        media_foundation_audio::access_unit(data, position, self.sample_rate, "AAC")
    }

    /// Collects every PCM buffer the MFT has ready, stopping when it asks for
    /// more input.
    fn drain_output(&mut self, out: &mut Vec<f32>) -> Result<()> {
        media_foundation_audio::drain_output(
            &self.transform,
            self.output_size,
            "AAC",
            "AAC",
            |pcm| {
                out.extend(
                    pcm.chunks_exact(4)
                        .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap())),
                );
            },
        )
    }
}

fn find_transform() -> Result<IMFTransform> {
    let input = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Audio,
        guidSubtype: MFAudioFormat_AAC,
    };
    let output = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Audio,
        guidSubtype: MFAudioFormat_Float,
    };
    let mut list: *mut Option<IMFActivate> = ptr::null_mut();
    let mut count = 0_u32;
    let found = unsafe {
        MFTEnumEx(
            MFT_CATEGORY_AUDIO_DECODER,
            MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_SORTANDFILTER,
            Some(&input),
            Some(&output),
            &mut list,
            &mut count,
        )
        .map_err(failure("could not enumerate AAC decoder MFTs"))?;
        // Take ownership of every activation object before freeing the array,
        // so each is released whether or not it is the one activated.
        let found = (0..count as usize)
            .filter_map(|index| (*list.add(index)).take())
            .collect::<Vec<_>>();
        CoTaskMemFree(Some(list.cast_const().cast()));
        found
    };
    activate_first(&found)
}

/// The one call [`activate_first`] makes on an MFT's activation object, which
/// the tests stand in for.
trait Activate {
    fn activate(&self) -> windows::core::Result<IMFTransform>;
}

impl Activate for IMFActivate {
    fn activate(&self) -> windows::core::Result<IMFTransform> {
        unsafe { self.ActivateObject() }
    }
}

/// Activates the first of the enumerated AAC decoder MFTs `found`.
fn activate_first<A: Activate>(found: &[A]) -> Result<IMFTransform> {
    let Some(activate) = found.first() else {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "no Media Foundation AAC decoder is installed",
        ));
    };
    activate
        .activate()
        .map_err(|error| unsupported_error("could not activate the AAC decoder MFT", error))
}

fn aac_type(config: &AacTrackConfig) -> Result<IMFMediaType> {
    let user_data = heaac_user_data(&config.audio_specific_config);
    unsafe {
        let media_type = MFCreateMediaType().map_err(failure("could not create a media type"))?;
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .and_then(|()| media_type.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_AAC))
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, config.sample_rate)
            })
            .and_then(|()| {
                media_type.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, u32::from(config.channels))
            })
            // Payload type 0 is raw access units, which is what an MP4 sample
            // carries.
            .and_then(|()| media_type.SetUINT32(&MF_MT_AAC_PAYLOAD_TYPE, 0))
            .and_then(|()| {
                media_type.SetUINT32(
                    &MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION,
                    u32::from(PROFILE_LEVEL_UNSPECIFIED),
                )
            })
            .and_then(|()| media_type.SetBlob(&MF_MT_USER_DATA, &user_data))
            .map_err(failure("could not describe the AAC input"))?;
        Ok(media_type)
    }
}

/// `MF_MT_USER_DATA` for an AAC input type: the `HEAACWAVEINFO` fields that
/// follow its `WAVEFORMATEX` header, then the `AudioSpecificConfig`.
fn heaac_user_data(audio_specific_config: &[u8]) -> Vec<u8> {
    let mut data = Vec::with_capacity(12 + audio_specific_config.len());
    // wPayloadType: raw access units.
    data.extend_from_slice(&0_u16.to_le_bytes());
    data.extend_from_slice(&PROFILE_LEVEL_UNSPECIFIED.to_le_bytes());
    // wStructType 0: the `AudioSpecificConfig` follows directly.
    data.extend_from_slice(&0_u16.to_le_bytes());
    // wReserved1 and dwReserved2.
    data.extend_from_slice(&0_u16.to_le_bytes());
    data.extend_from_slice(&0_u32.to_le_bytes());
    data.extend_from_slice(audio_specific_config);
    data
}

/// Picks the float PCM type the MFT offers at the track's own rate and
/// channel count. The MFT completes its offered types with attributes of its
/// own, such as the channel mask, and rejects a hand-built one without them.
fn float_output_type(
    transform: &impl Transform,
    sample_rate: u32,
    channels: u16,
) -> Result<IMFMediaType> {
    let mut offered = Vec::new();
    for index in 0.. {
        let Ok(media_type) = transform.output_available_type(index) else {
            break;
        };
        let (subtype, rate, count) = unsafe {
            (
                media_type.GetGUID(&MF_MT_SUBTYPE).ok(),
                media_type.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND).ok(),
                media_type.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS).ok(),
            )
        };
        if subtype == Some(MFAudioFormat_Float)
            && rate == Some(sample_rate)
            && count == Some(u32::from(channels))
        {
            return Ok(media_type);
        }
        offered.push(format!(
            "{} Hz x {}{}",
            rate.unwrap_or(0),
            count.unwrap_or(0),
            if subtype == Some(MFAudioFormat_Float) {
                " float"
            } else {
                ""
            }
        ));
    }
    Err(Error::new(
        ErrorKind::Unsupported,
        format!(
            "the AAC decoder MFT offers no {sample_rate} Hz {channels}-channel float output \
             (offered: {})",
            offered.join(", ")
        ),
    ))
}

fn unsupported_error(context: &str, error: windows::core::Error) -> Error {
    Error::new(ErrorKind::Unsupported, format!("{context}: {error}"))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use windows::Win32::Foundation::E_FAIL;
    use windows::Win32::Media::MediaFoundation::{
        MF_E_NO_MORE_TYPES, MF_E_TRANSFORM_NEED_MORE_INPUT, MFAudioFormat_PCM,
        MFT_OUTPUT_DATA_BUFFER,
    };

    use super::*;

    const RATE: u32 = 48_000;
    const CHANNELS: u16 = 2;

    /// The `IMFTransform` call a [`FakeTransform`] fails.
    #[derive(Clone, Copy, PartialEq)]
    enum Step {
        SetInput,
        SetOutput,
        OutputSize,
        Message(MFT_MESSAGE_TYPE),
        Input,
    }

    /// What a [`FakeTransform`] was asked to do, shared with the test once the
    /// decoder owns the transform.
    #[derive(Default)]
    struct Log {
        messages: Vec<MFT_MESSAGE_TYPE>,
        inputs: usize,
        output_type: Option<IMFMediaType>,
    }

    /// An AAC decoder MFT that offers `offered` output types, asks for
    /// `output_size`-byte buffers, fails `fail` and never has PCM ready.
    struct FakeTransform {
        fail: Option<Step>,
        offered: Vec<IMFMediaType>,
        output_size: u32,
        log: Rc<RefCell<Log>>,
    }

    impl FakeTransform {
        fn step(&self, step: Step) -> windows::core::Result<()> {
            if self.fail == Some(step) {
                Err(E_FAIL.into())
            } else {
                Ok(())
            }
        }
    }

    impl OutputTransform for FakeTransform {
        unsafe fn process_output(
            &self,
            _: &mut [MFT_OUTPUT_DATA_BUFFER],
        ) -> windows::core::Result<()> {
            Err(MF_E_TRANSFORM_NEED_MORE_INPUT.into())
        }
    }

    impl Transform for FakeTransform {
        fn set_input_type(&self, _: &IMFMediaType) -> windows::core::Result<()> {
            self.step(Step::SetInput)
        }

        fn output_available_type(&self, index: u32) -> windows::core::Result<IMFMediaType> {
            let offered = self.offered.get(index as usize).cloned();
            offered.ok_or(MF_E_NO_MORE_TYPES.into())
        }

        fn set_output_type(&self, media_type: &IMFMediaType) -> windows::core::Result<()> {
            self.log.borrow_mut().output_type = Some(media_type.clone());
            self.step(Step::SetOutput)
        }

        fn output_size(&self) -> windows::core::Result<u32> {
            self.step(Step::OutputSize).map(|()| self.output_size)
        }

        fn process_message(&self, message: MFT_MESSAGE_TYPE) -> windows::core::Result<()> {
            self.log.borrow_mut().messages.push(message);
            self.step(Step::Message(message))
        }

        fn process_input(&self, _: &IMFSample) -> windows::core::Result<()> {
            self.log.borrow_mut().inputs += 1;
            self.step(Step::Input)
        }
    }

    /// An activation object whose `ActivateObject` fails.
    struct FailingActivate;

    impl Activate for FailingActivate {
        fn activate(&self) -> windows::core::Result<IMFTransform> {
            Err(E_FAIL.into())
        }
    }

    fn config() -> AacTrackConfig {
        AacTrackConfig {
            audio_object_type: 2,
            sample_rate: RATE,
            channels: CHANNELS,
            audio_specific_config: vec![0x11, 0x90],
        }
    }

    fn audio_type(subtype: windows::core::GUID, rate: u32, channels: u32) -> IMFMediaType {
        ensure_media_foundation().unwrap();
        unsafe {
            let media_type = MFCreateMediaType().unwrap();
            media_type.SetGUID(&MF_MT_SUBTYPE, &subtype).unwrap();
            media_type
                .SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, rate)
                .unwrap();
            media_type
                .SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, channels)
                .unwrap();
            media_type
        }
    }

    /// A transform offering 44.1 kHz float, then 48 kHz integer PCM, then the
    /// track's own 48 kHz stereo float.
    fn fake(fail: Option<Step>, output_size: u32) -> (FakeTransform, Rc<RefCell<Log>>) {
        let log = Rc::default();
        let transform = FakeTransform {
            fail,
            offered: vec![
                audio_type(MFAudioFormat_Float, 44_100, 2),
                audio_type(MFAudioFormat_PCM, RATE, 2),
                audio_type(MFAudioFormat_Float, RATE, u32::from(CHANNELS)),
            ],
            output_size,
            log: Rc::clone(&log),
        };
        (transform, log)
    }

    fn start(fail: Option<Step>) -> Result<Decoder<FakeTransform>> {
        Decoder::with_transform(fake(fail, 0).0, &config())
    }

    fn start_error(fail: Step) -> Error {
        start(Some(fail)).err().expect("a failing MFT started")
    }

    fn assert_error(error: &Error, kind: ErrorKind, message: &str) {
        assert_eq!(error.kind(), kind, "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn user_data_is_the_heaacwaveinfo_tail_then_the_audio_specific_config() {
        assert_eq!(
            heaac_user_data(&[0x11, 0x90]),
            [0, 0, 0xfe, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x11, 0x90]
        );
    }

    #[test]
    fn the_input_type_describes_raw_aac_access_units_of_the_track() {
        ensure_media_foundation().unwrap();
        let media_type = aac_type(&config()).unwrap();
        unsafe {
            assert_eq!(
                media_type.GetGUID(&MF_MT_MAJOR_TYPE).unwrap(),
                MFMediaType_Audio
            );
            assert_eq!(
                media_type.GetGUID(&MF_MT_SUBTYPE).unwrap(),
                MFAudioFormat_AAC
            );
            assert_eq!(
                media_type
                    .GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND)
                    .unwrap(),
                RATE
            );
            assert_eq!(media_type.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS).unwrap(), 2);
            assert_eq!(media_type.GetUINT32(&MF_MT_AAC_PAYLOAD_TYPE).unwrap(), 0);
            assert_eq!(
                media_type
                    .GetUINT32(&MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION)
                    .unwrap(),
                0xfe
            );
        }
    }

    #[test]
    fn starts_streaming_with_the_offered_float_type_of_the_track() {
        let (transform, log) = fake(None, 0);
        let expected = transform.offered[2].clone();
        let decoder = Decoder::with_transform(transform, &config()).unwrap();
        assert_eq!(decoder.output_size, MIN_OUTPUT_BYTES);
        assert_eq!(decoder.sample_rate, RATE);
        assert_eq!(log.borrow().output_type, Some(expected));
        assert_eq!(
            log.borrow().messages,
            [
                MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
                MFT_MESSAGE_NOTIFY_START_OF_STREAM
            ]
        );
        drop(decoder);
        assert_eq!(
            log.borrow().messages.last(),
            Some(&MFT_MESSAGE_NOTIFY_END_STREAMING)
        );
    }

    #[test]
    fn offers_the_mft_larger_output_buffers_when_it_asks_for_them() {
        let decoder = Decoder::with_transform(fake(None, 65_536).0, &config()).unwrap();
        assert_eq!(decoder.output_size, 65_536);
    }

    #[test]
    fn decodes_and_flushes_through_the_mft() {
        let (transform, log) = fake(None, 0);
        let mut decoder = Decoder::with_transform(transform, &config()).unwrap();
        let mut out = Vec::new();
        decoder.decode(&[0x21, 0x10], 0, &mut out).unwrap();
        decoder.decode(&[0x21, 0x10], 1_024, &mut out).unwrap();
        // The fake holds its PCM back, as the real MFT does for the first unit.
        assert!(out.is_empty());
        assert_eq!(log.borrow().inputs, 2);
        decoder.reset().unwrap();
        assert_eq!(
            log.borrow().messages.last(),
            Some(&MFT_MESSAGE_COMMAND_FLUSH)
        );
    }

    #[test]
    fn an_mft_rejecting_the_track_is_unsupported() {
        assert_error(
            &start_error(Step::SetInput),
            ErrorKind::Unsupported,
            "the AAC decoder MFT rejected the track's configuration",
        );
    }

    #[test]
    fn an_mft_without_the_track_float_output_lists_what_it_offers() {
        let (mut transform, _) = fake(None, 0);
        transform.offered.pop();
        let error = Decoder::with_transform(transform, &config())
            .err()
            .expect("an MFT without float output started");
        assert_error(
            &error,
            ErrorKind::Unsupported,
            "the AAC decoder MFT offers no 48000 Hz 2-channel float output \
             (offered: 44100 Hz x 2 float, 48000 Hz x 2)",
        );
    }

    #[test]
    fn an_mft_refusing_float_output_is_unsupported() {
        assert_error(
            &start_error(Step::SetOutput),
            ErrorKind::Unsupported,
            "the AAC decoder MFT cannot output float PCM",
        );
    }

    #[test]
    fn an_mft_without_an_output_stream_is_an_error() {
        assert_error(
            &start_error(Step::OutputSize),
            ErrorKind::Codec,
            "the AAC decoder MFT has no output stream",
        );
    }

    #[test]
    fn an_mft_that_will_not_start_is_an_error() {
        for message in [
            MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
            MFT_MESSAGE_NOTIFY_START_OF_STREAM,
        ] {
            assert_error(
                &start_error(Step::Message(message)),
                ErrorKind::Codec,
                "the AAC decoder MFT would not start",
            );
        }
    }

    #[test]
    fn an_mft_refusing_an_access_unit_is_an_error() {
        let mut decoder = start(Some(Step::Input)).unwrap();
        let error = decoder
            .decode(&[0x21, 0x10], 0, &mut Vec::new())
            .unwrap_err();
        assert_error(
            &error,
            ErrorKind::Codec,
            "the AAC decoder MFT refused an access unit",
        );
    }

    #[test]
    fn an_mft_that_will_not_flush_is_an_error() {
        let mut decoder = start(Some(Step::Message(MFT_MESSAGE_COMMAND_FLUSH))).unwrap();
        assert_error(
            &decoder.reset().unwrap_err(),
            ErrorKind::Codec,
            "the AAC decoder MFT would not flush",
        );
    }

    #[test]
    fn no_installed_decoder_is_unsupported() {
        let error = activate_first::<FailingActivate>(&[]).unwrap_err();
        assert_error(
            &error,
            ErrorKind::Unsupported,
            "no Media Foundation AAC decoder is installed",
        );
    }

    #[test]
    fn a_decoder_that_will_not_activate_is_unsupported() {
        let error = activate_first(&[FailingActivate]).unwrap_err();
        assert_error(
            &error,
            ErrorKind::Unsupported,
            "could not activate the AAC decoder MFT",
        );
    }
}
