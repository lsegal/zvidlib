//! macOS AudioToolbox AAC backend for [`super::NativeAacDecoder`]: AAC-LC,
//! HE-AAC v1 and HE-AAC v2.
//!
//! Decodes through `AudioConverter`, configured from the track's
//! `AudioSpecificConfig` as its decompression magic cookie, into interleaved
//! 32-bit float PCM. Each [`Decoder::decode`] call hands the converter exactly
//! one access unit, with its `AudioStreamPacketDescription`, through
//! [`input_proc`], and asks for the 1024 frames it decodes to, or 2048 for
//! HE-AAC.

use std::ffi::c_void;
use std::ptr;

use crate::aac_encoder::audiotoolbox::{
    AudioBufferList, AudioBufferStruct, AudioConverterDispose, AudioConverterFillComplexBuffer,
    AudioConverterNew, AudioConverterRef, AudioConverterReset, AudioConverterSetProperty,
    AudioStreamBasicDescription, AudioStreamPacketDescription, InputProc,
    K_AUDIO_FORMAT_FLAG_IS_FLOAT, K_AUDIO_FORMAT_FLAG_IS_PACKED, K_AUDIO_FORMAT_LINEAR_PCM,
    K_AUDIO_FORMAT_MPEG4_AAC, NO_MORE_INPUT, OSStatus, fourcc, status_error,
};
use crate::{AacTrackConfig, Error, ErrorKind, Result};

const K_AUDIO_CONVERTER_DECOMPRESSION_MAGIC_COOKIE: u32 = fourcc(b"dmgc");
const K_AUDIO_FORMAT_MPEG4_AAC_HE: u32 = fourcc(b"aach");
const K_AUDIO_FORMAT_MPEG4_AAC_HE_V2: u32 = fourcc(b"aacp");

/// The `AudioConverter` calls the decoder makes. Production code always uses
/// [`AUDIO_TOOLBOX`]; tests swap single entries for stand-ins to reach the
/// `OSStatus` failures AudioToolbox never returns for a well-formed stream.
#[derive(Clone, Copy)]
struct Toolbox {
    new: unsafe extern "C" fn(
        *const AudioStreamBasicDescription,
        *const AudioStreamBasicDescription,
        *mut AudioConverterRef,
    ) -> OSStatus,
    set_property: unsafe extern "C" fn(AudioConverterRef, u32, u32, *const c_void) -> OSStatus,
    fill_complex_buffer: unsafe extern "C" fn(
        AudioConverterRef,
        InputProc,
        *mut c_void,
        *mut u32,
        *mut AudioBufferList,
        *mut AudioStreamPacketDescription,
    ) -> OSStatus,
    reset: unsafe extern "C" fn(AudioConverterRef) -> OSStatus,
}

const AUDIO_TOOLBOX: Toolbox = Toolbox {
    new: AudioConverterNew,
    set_property: AudioConverterSetProperty,
    fill_complex_buffer: AudioConverterFillComplexBuffer,
    reset: AudioConverterReset,
};

pub(super) struct Decoder {
    toolbox: Toolbox,
    converter: AudioConverterRef,
    channels: u32,
    /// The frames each access unit decodes to.
    frame_length: u32,
    /// Whether nothing has been decoded since the converter was created or
    /// reset; see [`Decoder::decode`].
    fresh: bool,
}

// The raw `AudioConverterRef` is only ever touched from the thread driving this
// decoder, synchronously and one call at a time, so there is nothing here for
// another thread to race with even though the pointer itself carries no such
// guarantee.
unsafe impl Send for Decoder {}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe {
            AudioConverterDispose(self.converter);
        }
    }
}

impl Decoder {
    pub(super) fn new(config: &AacTrackConfig) -> Result<Self> {
        Self::with_toolbox(config, AUDIO_TOOLBOX)
    }

    fn with_toolbox(config: &AacTrackConfig, toolbox: Toolbox) -> Result<Self> {
        let channels = u32::from(config.channels);
        let frame_length = config.frame_length();
        let format_id = if config.has_ps() {
            K_AUDIO_FORMAT_MPEG4_AAC_HE_V2
        } else if config.has_sbr() {
            K_AUDIO_FORMAT_MPEG4_AAC_HE
        } else {
            K_AUDIO_FORMAT_MPEG4_AAC
        };
        let source_format = AudioStreamBasicDescription {
            sample_rate: f64::from(config.sample_rate),
            format_id,
            format_flags: 0,
            bytes_per_packet: 0,
            frames_per_packet: frame_length,
            bytes_per_frame: 0,
            channels_per_frame: channels,
            bits_per_channel: 0,
            reserved: 0,
        };
        let destination_format = AudioStreamBasicDescription {
            sample_rate: f64::from(config.sample_rate),
            format_id: K_AUDIO_FORMAT_LINEAR_PCM,
            format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
            bytes_per_packet: 4 * channels,
            frames_per_packet: 1,
            bytes_per_frame: 4 * channels,
            channels_per_frame: channels,
            bits_per_channel: 32,
            reserved: 0,
        };
        let mut converter: AudioConverterRef = ptr::null_mut();
        let status = unsafe { (toolbox.new)(&source_format, &destination_format, &mut converter) };
        if status != 0 || converter.is_null() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!("AudioConverterNew could not create an AAC decoder (OSStatus {status})"),
            ));
        }
        // Owned from here, so an error below still disposes of it.
        let decoder = Self {
            toolbox,
            converter,
            channels,
            frame_length,
            fresh: true,
        };
        let cookie = magic_cookie(&config.audio_specific_config);
        let status = unsafe {
            (toolbox.set_property)(
                decoder.converter,
                K_AUDIO_CONVERTER_DECOMPRESSION_MAGIC_COOKIE,
                u32::try_from(cookie.len()).unwrap_or(u32::MAX),
                cookie.as_ptr().cast(),
            )
        };
        if status != 0 {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!("AudioToolbox rejected the AAC configuration (OSStatus {status})"),
            ));
        }
        Ok(decoder)
    }

    /// Decodes one access unit, appending its interleaved PCM to `out`. The
    /// converter keeps its own stream position, so `_position` is unused.
    ///
    /// AudioToolbox's HE-AAC decoder drops its own delay, the 962 frames its
    /// SBR filter banks hold back, so the first access unit after a reset
    /// comes out that much short and every later one that much early. Other
    /// decoders, FFmpeg's among them, keep the delay, and an HE-AAC track's
    /// edit list counts it in the priming it trims. So the missing leading
    /// frames are given back as the silence a decoder starting from nothing
    /// produces, which puts every later frame back in its access unit's
    /// indexed interval.
    pub(super) fn decode(&mut self, data: &[u8], _position: u64, out: &mut Vec<f32>) -> Result<()> {
        let mut input = PendingPacket {
            data: data.as_ptr(),
            description: AudioStreamPacketDescription {
                start_offset: 0,
                variable_frames_in_packet: 0,
                data_byte_size: access_unit_size(data.len())?,
            },
            channels: self.channels,
            consumed: false,
        };
        let start = out.len();
        let capacity = self.frame_length as usize * self.channels as usize;
        out.resize(start + capacity, 0.0);
        let mut frames = self.frame_length;
        let mut buffer_list = AudioBufferList {
            number_buffers: 1,
            buffers: [AudioBufferStruct {
                number_channels: self.channels,
                data_byte_size: u32::try_from(capacity * std::mem::size_of::<f32>())
                    .unwrap_or(u32::MAX),
                data: out[start..].as_mut_ptr().cast(),
            }],
        };
        let status = unsafe {
            (self.toolbox.fill_complex_buffer)(
                self.converter,
                input_proc,
                (&raw mut input).cast(),
                &mut frames,
                &mut buffer_list,
                ptr::null_mut(),
            )
        };
        out.truncate(start + frames as usize * self.channels as usize);
        if status != 0 && status != NO_MORE_INPUT {
            return Err(Error::new(
                ErrorKind::Codec,
                format!("malformed AAC access unit (OSStatus {status})"),
            ));
        }
        if std::mem::take(&mut self.fresh) && frames < self.frame_length {
            let missing = (self.frame_length - frames) as usize * self.channels as usize;
            out.splice(start..start, std::iter::repeat_n(0.0, missing));
        }
        Ok(())
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.fresh = true;
        let status: OSStatus = unsafe { (self.toolbox.reset)(self.converter) };
        if status == 0 {
            Ok(())
        } else {
            Err(status_error(
                status,
                "AudioConverterReset could not reset the AAC decoder",
            ))
        }
    }
}

/// An access unit's size as the `u32` its packet description carries.
fn access_unit_size(len: usize) -> Result<u32> {
    u32::try_from(len)
        .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AAC access unit is too large"))
}

/// The single access unit offered to [`input_proc`] for one
/// `AudioConverterFillComplexBuffer` call. The description lives here so the
/// pointer handed back to the converter stays valid for the whole call.
struct PendingPacket {
    data: *const u8,
    description: AudioStreamPacketDescription,
    channels: u32,
    consumed: bool,
}

extern "C" fn input_proc(
    _converter: AudioConverterRef,
    io_number_data_packets: *mut u32,
    io_data: *mut AudioBufferList,
    out_data_packet_description: *mut *mut AudioStreamPacketDescription,
    in_user_data: *mut c_void,
) -> OSStatus {
    // Safety: `in_user_data` is the `&mut PendingPacket` `Decoder::decode`
    // passed to `AudioConverterFillComplexBuffer` for the duration of that
    // call, and this callback only runs synchronously within it.
    let state = unsafe { &mut *in_user_data.cast::<PendingPacket>() };
    unsafe {
        (*io_data).number_buffers = 1;
        (*io_data).buffers[0].number_channels = state.channels;
    }
    if state.consumed {
        // The one access unit has been handed over; asking for another is how
        // the converter learns this call has no more input.
        unsafe {
            *io_number_data_packets = 0;
            (*io_data).buffers[0].data_byte_size = 0;
            (*io_data).buffers[0].data = ptr::null_mut();
            if !out_data_packet_description.is_null() {
                *out_data_packet_description = ptr::null_mut();
            }
        }
        return NO_MORE_INPUT;
    }
    state.consumed = true;
    unsafe {
        *io_number_data_packets = 1;
        (*io_data).buffers[0].data_byte_size = state.description.data_byte_size;
        (*io_data).buffers[0].data = state.data.cast_mut().cast();
        if !out_data_packet_description.is_null() {
            *out_data_packet_description = &raw mut state.description;
        }
    }
    0
}

/// The decompression magic cookie AudioToolbox takes for MPEG-4 AAC: an
/// `ES_Descriptor` wrapping the `AudioSpecificConfig` (ISO/IEC 14496-1
/// 7.2.6.5), the same contents an MP4 `esds` box carries after its version.
fn magic_cookie(audio_specific_config: &[u8]) -> Vec<u8> {
    let specific = descriptor(0x05, audio_specific_config);
    // objectTypeIndication 0x40 (MPEG-4 audio), streamType 5 (audio) shifted
    // with the reserved bit, then a zero buffer size and bit rates.
    let mut decoder_config = vec![0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    decoder_config.extend_from_slice(&specific);
    let mut es = vec![0, 0, 0];
    es.extend_from_slice(&descriptor(0x04, &decoder_config));
    descriptor(0x03, &es)
}

/// A descriptor with its size in the four-byte expandable form.
fn descriptor(tag: u8, body: &[u8]) -> Vec<u8> {
    let size = body.len() as u32;
    let mut out = vec![
        tag,
        0x80 | ((size >> 21) & 0x7f) as u8,
        0x80 | ((size >> 14) & 0x7f) as u8,
        0x80 | ((size >> 7) & 0x7f) as u8,
        (size & 0x7f) as u8,
    ];
    out.extend_from_slice(body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const K_AUDIO_CONVERTER_ERR_UNSPECIFIED: OSStatus = fourcc(b"what") as OSStatus;
    const K_AUDIO_PARAM_ERR: OSStatus = -50;

    fn lc_config() -> AacTrackConfig {
        AacTrackConfig {
            audio_object_type: 2,
            sample_rate: 48_000,
            channels: 2,
            audio_specific_config: vec![0x11, 0x90],
        }
    }

    unsafe extern "C" fn new_fails(
        _source: *const AudioStreamBasicDescription,
        _destination: *const AudioStreamBasicDescription,
        _converter: *mut AudioConverterRef,
    ) -> OSStatus {
        K_AUDIO_PARAM_ERR
    }

    unsafe extern "C" fn new_succeeds_without_a_converter(
        _source: *const AudioStreamBasicDescription,
        _destination: *const AudioStreamBasicDescription,
        _converter: *mut AudioConverterRef,
    ) -> OSStatus {
        0
    }

    unsafe extern "C" fn set_property_fails(
        _converter: AudioConverterRef,
        _property: u32,
        _size: u32,
        _data: *const c_void,
    ) -> OSStatus {
        K_AUDIO_CONVERTER_ERR_UNSPECIFIED
    }

    unsafe extern "C" fn fill_complex_buffer_fails(
        _converter: AudioConverterRef,
        _input: InputProc,
        _user_data: *mut c_void,
        frames: *mut u32,
        _output: *mut AudioBufferList,
        _descriptions: *mut AudioStreamPacketDescription,
    ) -> OSStatus {
        unsafe { *frames = 0 };
        K_AUDIO_CONVERTER_ERR_UNSPECIFIED
    }

    unsafe extern "C" fn reset_fails(_converter: AudioConverterRef) -> OSStatus {
        K_AUDIO_CONVERTER_ERR_UNSPECIFIED
    }

    #[test]
    fn new_reports_a_converter_audio_toolbox_cannot_create_as_unsupported() {
        for new in [
            new_fails as unsafe extern "C" fn(_, _, _) -> _,
            new_succeeds_without_a_converter,
        ] {
            let toolbox = Toolbox {
                new,
                ..AUDIO_TOOLBOX
            };
            let error = Decoder::with_toolbox(&lc_config(), toolbox)
                .err()
                .expect("decoder created without a converter");
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
            assert!(error.to_string().contains("AudioConverterNew"), "{error}");
        }
    }

    #[test]
    fn new_reports_a_rejected_magic_cookie_as_unsupported() {
        let toolbox = Toolbox {
            set_property: set_property_fails,
            ..AUDIO_TOOLBOX
        };
        let error = Decoder::with_toolbox(&lc_config(), toolbox)
            .err()
            .expect("rejected configuration accepted");
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
        let message = error.to_string();
        assert!(
            message.contains("rejected the AAC configuration"),
            "{message}"
        );
        assert!(
            message.contains(&K_AUDIO_CONVERTER_ERR_UNSPECIFIED.to_string()),
            "{message}"
        );
    }

    #[test]
    fn decode_reports_a_converter_failure_and_leaves_the_output_untouched() {
        let toolbox = Toolbox {
            fill_complex_buffer: fill_complex_buffer_fails,
            ..AUDIO_TOOLBOX
        };
        let mut decoder = Decoder::with_toolbox(&lc_config(), toolbox).unwrap();
        let mut out = vec![0.5; 4];
        let error = decoder.decode(&[0x21, 0x10], 0, &mut out).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec, "{error}");
        assert!(
            error.to_string().contains("malformed AAC access unit"),
            "{error}"
        );
        assert_eq!(out, [0.5; 4]);
    }

    #[test]
    fn reset_reports_a_converter_failure() {
        let toolbox = Toolbox {
            reset: reset_fails,
            ..AUDIO_TOOLBOX
        };
        let mut decoder = Decoder::with_toolbox(&lc_config(), toolbox).unwrap();
        let error = decoder.reset().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec, "{error}");
        assert!(error.to_string().contains("AudioConverterReset"), "{error}");
    }

    #[test]
    fn access_units_past_the_packet_description_size_limit_are_rejected() {
        assert_eq!(access_unit_size(0).unwrap(), 0);
        assert_eq!(access_unit_size(u32::MAX as usize).unwrap(), u32::MAX);
        let error = access_unit_size(u32::MAX as usize + 1).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit, "{error}");
    }

    #[test]
    fn input_proc_offers_one_access_unit_without_a_description_slot() {
        let data = [1u8, 2, 3];
        let mut state = PendingPacket {
            data: data.as_ptr(),
            description: AudioStreamPacketDescription {
                start_offset: 0,
                variable_frames_in_packet: 0,
                data_byte_size: 3,
            },
            channels: 2,
            consumed: false,
        };
        let mut buffers = AudioBufferList {
            number_buffers: 0,
            buffers: [AudioBufferStruct {
                number_channels: 0,
                data_byte_size: 0,
                data: ptr::null_mut(),
            }],
        };
        let mut packets = 0;
        let status = input_proc(
            ptr::null_mut(),
            &mut packets,
            &mut buffers,
            ptr::null_mut(),
            (&raw mut state).cast(),
        );
        assert_eq!(status, 0);
        assert_eq!(packets, 1);
        assert_eq!(buffers.number_buffers, 1);
        assert_eq!(buffers.buffers[0].number_channels, 2);
        assert_eq!(buffers.buffers[0].data_byte_size, 3);
        assert_eq!(buffers.buffers[0].data.cast_const().cast(), data.as_ptr());
        assert!(state.consumed);

        let status = input_proc(
            ptr::null_mut(),
            &mut packets,
            &mut buffers,
            ptr::null_mut(),
            (&raw mut state).cast(),
        );
        assert_eq!(status, NO_MORE_INPUT);
        assert_eq!(packets, 0);
        assert_eq!(buffers.buffers[0].data_byte_size, 0);
        assert!(buffers.buffers[0].data.is_null());

        // Asked again with a description slot, the callback clears it rather
        // than leaving the converter a stale description.
        let mut description: *mut AudioStreamPacketDescription = &raw mut state.description;
        let status = input_proc(
            ptr::null_mut(),
            &mut packets,
            &mut buffers,
            &mut description,
            (&raw mut state).cast(),
        );
        assert_eq!(status, NO_MORE_INPUT);
        assert!(description.is_null());
    }

    #[test]
    fn magic_cookie_wraps_the_audio_specific_config_in_an_es_descriptor() {
        assert_eq!(
            magic_cookie(&[0x11, 0x90]),
            [
                0x03, 0x80, 0x80, 0x80, 0x1c, 0, 0, 0, //
                0x04, 0x80, 0x80, 0x80, 0x14, //
                0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
                0x05, 0x80, 0x80, 0x80, 0x02, 0x11, 0x90,
            ]
        );
    }
}
