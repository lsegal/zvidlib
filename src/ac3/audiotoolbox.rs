//! macOS AudioToolbox backend for [`super::NativeAc3Decoder`]: AC-3
//! (`kAudioFormatAC3`) and E-AC-3 (`kAudioFormatEnhancedAC3`).
//!
//! Decodes through `AudioConverter` into interleaved 32-bit float PCM, in the
//! WAVE channel order FFmpeg's decoder also uses (L R C LFE, then the
//! surrounds), rather than AudioToolbox's own AC-3 order (L C R ...).
//!
//! AudioToolbox does not line its output up with the access units it is
//! given. Its first output after a reset leaves out the 256 frames of the
//! stream's first block, and every output comes [`OUTPUT_DELAY`] frames late:
//! the PCM handed back for an access unit is the last [`OUTPUT_DELAY`] frames of
//! the unit before it and all but the last [`OUTPUT_DELAY`] frames of its own.
//! Those frames depend only on the unit's own audio blocks, so
//! [`Decoder::decode`] gets them by decoding the same unit a second time and
//! keeping the start of that output. An AC-3 frame's first block overlaps the
//! previous frame's last, so each unit is decoded right after the unit before
//! it, from a reset converter, which keeps every call independent of the
//! order the caller decodes in.

use std::ffi::c_void;
use std::ptr;

use crate::aac_encoder::audiotoolbox::{
    AudioBufferList, AudioBufferStruct, AudioConverterDispose, AudioConverterFillComplexBuffer,
    AudioConverterGetProperty, AudioConverterGetPropertyInfo, AudioConverterNew, AudioConverterRef,
    AudioConverterReset, AudioStreamBasicDescription, AudioStreamPacketDescription,
    K_AUDIO_FORMAT_FLAG_IS_FLOAT, K_AUDIO_FORMAT_FLAG_IS_PACKED, K_AUDIO_FORMAT_LINEAR_PCM,
    NO_MORE_INPUT, OSStatus, fourcc, status_error,
};
use crate::{Error, ErrorKind, Result};

const K_AUDIO_FORMAT_AC3: u32 = fourcc(b"ac-3");
const K_AUDIO_FORMAT_ENHANCED_AC3: u32 = fourcc(b"ec-3");
const K_AUDIO_CONVERTER_OUTPUT_CHANNEL_LAYOUT: u32 = fourcc(b"ocl ");
const K_AUDIO_FORMAT_PROPERTY_CHANNEL_LAYOUT_FOR_TAG: u32 = fourcc(b"cmpl");
const K_AUDIO_CHANNEL_LAYOUT_TAG_USE_CHANNEL_DESCRIPTIONS: u32 = 0;
const K_AUDIO_CHANNEL_LAYOUT_TAG_USE_CHANNEL_BITMAP: u32 = 1 << 16;

/// The frames AudioToolbox's AC-3 and E-AC-3 decoders hold each access unit's
/// output back by; see the module documentation.
const OUTPUT_DELAY: usize = 32;

/// The most frames one AC-3 or E-AC-3 access unit decodes to: six blocks of
/// 256.
const MAX_FRAMES: usize = 1536;

#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    fn AudioFormatGetProperty(
        in_property_id: u32,
        in_specifier_size: u32,
        in_specifier: *const c_void,
        io_property_data_size: *mut u32,
        out_property_data: *mut c_void,
    ) -> OSStatus;
}

pub(super) struct Decoder {
    converter: AudioConverterRef,
    channels: usize,
    /// For each output channel, in WAVE order, the AudioToolbox channel it
    /// comes from; `None` until the converter has reported its layout.
    order: Option<Vec<usize>>,
    /// The access unit last decoded, whose last block the next unit's first
    /// overlaps; `None` when fresh or just reset.
    previous: Option<Vec<u8>>,
    scratch: Vec<f32>,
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
    pub(super) fn new(enhanced: bool, sample_rate: u32, channels: u16) -> Result<Self> {
        let name = if enhanced { "E-AC-3" } else { "AC-3" };
        if !(1..=8).contains(&channels) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!("{name} streams carry 1 to 8 channels, not {channels}"),
            ));
        }
        let channels = u32::from(channels);
        let source_format = AudioStreamBasicDescription {
            sample_rate: f64::from(sample_rate),
            format_id: if enhanced {
                K_AUDIO_FORMAT_ENHANCED_AC3
            } else {
                K_AUDIO_FORMAT_AC3
            },
            format_flags: 0,
            bytes_per_packet: 0,
            frames_per_packet: MAX_FRAMES as u32,
            bytes_per_frame: 0,
            channels_per_frame: channels,
            bits_per_channel: 0,
            reserved: 0,
        };
        let destination_format = AudioStreamBasicDescription {
            sample_rate: f64::from(sample_rate),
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
        let status =
            unsafe { AudioConverterNew(&source_format, &destination_format, &mut converter) };
        if status != 0 || converter.is_null() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "AudioToolbox has no {name} decoder for {channels} channels at \
                     {sample_rate} Hz (OSStatus {status})"
                ),
            ));
        }
        Ok(Self {
            converter,
            channels: channels as usize,
            order: None,
            previous: None,
            scratch: Vec::new(),
        })
    }

    /// Decodes one access unit of `frames` frames, appending its interleaved
    /// PCM, in WAVE channel order, to `out`.
    pub(super) fn decode(&mut self, data: &[u8], frames: usize, out: &mut Vec<f32>) -> Result<()> {
        if frames <= OUTPUT_DELAY || frames > MAX_FRAMES {
            return Err(Error::new(
                ErrorKind::Codec,
                format!("an AC-3 access unit cannot decode to {frames} frames"),
            ));
        }
        self.reset_converter()?;
        let mut scratch = std::mem::take(&mut self.scratch);
        let result = self.decode_aligned(data, frames, &mut scratch, out);
        self.scratch = scratch;
        result?;
        let mut previous = self.previous.take().unwrap_or_default();
        previous.clear();
        previous.extend_from_slice(data);
        self.previous = Some(previous);
        Ok(())
    }

    fn decode_aligned(
        &mut self,
        data: &[u8],
        frames: usize,
        scratch: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let channels = self.channels;
        if let Some(previous) = self.previous.take() {
            scratch.clear();
            let fed = self.feed(&previous, scratch);
            self.previous = Some(previous);
            fed?;
        }
        // All but the last `OUTPUT_DELAY` frames, the leading ones missing
        // after a reset given back as the silence a decoder starting from
        // nothing produces.
        scratch.clear();
        self.feed(data, scratch)?;
        let head = frames - OUTPUT_DELAY;
        let decoded = scratch.len() / channels;
        let start = out.len();
        out.resize(start + head.saturating_sub(decoded) * channels, 0.0);
        out.extend_from_slice(&scratch[decoded.saturating_sub(head) * channels..]);
        // The last `OUTPUT_DELAY` frames, from the same unit decoded again.
        scratch.clear();
        self.feed(data, scratch)?;
        if scratch.len() < OUTPUT_DELAY * channels {
            return Err(Error::new(
                ErrorKind::Codec,
                "AudioToolbox returned too little PCM for an AC-3 access unit",
            ));
        }
        out.extend_from_slice(&scratch[..OUTPUT_DELAY * channels]);
        self.reorder(&mut out[start..])
    }

    /// Hands the converter one access unit and appends the PCM it returns.
    fn feed(&mut self, data: &[u8], out: &mut Vec<f32>) -> Result<()> {
        let mut input = PendingPacket {
            data: data.as_ptr(),
            description: AudioStreamPacketDescription {
                start_offset: 0,
                variable_frames_in_packet: 0,
                data_byte_size: u32::try_from(data.len()).map_err(|_| {
                    Error::new(ErrorKind::ResourceLimit, "AC-3 access unit is too large")
                })?,
            },
            channels: self.channels as u32,
            consumed: false,
        };
        let start = out.len();
        // Room for more than a unit's frames, so a converter that returns its
        // held-back frames together with a unit's is never cut short.
        let capacity = 2 * MAX_FRAMES * self.channels;
        out.resize(start + capacity, 0.0);
        let mut frames = (2 * MAX_FRAMES) as u32;
        let mut buffer_list = AudioBufferList {
            number_buffers: 1,
            buffers: [AudioBufferStruct {
                number_channels: self.channels as u32,
                data_byte_size: (capacity * std::mem::size_of::<f32>()) as u32,
                data: out[start..].as_mut_ptr().cast(),
            }],
        };
        let status = unsafe {
            AudioConverterFillComplexBuffer(
                self.converter,
                input_proc,
                (&raw mut input).cast(),
                &mut frames,
                &mut buffer_list,
                ptr::null_mut(),
            )
        };
        out.truncate(start + frames as usize * self.channels);
        if status != 0 && status != NO_MORE_INPUT {
            return Err(Error::new(
                ErrorKind::Codec,
                format!("malformed AC-3 access unit (OSStatus {status})"),
            ));
        }
        Ok(())
    }

    /// Puts `samples` into WAVE channel order.
    fn reorder(&mut self, samples: &mut [f32]) -> Result<()> {
        if self.order.is_none() {
            let labels = self.output_labels()?;
            let order = wave_order(&labels).filter(|order| order.len() == self.channels);
            self.order = Some(order.unwrap_or_else(|| (0..self.channels).collect()));
        }
        let order = self.order.as_deref().unwrap_or_default();
        if order
            .iter()
            .enumerate()
            .all(|(index, &source)| index == source)
        {
            return Ok(());
        }
        let mut frame = [0.0f32; 8];
        for chunk in samples.chunks_exact_mut(self.channels) {
            frame[..self.channels].copy_from_slice(chunk);
            for (sample, &source) in chunk.iter_mut().zip(order) {
                *sample = frame[source];
            }
        }
        Ok(())
    }

    /// The channel labels of the converter's output, in its channel order.
    fn output_labels(&self) -> Result<Vec<u32>> {
        let mut size = 0u32;
        let mut writable = 0u8;
        let status = unsafe {
            AudioConverterGetPropertyInfo(
                self.converter,
                K_AUDIO_CONVERTER_OUTPUT_CHANNEL_LAYOUT,
                &mut size,
                &mut writable,
            )
        };
        if status != 0 || (size as usize) < CHANNEL_LAYOUT_HEADER {
            // No layout reported: keep AudioToolbox's order.
            return Ok(Vec::new());
        }
        let mut layout = vec![0u32; (size as usize).div_ceil(4)];
        let status = unsafe {
            AudioConverterGetProperty(
                self.converter,
                K_AUDIO_CONVERTER_OUTPUT_CHANNEL_LAYOUT,
                &mut size,
                layout.as_mut_ptr().cast(),
            )
        };
        if status != 0 {
            return Err(status_error(
                status,
                "AudioToolbox could not report the AC-3 channel layout",
            ));
        }
        let tag = layout[0];
        if tag == K_AUDIO_CHANNEL_LAYOUT_TAG_USE_CHANNEL_DESCRIPTIONS {
            return Ok(layout_labels(&layout));
        }
        if tag == K_AUDIO_CHANNEL_LAYOUT_TAG_USE_CHANNEL_BITMAP {
            return Ok(Vec::new());
        }
        // A predefined layout: have AudioToolbox spell out its channels.
        let mut size = (CHANNEL_LAYOUT_HEADER + 8 * CHANNEL_DESCRIPTION) as u32;
        let mut expanded = vec![0u32; size as usize / 4];
        let status = unsafe {
            AudioFormatGetProperty(
                K_AUDIO_FORMAT_PROPERTY_CHANNEL_LAYOUT_FOR_TAG,
                4,
                (&raw const tag).cast(),
                &mut size,
                expanded.as_mut_ptr().cast(),
            )
        };
        if status != 0 {
            return Ok(Vec::new());
        }
        Ok(layout_labels(&expanded))
    }

    fn reset_converter(&mut self) -> Result<()> {
        let status: OSStatus = unsafe { AudioConverterReset(self.converter) };
        if status == 0 {
            Ok(())
        } else {
            Err(status_error(
                status,
                "AudioConverterReset could not reset the AC-3 decoder",
            ))
        }
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.previous = None;
        self.reset_converter()
    }
}

/// The bytes of an `AudioChannelLayout` before its descriptions: the tag, the
/// bitmap and the description count.
const CHANNEL_LAYOUT_HEADER: usize = 12;
/// The bytes of one `AudioChannelDescription`: label, flags and three
/// coordinates.
const CHANNEL_DESCRIPTION: usize = 20;

/// The labels of an `AudioChannelLayout` read as 32-bit words.
fn layout_labels(layout: &[u32]) -> Vec<u32> {
    let count = layout.get(2).copied().unwrap_or(0) as usize;
    (0..count)
        .map_while(|index| layout.get(3 + index * CHANNEL_DESCRIPTION / 4).copied())
        .collect()
}

/// For each channel in WAVE order, which of the channels labeled `labels`
/// (AudioToolbox `AudioChannelLabel`s) it is; `None` unless every label is
/// one AC-3 or E-AC-3 can carry and appears once.
fn wave_order(labels: &[u32]) -> Option<Vec<usize>> {
    let mut ranked = labels
        .iter()
        .enumerate()
        .map(|(index, &label)| wave_rank(label).map(|rank| (rank, index)))
        .collect::<Option<Vec<_>>>()?;
    ranked.sort_unstable();
    if ranked.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return None;
    }
    Some(ranked.into_iter().map(|(_, index)| index).collect())
}

/// Where a channel goes in WAVE (`WAVEFORMATEXTENSIBLE`) channel order, which
/// FFmpeg's decoders follow: front left, right and center, LFE, back left and
/// right, front left and right of center, back center, side left and right.
fn wave_rank(label: u32) -> Option<u8> {
    Some(match label {
        1 => 0,       // Left
        2 => 1,       // Right
        3 => 2,       // Center
        4 => 3,       // LFEScreen
        33 => 4,      // RearSurroundLeft
        34 => 5,      // RearSurroundRight
        7 => 6,       // LeftCenter
        8 => 7,       // RightCenter
        9 => 8,       // CenterSurround
        5 | 10 => 9,  // LeftSurround, LeftSurroundDirect
        6 | 11 => 10, // RightSurround, RightSurroundDirect
        _ => return None,
    })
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
    // Safety: `in_user_data` is the `&mut PendingPacket` `Decoder::feed`
    // passed to `AudioConverterFillComplexBuffer` for the duration of that
    // call, and this callback only runs synchronously within it.
    let state = unsafe { &mut *in_user_data.cast::<PendingPacket>() };
    unsafe {
        (*io_data).number_buffers = 1;
        (*io_data).buffers[0].number_channels = state.channels;
    }
    if state.consumed {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_order_moves_the_center_and_lfe_ahead_of_the_surrounds() {
        // AudioToolbox's AC-3 5.1 layout, MPEG_5_1_C: L C R Ls Rs LFE.
        assert_eq!(
            wave_order(&[1, 3, 2, 5, 6, 4]),
            Some(vec![0, 2, 1, 5, 3, 4])
        );
        // E-AC-3 7.1: L C R Ls Rs Lrs Rrs LFE.
        assert_eq!(
            wave_order(&[1, 3, 2, 5, 6, 33, 34, 4]),
            Some(vec![0, 2, 1, 7, 5, 6, 3, 4])
        );
        assert_eq!(wave_order(&[1, 2]), Some(vec![0, 1]));
    }

    #[test]
    fn wave_order_refuses_unknown_and_repeated_labels() {
        assert_eq!(wave_order(&[1, 2, 42]), None);
        assert_eq!(wave_order(&[1, 1]), None);
    }

    #[test]
    fn layout_labels_reads_each_description_label() {
        let mut layout = vec![0u32, 0, 2];
        layout.extend([3, 0, 0, 0, 0]);
        layout.extend([4, 0, 0, 0, 0]);
        assert_eq!(layout_labels(&layout), [3, 4]);
    }
}
