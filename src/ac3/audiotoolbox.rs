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

use super::channel_layout::{
    CHANNEL_DESCRIPTION, CHANNEL_LAYOUT_HEADER, layout_labels, wave_order,
};
use super::native::PlatformDecoder;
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

/// The AudioToolbox calls [`Decoder`] makes, over one `AudioConverter`. A
/// trait so the unit tests can stand in for the converter and drive the
/// `OSStatus` failures a real one does not produce on demand.
pub(super) trait Converter {
    /// `AudioConverterReset`.
    fn reset(&mut self) -> OSStatus;
    /// `AudioConverterFillComplexBuffer`, pulling `input` through
    /// [`input_proc`].
    fn fill(
        &mut self,
        input: &mut PendingPacket,
        frames: &mut u32,
        buffers: &mut AudioBufferList,
    ) -> OSStatus;
    /// `AudioConverterGetPropertyInfo` of the output channel layout: its
    /// size in bytes.
    fn output_layout_size(&self, size: &mut u32) -> OSStatus;
    /// `AudioConverterGetProperty` of the output channel layout.
    fn output_layout(&self, size: &mut u32, layout: &mut [u32]) -> OSStatus;
    /// `AudioFormatGetProperty` expanding a predefined layout `tag` into
    /// channel descriptions.
    fn layout_for_tag(&self, tag: u32, size: &mut u32, layout: &mut [u32]) -> OSStatus;
}

/// A real `AudioConverter`, disposed of on drop.
pub(super) struct AudioConverter(AudioConverterRef);

// The raw `AudioConverterRef` is only ever touched from the thread driving its
// decoder, synchronously and one call at a time, so there is nothing here for
// another thread to race with even though the pointer itself carries no such
// guarantee.
unsafe impl Send for AudioConverter {}

impl Drop for AudioConverter {
    fn drop(&mut self) {
        unsafe {
            AudioConverterDispose(self.0);
        }
    }
}

impl AudioConverter {
    fn open(
        source: &AudioStreamBasicDescription,
        destination: &AudioStreamBasicDescription,
    ) -> std::result::Result<Self, OSStatus> {
        let mut converter: AudioConverterRef = ptr::null_mut();
        let status = unsafe { AudioConverterNew(source, destination, &mut converter) };
        if status != 0 || converter.is_null() {
            return Err(status);
        }
        Ok(Self(converter))
    }
}

impl Converter for AudioConverter {
    fn reset(&mut self) -> OSStatus {
        unsafe { AudioConverterReset(self.0) }
    }

    fn fill(
        &mut self,
        input: &mut PendingPacket,
        frames: &mut u32,
        buffers: &mut AudioBufferList,
    ) -> OSStatus {
        unsafe {
            AudioConverterFillComplexBuffer(
                self.0,
                input_proc,
                ptr::from_mut(input).cast(),
                frames,
                buffers,
                ptr::null_mut(),
            )
        }
    }

    fn output_layout_size(&self, size: &mut u32) -> OSStatus {
        let mut writable = 0u8;
        unsafe {
            AudioConverterGetPropertyInfo(
                self.0,
                K_AUDIO_CONVERTER_OUTPUT_CHANNEL_LAYOUT,
                size,
                &mut writable,
            )
        }
    }

    fn output_layout(&self, size: &mut u32, layout: &mut [u32]) -> OSStatus {
        unsafe {
            AudioConverterGetProperty(
                self.0,
                K_AUDIO_CONVERTER_OUTPUT_CHANNEL_LAYOUT,
                size,
                layout.as_mut_ptr().cast(),
            )
        }
    }

    fn layout_for_tag(&self, tag: u32, size: &mut u32, layout: &mut [u32]) -> OSStatus {
        unsafe {
            AudioFormatGetProperty(
                K_AUDIO_FORMAT_PROPERTY_CHANNEL_LAYOUT_FOR_TAG,
                4,
                (&raw const tag).cast(),
                size,
                layout.as_mut_ptr().cast(),
            )
        }
    }
}

pub(super) struct Decoder<C = AudioConverter> {
    converter: C,
    channels: usize,
    /// For each output channel, in WAVE order, the AudioToolbox channel it
    /// comes from; `None` until the converter has reported its layout.
    order: Option<Vec<usize>>,
    /// The access unit last decoded, whose last block the next unit's first
    /// overlaps; `None` when fresh or just reset.
    previous: Option<Vec<u8>>,
    scratch: Vec<f32>,
}

impl Decoder {
    pub(super) fn new(enhanced: bool, sample_rate: u32, channels: u16) -> Result<Self> {
        Self::with_converter(enhanced, sample_rate, channels, AudioConverter::open)
    }
}

impl<C: Converter> Decoder<C> {
    /// A decoder over the converter `open` creates from the source and
    /// destination formats, or fails to with an `OSStatus`.
    fn with_converter(
        enhanced: bool,
        sample_rate: u32,
        channels: u16,
        open: impl FnOnce(
            &AudioStreamBasicDescription,
            &AudioStreamBasicDescription,
        ) -> std::result::Result<C, OSStatus>,
    ) -> Result<Self> {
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
        let converter = open(&source_format, &destination_format).map_err(|status| {
            Error::new(
                ErrorKind::Unsupported,
                format!(
                    "AudioToolbox has no {name} decoder for {channels} channels at \
                     {sample_rate} Hz (OSStatus {status})"
                ),
            )
        })?;
        Ok(Self {
            converter,
            channels: channels as usize,
            order: None,
            previous: None,
            scratch: Vec::new(),
        })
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
                data_byte_size: packet_size(data.len())?,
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
        let status = self
            .converter
            .fill(&mut input, &mut frames, &mut buffer_list);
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
        let status = self.converter.output_layout_size(&mut size);
        if status != 0 || (size as usize) < CHANNEL_LAYOUT_HEADER {
            // No layout reported: keep AudioToolbox's order.
            return Ok(Vec::new());
        }
        let mut layout = vec![0u32; (size as usize).div_ceil(4)];
        let status = self.converter.output_layout(&mut size, &mut layout);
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
        let status = self.converter.layout_for_tag(tag, &mut size, &mut expanded);
        if status != 0 {
            return Ok(Vec::new());
        }
        Ok(layout_labels(&expanded))
    }

    fn reset_converter(&mut self) -> Result<()> {
        let status = self.converter.reset();
        if status == 0 {
            Ok(())
        } else {
            Err(status_error(
                status,
                "AudioConverterReset could not reset the AC-3 decoder",
            ))
        }
    }
}

impl<C: Converter> PlatformDecoder for Decoder<C> {
    /// Decodes one access unit of `frames` frames, appending its interleaved
    /// PCM, in WAVE channel order, to `out`.
    fn decode(&mut self, data: &[u8], frames: usize, out: &mut Vec<f32>) -> Result<()> {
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

    fn reset(&mut self) -> Result<()> {
        self.previous = None;
        self.reset_converter()
    }
}

/// An access unit's size as an `AudioStreamPacketDescription` holds it.
fn packet_size(len: usize) -> Result<u32> {
    u32::try_from(len)
        .map_err(|_| Error::new(ErrorKind::ResourceLimit, "AC-3 access unit is too large"))
}

/// The single access unit offered to [`input_proc`] for one
/// `AudioConverterFillComplexBuffer` call. The description lives here so the
/// pointer handed back to the converter stays valid for the whole call.
pub(super) struct PendingPacket {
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
    // Safety: `in_user_data` is the `&mut PendingPacket` `AudioConverter::fill`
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
    use std::collections::VecDeque;

    const LEFT: u32 = 1;
    const RIGHT: u32 = 2;
    const CENTER: u32 = 3;

    /// A stand-in converter whose every call answers as the test sets up.
    /// Each fill writes `frames` frames whose samples are their channel
    /// index, so a reordering shows in the output.
    struct FakeConverter {
        channels: usize,
        reset_status: OSStatus,
        fills: VecDeque<(u32, OSStatus)>,
        fill_calls: usize,
        layout_size: (u32, OSStatus),
        layout: (Vec<u32>, OSStatus),
        expanded: (Vec<u32>, OSStatus),
    }

    impl FakeConverter {
        fn new(channels: usize) -> Self {
            Self {
                channels,
                reset_status: 0,
                fills: VecDeque::new(),
                fill_calls: 0,
                layout_size: (0, -1),
                layout: (Vec::new(), 0),
                expanded: (Vec::new(), 0),
            }
        }

        /// Reports `layout` as the converter's output channel layout.
        fn with_layout(mut self, layout: Vec<u32>) -> Self {
            self.layout_size = ((layout.len() * 4) as u32, 0);
            self.layout = (layout, 0);
            self
        }
    }

    impl Converter for FakeConverter {
        fn reset(&mut self) -> OSStatus {
            self.reset_status
        }

        fn fill(
            &mut self,
            _input: &mut PendingPacket,
            frames: &mut u32,
            buffers: &mut AudioBufferList,
        ) -> OSStatus {
            self.fill_calls += 1;
            let (count, status) = self.fills.pop_front().unwrap_or((MAX_FRAMES as u32, 0));
            let count = count.min(*frames);
            let buffer = &buffers.buffers[0];
            assert_eq!(buffer.number_channels as usize, self.channels);
            let samples = unsafe {
                std::slice::from_raw_parts_mut(
                    buffer.data.cast::<f32>(),
                    buffer.data_byte_size as usize / 4,
                )
            };
            for frame in samples[..count as usize * self.channels].chunks_exact_mut(self.channels) {
                for (channel, sample) in frame.iter_mut().enumerate() {
                    *sample = channel as f32;
                }
            }
            *frames = count;
            status
        }

        fn output_layout_size(&self, size: &mut u32) -> OSStatus {
            *size = self.layout_size.0;
            self.layout_size.1
        }

        fn output_layout(&self, size: &mut u32, layout: &mut [u32]) -> OSStatus {
            let (words, status) = &self.layout;
            layout[..words.len()].copy_from_slice(words);
            *size = (words.len() * 4) as u32;
            *status
        }

        fn layout_for_tag(&self, _tag: u32, size: &mut u32, layout: &mut [u32]) -> OSStatus {
            let (words, status) = &self.expanded;
            layout[..words.len()].copy_from_slice(words);
            *size = (words.len() * 4) as u32;
            *status
        }
    }

    /// An `AudioChannelLayout` with `tag` and a description per label.
    fn layout(tag: u32, labels: &[u32]) -> Vec<u32> {
        let mut words = vec![tag, 0, labels.len() as u32];
        for &label in labels {
            words.extend([label, 0, 0, 0, 0]);
        }
        words
    }

    fn decoder(converter: FakeConverter) -> Decoder<FakeConverter> {
        let channels = converter.channels as u16;
        Decoder::with_converter(false, 48_000, channels, |_, _| Ok(converter)).unwrap()
    }

    fn decode(decoder: &mut Decoder<FakeConverter>) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        decoder.decode(&[0x0b, 0x77, 0, 0], MAX_FRAMES, &mut out)?;
        Ok(out)
    }

    #[test]
    fn new_refuses_channel_counts_ac3_cannot_carry() {
        for (enhanced, channels, name) in [(false, 0, "AC-3"), (true, 9, "E-AC-3")] {
            let error = Decoder::new(enhanced, 48_000, channels).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Unsupported);
            assert!(error.to_string().contains(&format!("{name} streams carry")));
        }
    }

    #[test]
    fn new_reports_a_converter_audiotoolbox_refuses() {
        let error = Decoder::<FakeConverter>::with_converter(true, 44_100, 6, |source, dest| {
            assert_eq!(source.format_id, K_AUDIO_FORMAT_ENHANCED_AC3);
            assert_eq!(source.channels_per_frame, 6);
            assert_eq!(dest.bytes_per_frame, 24);
            Err(-50)
        })
        .err()
        .unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        let message = error.to_string();
        assert!(message.contains("no E-AC-3 decoder for 6 channels at 44100 Hz"));
        assert!(message.contains("OSStatus -50"));
    }

    #[test]
    fn decode_refuses_frame_counts_outside_an_access_unit() {
        let mut decoder = decoder(FakeConverter::new(2));
        for frames in [OUTPUT_DELAY, MAX_FRAMES + 1] {
            let error = decoder.decode(&[0], frames, &mut Vec::new()).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Codec);
            assert!(error.to_string().contains(&format!("{frames} frames")));
        }
        assert_eq!(decoder.converter.fill_calls, 0);
    }

    #[test]
    fn decode_and_reset_report_a_failed_converter_reset() {
        let mut converter = FakeConverter::new(2);
        converter.reset_status = -1;
        let mut decoder = decoder(converter);
        for error in [
            decode(&mut decoder).err().unwrap(),
            decoder.reset().err().unwrap(),
        ] {
            assert_eq!(error.kind(), ErrorKind::Codec);
            assert!(error.to_string().contains("AudioConverterReset"));
        }
    }

    #[test]
    fn decode_reports_a_malformed_access_unit() {
        let mut converter = FakeConverter::new(2);
        converter.fills = VecDeque::from([(0, 0x6672_6d3f)]);
        let mut decoder = decoder(converter);
        let error = decode(&mut decoder).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Codec);
        assert!(error.to_string().contains("malformed AC-3 access unit"));
        // A failed unit is not the one the next decode continues from.
        assert!(decoder.previous.is_none());
    }

    #[test]
    fn decode_accepts_the_end_of_input_sentinel() {
        let mut converter = FakeConverter::new(1);
        converter.fills = VecDeque::from([(MAX_FRAMES as u32, NO_MORE_INPUT)]);
        let mut decoder = decoder(converter);
        assert_eq!(decode(&mut decoder).unwrap().len(), MAX_FRAMES);
    }

    #[test]
    fn decode_reports_too_little_pcm_for_the_delayed_frames() {
        let mut converter = FakeConverter::new(2);
        converter.fills = VecDeque::from([(MAX_FRAMES as u32, 0), (OUTPUT_DELAY as u32 - 1, 0)]);
        let mut decoder = decoder(converter);
        let error = decode(&mut decoder).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Codec);
        assert!(error.to_string().contains("too little PCM"));
    }

    #[test]
    fn decode_pads_the_frames_a_reset_converter_leaves_out() {
        let mut converter = FakeConverter::new(1);
        // The first output after a reset is a block short.
        converter.fills = VecDeque::from([(MAX_FRAMES as u32 - 256, 0)]);
        let mut decoder = decoder(converter);
        let out = decode(&mut decoder).unwrap();
        assert_eq!(out.len(), MAX_FRAMES);
    }

    #[test]
    fn decode_primes_the_converter_with_the_previous_unit() {
        let mut decoder = decoder(FakeConverter::new(2));
        decode(&mut decoder).unwrap();
        assert_eq!(decoder.converter.fill_calls, 2);
        decode(&mut decoder).unwrap();
        assert_eq!(decoder.converter.fill_calls, 5);
        // A failure feeding the previous unit keeps it for the next decode.
        decoder.converter.fills = VecDeque::from([(0, -1)]);
        assert!(decode(&mut decoder).is_err());
        assert!(decoder.previous.is_some());
        decoder.reset().unwrap();
        assert!(decoder.previous.is_none());
    }

    #[test]
    fn decode_reorders_a_described_layout_into_wave_order() {
        let converter = FakeConverter::new(3).with_layout(layout(
            K_AUDIO_CHANNEL_LAYOUT_TAG_USE_CHANNEL_DESCRIPTIONS,
            &[LEFT, CENTER, RIGHT],
        ));
        let out = decode(&mut decoder(converter)).unwrap();
        assert_eq!(out.len(), 3 * MAX_FRAMES);
        assert!(out.chunks_exact(3).all(|frame| frame == [0.0, 2.0, 1.0]));
    }

    #[test]
    fn decode_expands_a_predefined_layout_tag() {
        let mut converter = FakeConverter::new(3).with_layout(layout(0x0071_0003, &[]));
        converter.expanded = (layout(0, &[LEFT, CENTER, RIGHT]), 0);
        let out = decode(&mut decoder(converter)).unwrap();
        assert!(out.chunks_exact(3).all(|frame| frame == [0.0, 2.0, 1.0]));
    }

    #[test]
    fn decode_keeps_audiotoolbox_order_without_a_usable_layout() {
        let short = {
            let mut converter = FakeConverter::new(3);
            converter.layout_size = ((CHANNEL_LAYOUT_HEADER - 1) as u32, 0);
            converter
        };
        let bitmap = FakeConverter::new(3)
            .with_layout(layout(K_AUDIO_CHANNEL_LAYOUT_TAG_USE_CHANNEL_BITMAP, &[]));
        let unexpanded = {
            let mut converter = FakeConverter::new(3).with_layout(layout(0x0071_0003, &[]));
            converter.expanded = (Vec::new(), -1);
            converter
        };
        for converter in [FakeConverter::new(3), short, bitmap, unexpanded] {
            let out = decode(&mut decoder(converter)).unwrap();
            assert!(out.chunks_exact(3).all(|frame| frame == [0.0, 1.0, 2.0]));
        }
    }

    #[test]
    fn decode_reports_a_layout_audiotoolbox_cannot_read() {
        let mut converter = FakeConverter::new(2).with_layout(layout(0, &[LEFT, RIGHT]));
        converter.layout.1 = -50;
        let error = decode(&mut decoder(converter)).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Codec);
        assert!(error.to_string().contains("channel layout"));
    }

    #[test]
    fn packet_size_refuses_units_too_large_to_describe() {
        assert_eq!(packet_size(1536).unwrap(), 1536);
        let error = packet_size(u32::MAX as usize + 1).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit);
    }

    #[test]
    fn input_proc_offers_the_unit_once_then_reports_no_more_input() {
        let data = [1u8, 2, 3];
        for with_description in [true, false] {
            let mut packet = PendingPacket {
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
            let mut description: *mut AudioStreamPacketDescription = ptr::null_mut();
            let description_out = if with_description {
                &raw mut description
            } else {
                ptr::null_mut()
            };
            let mut packets = 0u32;
            let user_data = (&raw mut packet).cast();
            let status = input_proc(
                ptr::null_mut(),
                &mut packets,
                &mut buffers,
                description_out,
                user_data,
            );
            assert_eq!((status, packets), (0, 1));
            assert_eq!(buffers.number_buffers, 1);
            assert_eq!(buffers.buffers[0].number_channels, 2);
            assert_eq!(buffers.buffers[0].data_byte_size, 3);
            assert_eq!(buffers.buffers[0].data.cast_const(), data.as_ptr().cast());
            assert_eq!(description.is_null(), !with_description);

            let status = input_proc(
                ptr::null_mut(),
                &mut packets,
                &mut buffers,
                description_out,
                user_data,
            );
            assert_eq!((status, packets), (NO_MORE_INPUT, 0));
            assert_eq!(buffers.buffers[0].data_byte_size, 0);
            assert!(buffers.buffers[0].data.is_null());
            assert!(description.is_null());
        }
    }

    #[test]
    fn audiotoolbox_refuses_an_ac3_sample_rate_it_cannot_decode() {
        // AC-3 runs at 32, 44.1 or 48 kHz; AudioToolbox refuses 22.05 kHz
        // with `kAudioConverterErr_FormatNotSupported` ('fmt?').
        let error = Decoder::new(false, 22_050, 2).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(error.to_string().contains("OSStatus 1718449215"));
    }
}
