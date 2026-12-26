//! What the hardware AV1 backends (NVDEC, Media Foundation and VideoToolbox) share: reading a
//! track's `av1C` record and each temporal unit's sequence headers before the platform decoder
//! sees them, and handing the decoded picture to the software decoder's own conversion.
//!
//! A hardware session decodes one bit depth, 8 or 10, of a Main-profile 4:2:0 stream, which the
//! track's `av1C` record names. Every sequence header a temporal unit carries must agree with it,
//! and its color description is what the frames after it are converted with, as the software
//! decoder converts its own pictures.
//!
//! A temporal unit of an MP4 or WebM track need not repeat the sequence header, which the `av1C`
//! record's `configOBUs` carry instead. A platform decoder only learns of it from the stream, so
//! the configured sequence header is put in front of the first temporal unit after the decoder
//! is created or reset whenever that unit has none of its own.
//!
//! The hardware AV1 encoders (Media Foundation and VideoToolbox) go the other way with
//! [`Av1EncodedTrack`]: the sequence header of a probe encode's first key frame becomes the
//! track's `av1C` record, and every temporal unit after it is held to that sequence header and
//! rewritten into what an MP4 or WebM sample carries.

use std::borrow::Cow;

use crate::{Error, ErrorKind, Limits, Result, VideoDecoderConfig, VideoFrame};
use zvidlib_av1_syntax::{
    Av1CodecConfigurationRecord, Av1Obu, Av1Parser, Av1SequenceHeader, Av1SyntaxSupport,
};

const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_TEMPORAL_DELIMITER: u8 = 2;
const OBU_FRAME_HEADER: u8 = 3;
const OBU_FRAME: u8 = 6;
const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
const OBU_PADDING: u8 = 15;

/// `matrix_coefficients` when a sequence header has no color description: unspecified.
const MATRIX_UNSPECIFIED: u8 = 2;

/// The color a frame is converted with, from the sequence header in effect when it is decoded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Av1Color {
    pub bit_depth: u8,
    pub full_range: bool,
    pub matrix_coefficients: u8,
}

/// A decoded 4:2:0 picture cropped to the configured dimensions, as three tightly packed planes
/// with two little-endian bytes per sample above 8 bits, and the color it is shown with.
pub struct Av1Picture {
    pub width: usize,
    pub height: usize,
    pub planes: [Vec<u8>; 3],
    pub color: Av1Color,
}

/// Converts a hardware picture to the frame the decoder returns. The software decoder that owns
/// the conversion lives in the AV1 decoder crate, which passes it in, so both return the same
/// frames.
pub type Av1Converter = fn(Av1Picture, &VideoDecoderConfig, &Limits) -> Result<VideoFrame>;

/// The bit depth a hardware session decodes the track at, when its `av1C` record describes a
/// stream the hardware backends decode: an 8- or 10-bit 4:2:0 Main-profile stream.
pub fn configured_bit_depth(configuration: &VideoDecoderConfig, limits: &Limits) -> Option<u8> {
    let record = Av1CodecConfigurationRecord::parse(&configuration.configuration, limits).ok()?;
    hardware_bit_depth(&record)
}

fn hardware_bit_depth(record: &Av1CodecConfigurationRecord) -> Option<u8> {
    let four_two_zero = record.chroma_subsampling_x && record.chroma_subsampling_y;
    if record.support != Av1SyntaxSupport::MainProfile
        || record.twelve_bit
        || record.monochrome
        || !four_two_zero
    {
        return None;
    }
    Some(if record.high_bitdepth { 10 } else { 8 })
}

/// A hardware backend's AV1 decode state: the track's stream, the conversion its pictures go
/// through, and `colors`, which holds the color of each submitted frame until it is output, in
/// whatever collection the backend keys its output by.
pub struct Av1Decode<C> {
    pub stream: Av1Stream,
    pub convert: Av1Converter,
    pub colors: C,
}

impl<C: Default> Av1Decode<C> {
    /// Reads the track's `av1C` record, as [`Av1Stream::new`] does, with no frame submitted yet.
    pub fn new(
        configuration: &VideoDecoderConfig,
        limits: &Limits,
        convert: Av1Converter,
    ) -> Result<Self> {
        Ok(Self {
            stream: Av1Stream::new(configuration, limits)?,
            convert,
            colors: C::default(),
        })
    }
}

/// Follows a track's sequence headers across the temporal units handed to a hardware decoder.
pub struct Av1Stream {
    limits: Limits,
    bit_depth: u8,
    /// The `av1C` record's sequence header OBU, with its size field, if it carries one.
    configured_sequence: Option<Vec<u8>>,
    /// The color the configured sequence header describes.
    configured_color: Option<Av1Color>,
    /// The color of the sequence header in effect.
    color: Option<Av1Color>,
    /// Whether the decoder has been handed a sequence header since it was created or reset.
    sequence_sent: bool,
}

impl Av1Stream {
    /// Reads the track's `av1C` record, which must describe a stream a hardware backend
    /// decodes.
    pub fn new(configuration: &VideoDecoderConfig, limits: &Limits) -> Result<Self> {
        let record = Av1CodecConfigurationRecord::parse(&configuration.configuration, limits)
            .map_err(|error| malformed(format!("invalid av1C configuration: {error}")))?;
        let bit_depth = hardware_bit_depth(&record).ok_or_else(|| {
            unsupported(
                "hardware AV1 decoding requires an 8- or 10-bit 4:2:0 Main-profile av1C \
                 configuration",
            )
        })?;
        let mut stream = Self {
            limits: *limits,
            bit_depth,
            configured_sequence: None,
            configured_color: None,
            color: None,
            sequence_sent: false,
        };
        let config_obus = config_obus(&configuration.configuration)?;
        for obu in obus(config_obus)? {
            if obu.obu_type == OBU_SEQUENCE_HEADER {
                let color = stream.sequence_color(&obu)?;
                stream.configured_sequence = Some(obu.with_size_field());
                stream.configured_color = Some(color);
            }
        }
        stream.color = stream.configured_color;
        Ok(stream)
    }

    /// The bit depth every frame must have, which the session is created for.
    pub fn bit_depth(&self) -> u8 {
        self.bit_depth
    }

    /// Whether the track's configured sequence header declares full-range samples.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub fn configured_full_range(&self) -> bool {
        self.configured_color.is_some_and(|color| color.full_range)
    }

    /// Reads a temporal unit before it reaches the platform decoder. Returns the data to hand
    /// over, with the configured sequence header in front when the decoder has not seen one yet,
    /// and the color its frame is shown with.
    pub fn prepare<'a>(&mut self, data: &'a [u8]) -> Result<(Cow<'a, [u8]>, Av1Color)> {
        if data.len() as u64 > self.limits.max_allocation_bytes {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "AV1 temporal unit exceeds the allocation limit",
            ));
        }
        if data.is_empty() {
            return Err(malformed("AV1 temporal unit is empty"));
        }
        let mut has_sequence = false;
        let mut has_frame = false;
        for obu in obus(data)? {
            match obu.obu_type {
                OBU_SEQUENCE_HEADER => {
                    self.color = Some(self.sequence_color(&obu)?);
                    has_sequence = true;
                }
                OBU_FRAME | OBU_FRAME_HEADER | OBU_REDUNDANT_FRAME_HEADER => has_frame = true,
                _ => {}
            }
        }
        if !has_frame {
            return Err(malformed("AV1 temporal unit does not show a frame"));
        }
        let data = if has_sequence || self.sequence_sent {
            Cow::Borrowed(data)
        } else {
            let sequence = self.configured_sequence.as_ref().ok_or_else(|| {
                malformed("AV1 stream has no sequence header before its first frame")
            })?;
            let mut prefixed = Vec::with_capacity(sequence.len() + data.len());
            prefixed.extend_from_slice(sequence);
            prefixed.extend_from_slice(data);
            Cow::Owned(prefixed)
        };
        self.sequence_sent = true;
        let color = self
            .color
            .ok_or_else(|| malformed("AV1 stream has no sequence header before its first frame"))?;
        Ok((data, color))
    }

    /// Forgets the stream's sequence headers, as the platform decoder does when it is reset.
    pub fn reset(&mut self) {
        self.sequence_sent = false;
        self.color = self.configured_color;
    }

    /// Parses a sequence header OBU, which must describe a stream of the session's bit depth.
    fn sequence_color(&self, obu: &Obu<'_>) -> Result<Av1Color> {
        let sequence = parse_sequence(obu, &self.limits)?;
        let color = &sequence.color_config;
        if sequence.support != Av1SyntaxSupport::MainProfile
            || color.monochrome
            || !(color.subsampling_x && color.subsampling_y)
        {
            return Err(unsupported(
                "hardware AV1 decoding requires a 4:2:0 Main-profile sequence",
            ));
        }
        if color.bit_depth != self.bit_depth {
            return Err(unsupported(format!(
                "AV1 sequence is {}-bit, but the track's configuration and the hardware decoder \
                 are {}-bit",
                color.bit_depth, self.bit_depth
            )));
        }
        Ok(Av1Color {
            bit_depth: color.bit_depth,
            full_range: color.color_range,
            matrix_coefficients: color
                .color_description
                .map_or(MATRIX_UNSPECIFIED, |(_, _, matrix)| matrix),
        })
    }
}

/// One OBU of a low-overhead bitstream.
struct Obu<'a> {
    obu_type: u8,
    /// The OBU header, with its extension byte when it has one.
    header: &'a [u8],
    payload: &'a [u8],
}

impl Obu<'_> {
    /// The OBU with a size field, which the syntax parser and every platform decoder need.
    fn with_size_field(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.header.len() + 8 + self.payload.len());
        bytes.push(self.header[0] | 0b10);
        bytes.extend_from_slice(&self.header[1..]);
        let mut size = self.payload.len() as u64;
        loop {
            let byte = (size & 0x7f) as u8;
            size >>= 7;
            if size == 0 {
                bytes.push(byte);
                break;
            }
            bytes.push(byte | 0x80);
        }
        bytes.extend_from_slice(self.payload);
        bytes
    }
}

/// Splits a low-overhead bitstream into its OBUs. Only an OBU without a size field may end it.
fn obus(mut data: &[u8]) -> Result<Vec<Obu<'_>>> {
    let mut obus = Vec::new();
    while !data.is_empty() {
        let first = data[0];
        if first & 0x80 != 0 {
            return Err(malformed("AV1 OBU forbidden bit is set"));
        }
        let header_len = if first & 0b100 != 0 { 2 } else { 1 };
        let header = data
            .get(..header_len)
            .ok_or_else(|| malformed("AV1 OBU header is truncated"))?;
        let rest = &data[header_len..];
        let (payload, next) = if first & 0b10 != 0 {
            let (size, size_len) = leb128(rest)?;
            let size = usize::try_from(size)
                .ok()
                .filter(|&size| size <= rest.len() - size_len)
                .ok_or_else(|| malformed("AV1 OBU is truncated"))?;
            let payload = &rest[size_len..size_len + size];
            (payload, &rest[size_len + size..])
        } else {
            (rest, &rest[rest.len()..])
        };
        obus.push(Obu {
            obu_type: (first >> 3) & 0x0f,
            header,
            payload,
        });
        data = next;
    }
    Ok(obus)
}

fn leb128(data: &[u8]) -> Result<(u64, usize)> {
    let mut value = 0_u64;
    for (index, &byte) in data.iter().take(8).enumerate() {
        value |= u64::from(byte & 0x7f) << (7 * index);
        if byte & 0x80 == 0 {
            return Ok((value, index + 1));
        }
    }
    Err(malformed("AV1 OBU size is truncated"))
}

/// The `configOBUs` of a complete `av1C` box: what follows its size, type and four-byte header.
fn config_obus(configuration: &[u8]) -> Result<&[u8]> {
    let large = configuration.get(..4) == Some(&[0, 0, 0, 1]);
    let start = if large { 16 } else { 8 } + 4;
    configuration
        .get(start..)
        .ok_or_else(|| malformed("av1C record is truncated"))
}

fn parse_sequence(obu: &Obu<'_>, limits: &Limits) -> Result<Av1SequenceHeader> {
    let mut parser = Av1Parser::new(*limits)?;
    let parsed = parser.parse_low_overhead(&obu.with_size_field())?;
    match parsed.into_iter().next() {
        Some(Av1Obu::SequenceHeader { sequence, .. }) => Ok(sequence),
        _ => Err(malformed("AV1 sequence header OBU could not be read")),
    }
}

/// What a hardware AV1 encoder's track declares: the `av1C` record built from the sequence
/// header its stream opens with, which every later sequence header has to repeat.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Av1EncodedTrack {
    av1c: Vec<u8>,
    /// The declared sequence header OBU's payload.
    sequence: Vec<u8>,
    reduced_still_picture_header: bool,
}

/// One temporal unit of a hardware encoder's stream as a track sample carries it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Av1EncodedSample {
    /// The temporal unit without its temporal delimiter or padding, every OBU with a size field.
    pub data: Vec<u8>,
    /// Whether the unit opens with a shown key frame, which makes it a sync sample.
    pub is_sync: bool,
}

impl Av1EncodedTrack {
    /// Reads the sequence header of `temporal_unit`, which has to be a key frame of an 8- or
    /// 10-bit 4:2:0 Main-profile stream, into the `av1C` record a track of it declares.
    pub fn from_key_frame(temporal_unit: &[u8], limits: &Limits) -> Result<Self> {
        let obus = obus(temporal_unit)?;
        let obu = obus
            .iter()
            .find(|obu| obu.obu_type == OBU_SEQUENCE_HEADER)
            .ok_or_else(|| {
                malformed("AV1 encoder did not open its stream with a sequence header")
            })?;
        let sequence = parse_sequence(obu, limits)?;
        let color = &sequence.color_config;
        if sequence.support != Av1SyntaxSupport::MainProfile
            || color.monochrome
            || !(color.subsampling_x && color.subsampling_y)
            || !matches!(color.bit_depth, 8 | 10)
        {
            return Err(unsupported(
                "AV1 encoder did not produce an 8- or 10-bit 4:2:0 Main-profile sequence",
            ));
        }
        let point = sequence
            .operating_points
            .first()
            .ok_or_else(|| malformed("AV1 sequence header has no operating point"))?;
        let config_obus = obu.with_size_field();
        let box_len = u32::try_from(12 + config_obus.len())
            .map_err(|_| Error::new(ErrorKind::ResourceLimit, "av1C box is too large"))?;
        let mut av1c = Vec::with_capacity(box_len as usize);
        av1c.extend_from_slice(&box_len.to_be_bytes());
        av1c.extend_from_slice(b"av1C");
        // marker and version 1
        av1c.push(0x81);
        av1c.push((sequence.seq_profile << 5) | (point.level & 0x1f));
        av1c.push(
            (u8::from(point.tier) << 7)
                | (u8::from(color.bit_depth > 8) << 6)
                | (u8::from(color.subsampling_x) << 3)
                | (u8::from(color.subsampling_y) << 2)
                | (color.chroma_sample_position & 3),
        );
        // no initial presentation delay
        av1c.push(0);
        av1c.extend_from_slice(&config_obus);
        let track = Self {
            av1c,
            sequence: obu.payload.to_vec(),
            reduced_still_picture_header: sequence.reduced_still_picture_header,
        };
        if !track
            .sample(temporal_unit)?
            .is_some_and(|sample| sample.is_sync)
        {
            return Err(malformed(
                "AV1 encoder did not open its stream with a key frame",
            ));
        }
        Ok(track)
    }

    /// The complete `av1C` box, size and type included, which is the track's decoder
    /// configuration in MP4 and, without its box header, WebM's `CodecPrivate`.
    pub fn av1c(&self) -> &[u8] {
        &self.av1c
    }

    /// The sample `temporal_unit` becomes: its OBUs without the temporal delimiter, which an MP4
    /// or WebM sample does not carry, or padding, each with a size field. `None` for a unit with
    /// no frame in it. A sequence header other than the declared one is an error, since the track
    /// cannot carry a second.
    pub fn sample(&self, temporal_unit: &[u8]) -> Result<Option<Av1EncodedSample>> {
        let mut data = Vec::with_capacity(temporal_unit.len() + 8);
        let mut is_sync = None;
        for obu in obus(temporal_unit)? {
            match obu.obu_type {
                OBU_TEMPORAL_DELIMITER | OBU_PADDING => continue,
                OBU_SEQUENCE_HEADER if obu.payload != self.sequence.as_slice() => {
                    return Err(Error::new(
                        ErrorKind::Codec,
                        "AV1 encoder changed its sequence header mid-stream, which an av01 track \
                         cannot carry",
                    ));
                }
                OBU_FRAME | OBU_FRAME_HEADER if is_sync.is_none() => {
                    is_sync = Some(self.is_shown_key_frame(obu.payload));
                }
                _ => {}
            }
            data.extend_from_slice(&obu.with_size_field());
        }
        Ok(is_sync.map(|is_sync| Av1EncodedSample { data, is_sync }))
    }

    /// Whether an uncompressed frame header (AV1 §5.9.2) starts a shown key frame: not
    /// `show_existing_frame`, `frame_type` `KEY_FRAME` and `show_frame`.
    fn is_shown_key_frame(&self, header: &[u8]) -> bool {
        if self.reduced_still_picture_header {
            return true;
        }
        // show_existing_frame (1 bit), frame_type (2 bits), show_frame (1 bit).
        header.first().is_some_and(|&byte| byte >> 4 == 0b0001)
    }
}

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VideoDimensions;
    use crate::{Codec, CodecProfile, ColorRange, HardwarePreference, PixelFormat};

    /// A Main-profile sequence header OBU for a 16x16 stream, with a size field, at `bit_depth`
    /// and with the BT.709 matrix and full range when `bt709_full` is set.
    fn sequence_header(bit_depth: u8, bt709_full: bool) -> Vec<u8> {
        let mut bits = BitWriter::default();
        bits.put(0, 3); // seq_profile
        bits.put(0, 1); // still_picture
        bits.put(0, 1); // reduced_still_picture_header
        bits.put(0, 1); // timing_info_present_flag
        bits.put(0, 1); // initial_display_delay_present_flag
        bits.put(0, 5); // operating_points_cnt_minus_1
        bits.put(0, 12); // operating_point_idc[0]
        bits.put(0, 5); // seq_level_idx[0]
        bits.put(3, 4); // frame_width_bits_minus_1
        bits.put(3, 4); // frame_height_bits_minus_1
        bits.put(15, 4); // max_frame_width_minus_1
        bits.put(15, 4); // max_frame_height_minus_1
        bits.put(0, 1); // frame_id_numbers_present_flag
        bits.put(0, 1); // use_128x128_superblock
        bits.put(0, 1); // enable_filter_intra
        bits.put(0, 1); // enable_intra_edge_filter
        bits.put(0, 1); // enable_interintra_compound
        bits.put(0, 1); // enable_masked_compound
        bits.put(0, 1); // enable_warped_motion
        bits.put(0, 1); // enable_dual_filter
        bits.put(0, 1); // enable_order_hint
        bits.put(1, 1); // seq_choose_screen_content_tools
        bits.put(1, 1); // seq_choose_integer_mv
        bits.put(0, 1); // enable_superres
        bits.put(0, 1); // enable_cdef
        bits.put(0, 1); // enable_restoration
        bits.put(u32::from(bit_depth == 10), 1); // high_bitdepth
        bits.put(0, 1); // mono_chrome
        if bt709_full {
            bits.put(1, 1); // color_description_present_flag
            bits.put(1, 8); // color_primaries: BT.709
            bits.put(1, 8); // transfer_characteristics: BT.709
            bits.put(1, 8); // matrix_coefficients: BT.709
            bits.put(1, 1); // color_range
        } else {
            bits.put(0, 1); // color_description_present_flag
            bits.put(0, 1); // color_range
        }
        bits.put(0, 2); // chroma_sample_position
        bits.put(0, 1); // separate_uv_delta_q
        bits.put(0, 1); // film_grain_params_present
        let payload = bits.finish();
        let mut obu = vec![OBU_SEQUENCE_HEADER << 3 | 0b10, payload.len() as u8];
        obu.extend_from_slice(&payload);
        obu
    }

    #[derive(Default)]
    struct BitWriter {
        bytes: Vec<u8>,
        bits: usize,
    }

    impl BitWriter {
        fn put(&mut self, value: u32, count: u32) {
            for bit in (0..count).rev() {
                if self.bits % 8 == 0 {
                    self.bytes.push(0);
                }
                let set = (value >> bit) & 1;
                *self.bytes.last_mut().unwrap() |= (set as u8) << (7 - self.bits % 8);
                self.bits += 1;
            }
        }

        /// Ends the payload with its trailing bits.
        fn finish(mut self) -> Vec<u8> {
            self.put(1, 1);
            while self.bits % 8 != 0 {
                self.put(0, 1);
            }
            self.bytes
        }
    }

    fn av1c(bit_depth: u8, config_obus: &[u8]) -> Vec<u8> {
        let flags = if bit_depth == 10 { 0x4C } else { 0x0C };
        let mut bytes = (12 + config_obus.len() as u32).to_be_bytes().to_vec();
        bytes.extend_from_slice(b"av1C");
        bytes.extend_from_slice(&[0x81, 0x00, flags, 0x00]);
        bytes.extend_from_slice(config_obus);
        bytes
    }

    fn config(configuration: Vec<u8>) -> VideoDecoderConfig {
        VideoDecoderConfig {
            codec: Codec::Av1,
            profile: CodecProfile::Av1Main,
            coded_dimensions: VideoDimensions::new(16, 16, &Limits::default()).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Require,
            configuration,
        }
    }

    /// A temporal unit of a temporal delimiter and a frame OBU whose payload is not read.
    fn temporal_unit() -> Vec<u8> {
        vec![0x12, 0x00, OBU_FRAME << 3 | 0b10, 2, 0xAA, 0xBB]
    }

    #[test]
    fn the_configured_sequence_header_precedes_the_first_temporal_unit_only() {
        let sequence = sequence_header(8, false);
        let limits = Limits::default();
        let mut stream = Av1Stream::new(&config(av1c(8, &sequence)), &limits).unwrap();
        let unit = temporal_unit();

        let (data, color) = stream.prepare(&unit).unwrap();
        assert_eq!(data.as_ref(), [sequence.as_slice(), &unit].concat());
        assert_eq!(
            color,
            Av1Color {
                bit_depth: 8,
                full_range: false,
                matrix_coefficients: MATRIX_UNSPECIFIED,
            }
        );
        assert!(matches!(stream.prepare(&unit).unwrap().0, Cow::Borrowed(_)));

        stream.reset();
        assert_eq!(
            stream.prepare(&unit).unwrap().0.len(),
            sequence.len() + unit.len()
        );
    }

    #[test]
    fn an_in_band_sequence_header_names_the_color_of_the_frames_after_it() {
        let limits = Limits::default();
        let mut stream =
            Av1Stream::new(&config(av1c(10, &sequence_header(10, false))), &limits).unwrap();
        assert_eq!(stream.bit_depth(), 10);
        let unit = [sequence_header(10, true), temporal_unit()].concat();

        let (data, color) = stream.prepare(&unit).unwrap();
        assert!(matches!(data, Cow::Borrowed(_)));
        assert_eq!(
            color,
            Av1Color {
                bit_depth: 10,
                full_range: true,
                matrix_coefficients: 1,
            }
        );
        assert_eq!(stream.prepare(&temporal_unit()).unwrap().1, color);

        // A reset goes back to the configured sequence header's color.
        stream.reset();
        assert!(!stream.prepare(&temporal_unit()).unwrap().1.full_range);
    }

    #[test]
    fn a_sequence_of_another_bit_depth_or_a_unit_without_a_frame_is_refused() {
        let limits = Limits::default();
        let mut stream = Av1Stream::new(&config(av1c(8, &[])), &limits).unwrap();
        let ten_bit = [sequence_header(10, false), temporal_unit()].concat();
        assert_eq!(
            stream.prepare(&ten_bit).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        // Without a sequence header in the track's configuration or the stream, nothing can be
        // decoded.
        assert_eq!(
            stream.prepare(&temporal_unit()).unwrap_err().kind(),
            ErrorKind::MalformedMedia
        );
        assert_eq!(
            stream.prepare(&[0x12, 0x00]).unwrap_err().kind(),
            ErrorKind::MalformedMedia
        );
        assert_eq!(
            stream
                .prepare(&[OBU_FRAME << 3 | 0b10, 9, 0])
                .unwrap_err()
                .kind(),
            ErrorKind::MalformedMedia
        );
    }

    #[test]
    fn only_eight_and_ten_bit_color_main_profile_tracks_have_a_hardware_bit_depth() {
        let limits = Limits::default();
        let bit_depth = |payload: &[u8]| {
            let mut bytes = (8 + payload.len() as u32).to_be_bytes().to_vec();
            bytes.extend_from_slice(b"av1C");
            bytes.extend_from_slice(payload);
            configured_bit_depth(&config(bytes), &limits)
        };
        assert_eq!(bit_depth(&[0x81, 0x00, 0x0C, 0x00]), Some(8));
        assert_eq!(bit_depth(&[0x81, 0x00, 0x4C, 0x00]), Some(10));
        // Monochrome, 4:4:4 High profile, and a malformed record.
        assert_eq!(bit_depth(&[0x81, 0x00, 0x1C, 0x00]), None);
        assert_eq!(bit_depth(&[0x81, 0x20, 0x00, 0x00]), None);
        assert_eq!(bit_depth(&[0x80, 0x00, 0x0C, 0x00]), None);
    }

    #[test]
    fn an_obu_without_a_size_field_gains_one() {
        let sequence = sequence_header(8, false);
        let unsized_obu = [&[sequence[0] & !0b10][..], &sequence[2..]].concat();
        let parsed = obus(&unsized_obu).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].with_size_field(), sequence);
    }

    /// A frame OBU, with a size field, whose uncompressed header opens with `first_byte`.
    fn frame(first_byte: u8) -> Vec<u8> {
        vec![OBU_FRAME << 3 | 0b10, 2, first_byte, 0xAA]
    }

    const KEY: u8 = 0b0001_0000;
    const INTER: u8 = 0b0011_0000;
    const SHOW_EXISTING: u8 = 0b1000_0000;

    #[test]
    fn a_hardware_key_frame_declares_its_sequence_header_as_the_av1c() {
        let limits = Limits::default();
        for bit_depth in [8, 10] {
            let sequence = sequence_header(bit_depth, false);
            let unit = [&[0x12, 0x00][..], &sequence, &frame(KEY)].concat();
            let track = Av1EncodedTrack::from_key_frame(&unit, &limits).unwrap();
            assert_eq!(track.av1c(), av1c(bit_depth, &sequence));
            let record = Av1CodecConfigurationRecord::parse(track.av1c(), &limits).unwrap();
            assert_eq!(record.high_bitdepth, bit_depth == 10);
            assert_eq!(record.config_obus.len(), 1);
            assert_eq!(
                configured_bit_depth(&config(track.av1c().to_vec()), &limits),
                Some(bit_depth)
            );
            // The hardware decoders read the declared track back.
            Av1Stream::new(&config(track.av1c().to_vec()), &limits).unwrap();
            // The sample drops the temporal delimiter and keeps the sequence header.
            let sample = track.sample(&unit).unwrap().unwrap();
            assert_eq!(sample.data, [sequence, frame(KEY)].concat());
            assert!(sample.is_sync);
        }
    }

    #[test]
    fn only_a_shown_key_frame_is_a_sync_sample() {
        let limits = Limits::default();
        let sequence = sequence_header(8, false);
        let track =
            Av1EncodedTrack::from_key_frame(&[sequence.clone(), frame(KEY)].concat(), &limits)
                .unwrap();
        let sync = |unit: &[u8]| track.sample(unit).unwrap().map(|sample| sample.is_sync);
        assert_eq!(sync(&[&[0x12, 0x00][..], &frame(KEY)].concat()), Some(true));
        assert_eq!(
            sync(&[&[0x12, 0x00][..], &frame(INTER)].concat()),
            Some(false)
        );
        assert_eq!(sync(&frame(SHOW_EXISTING)), Some(false));
        // A hidden key frame (show_frame 0) is not one either.
        assert_eq!(sync(&frame(0b0000_0000)), Some(false));
        // Only the first frame of a unit decides.
        assert_eq!(sync(&[frame(INTER), frame(KEY)].concat()), Some(false));
        // A unit of only a temporal delimiter and padding is no sample at all.
        assert_eq!(sync(&[0x12, 0x00, OBU_PADDING << 3 | 0b10, 1, 0]), None);
    }

    #[test]
    fn a_hardware_sample_gains_size_fields_and_keeps_its_sequence_header() {
        let limits = Limits::default();
        let sequence = sequence_header(8, false);
        let track =
            Av1EncodedTrack::from_key_frame(&[sequence.clone(), frame(KEY)].concat(), &limits)
                .unwrap();
        // The last OBU of a low-overhead unit may leave out its size field.
        let unsized_frame = [OBU_FRAME << 3, INTER, 0xAA];
        let sample = track
            .sample(&[&[0x12, 0x00][..], &unsized_frame].concat())
            .unwrap()
            .unwrap();
        assert_eq!(sample.data, frame(INTER));
        assert!(!sample.is_sync);
    }

    #[test]
    fn a_stream_that_does_not_open_on_a_main_profile_key_frame_or_changes_its_sequence_is_refused()
    {
        let limits = Limits::default();
        let sequence = sequence_header(8, false);
        let opening = |unit: &[u8]| {
            Av1EncodedTrack::from_key_frame(unit, &limits)
                .unwrap_err()
                .kind()
        };
        assert_eq!(opening(&frame(KEY)), ErrorKind::MalformedMedia);
        assert_eq!(
            opening(&[sequence.clone(), frame(INTER)].concat()),
            ErrorKind::MalformedMedia
        );
        assert_eq!(opening(&sequence), ErrorKind::MalformedMedia);

        let track =
            Av1EncodedTrack::from_key_frame(&[sequence.clone(), frame(KEY)].concat(), &limits)
                .unwrap();
        // The same sequence header again is fine; another one is not.
        assert!(track.sample(&[sequence, frame(KEY)].concat()).is_ok());
        let changed = [sequence_header(8, true), frame(KEY)].concat();
        assert_eq!(track.sample(&changed).unwrap_err().kind(), ErrorKind::Codec);
    }
}
