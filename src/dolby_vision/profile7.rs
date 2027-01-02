//! Decoding Dolby Vision profile 7 tracks in pure Rust: both layers through
//! the native HEVC decoder, then [`Profile7Composer`].

use std::collections::{BTreeMap, BTreeSet};

use zvidlib_hevc_syntax::{SeqParameterSet, nal_unit_from_coded};

use super::carriage::HEVC_RPU_NAL_TYPE;
use super::compose::{Composition, Profile7Composer};
use super::rpu::Rpu;
use crate::{
    CancellationToken, Codec, CodecProfile, ColorRange, DecodedVideoFrame, EncodedVideoSample,
    Error, ErrorKind, FrameIndex, HardwarePreference, Limits, PixelFormat, Result, VideoDecoder,
    VideoDecoderConfig, VideoDecoderFactory, VideoDimensions,
};

/// The NAL unit type (63, unspecified in HEVC) that wraps each
/// enhancement-layer NAL unit in a single-track profile 7 stream.
pub const HEVC_EL_NAL_TYPE: u8 = 63;

const NAL_VPS: u8 = 32;
const NAL_SPS: u8 = 33;
const NAL_PPS: u8 = 34;

/// One profile 7 access unit split into its parts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Profile7AccessUnit {
    /// The base layer's NAL units, length-prefixed as in the input.
    pub base_layer: Vec<u8>,
    /// The enhancement layer's NAL units, each as coded (two-byte header
    /// and payload), unwrapped from their type 63 carriers.
    pub enhancement_layer: Vec<Vec<u8>>,
    /// The unit's RPU, when it carries one.
    pub rpu: Option<Rpu>,
}

/// Splits one single-track profile 7 sample, whose NAL units carry
/// `nal_length_size`-byte length prefixes, into the base layer, the
/// enhancement layer (the type 63 units, unwrapped) and the RPU (the type
/// 62 unit).
///
/// # Errors
///
/// [`ErrorKind::MalformedMedia`] when a length prefix overruns the sample,
/// a type 63 unit is empty, or the RPU is malformed; [`ErrorKind::InvalidInput`]
/// when `nal_length_size` is not 1, 2 or 4.
pub fn split_profile7_sample(sample: &[u8], nal_length_size: usize) -> Result<Profile7AccessUnit> {
    let mut unit = Profile7AccessUnit::default();
    for nal in length_prefixed_units(sample, nal_length_size)? {
        match nal_type(nal) {
            HEVC_RPU_NAL_TYPE => unit.rpu = Some(Rpu::from_hevc_nal(nal)?),
            HEVC_EL_NAL_TYPE => {
                let inner = &nal[2..];
                if inner.len() < 2 {
                    return Err(malformed("an enhancement-layer carrier NAL unit is empty"));
                }
                unit.enhancement_layer.push(inner.to_vec());
            }
            _ => {
                let length =
                    u32::try_from(nal.len()).map_err(|_| malformed("a NAL unit is too long"))?;
                unit.base_layer
                    .extend_from_slice(&length.to_be_bytes()[4 - nal_length_size..]);
                unit.base_layer.extend_from_slice(nal);
            }
        }
    }
    Ok(unit)
}

/// One output picture of [`Profile7Decoder`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposedVideoFrame {
    pub presentation_index: FrameIndex,
    pub composition: Composition,
}

/// Decodes a Dolby Vision profile 7 track with the native HEVC decoder
/// and composes its layers.
///
/// Both layers are decoded in software to 16-bit-word YUV
/// ([`PixelFormat::Yuv420p10`] for the usual 10-bit layers). Single-track
/// streams carry the enhancement layer in type 63 NAL units of the base
/// layer's samples, with its parameter sets in band: submit those samples
/// alone. Dual-track streams carry it in a second track: create the decoder
/// with that track's configuration and submit each pair of samples
/// together. The RPU may travel in either track.
///
/// Pictures come out in the base layer's output order. A picture whose
/// enhancement layer is missing, or whose RPU cannot be composed, comes out
/// as the base layer with the reason in its
/// [`CompositionOutcome`](super::CompositionOutcome).
pub struct Profile7Decoder {
    base: Box<dyn VideoDecoder>,
    enhancement: Option<Box<dyn VideoDecoder>>,
    /// Whether the enhancement layer's configuration comes from in-band
    /// parameter sets rather than a second track.
    in_band: bool,
    base_layer_dimensions: VideoDimensions,
    el_parameter_sets: Vec<Vec<u8>>,
    composer: Profile7Composer,
    limits: Limits,
    rpus: BTreeMap<FrameIndex, Rpu>,
    /// Presentation indexes submitted with enhancement-layer data.
    expects_el: BTreeSet<FrameIndex>,
    base_frames: Vec<DecodedVideoFrame>,
    el_frames: BTreeMap<FrameIndex, DecodedVideoFrame>,
}

impl Profile7Decoder {
    /// Creates a decoder for a base-layer track configuration, and the
    /// enhancement-layer track's for a dual-track stream.
    ///
    /// Only the configurations' codec data, dimensions and profile are
    /// used; both layers are decoded in software to 16-bit-word YUV.
    ///
    /// # Errors
    ///
    /// Whatever the native HEVC decoder reports for either configuration.
    pub fn new(
        base_layer: &VideoDecoderConfig,
        enhancement_layer: Option<&VideoDecoderConfig>,
        limits: &Limits,
    ) -> Result<Self> {
        let base = create_layer_decoder(base_layer, limits)?;
        let enhancement = enhancement_layer
            .map(|configuration| create_layer_decoder(configuration, limits))
            .transpose()?;
        Ok(Self {
            base,
            in_band: enhancement.is_none(),
            enhancement,
            base_layer_dimensions: base_layer.coded_dimensions,
            el_parameter_sets: Vec::new(),
            composer: Profile7Composer::new(),
            limits: *limits,
            rpus: BTreeMap::new(),
            expects_el: BTreeSet::new(),
            base_frames: Vec::new(),
            el_frames: BTreeMap::new(),
        })
    }

    /// Submits one base-layer sample (4-byte length prefixes, as the
    /// native decoder's `hvcC` configurations use) and, for a dual-track
    /// stream, its enhancement-layer sample.
    ///
    /// # Errors
    ///
    /// Malformed samples and decoding errors from either layer.
    pub fn submit(
        &mut self,
        base_layer: &EncodedVideoSample,
        enhancement_layer: Option<&EncodedVideoSample>,
        cancellation: &CancellationToken,
    ) -> Result<Vec<ComposedVideoFrame>> {
        let index = base_layer.presentation_index;
        let unit = split_profile7_sample(&base_layer.data, 4)?;
        let mut rpu = unit.rpu;
        let mut el_sample = None;
        if let Some(sample) = enhancement_layer {
            let el_unit = split_profile7_sample(&sample.data, 4)?;
            rpu = rpu.or(el_unit.rpu);
            el_sample = Some(EncodedVideoSample {
                presentation_index: index,
                random_access: sample.random_access,
                data: el_unit.base_layer,
            });
        } else if !unit.enhancement_layer.is_empty() {
            el_sample = self.in_band_el_sample(&unit.enhancement_layer, base_layer)?;
        }
        if let Some(rpu) = rpu {
            self.rpus.insert(index, rpu);
        }
        let frames = self.base.submit(
            &EncodedVideoSample {
                presentation_index: index,
                random_access: base_layer.random_access,
                data: unit.base_layer,
            },
            cancellation,
        )?;
        self.base_frames.extend(frames);
        if let (Some(sample), Some(decoder)) = (el_sample, self.enhancement.as_mut()) {
            self.expects_el.insert(index);
            for frame in decoder.submit(&sample, cancellation)? {
                self.el_frames.insert(frame.presentation_index, frame);
            }
        }
        self.ready(false)
    }

    /// Drains both decoders and composes every remaining picture.
    ///
    /// # Errors
    ///
    /// Decoding errors from either layer.
    pub fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<ComposedVideoFrame>> {
        let frames = self.base.drain(cancellation)?;
        self.base_frames.extend(frames);
        if let Some(decoder) = self.enhancement.as_mut() {
            for frame in decoder.drain(cancellation)? {
                self.el_frames.insert(frame.presentation_index, frame);
            }
        }
        self.ready(true)
    }

    /// Resets both decoders and forgets every RPU seen, as after a seek.
    ///
    /// # Errors
    ///
    /// Whatever either decoder's reset reports.
    pub fn reset(&mut self) -> Result<()> {
        self.base.reset()?;
        if let Some(decoder) = self.enhancement.as_mut() {
            decoder.reset()?;
        }
        self.composer.reset();
        self.rpus.clear();
        self.expects_el.clear();
        self.base_frames.clear();
        self.el_frames.clear();
        Ok(())
    }

    /// The enhancement-layer sample for in-band units, creating the
    /// enhancement-layer decoder from its parameter sets when they first
    /// appear or change.
    fn in_band_el_sample(
        &mut self,
        units: &[Vec<u8>],
        base_layer: &EncodedVideoSample,
    ) -> Result<Option<EncodedVideoSample>> {
        if !self.in_band {
            return Ok(None);
        }
        let parameter_sets: Vec<Vec<u8>> = units
            .iter()
            .filter(|nal| matches!(nal_type(nal), NAL_VPS | NAL_SPS | NAL_PPS))
            .cloned()
            .collect();
        if !parameter_sets.is_empty() && parameter_sets != self.el_parameter_sets {
            let configuration = el_configuration(&parameter_sets, &self.limits)?;
            self.enhancement = Some(create_layer_decoder(&configuration, &self.limits)?);
            self.el_parameter_sets = parameter_sets;
        }
        if self.enhancement.is_none() {
            return Ok(None);
        }
        let mut data = Vec::new();
        for nal in units
            .iter()
            .filter(|nal| !matches!(nal_type(nal), NAL_VPS | NAL_SPS | NAL_PPS))
        {
            let length =
                u32::try_from(nal.len()).map_err(|_| malformed("a NAL unit is too long"))?;
            data.extend_from_slice(&length.to_be_bytes());
            data.extend_from_slice(nal);
        }
        Ok((!data.is_empty()).then_some(EncodedVideoSample {
            presentation_index: base_layer.presentation_index,
            random_access: base_layer.random_access,
            data,
        }))
    }

    /// Composes every base-layer picture whose enhancement layer has
    /// arrived or is not coming; with `flush`, every one.
    fn ready(&mut self, flush: bool) -> Result<Vec<ComposedVideoFrame>> {
        let mut out = Vec::new();
        while let Some(base) = self.base_frames.first() {
            let index = base.presentation_index;
            let el = self.el_frames.get(&index);
            if el.is_none() && self.expects_el.contains(&index) && !flush {
                break;
            }
            let base = self.base_frames.remove(0);
            let el = self.el_frames.remove(&index);
            let rpu = self.rpus.remove(&index);
            self.expects_el.remove(&index);
            if base.frame.dimensions != self.base_layer_dimensions {
                return Err(malformed("a base-layer picture changed size"));
            }
            let composition = self.composer.compose(
                &base.frame,
                el.as_ref().map(|frame| &frame.frame),
                rpu.as_ref(),
                &self.limits,
            )?;
            out.push(ComposedVideoFrame {
                presentation_index: index,
                composition,
            });
        }
        Ok(out)
    }
}

fn create_layer_decoder(
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<Box<dyn VideoDecoder>> {
    let mut configuration = configuration.clone();
    configuration.codec = Codec::Hevc;
    configuration.hardware = HardwarePreference::Avoid;
    configuration.color_range = ColorRange::Limited;
    configuration.output_format = PixelFormat::Yuv420p10;
    if configuration.profile == CodecProfile::HevcMain {
        configuration.profile = CodecProfile::HevcMain10;
    }
    crate::native_hevc_video_decoder_factory().create(&configuration, limits)
}

/// A decoder configuration for an enhancement layer from its in-band VPS,
/// SPS and PPS.
fn el_configuration(parameter_sets: &[Vec<u8>], limits: &Limits) -> Result<VideoDecoderConfig> {
    let of = |kind: u8| -> Vec<&[u8]> {
        parameter_sets
            .iter()
            .filter(|nal| nal_type(nal) == kind)
            .map(Vec::as_slice)
            .collect()
    };
    let (vps, sps, pps) = (of(NAL_VPS), of(NAL_SPS), of(NAL_PPS));
    let Some(sps_nal) = sps.first() else {
        return Err(malformed("the enhancement layer has no SPS"));
    };
    if vps.is_empty() || pps.is_empty() {
        return Err(malformed("the enhancement layer has no VPS or PPS"));
    }
    let unit = nal_unit_from_coded(sps_nal)
        .map_err(|error| malformed(&format!("enhancement-layer SPS: {error}")))?;
    let parsed = SeqParameterSet::parse(&unit.rbsp)
        .map_err(|error| malformed(&format!("enhancement-layer SPS: {error}")))?;
    // The parse read the 8-bit SPS header and the 96-bit general
    // profile_tier_level before anything else, so the RBSP has the 13
    // bytes copied below.
    let rbsp = &unit.rbsp;
    let (sub_width, sub_height) = match parsed.chroma_format_idc {
        1 => (2, 2),
        2 => (2, 1),
        _ => (1, 1),
    };
    let window = &parsed.conformance_window;
    let width = parsed
        .pic_width_in_luma_samples
        .checked_sub(sub_width * (window.left_offset + window.right_offset))
        .ok_or_else(|| malformed("the enhancement-layer conformance window is invalid"))?;
    let height = parsed
        .pic_height_in_luma_samples
        .checked_sub(sub_height * (window.top_offset + window.bottom_offset))
        .ok_or_else(|| malformed("the enhancement-layer conformance window is invalid"))?;

    // ISO/IEC 14496-15 8.3.3.1: the profile, compatibility, constraint and
    // level fields are the SPS's general profile_tier_level bytes.
    let mut body = vec![1];
    body.extend_from_slice(&rbsp[1..13]);
    body.extend_from_slice(&0xf000u16.to_be_bytes());
    body.push(0xfc);
    body.push(0xfc | parsed.chroma_format_idc);
    body.push(0xf8 | parsed.bit_depth_luma_minus8);
    body.push(0xf8 | parsed.bit_depth_chroma_minus8);
    body.extend_from_slice(&0u16.to_be_bytes());
    body.push(
        ((parsed.max_sub_layers_minus1 + 1) & 7) << 3
            | u8::from(parsed.temporal_id_nesting_flag) << 2
            | 0b11,
    );
    body.push(3);
    for (kind, units) in [(NAL_VPS, &vps), (NAL_SPS, &sps), (NAL_PPS, &pps)] {
        body.push(0x80 | kind);
        body.extend_from_slice(&(units.len() as u16).to_be_bytes());
        for nal in units.iter() {
            let length =
                u16::try_from(nal.len()).map_err(|_| malformed("a parameter set is too long"))?;
            body.extend_from_slice(&length.to_be_bytes());
            body.extend_from_slice(nal);
        }
    }
    let mut hvcc = Vec::with_capacity(body.len() + 8);
    hvcc.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    hvcc.extend_from_slice(b"hvcC");
    hvcc.extend_from_slice(&body);
    Ok(VideoDecoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain10,
        coded_dimensions: VideoDimensions::new(width, height, limits)?,
        output_format: PixelFormat::Yuv420p10,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: hvcc,
    })
}

fn nal_type(nal: &[u8]) -> u8 {
    nal.first().map_or(0xff, |byte| (byte >> 1) & 0x3f)
}

fn length_prefixed_units(sample: &[u8], length_size: usize) -> Result<Vec<&[u8]>> {
    if !matches!(length_size, 1 | 2 | 4) {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "NAL length prefixes are 1, 2 or 4 bytes",
        ));
    }
    let mut units = Vec::new();
    let mut rest = sample;
    while !rest.is_empty() {
        if rest.len() < length_size {
            return Err(malformed("a NAL length prefix is truncated"));
        }
        let length = rest[..length_size]
            .iter()
            .fold(0usize, |value, byte| (value << 8) | usize::from(*byte));
        rest = &rest[length_size..];
        if length < 2 || length > rest.len() {
            return Err(malformed("a NAL unit overruns its sample"));
        }
        units.push(&rest[..length]);
        rest = &rest[length..];
    }
    Ok(units)
}

fn malformed(message: &str) -> Error {
    Error::new(
        ErrorKind::MalformedMedia,
        format!("Dolby Vision profile 7: {message}"),
    )
}

#[cfg(test)]
mod tests;
