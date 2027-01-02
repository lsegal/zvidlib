//! Annex B framing for platform HEVC and H.264 encoders: splitting an
//! encoder's byte stream into NAL units, rewriting an access unit as the
//! four-byte length-prefixed sample an `hvc1` or `avc1` track carries, and
//! building that track's `hvcC` or `avcC` from the parameter sets the encoder
//! emitted.
//!
//! The crate's own encoder never needs this - it writes its parameter sets
//! itself and knows every field of them - but a platform encoder only hands
//! back an Annex B stream, so the decoder configuration has to be recovered
//! from the SPS it actually wrote, profile and constraint flags included.
//! Ported from lsegal/zvid@7fe6a80 `record/bitstream.rs` (issue #487); the
//! H.264 half is #716.

pub const NAL_VPS: u8 = 32;
pub const NAL_SPS: u8 = 33;
pub const NAL_PPS: u8 = 34;
pub const NAL_AUD: u8 = 35;

/// H.264 NAL unit types (ITU-T H.264 table 7-1).
pub const AVC_NAL_IDR: u8 = 5;
pub const AVC_NAL_SPS: u8 = 7;
pub const AVC_NAL_PPS: u8 = 8;
pub const AVC_NAL_AUD: u8 = 9;
/// Sequence parameter set extension, which `avcC` carries only for the
/// High profiles and this module never needs.
pub const AVC_NAL_SPS_EXT: u8 = 13;

/// Which codec's NAL unit header a stream uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NalCodec {
    /// Two-byte HEVC headers, VPS/SPS/PPS, carried as `hvc1`/`hvcC`.
    #[default]
    Hevc,
    /// One-byte H.264 headers, SPS/PPS, carried as `avc1`/`avcC`.
    H264,
}

impl NalCodec {
    /// The NAL unit type of `nal`, header included.
    pub fn nal_type(self, nal: &[u8]) -> u8 {
        match self {
            Self::Hevc => nal_type(nal),
            Self::H264 => nal.first().map_or(0, |byte| byte & 0x1f),
        }
    }

    /// Whether `nal` carries slice data.
    pub fn is_vcl(self, nal: &[u8]) -> bool {
        match self {
            Self::Hevc => is_vcl(nal),
            Self::H264 => (1..=AVC_NAL_IDR).contains(&self.nal_type(nal)),
        }
    }

    /// Whether `nal` starts a random access point: an HEVC IRAP picture or an
    /// H.264 IDR picture.
    pub fn is_irap(self, nal: &[u8]) -> bool {
        match self {
            Self::Hevc => is_irap(nal),
            Self::H264 => self.nal_type(nal) == AVC_NAL_IDR,
        }
    }

    /// Whether `nal` is a parameter set or delimiter, which the track carries
    /// in its sample entry rather than in samples.
    pub fn is_out_of_band(self, nal: &[u8]) -> bool {
        match self {
            Self::Hevc => is_out_of_band(nal),
            Self::H264 => matches!(
                self.nal_type(nal),
                AVC_NAL_SPS | AVC_NAL_PPS | AVC_NAL_AUD | AVC_NAL_SPS_EXT
            ),
        }
    }
}

/// The NAL unit type of an HEVC NAL unit (with its two-byte header).
pub fn nal_type(nal: &[u8]) -> u8 {
    nal.first().map_or(0, |byte| (byte >> 1) & 0x3f)
}

/// Whether `nal` is a VCL NAL unit, i.e. carries slice data.
pub fn is_vcl(nal: &[u8]) -> bool {
    nal_type(nal) < 32
}

/// Whether `nal` is a random access point (BLA, IDR or CRA picture).
pub fn is_irap(nal: &[u8]) -> bool {
    (16..=23).contains(&nal_type(nal))
}

/// Whether a NAL unit is a parameter set or delimiter, which `hvc1` tracks
/// carry in the sample entry rather than in samples.
pub fn is_out_of_band(nal: &[u8]) -> bool {
    matches!(nal_type(nal), NAL_VPS | NAL_SPS | NAL_PPS | NAL_AUD)
}

/// Splits an Annex B byte stream into NAL units without start codes.
pub fn split_annex_b(stream: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut index = 0;
    while index + 3 <= stream.len() {
        if stream[index] == 0 && stream[index + 1] == 0 && stream[index + 2] == 1 {
            starts.push(index + 3);
            index += 3;
        } else {
            index += 1;
        }
    }
    let mut units = Vec::with_capacity(starts.len());
    for (position, &start) in starts.iter().enumerate() {
        let mut end = starts
            .get(position + 1)
            .map_or(stream.len(), |next| next - 3);
        // Trailing zeros belong to the next four-byte start code.
        while end > start && stream[end - 1] == 0 {
            end -= 1;
        }
        if end > start {
            units.push(&stream[start..end]);
        }
    }
    units
}

/// Joins NAL units into one four-byte length-prefixed MP4 sample.
pub fn length_prefixed<'a>(units: impl IntoIterator<Item = &'a [u8]>) -> Vec<u8> {
    let mut out = Vec::new();
    for unit in units {
        out.extend_from_slice(&(unit.len() as u32).to_be_bytes());
        out.extend_from_slice(unit);
    }
    out
}

/// Removes emulation prevention bytes, giving the RBSP.
fn rbsp(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &byte in nal {
        if zeros >= 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        out.push(byte);
    }
    out
}

struct Bits<'a> {
    data: &'a [u8],
    position: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> Option<u32> {
        let byte = *self.data.get(self.position / 8)?;
        let bit = (byte >> (7 - self.position % 8)) & 1;
        self.position += 1;
        Some(u32::from(bit))
    }

    fn bits(&mut self, count: u32) -> Option<u64> {
        (0..count).try_fold(0u64, |value, _| Some((value << 1) | u64::from(self.bit()?)))
    }

    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some(((1u64 << zeros) - 1 + self.bits(zeros)?) as u32)
    }
}

/// Fields of an SPS that `hvcC` repeats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpsInfo {
    /// `general_profile_space`, `general_tier_flag`, `general_profile_idc`.
    pub profile_byte: u8,
    pub compatibility_flags: u32,
    /// The 48 constraint indicator bits.
    pub constraint_flags: u64,
    pub level_idc: u8,
    pub max_sub_layers: u8,
    pub temporal_id_nesting: bool,
    pub chroma_format_idc: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    /// Luma dimensions after the conformance window crop.
    pub width: u32,
    pub height: u32,
}

/// Parses the fields `hvcC` needs from an SPS NAL unit.
pub fn parse_sps(nal: &[u8]) -> Option<SpsInfo> {
    let data = rbsp(nal);
    let mut bits = Bits {
        data: data.get(2..)?,
        position: 0,
    };
    bits.bits(4)?; // sps_video_parameter_set_id
    let max_sub_layers_minus1 = bits.bits(3)? as u8;
    let temporal_id_nesting = bits.bit()? == 1;
    let profile_byte = bits.bits(8)? as u8;
    let compatibility_flags = bits.bits(32)? as u32;
    let constraint_flags = bits.bits(48)?;
    let level_idc = bits.bits(8)? as u8;
    let mut sub_layer_flags = Vec::new();
    for _ in 0..max_sub_layers_minus1 {
        sub_layer_flags.push((bits.bit()?, bits.bit()?));
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            bits.bits(2)?;
        }
    }
    for (profile_present, level_present) in sub_layer_flags {
        if profile_present == 1 {
            bits.bits(88)?;
        }
        if level_present == 1 {
            bits.bits(8)?;
        }
    }
    bits.ue()?; // sps_seq_parameter_set_id
    let chroma_format_idc = bits.ue()? as u8;
    if chroma_format_idc == 3 {
        bits.bit()?;
    }
    let mut width = bits.ue()?;
    let mut height = bits.ue()?;
    if bits.bit()? == 1 {
        let (sub_width, sub_height) = match chroma_format_idc {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        };
        let (left, right, top, bottom) = (bits.ue()?, bits.ue()?, bits.ue()?, bits.ue()?);
        width = width.checked_sub(sub_width * (left + right))?;
        height = height.checked_sub(sub_height * (top + bottom))?;
    }
    let bit_depth_luma_minus8 = bits.ue()? as u8;
    let bit_depth_chroma_minus8 = bits.ue()? as u8;
    Some(SpsInfo {
        profile_byte,
        compatibility_flags,
        constraint_flags,
        level_idc,
        max_sub_layers: max_sub_layers_minus1 + 1,
        temporal_id_nesting,
        chroma_format_idc,
        bit_depth_luma_minus8,
        bit_depth_chroma_minus8,
        width,
        height,
    })
}

/// Builds an `hvcC` box (with header) from VPS, SPS and PPS NAL units.
pub fn hvcc_box(vps: &[&[u8]], sps: &[&[u8]], pps: &[&[u8]]) -> Option<Vec<u8>> {
    let info = parse_sps(sps.first()?)?;
    if vps.is_empty() || pps.is_empty() {
        return None;
    }
    let mut body = vec![1, info.profile_byte];
    body.extend_from_slice(&info.compatibility_flags.to_be_bytes());
    body.extend_from_slice(&info.constraint_flags.to_be_bytes()[2..]);
    body.push(info.level_idc);
    body.extend_from_slice(&0xf000u16.to_be_bytes()); // min_spatial_segmentation_idc 0
    body.push(0xfc); // parallelismType 0
    body.push(0xfc | info.chroma_format_idc);
    body.push(0xf8 | info.bit_depth_luma_minus8);
    body.push(0xf8 | info.bit_depth_chroma_minus8);
    body.extend_from_slice(&0u16.to_be_bytes()); // avgFrameRate unspecified
    // constantFrameRate 0, numTemporalLayers, temporalIdNested,
    // lengthSizeMinusOne 3.
    body.push(((info.max_sub_layers & 7) << 3) | (u8::from(info.temporal_id_nesting) << 2) | 0b11);
    body.push(3);
    for (kind, units) in [(NAL_VPS, vps), (NAL_SPS, sps), (NAL_PPS, pps)] {
        body.push(0x80 | kind); // array_completeness 1
        body.extend_from_slice(&u16::try_from(units.len()).ok()?.to_be_bytes());
        for unit in units {
            body.extend_from_slice(&u16::try_from(unit.len()).ok()?.to_be_bytes());
            body.extend_from_slice(unit);
        }
    }
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(b"hvcC");
    out.extend_from_slice(&body);
    Some(out)
}

/// Whether an `hvcC` box (with header) declares a Format Range Extensions stream:
/// `general_profile_idc` 4 with this `chroma_format_idc` and this bit depth for luma and chroma
/// both. A platform encoder that took a Range Extensions profile but wrote Main or Main 10
/// anyway fails this, so the factory never hands out a Main stream for a Range Extensions
/// request.
pub fn hvcc_declares_rext(hvcc: &[u8], chroma_format_idc: u8, bit_depth: u8) -> bool {
    let Some(&[profile, ..]) = hvcc.get(9..) else {
        return false;
    };
    let Some(&[chroma, luma_depth, chroma_depth]) = hvcc.get(24..27) else {
        return false;
    };
    hvcc.get(4..8) == Some(b"hvcC")
        && profile & 0x1f == 4
        && chroma & 3 == chroma_format_idc
        && (luma_depth & 7) + 8 == bit_depth
        && (chroma_depth & 7) + 8 == bit_depth
}

/// Fields of an H.264 SPS that `avcC` repeats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AvcSpsInfo {
    pub profile_idc: u8,
    /// `constraint_set0_flag` through `constraint_set5_flag` and the two
    /// reserved zero bits, as the byte the SPS carries them in.
    pub constraint_flags: u8,
    pub level_idc: u8,
    pub chroma_format_idc: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
}

impl AvcSpsInfo {
    /// Whether `avcC` carries the chroma format and bit depth trailer for
    /// this profile (ISO/IEC 14496-15 5.3.3.1.2).
    fn has_high_profile_trailer(self) -> bool {
        matches!(self.profile_idc, 100 | 110 | 122 | 144)
    }
}

/// Parses the fields `avcC` needs from an H.264 SPS NAL unit.
pub fn parse_avc_sps(nal: &[u8]) -> Option<AvcSpsInfo> {
    if NalCodec::H264.nal_type(nal) != AVC_NAL_SPS {
        return None;
    }
    let data = rbsp(nal);
    let mut bits = Bits {
        data: data.get(1..)?,
        position: 0,
    };
    let profile_idc = bits.bits(8)? as u8;
    let constraint_flags = bits.bits(8)? as u8;
    let level_idc = bits.bits(8)? as u8;
    bits.ue()?; // seq_parameter_set_id
    let (mut chroma_format_idc, mut bit_depth_luma_minus8, mut bit_depth_chroma_minus8) = (1, 0, 0);
    // The profiles whose SPS carries chroma_format_idc (7.3.2.1.1).
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        chroma_format_idc = u8::try_from(bits.ue()?).ok()?;
        if chroma_format_idc == 3 {
            bits.bit()?; // separate_colour_plane_flag
        }
        bit_depth_luma_minus8 = u8::try_from(bits.ue()?).ok()?;
        bit_depth_chroma_minus8 = u8::try_from(bits.ue()?).ok()?;
    }
    Some(AvcSpsInfo {
        profile_idc,
        constraint_flags,
        level_idc,
        chroma_format_idc,
        bit_depth_luma_minus8,
        bit_depth_chroma_minus8,
    })
}

/// Builds an `avcC` box (with header) from SPS and PPS NAL units, declaring
/// four-byte NAL lengths.
pub fn avcc_box(sps: &[&[u8]], pps: &[&[u8]]) -> Option<Vec<u8>> {
    let info = parse_avc_sps(sps.first()?)?;
    if pps.is_empty() || sps.len() > 31 {
        return None;
    }
    let mut body = vec![
        1,
        info.profile_idc,
        info.constraint_flags,
        info.level_idc,
        0xfc | 3, // lengthSizeMinusOne
        0xe0 | sps.len() as u8,
    ];
    for unit in sps {
        body.extend_from_slice(&u16::try_from(unit.len()).ok()?.to_be_bytes());
        body.extend_from_slice(unit);
    }
    body.push(u8::try_from(pps.len()).ok()?);
    for unit in pps {
        body.extend_from_slice(&u16::try_from(unit.len()).ok()?.to_be_bytes());
        body.extend_from_slice(unit);
    }
    if info.has_high_profile_trailer() {
        body.push(0xfc | info.chroma_format_idc);
        body.push(0xf8 | info.bit_depth_luma_minus8);
        body.push(0xf8 | info.bit_depth_chroma_minus8);
        body.push(0); // numOfSequenceParameterSetExt
    }
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(b"avcC");
    out.extend_from_slice(&body);
    Some(out)
}

/// Collects parameter sets from NAL units, in the order first seen and
/// without exact repeats.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct ParameterSets {
    /// Whose NAL unit headers [`Self::collect`] reads.
    pub codec: NalCodec,
    /// HEVC only.
    pub vps: Vec<Vec<u8>>,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
}

impl ParameterSets {
    /// An empty collection for `codec`'s NAL units.
    pub fn new(codec: NalCodec) -> Self {
        Self {
            codec,
            ..Self::default()
        }
    }

    /// Records `nal` if it is a parameter set, returning whether it was one
    /// this collection had not seen before.
    pub fn collect(&mut self, nal: &[u8]) -> bool {
        let list = match (self.codec, self.codec.nal_type(nal)) {
            (NalCodec::Hevc, NAL_VPS) => &mut self.vps,
            (NalCodec::Hevc, NAL_SPS) | (NalCodec::H264, AVC_NAL_SPS) => &mut self.sps,
            (NalCodec::Hevc, NAL_PPS) | (NalCodec::H264, AVC_NAL_PPS) => &mut self.pps,
            _ => return false,
        };
        if list.iter().any(|known| known == nal) {
            return false;
        }
        list.push(nal.to_vec());
        true
    }

    /// Whether every kind of parameter set has been seen.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn is_complete(&self) -> bool {
        (self.codec == NalCodec::H264 || !self.vps.is_empty())
            && !self.sps.is_empty()
            && !self.pps.is_empty()
    }

    /// Whether every parameter set in `other` is one of these.
    pub fn contains_all(&self, other: &Self) -> bool {
        fn within(known: &[Vec<u8>], units: &[Vec<u8>]) -> bool {
            units.iter().all(|unit| known.contains(unit))
        }
        within(&self.vps, &other.vps)
            && within(&self.sps, &other.sps)
            && within(&self.pps, &other.pps)
    }

    /// The `hvcC` these HEVC parameter sets make.
    pub fn hvcc(&self) -> Option<Vec<u8>> {
        if self.codec != NalCodec::Hevc {
            return None;
        }
        hvcc_box(&refs(&self.vps), &refs(&self.sps), &refs(&self.pps))
    }

    /// The `avcC` these H.264 parameter sets make.
    pub fn avcc(&self) -> Option<Vec<u8>> {
        if self.codec != NalCodec::H264 {
            return None;
        }
        avcc_box(&refs(&self.sps), &refs(&self.pps))
    }

    /// These HEVC parameter sets with every SPS rewritten to signal `color`
    /// and `range` in its VUI, as an encoder that does not write them itself
    /// needs for its `hvcC`. Any VUI the encoder wrote keeps its other fields.
    /// `None` for H.264, or when an SPS cannot be rewritten.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn with_hevc_color(
        &self,
        color: crate::ColorDescription,
        range: crate::ColorRange,
    ) -> Option<Self> {
        if self.codec != NalCodec::Hevc {
            return None;
        }
        let signal = zvidlib_hevc_syntax::VideoSignalType {
            // §E.3.1 Table E.2: unspecified.
            video_format: 5,
            video_full_range_flag: range == crate::ColorRange::Full,
            color_description: Some(zvidlib_hevc_syntax::ColorDescription {
                color_primaries: color.color_primaries,
                transfer_characteristics: color.transfer_characteristics,
                matrix_coeffs: color.matrix_coefficients,
            }),
        };
        let sps = self
            .sps
            .iter()
            .map(|nal| {
                let header = nal.get(..2)?;
                let body = zvidlib_hevc_syntax::sps_with_video_signal(&rbsp(nal)[2..], signal)?;
                let mut out = header.to_vec();
                out.extend(zvidlib_hevc_syntax::encoder::nal::escape_rbsp(&body));
                Some(out)
            })
            .collect::<Option<_>>()?;
        Some(Self {
            sps,
            ..self.clone()
        })
    }

    /// The track's decoder configuration: `hvcC` or `avcC`.
    pub fn decoder_config(&self) -> Option<Vec<u8>> {
        match self.codec {
            NalCodec::Hevc => self.hvcc(),
            NalCodec::H264 => self.avcc(),
        }
    }
}

fn refs(list: &[Vec<u8>]) -> Vec<&[u8]> {
    list.iter().map(Vec::as_slice).collect()
}

/// One access unit from a platform encoder, reframed for an `hvc1` or `avc1`
/// track.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccessUnit {
    /// The VCL and SEI NAL units, four-byte length-prefixed.
    pub data: Vec<u8>,
    /// Whether the picture is a random access point.
    pub is_irap: bool,
}

/// Splits an Annex B access unit into its in-band parameter sets, which are
/// added to `sets` and classified by its [`ParameterSets::codec`], and the
/// length-prefixed rest. `None` when the unit carries
/// no picture - an encoder that emits its parameter sets on their own, ahead
/// of the first picture, produces one of these.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn reframe_access_unit(stream: &[u8], sets: &mut ParameterSets) -> Option<AccessUnit> {
    reframe_units(split_annex_b(stream), sets)
}

/// Splits four-byte length-prefixed NAL units, the framing VideoToolbox
/// already emits. `None` when the data ends inside a length or a unit.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn split_length_prefixed(data: &[u8]) -> Option<Vec<&[u8]>> {
    let mut units = Vec::new();
    let mut rest = data;
    while !rest.is_empty() {
        let length = u32::from_be_bytes(rest.get(..4)?.try_into().ok()?) as usize;
        units.push(rest.get(4..)?.get(..length)?);
        rest = &rest[4 + length..];
    }
    Some(units)
}

/// [`reframe_access_unit`] for an access unit that is already four-byte
/// length-prefixed: the parameter sets and delimiters are taken out and the
/// rest re-emitted. `None` when the data is truncated or carries no picture.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn reframe_length_prefixed(data: &[u8], sets: &mut ParameterSets) -> Option<AccessUnit> {
    reframe_units(split_length_prefixed(data)?, sets)
}

fn reframe_units(units: Vec<&[u8]>, sets: &mut ParameterSets) -> Option<AccessUnit> {
    let codec = sets.codec;
    let mut is_irap = false;
    let mut has_picture = false;
    let mut picture = Vec::new();
    for unit in units {
        if codec.is_out_of_band(unit) {
            sets.collect(unit);
        } else {
            is_irap |= codec.is_irap(unit);
            has_picture |= codec.is_vcl(unit);
            picture.push(unit);
        }
    }
    has_picture.then(|| AccessUnit {
        data: length_prefixed(picture),
        is_irap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Codec, CodecProfile, ColorRange, HardwarePreference, Limits, PixelFormat,
        VideoDecoderConfig, VideoDecoderFactory, VideoDimensions, VideoEncoderConfig,
        VideoEncoderFactory,
    };

    /// Parameter sets and the matching `hvcC` from zvidlib's own encoder.
    fn zvidlib_hvcc(width: u32, height: u32) -> Vec<u8> {
        zvidlib_hvcc_signaling(width, height, None)
    }

    fn zvidlib_hvcc_signaling(
        width: u32,
        height: u32,
        color_description: Option<crate::ColorDescription>,
    ) -> Vec<u8> {
        let limits = Limits::default();
        let config = VideoEncoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: VideoDimensions::new(width, height, &limits).unwrap(),
            input_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            timescale: 30,
            frame_duration: 1,
            configuration: vec![30],
            color_description,
        };
        crate::native_hevc_video_encoder_factory()
            .create(&config, &limits)
            .unwrap()
            .config()
            .decoder_config
            .clone()
    }

    /// NAL units listed in an `hvcC` box, by type.
    fn hvcc_units(hvcc: &[u8]) -> Vec<(u8, Vec<u8>)> {
        let body = &hvcc[8..];
        let mut rest = &body[23..];
        let mut units = Vec::new();
        for _ in 0..body[22] {
            let kind = rest[0] & 0x3f;
            let count = u16::from_be_bytes([rest[1], rest[2]]);
            rest = &rest[3..];
            for _ in 0..count {
                let len = u16::from_be_bytes([rest[0], rest[1]]) as usize;
                units.push((kind, rest[2..2 + len].to_vec()));
                rest = &rest[2 + len..];
            }
        }
        units
    }

    /// The `hvcC` zvidlib's own encoder declares for a Range Extensions stream from
    /// `input_format`, rebuilt from its parameter sets as a platform encoder's would be.
    fn rebuilt_rext_hvcc(input_format: PixelFormat) -> Vec<u8> {
        let limits = Limits::default();
        let config = VideoEncoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcRext,
            coded_dimensions: VideoDimensions::new(64, 48, &limits).unwrap(),
            input_format,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            timescale: 30,
            frame_duration: 1,
            configuration: vec![30],
            color_description: None,
        };
        let declared = crate::native_hevc_video_encoder_factory()
            .create(&config, &limits)
            .unwrap()
            .config()
            .decoder_config
            .clone();
        let mut sets = ParameterSets::default();
        for (_, unit) in hvcc_units(&declared) {
            sets.collect(&unit);
        }
        sets.hvcc().unwrap()
    }

    #[test]
    fn a_range_extensions_hvcc_is_told_apart_from_main_and_from_other_formats() {
        for (format, chroma, depth) in [
            (PixelFormat::Yuv422p10, 2, 10),
            (PixelFormat::Yuv444p10, 3, 10),
            (PixelFormat::Rgba8, 3, 8),
            (PixelFormat::Yuv420p12, 1, 12),
        ] {
            let hvcc = rebuilt_rext_hvcc(format);
            assert!(hvcc_declares_rext(&hvcc, chroma, depth), "{format:?}");
            for (other_chroma, other_depth) in [(chroma ^ 1, depth), (chroma, depth + 2)] {
                assert!(
                    !hvcc_declares_rext(&hvcc, other_chroma, other_depth),
                    "{format:?} is not {other_chroma} at {other_depth} bits"
                );
            }
            assert!(!hvcc_declares_rext(&hvcc[..26], chroma, depth), "truncated");
        }
        // Main is profile 1, whatever its chroma format and depth.
        assert!(!hvcc_declares_rext(&zvidlib_hvcc(64, 48), 1, 8));
    }

    #[test]
    fn rebuilds_zvidlibs_hvcc_from_an_annex_b_stream() {
        let expected = zvidlib_hvcc(64, 48);
        let units = hvcc_units(&expected);
        // The parameter sets as an encoder would emit them in-band, with
        // three- and four-byte start codes and an access unit delimiter.
        let mut stream = vec![0, 0, 0, 1, NAL_AUD << 1, 1, 0x50];
        for (index, (_, unit)) in units.iter().enumerate() {
            let start: &[u8] = if index % 2 == 0 {
                &[0, 0, 1]
            } else {
                &[0, 0, 0, 1]
            };
            stream.extend_from_slice(start);
            stream.extend_from_slice(unit);
        }
        let mut sets = ParameterSets::default();
        assert!(
            reframe_access_unit(&stream, &mut sets).is_none(),
            "no picture"
        );
        assert!(sets.is_complete());
        // Repeats are ignored.
        for nal in split_annex_b(&stream) {
            assert!(!sets.collect(nal));
        }
        assert!(sets.contains_all(&sets));
        assert!(!ParameterSets::default().contains_all(&sets));
        let built = sets.hvcc().unwrap();
        assert_eq!(hvcc_units(&built), units);
        // Profile, compatibility flags, level, chroma format and bit depths
        // match. zvidlib leaves the SPS constraint flags and temporal layer
        // fields zero where this copies them from the SPS.
        assert_eq!(built[..14], expected[..14]);
        assert_eq!(built[20..27], expected[20..27]);
        assert_eq!(built[29] & 3, 3, "four-byte NAL lengths");

        let sps = &units.iter().find(|(kind, _)| *kind == NAL_SPS).unwrap().1;
        let info = parse_sps(sps).unwrap();
        assert_eq!((info.width, info.height), (64, 48));
        assert_eq!(info.profile_byte & 0x1f, 1, "Main profile");
        assert_eq!(info.chroma_format_idc, 1);
        assert_eq!(built[14..20], info.constraint_flags.to_be_bytes()[2..]);

        // zvidlib's decoder accepts the rebuilt configuration.
        let limits = Limits::default();
        let config = VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: VideoDimensions::new(64, 48, &limits).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: built,
        };
        crate::native_hevc_video_decoder_factory()
            .create(&config, &limits)
            .unwrap();
    }

    #[test]
    fn hevc_color_rewrites_only_the_sps_as_zvidlibs_encoder_writes_it() {
        let mut sets = ParameterSets::new(NalCodec::Hevc);
        for (_, unit) in hvcc_units(&zvidlib_hvcc(64, 48)) {
            sets.collect(&unit);
        }
        for color in [crate::ColorDescription::HDR10, crate::ColorDescription::HLG] {
            let signaled = sets.with_hevc_color(color, ColorRange::Limited).unwrap();
            assert_eq!((&signaled.vps, &signaled.pps), (&sets.vps, &sets.pps));
            assert_ne!(signaled.sps, sets.sps);
            // The rewrite is the native encoder's own SPS for that color,
            // emulation prevention included.
            assert_eq!(
                hvcc_units(&signaled.hvcc().unwrap()),
                hvcc_units(&zvidlib_hvcc_signaling(64, 48, Some(color)))
            );
            // Rewriting an SPS that already signals a color replaces it.
            assert_eq!(
                signaled.with_hevc_color(color, ColorRange::Limited),
                Some(signaled.clone())
            );
        }
        assert_eq!(
            ParameterSets::new(NalCodec::H264)
                .with_hevc_color(crate::ColorDescription::HDR10, ColorRange::Limited),
            None
        );
        let mut broken = sets.clone();
        broken.sps = vec![vec![0x42, 0x01, 0xff]];
        assert_eq!(
            broken.with_hevc_color(crate::ColorDescription::HDR10, ColorRange::Limited),
            None
        );
    }

    #[test]
    fn reframes_an_access_unit_without_its_parameter_sets() {
        let stream = [
            0, 0, 0, 1, 0x40, 1, 7, 0, 0, 1, 0x4e, 1, 5, 0, 0, 1, 0x26, 1, 9, 9, 0, 0,
        ];
        let units = split_annex_b(&stream);
        assert_eq!(
            units,
            [&[0x40, 1, 7][..], &[0x4e, 1, 5][..], &[0x26, 1, 9, 9][..]]
        );
        assert_eq!(nal_type(units[0]), NAL_VPS);
        assert!(is_out_of_band(units[0]));
        assert!(is_irap(units[2]), "IDR_W_RADL");

        let mut sets = ParameterSets::default();
        let unit = reframe_access_unit(&stream, &mut sets).unwrap();
        // The VPS moves to the parameter sets; the SEI stays with the picture.
        assert_eq!(sets.vps, [vec![0x40, 1, 7]]);
        assert_eq!(
            unit.data,
            [0, 0, 0, 3, 0x4e, 1, 5, 0, 0, 0, 4, 0x26, 1, 9, 9]
        );
        assert!(unit.is_irap);

        // A TRAIL_R picture is not a random access point.
        let trailing = [0, 0, 1, 0x02, 1, 0xaa];
        let unit = reframe_access_unit(&trailing, &mut sets).unwrap();
        assert!(!unit.is_irap);
        assert_eq!(unit.data, [0, 0, 0, 3, 0x02, 1, 0xaa]);
    }

    #[test]
    fn reframes_a_length_prefixed_access_unit_without_its_parameter_sets() {
        // VPS, AUD, prefix SEI and an IDR slice, as VideoToolbox would frame them.
        let sample = [
            0,
            0,
            0,
            3,
            0x40,
            1,
            7,
            0,
            0,
            0,
            3,
            NAL_AUD << 1,
            1,
            0x50,
            0,
            0,
            0,
            3,
            0x4e,
            1,
            5,
            0,
            0,
            0,
            4,
            0x26,
            1,
            9,
            9,
        ];
        assert_eq!(split_length_prefixed(&sample).unwrap().len(), 4);
        let mut sets = ParameterSets::default();
        let unit = reframe_length_prefixed(&sample, &mut sets).unwrap();
        assert_eq!(sets.vps, [vec![0x40, 1, 7]]);
        assert_eq!(
            unit.data,
            [0, 0, 0, 3, 0x4e, 1, 5, 0, 0, 0, 4, 0x26, 1, 9, 9]
        );
        assert!(unit.is_irap);

        // Truncated in a length, truncated in a unit, and no picture at all.
        assert!(split_length_prefixed(&sample[..2]).is_none());
        assert!(reframe_length_prefixed(&sample[..sample.len() - 1], &mut sets).is_none());
        assert!(reframe_length_prefixed(&sample[..7], &mut sets).is_none());
    }

    /// A High profile level 3.0 SPS and a PPS, as x264 writes them.
    const AVC_HIGH_SPS: [u8; 25] = [
        0x67, 0x64, 0x00, 0x1e, 0xac, 0xd9, 0x40, 0xa0, 0x2f, 0xf9, 0x61, 0x00, 0x00, 0x03, 0x00,
        0x01, 0x00, 0x00, 0x03, 0x00, 0x3c, 0x8f, 0x16, 0x2d, 0x96,
    ];
    const AVC_PPS: [u8; 5] = [0x68, 0xeb, 0xe3, 0xcb, 0x22];

    #[test]
    fn builds_an_avcc_from_h264_parameter_sets() {
        let info = parse_avc_sps(&AVC_HIGH_SPS).unwrap();
        assert_eq!(
            info,
            AvcSpsInfo {
                profile_idc: 100,
                constraint_flags: 0,
                level_idc: 30,
                chroma_format_idc: 1,
                bit_depth_luma_minus8: 0,
                bit_depth_chroma_minus8: 0,
            }
        );
        assert!(parse_avc_sps(&AVC_PPS).is_none(), "not an SPS");

        let mut sets = ParameterSets::new(NalCodec::H264);
        assert!(sets.collect(&AVC_HIGH_SPS));
        assert!(!sets.is_complete(), "no PPS yet");
        assert!(sets.collect(&AVC_PPS));
        assert!(!sets.collect(&AVC_PPS), "repeats are ignored");
        assert!(sets.is_complete(), "H.264 has no VPS");
        assert!(sets.hvcc().is_none());
        let avcc = sets.decoder_config().unwrap();
        assert_eq!(avcc, sets.avcc().unwrap());
        let mut expected = vec![0, 0, 0, 0];
        expected.extend_from_slice(b"avcC");
        expected.extend_from_slice(&[1, 100, 0, 30, 0xff, 0xe1, 0, 25]);
        expected.extend_from_slice(&AVC_HIGH_SPS);
        expected.extend_from_slice(&[1, 0, 5]);
        expected.extend_from_slice(&AVC_PPS);
        // 4:2:0, 8-bit luma and chroma, no SPS extensions.
        expected.extend_from_slice(&[0xfd, 0xf8, 0xf8, 0]);
        expected[3] = expected.len() as u8;
        assert_eq!(avcc, expected);

        // A Baseline SPS has no chroma fields, and its avcC no trailer.
        let baseline = [0x67, 0x42, 0xc0, 0x1e, 0xda, 0x02, 0x80, 0xbf, 0xe5, 0x84];
        let info = parse_avc_sps(&baseline).unwrap();
        assert_eq!((info.profile_idc, info.constraint_flags), (66, 0xc0));
        assert_eq!(info.chroma_format_idc, 1);
        let avcc = avcc_box(&[&baseline], &[&AVC_PPS]).unwrap();
        assert_eq!(
            avcc.len(),
            8 + 6 + 2 + baseline.len() + 1 + 2 + AVC_PPS.len()
        );
        assert!(avcc_box(&[&baseline], &[]).is_none(), "no PPS");
    }

    #[test]
    fn reframes_an_h264_access_unit_without_its_parameter_sets() {
        // AUD, SPS, PPS, SEI and an IDR slice, then a non-IDR slice.
        let mut stream = vec![0, 0, 0, 1, 0x09, 0xf0];
        for unit in [
            &AVC_HIGH_SPS[..],
            &AVC_PPS,
            &[0x06, 5, 1, 0x80],
            &[0x65, 0x88, 9],
        ] {
            stream.extend_from_slice(&[0, 0, 1]);
            stream.extend_from_slice(unit);
        }
        let mut sets = ParameterSets::new(NalCodec::H264);
        let unit = reframe_access_unit(&stream, &mut sets).unwrap();
        assert_eq!(sets.sps, [AVC_HIGH_SPS.to_vec()]);
        assert_eq!(sets.pps, [AVC_PPS.to_vec()]);
        assert!(sets.vps.is_empty());
        assert!(unit.is_irap, "IDR");
        assert_eq!(
            unit.data,
            [0, 0, 0, 4, 0x06, 5, 1, 0x80, 0, 0, 0, 3, 0x65, 0x88, 9]
        );

        let trailing = [0, 0, 0, 2, 0x41, 0x9a];
        let unit = reframe_length_prefixed(&trailing, &mut sets).unwrap();
        assert!(!unit.is_irap, "non-IDR slice");
        assert_eq!(unit.data, trailing);
        // Parameter sets alone are no picture.
        let mut header = vec![0, 0, 0, AVC_PPS.len() as u8];
        header.extend_from_slice(&AVC_PPS);
        assert!(reframe_length_prefixed(&header, &mut sets).is_none());

        // Read as HEVC, the same SPS byte is not a parameter set.
        assert!(!ParameterSets::default().collect(&AVC_HIGH_SPS));
        assert_eq!(NalCodec::H264.nal_type(&[0x65]), AVC_NAL_IDR);
        assert!(NalCodec::H264.is_out_of_band(&[0x6d]), "SPS extension");
        assert!(!NalCodec::H264.is_vcl(&[0x06]), "SEI");
    }

    #[test]
    fn removes_emulation_prevention() {
        assert_eq!(rbsp(&[1, 0, 0, 3, 1, 0, 0, 3]), [1, 0, 0, 1, 0, 0]);
    }
}
