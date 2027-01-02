//! HDR tone mapping: Dolby Vision display-management metadata driven
//! conversion to SDR (BT.709, 100 nits) and to HDR10 (PQ, BT.2020, with
//! static metadata), and a generic PQ/HLG fallback for video that has no
//! usable Dolby Vision metadata.
//!
//! # Dolby Vision path
//!
//! [`tone_map_dolby_vision`] takes a reconstructed PQ BT.2020 frame (a
//! profile 8.1 base layer, or the output of profile 5 reshaping or profile 7
//! composition) and its per-frame [`DisplayMetadata`]:
//!
//! 1. The frame's [`Level1`] minimum and maximum PQ set the source range of a
//!    BT.2390 EETF (ITU-R BT.2390 §5.4), so each frame is compressed only as
//!    much as its own content needs.
//! 2. The EETF maps the maximum of each pixel's R, G and B (in PQ) to the
//!    target range, and all three channels are scaled by the same linear
//!    ratio, which keeps hue.
//! 3. When the metadata carries a trim for the target ([`Level8`] trims win
//!    over [`Level2`] ones, as content mapping v4.0 supersedes v2.9), its
//!    slope, offset and power are applied to the mapped signal, normalized
//!    to the target range, as `(slope * x + offset) ^ power`, and its
//!    saturation gain and chroma weight to the pixel's saturation.
//!
//! The curve is zvidlib's own, built from the public BT.2390 EETF and the
//! published meaning of the metadata levels. It is not Dolby's proprietary
//! display-management algorithm, so output is close to, but not the same as,
//! a Dolby Vision certified display or decoder.
//!
//! [`Hdr10Metadata::from_dolby_vision`] derives the HDR10 static metadata
//! (SMPTE ST 2086 mastering display and CTA-861.3 MaxCLL/MaxFALL) for such
//! output from the stream's [`Level6`] values, or from its per-frame levels
//! when there are none.
//!
//! # Fallback
//!
//! [`tone_map_static`] tone maps PQ or HLG video from its static metadata
//! alone, with the same EETF but a fixed source range. [`tone_map`] picks
//! between the two: the Dolby Vision path when the frame has metadata with
//! [`Level1`] and the base layer is PQ, the fallback otherwise.

use zvidlib_core::media::{
    ColorDescription, ColorRange, PixelFormat, Plane, VideoDimensions, VideoFrame,
};

use crate::{Error, ErrorKind, Limits, Result};

// ---------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------

/// The largest 12-bit PQ code Dolby Vision metadata uses (10 000 nits).
pub const PQ_CODE_MAX: u16 = 4095;

/// The 12-bit code of the neutral (no-op) value of every trim parameter.
pub const TRIM_NEUTRAL: u16 = 2048;

/// How far, in 12-bit PQ codes, a trim's target may be from the requested
/// target and still apply to it.
pub const TRIM_TARGET_TOLERANCE: u16 = 20;

/// Dolby Vision level 1 metadata: the frame's content range as 12-bit PQ
/// codes (0 to [`PQ_CODE_MAX`]) of the per-pixel maximum of R, G and B.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Level1 {
    pub min_pq: u16,
    pub max_pq: u16,
    pub avg_pq: u16,
}

/// One trim pass for a target display, as Dolby Vision level 2 (content
/// mapping v2.9) and level 8 (content mapping v4.0) metadata carry it.
///
/// Every parameter is its raw 12-bit code, with [`TRIM_NEUTRAL`] meaning no
/// change: slope, power and saturation gain are `code / 4096 + 0.5`, offset
/// and chroma weight are `code / 4096 - 0.5`. Level 8 names its target by a
/// display index; `target_max_pq` is that display's peak as a 12-bit PQ code,
/// which the caller resolves (from level 10 metadata, for example).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Trim {
    pub target_max_pq: u16,
    pub slope: u16,
    pub offset: u16,
    pub power: u16,
    pub chroma_weight: u16,
    pub saturation_gain: u16,
}

impl Trim {
    /// A trim for `target_max_pq` that changes nothing.
    #[must_use]
    pub const fn neutral(target_max_pq: u16) -> Self {
        Self {
            target_max_pq,
            slope: TRIM_NEUTRAL,
            offset: TRIM_NEUTRAL,
            power: TRIM_NEUTRAL,
            chroma_weight: TRIM_NEUTRAL,
            saturation_gain: TRIM_NEUTRAL,
        }
    }

    fn factors(&self) -> TrimFactors {
        let code = |value: u16| f32::from(value.min(PQ_CODE_MAX)) / 4096.0;
        TrimFactors {
            slope: code(self.slope) + 0.5,
            offset: code(self.offset) - 0.5,
            power: code(self.power) + 0.5,
            chroma_weight: code(self.chroma_weight) - 0.5,
            saturation_gain: code(self.saturation_gain) + 0.5,
        }
    }
}

/// A level 2 trim (content mapping v2.9).
pub type Level2 = Trim;
/// A level 8 trim (content mapping v4.0).
pub type Level8 = Trim;

/// Dolby Vision level 6 metadata: the stream's ST 2086 and CTA-861.3 values.
/// Zero means unknown, as in the metadata itself.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Level6 {
    /// Mastering display peak, in nits.
    pub max_display_mastering_luminance: u16,
    /// Mastering display black level, in 0.0001 nits.
    pub min_display_mastering_luminance: u16,
    /// MaxCLL, in nits.
    pub max_content_light_level: u16,
    /// MaxFALL, in nits.
    pub max_frame_average_light_level: u16,
}

/// One frame's Dolby Vision display-management metadata, as the RPU carries
/// it.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DisplayMetadata {
    /// The RPU's `source_min_pq`: the mastering display black as a 12-bit PQ
    /// code.
    pub source_min_pq: u16,
    /// The RPU's `source_max_pq`: the mastering display peak as a 12-bit PQ
    /// code.
    pub source_max_pq: u16,
    pub level1: Option<Level1>,
    pub level2: Vec<Level2>,
    pub level6: Option<Level6>,
    pub level8: Vec<Level8>,
}

/// Which metadata level a trim came from.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TrimLevel {
    Level2,
    Level8,
}

impl DisplayMetadata {
    /// The trim that applies to a target display whose peak is
    /// `target_max_pq` (a 12-bit PQ code): the nearest level 8 trim within
    /// [`TRIM_TARGET_TOLERANCE`] codes, or else the nearest such level 2
    /// trim.
    #[must_use]
    pub fn trim_for(&self, target_max_pq: u16) -> Option<(Trim, TrimLevel)> {
        let nearest = |trims: &[Trim]| {
            trims
                .iter()
                .filter(|trim| trim.target_max_pq.abs_diff(target_max_pq) <= TRIM_TARGET_TOLERANCE)
                .min_by_key(|trim| trim.target_max_pq.abs_diff(target_max_pq))
                .copied()
        };
        nearest(&self.level8)
            .map(|trim| (trim, TrimLevel::Level8))
            .or_else(|| nearest(&self.level2).map(|trim| (trim, TrimLevel::Level2)))
    }
}

// ---------------------------------------------------------------------
// Targets and static metadata
// ---------------------------------------------------------------------

/// What to tone map to.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum ToneMapTarget {
    /// SDR: BT.709 primaries, transfer and matrix, for a 100-nit display.
    /// Output is 8-bit 4:2:0 limited range ([`PixelFormat::Yuv420p8`]),
    /// tagged [`ColorDescription::BT709`].
    Sdr,
    /// HDR10: BT.2020 primaries and matrix with the PQ transfer, for a
    /// display whose peak is `max_luminance` nits. Output is 10-bit 4:2:0
    /// limited range ([`PixelFormat::Yuv420p10`]), tagged
    /// [`ColorDescription::HDR10`].
    Hdr10 { max_luminance: u16 },
}

impl ToneMapTarget {
    /// The SDR reference white, in nits.
    pub const SDR_PEAK_NITS: u16 = 100;

    /// The target display peak, in nits.
    #[must_use]
    pub fn peak_nits(self) -> u16 {
        match self {
            Self::Sdr => Self::SDR_PEAK_NITS,
            Self::Hdr10 { max_luminance } => max_luminance,
        }
    }

    /// The target display peak as a 12-bit PQ code, as trims name it.
    #[must_use]
    pub fn peak_pq_code(self) -> u16 {
        pq_code_from_nits(f32::from(self.peak_nits()))
    }

    /// The color description of the output.
    #[must_use]
    pub fn color_description(self) -> ColorDescription {
        match self {
            Self::Sdr => ColorDescription::BT709,
            Self::Hdr10 { .. } => ColorDescription::HDR10,
        }
    }
}

/// CIE 1931 chromaticities of a mastering display in SMPTE ST 2086 units of
/// 0.00002.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DisplayPrimaries {
    pub red: (u16, u16),
    pub green: (u16, u16),
    pub blue: (u16, u16),
    pub white: (u16, u16),
}

impl DisplayPrimaries {
    /// Display P3 with a D65 white point, the usual Dolby Vision mastering
    /// display.
    pub const P3_D65: Self = Self {
        red: (34000, 16000),
        green: (13250, 34500),
        blue: (7500, 3000),
        white: (15635, 16450),
    };
    /// ITU-R BT.2020 with a D65 white point.
    pub const BT2020: Self = Self {
        red: (35400, 14600),
        green: (8500, 39850),
        blue: (6550, 2300),
        white: (15635, 16450),
    };
}

/// SMPTE ST 2086 mastering display color volume.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct MasteringDisplay {
    pub primaries: DisplayPrimaries,
    /// Peak luminance, in 0.0001 nits.
    pub max_luminance: u32,
    /// Black level, in 0.0001 nits.
    pub min_luminance: u32,
}

impl MasteringDisplay {
    /// The 24-byte big-endian body shared by the HEVC and AVC
    /// `mastering_display_color_volume` SEI message, the AV1 metadata OBU's
    /// `metadata_hdr_mdcv` and the ISOBMFF `mdcv` box: primaries in G, B, R
    /// order, the white point, then the peak and black luminance.
    #[must_use]
    pub fn payload(&self) -> [u8; 24] {
        let mut out = [0u8; 24];
        let p = self.primaries;
        let coordinates = [p.green, p.blue, p.red, p.white];
        for (index, (x, y)) in coordinates.into_iter().enumerate() {
            out[index * 4..index * 4 + 2].copy_from_slice(&x.to_be_bytes());
            out[index * 4 + 2..index * 4 + 4].copy_from_slice(&y.to_be_bytes());
        }
        out[16..20].copy_from_slice(&self.max_luminance.to_be_bytes());
        out[20..24].copy_from_slice(&self.min_luminance.to_be_bytes());
        out
    }
}

/// CTA-861.3 content light level: MaxCLL and MaxFALL in nits.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ContentLightLevel {
    pub max_content_light_level: u16,
    pub max_frame_average_light_level: u16,
}

impl ContentLightLevel {
    /// The 4-byte big-endian body shared by the `content_light_level_info`
    /// SEI message, the AV1 `metadata_hdr_cll` and the ISOBMFF `clli` box.
    #[must_use]
    pub fn payload(&self) -> [u8; 4] {
        let mut out = [0u8; 4];
        out[..2].copy_from_slice(&self.max_content_light_level.to_be_bytes());
        out[2..].copy_from_slice(&self.max_frame_average_light_level.to_be_bytes());
        out
    }
}

/// The static metadata an HDR10 stream carries.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Hdr10Metadata {
    /// Always [`ColorDescription::HDR10`].
    pub color_description: ColorDescription,
    pub mastering_display: MasteringDisplay,
    pub content_light_level: ContentLightLevel,
}

impl Hdr10Metadata {
    /// HDR10 static metadata for Dolby Vision video tone mapped to
    /// [`ToneMapTarget::Hdr10`] with a peak of `max_luminance` nits.
    ///
    /// The mastering display is `primaries` with the level 6 peak and black
    /// when the stream has them, or else its `source_max_pq` and
    /// `source_min_pq`. MaxCLL and MaxFALL are the level 6 values, or else
    /// the largest level 1 maximum and average over `frames` (the average
    /// is of PQ-encoded values, so this MaxFALL is an estimate). The peak,
    /// MaxCLL and MaxFALL are capped at `max_luminance`, which is as bright
    /// as the tone mapped output can be.
    pub fn from_dolby_vision<'a>(
        frames: impl IntoIterator<Item = &'a DisplayMetadata>,
        primaries: DisplayPrimaries,
        max_luminance: u16,
    ) -> Self {
        let mut level6: Option<Level6> = None;
        let mut source: Option<(u16, u16)> = None;
        let mut frame_max = 0_u16;
        let mut frame_avg = 0_u16;
        for frame in frames {
            if level6.is_none() {
                level6 = frame.level6;
            }
            if source.is_none() && frame.source_max_pq != 0 {
                source = Some((frame.source_min_pq, frame.source_max_pq));
            }
            if let Some(level1) = frame.level1 {
                frame_max = frame_max.max(level1.max_pq);
                frame_avg = frame_avg.max(level1.avg_pq);
            }
        }
        let level6 = level6.unwrap_or_default();
        let (source_min_pq, source_max_pq) = source.unwrap_or((0, 0));

        let cap = u32::from(max_luminance);
        let peak_nits = if level6.max_display_mastering_luminance != 0 {
            u32::from(level6.max_display_mastering_luminance)
        } else {
            nits_from_pq_code(source_max_pq).round() as u32
        };
        let min_luminance = if level6.min_display_mastering_luminance != 0 {
            u32::from(level6.min_display_mastering_luminance)
        } else {
            (nits_from_pq_code(source_min_pq) * 10_000.0).round() as u32
        };
        let max_cll = if level6.max_content_light_level != 0 {
            u32::from(level6.max_content_light_level)
        } else {
            nits_from_pq_code(frame_max).round() as u32
        };
        let max_fall = if level6.max_frame_average_light_level != 0 {
            u32::from(level6.max_frame_average_light_level)
        } else {
            nits_from_pq_code(frame_avg).round() as u32
        };
        let max_cll = max_cll.min(cap);
        let narrow = |value: u32| u16::try_from(value).unwrap_or(u16::MAX);
        Self {
            color_description: ColorDescription::HDR10,
            mastering_display: MasteringDisplay {
                primaries,
                max_luminance: peak_nits.min(cap) * 10_000,
                min_luminance,
            },
            content_light_level: ContentLightLevel {
                max_content_light_level: narrow(max_cll),
                max_frame_average_light_level: narrow(max_fall.min(max_cll)),
            },
        }
    }
}

/// The transfer function of an HDR input.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum HdrTransfer {
    /// SMPTE ST 2084 (PQ).
    Pq,
    /// ARIB STD-B67 hybrid log-gamma, displayed on the BT.2100 reference
    /// 1000-nit display.
    Hlg,
}

/// An HDR input as its static metadata describes it, for the fallback path.
/// Zero luminance values mean unknown.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct HdrSource {
    pub transfer: HdrTransfer,
    /// Mastering display peak, in nits.
    pub mastering_max_luminance: u16,
    /// Mastering display black level, in 0.0001 nits.
    pub mastering_min_luminance: u32,
    /// MaxCLL, in nits.
    pub max_content_light_level: u16,
}

impl HdrSource {
    /// The peak the fallback assumes for PQ video that gives neither MaxCLL
    /// nor a mastering peak, in nits.
    pub const DEFAULT_PQ_PEAK_NITS: u16 = 1000;
    /// The BT.2100 HLG reference display peak, in nits.
    pub const HLG_PEAK_NITS: u16 = 1000;

    /// PQ video with no static metadata.
    #[must_use]
    pub const fn pq() -> Self {
        Self {
            transfer: HdrTransfer::Pq,
            mastering_max_luminance: 0,
            mastering_min_luminance: 0,
            max_content_light_level: 0,
        }
    }

    /// HLG video.
    #[must_use]
    pub const fn hlg() -> Self {
        Self {
            transfer: HdrTransfer::Hlg,
            ..Self::pq()
        }
    }

    /// The source range the fallback tone maps from, in nits: PQ video's
    /// MaxCLL, or else its mastering peak, or else
    /// [`DEFAULT_PQ_PEAK_NITS`](Self::DEFAULT_PQ_PEAK_NITS), over its
    /// mastering black; HLG video's reference display, from 0.
    #[must_use]
    pub fn range_nits(&self) -> (f32, f32) {
        match self.transfer {
            HdrTransfer::Hlg => (0.0, f32::from(Self::HLG_PEAK_NITS)),
            HdrTransfer::Pq => {
                let peak = [
                    self.max_content_light_level,
                    self.mastering_max_luminance,
                    Self::DEFAULT_PQ_PEAK_NITS,
                ]
                .into_iter()
                .find(|&nits| nits != 0)
                .unwrap_or(Self::DEFAULT_PQ_PEAK_NITS);
                (
                    self.mastering_min_luminance as f32 / 10_000.0,
                    f32::from(peak),
                )
            }
        }
    }
}

/// Which path [`tone_map`] took.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ToneMapPath {
    /// Driven by the frame's level 1 metadata, with the trim of `trim` when
    /// one applied to the target.
    DolbyVision { trim: Option<TrimLevel> },
    /// The static-metadata fallback.
    Fallback,
}

// ---------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------

/// Tone maps a Dolby Vision frame when it can, and falls back otherwise.
///
/// The Dolby Vision path runs when `dolby_vision` is present, has level 1
/// metadata, and `source` says the frame is PQ. Otherwise (no RPU, an RPU
/// without display-management metadata, or an HLG base layer such as
/// profile 8.4's) the frame is tone mapped from `source` alone, as
/// [`tone_map_static`] does.
pub fn tone_map(
    frame: &VideoFrame,
    dolby_vision: Option<&DisplayMetadata>,
    source: &HdrSource,
    target: ToneMapTarget,
    limits: &Limits,
) -> Result<(VideoFrame, ToneMapPath)> {
    match dolby_vision {
        Some(metadata) if metadata.level1.is_some() && source.transfer == HdrTransfer::Pq => {
            let (output, trim) = dolby_vision_frame(frame, metadata, target, limits)?;
            Ok((output, ToneMapPath::DolbyVision { trim }))
        }
        _ => Ok((
            tone_map_static(frame, source, target, limits)?,
            ToneMapPath::Fallback,
        )),
    }
}

/// Tone maps a reconstructed Dolby Vision frame (PQ, BT.2020) with its
/// per-frame metadata. Fails with `InvalidInput` when `metadata` has no level
/// 1 metadata; use [`tone_map`] to fall back instead.
pub fn tone_map_dolby_vision(
    frame: &VideoFrame,
    metadata: &DisplayMetadata,
    target: ToneMapTarget,
    limits: &Limits,
) -> Result<VideoFrame> {
    dolby_vision_frame(frame, metadata, target, limits).map(|(output, _)| output)
}

/// Tone maps PQ or HLG BT.2020 video from its static metadata, without
/// Dolby Vision metadata.
pub fn tone_map_static(
    frame: &VideoFrame,
    source: &HdrSource,
    target: ToneMapTarget,
    limits: &Limits,
) -> Result<VideoFrame> {
    let (min_nits, max_nits) = source.range_nits();
    let curve = Curve::new(
        source.transfer,
        pq_from_nits(min_nits),
        pq_from_nits(max_nits),
        target,
        None,
    )?;
    curve.apply(frame, limits)
}

fn dolby_vision_frame(
    frame: &VideoFrame,
    metadata: &DisplayMetadata,
    target: ToneMapTarget,
    limits: &Limits,
) -> Result<(VideoFrame, Option<TrimLevel>)> {
    let level1 = metadata.level1.ok_or_else(|| {
        invalid("Dolby Vision tone mapping needs level 1 metadata; use the fallback")
    })?;
    let trim = metadata.trim_for(target.peak_pq_code());
    let curve = Curve::new(
        HdrTransfer::Pq,
        pq_from_code(level1.min_pq),
        pq_from_code(level1.max_pq),
        target,
        trim.map(|(trim, _)| trim.factors()),
    )?;
    Ok((curve.apply(frame, limits)?, trim.map(|(_, level)| level)))
}

// ---------------------------------------------------------------------
// Transfer functions
// ---------------------------------------------------------------------

const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;

/// The ST 2084 EOTF: a PQ signal in 0..=1 to nits.
#[must_use]
pub fn nits_from_pq(signal: f32) -> f32 {
    let e = signal.clamp(0.0, 1.0).powf(1.0 / PQ_M2);
    let y = ((e - PQ_C1).max(0.0) / (PQ_C2 - PQ_C3 * e)).powf(1.0 / PQ_M1);
    y * 10_000.0
}

/// The ST 2084 inverse EOTF: nits to a PQ signal in 0..=1.
#[must_use]
pub fn pq_from_nits(nits: f32) -> f32 {
    let y = (nits / 10_000.0).clamp(0.0, 1.0).powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y)).powf(PQ_M2)
}

fn pq_from_code(code: u16) -> f32 {
    f32::from(code.min(PQ_CODE_MAX)) / f32::from(PQ_CODE_MAX)
}

fn nits_from_pq_code(code: u16) -> f32 {
    nits_from_pq(pq_from_code(code))
}

fn pq_code_from_nits(nits: f32) -> u16 {
    (pq_from_nits(nits) * f32::from(PQ_CODE_MAX)).round() as u16
}

const HLG_A: f32 = 0.178_832_77;
const HLG_B: f32 = 0.284_668_92;
const HLG_C: f32 = 0.559_910_7;
const HLG_SYSTEM_GAMMA: f32 = 1.2;

fn hlg_inverse_oetf(signal: f32) -> f32 {
    let signal = signal.clamp(0.0, 1.0);
    if signal <= 0.5 {
        signal * signal / 3.0
    } else {
        (((signal - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
    }
}

/// BT.2100 HLG to display light on the 1000-nit reference display, in nits.
fn hlg_to_nits(rgb: [f32; 3]) -> [f32; 3] {
    let scene = rgb.map(hlg_inverse_oetf);
    let luminance = BT2020_KR * scene[0] + BT2020_KG * scene[1] + BT2020_KB * scene[2];
    let gain = f32::from(HdrSource::HLG_PEAK_NITS) * luminance.powf(HLG_SYSTEM_GAMMA - 1.0);
    scene.map(|value| value * gain)
}

const BT2020_KR: f32 = 0.2627;
const BT2020_KB: f32 = 0.0593;
const BT2020_KG: f32 = 1.0 - BT2020_KR - BT2020_KB;
const BT709_KR: f32 = 0.2126;
const BT709_KB: f32 = 0.0722;

/// Linear BT.2020 RGB to linear BT.709 RGB (both D65).
const BT2020_TO_BT709: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641, -0.072_850],
    [-0.124_550, 1.132_9, -0.008_349],
    [-0.018_151, -0.100_579, 1.118_73],
];

// ---------------------------------------------------------------------
// The curve
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct TrimFactors {
    slope: f32,
    offset: f32,
    power: f32,
    chroma_weight: f32,
    saturation_gain: f32,
}

struct Curve {
    transfer: HdrTransfer,
    source_min: f32,
    source_max: f32,
    target_min: f32,
    target_max: f32,
    target: ToneMapTarget,
    trim: Option<TrimFactors>,
}

impl Curve {
    fn new(
        transfer: HdrTransfer,
        source_min: f32,
        source_max: f32,
        target: ToneMapTarget,
        trim: Option<TrimFactors>,
    ) -> Result<Self> {
        if target.peak_nits() == 0 {
            return Err(invalid("the tone mapping target peak must be nonzero"));
        }
        Ok(Self {
            transfer,
            source_min,
            source_max,
            target_min: 0.0,
            target_max: pq_from_nits(f32::from(target.peak_nits())),
            target,
            trim,
        })
    }

    /// The BT.2390 EETF on a PQ signal, then the trim's slope, offset and
    /// power.
    fn map_pq(&self, signal: f32) -> f32 {
        let mapped = self.eetf(signal);
        let Some(trim) = self.trim else {
            return mapped.min(self.target_max);
        };
        let range = self.target_max - self.target_min;
        let x = ((mapped - self.target_min) / range).clamp(0.0, 1.0);
        let trimmed = (trim.slope * x + trim.offset)
            .clamp(0.0, 1.0)
            .powf(trim.power);
        trimmed * range + self.target_min
    }

    fn eetf(&self, signal: f32) -> f32 {
        let source_range = self.source_max - self.source_min;
        if source_range <= f32::EPSILON || self.source_max <= self.target_max {
            return signal;
        }
        let e1 = ((signal - self.source_min) / source_range).clamp(0.0, 1.0);
        let min_lum = (self.target_min - self.source_min) / source_range;
        let max_lum = (self.target_max - self.source_min) / source_range;
        let knee = 1.5 * max_lum - 0.5;
        let e2 = if e1 < knee {
            e1
        } else {
            let t = (e1 - knee) / (1.0 - knee);
            let t2 = t * t;
            let t3 = t2 * t;
            (2.0 * t3 - 3.0 * t2 + 1.0) * knee
                + (t3 - 2.0 * t2 + t) * (1.0 - knee)
                + (-2.0 * t3 + 3.0 * t2) * max_lum
        };
        let e3 = e2 + min_lum * (1.0 - e2).powi(4);
        e3 * source_range + self.source_min
    }

    /// One pixel: nonlinear BT.2020 R'G'B' in, output R'G'B' in the target's
    /// primaries and transfer.
    fn pixel(&self, rgb: [f32; 3]) -> [f32; 3] {
        let linear = match self.transfer {
            HdrTransfer::Pq => rgb.map(nits_from_pq),
            HdrTransfer::Hlg => hlg_to_nits(rgb),
        };
        let peak = linear[0].max(linear[1]).max(linear[2]);
        let mut mapped = if peak > 0.0 {
            let peak_pq = pq_from_nits(peak);
            let mapped_pq = self.map_pq(peak_pq);
            let ratio = nits_from_pq(mapped_pq) / peak;
            let mut out = linear.map(|value| value * ratio);
            if let Some(trim) = self.trim {
                let compression = if peak_pq > 0.0 {
                    (1.0 - mapped_pq / peak_pq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let saturation =
                    (trim.saturation_gain * (1.0 - trim.chroma_weight * compression)).max(0.0);
                let luminance = BT2020_KR * out[0] + BT2020_KG * out[1] + BT2020_KB * out[2];
                out = out.map(|value| luminance + saturation * (value - luminance));
            }
            out
        } else {
            [0.0; 3]
        };
        let peak_nits = f32::from(self.target.peak_nits());
        match self.target {
            ToneMapTarget::Sdr => {
                let converted = BT2020_TO_BT709
                    .map(|row| row[0] * mapped[0] + row[1] * mapped[1] + row[2] * mapped[2]);
                // BT.1886 with a zero black level: the inverse of a 2.4 power.
                converted.map(|value| (value / peak_nits).clamp(0.0, 1.0).powf(1.0 / 2.4))
            }
            ToneMapTarget::Hdr10 { .. } => {
                mapped = mapped.map(|value| value.clamp(0.0, peak_nits));
                mapped.map(pq_from_nits)
            }
        }
    }

    fn apply(&self, frame: &VideoFrame, limits: &Limits) -> Result<VideoFrame> {
        let Some((bit_depth, subsampling_x, subsampling_y)) =
            frame.pixel_format.high_bit_depth_yuv()
        else {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "tone mapping takes 10- or 12-bit planar YUV frames",
            ));
        };
        let input = Sampler::new(frame, bit_depth, subsampling_x, subsampling_y)?;
        let (kr, kb) = match self.target {
            ToneMapTarget::Sdr => (BT709_KR, BT709_KB),
            ToneMapTarget::Hdr10 { .. } => (BT2020_KR, BT2020_KB),
        };
        let out_depth: u8 = match self.target {
            ToneMapTarget::Sdr => 8,
            ToneMapTarget::Hdr10 { .. } => 10,
        };
        let scale = f32::from(1_u16 << (out_depth - 8));
        let out_max = f32::from(((1_u32 << out_depth) - 1) as u16);
        let quantize = |value: f32| value.round().clamp(0.0, out_max) as u16;

        let width = frame.dimensions.width as usize;
        let height = frame.dimensions.height as usize;
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);
        let sample_bytes = if out_depth > 8 { 2 } else { 1 };
        let luma_bytes = checked_bytes(width, height, sample_bytes)?;
        let chroma_bytes = checked_bytes(chroma_width, chroma_height, sample_bytes)?;
        let total = luma_bytes as u64 + 2 * chroma_bytes as u64;
        if total > limits.max_allocation_bytes {
            return Err(Error::new(
                ErrorKind::ResourceLimit,
                "the tone mapped frame exceeds the allocation limit",
            ));
        }
        let mut luma = vec![0u8; luma_bytes];
        let mut cb_sum = vec![0f32; chroma_width * chroma_height];
        let mut cr_sum = vec![0f32; chroma_width * chroma_height];
        let mut counts = vec![0u8; chroma_width * chroma_height];
        let write = |plane: &mut [u8], index: usize, value: u16| {
            if sample_bytes == 2 {
                plane[index * 2..index * 2 + 2].copy_from_slice(&value.to_le_bytes());
            } else {
                plane[index] = value as u8;
            }
        };

        for y in 0..height {
            for x in 0..width {
                let [r, g, b] = self.pixel(input.rgb(x, y));
                let luma_value = kr * r + (1.0 - kr - kb) * g + kb * b;
                let cb = (b - luma_value) / (2.0 * (1.0 - kb));
                let cr = (r - luma_value) / (2.0 * (1.0 - kr));
                write(
                    &mut luma,
                    y * width + x,
                    quantize((16.0 + 219.0 * luma_value) * scale),
                );
                let chroma_index = (y / 2) * chroma_width + x / 2;
                cb_sum[chroma_index] += cb;
                cr_sum[chroma_index] += cr;
                counts[chroma_index] += 1;
            }
        }
        let mut cb_plane = vec![0u8; chroma_bytes];
        let mut cr_plane = vec![0u8; chroma_bytes];
        for (index, &count) in counts.iter().enumerate() {
            let count = f32::from(count.max(1));
            write(
                &mut cb_plane,
                index,
                quantize((128.0 + 224.0 * cb_sum[index] / count) * scale),
            );
            write(
                &mut cr_plane,
                index,
                quantize((128.0 + 224.0 * cr_sum[index] / count) * scale),
            );
        }
        let pixel_format = if out_depth > 8 {
            PixelFormat::Yuv420p10
        } else {
            PixelFormat::Yuv420p8
        };
        VideoFrame::new(
            VideoDimensions {
                width: frame.dimensions.width,
                height: frame.dimensions.height,
            },
            pixel_format,
            ColorRange::Limited,
            vec![
                Plane {
                    data: luma,
                    stride: width * sample_bytes,
                },
                Plane {
                    data: cb_plane,
                    stride: chroma_width * sample_bytes,
                },
                Plane {
                    data: cr_plane,
                    stride: chroma_width * sample_bytes,
                },
            ],
            limits,
        )
        .map(|frame| frame.with_color_description(Some(self.target.color_description())))
    }
}

/// Reads nonlinear BT.2020 R'G'B' out of a 16-bit-word planar YUV frame.
struct Sampler<'a> {
    frame: &'a VideoFrame,
    subsampling_x: bool,
    subsampling_y: bool,
    luma_offset: f32,
    luma_scale: f32,
    chroma_offset: f32,
    chroma_scale: f32,
}

impl<'a> Sampler<'a> {
    fn new(
        frame: &'a VideoFrame,
        bit_depth: u8,
        subsampling_x: bool,
        subsampling_y: bool,
    ) -> Result<Self> {
        if frame.planes.len() != 3 {
            return Err(invalid("a planar YUV frame needs three planes"));
        }
        let scale = f32::from(1_u16 << (bit_depth - 8));
        let max = f32::from(((1_u32 << bit_depth) - 1) as u16);
        let (luma_offset, luma_scale, chroma_scale) = match frame.color_range {
            ColorRange::Full => (0.0, max, max),
            _ => (16.0 * scale, 219.0 * scale, 224.0 * scale),
        };
        Ok(Self {
            frame,
            subsampling_x,
            subsampling_y,
            luma_offset,
            luma_scale,
            chroma_offset: f32::from(1_u16 << (bit_depth - 1)),
            chroma_scale,
        })
    }

    fn sample(&self, plane: usize, x: usize, y: usize) -> f32 {
        let plane = &self.frame.planes[plane];
        // `VideoFrame`'s fields are public, so a frame built without
        // `VideoFrame::new` can be short; read missing samples as zero.
        let index = y * plane.stride + x * 2;
        plane.data.get(index..index + 2).map_or(0.0, |bytes| {
            f32::from(u16::from_le_bytes([bytes[0], bytes[1]]))
        })
    }

    fn rgb(&self, x: usize, y: usize) -> [f32; 3] {
        let cx = if self.subsampling_x { x / 2 } else { x };
        let cy = if self.subsampling_y { y / 2 } else { y };
        let luma = (self.sample(0, x, y) - self.luma_offset) / self.luma_scale;
        let cb = (self.sample(1, cx, cy) - self.chroma_offset) / self.chroma_scale;
        let cr = (self.sample(2, cx, cy) - self.chroma_offset) / self.chroma_scale;
        let r = luma + 2.0 * (1.0 - BT2020_KR) * cr;
        let b = luma + 2.0 * (1.0 - BT2020_KB) * cb;
        let g = (luma - BT2020_KR * r - BT2020_KB * b) / BT2020_KG;
        [r, g, b].map(|value| value.clamp(0.0, 1.0))
    }
}

fn checked_bytes(width: usize, height: usize, sample_bytes: usize) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|samples| samples.checked_mul(sample_bytes))
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "tone mapped frame size overflow"))
}

fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 12-bit PQ codes of 100, 1000 and 4000 nits.
    const PQ_100: u16 = 2081;
    const PQ_1000: u16 = 3079;
    const PQ_4000: u16 = 3696;

    /// A limited-range 10-bit 4:2:0 frame, one row per luma code, each row two
    /// pixels wide, with neutral chroma unless `chroma` says otherwise.
    fn frame(lumas: &[u16], chroma: (u16, u16)) -> VideoFrame {
        let height = lumas.len() as u32 * 2;
        let mut luma = Vec::new();
        for &value in lumas {
            for _ in 0..4 {
                luma.extend_from_slice(&value.to_le_bytes());
            }
        }
        let rows = lumas.len();
        let plane = |value: u16| {
            let mut data = Vec::new();
            for _ in 0..rows {
                data.extend_from_slice(&value.to_le_bytes());
            }
            Plane { data, stride: 2 }
        };
        VideoFrame::new(
            VideoDimensions { width: 2, height },
            PixelFormat::Yuv420p10,
            ColorRange::Limited,
            vec![
                Plane {
                    data: luma,
                    stride: 4,
                },
                plane(chroma.0),
                plane(chroma.1),
            ],
            &Limits::default(),
        )
        .unwrap()
    }

    fn gray(lumas: &[u16]) -> VideoFrame {
        frame(lumas, (512, 512))
    }

    /// The luma code at the top left of each two-row band of `lumas`.
    fn luma_codes(frame: &VideoFrame, bands: usize) -> Vec<u16> {
        let plane = &frame.planes[0];
        (0..bands)
            .map(|band| {
                let row = band * 2 * plane.stride;
                if frame.pixel_format == PixelFormat::Yuv420p10 {
                    u16::from_le_bytes([plane.data[row], plane.data[row + 1]])
                } else {
                    u16::from(plane.data[row])
                }
            })
            .collect()
    }

    fn assert_close(actual: &[u16], expected: &[u16]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                a.abs_diff(*e) <= 1,
                "sample {index}: got {a}, reference {e} ({actual:?} vs {expected:?})"
            );
        }
    }

    fn metadata(max_pq: u16) -> DisplayMetadata {
        DisplayMetadata {
            source_min_pq: 62,
            source_max_pq: PQ_4000,
            level1: Some(Level1 {
                min_pq: 0,
                max_pq,
                avg_pq: 1200,
            }),
            ..DisplayMetadata::default()
        }
    }

    /// Gray levels of 0, 5, 50, 100, 203, 500 and 1000 nits, as 10-bit
    /// limited-range PQ luma codes.
    const GRAYS: [u16; 7] = [64, 281, 450, 509, 573, 657, 723];

    // The references below come from a float64 implementation of ITU-R
    // BT.2390's EETF, ST 2084 and BT.1886, written independently of this
    // module.

    #[test]
    fn level1_drives_sdr_tone_map_matching_bt2390_reference() {
        let output = tone_map_dolby_vision(
            &gray(&GRAYS),
            &metadata(PQ_1000),
            ToneMapTarget::Sdr,
            &Limits::default(),
        )
        .unwrap();
        assert_eq!(output.pixel_format, PixelFormat::Yuv420p8);
        assert_eq!(output.color_range, ColorRange::Limited);
        assert_eq!(output.color_description, Some(ColorDescription::BT709));
        assert_close(&luma_codes(&output, 7), &[16, 79, 175, 204, 224, 234, 235]);
        // Gray stays gray.
        assert!(output.planes[1].data.iter().all(|&c| c.abs_diff(128) <= 1));
        assert!(output.planes[2].data.iter().all(|&c| c.abs_diff(128) <= 1));
    }

    #[test]
    fn brighter_level1_compresses_the_same_pixels_more() {
        let dim = tone_map_dolby_vision(
            &gray(&GRAYS),
            &metadata(PQ_1000),
            ToneMapTarget::Sdr,
            &Limits::default(),
        )
        .unwrap();
        let bright = tone_map_dolby_vision(
            &gray(&GRAYS),
            &metadata(PQ_4000),
            ToneMapTarget::Sdr,
            &Limits::default(),
        )
        .unwrap();
        let dim = luma_codes(&dim, 7);
        let bright = luma_codes(&bright, 7);
        assert!(bright[3] < dim[3], "{bright:?} vs {dim:?}");
    }

    #[test]
    fn level2_trim_changes_sdr_output_as_the_reference_does() {
        let mut trimmed = metadata(PQ_1000);
        trimmed.level2.push(Trim {
            slope: 2458,
            offset: 1848,
            ..Trim::neutral(PQ_100)
        });
        let (output, path) = tone_map(
            &gray(&GRAYS),
            Some(&trimmed),
            &HdrSource::pq(),
            ToneMapTarget::Sdr,
            &Limits::default(),
        )
        .unwrap();
        assert_eq!(
            path,
            ToneMapPath::DolbyVision {
                trim: Some(TrimLevel::Level2)
            }
        );
        assert_close(&luma_codes(&output, 7), &[16, 79, 188, 223, 235, 235, 235]);
    }

    #[test]
    fn neutral_trim_and_trims_for_other_targets_change_nothing() {
        let limits = Limits::default();
        let plain = tone_map_dolby_vision(
            &gray(&GRAYS),
            &metadata(PQ_1000),
            ToneMapTarget::Sdr,
            &limits,
        )
        .unwrap();
        let mut neutral = metadata(PQ_1000);
        neutral.level2.push(Trim::neutral(PQ_100));
        let mut elsewhere = metadata(PQ_1000);
        elsewhere.level2.push(Trim {
            slope: 3000,
            ..Trim::neutral(PQ_1000)
        });
        assert_eq!(elsewhere.trim_for(PQ_100), None);
        for other in [neutral, elsewhere] {
            let output =
                tone_map_dolby_vision(&gray(&GRAYS), &other, ToneMapTarget::Sdr, &limits).unwrap();
            assert_eq!(output, plain);
        }
    }

    #[test]
    fn level8_trim_wins_over_level2() {
        let mut both = metadata(PQ_1000);
        both.level2.push(Trim {
            slope: 2458,
            ..Trim::neutral(PQ_100)
        });
        both.level8.push(Trim {
            slope: 1638,
            ..Trim::neutral(PQ_100 + 5)
        });
        let (trim, level) = both.trim_for(PQ_100).unwrap();
        assert_eq!(level, TrimLevel::Level8);
        assert_eq!(trim.slope, 1638);

        let limits = Limits::default();
        let plain = luma_codes(
            &tone_map_dolby_vision(
                &gray(&GRAYS),
                &metadata(PQ_1000),
                ToneMapTarget::Sdr,
                &limits,
            )
            .unwrap(),
            7,
        );
        let (output, path) = tone_map(
            &gray(&GRAYS),
            Some(&both),
            &HdrSource::pq(),
            ToneMapTarget::Sdr,
            &limits,
        )
        .unwrap();
        assert_eq!(
            path,
            ToneMapPath::DolbyVision {
                trim: Some(TrimLevel::Level8)
            }
        );
        // A slope of 0.9 darkens every lit level.
        let trimmed = luma_codes(&output, 7);
        assert!(
            trimmed[2..].iter().zip(&plain[2..]).all(|(t, p)| t < p),
            "{trimmed:?} vs {plain:?}"
        );
    }

    #[test]
    fn saturation_gain_changes_chroma_but_not_gray() {
        let limits = Limits::default();
        // A saturated orange at about 200 nits.
        let color = frame(&[560], (430, 620));
        let mut saturated = metadata(PQ_1000);
        saturated.level2.push(Trim {
            saturation_gain: 3072,
            ..Trim::neutral(PQ_100)
        });
        let plain =
            tone_map_dolby_vision(&color, &metadata(PQ_1000), ToneMapTarget::Sdr, &limits).unwrap();
        let boosted =
            tone_map_dolby_vision(&color, &saturated, ToneMapTarget::Sdr, &limits).unwrap();
        let distance = |frame: &VideoFrame| {
            frame.planes[1].data[0].abs_diff(128) as u32
                + frame.planes[2].data[0].abs_diff(128) as u32
        };
        assert!(distance(&boosted) > distance(&plain));

        let gray_plain = tone_map_dolby_vision(
            &gray(&GRAYS),
            &metadata(PQ_1000),
            ToneMapTarget::Sdr,
            &limits,
        )
        .unwrap();
        let gray_boosted =
            tone_map_dolby_vision(&gray(&GRAYS), &saturated, ToneMapTarget::Sdr, &limits).unwrap();
        assert_eq!(gray_plain, gray_boosted);
    }

    #[test]
    fn hdr10_target_compresses_highlights_to_its_peak() {
        // 100, 500, 1000, 2000 and 4000 nits.
        let lumas = [509, 657, 723, 789, 855];
        let output = tone_map_dolby_vision(
            &gray(&lumas),
            &metadata(PQ_4000),
            ToneMapTarget::Hdr10 {
                max_luminance: 1000,
            },
            &Limits::default(),
        )
        .unwrap();
        assert_eq!(output.pixel_format, PixelFormat::Yuv420p10);
        assert_eq!(output.color_description, Some(ColorDescription::HDR10));
        assert_close(&luma_codes(&output, 5), &[509, 657, 703, 720, 723]);
    }

    #[test]
    fn hdr10_target_above_the_content_keeps_it() {
        let output = tone_map_dolby_vision(
            &gray(&GRAYS),
            &metadata(PQ_1000),
            ToneMapTarget::Hdr10 {
                max_luminance: 1000,
            },
            &Limits::default(),
        )
        .unwrap();
        assert_close(&luma_codes(&output, 7), &GRAYS);
    }

    #[test]
    fn hdr10_metadata_comes_from_level6() {
        let mut frame = metadata(PQ_1000);
        frame.level6 = Some(Level6 {
            max_display_mastering_luminance: 4000,
            min_display_mastering_luminance: 50,
            max_content_light_level: 1500,
            max_frame_average_light_level: 400,
        });
        let hdr10 = Hdr10Metadata::from_dolby_vision([&frame], DisplayPrimaries::P3_D65, 10_000);
        assert_eq!(hdr10.color_description, ColorDescription::HDR10);
        assert_eq!(hdr10.mastering_display.max_luminance, 4000 * 10_000);
        assert_eq!(hdr10.mastering_display.min_luminance, 50);
        assert_eq!(hdr10.mastering_display.primaries, DisplayPrimaries::P3_D65);
        assert_eq!(
            hdr10.content_light_level,
            ContentLightLevel {
                max_content_light_level: 1500,
                max_frame_average_light_level: 400,
            }
        );

        // Tone mapped to a 1000-nit display, nothing is brighter than 1000.
        let capped = Hdr10Metadata::from_dolby_vision([&frame], DisplayPrimaries::P3_D65, 1000);
        assert_eq!(capped.mastering_display.max_luminance, 1000 * 10_000);
        assert_eq!(capped.content_light_level.max_content_light_level, 1000);
        assert_eq!(
            capped.content_light_level.max_frame_average_light_level,
            400
        );
    }

    #[test]
    fn hdr10_metadata_without_level6_uses_source_and_level1() {
        let frames = [
            metadata(PQ_1000),
            metadata(PQ_4000),
            DisplayMetadata::default(),
        ];
        let hdr10 = Hdr10Metadata::from_dolby_vision(&frames, DisplayPrimaries::BT2020, 10_000);
        // source_max_pq 3696 is 4000 nits; source_min_pq 62 is about 0.005.
        let peak = hdr10.mastering_display.max_luminance;
        assert!((3_990 * 10_000..=4_010 * 10_000).contains(&peak), "{peak}");
        let black = hdr10.mastering_display.min_luminance;
        assert!((40..=60).contains(&black), "{black}");
        let cll = hdr10.content_light_level;
        assert!(
            (3_990..=4_010).contains(&cll.max_content_light_level),
            "{cll:?}"
        );
        // avg_pq 1200 is about 10 nits.
        assert!(
            (9..=12).contains(&cll.max_frame_average_light_level),
            "{cll:?}"
        );
    }

    #[test]
    fn static_metadata_payloads_use_the_st2086_layout() {
        let display = MasteringDisplay {
            primaries: DisplayPrimaries::P3_D65,
            max_luminance: 1000 * 10_000,
            min_luminance: 50,
        };
        assert_eq!(
            display.payload(),
            [
                0x33, 0xC2, 0x86, 0xC4, // green 13250, 34500
                0x1D, 0x4C, 0x0B, 0xB8, // blue 7500, 3000
                0x84, 0xD0, 0x3E, 0x80, // red 34000, 16000
                0x3D, 0x13, 0x40, 0x42, // white 15635, 16450
                0x00, 0x98, 0x96, 0x80, // 10 000 000
                0x00, 0x00, 0x00, 0x32, // 50
            ]
        );
        let level = ContentLightLevel {
            max_content_light_level: 1000,
            max_frame_average_light_level: 400,
        };
        assert_eq!(level.payload(), [0x03, 0xE8, 0x01, 0x90]);
    }

    #[test]
    fn falls_back_without_rpu_or_level1() {
        let limits = Limits::default();
        let source = HdrSource {
            max_content_light_level: 4000,
            ..HdrSource::pq()
        };
        // 100, 500, 1000, 2000 and 4000 nits, from a 4000-nit MaxCLL.
        let lumas = [509, 657, 723, 789, 855];
        let reference = [187, 225, 232, 235, 235];
        let no_level1 = DisplayMetadata::default();
        for dolby_vision in [None, Some(&no_level1)] {
            let (output, path) = tone_map(
                &gray(&lumas),
                dolby_vision,
                &source,
                ToneMapTarget::Sdr,
                &limits,
            )
            .unwrap();
            assert_eq!(path, ToneMapPath::Fallback);
            assert_close(&luma_codes(&output, 5), &reference);
        }
        assert_eq!(
            tone_map_dolby_vision(&gray(&lumas), &no_level1, ToneMapTarget::Sdr, &limits)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn hlg_falls_back_even_with_an_rpu() {
        // HLG signals of 0.25, 0.5, 0.75 and 1.0.
        let lumas = [283, 502, 721, 940];
        let (output, path) = tone_map(
            &gray(&lumas),
            Some(&metadata(PQ_1000)),
            &HdrSource::hlg(),
            ToneMapTarget::Sdr,
            &Limits::default(),
        )
        .unwrap();
        assert_eq!(path, ToneMapPath::Fallback);
        assert_close(&luma_codes(&output, 4), &[99, 175, 224, 235]);
    }

    #[test]
    fn static_source_range_prefers_maxcll_then_mastering_peak() {
        assert_eq!(HdrSource::pq().range_nits(), (0.0, 1000.0));
        let mastered = HdrSource {
            mastering_max_luminance: 4000,
            mastering_min_luminance: 50,
            ..HdrSource::pq()
        };
        assert_eq!(mastered.range_nits(), (0.005, 4000.0));
        let measured = HdrSource {
            max_content_light_level: 2000,
            ..mastered
        };
        assert_eq!(measured.range_nits().1, 2000.0);
    }

    #[test]
    fn rejects_8_bit_input_and_zero_peak() {
        let limits = Limits::default();
        let eight_bit = VideoFrame::new(
            VideoDimensions {
                width: 2,
                height: 2,
            },
            PixelFormat::Yuv420p8,
            ColorRange::Limited,
            vec![
                Plane {
                    data: vec![16; 4],
                    stride: 2,
                },
                Plane {
                    data: vec![128],
                    stride: 1,
                },
                Plane {
                    data: vec![128],
                    stride: 1,
                },
            ],
            &limits,
        )
        .unwrap();
        let error =
            tone_map_static(&eight_bit, &HdrSource::pq(), ToneMapTarget::Sdr, &limits).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        let error = tone_map_static(
            &gray(&GRAYS),
            &HdrSource::pq(),
            ToneMapTarget::Hdr10 { max_luminance: 0 },
            &limits,
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn output_allocation_is_bounded() {
        let limits = Limits {
            max_allocation_bytes: 8,
            ..Limits::default()
        };
        let error = tone_map_static(&gray(&GRAYS), &HdrSource::pq(), ToneMapTarget::Sdr, &limits)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit);
    }

    #[test]
    fn full_range_12_bit_input_maps_like_limited_10_bit() {
        // Profile 7 composition returns full-range 12-bit frames; the same
        // PQ levels must tone map the same way.
        let limits = Limits::default();
        let full: Vec<u16> = GRAYS
            .iter()
            .map(|&code| ((f32::from(code) - 64.0) / 876.0 * 4095.0).round() as u16)
            .collect();
        let rows = full.len();
        let mut luma = Vec::new();
        for &value in &full {
            for _ in 0..4 {
                luma.extend_from_slice(&value.to_le_bytes());
            }
        }
        let chroma = || Plane {
            data: 2048_u16.to_le_bytes().repeat(rows),
            stride: 2,
        };
        let twelve = VideoFrame::new(
            VideoDimensions {
                width: 2,
                height: rows as u32 * 2,
            },
            PixelFormat::Yuv420p12,
            ColorRange::Full,
            vec![
                Plane {
                    data: luma,
                    stride: 4,
                },
                chroma(),
                chroma(),
            ],
            &limits,
        )
        .unwrap();
        let output =
            tone_map_dolby_vision(&twelve, &metadata(PQ_1000), ToneMapTarget::Sdr, &limits)
                .unwrap();
        assert_close(&luma_codes(&output, 7), &[16, 79, 175, 204, 224, 234, 235]);
    }

    #[test]
    fn pq_round_trips_and_matches_st2084_points() {
        assert!((nits_from_pq(0.508_078) - 100.0).abs() < 0.05);
        assert!((nits_from_pq(0.751_827) - 1000.0).abs() < 0.5);
        for nits in [0.01_f32, 1.0, 100.0, 1000.0, 4000.0] {
            let back = nits_from_pq(pq_from_nits(nits));
            assert!((back - nits).abs() / nits < 1e-3, "{nits} -> {back}");
        }
        assert_eq!(ToneMapTarget::Sdr.peak_pq_code(), PQ_100);
        assert_eq!(
            ToneMapTarget::Hdr10 {
                max_luminance: 1000
            }
            .peak_pq_code(),
            PQ_1000
        );
        assert_eq!(
            ToneMapTarget::Sdr.color_description(),
            ColorDescription::BT709
        );
    }
}
