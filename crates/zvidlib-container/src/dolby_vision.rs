//! Dolby Vision signaling: the decoder configuration record an MP4 `dvcC`,
//! `dvvC` or `dvwC` box and a Matroska `BlockAdditionMapping` carry, and the
//! MPEG-2 transport stream `DOVI_video_stream_descriptor`.
//!
//! Both are read from the layouts in Dolby's public "Dolby Vision streams
//! within the ISO base media file format" and "Dolby Vision streams within
//! the MPEG-2 transport stream format" specifications. Neither parser
//! allocates: each reads a handful of fixed fields from the front of its
//! input and ignores the reserved bytes after them.
//!
//! The record only describes the stream. A Dolby Vision track still decodes
//! as its base layer's codec (HEVC, AV1 or H.264); the per-frame RPU
//! metadata and the enhancement layer are not applied yet.

use crate::{Error, ErrorKind, Result};
use std::fmt;

/// The MPEG-2 transport stream descriptor tag of a
/// `DOVI_video_stream_descriptor`.
pub const DOVI_VIDEO_STREAM_DESCRIPTOR_TAG: u8 = 0xB0;

/// The `BlockAddIDType` of a Matroska `BlockAdditionMapping` whose
/// `BlockAddIDExtraData` is a `dvcC` configuration record (profiles up to 7).
pub const MATROSKA_BLOCK_ADD_ID_TYPE_DVCC: u64 = u32::from_be_bytes(*b"dvcC") as u64;
/// The `BlockAddIDType` of a `dvvC` record (profiles 8 to 10).
pub const MATROSKA_BLOCK_ADD_ID_TYPE_DVVC: u64 = u32::from_be_bytes(*b"dvvC") as u64;
/// The `BlockAddIDType` of a `dvwC` record (profiles above 10).
pub const MATROSKA_BLOCK_ADD_ID_TYPE_DVWC: u64 = u32::from_be_bytes(*b"dvwC") as u64;

/// The bytes of a configuration record that carry fields: the two version
/// bytes, then profile, level, the three layer flags and the compatibility ID
/// packed into 24 bits. The 19 reserved bytes after them are not read.
const CONFIG_FIELD_BYTES: usize = 5;

/// A Dolby Vision decoder configuration record
/// (`DOVIDecoderConfigurationRecord`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DolbyVisionConfig {
    /// `dv_version_major`.
    pub version_major: u8,
    /// `dv_version_minor`.
    pub version_minor: u8,
    /// `dv_profile`, the bitstream profile number (0 to 127).
    pub profile: u8,
    /// `dv_level`, which bounds the resolution and frame rate (0 to 63).
    pub level: u8,
    /// `rpu_present_flag`: the stream carries reference processing unit
    /// metadata.
    pub rpu_present: bool,
    /// `el_present_flag`: the stream carries an enhancement layer.
    pub el_present: bool,
    /// `bl_present_flag`: the stream carries a base layer.
    pub bl_present: bool,
    /// `dv_bl_signal_compatibility_id` (0 to 15): what a player without
    /// Dolby Vision can show of the base layer. 0 means it has no
    /// compatible presentation, 1 HDR10, 2 SDR, 4 HLG and 6 Ultra HD Blu-ray
    /// HDR10.
    pub bl_signal_compatibility_id: u8,
}

pub(crate) fn track_mappings(
    configs: &[crate::mp4::Mp4TrackConfig],
    mappings: &[(usize, DolbyVisionConfig)],
) -> Result<Vec<Option<DolbyVisionConfig>>> {
    use crate::Codec;
    let invalid = |msg: &'static str| Error::new(ErrorKind::InvalidInput, msg);
    let mut vision = vec![None; configs.len()];
    for &(index, record) in mappings {
        let config = configs
            .get(index)
            .ok_or_else(|| invalid("unknown Dolby Vision track"))?;
        if !matches!(
            (config.encoder.codec, record.profile),
            (Codec::Hevc, 4 | 5 | 7 | 8) | (Codec::Av1, 10)
        ) || vision[index].replace(record).is_some()
        {
            return Err(invalid(
                "incompatible or duplicate Dolby Vision configuration",
            ));
        }
        record.to_record()?;
    }
    Ok(vision)
}

impl DolbyVisionConfig {
    /// Serialize the configuration record with zeroed reserved bits.
    pub fn to_record(&self) -> Result<[u8; 24]> {
        if self.profile > 127 || self.level > 63 || self.bl_signal_compatibility_id > 15 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Dolby Vision field exceeds record width",
            ));
        }
        let mut record = [0; 24];
        record[0] = self.version_major;
        record[1] = self.version_minor;
        record[2] = self.profile << 1 | self.level >> 5;
        record[3] = self.level << 3
            | u8::from(self.rpu_present) << 2
            | u8::from(self.el_present) << 1
            | u8::from(self.bl_present);
        record[4] = self.bl_signal_compatibility_id << 4;
        Ok(record)
    }

    pub(crate) fn box_type(&self) -> [u8; 4] {
        match self.profile {
            0..=7 => *b"dvcC",
            8..=10 => *b"dvvC",
            _ => *b"dvwC",
        }
    }

    /// Reads a configuration record: the payload of a `dvcC`, `dvvC` or
    /// `dvwC` box, or a Matroska `BlockAddIDExtraData`. Only its first five
    /// bytes carry fields, so a record shorter than the specification's 24
    /// bytes is accepted as long as those are present.
    pub fn parse(record: &[u8]) -> Result<Self> {
        let Some(fields) = record.get(..CONFIG_FIELD_BYTES) else {
            return Err(Error::new(
                ErrorKind::MalformedMedia,
                "Dolby Vision configuration record is too short",
            ));
        };
        let packed = u32::from_be_bytes([0, fields[2], fields[3], fields[4]]);
        Ok(Self {
            version_major: fields[0],
            version_minor: fields[1],
            profile: field(packed, 17, 7),
            level: field(packed, 11, 6),
            rpu_present: field(packed, 10, 1) == 1,
            el_present: field(packed, 9, 1) == 1,
            bl_present: field(packed, 8, 1) == 1,
            bl_signal_compatibility_id: field(packed, 4, 4),
        })
    }

    /// Reads a complete `dvcC`, `dvvC` or `dvwC` box, header included.
    pub fn from_box(whole: &[u8]) -> Result<Self> {
        let header = whole.get(..8).ok_or_else(|| {
            Error::new(
                ErrorKind::MalformedMedia,
                "Dolby Vision configuration box is too short",
            )
        })?;
        if !is_config_box(header[4..8].try_into().expect("4 bytes")) {
            return Err(Error::new(
                ErrorKind::MalformedMedia,
                "not a Dolby Vision configuration box",
            ));
        }
        let size = u32::from_be_bytes(header[..4].try_into().expect("4 bytes")) as usize;
        let payload = whole.get(8..size.max(8)).ok_or_else(|| {
            Error::new(
                ErrorKind::MalformedMedia,
                "Dolby Vision configuration box size exceeds its data",
            )
        })?;
        Self::parse(payload)
    }

    /// The profile this record declares, with profile 8's and 10's
    /// sub-profile taken from the compatibility ID.
    pub fn profile_kind(&self) -> DolbyVisionProfile {
        DolbyVisionProfile::new(self.profile, self.bl_signal_compatibility_id)
    }

    /// The type of the box an MP4 sample entry carries this record in:
    /// `dvcC` for profiles up to 7, `dvvC` for 8 to 10 and `dvwC` above.
    pub fn box_type(&self) -> [u8; 4] {
        match self.profile {
            0..=7 => *b"dvcC",
            8..=10 => *b"dvvC",
            _ => *b"dvwC",
        }
    }

    /// The 24-byte record [`Self::parse`] reads, with every reserved bit
    /// zero: the payload of the box [`Self::box_type`] names. A platform
    /// decoder that takes the configuration as a sample description
    /// extension is handed these bytes.
    pub fn to_record(&self) -> [u8; 24] {
        let packed = (u32::from(self.profile & 0x7f) << 17)
            | (u32::from(self.level & 0x3f) << 11)
            | (u32::from(self.rpu_present) << 10)
            | (u32::from(self.el_present) << 9)
            | (u32::from(self.bl_present) << 8)
            | (u32::from(self.bl_signal_compatibility_id & 0x0f) << 4);
        let mut record = [0; 24];
        record[0] = self.version_major;
        record[1] = self.version_minor;
        record[2..5].copy_from_slice(&packed.to_be_bytes()[1..]);
        record
    }
}

/// Whether `kind` is the fourcc of a Dolby Vision configuration box.
pub(crate) fn is_config_box(kind: &[u8; 4]) -> bool {
    matches!(kind, b"dvcC" | b"dvvC" | b"dvwC")
}

/// A Dolby Vision profile, as [`DolbyVisionConfig::profile_kind`] derives it.
/// Its [`fmt::Display`] form is the usual name: `"5"`, `"8.1"`, `"10.4"`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DolbyVisionProfile {
    /// Profile 5: single-layer HEVC in Dolby's IPTPQc2 color space, with no
    /// base layer a player without Dolby Vision can show correctly.
    Profile5,
    /// Profile 7: dual-layer HEVC (base and enhancement layers), as on
    /// Ultra HD Blu-ray.
    Profile7,
    /// Profile 8.1: single-layer HEVC whose base layer is HDR10.
    Profile8_1,
    /// Profile 8.2: single-layer HEVC whose base layer is SDR.
    Profile8_2,
    /// Profile 8.4: single-layer HEVC whose base layer is HLG.
    Profile8_4,
    /// Profile 9: single-layer H.264 whose base layer is SDR.
    Profile9,
    /// Profile 10 (10.0): single-layer AV1 with no compatible base layer.
    Profile10,
    /// Profile 10.1: single-layer AV1 whose base layer is HDR10.
    Profile10_1,
    /// Profile 10.2: single-layer AV1 whose base layer is SDR.
    Profile10_2,
    /// Profile 10.4: single-layer AV1 whose base layer is HLG.
    Profile10_4,
    /// Any other profile and compatibility ID pair, such as the deprecated
    /// profile 4, or profile 8 with a compatibility ID it does not define.
    Other {
        profile: u8,
        bl_signal_compatibility_id: u8,
    },
}

impl DolbyVisionProfile {
    /// Names the profile a record's `dv_profile` and
    /// `dv_bl_signal_compatibility_id` declare.
    pub fn new(profile: u8, bl_signal_compatibility_id: u8) -> Self {
        match (profile, bl_signal_compatibility_id) {
            (5, _) => Self::Profile5,
            (7, _) => Self::Profile7,
            (8, 1) => Self::Profile8_1,
            (8, 2) => Self::Profile8_2,
            (8, 4) => Self::Profile8_4,
            (9, _) => Self::Profile9,
            (10, 0) => Self::Profile10,
            (10, 1) => Self::Profile10_1,
            (10, 2) => Self::Profile10_2,
            (10, 4) => Self::Profile10_4,
            (profile, bl_signal_compatibility_id) => Self::Other {
                profile,
                bl_signal_compatibility_id,
            },
        }
    }
}

impl fmt::Display for DolbyVisionProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Profile5 => f.write_str("5"),
            Self::Profile7 => f.write_str("7"),
            Self::Profile8_1 => f.write_str("8.1"),
            Self::Profile8_2 => f.write_str("8.2"),
            Self::Profile8_4 => f.write_str("8.4"),
            Self::Profile9 => f.write_str("9"),
            Self::Profile10 => f.write_str("10"),
            Self::Profile10_1 => f.write_str("10.1"),
            Self::Profile10_2 => f.write_str("10.2"),
            Self::Profile10_4 => f.write_str("10.4"),
            Self::Other {
                profile,
                bl_signal_compatibility_id,
            } if matches!(profile, 8 | 10) => write!(f, "{profile}.{bl_signal_compatibility_id}"),
            Self::Other { profile, .. } => write!(f, "{profile}"),
        }
    }
}

/// An MPEG-2 transport stream `DOVI_video_stream_descriptor` (tag `0xB0`),
/// which a program map table lists for a Dolby Vision elementary stream.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DolbyVisionDescriptor {
    pub version_major: u8,
    pub version_minor: u8,
    pub profile: u8,
    pub level: u8,
    pub rpu_present: bool,
    pub el_present: bool,
    pub bl_present: bool,
    /// The PID of the stream carrying the base layer this one enhances,
    /// present only when `bl_present` is false.
    pub dependency_pid: Option<u16>,
    /// `dv_bl_signal_compatibility_id`, which descriptors from before
    /// version 1.2 of the specification leave out.
    pub bl_signal_compatibility_id: Option<u8>,
}

impl DolbyVisionDescriptor {
    /// Reads a descriptor from its tag byte on. Bytes after the descriptor's
    /// declared length are not read, so a program map table's descriptor
    /// loop can be handed over as it stands.
    pub fn parse(descriptor: &[u8]) -> Result<Self> {
        let malformed = |message: &'static str| Error::new(ErrorKind::MalformedMedia, message);
        let (&tag, rest) = descriptor
            .split_first()
            .ok_or_else(|| malformed("DOVI descriptor is empty"))?;
        if tag != DOVI_VIDEO_STREAM_DESCRIPTOR_TAG {
            return Err(malformed("not a DOVI video stream descriptor"));
        }
        let (&length, rest) = rest
            .split_first()
            .ok_or_else(|| malformed("DOVI descriptor has no length"))?;
        let body = rest
            .get(..usize::from(length))
            .ok_or_else(|| malformed("DOVI descriptor length exceeds its data"))?;
        let fields = body
            .get(..4)
            .ok_or_else(|| malformed("DOVI descriptor is too short"))?;
        let packed = u16::from_be_bytes([fields[2], fields[3]]);
        let bl_present = packed & 1 == 1;
        let mut at = 4;
        let dependency_pid = if bl_present {
            None
        } else {
            let pid = body
                .get(at..at + 2)
                .ok_or_else(|| malformed("DOVI descriptor has no dependency_pid"))?;
            at += 2;
            Some(u16::from_be_bytes([pid[0], pid[1]]) >> 3)
        };
        Ok(Self {
            version_major: fields[0],
            version_minor: fields[1],
            profile: (packed >> 9) as u8,
            level: ((packed >> 3) & 0x3f) as u8,
            rpu_present: (packed >> 2) & 1 == 1,
            el_present: (packed >> 1) & 1 == 1,
            bl_present,
            dependency_pid,
            bl_signal_compatibility_id: body.get(at).map(|byte| byte >> 4),
        })
    }

    /// The configuration this descriptor declares, with a compatibility ID
    /// of 0 when the descriptor has none.
    pub fn config(&self) -> DolbyVisionConfig {
        DolbyVisionConfig {
            version_major: self.version_major,
            version_minor: self.version_minor,
            profile: self.profile,
            level: self.level,
            rpu_present: self.rpu_present,
            el_present: self.el_present,
            bl_present: self.bl_present,
            bl_signal_compatibility_id: self.bl_signal_compatibility_id.unwrap_or(0),
        }
    }
}

/// `width` bits of `packed` starting `shift` bits from its least significant
/// end.
fn field(packed: u32, shift: u32, width: u32) -> u8 {
    ((packed >> shift) & ((1 << width) - 1)) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packs a configuration record's field bytes as a muxer writes them,
    /// followed by the reserved bytes that fill it to 24.
    fn record(profile: u8, level: u8, flags: [bool; 3], compatibility: u8) -> Vec<u8> {
        let [rpu, el, bl] = flags.map(u32::from);
        let packed = u32::from(profile) << 17
            | u32::from(level) << 11
            | rpu << 10
            | el << 9
            | bl << 8
            | u32::from(compatibility) << 4;
        let mut bytes = vec![1, 0];
        bytes.extend_from_slice(&packed.to_be_bytes()[1..]);
        bytes.resize(24, 0);
        bytes
    }

    #[test]
    fn configuration_records_read_every_field() {
        let config = DolbyVisionConfig::parse(&record(8, 6, [true, false, true], 1)).unwrap();
        assert_eq!(
            config,
            DolbyVisionConfig {
                version_major: 1,
                version_minor: 0,
                profile: 8,
                level: 6,
                rpu_present: true,
                el_present: false,
                bl_present: true,
                bl_signal_compatibility_id: 1,
            }
        );
        assert_eq!(config.profile_kind(), DolbyVisionProfile::Profile8_1);

        let config = DolbyVisionConfig::parse(&record(127, 63, [true, true, true], 15)).unwrap();
        assert_eq!(
            (
                config.profile,
                config.level,
                config.bl_signal_compatibility_id
            ),
            (127, 63, 15)
        );
        assert!(config.rpu_present && config.el_present && config.bl_present);

        let config = DolbyVisionConfig::parse(&record(7, 9, [true, true, true], 6)).unwrap();
        assert_eq!(config.profile_kind(), DolbyVisionProfile::Profile7);
        assert!(config.el_present);
    }

    #[test]
    fn configuration_records_need_only_their_field_bytes() {
        let full = record(5, 3, [true, false, true], 0);
        assert_eq!(
            DolbyVisionConfig::parse(&full[..5]).unwrap(),
            DolbyVisionConfig::parse(&full).unwrap()
        );
        for len in 0..5 {
            assert_eq!(
                DolbyVisionConfig::parse(&full[..len]).unwrap_err().kind(),
                ErrorKind::MalformedMedia
            );
        }
    }

    #[test]
    fn configuration_records_write_back_what_they_read() {
        for (profile, level, flags, compatibility) in [
            (5, 3, [true, false, true], 0),
            (7, 9, [true, true, true], 6),
            (8, 6, [true, false, true], 1),
            (10, 5, [true, false, true], 4),
            (127, 63, [true, true, true], 15),
        ] {
            let bytes = record(profile, level, flags, compatibility);
            let config = DolbyVisionConfig::parse(&bytes).unwrap();
            assert_eq!(config.to_record().as_slice(), bytes.as_slice());
        }
        let box_type = |profile| {
            DolbyVisionConfig::parse(&record(profile, 1, [true, false, true], 0))
                .unwrap()
                .box_type()
        };
        assert_eq!(box_type(5), *b"dvcC");
        assert_eq!(box_type(7), *b"dvcC");
        assert_eq!(box_type(8), *b"dvvC");
        assert_eq!(box_type(10), *b"dvvC");
        assert_eq!(box_type(11), *b"dvwC");
    }

    #[test]
    fn configuration_boxes_are_read_with_their_header() {
        let payload = record(10, 5, [true, false, true], 4);
        for kind in [b"dvcC", b"dvvC", b"dvwC"] {
            let mut whole = (8 + payload.len() as u32).to_be_bytes().to_vec();
            whole.extend_from_slice(kind);
            whole.extend_from_slice(&payload);
            let config = DolbyVisionConfig::from_box(&whole).unwrap();
            assert_eq!(config.profile_kind(), DolbyVisionProfile::Profile10_4);
            // A box whose size runs past its data, or that is some other
            // box, is refused.
            let mut long = whole.clone();
            long[3] += 1;
            assert!(DolbyVisionConfig::from_box(&long).is_err());
            let mut other = whole.clone();
            other[4..8].copy_from_slice(b"hvcC");
            assert!(DolbyVisionConfig::from_box(&other).is_err());
        }
        assert!(DolbyVisionConfig::from_box(b"\0\0\0\x08dvv").is_err());
    }

    #[test]
    fn profiles_take_their_sub_profile_from_the_compatibility_id() {
        let cases = [
            (5, 0, "5", DolbyVisionProfile::Profile5),
            (7, 6, "7", DolbyVisionProfile::Profile7),
            (8, 1, "8.1", DolbyVisionProfile::Profile8_1),
            (8, 2, "8.2", DolbyVisionProfile::Profile8_2),
            (8, 4, "8.4", DolbyVisionProfile::Profile8_4),
            (9, 2, "9", DolbyVisionProfile::Profile9),
            (10, 0, "10", DolbyVisionProfile::Profile10),
            (10, 1, "10.1", DolbyVisionProfile::Profile10_1),
            (10, 2, "10.2", DolbyVisionProfile::Profile10_2),
            (10, 4, "10.4", DolbyVisionProfile::Profile10_4),
        ];
        for (profile, compatibility, name, expected) in cases {
            let kind = DolbyVisionProfile::new(profile, compatibility);
            assert_eq!(kind, expected);
            assert_eq!(kind.to_string(), name);
        }
        let other = DolbyVisionProfile::new(8, 6);
        assert_eq!(other.to_string(), "8.6");
        assert!(matches!(
            other,
            DolbyVisionProfile::Other { profile: 8, .. }
        ));
        assert_eq!(DolbyVisionProfile::new(4, 2).to_string(), "4");
    }

    #[test]
    fn matroska_block_addition_types_are_the_box_fourccs() {
        assert_eq!(MATROSKA_BLOCK_ADD_ID_TYPE_DVCC, 0x6476_6343);
        assert_eq!(MATROSKA_BLOCK_ADD_ID_TYPE_DVVC, 0x6476_7643);
        assert_eq!(MATROSKA_BLOCK_ADD_ID_TYPE_DVWC, 0x6476_7743);
    }

    /// A descriptor with its tag and length, as a program map table carries
    /// it.
    fn descriptor(
        profile: u8,
        level: u8,
        flags: [bool; 3],
        dependency_pid: Option<u16>,
        compatibility: Option<u8>,
    ) -> Vec<u8> {
        let [rpu, el, bl] = flags.map(u16::from);
        let packed = u16::from(profile) << 9 | u16::from(level) << 3 | rpu << 2 | el << 1 | bl;
        let mut body = vec![1, 2];
        body.extend_from_slice(&packed.to_be_bytes());
        if let Some(pid) = dependency_pid {
            body.extend_from_slice(&(pid << 3 | 0b111).to_be_bytes());
        }
        if let Some(compatibility) = compatibility {
            body.push(compatibility << 4 | 0x0f);
        }
        let mut bytes = vec![DOVI_VIDEO_STREAM_DESCRIPTOR_TAG, body.len() as u8];
        bytes.extend_from_slice(&body);
        bytes
    }

    #[test]
    fn dovi_descriptors_read_every_field() {
        let parsed =
            DolbyVisionDescriptor::parse(&descriptor(8, 6, [true, false, true], None, Some(1)))
                .unwrap();
        assert_eq!(
            parsed,
            DolbyVisionDescriptor {
                version_major: 1,
                version_minor: 2,
                profile: 8,
                level: 6,
                rpu_present: true,
                el_present: false,
                bl_present: true,
                dependency_pid: None,
                bl_signal_compatibility_id: Some(1),
            }
        );
        assert_eq!(
            parsed.config().profile_kind(),
            DolbyVisionProfile::Profile8_1
        );

        // An enhancement-layer stream without its own base layer names the
        // PID of the one it depends on.
        let parsed = DolbyVisionDescriptor::parse(&descriptor(
            7,
            9,
            [true, true, false],
            Some(0x1abc),
            Some(6),
        ))
        .unwrap();
        assert_eq!(parsed.dependency_pid, Some(0x1abc));
        assert_eq!(parsed.bl_signal_compatibility_id, Some(6));
        assert!(parsed.el_present && !parsed.bl_present);

        let parsed =
            DolbyVisionDescriptor::parse(&descriptor(127, 63, [true, true, true], None, Some(15)))
                .unwrap();
        assert_eq!((parsed.profile, parsed.level), (127, 63));
    }

    #[test]
    fn dovi_descriptors_before_version_1_2_have_no_compatibility_id() {
        let parsed =
            DolbyVisionDescriptor::parse(&descriptor(5, 3, [true, false, true], None, None))
                .unwrap();
        assert_eq!(parsed.bl_signal_compatibility_id, None);
        assert_eq!(parsed.config().bl_signal_compatibility_id, 0);
        assert_eq!(parsed.config().profile_kind(), DolbyVisionProfile::Profile5);
    }

    #[test]
    fn dovi_descriptors_stop_at_their_length() {
        // Bytes after the descriptor, such as the next descriptor in the
        // loop, are not read as its compatibility ID.
        let mut bytes = descriptor(8, 6, [true, false, true], None, None);
        bytes.extend_from_slice(&[0x10, 0x20]);
        let parsed = DolbyVisionDescriptor::parse(&bytes).unwrap();
        assert_eq!(parsed.bl_signal_compatibility_id, None);
    }

    #[test]
    fn malformed_dovi_descriptors_are_refused() {
        let good = descriptor(7, 9, [true, true, false], Some(0x100), Some(6));
        for len in 0..good.len() - 1 {
            let mut truncated = good[..len].to_vec();
            // A cut that keeps the length byte still has to hold the
            // fields, which the declared length no longer covers.
            if len >= 2 {
                truncated[1] = (len - 2) as u8;
            }
            assert!(
                DolbyVisionDescriptor::parse(&truncated).is_err(),
                "a {len}-byte descriptor was accepted"
            );
        }
        let mut wrong_tag = good.clone();
        wrong_tag[0] = 0xB1;
        assert!(DolbyVisionDescriptor::parse(&wrong_tag).is_err());
        let mut overlong = good.clone();
        overlong[1] += 1;
        assert!(DolbyVisionDescriptor::parse(&overlong).is_err());
    }
}
