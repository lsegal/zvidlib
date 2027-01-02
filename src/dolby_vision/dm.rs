//! The display-management payload (`vdr_dm_data_payload`) and its extension
//! metadata blocks, with typed views of levels 1, 2, 5, 6 and 8.

use super::bits::{BitReader, BitWriter, malformed};
use super::rpu::fits;
use crate::{Error, ErrorKind, Result};

/// The display-management payload of an RPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmData {
    pub affected_dm_metadata_id: u32,
    pub current_dm_metadata_id: u32,
    pub scene_refresh_flag: u32,
    /// The YCbCr to RGB matrix, in units of 2^-13.
    pub ycc_to_rgb_coef: [i16; 9],
    /// The YCbCr to RGB offsets.
    pub ycc_to_rgb_offset: [u32; 3],
    /// The RGB to LMS matrix, in units of 2^-14.
    pub rgb_to_lms_coef: [i16; 9],
    pub signal_eotf: u16,
    pub signal_eotf_param0: u16,
    pub signal_eotf_param1: u16,
    pub signal_eotf_param2: u32,
    /// `signal_bit_depth`, 5 bits.
    pub signal_bit_depth: u8,
    /// `signal_color_space`, 2 bits.
    pub signal_color_space: u8,
    /// `signal_chroma_format`, 2 bits.
    pub signal_chroma_format: u8,
    /// `signal_full_range_flag`, 2 bits.
    pub signal_full_range_flag: u8,
    /// `source_min_pq`, 12 bits.
    pub source_min_pq: u16,
    /// `source_max_pq`, 12 bits.
    pub source_max_pq: u16,
    /// `source_diagonal`, 10 bits: the mastering display's diagonal in
    /// inches.
    pub source_diagonal: u16,
    /// The extension blocks of the content mapping version 2.9 payload,
    /// which carries levels 1, 2, 4, 5, 6 and 255.
    pub cmv29_blocks: Vec<ExtBlock>,
    /// The extension blocks of the content mapping version 4.0 payload,
    /// which carries levels 3, 8, 9, 10, 11 and 254, when the RPU has one.
    pub cmv40_blocks: Option<Vec<ExtBlock>>,
}

/// One `ext_metadata_block`: its level and its payload bits, kept as coded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtBlock {
    level: u8,
    payload: Vec<u8>,
}

impl ExtBlock {
    /// A block of `level` whose payload is `payload`, `ext_block_length`
    /// bytes of it.
    pub fn new(level: u8, payload: Vec<u8>) -> Self {
        Self { level, payload }
    }

    /// The block's canonical encoding of `metadata`.
    pub fn from_metadata(metadata: &DmLevel) -> Result<Self> {
        let level = metadata
            .level()
            .ok_or_else(|| invalid("DmLevel::Other has no encoding"))?;
        Ok(Self {
            level,
            payload: metadata.encode()?,
        })
    }

    /// `ext_block_level`.
    pub fn level(&self) -> u8 {
        self.level
    }

    /// The payload, `ext_block_length` bytes of it, with the block's
    /// alignment bits.
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// The block's typed metadata: [`DmLevel::Other`] for levels zvidlib
    /// does not type.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::MalformedMedia`] when the payload is shorter than its
    /// level's fields.
    pub fn metadata(&self) -> Result<DmLevel> {
        DmLevel::decode(self.level, &self.payload)
    }

    /// Replaces the block's metadata with `metadata`, which must be of the
    /// same level. When the new encoding is as long as the old payload the
    /// fields are written over it, so any bits after them survive;
    /// otherwise the payload is replaced.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InvalidInput`] when `metadata` is of another level or a
    /// field does not fit its coded width.
    pub fn set_metadata(&mut self, metadata: &DmLevel) -> Result<()> {
        if metadata.level() != Some(self.level) {
            return Err(invalid("metadata is of another level"));
        }
        let encoded = metadata.encode()?;
        if encoded.len() == self.payload.len() {
            let mut r = BitReader::new(&encoded, encoded.len() * 8);
            let used = metadata.bit_len();
            let fields = r.bits_to_bytes(used)?;
            let mut w = BitWriter::new();
            w.bytes_bits(&fields, used);
            let mut rest = BitReader::new(&self.payload, self.payload.len() * 8);
            rest.bits_to_bytes(used)?;
            let tail_len = rest.remaining();
            let tail = rest.bits_to_bytes(tail_len)?;
            w.bytes_bits(&tail, tail_len);
            self.payload = w.into_bytes();
        } else {
            self.payload = encoded;
        }
        Ok(())
    }

    fn read(r: &mut BitReader<'_>) -> Result<Self> {
        let length = r.ue()? as usize;
        let level = r.u(8)? as u8;
        if length > r.remaining() / 8 {
            return Err(malformed("extension block is longer than the RPU"));
        }
        let payload = r.bits_to_bytes(length * 8)?;
        Ok(Self { level, payload })
    }

    fn write(&self, w: &mut BitWriter) -> Result<()> {
        let length = u32::try_from(self.payload.len())
            .map_err(|_| invalid("extension block is too long"))?;
        w.ue(length);
        w.u(8, u32::from(self.level));
        w.bytes_bits(&self.payload, self.payload.len() * 8);
        Ok(())
    }
}

/// Level 1: the frame's minimum, maximum and average PQ code values, 12
/// bits each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Level1 {
    pub min_pq: u16,
    pub max_pq: u16,
    pub avg_pq: u16,
}

/// Level 2: a trim pass for one target display peak.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Level2 {
    /// The target display's peak as a PQ code value, 12 bits.
    pub target_max_pq: u16,
    pub trim_slope: u16,
    pub trim_offset: u16,
    pub trim_power: u16,
    pub trim_chroma_weight: u16,
    pub trim_saturation_gain: u16,
    /// 13-bit signed.
    pub ms_weight: i16,
}

/// Level 5: the active area, as offsets in pixels from each edge, 13 bits
/// each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Level5 {
    pub active_area_left_offset: u16,
    pub active_area_right_offset: u16,
    pub active_area_top_offset: u16,
    pub active_area_bottom_offset: u16,
}

/// Level 6: the static HDR10 fallback metadata, in cd/m² (the minimum
/// mastering luminance in 0.0001 cd/m²).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Level6 {
    pub max_display_mastering_luminance: u16,
    pub min_display_mastering_luminance: u16,
    pub max_content_light_level: u16,
    pub max_frame_average_light_level: u16,
}

/// Level 8: a content mapping version 4.0 trim pass for one target display.
///
/// The optional fields are coded in order, each only when the ones before
/// it are, so a block whose `ext_block_length` is 10 has none of them, 12
/// has `target_mid_contrast`, 13 adds `clip_trim`, 19 the saturation
/// vectors and 25 the hue vectors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Level8 {
    pub target_display_index: u8,
    pub trim_slope: u16,
    pub trim_offset: u16,
    pub trim_power: u16,
    pub trim_chroma_weight: u16,
    pub trim_saturation_gain: u16,
    pub ms_weight: u16,
    pub target_mid_contrast: Option<u16>,
    pub clip_trim: Option<u16>,
    pub saturation_vector_field: Option<[u8; 6]>,
    pub hue_vector_field: Option<[u8; 6]>,
}

/// One extension block's metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmLevel {
    Level1(Level1),
    Level2(Level2),
    Level5(Level5),
    Level6(Level6),
    Level8(Level8),
    /// A level zvidlib keeps only as raw payload bits.
    Other,
}

impl DmLevel {
    /// `ext_block_level`, or `None` for [`DmLevel::Other`].
    pub fn level(&self) -> Option<u8> {
        match self {
            Self::Level1(_) => Some(1),
            Self::Level2(_) => Some(2),
            Self::Level5(_) => Some(5),
            Self::Level6(_) => Some(6),
            Self::Level8(_) => Some(8),
            Self::Other => None,
        }
    }

    fn bit_len(&self) -> usize {
        match self {
            Self::Level1(_) => 36,
            Self::Level2(_) => 85,
            Self::Level5(_) => 52,
            Self::Level6(_) => 64,
            Self::Level8(l) => {
                let mut bits = 80;
                if l.target_mid_contrast.is_some() {
                    bits += 12;
                    if l.clip_trim.is_some() {
                        bits += 12;
                        if l.saturation_vector_field.is_some() {
                            bits += 48;
                            if l.hue_vector_field.is_some() {
                                bits += 48;
                            }
                        }
                    }
                }
                bits
            }
            Self::Other => 0,
        }
    }

    fn decode(level: u8, payload: &[u8]) -> Result<Self> {
        let bits = payload.len() * 8;
        let mut r = BitReader::new(payload, bits);
        let u12 = |r: &mut BitReader<'_>| r.u(12).map(|v| v as u16);
        let short = |need: usize| {
            if bits < need {
                Err(malformed(&format!("level {level} block is too short")))
            } else {
                Ok(())
            }
        };
        Ok(match level {
            1 => {
                short(36)?;
                Self::Level1(Level1 {
                    min_pq: u12(&mut r)?,
                    max_pq: u12(&mut r)?,
                    avg_pq: u12(&mut r)?,
                })
            }
            2 => {
                short(85)?;
                Self::Level2(Level2 {
                    target_max_pq: u12(&mut r)?,
                    trim_slope: u12(&mut r)?,
                    trim_offset: u12(&mut r)?,
                    trim_power: u12(&mut r)?,
                    trim_chroma_weight: u12(&mut r)?,
                    trim_saturation_gain: u12(&mut r)?,
                    ms_weight: r.s(13)? as i16,
                })
            }
            5 => {
                short(52)?;
                let mut u13 = || r.u(13).map(|v| v as u16);
                Self::Level5(Level5 {
                    active_area_left_offset: u13()?,
                    active_area_right_offset: u13()?,
                    active_area_top_offset: u13()?,
                    active_area_bottom_offset: u13()?,
                })
            }
            6 => {
                short(64)?;
                let mut u16_ = || r.u(16).map(|v| v as u16);
                Self::Level6(Level6 {
                    max_display_mastering_luminance: u16_()?,
                    min_display_mastering_luminance: u16_()?,
                    max_content_light_level: u16_()?,
                    max_frame_average_light_level: u16_()?,
                })
            }
            8 => {
                short(80)?;
                let mut l = Level8 {
                    target_display_index: r.u(8)? as u8,
                    trim_slope: u12(&mut r)?,
                    trim_offset: u12(&mut r)?,
                    trim_power: u12(&mut r)?,
                    trim_chroma_weight: u12(&mut r)?,
                    trim_saturation_gain: u12(&mut r)?,
                    ms_weight: u12(&mut r)?,
                    ..Level8::default()
                };
                if bits >= 92 {
                    l.target_mid_contrast = Some(u12(&mut r)?);
                }
                if bits >= 104 {
                    l.clip_trim = Some(u12(&mut r)?);
                }
                let mut vector = |r: &mut BitReader<'_>| -> Result<[u8; 6]> {
                    let mut v = [0u8; 6];
                    for x in &mut v {
                        *x = r.u(8)? as u8;
                    }
                    Ok(v)
                };
                if bits >= 152 {
                    l.saturation_vector_field = Some(vector(&mut r)?);
                }
                if bits >= 200 {
                    l.hue_vector_field = Some(vector(&mut r)?);
                }
                Self::Level8(l)
            }
            _ => Self::Other,
        })
    }

    fn encode(&self) -> Result<Vec<u8>> {
        let mut w = BitWriter::new();
        let mut u12 = |w: &mut BitWriter, v: u16, field: &str| -> Result<()> {
            fits(u32::from(v), 12, field)?;
            w.u(12, u32::from(v));
            Ok(())
        };
        match self {
            Self::Level1(l) => {
                u12(&mut w, l.min_pq, "L1 min_pq")?;
                u12(&mut w, l.max_pq, "L1 max_pq")?;
                u12(&mut w, l.avg_pq, "L1 avg_pq")?;
            }
            Self::Level2(l) => {
                u12(&mut w, l.target_max_pq, "L2 target_max_pq")?;
                u12(&mut w, l.trim_slope, "L2 trim_slope")?;
                u12(&mut w, l.trim_offset, "L2 trim_offset")?;
                u12(&mut w, l.trim_power, "L2 trim_power")?;
                u12(&mut w, l.trim_chroma_weight, "L2 trim_chroma_weight")?;
                u12(&mut w, l.trim_saturation_gain, "L2 trim_saturation_gain")?;
                if !(-4096..4096).contains(&l.ms_weight) {
                    return Err(invalid("L2 ms_weight does not fit in 13 bits"));
                }
                w.s(13, i32::from(l.ms_weight));
            }
            Self::Level5(l) => {
                for v in [
                    l.active_area_left_offset,
                    l.active_area_right_offset,
                    l.active_area_top_offset,
                    l.active_area_bottom_offset,
                ] {
                    fits(u32::from(v), 13, "L5 active area offset")?;
                    w.u(13, u32::from(v));
                }
            }
            Self::Level6(l) => {
                for v in [
                    l.max_display_mastering_luminance,
                    l.min_display_mastering_luminance,
                    l.max_content_light_level,
                    l.max_frame_average_light_level,
                ] {
                    w.u(16, u32::from(v));
                }
            }
            Self::Level8(l) => {
                w.u(8, u32::from(l.target_display_index));
                u12(&mut w, l.trim_slope, "L8 trim_slope")?;
                u12(&mut w, l.trim_offset, "L8 trim_offset")?;
                u12(&mut w, l.trim_power, "L8 trim_power")?;
                u12(&mut w, l.trim_chroma_weight, "L8 trim_chroma_weight")?;
                u12(&mut w, l.trim_saturation_gain, "L8 trim_saturation_gain")?;
                u12(&mut w, l.ms_weight, "L8 ms_weight")?;
                let chain = [
                    l.target_mid_contrast.is_some(),
                    l.clip_trim.is_some(),
                    l.saturation_vector_field.is_some(),
                    l.hue_vector_field.is_some(),
                ];
                if chain.windows(2).any(|pair| !pair[0] && pair[1]) {
                    return Err(invalid(
                        "an L8 optional field is set without the ones before it",
                    ));
                }
                if let Some(v) = l.target_mid_contrast {
                    u12(&mut w, v, "L8 target_mid_contrast")?;
                }
                if let Some(v) = l.clip_trim {
                    u12(&mut w, v, "L8 clip_trim")?;
                }
                for vector in [l.saturation_vector_field, l.hue_vector_field]
                    .into_iter()
                    .flatten()
                {
                    for x in vector {
                        w.u(8, u32::from(x));
                    }
                }
            }
            Self::Other => return Err(invalid("DmLevel::Other has no encoding")),
        }
        w.align();
        Ok(w.into_bytes())
    }
}

fn invalid(message: &str) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        format!("Dolby Vision RPU: {message}"),
    )
}

fn read_blocks(r: &mut BitReader<'_>) -> Result<Vec<ExtBlock>> {
    let count = r.ue()?;
    let mut blocks = Vec::new();
    if count > 0 {
        r.align()?;
    }
    for _ in 0..count {
        // Each block costs at least nine bits, so a count the data cannot
        // hold fails here instead of allocating for it.
        blocks.push(ExtBlock::read(r)?);
    }
    Ok(blocks)
}

fn write_blocks(w: &mut BitWriter, blocks: &[ExtBlock]) -> Result<()> {
    let count = u32::try_from(blocks.len()).map_err(|_| invalid("too many extension blocks"))?;
    w.ue(count);
    if count > 0 {
        w.align();
    }
    for block in blocks {
        block.write(w)?;
    }
    Ok(())
}

impl DmData {
    pub(super) fn read(r: &mut BitReader<'_>) -> Result<Self> {
        let affected_dm_metadata_id = r.ue()?;
        let current_dm_metadata_id = r.ue()?;
        let scene_refresh_flag = r.ue()?;
        let mut ycc_to_rgb_coef = [0i16; 9];
        for c in &mut ycc_to_rgb_coef {
            *c = r.s(16)? as i16;
        }
        let mut ycc_to_rgb_offset = [0u32; 3];
        for o in &mut ycc_to_rgb_offset {
            *o = r.u(32)?;
        }
        let mut rgb_to_lms_coef = [0i16; 9];
        for c in &mut rgb_to_lms_coef {
            *c = r.s(16)? as i16;
        }
        let mut dm = Self {
            affected_dm_metadata_id,
            current_dm_metadata_id,
            scene_refresh_flag,
            ycc_to_rgb_coef,
            ycc_to_rgb_offset,
            rgb_to_lms_coef,
            signal_eotf: r.u(16)? as u16,
            signal_eotf_param0: r.u(16)? as u16,
            signal_eotf_param1: r.u(16)? as u16,
            signal_eotf_param2: r.u(32)?,
            signal_bit_depth: r.u(5)? as u8,
            signal_color_space: r.u(2)? as u8,
            signal_chroma_format: r.u(2)? as u8,
            signal_full_range_flag: r.u(2)? as u8,
            source_min_pq: r.u(12)? as u16,
            source_max_pq: r.u(12)? as u16,
            source_diagonal: r.u(10)? as u16,
            cmv29_blocks: Vec::new(),
            cmv40_blocks: None,
        };
        dm.cmv29_blocks = read_blocks(r)?;
        // A content mapping version 4.0 payload follows when more than the
        // RPU's byte alignment is left.
        let pad = (8 - r.position() % 8) % 8;
        if r.remaining() > pad {
            dm.cmv40_blocks = Some(read_blocks(r)?);
        }
        Ok(dm)
    }

    pub(super) fn write(&self, w: &mut BitWriter) -> Result<()> {
        w.ue(self.affected_dm_metadata_id);
        w.ue(self.current_dm_metadata_id);
        w.ue(self.scene_refresh_flag);
        for c in self.ycc_to_rgb_coef {
            w.s(16, i32::from(c));
        }
        for o in self.ycc_to_rgb_offset {
            w.u(32, o);
        }
        for c in self.rgb_to_lms_coef {
            w.s(16, i32::from(c));
        }
        w.u(16, u32::from(self.signal_eotf));
        w.u(16, u32::from(self.signal_eotf_param0));
        w.u(16, u32::from(self.signal_eotf_param1));
        w.u(32, self.signal_eotf_param2);
        fits(u32::from(self.signal_bit_depth), 5, "signal_bit_depth")?;
        fits(u32::from(self.signal_color_space), 2, "signal_color_space")?;
        fits(
            u32::from(self.signal_chroma_format),
            2,
            "signal_chroma_format",
        )?;
        fits(
            u32::from(self.signal_full_range_flag),
            2,
            "signal_full_range_flag",
        )?;
        fits(u32::from(self.source_min_pq), 12, "source_min_pq")?;
        fits(u32::from(self.source_max_pq), 12, "source_max_pq")?;
        fits(u32::from(self.source_diagonal), 10, "source_diagonal")?;
        w.u(5, u32::from(self.signal_bit_depth));
        w.u(2, u32::from(self.signal_color_space));
        w.u(2, u32::from(self.signal_chroma_format));
        w.u(2, u32::from(self.signal_full_range_flag));
        w.u(12, u32::from(self.source_min_pq));
        w.u(12, u32::from(self.source_max_pq));
        w.u(10, u32::from(self.source_diagonal));
        write_blocks(w, &self.cmv29_blocks)?;
        if let Some(blocks) = &self.cmv40_blocks {
            write_blocks(w, blocks)?;
        }
        Ok(())
    }

    /// Every extension block, content mapping version 2.9 ones first.
    pub fn ext_blocks(&self) -> impl Iterator<Item = &ExtBlock> {
        self.cmv29_blocks
            .iter()
            .chain(self.cmv40_blocks.iter().flatten())
    }

    fn typed(&self) -> impl Iterator<Item = DmLevel> + '_ {
        self.ext_blocks().filter_map(|b| b.metadata().ok())
    }

    /// The level 1 block's metadata.
    pub fn level1(&self) -> Option<Level1> {
        self.typed().find_map(|m| match m {
            DmLevel::Level1(l) => Some(l),
            _ => None,
        })
    }

    /// Every level 2 block's metadata, one per target display.
    pub fn level2(&self) -> Vec<Level2> {
        self.typed()
            .filter_map(|m| match m {
                DmLevel::Level2(l) => Some(l),
                _ => None,
            })
            .collect()
    }

    /// The level 5 block's metadata.
    pub fn level5(&self) -> Option<Level5> {
        self.typed().find_map(|m| match m {
            DmLevel::Level5(l) => Some(l),
            _ => None,
        })
    }

    /// The level 6 block's metadata.
    pub fn level6(&self) -> Option<Level6> {
        self.typed().find_map(|m| match m {
            DmLevel::Level6(l) => Some(l),
            _ => None,
        })
    }

    /// Every level 8 block's metadata, one per target display.
    pub fn level8(&self) -> Vec<Level8> {
        self.typed()
            .filter_map(|m| match m {
                DmLevel::Level8(l) => Some(l),
                _ => None,
            })
            .collect()
    }

    /// Sets a block's metadata: the existing block of the same level (for
    /// levels 2 and 8, the one for the same target display) is updated in
    /// place, and otherwise a block is appended to the payload its level
    /// belongs to, creating the content mapping version 4.0 payload for a
    /// level 8 block when the RPU has none.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InvalidInput`] for [`DmLevel::Other`] or a field that
    /// does not fit its coded width.
    pub fn set(&mut self, metadata: DmLevel) -> Result<()> {
        let level = metadata
            .level()
            .ok_or_else(|| invalid("DmLevel::Other has no encoding"))?;
        let same = |block: &ExtBlock| -> bool {
            if block.level != level {
                return false;
            }
            match (block.metadata(), metadata) {
                (Ok(DmLevel::Level2(old)), DmLevel::Level2(new)) => {
                    old.target_max_pq == new.target_max_pq
                }
                (Ok(DmLevel::Level8(old)), DmLevel::Level8(new)) => {
                    old.target_display_index == new.target_display_index
                }
                (Ok(_), _) => true,
                (Err(_), _) => false,
            }
        };
        let existing = self
            .cmv29_blocks
            .iter_mut()
            .chain(self.cmv40_blocks.iter_mut().flatten())
            .find(|b| same(b));
        if let Some(block) = existing {
            return block.set_metadata(&metadata);
        }
        let block = ExtBlock::from_metadata(&metadata)?;
        if level == 8 {
            self.cmv40_blocks.get_or_insert_with(Vec::new).push(block);
        } else {
            self.cmv29_blocks.push(block);
        }
        Ok(())
    }
}
