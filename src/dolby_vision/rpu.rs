//! The RPU itself: `rpu_data_header`, the mapping (`rpu_data_mapping`) and
//! nonlinear quantization (`rpu_data_nlq`) data, the display-management
//! payload, and the trailing CRC.

use super::bits::{BitReader, BitWriter, crc32, malformed, unsupported};
use super::dm::DmData;
use crate::{Error, ErrorKind, Result};

/// The most pivots one component's mapping curve may have. The bitstream
/// syntax allows nine for luma and five for chroma; zvidlib accepts nine
/// for every component.
pub const MAX_PIVOTS: usize = 9;

/// A Dolby Vision reference processing unit: the per-frame metadata a Dolby
/// Vision stream carries in HEVC NAL unit type 62 or an AV1 ITU-T T.35
/// metadata OBU.
///
/// [`Rpu::parse`] reads the RPU's bytes (from `rpu_type` through
/// `rpu_data_crc32`, without the HEVC `0x19` prefix or trailing `0x80`) and
/// [`Rpu::to_bytes`] writes them back, recomputing the CRC. An RPU that is
/// parsed and written without edits comes back byte for byte: every field is
/// kept as coded, extension blocks keep their payload bits, and any bits
/// after the last payload zvidlib reads are kept as they were.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rpu {
    /// `rpu_data_header` up to the mapping data.
    pub header: RpuHeader,
    /// The mapping and NLQ data, absent when the header sets
    /// `use_prev_vdr_rpu_flag`.
    pub mapping: Option<RpuMapping>,
    /// The display-management payload, present when the header sets
    /// `vdr_dm_metadata_present_flag`.
    pub dm: Option<DmData>,
    /// The bits between the last payload zvidlib reads and the CRC, kept
    /// as coded; empty when they are only the zero bits that align the RPU
    /// to a byte.
    pub trailing_bits: RawBits,
}

/// A run of bits kept exactly as coded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RawBits {
    /// The bits, most significant first, the last byte padded with zeros.
    pub bytes: Vec<u8>,
    /// How many bits of `bytes` are meaningful.
    pub bit_len: usize,
}

/// `rpu_data_header`, the part before the mapping data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RpuHeader {
    /// `rpu_type`, 6 bits; zvidlib reads type 2, the only one Dolby
    /// Vision streams carry.
    pub rpu_type: u8,
    /// `rpu_format`, 11 bits.
    pub rpu_format: u16,
    /// `vdr_rpu_profile`, 4 bits.
    pub vdr_rpu_profile: u8,
    /// `vdr_rpu_level`, 4 bits.
    pub vdr_rpu_level: u8,
    /// The sequence information, when `vdr_seq_info_present_flag` is set.
    pub sequence_info: Option<SequenceInfo>,
    /// `vdr_dm_metadata_present_flag`.
    pub vdr_dm_metadata_present: bool,
    /// `prev_vdr_rpu_id` when `use_prev_vdr_rpu_flag` is set: the RPU
    /// reuses an earlier RPU's mapping instead of carrying its own.
    pub prev_vdr_rpu_id: Option<u32>,
}

/// The sequence information in the RPU header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceInfo {
    pub chroma_resampling_explicit_filter_flag: bool,
    /// `coefficient_data_type`, 2 bits: 0 for fixed-point coefficients
    /// with `coefficient_log2_denom` fraction bits, 1 for 32-bit floats.
    pub coefficient_data_type: u8,
    /// `coefficient_log2_denom`, coded only for fixed-point coefficients.
    pub coefficient_log2_denom: u32,
    /// `vdr_rpu_normalized_idc`, 2 bits.
    pub vdr_rpu_normalized_idc: u8,
    pub bl_video_full_range_flag: bool,
    /// The bit depths and residual flags, coded when
    /// `rpu_format & 0x700 == 0`.
    pub bit_depths: Option<BitDepths>,
}

/// The bit depths and resampling flags of the sequence information.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitDepths {
    /// `bl_bit_depth_minus8`.
    pub bl_bit_depth_minus8: u32,
    /// `el_bit_depth_minus8` as coded. Its low 8 bits are the enhancement
    /// layer's bit depth minus 8; newer streams carry the extended mapping
    /// IDC in the bits above them.
    pub el_bit_depth_minus8: u32,
    /// `vdr_bit_depth_minus8`.
    pub vdr_bit_depth_minus8: u32,
    pub spatial_resampling_filter_flag: bool,
    /// `reserved_zero_3bits`, kept as coded.
    pub reserved_zero_3bits: u8,
    pub el_spatial_resampling_filter_flag: bool,
    /// `disable_residual_flag`: set when the stream carries no enhancement
    /// layer residual, and so no NLQ data.
    pub disable_residual_flag: bool,
}

impl BitDepths {
    /// The base layer's bit depth.
    pub fn bl_bit_depth(&self) -> u32 {
        self.bl_bit_depth_minus8 + 8
    }

    /// The enhancement layer's bit depth.
    pub fn el_bit_depth(&self) -> u32 {
        (self.el_bit_depth_minus8 & 0xFF) + 8
    }

    /// The output (VDR) bit depth.
    pub fn vdr_bit_depth(&self) -> u32 {
        self.vdr_bit_depth_minus8 + 8
    }
}

/// A fixed-point or floating-point coefficient.
///
/// For fixed-point coefficients (`coefficient_data_type == 0`) the value is
/// `int + frac / 2^coefficient_log2_denom`; for floating-point ones `int` is
/// zero and `frac` holds the IEEE 754 single-precision bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Coefficient {
    pub int: i32,
    pub frac: u32,
}

/// A coefficient whose integer part is coded unsigned, as the NLQ
/// parameters are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnsignedCoefficient {
    pub int: u32,
    pub frac: u32,
}

/// The mapping and NLQ data of an RPU that does not reuse a previous one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RpuMapping {
    pub vdr_rpu_id: u32,
    pub mapping_color_space: u32,
    pub mapping_chroma_format_idc: u32,
    /// The Y, Cb and Cr (or I, Ct and Cp) mapping curves.
    pub components: [MappingComponent; 3],
    /// `nlq_method_idc`, coded when the stream has a residual: 0 is the
    /// linear dead-zone quantizer.
    pub nlq_method_idc: Option<u8>,
    pub num_x_partitions_minus1: u32,
    pub num_y_partitions_minus1: u32,
    /// The NLQ parameters of each component, when `nlq_method_idc` is.
    pub nlq: Option<[NlqParams; 3]>,
}

/// One component's mapping curve: its pivots and the piece between each
/// pair of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MappingComponent {
    /// `pred_pivot_value` as coded: the first pivot, then each pivot's
    /// distance from the one before.
    pub pivot_deltas: Vec<u32>,
    /// One piece per pair of adjacent pivots.
    pub pieces: Vec<MappingPiece>,
}

impl MappingComponent {
    /// The pivots as base-layer code values.
    pub fn pivots(&self) -> Vec<u32> {
        let mut value = 0u32;
        self.pivot_deltas
            .iter()
            .map(|delta| {
                value = value.saturating_add(*delta);
                value
            })
            .collect()
    }
}

/// How one piece of a mapping curve maps base-layer values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MappingPiece {
    /// A polynomial of order one or two: `coefficients[i]` multiplies `x^i`.
    Polynomial { coefficients: Vec<Coefficient> },
    /// Multivariate multiple regression from all three components, of
    /// order `order_minus1 + 1`, with seven coefficients per order.
    Mmr {
        order_minus1: u8,
        constant: Coefficient,
        coefficients: Vec<[Coefficient; 7]>,
    },
}

/// One component's linear dead-zone NLQ parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NlqParams {
    pub nlq_offset: u32,
    pub vdr_in_max: UnsignedCoefficient,
    pub linear_deadzone_slope: UnsignedCoefficient,
    pub linear_deadzone_threshold: UnsignedCoefficient,
}

impl Rpu {
    /// Parses an RPU from its bytes, `rpu_type` through `rpu_data_crc32`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::MalformedMedia`] when the bytes are truncated, a field
    /// is out of range or the CRC does not match, and
    /// [`ErrorKind::Unsupported`] for syntax no Dolby Vision profile uses
    /// (another `rpu_type`, linear-interpolation pieces, an NLQ method other
    /// than the linear dead zone).
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 5 {
            return Err(malformed("too short"));
        }
        let body_len = bytes.len() - 4;
        let stored = u32::from_be_bytes(bytes[body_len..].try_into().expect("four bytes"));
        if crc32(&bytes[..body_len]) != stored {
            return Err(malformed("CRC mismatch"));
        }
        let mut r = BitReader::new(&bytes[..body_len], body_len * 8);
        let header = read_header(&mut r)?;
        let mapping = match header.prev_vdr_rpu_id {
            Some(_) => None,
            None => Some(read_mapping(&mut r, &header)?),
        };
        let dm = if header.vdr_dm_metadata_present {
            Some(DmData::read(&mut r)?)
        } else {
            None
        };
        let bit_len = r.remaining();
        let bytes = r.bits_to_bytes(bit_len)?;
        // Zero bits short of a byte are `rpu_alignment_zero_bit`s, which
        // `to_bytes` writes anyway; anything else is kept as coded.
        let trailing_bits = if bit_len < 8 && bytes.iter().all(|b| *b == 0) {
            RawBits::default()
        } else {
            RawBits { bytes, bit_len }
        };
        Ok(Self {
            header,
            mapping,
            dm,
            trailing_bits,
        })
    }

    /// Writes the RPU's bytes, `rpu_type` through a freshly computed
    /// `rpu_data_crc32`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InvalidInput`] when a field does not fit its coded
    /// width or the structure contradicts the header, such as mapping data
    /// alongside `prev_vdr_rpu_id`.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut w = BitWriter::new();
        write_header(&mut w, &self.header)?;
        match (&self.header.prev_vdr_rpu_id, &self.mapping) {
            (Some(_), None) => {}
            (None, Some(mapping)) => write_mapping(&mut w, &self.header, mapping)?,
            (Some(_), Some(_)) => {
                return Err(invalid("mapping data with prev_vdr_rpu_id set"));
            }
            (None, None) => return Err(invalid("mapping data is missing")),
        }
        match (self.header.vdr_dm_metadata_present, &self.dm) {
            (true, Some(dm)) => dm.write(&mut w)?,
            (false, None) => {}
            (true, None) => return Err(invalid("display-management data is missing")),
            (false, Some(_)) => {
                return Err(invalid(
                    "display-management data with vdr_dm_metadata_present unset",
                ));
            }
        }
        let trailing = &self.trailing_bits;
        if trailing.bytes.len() * 8 < trailing.bit_len {
            return Err(invalid("trailing bits are shorter than their length"));
        }
        w.bytes_bits(&trailing.bytes, trailing.bit_len);
        w.align();
        let mut bytes = w.into_bytes();
        let crc = crc32(&bytes);
        bytes.extend_from_slice(&crc.to_be_bytes());
        Ok(bytes)
    }
}

fn invalid(message: &str) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        format!("Dolby Vision RPU: {message}"),
    )
}

/// Checks that `value` fits in `bits` bits.
pub(super) fn fits(value: u32, bits: u32, field: &str) -> Result<()> {
    if bits < 32 && value >> bits != 0 {
        return Err(invalid(&format!("{field} does not fit in {bits} bits")));
    }
    Ok(())
}

fn read_header(r: &mut BitReader<'_>) -> Result<RpuHeader> {
    let rpu_type = r.u(6)? as u8;
    if rpu_type != 2 {
        return Err(unsupported(&format!("rpu_type {rpu_type}")));
    }
    let rpu_format = r.u(11)? as u16;
    let vdr_rpu_profile = r.u(4)? as u8;
    let vdr_rpu_level = r.u(4)? as u8;
    let sequence_info = if r.flag()? {
        let chroma_resampling_explicit_filter_flag = r.flag()?;
        let coefficient_data_type = r.u(2)? as u8;
        let coefficient_log2_denom = if coefficient_data_type == 0 {
            let denom = r.ue()?;
            if denom > 32 {
                return Err(malformed("coefficient_log2_denom is above 32"));
            }
            denom
        } else {
            0
        };
        if coefficient_data_type > 1 {
            return Err(unsupported(&format!(
                "coefficient_data_type {coefficient_data_type}"
            )));
        }
        let vdr_rpu_normalized_idc = r.u(2)? as u8;
        let bl_video_full_range_flag = r.flag()?;
        let bit_depths = if rpu_format & 0x700 == 0 {
            let bl_bit_depth_minus8 = r.ue()?;
            let el_bit_depth_minus8 = r.ue()?;
            let vdr_bit_depth_minus8 = r.ue()?;
            if bl_bit_depth_minus8 > 8 || el_bit_depth_minus8 & 0xFF > 8 || vdr_bit_depth_minus8 > 8
            {
                return Err(malformed("bit depth is above 16"));
            }
            Some(BitDepths {
                bl_bit_depth_minus8,
                el_bit_depth_minus8,
                vdr_bit_depth_minus8,
                spatial_resampling_filter_flag: r.flag()?,
                reserved_zero_3bits: r.u(3)? as u8,
                el_spatial_resampling_filter_flag: r.flag()?,
                disable_residual_flag: r.flag()?,
            })
        } else {
            None
        };
        Some(SequenceInfo {
            chroma_resampling_explicit_filter_flag,
            coefficient_data_type,
            coefficient_log2_denom,
            vdr_rpu_normalized_idc,
            bl_video_full_range_flag,
            bit_depths,
        })
    } else {
        None
    };
    let vdr_dm_metadata_present = r.flag()?;
    let prev_vdr_rpu_id = if r.flag()? { Some(r.ue()?) } else { None };
    Ok(RpuHeader {
        rpu_type,
        rpu_format,
        vdr_rpu_profile,
        vdr_rpu_level,
        sequence_info,
        vdr_dm_metadata_present,
        prev_vdr_rpu_id,
    })
}

fn write_header(w: &mut BitWriter, h: &RpuHeader) -> Result<()> {
    fits(u32::from(h.rpu_type), 6, "rpu_type")?;
    fits(u32::from(h.rpu_format), 11, "rpu_format")?;
    fits(u32::from(h.vdr_rpu_profile), 4, "vdr_rpu_profile")?;
    fits(u32::from(h.vdr_rpu_level), 4, "vdr_rpu_level")?;
    w.u(6, u32::from(h.rpu_type));
    w.u(11, u32::from(h.rpu_format));
    w.u(4, u32::from(h.vdr_rpu_profile));
    w.u(4, u32::from(h.vdr_rpu_level));
    w.flag(h.sequence_info.is_some());
    if let Some(s) = &h.sequence_info {
        fits(
            u32::from(s.coefficient_data_type),
            2,
            "coefficient_data_type",
        )?;
        fits(
            u32::from(s.vdr_rpu_normalized_idc),
            2,
            "vdr_rpu_normalized_idc",
        )?;
        w.flag(s.chroma_resampling_explicit_filter_flag);
        w.u(2, u32::from(s.coefficient_data_type));
        if s.coefficient_data_type == 0 {
            w.ue(s.coefficient_log2_denom);
        }
        w.u(2, u32::from(s.vdr_rpu_normalized_idc));
        w.flag(s.bl_video_full_range_flag);
        match (h.rpu_format & 0x700 == 0, &s.bit_depths) {
            (true, Some(b)) => {
                fits(u32::from(b.reserved_zero_3bits), 3, "reserved_zero_3bits")?;
                w.ue(b.bl_bit_depth_minus8);
                w.ue(b.el_bit_depth_minus8);
                w.ue(b.vdr_bit_depth_minus8);
                w.flag(b.spatial_resampling_filter_flag);
                w.u(3, u32::from(b.reserved_zero_3bits));
                w.flag(b.el_spatial_resampling_filter_flag);
                w.flag(b.disable_residual_flag);
            }
            (false, None) => {}
            _ => return Err(invalid("bit depths do not match rpu_format")),
        }
    }
    w.flag(h.vdr_dm_metadata_present);
    w.flag(h.prev_vdr_rpu_id.is_some());
    if let Some(id) = h.prev_vdr_rpu_id {
        w.ue(id);
    }
    Ok(())
}

/// The coding parameters mapping data needs from the header.
struct Coding {
    data_type: u8,
    denom: u32,
    bl_bits: u32,
    el_bits: u32,
    residual: bool,
}

fn coding(h: &RpuHeader) -> Result<Coding> {
    let s = h
        .sequence_info
        .as_ref()
        .ok_or_else(|| unsupported("mapping data without sequence information"))?;
    let b = s
        .bit_depths
        .as_ref()
        .ok_or_else(|| unsupported("mapping data without bit depths"))?;
    Ok(Coding {
        data_type: s.coefficient_data_type,
        denom: s.coefficient_log2_denom,
        bl_bits: b.bl_bit_depth(),
        el_bits: b.el_bit_depth(),
        residual: !b.disable_residual_flag,
    })
}

impl Coding {
    fn frac_bits(&self) -> u32 {
        if self.data_type == 0 { self.denom } else { 32 }
    }

    fn read_signed(&self, r: &mut BitReader<'_>) -> Result<Coefficient> {
        let int = if self.data_type == 0 { r.se()? } else { 0 };
        Ok(Coefficient {
            int,
            frac: r.u(self.frac_bits())?,
        })
    }

    fn write_signed(&self, w: &mut BitWriter, c: &Coefficient) -> Result<()> {
        fits(c.frac, self.frac_bits(), "coefficient fraction")?;
        if self.data_type == 0 {
            w.se(c.int);
        } else if c.int != 0 {
            return Err(invalid("floating-point coefficient with an integer part"));
        }
        w.u(self.frac_bits(), c.frac);
        Ok(())
    }

    fn read_unsigned(&self, r: &mut BitReader<'_>) -> Result<UnsignedCoefficient> {
        let int = if self.data_type == 0 { r.ue()? } else { 0 };
        Ok(UnsignedCoefficient {
            int,
            frac: r.u(self.frac_bits())?,
        })
    }

    fn write_unsigned(&self, w: &mut BitWriter, c: &UnsignedCoefficient) -> Result<()> {
        fits(c.frac, self.frac_bits(), "coefficient fraction")?;
        if self.data_type == 0 {
            w.ue(c.int);
        } else if c.int != 0 {
            return Err(invalid("floating-point coefficient with an integer part"));
        }
        w.u(self.frac_bits(), c.frac);
        Ok(())
    }
}

fn read_mapping(r: &mut BitReader<'_>, h: &RpuHeader) -> Result<RpuMapping> {
    let c = coding(h)?;
    let vdr_rpu_id = r.ue()?;
    let mapping_color_space = r.ue()?;
    let mapping_chroma_format_idc = r.ue()?;
    let mut components: [MappingComponent; 3] = Default::default();
    for component in &mut components {
        let pivots = r.ue()? as usize + 2;
        if pivots > MAX_PIVOTS {
            return Err(malformed("too many pivots"));
        }
        for _ in 0..pivots {
            component.pivot_deltas.push(r.u(c.bl_bits)?);
        }
    }
    let nlq_method_idc = if c.residual {
        let method = r.u(3)? as u8;
        if method != 0 {
            return Err(unsupported(&format!("nlq_method_idc {method}")));
        }
        Some(method)
    } else {
        None
    };
    let num_x_partitions_minus1 = r.ue()?;
    let num_y_partitions_minus1 = r.ue()?;
    for component in &mut components {
        for _ in 1..component.pivot_deltas.len() {
            let piece = read_piece(r, &c)?;
            component.pieces.push(piece);
        }
    }
    let nlq = match nlq_method_idc {
        Some(_) => {
            let mut params = [NlqParams::default(); 3];
            for p in &mut params {
                p.nlq_offset = r.u(c.el_bits)?;
                p.vdr_in_max = c.read_unsigned(r)?;
                p.linear_deadzone_slope = c.read_unsigned(r)?;
                p.linear_deadzone_threshold = c.read_unsigned(r)?;
            }
            Some(params)
        }
        None => None,
    };
    Ok(RpuMapping {
        vdr_rpu_id,
        mapping_color_space,
        mapping_chroma_format_idc,
        components,
        nlq_method_idc,
        num_x_partitions_minus1,
        num_y_partitions_minus1,
        nlq,
    })
}

fn read_piece(r: &mut BitReader<'_>, c: &Coding) -> Result<MappingPiece> {
    match r.ue()? {
        0 => {
            let order_minus1 = r.ue()?;
            if order_minus1 > 1 {
                return Err(malformed("polynomial order is above 2"));
            }
            if order_minus1 == 0 && r.flag()? {
                return Err(unsupported("linear-interpolation mapping pieces"));
            }
            let mut coefficients = Vec::with_capacity(order_minus1 as usize + 2);
            for _ in 0..order_minus1 + 2 {
                coefficients.push(c.read_signed(r)?);
            }
            Ok(MappingPiece::Polynomial { coefficients })
        }
        1 => {
            let order_minus1 = r.u(2)? as u8;
            if order_minus1 > 2 {
                return Err(malformed("MMR order is above 3"));
            }
            let constant = c.read_signed(r)?;
            let mut coefficients = Vec::with_capacity(usize::from(order_minus1) + 1);
            for _ in 0..=order_minus1 {
                let mut row = [Coefficient::default(); 7];
                for coefficient in &mut row {
                    *coefficient = c.read_signed(r)?;
                }
                coefficients.push(row);
            }
            Ok(MappingPiece::Mmr {
                order_minus1,
                constant,
                coefficients,
            })
        }
        idc => Err(malformed(&format!("mapping_idc {idc}"))),
    }
}

fn write_mapping(w: &mut BitWriter, h: &RpuHeader, m: &RpuMapping) -> Result<()> {
    let c = coding(h)?;
    w.ue(m.vdr_rpu_id);
    w.ue(m.mapping_color_space);
    w.ue(m.mapping_chroma_format_idc);
    for component in &m.components {
        let pivots = component.pivot_deltas.len();
        if !(2..=MAX_PIVOTS).contains(&pivots) {
            return Err(invalid("a component needs 2 to 9 pivots"));
        }
        if component.pieces.len() + 1 != pivots {
            return Err(invalid("a component needs one piece per pair of pivots"));
        }
        w.ue(pivots as u32 - 2);
        for delta in &component.pivot_deltas {
            fits(*delta, c.bl_bits, "pivot")?;
            w.u(c.bl_bits, *delta);
        }
    }
    match (c.residual, m.nlq_method_idc, &m.nlq) {
        (true, Some(method), Some(_)) => {
            fits(u32::from(method), 3, "nlq_method_idc")?;
            w.u(3, u32::from(method));
        }
        (false, None, None) => {}
        _ => return Err(invalid("NLQ data does not match disable_residual_flag")),
    }
    w.ue(m.num_x_partitions_minus1);
    w.ue(m.num_y_partitions_minus1);
    for component in &m.components {
        for piece in &component.pieces {
            write_piece(w, &c, piece)?;
        }
    }
    if let Some(params) = &m.nlq {
        for p in params {
            fits(p.nlq_offset, c.el_bits, "nlq_offset")?;
            w.u(c.el_bits, p.nlq_offset);
            c.write_unsigned(w, &p.vdr_in_max)?;
            c.write_unsigned(w, &p.linear_deadzone_slope)?;
            c.write_unsigned(w, &p.linear_deadzone_threshold)?;
        }
    }
    Ok(())
}

fn write_piece(w: &mut BitWriter, c: &Coding, piece: &MappingPiece) -> Result<()> {
    match piece {
        MappingPiece::Polynomial { coefficients } => {
            if !(2..=3).contains(&coefficients.len()) {
                return Err(invalid("a polynomial piece needs 2 or 3 coefficients"));
            }
            w.ue(0);
            let order_minus1 = coefficients.len() as u32 - 2;
            w.ue(order_minus1);
            if order_minus1 == 0 {
                w.flag(false);
            }
            for coefficient in coefficients {
                c.write_signed(w, coefficient)?;
            }
        }
        MappingPiece::Mmr {
            order_minus1,
            constant,
            coefficients,
        } => {
            if *order_minus1 > 2 || coefficients.len() != usize::from(*order_minus1) + 1 {
                return Err(invalid("an MMR piece needs one to three orders"));
            }
            w.ue(1);
            w.u(2, u32::from(*order_minus1));
            c.write_signed(w, constant)?;
            for row in coefficients {
                for coefficient in row {
                    c.write_signed(w, coefficient)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header with fixed-point coefficients, 10-bit layers and no
    /// residual, whose mapping data follows it.
    fn header() -> RpuHeader {
        RpuHeader {
            rpu_type: 2,
            rpu_format: 18,
            vdr_rpu_profile: 1,
            vdr_rpu_level: 0,
            sequence_info: Some(SequenceInfo {
                chroma_resampling_explicit_filter_flag: false,
                coefficient_data_type: 0,
                coefficient_log2_denom: 23,
                vdr_rpu_normalized_idc: 1,
                bl_video_full_range_flag: false,
                bit_depths: Some(BitDepths {
                    bl_bit_depth_minus8: 2,
                    el_bit_depth_minus8: 2,
                    vdr_bit_depth_minus8: 4,
                    spatial_resampling_filter_flag: false,
                    reserved_zero_3bits: 0,
                    el_spatial_resampling_filter_flag: false,
                    disable_residual_flag: true,
                }),
            }),
            vdr_dm_metadata_present: false,
            prev_vdr_rpu_id: None,
        }
    }

    /// An RPU with one two-coefficient polynomial piece per component.
    fn rpu() -> Rpu {
        let component = MappingComponent {
            pivot_deltas: vec![0, 1023],
            pieces: vec![MappingPiece::Polynomial {
                coefficients: vec![Coefficient::default(); 2],
            }],
        };
        Rpu {
            header: header(),
            mapping: Some(RpuMapping {
                vdr_rpu_id: 0,
                mapping_color_space: 0,
                mapping_chroma_format_idc: 0,
                components: [component.clone(), component.clone(), component],
                nlq_method_idc: None,
                num_x_partitions_minus1: 0,
                num_y_partitions_minus1: 0,
                nlq: None,
            }),
            dm: None,
            trailing_bits: RawBits::default(),
        }
    }

    /// Aligns what `w` holds and appends its CRC, as `Rpu::to_bytes` does.
    fn finish(mut w: BitWriter) -> Vec<u8> {
        w.align();
        let mut bytes = w.into_bytes();
        let crc = crc32(&bytes);
        bytes.extend_from_slice(&crc.to_be_bytes());
        bytes
    }

    /// The header of [`header`] followed by `pivots_minus2`, then (when it
    /// is 0) two pivots per component and the partition counts, so the
    /// caller writes the first mapping piece next.
    fn mapping_prefix(pivots_minus2: u32) -> BitWriter {
        let mut w = BitWriter::new();
        write_header(&mut w, &header()).unwrap();
        w.ue(0);
        w.ue(0);
        w.ue(0);
        w.ue(pivots_minus2);
        if pivots_minus2 == 0 {
            w.u(10, 0);
            w.u(10, 1023);
            for _ in 0..2 {
                w.ue(0);
                w.u(10, 0);
                w.u(10, 1023);
            }
            w.ue(0);
            w.ue(0);
        }
        w
    }

    fn parse_error(bytes: &[u8]) -> ErrorKind {
        Rpu::parse(bytes).unwrap_err().kind()
    }

    fn write_error(rpu: &Rpu) -> ErrorKind {
        rpu.to_bytes().unwrap_err().kind()
    }

    #[test]
    fn bit_depths_add_eight() {
        let depths = header().sequence_info.unwrap().bit_depths.unwrap();
        assert_eq!(depths.bl_bit_depth(), 10);
        assert_eq!(depths.el_bit_depth(), 10);
        assert_eq!(depths.vdr_bit_depth(), 12);
        let bytes = rpu().to_bytes().unwrap();
        assert_eq!(Rpu::parse(&bytes).unwrap(), rpu());
    }

    #[test]
    fn headers_without_bit_depths_or_sequence_info_round_trip() {
        let mut no_depths = rpu();
        no_depths.header.rpu_format = 0x100;
        no_depths.header.sequence_info.as_mut().unwrap().bit_depths = None;
        no_depths.header.prev_vdr_rpu_id = Some(1);
        no_depths.mapping = None;
        let mut no_info = no_depths.clone();
        no_info.header.sequence_info = None;
        for rpu in [no_depths, no_info] {
            assert_eq!(Rpu::parse(&rpu.to_bytes().unwrap()).unwrap(), rpu);
        }
    }

    #[test]
    fn bad_header_fields_are_refused_on_parse() {
        let sequence = |edit: fn(&mut SequenceInfo)| {
            let mut rpu = rpu();
            edit(rpu.header.sequence_info.as_mut().unwrap());
            rpu.header.prev_vdr_rpu_id = Some(0);
            rpu.mapping = None;
            rpu.to_bytes().unwrap()
        };
        let denom = sequence(|s| s.coefficient_log2_denom = 33);
        assert_eq!(parse_error(&denom), ErrorKind::MalformedMedia);
        let data_type = sequence(|s| s.coefficient_data_type = 2);
        assert_eq!(parse_error(&data_type), ErrorKind::Unsupported);
        let depth = sequence(|s| s.bit_depths.as_mut().unwrap().vdr_bit_depth_minus8 = 9);
        assert_eq!(parse_error(&depth), ErrorKind::MalformedMedia);
        let mut corrupted = rpu().to_bytes().unwrap();
        corrupted[0] ^= 1;
        assert_eq!(parse_error(&corrupted), ErrorKind::MalformedMedia);
    }

    #[test]
    fn mapping_data_needs_sequence_information_and_bit_depths() {
        let mut no_info = header();
        no_info.sequence_info = None;
        let mut no_depths = header();
        no_depths.rpu_format = 0x100;
        no_depths.sequence_info.as_mut().unwrap().bit_depths = None;
        for h in [no_info, no_depths] {
            let mut w = BitWriter::new();
            write_header(&mut w, &h).unwrap();
            assert_eq!(parse_error(&finish(w)), ErrorKind::Unsupported);
            let mut rpu = rpu();
            rpu.header = h;
            assert_eq!(write_error(&rpu), ErrorKind::Unsupported);
        }
    }

    #[test]
    fn bad_mapping_syntax_is_refused_on_parse() {
        assert_eq!(
            parse_error(&finish(mapping_prefix(8))),
            ErrorKind::MalformedMedia
        );
        let piece = |write: fn(&mut BitWriter)| {
            let mut w = mapping_prefix(0);
            write(&mut w);
            parse_error(&finish(w))
        };
        // A polynomial of order 3.
        assert_eq!(
            piece(|w| {
                w.ue(0);
                w.ue(2);
            }),
            ErrorKind::MalformedMedia
        );
        // A linear-interpolation piece.
        assert_eq!(
            piece(|w| {
                w.ue(0);
                w.ue(0);
                w.flag(true);
            }),
            ErrorKind::Unsupported
        );
        // MMR of order 4.
        assert_eq!(
            piece(|w| {
                w.ue(1);
                w.u(2, 3);
            }),
            ErrorKind::MalformedMedia
        );
        assert_eq!(piece(|w| w.ue(2)), ErrorKind::MalformedMedia);
    }

    #[test]
    fn inconsistent_structures_are_refused_on_write() {
        let mut missing = rpu();
        missing.mapping = None;
        assert_eq!(write_error(&missing), ErrorKind::InvalidInput);

        let mut stray_dm = rpu();
        stray_dm.dm = Some(DmData {
            affected_dm_metadata_id: 0,
            current_dm_metadata_id: 0,
            scene_refresh_flag: 0,
            ycc_to_rgb_coef: [0; 9],
            ycc_to_rgb_offset: [0; 3],
            rgb_to_lms_coef: [0; 9],
            signal_eotf: 0,
            signal_eotf_param0: 0,
            signal_eotf_param1: 0,
            signal_eotf_param2: 0,
            signal_bit_depth: 0,
            signal_color_space: 0,
            signal_chroma_format: 0,
            signal_full_range_flag: 0,
            source_min_pq: 0,
            source_max_pq: 0,
            source_diagonal: 0,
            cmv29_blocks: Vec::new(),
            cmv40_blocks: None,
        });
        assert_eq!(write_error(&stray_dm), ErrorKind::InvalidInput);

        let mut short = rpu();
        short.trailing_bits = RawBits {
            bytes: vec![0xFF],
            bit_len: 9,
        };
        assert_eq!(write_error(&short), ErrorKind::InvalidInput);

        let mut depths_mismatch = rpu();
        depths_mismatch
            .header
            .sequence_info
            .as_mut()
            .unwrap()
            .bit_depths = None;
        assert_eq!(write_error(&depths_mismatch), ErrorKind::InvalidInput);
    }

    #[test]
    fn invalid_pieces_and_coefficients_are_refused_on_write() {
        let with_piece = |piece: MappingPiece| {
            let mut rpu = rpu();
            rpu.mapping.as_mut().unwrap().components[0].pieces = vec![piece];
            write_error(&rpu)
        };
        let one = MappingPiece::Polynomial {
            coefficients: vec![Coefficient::default()],
        };
        assert_eq!(with_piece(one), ErrorKind::InvalidInput);
        let mmr = MappingPiece::Mmr {
            order_minus1: 3,
            constant: Coefficient::default(),
            coefficients: vec![[Coefficient::default(); 7]; 4],
        };
        assert_eq!(with_piece(mmr), ErrorKind::InvalidInput);

        let mut float = rpu();
        let s = float.header.sequence_info.as_mut().unwrap();
        s.coefficient_data_type = 1;
        s.coefficient_log2_denom = 0;
        let integer_part = MappingPiece::Polynomial {
            coefficients: vec![Coefficient { int: 1, frac: 0 }; 2],
        };
        let mut signed = float.clone();
        signed.mapping.as_mut().unwrap().components[0].pieces = vec![integer_part];
        assert_eq!(write_error(&signed), ErrorKind::InvalidInput);

        let s = float.header.sequence_info.as_mut().unwrap();
        s.bit_depths.as_mut().unwrap().disable_residual_flag = false;
        let mapping = float.mapping.as_mut().unwrap();
        mapping.nlq_method_idc = Some(0);
        mapping.nlq = Some(
            [NlqParams {
                vdr_in_max: UnsignedCoefficient { int: 1, frac: 0 },
                ..NlqParams::default()
            }; 3],
        );
        assert_eq!(write_error(&float), ErrorKind::InvalidInput);
    }
}
