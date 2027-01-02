//! How HEVC and AV1 streams carry an RPU: HEVC NAL unit type 62
//! (`UNSPEC62`) and the AV1 ITU-T T.35 metadata OBU with Dolby's EMDF
//! wrapper.

use super::bits::{BitReader, BitWriter, malformed};
use super::rpu::Rpu;
use crate::Result;
use zvidlib_hevc_syntax::encoder::nal::escape_rbsp;
use zvidlib_hevc_syntax::nal::strip_emulation_prevention;

/// The HEVC NAL unit type that carries an RPU.
pub const HEVC_RPU_NAL_TYPE: u8 = 62;
/// The byte before the RPU in an HEVC NAL unit's payload.
const RPU_NAL_PREFIX: u8 = 0x19;
/// The AV1 metadata type of ITU-T T.35 payloads.
const AV1_METADATA_TYPE_ITUT_T35: u8 = 4;
/// `itu_t_t35_country_code` (United States), `itu_t_t35_terminal_provider_code`
/// (Dolby) and the provider-oriented code of a Dolby Vision RPU.
const T35_DOLBY_HEADER: [u8; 7] = [0xB5, 0x00, 0x3B, 0x00, 0x00, 0x08, 0x00];
/// `emdf_payload_id` of a Dolby Vision RPU.
const EMDF_RPU_PAYLOAD_ID: u32 = 256;
/// The most bits an EMDF variable-length field may take before zvidlib
/// treats it as malformed.
const MAX_VARIABLE_BITS_GROUPS: u32 = 4;

impl Rpu {
    /// Parses the RPU an HEVC NAL unit of type 62 carries: `nal` is the
    /// whole coded unit, two-byte header and emulation-prevention bytes
    /// included, as it appears after a start code or length prefix.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::MalformedMedia`](crate::ErrorKind::MalformedMedia) when
    /// `nal` is not a type 62 unit or its RPU is malformed.
    pub fn from_hevc_nal(nal: &[u8]) -> Result<Self> {
        if nal.len() < 2 || (nal[0] >> 1) & 0x3F != HEVC_RPU_NAL_TYPE {
            return Err(malformed("not an HEVC NAL unit of type 62"));
        }
        let payload = strip_emulation_prevention(&nal[2..]);
        let mut end = payload.len();
        while end > 0 && payload[end - 1] == 0 {
            end -= 1;
        }
        if end < 2 || payload[0] != RPU_NAL_PREFIX || payload[end - 1] != 0x80 {
            return Err(malformed("HEVC NAL unit does not frame an RPU"));
        }
        Self::parse(&payload[1..end - 1])
    }

    /// Writes the RPU as a coded HEVC NAL unit of type 62, header and
    /// emulation-prevention bytes included, ready for a start code or
    /// length prefix.
    ///
    /// # Errors
    ///
    /// As [`Rpu::to_bytes`].
    pub fn to_hevc_nal(&self) -> Result<Vec<u8>> {
        let rpu = self.to_bytes()?;
        let mut payload = Vec::with_capacity(rpu.len() + 2);
        payload.push(RPU_NAL_PREFIX);
        payload.extend_from_slice(&rpu);
        payload.push(0x80);
        let mut nal = vec![HEVC_RPU_NAL_TYPE << 1, 0x01];
        nal.extend(escape_rbsp(&payload));
        Ok(nal)
    }

    /// Parses the RPU an AV1 ITU-T T.35 metadata payload carries: `t35` is
    /// the metadata OBU's payload after `metadata_type`, from
    /// `itu_t_t35_country_code` on. The OBU's trailing bits may be
    /// included or not.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::MalformedMedia`](crate::ErrorKind::MalformedMedia) when
    /// the payload is not a Dolby Vision RPU or its RPU is malformed.
    pub fn from_av1_t35(t35: &[u8]) -> Result<Self> {
        if !t35.starts_with(&T35_DOLBY_HEADER) {
            return Err(malformed("T.35 payload is not a Dolby Vision RPU"));
        }
        let emdf = &t35[T35_DOLBY_HEADER.len()..];
        let mut r = BitReader::new(emdf, emdf.len() * 8);
        let emdf_version = r.u(2)?;
        let key_id = r.u(3)?;
        let mut payload_id = r.u(5)?;
        if payload_id == 0x1F {
            payload_id += variable_bits(&mut r, 5)?;
        }
        if emdf_version != 0 || key_id != 6 || payload_id != EMDF_RPU_PAYLOAD_ID {
            return Err(malformed("EMDF container does not hold an RPU"));
        }
        // emdf_payload_config()
        let smploffste = r.flag()?;
        if smploffste {
            r.u(11)?;
            r.flag()?;
        }
        if r.flag()? {
            variable_bits(&mut r, 11)?; // duration
        }
        if r.flag()? {
            variable_bits(&mut r, 2)?; // groupid
        }
        if r.flag()? {
            r.u(8)?; // codecdata
        }
        let discard_unknown_payload = r.flag()?;
        if !discard_unknown_payload {
            let payload_frame_aligned = if smploffste { false } else { r.flag()? };
            if payload_frame_aligned {
                r.u(2)?; // create_duplicate, remove_duplicate
            }
            if smploffste || payload_frame_aligned {
                r.u(7)?; // priority, proc_allowed
            }
        }
        let size = variable_bits(&mut r, 8)? as usize;
        if size > r.remaining() / 8 {
            return Err(malformed("EMDF payload is longer than the T.35 payload"));
        }
        let payload = r.bits_to_bytes(size * 8)?;
        // The EMDF payload carries the RPU and, in the streams seen so far,
        // the `0x80` byte an HEVC RPU NAL unit ends with.
        if payload.len() > 5 && payload[payload.len() - 1] == 0x80 {
            if let Ok(rpu) = Self::parse(&payload[..payload.len() - 1]) {
                return Ok(rpu);
            }
        }
        Self::parse(&payload)
    }

    /// Writes the RPU as an AV1 ITU-T T.35 metadata payload, from
    /// `itu_t_t35_country_code` on, without the OBU's trailing bits.
    ///
    /// # Errors
    ///
    /// As [`Rpu::to_bytes`].
    pub fn to_av1_t35(&self) -> Result<Vec<u8>> {
        let mut payload = self.to_bytes()?;
        payload.push(0x80);
        let mut w = BitWriter::new();
        w.u(2, 0); // emdf_version
        w.u(3, 6); // key_id
        w.u(5, 0x1F);
        write_variable_bits(&mut w, 5, EMDF_RPU_PAYLOAD_ID - 0x1F);
        w.u(4, 0); // smploffste, duratione, groupide, codecdatae
        w.flag(true); // discard_unknown_payload
        write_variable_bits(&mut w, 8, payload.len() as u32);
        w.bytes_bits(&payload, payload.len() * 8);
        w.u(5, 0); // emdf_payload_id: end of payloads
        w.u(2, 1); // protection_length_primary: 8 bits
        w.u(2, 0); // protection_length_secondary
        w.u(8, 0); // protection_bits_primary
        w.align_with(true);
        let mut t35 = T35_DOLBY_HEADER.to_vec();
        t35.extend(w.into_bytes());
        Ok(t35)
    }

    /// Writes the RPU as a whole AV1 metadata OBU, with a size field and
    /// its trailing bits.
    ///
    /// # Errors
    ///
    /// As [`Rpu::to_bytes`].
    pub fn to_av1_metadata_obu(&self) -> Result<Vec<u8>> {
        let mut payload = vec![AV1_METADATA_TYPE_ITUT_T35];
        payload.extend(self.to_av1_t35()?);
        payload.push(0x80);
        // obu_type 5 (OBU_METADATA) with obu_has_size_field.
        let mut obu = vec![(5 << 3) | 0x02];
        let mut size = payload.len();
        loop {
            let byte = (size & 0x7F) as u8;
            size >>= 7;
            if size == 0 {
                obu.push(byte);
                break;
            }
            obu.push(byte | 0x80);
        }
        obu.extend(payload);
        Ok(obu)
    }
}

/// EMDF `variable_bits(n)`.
fn variable_bits(r: &mut BitReader<'_>, n: u32) -> Result<u32> {
    let mut value = 0u64;
    for _ in 0..MAX_VARIABLE_BITS_GROUPS {
        value += u64::from(r.u(n)?);
        if !r.flag()? {
            return u32::try_from(value).map_err(|_| malformed("EMDF value is too large"));
        }
        value = (value + 1) << n;
    }
    Err(malformed("EMDF value is too large"))
}

fn write_variable_bits(w: &mut BitWriter, n: u32, value: u32) {
    // Split `value` into groups from the last one back: each earlier group
    // holds one less than what the later ones shift out.
    let mut groups = Vec::new();
    let mut v = u64::from(value);
    loop {
        groups.push((v & ((1 << n) - 1)) as u32);
        v >>= n;
        if v == 0 {
            break;
        }
        v -= 1;
    }
    for (i, group) in groups.iter().rev().enumerate() {
        w.u(n, *group);
        w.flag(i + 1 < groups.len());
    }
}

/// The RPU of one HEVC access unit stored as length-prefixed NAL units, as
/// an MP4 or Matroska sample carries it, or `None` when it has no type 62
/// unit.
///
/// # Errors
///
/// [`ErrorKind::MalformedMedia`](crate::ErrorKind::MalformedMedia) when the
/// sample's framing or its RPU is malformed.
pub fn hevc_sample_rpu(sample: &[u8], nal_length_size: usize) -> Result<Option<Rpu>> {
    scan_hevc_sample_rpu(sample, nal_length_size, None)
}

fn scan_hevc_sample_rpu(
    sample: &[u8],
    nal_length_size: usize,
    mut output: Option<&mut Vec<u8>>,
) -> Result<Option<Rpu>> {
    if !matches!(nal_length_size, 1 | 2 | 4) {
        return Err(malformed("NAL length size must be 1, 2 or 4"));
    }
    let mut pos = 0;
    while pos < sample.len() {
        let start = pos;
        let prefix = sample
            .get(pos..pos + nal_length_size)
            .ok_or_else(|| malformed("sample ends inside a NAL length"))?;
        let len = prefix
            .iter()
            .fold(0usize, |acc, b| (acc << 8) | *b as usize);
        pos += nal_length_size;
        let nal = sample
            .get(pos..pos.saturating_add(len))
            .ok_or_else(|| malformed("sample ends inside a NAL unit"))?;
        pos += len;
        if nal
            .first()
            .is_some_and(|b| (b >> 1) & 0x3F == HEVC_RPU_NAL_TYPE)
        {
            if output.is_none() {
                return Rpu::from_hevc_nal(nal).map(Some);
            }
            continue;
        }
        // nuh_layer_id spans the low bit of the first byte and the high
        // five of the second. Only layer zero belongs to the base stream.
        if output.is_some() && nal.len() >= 2 && (nal[0] & 1 != 0 || nal[1] >> 3 != 0) {
            continue;
        }
        if let Some(bytes) = &mut output {
            bytes.extend_from_slice(&sample[start..pos]);
        }
    }
    Ok(None)
}

/// The RPU of one HEVC access unit in an Annex B byte stream, or `None`
/// when it has no type 62 unit.
///
/// # Errors
///
/// [`ErrorKind::MalformedMedia`](crate::ErrorKind::MalformedMedia) when the
/// RPU is malformed.
pub fn hevc_annex_b_rpu(access_unit: &[u8]) -> Result<Option<Rpu>> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= access_unit.len() {
        if access_unit[i..i + 3] == [0, 0, 1] {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    for (k, &start) in starts.iter().enumerate() {
        let end = starts.get(k + 1).map_or(access_unit.len(), |next| next - 3);
        let nal = &access_unit[start..end.max(start)];
        if nal
            .first()
            .is_some_and(|b| (b >> 1) & 0x3F == HEVC_RPU_NAL_TYPE)
        {
            return Rpu::from_hevc_nal(nal).map(Some);
        }
    }
    Ok(None)
}

/// The RPU of one AV1 temporal unit (or MP4 sample) in the low-overhead
/// format, or `None` when it has no Dolby Vision T.35 metadata OBU.
///
/// # Errors
///
/// [`ErrorKind::MalformedMedia`](crate::ErrorKind::MalformedMedia) when the
/// OBU framing or the RPU is malformed.
pub fn av1_temporal_unit_rpu(temporal_unit: &[u8]) -> Result<Option<Rpu>> {
    scan_av1_temporal_unit_rpu(temporal_unit, None)
}

fn scan_av1_temporal_unit_rpu(
    temporal_unit: &[u8],
    mut output: Option<&mut Vec<u8>>,
) -> Result<Option<Rpu>> {
    let mut pos = 0;
    while pos < temporal_unit.len() {
        let start = pos;
        let header = temporal_unit[pos];
        let obu_type = (header >> 3) & 0x0F;
        let has_extension = header & 0x04 != 0;
        let has_size = header & 0x02 != 0;
        pos += 1 + usize::from(has_extension);
        let size = if has_size {
            let (size, used) = leb128(temporal_unit.get(pos..).unwrap_or_default())?;
            pos += used;
            size
        } else {
            temporal_unit.len().saturating_sub(pos)
        };
        let payload = temporal_unit
            .get(pos..pos.saturating_add(size))
            .ok_or_else(|| malformed("temporal unit ends inside an OBU"))?;
        pos += size;
        if obu_type == 5 {
            let (metadata_type, used) = leb128(payload)?;
            if metadata_type == usize::from(AV1_METADATA_TYPE_ITUT_T35)
                && payload[used..].starts_with(&T35_DOLBY_HEADER)
            {
                if output.is_none() {
                    return Rpu::from_av1_t35(&payload[used..]).map(Some);
                }
                continue;
            }
        }
        if let Some(bytes) = &mut output {
            bytes.extend_from_slice(&temporal_unit[start..pos]);
        }
    }
    Ok(None)
}

/// Copy a container sample without HEVC RPU and enhancement NALs or
/// Dolby T.35 metadata OBUs. This does not convert profile 5 colors.
pub fn base_layer_sample(track: &crate::Track, sample: &[u8]) -> Result<Vec<u8>> {
    let mut data = Vec::with_capacity(sample.len());
    match track.codec {
        crate::Codec::Hevc => {
            let size = track
                .decoder_config
                .get(29)
                .ok_or_else(|| malformed("missing hvcC NAL length size"))?;
            scan_hevc_sample_rpu(sample, usize::from(size & 3) + 1, Some(&mut data))?;
        }
        crate::Codec::Av1 => {
            scan_av1_temporal_unit_rpu(sample, Some(&mut data))?;
        }
        _ => return Err(malformed("expected HEVC or AV1")),
    }
    Ok(data)
}

fn leb128(bytes: &[u8]) -> Result<(usize, usize)> {
    let mut value = 0u64;
    for (i, byte) in bytes.iter().take(8).enumerate() {
        value |= u64::from(byte & 0x7F) << (7 * i);
        if byte & 0x80 == 0 {
            let value = usize::try_from(value).map_err(|_| malformed("OBU size is too large"))?;
            return Ok((value, i + 1));
        }
    }
    Err(malformed("OBU size is truncated"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variable_bits_round_trip() {
        for (n, value) in [
            (5, 0u32),
            (5, 31),
            (5, 32),
            (5, 225),
            (8, 160),
            (8, 300),
            (8, 70_000),
        ] {
            let mut w = BitWriter::new();
            write_variable_bits(&mut w, n, value);
            let bits = w.bit_len();
            let bytes = w.into_bytes();
            let mut r = BitReader::new(&bytes, bits);
            assert_eq!(variable_bits(&mut r, n).unwrap(), value, "n {n}");
            assert_eq!(r.remaining(), 0);
        }
    }

    #[test]
    fn emdf_payload_id_256_uses_the_coded_extension() {
        // 31 + variable_bits(5) = 256 is coded as 00110 1 00001 0.
        let mut w = BitWriter::new();
        write_variable_bits(&mut w, 5, 225);
        assert_eq!(w.into_bytes(), [0b0011_0100, 0b0010_0000]);
    }
}
