//! Rewriting MP4's length-prefixed HEVC access units as the Annex B byte stream NVDEC's parser
//! and the Media Foundation HEVC decoder take, with the `hvcC` parameter sets ahead of every
//! random-access sample so a decode can start at any of them.

use crate::engine::hvcc::{HvccRecord, split_length_prefixed};
use crate::engine::nal::NalUnit;
use crate::{EncodedVideoSample, Error, ErrorKind, Result};

/// `record`'s parameter-set NAL units, each behind a start code.
pub fn annex_b_parameter_sets(record: &HvccRecord) -> Vec<u8> {
    let mut output = Vec::new();
    for unit in &record.nal_units {
        append_annex_b_unit(&mut output, unit);
    }
    output
}

/// `sample`'s NAL units, each behind a start code, preceded by `parameter_sets` when the sample
/// is a random-access point.
pub fn annex_b_sample(
    sample: &EncodedVideoSample,
    nal_length_size: usize,
    parameter_sets: &[u8],
    max_allocation_bytes: u64,
) -> Result<Vec<u8>> {
    let units = split_length_prefixed(&sample.data, nal_length_size).map_err(|error| {
        Error::new(
            ErrorKind::MalformedMedia,
            format!("invalid HEVC access unit: {error}"),
        )
    })?;
    let estimated = sample
        .data
        .len()
        .checked_add(if sample.random_access {
            parameter_sets.len()
        } else {
            0
        })
        .and_then(|size| size.checked_add(units.len() * 4))
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "HEVC access unit size overflows"))?;
    if estimated as u64 > max_allocation_bytes {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "HEVC access unit exceeds the allocation limit",
        ));
    }
    let mut output = Vec::with_capacity(estimated);
    if sample.random_access {
        output.extend_from_slice(parameter_sets);
    }
    for unit in &units {
        append_annex_b_unit(&mut output, unit);
    }
    Ok(output)
}

fn append_annex_b_unit(output: &mut Vec<u8>, unit: &NalUnit) {
    output.extend_from_slice(&[0, 0, 0, 1]);
    output.push((unit.header.nal_unit_type << 1) | (unit.header.nuh_layer_id >> 5));
    output.push(((unit.header.nuh_layer_id & 0x1f) << 3) | (unit.header.temporal_id + 1));
    output.extend_from_slice(&unit.escaped);
}
