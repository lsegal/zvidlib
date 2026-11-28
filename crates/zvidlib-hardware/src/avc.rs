//! Rewriting MP4's length-prefixed H.264 access units as the Annex B byte stream NVDEC's parser
//! and the Media Foundation H.264 decoder take, with the `avcC` parameter sets ahead of every
//! random-access sample so a decode can start at any of them.

use crate::{AvcConfigurationRecord, EncodedVideoSample, Error, ErrorKind, Result};

const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// `record`'s sequence and picture parameter sets, each behind a start code.
pub fn annex_b_parameter_sets(record: &AvcConfigurationRecord) -> Vec<u8> {
    let mut output = Vec::new();
    for unit in record
        .sequence_parameter_sets
        .iter()
        .chain(&record.picture_parameter_sets)
    {
        output.extend_from_slice(&START_CODE);
        output.extend_from_slice(unit);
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
    let units = split_length_prefixed(&sample.data, nal_length_size)?;
    let estimated = sample
        .data
        .len()
        .checked_add(if sample.random_access {
            parameter_sets.len()
        } else {
            0
        })
        .and_then(|size| size.checked_add(units.len() * START_CODE.len()))
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "H.264 access unit size overflows"))?;
    if estimated as u64 > max_allocation_bytes {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "H.264 access unit exceeds the allocation limit",
        ));
    }
    let mut output = Vec::with_capacity(estimated);
    if sample.random_access {
        output.extend_from_slice(parameter_sets);
    }
    for unit in units {
        output.extend_from_slice(&START_CODE);
        output.extend_from_slice(unit);
    }
    Ok(output)
}

fn split_length_prefixed(data: &[u8], nal_length_size: usize) -> Result<Vec<&[u8]>> {
    if !matches!(nal_length_size, 1 | 2 | 4) {
        return Err(malformed("H.264 NAL length size must be 1, 2 or 4 bytes"));
    }
    let mut units = Vec::new();
    let mut rest = data;
    while !rest.is_empty() {
        if rest.len() < nal_length_size {
            return Err(malformed("H.264 NAL length prefix is truncated"));
        }
        let (prefix, tail) = rest.split_at(nal_length_size);
        let length = prefix
            .iter()
            .fold(0usize, |length, &byte| (length << 8) | usize::from(byte));
        if length == 0 || length > tail.len() {
            return Err(malformed("H.264 NAL unit length is out of range"));
        }
        let (unit, tail) = tail.split_at(length);
        units.push(unit);
        rest = tail;
    }
    if units.is_empty() {
        return Err(malformed("H.264 access unit is empty"));
    }
    Ok(units)
}

fn malformed(message: &str) -> Error {
    Error::new(
        ErrorKind::MalformedMedia,
        format!("invalid H.264 access unit: {message}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrameIndex;

    fn sample(data: &[u8], random_access: bool) -> EncodedVideoSample {
        EncodedVideoSample {
            presentation_index: FrameIndex(0),
            random_access,
            data: data.to_vec(),
        }
    }

    #[test]
    fn prefixes_parameter_sets_to_random_access_samples_only() {
        let parameter_sets = [0, 0, 0, 1, 0x67, 0xaa, 0, 0, 0, 1, 0x68, 0xbb];
        let data = [0, 0, 0, 2, 0x65, 0x01, 0, 0, 0, 1, 0x06];
        assert_eq!(
            annex_b_sample(&sample(&data, true), 4, &parameter_sets, u64::MAX).unwrap(),
            [
                0, 0, 0, 1, 0x67, 0xaa, 0, 0, 0, 1, 0x68, 0xbb, 0, 0, 0, 1, 0x65, 0x01, 0, 0, 0, 1,
                0x06
            ]
        );
        assert_eq!(
            annex_b_sample(&sample(&[1, 0x41], false), 1, &parameter_sets, u64::MAX).unwrap(),
            [0, 0, 0, 1, 0x41]
        );
        assert_eq!(
            annex_b_sample(&sample(&[0, 1, 0x41], false), 2, &parameter_sets, u64::MAX).unwrap(),
            [0, 0, 0, 1, 0x41]
        );
    }

    #[test]
    fn rejects_malformed_and_oversized_samples() {
        for (data, size) in [
            (&[][..], 4),
            (&[0, 0, 0][..], 4),
            (&[0, 0, 0, 5, 0x65][..], 4),
            (&[0, 0, 0, 0][..], 4),
            (&[0, 0, 1, 0x65][..], 3),
        ] {
            let error = annex_b_sample(&sample(data, false), size, &[], u64::MAX).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::MalformedMedia, "{data:?}");
        }
        let error = annex_b_sample(&sample(&[0, 0, 0, 1, 0x65], true), 4, &[0; 16], 8).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit);
    }
}
