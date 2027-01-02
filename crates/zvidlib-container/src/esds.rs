//! The MP4 `esds` box of an AAC track (ISO/IEC 14496-14 5.6), which the AAC
//! encoders and the browser's `WebCodecs` AAC path both write around the
//! track's `AudioSpecificConfig`.

/// Writes an MPEG-4 descriptor length, big-endian base-128 with the
/// continuation bit set on every byte but the last, as `esds` and its nested
/// descriptors require.
fn write_descriptor_length(out: &mut Vec<u8>, length: u32) {
    let mut chunks = [0_u8; 4];
    let mut remaining = length;
    let mut count = 0;
    loop {
        chunks[count] = (remaining & 0x7f) as u8;
        remaining >>= 7;
        count += 1;
        if remaining == 0 || count == chunks.len() {
            break;
        }
    }
    for (position, index) in (0..count).rev().enumerate() {
        let mut byte = chunks[index];
        if position != count - 1 {
            byte |= 0x80;
        }
        out.push(byte);
    }
}

fn write_descriptor(out: &mut Vec<u8>, tag: u8, content: &[u8]) {
    out.push(tag);
    write_descriptor_length(out, u32::try_from(content.len()).unwrap_or(u32::MAX));
    out.extend_from_slice(content);
}

/// Builds the complete `esds` MP4 box declaring an AAC track: an
/// `ES_Descriptor` wrapping a `DecoderConfigDescriptor` (object type `0x40`,
/// MPEG-4 audio stream type) whose `DecoderSpecificInfo` is
/// `audio_specific_config` verbatim, followed by the file-format
/// `SLConfigDescriptor`.
#[doc(hidden)]
#[must_use]
pub fn esds_box(audio_specific_config: &[u8]) -> Vec<u8> {
    let mut decoder_specific_info = Vec::new();
    write_descriptor(&mut decoder_specific_info, 0x05, audio_specific_config);

    let mut decoder_config_descriptor = vec![
        0x40, // objectTypeIndication: MPEG-4 Audio
        0x15, // streamType (5, audio) << 2 | upStream (0) << 1 | reserved (1)
        0, 0, 0, // bufferSizeDB
        0, 0, 0, 0, // maxBitrate
        0, 0, 0, 0, // avgBitrate
    ];
    decoder_config_descriptor.extend_from_slice(&decoder_specific_info);

    let mut es_descriptor = vec![0, 0]; // ES_ID
    es_descriptor.push(0); // no stream dependence, no URL, no OCR stream
    write_descriptor(&mut es_descriptor, 0x04, &decoder_config_descriptor);
    write_descriptor(&mut es_descriptor, 0x06, &[0x02]); // SLConfigDescriptor, MP4 predefined

    let mut payload = vec![0, 0, 0, 0]; // FullBox version/flags
    write_descriptor(&mut payload, 0x03, &es_descriptor);

    let mut output = u32::try_from(payload.len() + 8)
        .unwrap_or(u32::MAX)
        .to_be_bytes()
        .to_vec();
    output.extend_from_slice(b"esds");
    output.extend_from_slice(&payload);
    output
}

/// Builds the complete `esds` MP4 box declaring an MPEG audio (MP3) track:
/// object type `0x6B` for MPEG-1 audio, at 32, 44.1 or 48 kHz, or `0x69` for
/// MPEG-2 audio at the lower rates, with no `DecoderSpecificInfo`, since
/// every frame header describes the stream (ISO/IEC 14496-3 1.6.2.1 and
/// ISO/IEC 14496-1 Table 5).
#[doc(hidden)]
#[must_use]
pub fn mpeg_audio_esds_box(mpeg1: bool) -> Vec<u8> {
    let decoder_config_descriptor = [
        if mpeg1 { 0x6b } else { 0x69 }, // objectTypeIndication
        0x15,                             // audio stream, as for AAC
        0,
        0,
        0, // bufferSizeDB
        0,
        0,
        0,
        0, // maxBitrate
        0,
        0,
        0,
        0, // avgBitrate
    ];
    let mut es_descriptor = vec![0, 0, 0];
    write_descriptor(&mut es_descriptor, 0x04, &decoder_config_descriptor);
    write_descriptor(&mut es_descriptor, 0x06, &[0x02]);
    let mut payload = vec![0, 0, 0, 0];
    write_descriptor(&mut payload, 0x03, &es_descriptor);
    let mut output = u32::try_from(payload.len() + 8)
        .unwrap_or(u32::MAX)
        .to_be_bytes()
        .to_vec();
    output.extend_from_slice(b"esds");
    output.extend_from_slice(&payload);
    output
}

/// The objectTypeIndication of an `esds` box that [`esds_box`] or
/// [`mpeg_audio_esds_box`] could have written: `None` for any other shape.
pub(crate) fn esds_object_type_indication(esds: &[u8]) -> Option<u8> {
    // size, type, version/flags, ES_Descriptor tag and one-byte length,
    // ES_ID and flags, DecoderConfigDescriptor tag and length.
    if esds.get(4..8) != Some(b"esds") || esds.get(12) != Some(&0x03) {
        return None;
    }
    let es = esds.get(14..)?;
    if es.get(3) != Some(&0x04) {
        return None;
    }
    es.get(5).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn esds_box_round_trips_descriptor_lengths() {
        let esds = esds_box(&[0x11, 0x90]);
        assert_eq!(&esds[4..8], b"esds");
        let declared_len = u32::from_be_bytes(esds[0..4].try_into().unwrap()) as usize;
        assert_eq!(declared_len, esds.len());
        // ES_Descriptor tag directly follows the 4-byte FullBox version/flags.
        assert_eq!(esds[12], 0x03);
        // The AudioSpecificConfig is the box's last descriptor content before
        // the three-byte SLConfigDescriptor.
        assert_eq!(&esds[esds.len() - 5..esds.len() - 3], &[0x11, 0x90]);
    }

    #[test]
    fn write_descriptor_length_uses_continuation_bits_for_large_lengths() {
        let mut out = Vec::new();
        write_descriptor_length(&mut out, 0x1234);
        // 0x1234 = 4660 = 36 * 128 + 52 -> base-128 groups [0x24, 0x34], with
        // the continuation bit set on every byte but the last.
        assert_eq!(out, vec![0xa4, 0x34]);
    }

    #[test]
    fn write_descriptor_length_handles_a_single_byte_length() {
        let mut out = Vec::new();
        write_descriptor_length(&mut out, 0x2a);
        assert_eq!(out, vec![0x2a]);
    }
}
