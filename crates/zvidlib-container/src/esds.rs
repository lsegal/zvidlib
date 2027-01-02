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
        0x15,                            // audio stream, as for AAC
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

/// Which AAC profile an encoder produces.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[doc(hidden)]
pub enum AacProfile {
    /// AAC-LC.
    LowComplexity,
    /// HE-AAC v1: AAC-LC plus spectral band replication.
    HighEfficiency,
    /// HE-AAC v2: HE-AAC v1 over a mono core plus parametric stereo.
    HighEfficiencyV2,
}

impl AacProfile {
    /// The profile `profile` names, or `None` when it is not an AAC one.
    #[must_use]
    pub const fn from_codec_profile(profile: zvidlib_core::CodecProfile) -> Option<Self> {
        use zvidlib_core::CodecProfile;
        match profile {
            CodecProfile::AacLowComplexity => Some(Self::LowComplexity),
            CodecProfile::AacHighEfficiency => Some(Self::HighEfficiency),
            CodecProfile::AacHighEfficiencyV2 => Some(Self::HighEfficiencyV2),
            _ => None,
        }
    }

    /// The PCM frames, at the output sample rate, each access unit decodes
    /// to: 1024 for AAC-LC, and twice that for HE-AAC, whose 1024-sample core
    /// runs at half the output rate.
    #[must_use]
    pub const fn frame_length(self) -> u32 {
        match self {
            Self::LowComplexity => 1024,
            Self::HighEfficiency | Self::HighEfficiencyV2 => 2048,
        }
    }

    /// Whether this is HE-AAC v1 or v2, which carry SBR.
    #[must_use]
    pub const fn is_high_efficiency(self) -> bool {
        !matches!(self, Self::LowComplexity)
    }

    /// The `WebCodecs` / RFC 6381 codec string: `mp4a.40.` and the audio
    /// object type the stream is identified by.
    #[must_use]
    pub const fn codec_string(self) -> &'static str {
        match self {
            Self::LowComplexity => "mp4a.40.2",
            Self::HighEfficiency => "mp4a.40.5",
            Self::HighEfficiencyV2 => "mp4a.40.29",
        }
    }

    /// The profile's name in messages.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::LowComplexity => "AAC-LC",
            Self::HighEfficiency => "HE-AAC",
            Self::HighEfficiencyV2 => "HE-AAC v2",
        }
    }
}

/// The MPEG-4 Audio `samplingFrequencyIndex` for one of the fixed rates the
/// `AudioSpecificConfig` short form can name; `None` for anything else,
/// including the "escape" rates that need the long form this crate does not
/// build.
#[doc(hidden)]
#[must_use]
pub fn sampling_frequency_index(sample_rate: u32) -> Option<u8> {
    match sample_rate {
        96_000 => Some(0),
        88_200 => Some(1),
        64_000 => Some(2),
        48_000 => Some(3),
        44_100 => Some(4),
        32_000 => Some(5),
        24_000 => Some(6),
        22_050 => Some(7),
        16_000 => Some(8),
        12_000 => Some(9),
        11_025 => Some(10),
        8_000 => Some(11),
        7_350 => Some(12),
        _ => None,
    }
}

/// The AAC-LC core's sample rate under HE-AAC at output rate `sample_rate`:
/// half of it, for the output rates from 16 to 48 kHz whose half is itself an
/// MPEG-4 audio sampling rate.
#[doc(hidden)]
#[must_use]
pub fn high_efficiency_core_rate(sample_rate: u32) -> Option<u32> {
    matches!(
        sample_rate,
        16_000 | 22_050 | 24_000 | 32_000 | 44_100 | 48_000
    )
    .then_some(sample_rate / 2)
}

/// Builds the `AudioSpecificConfig` (ISO/IEC 14496-3 1.6.2.1) for `profile` at
/// output rate `sample_rate` with `channels` input channels.
///
/// AAC-LC is 2 bytes: `audioObjectType(5)=2`, `samplingFrequencyIndex(4)`,
/// `channelConfiguration(4)`, then `frameLengthFlag`, `dependsOnCoreCoder`,
/// and `extensionFlag` all zero (1024-sample frames, no dependency, no
/// extension).
///
/// HE-AAC signals SBR (and PS) explicitly and hierarchically, so a decoder
/// that does not look inside the access units still learns the output format:
/// `audioObjectType` 5 (or 29 for v2), the core's `samplingFrequencyIndex`
/// and `channelConfiguration` (1 for v2, whose core is mono), the output
/// rate's `extensionSamplingFrequencyIndex`, then the core's
/// `audioObjectType` 2 and its `GASpecificConfig`: 25 bits, zero-padded to 4
/// bytes.
///
/// `None` when `sample_rate` or `channels` is not one the profile can
/// signal: a rate outside the fixed MPEG-4 table (or, for HE-AAC, outside 16
/// to 48 kHz), or anything but one to six channels (exactly two for v2).
#[doc(hidden)]
#[must_use]
pub fn audio_specific_config(
    profile: AacProfile,
    sample_rate: u32,
    channels: u16,
) -> Option<Vec<u8>> {
    if !(1..=6).contains(&channels) || (profile == AacProfile::HighEfficiencyV2 && channels != 2) {
        return None;
    }
    const AAC_LC: u32 = 2;
    const SBR: u32 = 5;
    const PS: u32 = 29;
    let output_index = u32::from(sampling_frequency_index(sample_rate)?);
    // Channel configurations 1 through 6 are exactly 1 through 6 channels.
    let channel_configuration = u32::from(channels);
    let mut bits = 0_u32;
    let mut length = 0_u32;
    let mut write = |value: u32, width: u32| {
        bits = (bits << width) | value;
        length += width;
    };
    match profile {
        AacProfile::LowComplexity => {
            write(AAC_LC, 5);
            write(output_index, 4);
            write(channel_configuration, 4);
            write(0, 3);
        }
        AacProfile::HighEfficiency | AacProfile::HighEfficiencyV2 => {
            let core_index = u32::from(sampling_frequency_index(high_efficiency_core_rate(
                sample_rate,
            )?)?);
            let (object_type, core_channels) = if profile == AacProfile::HighEfficiencyV2 {
                (PS, 1)
            } else {
                (SBR, channel_configuration)
            };
            write(object_type, 5);
            write(core_index, 4);
            write(core_channels, 4);
            write(output_index, 4);
            write(AAC_LC, 5);
            write(0, 3);
        }
    }
    let bytes = length.div_ceil(8);
    let aligned = bits << (bytes * 8 - length);
    Some(aligned.to_be_bytes()[(4 - bytes as usize)..].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aac_config::AudioSpecificConfig;

    #[test]
    fn audio_specific_config_encodes_aac_lc() {
        // audioObjectType=2, samplingFrequencyIndex=3 (48000), channelConfiguration=2:
        // 00010 0011 0010 000 -> 0x11, 0x90.
        assert_eq!(
            audio_specific_config(AacProfile::LowComplexity, 48_000, 2).unwrap(),
            [0x11, 0x90]
        );
        // samplingFrequencyIndex=4 (44100), channelConfiguration=1 -> 0x12, 0x08.
        assert_eq!(
            audio_specific_config(AacProfile::LowComplexity, 44_100, 1).unwrap(),
            [0x12, 0x08]
        );
    }

    /// Issue #1000: HE-AAC names SBR (5) or PS (29) first, then the core's
    /// rate and channels, the doubled output rate, and the AAC-LC core.
    #[test]
    fn audio_specific_config_signals_he_aac_hierarchically() {
        // 00101 0110 (24 kHz core) 0010 (stereo) 0011 (48 kHz) 00010 000.
        assert_eq!(
            audio_specific_config(AacProfile::HighEfficiency, 48_000, 2).unwrap(),
            [0x2b, 0x11, 0x88, 0x00]
        );
        // 11101 0110 0001 (mono core) 0011 00010 000.
        assert_eq!(
            audio_specific_config(AacProfile::HighEfficiencyV2, 48_000, 2).unwrap(),
            [0xeb, 0x09, 0x88, 0x00]
        );
        // 00101 0111 (22.05 kHz core) 0001 0100 (44.1 kHz) 00010 000.
        assert_eq!(
            audio_specific_config(AacProfile::HighEfficiency, 44_100, 1).unwrap(),
            [0x2b, 0x8a, 0x08, 0x00]
        );
    }

    /// What zvidlib's own demuxer makes of each HE-AAC configuration: the
    /// output rate, and stereo from v2's mono core.
    #[test]
    fn he_aac_configurations_resolve_to_the_output_format() {
        for (profile, sample_rate, channels, object_type) in [
            (AacProfile::HighEfficiency, 48_000, 2, 5),
            (AacProfile::HighEfficiency, 44_100, 1, 5),
            (AacProfile::HighEfficiency, 16_000, 2, 5),
            (AacProfile::HighEfficiencyV2, 48_000, 2, 29),
            (AacProfile::HighEfficiencyV2, 32_000, 2, 29),
        ] {
            let asc = audio_specific_config(profile, sample_rate, channels).unwrap();
            let parsed = AudioSpecificConfig::parse(&asc).unwrap();
            assert_eq!(parsed.core_sample_rate * 2, sample_rate, "{profile:?}");
            let track = parsed.resolve(&asc, sample_rate, channels).unwrap();
            assert_eq!(track.sample_rate, sample_rate, "{profile:?}");
            assert_eq!(track.channels, channels, "{profile:?}");
            assert_eq!(track.audio_object_type, object_type, "{profile:?}");
        }
    }

    #[test]
    fn audio_specific_config_refuses_what_a_profile_cannot_signal() {
        for (profile, sample_rate, channels) in [
            (AacProfile::HighEfficiencyV2, 48_000, 1),
            (AacProfile::HighEfficiencyV2, 48_000, 6),
            (AacProfile::HighEfficiency, 96_000, 2),
            (AacProfile::HighEfficiency, 8_000, 1),
            (AacProfile::LowComplexity, 44_101, 2),
            (AacProfile::LowComplexity, 48_000, 7),
        ] {
            assert_eq!(
                audio_specific_config(profile, sample_rate, channels),
                None,
                "{profile:?} {sample_rate} {channels}"
            );
        }
    }

    #[test]
    fn profiles_map_codec_profiles_and_codec_strings() {
        use zvidlib_core::CodecProfile;
        assert_eq!(
            AacProfile::from_codec_profile(CodecProfile::AacHighEfficiencyV2),
            Some(AacProfile::HighEfficiencyV2)
        );
        assert_eq!(AacProfile::from_codec_profile(CodecProfile::Opus), None);
        assert_eq!(AacProfile::HighEfficiency.codec_string(), "mp4a.40.5");
        assert_eq!(AacProfile::HighEfficiencyV2.frame_length(), 2048);
        assert_eq!(AacProfile::LowComplexity.frame_length(), 1024);
    }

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
