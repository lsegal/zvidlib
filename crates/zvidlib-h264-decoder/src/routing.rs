//! Which decoder takes an H.264 stream, by its sample format and what each backend reports.
//!
//! Every backend decodes 8-bit 4:2:0 (Baseline, Main and High) wherever it is available. The
//! High 10 and High 4:2:2 formats go to a backend only where it reports support for that format,
//! and everything else falls back to the pure-Rust decoder, never to a backend that would
//! mis-decode it:
//!
//! - NVDEC: 8- or 10-bit 4:2:0 or 4:2:2, where `cuvidGetDecoderCaps` reports the format.
//! - Media Foundation: 8-bit 4:2:0 only, the one format the H.264 decoder MFT outputs.
//! - VideoToolbox: 8- or 10-bit 4:2:0 or 4:2:2, where the Mac creates a hardware session for it.
//! - WebCodecs: 8- or 10-bit 4:2:0 or 4:2:2, where `VideoDecoder.isConfigSupported` accepts the
//!   track's `avc1.6E....` (High 10) or `avc1.7A....` (High 4:2:2) codec string.
//!
//! 9-bit streams, and any other format, always decode in pure Rust: no platform surface format
//! carries 9-bit samples.

use crate::AvcConfigurationRecord;

/// A decoder that may take an H.264 stream in place of the pure-Rust one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H264Backend {
    Nvdec,
    MediaFoundation,
    VideoToolbox,
    WebCodecs,
}

/// Whether `backend` decodes the stream `record` describes, given whether it `reported` support
/// for that stream: its availability for 8-bit 4:2:0, its format-specific capability query for
/// the High 10 and High 4:2:2 formats. When this is false the stream falls through to the next
/// backend, and finally to the pure-Rust decoder.
pub fn routes_to(backend: H264Backend, record: &AvcConfigurationRecord, reported: bool) -> bool {
    let eight_bit_420 = record.is_8bit_420();
    let surface_format = record.bit_depth_luma == record.bit_depth_chroma
        && matches!(record.bit_depth_luma, 8 | 10)
        && matches!(record.chroma_format_idc, 1 | 2);
    let format = match backend {
        H264Backend::MediaFoundation => eight_bit_420,
        H264Backend::Nvdec | H264Backend::VideoToolbox | H264Backend::WebCodecs => surface_format,
    };
    format && reported
}

/// Whether only the pure-Rust decoder takes `record`'s stream wherever it runs: no backend has
/// a surface format for it.
pub fn software_only(record: &AvcConfigurationRecord) -> bool {
    [
        H264Backend::Nvdec,
        H264Backend::MediaFoundation,
        H264Backend::VideoToolbox,
        H264Backend::WebCodecs,
    ]
    .into_iter()
    .all(|backend| !routes_to(backend, record, true))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(profile_idc: u8, chroma_format_idc: u8, bit_depth: u8) -> AvcConfigurationRecord {
        AvcConfigurationRecord {
            profile_idc,
            constraint_flags: 0,
            level_idc: 31,
            length_size: 4,
            sequence_parameter_sets: Vec::new(),
            picture_parameter_sets: Vec::new(),
            chroma_format_idc,
            bit_depth_luma: bit_depth,
            bit_depth_chroma: bit_depth,
        }
    }

    const BACKENDS: [H264Backend; 4] = [
        H264Backend::Nvdec,
        H264Backend::MediaFoundation,
        H264Backend::VideoToolbox,
        H264Backend::WebCodecs,
    ];

    #[test]
    fn every_backend_takes_8_bit_4_2_0_where_it_is_available() {
        for profile_idc in [66, 77, 100, 110, 122] {
            let high = record(profile_idc, 1, 8);
            for backend in BACKENDS {
                assert!(routes_to(backend, &high, true), "{backend:?}");
                assert!(!routes_to(backend, &high, false), "{backend:?}");
            }
            assert!(!software_only(&high));
        }
    }

    #[test]
    fn high_10_goes_where_the_backend_reports_it_and_never_to_media_foundation() {
        let high10 = record(110, 1, 10);
        for backend in [
            H264Backend::Nvdec,
            H264Backend::VideoToolbox,
            H264Backend::WebCodecs,
        ] {
            assert!(routes_to(backend, &high10, true), "{backend:?}");
            // A GPU whose decode caps, a Mac whose session, or a browser whose
            // `isConfigSupported` refuses the format falls back.
            assert!(!routes_to(backend, &high10, false), "{backend:?}");
        }
        // The H.264 MFT outputs 8-bit 4:2:0 only, so it is never asked.
        assert!(!routes_to(H264Backend::MediaFoundation, &high10, true));
        assert!(!software_only(&high10));
    }

    #[test]
    fn high_4_2_2_goes_where_the_backend_reports_it_and_never_to_media_foundation() {
        for bit_depth in [8, 10] {
            let high422 = record(122, 2, bit_depth);
            for backend in [
                H264Backend::Nvdec,
                H264Backend::VideoToolbox,
                H264Backend::WebCodecs,
            ] {
                assert!(routes_to(backend, &high422, true), "{backend:?}");
                assert!(!routes_to(backend, &high422, false), "{backend:?}");
            }
            assert!(!routes_to(H264Backend::MediaFoundation, &high422, true));
        }
        // 10-bit 4:2:0 coded in the High 4:2:2 profile routes as High 10 does.
        let high422_420 = record(122, 1, 10);
        assert!(routes_to(H264Backend::VideoToolbox, &high422_420, true));
        assert!(!routes_to(H264Backend::MediaFoundation, &high422_420, true));
    }

    #[test]
    fn formats_without_a_surface_format_decode_in_pure_rust_everywhere() {
        let nine_bit = record(110, 1, 9);
        let nine_bit_422 = record(122, 2, 9);
        let monochrome = record(100, 0, 8);
        let mut mixed = record(110, 1, 10);
        mixed.bit_depth_chroma = 8;
        for stream in [nine_bit, nine_bit_422, monochrome, mixed] {
            for backend in BACKENDS {
                assert!(!routes_to(backend, &stream, true), "{backend:?} {stream:?}");
            }
            assert!(software_only(&stream), "{stream:?}");
        }
    }
}
