//! Which decoder takes a Dolby Vision track: a platform decoder's own Dolby
//! Vision path where the platform reports one, and the pure-Rust path
//! otherwise.
//!
//! Each platform path takes the single-layer profiles with a cross-compatible
//! base layer whose Dolby Vision decoding it has a way to ask for:
//!
//! - VideoToolbox: HEVC profile 8, as the `dvh1` codec type with the track's
//!   `hvcC` and Dolby Vision configuration records as sample description
//!   extensions, where `VTIsHardwareDecodeSupported` reports it.
//! - Media Foundation: HEVC profile 8, through a decoder MFT registered for
//!   the `dvhe` input subtype.
//! - WebCodecs: HEVC profile 8 (`dvh1.08.LL`), AV1 profile 10 (`dav1.10.LL`)
//!   and H.264 profile 9 (`dva1.09.LL`), where
//!   `VideoDecoder.isConfigSupported` accepts the codec string.
//!
//! A platform decoder returns the base layer's pictures and leaves the RPU to
//! the display, so profile 5, whose IPT-PQ-c2 base layer only the pure-Rust
//! reconstruction turns into viewable pictures, stays on the pure-Rust path.
//! So does profile 7, which is dual layer and only the pure-Rust composition
//! decodes. Everything a platform path does not take, or fails to open,
//! decodes in pure Rust.

use std::fmt;

use crate::{Codec, DolbyVisionConfig, Error, ErrorKind, HardwarePreference, Result};

/// The decoder a Dolby Vision track decodes through.
///
/// Each platform path takes only the profiles [`Self::takes`] lists: HEVC
/// profile 8 on VideoToolbox and Media Foundation, and HEVC profile 8, AV1
/// profile 10 and H.264 profile 9 on `WebCodecs`. A platform decoder returns
/// the base layer's pictures and leaves the RPU to the display, so profile 5,
/// whose IPT-PQ-c2 base layer only the pure-Rust reconstruction turns into
/// viewable pictures, and dual-layer profile 7, which only the pure-Rust
/// composition decodes, always take [`Self::PureRust`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum DolbyVisionDecodePath {
    /// VideoToolbox's Dolby Vision HEVC decoder, on macOS.
    VideoToolbox,
    /// A Media Foundation Dolby Vision decoder MFT, on Windows.
    MediaFoundation,
    /// The browser's `WebCodecs` `VideoDecoder`, configured with the track's
    /// Dolby Vision codec string.
    WebCodecs,
    /// zvidlib's own decoder for the base layer's codec, with profile 5
    /// reconstruction and the base-layer color tagging described under
    /// [`crate::dolby_vision`].
    PureRust,
}

impl DolbyVisionDecodePath {
    /// The platform paths, in the order they are tried.
    pub const PLATFORM: [Self; 3] = [Self::VideoToolbox, Self::MediaFoundation, Self::WebCodecs];

    /// Whether this is a platform decoder rather than the pure-Rust path.
    pub fn is_platform(self) -> bool {
        self != Self::PureRust
    }

    /// Whether this path can decode a `codec` track that `config` describes,
    /// given that the platform reports Dolby Vision decoding at all. The
    /// pure-Rust path takes every track.
    pub fn takes(self, config: &DolbyVisionConfig, codec: Codec) -> bool {
        let hevc_profile8 = codec == Codec::Hevc && config.profile == 8;
        match self {
            Self::PureRust => true,
            Self::VideoToolbox | Self::MediaFoundation => hevc_profile8,
            Self::WebCodecs => webcodecs_codec_string(config, codec).is_some(),
        }
    }
}

impl fmt::Display for DolbyVisionDecodePath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::VideoToolbox => "VideoToolbox",
            Self::MediaFoundation => "Media Foundation",
            Self::WebCodecs => "WebCodecs",
            Self::PureRust => "pure Rust",
        })
    }
}

/// The codec string a browser's `WebCodecs` decoder is asked for to decode
/// a `codec` track that `config` describes through its Dolby Vision path:
/// `dvh1.PP.LL` for HEVC profile 8, `dav1.PP.LL` for AV1 profile 10 and
/// `dva1.PP.LL` for H.264 profile 9, with the profile and level as two decimal
/// digits each. `None` for any other profile: 5 and 7 decode in pure Rust,
/// as [`DolbyVisionDecodePath`] explains.
pub fn webcodecs_codec_string(config: &DolbyVisionConfig, codec: Codec) -> Option<String> {
    let sample_entry = match (codec, config.profile) {
        (Codec::Hevc, 8) => "dvh1",
        (Codec::Av1, 10) => "dav1",
        (Codec::H264, 9) => "dva1",
        _ => return None,
    };
    Some(format!(
        "{sample_entry}.{:02}.{:02}",
        config.profile, config.level
    ))
}

/// A platform path to try: whether the platform reports Dolby Vision
/// decoding for the track, and how to open it.
#[cfg_attr(
    not(all(feature = "hevc-decoder", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) struct Candidate<'a, D> {
    pub(crate) path: DolbyVisionDecodePath,
    pub(crate) reported: bool,
    pub(crate) open: Box<dyn FnOnce() -> Result<D> + 'a>,
}

/// What [`select`] opened, and why each platform path before it was passed
/// over.
#[cfg_attr(
    not(all(feature = "hevc-decoder", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) struct Selected<D> {
    pub(crate) path: DolbyVisionDecodePath,
    pub(crate) decoder: D,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) passed_over: Vec<String>,
}

/// Opens the first of `candidates` that takes the track, reports support and
/// opens, and otherwise falls back to `fallback`, the pure-Rust path.
/// `Avoid` goes straight to the fallback; `Require` refuses the track when no
/// platform path opens, naming why each was passed over.
#[cfg_attr(
    not(all(feature = "hevc-decoder", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) fn select<'a, D>(
    config: &DolbyVisionConfig,
    codec: Codec,
    hardware: HardwarePreference,
    candidates: Vec<Candidate<'a, D>>,
    fallback: impl FnOnce() -> Result<D>,
) -> Result<Selected<D>> {
    let mut passed_over = Vec::new();
    if hardware != HardwarePreference::Avoid {
        for candidate in candidates {
            let path = candidate.path;
            if !path.takes(config, codec) {
                passed_over.push(format!(
                    "{path}: no Dolby Vision path for profile {} {codec:?}",
                    config.profile_kind()
                ));
                continue;
            }
            if !candidate.reported {
                passed_over.push(format!("{path}: Dolby Vision decoding is not reported"));
                continue;
            }
            match (candidate.open)() {
                Ok(decoder) => {
                    return Ok(Selected {
                        path,
                        decoder,
                        passed_over,
                    });
                }
                Err(error) => passed_over.push(format!("{path}: {}", error.message())),
            }
        }
        if hardware == HardwarePreference::Require {
            let detail = if passed_over.is_empty() {
                "no platform path exists for this target".to_owned()
            } else {
                passed_over.join("; ")
            };
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!("platform Dolby Vision decoding is unavailable ({detail})"),
            ));
        }
    }
    Ok(Selected {
        path: DolbyVisionDecodePath::PureRust,
        decoder: fallback()?,
        passed_over,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn config(profile: u8, compatibility: u8) -> DolbyVisionConfig {
        DolbyVisionConfig {
            version_major: 1,
            version_minor: 0,
            profile,
            level: 6,
            rpu_present: true,
            el_present: profile == 7,
            bl_present: true,
            bl_signal_compatibility_id: compatibility,
        }
    }

    /// A fake platform path: reports `reported`, and opens to its own path
    /// or fails, logging every open attempt.
    fn fake<'a>(
        path: DolbyVisionDecodePath,
        reported: bool,
        opens: bool,
        log: &'a RefCell<Vec<DolbyVisionDecodePath>>,
    ) -> Candidate<'a, DolbyVisionDecodePath> {
        Candidate {
            path,
            reported,
            open: Box::new(move || {
                log.borrow_mut().push(path);
                if opens {
                    Ok(path)
                } else {
                    Err(Error::new(ErrorKind::Unsupported, "session refused"))
                }
            }),
        }
    }

    fn run(
        config: &DolbyVisionConfig,
        codec: Codec,
        hardware: HardwarePreference,
        platforms: &[(DolbyVisionDecodePath, bool, bool)],
    ) -> (
        Result<Selected<DolbyVisionDecodePath>>,
        Vec<DolbyVisionDecodePath>,
    ) {
        let log = RefCell::new(Vec::new());
        let candidates = platforms
            .iter()
            .map(|&(path, reported, opens)| fake(path, reported, opens, &log))
            .collect();
        let selected = select(config, codec, hardware, candidates, || {
            Ok(DolbyVisionDecodePath::PureRust)
        });
        (selected, log.into_inner())
    }

    use DolbyVisionDecodePath::{MediaFoundation, PureRust, VideoToolbox, WebCodecs};

    #[test]
    fn a_reported_platform_path_is_selected() {
        for path in [VideoToolbox, MediaFoundation, WebCodecs] {
            let (selected, opened) = run(
                &config(8, 1),
                Codec::Hevc,
                HardwarePreference::Prefer,
                &[(path, true, true)],
            );
            let selected = selected.unwrap();
            assert_eq!((selected.path, selected.decoder), (path, path));
            assert!(selected.passed_over.is_empty());
            assert_eq!(opened, [path]);
        }
    }

    #[test]
    fn an_unreported_platform_path_falls_back_without_opening() {
        let (selected, opened) = run(
            &config(8, 4),
            Codec::Hevc,
            HardwarePreference::Prefer,
            &[(VideoToolbox, false, true)],
        );
        let selected = selected.unwrap();
        assert_eq!((selected.path, selected.decoder), (PureRust, PureRust));
        assert!(opened.is_empty());
        assert_eq!(selected.passed_over.len(), 1);
        assert!(selected.passed_over[0].contains("not reported"));
    }

    #[test]
    fn a_platform_path_that_fails_to_open_falls_through_to_the_next() {
        let (selected, opened) = run(
            &config(8, 2),
            Codec::Hevc,
            HardwarePreference::Prefer,
            &[(MediaFoundation, true, false), (WebCodecs, true, true)],
        );
        let selected = selected.unwrap();
        assert_eq!(selected.path, WebCodecs);
        assert_eq!(opened, [MediaFoundation, WebCodecs]);
        assert!(selected.passed_over[0].contains("session refused"));

        let (selected, _) = run(
            &config(8, 2),
            Codec::Hevc,
            HardwarePreference::Prefer,
            &[(VideoToolbox, true, false)],
        );
        assert_eq!(selected.unwrap().path, PureRust);
    }

    #[test]
    fn avoid_never_tries_a_platform_path() {
        let (selected, opened) = run(
            &config(8, 1),
            Codec::Hevc,
            HardwarePreference::Avoid,
            &[(VideoToolbox, true, true)],
        );
        assert_eq!(selected.unwrap().path, PureRust);
        assert!(opened.is_empty());
    }

    #[test]
    fn require_refuses_a_track_no_platform_path_opens() {
        let (selected, _) = run(
            &config(8, 1),
            Codec::Hevc,
            HardwarePreference::Require,
            &[(VideoToolbox, false, true), (MediaFoundation, true, false)],
        );
        let error = selected.err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(error.message().contains("VideoToolbox"));
        assert!(error.message().contains("Media Foundation"));

        let (selected, _) = run(&config(8, 1), Codec::Hevc, HardwarePreference::Require, &[]);
        assert!(
            selected
                .err()
                .unwrap()
                .message()
                .contains("no platform path")
        );

        let (selected, _) = run(
            &config(8, 1),
            Codec::Hevc,
            HardwarePreference::Require,
            &[(VideoToolbox, true, true)],
        );
        assert_eq!(selected.unwrap().path, VideoToolbox);
    }

    #[test]
    fn profiles_5_and_7_and_other_codecs_stay_off_the_native_platform_paths() {
        // Profile 5 is reconstructed and dual-layer profile 7 composed in pure Rust only.
        for profile in [(5, 0), (7, 6)] {
            let (selected, opened) = run(
                &config(profile.0, profile.1),
                Codec::Hevc,
                HardwarePreference::Prefer,
                &[
                    (VideoToolbox, true, true),
                    (MediaFoundation, true, true),
                    (WebCodecs, true, true),
                ],
            );
            assert_eq!(selected.unwrap().path, PureRust);
            assert!(opened.is_empty());
        }

        // AV1 profile 10 has a WebCodecs path only.
        let (selected, opened) = run(
            &config(10, 1),
            Codec::Av1,
            HardwarePreference::Prefer,
            &[
                (VideoToolbox, true, true),
                (MediaFoundation, true, true),
                (WebCodecs, true, true),
            ],
        );
        assert_eq!(selected.unwrap().path, WebCodecs);
        assert_eq!(opened, [WebCodecs]);
    }

    #[test]
    fn paths_take_their_profiles() {
        for path in [VideoToolbox, MediaFoundation] {
            assert!(!path.takes(&config(5, 0), Codec::Hevc));
            assert!(path.takes(&config(8, 1), Codec::Hevc));
            assert!(path.takes(&config(8, 4), Codec::Hevc));
            assert!(!path.takes(&config(7, 6), Codec::Hevc));
            assert!(!path.takes(&config(10, 1), Codec::Av1));
            assert!(!path.takes(&config(9, 2), Codec::H264));
        }
        assert!(WebCodecs.takes(&config(10, 4), Codec::Av1));
        assert!(WebCodecs.takes(&config(9, 2), Codec::H264));
        assert!(!WebCodecs.takes(&config(7, 6), Codec::Hevc));
        assert!(PureRust.takes(&config(7, 6), Codec::Hevc));
        assert!(!PureRust.is_platform());
        assert!(
            DolbyVisionDecodePath::PLATFORM
                .iter()
                .all(|path| path.is_platform())
        );
    }

    #[test]
    fn webcodecs_codec_strings_name_the_sample_entry_profile_and_level() {
        let string = |profile, level, codec| {
            let mut config = config(profile, 1);
            config.level = level;
            webcodecs_codec_string(&config, codec)
        };
        assert_eq!(string(8, 6, Codec::Hevc).as_deref(), Some("dvh1.08.06"));
        assert_eq!(string(8, 13, Codec::Hevc).as_deref(), Some("dvh1.08.13"));
        assert_eq!(string(5, 6, Codec::Hevc), None);
        assert_eq!(string(10, 9, Codec::Av1).as_deref(), Some("dav1.10.09"));
        assert_eq!(string(9, 5, Codec::H264).as_deref(), Some("dva1.09.05"));
        assert_eq!(string(7, 6, Codec::Hevc), None);
        assert_eq!(string(8, 6, Codec::Av1), None);
        assert_eq!(string(10, 6, Codec::Hevc), None);
    }

    #[test]
    fn paths_display_their_names() {
        assert_eq!(VideoToolbox.to_string(), "VideoToolbox");
        assert_eq!(MediaFoundation.to_string(), "Media Foundation");
        assert_eq!(WebCodecs.to_string(), "WebCodecs");
        assert_eq!(PureRust.to_string(), "pure Rust");
    }
}
