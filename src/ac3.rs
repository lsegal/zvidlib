//! AC-3 (Dolby Digital) and E-AC-3 (Dolby Digital Plus): decoder
//! configuration, packet timing, native decoding with the `ac3-decoder`
//! feature, and encoding with the `ac3-encoder` feature.
//!
//! [`native_ac3_audio_encoder_factory`] encodes AC-3 through Media
//! Foundation's Dolby Digital encoder on Windows where it is installed, and
//! everywhere else, `wasm32` included, through zvidlib's own pure-Rust
//! A/52 encoder: mono through 5.1, at 32, 44.1 and 48 kHz and 32
//! to 640 kb/s. [`ac3_audio_encoder_factory`] takes an explicit
//! [`HardwarePreference`](crate::HardwarePreference). MP4 output writes an
//! `ac-3` sample entry with its `dac3` box, and Matroska output an `A_AC3`
//! track.
//!
//! [`native_eac3_audio_encoder_factory`] encodes E-AC-3 the same way, through
//! Media Foundation's Dolby Digital Plus encoder on Windows where it is
//! installed and zvidlib's own encoder everywhere else: mono through 5.1 as
//! one independent substream, and 7.1 with a dependent substream, at 32,
//! 44.1 and 48 kHz and 32 to 6144 kb/s. [`eac3_audio_encoder_factory`] takes
//! an explicit preference. MP4 output writes an `ec-3` sample entry with its
//! `dec3` box, and Matroska output an `A_EAC3` track.
//!
//! [`NativeAc3Decoder`] decodes through the operating system's decoder where
//! it has one: AudioToolbox on macOS and Media Foundation's Dolby decoder on
//! Windows. On every other target, and wherever the platform's decoder
//! refuses a stream (a Windows edition without a decoding Dolby MFT, say),
//! AC-3 decodes through [`SoftwareAc3Decoder`] and E-AC-3 through
//! [`SoftwareEac3Decoder`], zvidlib's own pure-Rust A/52 and Annex E
//! decoders. The browser build uses them where WebCodecs has no `ac-3` or
//! `ec-3`.
//!
//! E-AC-3's reduced sample rates (24, 22.05 and 16 kHz, `fscod` 3) are out
//! of scope: ETSI TS 102 366 now reserves that code, FFmpeg's decoder
//! refuses it, and no reference exists to check a decoder against, so such
//! tracks report [`ErrorKind::Unsupported`](crate::ErrorKind::Unsupported).
//! Transient pre-noise processing, an optional post-process whose windows
//! the standard leaves to the decoder, is not applied, as FFmpeg does not.
//!
//! Decoded PCM is interleaved in WAVE channel order, as FFmpeg's decoder
//! gives it: front left, right and center, LFE, then the surround channels.

#[doc(inline)]
pub use zvidlib_container::ac3::{
    AC3_CODEC_DELAY, AC3_FRAME_SAMPLES, Ac3Config, Eac3Config, Eac3Substream, ac3_packet_samples,
};

/// How many packets an AC-3 or E-AC-3 read decodes ahead of the first one it
/// needs: one, whose last audio block the next packet's first overlaps.
pub const AC3_PREROLL_PACKETS: usize = 1;

#[cfg(all(feature = "ac3-decoder", target_os = "macos"))]
mod audiotoolbox;
#[cfg(all(feature = "ac3-decoder", any(target_os = "macos", test)))]
mod channel_layout;
#[cfg(feature = "ac3-decoder")]
mod native;
#[cfg(all(feature = "ac3-decoder", windows))]
mod windows_mf;

#[cfg(feature = "ac3-decoder")]
pub use native::NativeAc3Decoder;
#[cfg(feature = "ac3-decoder")]
#[doc(inline)]
pub use zvidlib_ac3_decoder::{SoftwareAc3Decoder, SoftwareEac3Decoder};
#[cfg(feature = "ac3-encoder")]
#[doc(inline)]
pub use zvidlib_ac3_encoder::{
    ac3_audio_encoder_factory, eac3_audio_encoder_factory, native_ac3_audio_encoder_factory,
    native_eac3_audio_encoder_factory,
};
