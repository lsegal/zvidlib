//! AC-3 (Dolby Digital) and E-AC-3 (Dolby Digital Plus): decoder
//! configuration, packet timing and, with the `ac3-decoder` feature, native
//! decoding.
//!
//! [`NativeAc3Decoder`] decodes through the operating system's decoder where
//! it has one: AudioToolbox on macOS and Media Foundation's Dolby decoder on
//! Windows. AC-3 decodes on every other target, and wherever the platform's
//! decoder refuses a stream (a Windows edition without a decoding Dolby MFT,
//! say), through [`SoftwareAc3Decoder`], zvidlib's own pure-Rust A/52
//! decoder. E-AC-3 has no software decoder, so without a platform decoder
//! creating an E-AC-3 decoder reports
//! [`ErrorKind::Unsupported`](crate::ErrorKind::Unsupported).
//!
//! Decoded PCM is interleaved in WAVE channel order, as FFmpeg's decoder
//! gives it: front left, right and center, LFE, then the surround channels.

#[doc(inline)]
pub use zvidlib_container::ac3::{
    AC3_FRAME_SAMPLES, Ac3Config, Eac3Config, Eac3Substream, ac3_packet_samples,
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
pub use zvidlib_ac3_decoder::SoftwareAc3Decoder;
