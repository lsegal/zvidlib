//! AC-3 (Dolby Digital) and E-AC-3 (Dolby Digital Plus): decoder
//! configuration, packet timing and, with the `ac3-decoder` feature, native
//! decoding.
//!
//! [`NativeAc3Decoder`] decodes through the operating system's decoder where
//! it has one: AudioToolbox on macOS and Media Foundation's Dolby decoder on
//! Windows. Every other target, and a Windows edition without a decoding
//! Dolby MFT, reports
//! [`ErrorKind::Unsupported`](crate::ErrorKind::Unsupported) when a decoder is
//! created.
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
#[cfg(all(feature = "ac3-decoder", not(target_arch = "wasm32")))]
mod native;
#[cfg(all(feature = "ac3-decoder", windows))]
mod windows_mf;

#[cfg(all(feature = "ac3-decoder", not(target_arch = "wasm32")))]
pub use native::NativeAc3Decoder;
