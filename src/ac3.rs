//! AC-3 (Dolby Digital) audio: native, pure-Rust decoding.
//!
//! An AC-3 track's sync frames each carry 1536 samples per channel and
//! describe their own sample rate and channel layout. [`NativeAc3Decoder`],
//! built with the `ac3-decoder` feature, decodes them with zvidlib's own
//! A/52 decoder on every target, `wasm32` included, so AC-3 plays where the
//! platform has no Dolby decoder. Its output is never downmixed, and comes in
//! the WAVE channel order: L, R, C, LFE, then the surround channels.
//!
//! E-AC-3 (Dolby Digital Plus) frames report
//! [`crate::ErrorKind::Unsupported`].

#[cfg(feature = "ac3-decoder")]
#[doc(inline)]
pub use zvidlib_ac3_decoder::{
    AC3_PREROLL_PACKETS, AC3_SAMPLES_PER_FRAME, Ac3FrameHeader, NativeAc3Decoder,
    parse_ac3_frame_header,
};

/// The decoder for an AC-3 `track`, sized from its `dac3` configuration.
#[cfg(feature = "ac3-decoder")]
pub(crate) fn track_decoder(
    track: &crate::Track,
    limits: crate::Limits,
) -> crate::Result<NativeAc3Decoder> {
    let config = track.ac3_config()?;
    NativeAc3Decoder::new(config.channels(), config.sample_rate(), limits)
}
