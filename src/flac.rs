//! FLAC audio: decoder configuration, frame timing, native decoding and
//! encoding.
//!
//! A FLAC stream is described by its metadata blocks, `STREAMINFO` first,
//! which MP4 carries in an `fLaC` sample entry's `dfLa` box and Matroska and
//! WebM as an `A_FLAC` track's `CodecPrivate`. [`FlacConfig`] reads and writes
//! both, and [`flac_frame_block_size`] reads a frame's decoded length from its
//! header, which is how the WebM demuxer times a FLAC track exactly.
//!
//! Decoding runs on Symphonia's pure-Rust FLAC decoder, and encoding on
//! zvidlib's own pure-Rust encoder, so both work on every target zvidlib
//! builds for, `wasm32` included. They are built with the `flac-decoder` and
//! `flac-encoder` features.

#[doc(inline)]
pub use zvidlib_flac_syntax::{
    FLAC_FRAME_HEADER_BLOCK_SIZE_BYTES, FLAC_PREROLL_PACKETS, FlacConfig, flac_frame_block_size,
};

#[cfg(feature = "flac-decoder")]
#[doc(inline)]
pub use zvidlib_flac_decoder::NativeFlacDecoder;
#[cfg(feature = "flac-encoder")]
#[doc(inline)]
pub use zvidlib_flac_encoder::native_flac_audio_encoder_factory;
