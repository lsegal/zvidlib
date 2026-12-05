//! FLAC audio: decoder configuration, frame timing and native decoding.
//!
//! A FLAC stream is described by its metadata blocks, `STREAMINFO` first,
//! which MP4 carries in an `fLaC` sample entry's `dfLa` box and Matroska and
//! WebM as an `A_FLAC` track's `CodecPrivate`. [`FlacConfig`] reads and writes
//! both, and [`flac_frame_block_size`] reads a frame's decoded length from its
//! header, which is how the WebM demuxer times a FLAC track exactly.
//!
//! Decoding runs on Symphonia's pure-Rust FLAC decoder, so it works on every
//! target zvidlib builds for, `wasm32` included. It is built with the
//! `flac-decoder` feature.

#[cfg(feature = "flac-decoder")]
#[doc(inline)]
pub use zvidlib_flac_decoder::NativeFlacDecoder;
#[doc(inline)]
pub use zvidlib_flac_syntax::{
    FLAC_FRAME_HEADER_BLOCK_SIZE_BYTES, FLAC_PREROLL_PACKETS, FlacConfig, flac_frame_block_size,
};
