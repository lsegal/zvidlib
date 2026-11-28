//! Native H.264/AVC encoding: a dependency-free, pure-Rust software encoder
//! of Constrained Baseline and of Main with B pictures.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports `native_h264_video_encoder_factory`. Depend on `zvidlib`
//! rather than on this crate directly.

mod bitstream;
mod cavlc;
mod deblock;
mod encoder;
mod frame;
mod params;
mod predict;
mod tables;
#[cfg(test)]
mod tests;
mod transform;

pub use encoder::native_h264_video_encoder_factory;
