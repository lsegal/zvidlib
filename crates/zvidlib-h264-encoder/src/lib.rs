//! Native H.264/AVC encoding: a dependency-free, pure-Rust software encoder
//! of Constrained Baseline (CAVLC), of Main (CABAC, with B pictures), and of
//! High and High 10 (Main with 8x8 transforms, at 8 or 10 bits).

//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports `native_h264_video_encoder_factory`. Depend on `zvidlib`
//! rather than on this crate directly.

mod bitstream;
mod cabac;
mod cavlc;
mod deblock;
mod encoder;
mod frame;
#[cfg(test)]
mod high10_tests;
#[cfg(test)]
mod high422_tests;
mod inter;
mod params;
mod predict;
mod tables;
#[cfg(test)]
mod tests;
mod transform;

pub use encoder::native_h264_video_encoder_factory;
