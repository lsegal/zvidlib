//! Helpers the on-demand playback integration tests share.

#![allow(dead_code)]

pub mod suspending_source;

use zvidlib::{
    Codec, CodecProfile, ColorRange, HardwarePreference, PixelFormat, VideoDimensions,
    VideoEncoderConfig,
};

/// A software encoder configuration for `input_format` frames of
/// `dimensions` at `rate` frames a second, one tick each.
pub fn video_encoder_config(
    codec: Codec,
    profile: CodecProfile,
    coded_dimensions: VideoDimensions,
    (input_format, color_range): (PixelFormat, ColorRange),
    rate: u32,
) -> VideoEncoderConfig {
    VideoEncoderConfig {
        codec,
        profile,
        coded_dimensions,
        input_format,
        color_range,
        hardware: HardwarePreference::Avoid,
        timescale: rate,
        frame_duration: 1,
        configuration: Vec::new(),
        color_description: None,
    }
}
