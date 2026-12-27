//! The types every zvidlib crate shares: errors and limits, checked timeline
//! and media values, byte I/O, the codec and transfer contracts, codec
//! configuration records more than one crate reads, and the process-wide SIMD
//! override.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports everything here under the paths documented there. Depend
//! on `zvidlib` rather than on this crate directly.

pub mod api;
pub mod audio;
pub mod avc_config;
pub mod avc_transform;
pub mod bits;
pub mod codec;
pub mod codec_config;
pub mod io;
pub mod lossless;
pub mod media;
#[cfg(all(windows, feature = "media-foundation"))]
pub mod media_foundation;
pub mod simd;
pub mod timeline;
pub mod transfer;

pub use api::{Capability, Error, ErrorKind, Limits, Result, Support, TransferMode};
pub use audio::{
    AacDecoder, AacSampleReader, AudioDecoder, AudioEdit, AudioSampleReader, AudioTrackTiming,
    EncodedAudioSample,
};
pub use avc_config::AvcConfigurationRecord;
pub use codec::{
    AudioDrain, AudioEncoder, AudioEncoderConfig, AudioEncoderFactory, AudioEncoderFormat,
    AudioGapless, CancellationToken, CodecImplementation, CodecProfile, CodecSupport,
    CodecSupportMessages, DecodeStatistics, DecodedVideoFrame, EncodedSample, EncodedVideoSample,
    EncoderConfig, EncoderFuture, ExactFrameReader, HardwarePreference, SEEK_LATENCY_BUDGET,
    SampleDependency, Seek, SeekPreviewSource, TrackKind, VideoDecoder, VideoDecoderConfig,
    VideoDecoderFactory, VideoEncoder, VideoEncoderConfig, VideoEncoderFactory, VideoEncoderFormat,
    software_or_platform_capability, try_hardware_decoder, uncompressed_video_decoder_factory,
};
pub use codec_config::Vp9CodecConfig;
pub use media::{
    AudioBuffer, Codec, ColorDescription, ColorRange, Container, PixelFormat, Plane,
    VideoDimensions, VideoFrame,
};
pub use simd::SimdIsa;
pub use timeline::{FrameIndex, FrameRate, Rational, SampleRange, Timeline};
pub use transfer::{
    ColorConversion, ContextIdentity, CpuFrameDestination, CpuFrameSource, CpuPlaneDestination,
    ExecutionOwner, FrameDestination, FrameSource, GraphicsAdapter, GraphicsApi, GraphicsResource,
    Orientation, ResourceKind, ResourceOwnership, ScaleFilter, TransferCapability, TransferPolicy,
    TransferStage, execute_transfer, inspect_transfer,
};
