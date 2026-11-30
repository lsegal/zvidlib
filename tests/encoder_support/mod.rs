//! Wrappers the encoder integration tests share: [`MediaOutput`] takes its
//! encoders by value and is generic over a concrete encoder type, while the
//! factories return boxed trait objects.
//!
//! [`MediaOutput`]: zvidlib::MediaOutput

#![allow(dead_code)]

use zvidlib::{
    AudioBuffer, AudioDrain, AudioEncoder, AudioEncoderFormat, EncodedSample, EncoderConfig,
    EncoderFuture, FrameIndex, FrameSource, VideoEncoder, VideoEncoderFormat,
};

/// Forwards to a factory's boxed video encoder.
pub struct BoxedVideoEncoder(pub Box<dyn VideoEncoder>);

impl VideoEncoder for BoxedVideoEncoder {
    fn config(&self) -> &EncoderConfig {
        self.0.config()
    }

    fn format(&self) -> VideoEncoderFormat {
        self.0.format()
    }

    fn encode<'a>(
        &'a mut self,
        index: FrameIndex,
        frame: FrameSource<'a>,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        self.0.encode(index, frame)
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, Vec<EncodedSample>> {
        self.0.finish()
    }
}

/// The audio counterpart to [`BoxedVideoEncoder`].
pub struct BoxedAudioEncoder(pub Box<dyn AudioEncoder>);

impl AudioEncoder for BoxedAudioEncoder {
    fn config(&self) -> &EncoderConfig {
        self.0.config()
    }

    fn format(&self) -> AudioEncoderFormat {
        self.0.format()
    }

    fn encode<'a>(
        &'a mut self,
        index: FrameIndex,
        buffer: AudioBuffer,
    ) -> EncoderFuture<'a, Vec<EncodedSample>> {
        self.0.encode(index, buffer)
    }

    fn finish<'a>(&'a mut self) -> EncoderFuture<'a, AudioDrain> {
        self.0.finish()
    }
}
