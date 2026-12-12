//! Apple Lossless (ALAC) audio: decoder configuration, frame timing and
//! native decoding.
//!
//! An ALAC stream is described by its magic cookie, which MP4 carries in an
//! `alac` sample entry's `alac` box (inside a `wave` box in QuickTime files)
//! and Matroska as an `A_ALAC` track's `CodecPrivate`. [`AlacConfig`] reads
//! both, and [`alac_frame_length`] reads a frame's decoded length from its
//! first element's header, which is how the WebM demuxer times an ALAC track
//! exactly.
//!
//! Decoding runs on a pure-Rust ALAC decoder derived from Symphonia's, so it
//! works on every target zvidlib builds for, `wasm32` included. It is built
//! with the `alac-decoder` feature.

#[doc(inline)]
pub use zvidlib_container::alac::{
    ALAC_FRAME_HEADER_BYTES, ALAC_PREROLL_PACKETS, AlacConfig, MAX_ALAC_FRAME_LENGTH,
    alac_frame_length,
};

#[cfg(feature = "alac-decoder")]
mod decoder;

#[cfg(feature = "alac-decoder")]
pub use native::NativeAlacDecoder;

#[cfg(feature = "alac-decoder")]
mod native {
    use super::decoder::AlacFrameDecoder;
    use crate::{
        AlacConfig, AudioBuffer, AudioDecoder, CancellationToken, EncodedAudioSample, Error,
        ErrorKind, Limits, Result,
    };

    /// A native, pure-Rust ALAC decoder for streams of one to eight channels
    /// at 16, 20, 24 or 32 bits, producing interleaved `f32` PCM in the
    /// channel order FFmpeg's ALAC decoder uses: `L R C LFE Ls Rs` for 5.1,
    /// with a 6.1 stream's back center and a 7.1 stream's front left and
    /// right of center after them.
    ///
    /// Every sample of a stream of up to 24 bits is exactly its integer value
    /// divided by `2^(bit_depth - 1)`, so the integer samples are recovered
    /// without loss by multiplying back; a 32-bit sample is rounded to the
    /// nearest `f32`.
    pub struct NativeAlacDecoder {
        decoder: AlacFrameDecoder,
        channels: u16,
        sample_rate: u32,
        scale: f32,
        limits: Limits,
    }

    impl NativeAlacDecoder {
        pub fn new(config: &AlacConfig, limits: Limits) -> Result<Self> {
            let channels = u16::from(config.channels);
            let buffer_bytes = u64::from(config.frame_length)
                * u64::from(channels)
                * std::mem::size_of::<i32>() as u64;
            if channels > limits.max_audio_channels
                || config.sample_rate > limits.max_sample_rate
                || buffer_bytes > limits.max_allocation_bytes
            {
                return Err(Error::new(
                    ErrorKind::ResourceLimit,
                    "ALAC channel count, sample rate or frame length is outside configured limits",
                ));
            }
            Ok(Self {
                decoder: AlacFrameDecoder::new(config.clone()),
                channels,
                sample_rate: config.sample_rate,
                scale: 1.0 / (1_u64 << (config.bit_depth - 1)) as f32,
                limits,
            })
        }

        /// The decoder for `track`, an ALAC audio track.
        pub fn for_track(track: &crate::Track, limits: Limits) -> Result<Self> {
            Self::new(&track.alac_config()?, limits)
        }

        pub const fn channels(&self) -> u16 {
            self.channels
        }

        pub const fn sample_rate(&self) -> u32 {
            self.sample_rate
        }
    }

    impl AudioDecoder for NativeAlacDecoder {
        fn decode(
            &mut self,
            sample: &EncodedAudioSample,
            cancellation: &CancellationToken,
        ) -> Result<AudioBuffer> {
            if cancellation.is_canceled() {
                return Err(Error::new(ErrorKind::Canceled, "ALAC decode canceled"));
            }
            let frames = self.decoder.decode(&sample.data)?;
            let expected = sample.decoded_range.len();
            if frames as u64 != expected {
                return Err(Error::new(
                    ErrorKind::Codec,
                    format!(
                        "ALAC frame decodes to {frames} samples for an indexed \
                         {expected}-sample interval"
                    ),
                ));
            }
            let channels = usize::from(self.channels);
            let mut samples = vec![0.0_f32; frames * channels];
            for channel in 0..channels {
                let decoded = &self.decoder.channel(channel)[..frames];
                for (frame, &value) in decoded.iter().enumerate() {
                    samples[frame * channels + channel] = value as f32 * self.scale;
                }
            }
            AudioBuffer::new(
                sample.decoded_range,
                self.sample_rate,
                self.channels,
                samples,
                &self.limits,
            )
        }

        fn reset(&mut self) -> Result<()> {
            // Every ALAC frame decodes on its own, so there is nothing to forget.
            Ok(())
        }
    }
}
