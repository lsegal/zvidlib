//! MPEG audio (MP3): frame headers, packet timing, native decoding, and
//! encoding.
//!
//! MPEG audio has no configuration record: every frame's header describes it,
//! and a track's sample entry or Matroska `Audio` element gives its rate and
//! channel count. [`Mp3FrameHeader`] reads a header, and
//! [`mp3_preroll_packets`] counts how far ahead of a read a decode has to start
//! for the bit reservoir and the filterbank's overlap to have filled.
//!
//! Decoding runs on Symphonia's pure-Rust MPEG audio decoder, built with the
//! `mp3-decoder` feature, so it works on every target zvidlib builds for,
//! `wasm32` included. It decodes Layer III and the Layer I and II streams the
//! same MP4 mappings carry.
//!
//! Encoding runs on zvidlib's own pure-Rust Layer III encoder, built with the
//! `mp3-encoder` feature, on every target too:
//! [`native_mp3_audio_encoder_factory`] at a constant bit rate, or
//! [`mp3_audio_encoder_factory`] with a [`Mp3RateControl`] for a variable
//! one. It writes MPEG-1 at 32, 44.1 and 48 kHz and MPEG-2 at 16, 22.05 and
//! 24 kHz, mono or joint stereo. MP4 output carries it in an `mp4a` sample
//! entry whose `esds` names MPEG-1 (`0x6B`) or MPEG-2 (`0x69`) audio,
//! Matroska output as `A_MPEG/L3`, and [`Mp3Muxer`] writes a plain `.mp3`
//! stream behind a Xing or Info frame whose LAME tag carries the encoder
//! delay and padding, so players trim it to exactly the samples encoded.

#[doc(inline)]
pub use zvidlib_container::mp3::{
    MAX_MP3_PREROLL_PACKETS, MP3_CODEC_DELAY, MP3_DECODER_DELAY, Mp3FrameHeader, Mp3InfoFrame,
    mp3_frame_samples, mp3_preroll_packets,
};
#[doc(inline)]
pub use zvidlib_container::mp3_mux::Mp3Muxer;

#[cfg(feature = "mp3-encoder")]
#[doc(inline)]
pub use zvidlib_mp3_encoder::{
    Mp3RateControl, mp3_audio_encoder_factory, native_mp3_audio_encoder_factory,
};

#[cfg(feature = "mp3-decoder")]
pub use decoder::NativeMp3Decoder;

#[cfg(feature = "mp3-decoder")]
mod decoder {
    use super::Mp3FrameHeader;
    use crate::{
        AudioBuffer, AudioDecoder, CancellationToken, EncodedAudioSample, Error, ErrorKind, Limits,
        Result,
    };
    use symphonia_bundle_mp3::MpaDecoder;
    use symphonia_core::audio::{AudioBufferRef, SampleBuffer};
    use symphonia_core::codecs::{
        CODEC_TYPE_MP1, CODEC_TYPE_MP2, CODEC_TYPE_MP3, CodecParameters, Decoder, DecoderOptions,
    };
    use symphonia_core::formats::Packet;

    /// A native, pure-Rust MPEG audio decoder for MP3 tracks of one or two
    /// channels, producing interleaved `f32` PCM.
    ///
    /// Each packet is one frame, and decodes to the whole of it: the encoder
    /// delay, the decoder's own 529-sample filterbank delay and the end
    /// padding are the track's priming and padding, which an
    /// [`crate::AudioSampleReader`] trims from the MP4 edit list or the
    /// Matroska `CodecDelay` and `DiscardPadding` the encoder wrote.
    ///
    /// A frame decoded straight after [`AudioDecoder::reset`] may need main
    /// data from frames that were not decoded; the granules it cannot find
    /// decode to silence. [`crate::mp3_preroll_packets`] is the preroll that
    /// keeps an [`crate::AudioSampleReader`] from returning them.
    ///
    /// A frame's channel count is mapped onto the track's: a mono frame in a
    /// track declared stereo is duplicated into both channels, and a stereo
    /// frame in a mono track is mixed down.
    pub struct NativeMp3Decoder {
        /// Created on the first frame, whose header names the layer.
        decoder: Option<(u8, MpaDecoder)>,
        channels: u16,
        sample_rate: u32,
        limits: Limits,
    }

    impl NativeMp3Decoder {
        /// A decoder for a track of `channels` channels at `sample_rate`, the
        /// values its sample entry or Matroska `Audio` element declares.
        pub fn new(sample_rate: u32, channels: u16, limits: Limits) -> Result<Self> {
            if !(1..=2).contains(&channels) {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "MP3 tracks must have one or two channels",
                ));
            }
            if sample_rate == 0
                || sample_rate > limits.max_sample_rate
                || channels > limits.max_audio_channels
            {
                return Err(Error::new(
                    ErrorKind::ResourceLimit,
                    "MP3 channel count or sample rate is outside configured limits",
                ));
            }
            Ok(Self {
                decoder: None,
                channels,
                sample_rate,
                limits,
            })
        }

        /// The decoder for `track`, an MP3 audio track.
        pub fn for_track(track: &crate::Track, limits: Limits) -> Result<Self> {
            if track.codec != crate::Codec::Mp3 {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "an MP3 decoder requires an MP3 audio track",
                ));
            }
            let channels = track
                .channels
                .ok_or_else(|| malformed("MP3 track has no channel count"))?;
            Self::new(track.audio_sample_rate()?, channels, limits)
        }

        pub const fn channels(&self) -> u16 {
            self.channels
        }

        pub const fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        fn decoder_for(&mut self, header: &Mp3FrameHeader) -> Result<&mut MpaDecoder> {
            if self
                .decoder
                .as_ref()
                .is_some_and(|(layer, _)| *layer != header.layer)
            {
                return Err(codec(
                    "MP3 frames of different MPEG audio layers in one track are unsupported",
                ));
            }
            if self.decoder.is_none() {
                let codec_type = match header.layer {
                    1 => CODEC_TYPE_MP1,
                    2 => CODEC_TYPE_MP2,
                    _ => CODEC_TYPE_MP3,
                };
                let mut parameters = CodecParameters::new();
                parameters.for_codec(codec_type);
                // Symphonia's decoder supports all three layers, so creating
                // one for a parsed header's layer cannot fail.
                let decoder = MpaDecoder::try_new(&parameters, &DecoderOptions::default())
                    .expect("Symphonia decodes MPEG audio Layers I, II and III");
                self.decoder = Some((header.layer, decoder));
            }
            Ok(&mut self.decoder.as_mut().expect("created above").1)
        }
    }

    impl AudioDecoder for NativeMp3Decoder {
        fn decode(
            &mut self,
            sample: &EncodedAudioSample,
            cancellation: &CancellationToken,
        ) -> Result<AudioBuffer> {
            if cancellation.is_canceled() {
                return Err(Error::new(ErrorKind::Canceled, "MP3 decode canceled"));
            }
            let header = Mp3FrameHeader::parse(&sample.data)?;
            if header.sample_rate != self.sample_rate {
                return Err(malformed(format!(
                    "MP3 frame is {} Hz in a {} Hz track",
                    header.sample_rate, self.sample_rate
                )));
            }
            let expected = sample.decoded_range.len();
            let frames = u64::from(header.samples());
            if expected > frames {
                return Err(malformed(format!(
                    "MP3 frame decodes {frames} samples for an indexed {expected}-sample interval"
                )));
            }
            let channels = self.channels;
            let decoded = self
                .decoder_for(&header)?
                .decode(&Packet::new_from_slice(
                    0,
                    sample.decoded_range.start,
                    expected,
                    &sample.data,
                ))
                .map_err(|error| codec(format!("malformed MP3 frame: {error}")))?;
            // Symphonia decodes every granule a frame's header declares, so a
            // frame always has `frames` samples; a shorter decode would leave
            // `samples` short, which `AudioBuffer::new` rejects.
            let samples = remap(decoded, channels, expected as usize);
            AudioBuffer::new(
                sample.decoded_range,
                self.sample_rate,
                self.channels,
                samples,
                &self.limits,
            )
        }

        fn reset(&mut self) -> Result<()> {
            if let Some((_, decoder)) = self.decoder.as_mut() {
                decoder.reset();
            }
            Ok(())
        }
    }

    /// The first `frames` samples of `decoded`, or all of them when it has
    /// fewer, interleaved in `channels` channels.
    fn remap(decoded: AudioBufferRef<'_>, channels: u16, frames: usize) -> Vec<f32> {
        let source_channels = decoded.spec().channels.count();
        let mut interleaved = SampleBuffer::<f32>::new(decoded.frames() as u64, *decoded.spec());
        interleaved.copy_interleaved_ref(decoded);
        let samples = interleaved.samples();
        let source = &samples[..samples.len().min(frames * source_channels)];
        match (source_channels, channels) {
            (1, 2) => source.iter().flat_map(|&sample| [sample, sample]).collect(),
            (2, 1) => source
                .chunks_exact(2)
                .map(|pair| (pair[0] + pair[1]) * 0.5)
                .collect(),
            _ => source.to_vec(),
        }
    }

    fn codec(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::Codec, message)
    }

    fn malformed(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::MalformedMedia, message)
    }

    // The integration tests call these accessors too, but a call from another
    // crate can run a copy of a trivial `const fn` that the Windows coverage
    // report does not attribute to this file, so assert them here as well.
    #[cfg(test)]
    mod tests {
        use super::NativeMp3Decoder;
        use crate::Limits;

        #[test]
        fn accessors_report_the_declared_track_shape() {
            let mono = NativeMp3Decoder::new(22_050, 1, Limits::default()).unwrap();
            assert_eq!((mono.sample_rate(), mono.channels()), (22_050, 1));
            let stereo = NativeMp3Decoder::new(48_000, 2, Limits::default()).unwrap();
            assert_eq!((stereo.sample_rate(), stereo.channels()), (48_000, 2));
        }
    }
}
