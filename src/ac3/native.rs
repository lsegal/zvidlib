//! The [`NativeAc3Decoder`] front end, over the platform backend or the
//! pure-Rust decoder.

#[cfg(target_os = "macos")]
use super::audiotoolbox as backend;
#[cfg(windows)]
use super::windows_mf as backend;
use super::{Ac3Config, Eac3Config, ac3_packet_samples};
use crate::{
    AudioBuffer, AudioDecoder, CancellationToken, Codec, EncodedAudioSample, Error, ErrorKind,
    Limits, Result, Track,
};
use zvidlib_ac3_decoder::{SoftwareAc3Decoder, SoftwareEac3Decoder};

/// AC-3 and E-AC-3 decoder: AudioToolbox on macOS, Media Foundation's Dolby
/// decoder on Windows, and zvidlib's own pure-Rust AC-3 and E-AC-3 decoders
/// on every other target and wherever the platform's decoder refuses a
/// stream, as Windows Server and N editions without a Dolby MFT do.
///
/// Decodes a track's main program, its dependent substreams' extra channels
/// included, at the stream's own sample rate and channel count, up to 5.1 for
/// AC-3 and 7.1 for E-AC-3.
pub struct NativeAc3Decoder {
    backend: Backend,
    sample_rate: u32,
    channels: u16,
    /// For the platform backend's buffers; the pure-Rust decoder keeps its
    /// own.
    #[cfg(any(target_os = "macos", windows))]
    limits: Limits,
}

enum Backend {
    #[cfg(any(target_os = "macos", windows))]
    Platform(Box<dyn PlatformDecoder>),
    Software(SoftwareAc3Decoder),
    SoftwareEnhanced(SoftwareEac3Decoder),
}

/// The platform decoder [`NativeAc3Decoder`] drives: AudioToolbox's or Media
/// Foundation's. A trait so the unit tests can stand in for it on a host
/// whose platform refuses the stream, such as Windows Server.
#[cfg(any(target_os = "macos", windows))]
pub(super) trait PlatformDecoder {
    /// Decodes one access unit of `frames` frames, appending its interleaved
    /// PCM, in WAVE channel order, to `out`.
    fn decode(&mut self, data: &[u8], frames: usize, out: &mut Vec<f32>) -> Result<()>;
    fn reset(&mut self) -> Result<()>;
}

/// Creates the platform's decoder for a stream, or reports why it refuses it.
#[cfg(any(target_os = "macos", windows))]
type PlatformFactory = fn(bool, u32, u16) -> Result<Box<dyn PlatformDecoder>>;

#[cfg(any(target_os = "macos", windows))]
fn platform_decoder(
    enhanced: bool,
    sample_rate: u32,
    channels: u16,
) -> Result<Box<dyn PlatformDecoder>> {
    Ok(Box::new(backend::Decoder::new(
        enhanced,
        sample_rate,
        channels,
    )?))
}

impl NativeAc3Decoder {
    /// A decoder for an AC-3 track.
    pub fn new(config: &Ac3Config, limits: Limits) -> Result<Self> {
        Self::create(false, config.sample_rate(), config.channels(), limits)
    }

    /// A decoder for an E-AC-3 track.
    pub fn new_enhanced(config: &Eac3Config, limits: Limits) -> Result<Self> {
        Self::create(true, config.sample_rate(), config.channels(), limits)
    }

    /// A decoder for an AC-3 or E-AC-3 track, from its `dac3` or `dec3`
    /// configuration.
    pub fn for_track(track: &Track, limits: Limits) -> Result<Self> {
        match track.codec {
            Codec::Ac3 => Self::new(&track.ac3_config()?, limits),
            Codec::Eac3 => Self::new_enhanced(&track.eac3_config()?, limits),
            _ => Err(Error::new(
                ErrorKind::Unsupported,
                "the AC-3 decoder requires an AC-3 or E-AC-3 audio track",
            )),
        }
    }

    /// The channels each decoded frame carries.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// The sample rate the decoder produces.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Whether this decoder runs zvidlib's pure-Rust AC-3 or E-AC-3 decoder
    /// rather than the platform's.
    pub fn is_software(&self) -> bool {
        matches!(
            self.backend,
            Backend::Software(_) | Backend::SoftwareEnhanced(_)
        )
    }

    fn create(enhanced: bool, sample_rate: u32, channels: u16, limits: Limits) -> Result<Self> {
        Self::create_with(
            #[cfg(any(target_os = "macos", windows))]
            platform_decoder,
            enhanced,
            sample_rate,
            channels,
            limits,
        )
    }

    fn create_with(
        #[cfg(any(target_os = "macos", windows))] platform: PlatformFactory,
        enhanced: bool,
        sample_rate: u32,
        channels: u16,
        limits: Limits,
    ) -> Result<Self> {
        check_limits(sample_rate, channels, &limits)?;
        let backend = Self::backend(
            #[cfg(any(target_os = "macos", windows))]
            platform,
            enhanced,
            sample_rate,
            channels,
            limits,
        )?;
        Ok(Self {
            backend,
            sample_rate,
            channels,
            #[cfg(any(target_os = "macos", windows))]
            limits,
        })
    }

    /// The platform's decoder where it takes the stream, and the pure-Rust
    /// decoder otherwise.
    fn backend(
        #[cfg(any(target_os = "macos", windows))] platform: PlatformFactory,
        enhanced: bool,
        sample_rate: u32,
        channels: u16,
        limits: Limits,
    ) -> Result<Backend> {
        #[cfg(any(target_os = "macos", windows))]
        if let Ok(decoder) = platform(enhanced, sample_rate, channels) {
            return Ok(Backend::Platform(decoder));
        }
        if enhanced {
            return Ok(Backend::SoftwareEnhanced(SoftwareEac3Decoder::new(
                channels,
                sample_rate,
                limits,
            )?));
        }
        Ok(Backend::Software(SoftwareAc3Decoder::new(
            channels,
            sample_rate,
            limits,
        )?))
    }
}

fn check_limits(sample_rate: u32, channels: u16, limits: &Limits) -> Result<()> {
    if sample_rate > limits.max_sample_rate || channels > limits.max_audio_channels {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "AC-3 channels or sample rate exceed the configured limits",
        ));
    }
    Ok(())
}

impl AudioDecoder for NativeAc3Decoder {
    fn decode(
        &mut self,
        sample: &EncodedAudioSample,
        cancellation: &CancellationToken,
    ) -> Result<AudioBuffer> {
        if cancellation.is_canceled() {
            return Err(Error::new(ErrorKind::Canceled, "AC-3 decode canceled"));
        }
        let frames = sample.decoded_range.len();
        let packet_frames = ac3_packet_samples(&sample.data)?;
        if u64::from(packet_frames) != frames {
            return Err(Error::new(
                ErrorKind::MalformedMedia,
                format!(
                    "AC-3 packet decodes to {packet_frames} frames, not its indexed \
                     {frames}-frame interval"
                ),
            ));
        }
        match &mut self.backend {
            #[cfg(any(target_os = "macos", windows))]
            Backend::Platform(decoder) => {
                let mut samples = Vec::with_capacity(frames as usize * usize::from(self.channels));
                decoder.decode(&sample.data, frames as usize, &mut samples)?;
                AudioBuffer::new(
                    sample.decoded_range,
                    self.sample_rate,
                    self.channels,
                    samples,
                    &self.limits,
                )
            }
            Backend::Software(decoder) => decoder.decode(sample, cancellation),
            Backend::SoftwareEnhanced(decoder) => decoder.decode(sample, cancellation),
        }
    }

    fn reset(&mut self) -> Result<()> {
        match &mut self.backend {
            #[cfg(any(target_os = "macos", windows))]
            Backend::Platform(decoder) => decoder.reset(),
            Backend::Software(decoder) => decoder.reset(),
            Backend::SoftwareEnhanced(decoder) => decoder.reset(),
        }
    }
}

/// The platform path, through a stand-in decoder, so that it runs on a host
/// whose platform decoder refuses AC-3, such as GitHub's Windows Server
/// runners. `tests/native_ac3_decoder.rs` holds the real decoders to FFmpeg.
#[cfg(all(test, any(target_os = "macos", windows)))]
mod tests {
    use super::*;
    use crate::SampleRange;

    /// The `index`th packet of a stereo 48 kHz AC-3 stream: one 32 kb/s sync
    /// frame, whose header alone gives its 1536 frames. The stand-in decoders
    /// never read the rest.
    fn packet(index: u64) -> EncodedAudioSample {
        let mut data = vec![0; 128];
        // Sync word, CRC, 48 kHz at frmsizecod 0, bsid 8, and acmod 2.
        data[..7].copy_from_slice(&[0x0b, 0x77, 0, 0, 0x00, 0x40, 0x40]);
        let start = index * 1536;
        EncodedAudioSample {
            decoded_range: SampleRange::new(start, start + 1536).unwrap(),
            data,
        }
    }

    /// Writes each frame's index since the last reset on every channel, or
    /// with `fail_decode` refuses every packet.
    struct Fake {
        channels: usize,
        frames: usize,
        fail_decode: bool,
    }

    impl PlatformDecoder for Fake {
        fn decode(&mut self, _data: &[u8], frames: usize, out: &mut Vec<f32>) -> Result<()> {
            if self.fail_decode {
                return Err(Error::new(
                    ErrorKind::MalformedMedia,
                    "stand-in decode failure",
                ));
            }
            for _ in 0..frames {
                out.extend(std::iter::repeat_n(self.frames as f32, self.channels));
                self.frames += 1;
            }
            Ok(())
        }

        fn reset(&mut self) -> Result<()> {
            self.frames = 0;
            Ok(())
        }
    }

    fn fake(_enhanced: bool, _sample_rate: u32, channels: u16) -> Result<Box<dyn PlatformDecoder>> {
        Ok(Box::new(Fake {
            channels: usize::from(channels),
            frames: 0,
            fail_decode: false,
        }))
    }

    fn failing(
        _enhanced: bool,
        _sample_rate: u32,
        channels: u16,
    ) -> Result<Box<dyn PlatformDecoder>> {
        Ok(Box::new(Fake {
            channels: usize::from(channels),
            frames: 0,
            fail_decode: true,
        }))
    }

    fn refusing(
        _enhanced: bool,
        _sample_rate: u32,
        _channels: u16,
    ) -> Result<Box<dyn PlatformDecoder>> {
        Err(Error::new(ErrorKind::Unsupported, "stand-in refusal"))
    }

    /// A stream the platform takes decodes through it, into buffers over each
    /// packet's interval at the stream's rate and channels, and a reset
    /// reaches the platform decoder, which then counts frames from zero.
    #[test]
    fn platform_decoder_decodes_and_resets() {
        let mut decoder =
            NativeAc3Decoder::create_with(fake, false, 48_000, 2, Limits::default()).unwrap();
        assert!(!decoder.is_software());
        let token = CancellationToken::new();
        let first = decoder.decode(&packet(0), &token).unwrap();
        assert_eq!(first.range, packet(0).decoded_range);
        assert_eq!((first.sample_rate, first.channels), (48_000, 2));
        assert_eq!(first.samples.len(), 2 * 1536);
        assert_eq!(&first.samples[..4], &[0.0, 0.0, 1.0, 1.0]);
        let second = decoder.decode(&packet(1), &token).unwrap();
        assert_eq!(second.samples[0], 1536.0);
        decoder.reset().unwrap();
        let again = decoder.decode(&packet(1), &token).unwrap();
        assert_eq!(again.samples[0], 0.0);
    }

    /// The platform decoder's errors reach the caller.
    #[test]
    fn platform_decode_error_is_reported() {
        let mut decoder =
            NativeAc3Decoder::create_with(failing, false, 48_000, 2, Limits::default()).unwrap();
        let error = decoder
            .decode(&packet(0), &CancellationToken::new())
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia, "{error}");
    }

    /// The platform's buffers are held to the decoder's limits.
    #[test]
    fn platform_buffer_respects_the_allocation_limit() {
        let limits = Limits {
            max_allocation_bytes: 64,
            ..Limits::default()
        };
        let mut decoder = NativeAc3Decoder::create_with(fake, false, 48_000, 2, limits).unwrap();
        let error = decoder
            .decode(&packet(0), &CancellationToken::new())
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit, "{error}");
    }

    /// When the platform refuses a stream, AC-3 and E-AC-3 fall back to the
    /// pure-Rust decoders, which then decode and reset.
    #[test]
    fn platform_refusal_falls_back_to_software() {
        let mut decoder =
            NativeAc3Decoder::create_with(refusing, false, 48_000, 2, Limits::default()).unwrap();
        assert!(decoder.is_software());
        // The synthetic packet carries no audio blocks, so the pure-Rust
        // decoder refuses it; what matters is that it, not the platform, did.
        let refused = decoder.decode(&packet(0), &CancellationToken::new());
        assert!(
            refused.is_err_and(|error| !error.to_string().contains("stand-in")),
            "the pure-Rust decoder handles the packet"
        );
        decoder.reset().unwrap();
        let mut decoder =
            NativeAc3Decoder::create_with(refusing, true, 48_000, 6, Limits::default()).unwrap();
        assert!(decoder.is_software());
        let refused = decoder.decode(&packet(0), &CancellationToken::new());
        assert!(
            refused.is_err_and(|error| !error.to_string().contains("stand-in")),
            "the pure-Rust decoder handles the packet"
        );
        decoder.reset().unwrap();
    }
}

#[cfg(test)]
mod accessor_tests {
    use super::*;

    /// A decoder reports the stream's own sample rate and channel count,
    /// whichever backend took the stream.
    #[test]
    fn decoder_reports_the_stream_rate_and_channels() {
        let decoder = NativeAc3Decoder::create(false, 44_100, 2, Limits::default()).unwrap();
        assert_eq!((decoder.sample_rate(), decoder.channels()), (44_100, 2));
        let decoder = NativeAc3Decoder::create(true, 32_000, 6, Limits::default()).unwrap();
        assert_eq!((decoder.sample_rate(), decoder.channels()), (32_000, 6));
    }
}
