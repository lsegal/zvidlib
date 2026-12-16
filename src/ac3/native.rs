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
use zvidlib_ac3_decoder::SoftwareAc3Decoder;

/// AC-3 and E-AC-3 decoder: AudioToolbox on macOS, Media Foundation's Dolby
/// decoder on Windows, and zvidlib's own pure-Rust AC-3 decoder on every
/// other target and wherever the platform's decoder refuses an AC-3 stream.
///
/// Decodes a track's main program, its dependent substreams' extra channels
/// included, at the stream's own sample rate and channel count, up to 5.1 for
/// AC-3 and 7.1 for E-AC-3. E-AC-3 decodes only through a platform decoder,
/// so elsewhere creating an E-AC-3 decoder reports [`ErrorKind::Unsupported`].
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
}

/// The platform decoder [`NativeAc3Decoder`] drives: AudioToolbox's or Media
/// Foundation's. A trait so the unit tests can stand in for it on a host
/// whose platform refuses the stream, such as Windows Server.
#[cfg(any(target_os = "macos", windows))]
trait PlatformDecoder {
    /// Decodes one packet's `frames` frames, interleaved, onto `out`.
    fn decode(&mut self, data: &[u8], frames: usize, out: &mut Vec<f32>) -> Result<()>;
    fn reset(&mut self) -> Result<()>;
}

#[cfg(any(target_os = "macos", windows))]
impl PlatformDecoder for backend::Decoder {
    fn decode(&mut self, data: &[u8], frames: usize, out: &mut Vec<f32>) -> Result<()> {
        backend::Decoder::decode(self, data, frames, out)
    }

    fn reset(&mut self) -> Result<()> {
        backend::Decoder::reset(self)
    }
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

    /// Whether this decoder runs zvidlib's pure-Rust AC-3 decoder rather
    /// than the platform's.
    pub fn is_software(&self) -> bool {
        matches!(self.backend, Backend::Software(_))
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
    /// decoder for AC-3 otherwise.
    fn backend(
        #[cfg(any(target_os = "macos", windows))] platform: PlatformFactory,
        enhanced: bool,
        sample_rate: u32,
        channels: u16,
        limits: Limits,
    ) -> Result<Backend> {
        #[cfg(any(target_os = "macos", windows))]
        let platform = match platform(enhanced, sample_rate, channels) {
            Ok(decoder) => return Ok(Backend::Platform(decoder)),
            Err(error) => error,
        };
        #[cfg(not(any(target_os = "macos", windows)))]
        let platform = Error::new(
            ErrorKind::Unsupported,
            "E-AC-3 decodes only on macOS, through AudioToolbox, and on Windows, through Media \
             Foundation",
        );
        if enhanced {
            return Err(platform);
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
        }
    }

    fn reset(&mut self) -> Result<()> {
        match &mut self.backend {
            #[cfg(any(target_os = "macos", windows))]
            Backend::Platform(decoder) => decoder.reset(),
            Backend::Software(decoder) => decoder.reset(),
        }
    }
}

/// The platform path, through a stand-in decoder, so that it runs on a host
/// whose platform decoder refuses AC-3, such as GitHub's Windows Server
/// runners. `tests/native_ac3_decoder.rs` holds the real decoders to FFmpeg.
#[cfg(all(test, any(target_os = "macos", windows)))]
mod tests {
    use super::*;
    use crate::io::MemorySource;
    use crate::{Mp4Demuxer, Mp4DemuxerOptions, TrackKind};
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    fn block_on<F: Future>(future: F) -> F::Output {
        let mut future = std::pin::pin!(future);
        let mut context = Context::from_waker(Waker::noop());
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
        }
    }

    /// The stereo 48 kHz AC-3 fixture's packets.
    fn packets() -> Vec<EncodedAudioSample> {
        let bytes = include_bytes!(
            "../../crates/zvidlib-container/tests/fixtures/dolby/ac3_stereo_48k.mp4"
        );
        let source = MemorySource::new(bytes.to_vec());
        let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = movie
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Audio)
            .expect("an audio track");
        block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap()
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
        let packets = packets();
        let token = CancellationToken::new();
        let first = decoder.decode(&packets[0], &token).unwrap();
        assert_eq!(first.range, packets[0].decoded_range);
        assert_eq!((first.sample_rate, first.channels), (48_000, 2));
        assert_eq!(first.samples.len(), 2 * 1536);
        assert_eq!(&first.samples[..4], &[0.0, 0.0, 1.0, 1.0]);
        let second = decoder.decode(&packets[1], &token).unwrap();
        assert_eq!(second.samples[0], 1536.0);
        decoder.reset().unwrap();
        let again = decoder.decode(&packets[1], &token).unwrap();
        assert_eq!(again.samples[0], 0.0);
    }

    /// The platform decoder's errors reach the caller.
    #[test]
    fn platform_decode_error_is_reported() {
        let mut decoder =
            NativeAc3Decoder::create_with(failing, false, 48_000, 2, Limits::default()).unwrap();
        let error = decoder
            .decode(&packets()[0], &CancellationToken::new())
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
            .decode(&packets()[0], &CancellationToken::new())
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit, "{error}");
    }

    /// When the platform refuses a stream, AC-3 falls back to the pure-Rust
    /// decoder and E-AC-3 reports the platform's refusal.
    #[test]
    fn platform_refusal_falls_back_for_ac3_only() {
        let decoder =
            NativeAc3Decoder::create_with(refusing, false, 48_000, 2, Limits::default()).unwrap();
        assert!(decoder.is_software());
        let Err(error) =
            NativeAc3Decoder::create_with(refusing, true, 48_000, 6, Limits::default())
        else {
            panic!("an E-AC-3 decoder the platform refused");
        };
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
        assert!(error.to_string().contains("stand-in refusal"), "{error}");
    }
}
