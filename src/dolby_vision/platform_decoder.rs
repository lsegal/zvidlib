//! [`DolbyVisionDecoderFactory`]: the decoder factory for a Dolby Vision
//! track, which opens the platform's Dolby Vision decoder where the platform
//! reports one and the crate's pure-Rust decoder otherwise.

use super::platform::{Candidate, DolbyVisionDecodePath, select};
use crate::codec::{
    CancellationToken, CodecImplementation, CodecSupport, DecodedVideoFrame, EncodedVideoSample,
    VideoDecoder, VideoDecoderConfig, VideoDecoderFactory,
};
use crate::{Codec, DolbyVisionConfig, Error, ErrorKind, HardwarePreference, Limits, Result};

/// Returns the decoder factory for a track whose Dolby Vision configuration
/// record is `config`, such as [`crate::Track::dolby_vision`].
///
/// With `HardwarePreference::Prefer` or `Require`, a profile 8 HEVC track
/// opens on VideoToolbox's Dolby Vision decoder on macOS, or on a Media
/// Foundation Dolby Vision decoder MFT on Windows, where the platform reports
/// one (see [`DolbyVisionDecodePath`]); the platform's pictures are read back
/// as 10-bit 4:2:0 and returned as `Yuv420p10` or `Rgba8`, as the pure-Rust
/// HEVC decoder returns them. Everything else, and any platform decoder that
/// fails to open, falls back to the pure-Rust decoder for the base layer's
/// codec, with profile 5 reconstruction for HEVC; `Require` refuses the track
/// instead. `Avoid` always decodes in pure Rust.
///
/// A platform decoder can accept a track and still fail on its first samples:
/// VideoToolbox's Dolby Vision decoder, for one, fails a stream whose samples
/// carry no RPU. Until a platform decoder has returned its first picture, the
/// [`DolbyVisionDecoder`] keeps the samples submitted to it, and on such a
/// failure switches to the pure-Rust decoder and replays them, so the caller
/// sees no error (except under `Require`, which reports it).
/// [`DolbyVisionDecoder::path`] reports the path the pictures come from.
pub fn dolby_vision_video_decoder_factory(config: DolbyVisionConfig) -> DolbyVisionDecoderFactory {
    DolbyVisionDecoderFactory { config }
}

/// The decoder factory [`dolby_vision_video_decoder_factory`] returns.
#[derive(Clone, Copy, Debug)]
pub struct DolbyVisionDecoderFactory {
    config: DolbyVisionConfig,
}

impl DolbyVisionDecoderFactory {
    /// The Dolby Vision configuration record the factory decodes for.
    pub fn config(&self) -> DolbyVisionConfig {
        self.config
    }

    /// Opens a decoder for `configuration`, on the path
    /// [`DolbyVisionDecoder::path`] reports.
    pub fn open(
        &self,
        configuration: &VideoDecoderConfig,
        limits: &Limits,
    ) -> Result<DolbyVisionDecoder> {
        let selected = select(
            &self.config,
            configuration.codec,
            configuration.hardware,
            platform_candidates(&self.config, configuration, limits),
            || pure_rust(configuration, limits),
        )?;
        let platform = selected.path.is_platform();
        Ok(DolbyVisionDecoder {
            inner: selected.decoder,
            path: selected.path,
            configuration: configuration.clone(),
            limits: *limits,
            replay: platform.then(Replay::default),
            output_wanted: true,
        })
    }

    /// The path [`Self::open`] would try first for `configuration`: the
    /// first platform path that takes the track and reports Dolby Vision
    /// decoding, or the pure-Rust path. A platform decoder that then fails to
    /// open still falls back.
    pub fn decode_path(&self, configuration: &VideoDecoderConfig) -> DolbyVisionDecodePath {
        if configuration.hardware == HardwarePreference::Avoid {
            return DolbyVisionDecodePath::PureRust;
        }
        let dimensions = configuration.coded_dimensions;
        platform_probes()
            .into_iter()
            .find(|&(path, reports)| {
                path.takes(&self.config, configuration.codec) && reports(dimensions)
            })
            .map_or(DolbyVisionDecodePath::PureRust, |(path, _)| path)
    }
}

impl VideoDecoderFactory for DolbyVisionDecoderFactory {
    fn capability(&self, configuration: &VideoDecoderConfig) -> CodecSupport {
        let software = VideoDecoderConfig {
            hardware: HardwarePreference::Avoid,
            ..configuration.clone()
        };
        let base = match base_factory(configuration.codec) {
            Ok(factory) => factory.capability(&software),
            Err(_) => return CodecSupport::UnsupportedCodec,
        };
        if self.decode_path(configuration).is_platform() {
            if let CodecSupport::Supported { .. } = base {
                return CodecSupport::Supported {
                    implementation: CodecImplementation::Hardware,
                };
            }
        }
        if configuration.hardware == HardwarePreference::Require
            && matches!(base, CodecSupport::Supported { .. })
        {
            return CodecSupport::HardwareUnavailable;
        }
        base
    }

    fn create(
        &self,
        configuration: &VideoDecoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn VideoDecoder>> {
        self.open(configuration, limits)
            .map(|decoder| Box::new(decoder) as Box<dyn VideoDecoder>)
    }
}

/// The most samples a platform decoder that has not returned a picture yet
/// is followed by, for a replay through the pure-Rust decoder: past it, or
/// past the allocation limit, the platform decoder is committed to.
const MAX_REPLAY_SAMPLES: usize = 64;

/// The samples submitted to a platform decoder since it was opened or reset,
/// kept until it returns its first picture.
#[derive(Default)]
struct Replay {
    samples: Vec<EncodedVideoSample>,
    bytes: u64,
}

/// A decoder [`DolbyVisionDecoderFactory::open`] opens: a platform Dolby
/// Vision decoder, or the pure-Rust decoder it falls back to.
pub struct DolbyVisionDecoder {
    inner: Box<dyn VideoDecoder>,
    path: DolbyVisionDecodePath,
    configuration: VideoDecoderConfig,
    limits: Limits,
    /// While a platform decoder has returned no picture: what to replay on
    /// the pure-Rust decoder should it fail. `None` once committed.
    replay: Option<Replay>,
    output_wanted: bool,
}

impl DolbyVisionDecoder {
    /// The path this decoder's pictures come from. It changes from a
    /// platform path to [`DolbyVisionDecodePath::PureRust`] if the platform
    /// decoder fails before its first picture.
    pub fn path(&self) -> DolbyVisionDecodePath {
        self.path
    }

    fn remember(&mut self, sample: &EncodedVideoSample) {
        let Some(replay) = &mut self.replay else {
            return;
        };
        let bytes = replay.bytes + sample.data.len() as u64;
        if replay.samples.len() >= MAX_REPLAY_SAMPLES || bytes > self.limits.max_allocation_bytes {
            self.replay = None;
            return;
        }
        replay.bytes = bytes;
        replay.samples.push(sample.clone());
    }

    /// What a platform decoder's call returned: its frames, committing to it
    /// once it returns one; or, for a failure before that, the frames of the
    /// pure-Rust decoder it switches to, with the kept samples replayed.
    fn settle(
        &mut self,
        result: Result<Vec<DecodedVideoFrame>>,
        cancellation: &CancellationToken,
        drain: bool,
    ) -> Result<Vec<DecodedVideoFrame>> {
        match result {
            Ok(frames) => {
                if !frames.is_empty() {
                    self.replay = None;
                }
                Ok(frames)
            }
            Err(error)
                if self.replay.is_some()
                    && error.kind() != ErrorKind::Canceled
                    && self.configuration.hardware != HardwarePreference::Require =>
            {
                let replay = self.replay.take().expect("checked above");
                let mut inner = pure_rust(&self.configuration, &self.limits)?;
                inner.set_output_wanted(self.output_wanted);
                self.inner = inner;
                self.path = DolbyVisionDecodePath::PureRust;
                let mut frames = Vec::new();
                for sample in &replay.samples {
                    frames.extend(self.inner.submit(sample, cancellation)?);
                }
                if drain {
                    frames.extend(self.inner.drain(cancellation)?);
                }
                Ok(frames)
            }
            Err(error) => Err(error),
        }
    }
}

impl VideoDecoder for DolbyVisionDecoder {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        self.remember(sample);
        let result = self.inner.submit(sample, cancellation);
        self.settle(result, cancellation, false)
    }

    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        let result = self.inner.drain(cancellation);
        self.settle(result, cancellation, true)
    }

    fn reset(&mut self) -> Result<()> {
        self.inner.reset()?;
        if let Some(replay) = &mut self.replay {
            *replay = Replay::default();
        }
        Ok(())
    }

    fn set_output_wanted(&mut self, wanted: bool) {
        self.output_wanted = wanted;
        self.inner.set_output_wanted(wanted);
    }
}

/// The crate's own decoder for the base layer's codec, in pure Rust.
fn pure_rust(configuration: &VideoDecoderConfig, limits: &Limits) -> Result<Box<dyn VideoDecoder>> {
    let software = VideoDecoderConfig {
        hardware: HardwarePreference::Avoid,
        ..configuration.clone()
    };
    base_factory(configuration.codec)?.create(&software, limits)
}

fn base_factory(codec: Codec) -> Result<Box<dyn VideoDecoderFactory>> {
    match codec {
        Codec::Hevc => Ok(Box::new(crate::native_hevc_video_decoder_factory())),
        #[cfg(feature = "av1-decoder")]
        Codec::Av1 => Ok(Box::new(crate::native_av1_video_decoder_factory())),
        #[cfg(feature = "h264-decoder")]
        Codec::H264 => Ok(Box::new(crate::native_h264_video_decoder_factory())),
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "a Dolby Vision base layer is HEVC, AV1 or H.264, each with its <codec>-decoder \
             Cargo feature",
        )),
    }
}

/// Each platform path this target builds, with the probe for whether the
/// platform reports Dolby Vision decoding at a size, in the order they are
/// tried.
type Probe = fn(crate::VideoDimensions) -> bool;

fn platform_probes() -> Vec<(DolbyVisionDecodePath, Probe)> {
    vec![
        #[cfg(all(feature = "hardware", target_os = "macos"))]
        (
            DolbyVisionDecodePath::VideoToolbox,
            zvidlib_hardware::videotoolbox::is_dolby_vision_available as Probe,
        ),
        #[cfg(all(feature = "hardware", windows))]
        (
            DolbyVisionDecodePath::MediaFoundation,
            zvidlib_hardware::windows_mf::is_dolby_vision_available as Probe,
        ),
    ]
}

/// The platform paths this target builds, probed only for a track they
/// take.
#[allow(unused_variables)]
fn platform_candidates<'a>(
    config: &'a DolbyVisionConfig,
    configuration: &'a VideoDecoderConfig,
    limits: &'a Limits,
) -> Vec<Candidate<'a, Box<dyn VideoDecoder>>> {
    platform_probes()
        .into_iter()
        .map(|(path, reports)| {
            // Probing loads the platform decoder, so a track the path never
            // takes, or a preference that rules it out, skips the probe.
            let reported = configuration.hardware != HardwarePreference::Avoid
                && path.takes(config, configuration.codec)
                && reports(configuration.coded_dimensions);
            Candidate {
                path,
                reported,
                open: Box::new(move || open_platform(config, configuration, limits))
                    as Box<dyn FnOnce() -> Result<Box<dyn VideoDecoder>> + 'a>,
            }
        })
        .collect()
}

#[cfg_attr(
    not(all(feature = "hardware", any(target_os = "macos", windows))),
    allow(dead_code)
)]
fn open_platform(
    config: &DolbyVisionConfig,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<Box<dyn VideoDecoder>> {
    if configuration.configuration.len() as u64 > limits.max_allocation_bytes {
        return Err(Error::new(
            ErrorKind::ResourceLimit,
            "HEVC configuration exceeds the allocation limit",
        ));
    }
    let payload = zvidlib_core::avc_config::configuration_record_payload(
        &configuration.configuration,
        "hvcC",
        "HEVC",
    )?;
    let record = zvidlib_hevc_syntax::hvcc::parse_hvcc(payload).map_err(|error| {
        Error::new(
            ErrorKind::MalformedMedia,
            format!("invalid hvcC configuration: {error}"),
        )
    })?;
    #[cfg(all(feature = "hardware", target_os = "macos"))]
    {
        zvidlib_hardware::videotoolbox::create_dolby_vision(
            configuration,
            limits,
            &record,
            config.box_type(),
            &config.to_record()?,
        )
    }
    #[cfg(all(feature = "hardware", windows))]
    {
        let _ = config;
        zvidlib_hardware::windows_mf::create_dolby_vision(configuration, limits, &record)
    }
    #[cfg(not(all(feature = "hardware", any(target_os = "macos", windows))))]
    {
        let _ = (config, record);
        Err(Error::new(
            ErrorKind::Unsupported,
            "this target has no platform Dolby Vision decoder",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::MemorySource;
    use crate::{Mp4Demuxer, Mp4DemuxerOptions, PixelFormat, Track};
    use std::task::{Context, Poll, Waker};

    fn ready<F: std::future::Future>(future: F) -> F::Output {
        let mut context = Context::from_waker(Waker::noop());
        match std::pin::pin!(future).poll(&mut context) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("an in-memory read suspended"),
        }
    }

    fn fixture() -> (Track, Vec<EncodedVideoSample>, VideoDecoderConfig) {
        let source = MemorySource::new(
            include_bytes!("../../tests/fixtures/dolby_vision/dv_p81_hevc.mp4").to_vec(),
        );
        let demuxer = ready(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = demuxer.tracks[0].clone();
        let samples = ready(track.to_encoded_video_samples(&source, &Limits::default())).unwrap();
        let configuration = VideoDecoderConfig {
            codec: track.codec,
            profile: crate::CodecProfile::HevcMain10,
            coded_dimensions: track.dimensions.unwrap(),
            output_format: PixelFormat::Yuv420p10,
            color_range: crate::ColorRange::Limited,
            hardware: HardwarePreference::Prefer,
            configuration: track.decoder_config.clone(),
        };
        (track, samples, configuration)
    }

    /// A platform decoder that accepts `accepted` samples, returning no
    /// picture, and then fails every call.
    struct FailingPlatform {
        accepted: usize,
    }

    impl VideoDecoder for FailingPlatform {
        fn submit(
            &mut self,
            _: &EncodedVideoSample,
            _: &CancellationToken,
        ) -> Result<Vec<DecodedVideoFrame>> {
            if self.accepted == 0 {
                return Err(Error::new(ErrorKind::Codec, "OSStatus -12704"));
            }
            self.accepted -= 1;
            Ok(Vec::new())
        }

        fn drain(&mut self, _: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
            Err(Error::new(ErrorKind::Codec, "drain failed"))
        }

        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
    }

    fn platform(configuration: &VideoDecoderConfig, accepted: usize) -> DolbyVisionDecoder {
        DolbyVisionDecoder {
            inner: Box::new(FailingPlatform { accepted }),
            path: DolbyVisionDecodePath::VideoToolbox,
            configuration: configuration.clone(),
            limits: Limits::default(),
            replay: Some(Replay::default()),
            output_wanted: true,
        }
    }

    fn decode_all(
        decoder: &mut DolbyVisionDecoder,
        samples: &[EncodedVideoSample],
    ) -> Result<Vec<DecodedVideoFrame>> {
        let cancellation = CancellationToken::new();
        let mut frames = Vec::new();
        for sample in samples {
            frames.extend(decoder.submit(sample, &cancellation)?);
        }
        frames.extend(decoder.drain(&cancellation)?);
        frames.sort_by_key(|decoded| decoded.presentation_index);
        Ok(frames)
    }

    #[test]
    fn a_platform_decoder_failing_before_its_first_picture_falls_back_to_pure_rust() {
        let (_, samples, configuration) = fixture();
        let reference = decode_all(
            &mut DolbyVisionDecoder {
                inner: pure_rust(&configuration, &Limits::default()).unwrap(),
                path: DolbyVisionDecodePath::PureRust,
                configuration: configuration.clone(),
                limits: Limits::default(),
                replay: None,
                output_wanted: true,
            },
            &samples,
        )
        .unwrap();
        assert_eq!(reference.len(), samples.len());
        // Failing on the first sample, on a later one, and only at drain.
        for accepted in [0, 2, samples.len()] {
            let mut decoder = platform(&configuration, accepted);
            let frames = decode_all(&mut decoder, &samples).unwrap();
            assert_eq!(
                decoder.path(),
                DolbyVisionDecodePath::PureRust,
                "{accepted}"
            );
            assert_eq!(frames, reference, "{accepted}");
        }
    }

    #[test]
    fn require_and_committed_platform_decoders_report_the_failure() {
        let (_, samples, mut configuration) = fixture();
        configuration.hardware = HardwarePreference::Require;
        let mut decoder = platform(&configuration, 0);
        assert_eq!(
            decode_all(&mut decoder, &samples).unwrap_err().kind(),
            ErrorKind::Codec
        );
        assert_eq!(decoder.path(), DolbyVisionDecodePath::VideoToolbox);

        // Past the replay budget the platform decoder is committed to.
        configuration.hardware = HardwarePreference::Prefer;
        let mut decoder = platform(&configuration, usize::MAX);
        decoder.limits.max_allocation_bytes = 1;
        assert_eq!(
            decode_all(&mut decoder, &samples).unwrap_err().kind(),
            ErrorKind::Codec
        );
        assert!(decoder.replay.is_none());
    }

    #[test]
    fn a_cancellation_is_not_a_platform_failure() {
        let (_, samples, configuration) = fixture();
        let mut decoder = platform(&configuration, usize::MAX);
        decoder.inner = Box::new(Canceling);
        let error = decoder
            .submit(&samples[0], &CancellationToken::new())
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Canceled);
        assert_eq!(decoder.path(), DolbyVisionDecodePath::VideoToolbox);
        decoder.reset().unwrap();
        assert!(decoder.replay.as_ref().unwrap().samples.is_empty());
        decoder.set_output_wanted(false);
        assert!(!decoder.output_wanted);
    }

    struct Canceling;

    impl VideoDecoder for Canceling {
        fn submit(
            &mut self,
            _: &EncodedVideoSample,
            _: &CancellationToken,
        ) -> Result<Vec<DecodedVideoFrame>> {
            Err(Error::new(ErrorKind::Canceled, "codec operation canceled"))
        }

        fn drain(&mut self, _: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
            Ok(Vec::new())
        }

        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn the_factory_opens_the_pure_rust_path_under_avoid() {
        let (track, samples, mut configuration) = fixture();
        configuration.hardware = HardwarePreference::Avoid;
        let factory = dolby_vision_video_decoder_factory(track.dolby_vision.unwrap());
        assert_eq!(
            factory.decode_path(&configuration),
            DolbyVisionDecodePath::PureRust
        );
        assert_eq!(
            factory.capability(&configuration),
            CodecSupport::Supported {
                implementation: CodecImplementation::Software
            }
        );
        let mut decoder = factory.create(&configuration, &Limits::default()).unwrap();
        let cancellation = CancellationToken::new();
        let mut count = 0;
        for sample in &samples {
            count += decoder.submit(sample, &cancellation).unwrap().len();
        }
        count += decoder.drain(&cancellation).unwrap().len();
        assert_eq!(count, samples.len());

        configuration.codec = Codec::Vp9;
        assert_eq!(
            factory.capability(&configuration),
            CodecSupport::UnsupportedCodec
        );
        assert!(factory.open(&configuration, &Limits::default()).is_err());
    }
}
