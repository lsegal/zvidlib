//! Opening an MP4 or WebM for on-demand playback, shared by the native
//! [`crate::OnDemandPlayer`] and the browser's `OnDemandPlayback` (issues #689
//! and #685).
//!
//! Both open the input through `crate::container::open_media`, whichever
//! container it is, and read only its header and index up front and then the
//! compressed samples playback reaches, through a [`TrackSampleLoader`] per
//! track bounded by a byte budget. What they share is how a track becomes a source the
//! [`crate::PlaybackController`] plays: which of the crate's decoders a video
//! track opens on and with what configuration, how an audio track's packets
//! are indexed and how many of them a read decodes ahead, and the silence that
//! stands in for an input with no audio track.

use crate::audio::AudioPacketProvider;
use crate::av1::{Av1CodecConfigurationRecord, Av1Obu, Av1Parser};
use crate::codec::{
    CancellationToken, CodecProfile, EncodedVideoSample, ExactFrameReader, HardwarePreference,
    VideoDecoderConfig, VideoDecoderFactory,
};
use crate::codec_config::derive_codec_string;
use crate::io::{ByteSource, IoFuture};
use crate::media::{
    AudioBuffer, Codec, ColorDescription, ColorRange, PixelFormat, VideoDimensions,
};
use crate::playback::{OnDemandVideoSource, PlaybackAudioSource, PrefetchAudioSource};
use crate::timeline::{FrameIndex, SampleRange};
use crate::track::Track;
use crate::{
    Error, ErrorKind, FLAC_PREROLL_PACKETS, Limits, OPUS_PREROLL_SAMPLES,
    PrefetchedAudioPacketProvider, Result, TrackSampleLoader, VORBIS_PREROLL_PACKETS,
};

/// The compressed video a playback may hold when the caller does not say:
/// several seconds of a 1080p stream, and room for its largest key frames.
pub(crate) const DEFAULT_VIDEO_BUDGET_BYTES: u64 = 16 * 1024 * 1024;

/// The compressed audio a playback may hold when the caller does not say: well
/// over a minute of ordinary AAC.
pub(crate) const DEFAULT_AUDIO_BUDGET_BYTES: u64 = 1024 * 1024;

/// Decode-order video samples a prefetch loads past the ones the current frame
/// needs, so the frames after it play without reporting anything missing.
pub(crate) const VIDEO_READAHEAD_SAMPLES: usize = 24;

/// Audio packets a prefetch loads past the ones it decodes.
pub(crate) const AUDIO_READAHEAD_PACKETS: usize = 16;

/// The ticks per second of the clock that times an input with no audio track,
/// standing in for an audio sample rate.
pub(crate) const VIDEO_ONLY_CLOCK_RATE: u32 = 48_000;

/// The page size an input's container header and index are read through. A
/// WebM's index is every block's header, a few bytes each, so a page combines
/// the headers of the blocks near each other into one request instead of two
/// requests a block (issue #685).
pub(crate) const INDEX_PAGE_BYTES: u64 = 4 * 1024;

/// The index pages held at once. An index is read front to back, a span at a
/// time for a cued WebM (issue #692), so only the pages around the read in
/// progress are worth keeping.
pub(crate) const INDEX_CACHE_BYTES: u64 = 64 * 1024;

/// How many AAC access units an audio read decodes ahead of the first it
/// needs. Each AAC frame overlaps the one before it, so one is enough; the
/// second covers the decoder's own start-up.
pub(crate) const AAC_PREROLL_PACKETS: usize = 2;

// How many AC-3 or E-AC-3 packets a read decodes ahead of the first it needs.
pub(crate) use crate::ac3::AC3_PREROLL_PACKETS;

/// `video` decoded on the crate's own decoder from samples a fresh
/// [`TrackSampleLoader`] of `budget_bytes` loads on demand from `source`.
///
/// Reads only an AV1 or VP9 track's first sample, whose color range the
/// decoder is configured with when the track's configuration record does not
/// say.
pub(crate) async fn crate_video_source<S: ByteSource>(
    video: &Track,
    source: S,
    budget_bytes: u64,
    hardware: HardwarePreference,
    limits: Limits,
) -> Result<OnDemandVideoSource<S>> {
    // Before any read, so a budget that cannot hold the largest sample is
    // refused without one.
    let loader = TrackSampleLoader::new(video.clone(), source, budget_bytes)?;
    let decoding = VideoDecoding::open(video, loader.source(), hardware, limits).await?;
    decoding.source(loader)
}

/// The crate's decoder for a video track and the configuration it decodes the
/// track with, chosen once when the input opens, from which a reader is built
/// over any loader of the track's samples: the whole track's, or one cue
/// span's of a lazily indexed WebM (issue #692).
pub(crate) struct VideoDecoding {
    factory: Box<dyn VideoDecoderFactory>,
    configuration: VideoDecoderConfig,
    /// The track's [`Track::coded_color_description`], which every frame
    /// is tagged with.
    color_description: Option<ColorDescription>,
    limits: Limits,
}

impl VideoDecoding {
    /// The decoder for `video`, whose first sample - read from `source`, for
    /// an AV1 or VP9 track only - is the stream's first.
    pub(crate) async fn open<S: ByteSource>(
        video: &Track,
        source: &S,
        hardware: HardwarePreference,
        limits: Limits,
    ) -> Result<Self> {
        let dimensions = video.dimensions.ok_or_else(|| {
            Error::new(ErrorKind::MalformedMedia, "video track has no dimensions")
        })?;
        let derived = derive_codec_string(video.codec, &video.decoder_config)?;
        let mut leading = Vec::new();
        if matches!(video.codec, Codec::Av1 | Codec::Vp9) {
            let first = video.samples.first().ok_or_else(|| {
                Error::new(ErrorKind::MalformedMedia, "video track contains no samples")
            })?;
            let mut data = vec![0_u8; first.size as usize];
            video.read_sample_into(source, 0, &mut data).await?;
            leading.push(EncodedVideoSample {
                presentation_index: FrameIndex(0),
                random_access: first.is_sync,
                data,
            });
        }
        let (factory, configuration) = crate_video_decoder(
            video,
            derived.profile,
            dimensions,
            &leading,
            hardware,
            &limits,
        )?;
        Ok(Self {
            factory,
            configuration,
            color_description: video.coded_color_description(),
            limits,
        })
    }

    /// The track `loader` loads, decoded on demand.
    pub(crate) fn source<S: ByteSource>(
        &self,
        loader: TrackSampleLoader<S>,
    ) -> Result<OnDemandVideoSource<S>> {
        let reader = ExactFrameReader::from_provider(
            self.factory.as_ref(),
            self.configuration.clone(),
            Box::new(loader.sample_provider()?),
            self.limits,
        )?
        .with_color_description(self.color_description);
        Ok(OnDemandVideoSource::new(
            reader,
            loader,
            VIDEO_READAHEAD_SAMPLES,
        ))
    }
}

/// The packets of the loader's AAC, Opus, Vorbis, FLAC, ALAC, MP3, PCM, AC-3
/// or E-AC-3 track, indexed without reading them, and how many of them a read
/// decodes ahead of the first it needs. Reads no packet but an Opus track's
/// last, whose first bytes give its length, and an AC-3 or E-AC-3 track's
/// first, whose sync frames give every packet's; a Vorbis track's intervals
/// come from the first bytes the WebM demuxer recorded. Fails with
/// [`ErrorKind::ResourceLimit`] if the loader's
/// budget cannot hold a packet together with its preroll packets.
pub(crate) async fn audio_packets<S: ByteSource>(
    loader: &TrackSampleLoader<S>,
) -> Result<(PrefetchedAudioPacketProvider, usize)> {
    let (packets, preroll) = match loader.track().codec {
        Codec::Opus => {
            let packets = loader.opus_packet_provider().await?;
            let preroll = opus_preroll_packets(&packets);
            (packets, preroll)
        }
        Codec::Aac => (loader.aac_packet_provider()?, AAC_PREROLL_PACKETS),
        Codec::Vorbis => (loader.vorbis_packet_provider()?, VORBIS_PREROLL_PACKETS),
        Codec::Flac => (loader.flac_packet_provider()?, FLAC_PREROLL_PACKETS),
        Codec::Alac => (loader.alac_packet_provider()?, crate::ALAC_PREROLL_PACKETS),
        Codec::Mp3 => (
            loader.mp3_packet_provider()?,
            loader.track().mp3_preroll_packets(),
        ),
        Codec::Pcm => (loader.pcm_packet_provider()?, crate::PCM_PREROLL_PACKETS),
        Codec::Ac3 | Codec::Eac3 => (loader.ac3_packet_provider().await?, AC3_PREROLL_PACKETS),
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "on-demand playback supports AAC, Opus, Vorbis, FLAC, ALAC, MP3, PCM, AC-3 and E-AC-3 \
                 audio tracks",
            ));
        }
    };
    // A budget that cannot hold a packet with its preroll would load the same
    // prefix of a read's packets on every prefetch, forever (issue #694).
    loader.check_audio_budget(&packets, preroll)?;
    Ok((packets, preroll))
}

/// How many packets an Opus read decodes ahead of the first one it needs:
/// enough to cover [`OPUS_PREROLL_SAMPLES`] even at the track's shortest
/// packet, as [`crate::opus_preroll_packets`] counts for packets in memory.
fn opus_preroll_packets(packets: &PrefetchedAudioPacketProvider) -> usize {
    let shortest = (0..packets.len())
        .map(|index| packets.decoded_range(index).len())
        .filter(|&length| length > 0)
        .min()
        .unwrap_or(u64::from(OPUS_PREROLL_SAMPLES));
    usize::try_from(u64::from(OPUS_PREROLL_SAMPLES).div_ceil(shortest)).unwrap_or(usize::MAX)
}

/// Silence for as long as the video lasts, standing in for the audio of an
/// input that has none, so the controller's clock runs over the whole video.
pub(crate) struct SilentAudioSource {
    pub(crate) sample_rate: u32,
    pub(crate) length: u64,
    pub(crate) limits: Limits,
}

impl PlaybackAudioSource for SilentAudioSource {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn presentation_length(&self) -> u64 {
        self.length
    }

    fn read(&mut self, range: SampleRange, _: &CancellationToken) -> Result<AudioBuffer> {
        AudioBuffer::new(
            range,
            self.sample_rate,
            1,
            vec![0.0; range.len() as usize],
            &self.limits,
        )
    }

    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
}

impl PrefetchAudioSource for SilentAudioSource {
    fn prefetch(&mut self, _: SampleRange) -> IoFuture<'_, ()> {
        Box::pin(async { Ok(()) })
    }
}

/// The crate's own decoder for `codec`.
fn decoder_factory(codec: Codec) -> Result<Box<dyn VideoDecoderFactory>> {
    match codec {
        #[cfg(feature = "h264-decoder")]
        Codec::H264 => Ok(Box::new(crate::native_h264_video_decoder_factory())),
        #[cfg(feature = "hevc-decoder")]
        Codec::Hevc => Ok(Box::new(crate::native_hevc_video_decoder_factory())),
        #[cfg(feature = "av1-decoder")]
        Codec::Av1 => Ok(Box::new(crate::native_av1_video_decoder_factory())),
        #[cfg(feature = "vp8-decoder")]
        Codec::Vp8 => Ok(Box::new(crate::native_vp8_video_decoder_factory())),
        #[cfg(feature = "vp9-decoder")]
        Codec::Vp9 => Ok(Box::new(crate::native_vp9_video_decoder_factory())),
        // Uncompressed video, the audio codecs, any codec a later
        // zvidlib-core adds, and a decoder whose Cargo feature is off.
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "only H.264, HEVC, AV1, VP8 and VP9 have a decoder in this crate, each with its \
             <codec>-decoder Cargo feature",
        )),
    }
}

/// For a Dolby Vision profile 8 HEVC track opened with a platform decoder
/// allowed, the Dolby Vision factory, which takes the platform's Dolby Vision
/// decoder where it reports one and the pure-Rust one otherwise (#983). Every
/// other track keeps its codec's own factory and hardware routing.
#[allow(unused_variables)]
fn dolby_vision_factory(
    track: &Track,
    hardware: HardwarePreference,
) -> Option<Box<dyn VideoDecoderFactory>> {
    #[cfg(all(feature = "hevc-decoder", not(target_arch = "wasm32")))]
    if let Some(config) = track.dolby_vision {
        if hardware != HardwarePreference::Avoid
            && crate::dolby_vision::DolbyVisionDecodePath::PLATFORM
                .iter()
                .any(|path| path.takes(&config, track.codec))
            && track.codec == Codec::Hevc
        {
            return Some(Box::new(
                crate::dolby_vision::dolby_vision_video_decoder_factory(config),
            ));
        }
    }
    None
}

/// The crate's own decoder for `track` and the configuration it decodes
/// the track with.
///
/// `profile` is the profile the track's configuration box names, so an HEVC
/// Main 10 track is opened as Main 10 (issue #508) and a VP9 track as the VP9
/// profile its `vpcC` declares. `samples` are the track's leading samples in
/// decode order: an AV1 or VP9 track's color range is read from the first one
/// when its configuration record does not say, so a caller that loads samples
/// on demand need only pass that one. `hardware` is the preference the
/// decoder is opened with: the browser avoids a platform backend, which it
/// has none of, while native playback prefers one where the codec has it.
pub(crate) fn crate_video_decoder(
    track: &Track,
    profile: CodecProfile,
    dimensions: VideoDimensions,
    samples: &[EncodedVideoSample],
    hardware: HardwarePreference,
    limits: &Limits,
) -> Result<(Box<dyn VideoDecoderFactory>, VideoDecoderConfig)> {
    let factory = match dolby_vision_factory(track, hardware) {
        Some(factory) => factory,
        None => decoder_factory(track.codec)?,
    };
    // The HEVC decoder only accepts limited-range input, while the AV1
    // and VP9 decoders report whatever range the stream signals and the
    // reader holds every frame to the configured one.
    let (profile, color_range) = match track.codec {
        Codec::Av1 => (
            CodecProfile::Av1Main,
            av1_color_range(track, samples, limits),
        ),
        Codec::Vp9 => (
            vp9_profile(profile, samples),
            vp9_color_range(track, samples),
        ),
        _ => (profile, ColorRange::Limited),
    };
    // The decoders validate the configuration record itself, so a stream
    // they cannot decode (color AV1, say) is refused here, at open,
    // rather than on its first frame.
    let configuration = VideoDecoderConfig {
        codec: track.codec,
        profile,
        coded_dimensions: dimensions,
        output_format: PixelFormat::Rgba8,
        color_range,
        hardware,
        configuration: track.decoder_config.clone(),
    };
    Ok((factory, configuration))
}

/// The color range an AV1 track's sequence header signals: from `av1C`'s
/// `configOBUs` when it carries one, which it need not, and otherwise from the
/// first sample, a key frame that must. Limited when neither parses, which
/// leaves the reader to reject the first frame that disagrees.
fn av1_color_range(track: &Track, samples: &[EncodedVideoSample], limits: &Limits) -> ColorRange {
    let from_config = Av1CodecConfigurationRecord::parse(&track.decoder_config, limits)
        .ok()
        .and_then(|record| {
            record.config_obus.into_iter().find_map(|obu| match obu {
                Av1Obu::SequenceHeader { sequence, .. } => Some(sequence),
                _ => None,
            })
        });
    let sequence = from_config.or_else(|| {
        let mut parser = Av1Parser::new(*limits).ok()?;
        parser.parse_low_overhead(&samples.first()?.data).ok()?;
        parser.sequence
    });
    match sequence {
        Some(sequence) if sequence.color_config.color_range => ColorRange::Full,
        _ => ColorRange::Limited,
    }
}

/// The color range a VP9 track's first key frame signals, which is what
/// its pictures are decoded in. The `vpcC` box's `videoFullRangeFlag` stands
/// in when the first sample does not parse, and limited range when neither
/// says, which leaves the reader to reject the first frame that disagrees.
/// The VP9 profile to open a track with: the profile the first sample's
/// frame names when it is 1, 2 or 3, which a WebM track without
/// `CodecPrivate` (whose profile therefore reads as 0) can carry, and
/// otherwise the configured profile.
fn vp9_profile(configured: CodecProfile, samples: &[EncodedVideoSample]) -> CodecProfile {
    match samples
        .first()
        .and_then(|sample| zvidlib_vp9_syntax::chunk_profile(&sample.data))
    {
        Some(1) => CodecProfile::Vp9Profile1,
        Some(2) => CodecProfile::Vp9Profile2,
        Some(3) => CodecProfile::Vp9Profile3,
        _ => configured,
    }
}

fn vp9_color_range(track: &Track, samples: &[EncodedVideoSample]) -> ColorRange {
    let full = samples
        .first()
        .and_then(|sample| zvidlib_vp9_syntax::chunk_full_range(&sample.data))
        .or_else(|| {
            crate::Vp9CodecConfig::parse(&track.decoder_config)
                .ok()
                .map(|config| config.video_full_range)
        });
    if full == Some(true) {
        ColorRange::Full
    } else {
        ColorRange::Limited
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::MemorySource;
    use crate::{SampleDependency, TrackKind, TrackSample};
    use std::task::{Context, Poll, Waker};

    /// Polls `future` once: every source these tests read is in memory, so
    /// nothing they await ever suspends.
    fn ready<F: std::future::Future>(future: F) -> F::Output {
        let mut context = Context::from_waker(Waker::noop());
        let poll = std::pin::pin!(future).poll(&mut context);
        let mut value = None;
        if let Poll::Ready(output) = poll {
            value = Some(output);
        }
        value.expect("an in-memory read suspended")
    }

    /// Issue #979: an on-demand source tags its frames with its track's
    /// coded color, which for a Dolby Vision 8.4 track is the HLG its
    /// compatibility ID names.
    #[cfg(feature = "hevc-decoder")]
    #[test]
    fn an_on_demand_source_tags_frames_with_the_tracks_coded_color() {
        let bytes = include_bytes!("../tests/fixtures/dolby_vision/dv_p8_4_dvh1.mp4");
        let source = MemorySource::new(bytes.to_vec());
        let demuxer = ready(crate::Mp4Demuxer::open(
            &source,
            crate::Mp4DemuxerOptions::default(),
        ))
        .unwrap();
        let video = demuxer.tracks[0].clone();
        let decoding = ready(VideoDecoding::open(
            &video,
            &source,
            HardwarePreference::Avoid,
            Limits::default(),
        ))
        .unwrap();
        assert_eq!(decoding.color_description, Some(ColorDescription::HLG));
        let on_demand = ready(crate_video_source(
            &video,
            source,
            DEFAULT_VIDEO_BUDGET_BYTES,
            HardwarePreference::Avoid,
            Limits::default(),
        ))
        .unwrap();
        assert_eq!(
            on_demand.reader().color_description(),
            Some(ColorDescription::HLG)
        );
    }

    /// Issue #983: a Dolby Vision profile 8 track opened with a platform
    /// decoder allowed takes the Dolby Vision factory, and its frames are the
    /// pure-Rust ones whichever path decodes them; other tracks, and `Avoid`,
    /// keep their codec's factory.
    #[cfg(all(feature = "hevc-decoder", not(target_arch = "wasm32")))]
    #[test]
    fn dolby_vision_profile_8_tracks_open_on_the_dolby_vision_factory() {
        let open = |bytes: &[u8], hardware| {
            let source = MemorySource::new(bytes.to_vec());
            let demuxer = ready(crate::Mp4Demuxer::open(
                &source,
                crate::Mp4DemuxerOptions::default(),
            ))
            .unwrap();
            let video = demuxer.tracks[0].clone();
            let on_demand = ready(crate_video_source(
                &video,
                source,
                DEFAULT_VIDEO_BUDGET_BYTES,
                hardware,
                Limits::default(),
            ))
            .unwrap();
            (video, on_demand)
        };
        let profile8 = include_bytes!("../tests/fixtures/dolby_vision/dv_p81_hevc.mp4");
        let (video, _) = open(profile8, HardwarePreference::Prefer);
        assert!(dolby_vision_factory(&video, HardwarePreference::Prefer).is_some());
        assert!(dolby_vision_factory(&video, HardwarePreference::Avoid).is_none());
        let profile5 = include_bytes!("../tests/fixtures/dolby_vision/dv_p5_dvh1.mp4");
        let (video5, _) = open(profile5, HardwarePreference::Prefer);
        assert!(dolby_vision_factory(&video5, HardwarePreference::Prefer).is_none());
        let mut plain = video.clone();
        plain.dolby_vision = None;
        assert!(dolby_vision_factory(&plain, HardwarePreference::Prefer).is_none());

        let frames = |hardware| {
            let source = MemorySource::new(profile8.to_vec());
            let decoding = ready(VideoDecoding::open(
                &video,
                &source,
                hardware,
                Limits::default(),
            ))
            .unwrap();
            let samples =
                ready(video.to_encoded_video_samples(&source, &Limits::default())).unwrap();
            let mut reader = crate::ExactFrameReader::new(
                decoding.factory.as_ref(),
                decoding.configuration.clone(),
                samples,
                Limits::default(),
            )
            .unwrap();
            (0..4)
                .map(|index| {
                    reader
                        .get(crate::FrameIndex(index), &crate::CancellationToken::new())
                        .unwrap()
                        .planes[0]
                        .data
                        .clone()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            frames(HardwarePreference::Prefer),
            frames(HardwarePreference::Avoid)
        );
    }

    /// A one-sample `codec` track configured by `decoder_config`, its sample
    /// the first `size` bytes of the source.
    fn track(kind: TrackKind, codec: Codec, decoder_config: Vec<u8>, size: u32) -> Track {
        Track {
            id: 1,
            kind,
            codec,
            timescale: 1000,
            duration: 40,
            dimensions: (kind == TrackKind::Video)
                .then(|| VideoDimensions::new(16, 16, &Limits::default()).unwrap()),
            channels: None,
            sample_rate: None,
            language: None,
            decoder_config,
            color_description: None,
            color_range: None,
            dolby_vision: None,
            edits: Vec::new(),
            samples: vec![TrackSample {
                offset: 0,
                size,
                dts: 0,
                pts: 0,
                duration: 40,
                dependency: SampleDependency::INDEPENDENT,
                is_sync: true,
            }],
            presentation_order: vec![0],
            vorbis_packet_heads: Vec::new(),
            flac_block_sizes: Vec::new(),
            alac_frame_lengths: Vec::new(),
            mp3_info_frame: None,
            mpeg_audio_layer: None,
            aac_frame_length: None,
            sample_layout: None,
        }
    }

    /// An `av1C` box for 8-bit monochrome Main profile at level 2.0, its
    /// `configOBUs` holding `config_obus`.
    fn av1c(config_obus: &[u8]) -> Vec<u8> {
        let mut record = vec![0x81, 0x04, 0x1c, 0];
        record.extend_from_slice(config_obus);
        let mut bytes = (8 + record.len() as u32).to_be_bytes().to_vec();
        bytes.extend_from_slice(b"av1C");
        bytes.extend_from_slice(&record);
        bytes
    }

    /// An AV1 OBU of `obu_type` with a size field.
    fn obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut bytes = vec![(obu_type << 3) | 0x02, payload.len() as u8];
        bytes.extend_from_slice(payload);
        bytes
    }

    /// A reduced still-picture sequence header for a 1x1 8-bit monochrome
    /// Main profile stream in `full_range` or studio range.
    fn av1_sequence_header(full_range: bool) -> Vec<u8> {
        let fields = [
            "000",                              // seq_profile
            "1",                                // still_picture
            "1",                                // reduced_still_picture_header
            "00100",                            // seq_level_idx[0]
            "0000",                             // frame_width_bits_minus_1
            "0000",                             // frame_height_bits_minus_1
            "0",                                // max_frame_width_minus_1
            "0",                                // max_frame_height_minus_1
            "000000", // superblock size, filter intra, edge filter, superres, CDEF, restoration
            "0",      // high_bitdepth
            "1",      // mono_chrome
            "0",      // color_description_present_flag
            if full_range { "1" } else { "0" }, // color_range
            "0",      // film_grain_params_present
            "1",      // trailing one bit
        ];
        let bits = fields.concat();
        let mut bytes = Vec::new();
        for chunk in bits.as_bytes().chunks(8) {
            let mut byte = 0_u8;
            for (index, bit) in chunk.iter().enumerate() {
                byte |= (bit - b'0') << (7 - index);
            }
            bytes.push(byte);
        }
        obu(1, &bytes)
    }

    fn sample(data: Vec<u8>) -> EncodedVideoSample {
        EncodedVideoSample {
            presentation_index: FrameIndex(0),
            random_access: true,
            data,
        }
    }

    /// Issue #706: a VP9 track whose first frame names profile 2 (or, since
    /// #884, 1 or 3) opens as that profile even when its configuration (such as a WebM track without
    /// `CodecPrivate`) reads as profile 0, and keeps the configured profile
    /// otherwise.
    #[test]
    fn a_vp9_track_opens_with_the_profile_its_first_frame_names() {
        // frame_marker 2, then profile_low_bit and profile_high_bit.
        let profile_2 = sample(vec![0b1001_0000, 0, 0]);
        let profile_0 = sample(vec![0b1000_0000, 0, 0]);
        assert_eq!(
            vp9_profile(CodecProfile::Vp9Profile0, std::slice::from_ref(&profile_2)),
            CodecProfile::Vp9Profile2
        );
        assert_eq!(
            vp9_profile(CodecProfile::Vp9Profile0, std::slice::from_ref(&profile_0)),
            CodecProfile::Vp9Profile0
        );
        // Issue #884: profiles 1 and 3 open as themselves too.
        for (first, profile) in [
            (0b1010_0000, CodecProfile::Vp9Profile1),
            (0b1011_0000, CodecProfile::Vp9Profile3),
        ] {
            assert_eq!(
                vp9_profile(CodecProfile::Vp9Profile0, &[sample(vec![first, 0, 0])]),
                profile
            );
        }
        assert_eq!(
            vp9_profile(CodecProfile::Vp9Profile0, &[]),
            CodecProfile::Vp9Profile0
        );
        assert_eq!(
            vp9_profile(CodecProfile::Vp9Profile0, &[sample(vec![0xff])]),
            CodecProfile::Vp9Profile0
        );
    }

    /// A video track without dimensions cannot be configured, and an AV1 or
    /// VP9 track without samples has no first frame to read its color range
    /// from; both are refused when the input opens.
    #[test]
    fn opening_a_video_track_without_dimensions_or_samples_is_refused() {
        let source = MemorySource::new(vec![0_u8; 4]);
        let mut undimensioned = track(TrackKind::Video, Codec::Av1, av1c(&[]), 4);
        undimensioned.dimensions = None;
        let error = ready(VideoDecoding::open(
            &undimensioned,
            &source,
            HardwarePreference::Avoid,
            Limits::default(),
        ))
        .err()
        .unwrap();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
        assert!(error.to_string().contains("no dimensions"), "{error}");

        for (codec, config) in [
            (Codec::Av1, av1c(&[])),
            (Codec::Vp9, zvidlib_vp9_syntax::vpcc_box(10, 0, false)),
        ] {
            let mut empty = track(TrackKind::Video, codec, config, 4);
            empty.samples.clear();
            empty.presentation_order.clear();
            let error = ready(VideoDecoding::open(
                &empty,
                &source,
                HardwarePreference::Avoid,
                Limits::default(),
            ))
            .err()
            .unwrap();
            assert_eq!(error.kind(), ErrorKind::MalformedMedia, "{codec:?}");
            assert!(error.to_string().contains("no samples"), "{error}");
        }
    }

    /// A VP9 track whose first sample is not a frame header takes its color
    /// range from `vpcC`, and limits that allow no cached frame refuse the
    /// on-demand source the decoder would read into.
    #[cfg(feature = "vp9-decoder")]
    #[test]
    fn a_vp9_source_falls_back_to_vpcc_range_and_honors_frame_limits() {
        let video = track(
            TrackKind::Video,
            Codec::Vp9,
            zvidlib_vp9_syntax::vpcc_box(10, 0, true),
            1,
        );
        let source = MemorySource::new(vec![0xff]);
        let decoding = ready(VideoDecoding::open(
            &video,
            &source,
            HardwarePreference::Avoid,
            Limits::default(),
        ))
        .unwrap();
        assert_eq!(decoding.configuration.color_range, ColorRange::Full);
        assert_eq!(decoding.configuration.profile, CodecProfile::Vp9Profile0);

        let limits = Limits {
            max_cached_frames: 0,
            ..Limits::default()
        };
        let error = ready(crate_video_source(
            &video,
            MemorySource::new(vec![0xff]),
            DEFAULT_VIDEO_BUDGET_BYTES,
            HardwarePreference::Avoid,
            limits,
        ))
        .err()
        .unwrap();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit);
    }

    /// `vpcC`'s `videoFullRangeFlag` decides a VP9 track's range only when
    /// the first sample does not parse; limited range when neither says.
    #[test]
    fn vp9_color_range_falls_back_to_vpcc_then_limited() {
        let unparsable = [sample(vec![0xff])];
        let full = track(
            TrackKind::Video,
            Codec::Vp9,
            zvidlib_vp9_syntax::vpcc_box(10, 0, true),
            1,
        );
        assert_eq!(vp9_color_range(&full, &unparsable), ColorRange::Full);
        let studio = track(
            TrackKind::Video,
            Codec::Vp9,
            zvidlib_vp9_syntax::vpcc_box(10, 0, false),
            1,
        );
        assert_eq!(vp9_color_range(&studio, &unparsable), ColorRange::Limited);
        let unconfigured = track(TrackKind::Video, Codec::Vp9, Vec::new(), 1);
        assert_eq!(vp9_color_range(&unconfigured, &[]), ColorRange::Limited);
    }

    /// An AV1 track's range comes from the sequence header among `av1C`'s
    /// `configOBUs`, skipping any metadata OBU before it, and from the first
    /// sample when `av1C` carries none; limited when neither parses.
    #[test]
    fn av1_color_range_reads_config_obus_then_the_first_sample() {
        let limits = Limits::default();
        let metadata = obu(5, &[0xac, 0x02, 7, 8]);

        let mut config_obus = metadata.clone();
        config_obus.extend_from_slice(&av1_sequence_header(true));
        let configured = track(TrackKind::Video, Codec::Av1, av1c(&config_obus), 1);
        assert_eq!(av1_color_range(&configured, &[], &limits), ColorRange::Full);

        let metadata_only = track(TrackKind::Video, Codec::Av1, av1c(&metadata), 1);
        let full_frame = [sample(av1_sequence_header(true))];
        assert_eq!(
            av1_color_range(&metadata_only, &full_frame, &limits),
            ColorRange::Full
        );
        let studio_frame = [sample(av1_sequence_header(false))];
        assert_eq!(
            av1_color_range(&metadata_only, &studio_frame, &limits),
            ColorRange::Limited
        );
        assert_eq!(
            av1_color_range(&metadata_only, &[], &limits),
            ColorRange::Limited
        );
        assert_eq!(
            av1_color_range(&metadata_only, &[sample(vec![0xff, 0xff])], &limits),
            ColorRange::Limited
        );
    }

    /// Every video codec with a decoder in this build has a factory; any
    /// other codec is refused as unsupported.
    #[test]
    fn decoder_factory_covers_the_crate_decoders_and_refuses_the_rest() {
        #[cfg(feature = "h264-decoder")]
        assert!(decoder_factory(Codec::H264).is_ok());
        #[cfg(feature = "hevc-decoder")]
        assert!(decoder_factory(Codec::Hevc).is_ok());
        #[cfg(feature = "av1-decoder")]
        assert!(decoder_factory(Codec::Av1).is_ok());
        #[cfg(feature = "vp8-decoder")]
        assert!(decoder_factory(Codec::Vp8).is_ok());
        #[cfg(feature = "vp9-decoder")]
        assert!(decoder_factory(Codec::Vp9).is_ok());
        let error = decoder_factory(Codec::Aac).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }

    /// An audio track in a codec on-demand playback cannot decode is refused
    /// without reading its packets.
    #[test]
    fn audio_packets_refuses_an_unsupported_codec() {
        let loader = TrackSampleLoader::new(
            track(TrackKind::Audio, Codec::H264, Vec::new(), 4),
            MemorySource::new(vec![0_u8; 4]),
            DEFAULT_AUDIO_BUDGET_BYTES,
        )
        .unwrap();
        let error = ready(audio_packets(&loader)).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }

    /// The silence standing in for a missing audio track lasts as long as the
    /// video, reads as zeros at its clock rate, and prefetches nothing.
    #[test]
    fn silent_audio_lasts_the_video_and_reads_zeros() {
        let mut silence = SilentAudioSource {
            sample_rate: VIDEO_ONLY_CLOCK_RATE,
            length: 96_000,
            limits: Limits::default(),
        };
        assert_eq!(silence.sample_rate(), VIDEO_ONLY_CLOCK_RATE);
        assert_eq!(silence.presentation_length(), 96_000);
        let range = SampleRange::new(10, 20).unwrap();
        let buffer = silence.read(range, &CancellationToken::default()).unwrap();
        assert_eq!(buffer.range, range);
        assert!(buffer.samples.iter().all(|&sample| sample == 0.0));
        ready(silence.prefetch(range)).unwrap();
        silence.reset().unwrap();
    }
}
