//! zvidlib's containers: MP4 and WebM muxing and demuxing, MPEG-TS demuxing,
//! container probing, codec string derivation from codec configuration
//! records, and the decoder and encoder conformance harness built on them.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports its public items under the paths documented there. Depend
//! on `zvidlib` rather than on this crate directly.

mod aac_config;
pub mod ac3;
pub mod alac;
pub mod codec_config;
mod colr;
pub mod conformance;
pub mod container;
pub mod cover;
pub mod dolby_vision;
mod ebml;
pub mod esds;
pub mod mp3;
pub mod mp3_mux;
pub mod mp4;
pub mod mp4_demux;
pub mod mpeg_ts;
pub mod pcm;
pub mod prefetch;
pub mod track;
pub mod webm;
pub mod webm_cues;
pub mod webm_demux;

#[allow(unused_imports)]
use zvidlib_av1_syntax as av1;
#[allow(unused_imports)]
use zvidlib_av1_syntax::*;
#[allow(unused_imports)]
use zvidlib_core::*;
#[allow(unused_imports)]
use zvidlib_flac_syntax as flac;
#[allow(unused_imports)]
use zvidlib_flac_syntax::*;
#[allow(unused_imports)]
use zvidlib_opus_syntax as opus;
#[allow(unused_imports)]
use zvidlib_opus_syntax::*;
#[allow(unused_imports)]
use zvidlib_vorbis_syntax as vorbis;
#[allow(unused_imports)]
use zvidlib_vorbis_syntax::*;

pub use ac3::{
    AC3_CODEC_DELAY, AC3_FRAME_SAMPLES, Ac3Config, Eac3Config, Eac3Substream, ac3_packet_samples,
};
pub use alac::{
    ALAC_FRAME_HEADER_BYTES, ALAC_PREROLL_PACKETS, AlacConfig, MAX_ALAC_FRAME_LENGTH,
    alac_frame_length,
};
pub use codec_config::{DerivedCodecString, derive_codec_string};
pub use conformance::{
    ExpectedVideoFrame, FrameDigest, VideoDecoderConformanceReport, VideoDecoderConformanceVector,
    VideoEncoderConformanceReport, VideoEncoderConformanceVector, verify_video_decoder_conformance,
    verify_video_encoder_conformance,
};
pub use container::{container_capabilities, probe_container};
pub use cover::{COVER_THUMBNAIL_MAX_EDGE, CoverSource, DEFAULT_COVER_FRAME};
pub use dolby_vision::{
    DOVI_VIDEO_STREAM_DESCRIPTOR_TAG, DolbyVisionConfig, DolbyVisionDescriptor, DolbyVisionProfile,
};
pub use mp3::{
    MAX_MP3_INFO_FRAME_BYTES, MAX_MP3_PREROLL_PACKETS, MP3_CODEC_DELAY, MP3_DECODER_DELAY,
    Mp3FrameHeader, Mp3InfoFrame, mp3_frame_samples, mp3_preroll_packets,
};
pub use mp3_mux::Mp3Muxer;
pub use mp4::{CoverArt, CoverArtFormat};
pub use mp4_demux::{AacTrackConfig, Mp4Demuxer, Mp4DemuxerOptions, probe_mp4};
pub use mpeg_ts::{
    MpegTsDemuxer, MpegTsDemuxerOptions, MpegTsDescriptor, MpegTsStream, probe_mpeg_ts,
};
pub use pcm::{
    MAX_PCM_CHANNELS, PCM_PACKET_FRAMES, PCM_PREROLL_PACKETS, PcmConfig, PcmSampleFormat,
};
pub use prefetch::{
    PrefetchedAudioPacketProvider, PrefetchedSampleProvider, SampleCache, TrackSampleLoader,
};
pub use track::{
    EditMapping, SampleLayout, SamplePiece, Track, TrackAudioPacketProvider, TrackSample,
    TrackSampleProvider,
};
pub use webm::WebmMuxer;
pub use webm_cues::{WebmCueSpan, WebmCuedIndex};
pub use webm_demux::{
    WebmAudioTrim, WebmCuePoint, WebmDemuxer, WebmDemuxerOptions, WebmSeekPoint, WebmSkippedTrack,
    probe_webm,
};
