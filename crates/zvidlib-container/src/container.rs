//! Container detection and capability discovery across MP4, WebM and
//! MPEG-TS.

use crate::api::{Capability, Support};
use crate::audio::AudioTrackTiming;
use crate::codec::TrackKind;
use crate::io::ByteSource;
use crate::media::Container;
use crate::mp4_demux::{Mp4Demuxer, Mp4DemuxerOptions, probe_mp4};
use crate::mpeg_ts::{MpegTsDemuxer, MpegTsDemuxerOptions, probe_mpeg_ts};
use crate::track::Track;
use crate::webm_demux::{WebmDemuxer, WebmDemuxerOptions, probe_webm};
use crate::{Error, ErrorKind, Limits, Result};

/// Identifies a source's container from its leading bytes, never from a file
/// name: an EBML header with a `webm` or `matroska` `DocType` is
/// [`Container::WebM`], an `ftyp` or `moov` box is [`Container::Mp4`], and
/// 188- or 192-byte packets whose sync bytes line up are
/// [`Container::MpegTs`]. `None` when none matches.
pub async fn probe_container<S: ByteSource + ?Sized>(source: &S) -> Result<Option<Container>> {
    if probe_webm(source).await? {
        return Ok(Some(Container::WebM));
    }
    if probe_mp4(source).await? {
        return Ok(Some(Container::Mp4));
    }
    if probe_mpeg_ts(source).await? {
        return Ok(Some(Container::MpegTs));
    }
    Ok(None)
}

/// Every container zvidlib reads or writes, each named as
/// [`Container::name`] spells it; MPEG-TS is read only. All are portable Rust
/// and need no platform support, so each reports [`Support::Available`] on every target; whether a
/// track inside can be decoded is a separate codec capability.
pub fn container_capabilities() -> Vec<Capability> {
    Container::ALL
        .iter()
        .map(|container| Capability {
            name: container.name().to_owned(),
            support: Support::Available,
            transfer_mode: None,
        })
        .collect()
}

/// Every track of an MP4, WebM or MPEG-TS source, indexed by whichever demuxer its
/// signature calls for, and what that demuxer knows of their timing beyond
/// the tracks themselves.
#[doc(hidden)]
pub struct MediaTracks {
    demuxer: Demuxer,
}

enum Demuxer {
    Mp4(Mp4Demuxer),
    WebM(WebmDemuxer),
    MpegTs(MpegTsDemuxer),
}

impl MediaTracks {
    /// Every indexed track, in the order the container lists them.
    pub fn tracks(&self) -> &[Track] {
        match &self.demuxer {
            Demuxer::Mp4(demuxer) => &demuxer.tracks,
            Demuxer::WebM(demuxer) => &demuxer.tracks,
            Demuxer::MpegTs(demuxer) => &demuxer.tracks,
        }
    }

    /// Takes the indexed tracks, in the order the container lists them.
    pub fn into_tracks(self) -> Vec<Track> {
        match self.demuxer {
            Demuxer::Mp4(demuxer) => demuxer.tracks,
            Demuxer::WebM(demuxer) => demuxer.tracks,
            Demuxer::MpegTs(demuxer) => demuxer.tracks,
        }
    }

    /// The first track of `kind`, if the source has one.
    pub fn first_track(&self, kind: TrackKind) -> Option<&Track> {
        self.tracks().iter().find(|track| track.kind == kind)
    }

    /// `track`'s timing on the decoded sample clock: an MP4 track's edit
    /// list, a WebM track's `CodecDelay` and `DiscardPadding`, or an MPEG-TS
    /// track's start against the stream's first video frame. `track` must
    /// be one of [`MediaTracks::tracks`].
    pub fn audio_timing(&self, track: &Track) -> Result<AudioTrackTiming> {
        match &self.demuxer {
            Demuxer::Mp4(demuxer) => track.audio_timing(demuxer.movie_timescale),
            Demuxer::WebM(demuxer) => demuxer.audio_timing(track.id),
            Demuxer::MpegTs(demuxer) => demuxer.audio_timing(track),
        }
    }
}

/// Indexes every track of an MP4, WebM or MPEG-TS source, detected by
/// signature. A source that is none of them is read as MP4, whose demuxer
/// reports what is wrong.
#[doc(hidden)]
pub async fn open_media<S: ByteSource + ?Sized>(
    source: &S,
    limits: &Limits,
) -> Result<MediaTracks> {
    let container = probe_container(source).await?;
    let demuxer = if container == Some(Container::WebM) {
        Demuxer::WebM(
            WebmDemuxer::open(
                source,
                WebmDemuxerOptions {
                    limits: *limits,
                    ..WebmDemuxerOptions::default()
                },
            )
            .await?,
        )
    } else if container == Some(Container::MpegTs) {
        Demuxer::MpegTs(
            MpegTsDemuxer::open(
                source,
                MpegTsDemuxerOptions {
                    limits: *limits,
                    ..MpegTsDemuxerOptions::default()
                },
            )
            .await?,
        )
    } else {
        Demuxer::Mp4(
            Mp4Demuxer::open(
                source,
                Mp4DemuxerOptions {
                    limits: *limits,
                    ..Mp4DemuxerOptions::default()
                },
            )
            .await?,
        )
    };
    Ok(MediaTracks { demuxer })
}

/// Indexes every track of an MP4 or WebM source, detected by signature. A
/// source that is neither is read as MP4, whose demuxer reports what is wrong.
#[doc(hidden)]
pub async fn open_tracks<S: ByteSource + ?Sized>(
    source: &S,
    limits: &Limits,
) -> Result<Vec<Track>> {
    Ok(open_media(source, limits).await?.into_tracks())
}

/// Indexes the `index`th audio track of an MP4 or WebM source, detected by
/// signature, together with its timing on the decoded sample clock: an MP4
/// track's edit list, or a WebM track's `CodecDelay` and `DiscardPadding`.
#[doc(hidden)]
pub async fn open_audio_track<S: ByteSource + ?Sized>(
    source: &S,
    index: usize,
    limits: &Limits,
) -> Result<(Track, AudioTrackTiming)> {
    let media = open_media(source, limits).await?;
    let track = media
        .tracks()
        .iter()
        .filter(|track| track.kind == TrackKind::Audio)
        .nth(index)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "no such audio track"))?;
    let timing = media.audio_timing(track)?;
    Ok((track.clone(), timing))
}
