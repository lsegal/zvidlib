//! Bounded, read-only WebM (Matroska/EBML) probing and sample indexing.
//!
//! [`WebmDemuxer::open`] builds the same decode-order sample index
//! [`crate::Mp4Demuxer`] does, as [`Track`] values, so everything that
//! consumes a track index - [`Track::to_encoded_video_samples`],
//! [`Track::to_encoded_audio_samples`], [`crate::ExactFrameReader`],
//! [`crate::AudioSampleReader`], the browser decoders - reads a WebM track the
//! same way. Opus and Vorbis audio tracks are indexed alongside the video, and
//! [`WebmDemuxer::audio_timing`] reads the trimming they declare. Only metadata elements are read whole; a block's payload is never
//! read, only its header and lacing, so indexing costs the same however large
//! the frames are.

use crate::aac_config::AudioSpecificConfig;
use crate::alac::AlacConfig;
use crate::audio::AudioTrackTiming;
use crate::codec::{SampleDependency, TrackKind};
use crate::dolby_vision::{
    DolbyVisionConfig, MATROSKA_BLOCK_ADD_ID_TYPE_DVCC, MATROSKA_BLOCK_ADD_ID_TYPE_DVVC,
    MATROSKA_BLOCK_ADD_ID_TYPE_DVWC,
};
use crate::ebml::{
    self, children, read_float, read_id, read_int, read_known_vint, read_string, read_uint,
};
use crate::flac::FlacConfig;
use crate::io::ByteSource;
use crate::media::{Codec, VideoDimensions};
use crate::mp4_demux::parse_aac_config;
use crate::opus::{OPUS_SAMPLE_RATE, OpusHead};
use crate::pcm::PcmConfig;
use crate::track::{Track, TrackSample};
use crate::vorbis::VorbisConfig;
use crate::{Error, ErrorKind, Limits, Result};
use std::collections::BTreeMap;

/// Matroska's default `TimestampScale`: one tick is a millisecond.
const DEFAULT_TIMESTAMP_SCALE: u64 = 1_000_000;
const NANOSECONDS_PER_SECOND: u64 = 1_000_000_000;
/// The longest element header: a four-byte ID and an eight-byte size.
const MAX_HEADER: usize = 12;
/// Enough of an unlaced block for its track number (up to eight bytes),
/// timestamp and flags, and the head of its frame: the first byte holds a VP8
/// frame's `show_frame` bit and a Vorbis packet's mode number, and a FLAC
/// frame's header gives its block size, and an ALAC frame's its length,
/// within [`FRAME_HEAD`] bytes.
const BLOCK_PREFIX: usize = 8 + 3 + FRAME_HEAD;
/// How much of each frame's start a block scan keeps.
const FRAME_HEAD: usize = crate::FLAC_FRAME_HEADER_BLOCK_SIZE_BYTES;
// An ALAC frame's length is within its first bytes too.
const _: () = assert!(crate::ALAC_FRAME_HEADER_BYTES <= FRAME_HEAD);
/// The Matroska invisible flag, in both SimpleBlock and Block flags.
const INVISIBLE: u8 = 0x08;

/// Resource limits specific to untrusted WebM structure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WebmDemuxerOptions {
    pub limits: Limits,
    /// Largest element read whole: the EBML header, `Info`, `Tracks`, `Cues`,
    /// and a laced block, whose lace sizes precede its frames.
    pub max_element_bytes: u64,
    /// Every element header visited, blocks included.
    pub max_elements: u64,
    pub max_samples_per_track: u32,
}

impl Default for WebmDemuxerOptions {
    fn default() -> Self {
        Self {
            limits: Limits::default(),
            max_element_bytes: 64 * 1024 * 1024,
            max_elements: 100_000_000,
            max_samples_per_track: 10_000_000,
        }
    }
}

/// One `CuePoint` track position: where a decode of `track` may start.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WebmCuePoint {
    /// Presentation time in the track's timescale ticks.
    pub time: i64,
    /// The Matroska track number, which is also the [`Track::id`].
    pub track: u32,
    /// Absolute byte offset of the Cluster holding the cued block.
    pub cluster_offset: u64,
}

/// Where a decode reaching a requested time can start.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WebmSeekPoint {
    /// Presentation time of the random-access point, in track ticks.
    pub time: i64,
    /// Absolute byte offset to start reading from: the cued Cluster when the
    /// file has `Cues`, the random-access block's frame otherwise.
    pub offset: u64,
    /// Whether `offset` came from the file's `Cues` rather than the scanned
    /// sample index.
    pub from_cues: bool,
}

/// A track the demuxer left out of [`WebmDemuxer::tracks`] because zvidlib
/// has no reader for it, such as a Matroska AAC audio track.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WebmSkippedTrack {
    pub number: u64,
    pub codec_id: String,
}

/// Parsed WebM segment metadata and indexes.
#[derive(Clone, Debug, PartialEq)]
pub struct WebmDemuxer {
    /// `"webm"`, or `"matroska"` for a Matroska file using the same subset.
    pub doc_type: String,
    /// The segment's `Duration`, in seconds, when the file declares one.
    pub duration_seconds: Option<f64>,
    /// Indexed video and audio tracks, in `Tracks` order. Each track's
    /// [`Track::timescale`] is derived from the segment's
    /// `TimestampScale`. A V_AV1 track's `decoder_config` is its
    /// `CodecPrivate` wrapped in an `av1C` box, and an A_OPUS track's is its
    /// `OpusHead` rewritten as a `dOps` box, as an MP4 track's are, and a
    /// V_MPEG4/ISO/AVC track's is its `CodecPrivate` wrapped in an `avcC`
    /// box and a V_MPEGH/ISO/HEVC track's in an `hvcC` box. A V_VP9
    /// track's is the `vpcC` box its `CodecPrivate` describes (see
    /// [`crate::Vp9CodecConfig`]), a V_VP8 track has none, and an A_VORBIS
    /// track's is its Xiph-laced `CodecPrivate`.
    pub tracks: Vec<Track>,
    /// Cue points, in file order, for the indexed tracks. Empty when the file
    /// has no `Cues`, as a live `MediaRecorder` capture usually does.
    pub cues: Vec<WebmCuePoint>,
    pub skipped_tracks: Vec<WebmSkippedTrack>,
    /// What each indexed audio track declares about the samples to trim from
    /// its decoded stream; see [`Self::audio_timing`].
    pub audio_trims: Vec<WebmAudioTrim>,
}

/// The trimming one WebM audio track declares, in nanoseconds as Matroska
/// stores it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WebmAudioTrim {
    /// The Matroska track number, which is also the [`Track::id`].
    pub track: u32,
    /// `CodecDelay`: decoded audio to discard from the start, an Opus
    /// stream's pre-skip. `None` when the track does not declare one.
    pub codec_delay_ns: Option<u64>,
    /// The track's last block's `DiscardPadding`: decoded audio to discard
    /// from the end. Zero when it declares none.
    pub discard_padding_ns: u64,
}

/// Bounded format detection: whether `source` starts with an EBML header
/// whose `DocType` is `webm` or `matroska`. At most the header is read.
pub async fn probe_webm<S: ByteSource + ?Sized>(source: &S) -> Result<bool> {
    Ok(probe_webm_doc_type(source).await?.is_some())
}

/// [`probe_webm`]'s `DocType`: `webm` or `matroska`, or `None` when `source`
/// does not start with a supported EBML header.
pub(crate) async fn probe_webm_doc_type<S: ByteSource + ?Sized>(
    source: &S,
) -> Result<Option<String>> {
    let Some(source_len) = source.len() else {
        return Ok(None);
    };
    let mut prefix = [0_u8; MAX_HEADER];
    let length = read_up_to(source, 0, &mut prefix).await?;
    let prefix = &prefix[..length];
    if !prefix.starts_with(&ebml::EBML.to_be_bytes()) {
        return Ok(None);
    }
    let Ok((Some(size), size_length)) = ebml::read_vint(&prefix[4..]) else {
        return Ok(None);
    };
    let start = 4 + size_length as u64;
    if size > 4096 || start + size > source_len {
        return Ok(None);
    }
    let mut payload = vec![0_u8; size as usize];
    read_exact(source, start, &mut payload).await?;
    Ok(parse_ebml_header(&payload).ok())
}

impl WebmDemuxer {
    /// Scans the segment once, reading only bounded metadata elements and
    /// block headers, and builds every indexed track's sample table.
    pub async fn open<S: ByteSource + ?Sized>(
        source: &S,
        options: WebmDemuxerOptions,
    ) -> Result<Self> {
        validate_options(&options)?;
        let source_len = source
            .len()
            .ok_or_else(|| unsupported("WebM indexing requires a source length"))?;
        let mut scan = Scan {
            source,
            options: &options,
            elements: 0,
        };

        let header = scan.header(0, source_len).await?;
        if header.id != ebml::EBML {
            return Err(malformed("WebM does not start with an EBML header"));
        }
        let header_end = header.known_end()?;
        let doc_type = parse_ebml_header(&scan.payload(header, header_end).await?)?;

        let mut cursor = header_end;
        let segment = loop {
            if cursor >= source_len {
                return Err(malformed("WebM does not contain a Segment"));
            }
            let header = scan.header(cursor, source_len).await?;
            match header.id {
                ebml::SEGMENT => break header,
                ebml::VOID | ebml::CRC32 => cursor = header.known_end()?,
                _ => return Err(malformed("WebM has an unexpected top-level element")),
            }
        };
        let segment_start = segment.data_start;
        let segment_end = segment.end.unwrap_or(source_len);

        let mut info = None;
        let mut tracks: Option<Vec<TrackEntry>> = None;
        let mut cues = Vec::new();
        let mut cursor = segment_start;
        while cursor < segment_end {
            let header = scan.header(cursor, segment_end).await?;
            cursor = match header.id {
                ebml::CLUSTER => {
                    let tracks = tracks
                        .as_mut()
                        .ok_or_else(|| malformed("a WebM Cluster precedes the segment's Tracks"))?;
                    scan.cluster(header, segment_end, tracks).await?
                }
                ebml::INFO => {
                    let end = header.known_end()?;
                    if info.is_some() {
                        return Err(malformed("WebM has more than one Info element"));
                    }
                    info = Some(parse_info(&scan.payload(header, end).await?)?);
                    end
                }
                ebml::TRACKS => {
                    let end = header.known_end()?;
                    if tracks.is_some() {
                        return Err(malformed("WebM has more than one Tracks element"));
                    }
                    tracks = Some(parse_tracks(&scan.payload(header, end).await?, &options)?);
                    end
                }
                ebml::CUES => {
                    let end = header.known_end()?;
                    cues.extend(parse_cues(
                        &scan.payload(header, end).await?,
                        segment_start,
                    )?);
                    end
                }
                // A second Segment or EBML header chains another file onto
                // this one; only the first is indexed.
                ebml::EBML | ebml::SEGMENT => break,
                _ => header.known_end()?,
            };
        }

        let info = info.ok_or_else(|| malformed("WebM does not contain an Info element"))?;
        let entries = tracks.ok_or_else(|| malformed("WebM does not contain a Tracks element"))?;
        let mut demuxer = finish(doc_type, info, entries, cues, &options)?;
        // An MP3 track whose Matroska header gives no delay may keep the
        // encoder's Info frame as its first block, whose LAME tag times it
        // instead.
        for track in &mut demuxer.tracks {
            let declares_trim = demuxer.audio_trims.iter().any(|trim| {
                trim.track == track.id
                    && (trim.codec_delay_ns.is_some() || trim.discard_padding_ns != 0)
            });
            if !declares_trim {
                track.mp3_info_frame = track.read_mp3_info_frame(source).await?;
            }
            track.derive_ac3_config(source, &options.limits).await?;
        }
        Ok(demuxer)
    }

    pub fn track(&self, id: u32) -> Option<&Track> {
        self.tracks.iter().find(|track| track.id == id)
    }

    /// An audio track's timing on the decoded sample clock
    /// [`crate::AudioSampleReader`] reads it on, the WebM counterpart of
    /// [`Track::audio_timing`]: `CodecDelay` is the priming and the last
    /// block's `DiscardPadding` the end padding, each converted to samples. An
    /// Opus track that declares no `CodecDelay` is primed by its `OpusHead`
    /// pre-skip instead.
    pub fn audio_timing(&self, track_id: u32) -> Result<AudioTrackTiming> {
        let track = self
            .track(track_id)
            .filter(|track| track.kind == TrackKind::Audio)
            .ok_or_else(|| invalid("no such WebM audio track"))?;
        let trim = self
            .audio_trims
            .iter()
            .find(|trim| trim.track == track_id)
            .ok_or_else(|| invalid("no such WebM audio track"))?;
        audio_timing(track, trim)
    }

    /// The random-access point a decode reaching `time` (in track ticks)
    /// starts from: the latest cue at or before it when the file has `Cues`
    /// for the track, otherwise the latest sync sample at or before it from
    /// the scanned index. `None` when the track does not exist or nothing
    /// precedes `time`.
    pub fn seek_point(&self, track_id: u32, time: i64) -> Option<WebmSeekPoint> {
        let track = self.track(track_id)?;
        let cued = self
            .cues
            .iter()
            .filter(|cue| cue.track == track_id && cue.time <= time)
            .max_by_key(|cue| cue.time);
        if let Some(cue) = cued {
            return Some(WebmSeekPoint {
                time: cue.time,
                offset: cue.cluster_offset,
                from_cues: true,
            });
        }
        if self.cues.iter().any(|cue| cue.track == track_id) {
            return None;
        }
        track
            .samples
            .iter()
            .filter(|sample| sample.is_sync && sample.pts <= time)
            .max_by_key(|sample| sample.pts)
            .map(|sample| WebmSeekPoint {
                time: sample.pts,
                offset: sample.offset,
                from_cues: false,
            })
    }
}

/// An audio track's timing from the trims it declares: `CodecDelay` is the
/// priming and the last block's `DiscardPadding` the end padding, each
/// converted to samples. An Opus track that declares no `CodecDelay` is primed
/// by its `OpusHead` pre-skip instead, and an MP3 track that declares neither
/// is trimmed by the LAME tag of its Info frame ([`Track::mp3_info_frame`])
/// when it has one.
pub(crate) fn audio_timing(track: &Track, trim: &WebmAudioTrim) -> Result<AudioTrackTiming> {
    let sample_rate = track.audio_sample_rate()?;
    let to_samples = |nanoseconds: u64| -> Result<u32> {
        let samples = (u128::from(nanoseconds) * u128::from(sample_rate)
            + u128::from(NANOSECONDS_PER_SECOND) / 2)
            / u128::from(NANOSECONDS_PER_SECOND);
        u32::try_from(samples).map_err(|_| limit("WebM audio trim is out of range"))
    };
    if trim.codec_delay_ns.is_none()
        && trim.discard_padding_ns == 0
        && let Some(info) = track.mp3_info_frame
    {
        // Block timestamps are too coarse to give the length; the frames do.
        let decoded_length = track
            .mp3_decoded_ranges()?
            .last()
            .map_or(0, |range| range.end);
        return crate::track::mp3_info_frame_timing(info, decoded_length);
    }
    let priming = match (trim.codec_delay_ns, track.codec) {
        (Some(delay), _) => to_samples(delay)?,
        (None, Codec::Opus) => u32::from(track.opus_config()?.pre_skip),
        (None, _) => 0,
    };
    Ok(AudioTrackTiming {
        priming,
        padding: to_samples(trim.discard_padding_ns)?,
        ..AudioTrackTiming::default()
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Header {
    pub(crate) id: u32,
    pub(crate) start: u64,
    pub(crate) data_start: u64,
    /// `None` for an unknown-size element.
    pub(crate) end: Option<u64>,
}

impl Header {
    pub(crate) fn known_end(self) -> Result<u64> {
        self.end
            .ok_or_else(|| malformed("only a Segment or Cluster may have an unknown EBML size"))
    }
}

pub(crate) struct Info {
    pub(crate) timestamp_scale: u64,
    pub(crate) duration: Option<f64>,
}

/// How a segment's raw block timestamps become track ticks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Clock {
    /// Ticks per second of every track's timescale.
    pub(crate) timescale: u32,
    /// Track ticks per raw `TimestampScale` tick.
    pub(crate) ticks_per_raw: u64,
    /// The segment's `Duration`, in track ticks, when it declares one.
    pub(crate) segment_end: Option<i64>,
}

impl Clock {
    /// A track tick is one `TimestampScale` when that divides a second, which
    /// the default of one millisecond does; otherwise a nanosecond.
    pub(crate) fn new(info: &Info) -> Self {
        let (timescale, ticks_per_raw) = if NANOSECONDS_PER_SECOND % info.timestamp_scale == 0 {
            (NANOSECONDS_PER_SECOND / info.timestamp_scale, 1)
        } else {
            (NANOSECONDS_PER_SECOND, info.timestamp_scale)
        };
        let timescale = u32::try_from(timescale).expect("at most a billion");
        Self {
            timescale,
            ticks_per_raw,
            segment_end: info.duration.map(|duration| {
                (duration * info.timestamp_scale as f64 / 1e9 * f64::from(timescale)) as i64
            }),
        }
    }

    pub(crate) fn to_ticks(self, raw: i64) -> Result<i64> {
        raw.checked_mul(self.ticks_per_raw as i64)
            .ok_or_else(|| limit("WebM timestamp overflow"))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TrackEntry {
    pub(crate) number: u64,
    pub(crate) codec_id: String,
    /// `Some` for a track that is indexed.
    pub(crate) indexed: Option<IndexedTrack>,
}

#[derive(Clone, Debug)]
pub(crate) struct IndexedTrack {
    pub(crate) codec: Codec,
    pub(crate) media: TrackMedia,
    pub(crate) decoder_config: Vec<u8>,
    pub(crate) default_duration_ns: Option<u64>,
    pub(crate) frames: Vec<Frame>,
    pub(crate) blocks: Vec<Block>,
    /// A Vorbis track's frames' first bytes, in frame order; see
    /// [`Track::vorbis_packet_heads`].
    pub(crate) vorbis_packet_heads: Vec<u8>,
    /// A FLAC track's frames' block sizes, in frame order; see
    /// [`Track::flac_block_sizes`].
    pub(crate) flac_block_sizes: Vec<u32>,
    /// An ALAC track's frames' lengths, in frame order; see
    /// [`Track::alac_frame_lengths`].
    pub(crate) alac_frame_lengths: Vec<u32>,
    /// An ALAC track's magic cookie, whose frame length a whole frame's
    /// header leaves implicit.
    pub(crate) alac_config: Option<AlacConfig>,
    /// An MPEG audio track's layer; see [`Track::mpeg_audio_layer`].
    pub(crate) mpeg_audio_layer: Option<u8>,
    /// An AAC track's access-unit length; see [`Track::aac_frame_length`].
    pub(crate) aac_frame_length: Option<u32>,
    /// A video track's Dolby Vision configuration; see
    /// [`Track::dolby_vision`].
    pub(crate) dolby_vision: Option<DolbyVisionConfig>,
}

/// What an indexed track carries.
#[derive(Clone, Debug)]
pub(crate) enum TrackMedia {
    Video(VideoDimensions),
    Audio {
        channels: u16,
        sample_rate: u32,
        codec_delay_ns: Option<u64>,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Frame {
    offset: u64,
    size: u32,
    /// `false` for a decode-only frame that is never presented, such as a
    /// hidden VP8 alternate reference stored as a block of its own.
    shown: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Block {
    /// Raw timestamp in `TimestampScale` ticks.
    timestamp: i64,
    /// `DiscardPadding`, in nanoseconds.
    pub(crate) discard_padding_ns: i64,
    first_frame: usize,
    frames: u32,
    keyframe: bool,
    /// Whether any of the block's frames is presented.
    shown: bool,
    /// `BlockDuration`, in raw ticks.
    duration: Option<u64>,
    cluster_offset: u64,
}

/// What a [`Scan::cluster_blocks`] visitor wants after a block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Visit {
    Continue,
    Stop,
}

pub(crate) struct Scan<'a, S: ?Sized> {
    pub(crate) source: &'a S,
    pub(crate) options: &'a WebmDemuxerOptions,
    pub(crate) elements: u64,
}

impl<S: ByteSource + ?Sized> Scan<'_, S> {
    /// Reads the element header at `start`, which must end by `parent_end`.
    pub(crate) async fn header(&mut self, start: u64, parent_end: u64) -> Result<Header> {
        self.elements = self
            .elements
            .checked_add(1)
            .ok_or_else(|| limit("WebM element count overflow"))?;
        if self.elements > self.options.max_elements {
            return Err(limit("WebM element count limit exceeded"));
        }
        let available = parent_end
            .checked_sub(start)
            .ok_or_else(|| malformed("EBML element starts outside its parent"))?;
        let mut bytes = [0_u8; MAX_HEADER];
        let wanted = usize::try_from(available.min(MAX_HEADER as u64)).expect("bounded");
        read_exact(self.source, start, &mut bytes[..wanted]).await?;
        let bytes = &bytes[..wanted];
        let (id, id_length) = read_id(bytes)?;
        let (size, size_length) = ebml::read_vint(&bytes[id_length..])?;
        let data_start = start + (id_length + size_length) as u64;
        let end = match size {
            Some(size) => {
                let end = data_start
                    .checked_add(size)
                    .ok_or_else(|| malformed("EBML element size overflow"))?;
                if end > parent_end {
                    return Err(malformed("EBML element exceeds its parent"));
                }
                Some(end)
            }
            None => None,
        };
        Ok(Header {
            id,
            start,
            data_start,
            end,
        })
    }

    pub(crate) async fn payload(&self, header: Header, end: u64) -> Result<Vec<u8>> {
        let length = end - header.data_start;
        if length > self.options.max_element_bytes {
            return Err(limit("WebM element exceeds the configured element limit"));
        }
        ensure_bytes(length, self.options, "WebM element")?;
        let mut bytes = vec![0_u8; length as usize];
        read_exact(self.source, header.data_start, &mut bytes).await?;
        Ok(bytes)
    }

    /// Indexes one Cluster's blocks and returns where the Cluster ends. An
    /// unknown-size Cluster ends at the next Segment child or EBML header.
    async fn cluster(
        &mut self,
        cluster: Header,
        segment_end: u64,
        tracks: &mut [TrackEntry],
    ) -> Result<u64> {
        let options = self.options;
        let (end, _) = self
            .cluster_blocks(cluster, segment_end, |block| {
                block.commit(tracks, cluster.start, options)?;
                Ok(Visit::Continue)
            })
            .await?;
        Ok(end)
    }

    /// Hands each of one Cluster's blocks to `visit`, in file order, until it
    /// asks to stop. Returns where the Cluster ends, and whether `visit`
    /// stopped it. An unknown-size Cluster ends at the next Segment child or
    /// EBML header.
    pub(crate) async fn cluster_blocks(
        &mut self,
        cluster: Header,
        segment_end: u64,
        mut visit: impl FnMut(ParsedBlock) -> Result<Visit>,
    ) -> Result<(u64, bool)> {
        let end = cluster.end.unwrap_or(segment_end);
        let mut timestamp = None;
        let mut cursor = cluster.data_start;
        while cursor < end {
            let header = self.header(cursor, end).await?;
            if cluster.end.is_none()
                && (ebml::is_segment_child(header.id)
                    || matches!(header.id, ebml::EBML | ebml::SEGMENT))
            {
                return Ok((cursor, false));
            }
            let element_end = header.known_end()?;
            let block = match header.id {
                ebml::TIMESTAMP => {
                    if element_end - header.data_start > 8 {
                        return Err(malformed("WebM Cluster timestamp is too long"));
                    }
                    let value = read_uint(&self.payload(header, element_end).await?)?;
                    timestamp = Some(
                        i64::try_from(value)
                            .map_err(|_| malformed("WebM Cluster timestamp is out of range"))?,
                    );
                    None
                }
                ebml::SIMPLE_BLOCK => {
                    let timestamp = timestamp
                        .ok_or_else(|| malformed("a WebM block precedes its Cluster timestamp"))?;
                    Some(
                        self.block(header.data_start, element_end, timestamp, None, None)
                            .await?,
                    )
                }
                ebml::BLOCK_GROUP => {
                    let timestamp = timestamp
                        .ok_or_else(|| malformed("a WebM block precedes its Cluster timestamp"))?;
                    Some(self.block_group(header, element_end, timestamp).await?)
                }
                _ => None,
            };
            if let Some(block) = block
                && visit(block)? == Visit::Stop
            {
                return Ok((end, true));
            }
            cursor = element_end;
        }
        Ok((end, false))
    }

    async fn block_group(
        &mut self,
        group: Header,
        end: u64,
        timestamp: i64,
    ) -> Result<ParsedBlock> {
        let mut block = None;
        let mut duration = None;
        let mut discard_padding = 0;
        let mut references = 0_u32;
        let mut cursor = group.data_start;
        while cursor < end {
            let header = self.header(cursor, end).await?;
            let element_end = header.known_end()?;
            match header.id {
                ebml::BLOCK => block = Some((header.data_start, element_end)),
                ebml::BLOCK_DURATION => {
                    if element_end - header.data_start > 8 {
                        return Err(malformed("WebM BlockDuration is too long"));
                    }
                    duration = Some(read_uint(&self.payload(header, element_end).await?)?);
                }
                ebml::REFERENCE_BLOCK => references = references.saturating_add(1),
                ebml::DISCARD_PADDING => {
                    if element_end - header.data_start > 8 {
                        return Err(malformed("WebM DiscardPadding is too long"));
                    }
                    discard_padding = read_int(&self.payload(header, element_end).await?)?;
                }
                _ => {}
            }
            cursor = element_end;
        }
        let (start, block_end) =
            block.ok_or_else(|| malformed("a WebM BlockGroup contains no Block"))?;
        // A Block's flags carry no keyframe bit; a block that references no
        // other block is the random-access point.
        let mut parsed = self
            .block(start, block_end, timestamp, Some(references == 0), duration)
            .await?;
        parsed.discard_padding_ns = discard_padding;
        Ok(parsed)
    }

    /// Parses a block's header and lacing. Only an unlaced block's first few
    /// bytes are read; a laced one is read whole, bounded like any element,
    /// because its lace sizes precede its frames.
    async fn block(
        &self,
        start: u64,
        end: u64,
        cluster_timestamp: i64,
        keyframe: Option<bool>,
        duration: Option<u64>,
    ) -> Result<ParsedBlock> {
        let length = end - start;
        let mut prefix = [0_u8; BLOCK_PREFIX];
        let wanted = usize::try_from(length.min(BLOCK_PREFIX as u64)).expect("bounded");
        read_exact(self.source, start, &mut prefix[..wanted]).await?;
        let prefix = &prefix[..wanted];
        let (track, track_length) = read_known_vint(prefix)?;
        let header_length = track_length + 3;
        if prefix.len() < header_length {
            return Err(malformed("WebM block header is truncated"));
        }
        let relative = i16::from_be_bytes([prefix[track_length], prefix[track_length + 1]]);
        let flags = prefix[track_length + 2];
        let lacing = (flags >> 1) & 0b11;
        let frames = if lacing == 0 {
            let size = length - header_length as u64;
            vec![(
                start + header_length as u64,
                frame_size(size)?,
                FrameHead::new(&prefix[header_length..]),
            )]
        } else {
            if length > self.options.max_element_bytes {
                return Err(limit(
                    "laced WebM block exceeds the configured element limit",
                ));
            }
            ensure_bytes(length, self.options, "laced WebM block")?;
            let mut bytes = vec![0_u8; length as usize];
            read_exact(self.source, start, &mut bytes).await?;
            parse_lacing(&bytes, header_length, lacing)?
                .into_iter()
                .map(|(offset, size)| {
                    let head = FrameHead::new(&bytes[offset..offset + size]);
                    Ok((start + offset as u64, frame_size(size as u64)?, head))
                })
                .collect::<Result<_>>()?
        };
        Ok(ParsedBlock {
            track,
            timestamp: cluster_timestamp
                .checked_add(i64::from(relative))
                .ok_or_else(|| malformed("WebM block timestamp overflow"))?,
            keyframe: keyframe.unwrap_or(flags & 0x80 != 0),
            invisible: flags & INVISIBLE != 0,
            duration,
            discard_padding_ns: 0,
            frames,
        })
    }
}

pub(crate) struct ParsedBlock {
    pub(crate) track: u64,
    /// Raw timestamp in `TimestampScale` ticks.
    pub(crate) timestamp: i64,
    keyframe: bool,
    invisible: bool,
    duration: Option<u64>,
    discard_padding_ns: i64,
    /// Each frame's offset, size and first bytes.
    frames: Vec<(u64, u32, FrameHead)>,
}

/// The first bytes of a frame, up to [`FRAME_HEAD`] of them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameHead {
    bytes: [u8; FRAME_HEAD],
    length: u8,
}

impl FrameHead {
    fn new(frame: &[u8]) -> Self {
        let length = frame.len().min(FRAME_HEAD);
        let mut bytes = [0; FRAME_HEAD];
        bytes[..length].copy_from_slice(&frame[..length]);
        Self {
            bytes,
            length: length as u8,
        }
    }

    fn bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.length)]
    }

    fn first(&self) -> Option<u8> {
        self.bytes().first().copied()
    }
}

impl ParsedBlock {
    /// Whether any of the block's frames is presented, as
    /// [`Self::commit`] decides it for a track of `codec`.
    pub(crate) fn is_shown(&self, codec: Codec) -> bool {
        self.frames
            .iter()
            .any(|(_, _, head)| frame_shown(codec, self.invisible, head.first()))
    }

    pub(crate) fn commit(
        self,
        tracks: &mut [TrackEntry],
        cluster_offset: u64,
        options: &WebmDemuxerOptions,
    ) -> Result<()> {
        let entry = tracks
            .iter_mut()
            .find(|entry| entry.number == self.track)
            .ok_or_else(|| malformed("a WebM block references an undeclared track"))?;
        let Some(track) = entry.indexed.as_mut() else {
            return Ok(());
        };
        let total = track.frames.len() + self.frames.len();
        if total > options.max_samples_per_track as usize {
            return Err(limit("WebM track sample limit exceeded"));
        }
        ensure_allocation(
            total,
            std::mem::size_of::<Frame>()
                + std::mem::size_of::<TrackSample>()
                + usize::from(track.codec == Codec::Vorbis)
                + if matches!(track.codec, Codec::Flac | Codec::Alac) {
                    std::mem::size_of::<u32>()
                } else {
                    0
                },
            options,
            "WebM sample index",
        )?;
        let first_frame = track.frames.len();
        for (offset, size, head) in self.frames {
            let shown = frame_shown(track.codec, self.invisible, head.first());
            if track.codec == Codec::Vorbis {
                // A frame is never empty, so its first byte was read.
                track.vorbis_packet_heads.push(
                    head.first()
                        .ok_or_else(|| malformed("WebM block header is truncated"))?,
                );
            }
            if track.codec == Codec::Flac {
                track
                    .flac_block_sizes
                    .push(crate::flac_frame_block_size(head.bytes())?);
            }
            if let Some(config) = &track.alac_config {
                track
                    .alac_frame_lengths
                    .push(crate::alac_frame_length(head.bytes(), config)?);
            }
            track.frames.push(Frame {
                offset,
                size,
                shown,
            });
        }
        track.blocks.push(Block {
            timestamp: self.timestamp,
            discard_padding_ns: self.discard_padding_ns,
            first_frame,
            frames: u32::try_from(track.frames.len() - first_frame)
                .expect("a lace holds at most 256 frames"),
            keyframe: self.keyframe,
            shown: track.frames[first_frame..].iter().any(|frame| frame.shown),
            duration: self.duration,
            cluster_offset,
        });
        Ok(())
    }
}

/// Whether a frame of a `codec` block is presented.
///
/// A VP8 frame with `show_frame` (bit 4 of its frame tag) clear is decoded for
/// its references but never presented (RFC 6386 section 9.1), and Matroska's
/// invisible flag says the same of the whole block.
///
/// A VP9 block is a chunk that shows one frame, carrying hidden frames ahead
/// of it in a superframe; whether a chunk shows a frame is only known from its
/// last frame, so a block that does not is identified by the invisible flag
/// alone.
fn frame_shown(codec: Codec, invisible: bool, first_byte: Option<u8>) -> bool {
    match codec {
        Codec::Vp8 => !invisible && first_byte.is_none_or(|tag| tag & 0x10 != 0),
        Codec::Vp9 => !invisible,
        _ => true,
    }
}

/// Splits a laced block into `(offset, size)` frames relative to the block.
fn parse_lacing(bytes: &[u8], header_length: usize, lacing: u8) -> Result<Vec<(usize, usize)>> {
    let count = usize::from(
        *bytes
            .get(header_length)
            .ok_or_else(|| malformed("WebM lace count is truncated"))?,
    ) + 1;
    let mut cursor = header_length + 1;
    let mut sizes = Vec::with_capacity(count);
    match lacing {
        // Xiph: each size but the last is a run of 255s plus a final byte.
        0b01 => {
            for _ in 1..count {
                let mut size = 0_usize;
                loop {
                    let byte = *bytes
                        .get(cursor)
                        .ok_or_else(|| malformed("WebM Xiph lace size is truncated"))?;
                    cursor += 1;
                    size += usize::from(byte);
                    if byte != 255 {
                        break;
                    }
                }
                sizes.push(size);
            }
        }
        // EBML: the first size, then signed differences from the previous.
        0b11 => {
            if count > 1 {
                let (first, length) = read_known_vint(&bytes[cursor..])?;
                cursor += length;
                let mut size = i64::try_from(first)
                    .map_err(|_| malformed("WebM EBML lace size is out of range"))?;
                sizes.push(size as usize);
                for _ in 2..count {
                    let (difference, length) = ebml::read_signed_vint(&bytes[cursor..])?;
                    cursor += length;
                    size = size
                        .checked_add(difference)
                        .filter(|&size| size >= 0)
                        .ok_or_else(|| malformed("WebM EBML lace size is negative"))?;
                    sizes.push(size as usize);
                }
            }
        }
        // Fixed: every frame is the same size.
        _ => {
            let data = bytes.len().saturating_sub(cursor);
            if data % count != 0 {
                return Err(malformed("WebM fixed-size lace does not divide its block"));
            }
            sizes.extend(std::iter::repeat_n(data / count, count - 1));
        }
    }
    let laced: usize = sizes.iter().sum();
    let last = bytes
        .len()
        .checked_sub(cursor)
        .and_then(|data| data.checked_sub(laced))
        .ok_or_else(|| malformed("WebM lace sizes exceed their block"))?;
    sizes.push(last);
    let mut frames = Vec::with_capacity(count);
    for size in sizes {
        if size == 0 {
            return Err(malformed("WebM lace contains an empty frame"));
        }
        frames.push((cursor, size));
        cursor += size;
    }
    Ok(frames)
}

pub(crate) fn parse_ebml_header(payload: &[u8]) -> Result<String> {
    let mut doc_type = None;
    for child in children(payload) {
        let (id, value) = child?;
        match id {
            ebml::EBML_READ_VERSION if read_uint(value)? > 1 => {
                return Err(unsupported(
                    "WebM requires an unsupported EBML reader version",
                ));
            }
            ebml::EBML_MAX_ID_LENGTH if read_uint(value)? > 4 => {
                return Err(unsupported(
                    "WebM element IDs longer than four bytes are unsupported",
                ));
            }
            ebml::EBML_MAX_SIZE_LENGTH if read_uint(value)? > 8 => {
                return Err(unsupported(
                    "WebM element sizes longer than eight bytes are unsupported",
                ));
            }
            ebml::DOC_TYPE_READ_VERSION if read_uint(value)? > 4 => {
                return Err(unsupported(
                    "WebM requires an unsupported Matroska reader version",
                ));
            }
            ebml::DOC_TYPE => doc_type = Some(read_string(value)?),
            _ => {}
        }
    }
    // `DocType` defaults to `matroska` when the header leaves it out.
    let doc_type = doc_type.unwrap_or_else(|| "matroska".to_owned());
    match doc_type.as_str() {
        "webm" | "matroska" => Ok(doc_type),
        _ => Err(unsupported("EBML document type is not WebM or Matroska")),
    }
}

pub(crate) fn parse_info(payload: &[u8]) -> Result<Info> {
    let mut info = Info {
        timestamp_scale: DEFAULT_TIMESTAMP_SCALE,
        duration: None,
    };
    for child in children(payload) {
        let (id, value) = child?;
        match id {
            ebml::TIMESTAMP_SCALE => info.timestamp_scale = read_uint(value)?,
            ebml::DURATION => info.duration = Some(read_float(value)?),
            _ => {}
        }
    }
    if info.timestamp_scale == 0 {
        return Err(malformed("WebM TimestampScale must be nonzero"));
    }
    if info
        .duration
        .is_some_and(|duration| !duration.is_finite() || duration < 0.0)
    {
        return Err(malformed("WebM Duration is not a valid time"));
    }
    Ok(info)
}

pub(crate) fn parse_tracks(
    payload: &[u8],
    options: &WebmDemuxerOptions,
) -> Result<Vec<TrackEntry>> {
    let mut entries: Vec<TrackEntry> = Vec::new();
    for child in children(payload) {
        let (id, value) = child?;
        if id != ebml::TRACK_ENTRY {
            continue;
        }
        if entries.len() >= usize::from(options.limits.max_tracks) {
            return Err(limit("WebM track count exceeds the configured limit"));
        }
        let entry = parse_track_entry(value, options)?;
        if entries.iter().any(|other| other.number == entry.number) {
            return Err(malformed("WebM declares a track number twice"));
        }
        entries.push(entry);
    }
    Ok(entries)
}

fn parse_track_entry(payload: &[u8], options: &WebmDemuxerOptions) -> Result<TrackEntry> {
    let mut number = None;
    let mut track_type = None;
    let mut codec_id = None;
    let mut codec_private = None;
    let mut default_duration = None;
    let mut codec_delay = None;
    let mut encoded = false;
    let mut width = None;
    let mut height = None;
    let mut color = None;
    let mut sampling_frequency = None;
    let mut output_sampling_frequency = None;
    let mut channels = None;
    let mut bit_depth = None;
    let mut dolby_vision = None;
    for child in children(payload) {
        let (id, value) = child?;
        match id {
            ebml::TRACK_NUMBER => number = Some(read_uint(value)?),
            ebml::TRACK_TYPE => track_type = Some(read_uint(value)?),
            ebml::CODEC_ID => codec_id = Some(read_string(value)?),
            ebml::CODEC_PRIVATE => codec_private = Some(value),
            ebml::DEFAULT_DURATION => default_duration = Some(read_uint(value)?),
            ebml::CODEC_DELAY => codec_delay = Some(read_uint(value)?),
            ebml::AUDIO => {
                for child in children(value) {
                    let (id, value) = child?;
                    match id {
                        ebml::SAMPLING_FREQUENCY => sampling_frequency = Some(read_float(value)?),
                        ebml::OUTPUT_SAMPLING_FREQUENCY => {
                            output_sampling_frequency = Some(read_float(value)?);
                        }
                        ebml::CHANNELS => channels = Some(read_uint(value)?),
                        ebml::BIT_DEPTH => bit_depth = Some(read_uint(value)?),
                        _ => {}
                    }
                }
            }
            ebml::CONTENT_ENCODINGS => encoded = true,
            ebml::BLOCK_ADDITION_MAPPING => {
                dolby_vision = dolby_vision.or(dolby_vision_mapping(value)?);
            }
            ebml::VIDEO => {
                for child in children(value) {
                    let (id, value) = child?;
                    match id {
                        ebml::PIXEL_WIDTH => width = Some(read_uint(value)?),
                        ebml::PIXEL_HEIGHT => height = Some(read_uint(value)?),
                        ebml::COLOR => color = Some(value),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    let number = number
        .filter(|&number| number != 0)
        .ok_or_else(|| malformed("WebM track has no nonzero TrackNumber"))?;
    let codec_id = codec_id.ok_or_else(|| malformed("WebM track has no CodecID"))?;
    if track_type == Some(ebml::TRACK_TYPE_AUDIO)
        && let Some(codec) = audio_codec(&codec_id)
    {
        if encoded {
            return Err(unsupported(
                "compressed or encrypted WebM audio tracks are unsupported",
            ));
        }
        // The codec's own header is authoritative for the format; the Audio
        // element only has to agree with it. MPEG audio has no header outside
        // its frames, so the Audio element is all there is.
        let (decoder_config, header_channels, sample_rate) = match codec {
            Codec::Mp3 => mp3_track_format(&codec_id, sampling_frequency, channels)?,
            Codec::Pcm if codec_id == ACM_CODEC_ID => {
                match acm_track_format(codec_private, sampling_frequency, channels) {
                    Some(Ok(format)) => format,
                    Some(Err(error)) if error.kind() != ErrorKind::Unsupported => {
                        return Err(error);
                    }
                    // Any other ACM format is skipped like any other
                    // unsupported codec.
                    _ => {
                        return Ok(TrackEntry {
                            number,
                            codec_id,
                            indexed: None,
                        });
                    }
                }
            }
            Codec::Pcm => pcm_track_format(&codec_id, sampling_frequency, channels, bit_depth)?,
            Codec::Aac => {
                let format = AacTrackFormat {
                    codec_id: &codec_id,
                    codec_private,
                    sampling_frequency,
                    output_sampling_frequency,
                    channels,
                };
                match format.resolve() {
                    Ok(resolved) => resolved,
                    // A profile zvidlib has no decoder for, such as AAC Main
                    // or LTP, is skipped like any other unsupported codec.
                    Err(error) if error.kind() == ErrorKind::Unsupported => {
                        return Ok(TrackEntry {
                            number,
                            codec_id,
                            indexed: None,
                        });
                    }
                    Err(error) => return Err(error),
                }
            }
            // A Dolby track's configuration is read from its first sync
            // frames once its blocks are indexed; until then the Audio
            // element describes it.
            Codec::Ac3 | Codec::Eac3 => ac3_track_format(&codec_id, sampling_frequency, channels)?,
            Codec::Opus => {
                let private = codec_private
                    .ok_or_else(|| malformed(format!("{codec_id} track has no CodecPrivate")))?;
                let head = OpusHead::from_identification_header(private)?;
                (head.to_dops(), u16::from(head.channels), OPUS_SAMPLE_RATE)
            }
            Codec::Alac => {
                let private = codec_private
                    .ok_or_else(|| malformed(format!("{codec_id} track has no CodecPrivate")))?;
                let config = AlacConfig::from_magic_cookie(private)?;
                (
                    config.to_mp4_box(),
                    u16::from(config.channels),
                    config.sample_rate,
                )
            }
            Codec::Flac => {
                let private = codec_private
                    .ok_or_else(|| malformed(format!("{codec_id} track has no CodecPrivate")))?;
                let config = FlacConfig::from_codec_private(private)?;
                (
                    config.to_dfla(),
                    u16::from(config.channels),
                    config.sample_rate,
                )
            }
            _ => {
                let private = codec_private
                    .ok_or_else(|| malformed(format!("{codec_id} track has no CodecPrivate")))?;
                let config = VorbisConfig::from_codec_private(private)?;
                (
                    private.to_vec(),
                    u16::from(config.channels),
                    config.sample_rate,
                )
            }
        };
        // An AAC track's Channels may count a parametric-stereo stream's
        // mono core; [`AacTrackFormat::resolve`] checks it.
        if codec != Codec::Aac
            && channels.is_some_and(|channels| channels != u64::from(header_channels))
        {
            return Err(malformed(format!(
                "{codec_id} Channels disagrees with its CodecPrivate"
            )));
        }
        if matches!(codec, Codec::Vorbis | Codec::Flac | Codec::Alac)
            && sampling_frequency.is_some_and(|rate| (rate - f64::from(sample_rate)).abs() > 0.5)
        {
            return Err(malformed(format!(
                "{codec_id} SamplingFrequency disagrees with its CodecPrivate"
            )));
        }
        if u32::from(header_channels) > u32::from(options.limits.max_audio_channels)
            || sample_rate > options.limits.max_sample_rate
        {
            return Err(limit(
                "WebM audio channels or sample rate exceed the configured limits",
            ));
        }
        let mpeg_audio_layer = mpeg_audio_layer(&codec_id);
        let alac_config = if codec == Codec::Alac {
            Some(AlacConfig::from_mp4_box(&decoder_config)?)
        } else {
            None
        };
        let aac_frame_length = (codec == Codec::Aac)
            .then(|| aac_frame_length(&decoder_config, sample_rate, header_channels))
            .transpose()?;
        return Ok(TrackEntry {
            number,
            codec_id,
            indexed: Some(IndexedTrack {
                codec,
                media: TrackMedia::Audio {
                    channels: header_channels,
                    sample_rate,
                    codec_delay_ns: codec_delay,
                },
                decoder_config,
                default_duration_ns: default_duration.filter(|&duration| duration > 0),
                frames: Vec::new(),
                blocks: Vec::new(),
                vorbis_packet_heads: Vec::new(),
                flac_block_sizes: Vec::new(),
                alac_frame_lengths: Vec::new(),
                alac_config,
                mpeg_audio_layer,
                aac_frame_length,
                dolby_vision: None,
            }),
        });
    }
    if track_type != Some(ebml::TRACK_TYPE_VIDEO) {
        return Ok(TrackEntry {
            number,
            codec_id,
            indexed: None,
        });
    }
    let codec = video_codec(&codec_id)
        .ok_or_else(|| unsupported(format!("unsupported WebM video codec {codec_id}")))?;
    if encoded {
        return Err(unsupported(
            "compressed or encrypted WebM video tracks are unsupported",
        ));
    }
    let dimension = |value: Option<u64>, name: &str| -> Result<u32> {
        value
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| malformed(format!("WebM video track has no valid {name}")))
    };
    let dimensions = VideoDimensions::new(
        dimension(width, "PixelWidth")?,
        dimension(height, "PixelHeight")?,
        &options.limits,
    )?;
    let decoder_config = decoder_config(codec, codec_private, color)?;
    Ok(TrackEntry {
        number,
        codec_id,
        indexed: Some(IndexedTrack {
            codec,
            media: TrackMedia::Video(dimensions),
            decoder_config,
            default_duration_ns: default_duration.filter(|&duration| duration > 0),
            frames: Vec::new(),
            blocks: Vec::new(),
            vorbis_packet_heads: Vec::new(),
            flac_block_sizes: Vec::new(),
            alac_frame_lengths: Vec::new(),
            alac_config: None,
            mpeg_audio_layer: None,
            aac_frame_length: None,
            dolby_vision,
        }),
    })
}

/// The Dolby Vision configuration a `BlockAdditionMapping` declares, or
/// `None` when it maps some other kind of block addition. A Dolby Vision
/// mapping whose record is missing or too short to read is ignored like an
/// unknown one, so the track still plays as its base layer.
fn dolby_vision_mapping(payload: &[u8]) -> Result<Option<DolbyVisionConfig>> {
    let mut kind = None;
    let mut extra_data = None;
    for child in children(payload) {
        let (id, value) = child?;
        match id {
            ebml::BLOCK_ADD_ID_TYPE => kind = Some(read_uint(value)?),
            ebml::BLOCK_ADD_ID_EXTRA_DATA => extra_data = Some(value),
            _ => {}
        }
    }
    let is_dolby_vision = matches!(
        kind,
        Some(
            MATROSKA_BLOCK_ADD_ID_TYPE_DVCC
                | MATROSKA_BLOCK_ADD_ID_TYPE_DVVC
                | MATROSKA_BLOCK_ADD_ID_TYPE_DVWC
        )
    );
    Ok(extra_data
        .filter(|_| is_dolby_vision)
        .and_then(|record| DolbyVisionConfig::parse(record).ok()))
}

/// The codec indexed for a Matroska video `CodecID`, or `None` when zvidlib
/// has no decoder for it.
fn video_codec(codec_id: &str) -> Option<Codec> {
    match codec_id {
        "V_AV1" => Some(Codec::Av1),
        "V_MPEG4/ISO/AVC" => Some(Codec::H264),
        "V_MPEGH/ISO/HEVC" => Some(Codec::Hevc),
        "V_VP8" => Some(Codec::Vp8),
        "V_VP9" => Some(Codec::Vp9),
        _ => None,
    }
}

/// The codec indexed for a Matroska audio `CodecID`, or `None` when zvidlib
/// has no decoder for it. An Opus track's `decoder_config` is its `OpusHead`
/// rewritten as the `dOps` box an MP4 Opus track carries, so
/// [`Track::opus_config`] reads either, and a FLAC track's is its metadata
/// blocks rewritten as the `dfLa` box an MP4 FLAC track carries, which
/// [`Track::flac_config`] reads, and an ALAC track's is its magic cookie
/// wrapped in the `alac` box an MP4 ALAC track carries, which
/// [`Track::alac_config`] reads; a Vorbis track's is its `CodecPrivate` as
/// stored, which [`Track::vorbis_config`] reads. MPEG audio of every layer
/// is [`Codec::Mp3`], which [`mpeg_audio_layer`] tells apart. An AAC track's
/// is its `AudioSpecificConfig` wrapped in the `esds` box an MP4 AAC track
/// carries, which [`Track::aac_config`] reads; see [`AacTrackFormat`]. An
/// AC-3 or E-AC-3 track's is the `dac3` or `dec3` box its first sync frames
/// describe, which [`Track::ac3_config`] and [`Track::eac3_config`] read.
fn audio_codec(codec_id: &str) -> Option<Codec> {
    match codec_id {
        "A_OPUS" => Some(Codec::Opus),
        "A_AAC" => Some(Codec::Aac),
        _ if legacy_aac_profile(codec_id).is_some() => Some(Codec::Aac),
        "A_VORBIS" => Some(Codec::Vorbis),
        "A_FLAC" => Some(Codec::Flac),
        "A_ALAC" => Some(Codec::Alac),
        "A_MPEG/L1" | "A_MPEG/L2" | "A_MPEG/L3" => Some(Codec::Mp3),
        "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE" => Some(Codec::Pcm),
        // Video for Windows audio, read when its WAVEFORMATEX names G.711
        // A-law or μ-law; see `acm_track_format`.
        ACM_CODEC_ID => Some(Codec::Pcm),
        "A_AC3" => Some(Codec::Ac3),
        "A_EAC3" => Some(Codec::Eac3),
        _ => None,
    }
}

/// The profile a legacy Matroska AAC `CodecID` names, which comes before
/// `A_AAC` and its `CodecPrivate`: `Some(false)` for AAC-LC (`A_AAC/MPEG2/LC`
/// or `A_AAC/MPEG4/LC`) and `Some(true)` for HE-AAC (`.../LC/SBR`). `None`
/// for any other ID, the Main, SSR and LTP profiles included: zvidlib decodes
/// only an AAC-LC core, so those tracks are skipped.
fn legacy_aac_profile(codec_id: &str) -> Option<bool> {
    let profile = codec_id
        .strip_prefix("A_AAC/MPEG2/")
        .or_else(|| codec_id.strip_prefix("A_AAC/MPEG4/"))?;
    match profile {
        "LC" => Some(false),
        "LC/SBR" => Some(true),
        _ => None,
    }
}

/// What a Matroska AAC track entry says about its stream.
struct AacTrackFormat<'a> {
    codec_id: &'a str,
    codec_private: Option<&'a [u8]>,
    sampling_frequency: Option<f64>,
    output_sampling_frequency: Option<f64>,
    channels: Option<u64>,
}

impl AacTrackFormat<'_> {
    /// The track's decoder configuration, channels and sample rate. The
    /// `CodecPrivate` is the `AudioSpecificConfig`, and becomes the `esds`
    /// box an MP4 AAC track carries, resolved against the `Audio` element as
    /// an MP4 track's is against its sample entry: an `OutputSamplingFrequency`
    /// (or a `SamplingFrequency`) of twice the configuration's rate signals
    /// SBR the configuration leaves implicit. A legacy `A_AAC/MPEG2/*` or
    /// `A_AAC/MPEG4/*` track may have no `CodecPrivate`, and its
    /// configuration is made from the profile in its `CodecID`, its
    /// `SamplingFrequency` and its `Channels`. Fails with
    /// [`ErrorKind::Unsupported`] for a stream whose core is not AAC-LC.
    fn resolve(&self) -> Result<(Vec<u8>, u16, u32)> {
        let codec_id = self.codec_id;
        let rate = |value: Option<f64>, name: &str| -> Result<Option<u32>> {
            value
                .map(|rate| {
                    (rate.is_finite() && rate >= 1.0 && rate.fract() == 0.0)
                        .then(|| u32::try_from(rate as u64).ok())
                        .flatten()
                        .ok_or_else(|| malformed(format!("{codec_id} track has an invalid {name}")))
                })
                .transpose()
        };
        let sampling_frequency = rate(self.sampling_frequency, "SamplingFrequency")?;
        let output_sampling_frequency =
            rate(self.output_sampling_frequency, "OutputSamplingFrequency")?;
        let channels = self
            .channels
            .map(|channels| {
                u16::try_from(channels)
                    .ok()
                    .filter(|&channels| channels > 0)
                    .ok_or_else(|| malformed(format!("{codec_id} track has invalid Channels")))
            })
            .transpose()?;
        let asc = match (self.codec_private, legacy_aac_profile(codec_id)) {
            (Some(private), _) if !private.is_empty() => private.to_vec(),
            (_, Some(sbr)) => {
                let core_rate = sampling_frequency.ok_or_else(|| {
                    malformed(format!("{codec_id} track has no SamplingFrequency"))
                })?;
                let channel_config = match channels.unwrap_or(1) {
                    channels @ 1..=6 => channels as u8,
                    8 => 7,
                    _ => {
                        return Err(unsupported(format!(
                            "{codec_id} tracks without CodecPrivate must have 1 to 6 or 8 channels"
                        )));
                    }
                };
                let sbr_rate = sbr.then(|| {
                    output_sampling_frequency
                        .filter(|&output| output != core_rate)
                        .unwrap_or(core_rate.saturating_mul(2))
                });
                crate::aac_config::synthesize_aac_lc_config(core_rate, channel_config, sbr_rate)?
            }
            _ => return Err(malformed(format!("{codec_id} track has no CodecPrivate"))),
        };
        let esds = crate::esds::esds_box(&asc);
        let entry_rate = output_sampling_frequency
            .or(sampling_frequency)
            .unwrap_or(0);
        // Without Channels, the configuration's own count stands.
        let channels = match channels {
            Some(channels) => channels,
            None => u16::from(AudioSpecificConfig::parse(&asc)?.channel_config),
        };
        let config = parse_aac_config(&esds, entry_rate, channels)?;
        Ok((
            crate::esds::esds_box(&config.audio_specific_config),
            config.channels,
            config.sample_rate,
        ))
    }
}

/// The PCM frames each access unit of a Matroska AAC track decodes to, which
/// [`Track::aac_frame_length`] records.
fn aac_frame_length(decoder_config: &[u8], sample_rate: u32, channels: u16) -> Result<u32> {
    Ok(parse_aac_config(decoder_config, sample_rate, channels)?.frame_length())
}

/// The MPEG audio layer a Matroska `CodecID` names, which
/// [`Track::mpeg_audio_layer`] records so every packet's decoded length is
/// known from the index: a Layer II frame is 1152 samples at any rate, where
/// a Layer III one is 576 below 32 kHz.
fn mpeg_audio_layer(codec_id: &str) -> Option<u8> {
    match codec_id {
        "A_MPEG/L1" => Some(1),
        "A_MPEG/L2" => Some(2),
        "A_MPEG/L3" => Some(3),
        _ => None,
    }
}

/// The decoder configuration, channels and sample rate of an `A_MPEG/L1`,
/// `A_MPEG/L2` or `A_MPEG/L3` track, from its `Audio` element: MPEG audio
/// carries no `CodecPrivate`, so the track's configuration is empty, as an
/// MP4 `.mp3` sample entry's is. `Channels` defaults to one, as Matroska
/// specifies.
fn mp3_track_format(
    codec_id: &str,
    sampling_frequency: Option<f64>,
    channels: Option<u64>,
) -> Result<(Vec<u8>, u16, u32)> {
    let sample_rate = sampling_frequency
        .filter(|rate| rate.is_finite() && *rate >= 1.0 && rate.fract() == 0.0)
        .and_then(|rate| u32::try_from(rate as u64).ok())
        .ok_or_else(|| malformed(format!("{codec_id} track has no valid SamplingFrequency")))?;
    let channels = match channels.unwrap_or(1) {
        channels @ 1..=2 => channels as u16,
        _ => {
            return Err(unsupported(format!(
                "{codec_id} tracks must have one or two channels"
            )));
        }
    };
    Ok((Vec::new(), channels, sample_rate))
}

/// The decoder configuration, channels and sample rate of an `A_PCM/*`
/// track, from its `Audio` element's `SamplingFrequency`, `Channels` and
/// `BitDepth`: PCM has no `CodecPrivate`. `Channels` defaults to one, as
/// Matroska specifies; the other two are required.
fn pcm_track_format(
    codec_id: &str,
    sampling_frequency: Option<f64>,
    channels: Option<u64>,
    bit_depth: Option<u64>,
) -> Result<(Vec<u8>, u16, u32)> {
    let sample_rate = sampling_frequency
        .filter(|rate| rate.is_finite() && *rate >= 1.0 && rate.fract() == 0.0)
        .and_then(|rate| u32::try_from(rate as u64).ok())
        .ok_or_else(|| malformed(format!("{codec_id} track has no valid SamplingFrequency")))?;
    let channels = u16::try_from(channels.unwrap_or(1))
        .map_err(|_| unsupported(format!("{codec_id} track has too many channels")))?;
    let bit_depth = bit_depth
        .and_then(|bits| u8::try_from(bits).ok())
        .ok_or_else(|| malformed(format!("{codec_id} track has no valid BitDepth")))?;
    let config = PcmConfig::from_matroska(codec_id, bit_depth, channels, sample_rate)
        .ok_or_else(|| unsupported(format!("unsupported Matroska PCM codec {codec_id}")))??;
    Ok((config.to_bytes(), config.channels, config.sample_rate))
}

/// The Matroska `CodecID` of Video for Windows audio, whose `CodecPrivate`
/// is a `WAVEFORMATEX` record.
const ACM_CODEC_ID: &str = "A_MS/ACM";

/// The decoder configuration, channels and sample rate of an `A_MS/ACM`
/// track whose `CodecPrivate` `WAVEFORMATEX` names G.711 A-law or μ-law, or
/// `None` for any other format. The record's channel count and sample rate
/// describe the stream; the `Audio` element, when present, must agree.
fn acm_track_format(
    codec_private: Option<&[u8]>,
    sampling_frequency: Option<f64>,
    channels: Option<u64>,
) -> Option<Result<(Vec<u8>, u16, u32)>> {
    let config = PcmConfig::from_waveformatex(codec_private.unwrap_or_default())?;
    Some(config.and_then(|config| {
        if channels.is_some_and(|channels| channels != u64::from(config.channels))
            || sampling_frequency.is_some_and(|rate| rate != f64::from(config.sample_rate))
        {
            return Err(malformed(
                "A_MS/ACM track's Audio element disagrees with its WAVEFORMATEX",
            ));
        }
        Ok((config.to_bytes(), config.channels, config.sample_rate))
    }))
}

/// The channels and sample rate of an `A_AC3` or `A_EAC3` track's `Audio`
/// element, which stand until its first sync frames are read, and an empty
/// decoder configuration for them to fill. `Channels` defaults to one, as
/// Matroska specifies.
fn ac3_track_format(
    codec_id: &str,
    sampling_frequency: Option<f64>,
    channels: Option<u64>,
) -> Result<(Vec<u8>, u16, u32)> {
    let sample_rate = sampling_frequency
        .filter(|rate| rate.is_finite() && *rate >= 1.0 && rate.fract() == 0.0)
        .and_then(|rate| u32::try_from(rate as u64).ok())
        .ok_or_else(|| malformed(format!("{codec_id} track has no valid SamplingFrequency")))?;
    let channels = u16::try_from(channels.unwrap_or(1))
        .ok()
        .filter(|&channels| channels > 0)
        .ok_or_else(|| malformed(format!("{codec_id} track has no valid Channels")))?;
    Ok((Vec::new(), channels, sample_rate))
}

/// Wraps a track's `CodecPrivate` in the MP4 box a [`Track`] carries, so
/// decoders configure from a WebM track exactly as from an MP4 one.
fn decoder_config(
    codec: Codec,
    codec_private: Option<&[u8]>,
    color: Option<&[u8]>,
) -> Result<Vec<u8>> {
    match codec {
        Codec::Av1 => {
            let record = codec_private
                .ok_or_else(|| malformed("V_AV1 track has no CodecPrivate av1C record"))?;
            let size = u32::try_from(record.len() + 8)
                .map_err(|_| limit("V_AV1 CodecPrivate is too large"))?;
            let mut config = Vec::with_capacity(size as usize);
            config.extend_from_slice(&size.to_be_bytes());
            config.extend_from_slice(b"av1C");
            config.extend_from_slice(record);
            Ok(config)
        }
        // An H.264 track's `CodecPrivate` is the `AVCDecoderConfigurationRecord`
        // an MP4 `avcC` box holds, and its blocks are the same
        // length-prefixed NAL units an MP4 sample is.
        Codec::H264 => {
            let record = codec_private.ok_or_else(|| {
                malformed("V_MPEG4/ISO/AVC track has no CodecPrivate avcC record")
            })?;
            if record.len() < 7 || record[0] != 1 {
                return Err(malformed(
                    "V_MPEG4/ISO/AVC CodecPrivate is not an AVCDecoderConfigurationRecord",
                ));
            }
            let size = u32::try_from(record.len() + 8)
                .map_err(|_| limit("V_MPEG4/ISO/AVC CodecPrivate is too large"))?;
            let mut config = Vec::with_capacity(size as usize);
            config.extend_from_slice(&size.to_be_bytes());
            config.extend_from_slice(b"avcC");
            config.extend_from_slice(record);
            Ok(config)
        }
        // An HEVC track's `CodecPrivate` is the
        // `HEVCDecoderConfigurationRecord` an MP4 `hvcC` box holds, and its
        // blocks are the same length-prefixed NAL units an MP4 sample is.
        Codec::Hevc => {
            let record = codec_private.ok_or_else(|| {
                malformed("V_MPEGH/ISO/HEVC track has no CodecPrivate hvcC record")
            })?;
            validate_hevc_record(record)?;
            let size = u32::try_from(record.len() + 8)
                .map_err(|_| limit("V_MPEGH/ISO/HEVC CodecPrivate is too large"))?;
            let mut config = Vec::with_capacity(size as usize);
            config.extend_from_slice(&size.to_be_bytes());
            config.extend_from_slice(b"hvcC");
            config.extend_from_slice(record);
            Ok(config)
        }
        // VP8 defines no configuration record, so any `CodecPrivate` is
        // ignored and decoders configure from each key frame's header.
        Codec::Vp8 => Ok(Vec::new()),
        // VP9's `CodecPrivate` is an optional list of features (profile,
        // level, bit depth, chroma subsampling); it becomes the `vpcC` box an
        // MP4 track would carry, with the profile 0 defaults for any it
        // leaves out. The range and color description come from the
        // `Color` element, which is where WebM keeps them.
        Codec::Vp9 => {
            let mut config =
                crate::Vp9CodecConfig::parse_webm_codec_private(codec_private.unwrap_or_default())?;
            for child in children(color.unwrap_or_default()) {
                let (id, value) = child?;
                let value = || {
                    u8::try_from(read_uint(value)?)
                        .map_err(|_| malformed("WebM Color value is out of range"))
                };
                match id {
                    ebml::MATRIX_COEFFICIENTS => config.matrix_coefficients = value()?,
                    ebml::TRANSFER_CHARACTERISTICS => config.transfer_characteristics = value()?,
                    ebml::PRIMARIES => config.color_primaries = value()?,
                    ebml::RANGE => config.video_full_range = value()? == 2,
                    _ => {}
                }
            }
            Ok(config.to_vpcc())
        }
        _ => Err(unsupported(
            "codec has no WebM decoder configuration mapping",
        )),
    }
}

pub(crate) fn parse_cues(payload: &[u8], segment_start: u64) -> Result<Vec<RawCue>> {
    let mut cues = Vec::new();
    for child in children(payload) {
        let (id, value) = child?;
        if id != ebml::CUE_POINT {
            continue;
        }
        let mut time = None;
        let mut positions = Vec::new();
        for child in children(value) {
            let (id, value) = child?;
            match id {
                ebml::CUE_TIME => time = Some(read_uint(value)?),
                ebml::CUE_TRACK_POSITIONS => {
                    let mut track = None;
                    let mut cluster = None;
                    for child in children(value) {
                        let (id, value) = child?;
                        match id {
                            ebml::CUE_TRACK => track = Some(read_uint(value)?),
                            ebml::CUE_CLUSTER_POSITION => cluster = Some(read_uint(value)?),
                            _ => {}
                        }
                    }
                    let track = track.ok_or_else(|| malformed("WebM cue has no CueTrack"))?;
                    let cluster = cluster
                        .and_then(|cluster| segment_start.checked_add(cluster))
                        .ok_or_else(|| malformed("WebM cue has no valid CueClusterPosition"))?;
                    positions.push((track, cluster));
                }
                _ => {}
            }
        }
        let time = time.ok_or_else(|| malformed("WebM cue has no CueTime"))?;
        let time = i64::try_from(time).map_err(|_| malformed("WebM CueTime is out of range"))?;
        cues.extend(positions.into_iter().map(|(track, cluster_offset)| RawCue {
            time,
            track,
            cluster_offset,
        }));
    }
    Ok(cues)
}

#[derive(Clone, Debug)]
pub(crate) struct RawCue {
    /// Raw `CueTime`, in `TimestampScale` ticks.
    pub(crate) time: i64,
    pub(crate) track: u64,
    pub(crate) cluster_offset: u64,
}

/// Converts the scanned blocks into sample tables in track ticks.
fn finish(
    doc_type: String,
    info: Info,
    entries: Vec<TrackEntry>,
    raw_cues: Vec<RawCue>,
    options: &WebmDemuxerOptions,
) -> Result<WebmDemuxer> {
    let clock = Clock::new(&info);
    let mut tracks = Vec::new();
    let mut skipped_tracks = Vec::new();
    let mut cues = Vec::new();
    let mut audio_trims = Vec::new();
    for entry in entries {
        let Some(track) = entry.indexed else {
            skipped_tracks.push(WebmSkippedTrack {
                number: entry.number,
                codec_id: entry.codec_id,
            });
            continue;
        };
        let id = track_id(entry.number)?;
        for cue in raw_cues.iter().filter(|cue| cue.track == entry.number) {
            cues.push(WebmCuePoint {
                time: clock.to_ticks(cue.time)?,
                track: id,
                cluster_offset: cue.cluster_offset,
            });
        }
        let cued = cued_blocks(&track, entry.number, &raw_cues);
        let (track, trim) = build_track(id, track, &cued, None, clock, options)?;
        tracks.push(track);
        audio_trims.extend(trim);
    }
    Ok(WebmDemuxer {
        doc_type,
        duration_seconds: info
            .duration
            .map(|duration| duration * info.timestamp_scale as f64 / 1e9),
        tracks,
        cues,
        skipped_tracks,
        audio_trims,
    })
}

/// The [`Track::id`] of the track Matroska numbers `number`.
pub(crate) fn track_id(number: u64) -> Result<u32> {
    u32::try_from(number).map_err(|_| unsupported("WebM track numbers above 2^32 are unsupported"))
}

/// Which of `track`'s blocks, the scanned blocks of the track Matroska numbers
/// `number`, a cue names, so they are random-access points whatever their
/// flags say.
pub(crate) fn cued_blocks(track: &IndexedTrack, number: u64, raw_cues: &[RawCue]) -> Vec<bool> {
    let mut keyframes: BTreeMap<(u64, i64), usize> = BTreeMap::new();
    for (index, block) in track.blocks.iter().enumerate() {
        keyframes.insert((block.cluster_offset, block.timestamp), index);
    }
    let mut cued = vec![false; track.blocks.len()];
    for cue in raw_cues.iter().filter(|cue| cue.track == number) {
        if let Some(&index) = keyframes.get(&(cue.cluster_offset, cue.time)) {
            cued[index] = true;
        }
    }
    cued
}

/// `track`'s scanned blocks as a [`Track`] in track ticks, and the trims an
/// audio track declares.
///
/// `following` is the raw timestamp of the track's next shown block after its
/// last scanned one, when the blocks are only part of the track (issue #692):
/// the last block lasts until it, as every other block lasts until the next
/// shown block after it.
pub(crate) fn build_track(
    id: u32,
    track: IndexedTrack,
    cued: &[bool],
    following: Option<i64>,
    clock: Clock,
    options: &WebmDemuxerOptions,
) -> Result<(Track, Option<WebmAudioTrim>)> {
    let Clock {
        timescale,
        ticks_per_raw,
        segment_end,
    } = clock;
    let default_duration = track.default_duration_ns.map(|duration| {
        (u128::from(duration) * u128::from(timescale) / u128::from(NANOSECONDS_PER_SECOND)) as u64
    });

    // A shown frame lasts until the next shown block, not the hidden one
    // an encoder may store a tick after it.
    let mut next_shown = vec![None; track.blocks.len()];
    let mut following = following;
    for (index, block) in track.blocks.iter().enumerate().rev() {
        next_shown[index] = following;
        if block.shown {
            following = Some(block.timestamp);
        }
    }
    let block_pts = track
        .blocks
        .iter()
        .map(|block| clock.to_ticks(block.timestamp))
        .collect::<Result<Vec<_>>>()?;
    // Matroska stores presentation timestamps in decode order, so a codec
    // with B-frames has its decode timestamps rebuilt from them, as an MP4
    // track carries them; see [`decode_timestamps`].
    let block_dts = reorders_frames(track.codec).then(|| decode_timestamps(&block_pts));
    let last_pts = block_pts.iter().copied().max();
    let mut samples = Vec::with_capacity(track.frames.len());
    let mut shown = Vec::with_capacity(track.frames.len());
    let mut previous_frame_duration = None;
    let mut dts = 0_u64;
    for (index, block) in track.blocks.iter().enumerate() {
        let pts = block_pts[index];
        let next = next_shown[index]
            .map(|raw| clock.to_ticks(raw))
            .transpose()?;
        // A frame lasts until the next shown block's timestamp. With rebuilt
        // decode timestamps it lasts until the next block's decode timestamp,
        // as an MP4 sample does, and the last block until whatever follows
        // the latest presented frame.
        let (until_next, until_end) = match &block_dts {
            Some(block_dts) => (
                match block_dts.get(index + 1) {
                    Some(&next_dts) => next_dts.checked_sub(block_dts[index]),
                    None => next
                        .zip(last_pts)
                        .and_then(|(next, last)| next.checked_sub(last)),
                },
                segment_end
                    .zip(last_pts)
                    .and_then(|(end, last)| end.checked_sub(last)),
            ),
            None => (
                next.and_then(|next| next.checked_sub(pts)),
                segment_end.and_then(|end| end.checked_sub(pts)),
            ),
        };
        let frames = u64::from(block.frames);
        let duration = block
            .duration
            .map(|duration| duration.saturating_mul(ticks_per_raw))
            .or_else(|| {
                until_next
                    .and_then(|delta| u64::try_from(delta).ok())
                    .filter(|&delta| delta > 0)
            })
            .or_else(|| default_duration.map(|duration| duration.saturating_mul(frames)))
            .or_else(|| {
                until_end
                    .and_then(|delta| u64::try_from(delta).ok())
                    .filter(|&delta| delta > 0)
            })
            .or_else(|| previous_frame_duration.map(|duration: u64| duration * frames))
            .unwrap_or(frames)
            .max(frames);
        let frame_duration = duration / frames;
        previous_frame_duration = Some(frame_duration);
        let keyframe = block.keyframe || cued[index];
        let mut frame_pts = pts;
        for frame in 0..block.frames {
            let Frame {
                offset,
                size,
                shown: frame_shown,
            } = track.frames[block.first_frame + frame as usize];
            shown.push(frame_shown);
            let this_duration = if frame + 1 == block.frames {
                duration - frame_duration * (frames - 1)
            } else {
                frame_duration
            };
            let frame_dts = match &block_dts {
                Some(block_dts) => block_dts[index].saturating_add(frame_pts - pts),
                None => frame_pts,
            };
            dts = dts.max(u64::try_from(frame_dts.max(0)).expect("nonnegative"));
            samples.push(TrackSample {
                offset,
                size,
                dts,
                pts: frame_pts,
                duration: u32::try_from(this_duration)
                    .map_err(|_| limit("WebM frame duration is out of range"))?,
                dependency: if keyframe {
                    SampleDependency::INDEPENDENT
                } else {
                    SampleDependency::DEPENDENT
                },
                is_sync: keyframe,
            });
            frame_pts = frame_pts
                .checked_add(this_duration as i64)
                .ok_or_else(|| limit("WebM timestamp overflow"))?;
        }
    }
    let mut duration = 0_u64;
    for sample in &samples {
        duration = duration.max(
            sample
                .dts
                .checked_add(u64::from(sample.duration))
                .ok_or_else(|| limit("track duration overflow"))?,
        );
    }
    ensure_allocation(
        samples.len(),
        std::mem::size_of::<usize>(),
        options,
        "presentation index",
    )?;
    // A decode-only frame is decoded whenever a seek passes through it,
    // but it is not a presentation frame.
    let mut presentation_order: Vec<usize> =
        (0..samples.len()).filter(|&index| shown[index]).collect();
    presentation_order.sort_by_key(|&index| {
        let sample = &samples[index];
        (sample.pts, sample.dts, index)
    });
    let mut trim = None;
    let (kind, dimensions, channels, sample_rate) = match track.media {
        TrackMedia::Video(dimensions) => (TrackKind::Video, Some(dimensions), None, None),
        TrackMedia::Audio {
            channels,
            sample_rate,
            codec_delay_ns,
        } => {
            // Only the last block's padding trims the stream's end.
            let discard_padding_ns = track
                .blocks
                .last()
                .map_or(0, |block| block.discard_padding_ns);
            trim = Some(WebmAudioTrim {
                track: id,
                codec_delay_ns,
                discard_padding_ns: u64::try_from(discard_padding_ns)
                    .map_err(|_| malformed("WebM DiscardPadding is negative"))?,
            });
            (TrackKind::Audio, None, Some(channels), Some(sample_rate))
        }
    };
    let track = Track {
        id,
        kind,
        codec: track.codec,
        timescale,
        duration,
        dimensions,
        channels,
        sample_rate,
        language: None,
        decoder_config: track.decoder_config,
        color_description: None,
        color_range: None,
        dolby_vision: track.dolby_vision,
        edits: Vec::new(),
        samples,
        presentation_order,
        vorbis_packet_heads: track.vorbis_packet_heads,
        flac_block_sizes: track.flac_block_sizes,
        alac_frame_lengths: track.alac_frame_lengths,
        mp3_info_frame: None,
        mpeg_audio_layer: track.mpeg_audio_layer,
        aac_frame_length: track.aac_frame_length,
    };
    Ok((track, trim))
}

/// Checks that a V_MPEGH/ISO/HEVC `CodecPrivate` is a version 1
/// `HEVCDecoderConfigurationRecord` (ISO/IEC 14496-15 8.3.3.1): its 23-byte
/// header, a NAL unit length size of 1, 2 or 4 bytes, and parameter-set
/// arrays that fit inside the record.
fn validate_hevc_record(record: &[u8]) -> Result<()> {
    let invalid = |reason: &str| {
        malformed(format!(
            "V_MPEGH/ISO/HEVC CodecPrivate is not an HEVCDecoderConfigurationRecord: {reason}"
        ))
    };
    if record.len() < 23 {
        return Err(invalid("it is shorter than the 23-byte header"));
    }
    if record[0] != 1 {
        return Err(invalid("its configurationVersion is not 1"));
    }
    if record[21] & 0b11 == 2 {
        return Err(invalid("its NAL unit length size is 3 bytes"));
    }
    let mut position = 23;
    for _ in 0..record[22] {
        let header = record
            .get(position..position + 3)
            .ok_or_else(|| invalid("a parameter-set array is truncated"))?;
        let count = u16::from_be_bytes([header[1], header[2]]);
        position += 3;
        for _ in 0..count {
            let length = record
                .get(position..position + 2)
                .map(|bytes| usize::from(u16::from_be_bytes([bytes[0], bytes[1]])))
                .ok_or_else(|| invalid("a parameter set is truncated"))?;
            position += 2 + length;
            if position > record.len() {
                return Err(invalid("a parameter set is truncated"));
            }
        }
    }
    Ok(())
}

/// Whether a `codec` stream may store frames out of presentation order, so
/// its blocks' timestamps are not its decode timestamps.
fn reorders_frames(codec: Codec) -> bool {
    matches!(codec, Codec::H264 | Codec::Hevc)
}

/// Decode timestamps for blocks stored in decode order with presentation
/// timestamps `pts`: the presentation timestamps sorted, so each block is
/// decoded in the slot the next presented frame takes. They are delayed by
/// the stream's reorder depth so no frame is decoded after it is presented,
/// as an MP4 muxer writes a version 0 `ctts`, unless that would put the first
/// decode before zero, which an MP4 muxer writing negative composition
/// offsets avoids the same way.
fn decode_timestamps(pts: &[i64]) -> Vec<i64> {
    let mut sorted = pts.to_vec();
    sorted.sort_unstable();
    let depth = sorted
        .iter()
        .zip(pts)
        .map(|(&decode, &presentation)| decode.saturating_sub(presentation))
        .max()
        .unwrap_or(0)
        .max(0);
    let delay = depth.min(sorted.first().copied().unwrap_or(0).max(0));
    sorted
        .into_iter()
        .map(|time| time.saturating_sub(delay))
        .collect()
}

fn frame_size(size: u64) -> Result<u32> {
    if size == 0 {
        return Err(malformed("WebM block contains an empty frame"));
    }
    u32::try_from(size).map_err(|_| limit("WebM frame is too large"))
}

pub(crate) fn validate_options(options: &WebmDemuxerOptions) -> Result<()> {
    if options.max_element_bytes == 0 || options.max_elements == 0 {
        return Err(invalid("WebM structure limits must be nonzero"));
    }
    if options.max_samples_per_track == 0 {
        return Err(invalid("the WebM sample limit must be nonzero"));
    }
    Ok(())
}

fn ensure_bytes(length: u64, options: &WebmDemuxerOptions, what: &str) -> Result<()> {
    if length > options.limits.max_allocation_bytes {
        return Err(limit(format!(
            "{what} exceeds the configured allocation limit"
        )));
    }
    Ok(())
}

fn ensure_allocation(
    count: usize,
    element_size: usize,
    options: &WebmDemuxerOptions,
    what: &str,
) -> Result<()> {
    let bytes = count
        .checked_mul(element_size)
        .ok_or_else(|| limit(format!("{what} allocation overflow")))?;
    ensure_bytes(bytes as u64, options, what)
}

async fn read_up_to<S: ByteSource + ?Sized>(
    source: &S,
    offset: u64,
    destination: &mut [u8],
) -> Result<usize> {
    let mut read = 0;
    while read < destination.len() {
        let count = source
            .read_at(offset + read as u64, &mut destination[read..])
            .await?;
        if count == 0 {
            break;
        }
        read += count;
    }
    Ok(read)
}

pub(crate) async fn read_exact<S: ByteSource + ?Sized>(
    source: &S,
    offset: u64,
    destination: &mut [u8],
) -> Result<()> {
    if read_up_to(source, offset, destination).await? != destination.len() {
        return Err(malformed("WebM element is truncated"));
    }
    Ok(())
}

fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

fn limit(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acm_tracks_read_only_g711_records_that_agree_with_their_audio() {
        let record = |tag: u16, channels: u16| {
            let mut record = Vec::new();
            record.extend_from_slice(&tag.to_le_bytes());
            record.extend_from_slice(&channels.to_le_bytes());
            record.extend_from_slice(&8_000_u32.to_le_bytes());
            record.extend_from_slice(&(8_000 * u32::from(channels)).to_le_bytes());
            record.extend_from_slice(&channels.to_le_bytes());
            record.extend_from_slice(&8_u16.to_le_bytes());
            record
        };
        let mulaw = record(7, 2);
        let (config, channels, rate) = acm_track_format(Some(&mulaw), Some(8_000.0), Some(2))
            .unwrap()
            .unwrap();
        assert_eq!((channels, rate), (2, 8_000));
        assert_eq!(
            PcmConfig::from_bytes(&config).unwrap().format,
            crate::PcmSampleFormat::MuLaw
        );
        // The Audio element may be absent, but must not disagree.
        assert!(acm_track_format(Some(&mulaw), None, None).unwrap().is_ok());
        let error = acm_track_format(Some(&mulaw), Some(8_000.0), Some(1))
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
        assert!(
            acm_track_format(Some(&mulaw), Some(16_000.0), Some(2))
                .unwrap()
                .is_err()
        );
        // Any other format, or no record, is not G.711.
        assert!(acm_track_format(Some(&record(0x55, 2)), Some(8_000.0), Some(2)).is_none());
        assert!(acm_track_format(None, Some(8_000.0), Some(2)).is_none());
        assert_eq!(audio_codec(ACM_CODEC_ID), Some(Codec::Pcm));
    }
    use crate::ebml::{write_element, write_id, write_string, write_uint, write_vint};
    use crate::io::MemorySource;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let mut context = Context::from_waker(Waker::noop());
        let mut future = std::pin::pin!(future);
        loop {
            if let Poll::Ready(value) = Pin::new(&mut future).poll(&mut context) {
                return value;
            }
        }
    }

    const AV1C: [u8; 4] = [0x81, 0, 0, 0];

    fn ebml_header(doc_type: &str) -> Vec<u8> {
        let mut payload = Vec::new();
        write_uint(&mut payload, ebml::EBML_VERSION, 1);
        write_string(&mut payload, ebml::DOC_TYPE, doc_type);
        write_uint(&mut payload, ebml::DOC_TYPE_READ_VERSION, 2);
        let mut output = Vec::new();
        write_element(&mut output, ebml::EBML, &payload);
        output
    }

    fn info(scale: Option<u64>, duration: Option<f64>) -> Vec<u8> {
        let mut payload = Vec::new();
        if let Some(scale) = scale {
            write_uint(&mut payload, ebml::TIMESTAMP_SCALE, scale);
        }
        if let Some(duration) = duration {
            ebml::write_float(&mut payload, ebml::DURATION, duration);
        }
        let mut output = Vec::new();
        write_element(&mut output, ebml::INFO, &payload);
        output
    }

    fn video_entry(number: u64, codec_id: &str, default_duration: Option<u64>) -> Vec<u8> {
        let mut entry = Vec::new();
        write_uint(&mut entry, ebml::TRACK_NUMBER, number);
        write_uint(&mut entry, ebml::TRACK_TYPE, 1);
        write_string(&mut entry, ebml::CODEC_ID, codec_id);
        write_element(&mut entry, ebml::CODEC_PRIVATE, &AV1C);
        if let Some(duration) = default_duration {
            write_uint(&mut entry, ebml::DEFAULT_DURATION, duration);
        }
        let mut video = Vec::new();
        write_uint(&mut video, ebml::PIXEL_WIDTH, 64);
        write_uint(&mut video, ebml::PIXEL_HEIGHT, 48);
        write_element(&mut entry, ebml::VIDEO, &video);
        let mut output = Vec::new();
        write_element(&mut output, ebml::TRACK_ENTRY, &entry);
        output
    }

    fn dts_entry(number: u64) -> Vec<u8> {
        let mut entry = Vec::new();
        write_uint(&mut entry, ebml::TRACK_NUMBER, number);
        write_uint(&mut entry, ebml::TRACK_TYPE, 2);
        write_string(&mut entry, ebml::CODEC_ID, "A_DTS");
        let mut output = Vec::new();
        write_element(&mut output, ebml::TRACK_ENTRY, &entry);
        output
    }

    struct AacEntry<'a> {
        codec_id: &'a str,
        codec_private: Option<&'a [u8]>,
        rate: Option<f64>,
        output_rate: Option<f64>,
        channels: Option<u64>,
    }

    fn aac_entry(number: u64, aac: &AacEntry) -> Vec<u8> {
        let mut entry = Vec::new();
        write_uint(&mut entry, ebml::TRACK_NUMBER, number);
        write_uint(&mut entry, ebml::TRACK_TYPE, 2);
        write_string(&mut entry, ebml::CODEC_ID, aac.codec_id);
        if let Some(private) = aac.codec_private {
            write_element(&mut entry, ebml::CODEC_PRIVATE, private);
        }
        let mut audio = Vec::new();
        if let Some(rate) = aac.rate {
            ebml::write_float(&mut audio, ebml::SAMPLING_FREQUENCY, rate);
        }
        if let Some(rate) = aac.output_rate {
            ebml::write_float(&mut audio, ebml::OUTPUT_SAMPLING_FREQUENCY, rate);
        }
        if let Some(channels) = aac.channels {
            write_uint(&mut audio, ebml::CHANNELS, channels);
        }
        write_element(&mut entry, ebml::AUDIO, &audio);
        let mut output = Vec::new();
        write_element(&mut output, ebml::TRACK_ENTRY, &entry);
        output
    }

    /// Issue #797: an `A_AAC` track's `CodecPrivate` is its
    /// `AudioSpecificConfig`, which becomes an `esds` box, and a legacy
    /// `A_AAC/MPEG2/*` or `A_AAC/MPEG4/*` track without one has it made from
    /// its `CodecID` and `Audio` element. Each block is one access unit of
    /// 1024 frames, or 2048 for HE-AAC, whatever its millisecond timestamps
    /// round to.
    #[test]
    fn aac_tracks_index_one_access_unit_per_block() {
        // AAC-LC, 48 kHz, stereo.
        const LC_48K_STEREO: &[u8] = &[0x11, 0x90];
        // AAC-LC at 22.05 kHz, stereo, with the backward-compatible SBR
        // extension naming 44.1 kHz: explicit HE-AAC v1.
        const HE_V1_EXPLICIT: &[u8] = &[0x13, 0x90, 0x56, 0xe5, 0xa0];
        // Plain AAC-LC at 22.05 kHz, stereo.
        const LC_22K_STEREO: &[u8] = &[0x13, 0x90];
        let cases = [
            (
                AacEntry {
                    codec_id: "A_AAC",
                    codec_private: Some(LC_48K_STEREO),
                    rate: Some(48_000.0),
                    output_rate: None,
                    channels: Some(2),
                },
                (2, 48_000, 2, 1024),
            ),
            (
                AacEntry {
                    codec_id: "A_AAC",
                    codec_private: Some(HE_V1_EXPLICIT),
                    rate: Some(22_050.0),
                    output_rate: Some(44_100.0),
                    channels: Some(2),
                },
                (5, 44_100, 2, 2048),
            ),
            // SBR only the OutputSamplingFrequency gives away.
            (
                AacEntry {
                    codec_id: "A_AAC",
                    codec_private: Some(LC_22K_STEREO),
                    rate: Some(22_050.0),
                    output_rate: Some(44_100.0),
                    channels: None,
                },
                (5, 44_100, 2, 2048),
            ),
            (
                AacEntry {
                    codec_id: "A_AAC/MPEG4/LC",
                    codec_private: None,
                    rate: Some(44_100.0),
                    output_rate: None,
                    channels: Some(1),
                },
                (2, 44_100, 1, 1024),
            ),
            (
                AacEntry {
                    codec_id: "A_AAC/MPEG2/LC/SBR",
                    codec_private: None,
                    rate: Some(24_000.0),
                    output_rate: Some(48_000.0),
                    channels: Some(2),
                },
                (5, 48_000, 2, 2048),
            ),
        ];
        for (entry, (object_type, rate, channels, frame)) in cases {
            let codec_id = entry.codec_id;
            let bytes = file(
                "matroska",
                &[
                    info(None, None),
                    tracks(&[aac_entry(1, &entry)]),
                    cluster(
                        0,
                        &[
                            simple_block(1, 0, true, &[0x21, 1]),
                            simple_block(1, 23, true, &[0x21, 2]),
                            simple_block(1, 46, true, &[0x21, 3]),
                        ],
                        true,
                    ),
                ],
                true,
            );
            let source = MemorySource::new(bytes.clone());
            let demuxer = open(bytes).unwrap();
            assert!(demuxer.skipped_tracks.is_empty(), "{codec_id}");
            let track = &demuxer.tracks[0];
            assert_eq!(track.codec, Codec::Aac, "{codec_id}");
            assert_eq!(&track.decoder_config[4..8], b"esds");
            let config = track.aac_config().unwrap();
            assert_eq!(
                (
                    config.audio_object_type,
                    config.sample_rate,
                    config.channels
                ),
                (object_type, rate, channels),
                "{codec_id}"
            );
            assert_eq!(track.aac_frame_length, Some(frame), "{codec_id}");
            let frame = u64::from(frame);
            if let Some(private) = entry.codec_private.filter(|_| object_type == 2) {
                assert_eq!(config.audio_specific_config, private, "{codec_id}");
            }
            let packets =
                block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
            let ranges = packets
                .iter()
                .map(|packet| (packet.decoded_range.start, packet.decoded_range.end))
                .collect::<Vec<_>>();
            assert_eq!(
                ranges,
                [(0, frame), (frame, 2 * frame), (2 * frame, 3 * frame)],
                "{codec_id}"
            );
            assert_eq!(packets[2].data, [0x21, 3]);
        }
    }

    /// Issue #797: an AAC track whose core zvidlib has no decoder for - a
    /// legacy Main-profile `CodecID`, or a `CodecPrivate` naming AAC Main -
    /// is skipped like any other unsupported codec, and an `A_AAC` track
    /// without its `CodecPrivate` is malformed.
    #[test]
    fn unsupported_aac_profiles_are_skipped() {
        let main = AacEntry {
            codec_id: "A_AAC/MPEG4/MAIN",
            codec_private: None,
            rate: Some(44_100.0),
            output_rate: None,
            channels: Some(2),
        };
        let main_private = AacEntry {
            codec_id: "A_AAC",
            // AAC Main, 44.1 kHz, stereo.
            codec_private: Some(&[0x0a, 0x10]),
            ..main
        };
        for entry in [main, main_private] {
            let bytes = file(
                "matroska",
                &[
                    info(None, None),
                    tracks(&[aac_entry(1, &entry)]),
                    cluster(0, &[simple_block(1, 0, true, &[0x21])], true),
                ],
                true,
            );
            let demuxer = open(bytes).unwrap();
            assert!(demuxer.tracks.is_empty(), "{}", entry.codec_id);
            assert_eq!(
                demuxer.skipped_tracks,
                [WebmSkippedTrack {
                    number: 1,
                    codec_id: entry.codec_id.to_owned(),
                }]
            );
        }
        let missing = AacEntry {
            codec_id: "A_AAC",
            codec_private: None,
            rate: Some(44_100.0),
            output_rate: None,
            channels: Some(2),
        };
        let bytes = file(
            "matroska",
            &[info(None, None), tracks(&[aac_entry(1, &missing)])],
            true,
        );
        let error = open(bytes).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    }

    fn mp3_entry(number: u64, codec_id: &str, rate: Option<f64>, channels: Option<u64>) -> Vec<u8> {
        let mut entry = Vec::new();
        write_uint(&mut entry, ebml::TRACK_NUMBER, number);
        write_uint(&mut entry, ebml::TRACK_TYPE, 2);
        write_string(&mut entry, ebml::CODEC_ID, codec_id);
        let mut audio = Vec::new();
        if let Some(rate) = rate {
            ebml::write_float(&mut audio, ebml::SAMPLING_FREQUENCY, rate);
        }
        if let Some(channels) = channels {
            write_uint(&mut audio, ebml::CHANNELS, channels);
        }
        write_element(&mut entry, ebml::AUDIO, &audio);
        let mut output = Vec::new();
        write_element(&mut output, ebml::TRACK_ENTRY, &entry);
        output
    }

    /// Issues #771 and #788: an `A_MPEG/L1`, `A_MPEG/L2` or `A_MPEG/L3`
    /// track has no `CodecPrivate`; its rate and channels come from the
    /// `Audio` element, and each block is one frame whatever its millisecond
    /// timestamps round to: 384 samples for Layer I, 1152 for Layer II at
    /// any rate, and 1152 for Layer III at MPEG-1 rates or 576 below them.
    #[test]
    fn mpeg_audio_tracks_index_one_frame_per_block() {
        for (codec_id, layer, rate, channels, frame) in [
            ("A_MPEG/L3", 3, 44_100.0, Some(2), 1152),
            ("A_MPEG/L3", 3, 22_050.0, None, 576),
            ("A_MPEG/L2", 2, 48_000.0, Some(2), 1152),
            ("A_MPEG/L2", 2, 24_000.0, Some(1), 1152),
            ("A_MPEG/L1", 1, 32_000.0, Some(2), 384),
        ] {
            let bytes = file(
                "matroska",
                &[
                    info(None, None),
                    tracks(&[mp3_entry(1, codec_id, Some(rate), channels)]),
                    cluster(
                        0,
                        &[
                            simple_block(1, 0, true, &[0xff, 0xfb, 1]),
                            simple_block(1, 26, true, &[0xff, 0xfb, 2]),
                            simple_block(1, 52, true, &[0xff, 0xfb, 3]),
                        ],
                        true,
                    ),
                ],
                true,
            );
            let source = MemorySource::new(bytes.clone());
            let demuxer = open(bytes).unwrap();
            let track = &demuxer.tracks[0];
            assert_eq!(track.codec, Codec::Mp3, "{codec_id}");
            assert_eq!(track.mpeg_audio_layer, Some(layer), "{codec_id}");
            assert!(track.decoder_config.is_empty());
            assert_eq!(track.sample_rate, Some(rate as u32));
            assert_eq!(track.channels, Some(channels.unwrap_or(1) as u16));
            assert_eq!(track.audio_sample_rate().unwrap(), rate as u32);
            let packets =
                block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
            let ranges = packets
                .iter()
                .map(|packet| (packet.decoded_range.start, packet.decoded_range.end))
                .collect::<Vec<_>>();
            assert_eq!(
                ranges,
                [(0, frame), (frame, 2 * frame), (2 * frame, 3 * frame)],
                "{codec_id} at {rate} Hz"
            );
            assert_eq!(packets[2].data, [0xff, 0xfb, 3]);
        }
    }

    #[test]
    fn mpeg_layer_3_tracks_need_a_sampling_frequency_and_at_most_two_channels() {
        for (rate, channels, kind) in [
            (None, Some(2), ErrorKind::MalformedMedia),
            (Some(44_100.5), Some(2), ErrorKind::MalformedMedia),
            (Some(44_100.0), Some(6), ErrorKind::Unsupported),
        ] {
            let bytes = file(
                "matroska",
                &[
                    info(None, None),
                    tracks(&[mp3_entry(1, "A_MPEG/L3", rate, channels)]),
                    cluster(0, &[simple_block(1, 0, true, &[0xff, 0xfb])], true),
                ],
                true,
            );
            let error = open(bytes).unwrap_err();
            assert_eq!(error.kind(), kind, "{rate:?} Hz, {channels:?} channels");
        }
    }

    fn tracks(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut output = Vec::new();
        write_element(&mut output, ebml::TRACKS, &entries.concat());
        output
    }

    /// A block body: track number, relative timestamp, flags, then `body`.
    fn block_body(track: u64, relative: i16, flags: u8, body: &[u8]) -> Vec<u8> {
        let mut output = Vec::new();
        write_vint(&mut output, track);
        output.extend_from_slice(&relative.to_be_bytes());
        output.push(flags);
        output.extend_from_slice(body);
        output
    }

    fn simple_block(track: u64, relative: i16, keyframe: bool, data: &[u8]) -> Vec<u8> {
        let mut output = Vec::new();
        let flags = if keyframe { 0x80 } else { 0 };
        write_element(
            &mut output,
            ebml::SIMPLE_BLOCK,
            &block_body(track, relative, flags, data),
        );
        output
    }

    /// A Cluster of known size, or of unknown size as a live recorder writes.
    fn cluster(timestamp: u64, blocks: &[Vec<u8>], known_size: bool) -> Vec<u8> {
        let mut payload = Vec::new();
        write_uint(&mut payload, ebml::TIMESTAMP, timestamp);
        payload.extend_from_slice(&blocks.concat());
        let mut output = Vec::new();
        if known_size {
            write_element(&mut output, ebml::CLUSTER, &payload);
        } else {
            write_id(&mut output, ebml::CLUSTER);
            output.push(0xFF);
            output.extend_from_slice(&payload);
        }
        output
    }

    fn file(doc_type: &str, children: &[Vec<u8>], known_size: bool) -> Vec<u8> {
        let mut output = ebml_header(doc_type);
        let payload = children.concat();
        if known_size {
            write_element(&mut output, ebml::SEGMENT, &payload);
        } else {
            write_id(&mut output, ebml::SEGMENT);
            output.extend_from_slice(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
            output.extend_from_slice(&payload);
        }
        output
    }

    fn open(bytes: Vec<u8>) -> Result<WebmDemuxer> {
        let source = MemorySource::new(bytes);
        block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default()))
    }

    fn summary(track: &Track) -> Vec<(i64, u32, bool)> {
        track
            .samples
            .iter()
            .map(|sample| (sample.pts, sample.duration, sample.is_sync))
            .collect()
    }

    #[test]
    fn unknown_size_segment_and_clusters_without_cues_index_by_scan() {
        // A MediaRecorder-style capture: no Cues, no Duration, every size unknown.
        let bytes = file(
            "webm",
            &[
                info(None, None),
                tracks(&[video_entry(1, "V_AV1", Some(33_000_000)), dts_entry(2)]),
                cluster(
                    0,
                    &[
                        simple_block(1, 0, true, &[1, 1]),
                        simple_block(2, 0, true, &[9]),
                        simple_block(1, 33, false, &[2, 2, 2]),
                    ],
                    false,
                ),
                cluster(
                    66,
                    &[
                        simple_block(1, 0, true, &[3]),
                        simple_block(1, 33, false, &[4]),
                    ],
                    false,
                ),
            ],
            false,
        );
        let demuxer = open(bytes.clone()).unwrap();
        assert_eq!(demuxer.doc_type, "webm");
        assert!(demuxer.cues.is_empty());
        assert_eq!(demuxer.duration_seconds, None);
        assert_eq!(
            demuxer.skipped_tracks,
            vec![WebmSkippedTrack {
                number: 2,
                codec_id: "A_DTS".to_owned(),
            }]
        );
        assert_eq!(demuxer.tracks.len(), 1);
        let track = &demuxer.tracks[0];
        assert_eq!(track.timescale, 1_000);
        assert_eq!(
            track.dimensions,
            Some(VideoDimensions {
                width: 64,
                height: 48
            })
        );
        assert_eq!(
            track.decoder_config,
            [0, 0, 0, 12, b'a', b'v', b'1', b'C', 0x81, 0, 0, 0]
        );
        // The last frame takes its length from DefaultDuration.
        assert_eq!(
            summary(track),
            [
                (0, 33, true),
                (33, 33, false),
                (66, 33, true),
                (99, 33, false)
            ]
        );
        let payloads: Vec<_> = track
            .samples
            .iter()
            .map(|sample| {
                let offset = sample.offset as usize;
                bytes[offset..offset + sample.size as usize].to_vec()
            })
            .collect();
        assert_eq!(payloads, [vec![1, 1], vec![2, 2, 2], vec![3], vec![4]]);
        // Without Cues, seeking falls back to the scanned sync samples.
        let seek = demuxer.seek_point(1, 98).unwrap();
        assert!(!seek.from_cues);
        assert_eq!(seek.time, 66);
        assert_eq!(seek.offset, track.samples[2].offset);
        assert!(demuxer.seek_point(3, 0).is_none());
    }

    #[test]
    fn lacing_splits_blocks_into_evenly_timed_frames() {
        // Xiph sizes 300 (255 + 45) and 2, then the 4-byte remainder.
        let mut xiph = vec![2, 255, 45, 2];
        xiph.extend(std::iter::repeat_n(7, 306));
        // EBML sizes 5, then 5 + (-2) = 3, then the 1-byte remainder.
        let mut ebml_laced = vec![2, 0x85, 0xBF - 2];
        ebml_laced.extend(std::iter::repeat_n(8, 9));
        // Fixed: three frames of two bytes.
        let mut fixed = vec![2];
        fixed.extend(std::iter::repeat_n(6, 6));
        let laced = |flags: u8, body: &[u8], relative: i16| {
            let mut output = Vec::new();
            write_element(
                &mut output,
                ebml::SIMPLE_BLOCK,
                &block_body(1, relative, 0x80 | flags, body),
            );
            output
        };
        let bytes = file(
            "matroska",
            &[
                info(None, Some(90.0)),
                tracks(&[video_entry(1, "V_AV1", None)]),
                cluster(
                    0,
                    &[
                        laced(0b010, &xiph, 0),
                        laced(0b110, &ebml_laced, 30),
                        laced(0b100, &fixed, 60),
                    ],
                    true,
                ),
            ],
            true,
        );
        let demuxer = open(bytes).unwrap();
        assert_eq!(demuxer.doc_type, "matroska");
        assert_eq!(demuxer.duration_seconds, Some(0.09));
        let track = &demuxer.tracks[0];
        let sizes: Vec<_> = track.samples.iter().map(|sample| sample.size).collect();
        assert_eq!(sizes, [300, 2, 4, 5, 3, 1, 2, 2, 2]);
        // Each block's 30 ms is shared by its three frames; the last block's
        // length comes from the segment Duration.
        let times: Vec<_> = track.samples.iter().map(|sample| sample.pts).collect();
        assert_eq!(times, [0, 10, 20, 30, 40, 50, 60, 70, 80]);
        assert!(track.samples.iter().all(|sample| sample.duration == 10));
        let mut offset = track.samples[0].offset;
        for sample in &track.samples[..3] {
            assert_eq!(sample.offset, offset);
            offset += u64::from(sample.size);
        }
    }

    #[test]
    fn malformed_lacing_is_rejected() {
        for (flags, body) in [
            // Xiph sizes larger than the block.
            (0b010_u8, vec![1, 200, 1]),
            // Fixed lacing that does not divide the data.
            (0b100, vec![1, 1, 2, 3]),
            // EBML lacing whose difference makes a size negative.
            (0b110, vec![2, 0x81, 0x80, 1, 1, 1]),
        ] {
            let mut block = Vec::new();
            write_element(
                &mut block,
                ebml::SIMPLE_BLOCK,
                &block_body(1, 0, 0x80 | flags, &body),
            );
            let bytes = file(
                "webm",
                &[
                    info(None, None),
                    tracks(&[video_entry(1, "V_AV1", None)]),
                    cluster(0, &[block], true),
                ],
                true,
            );
            assert_eq!(open(bytes).unwrap_err().kind(), ErrorKind::MalformedMedia);
        }
    }

    #[test]
    fn hidden_vp8_frames_are_decoded_but_not_presented() {
        // Issue #537. A VP8 frame tag's bit 4 is `show_frame`, and bit 0 is
        // clear on a key frame. The hidden frame one tick after frame 40 is
        // how vpxenc stores an alternate reference, and the block at 120 is
        // hidden by its Matroska invisible flag instead. The AV1 track shows
        // the same first bytes are only read as a VP8 frame tag.
        let mut invisible = Vec::new();
        write_element(
            &mut invisible,
            ebml::SIMPLE_BLOCK,
            &block_body(1, 120, INVISIBLE, &[0x11, 0]),
        );
        let bytes = file(
            "webm",
            &[
                info(None, None),
                tracks(&[video_entry(1, "V_VP8", None), video_entry(2, "V_AV1", None)]),
                cluster(
                    0,
                    &[
                        simple_block(1, 0, true, &[0x10, 0]),
                        simple_block(2, 0, true, &[0x00, 0]),
                        simple_block(1, 40, false, &[0x11, 0]),
                        simple_block(1, 41, false, &[0x01, 0]),
                        simple_block(2, 40, false, &[0x01, 0]),
                        simple_block(1, 80, false, &[0x11, 0]),
                        invisible,
                        simple_block(1, 160, false, &[0x11, 0]),
                    ],
                    true,
                ),
            ],
            true,
        );
        let source = MemorySource::new(bytes.clone());
        let demuxer = open(bytes).unwrap();
        let vp8 = &demuxer.tracks[0];
        assert_eq!(vp8.samples.len(), 6);
        assert_eq!(vp8.presentation_order, vec![0, 1, 3, 5]);
        // Frame 40 lasts until the next shown frame, not the hidden one.
        assert_eq!(vp8.presentation_sample(1).unwrap().duration, 40);
        let samples = block_on(vp8.to_encoded_video_samples(&source, &Limits::default())).unwrap();
        assert_eq!(
            samples
                .iter()
                .map(|sample| sample.presentation_index.0)
                .collect::<Vec<_>>(),
            vec![0, 1, 4, 2, 5, 3]
        );
        assert_eq!(demuxer.tracks[1].presentation_order, vec![0, 1]);
    }

    #[test]
    fn block_groups_are_keyframes_unless_they_reference_a_block() {
        let group = |relative: i16, reference: bool, duration: Option<u64>| {
            let mut payload = Vec::new();
            write_element(
                &mut payload,
                ebml::BLOCK,
                &block_body(1, relative, 0, &[5, 5]),
            );
            if let Some(duration) = duration {
                write_uint(&mut payload, ebml::BLOCK_DURATION, duration);
            }
            if reference {
                write_element(&mut payload, ebml::REFERENCE_BLOCK, &[0xE0]);
            }
            let mut output = Vec::new();
            write_element(&mut output, ebml::BLOCK_GROUP, &payload);
            output
        };
        // A TimestampScale that does not divide a second counts in nanoseconds.
        let bytes = file(
            "webm",
            &[
                info(Some(3_000_000), None),
                tracks(&[video_entry(1, "V_AV1", None)]),
                cluster(10, &[group(0, false, None), group(2, true, Some(4))], true),
            ],
            true,
        );
        let demuxer = open(bytes).unwrap();
        let track = &demuxer.tracks[0];
        assert_eq!(track.timescale, 1_000_000_000);
        assert_eq!(
            summary(track),
            [
                (30_000_000, 6_000_000, true),
                (36_000_000, 12_000_000, false)
            ]
        );
        assert_eq!(track.samples[1].dependency, SampleDependency::DEPENDENT);
    }

    #[test]
    fn cues_mark_random_access_and_answer_seeks() {
        let first = cluster(
            0,
            &[
                simple_block(1, 0, true, &[1]),
                simple_block(1, 40, false, &[2]),
            ],
            true,
        );
        let second_start = info(None, Some(120.0)).len()
            + tracks(&[video_entry(1, "V_AV1", None)]).len()
            + first.len();
        // The second Cluster's keyframe flag is missing; its cue restores it.
        let second = cluster(80, &[simple_block(1, 0, false, &[3])], true);
        let mut cue_positions = Vec::new();
        write_uint(&mut cue_positions, ebml::CUE_TRACK, 1);
        write_uint(
            &mut cue_positions,
            ebml::CUE_CLUSTER_POSITION,
            second_start as u64,
        );
        let mut point = Vec::new();
        write_uint(&mut point, ebml::CUE_TIME, 80);
        write_element(&mut point, ebml::CUE_TRACK_POSITIONS, &cue_positions);
        let mut points = Vec::new();
        write_element(&mut points, ebml::CUE_POINT, &point);
        let mut cues = Vec::new();
        write_element(&mut cues, ebml::CUES, &points);
        let bytes = file(
            "webm",
            &[
                info(None, Some(120.0)),
                tracks(&[video_entry(1, "V_AV1", None)]),
                first,
                second,
                cues,
            ],
            true,
        );
        let demuxer = open(bytes.clone()).unwrap();
        let track = &demuxer.tracks[0];
        assert_eq!(
            summary(track),
            [(0, 40, true), (40, 40, false), (80, 40, true)]
        );
        assert_eq!(demuxer.cues.len(), 1);
        let cue = demuxer.cues[0];
        assert_eq!(
            &bytes[cue.cluster_offset as usize..][..4],
            &[0x1F, 0x43, 0xB6, 0x75]
        );
        let seek = demuxer.seek_point(1, 100).unwrap();
        assert!(seek.from_cues);
        assert_eq!((seek.time, seek.offset), (80, cue.cluster_offset));
        // Before the only cue there is nowhere cued to start.
        assert!(demuxer.seek_point(1, 50).is_none());
    }

    #[test]
    fn structure_errors_are_reported_with_stable_kinds() {
        let blocks = || cluster(0, &[simple_block(1, 0, true, &[1])], true);
        let av1 = || tracks(&[video_entry(1, "V_AV1", None)]);
        let cases = [
            // No Tracks before the Cluster.
            (
                file("webm", &[info(None, None), blocks()], true),
                ErrorKind::MalformedMedia,
            ),
            // No Info at all.
            (
                file("webm", &[av1(), blocks()], true),
                ErrorKind::MalformedMedia,
            ),
            (
                file(
                    "webm",
                    &[
                        info(None, None),
                        tracks(&[video_entry(1, "V_THEORA", None)]),
                        blocks(),
                    ],
                    true,
                ),
                ErrorKind::Unsupported,
            ),
            // A block for a track the file never declared.
            (
                file(
                    "webm",
                    &[
                        info(None, None),
                        av1(),
                        cluster(0, &[simple_block(3, 0, true, &[1])], true),
                    ],
                    true,
                ),
                ErrorKind::MalformedMedia,
            ),
            (file("mkv3d", &[], true), ErrorKind::Unsupported),
        ];
        for (bytes, kind) in cases {
            assert_eq!(open(bytes).unwrap_err().kind(), kind);
        }
        // A Segment that claims more bytes than the file holds.
        let mut truncated = file("webm", &[info(None, None), av1(), blocks()], true);
        truncated.truncate(truncated.len() - 1);
        assert_eq!(
            open(truncated).unwrap_err().kind(),
            ErrorKind::MalformedMedia
        );
    }

    #[test]
    fn element_and_sample_limits_apply() {
        let bytes = file(
            "webm",
            &[
                info(None, None),
                tracks(&[video_entry(1, "V_AV1", None)]),
                cluster(
                    0,
                    &[
                        simple_block(1, 0, true, &[1]),
                        simple_block(1, 1, false, &[2]),
                    ],
                    true,
                ),
            ],
            true,
        );
        let source = MemorySource::new(bytes);
        let limited = |options: WebmDemuxerOptions| {
            block_on(WebmDemuxer::open(&source, options))
                .unwrap_err()
                .kind()
        };
        for options in [
            WebmDemuxerOptions {
                max_samples_per_track: 1,
                ..WebmDemuxerOptions::default()
            },
            WebmDemuxerOptions {
                max_elements: 4,
                ..WebmDemuxerOptions::default()
            },
            WebmDemuxerOptions {
                max_element_bytes: 8,
                ..WebmDemuxerOptions::default()
            },
        ] {
            assert_eq!(limited(options), ErrorKind::ResourceLimit);
        }
    }

    /// An `AVCDecoderConfigurationRecord`: High profile, level 3.1, 4-byte
    /// NAL lengths, one SPS and one PPS.
    fn avcc_record() -> Vec<u8> {
        let sps = [
            0x67, 0x64, 0x00, 0x1f, 0xac, 0xd9, 0x40, 0x50, 0x05, 0xbb, 0x01, 0x10,
        ];
        let pps = [0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0];
        let mut record = vec![1, 0x64, 0x00, 0x1f, 0xff, 0xe1];
        record.extend_from_slice(&u16::try_from(sps.len()).unwrap().to_be_bytes());
        record.extend_from_slice(&sps);
        record.push(1);
        record.extend_from_slice(&u16::try_from(pps.len()).unwrap().to_be_bytes());
        record.extend_from_slice(&pps);
        record
    }

    /// A minimal HEVCDecoderConfigurationRecord: Main profile, level 3.1,
    /// 4-byte NAL unit lengths, and one VPS, SPS and PPS array.
    fn hvcc_record() -> Vec<u8> {
        let mut record = vec![
            1, 0x01, 0x60, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 93, 0xf0, 0, 0xfc, 0xfd, 0xf8, 0xf8, 0, 0,
            0x0f, 3,
        ];
        for (nal_type, payload) in [
            (32_u8, &[0x40, 0x01, 0x0c, 0x01][..]),
            (33, &[0x42, 0x01, 0x01, 0x01, 0x60]),
            (34, &[0x44, 0x01, 0xc1, 0x72]),
        ] {
            record.push(0x80 | nal_type);
            record.extend_from_slice(&1_u16.to_be_bytes());
            record.extend_from_slice(&u16::try_from(payload.len()).unwrap().to_be_bytes());
            record.extend_from_slice(payload);
        }
        record
    }

    fn h264_entry(codec_private: Option<&[u8]>) -> Vec<u8> {
        reordered_video_entry("V_MPEG4/ISO/AVC", codec_private)
    }

    fn hevc_entry(codec_private: Option<&[u8]>) -> Vec<u8> {
        reordered_video_entry("V_MPEGH/ISO/HEVC", codec_private)
    }

    fn reordered_video_entry(codec_id: &str, codec_private: Option<&[u8]>) -> Vec<u8> {
        let mut entry = Vec::new();
        write_uint(&mut entry, ebml::TRACK_NUMBER, 1);
        write_uint(&mut entry, ebml::TRACK_TYPE, 1);
        write_string(&mut entry, ebml::CODEC_ID, codec_id);
        if let Some(private) = codec_private {
            write_element(&mut entry, ebml::CODEC_PRIVATE, private);
        }
        write_uint(&mut entry, ebml::DEFAULT_DURATION, 33_000_000);
        let mut video = Vec::new();
        write_uint(&mut video, ebml::PIXEL_WIDTH, 640);
        write_uint(&mut video, ebml::PIXEL_HEIGHT, 360);
        write_element(&mut entry, ebml::VIDEO, &video);
        let mut output = Vec::new();
        write_element(&mut output, ebml::TRACK_ENTRY, &entry);
        output
    }

    /// A length-prefixed IDR or non-IDR slice NAL unit, distinct per frame.
    fn avc_sample(index: u8, idr: bool) -> Vec<u8> {
        let nal = [if idr { 0x65 } else { 0x41 }, 0x88, index, index ^ 0x5a];
        let mut sample = u32::try_from(nal.len()).unwrap().to_be_bytes().to_vec();
        sample.extend_from_slice(&nal);
        sample
    }

    /// A length-prefixed IDR_W_RADL or TRAIL_R slice NAL unit, distinct per
    /// frame.
    fn hevc_sample(index: u8, idr: bool) -> Vec<u8> {
        let nal = [
            if idr { 19 << 1 } else { 1 << 1 },
            0x01,
            0xaf,
            index,
            index ^ 0x5a,
        ];
        let mut sample = u32::try_from(nal.len()).unwrap().to_be_bytes().to_vec();
        sample.extend_from_slice(&nal);
        sample
    }

    #[test]
    fn h264_tracks_demux_like_the_same_stream_in_mp4() {
        assert_reordered_track_matches_mp4(
            Codec::H264,
            b"avcC",
            &avcc_record(),
            h264_entry,
            avc_sample,
        );
    }

    #[test]
    fn hevc_tracks_demux_like_the_same_stream_in_mp4() {
        assert_reordered_track_matches_mp4(
            Codec::Hevc,
            b"hvcC",
            &hvcc_record(),
            hevc_entry,
            hevc_sample,
        );
    }

    /// Muxes two IBBP groups of `codec` into MP4 and builds the same stream
    /// as a Matroska file, then checks both index alike.
    fn assert_reordered_track_matches_mp4(
        codec: Codec,
        box_type: &[u8; 4],
        record: &[u8],
        entry: fn(Option<&[u8]>) -> Vec<u8>,
        sample_data: fn(u8, bool) -> Vec<u8>,
    ) {
        use crate::io::MemorySink;
        use crate::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
        use crate::{EncodedSample, EncoderConfig, Mp4Demuxer, Mp4DemuxerOptions};

        // Two IBBP groups in decode order, timed in milliseconds. One stream
        // starts presenting at zero, as a remux with negative composition
        // offsets stores it, and one a frame later, as a remux delaying
        // decode by the reorder depth stores it; both decode from zero.
        let frames = [0_i64, 3, 1, 2, 6, 4, 5];
        for presentation_start in [0, 33] {
            let samples: Vec<EncodedSample> = frames
                .iter()
                .enumerate()
                .map(|(index, &frame)| {
                    let sync = index == 0 || index == 4;
                    EncodedSample {
                        data: sample_data(index as u8, sync),
                        dts: index as i64 * 33,
                        pts: presentation_start + frame * 33,
                        duration: 33,
                        is_sync: sync,
                        dependency: if sync {
                            SampleDependency::INDEPENDENT
                        } else {
                            SampleDependency::DEPENDENT
                        },
                    }
                })
                .collect();

            let mp4 = block_on(async {
                let mut config = u32::try_from(record.len() + 8)
                    .unwrap()
                    .to_be_bytes()
                    .to_vec();
                config.extend_from_slice(box_type);
                config.extend_from_slice(record);
                let mut muxer = Mp4Muxer::new(
                    MemorySink::new(),
                    vec![Mp4TrackConfig {
                        encoder: EncoderConfig {
                            codec,
                            timescale: 1_000,
                            decoder_config: config,
                        },
                        format: Mp4TrackFormat::Video(VideoDimensions {
                            width: 640,
                            height: 360,
                        }),
                    }],
                    16,
                )
                .await
                .unwrap();
                for sample in &samples {
                    muxer.write_sample(0, sample.clone()).await.unwrap();
                }
                muxer.finish().await.unwrap().into_inner()
            });
            let blocks: Vec<Vec<u8>> = samples
                .iter()
                .map(|sample| {
                    let relative = i16::try_from(sample.pts).unwrap();
                    simple_block(1, relative, sample.is_sync, &sample.data)
                })
                .collect();
            let mkv = file(
                "matroska",
                &[
                    info(None, None),
                    tracks(&[entry(Some(record))]),
                    cluster(0, &blocks, true),
                ],
                true,
            );

            let mp4_source = MemorySource::new(mp4);
            let mkv_source = MemorySource::new(mkv);
            let mp4 =
                block_on(Mp4Demuxer::open(&mp4_source, Mp4DemuxerOptions::default())).unwrap();
            let mkv = block_on(WebmDemuxer::open(
                &mkv_source,
                WebmDemuxerOptions::default(),
            ))
            .unwrap();
            let (from_mp4, from_mkv) = (&mp4.tracks[0], &mkv.tracks[0]);
            assert_eq!(from_mkv.codec, codec);
            assert_eq!(from_mkv.kind, from_mp4.kind);
            assert_eq!(from_mkv.timescale, from_mp4.timescale);
            assert_eq!(from_mkv.duration, from_mp4.duration);
            assert_eq!(from_mkv.dimensions, from_mp4.dimensions);
            assert_eq!(from_mkv.decoder_config, from_mp4.decoder_config);
            assert_eq!(from_mkv.presentation_order, from_mp4.presentation_order);
            let timing = |track: &Track| -> Vec<_> {
                track
                    .samples
                    .iter()
                    .map(|sample| {
                        (
                            sample.dts,
                            sample.pts,
                            sample.duration,
                            sample.is_sync,
                            sample.dependency,
                        )
                    })
                    .collect()
            };
            assert_eq!(timing(from_mkv), timing(from_mp4));
            let limits = Limits::default();
            let packets = |track: &Track, source: &MemorySource| -> Vec<Vec<u8>> {
                block_on(track.to_encoded_video_samples(source, &limits))
                    .unwrap()
                    .into_iter()
                    .map(|sample| sample.data)
                    .collect()
            };
            let expected: Vec<_> = samples.iter().map(|sample| sample.data.clone()).collect();
            assert_eq!(packets(from_mp4, &mp4_source), expected);
            assert_eq!(packets(from_mkv, &mkv_source), expected);
        }
    }

    #[test]
    fn h264_tracks_require_an_avc_configuration_record() {
        let open_with = |private: Option<&[u8]>| {
            open(file(
                "matroska",
                &[info(None, None), tracks(&[h264_entry(private)])],
                true,
            ))
            .unwrap_err()
            .kind()
        };
        assert_eq!(open_with(None), ErrorKind::MalformedMedia);
        assert_eq!(
            open_with(Some(&[0, 0x64, 0, 0x1f, 0xff, 0xe0, 0])),
            ErrorKind::MalformedMedia
        );
        assert_eq!(open_with(Some(&[1, 0x64])), ErrorKind::MalformedMedia);
    }

    #[test]
    fn hevc_tracks_require_a_valid_hevc_configuration_record() {
        let message_for = |private: Option<&[u8]>| {
            let error = open(file(
                "matroska",
                &[info(None, None), tracks(&[hevc_entry(private)])],
                true,
            ))
            .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::MalformedMedia);
            error.to_string()
        };
        assert!(message_for(None).contains("has no CodecPrivate hvcC record"));
        let record = hvcc_record();
        assert!(message_for(Some(&record[..10])).contains("shorter than the 23-byte header"));
        let mut version = record.clone();
        version[0] = 0;
        assert!(message_for(Some(&version)).contains("configurationVersion is not 1"));
        let mut length_size = record.clone();
        length_size[21] = 0xfe;
        assert!(message_for(Some(&length_size)).contains("NAL unit length size is 3 bytes"));
        assert!(message_for(Some(&record[..25])).contains("parameter-set array is truncated"));
        assert!(
            message_for(Some(&record[..record.len() - 1])).contains("parameter set is truncated")
        );
        let mut extra_arrays = record.clone();
        extra_arrays[22] = 4;
        assert!(message_for(Some(&extra_arrays)).contains("parameter-set array is truncated"));
    }

    #[test]
    fn probing_reads_the_doc_type_and_nothing_else() {
        let webm = MemorySource::new(file("webm", &[], true));
        let matroska = MemorySource::new(file("matroska", &[], true));
        let other = MemorySource::new(file("other", &[], true));
        let mp4 = MemorySource::new(b"\0\0\0\x18ftypisom".to_vec());
        assert!(block_on(probe_webm(&webm)).unwrap());
        assert!(block_on(probe_webm(&matroska)).unwrap());
        assert!(!block_on(probe_webm(&other)).unwrap());
        assert!(!block_on(probe_webm(&mp4)).unwrap());
        assert!(!block_on(probe_webm(&MemorySource::new(vec![0x1A]))).unwrap());
    }
}
