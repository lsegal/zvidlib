//! MPEG-2 transport stream demuxing (ISO/IEC 13818-1): `.ts` files, HLS
//! segments, broadcast and camera recordings, and Blu-ray's 192-byte `.m2ts`
//! packets.
//!
//! [`MpegTsDemuxer`] reads the whole stream once when it opens. It follows
//! the program association table to every program map table, and indexes
//! each elementary stream of a type zvidlib decodes as a [`Track`], with
//! every access unit as a [`crate::TrackSample`] timed from its PES
//! timestamps. So exact-frame reads, seeking and the on-demand providers work
//! on a transport stream as they do on an MP4.
//!
//! A transport stream splits each sample across 188-byte packets, so a
//! track's samples are described by a [`SampleLayout`] of the pieces they are
//! gathered from. H.264 and HEVC access units are reframed from Annex B start
//! codes to the four-byte length prefixes an `avcC` or `hvcC` record
//! declares, which the demuxer builds from the stream's parameter sets; AAC is
//! read from ADTS frames, whose headers become an `esds`; AC-3, E-AC-3, MPEG
//! audio and Opus frames are split from the byte stream their PES packets
//! carry.
//!
//! Timestamps are 33-bit and wrap about every 26.5 hours; each stream's are
//! unwrapped into one increasing timeline, and a discontinuity (a jump back,
//! or forward by more than [`MAX_TIMESTAMP_JUMP`]) continues the timeline from
//! the previous sample instead of leaving a gap. A stream that begins part of
//! the way through, as a cut recording or an HLS segment does, is read from
//! its first complete PES packet, and a video track from its first random
//! access point.

use crate::audio::AudioTrackTiming;
use crate::codec::{SampleDependency, TrackKind};
use crate::io::ByteSource;
use crate::media::{Codec, VideoDimensions};
use crate::opus::OpusHead;
use crate::track::{EditMapping, SampleLayout, Track, TrackSample, read_exact};
use crate::{Error, ErrorKind, Limits, Result};
use std::collections::BTreeMap;
use std::sync::Arc;
use zvidlib_hevc_syntax::BitReader;

/// The size of an ISO/IEC 13818-1 transport stream packet.
pub const TS_PACKET_SIZE: usize = 188;

/// The size of a Blu-ray (BDAV) transport stream packet: a four-byte arrival
/// timestamp, then an ordinary 188-byte packet.
pub const M2TS_PACKET_SIZE: usize = 192;

/// The 90 kHz clock every PES timestamp counts.
pub const MPEG_TS_TIMESCALE: u32 = 90_000;

/// The largest forward jump between consecutive timestamps of one stream that
/// is read as elapsed time rather than a discontinuity: ten seconds.
pub const MAX_TIMESTAMP_JUMP: i64 = 10 * MPEG_TS_TIMESCALE as i64;

const SYNC_BYTE: u8 = 0x47;
const TIMESTAMP_MODULUS: i64 = 1 << 33;
/// Bytes read from the source at a time while scanning.
const SCAN_CHUNK_PACKETS: usize = 4_096;
/// The longest PES packet reassembled, far above any real access unit.
const MAX_PES_BYTES: usize = 64 * 1024 * 1024;
/// The longest PSI section (ISO/IEC 13818-1 2.4.4: 1021 bytes of
/// `section_length`, or 4093 for private sections).
const MAX_SECTION_BYTES: usize = 4_096 + 3;

/// Limits on what [`MpegTsDemuxer::open`] reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MpegTsDemuxerOptions {
    pub limits: Limits,
    pub max_samples_per_track: u32,
}

impl Default for MpegTsDemuxerOptions {
    fn default() -> Self {
        Self {
            limits: Limits::default(),
            max_samples_per_track: 10_000_000,
        }
    }
}

/// One descriptor of a program map table's elementary stream entry
/// (ISO/IEC 13818-1 2.6): its tag and body.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MpegTsDescriptor {
    pub tag: u8,
    pub data: Vec<u8>,
}

/// An elementary stream a program map table lists, whether or not zvidlib
/// indexed it as a track.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MpegTsStream {
    /// The packet identifier the stream's packets carry.
    pub pid: u16,
    /// The `program_number` of the program map table that lists it.
    pub program_number: u16,
    /// The PMT `stream_type`, such as `0x1B` for H.264 or `0x0F` for ADTS
    /// AAC.
    pub stream_type: u8,
    /// The [`Track::id`] of the track indexed from it (its PID), or `None`
    /// when zvidlib does not read its codec or it carried no complete sample.
    pub track_id: Option<u32>,
    /// What the stream is, when zvidlib reads it.
    pub codec: Option<Codec>,
    /// The `format_identifier` of its registration descriptor (tag 5), such
    /// as `b"HEVC"` or `b"Opus"`.
    pub registration: Option<[u8; 4]>,
    /// The ISO 639-2 language code of its ISO 639 language descriptor (tag
    /// 10), such as `"eng"`.
    pub language: Option<String>,
    /// Every descriptor of its PMT entry, in order.
    pub descriptors: Vec<MpegTsDescriptor>,
}

impl MpegTsStream {
    /// The body of the stream's Dolby Vision video stream descriptor (tag
    /// `0xB0`, registered as `DOVI`), which carries the same fields as an MP4
    /// `dvcC` or `dvvC` record: the Dolby Vision version, profile, level, and
    /// which layers the stream holds.
    pub fn dolby_vision_descriptor(&self) -> Option<&[u8]> {
        self.descriptors
            .iter()
            .find(|descriptor| descriptor.tag == 0xb0)
            .map(|descriptor| descriptor.data.as_slice())
    }

    /// The stream's Dolby Vision video stream descriptor, parsed, when it has
    /// one that parses. A video track's [`Track::dolby_vision`] is its
    /// [`crate::DolbyVisionDescriptor::config`].
    pub fn dolby_vision(&self) -> Option<crate::DolbyVisionDescriptor> {
        let body = self.dolby_vision_descriptor()?;
        let length = u8::try_from(body.len()).ok()?;
        let mut descriptor = vec![0xb0, length];
        descriptor.extend_from_slice(body);
        crate::DolbyVisionDescriptor::parse(&descriptor).ok()
    }
}

/// Every track of an MPEG transport stream, indexed whole. See the
/// [module documentation](self).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MpegTsDemuxer {
    /// The indexed tracks, in the order the program map tables list them.
    /// Each track's [`Track::id`] is its PID.
    pub tracks: Vec<Track>,
    /// Every elementary stream the program map tables list, indexed or not.
    pub streams: Vec<MpegTsStream>,
    /// 188, or 192 for an `.m2ts`.
    pub packet_size: usize,
}

/// Whether `source` starts as a transport stream: three or more packets, of
/// 188 or 192 bytes, whose sync bytes line up, from anywhere in its first
/// packet's length, since a cut stream need not start on a packet.
pub async fn probe_mpeg_ts<S: ByteSource + ?Sized>(source: &S) -> Result<bool> {
    let mut bytes = vec![0_u8; M2TS_PACKET_SIZE * 6];
    let mut read = 0;
    while read < bytes.len() {
        let count = source.read_at(read as u64, &mut bytes[read..]).await?;
        if count == 0 {
            break;
        }
        read += count;
    }
    bytes.truncate(read);
    Ok(detect_framing(&bytes).is_some())
}

/// The packet size and the offset of the first sync byte of the stream
/// `bytes` starts, or `None` when it is not a transport stream.
fn detect_framing(bytes: &[u8]) -> Option<(usize, usize)> {
    for size in [TS_PACKET_SIZE, M2TS_PACKET_SIZE] {
        let packets = bytes.len() / size;
        if packets < 3 {
            continue;
        }
        let checks = packets.min(5);
        for start in 0..size {
            if (0..checks).all(|k| bytes.get(start + k * size) == Some(&SYNC_BYTE)) {
                return Some((size, start));
            }
        }
    }
    None
}

impl MpegTsDemuxer {
    /// Reads the whole transport stream and indexes every elementary stream
    /// zvidlib decodes.
    pub async fn open<S: ByteSource + ?Sized>(
        source: &S,
        options: MpegTsDemuxerOptions,
    ) -> Result<Self> {
        let source_len = source
            .len()
            .ok_or_else(|| unsupported("MPEG-TS indexing requires a source length"))?;
        let mut head = vec![0_u8; (M2TS_PACKET_SIZE * 6).min(source_len as usize)];
        read_exact(source, 0, &mut head).await?;
        let (packet_size, first_sync) = detect_framing(&head)
            .ok_or_else(|| malformed("source is not an MPEG transport stream"))?;
        let mut scanner = Scanner::new(options);
        let chunk_len = (packet_size * SCAN_CHUNK_PACKETS) as u64;
        let mut chunk = Vec::new();
        let mut chunk_start = 0_u64;
        // The file offset of the next packet's sync byte.
        let mut at = first_sync as u64;
        while at + TS_PACKET_SIZE as u64 <= source_len {
            if at < chunk_start || at + TS_PACKET_SIZE as u64 > chunk_start + chunk.len() as u64 {
                chunk_start = at;
                let len = chunk_len.min(source_len - at) as usize;
                chunk.resize(len, 0);
                read_exact(source, chunk_start, &mut chunk).await?;
            }
            let local = (at - chunk_start) as usize;
            let packet = &chunk[local..local + TS_PACKET_SIZE];
            if packet[0] != SYNC_BYTE {
                // Lost sync: find the next run of aligned packets.
                scanner.lost_sync();
                let rest = &chunk[local..];
                if let Some(skip) = resync(rest, packet_size) {
                    at += skip as u64;
                    continue;
                }
                let chunk_end = chunk_start + chunk.len() as u64;
                if chunk_end >= source_len {
                    break;
                }
                // Too little of the chunk is left to tell; look again from a
                // fresh chunk that overlaps this one's end.
                at = (chunk_end - 3 * packet_size as u64).max(at + 1);
                chunk.clear();
                continue;
            }
            scanner.packet(packet, at)?;
            at += packet_size as u64;
        }
        let mut demuxer = scanner.finish(packet_size)?;
        for track in &mut demuxer.tracks {
            track.derive_ac3_config(source, &options.limits).await?;
        }
        Ok(demuxer)
    }

    pub fn track(&self, id: u32) -> Option<&Track> {
        self.tracks.iter().find(|track| track.id == id)
    }

    /// `track`'s timing on the decoded sample clock: an audio track's edits
    /// place its first sample where its first PES timestamp falls against the
    /// stream's first video frame. `track` must be one of
    /// [`MpegTsDemuxer::tracks`].
    pub fn audio_timing(&self, track: &Track) -> Result<AudioTrackTiming> {
        track.audio_timing(MPEG_TS_TIMESCALE)
    }
}

/// The offset in `bytes` of the first sync byte from which three packets
/// line up, if `bytes` holds that many.
fn resync(bytes: &[u8], packet_size: usize) -> Option<usize> {
    (1..bytes.len()).find(|&start| {
        start + 2 * packet_size < bytes.len()
            && (0..3).all(|k| bytes[start + k * packet_size] == SYNC_BYTE)
    })
}

/// What a PMT stream entry is read as.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StreamKind {
    H264,
    Hevc,
    Adts,
    MpegAudio,
    Ac3,
    Eac3,
    Opus { channels: u8 },
}

impl StreamKind {
    fn codec(self) -> Codec {
        match self {
            Self::H264 => Codec::H264,
            Self::Hevc => Codec::Hevc,
            Self::Adts => Codec::Aac,
            Self::MpegAudio => Codec::Mp3,
            Self::Ac3 => Codec::Ac3,
            Self::Eac3 => Codec::Eac3,
            Self::Opus { .. } => Codec::Opus,
        }
    }

    fn is_video(self) -> bool {
        matches!(self, Self::H264 | Self::Hevc)
    }

    /// The kind a PMT entry's `stream_type` and descriptors name, if zvidlib
    /// reads it. Stream type `0x06` (PES private data) is named by its
    /// descriptors, as DVB and the Opus and HEVC registrations do.
    fn classify(stream_type: u8, descriptors: &[MpegTsDescriptor]) -> Option<Self> {
        let registration = registration(descriptors);
        let has = |tag: u8| descriptors.iter().any(|descriptor| descriptor.tag == tag);
        match stream_type {
            0x1b => Some(Self::H264),
            0x24 => Some(Self::Hevc),
            0x0f => Some(Self::Adts),
            0x03 | 0x04 => Some(Self::MpegAudio),
            // ATSC A/52 AC-3; 0x81 is also Blu-ray's AC-3.
            0x81 => Some(Self::Ac3),
            // ATSC E-AC-3, and Blu-ray's primary and secondary E-AC-3.
            0x87 | 0x84 | 0xa1 => Some(Self::Eac3),
            0x06 => match &registration.as_ref() {
                Some(b"Opus") => Some(Self::Opus {
                    channels: opus_channels(descriptors)?,
                }),
                Some(b"AC-3") => Some(Self::Ac3),
                Some(b"EAC3") => Some(Self::Eac3),
                Some(b"HEVC") => Some(Self::Hevc),
                _ if has(0x6a) => Some(Self::Ac3),
                _ if has(0x7a) => Some(Self::Eac3),
                _ => None,
            },
            _ => None,
        }
    }
}

fn registration(descriptors: &[MpegTsDescriptor]) -> Option<[u8; 4]> {
    descriptors
        .iter()
        .find(|descriptor| descriptor.tag == 0x05)
        .and_then(|descriptor| descriptor.data.get(..4)?.try_into().ok())
}

/// The channels of an Opus stream's extension descriptor (tag `0x7F`, with
/// extension tag `0x80`): its `channel_config_code`, 1 to 8 channels in
/// Vorbis order. Other codes, which need a mapping table this descriptor
/// does not give, are not read.
fn opus_channels(descriptors: &[MpegTsDescriptor]) -> Option<u8> {
    let code = descriptors
        .iter()
        .find(|descriptor| descriptor.tag == 0x7f && descriptor.data.first() == Some(&0x80))
        .and_then(|descriptor| descriptor.data.get(1).copied())
        .unwrap_or(2);
    (1..=8).contains(&code).then_some(code)
}

/// A PSI section being reassembled from a PID's packets.
#[derive(Default)]
struct SectionBuffer {
    bytes: Vec<u8>,
    active: bool,
}

/// A PES packet being reassembled: its bytes so far and where in the source
/// each run of them came from.
#[derive(Default)]
struct PesBuffer {
    bytes: Vec<u8>,
    /// `(position in bytes, source offset, length)` for each packet payload.
    runs: Vec<(usize, u64, usize)>,
    active: bool,
    /// The whole PES packet's length, when its header gives one.
    expected: Option<usize>,
}

impl PesBuffer {
    fn clear(&mut self) {
        self.bytes.clear();
        self.runs.clear();
        self.active = false;
        self.expected = None;
    }
}

/// A PES packet's timestamps and payload, as the scanner hands it on.
struct Pes<'a> {
    pts: Option<i64>,
    dts: Option<i64>,
    payload: &'a [u8],
    /// Runs of `payload`, as `(position in payload, source offset, length)`.
    runs: Vec<(usize, u64, usize)>,
}

/// A byte stream of payloads, with where each byte came from.
#[derive(Clone, Default)]
struct ByteMap {
    /// `(position, source offset, length)`, in order, of every run.
    runs: Vec<(usize, u64, usize)>,
}

impl ByteMap {
    /// Adds the source runs of `[start, end)` to `layout`.
    fn add_to(&self, layout: &mut SampleLayout, start: usize, end: usize) {
        let first = self
            .runs
            .partition_point(|&(position, _, len)| position + len <= start);
        for &(position, offset, len) in &self.runs[first..] {
            if position >= end {
                break;
            }
            let from = start.max(position);
            let to = end.min(position + len);
            layout.push_source(offset + (from - position) as u64, (to - from) as u32);
        }
    }

    /// The source offset byte `position` came from.
    fn offset_of(&self, position: usize) -> u64 {
        let index = self
            .runs
            .partition_point(|&(start, _, len)| start + len <= position);
        self.runs
            .get(index)
            .map_or(0, |&(start, offset, _)| offset + (position - start) as u64)
    }

    /// Drops the runs before `position` and renumbers the rest from it.
    fn drain_to(&mut self, position: usize) {
        let first = self
            .runs
            .partition_point(|&(start, _, len)| start + len <= position);
        self.runs.drain(..first);
        for run in &mut self.runs {
            if run.0 < position {
                let cut = position - run.0;
                run.1 += cut as u64;
                run.2 -= cut;
                run.0 = 0;
            } else {
                run.0 -= position;
            }
        }
    }
}

/// One sample's timing before the track is built, on the stream's unwrapped
/// 90 kHz clock, or an audio track's sample clock.
#[derive(Clone, Copy)]
struct PendingSample {
    offset: u64,
    size: u32,
    dts: i64,
    pts: i64,
    is_sync: bool,
}

/// Unwraps one stream's 33-bit timestamps into an increasing timeline.
#[derive(Default)]
struct Clock {
    last_raw: Option<i64>,
    last: i64,
    /// Added to every unwrapped timestamp since the last discontinuity.
    shift: i64,
    /// Set when a packet of the stream was lost or marked discontinuous.
    discontinuity: bool,
}

impl Clock {
    /// `raw` unwrapped to the value nearest the previous timestamp.
    fn unwrap(&mut self, raw: i64) -> i64 {
        let value = match self.last_raw {
            None => raw,
            Some(previous) => {
                let mut delta = (raw - previous).rem_euclid(TIMESTAMP_MODULUS);
                if delta >= TIMESTAMP_MODULUS / 2 {
                    delta -= TIMESTAMP_MODULUS;
                }
                self.last + delta
            }
        };
        self.last_raw = Some(raw);
        self.last = value;
        value
    }
}

/// Everything one indexed elementary stream accumulates while scanning.
struct StreamState {
    kind: StreamKind,
    pes: PesBuffer,
    continuity: Option<u8>,
    clock: Clock,
    layout: SampleLayout,
    samples: Vec<PendingSample>,
    /// The first sample's unwrapped PES timestamp, for an audio track.
    first_pts: Option<i64>,
    /// Video: the access unit being gathered, whose PES packets carried no
    /// timestamp of their own after the first.
    access_unit: Option<AccessUnit>,
    /// Video: parameter sets, as NAL units, by type then ID order of
    /// appearance.
    parameter_sets: BTreeMap<u8, Vec<Vec<u8>>>,
    /// Video: the presentation time of the first random access point, before
    /// which leading pictures that follow it in decode order are dropped.
    first_sync_pts: Option<i64>,
    /// Audio: the byte stream of payloads not yet split into frames.
    audio: Vec<u8>,
    audio_map: ByteMap,
    /// Audio: the unwrapped timestamps of the PES packets in `audio`, by the
    /// position their payload starts at.
    audio_anchors: Vec<(usize, i64)>,
    /// Audio: what the first frame says about the stream.
    audio_format: Option<AudioFormat>,
    /// Audio: the next sample's time on the sample clock.
    audio_clock: i64,
    /// Audio: an E-AC-3 packet's frames so far, as the span of the buffered
    /// payload they cover and the samples its first frame decodes to.
    eac3_packet: Option<(usize, usize, u32)>,
    /// Opus: the first access unit's start trim, its pre-skip.
    opus_pre_skip: Option<u16>,
    /// Why the stream cannot be indexed, once something says so.
    failed: bool,
}

#[derive(Clone)]
struct AccessUnit {
    pts: i64,
    dts: i64,
    bytes: Vec<u8>,
    map: ByteMap,
}

#[derive(Clone, Debug)]
struct AudioFormat {
    sample_rate: u32,
    channels: u16,
    decoder_config: Vec<u8>,
}

impl StreamState {
    fn new(kind: StreamKind) -> Self {
        Self {
            kind,
            pes: PesBuffer::default(),
            continuity: None,
            clock: Clock::default(),
            layout: SampleLayout::new(),
            samples: Vec::new(),
            first_pts: None,
            access_unit: None,
            parameter_sets: BTreeMap::new(),
            first_sync_pts: None,
            audio: Vec::new(),
            audio_map: ByteMap::default(),
            audio_anchors: Vec::new(),
            audio_format: None,
            audio_clock: 0,
            eac3_packet: None,
            opus_pre_skip: None,
            failed: false,
        }
    }
}

struct Scanner {
    options: MpegTsDemuxerOptions,
    /// PMT PIDs, with their program numbers, from the PAT.
    pmt_pids: BTreeMap<u16, u16>,
    sections: BTreeMap<u16, SectionBuffer>,
    streams: Vec<MpegTsStream>,
    states: BTreeMap<u16, StreamState>,
    /// Bytes of sample layouts and timing held, against the allocation
    /// limit.
    index_bytes: u64,
}

impl Scanner {
    fn new(options: MpegTsDemuxerOptions) -> Self {
        let mut sections = BTreeMap::new();
        sections.insert(0, SectionBuffer::default());
        Self {
            options,
            pmt_pids: BTreeMap::new(),
            sections,
            streams: Vec::new(),
            states: BTreeMap::new(),
            index_bytes: 0,
        }
    }

    /// Sync was lost between packets, so every stream's packet in progress
    /// may be missing a piece.
    fn lost_sync(&mut self) {
        for state in self.states.values_mut() {
            state.pes.clear();
            state.continuity = None;
            state.clock.discontinuity = true;
        }
        for section in self.sections.values_mut() {
            section.bytes.clear();
            section.active = false;
        }
    }

    /// Reads one 188-byte packet whose sync byte is at `at` in the source.
    fn packet(&mut self, packet: &[u8], at: u64) -> Result<()> {
        let transport_error = packet[1] & 0x80 != 0;
        let unit_start = packet[1] & 0x40 != 0;
        let pid = u16::from(packet[1] & 0x1f) << 8 | u16::from(packet[2]);
        let scrambled = packet[3] >> 6 != 0;
        let adaptation = packet[3] >> 4 & 0x3;
        let continuity = packet[3] & 0xf;
        let mut payload_start = 4;
        let mut discontinuity = false;
        if adaptation & 0x2 != 0 {
            let length = usize::from(packet[4]);
            if length > 183 {
                return Ok(());
            }
            discontinuity = length > 0 && packet[5] & 0x80 != 0;
            payload_start = 5 + length;
        }
        let has_payload = adaptation & 0x1 != 0 && payload_start < TS_PACKET_SIZE;
        if transport_error {
            if let Some(state) = self.states.get_mut(&pid) {
                state.pes.clear();
                state.continuity = None;
                state.clock.discontinuity = true;
            }
            return Ok(());
        }
        if let Some(state) = self.states.get_mut(&pid) {
            if discontinuity {
                state.clock.discontinuity = true;
            }
            if has_payload {
                if let Some(previous) = state.continuity
                    && !discontinuity
                {
                    if continuity == previous {
                        // A duplicate packet (ISO/IEC 13818-1 2.4.3.3).
                        return Ok(());
                    }
                    if continuity != (previous + 1) & 0xf {
                        state.pes.clear();
                        state.clock.discontinuity = true;
                    }
                }
                state.continuity = Some(continuity);
            }
        }
        if !has_payload || scrambled {
            return Ok(());
        }
        let payload = &packet[payload_start..];
        let payload_offset = at + payload_start as u64;
        if self.sections.contains_key(&pid) {
            return self.section_packet(pid, unit_start, payload);
        }
        if self.states.contains_key(&pid) {
            if unit_start {
                self.finish_pes(pid)?;
            }
            let state = self.states.get_mut(&pid).expect("checked above");
            let pes = &mut state.pes;
            if unit_start {
                pes.active = true;
            }
            if !pes.active {
                return Ok(());
            }
            if pes.bytes.len() + payload.len() > MAX_PES_BYTES {
                pes.clear();
                return Ok(());
            }
            pes.runs
                .push((pes.bytes.len(), payload_offset, payload.len()));
            pes.bytes.extend_from_slice(payload);
            if pes.expected.is_none() && pes.bytes.len() >= 6 {
                let length = usize::from(u16::from_be_bytes([pes.bytes[4], pes.bytes[5]]));
                pes.expected = Some(if length == 0 { usize::MAX } else { length + 6 });
            }
            if pes
                .expected
                .is_some_and(|expected| pes.bytes.len() >= expected)
            {
                self.finish_pes(pid)?;
            }
        }
        Ok(())
    }

    fn section_packet(&mut self, pid: u16, unit_start: bool, payload: &[u8]) -> Result<()> {
        let mut completed = Vec::new();
        {
            let section = self.sections.get_mut(&pid).expect("caller checked");
            let mut data = payload;
            if unit_start {
                let pointer = usize::from(data[0]);
                data = &data[1..];
                if section.active && pointer <= data.len() {
                    section.bytes.extend_from_slice(&data[..pointer]);
                    completed.push(std::mem::take(&mut section.bytes));
                }
                section.bytes.clear();
                section.active = true;
                data = data.get(pointer..).unwrap_or_default();
            }
            if section.active {
                section.bytes.extend_from_slice(data);
                if section.bytes.len() > MAX_SECTION_BYTES * 2 {
                    section.bytes.clear();
                    section.active = false;
                }
            }
            // A packet can end one section and hold more after it.
            loop {
                if section.bytes.len() < 3 || section.bytes[0] == 0xff {
                    if section.bytes.first() == Some(&0xff) {
                        section.bytes.clear();
                        section.active = false;
                    }
                    break;
                }
                let length =
                    usize::from(u16::from_be_bytes([section.bytes[1], section.bytes[2]]) & 0xfff)
                        + 3;
                if section.bytes.len() < length {
                    break;
                }
                let rest = section.bytes.split_off(length);
                completed.push(std::mem::replace(&mut section.bytes, rest));
            }
        }
        for bytes in completed {
            self.section(pid, &bytes)?;
        }
        Ok(())
    }

    /// Reads one complete PSI section of `pid`.
    fn section(&mut self, pid: u16, section: &[u8]) -> Result<()> {
        if section.len() < 12 || crc32_mpeg(section) != 0 {
            return Ok(());
        }
        let table_id = section[0];
        let current = section[5] & 1 == 1;
        if !current {
            return Ok(());
        }
        let body = &section[8..section.len() - 4];
        if pid == 0 && table_id == 0x00 {
            for entry in body.chunks_exact(4) {
                let program = u16::from_be_bytes([entry[0], entry[1]]);
                let map_pid = u16::from_be_bytes([entry[2], entry[3]]) & 0x1fff;
                if program != 0 && !self.sections.contains_key(&map_pid) {
                    if self.states.contains_key(&map_pid) {
                        continue;
                    }
                    self.pmt_pids.insert(map_pid, program);
                    self.sections.insert(map_pid, SectionBuffer::default());
                }
            }
            return Ok(());
        }
        if table_id == 0x02 && self.pmt_pids.contains_key(&pid) {
            let program_number = u16::from_be_bytes([section[3], section[4]]);
            if body.len() < 4 {
                return Ok(());
            }
            let info_length = usize::from(u16::from_be_bytes([body[2], body[3]]) & 0xfff);
            let mut at = 4 + info_length;
            while at + 5 <= body.len() {
                let stream_type = body[at];
                let stream_pid = u16::from_be_bytes([body[at + 1], body[at + 2]]) & 0x1fff;
                let es_length =
                    usize::from(u16::from_be_bytes([body[at + 3], body[at + 4]]) & 0xfff);
                let Some(descriptor_bytes) = body.get(at + 5..at + 5 + es_length) else {
                    break;
                };
                at += 5 + es_length;
                if self.streams.iter().any(|stream| stream.pid == stream_pid)
                    || self.sections.contains_key(&stream_pid)
                {
                    continue;
                }
                let descriptors = parse_descriptors(descriptor_bytes);
                let kind = StreamKind::classify(stream_type, &descriptors);
                let language = descriptors
                    .iter()
                    .find(|descriptor| descriptor.tag == 0x0a)
                    .and_then(|descriptor| descriptor.data.get(..3))
                    .filter(|code| code.iter().all(u8::is_ascii_alphabetic))
                    .map(|code| String::from_utf8_lossy(code).to_ascii_lowercase());
                if let Some(kind) = kind {
                    if self.states.len() >= usize::from(self.options.limits.max_tracks) {
                        return Err(limit("MPEG-TS stream count exceeds the track limit"));
                    }
                    self.states.insert(stream_pid, StreamState::new(kind));
                }
                self.streams.push(MpegTsStream {
                    pid: stream_pid,
                    program_number,
                    stream_type,
                    track_id: None,
                    codec: kind.map(StreamKind::codec),
                    registration: registration(&descriptors),
                    language,
                    descriptors,
                });
            }
        }
        Ok(())
    }

    /// Hands the PES packet `pid` has gathered on to its stream, if it is
    /// complete.
    fn finish_pes(&mut self, pid: u16) -> Result<()> {
        let max_samples = self.options.max_samples_per_track;
        let limits = self.options.limits;
        let state = self.states.get_mut(&pid).expect("caller checked");
        if !state.pes.active || state.failed {
            state.pes.clear();
            return Ok(());
        }
        let pes = std::mem::take(&mut state.pes);
        let result = parse_pes(&pes).map(|parsed| {
            parsed.map(|parsed| {
                let (pts, dts) = timestamps(state, parsed.pts, parsed.dts);
                Pes {
                    pts,
                    dts,
                    payload: parsed.payload,
                    runs: parsed.runs,
                }
            })
        });
        let before = state.layout.heap_bytes() as u64
            + (state.samples.capacity() * std::mem::size_of::<PendingSample>()) as u64;
        // A PES packet damaged past reading is skipped.
        if let Ok(Some(pes)) = result {
            let outcome = if state.kind.is_video() {
                video_pes(state, pes)
            } else {
                audio_pes(state, pes, &limits)
            };
            if outcome.is_err() {
                // A stream zvidlib cannot read is left out, not the file.
                state.failed = true;
            }
        }
        if state.samples.len() > max_samples as usize {
            return Err(limit("sample count limit exceeded"));
        }
        let after = state.layout.heap_bytes() as u64
            + (state.samples.capacity() * std::mem::size_of::<PendingSample>()) as u64;
        self.index_bytes = self.index_bytes + after - before.min(after);
        if self.index_bytes > limits.max_allocation_bytes {
            return Err(limit(
                "MPEG-TS sample index exceeds the configured allocation limit",
            ));
        }
        let mut pes = pes;
        pes.clear();
        self.states.get_mut(&pid).expect("caller checked").pes = pes;
        Ok(())
    }

    fn finish(mut self, packet_size: usize) -> Result<MpegTsDemuxer> {
        let pids: Vec<u16> = self.states.keys().copied().collect();
        for &pid in &pids {
            self.finish_pes(pid)?;
            let limits = self.options.limits;
            let state = self.states.get_mut(&pid).expect("listed above");
            if !state.failed {
                let result = if state.kind.is_video() {
                    flush_access_unit(state)
                } else {
                    split_audio(state, &limits, true)
                };
                if result.is_err() {
                    state.failed = true;
                }
            }
        }
        // The stream's zero: its first video frame's presentation time, or
        // its first audio sample's when it has no video.
        let video_start = self
            .states
            .values()
            .filter(|state| state.kind.is_video() && !state.failed)
            .filter_map(|state| state.samples.iter().map(|sample| sample.pts).min())
            .min();
        let start = video_start.or_else(|| {
            self.states
                .values()
                .filter(|state| {
                    !state.kind.is_video() && !state.failed && !state.samples.is_empty()
                })
                .filter_map(|state| state.first_pts)
                .min()
        });
        let mut tracks = Vec::new();
        for stream in &mut self.streams {
            let Some(state) = self.states.remove(&stream.pid) else {
                continue;
            };
            if state.failed || state.samples.is_empty() {
                continue;
            }
            let track = if state.kind.is_video() {
                build_video_track(stream, state, &self.options)
            } else {
                build_audio_track(stream, state, start.unwrap_or(0), &self.options)
            };
            match track {
                Ok(track) => {
                    stream.track_id = Some(track.id);
                    tracks.push(track);
                }
                Err(error) if error.kind() == ErrorKind::ResourceLimit => return Err(error),
                Err(_) => {}
            }
        }
        if tracks.is_empty() {
            return Err(malformed(
                "MPEG transport stream has no elementary stream zvidlib reads",
            ));
        }
        Ok(MpegTsDemuxer {
            tracks,
            streams: self.streams,
            packet_size,
        })
    }
}

fn parse_descriptors(mut bytes: &[u8]) -> Vec<MpegTsDescriptor> {
    let mut descriptors = Vec::new();
    while bytes.len() >= 2 {
        let tag = bytes[0];
        let length = usize::from(bytes[1]);
        let Some(data) = bytes.get(2..2 + length) else {
            break;
        };
        descriptors.push(MpegTsDescriptor {
            tag,
            data: data.to_vec(),
        });
        bytes = &bytes[2 + length..];
    }
    descriptors
}

struct ParsedPes<'a> {
    pts: Option<i64>,
    dts: Option<i64>,
    payload: &'a [u8],
    runs: Vec<(usize, u64, usize)>,
}

/// Reads a complete PES packet's header (ISO/IEC 13818-1 2.4.3.6). `None`
/// for a packet that carries no elementary stream data.
fn parse_pes(pes: &PesBuffer) -> Result<Option<ParsedPes<'_>>> {
    let bytes = &pes.bytes;
    if bytes.len() < 9 || bytes[..3] != [0, 0, 1] {
        return Err(malformed("PES packet does not start with a start code"));
    }
    let stream_id = bytes[3];
    // Streams with no optional header: program stream map, padding, private
    // stream 2, ECM, EMM, directory, DSMCC and H.222.1 type E.
    if matches!(
        stream_id,
        0xbc | 0xbe | 0xbf | 0xf0 | 0xf1 | 0xff | 0xf2 | 0xf8
    ) {
        return Ok(None);
    }
    let end = match pes.expected {
        Some(expected) if expected != usize::MAX => {
            if bytes.len() < expected {
                return Err(malformed("PES packet is truncated"));
            }
            expected
        }
        _ => bytes.len(),
    };
    let flags = bytes[7];
    let header_length = usize::from(bytes[8]);
    let start = 9 + header_length;
    if start > end {
        return Err(malformed("PES header is longer than the packet"));
    }
    let timestamp = |at: usize| -> Option<i64> {
        let b = bytes.get(at..at + 5)?;
        Some(
            i64::from(b[0] >> 1 & 0x7) << 30
                | i64::from(b[1]) << 22
                | i64::from(b[2] >> 1) << 15
                | i64::from(b[3]) << 7
                | i64::from(b[4] >> 1),
        )
    };
    let (pts, dts) = match flags >> 6 {
        2 if header_length >= 5 => (timestamp(9), None),
        3 if header_length >= 10 => (timestamp(9), timestamp(14)),
        _ => (None, None),
    };
    let runs = pes
        .runs
        .iter()
        .filter_map(|&(position, offset, len)| {
            let from = position.max(start);
            let to = (position + len).min(end);
            (from < to).then(|| (from - start, offset + (from - position) as u64, to - from))
        })
        .collect();
    Ok(Some(ParsedPes {
        pts,
        dts,
        payload: &bytes[start..end],
        runs,
    }))
}

/// A PES packet's timestamps unwrapped onto the stream's clock, with any
/// discontinuity since the stream's previous sample closed up.
fn timestamps(
    state: &mut StreamState,
    pts: Option<i64>,
    dts: Option<i64>,
) -> (Option<i64>, Option<i64>) {
    let Some(raw_pts) = pts else {
        return (None, None);
    };
    let raw_dts = dts.unwrap_or(raw_pts);
    let previous = state
        .clock
        .last_raw
        .map(|_| state.clock.last + state.clock.shift);
    let dts = state.clock.unwrap(raw_dts);
    let mut pts = dts + (raw_pts - raw_dts).rem_euclid(TIMESTAMP_MODULUS);
    if pts - dts >= TIMESTAMP_MODULUS / 2 {
        pts -= TIMESTAMP_MODULUS;
    }
    if let Some(previous) = previous {
        let jump = dts + state.clock.shift - previous;
        if !(0..=MAX_TIMESTAMP_JUMP).contains(&jump) {
            // Continue the timeline one typical step after the previous
            // timestamp rather than jumping.
            let step = typical_step(state);
            state.clock.shift = previous + step - dts;
        }
    }
    state.clock.discontinuity = false;
    (Some(pts + state.clock.shift), Some(dts + state.clock.shift))
}

/// The usual distance between a stream's consecutive timestamps, from its
/// last two samples, or a 30 fps frame.
fn typical_step(state: &StreamState) -> i64 {
    let samples = &state.samples;
    if state.kind.is_video() && samples.len() >= 2 {
        let step = samples[samples.len() - 1].dts - samples[samples.len() - 2].dts;
        if step > 0 {
            return step;
        }
    }
    3_000
}

// ---------------------------------------------------------------------------
// Video

fn video_pes(state: &mut StreamState, pes: Pes<'_>) -> Result<()> {
    match (pes.pts, pes.dts) {
        (Some(pts), Some(dts)) => {
            flush_access_unit(state)?;
            state.access_unit = Some(AccessUnit {
                pts,
                dts,
                bytes: pes.payload.to_vec(),
                map: ByteMap { runs: pes.runs },
            });
        }
        _ => {
            // A PES packet with no timestamp continues the access unit before
            // it.
            if let Some(unit) = &mut state.access_unit {
                let base = unit.bytes.len();
                if base + pes.payload.len() > MAX_PES_BYTES {
                    state.access_unit = None;
                    return Ok(());
                }
                unit.bytes.extend_from_slice(pes.payload);
                unit.map.runs.extend(
                    pes.runs
                        .into_iter()
                        .map(|(position, offset, len)| (position + base, offset, len)),
                );
            }
        }
    }
    Ok(())
}

/// The `[start, end)` of every NAL unit in an Annex B byte stream, with
/// trailing zero bytes left off.
fn annex_b_units(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut starts = Vec::new();
    let mut at = 0;
    while at + 3 <= bytes.len() {
        if bytes[at] == 0 && bytes[at + 1] == 0 && bytes[at + 2] == 1 {
            starts.push((at, at + 3));
            at += 3;
        } else {
            at += 1;
        }
    }
    let mut units = Vec::with_capacity(starts.len());
    for (index, &(_, start)) in starts.iter().enumerate() {
        let mut end = starts.get(index + 1).map_or(bytes.len(), |&(code, _)| code);
        while end > start && bytes[end - 1] == 0 {
            end -= 1;
        }
        if end > start {
            units.push((start, end));
        }
    }
    units
}

fn flush_access_unit(state: &mut StreamState) -> Result<()> {
    let Some(unit) = state.access_unit.take() else {
        return Ok(());
    };
    let hevc = state.kind == StreamKind::Hevc;
    let units = annex_b_units(&unit.bytes);
    let mut is_sync = false;
    let mut size = 0_u32;
    for &(start, end) in &units {
        let header = unit.bytes[start];
        let nal_type = if hevc {
            header >> 1 & 0x3f
        } else {
            header & 0x1f
        };
        let parameter_set = if hevc {
            matches!(nal_type, 32..=34)
        } else {
            matches!(nal_type, 7 | 8)
        };
        if parameter_set {
            let sets = state.parameter_sets.entry(nal_type).or_default();
            let nal = &unit.bytes[start..end];
            if !sets.iter().any(|set| set == nal) && sets.len() < 32 {
                sets.push(nal.to_vec());
            }
        }
        if hevc {
            is_sync |= (16..=21).contains(&nal_type);
        } else {
            is_sync |= nal_type == 5 || nal_type == 6 && is_recovery_point(&unit.bytes[start..end]);
        }
        // Access unit delimiters and filler data carry nothing a decoder
        // needs, and a length-prefixed sample has no place for them.
        let skip = if hevc {
            matches!(nal_type, 35 | 38)
        } else {
            matches!(nal_type, 9 | 12)
        };
        if skip {
            continue;
        }
        let len = u32::try_from(end - start).map_err(|_| limit("NAL unit is too large"))?;
        state.layout.push_literal(&len.to_be_bytes())?;
        unit.map.add_to(&mut state.layout, start, end);
        size = size
            .checked_add(4 + len)
            .ok_or_else(|| limit("access unit is too large"))?;
    }
    let have_config = if hevc {
        [32, 33, 34]
            .iter()
            .all(|kind| state.parameter_sets.contains_key(kind))
    } else {
        [7, 8]
            .iter()
            .all(|kind| state.parameter_sets.contains_key(kind))
    };
    // A stream picked up part of the way through starts at its first random
    // access point, and the leading pictures after that point, which
    // reference pictures before it, are dropped.
    let keep = size > 0
        && have_config
        && match state.first_sync_pts {
            None => is_sync,
            Some(first) => is_sync || unit.pts >= first,
        };
    if !keep {
        state.layout.discard_sample();
        return Ok(());
    }
    if state.first_sync_pts.is_none() {
        state.first_sync_pts = Some(unit.pts);
    }
    // Decode timestamps must increase; a repeated or reversed one is moved
    // just past the one before it.
    let dts = match state.samples.last() {
        Some(previous) if unit.dts <= previous.dts => previous.dts + 1,
        _ => unit.dts,
    };
    let pts = unit.pts.max(dts);
    state.layout.finish_sample();
    state.samples.push(PendingSample {
        offset: unit
            .map
            .offset_of(units.first().map_or(0, |&(start, _)| start)),
        size,
        dts,
        pts,
        is_sync,
    });
    Ok(())
}

/// Whether an H.264 SEI NAL unit holds a recovery point message (payload
/// type 6), which marks an I picture a decoder can start at.
fn is_recovery_point(nal: &[u8]) -> bool {
    let mut at = 1;
    let mut payload_type = 0_usize;
    while let Some(&byte) = nal.get(at) {
        payload_type += usize::from(byte);
        at += 1;
        if byte != 0xff {
            break;
        }
    }
    payload_type == 6
}

fn build_video_track(
    stream: &MpegTsStream,
    state: StreamState,
    options: &MpegTsDemuxerOptions,
) -> Result<Track> {
    let hevc = state.kind == StreamKind::Hevc;
    let (decoder_config, dimensions) = if hevc {
        hvcc(&state.parameter_sets, &options.limits)?
    } else {
        avcc(&state.parameter_sets, &options.limits)?
    };
    let (color_description, color_range) = if hevc {
        crate::colr::hevc_signaled_color(&decoder_config)
            .map_or((None, None), |(color, range)| (Some(color), Some(range)))
    } else {
        (None, None)
    };
    let base = state.samples[0].dts;
    let samples = finish_samples(&state.samples, base, true)?;
    let duration = track_duration(&samples)?;
    Ok(Track {
        id: u32::from(stream.pid),
        kind: TrackKind::Video,
        codec: state.kind.codec(),
        timescale: MPEG_TS_TIMESCALE,
        duration,
        dimensions: Some(dimensions),
        channels: None,
        sample_rate: None,
        language: stream.language.clone(),
        decoder_config,
        color_description,
        color_range,
        dolby_vision: stream.dolby_vision().map(|descriptor| descriptor.config()),
        edits: Vec::new(),
        presentation_order: presentation_order(&samples),
        samples,
        vorbis_packet_heads: Vec::new(),
        flac_block_sizes: Vec::new(),
        alac_frame_lengths: Vec::new(),
        mp3_info_frame: None,
        mpeg_audio_layer: None,
        aac_frame_length: None,
        sample_layout: Some(Arc::new(state.layout)),
    })
}

/// Turns pending samples into track samples timed from `base`, each lasting
/// until the next one's decode time.
fn finish_samples(pending: &[PendingSample], base: i64, video: bool) -> Result<Vec<TrackSample>> {
    let mut samples = Vec::with_capacity(pending.len());
    for (index, sample) in pending.iter().enumerate() {
        let duration = match pending.get(index + 1) {
            Some(next) => next.dts - sample.dts,
            None if index > 0 => sample.dts - pending[index - 1].dts,
            None => 3_000,
        };
        let duration =
            u32::try_from(duration.max(1)).map_err(|_| malformed("sample duration is too long"))?;
        let dts = u64::try_from(sample.dts - base)
            .map_err(|_| malformed("decode time precedes the track"))?;
        samples.push(TrackSample {
            offset: sample.offset,
            size: sample.size,
            dts,
            pts: sample.pts - base,
            duration,
            dependency: if sample.is_sync || !video {
                SampleDependency::INDEPENDENT
            } else {
                SampleDependency::DEPENDENT
            },
            is_sync: sample.is_sync || !video,
        });
    }
    Ok(samples)
}

fn track_duration(samples: &[TrackSample]) -> Result<u64> {
    samples
        .iter()
        .map(|sample| sample.dts.checked_add(u64::from(sample.duration)))
        .try_fold(0_u64, |duration, end| {
            end.map(|end| duration.max(end))
                .ok_or_else(|| limit("track duration overflow"))
        })
}

fn presentation_order(samples: &[TrackSample]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by_key(|&index| (samples[index].pts, samples[index].dts, index));
    order
}

/// The `avcC` box an H.264 stream's parameter sets make, and its picture
/// size.
fn avcc(sets: &BTreeMap<u8, Vec<Vec<u8>>>, limits: &Limits) -> Result<(Vec<u8>, VideoDimensions)> {
    let sps = sets
        .get(&7)
        .filter(|sets| !sets.is_empty())
        .ok_or_else(|| malformed("H.264 stream has no SPS"))?;
    let pps = sets
        .get(&8)
        .filter(|sets| !sets.is_empty())
        .ok_or_else(|| malformed("H.264 stream has no PPS"))?;
    let first = &sps[0];
    if first.len() < 4 {
        return Err(malformed("H.264 SPS is truncated"));
    }
    let summary = H264Sps::parse(first)?;
    let mut payload = vec![
        1,
        first[1],
        first[2],
        first[3],
        0xff,
        0xe0 | sps.len() as u8,
    ];
    for set in sps {
        payload.extend_from_slice(&(set.len() as u16).to_be_bytes());
        payload.extend_from_slice(set);
    }
    payload.push(pps.len() as u8);
    for set in pps {
        payload.extend_from_slice(&(set.len() as u16).to_be_bytes());
        payload.extend_from_slice(set);
    }
    if matches!(first[1], 100 | 110 | 122 | 144) {
        payload.push(0xfc | summary.chroma_format_idc);
        payload.push(0xf8 | (summary.bit_depth_luma - 8));
        payload.push(0xf8 | (summary.bit_depth_chroma - 8));
        payload.push(0);
    }
    let dimensions = VideoDimensions::new(summary.width, summary.height, limits)?;
    Ok((mp4_box(b"avcC", &payload), dimensions))
}

/// The `hvcC` box an HEVC stream's parameter sets make, and its picture size.
fn hvcc(sets: &BTreeMap<u8, Vec<Vec<u8>>>, limits: &Limits) -> Result<(Vec<u8>, VideoDimensions)> {
    let sps_nal = sets
        .get(&33)
        .and_then(|sets| sets.first())
        .ok_or_else(|| malformed("HEVC stream has no SPS"))?;
    let rbsp =
        zvidlib_hevc_syntax::nal::strip_emulation_prevention(sps_nal.get(2..).unwrap_or_default());
    if rbsp.len() < 13 {
        return Err(malformed("HEVC SPS is truncated"));
    }
    let sps = zvidlib_hevc_syntax::SeqParameterSet::parse(&rbsp)
        .map_err(|_| malformed("HEVC SPS does not parse"))?;
    let (sub_width, sub_height) = match sps.chroma_format_idc {
        1 => (2, 2),
        2 => (2, 1),
        _ => (1, 1),
    };
    let window = sps.conformance_window;
    let width = sps
        .pic_width_in_luma_samples
        .checked_sub(sub_width * (window.left_offset + window.right_offset))
        .ok_or_else(|| malformed("HEVC conformance window is wider than the picture"))?;
    let height = sps
        .pic_height_in_luma_samples
        .checked_sub(sub_height * (window.top_offset + window.bottom_offset))
        .ok_or_else(|| malformed("HEVC conformance window is taller than the picture"))?;
    let mut payload = vec![1];
    // general_profile_space through general_level_idc, copied from the SPS's
    // profile_tier_level().
    payload.extend_from_slice(&rbsp[1..13]);
    payload.extend_from_slice(&[0xf0, 0x00, 0xfc]);
    payload.push(0xfc | sps.chroma_format_idc);
    payload.push(0xf8 | sps.bit_depth_luma_minus8);
    payload.push(0xf8 | sps.bit_depth_chroma_minus8);
    payload.extend_from_slice(&[0, 0]);
    let sub_layers = (rbsp[0] >> 1 & 0x7) + 1;
    let nested = rbsp[0] & 1;
    payload.push(sub_layers << 3 | nested << 2 | 0x3);
    let arrays: Vec<(u8, &Vec<Vec<u8>>)> = [32_u8, 33, 34]
        .iter()
        .filter_map(|kind| sets.get(kind).map(|units| (*kind, units)))
        .collect();
    payload.push(arrays.len() as u8);
    for (kind, units) in arrays {
        payload.push(0x80 | kind);
        payload.extend_from_slice(&(units.len() as u16).to_be_bytes());
        for unit in units {
            payload.extend_from_slice(&(unit.len() as u16).to_be_bytes());
            payload.extend_from_slice(unit);
        }
    }
    let dimensions = VideoDimensions::new(width, height, limits)?;
    Ok((mp4_box(b"hvcC", &payload), dimensions))
}

fn mp4_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(payload.len() + 8);
    bytes.extend_from_slice(&(payload.len() as u32 + 8).to_be_bytes());
    bytes.extend_from_slice(kind);
    bytes.extend_from_slice(payload);
    bytes
}

/// What the demuxer needs of an H.264 sequence parameter set (ITU-T H.264
/// 7.3.2.1.1): the cropped picture size and the sample format.
struct H264Sps {
    width: u32,
    height: u32,
    chroma_format_idc: u8,
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
}

impl H264Sps {
    fn parse(nal: &[u8]) -> Result<Self> {
        let rbsp =
            zvidlib_hevc_syntax::nal::strip_emulation_prevention(nal.get(1..).unwrap_or_default());
        Self::parse_rbsp(&rbsp).map_err(|_| malformed("H.264 SPS does not parse"))
    }

    fn parse_rbsp(rbsp: &[u8]) -> std::result::Result<Self, zvidlib_hevc_syntax::BitReaderError> {
        let mut bits = BitReader::new(rbsp);
        let profile_idc = bits.u(8)?;
        bits.skip(16)?;
        bits.ue()?; // seq_parameter_set_id
        let mut chroma_format_idc = 1;
        let mut separate_color_plane = false;
        let mut bit_depth_luma = 8;
        let mut bit_depth_chroma = 8;
        if matches!(
            profile_idc,
            100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
        ) {
            chroma_format_idc = bits.ue()?.min(3);
            if chroma_format_idc == 3 {
                separate_color_plane = bits.u1()? == 1;
            }
            bit_depth_luma = 8 + bits.ue()?.min(6);
            bit_depth_chroma = 8 + bits.ue()?.min(6);
            bits.skip(1)?; // qpprime_y_zero_transform_bypass_flag
            if bits.u1()? == 1 {
                let lists = if chroma_format_idc == 3 { 12 } else { 8 };
                for list in 0..lists {
                    if bits.u1()? == 1 {
                        skip_scaling_list(&mut bits, if list < 6 { 16 } else { 64 })?;
                    }
                }
            }
        }
        bits.ue()?; // log2_max_frame_num_minus4
        match bits.ue()? {
            0 => {
                bits.ue()?;
            }
            1 => {
                bits.skip(1)?;
                bits.se()?;
                bits.se()?;
                let cycle = bits.ue()?;
                for _ in 0..cycle.min(255) {
                    bits.se()?;
                }
            }
            _ => {}
        }
        bits.ue()?; // max_num_ref_frames
        bits.skip(1)?; // gaps_in_frame_num_value_allowed_flag
        let width_in_mbs = bits.ue()? + 1;
        let height_in_map_units = bits.ue()? + 1;
        let frame_mbs_only = u32::from(bits.u1()?);
        if frame_mbs_only == 0 {
            bits.skip(1)?;
        }
        bits.skip(1)?; // direct_8x8_inference_flag
        let (mut left, mut right, mut top, mut bottom) = (0, 0, 0, 0);
        if bits.u1()? == 1 {
            left = bits.ue()?;
            right = bits.ue()?;
            top = bits.ue()?;
            bottom = bits.ue()?;
        }
        let chroma_array_type = if separate_color_plane {
            0
        } else {
            chroma_format_idc
        };
        let (crop_x, crop_y) = if chroma_array_type == 0 {
            (1, 2 - frame_mbs_only)
        } else {
            let sub_width = if chroma_format_idc == 3 { 1 } else { 2 };
            let sub_height = if chroma_format_idc == 1 { 2 } else { 1 };
            (sub_width, sub_height * (2 - frame_mbs_only))
        };
        let width = (width_in_mbs * 16).saturating_sub(crop_x * (left + right));
        let height = ((2 - frame_mbs_only) * height_in_map_units * 16)
            .saturating_sub(crop_y * (top + bottom));
        Ok(Self {
            width,
            height,
            chroma_format_idc: chroma_format_idc as u8,
            bit_depth_luma: bit_depth_luma as u8,
            bit_depth_chroma: bit_depth_chroma as u8,
        })
    }
}

fn skip_scaling_list(
    bits: &mut BitReader<'_>,
    size: usize,
) -> std::result::Result<(), zvidlib_hevc_syntax::BitReaderError> {
    let mut last = 8_i32;
    let mut next = 8_i32;
    for _ in 0..size {
        if next != 0 {
            next = (last + bits.se()? + 256).rem_euclid(256);
        }
        if next != 0 {
            last = next;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Audio

fn audio_pes(state: &mut StreamState, pes: Pes<'_>, limits: &Limits) -> Result<()> {
    let base = state.audio.len();
    if let Some(pts) = pes.pts {
        state.audio_anchors.push((base, pts));
    }
    if state.audio_anchors.is_empty() {
        // Nothing before the stream's first timestamp can be placed.
        return Ok(());
    }
    state.audio.extend_from_slice(pes.payload);
    state.audio_map.runs.extend(
        pes.runs
            .into_iter()
            .map(|(position, offset, len)| (position + base, offset, len)),
    );
    split_audio(state, limits, false)
}

/// What the frame at the start of `bytes` is, once enough of it is there.
enum Frame {
    /// A frame of `size` bytes, whose sample payload is `[skip, size)` and
    /// which decodes to `samples` samples. `starts_packet` is false for an
    /// E-AC-3 frame that belongs to the packet before it.
    Complete {
        size: usize,
        skip: usize,
        samples: u32,
        starts_packet: bool,
    },
    /// More bytes are needed to tell.
    Incomplete,
    /// No frame starts here; skip a byte and look again.
    NotSynced,
}

/// Splits as many complete frames from the stream's buffered payload as it
/// holds; at the end of the stream, `last` flushes an E-AC-3 packet.
fn split_audio(state: &mut StreamState, limits: &Limits, last: bool) -> Result<()> {
    let mut at = 0;
    loop {
        let frame = match state.kind {
            StreamKind::Adts => adts_frame(&state.audio[at..], &mut state.audio_format, limits)?,
            StreamKind::MpegAudio => {
                mpeg_audio_frame(&state.audio[at..], &mut state.audio_format, limits)?
            }
            StreamKind::Ac3 | StreamKind::Eac3 => ac3_frame(
                &state.audio[at..],
                state.kind,
                &mut state.audio_format,
                limits,
            )?,
            StreamKind::Opus { channels } => opus_frame(
                &state.audio[at..],
                &mut state.audio_format,
                &mut state.opus_pre_skip,
                channels,
            )?,
            StreamKind::H264 | StreamKind::Hevc => unreachable!("video is not split into frames"),
        };
        match frame {
            Frame::Complete {
                size,
                skip,
                samples,
                starts_packet,
            } => {
                if state.kind == StreamKind::Eac3 {
                    if starts_packet {
                        if let Some((start, end, samples)) = state.eac3_packet.take() {
                            push_audio_sample(state, start, end, samples)?;
                        }
                        state.eac3_packet = Some((at, at + size, samples));
                    } else if let Some(packet) = &mut state.eac3_packet {
                        packet.1 = at + size;
                    }
                } else {
                    push_audio_sample(state, at + skip, at + size, samples)?;
                }
                at += size;
            }
            Frame::Incomplete => break,
            Frame::NotSynced => at += 1,
        }
    }
    if last && let Some((start, end, samples)) = state.eac3_packet.take() {
        push_audio_sample(state, start, end, samples)?;
    }
    // Keep the bytes an unfinished E-AC-3 packet still needs.
    let keep_from = state.eac3_packet.map_or(at, |(start, _, _)| start);
    if keep_from > 64 * 1024 || last {
        let keep_from = if last { state.audio.len() } else { keep_from };
        state.audio.drain(..keep_from);
        state.audio_map.drain_to(keep_from);
        if let Some(packet) = &mut state.eac3_packet {
            packet.0 -= keep_from;
            packet.1 -= keep_from;
        }
        // The anchor in effect at the new start stays, renumbered to 0.
        let current = state
            .audio_anchors
            .iter()
            .rposition(|&(position, _)| position <= keep_from);
        if let Some(current) = current {
            state.audio_anchors.drain(..current);
        }
        for anchor in &mut state.audio_anchors {
            anchor.0 = anchor.0.saturating_sub(keep_from);
        }
    }
    Ok(())
}

/// Adds the sample `[start, end)` of the buffered payload, which decodes to
/// `samples` samples.
fn push_audio_sample(
    state: &mut StreamState,
    start: usize,
    end: usize,
    samples: u32,
) -> Result<()> {
    if samples == 0 || end <= start {
        return Ok(());
    }
    if state.first_pts.is_none() {
        let anchor = state
            .audio_anchors
            .iter()
            .rev()
            .find(|&&(position, _)| position <= start)
            .or(state.audio_anchors.first())
            .map_or(0, |&(_, pts)| pts);
        state.first_pts = Some(anchor);
    }
    let size = u32::try_from(end - start).map_err(|_| limit("audio frame is too large"))?;
    state.audio_map.add_to(&mut state.layout, start, end);
    state.layout.finish_sample();
    let dts = state.audio_clock;
    state.samples.push(PendingSample {
        offset: state.audio_map.offset_of(start),
        size,
        dts,
        pts: dts,
        is_sync: true,
    });
    state.audio_clock += i64::from(samples);
    Ok(())
}

const AAC_SAMPLE_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

fn adts_frame(bytes: &[u8], format: &mut Option<AudioFormat>, limits: &Limits) -> Result<Frame> {
    if bytes.len() < 7 {
        return Ok(Frame::Incomplete);
    }
    if bytes[0] != 0xff || bytes[1] & 0xf6 != 0xf0 {
        return Ok(Frame::NotSynced);
    }
    let protection_absent = bytes[1] & 1 == 1;
    let profile = bytes[2] >> 6;
    let rate_index = bytes[2] >> 2 & 0xf;
    let channel_config = (bytes[2] & 1) << 2 | bytes[3] >> 6;
    let size =
        usize::from(bytes[3] & 3) << 11 | usize::from(bytes[4]) << 3 | usize::from(bytes[5] >> 5);
    let blocks = bytes[6] & 3;
    let header = if protection_absent { 7 } else { 9 };
    let Some(&sample_rate) = AAC_SAMPLE_RATES.get(usize::from(rate_index)) else {
        return Ok(Frame::NotSynced);
    };
    if size <= header {
        return Ok(Frame::NotSynced);
    }
    if bytes.len() < size {
        return Ok(Frame::Incomplete);
    }
    if blocks != 0 {
        return Err(unsupported(
            "ADTS frames of several raw data blocks are unsupported",
        ));
    }
    if format.is_none() {
        if channel_config == 0 {
            return Err(unsupported(
                "ADTS streams with a program config element are unsupported",
            ));
        }
        let channels = if channel_config == 7 {
            8
        } else {
            u16::from(channel_config)
        };
        check_audio_limits(channels, sample_rate, limits)?;
        let object_type = u16::from(profile) + 1;
        let config =
            object_type << 11 | u16::from(rate_index) << 7 | u16::from(channel_config) << 3;
        *format = Some(AudioFormat {
            sample_rate,
            channels,
            decoder_config: crate::esds::esds_box(&config.to_be_bytes()),
        });
    }
    Ok(Frame::Complete {
        size,
        skip: header,
        samples: 1_024,
        starts_packet: true,
    })
}

/// Bit rates in kb/s by version (MPEG-1, then MPEG-2 and 2.5), layer and
/// index.
const MPEG_AUDIO_BIT_RATES: [[[u16; 15]; 3]; 2] = [
    [
        [
            0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448,
        ],
        [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
        ],
        [
            0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ],
    ],
    [
        [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256,
        ],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ],
];

fn mpeg_audio_frame(
    bytes: &[u8],
    format: &mut Option<AudioFormat>,
    limits: &Limits,
) -> Result<Frame> {
    if bytes.len() < 4 {
        return Ok(Frame::Incomplete);
    }
    let Ok(header) = crate::Mp3FrameHeader::parse(bytes) else {
        return Ok(Frame::NotSynced);
    };
    let bit_rate_index = usize::from(bytes[2] >> 4);
    if bit_rate_index == 0 || bit_rate_index == 15 {
        return Ok(Frame::NotSynced);
    }
    let padding = usize::from(bytes[2] >> 1 & 1);
    let table = usize::from(header.version != 1);
    let bit_rate =
        usize::from(MPEG_AUDIO_BIT_RATES[table][usize::from(header.layer - 1)][bit_rate_index])
            * 1_000;
    let rate = header.sample_rate as usize;
    let size = match header.layer {
        1 => (12 * bit_rate / rate + padding) * 4,
        3 if header.version != 1 => 72 * bit_rate / rate + padding,
        _ => 144 * bit_rate / rate + padding,
    };
    if size <= 4 {
        return Ok(Frame::NotSynced);
    }
    if bytes.len() < size {
        return Ok(Frame::Incomplete);
    }
    if format.is_none() {
        check_audio_limits(header.channels, header.sample_rate, limits)?;
        *format = Some(AudioFormat {
            sample_rate: header.sample_rate,
            channels: header.channels,
            decoder_config: Vec::new(),
        });
    }
    Ok(Frame::Complete {
        size,
        skip: 0,
        samples: header.samples(),
        starts_packet: true,
    })
}

fn ac3_frame(
    bytes: &[u8],
    kind: StreamKind,
    format: &mut Option<AudioFormat>,
    limits: &Limits,
) -> Result<Frame> {
    if bytes.len() < 6 {
        return Ok(Frame::Incomplete);
    }
    if bytes[..2] != [0x0b, 0x77] {
        return Ok(Frame::NotSynced);
    }
    let Ok((size, starts_packet)) = crate::ac3::sync_frame_layout(bytes) else {
        return Ok(Frame::NotSynced);
    };
    let bsid = bytes[5] >> 3;
    let eac3 = bsid > 10;
    if eac3 != (kind == StreamKind::Eac3) || size < 6 {
        return Ok(Frame::NotSynced);
    }
    if bytes.len() < size {
        return Ok(Frame::Incomplete);
    }
    let frame = &bytes[..size];
    let samples = if starts_packet {
        crate::ac3::ac3_packet_samples(frame).unwrap_or(0)
    } else {
        0
    };
    if starts_packet && samples == 0 {
        return Ok(Frame::NotSynced);
    }
    if format.is_none() && starts_packet {
        let codec = kind.codec();
        let config = crate::ac3::derive_config(codec, frame)?;
        let (channels, sample_rate) = crate::ac3::config_format(codec, &config)?
            .ok_or_else(|| malformed("AC-3 configuration does not describe the stream"))?;
        check_audio_limits(channels, sample_rate, limits)?;
        *format = Some(AudioFormat {
            sample_rate,
            channels,
            // Read again from the whole first packet once the track is
            // built, so an E-AC-3 stream's dependent substreams count.
            decoder_config: Vec::new(),
        });
    }
    if format.is_none() {
        return Ok(Frame::Complete {
            size,
            skip: 0,
            samples: 0,
            starts_packet: false,
        });
    }
    Ok(Frame::Complete {
        size,
        skip: 0,
        samples,
        starts_packet,
    })
}

/// One Opus access unit: its control header (`0x7FE` prefix, trim flags and
/// `au_size`), then the Opus packet.
fn opus_frame(
    bytes: &[u8],
    format: &mut Option<AudioFormat>,
    pre_skip: &mut Option<u16>,
    channels: u8,
) -> Result<Frame> {
    if bytes.len() < 3 {
        return Ok(Frame::Incomplete);
    }
    if bytes[0] != 0x7f || bytes[1] & 0xe0 != 0xe0 {
        return Ok(Frame::NotSynced);
    }
    let start_trim = bytes[1] & 0x10 != 0;
    let end_trim = bytes[1] & 0x08 != 0;
    let extension = bytes[1] & 0x04 != 0;
    let mut at = 2;
    let mut au_size = 0_usize;
    loop {
        let Some(&byte) = bytes.get(at) else {
            return Ok(Frame::Incomplete);
        };
        at += 1;
        au_size += usize::from(byte);
        if byte != 0xff {
            break;
        }
    }
    let mut trim = 0_u16;
    if start_trim {
        let Some(value) = bytes.get(at..at + 2) else {
            return Ok(Frame::Incomplete);
        };
        trim = u16::from_be_bytes([value[0], value[1]]) & 0x1fff;
        at += 2;
    }
    if end_trim {
        at += 2;
    }
    if extension {
        let Some(&length) = bytes.get(at) else {
            return Ok(Frame::Incomplete);
        };
        at += 1 + usize::from(length);
    }
    let size = at + au_size;
    if bytes.len() < size {
        return Ok(Frame::Incomplete);
    }
    if au_size == 0 {
        return Ok(Frame::NotSynced);
    }
    let samples = crate::opus::opus_packet_samples(&bytes[at..size]).unwrap_or(0);
    if format.is_none() {
        *pre_skip = Some(trim);
        let head = opus_head(channels, trim)?;
        *format = Some(AudioFormat {
            sample_rate: crate::opus::OPUS_SAMPLE_RATE,
            channels: u16::from(channels),
            decoder_config: head.to_dops(),
        });
    }
    Ok(Frame::Complete {
        size,
        skip: at,
        samples,
        starts_packet: true,
    })
}

/// The `OpusHead` of a stream of `channels` in Vorbis channel order (RFC
/// 7845 5.1.1.2).
fn opus_head(channels: u8, pre_skip: u16) -> Result<OpusHead> {
    let mut head = OpusHead::new(channels.min(2), pre_skip, 48_000)?;
    if channels > 2 {
        let (streams, coupled, mapping): (u8, u8, &[u8]) = match channels {
            3 => (2, 1, &[0, 2, 1]),
            4 => (2, 2, &[0, 1, 2, 3]),
            5 => (3, 2, &[0, 4, 1, 2, 3]),
            6 => (4, 2, &[0, 4, 1, 2, 3, 5]),
            7 => (4, 3, &[0, 4, 1, 2, 3, 5, 6]),
            _ => (5, 3, &[0, 6, 1, 2, 3, 4, 5, 7]),
        };
        head.channels = channels;
        head.channel_mapping_family = 1;
        head.stream_count = streams;
        head.coupled_count = coupled;
        head.channel_mapping = mapping.to_vec();
    }
    Ok(head)
}

fn check_audio_limits(channels: u16, sample_rate: u32, limits: &Limits) -> Result<()> {
    if channels > limits.max_audio_channels || sample_rate > limits.max_sample_rate {
        return Err(limit(
            "audio channels or sample rate exceed the configured limits",
        ));
    }
    Ok(())
}

fn build_audio_track(
    stream: &MpegTsStream,
    state: StreamState,
    start: i64,
    options: &MpegTsDemuxerOptions,
) -> Result<Track> {
    let format = state
        .audio_format
        .clone()
        .ok_or_else(|| malformed("audio stream has no complete frame"))?;
    let samples = finish_samples(&state.samples, 0, false)?;
    let duration = track_duration(&samples)?;
    let rate = format.sample_rate;
    // Where the first sample falls against the stream's start, in 90 kHz
    // ticks: later (a positive offset) is silence before it, earlier is
    // audio trimmed from its start.
    let offset = state.first_pts.unwrap_or(start) - start;
    let pre_skip = u64::from(state.opus_pre_skip.unwrap_or(0));
    let mut edits = Vec::new();
    if offset != 0 {
        let to_ticks = |samples: u64| samples * u64::from(MPEG_TS_TIMESCALE) / u64::from(rate);
        let trim = if offset < 0 {
            crate::track::scale_time(offset.unsigned_abs(), MPEG_TS_TIMESCALE, rate)?
        } else {
            0
        } + pre_skip;
        if trim < duration {
            if offset > 0 {
                edits.push(EditMapping {
                    segment_duration: offset as u64,
                    media_time: -1,
                    media_rate_integer: 1,
                    media_rate_fraction: 0,
                });
            }
            let length = to_ticks(duration - trim);
            if length > 0 {
                edits.push(EditMapping {
                    segment_duration: length,
                    media_time: trim as i64,
                    media_rate_integer: 1,
                    media_rate_fraction: 0,
                });
            }
        }
    }
    let codec = state.kind.codec();
    let track = Track {
        id: u32::from(stream.pid),
        kind: TrackKind::Audio,
        codec,
        timescale: rate,
        duration,
        dimensions: None,
        channels: Some(format.channels),
        sample_rate: Some(rate),
        language: stream.language.clone(),
        decoder_config: format.decoder_config,
        color_description: None,
        color_range: None,
        dolby_vision: None,
        edits,
        presentation_order: (0..samples.len()).collect(),
        samples,
        vorbis_packet_heads: Vec::new(),
        flac_block_sizes: Vec::new(),
        alac_frame_lengths: Vec::new(),
        mp3_info_frame: None,
        mpeg_audio_layer: None,
        aac_frame_length: None,
        sample_layout: Some(Arc::new(state.layout)),
    };
    if track.samples.len() > options.max_samples_per_track as usize {
        return Err(limit("sample count limit exceeded"));
    }
    // An AC-3 or E-AC-3 track's `dac3` or `dec3` is read from its first
    // whole packet once the demuxer can read it, by `derive_ac3_config`.
    Ok(track)
}

// ---------------------------------------------------------------------------

/// The MPEG-2 CRC-32 (ISO/IEC 13818-1 Annex A) of `bytes`; zero for a
/// section that ends in its own correct CRC.
fn crc32_mpeg(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in bytes {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                crc << 1 ^ 0x04c1_1db7
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

fn limit(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}
