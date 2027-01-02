//! Bounded, read-only ISO BMFF/MP4 probing and sample indexing.

use crate::aac_config::AudioSpecificConfig;
use crate::codec::{SampleDependency, TrackKind};
use crate::io::ByteSource;
use crate::media::{Codec, ColorDescription, ColorRange, VideoDimensions};
use crate::mp4::{CoverArt, CoverArtFormat};
use crate::pcm::PcmConfig;
use crate::track::{EditMapping, Track, TrackSample, read_exact};
use crate::{Error, ErrorKind, Limits, Result};
use std::collections::{BTreeMap, BTreeSet};

const HEADER_SIZE: usize = 8;

/// Resource limits specific to untrusted MP4 structure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Mp4DemuxerOptions {
    pub limits: Limits,
    pub max_box_bytes: u64,
    pub max_boxes: u32,
    pub max_box_depth: u8,
    pub max_samples_per_track: u32,
}

impl Default for Mp4DemuxerOptions {
    fn default() -> Self {
        Self {
            limits: Limits::default(),
            max_box_bytes: 64 * 1024 * 1024,
            max_boxes: 100_000,
            max_box_depth: 16,
            max_samples_per_track: 10_000_000,
        }
    }
}

/// Decoder configuration extracted from an AAC `mp4a` / `esds` description.
///
/// AAC-LC, HE-AAC v1 (SBR) and HE-AAC v2 (SBR and parametric stereo) are
/// accepted. For HE-AAC, `sample_rate` and `channels` are the decoded output's:
/// SBR doubles the core's sample rate, and parametric stereo turns its mono
/// core into stereo.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AacTrackConfig {
    /// The audio object type the stream is identified by, as in its
    /// `mp4a.40.N` codec string: 2 for AAC-LC, 5 for HE-AAC v1 and 29 for
    /// HE-AAC v2.
    pub audio_object_type: u8,
    /// The decoded sample rate.
    pub sample_rate: u32,
    /// The decoded channel count.
    pub channels: u16,
    /// The `AudioSpecificConfig` to configure a decoder with. An implicitly
    /// signaled HE-AAC stream's is made explicit, so it names SBR and PS.
    pub audio_specific_config: Vec<u8>,
}

impl AacTrackConfig {
    /// Whether the stream carries spectral band replication: HE-AAC v1 or v2.
    pub fn has_sbr(&self) -> bool {
        matches!(self.audio_object_type, 5 | 29)
    }

    /// Whether the stream carries parametric stereo: HE-AAC v2.
    pub fn has_ps(&self) -> bool {
        self.audio_object_type == 29
    }

    /// The PCM frames each access unit decodes to: 1024 for AAC-LC, and 2048
    /// for HE-AAC, whose SBR doubles the core's sample rate (1024 again for
    /// the rare downsampled SBR, which does not).
    pub fn frame_length(&self) -> u32 {
        if self.sample_rate == self.core_sample_rate().saturating_mul(2) {
            2048
        } else {
            1024
        }
    }

    /// The AAC-LC core's sample rate: `sample_rate`, or half of it for
    /// HE-AAC, whose SBR doubles it.
    pub fn core_sample_rate(&self) -> u32 {
        if !self.has_sbr() {
            return self.sample_rate;
        }
        AudioSpecificConfig::parse(&self.audio_specific_config)
            .map_or(self.sample_rate, |config| config.core_sample_rate)
    }

    /// The AAC-LC core's channel count: `channels`, or one for HE-AAC v2,
    /// whose parametric stereo turns a mono core into stereo.
    pub fn core_channels(&self) -> u16 {
        if self.has_ps() { 1 } else { self.channels }
    }
}

/// Parsed MP4 movie metadata and indexes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Mp4Demuxer {
    pub movie_timescale: u32,
    pub tracks: Vec<Track>,
    /// The first JPEG or PNG picture in iTunes-style
    /// `moov/udta/meta/ilst/covr` metadata, if the file has one.
    pub cover_art: Option<CoverArt>,
}

/// Bounded format detection. At most 32 bytes are requested.
pub async fn probe_mp4<S: ByteSource + ?Sized>(source: &S) -> Result<bool> {
    if source
        .len()
        .is_some_and(|length| length < HEADER_SIZE as u64)
    {
        return Ok(false);
    }
    let mut bytes = [0_u8; HEADER_SIZE];
    let mut read = 0;
    while read < bytes.len() {
        let count = source.read_at(read as u64, &mut bytes[read..]).await?;
        if count == 0 {
            return Ok(false);
        }
        read += count;
    }
    let size = u32::from_be_bytes(bytes[..4].try_into().expect("fixed slice"));
    if size != 0 && size != 1 && size < 8 {
        return Ok(false);
    }
    Ok(&bytes[4..8] == b"ftyp" || &bytes[4..8] == b"moov")
}

impl Mp4Demuxer {
    /// Incrementally scans top-level boxes and reads only bounded metadata boxes.
    pub async fn open<S: ByteSource + ?Sized>(
        source: &S,
        options: Mp4DemuxerOptions,
    ) -> Result<Self> {
        validate_options(&options)?;
        let source_len = source
            .len()
            .ok_or_else(|| unsupported("MP4 indexing requires a source length"))?;
        let mut cursor = 0_u64;
        let mut budget = Budget::new(&options, source_len);
        let mut movie = None;
        let mut fragments = Vec::new();
        let mut media_ranges = Vec::new();
        while cursor < source_len {
            let header = read_header(source, cursor, source_len, &mut budget).await?;
            match &header.kind {
                b"moov" => {
                    if movie.is_some() {
                        return Err(malformed("multiple movie boxes are not supported"));
                    }
                    let bytes = read_payload(source, header, &options).await?;
                    movie = Some(parse_moov(&bytes, &mut budget, &options)?);
                }
                b"moof" => {
                    let bytes = read_payload(source, header, &options).await?;
                    ensure_allocation(
                        fragments.len() + 1,
                        std::mem::size_of::<Fragment>(),
                        &options,
                        "movie fragments",
                    )?;
                    fragments.push(parse_moof(&bytes, header.start, &mut budget, &options)?);
                }
                b"mdat" => {
                    ensure_allocation(
                        media_ranges.len() + 1,
                        std::mem::size_of::<(u64, u64)>(),
                        &options,
                        "media data ranges",
                    )?;
                    media_ranges.push((header.payload_start, header.end));
                }
                _ => {}
            }
            cursor = header.end;
        }
        let ParsedMovie {
            mut demuxer,
            fragment_defaults,
        } = movie.ok_or_else(|| malformed("MP4 does not contain a movie box"))?;
        append_fragments(&mut demuxer, fragments, &fragment_defaults, &options)?;
        for track in &mut demuxer.tracks {
            track
                .samples
                .sort_by_key(|sample| (sample.dts, sample.offset));
            validate_samples(track, source_len, &media_ranges)?;
            for sample in &track.samples {
                track.duration = track.duration.max(
                    sample
                        .dts
                        .checked_add(u64::from(sample.duration))
                        .ok_or_else(|| limit("track duration overflow"))?,
                );
            }
            ensure_allocation(
                track.samples.len(),
                std::mem::size_of::<usize>(),
                &options,
                "presentation index",
            )?;
            track.presentation_order = (0..track.samples.len()).collect();
            track.presentation_order.sort_by_key(|&index| {
                let sample = &track.samples[index];
                (sample.pts, sample.dts, index)
            });
            // An MP3 track with no edit list may keep the encoder's Info
            // frame as its first packet, whose LAME tag times it instead.
            if track.edits.is_empty() {
                track.mp3_info_frame = track.read_mp3_info_frame(source).await?;
            }
            // An AC-3 or E-AC-3 track in an `mp4a` entry has only an `esds`,
            // so its configuration comes from its first sync frames.
            track.derive_ac3_config(source, &options.limits).await?;
        }
        Ok(demuxer)
    }

    pub fn track(&self, id: u32) -> Option<&Track> {
        self.tracks.iter().find(|track| track.id == id)
    }
}

#[derive(Clone, Copy)]
struct Header {
    start: u64,
    payload_start: u64,
    end: u64,
    kind: [u8; 4],
}

/// What one open may still parse: boxes, and samples the source can back.
struct Budget {
    boxes: u32,
    max_boxes: u32,
    /// Every sample must occupy at least one byte of the source, so the
    /// samples every track and fragment declares can never outnumber them.
    source_len: u64,
    /// Samples declared so far by every sample table and fragment run.
    samples: u64,
    /// Samples declared so far by each track's fragment runs.
    fragment_samples: BTreeMap<u32, u64>,
    max_samples_per_track: u32,
}

impl Budget {
    fn new(options: &Mp4DemuxerOptions, source_len: u64) -> Self {
        Self {
            boxes: 0,
            max_boxes: options.max_boxes,
            source_len,
            samples: 0,
            fragment_samples: BTreeMap::new(),
            max_samples_per_track: options.max_samples_per_track,
        }
    }

    /// Charges `count` samples against the whole open before their tables
    /// are allocated, so many boxes or tracks that each pass the
    /// per-allocation limit cannot add up to more samples than the source
    /// has bytes (issue #948).
    fn samples_declared(&mut self, count: usize) -> Result<()> {
        self.samples = self
            .samples
            .checked_add(count as u64)
            .ok_or_else(|| limit("MP4 sample count overflow"))?;
        if self.samples > self.source_len {
            return Err(limit("MP4 declares more samples than the source can hold"));
        }
        Ok(())
    }

    /// Charges a fragment run's samples to its track as well, so the
    /// per-track limit holds before the run is allocated rather than only
    /// once every fragment has been kept.
    fn fragment_samples_declared(&mut self, track_id: u32, count: usize) -> Result<()> {
        self.samples_declared(count)?;
        let total = self.fragment_samples.entry(track_id).or_default();
        *total = total
            .checked_add(count as u64)
            .ok_or_else(|| limit("fragment sample count overflow"))?;
        if *total > u64::from(self.max_samples_per_track) {
            return Err(limit("fragment sample count limit exceeded"));
        }
        Ok(())
    }

    fn box_seen(&mut self) -> Result<()> {
        self.boxes = self
            .boxes
            .checked_add(1)
            .ok_or_else(|| limit("MP4 box count overflow"))?;
        if self.boxes > self.max_boxes {
            return Err(limit("MP4 box count limit exceeded"));
        }
        Ok(())
    }
}

async fn read_header<S: ByteSource + ?Sized>(
    source: &S,
    start: u64,
    parent_end: u64,
    budget: &mut Budget,
) -> Result<Header> {
    budget.box_seen()?;
    let remaining = parent_end
        .checked_sub(start)
        .ok_or_else(|| malformed("box offset exceeds parent"))?;
    if remaining < 8 {
        return Err(malformed("truncated MP4 box header"));
    }
    let mut basic = [0_u8; 16];
    read_exact(source, start, &mut basic[..8]).await?;
    let size32 = u32::from_be_bytes(basic[..4].try_into().expect("fixed slice"));
    let kind = basic[4..8].try_into().expect("fixed slice");
    let (size, header_size) = match size32 {
        0 => (remaining, 8_u64),
        1 => {
            if remaining < 16 {
                return Err(malformed("truncated extended MP4 box header"));
            }
            read_exact(source, start + 8, &mut basic[8..16]).await?;
            (
                u64::from_be_bytes(basic[8..16].try_into().expect("fixed slice")),
                16,
            )
        }
        value => (u64::from(value), 8),
    };
    if size < header_size {
        return Err(malformed("MP4 box is smaller than its header"));
    }
    let end = start
        .checked_add(size)
        .ok_or_else(|| malformed("MP4 box end overflow"))?;
    if end > parent_end {
        return Err(malformed("MP4 box exceeds its parent or source"));
    }
    Ok(Header {
        start,
        payload_start: start + header_size,
        end,
        kind,
    })
}

async fn read_payload<S: ByteSource + ?Sized>(
    source: &S,
    header: Header,
    options: &Mp4DemuxerOptions,
) -> Result<Vec<u8>> {
    let length = header.end - header.payload_start;
    if length > options.max_box_bytes || length > options.limits.max_allocation_bytes {
        return Err(limit("MP4 metadata box allocation limit exceeded"));
    }
    let mut bytes = vec![
        0;
        usize::try_from(length)
            .map_err(|_| limit("MP4 box is too large for this platform"))?
    ];
    read_exact(source, header.payload_start, &mut bytes).await?;
    Ok(bytes)
}

#[derive(Default)]
struct TrackBuilder {
    id: Option<u32>,
    kind: Option<TrackKind>,
    codec: Option<Codec>,
    timescale: Option<u32>,
    duration: u64,
    dimensions: Option<VideoDimensions>,
    channels: Option<u16>,
    sample_rate: Option<u32>,
    language: Option<String>,
    decoder_config: Vec<u8>,
    color_description: Option<ColorDescription>,
    color_range: Option<ColorRange>,
    dolby_vision: Option<crate::DolbyVisionConfig>,
    edits: Vec<EditMapping>,
    stts: Vec<(u32, u32)>,
    ctts: Vec<(u32, i64)>,
    stsc: Vec<(u32, u32, u32)>,
    sizes: Vec<u32>,
    /// An `stsz` box's fixed sample size and count, left unexpanded: a PCM
    /// track has one sample per frame, far more than its packets.
    fixed_sizes: Option<(u32, u32)>,
    chunks: Vec<u64>,
    sync: Option<BTreeSet<u32>>,
    dependencies: Vec<SampleDependency>,
    samples: Vec<TrackSample>,
    ignored: bool,
}

#[derive(Default)]
struct MovieBuilder {
    timescale: Option<u32>,
    tracks: Vec<TrackBuilder>,
    trex: BTreeMap<u32, Trex>,
}

struct ParsedMovie {
    demuxer: Mp4Demuxer,
    fragment_defaults: BTreeMap<u32, Trex>,
}

fn parse_moov(
    bytes: &[u8],
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<ParsedMovie> {
    let mut builder = MovieBuilder::default();
    let mut cover_art = None;
    for child in children(bytes, 1, budget, options)? {
        match &child.kind {
            b"mvhd" => builder.timescale = Some(parse_mvhd(child.payload)?),
            b"trak" => builder
                .tracks
                .push(parse_trak(child.payload, budget, options)?),
            b"mvex" => parse_mvex(child.payload, &mut builder.trex, budget, options)?,
            b"udta" if cover_art.is_none() => {
                // User data is optional metadata that files in the wild often
                // lay out loosely, so a malformed `udta` never fails the open;
                // only exceeding a resource limit does.
                cover_art = match parse_udta_cover_art(child.payload, budget, options) {
                    Ok(cover_art) => cover_art,
                    Err(error) if error.kind() == ErrorKind::ResourceLimit => return Err(error),
                    Err(_) => None,
                };
            }
            _ => {}
        }
    }
    if builder.tracks.len() > usize::from(options.limits.max_tracks) {
        return Err(limit("MP4 track count limit exceeded"));
    }
    let movie_timescale = builder
        .timescale
        .ok_or_else(|| malformed("movie header is missing"))?;
    if movie_timescale == 0 {
        return Err(malformed("movie timescale is zero"));
    }
    let mut ids = BTreeSet::new();
    let mut tracks = Vec::with_capacity(builder.tracks.len());
    for track in builder.tracks {
        let id = track
            .id
            .ok_or_else(|| malformed("track header is missing"))?;
        if id == 0 || !ids.insert(id) {
            return Err(malformed("MP4 track IDs must be unique and nonzero"));
        }
        if track.ignored {
            continue;
        }
        tracks.push(finalize_track(track, options)?);
    }
    Ok(ParsedMovie {
        demuxer: Mp4Demuxer {
            movie_timescale,
            tracks,
            cover_art,
        },
        fragment_defaults: builder.trex,
    })
}

/// Finds the first JPEG or PNG `data` box under `udta/meta/ilst/covr`.
fn parse_udta_cover_art(
    bytes: &[u8],
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<Option<CoverArt>> {
    for meta in children(bytes, 2, budget, options)? {
        if &meta.kind != b"meta" {
            continue;
        }
        // ISO BMFF makes `meta` a full box; QuickTime writes it as a plain
        // container, recognizable by `hdlr` starting right after the header.
        let items = if meta.payload.get(4..8) == Some(b"hdlr") {
            meta.payload
        } else {
            full(meta.payload)?.1
        };
        for ilst in children(items, 3, budget, options)? {
            if &ilst.kind != b"ilst" {
                continue;
            }
            for covr in children(ilst.payload, 4, budget, options)? {
                if &covr.kind != b"covr" {
                    continue;
                }
                for data in children(covr.payload, 5, budget, options)? {
                    if &data.kind != b"data" {
                        continue;
                    }
                    let Some(format) = CoverArtFormat::from_data_type(be_u32(data.payload, 0)?)
                    else {
                        continue;
                    };
                    let image = slice(data.payload, 8, data.payload.len().saturating_sub(8))?;
                    if image.is_empty() {
                        continue;
                    }
                    ensure_allocation(image.len(), 1, options, "cover art")?;
                    return Ok(Some(CoverArt {
                        format,
                        data: image.to_vec(),
                    }));
                }
            }
        }
    }
    Ok(None)
}

fn parse_mvhd(payload: &[u8]) -> Result<u32> {
    let (version, body) = full(payload)?;
    let offset = match version {
        0 => 8,
        1 => 16,
        _ => return Err(malformed("unsupported mvhd version")),
    };
    be_u32(body, offset)
}

fn parse_trak(
    bytes: &[u8],
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<TrackBuilder> {
    let mut track = TrackBuilder::default();
    for child in children(bytes, 2, budget, options)? {
        match &child.kind {
            b"tkhd" => parse_tkhd(child.payload, &mut track, options)?,
            b"edts" => parse_edts(child.payload, &mut track, budget, options)?,
            b"mdia" => parse_mdia(child.payload, &mut track, budget, options)?,
            _ => {}
        }
    }
    Ok(track)
}

fn parse_tkhd(payload: &[u8], track: &mut TrackBuilder, options: &Mp4DemuxerOptions) -> Result<()> {
    let (version, body) = full(payload)?;
    let (id_offset, width_offset) = match version {
        0 => (8, 72),
        1 => (16, 84),
        _ => return Err(malformed("unsupported tkhd version")),
    };
    track.id = Some(be_u32(body, id_offset)?);
    let width = be_u32(body, width_offset)? >> 16;
    let height = be_u32(body, width_offset + 4)? >> 16;
    if width != 0 || height != 0 {
        track.dimensions = Some(VideoDimensions::new(width, height, &options.limits)?);
    }
    Ok(())
}

fn parse_edts(
    bytes: &[u8],
    track: &mut TrackBuilder,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<()> {
    for child in children(bytes, 3, budget, options)? {
        if &child.kind != b"elst" {
            continue;
        }
        let (version, body) = full(child.payload)?;
        let count = count(body, 0, options.max_samples_per_track, "edit")?;
        ensure_allocation(
            count,
            std::mem::size_of::<EditMapping>(),
            options,
            "edit list",
        )?;
        let entry_size = if version == 1 {
            20
        } else if version == 0 {
            12
        } else {
            return Err(malformed("unsupported elst version"));
        };
        require(
            body,
            4,
            count
                .checked_mul(entry_size)
                .ok_or_else(|| malformed("edit table overflow"))?,
        )?;
        for index in 0..count {
            let at = 4 + index * entry_size;
            let (segment_duration, media_time, rate_at) = if version == 1 {
                (be_u64(body, at)?, be_i64(body, at + 8)?, at + 16)
            } else {
                (
                    u64::from(be_u32(body, at)?),
                    i64::from(be_i32(body, at + 4)?),
                    at + 8,
                )
            };
            track.edits.push(EditMapping {
                segment_duration,
                media_time,
                media_rate_integer: be_i16(body, rate_at)?,
                media_rate_fraction: be_i16(body, rate_at + 2)?,
            });
        }
    }
    Ok(())
}

fn parse_mdia(
    bytes: &[u8],
    track: &mut TrackBuilder,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<()> {
    for child in children(bytes, 3, budget, options)? {
        match &child.kind {
            b"mdhd" => parse_mdhd(child.payload, track)?,
            b"hdlr" => parse_hdlr(child.payload, track)?,
            b"minf" => parse_minf(child.payload, track, budget, options)?,
            _ => {}
        }
    }
    Ok(())
}

fn parse_mdhd(payload: &[u8], track: &mut TrackBuilder) -> Result<()> {
    let (version, body) = full(payload)?;
    let (timescale_at, duration_at) = match version {
        0 => (8, 12),
        1 => (16, 20),
        _ => return Err(malformed("unsupported mdhd version")),
    };
    let timescale = be_u32(body, timescale_at)?;
    if timescale == 0 {
        return Err(malformed("track timescale is zero"));
    }
    track.timescale = Some(timescale);
    let language_at = if version == 0 {
        track.duration = u64::from(be_u32(body, duration_at)?);
        duration_at + 4
    } else {
        track.duration = be_u64(body, duration_at)?;
        duration_at + 8
    };
    // A box cut short before its language still gives the timing.
    track.language = be_u16(body, language_at).ok().and_then(iso_639_language);
    Ok(())
}

/// The three-letter code `mdhd` packs into 15 bits, five per letter, each
/// stored as its offset from 0x60; `None` unless all three are lowercase
/// letters.
fn iso_639_language(packed: u16) -> Option<String> {
    [10_u16, 5, 0]
        .iter()
        .map(|shift| {
            let letter = char::from(((packed >> shift) & 0x1f) as u8 + 0x60);
            letter.is_ascii_lowercase().then_some(letter)
        })
        .collect()
}

fn parse_hdlr(payload: &[u8], track: &mut TrackBuilder) -> Result<()> {
    let (_, body) = full(payload)?;
    track.kind = match slice(body, 4, 4)? {
        b"vide" => Some(TrackKind::Video),
        b"soun" => Some(TrackKind::Audio),
        _ => {
            track.ignored = true;
            None
        }
    };
    Ok(())
}

fn parse_minf(
    bytes: &[u8],
    track: &mut TrackBuilder,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<()> {
    if track.ignored {
        return Ok(());
    }
    for child in children(bytes, 4, budget, options)? {
        if &child.kind == b"stbl" {
            parse_stbl(child.payload, track, budget, options)?;
        }
    }
    Ok(())
}

fn parse_stbl(
    bytes: &[u8],
    track: &mut TrackBuilder,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<()> {
    for child in children(bytes, 5, budget, options)? {
        match &child.kind {
            b"stsd" => parse_stsd(child.payload, track, budget, options)?,
            b"stts" => track.stts = parse_u32_pairs(child.payload, options, "stts")?,
            b"ctts" => track.ctts = parse_ctts(child.payload, options)?,
            b"stsc" => track.stsc = parse_u32_triples(child.payload, options)?,
            b"stsz" => {
                track.fixed_sizes = None;
                track.sizes = Vec::new();
                match parse_stsz(child.payload, budget, options)? {
                    Ok(sizes) => track.sizes = sizes,
                    Err(fixed) => track.fixed_sizes = Some(fixed),
                }
            }
            b"stz2" => {
                track.fixed_sizes = None;
                track.sizes = parse_stz2(child.payload, budget, options)?;
            }
            b"stco" => track.chunks = parse_offsets(child.payload, options, false)?,
            b"co64" => track.chunks = parse_offsets(child.payload, options, true)?,
            b"stss" => track.sync = Some(parse_sync(child.payload, options)?),
            b"sdtp" => track.dependencies = parse_sdtp(child.payload, options)?,
            _ => {}
        }
    }
    Ok(())
}

/// Reads an `alac` sample entry's configuration: the `alac` full box holding
/// the magic cookie, which an MP4 entry carries directly and a QuickTime
/// sound description (version 1 or 2) inside a `wave` box. The cookie is
/// authoritative for the format: a version 2 description's channel field is
/// always 3, and the 16.16 rate field cannot hold a rate above 65,535 Hz.
fn parse_alac_entry(
    payload: &[u8],
    track: &mut TrackBuilder,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<()> {
    let prefix = match be_u16(payload, 8)? {
        0 => 28,
        1 => 44,
        2 => 64,
        _ => return Err(unsupported("unsupported ALAC sample entry version")),
    };
    let body = payload
        .get(prefix..)
        .ok_or_else(|| malformed("ALAC sample entry is truncated"))?;
    let nested = children(body, 7, budget, options)?;
    let config = match nested.iter().find(|child| &child.kind == b"alac") {
        Some(config) => config.whole.to_vec(),
        None => {
            let wave = nested
                .iter()
                .find(|child| &child.kind == b"wave")
                .ok_or_else(|| malformed("codec configuration box is missing"))?;
            children(wave.payload, 8, budget, options)?
                .into_iter()
                .find(|child| &child.kind == b"alac")
                .ok_or_else(|| malformed("codec configuration box is missing"))?
                .whole
                .to_vec()
        }
    };
    let mut alac = crate::AlacConfig::from_mp4_box(&config)?;
    let mut config = config;
    // Apple's muxers carry a multichannel stream's layout as a `chan` box
    // beside the `alac` box rather than inside its cookie; keep it with the
    // cookie, where Matroska and the CAF format carry it, when it agrees.
    if alac.channel_layout_tag.is_none()
        && let Some(chan) = nested.iter().find(|child| &child.kind == b"chan")
    {
        let mut cookie = alac.magic_cookie().to_vec();
        cookie.extend_from_slice(chan.whole);
        if let Ok(with_layout) = crate::AlacConfig::from_magic_cookie(&cookie) {
            config = with_layout.to_mp4_box();
            alac = with_layout;
        }
    }
    if u32::from(alac.channels) > u32::from(options.limits.max_audio_channels)
        || alac.sample_rate > options.limits.max_sample_rate
    {
        return Err(limit(
            "ALAC channels or sample rate exceed the configured limits",
        ));
    }
    track.channels = Some(u16::from(alac.channels));
    track.sample_rate = Some(alac.sample_rate);
    track.decoder_config = config;
    track.codec = Some(Codec::Alac);
    Ok(())
}

fn parse_stsd(
    payload: &[u8],
    track: &mut TrackBuilder,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<()> {
    if track.ignored {
        return Ok(());
    }
    let (_, body) = full(payload)?;
    let entries = count(body, 0, 16, "sample description")?;
    if entries != 1 {
        return Err(unsupported(
            "exactly one MP4 sample description is supported",
        ));
    }
    let entry = one_child(&body[4..], 6, budget, options)?;
    if crate::pcm::is_quicktime_pcm(&entry.kind) || matches!(&entry.kind, b"ipcm" | b"fpcm") {
        return parse_pcm_entry(&entry, track, budget, options);
    }
    let (codec, prefix, kind) = match &entry.kind {
        // The Dolby Vision entries (`dva1`, `dvav`, `dvh1`, `dvhe`, `dav1`)
        // carry their base layer's configuration box, as the plain entries
        // do, plus a Dolby Vision one.
        b"avc1" | b"avc3" | b"dva1" | b"dvav" => (Codec::H264, 78, TrackKind::Video),
        b"hvc1" | b"hev1" | b"dvh1" | b"dvhe" => (Codec::Hevc, 78, TrackKind::Video),
        b"av01" | b"dav1" => (Codec::Av1, 78, TrackKind::Video),
        b"vp09" => (Codec::Vp9, 78, TrackKind::Video),
        b"mp4a" => (Codec::Aac, 28, TrackKind::Audio),
        b"Opus" => (Codec::Opus, 28, TrackKind::Audio),
        b"fLaC" => (Codec::Flac, 28, TrackKind::Audio),
        b"alac" => (Codec::Alac, 28, TrackKind::Audio),
        // An MP3 sample entry has no configuration box: every frame header
        // describes itself.
        b".mp3" => (Codec::Mp3, 28, TrackKind::Audio),
        b"ac-3" => (Codec::Ac3, 28, TrackKind::Audio),
        b"ec-3" => (Codec::Eac3, 28, TrackKind::Audio),
        _ => return Err(unsupported("unsupported MP4 sample entry")),
    };
    if let Some(handler) = track.kind
        && handler != kind
    {
        return Err(malformed("sample entry and track handler disagree"));
    }
    if kind == TrackKind::Video {
        let width = u32::from(be_u16(entry.payload, 24)?);
        let height = u32::from(be_u16(entry.payload, 26)?);
        track.dimensions = Some(VideoDimensions::new(width, height, &options.limits)?);
    } else {
        track.channels = Some(be_u16(entry.payload, 16)?);
        let fixed_rate = be_u32(entry.payload, 24)?;
        if fixed_rate & 0xffff != 0 {
            return Err(unsupported("fractional audio sample rates are unsupported"));
        }
        track.sample_rate = Some(fixed_rate >> 16);
    }
    if codec == Codec::Mp3 {
        track.decoder_config = Vec::new();
        track.codec = Some(codec);
        return Ok(());
    }
    if codec == Codec::Alac {
        return parse_alac_entry(entry.payload, track, budget, options);
    }
    let config_kind = match codec {
        Codec::H264 => b"avcC",
        Codec::Hevc => b"hvcC",
        Codec::Av1 => b"av1C",
        Codec::Vp9 => b"vpcC",
        Codec::Aac => b"esds",
        Codec::Opus => b"dOps",
        Codec::Flac => b"dfLa",
        Codec::Ac3 => b"dac3",
        Codec::Eac3 => b"dec3",
        Codec::UncompressedVideo | Codec::Vp8 => {
            return Err(unsupported(
                "uncompressed MP4 sample entries are not supported",
            ));
        }
        Codec::Vorbis => return Err(unsupported("Vorbis has no MP4 sample entry")),
        _ => return Err(unsupported("unsupported MP4 sample entry codec")),
    };
    let nested = children(&entry.payload[prefix..], 7, budget, options)?;
    if kind == TrackKind::Video
        && let Some((color, range)) = nested
            .iter()
            .filter(|child| &child.kind == b"colr")
            .find_map(|child| crate::colr::parse_colr(child.payload))
    {
        track.color_description = Some(color);
        track.color_range = range;
    }
    track.dolby_vision = dolby_vision_config(&nested);
    let config = nested
        .into_iter()
        .find(|child| &child.kind == config_kind)
        .ok_or_else(|| malformed("codec configuration box is missing"))?;
    track.decoder_config = config.whole.to_vec();
    // An `mp4a` entry carries any MPEG-4 Systems audio stream, so its `esds`
    // object type, not the entry, says which codec it is.
    let codec = if codec == Codec::Aac {
        esds_audio_codec(&track.decoder_config)?
    } else {
        codec
    };
    track.codec = Some(codec);
    // A sample entry rate of 0 means the rate is above what its 16.16 field
    // holds (88.2 or 96 kHz), so report the AudioSpecificConfig's instead.
    if codec == Codec::Aac
        && track.sample_rate == Some(0)
        && let Some(channels) = track.channels
        && let Ok(aac) = parse_aac_config(&track.decoder_config, 0, channels)
    {
        track.sample_rate = Some(aac.sample_rate);
    }
    // FLAC's `STREAMINFO` is authoritative for its format, and the only
    // record of a rate above what the sample entry's 16.16 field holds.
    if codec == Codec::Flac {
        let flac = crate::FlacConfig::from_dfla(&track.decoder_config)?;
        if track.channels != Some(u16::from(flac.channels)) {
            return Err(malformed(
                "FLAC sample entry channel count disagrees with its STREAMINFO",
            ));
        }
        track.sample_rate = Some(flac.sample_rate);
    }
    // A `dac3` or `dec3` box describes the stream; the sample entry's
    // channel count is fixed at 2 whatever the stream carries.
    if matches!(codec, Codec::Ac3 | Codec::Eac3)
        && let Some((channels, sample_rate)) =
            crate::ac3::config_format(codec, &track.decoder_config)?
    {
        track.channels = Some(channels);
        track.sample_rate = Some(sample_rate);
    }
    Ok(())
}

/// The Dolby Vision configuration a video sample entry's `dvcC`, `dvvC` or
/// `dvwC` box declares. A record too short to read is ignored, so the track
/// still plays as its base layer.
fn dolby_vision_config(nested: &[Child<'_>]) -> Option<crate::DolbyVisionConfig> {
    nested
        .iter()
        .filter(|child| crate::dolby_vision::is_config_box(&child.kind))
        .find_map(|child| crate::DolbyVisionConfig::parse(child.payload).ok())
}

/// Reads an ISO/IEC 23003-5 `ipcm` or `fpcm` sample entry, or a QuickTime
/// PCM sound description, as a [`Codec::Pcm`] track.
fn parse_pcm_entry(
    entry: &Child<'_>,
    track: &mut TrackBuilder,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<()> {
    if track.kind.is_some_and(|kind| kind != TrackKind::Audio) {
        return Err(malformed("sample entry and track handler disagree"));
    }
    let payload = entry.payload;
    let version = be_u16(payload, 8)?;
    let channels = be_u16(payload, 16)?;
    let sample_size = be_u16(payload, 18)?;
    let fixed_rate = be_u32(payload, 24)?;
    let iso = matches!(&entry.kind, b"ipcm" | b"fpcm");
    // A QuickTime sound description's version says how many fields follow
    // the common ones; an ISO entry's version adds none.
    let (extension, v2) = match (iso, version) {
        (true, _) | (false, 0) => (28, None),
        (false, 1) => (44, None),
        (false, 2) => (
            64,
            Some((
                f64::from_bits(be_u64(payload, 32)?),
                be_u32(payload, 40)?,
                be_u32(payload, 48)?,
                be_u32(payload, 52)?,
            )),
        ),
        _ => {
            return Err(unsupported(
                "unsupported QuickTime sound description version",
            ));
        }
    };
    let mut pcmc = None;
    let mut sampling_rate = None;
    let mut little_endian = None;
    let extensions = payload
        .get(extension..)
        .ok_or_else(|| malformed("PCM sample entry is truncated"))?;
    let nested = children(extensions, 7, budget, options)?;
    for child in &nested {
        match &child.kind {
            b"pcmC" => pcmc = Some(child.payload),
            b"srat" => sampling_rate = Some(be_u32(full(child.payload)?.1, 0)?),
            b"enda" => little_endian = Some(be_u16(child.payload, 0)? != 0),
            b"wave" => {
                for inner in children(child.payload, 8, budget, options)? {
                    if &inner.kind == b"enda" {
                        little_endian = Some(be_u16(inner.payload, 0)? != 0);
                    }
                }
            }
            _ => {}
        }
    }
    let config = if iso {
        let pcmc = pcmc.ok_or_else(|| malformed("PCM sample entry has no pcmC box"))?;
        // An `srat` box gives a rate the 16.16 field cannot hold; failing
        // that, a rate written as 0 is the media timescale's.
        let rate = match (sampling_rate, fixed_rate >> 16) {
            (Some(rate), _) => rate,
            (None, 0) => track
                .timescale
                .ok_or_else(|| malformed("PCM sample entry gives no sample rate"))?,
            (None, rate) => rate,
        };
        PcmConfig::from_pcmc(&entry.kind, pcmc, channels, rate)?
    } else {
        crate::pcm::QuickTimeSound {
            entry: entry.kind,
            channels,
            sample_size,
            sample_rate: fixed_rate >> 16,
            v2,
            little_endian,
        }
        .config()?
    };
    if u32::from(config.channels) > u32::from(options.limits.max_audio_channels)
        || config.sample_rate > options.limits.max_sample_rate
    {
        return Err(limit(
            "PCM channel count or sample rate exceeds the configured limits",
        ));
    }
    track.codec = Some(Codec::Pcm);
    track.channels = Some(config.channels);
    track.sample_rate = Some(config.sample_rate);
    track.decoder_config = config.to_bytes();
    Ok(())
}

/// The samples of a PCM track whose `stsz` gives every sample one fixed
/// size, regrouped into packets: QuickTime and FFmpeg store such a track as
/// one sample per frame, so each chunk's frames become packets of at most
/// [`crate::PCM_PACKET_FRAMES`] frames, timed by the frames' `stts`
/// durations. A fixed size of 1, which old QuickTime files write, also
/// means one frame per sample.
fn pcm_packets(
    b: &TrackBuilder,
    fixed: u32,
    count: u32,
    options: &Mp4DemuxerOptions,
) -> Result<Vec<TrackSample>> {
    let config = PcmConfig::from_bytes(&b.decoder_config)?;
    let frame_bytes = config.bytes_per_frame() as u64;
    if u64::from(fixed) != frame_bytes && fixed != 1 {
        return Err(malformed(
            "a PCM track's fixed sample size disagrees with its frame size",
        ));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    validate_stsc(&b.stsc, &b.chunks)?;
    let mut durations = b
        .stts
        .iter()
        .flat_map(|&(n, duration)| std::iter::repeat_n(duration, n as usize));
    let mut remaining = u64::from(count);
    let mut samples = Vec::new();
    let mut dts = 0_u64;
    for (index, &chunk_offset) in b.chunks.iter().enumerate() {
        if remaining == 0 {
            return Err(malformed("chunks contain more samples than stsz"));
        }
        let frames = u64::from(stsc_entry(&b.stsc, index)?.1).min(remaining);
        remaining -= frames;
        let mut offset = chunk_offset;
        let mut left = frames;
        while left > 0 {
            let packet = left.min(u64::from(crate::PCM_PACKET_FRAMES));
            left -= packet;
            let mut duration = 0_u64;
            for _ in 0..packet {
                let frame = durations
                    .next()
                    .ok_or_else(|| malformed("decode timing count does not match samples"))?;
                if frame == 0 {
                    return Err(malformed("sample duration is zero"));
                }
                duration += u64::from(frame);
            }
            if samples.len() >= options.max_samples_per_track as usize {
                return Err(limit("sample count limit exceeded"));
            }
            let size = packet * frame_bytes;
            samples.push(TrackSample {
                offset,
                size: u32::try_from(size).map_err(|_| limit("PCM packet size overflow"))?,
                dts,
                pts: i64::try_from(dts).map_err(|_| limit("decode timestamp exceeds i64"))?,
                duration: u32::try_from(duration)
                    .map_err(|_| limit("PCM packet duration overflow"))?,
                dependency: SampleDependency::INDEPENDENT,
                is_sync: true,
            });
            offset = offset
                .checked_add(size)
                .ok_or_else(|| malformed("sample offset overflow"))?;
            dts = dts
                .checked_add(duration)
                .ok_or_else(|| limit("decode timestamp overflow"))?;
        }
    }
    if remaining != 0 {
        return Err(malformed("chunks contain fewer samples than stsz"));
    }
    if durations.next().is_some() {
        return Err(malformed("decode timing count does not match samples"));
    }
    Ok(samples)
}

fn parse_u32_pairs(
    payload: &[u8],
    options: &Mp4DemuxerOptions,
    label: &str,
) -> Result<Vec<(u32, u32)>> {
    let (_, body) = full(payload)?;
    let count = count(body, 0, options.max_samples_per_track, label)?;
    ensure_allocation(count, std::mem::size_of::<(u32, u32)>(), options, label)?;
    require(body, 4, checked_product(count, 8, label)?)?;
    (0..count)
        .map(|i| Ok((be_u32(body, 4 + i * 8)?, be_u32(body, 8 + i * 8)?)))
        .collect()
}

fn parse_ctts(payload: &[u8], options: &Mp4DemuxerOptions) -> Result<Vec<(u32, i64)>> {
    let (version, body) = full(payload)?;
    let count = count(body, 0, options.max_samples_per_track, "ctts")?;
    ensure_allocation(count, std::mem::size_of::<(u32, i64)>(), options, "ctts")?;
    require(body, 4, checked_product(count, 8, "ctts")?)?;
    (0..count)
        .map(|i| {
            let raw = be_u32(body, 8 + i * 8)?;
            Ok((
                be_u32(body, 4 + i * 8)?,
                if version == 0 {
                    i64::from(raw)
                } else if version == 1 {
                    i64::from(raw as i32)
                } else {
                    return Err(malformed("unsupported ctts version"));
                },
            ))
        })
        .collect()
}

fn parse_u32_triples(payload: &[u8], options: &Mp4DemuxerOptions) -> Result<Vec<(u32, u32, u32)>> {
    let (_, body) = full(payload)?;
    let count = count(body, 0, options.max_samples_per_track, "stsc")?;
    ensure_allocation(
        count,
        std::mem::size_of::<(u32, u32, u32)>(),
        options,
        "stsc",
    )?;
    require(body, 4, checked_product(count, 12, "stsc")?)?;
    (0..count)
        .map(|i| {
            Ok((
                be_u32(body, 4 + i * 12)?,
                be_u32(body, 8 + i * 12)?,
                be_u32(body, 12 + i * 12)?,
            ))
        })
        .collect()
}

/// The sizes an `stsz` box lists, or its fixed size and sample count, which
/// [`finalize_track`] expands for every track but PCM.
fn parse_stsz(
    payload: &[u8],
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<std::result::Result<Vec<u32>, (u32, u32)>> {
    let (_, body) = full(payload)?;
    let fixed = be_u32(body, 0)?;
    if fixed != 0 {
        let count = be_u32(body, 4)?;
        // A fixed size costs no bytes per sample, so the samples it declares
        // must fit in the source before `finalize_track` expands them.
        if u64::from(fixed) * u64::from(count) > budget.source_len {
            return Err(limit("fixed-size samples exceed the source length"));
        }
        budget.samples_declared(count as usize)?;
        return Ok(Err((fixed, count)));
    }
    let count = count(body, 4, options.max_samples_per_track, "sample")?;
    budget.samples_declared(count)?;
    ensure_allocation(count, std::mem::size_of::<u32>(), options, "sample sizes")?;
    Ok(Ok({
        require(body, 8, checked_product(count, 4, "sample sizes")?)?;
        (0..count)
            .map(|i| be_u32(body, 8 + i * 4))
            .collect::<Result<Vec<_>>>()?
    }))
}

fn parse_stz2(
    payload: &[u8],
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<Vec<u32>> {
    let (_, body) = full(payload)?;
    let field_size = slice(body, 3, 1)?[0];
    let count = count(body, 4, options.max_samples_per_track, "sample")?;
    budget.samples_declared(count)?;
    ensure_allocation(count, std::mem::size_of::<u32>(), options, "sample sizes")?;
    let encoded_bytes = match field_size {
        4 => count.div_ceil(2),
        8 => count,
        16 => checked_product(count, 2, "compact sample sizes")?,
        _ => return Err(malformed("unsupported compact sample size width")),
    };
    let encoded = slice(body, 8, encoded_bytes)?;
    let mut sizes = Vec::with_capacity(count);
    for index in 0..count {
        sizes.push(match field_size {
            4 => {
                let byte = encoded[index / 2];
                u32::from(if index % 2 == 0 {
                    byte >> 4
                } else {
                    byte & 0x0f
                })
            }
            8 => u32::from(encoded[index]),
            16 => u32::from(u16::from_be_bytes(
                encoded[index * 2..index * 2 + 2]
                    .try_into()
                    .expect("validated compact sample size"),
            )),
            _ => unreachable!("validated compact sample size width"),
        });
    }
    Ok(sizes)
}

fn parse_offsets(payload: &[u8], options: &Mp4DemuxerOptions, wide: bool) -> Result<Vec<u64>> {
    let (_, body) = full(payload)?;
    let count = count(body, 0, options.max_samples_per_track, "chunk")?;
    ensure_allocation(count, std::mem::size_of::<u64>(), options, "chunk offsets")?;
    let width = if wide { 8 } else { 4 };
    require(body, 4, checked_product(count, width, "chunk offsets")?)?;
    (0..count)
        .map(|i| {
            if wide {
                be_u64(body, 4 + i * 8)
            } else {
                be_u32(body, 4 + i * 4).map(u64::from)
            }
        })
        .collect()
}

fn parse_sync(payload: &[u8], options: &Mp4DemuxerOptions) -> Result<BTreeSet<u32>> {
    let (_, body) = full(payload)?;
    let count = count(body, 0, options.max_samples_per_track, "sync sample")?;
    ensure_allocation(count, std::mem::size_of::<u32>(), options, "sync samples")?;
    require(body, 4, checked_product(count, 4, "sync samples")?)?;
    (0..count).map(|i| be_u32(body, 4 + i * 4)).collect()
}

fn parse_sdtp(payload: &[u8], options: &Mp4DemuxerOptions) -> Result<Vec<SampleDependency>> {
    let (_, body) = full(payload)?;
    if body.len() > options.max_samples_per_track as usize {
        return Err(limit("sample dependency count limit exceeded"));
    }
    ensure_allocation(
        body.len(),
        std::mem::size_of::<SampleDependency>(),
        options,
        "sample dependencies",
    )?;
    Ok(body
        .iter()
        .map(|&v| SampleDependency {
            is_leading: v >> 6,
            depends_on: (v >> 4) & 3,
            is_depended_on: (v >> 2) & 3,
            has_redundancy: v & 3,
        })
        .collect())
}

fn finalize_track(mut b: TrackBuilder, options: &Mp4DemuxerOptions) -> Result<Track> {
    let id = b.id.ok_or_else(|| malformed("track ID is missing"))?;
    let kind = b
        .kind
        .ok_or_else(|| malformed("track handler is missing"))?;
    let codec = b
        .codec
        .ok_or_else(|| malformed("sample description is missing"))?;
    let timescale = b
        .timescale
        .ok_or_else(|| malformed("media header is missing"))?;
    if let Some((fixed, count)) = b.fixed_sizes.take() {
        if codec == Codec::Pcm {
            b.samples = pcm_packets(&b, fixed, count, options)?;
        } else {
            if count > options.max_samples_per_track {
                return Err(limit("sample count limit exceeded"));
            }
            ensure_allocation(
                count as usize,
                std::mem::size_of::<u32>(),
                options,
                "sample sizes",
            )?;
            b.sizes = vec![fixed; count as usize];
        }
    }
    if b.sizes.len() > options.max_samples_per_track as usize {
        return Err(limit("sample count limit exceeded"));
    }
    ensure_allocation(
        b.sizes.len(),
        std::mem::size_of::<TrackSample>(),
        options,
        "sample index",
    )?;
    ensure_allocation(
        b.sizes.len(),
        std::mem::size_of::<i64>(),
        options,
        "expanded timing table",
    )?;
    if b.sync.as_ref().is_some_and(|sync| {
        sync.iter()
            .any(|&index| index == 0 || index as usize > b.sizes.len())
    }) {
        return Err(malformed("sync sample index is out of range"));
    }
    if !b.dependencies.is_empty() && b.dependencies.len() != b.sizes.len() {
        return Err(malformed("sample dependency count does not match samples"));
    }
    if !b.sizes.is_empty() {
        let durations = expand_runs(&b.stts, b.sizes.len(), "decode timing")?;
        let offsets = if b.ctts.is_empty() {
            vec![0; b.sizes.len()]
        } else {
            expand_signed_runs(&b.ctts, b.sizes.len(), "composition timing")?
        };
        let sample_offsets = expand_chunks(&b.stsc, &b.chunks, &b.sizes)?;
        let mut dts = 0_u64;
        for i in 0..b.sizes.len() {
            let duration = durations[i];
            if duration == 0 {
                return Err(malformed("sample duration is zero"));
            }
            let pts = i64::try_from(dts)
                .map_err(|_| limit("decode timestamp exceeds i64"))?
                .checked_add(offsets[i])
                .ok_or_else(|| malformed("presentation timestamp overflow"))?;
            let number = u32::try_from(i + 1).map_err(|_| limit("sample index overflow"))?;
            let is_sync = b.sync.as_ref().is_none_or(|s| s.contains(&number));
            let dependency = b.dependencies.get(i).copied().unwrap_or(if is_sync {
                SampleDependency::INDEPENDENT
            } else {
                SampleDependency::DEPENDENT
            });
            b.samples.push(TrackSample {
                offset: sample_offsets[i],
                size: b.sizes[i],
                dts,
                pts,
                duration,
                dependency,
                is_sync,
            });
            dts = dts
                .checked_add(u64::from(duration))
                .ok_or_else(|| limit("decode timestamp overflow"))?;
        }
    }
    Ok(Track {
        id,
        kind,
        codec,
        timescale,
        duration: b.duration,
        dimensions: b.dimensions,
        channels: b.channels,
        sample_rate: b.sample_rate,
        language: b.language,
        decoder_config: b.decoder_config,
        color_description: b.color_description,
        color_range: b.color_range,
        dolby_vision: b.dolby_vision,
        edits: b.edits,
        samples: b.samples,
        presentation_order: Vec::new(),
        vorbis_packet_heads: Vec::new(),
        flac_block_sizes: Vec::new(),
        alac_frame_lengths: Vec::new(),
        mp3_info_frame: None,
        mpeg_audio_layer: None,
        aac_frame_length: None,
        sample_layout: None,
    })
}

fn expand_runs(runs: &[(u32, u32)], expected: usize, label: &str) -> Result<Vec<u32>> {
    let mut out = Vec::with_capacity(expected);
    for &(count, value) in runs {
        let count = usize::try_from(count).map_err(|_| limit(format!("{label} count overflow")))?;
        if out.len().checked_add(count).is_none_or(|n| n > expected) {
            return Err(malformed(format!("{label} count exceeds samples")));
        }
        out.extend(std::iter::repeat_n(value, count));
    }
    if out.len() != expected {
        return Err(malformed(format!("{label} count does not match samples")));
    }
    Ok(out)
}
fn expand_signed_runs(runs: &[(u32, i64)], expected: usize, label: &str) -> Result<Vec<i64>> {
    let mut out = Vec::with_capacity(expected);
    for &(count, value) in runs {
        let count = count as usize;
        if out.len().checked_add(count).is_none_or(|n| n > expected) {
            return Err(malformed(format!("{label} count exceeds samples")));
        }
        out.extend(std::iter::repeat_n(value, count));
    }
    if out.len() != expected {
        return Err(malformed(format!("{label} count does not match samples")));
    }
    Ok(out)
}

fn expand_chunks(stsc: &[(u32, u32, u32)], chunks: &[u64], sizes: &[u32]) -> Result<Vec<u64>> {
    if sizes.is_empty() {
        return Ok(Vec::new());
    }
    validate_stsc(stsc, chunks)?;
    let mut out = Vec::with_capacity(sizes.len());
    let mut sample = 0;
    for (ci, &chunk_offset) in chunks.iter().enumerate() {
        let entry = stsc_entry(stsc, ci)?;
        let mut offset = chunk_offset;
        for _ in 0..entry.1 {
            if sample >= sizes.len() {
                return Err(malformed("chunks contain more samples than stsz"));
            }
            out.push(offset);
            offset = offset
                .checked_add(u64::from(sizes[sample]))
                .ok_or_else(|| malformed("sample offset overflow"))?;
            sample += 1;
        }
    }
    if sample != sizes.len() {
        return Err(malformed("chunks contain fewer samples than stsz"));
    }
    Ok(out)
}

fn validate_stsc(stsc: &[(u32, u32, u32)], chunks: &[u64]) -> Result<()> {
    if stsc.is_empty() || chunks.is_empty() {
        return Err(malformed("sample-to-chunk or chunk offsets are missing"));
    }
    if stsc[0].0 != 1 {
        return Err(malformed("first stsc entry must start at chunk one"));
    }
    if stsc.windows(2).any(|entries| entries[0].0 >= entries[1].0) {
        return Err(malformed("stsc first-chunk values are not increasing"));
    }
    if stsc.iter().any(|entry| entry.1 == 0 || entry.2 != 1) {
        return Err(malformed("invalid or unsupported stsc entry"));
    }
    Ok(())
}

/// The `stsc` entry of the zero-based chunk `index`.
fn stsc_entry(stsc: &[(u32, u32, u32)], index: usize) -> Result<&(u32, u32, u32)> {
    let chunk_number = u32::try_from(index + 1).map_err(|_| limit("chunk index overflow"))?;
    stsc.iter()
        .rev()
        .find(|e| e.0 <= chunk_number)
        .ok_or_else(|| malformed("chunk has no stsc mapping"))
}

#[derive(Clone, Copy, Default)]
struct Trex {
    duration: u32,
    size: u32,
    flags: u32,
}
fn parse_mvex(
    bytes: &[u8],
    trex: &mut BTreeMap<u32, Trex>,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<()> {
    for child in children(bytes, 2, budget, options)? {
        if &child.kind == b"trex" {
            let (_, body) = full(child.payload)?;
            let id = be_u32(body, 0)?;
            trex.insert(
                id,
                Trex {
                    duration: be_u32(body, 8)?,
                    size: be_u32(body, 12)?,
                    flags: be_u32(body, 16)?,
                },
            );
        }
    }
    Ok(())
}

struct Fragment {
    moof_start: u64,
    trafs: Vec<Traf>,
}
#[derive(Default)]
struct Traf {
    track_id: u32,
    base: u64,
    decode_time: u64,
    default_duration: u32,
    default_size: u32,
    default_flags: u32,
    runs: Vec<Run>,
}
struct Run {
    data_offset: Option<i32>,
    first_flags: Option<u32>,
    samples: Vec<FragSample>,
}
#[derive(Default)]
struct FragSample {
    duration: Option<u32>,
    size: Option<u32>,
    flags: Option<u32>,
    cto: i64,
}

fn parse_moof(
    bytes: &[u8],
    start: u64,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<Fragment> {
    let mut trafs = Vec::new();
    for child in children(bytes, 1, budget, options)? {
        if &child.kind == b"traf" {
            trafs.push(parse_traf(child.payload, start, budget, options)?);
        }
    }
    Ok(Fragment {
        moof_start: start,
        trafs,
    })
}
fn parse_traf(
    bytes: &[u8],
    moof_start: u64,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<Traf> {
    let mut traf = Traf {
        base: moof_start,
        ..Traf::default()
    };
    let children = children(bytes, 2, budget, options)?;
    for child in &children {
        match &child.kind {
            b"tfhd" => parse_tfhd(child.payload, &mut traf, moof_start)?,
            b"tfdt" => parse_tfdt(child.payload, &mut traf)?,
            _ => {}
        }
    }
    if traf.track_id == 0 {
        return Err(malformed("fragment track ID is missing"));
    }
    // The track is known before any run is read, so each run is charged to
    // it before its samples are allocated.
    for child in &children {
        if &child.kind == b"trun" {
            let run = parse_trun(child.payload, traf.track_id, budget, options)?;
            traf.runs.push(run);
        }
    }
    Ok(traf)
}
fn parse_tfhd(payload: &[u8], traf: &mut Traf, moof_start: u64) -> Result<()> {
    let (_, flags, body) = full_flags(payload)?;
    let mut at = 0;
    traf.track_id = be_u32(body, at)?;
    at += 4;
    if flags & 1 != 0 {
        traf.base = be_u64(body, at)?;
        at += 8;
    } else if flags & 0x020000 != 0 {
        traf.base = moof_start;
    }
    if flags & 2 != 0 {
        at += 4;
    }
    if flags & 8 != 0 {
        traf.default_duration = be_u32(body, at)?;
        at += 4;
    }
    if flags & 0x10 != 0 {
        traf.default_size = be_u32(body, at)?;
        at += 4;
    }
    if flags & 0x20 != 0 {
        traf.default_flags = be_u32(body, at)?;
    }
    Ok(())
}
fn parse_tfdt(payload: &[u8], traf: &mut Traf) -> Result<()> {
    let (version, body) = full(payload)?;
    traf.decode_time = if version == 1 {
        be_u64(body, 0)?
    } else if version == 0 {
        u64::from(be_u32(body, 0)?)
    } else {
        return Err(malformed("unsupported tfdt version"));
    };
    Ok(())
}
fn parse_trun(
    payload: &[u8],
    track_id: u32,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<Run> {
    let (version, flags, body) = full_flags(payload)?;
    let count = count(body, 0, options.max_samples_per_track, "fragment sample")?;
    budget.fragment_samples_declared(track_id, count)?;
    ensure_allocation(
        count,
        std::mem::size_of::<FragSample>(),
        options,
        "fragment samples",
    )?;
    let mut at = 4;
    let data_offset = if flags & 1 != 0 {
        let v = be_i32(body, at)?;
        at += 4;
        Some(v)
    } else {
        None
    };
    let first_flags = if flags & 4 != 0 {
        let v = be_u32(body, at)?;
        at += 4;
        Some(v)
    } else {
        None
    };
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        let mut s = FragSample::default();
        if flags & 0x100 != 0 {
            s.duration = Some(be_u32(body, at)?);
            at += 4;
        }
        if flags & 0x200 != 0 {
            s.size = Some(be_u32(body, at)?);
            at += 4;
        }
        if flags & 0x400 != 0 {
            s.flags = Some(be_u32(body, at)?);
            at += 4;
        }
        if flags & 0x800 != 0 {
            let raw = be_u32(body, at)?;
            at += 4;
            s.cto = if version == 0 {
                i64::from(raw)
            } else if version == 1 {
                i64::from(raw as i32)
            } else {
                return Err(malformed("unsupported trun version"));
            };
        }
        samples.push(s);
    }
    Ok(Run {
        data_offset,
        first_flags,
        samples,
    })
}

fn append_fragments(
    movie: &mut Mp4Demuxer,
    fragments: Vec<Fragment>,
    trex: &BTreeMap<u32, Trex>,
    options: &Mp4DemuxerOptions,
) -> Result<()> {
    for fragment in fragments {
        for traf in fragment.trafs {
            let track = movie
                .tracks
                .iter_mut()
                .find(|t| t.id == traf.track_id)
                .ok_or_else(|| malformed("fragment references an unknown track"))?;
            let defaults = trex.get(&traf.track_id).copied().unwrap_or_default();
            let mut dts = traf.decode_time;
            let mut next_data = None;
            for run in traf.runs {
                let mut offset = if let Some(relative) = run.data_offset {
                    add_signed(traf.base, relative)?
                } else {
                    next_data.unwrap_or(fragment.moof_start)
                };
                for (i, s) in run.samples.into_iter().enumerate() {
                    if track.samples.len() >= options.max_samples_per_track as usize {
                        return Err(limit("fragment sample count limit exceeded"));
                    }
                    ensure_allocation(
                        track.samples.len() + 1,
                        std::mem::size_of::<TrackSample>(),
                        options,
                        "sample index",
                    )?;
                    let duration = s
                        .duration
                        .or(nonzero(traf.default_duration))
                        .or(nonzero(defaults.duration))
                        .ok_or_else(|| malformed("fragment sample duration is missing"))?;
                    let size = s
                        .size
                        .or(nonzero(traf.default_size))
                        .or(nonzero(defaults.size))
                        .ok_or_else(|| malformed("fragment sample size is missing"))?;
                    let flags = s
                        .flags
                        .or(if i == 0 { run.first_flags } else { None })
                        .unwrap_or(if traf.default_flags != 0 {
                            traf.default_flags
                        } else {
                            defaults.flags
                        });
                    let is_sync = flags & 0x0001_0000 == 0;
                    let dependency = dependency_from_flags(flags, is_sync);
                    let pts = i64::try_from(dts)
                        .map_err(|_| limit("fragment DTS exceeds i64"))?
                        .checked_add(s.cto)
                        .ok_or_else(|| malformed("fragment PTS overflow"))?;
                    track.samples.push(TrackSample {
                        offset,
                        size,
                        dts,
                        pts,
                        duration,
                        dependency,
                        is_sync,
                    });
                    offset = offset
                        .checked_add(u64::from(size))
                        .ok_or_else(|| malformed("fragment data offset overflow"))?;
                    dts = dts
                        .checked_add(u64::from(duration))
                        .ok_or_else(|| malformed("fragment DTS overflow"))?;
                }
                next_data = Some(offset);
            }
        }
    }
    Ok(())
}
fn dependency_from_flags(flags: u32, is_sync: bool) -> SampleDependency {
    let value = ((flags >> 20) & 0xff) as u8;
    let parsed = SampleDependency {
        is_leading: value >> 6,
        depends_on: (value >> 4) & 3,
        is_depended_on: (value >> 2) & 3,
        has_redundancy: value & 3,
    };
    if value == 0 {
        if is_sync {
            SampleDependency::INDEPENDENT
        } else {
            SampleDependency::DEPENDENT
        }
    } else {
        parsed
    }
}
fn nonzero(v: u32) -> Option<u32> {
    (v != 0).then_some(v)
}
fn add_signed(base: u64, delta: i32) -> Result<u64> {
    if delta >= 0 {
        base.checked_add(delta as u64)
    } else {
        base.checked_sub(u64::from(delta.unsigned_abs()))
    }
    .ok_or_else(|| malformed("fragment data offset overflow"))
}

fn validate_samples(track: &Track, source_len: u64, media_ranges: &[(u64, u64)]) -> Result<()> {
    for sample in &track.samples {
        if sample.size == 0 {
            return Err(malformed("sample size is zero"));
        }
        let end = sample
            .offset
            .checked_add(u64::from(sample.size))
            .ok_or_else(|| malformed("sample byte range overflow"))?;
        if end > source_len {
            return Err(malformed("sample byte range exceeds source"));
        }
        if !media_ranges
            .iter()
            .any(|&(start, range_end)| sample.offset >= start && end <= range_end)
        {
            return Err(malformed("sample byte range is outside media data"));
        }
    }
    Ok(())
}

struct Child<'a> {
    kind: [u8; 4],
    payload: &'a [u8],
    whole: &'a [u8],
}
fn children<'a>(
    bytes: &'a [u8],
    depth: u8,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<Vec<Child<'a>>> {
    if depth > options.max_box_depth {
        return Err(limit("MP4 box nesting limit exceeded"));
    }
    let mut out = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        budget.box_seen()?;
        if bytes.len() - at < 8 {
            return Err(malformed("truncated child box header"));
        }
        let size32 = be_u32(bytes, at)?;
        let (kind, header, size) = if size32 == 1 {
            (
                slice(bytes, at + 4, 4)?.try_into().expect("fixed"),
                16,
                usize::try_from(be_u64(bytes, at + 8)?)
                    .map_err(|_| limit("extended child box too large"))?,
            )
        } else {
            (
                slice(bytes, at + 4, 4)?.try_into().expect("fixed"),
                8,
                if size32 == 0 {
                    bytes.len() - at
                } else {
                    size32 as usize
                },
            )
        };
        if size < header {
            return Err(malformed("child box is smaller than its header"));
        }
        let end = at
            .checked_add(size)
            .ok_or_else(|| malformed("child box size overflow"))?;
        if end > bytes.len() {
            return Err(malformed("child box exceeds its parent"));
        }
        ensure_allocation(
            out.len() + 1,
            std::mem::size_of::<Child<'_>>(),
            options,
            "child boxes",
        )?;
        out.push(Child {
            kind,
            payload: &bytes[at + header..end],
            whole: &bytes[at..end],
        });
        at = end;
    }
    Ok(out)
}
fn one_child<'a>(
    bytes: &'a [u8],
    depth: u8,
    budget: &mut Budget,
    options: &Mp4DemuxerOptions,
) -> Result<Child<'a>> {
    let mut values = children(bytes, depth, budget, options)?;
    if values.len() != 1 {
        return Err(malformed("sample description entry count is inconsistent"));
    }
    Ok(values.remove(0))
}
fn full(payload: &[u8]) -> Result<(u8, &[u8])> {
    let (version, _, body) = full_flags(payload)?;
    Ok((version, body))
}
fn full_flags(payload: &[u8]) -> Result<(u8, u32, &[u8])> {
    require(payload, 0, 4)?;
    Ok((
        payload[0],
        u32::from_be_bytes([0, payload[1], payload[2], payload[3]]),
        &payload[4..],
    ))
}
fn count(bytes: &[u8], at: usize, max: u32, label: &str) -> Result<usize> {
    let value = be_u32(bytes, at)?;
    if value > max {
        return Err(limit(format!("{label} count limit exceeded")));
    }
    Ok(value as usize)
}
fn checked_product(count: usize, width: usize, label: &str) -> Result<usize> {
    count
        .checked_mul(width)
        .ok_or_else(|| malformed(format!("{label} byte count overflow")))
}
fn ensure_allocation(
    count: usize,
    element_size: usize,
    options: &Mp4DemuxerOptions,
    label: &str,
) -> Result<()> {
    let bytes = checked_product(count, element_size, label)?;
    if bytes as u128 > u128::from(options.limits.max_allocation_bytes) {
        return Err(limit(format!("{label} allocation limit exceeded")));
    }
    Ok(())
}
fn require(bytes: &[u8], at: usize, len: usize) -> Result<()> {
    let end = at
        .checked_add(len)
        .ok_or_else(|| malformed("box field offset overflow"))?;
    if end > bytes.len() {
        return Err(malformed("truncated MP4 box fields"));
    }
    Ok(())
}
fn slice(bytes: &[u8], at: usize, len: usize) -> Result<&[u8]> {
    require(bytes, at, len)?;
    Ok(&bytes[at..at + len])
}

pub(crate) fn parse_aac_config(
    esds: &[u8],
    entry_rate: u32,
    entry_channels: u16,
) -> Result<AacTrackConfig> {
    if esds.len() < 13 || &esds[4..8] != b"esds" {
        return Err(malformed("AAC decoder configuration is not an esds box"));
    }
    let payload = &esds[12..];
    let mut unsupported_type = None;
    for at in 0..payload.len() {
        if payload[at] != 0x05 {
            continue;
        }
        let Ok((length, header)) = descriptor_length(&payload[at + 1..]) else {
            continue;
        };
        let start = at + 1 + header;
        let Some(end) = start.checked_add(length) else {
            continue;
        };
        if end > payload.len() || length < 2 {
            continue;
        }
        let asc = &payload[start..end];
        let Ok(parsed) = AudioSpecificConfig::parse(asc) else {
            continue;
        };
        if !parsed.is_aac_lc_core() {
            unsupported_type = Some(parsed.core_object_type);
            continue;
        }
        return parsed.resolve(asc, entry_rate, entry_channels);
    }
    if let Some(object_type) = unsupported_type {
        Err(unsupported(format!(
            "AAC audio object type {object_type} is unsupported; AAC-LC, HE-AAC (SBR) or \
             HE-AAC v2 (SBR and PS) is required"
        )))
    } else {
        Err(malformed(
            "AAC esds does not contain a valid DecoderSpecificInfo descriptor",
        ))
    }
}

/// The codec an `mp4a` sample entry's `esds` box declares through its
/// `DecoderConfigDescriptor`'s objectTypeIndication (ISO/IEC 14496-1 7.2.6.6):
/// AAC for MPEG-4 audio (`0x40`) and the MPEG-2 AAC profiles (`0x66` to
/// `0x68`), [`Codec::Mp3`] for MPEG-1 (`0x6B`) and MPEG-2 (`0x69`) audio, and
/// [`Codec::Ac3`] (`0xA5`) and [`Codec::Eac3`] (`0xA6`).
/// An `esds` whose descriptors cannot be walked to an objectTypeIndication is
/// read as AAC, as every `esds` was before other object types were known, so
/// [`parse_aac_config`] still reports what is wrong with it.
fn esds_audio_codec(esds: &[u8]) -> Result<Codec> {
    match esds_object_type(esds) {
        None | Some(0x40 | 0x66..=0x68) => Ok(Codec::Aac),
        Some(0x69 | 0x6b) => Ok(Codec::Mp3),
        Some(0xa5) => Ok(Codec::Ac3),
        Some(0xa6) => Ok(Codec::Eac3),
        Some(object_type) => Err(unsupported(format!(
            "MP4 audio object type 0x{object_type:02X} is unsupported; AAC (0x40, 0x66-0x68), \
             MPEG audio (0x69, 0x6B), AC-3 (0xA5) or E-AC-3 (0xA6) is required"
        ))),
    }
}

/// The objectTypeIndication of the `DecoderConfigDescriptor` in the
/// `ES_Descriptor` an `esds` box holds, or `None` when the box is not shaped
/// that way.
fn esds_object_type(esds: &[u8]) -> Option<u8> {
    let payload = esds.get(12..).filter(|_| esds.get(4..8) == Some(b"esds"))?;
    let (length, header) = descriptor_length(payload.get(1..)?).ok()?;
    if payload[0] != 0x03 {
        return None;
    }
    let start = 1 + header;
    let es = payload.get(start..start.checked_add(length)?)?;
    let flags = *es.get(2)?;
    let mut at = 3;
    if flags & 0x80 != 0 {
        at += 2; // dependsOn_ES_ID
    }
    if flags & 0x40 != 0 {
        at += 1 + usize::from(*es.get(at)?); // URLlength and URLstring
    }
    if flags & 0x20 != 0 {
        at += 2; // OCR_ES_Id
    }
    if *es.get(at)? != 0x04 {
        return None;
    }
    let (length, header) = descriptor_length(es.get(at + 1..)?).ok()?;
    if length == 0 {
        return None;
    }
    es.get(at + 1 + header).copied()
}

fn descriptor_length(bytes: &[u8]) -> Result<(usize, usize)> {
    let mut length = 0_usize;
    for (index, &byte) in bytes.iter().take(4).enumerate() {
        length = length
            .checked_shl(7)
            .and_then(|value| value.checked_add(usize::from(byte & 0x7f)))
            .ok_or_else(|| malformed("AAC descriptor length overflow"))?;
        if byte & 0x80 == 0 {
            return Ok((length, index + 1));
        }
    }
    Err(malformed("AAC descriptor has an invalid length"))
}

fn be_u16(b: &[u8], a: usize) -> Result<u16> {
    Ok(u16::from_be_bytes(
        slice(b, a, 2)?.try_into().expect("fixed"),
    ))
}
fn be_i16(b: &[u8], a: usize) -> Result<i16> {
    Ok(i16::from_be_bytes(
        slice(b, a, 2)?.try_into().expect("fixed"),
    ))
}
fn be_u32(b: &[u8], a: usize) -> Result<u32> {
    Ok(u32::from_be_bytes(
        slice(b, a, 4)?.try_into().expect("fixed"),
    ))
}
fn be_i32(b: &[u8], a: usize) -> Result<i32> {
    Ok(i32::from_be_bytes(
        slice(b, a, 4)?.try_into().expect("fixed"),
    ))
}
fn be_u64(b: &[u8], a: usize) -> Result<u64> {
    Ok(u64::from_be_bytes(
        slice(b, a, 8)?.try_into().expect("fixed"),
    ))
}
fn be_i64(b: &[u8], a: usize) -> Result<i64> {
    Ok(i64::from_be_bytes(
        slice(b, a, 8)?.try_into().expect("fixed"),
    ))
}
fn validate_options(o: &Mp4DemuxerOptions) -> Result<()> {
    if o.max_box_bytes < 8
        || o.max_boxes == 0
        || o.max_box_depth == 0
        || o.max_samples_per_track == 0
    {
        return Err(invalid("MP4 parser limits must be nonzero"));
    }
    Ok(())
}
fn invalid(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, m)
}
fn malformed(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, m)
}
fn limit(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, m)
}
fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::AudioPacketProvider;
    use crate::codec::SampleProvider;
    use crate::io::{CachingByteSource, IoFuture, MemorySource};
    use crate::opus::{OPUS_SAMPLE_RATE, OpusHead};
    use crate::track::{TrackAudioPacketProvider, TrackSampleProvider};
    use std::cell::Cell;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let mut future = std::pin::pin!(future);
        let waker = Waker::noop();
        let mut context = Context::from_waker(waker);
        loop {
            match Pin::new(&mut future).poll(&mut context) {
                Poll::Ready(value) => return value,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    fn boxed(kind: &[u8; 4], payload: impl AsRef<[u8]>) -> Vec<u8> {
        let payload = payload.as_ref();
        let mut bytes = u32::try_from(payload.len() + 8)
            .unwrap()
            .to_be_bytes()
            .to_vec();
        bytes.extend_from_slice(kind);
        bytes.extend_from_slice(payload);
        bytes
    }

    fn full_box(kind: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
        let mut payload = vec![version];
        payload.extend_from_slice(&flags.to_be_bytes()[1..]);
        payload.extend_from_slice(body);
        boxed(kind, payload)
    }

    fn container(kind: &[u8; 4], children: &[Vec<u8>]) -> Vec<u8> {
        boxed(kind, children.concat())
    }

    fn fragmented_fixture() -> Vec<u8> {
        fragmented_fixture_with_stsz(&[0; 8])
    }

    /// A `moof` whose one `traf` holds `runs` runs of `count` samples that
    /// carry no per-sample fields: 12 bytes of `trun` each.
    fn bare_runs_moof(runs: usize, count: u32) -> Vec<u8> {
        let tfhd = full_box(b"tfhd", 0, 0x020000, &1_u32.to_be_bytes());
        let mut children = vec![tfhd];
        children.extend((0..runs).map(|_| full_box(b"trun", 0, 0, &count.to_be_bytes())));
        container(b"moof", &[container(b"traf", &children)])
    }

    fn fragmented_fixture_with_stsz(stsz_body: &[u8]) -> Vec<u8> {
        let mut mvhd = vec![0; 16];
        mvhd[8..12].copy_from_slice(&1_000_u32.to_be_bytes());

        let mut tkhd = vec![0; 80];
        tkhd[8..12].copy_from_slice(&1_u32.to_be_bytes());
        tkhd[72..76].copy_from_slice(&(2_u32 << 16).to_be_bytes());
        tkhd[76..80].copy_from_slice(&(2_u32 << 16).to_be_bytes());

        let mut mdhd = vec![0; 20];
        mdhd[8..12].copy_from_slice(&1_000_u32.to_be_bytes());
        let mut hdlr = vec![0; 8];
        hdlr[4..8].copy_from_slice(b"vide");

        let mut sample_entry = vec![0; 78];
        sample_entry[6..8].copy_from_slice(&1_u16.to_be_bytes());
        sample_entry[24..26].copy_from_slice(&2_u16.to_be_bytes());
        sample_entry[26..28].copy_from_slice(&2_u16.to_be_bytes());
        sample_entry.extend_from_slice(&boxed(b"av1C", [0x81, 0, 0, 0]));
        let sample_entry = boxed(b"av01", sample_entry);
        let mut stsd_body = 1_u32.to_be_bytes().to_vec();
        stsd_body.extend_from_slice(&sample_entry);
        let stbl = container(
            b"stbl",
            &[
                full_box(b"stsd", 0, 0, &stsd_body),
                full_box(b"stts", 0, 0, &0_u32.to_be_bytes()),
                full_box(b"stsc", 0, 0, &0_u32.to_be_bytes()),
                full_box(b"stsz", 0, 0, stsz_body),
                full_box(b"stco", 0, 0, &0_u32.to_be_bytes()),
            ],
        );
        let minf = container(b"minf", &[stbl]);
        let mdia = container(
            b"mdia",
            &[
                full_box(b"mdhd", 0, 0, &mdhd),
                full_box(b"hdlr", 0, 0, &hdlr),
                minf,
            ],
        );
        let trak = container(b"trak", &[full_box(b"tkhd", 0, 7, &tkhd), mdia]);

        let mut trex = Vec::new();
        trex.extend_from_slice(&1_u32.to_be_bytes());
        trex.extend_from_slice(&1_u32.to_be_bytes());
        trex.extend_from_slice(&1_000_u32.to_be_bytes());
        trex.extend_from_slice(&4_u32.to_be_bytes());
        trex.extend_from_slice(&0_u32.to_be_bytes());
        let mvex = container(b"mvex", &[full_box(b"trex", 0, 0, &trex)]);
        let moov = container(b"moov", &[full_box(b"mvhd", 0, 0, &mvhd), trak, mvex]);

        let tfhd = full_box(b"tfhd", 0, 0x020000, &1_u32.to_be_bytes());
        let tfdt = full_box(b"tfdt", 1, 0, &0_u64.to_be_bytes());
        let make_moof = |data_offset: i32| {
            let mut trun = 2_u32.to_be_bytes().to_vec();
            trun.extend_from_slice(&data_offset.to_be_bytes());
            trun.extend_from_slice(&1_000_i32.to_be_bytes());
            trun.extend_from_slice(&(-1_000_i32).to_be_bytes());
            let traf = container(
                b"traf",
                &[
                    tfhd.clone(),
                    tfdt.clone(),
                    full_box(b"trun", 1, 0x801, &trun),
                ],
            );
            container(b"moof", &[traf])
        };
        let provisional = make_moof(0);
        let moof = make_moof(i32::try_from(provisional.len() + 8).unwrap());
        let mdat = boxed(b"mdat", b"AAAABBBB");
        [boxed(b"ftyp", b"isom\0\0\0\0isom"), moov, moof, mdat].concat()
    }

    struct PartialSource {
        inner: MemorySource,
        largest_request: Cell<usize>,
    }

    impl ByteSource for PartialSource {
        fn len(&self) -> Option<u64> {
            self.inner.len()
        }

        fn read_at<'a>(&'a self, offset: u64, destination: &'a mut [u8]) -> IoFuture<'a, usize> {
            self.largest_request
                .set(self.largest_request.get().max(destination.len()));
            let limited = destination.len().min(3);
            self.inner.read_at(offset, &mut destination[..limited])
        }
    }

    /// Issue #689: `mdhd` packs a track's ISO 639-2 code five bits a letter,
    /// and anything but three lowercase letters is no code at all.
    #[test]
    fn mdhd_languages_unpack_to_their_codes() {
        assert_eq!(iso_639_language(0x15c7).as_deref(), Some("eng"));
        assert_eq!(iso_639_language(0x55c4).as_deref(), Some("und"));
        assert_eq!(iso_639_language(0x1a41).as_deref(), Some("fra"));
        assert_eq!(iso_639_language(0), None);
        assert_eq!(iso_639_language(0x7fff), None);
    }

    #[test]
    fn fragmented_mp4_expands_decode_and_presentation_indexes_incrementally() {
        block_on(async {
            let source = PartialSource {
                inner: MemorySource::new(fragmented_fixture()),
                largest_request: Cell::new(0),
            };
            assert!(probe_mp4(&source).await.unwrap());
            let movie = Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())
                .await
                .unwrap();
            let track = movie.track(1).unwrap();
            assert_eq!(track.codec, Codec::Av1);
            assert_eq!(track.samples.len(), 2);
            assert_eq!(track.samples[0].dts, 0);
            assert_eq!(track.samples[0].pts, 1_000);
            assert_eq!(track.samples[1].dts, 1_000);
            assert_eq!(track.samples[1].pts, 0);
            assert_eq!(track.presentation_order, vec![1, 0]);
            assert_eq!(track.samples[1].offset, track.samples[0].offset + 4);
            assert_eq!(track.presentation_sample(0), Some(&track.samples[1]));
            let mut encoded = [0; 4];
            track
                .read_sample_into(&source, 1, &mut encoded)
                .await
                .unwrap();
            assert_eq!(&encoded, b"BBBB");
            assert!(source.largest_request.get() < source.inner.as_slice().len());
        });
    }

    #[test]
    fn malformed_sizes_and_limits_fail_without_panicking() {
        block_on(async {
            let valid = fragmented_fixture();
            for length in 0..valid.len() {
                let _result = Mp4Demuxer::open(
                    &MemorySource::new(valid[..length].to_vec()),
                    Mp4DemuxerOptions::default(),
                )
                .await;
            }
            for declared in 0_u32..8 {
                let mut bytes = valid.clone();
                bytes[..4].copy_from_slice(&declared.to_be_bytes());
                let result =
                    Mp4Demuxer::open(&MemorySource::new(bytes), Mp4DemuxerOptions::default()).await;
                assert!(result.is_err(), "top-level size {declared} was accepted");
            }

            let options = Mp4DemuxerOptions {
                max_box_bytes: 32,
                ..Mp4DemuxerOptions::default()
            };
            let error = Mp4Demuxer::open(&MemorySource::new(valid), options)
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ResourceLimit);
        });
    }

    /// Issue #948: runs with no per-sample fields cost a few bytes each but
    /// declare up to `max_samples_per_track` samples, so a file of a few
    /// hundred bytes used to allocate gigabytes before any total was checked.
    #[test]
    fn fragment_runs_cannot_declare_more_samples_than_the_source_holds() {
        block_on(async {
            let mut bytes = fragmented_fixture();
            bytes.extend_from_slice(&bare_runs_moof(16, 10_000_000));
            assert!(bytes.len() < 1_000);
            let error = Mp4Demuxer::open(&MemorySource::new(bytes), Mp4DemuxerOptions::default())
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ResourceLimit);
            assert!(
                error
                    .to_string()
                    .contains("more samples than the source can hold")
            );
        });
    }

    /// Issue #948: the per-track limit holds across runs as each is parsed,
    /// not only once every fragment has been kept.
    #[test]
    fn fragment_runs_are_charged_to_their_track_before_allocation() {
        let options = Mp4DemuxerOptions {
            max_samples_per_track: 5,
            ..Mp4DemuxerOptions::default()
        };
        let mut budget = Budget::new(&options, 1_000);
        let run = full_box(b"trun", 0, 0, &3_u32.to_be_bytes());
        assert_eq!(
            parse_trun(&run[8..], 1, &mut budget, &options)
                .unwrap()
                .samples
                .len(),
            3
        );
        // Another track has its own allowance.
        parse_trun(&run[8..], 2, &mut budget, &options).unwrap();
        let error = match parse_trun(&run[8..], 1, &mut budget, &options) {
            Ok(_) => panic!("a sixth sample for track 1 was accepted"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), ErrorKind::ResourceLimit);
        assert!(
            error
                .to_string()
                .contains("fragment sample count limit exceeded")
        );
    }

    /// Issue #948: a fixed-size `stsz` declares its samples in 12 bytes, so
    /// they must fit in the source before every track's tables are expanded.
    #[test]
    fn fixed_sample_sizes_cannot_exceed_the_source_length() {
        block_on(async {
            let mut stsz = 1_u32.to_be_bytes().to_vec();
            stsz.extend_from_slice(&10_000_000_u32.to_be_bytes());
            let bytes = fragmented_fixture_with_stsz(&stsz);
            let error = Mp4Demuxer::open(&MemorySource::new(bytes), Mp4DemuxerOptions::default())
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ResourceLimit);
            assert!(error.to_string().contains("exceed the source length"));

            // Samples that fit the source pass the budget and are judged by
            // the rest of the sample table as before.
            let mut stsz = 4_u32.to_be_bytes().to_vec();
            stsz.extend_from_slice(&2_u32.to_be_bytes());
            let bytes = fragmented_fixture_with_stsz(&stsz);
            let error = Mp4Demuxer::open(&MemorySource::new(bytes), Mp4DemuxerOptions::default())
                .await
                .unwrap_err();
            assert_ne!(error.kind(), ErrorKind::ResourceLimit);
        });
    }

    #[test]
    fn compact_sample_sizes_expand_at_every_supported_width() {
        let options = Mp4DemuxerOptions::default();
        for (width, count, encoded, expected) in [
            (4_u8, 3_u32, vec![0x12, 0x30], vec![1, 2, 3]),
            (8, 3, vec![1, 2, 255], vec![1, 2, 255]),
            (16, 2, vec![0, 1, 1, 0], vec![1, 256]),
        ] {
            let mut body = vec![0; 4];
            body[3] = width;
            body.extend_from_slice(&count.to_be_bytes());
            body.extend_from_slice(&encoded);
            let mut budget = Budget::new(&options, 1_000);
            assert_eq!(
                parse_stz2(&full_box(b"stz2", 0, 0, &body)[8..], &mut budget, &options).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn to_encoded_video_samples_reads_the_bundled_hevc_sample_in_presentation_order() {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/media/BigBuckBunny.mp4"
        ))
        .expect("bundled sample video is checked into the repository");
        let source = MemorySource::new(bytes);
        let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = demuxer
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Video)
            .expect("sample video has a video track");
        assert_eq!(track.codec, Codec::Hevc);
        assert!(!track.decoder_config.is_empty());

        let samples =
            block_on(track.to_encoded_video_samples(&source, &Limits::default())).unwrap();
        assert_eq!(samples.len(), track.samples.len());
        assert!(
            samples[0].random_access,
            "decode must start at a sync sample"
        );
        let mut seen: Vec<u64> = samples.iter().map(|s| s.presentation_index.0).collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(
            seen.len(),
            samples.len(),
            "presentation indexes must be unique"
        );
        assert!(samples.iter().all(|sample| !sample.data.is_empty()));

        let derived =
            crate::codec_config::derive_codec_string(track.codec, &track.decoder_config).unwrap();
        assert!(derived.codec_string.starts_with("hev1."));
    }

    /// A source that counts every byte actually read from it, so a test can
    /// tell whether building an on-demand provider read any sample data.
    struct CountingSource {
        inner: MemorySource,
        bytes_read: Cell<u64>,
    }

    impl ByteSource for CountingSource {
        fn len(&self) -> Option<u64> {
            self.inner.len()
        }

        fn read_at<'a>(&'a self, offset: u64, destination: &'a mut [u8]) -> IoFuture<'a, usize> {
            Box::pin(async move {
                let read = self.inner.read_at(offset, destination).await?;
                self.bytes_read.set(self.bytes_read.get() + read as u64);
                Ok(read)
            })
        }
    }

    fn bundled_hevc_track_and_bytes() -> (Track, Vec<u8>) {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/media/BigBuckBunny.mp4"
        ))
        .expect("bundled sample video is checked into the repository");
        let source = MemorySource::new(bytes.clone());
        let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = demuxer
            .tracks
            .into_iter()
            .find(|track| track.kind == TrackKind::Video)
            .expect("sample video has a video track");
        (track, bytes)
    }

    /// Requirement 3 of issue #669: building the provider holds only the
    /// track's index, reading no sample data until a specific sample is
    /// asked for.
    #[test]
    fn mp4_sample_provider_reads_no_sample_data_at_construction() {
        let (track, bytes) = bundled_hevc_track_and_bytes();
        let source = CountingSource {
            inner: MemorySource::new(bytes),
            bytes_read: Cell::new(0),
        };
        let provider = TrackSampleProvider::new(track, source).unwrap();
        assert_eq!(
            provider.source().bytes_read.get(),
            0,
            "constructing the provider read sample data"
        );
        assert!(provider.len() > 1);
        // Metadata alone - no data read for it either.
        for position in 0..provider.len() {
            provider.presentation_index(position);
            provider.is_random_access(position);
        }
        assert_eq!(
            provider.source().bytes_read.get(),
            0,
            "reading metadata alone read sample data"
        );
        // Reading one sample's bytes reads only that sample, not the track.
        let one_sample_size = track_sample_size(provider.track(), 0);
        provider.read(0).unwrap();
        assert_eq!(provider.source().bytes_read.get(), one_sample_size);
    }

    fn track_sample_size(track: &Track, decode_index: usize) -> u64 {
        u64::from(track.samples[decode_index].size)
    }

    /// The bundled stereo movie's AAC track and a mono `.m4a` with a real
    /// priming edit, each with the file's bytes.
    fn aac_fixture_tracks_and_bytes() -> Vec<(Track, Vec<u8>)> {
        [
            include_bytes!("../../../examples/media/BigBuckBunny.mp4").as_slice(),
            include_bytes!("../../../tests/fixtures/codec/aac_lc_mono_48k.m4a").as_slice(),
        ]
        .into_iter()
        .map(|bytes| {
            let source = MemorySource::new(bytes.to_vec());
            let demuxer =
                block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
            let track = demuxer
                .tracks
                .into_iter()
                .find(|track| track.kind == TrackKind::Audio)
                .expect("fixture has an audio track");
            assert_eq!(track.codec, Codec::Aac);
            (track, bytes.to_vec())
        })
        .collect()
    }

    /// Issue #671: building the AAC provider, and asking it every packet's
    /// decoded range, reads no packet data.
    #[test]
    fn mp4_audio_packet_provider_reads_no_packet_data_at_construction() {
        for (track, bytes) in aac_fixture_tracks_and_bytes() {
            let source = CountingSource {
                inner: MemorySource::new(bytes),
                bytes_read: Cell::new(0),
            };
            let provider = TrackAudioPacketProvider::new(track, source).unwrap();
            assert!(provider.len() > 1);
            for index in 0..provider.len() {
                provider.decoded_range(index);
            }
            assert_eq!(
                provider.source().bytes_read.get(),
                0,
                "building the provider or reading its index read packet data"
            );
            let one_packet_size = track_sample_size(provider.track(), 0);
            provider.read(0).unwrap();
            assert_eq!(provider.source().bytes_read.get(), one_packet_size);
        }
    }

    /// Issue #671: every packet the on-demand provider reads, and its decoded
    /// range, matches the eager `to_encoded_audio_samples` path exactly.
    #[test]
    fn mp4_audio_packet_provider_matches_the_eager_vec_path_for_aac_fixtures() {
        for (track, bytes) in aac_fixture_tracks_and_bytes() {
            let source = MemorySource::new(bytes.clone());
            let eager =
                block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
            let provider = TrackAudioPacketProvider::new(track, MemorySource::new(bytes)).unwrap();
            assert_eq!(provider.len(), eager.len());
            for (index, expected) in eager.iter().enumerate() {
                assert_eq!(provider.decoded_range(index), expected.decoded_range);
                assert_eq!(provider.read(index).unwrap().as_ref(), expected.data);
            }
            assert!(provider.read(eager.len()).is_err());
        }
    }

    /// An Opus packet's decoded range needs its bytes, so the provider
    /// rejects Opus tracks - and any non-audio track - outright.
    #[test]
    fn mp4_audio_packet_provider_rejects_opus_and_video_tracks() {
        let (aac, bytes) = aac_fixture_tracks_and_bytes().swap_remove(0);
        let track = Track {
            codec: Codec::Opus,
            ..aac
        };
        let error = TrackAudioPacketProvider::new(track, MemorySource::new(bytes))
            .err()
            .expect("an Opus track is rejected");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        let (video, bytes) = bundled_hevc_track_and_bytes();
        let error = TrackAudioPacketProvider::new(video, MemorySource::new(bytes))
            .err()
            .expect("a video track is rejected");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }

    /// The packets of a single-stream Ogg file (RFC 3533).
    fn ogg_packets(bytes: &[u8]) -> Vec<Vec<u8>> {
        let mut packets = Vec::new();
        let mut partial = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            assert_eq!(&bytes[at..at + 4], b"OggS", "an Ogg page at {at}");
            let segments = usize::from(bytes[at + 26]);
            let lacing = &bytes[at + 27..at + 27 + segments];
            let mut body = at + 27 + segments;
            for &length in lacing {
                partial.extend_from_slice(&bytes[body..body + usize::from(length)]);
                body += usize::from(length);
                if length < 255 {
                    packets.push(std::mem::take(&mut partial));
                }
            }
            at = body;
        }
        packets
    }

    /// libvorbis's mono stream, whose transients code short blocks among
    /// the long ones, remuxed into a WebM: its Vorbis track and the file.
    fn vorbis_webm_track_and_bytes() -> (Track, Vec<u8>) {
        let mut packets = ogg_packets(include_bytes!(
            "../../zvidlib-vorbis-decoder/tests/fixtures/vorbis_transient_mono.ogg"
        ));
        let audio = packets.split_off(3);
        let [identification, comment, setup]: [Vec<u8>; 3] = packets.try_into().unwrap();
        let config =
            crate::vorbis::VorbisConfig::from_headers(identification, comment, setup).unwrap();
        let mut muxer = block_on(crate::WebmMuxer::new(
            crate::io::MemorySink::new(),
            vec![crate::mp4::Mp4TrackConfig {
                encoder: crate::codec::EncoderConfig {
                    codec: Codec::Vorbis,
                    timescale: config.sample_rate,
                    decoder_config: config.to_codec_private(),
                },
                format: crate::mp4::Mp4TrackFormat::Audio {
                    channels: u16::from(config.channels),
                },
            }],
            1_000,
        ))
        .unwrap();
        for sample in config.encoded_samples(audio).unwrap() {
            let start = sample.decoded_range.start as i64;
            block_on(muxer.write_sample(
                0,
                crate::codec::EncodedSample {
                    data: sample.data,
                    dts: start,
                    pts: start,
                    duration: sample.decoded_range.len() as u32,
                    is_sync: true,
                    dependency: SampleDependency::INDEPENDENT,
                },
            ))
            .unwrap();
        }
        let bytes = block_on(muxer.finish()).unwrap().into_inner();
        let source = MemorySource::new(bytes.clone());
        let demuxer = block_on(crate::WebmDemuxer::open(
            &source,
            crate::WebmDemuxerOptions::default(),
        ))
        .unwrap();
        (demuxer.tracks[0].clone(), bytes)
    }

    /// Issue #686: the WebM demuxer records every Vorbis packet's first
    /// byte, so both on-demand providers index a Vorbis track - short blocks
    /// and long - with exactly the decoded ranges the eager path gives,
    /// without reading a packet.
    #[test]
    fn vorbis_providers_index_a_webm_track_without_reading_its_packets() {
        let (track, bytes) = vorbis_webm_track_and_bytes();
        assert_eq!(track.codec, Codec::Vorbis);
        assert_eq!(track.vorbis_packet_heads.len(), track.samples.len());
        let eager = block_on(
            track.to_encoded_audio_samples(&MemorySource::new(bytes.clone()), &Limits::default()),
        )
        .unwrap();
        assert!(
            eager
                .windows(2)
                .any(|pair| pair[0].decoded_range.len() != pair[1].decoded_range.len()),
            "the fixture codes blocks of more than one size"
        );

        let counting = || CountingSource {
            inner: MemorySource::new(bytes.clone()),
            bytes_read: Cell::new(0),
        };
        let synchronous = TrackAudioPacketProvider::new(track.clone(), counting()).unwrap();
        let loader = crate::TrackSampleLoader::new(track.clone(), counting(), 1 << 20).unwrap();
        let prefetched = loader.vorbis_packet_provider().unwrap();
        for provider in [
            &synchronous as &dyn AudioPacketProvider,
            &prefetched as &dyn AudioPacketProvider,
        ] {
            assert_eq!(provider.len(), eager.len());
            for (index, expected) in eager.iter().enumerate() {
                assert_eq!(provider.decoded_range(index), expected.decoded_range);
            }
        }
        assert_eq!(synchronous.source().bytes_read.get(), 0);
        assert_eq!(loader.source().bytes_read.get(), 0);

        assert_eq!(synchronous.read(5).unwrap().as_ref(), eager[5].data);
        assert_eq!(
            synchronous.source().bytes_read.get(),
            eager[5].data.len() as u64
        );
        assert_eq!(
            prefetched.read(5).unwrap_err().kind(),
            ErrorKind::WouldBlock
        );
        block_on(loader.load_missing()).unwrap();
        assert_eq!(prefetched.read(5).unwrap().as_ref(), eager[5].data);
    }

    /// A Vorbis track whose packets' first bytes were not recorded - one not
    /// built by the WebM demuxer - cannot be indexed without reading them, so
    /// the providers refuse it rather than read the whole track; and the
    /// loader's Vorbis provider refuses other codecs.
    #[test]
    fn vorbis_providers_refuse_tracks_they_cannot_index() {
        let (track, bytes) = vorbis_webm_track_and_bytes();
        let unrecorded = Track {
            vorbis_packet_heads: Vec::new(),
            flac_block_sizes: Vec::new(),
            alac_frame_lengths: Vec::new(),
            mp3_info_frame: None,
            mpeg_audio_layer: None,
            aac_frame_length: None,
            sample_layout: None,
            ..track
        };
        let error =
            TrackAudioPacketProvider::new(unrecorded.clone(), MemorySource::new(bytes.clone()))
                .err()
                .expect("the track's intervals are unknown");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        let loader =
            crate::TrackSampleLoader::new(unrecorded, MemorySource::new(bytes), 1 << 20).unwrap();
        assert_eq!(
            loader.vorbis_packet_provider().err().unwrap().kind(),
            ErrorKind::Unsupported
        );

        let (aac, bytes) = aac_fixture_tracks_and_bytes().swap_remove(0);
        let loader = crate::TrackSampleLoader::new(aac, MemorySource::new(bytes), 1 << 20).unwrap();
        assert_eq!(
            loader.vorbis_packet_provider().err().unwrap().kind(),
            ErrorKind::Unsupported
        );
    }

    /// Issue #676: a loader builds an AAC track's prefetched provider from
    /// the track's index alone, with exactly the decoded ranges the eager
    /// path and `TrackAudioPacketProvider` give.
    #[test]
    fn a_loader_builds_an_aac_packet_provider_from_the_index_alone() {
        for (track, bytes) in aac_fixture_tracks_and_bytes() {
            let eager =
                block_on(track.to_encoded_audio_samples(
                    &MemorySource::new(bytes.clone()),
                    &Limits::default(),
                ))
                .unwrap();
            let on_demand =
                TrackAudioPacketProvider::new(track.clone(), MemorySource::new(bytes.clone()))
                    .unwrap();
            let source = CountingSource {
                inner: MemorySource::new(bytes),
                bytes_read: Cell::new(0),
            };
            let loader = crate::TrackSampleLoader::new(track, source, 1 << 20).unwrap();
            let provider = loader.aac_packet_provider().unwrap();
            assert_eq!(provider.len(), eager.len());
            for (index, expected) in eager.iter().enumerate() {
                assert_eq!(provider.decoded_range(index), expected.decoded_range);
                assert_eq!(
                    provider.decoded_range(index),
                    on_demand.decoded_range(index)
                );
            }
            assert_eq!(
                loader.source().bytes_read.get(),
                0,
                "building the provider or reading its index read packet data"
            );
            assert_eq!(provider.read(0).unwrap_err().kind(), ErrorKind::WouldBlock);
            block_on(loader.load_missing()).unwrap();
            assert_eq!(provider.read(0).unwrap().as_ref(), eager[0].data);
        }
    }

    /// Issue #676: Opus and Vorbis tracks, and video tracks, need intervals
    /// the AAC constructor cannot give, so it rejects them.
    #[test]
    fn a_loader_rejects_an_aac_packet_provider_for_other_tracks() {
        let (aac, bytes) = aac_fixture_tracks_and_bytes().swap_remove(0);
        for codec in [Codec::Opus, Codec::Vorbis] {
            let track = Track {
                codec,
                ..aac.clone()
            };
            let loader =
                crate::TrackSampleLoader::new(track, MemorySource::new(bytes.clone()), 1 << 20)
                    .unwrap();
            let error = loader
                .aac_packet_provider()
                .err()
                .expect("a non-AAC audio track is rejected");
            assert_eq!(error.kind(), ErrorKind::Unsupported);
        }
        let (video, bytes) = bundled_hevc_track_and_bytes();
        let loader =
            crate::TrackSampleLoader::new(video, MemorySource::new(bytes), 1 << 24).unwrap();
        let error = loader
            .aac_packet_provider()
            .err()
            .expect("a video track is rejected");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }

    /// A synthetic Opus track of packets with the given table-of-contents
    /// bytes and sample-table durations, stored back to back, with the bytes
    /// of the file that holds them.
    fn opus_track_and_bytes(packets: &[(u8, u32)]) -> (Track, Vec<u8>) {
        let mut bytes = Vec::new();
        let mut samples = Vec::new();
        let mut dts = 0_u64;
        for (index, &(toc, duration)) in packets.iter().enumerate() {
            samples.push(TrackSample {
                offset: bytes.len() as u64,
                size: 4,
                dts,
                pts: dts as i64,
                duration,
                dependency: SampleDependency::INDEPENDENT,
                is_sync: true,
            });
            bytes.extend_from_slice(&[toc, index as u8, 0, 0]);
            dts += u64::from(duration);
        }
        let track = Track {
            id: 1,
            kind: TrackKind::Audio,
            codec: Codec::Opus,
            timescale: OPUS_SAMPLE_RATE,
            duration: dts,
            dimensions: None,
            channels: Some(2),
            sample_rate: Some(OPUS_SAMPLE_RATE),
            language: None,
            decoder_config: OpusHead::new(2, 312, 48_000).unwrap().to_dops(),
            color_description: None,
            color_range: None,
            dolby_vision: None,
            edits: Vec::new(),
            presentation_order: (0..packets.len()).collect(),
            samples,
            vorbis_packet_heads: Vec::new(),
            flac_block_sizes: Vec::new(),
            alac_frame_lengths: Vec::new(),
            mp3_info_frame: None,
            mpeg_audio_layer: None,
            aac_frame_length: None,
            sample_layout: None,
        };
        (track, bytes)
    }

    /// 20 ms CELT packets (TOC 0xF8), a 10 ms one (0xF0), and a last 20 ms
    /// packet whose sample-table duration trims the stream's end to 300.
    const OPUS_PACKETS: [(u8, u32); 5] = [
        (0xF8, 960),
        (0xF8, 960),
        (0xF0, 480),
        (0xF8, 960),
        (0xF8, 300),
    ];

    /// Issue #681: a loader builds an Opus track's prefetched provider with
    /// exactly the decoded ranges the eager path reads from every packet,
    /// reading only the last packet's first two bytes to do it.
    #[test]
    fn a_loader_builds_an_opus_packet_provider_reading_only_the_last_packets_header() {
        let (track, bytes) = opus_track_and_bytes(&OPUS_PACKETS);
        let eager = block_on(
            track.to_encoded_audio_samples(&MemorySource::new(bytes.clone()), &Limits::default()),
        )
        .unwrap();
        assert_eq!(eager.last().unwrap().decoded_range.len(), 960);
        let source = CountingSource {
            inner: MemorySource::new(bytes),
            bytes_read: Cell::new(0),
        };
        let loader = crate::TrackSampleLoader::new(track, source, 1 << 20).unwrap();
        let provider = block_on(loader.opus_packet_provider()).unwrap();
        assert_eq!(loader.source().bytes_read.get(), 2);
        assert_eq!(provider.len(), eager.len());
        for (index, expected) in eager.iter().enumerate() {
            assert_eq!(provider.decoded_range(index), expected.decoded_range);
        }
        assert_eq!(provider.read(2).unwrap_err().kind(), ErrorKind::WouldBlock);
        block_on(loader.load_missing()).unwrap();
        assert_eq!(provider.read(2).unwrap().as_ref(), eager[2].data);
    }

    /// Issue #681: a packet whose table of contents disagrees with its
    /// sample-table duration is refused when it is read, rather than played
    /// at the wrong time; the packets before it still read.
    #[test]
    fn an_opus_packet_provider_refuses_a_packet_its_sample_table_mistimes() {
        let mut packets = OPUS_PACKETS;
        // A 10 ms packet the table says lasts 20 ms.
        packets[2].1 = 960;
        let (track, bytes) = opus_track_and_bytes(&packets);
        let loader =
            crate::TrackSampleLoader::new(track, MemorySource::new(bytes), 1 << 20).unwrap();
        let provider = block_on(loader.opus_packet_provider()).unwrap();
        block_on(loader.load(0..packets.len(), 0)).unwrap();
        provider.read(1).unwrap();
        assert_eq!(
            provider.read(2).unwrap_err().kind(),
            ErrorKind::MalformedMedia
        );
    }

    #[test]
    fn a_loader_rejects_an_opus_packet_provider_for_other_tracks() {
        let (aac, bytes) = aac_fixture_tracks_and_bytes().swap_remove(0);
        let loader = crate::TrackSampleLoader::new(aac, MemorySource::new(bytes), 1 << 20).unwrap();
        let error = block_on(loader.opus_packet_provider())
            .err()
            .expect("an AAC track is rejected");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }

    /// Requirement 2 and the "exact-frame and exact-audio-range results are
    /// identical" acceptance criterion: the on-demand provider must answer
    /// exactly what the eager `Vec` path does, for every sample of a real
    /// track.
    #[test]
    fn mp4_sample_provider_matches_the_eager_vec_path_for_the_bundled_sample() {
        let (track, bytes) = bundled_hevc_track_and_bytes();
        let source = MemorySource::new(bytes.clone());
        let eager = block_on(track.to_encoded_video_samples(&source, &Limits::default())).unwrap();

        let provider_source = MemorySource::new(bytes);
        let provider = TrackSampleProvider::new(track, provider_source).unwrap();
        assert_eq!(provider.len(), eager.len());
        for (decode_index, expected) in eager.iter().enumerate() {
            assert_eq!(
                provider.presentation_index(decode_index),
                expected.presentation_index
            );
            assert_eq!(
                provider.is_random_access(decode_index),
                expected.random_access
            );
            assert_eq!(provider.read(decode_index).unwrap().as_ref(), expected.data);
        }
    }

    /// Acceptance criterion: compressed bytes held in memory stay within a
    /// configured cache budget while seeking through a track much larger
    /// than that budget.
    #[test]
    fn mp4_sample_provider_over_a_caching_byte_source_stays_within_its_budget() {
        let (track, bytes) = bundled_hevc_track_and_bytes();
        let total_track_bytes: u64 = track.samples.iter().map(|s| u64::from(s.size)).sum();
        let budget = total_track_bytes / 20;
        assert!(budget > 0, "the bundled sample is too small for this test");
        let source = MemorySource::new(bytes);
        let cache = CachingByteSource::new(source, 64 * 1024, budget).unwrap();
        let provider = TrackSampleProvider::new(track, cache).unwrap();

        let len = provider.len();
        // Forward through the whole track, then seek back across it, then
        // jump to the middle and the very end - the shape of playback
        // followed by scrubbing.
        let positions = (0..len).chain((0..len).rev()).chain([len / 2, 0, len - 1]);
        for position in positions {
            provider.read(position).unwrap();
            assert!(
                provider.source().resident_bytes() <= budget,
                "resident bytes {} exceeded the budget {budget} at decode index {position}",
                provider.source().resident_bytes()
            );
        }
        assert!(
            provider.source().resident_bytes() < total_track_bytes,
            "the cache held as much as the whole track"
        );
    }

    /// An `avcC` record as WebCodecs/mediabunny writes it: High profile,
    /// level 3.1, 4-byte NAL lengths, one SPS and one PPS.
    fn avcc_box() -> Vec<u8> {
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
        boxed(b"avcC", record)
    }

    fn mux_h264(samples: &[crate::EncodedSample]) -> Vec<u8> {
        use crate::io::MemorySink;
        use crate::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
        block_on(async {
            let mut muxer = Mp4Muxer::new(
                MemorySink::new(),
                vec![Mp4TrackConfig {
                    encoder: crate::EncoderConfig {
                        codec: Codec::H264,
                        timescale: 30_000,
                        decoder_config: avcc_box(),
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
            for sample in samples {
                muxer.write_sample(0, sample.clone()).await.unwrap();
            }
            muxer.finish().await.unwrap().into_inner()
        })
    }

    #[test]
    fn h264_avc1_track_round_trips_through_the_muxer_and_demuxer() {
        let samples: Vec<crate::EncodedSample> = (0..4_u8)
            .map(|index| crate::EncodedSample {
                data: vec![index + 1; 20 + usize::from(index)],
                dts: i64::from(index) * 1_001,
                pts: i64::from(index) * 1_001,
                duration: 1_001,
                is_sync: index == 0,
                dependency: if index == 0 {
                    SampleDependency::INDEPENDENT
                } else {
                    SampleDependency::DEPENDENT
                },
            })
            .collect();
        let bytes = mux_h264(&samples);
        assert!(
            bytes.windows(4).any(|window| window == b"avc1"),
            "the muxer must write an avc1 sample entry"
        );

        let source = MemorySource::new(bytes.clone());
        let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        assert_eq!(demuxer.tracks.len(), 1);
        let track = &demuxer.tracks[0];
        assert_eq!(track.kind, TrackKind::Video);
        assert_eq!(track.codec, Codec::H264);
        assert_eq!(track.decoder_config, avcc_box());
        assert_eq!(track.timescale, 30_000);
        assert_eq!(
            track.dimensions,
            Some(VideoDimensions {
                width: 640,
                height: 360
            })
        );
        assert_eq!(track.samples.len(), samples.len());
        for (read, written) in track.samples.iter().zip(&samples) {
            assert_eq!(read.dts, u64::try_from(written.dts).unwrap());
            assert_eq!(read.pts, written.pts);
            assert_eq!(read.duration, written.duration);
            assert_eq!(read.is_sync, written.is_sync);
        }
        let read = block_on(track.to_encoded_video_samples(&source, &Limits::default())).unwrap();
        let data: Vec<_> = read.iter().map(|sample| sample.data.clone()).collect();
        let expected: Vec<_> = samples.iter().map(|sample| sample.data.clone()).collect();
        assert_eq!(data, expected);

        // The `avcC` names the WebCodecs codec string and the profile.
        let derived =
            crate::codec_config::derive_codec_string(track.codec, &track.decoder_config).unwrap();
        assert_eq!(derived.codec_string, "avc1.64001F");
        assert_eq!(derived.profile, crate::CodecProfile::H264High);

        // `avc3` carries the same `avcC` and demuxes the same way.
        let at = bytes
            .windows(4)
            .position(|window| window == b"avc1")
            .unwrap();
        let mut avc3 = bytes;
        avc3[at..at + 4].copy_from_slice(b"avc3");
        let demuxer = block_on(Mp4Demuxer::open(
            &MemorySource::new(avc3),
            Mp4DemuxerOptions::default(),
        ))
        .unwrap();
        assert_eq!(demuxer.tracks[0].codec, Codec::H264);
        assert_eq!(demuxer.tracks[0].decoder_config, avcc_box());
    }

    #[test]
    fn vp9_vp09_track_round_trips_through_the_muxer_and_demuxer() {
        use crate::io::MemorySink;
        use crate::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
        // vpcC version 1: profile 0, level 3.0, 8-bit colocated 4:2:0.
        let vpcc = full_box(b"vpcC", 1, 0, &[0, 30, 0x82, 1, 1, 1, 0, 0]);
        let samples: Vec<crate::EncodedSample> = (0..3_u8)
            .map(|index| crate::EncodedSample {
                data: vec![index + 1; 10],
                dts: i64::from(index) * 512,
                pts: i64::from(index) * 512,
                duration: 512,
                is_sync: index == 0,
                dependency: SampleDependency::INDEPENDENT,
            })
            .collect();
        let bytes = block_on(async {
            let mut muxer = Mp4Muxer::new(
                MemorySink::new(),
                vec![Mp4TrackConfig {
                    encoder: crate::EncoderConfig {
                        codec: Codec::Vp9,
                        timescale: 15_360,
                        decoder_config: vpcc.clone(),
                    },
                    format: Mp4TrackFormat::Video(VideoDimensions {
                        width: 320,
                        height: 180,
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
        assert!(bytes.windows(4).any(|window| window == b"vp09"));

        let source = MemorySource::new(bytes);
        let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = &demuxer.tracks[0];
        assert_eq!(track.codec, Codec::Vp9);
        assert_eq!(track.decoder_config, vpcc);
        assert_eq!(
            track.dimensions,
            Some(VideoDimensions {
                width: 320,
                height: 180
            })
        );
        let read = block_on(track.to_encoded_video_samples(&source, &Limits::default())).unwrap();
        assert_eq!(read.len(), 3);
        assert!(read[0].random_access && !read[1].random_access);
        assert_eq!(read[2].data, samples[2].data);

        let derived =
            crate::codec_config::derive_codec_string(track.codec, &track.decoder_config).unwrap();
        assert_eq!(derived.codec_string, "vp09.00.30.08");
        assert_eq!(derived.profile, crate::CodecProfile::Vp9Profile0);
    }

    #[test]
    fn libvpx_vp9_mp4_exposes_its_vpcc_configuration() {
        let source = MemorySource::new(
            include_bytes!("../../zvidlib-vp9-decoder/tests/fixtures/vp9_bbb_256x144.mp4").to_vec(),
        );
        let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = &demuxer.tracks[0];
        assert_eq!(track.codec, Codec::Vp9);
        let config = crate::Vp9CodecConfig::parse(&track.decoder_config).unwrap();
        assert_eq!((config.profile, config.bit_depth), (0, 8));
        assert!(config.is_420());
        assert_eq!(track.samples.len(), 48);
        assert_eq!(
            track.samples.iter().filter(|sample| sample.is_sync).count(),
            2
        );
    }

    #[test]
    fn h264_track_needs_an_avcc_decoder_config() {
        use crate::io::MemorySink;
        use crate::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
        let error = match block_on(Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: crate::EncoderConfig {
                    codec: Codec::H264,
                    timescale: 30_000,
                    decoder_config: boxed(b"hvcC", [1, 2, 3, 4]),
                },
                format: Mp4TrackFormat::Video(VideoDimensions {
                    width: 640,
                    height: 360,
                }),
            }],
            16,
        )) {
            Ok(_) => panic!("an H.264 track with an hvcC box must be rejected"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    /// An AAC-LC stereo `esds` box whose AudioSpecificConfig declares
    /// sampling-frequency index `index`.
    fn aac_esds(index: u8) -> Vec<u8> {
        let asc = [0x10 | (index >> 1), (index << 7) | 0x10];
        let mut dcd = vec![0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x05, 2];
        dcd.extend_from_slice(&asc);
        let mut es = vec![0, 0, 0, 0x04, dcd.len() as u8];
        es.extend_from_slice(&dcd);
        es.extend_from_slice(&[0x06, 1, 0x02]);
        let mut payload = vec![0x03, es.len() as u8];
        payload.extend_from_slice(&es);
        full_box(b"esds", 0, 0, &payload)
    }

    fn mux_aac(timescale: u32, esds: Vec<u8>) -> Vec<u8> {
        let packets = (0..3_u8).map(|index| vec![index + 1; 8]).collect();
        mux_mp4a(timescale, esds, packets, 1_024)
    }

    /// An MP4 with one `mp4a` track carrying `esds` and `packets`, each
    /// `duration` ticks long.
    fn mux_mp4a(timescale: u32, esds: Vec<u8>, packets: Vec<Vec<u8>>, duration: u32) -> Vec<u8> {
        use crate::io::MemorySink;
        use crate::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
        block_on(async {
            let mut muxer = Mp4Muxer::new(
                MemorySink::new(),
                vec![Mp4TrackConfig {
                    encoder: crate::EncoderConfig {
                        codec: Codec::Aac,
                        timescale,
                        decoder_config: esds,
                    },
                    format: Mp4TrackFormat::Audio { channels: 2 },
                }],
                16,
            )
            .await
            .unwrap();
            for (index, data) in (0_i64..).zip(packets) {
                let sample = crate::EncodedSample {
                    data,
                    dts: index * i64::from(duration),
                    pts: index * i64::from(duration),
                    duration,
                    is_sync: true,
                    dependency: SampleDependency::INDEPENDENT,
                };
                muxer.write_sample(0, sample).await.unwrap();
            }
            muxer.finish().await.unwrap().into_inner()
        })
    }

    /// The `samplerate` field of the file's only `mp4a` sample entry.
    fn mp4a_entry_rate(bytes: &[u8]) -> u32 {
        let at = bytes
            .windows(4)
            .position(|window| window == b"mp4a")
            .expect("an mp4a sample entry");
        u32::from_be_bytes(bytes[at + 28..at + 32].try_into().unwrap())
    }

    /// Issue #760: the sample entry's 16.16 rate cannot hold 88.2 or 96 kHz,
    /// so the muxer writes 0 instead of wrapping the rate (96,000 << 16 used
    /// to come out as 30,464 Hz), and the demuxer takes the rate from the
    /// AudioSpecificConfig.
    #[test]
    fn aac_tracks_above_65535_hz_round_trip_through_the_muxer_and_demuxer() {
        for (rate, index) in [(88_200, 1), (96_000, 0), (64_000, 2), (48_000, 3)] {
            let bytes = mux_aac(rate, aac_esds(index));
            let expected_entry = if rate > 65_535 { 0 } else { rate << 16 };
            assert_eq!(mp4a_entry_rate(&bytes), expected_entry, "{rate} Hz");

            let source = MemorySource::new(bytes);
            let demuxer =
                block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
            let track = &demuxer.tracks[0];
            assert_eq!(track.timescale, rate);
            assert_eq!(track.sample_rate, Some(rate), "{rate} Hz");
            let config = track.aac_config().unwrap();
            assert_eq!((config.sample_rate, config.channels), (rate, 2));
            assert_eq!(track.audio_sample_rate().unwrap(), rate);
            let packets =
                block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
            assert_eq!(packets.len(), 3);
        }
    }

    /// An `esds` box whose `DecoderConfigDescriptor` names `object_type`
    /// and carries no `DecoderSpecificInfo`, as FFmpeg writes for MP3.
    fn esds_with_object_type(object_type: u8) -> Vec<u8> {
        let dcd = [object_type, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut es = vec![0, 0, 0, 0x04, dcd.len() as u8];
        es.extend_from_slice(&dcd);
        es.extend_from_slice(&[0x06, 1, 0x02]);
        let mut payload = vec![0x03, es.len() as u8];
        payload.extend_from_slice(&es);
        full_box(b"esds", 0, 0, &payload)
    }

    /// Issue #771: an `mp4a` entry is read by its `esds` object type. MPEG-1
    /// and MPEG-2 audio are MP3 tracks timed by the sample table, the AAC
    /// object types still read as AAC, and any other type is unsupported by
    /// name rather than reported as a malformed AAC configuration.
    #[test]
    fn mp4a_entries_are_read_by_their_esds_object_type() {
        for object_type in [0x6b, 0x69] {
            let bytes = mux_aac(44_100, esds_with_object_type(object_type));
            let source = MemorySource::new(bytes);
            let demuxer =
                block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
            let track = &demuxer.tracks[0];
            assert_eq!(track.codec, Codec::Mp3, "0x{object_type:02x}");
            assert_eq!(track.audio_sample_rate().unwrap(), 44_100);
            assert_eq!(
                track.aac_config().unwrap_err().kind(),
                ErrorKind::Unsupported
            );
            let packets =
                block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
            assert_eq!(packets.len(), 3);
            assert_eq!(
                packets[2].decoded_range,
                crate::SampleRange::new(2_048, 3_072).unwrap()
            );
        }

        let source = MemorySource::new(mux_aac(48_000, aac_esds(3)));
        let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        assert_eq!(demuxer.tracks[0].codec, Codec::Aac);
        demuxer.tracks[0].aac_config().unwrap();

        let source = MemorySource::new(mux_aac(48_000, esds_with_object_type(0xa4)));
        let error = match block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())) {
            Ok(_) => panic!("an unknown esds object type must be rejected"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(error.to_string().contains("0xA4"), "{error}");
    }

    /// Issue #806: an `mp4a` entry whose `esds` names AC-3 (`0xA5`) or E-AC-3
    /// (`0xA6`) opens as that codec, with the `dac3` or `dec3` configuration
    /// its first sync frames describe in place of the `esds`, and the
    /// channels and rate they give rather than the entry's fixed two.
    #[test]
    fn mp4a_entries_with_dolby_object_types_read_their_first_sync_frames() {
        let cases: [(&[u8], u8, Codec); 2] = [
            (
                include_bytes!("../tests/fixtures/dolby/ac3_5.1_44k.mp4"),
                0xa5,
                Codec::Ac3,
            ),
            (
                include_bytes!("../tests/fixtures/dolby/eac3_5.1_48k.mp4"),
                0xa6,
                Codec::Eac3,
            ),
        ];
        for (fixture, object_type, codec) in cases {
            let fixture_source = MemorySource::new(fixture.to_vec());
            let movie = block_on(Mp4Demuxer::open(
                &fixture_source,
                Mp4DemuxerOptions::default(),
            ))
            .unwrap();
            let original = &movie.tracks[0];
            let rate = original.sample_rate.unwrap();
            let packets =
                block_on(original.to_encoded_audio_samples(&fixture_source, &Limits::default()))
                    .unwrap()
                    .into_iter()
                    .map(|packet| packet.data)
                    .collect();
            let bytes = mux_mp4a(rate, esds_with_object_type(object_type), packets, 1_536);
            let source = MemorySource::new(bytes);
            let demuxer =
                block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
            let track = &demuxer.tracks[0];
            assert_eq!(track.codec, codec, "0x{object_type:02x}");
            assert_eq!(track.channels, Some(6), "0x{object_type:02x}");
            assert_eq!(track.audio_sample_rate().unwrap(), rate);
            assert_eq!(track.samples.len(), original.samples.len());
            match codec {
                Codec::Ac3 => {
                    assert_eq!(track.ac3_config().unwrap(), original.ac3_config().unwrap())
                }
                _ => assert_eq!(
                    track.eac3_config().unwrap().substreams,
                    original.eac3_config().unwrap().substreams
                ),
            }
        }
    }

    /// Only a sample entry rate of 0 defers to the AudioSpecificConfig: a
    /// wrapped, mismatched rate written by an older muxer is still rejected.
    #[test]
    fn a_wrapped_aac_sample_entry_rate_is_still_rejected() {
        let mut bytes = mux_aac(96_000, aac_esds(0));
        let at = bytes
            .windows(4)
            .position(|window| window == b"mp4a")
            .unwrap();
        bytes[at + 28..at + 32].copy_from_slice(&(30_464_u32 << 16).to_be_bytes());
        let source = MemorySource::new(bytes);
        let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let error = demuxer.tracks[0].aac_config().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    }

    #[test]
    fn bundled_aac_track_exposes_indexed_packets_configuration_and_gapless_timing() {
        block_on(async {
            let source = MemorySource::new(
                include_bytes!("../../../examples/media/BigBuckBunny.mp4").to_vec(),
            );
            let movie = Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())
                .await
                .unwrap();
            let track = movie
                .tracks
                .iter()
                .find(|track| track.kind == TrackKind::Audio)
                .unwrap();
            let config = track.aac_config().unwrap();
            assert_eq!(config.audio_object_type, 2);
            assert_eq!(config.sample_rate, 48_000);
            assert_eq!(config.channels, 2);
            assert_eq!(config.audio_specific_config, [0x11, 0x90, 0x56, 0xe5, 0x00]);

            let packets = track
                .to_encoded_audio_samples(&source, &Limits::default())
                .await
                .unwrap();
            assert_eq!(packets.len(), 1_501);
            assert_eq!(
                packets[0].decoded_range,
                crate::SampleRange::new(0, 1_024).unwrap()
            );
            assert_eq!(
                packets[1].decoded_range,
                crate::SampleRange::new(1_024, 2_048).unwrap()
            );
            assert_eq!(packets.last().unwrap().decoded_range.end, 1_537_024);
            assert_eq!(packets[0].data.len(), track.samples[0].size as usize);

            let timing = track.audio_timing(movie.movie_timescale).unwrap();
            assert_eq!(timing.priming, 1_024);
            assert_eq!(timing.padding, 0);
            assert_eq!(timing.edits.len(), 1);
            assert_eq!(
                timing.edits[0].presentation,
                crate::SampleRange::new(0, 1_536_000).unwrap()
            );
            assert_eq!(timing.edits[0].media_start, Some(1_024));
        });
    }
}
