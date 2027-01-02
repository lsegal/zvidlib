//! The container-neutral track index every demuxer produces.
//!
//! [`crate::Mp4Demuxer`] and [`crate::WebmDemuxer`] both index a track as a
//! [`Track`]: its codec, timing and decode-order [`TrackSample`] table, with
//! its codec configuration in the box form an MP4 sample entry carries. So
//! everything built on an index - [`Track::to_encoded_video_samples`],
//! [`Track::to_encoded_audio_samples`], the on-demand [`TrackSampleProvider`]
//! and [`TrackAudioPacketProvider`], and [`crate::TrackSampleLoader`] - works
//! the same over either container.

use crate::alac::AlacConfig;
use crate::audio::{AudioEdit, AudioPacketProvider, AudioTrackTiming, EncodedAudioSample};
use crate::codec::{EncodedVideoSample, SampleDependency, SampleProvider, TrackKind};
use crate::flac::FlacConfig;
use crate::io::ByteSource;
use crate::media::{Codec, ColorDescription, ColorRange, VideoDimensions};
use crate::mp4_demux::{AacTrackConfig, parse_aac_config};
use crate::opus::{OPUS_SAMPLE_RATE, OpusHead};
use crate::pcm::PcmConfig;
use crate::timeline::FrameIndex;
use crate::vorbis::VorbisConfig;
use crate::{Error, ErrorKind, Limits, Result};
use std::borrow::Cow;
use std::future::Future;
use std::sync::Arc;

/// A movie-to-media timeline edit. A media time of `-1` is an empty edit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EditMapping {
    pub segment_duration: u64,
    pub media_time: i64,
    pub media_rate_integer: i16,
    pub media_rate_fraction: i16,
}

/// One encoded sample in decode order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrackSample {
    pub offset: u64,
    pub size: u32,
    pub dts: u64,
    pub pts: i64,
    pub duration: u32,
    pub dependency: SampleDependency,
    pub is_sync: bool,
}

/// One run of a sample's bytes in a [`SampleLayout`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplePiece {
    /// `len` bytes of the source from `offset`.
    Source { offset: u64, len: u32 },
    /// `len` bytes the demuxer wrote itself, such as the length prefix of a
    /// NAL unit a container frames with a start code, from `start` in the
    /// layout's literal bytes.
    Literal { start: u32, len: u32 },
}

/// Where every sample of a track is when its container does not store each
/// one as a single run of the source, as an MPEG transport stream does: a
/// sample is the pieces it is gathered from, in order, some of them bytes of
/// the source and some of them bytes the demuxer writes, such as the length
/// prefixes an H.264 or HEVC sample is reframed with.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SampleLayout {
    pieces: Vec<SamplePiece>,
    /// Sample `i`'s pieces are `pieces[starts[i]..starts[i + 1]]`.
    starts: Vec<usize>,
    literals: Vec<u8>,
}

impl SampleLayout {
    pub(crate) fn new() -> Self {
        Self {
            pieces: Vec::new(),
            starts: vec![0],
            literals: Vec::new(),
        }
    }

    /// How many samples the layout describes.
    pub fn len(&self) -> usize {
        self.starts.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The pieces of the `decode_index`th sample, in order.
    pub fn pieces(&self, decode_index: usize) -> Option<&[SamplePiece]> {
        let start = *self.starts.get(decode_index)?;
        let end = *self.starts.get(decode_index + 1)?;
        self.pieces.get(start..end)
    }

    /// The bytes of a [`SamplePiece::Literal`].
    pub fn literal(&self, start: u32, len: u32) -> Option<&[u8]> {
        self.literals
            .get(start as usize..(start as usize).checked_add(len as usize)?)
    }

    /// The bytes the layout holds, for allocation limits.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.pieces.capacity() * std::mem::size_of::<SamplePiece>()
            + self.starts.capacity() * std::mem::size_of::<usize>()
            + self.literals.capacity()
    }

    /// Appends a piece of the source to the sample being built, merging it
    /// into the piece before it when the two are adjacent.
    pub(crate) fn push_source(&mut self, offset: u64, len: u32) {
        if len == 0 {
            return;
        }
        let current = *self.starts.last().expect("starts is never empty");
        if self.pieces.len() > current
            && let Some(SamplePiece::Source {
                offset: previous,
                len: previous_len,
            }) = self.pieces.last_mut()
            && *previous + u64::from(*previous_len) == offset
            && let Some(merged) = previous_len.checked_add(len)
        {
            *previous_len = merged;
            return;
        }
        self.pieces.push(SamplePiece::Source { offset, len });
    }

    /// Appends bytes of the demuxer's own to the sample being built.
    pub(crate) fn push_literal(&mut self, bytes: &[u8]) -> Result<()> {
        let start =
            u32::try_from(self.literals.len()).map_err(|_| limit("sample layout overflow"))?;
        let len = u32::try_from(bytes.len()).map_err(|_| limit("sample layout overflow"))?;
        self.literals.extend_from_slice(bytes);
        self.pieces.push(SamplePiece::Literal { start, len });
        Ok(())
    }

    /// Ends the sample being built; the next pieces start the next sample.
    pub(crate) fn finish_sample(&mut self) {
        self.starts.push(self.pieces.len());
    }

    /// Drops the pieces of the sample being built.
    pub(crate) fn discard_sample(&mut self) {
        let current = *self.starts.last().expect("starts is never empty");
        self.pieces.truncate(current);
    }

    /// Reads the first `destination.len()` bytes of sample `decode_index`,
    /// which is `size` bytes long.
    async fn read_into<S: ByteSource + ?Sized>(
        &self,
        source: &S,
        decode_index: usize,
        destination: &mut [u8],
    ) -> Result<()> {
        let pieces = self
            .pieces(decode_index)
            .ok_or_else(|| malformed("sample layout does not cover the sample"))?;
        // A sample's pieces of the source lie close together, interleaved
        // with other streams' packets, so they are read as one span when it
        // is not much larger than the sample.
        let mut first = u64::MAX;
        let mut end = 0_u64;
        for piece in pieces {
            if let SamplePiece::Source { offset, len } = *piece {
                first = first.min(offset);
                end = end.max(offset + u64::from(len));
            }
        }
        let span = end.saturating_sub(first);
        let gathered = if first < end && span <= 2 * destination.len() as u64 + 256 * 1024 {
            let mut bytes = vec![0_u8; span as usize];
            read_exact(source, first, &mut bytes).await?;
            Some(bytes)
        } else {
            None
        };
        let mut at = 0;
        for piece in pieces {
            if at == destination.len() {
                break;
            }
            match *piece {
                SamplePiece::Source { offset, len } => {
                    let take = (len as usize).min(destination.len() - at);
                    let output = &mut destination[at..at + take];
                    match &gathered {
                        Some(bytes) => {
                            let start = (offset - first) as usize;
                            output.copy_from_slice(&bytes[start..start + take]);
                        }
                        None => read_exact(source, offset, output).await?,
                    }
                    at += take;
                }
                SamplePiece::Literal { start, len } => {
                    let bytes = self
                        .literal(start, len)
                        .ok_or_else(|| malformed("sample layout literal is out of range"))?;
                    let take = bytes.len().min(destination.len() - at);
                    destination[at..at + take].copy_from_slice(&bytes[..take]);
                    at += take;
                }
            }
        }
        if at != destination.len() {
            return Err(malformed("sample layout is shorter than the sample"));
        }
        Ok(())
    }
}

/// Read-only metadata and indexes for one demuxed track, from any container.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Track {
    pub id: u32,
    pub kind: TrackKind,
    pub codec: Codec,
    pub timescale: u32,
    pub duration: u64,
    pub dimensions: Option<VideoDimensions>,
    pub channels: Option<u16>,
    pub sample_rate: Option<u32>,
    /// The track's ISO 639-2/T language code, such as `"eng"` or `"fra"`,
    /// from an MP4 track's `mdhd` box: `"und"` when the file marks the
    /// language undetermined, and `None` when the box holds no valid code. A
    /// WebM track's is always `None`.
    pub language: Option<String>,
    /// Complete codec configuration box, including its header, in the form an
    /// MP4 sample entry carries it whichever container the track came from.
    pub decoder_config: Vec<u8>,
    /// The color description of an MP4 video track's `colr` box (`nclx`, or
    /// QuickTime's `nclc`), or `None` when it has none. A WebM track's is
    /// always `None`.
    pub color_description: Option<ColorDescription>,
    /// Whether an MP4 video track's `nclx` `colr` box marks its samples
    /// full or limited range, or `None` when it has no such box.
    pub color_range: Option<ColorRange>,
    /// The Dolby Vision configuration of a video track that carries one: an
    /// MP4 sample entry's `dvcC`, `dvvC` or `dvwC` box, or a Matroska
    /// track's `BlockAdditionMapping`. `None` for a track without Dolby
    /// Vision. The track's [`Self::codec`] is its base layer's, which
    /// decodes as any other track of that codec.
    pub dolby_vision: Option<crate::DolbyVisionConfig>,
    pub edits: Vec<EditMapping>,
    /// Samples in decode order.
    pub samples: Vec<TrackSample>,
    /// Decode-order indexes of the presentation frames, sorted by PTS, then
    /// DTS, then decode index. A decode-only sample, such as a hidden VP8
    /// frame stored as a WebM block of its own, is decoded on the way to the
    /// frames after it but is never presented, so it is not listed.
    pub presentation_order: Vec<usize>,
    /// The first byte of every sample, in decode order, of a WebM Vorbis
    /// track, which [`crate::WebmDemuxer`] reads anyway while scanning block
    /// headers. A Vorbis packet's mode number is in it, so every packet's
    /// decoded interval is known without reading the packets again; empty for
    /// every other track.
    pub vorbis_packet_heads: Vec<u8>,
    /// The block size of every sample, in decode order, of a WebM FLAC track,
    /// which [`crate::WebmDemuxer`] reads from each frame's header while
    /// scanning block headers. A Matroska block's timestamp is too coarse to
    /// give a frame's decoded length exactly, so this is where every packet's
    /// decoded interval comes from; empty for every other track, an MP4 FLAC
    /// track's sample durations being exact already.
    pub flac_block_sizes: Vec<u32>,
    /// The LAME tag of the Xing/Info frame an MP3 track carries as its first
    /// packet, which the demuxers read while indexing a track whose
    /// container declares no delay of its own: an MP4 track with no edit
    /// list, or a Matroska track with no `CodecDelay` or `DiscardPadding`.
    /// [`Track::audio_timing`] and [`crate::WebmDemuxer::audio_timing`] trim
    /// such a track by it. `None` for every other track.
    pub mp3_info_frame: Option<crate::Mp3InfoFrame>,
    /// The MPEG audio layer, 1 to 3, of a WebM `A_MPEG/L1`, `A_MPEG/L2` or
    /// `A_MPEG/L3` track, which its `CodecID` names. A Matroska block's
    /// timestamp is too coarse to give a frame's decoded length, and the
    /// length depends on the layer, so this is where every packet's decoded
    /// interval comes from; `None` for every other track, an MP4 `.mp3`
    /// entry being Layer III and an `mp4a` one's sample durations being
    /// exact already.
    pub mpeg_audio_layer: Option<u8>,
    /// The decoded length of every sample, in decode order, of a WebM ALAC
    /// track, which [`crate::WebmDemuxer`] reads from each frame's first
    /// element header while scanning block headers, as it does
    /// [`Self::flac_block_sizes`] for FLAC; empty for every other track, an
    /// MP4 ALAC track's sample durations being exact already.
    pub alac_frame_lengths: Vec<u32>,
    /// The PCM frames each packet of a WebM AAC track decodes to,
    /// [`AacTrackConfig::frame_length`]: 1024, or 2048 for HE-AAC. A
    /// Matroska block's timestamp is too coarse to give an access unit's
    /// decoded length, so this is where every packet's decoded interval comes
    /// from; `None` for every other track, an MP4 AAC track's sample
    /// durations being exact already.
    pub aac_frame_length: Option<u32>,
    /// Where each sample's bytes are when the container does not store it
    /// as one run of the source, as an MPEG transport stream, which splits
    /// every sample across its packets, does not. `None` when each sample is
    /// [`TrackSample::size`] bytes of the source from [`TrackSample::offset`],
    /// as every MP4 and WebM sample is; a sample's `offset` is then still
    /// where its first piece of the source starts.
    pub sample_layout: Option<Arc<SampleLayout>>,
}

impl Track {
    /// The color a video track's samples are coded in, which a reader of
    /// the track tags its decoded frames with (see
    /// [`crate::codec::ExactFrameReader::with_color_description`]), or
    /// `None` when nothing says.
    ///
    /// A Dolby Vision track whose base layer is cross-compatible (profile
    /// 8.1, 8.2 or 8.4 over HEVC, or 10.1, 10.2 or 10.4 over AV1) is coded
    /// in the color its compatibility ID names, whatever the bitstream
    /// signals (see [`ColorDescription::dolby_vision_base_layer`]). One
    /// whose base layer is in Dolby's own IPT-PQ-c2 signal (profile 5, and
    /// 10.0) is coded in no color the ITU-T H.273 code points can name, so
    /// its is `None`. Any other track's is the container's `colr` box, when
    /// it has one, and otherwise what the codec configuration signals: an
    /// HEVC `hvcC`'s SPS VUI, an AV1 `av1C`'s sequence header or a VP9
    /// `vpcC`.
    pub fn coded_color_description(&self) -> Option<ColorDescription> {
        if self.kind != TrackKind::Video {
            return None;
        }
        if let Some(config) = &self.dolby_vision {
            match (config.profile, config.bl_signal_compatibility_id) {
                (5, _) | (10, 0) => return None,
                (profile, id) => {
                    if let Some(color) = ColorDescription::dolby_vision_base_layer(profile, id) {
                        return Some(color);
                    }
                }
            }
        }
        self.color_description.or_else(|| {
            crate::colr::signaled_color(self.codec, &self.decoder_config).map(|(color, _)| color)
        })
    }

    /// Returns a sample by its zero-based presentation index.
    pub fn presentation_sample(&self, index: usize) -> Option<&TrackSample> {
        self.presentation_order
            .get(index)
            .and_then(|&decode_index| self.samples.get(decode_index))
    }

    /// Reads one decode-order sample without changing caller-visible source state.
    pub async fn read_sample_into<S: ByteSource + ?Sized>(
        &self,
        source: &S,
        decode_index: usize,
        destination: &mut [u8],
    ) -> Result<()> {
        let sample = self
            .samples
            .get(decode_index)
            .ok_or_else(|| invalid("sample index is out of range"))?;
        if destination.len() != sample.size as usize {
            return Err(invalid("sample destination size does not match the index"));
        }
        self.read_sample_head(source, decode_index, destination)
            .await
    }

    /// Reads the first `destination.len()` bytes of one decode-order sample,
    /// wherever the container stores them.
    pub(crate) async fn read_sample_head<S: ByteSource + ?Sized>(
        &self,
        source: &S,
        decode_index: usize,
        destination: &mut [u8],
    ) -> Result<()> {
        let sample = self
            .samples
            .get(decode_index)
            .ok_or_else(|| invalid("sample index is out of range"))?;
        if destination.len() > sample.size as usize {
            return Err(invalid("sample destination is larger than the sample"));
        }
        match &self.sample_layout {
            Some(layout) => layout.read_into(source, decode_index, destination).await,
            None => read_exact(source, sample.offset, destination).await,
        }
    }

    /// The presentation identity, in [`FrameIndex`] terms, of every
    /// decode-order sample: [`Self::presentation_order`]'s inverse, with a
    /// decode-only sample (one `presentation_order` does not list) given an
    /// identity past the last presentation frame so it never collides with
    /// a frame a caller asks for. Reads no sample data.
    pub(crate) fn presentation_index_by_decode(&self) -> Result<Vec<u64>> {
        let mut presentation_index_by_decode = vec![None; self.samples.len()];
        for (presentation_index, &decode_index) in self.presentation_order.iter().enumerate() {
            let presentation_index = u64::try_from(presentation_index)
                .map_err(|_| limit("presentation index overflow"))?;
            *presentation_index_by_decode
                .get_mut(decode_index)
                .ok_or_else(|| malformed("presentation order references a missing sample"))? =
                Some(presentation_index);
        }
        let mut next_decode_only = self.presentation_order.len() as u64;
        Ok(presentation_index_by_decode
            .into_iter()
            .map(|index| {
                index.unwrap_or_else(|| {
                    next_decode_only += 1;
                    next_decode_only - 1
                })
            })
            .collect())
    }

    /// Reads every decode-order sample and returns owned
    /// [`EncodedVideoSample`] values keyed by presentation order, ready for
    /// a [`crate::codec::VideoDecoderFactory`] backend.
    ///
    /// The zero-based position of each sample within
    /// [`Self::presentation_order`] becomes its `presentation_index`, and
    /// `is_sync` becomes `random_access`. A decode-only sample, which
    /// `presentation_order` does not list, takes an identity past the last
    /// presentation frame, in decode order, so it never collides with a frame
    /// a caller asks for. Total decoded sample bytes are bounded by
    /// `limits.max_allocation_bytes`.
    pub async fn to_encoded_video_samples<S: ByteSource + ?Sized>(
        &self,
        source: &S,
        limits: &Limits,
    ) -> Result<Vec<EncodedVideoSample>> {
        if self.kind != TrackKind::Video {
            return Err(unsupported("encoded video samples require a video track"));
        }
        let presentation_index_by_decode = self.presentation_index_by_decode()?;

        let mut total_bytes = 0_u64;
        let mut samples = Vec::with_capacity(self.samples.len());
        for (decode_index, sample) in self.samples.iter().enumerate() {
            total_bytes = total_bytes
                .checked_add(u64::from(sample.size))
                .ok_or_else(|| limit("encoded sample allocation overflow"))?;
            if total_bytes > limits.max_allocation_bytes {
                return Err(limit(
                    "encoded video samples exceed the configured allocation limit",
                ));
            }
            let mut data = vec![0_u8; sample.size as usize];
            self.read_sample_into(source, decode_index, &mut data)
                .await?;
            samples.push(EncodedVideoSample {
                presentation_index: FrameIndex(presentation_index_by_decode[decode_index]),
                random_access: sample.is_sync,
                data,
            });
        }
        Ok(samples)
    }

    /// Parses the AAC AudioSpecificConfig carried by this track's `esds` box.
    pub fn aac_config(&self) -> Result<AacTrackConfig> {
        if self.kind != TrackKind::Audio || self.codec != Codec::Aac {
            return Err(unsupported("AAC configuration requires an AAC audio track"));
        }
        let sample_rate = self
            .sample_rate
            .ok_or_else(|| malformed("AAC sample rate is missing"))?;
        let channels = self
            .channels
            .ok_or_else(|| malformed("AAC channel count is missing"))?;
        parse_aac_config(&self.decoder_config, sample_rate, channels)
    }

    /// Parses the Opus identification header carried by this track's `dOps`
    /// box.
    pub fn opus_config(&self) -> Result<OpusHead> {
        if self.kind != TrackKind::Audio || self.codec != Codec::Opus {
            return Err(unsupported(
                "Opus configuration requires an Opus audio track",
            ));
        }
        let head = OpusHead::from_dops(&self.decoder_config)?;
        if self.channels != Some(u16::from(head.channels)) {
            return Err(malformed(
                "Opus dOps channel count disagrees with the sample entry",
            ));
        }
        Ok(head)
    }

    /// Parses the three Vorbis header packets a WebM Vorbis track carries as
    /// its `decoder_config` (see [`crate::WebmDemuxer`]); Vorbis has no MP4
    /// sample entry.
    pub fn vorbis_config(&self) -> Result<VorbisConfig> {
        if self.kind != TrackKind::Audio || self.codec != Codec::Vorbis {
            return Err(unsupported(
                "Vorbis configuration requires a Vorbis audio track",
            ));
        }
        VorbisConfig::from_codec_private(&self.decoder_config)
    }

    /// Parses the FLAC metadata blocks carried by this track's `dfLa` box,
    /// which a WebM `A_FLAC` track's `CodecPrivate` is rewritten as.
    pub fn flac_config(&self) -> Result<FlacConfig> {
        if self.kind != TrackKind::Audio || self.codec != Codec::Flac {
            return Err(unsupported(
                "FLAC configuration requires a FLAC audio track",
            ));
        }
        let config = FlacConfig::from_dfla(&self.decoder_config)?;
        if self.channels != Some(u16::from(config.channels)) {
            return Err(malformed(
                "FLAC STREAMINFO channel count disagrees with the sample entry",
            ));
        }
        Ok(config)
    }

    /// Parses the ALAC magic cookie carried by this track's `alac` box,
    /// which a WebM `A_ALAC` track's `CodecPrivate` is rewritten as.
    pub fn alac_config(&self) -> Result<AlacConfig> {
        if self.kind != TrackKind::Audio || self.codec != Codec::Alac {
            return Err(unsupported(
                "ALAC configuration requires an ALAC audio track",
            ));
        }
        let config = AlacConfig::from_mp4_box(&self.decoder_config)?;
        if self.channels != Some(u16::from(config.channels)) {
            return Err(malformed(
                "ALAC magic cookie channel count disagrees with the sample entry",
            ));
        }
        Ok(config)
    }

    /// Reads the PCM format a PCM track's `decoder_config` records, the
    /// record [`PcmConfig::to_bytes`] writes, which every container's PCM
    /// description is read into.
    pub fn pcm_config(&self) -> Result<PcmConfig> {
        if self.kind != TrackKind::Audio || self.codec != Codec::Pcm {
            return Err(unsupported("PCM configuration requires a PCM audio track"));
        }
        let config = PcmConfig::from_bytes(&self.decoder_config)?;
        if self.channels != Some(config.channels) {
            return Err(malformed(
                "PCM configuration channel count disagrees with the track",
            ));
        }
        Ok(config)
    }

    /// The decoded PCM interval of every packet of a PCM track: each
    /// packet's size in frames. Reads no sample data.
    pub(crate) fn pcm_decoded_ranges(&self) -> Result<Vec<crate::SampleRange>> {
        let config = self.pcm_config()?;
        if self.samples.is_empty() {
            return Err(malformed("audio track contains no samples"));
        }
        config.decoded_ranges(self.samples.iter().map(|sample| sample.size))
    }

    /// Parses the `dac3` box of an AC-3 track, which the demuxers read from
    /// its first sync frame when the container carries none.
    pub fn ac3_config(&self) -> Result<crate::Ac3Config> {
        if self.kind != TrackKind::Audio || self.codec != Codec::Ac3 {
            return Err(unsupported(
                "AC-3 configuration requires an AC-3 audio track",
            ));
        }
        crate::Ac3Config::from_dac3(&self.decoder_config)
    }

    /// Parses the `dec3` box of an E-AC-3 track, which the demuxers read from
    /// its first packet's sync frames when the container carries none.
    pub fn eac3_config(&self) -> Result<crate::Eac3Config> {
        if self.kind != TrackKind::Audio || self.codec != Codec::Eac3 {
            return Err(unsupported(
                "E-AC-3 configuration requires an E-AC-3 audio track",
            ));
        }
        crate::Eac3Config::from_dec3(&self.decoder_config)
    }

    /// Gives an AC-3 or E-AC-3 track whose container stores no `dac3` or
    /// `dec3` box one read from its first packet's sync frames, and takes
    /// its channels and sample rate from it. Does nothing for any other
    /// track, one that has its box already, or one with no packets.
    pub(crate) async fn derive_ac3_config<S: ByteSource + ?Sized>(
        &mut self,
        source: &S,
        limits: &Limits,
    ) -> Result<()> {
        if self.kind != TrackKind::Audio
            || !matches!(self.codec, Codec::Ac3 | Codec::Eac3)
            || crate::ac3::config_format(self.codec, &self.decoder_config)?.is_some()
        {
            return Ok(());
        }
        let Some(first) = self.samples.first() else {
            return Ok(());
        };
        let size = first.size as usize;
        if size > crate::ac3::MAX_AC3_CONFIG_PACKET_BYTES {
            return Err(malformed("AC-3 packet is larger than any sync frames hold"));
        }
        let mut packet = vec![0_u8; size];
        self.read_sample_into(source, 0, &mut packet).await?;
        let config = crate::ac3::derive_config(self.codec, &packet)?;
        let (channels, sample_rate) = crate::ac3::config_format(self.codec, &config)?
            .expect("a derived configuration is a dac3 or dec3 box");
        if u32::from(channels) > u32::from(limits.max_audio_channels)
            || sample_rate > limits.max_sample_rate
        {
            return Err(limit(
                "AC-3 channels or sample rate exceed the configured limits",
            ));
        }
        self.decoder_config = config;
        self.channels = Some(channels);
        self.sample_rate = Some(sample_rate);
        Ok(())
    }

    /// The sample rate this audio track decodes at: the AAC
    /// `AudioSpecificConfig`'s, the Vorbis identification header's, the
    /// FLAC `STREAMINFO`'s or the ALAC magic cookie's, or 48 kHz for Opus, which always decodes at that
    /// rate whatever its input was.
    pub fn audio_sample_rate(&self) -> Result<u32> {
        match self.codec {
            Codec::Aac => Ok(self.aac_config()?.sample_rate),
            Codec::Opus => {
                self.opus_config()?;
                Ok(OPUS_SAMPLE_RATE)
            }
            Codec::Vorbis => Ok(self.vorbis_config()?.sample_rate),
            Codec::Flac => Ok(self.flac_config()?.sample_rate),
            Codec::Alac => Ok(self.alac_config()?.sample_rate),
            Codec::Mp3 => self.mp3_sample_rate(),
            Codec::Pcm => Ok(self.pcm_config()?.sample_rate),
            Codec::Ac3 => Ok(self.ac3_config()?.sample_rate()),
            Codec::Eac3 => Ok(self.eac3_config()?.sample_rate()),
            _ => Err(unsupported(
                "audio packets require an AAC, Opus, Vorbis, FLAC, ALAC, MP3, PCM, AC-3 or E-AC-3 track",
            )),
        }
    }

    /// An MP3 track's sample rate, which its sample entry or Matroska
    /// `Audio` element gives: MPEG audio has no configuration record.
    fn mp3_sample_rate(&self) -> Result<u32> {
        if self.kind != TrackKind::Audio || self.codec != Codec::Mp3 {
            return Err(unsupported(
                "an MP3 sample rate requires an MP3 audio track",
            ));
        }
        self.sample_rate
            .filter(|&rate| rate > 0)
            .ok_or_else(|| malformed("MP3 track has no sample rate"))
    }

    /// How many packets before the first one a read needs an
    /// [`crate::AudioSampleReader`] over this MP3 track decodes after a
    /// reset: [`crate::mp3_preroll_packets`] for the track's packet sizes.
    /// Reads no packet data.
    pub fn mp3_preroll_packets(&self) -> usize {
        crate::mp3::mp3_preroll_packets(self.samples.iter().map(|sample| sample.size as usize))
    }

    /// Reads this track's first packet and, when it is a Xing/Info frame with
    /// a LAME tag, returns that tag. `None` for a track that is not MP3,
    /// has no packets, or starts with an audio frame.
    pub(crate) async fn read_mp3_info_frame<S: ByteSource + ?Sized>(
        &self,
        source: &S,
    ) -> Result<Option<crate::Mp3InfoFrame>> {
        if self.kind != TrackKind::Audio || self.codec != Codec::Mp3 {
            return Ok(None);
        }
        let Some(first) = self.samples.first() else {
            return Ok(None);
        };
        let size = first.size as usize;
        if size == 0 || size > crate::MAX_MP3_INFO_FRAME_BYTES {
            return Ok(None);
        }
        let mut frame = vec![0_u8; size];
        self.read_sample_into(source, 0, &mut frame).await?;
        Ok(crate::Mp3InfoFrame::parse(&frame))
    }

    /// The decoded PCM interval of every MP3 packet. Reads no sample data.
    ///
    /// A Matroska track, whose timestamps are too coarse to time a frame by,
    /// records its layer as [`Self::mpeg_audio_layer`], and each packet is
    /// one frame of [`crate::mp3_frame_samples`] samples for that layer. A
    /// `.mp3` sample entry, with no configuration box, is Layer III. An
    /// `mp4a` track's `esds` may name Layer I, II or III, so its packets
    /// take the sample table's durations, as an AAC track's do.
    pub(crate) fn mp3_decoded_ranges(&self) -> Result<Vec<crate::SampleRange>> {
        let sample_rate = self.mp3_sample_rate()?;
        let layer = match self.mpeg_audio_layer {
            Some(layer @ 1..=3) => layer,
            Some(_) => return Err(malformed("MPEG audio layer must be 1, 2 or 3")),
            None if !self.decoder_config.is_empty() => {
                return self.table_decoded_ranges(&self.samples, sample_rate);
            }
            None => 3,
        };
        fixed_frame_ranges(
            self.samples.len(),
            crate::mp3::mp3_frame_samples(layer, sample_rate),
        )
    }

    /// The decoded PCM interval of every packet of an AC-3 track: one sync
    /// frame of [`crate::AC3_FRAME_SAMPLES`] each, as MP4 and Matroska store
    /// them. Reads no sample data. A packet that groups several frames
    /// decodes to a longer interval than this gives, which the decoder
    /// reports.
    pub(crate) fn ac3_decoded_ranges(&self) -> Result<Vec<crate::SampleRange>> {
        if self.samples.is_empty() {
            return Err(malformed("audio track contains no samples"));
        }
        let frame = u64::from(crate::AC3_FRAME_SAMPLES);
        (0..self.samples.len() as u64)
            .map(|index| {
                let start = index
                    .checked_mul(frame)
                    .ok_or_else(|| limit("audio track timing overflow"))?;
                crate::SampleRange::new(start, start + frame)
            })
            .collect()
    }

    /// Reads every indexed audio packet - AAC access units, Opus or Vorbis
    /// packets, FLAC frames - from its validated byte range.
    ///
    /// Packet intervals use the decoded PCM sample clock and remain contiguous
    /// even when the track timescale differs from the decoded sample rate.
    pub async fn to_encoded_audio_samples<S: ByteSource + ?Sized>(
        &self,
        source: &S,
        limits: &Limits,
    ) -> Result<Vec<EncodedAudioSample>> {
        let sample_rate = self.audio_sample_rate()?;
        // A Vorbis packet's length depends on the one before it, so the
        // intervals are assigned once every packet has been read.
        let vorbis = if self.codec == Codec::Vorbis {
            Some(self.vorbis_config()?)
        } else {
            None
        };
        // An AAC or MP3 packet's interval comes from the sample table alone,
        // and a FLAC or ALAC frame's from the sample table or the lengths the
        // WebM demuxer recorded.
        let aac_ranges = match self.codec {
            Codec::Aac => Some(self.aac_decoded_ranges(sample_rate)?),
            Codec::Flac => Some(self.flac_decoded_ranges()?),
            Codec::Alac => Some(self.alac_decoded_ranges()?),
            Codec::Mp3 => Some(self.mp3_decoded_ranges()?),
            Codec::Pcm => Some(self.pcm_decoded_ranges()?),
            _ => None,
        };
        let mut total_bytes = 0_u64;
        let mut decoded_start = 0_u64;
        let mut packets = Vec::with_capacity(self.samples.len());
        for (decode_index, sample) in self.samples.iter().enumerate() {
            total_bytes = total_bytes
                .checked_add(u64::from(sample.size))
                .ok_or_else(|| limit("encoded audio allocation overflow"))?;
            if total_bytes > limits.max_allocation_bytes {
                return Err(limit(
                    "encoded audio samples exceed the configured allocation limit",
                ));
            }
            let mut data = vec![0_u8; sample.size as usize];
            self.read_sample_into(source, decode_index, &mut data)
                .await?;
            if vorbis.is_some() {
                packets.push(EncodedAudioSample {
                    decoded_range: crate::SampleRange::new(0, 0)?,
                    data,
                });
                continue;
            }
            if let Some(ranges) = &aac_ranges {
                packets.push(EncodedAudioSample {
                    decoded_range: ranges[decode_index],
                    data,
                });
                continue;
            }
            // An Opus packet's own table of contents says how long it
            // decodes. Muxers shorten the last sample's duration to trim
            // the stream's end - FFmpeg does - so the sample table cannot.
            // An AC-3 or E-AC-3 packet's sync frames say so too.
            let packet_samples = match self.codec {
                Codec::Ac3 | Codec::Eac3 => crate::ac3::ac3_packet_samples(&data)?,
                _ => crate::opus::opus_packet_samples(&data)?,
            };
            let decoded_end = decoded_start
                .checked_add(u64::from(packet_samples))
                .ok_or_else(|| limit("audio track timing overflow"))?;
            if decoded_end <= decoded_start {
                return Err(malformed("audio packet has an empty decoded interval"));
            }
            packets.push(EncodedAudioSample {
                decoded_range: crate::SampleRange::new(decoded_start, decoded_end)?,
                data,
            });
            decoded_start = decoded_end;
        }
        if packets.is_empty() {
            return Err(malformed("audio track contains no samples"));
        }
        if let Some(vorbis) = vorbis {
            return vorbis.encoded_samples(packets.into_iter().map(|packet| packet.data).collect());
        }
        Ok(packets)
    }

    /// The decoded PCM interval of every AAC packet: one access unit of
    /// [`Self::aac_frame_length`] frames each for a WebM track, and
    /// otherwise the sample table's durations. Reads no sample data.
    pub(crate) fn aac_decoded_ranges(&self, sample_rate: u32) -> Result<Vec<crate::SampleRange>> {
        let Some(frame) = self.aac_frame_length else {
            return self.table_decoded_ranges(&self.samples, sample_rate);
        };
        if frame == 0 {
            return Err(malformed("AAC frame length must be nonzero"));
        }
        fixed_frame_ranges(self.samples.len(), frame)
    }

    /// The decoded PCM interval of every Opus packet: the sample table's
    /// durations for all but the last, and `last_packet_samples`, read from
    /// the last packet's own table of contents, for that one. A muxer shortens
    /// the last sample's duration to trim the stream's end, as
    /// [`Self::to_encoded_audio_samples`] explains, so the table cannot give
    /// it. Reads no sample data.
    pub(crate) fn opus_decoded_ranges(
        &self,
        last_packet_samples: u32,
    ) -> Result<Vec<crate::SampleRange>> {
        let (_, leading) = self
            .samples
            .split_last()
            .ok_or_else(|| malformed("audio track contains no samples"))?;
        let mut ranges = self.table_decoded_ranges(leading, OPUS_SAMPLE_RATE)?;
        let start = ranges.last().map_or(0, |range| range.end);
        let end = start
            .checked_add(u64::from(last_packet_samples))
            .ok_or_else(|| limit("audio track timing overflow"))?;
        if end <= start {
            return Err(malformed("audio packet has an empty decoded interval"));
        }
        ranges.push(crate::SampleRange::new(start, end)?);
        Ok(ranges)
    }

    /// The decoded PCM interval of every Vorbis packet, the ones
    /// [`Self::to_encoded_audio_samples`] gives, from the block size each
    /// packet's first byte names. Reads no sample data: the first bytes are
    /// [`Self::vorbis_packet_heads`], which [`crate::WebmDemuxer`] records.
    /// Fails with [`ErrorKind::Unsupported`] for a track that does not record
    /// them.
    pub(crate) fn vorbis_decoded_ranges(&self) -> Result<Vec<crate::SampleRange>> {
        let config = self.vorbis_config()?;
        if self.samples.is_empty() {
            return Err(malformed("audio track contains no samples"));
        }
        if self.vorbis_packet_heads.len() != self.samples.len() {
            return Err(unsupported(
                "a Vorbis track's packet intervals need the first byte of every packet, which \
                 the WebM demuxer records",
            ));
        }
        let block_sizes = self
            .vorbis_packet_heads
            .iter()
            .map(|&head| config.packet_block_size(&[head]))
            .collect::<Result<Vec<_>>>()?;
        VorbisConfig::decoded_ranges(block_sizes)
    }

    /// The decoded PCM interval of every FLAC frame: from the block sizes
    /// [`Self::flac_block_sizes`] records for a WebM track, and otherwise
    /// from the sample table's durations, which an MP4 muxer writes in
    /// samples. Reads no sample data.
    pub(crate) fn flac_decoded_ranges(&self) -> Result<Vec<crate::SampleRange>> {
        let config = self.flac_config()?;
        self.frame_decoded_ranges(
            &self.flac_block_sizes,
            config.sample_rate,
            "a FLAC track records a different number of block sizes than samples",
            FlacConfig::decoded_ranges,
        )
    }

    /// The decoded PCM interval of every ALAC frame: from the lengths
    /// [`Self::alac_frame_lengths`] records for a WebM track, and otherwise
    /// from the sample table's durations, which an MP4 muxer writes in
    /// samples. Reads no sample data.
    pub(crate) fn alac_decoded_ranges(&self) -> Result<Vec<crate::SampleRange>> {
        let config = self.alac_config()?;
        self.frame_decoded_ranges(
            &self.alac_frame_lengths,
            config.sample_rate,
            "an ALAC track records a different number of frame lengths than samples",
            AlacConfig::decoded_ranges,
        )
    }

    /// The decoded PCM interval of every frame of a track whose WebM demuxer
    /// records each frame's length in `lengths`: from those lengths, through
    /// the codec's `decoded_ranges`, and for an MP4 track, which records
    /// none, from the sample table's durations. `mismatch` is the error when
    /// `lengths` does not hold one length per sample.
    fn frame_decoded_ranges<'a>(
        &self,
        lengths: &'a [u32],
        sample_rate: u32,
        mismatch: &'static str,
        decoded_ranges: impl FnOnce(
            std::iter::Copied<std::slice::Iter<'a, u32>>,
        ) -> Result<Vec<crate::SampleRange>>,
    ) -> Result<Vec<crate::SampleRange>> {
        if self.samples.is_empty() {
            return Err(malformed("audio track contains no samples"));
        }
        if lengths.is_empty() {
            return self.table_decoded_ranges(&self.samples, sample_rate);
        }
        if lengths.len() != self.samples.len() {
            return Err(malformed(mismatch));
        }
        decoded_ranges(lengths.iter().copied())
    }

    /// The decoded PCM interval of each of `samples`, the track's leading
    /// samples, from their sample-table durations.
    fn table_decoded_ranges(
        &self,
        samples: &[TrackSample],
        sample_rate: u32,
    ) -> Result<Vec<crate::SampleRange>> {
        let mut decoded_start = 0_u64;
        let mut track_ticks = 0_u64;
        let mut ranges = Vec::with_capacity(samples.len());
        for sample in samples {
            track_ticks = track_ticks
                .checked_add(u64::from(sample.duration))
                .ok_or_else(|| limit("audio track timing overflow"))?;
            let decoded_end = scale_time(track_ticks, self.timescale, sample_rate)?;
            if decoded_end <= decoded_start {
                return Err(malformed("audio packet has an empty decoded interval"));
            }
            ranges.push(crate::SampleRange::new(decoded_start, decoded_end)?);
            decoded_start = decoded_end;
        }
        Ok(ranges)
    }

    /// Converts the track's MP4 edit-list timing to the presentation sample
    /// clock used by [`crate::AudioSampleReader`], including decoder priming
    /// and end padding.
    ///
    /// An MP3 track without an edit list whose first packet is a Xing/Info
    /// frame with a LAME tag ([`Track::mp3_info_frame`]) is trimmed by that
    /// tag. An Opus track without an edit list still has its `dOps` pre-skip
    /// trimmed as priming, and ends where its sample table does: the packets
    /// themselves can decode past that end, which is how a muxer that writes
    /// no edit list trims the stream.
    pub fn audio_timing(&self, movie_timescale: u32) -> Result<AudioTrackTiming> {
        let sample_rate = self.audio_sample_rate()?;
        let decoded_length = scale_time(self.duration, self.timescale, sample_rate)?;
        if self.edits.is_empty() {
            if self.codec == Codec::Mp3
                && let Some(info) = self.mp3_info_frame
            {
                return mp3_info_frame_timing(info, decoded_length);
            }
            if self.codec != Codec::Opus {
                return Ok(AudioTrackTiming::default());
            }
            let priming = self.opus_config()?.pre_skip;
            let length = decoded_length
                .checked_sub(u64::from(priming))
                .filter(|&length| length > 0)
                .ok_or_else(|| malformed("Opus pre-skip covers the whole track"))?;
            return Ok(AudioTrackTiming {
                priming: u32::from(priming),
                padding: 0,
                track_offset: 0,
                edits: vec![AudioEdit {
                    presentation: crate::SampleRange::new(0, length)?,
                    media_start: Some(u64::from(priming)),
                }],
            });
        }
        let mut presentation_start = 0_u64;
        let mut edits = Vec::with_capacity(self.edits.len());
        let mut first_media = None;
        let mut last_media_end = 0_u64;
        for edit in &self.edits {
            if edit.media_rate_integer != 1 || edit.media_rate_fraction != 0 {
                return Err(unsupported(
                    "audio edit rates other than 1.0 are unsupported",
                ));
            }
            let length = scale_time(edit.segment_duration, movie_timescale, sample_rate)?;
            if length == 0 {
                return Err(malformed("audio edit has an empty presentation interval"));
            }
            let presentation_end = presentation_start
                .checked_add(length)
                .ok_or_else(|| limit("audio edit presentation overflow"))?;
            let media_start = if edit.media_time == -1 {
                None
            } else {
                if edit.media_time < 0 {
                    return Err(malformed("audio edit has an invalid negative media time"));
                }
                let start = scale_time(edit.media_time as u64, self.timescale, sample_rate)?;
                let end = start
                    .checked_add(length)
                    .ok_or_else(|| limit("audio edit media range overflow"))?;
                first_media = Some(first_media.map_or(start, |value: u64| value.min(start)));
                last_media_end = last_media_end.max(end);
                Some(start)
            };
            edits.push(AudioEdit {
                presentation: crate::SampleRange::new(presentation_start, presentation_end)?,
                media_start,
            });
            presentation_start = presentation_end;
        }
        let priming = u32::try_from(first_media.unwrap_or(0))
            .map_err(|_| limit("audio priming exceeds the supported range"))?;
        let padding = u32::try_from(decoded_length.saturating_sub(last_media_end))
            .map_err(|_| limit("audio padding exceeds the supported range"))?;
        Ok(AudioTrackTiming {
            priming,
            padding,
            track_offset: 0,
            edits,
        })
    }
}

/// The decoded intervals of `count` packets of `frame` PCM frames each, back
/// to back from zero.
fn fixed_frame_ranges(count: usize, frame: u32) -> Result<Vec<crate::SampleRange>> {
    let frame = u64::from(frame);
    (0..count as u64)
        .map(|index| {
            let start = index
                .checked_mul(frame)
                .ok_or_else(|| limit("audio track timing overflow"))?;
            let end = start
                .checked_add(frame)
                .ok_or_else(|| limit("audio track timing overflow"))?;
            crate::SampleRange::new(start, end)
        })
        .collect()
}

/// The timing a LAME tag gives an MP3 track of `decoded_length` samples
/// whose container declares none: [`crate::Mp3InfoFrame::priming`] and
/// [`crate::Mp3InfoFrame::padding`], which must leave some audio between
/// them.
pub(crate) fn mp3_info_frame_timing(
    info: crate::Mp3InfoFrame,
    decoded_length: u64,
) -> Result<AudioTrackTiming> {
    let (priming, padding) = (info.priming(), info.padding());
    if u64::from(priming) + u64::from(padding) >= decoded_length {
        return Err(malformed(
            "MP3 LAME tag delay and padding cover the whole track",
        ));
    }
    Ok(AudioTrackTiming {
        priming,
        padding,
        ..AudioTrackTiming::default()
    })
}

/// A [`SampleProvider`] that reads a video track's compressed bytes from a
/// [`ByteSource`] on demand, holding only `track`'s index (and whatever `S`
/// itself caches) rather than every sample's bytes.
///
/// Built from a container-neutral [`Track`] index, so it works over MP4 and
/// WebM alike.
///
/// `S::read_at`'s future must resolve the first time it is polled: this
/// provider is used from [`ExactFrameReader::get`][crate::codec::ExactFrameReader::get],
/// which is synchronous, so [`Self::read`] polls the read once and reports
/// [`ErrorKind::Unsupported`] rather than blocking if the source does not
/// finish immediately. [`MemorySource`][crate::io::MemorySource] and a
/// [`CachingByteSource`][crate::io::CachingByteSource] wrapping one both
/// satisfy this; a source that genuinely waits on I/O (a network fetch, for
/// example) needs its own asynchronous reader rather than this provider.
///
/// `S` must be `Send` so the provider - and a reader built over it - can be
/// moved to a decode thread, matching [`SampleProvider`]'s own requirement.
pub struct TrackSampleProvider<S> {
    track: Track,
    source: S,
    presentation_index_by_decode: Vec<u64>,
}

impl<S: ByteSource + Send> TrackSampleProvider<S> {
    /// Fails if `track` is not a video track; reads no sample data.
    pub fn new(track: Track, source: S) -> Result<Self> {
        if track.kind != TrackKind::Video {
            return Err(unsupported("a sample provider requires a video track"));
        }
        let presentation_index_by_decode = track.presentation_index_by_decode()?;
        Ok(Self {
            track,
            source,
            presentation_index_by_decode,
        })
    }

    pub fn track(&self) -> &Track {
        &self.track
    }

    pub fn source(&self) -> &S {
        &self.source
    }

    pub fn into_source(self) -> S {
        self.source
    }
}

impl<S: ByteSource + Send> SampleProvider for TrackSampleProvider<S> {
    fn len(&self) -> usize {
        self.track.samples.len()
    }

    fn is_random_access(&self, decode_index: usize) -> bool {
        self.track.samples[decode_index].is_sync
    }

    fn presentation_index(&self, decode_index: usize) -> FrameIndex {
        FrameIndex(self.presentation_index_by_decode[decode_index])
    }

    fn read(&self, decode_index: usize) -> Result<Cow<'_, [u8]>> {
        read_sample_now(
            &self.track,
            &self.source,
            decode_index,
            "TrackSampleProvider",
        )
        .map(Cow::Owned)
    }
}

/// An [`AudioPacketProvider`] that reads an AAC, Vorbis, FLAC, ALAC, MP3, AC-3
/// or PCM track's compressed packets from a [`ByteSource`] on demand, holding
/// only `track`'s index (and whatever `S` itself caches) rather than every
/// packet's bytes.
///
/// The audio counterpart of [`TrackSampleProvider`], with the same requirement
/// that `S::read_at`'s future resolve the first time it is polled: a source
/// that suspends makes [`Self::read`] report [`ErrorKind::Unsupported`]
/// rather than block.
///
/// [`Self::new`] builds the whole index without reading any packet. An AAC
/// packet's decoded interval comes from the track's sample durations, an MP3
/// packet's from its frame length or the sample durations, and a
/// Vorbis packet's from the block sizes of it and the packet before it, which
/// [`Track::vorbis_packet_heads`] names. A FLAC frame's is its block size,
/// from the sample durations or [`Track::flac_block_sizes`], an ALAC frame's
/// its length, from the sample durations or [`Track::alac_frame_lengths`], an
/// AC-3 packet's one sync frame of [`crate::AC3_FRAME_SAMPLES`], and a PCM
/// packet's is its size in frames. An Opus packet's interval is in its
/// own table-of-contents byte, which only the packet has, so Opus tracks use
/// [`crate::TrackSampleLoader::opus_packet_provider`] or
/// [`Track::to_encoded_audio_samples`]; [`Self::new`] rejects them.
pub struct TrackAudioPacketProvider<S> {
    track: Track,
    source: S,
    decoded_ranges: Vec<crate::SampleRange>,
}

impl<S: ByteSource + Send> TrackAudioPacketProvider<S> {
    /// Fails if `track` is not an AAC, Vorbis, FLAC, ALAC, MP3, AC-3 or PCM audio
    /// track; reads no packet data.
    pub fn new(track: Track, source: S) -> Result<Self> {
        if track.kind != TrackKind::Audio
            || !matches!(
                track.codec,
                Codec::Aac
                    | Codec::Vorbis
                    | Codec::Flac
                    | Codec::Alac
                    | Codec::Mp3
                    | Codec::Ac3
                    | Codec::Pcm
            )
        {
            return Err(unsupported(
                "an on-demand audio packet provider requires an AAC, Vorbis, FLAC, ALAC, MP3, AC-3 \
                 or PCM audio track",
            ));
        }
        if track.samples.is_empty() {
            return Err(malformed("audio track contains no samples"));
        }
        let decoded_ranges = match track.codec {
            Codec::Vorbis => track.vorbis_decoded_ranges()?,
            Codec::Flac => track.flac_decoded_ranges()?,
            Codec::Alac => track.alac_decoded_ranges()?,
            Codec::Mp3 => track.mp3_decoded_ranges()?,
            Codec::Pcm => track.pcm_decoded_ranges()?,
            Codec::Ac3 => track.ac3_decoded_ranges()?,
            _ => track.aac_decoded_ranges(track.audio_sample_rate()?)?,
        };
        Ok(Self {
            track,
            source,
            decoded_ranges,
        })
    }

    pub fn track(&self) -> &Track {
        &self.track
    }

    pub fn source(&self) -> &S {
        &self.source
    }

    pub fn into_source(self) -> S {
        self.source
    }
}

impl<S: ByteSource + Send> AudioPacketProvider for TrackAudioPacketProvider<S> {
    fn len(&self) -> usize {
        self.decoded_ranges.len()
    }

    fn decoded_range(&self, index: usize) -> crate::SampleRange {
        self.decoded_ranges[index]
    }

    fn read(&self, index: usize) -> Result<Cow<'_, [u8]>> {
        read_sample_now(&self.track, &self.source, index, "TrackAudioPacketProvider")
            .map(Cow::Owned)
    }
}

/// Polls a future once and returns its value if it was ready, without
/// blocking or spinning. Every `ByteSource` this crate ships resolves on its
/// first poll; this is how a synchronous caller, such as
/// [`TrackSampleProvider::read`], drives one without an async runtime.
fn poll_once<T>(future: impl Future<Output = T>) -> Option<T> {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match future.as_mut().poll(&mut context) {
        std::task::Poll::Ready(value) => Some(value),
        std::task::Poll::Pending => None,
    }
}

/// Reads sample `index` of `track` from `source` for a synchronous provider,
/// which `provider` names in the error a source that suspends gets.
fn read_sample_now<S: ByteSource>(
    track: &Track,
    source: &S,
    index: usize,
    provider: &str,
) -> Result<Vec<u8>> {
    let size = track
        .samples
        .get(index)
        .ok_or_else(|| invalid("sample index is out of range"))?
        .size as usize;
    let mut data = vec![0_u8; size];
    poll_once(track.read_sample_into(source, index, &mut data)).ok_or_else(|| {
        unsupported(format!(
            "{provider} requires a byte source whose reads complete synchronously; \
             it cannot drive one that suspends"
        ))
    })??;
    Ok(data)
}

pub(crate) async fn read_exact<S: ByteSource + ?Sized>(
    source: &S,
    mut offset: u64,
    mut output: &mut [u8],
) -> Result<()> {
    while !output.is_empty() {
        let read = source.read_at(offset, output).await?;
        if read == 0 {
            return Err(malformed("unexpected end of media source"));
        }
        offset = offset
            .checked_add(read as u64)
            .ok_or_else(|| malformed("read offset overflow"))?;
        output = &mut output[read..];
    }
    Ok(())
}

pub(crate) fn scale_time(value: u64, source_timescale: u32, destination_rate: u32) -> Result<u64> {
    if source_timescale == 0 || destination_rate == 0 {
        return Err(malformed("media timescale and sample rate must be nonzero"));
    }
    let numerator = u128::from(value)
        .checked_mul(u128::from(destination_rate))
        .ok_or_else(|| limit("media time scaling overflow"))?;
    let rounded = numerator
        .checked_add(u128::from(source_timescale) / 2)
        .ok_or_else(|| limit("media time rounding overflow"))?
        / u128::from(source_timescale);
    u64::try_from(rounded).map_err(|_| limit("scaled media time cannot be represented"))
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
