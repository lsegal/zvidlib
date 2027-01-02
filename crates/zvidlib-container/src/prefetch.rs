//! Non-blocking access to a track's compressed samples over a [`ByteSource`]
//! whose reads genuinely suspend, such as a browser `fetch` or HTTP range
//! request (issue #672).
//!
//! [`TrackSampleProvider`] reads through its source from inside
//! [`ExactFrameReader::get`], which is synchronous, so it can only drive a
//! source that resolves on the first poll. This module splits the read in two
//! instead. A [`TrackSampleLoader`] owns the track's index and the source, and
//! loads samples asynchronously into a byte-budgeted cache. The providers it
//! hands out answer a reader's synchronous reads from that cache alone and
//! report [`ErrorKind::WouldBlock`] for a sample that is not loaded yet rather
//! than blocking. A provider remembers every sample it was asked for and did
//! not have, so the caller awaits [`TrackSampleLoader::load_missing`] and asks
//! again:
//!
//! ```ignore
//! let frame = loop {
//!     match reader.get(frame_index, &cancellation) {
//!         Err(error) if error.kind() == ErrorKind::WouldBlock => {
//!             loader.load_missing().await?;
//!         }
//!         result => break result?,
//!     }
//! };
//! ```
//!
//! Both readers leave their state resumable when a provider read fails, so the
//! retry carries on from the sample that was missing rather than decoding the
//! run again from its random-access point. Loading the run a request needs
//! before making it turns those per-sample round trips into one batch:
//! [`ExactFrameReader::decode_positions_for`] and
//! [`AudioSampleReader::packets_for_range`] name it, and
//! [`TrackSampleLoader::load`] loads it together with a playback readahead.
//!
//! [`TrackSampleProvider`]: crate::track::TrackSampleProvider
//! [`ExactFrameReader::get`]: crate::codec::ExactFrameReader::get
//! [`ExactFrameReader::decode_positions_for`]: crate::codec::ExactFrameReader::decode_positions_for
//! [`AudioSampleReader::packets_for_range`]: crate::audio::AudioSampleReader::packets_for_range

use crate::audio::AudioPacketProvider;
use crate::codec::{SampleProvider, TrackKind};
use crate::io::ByteSource;
use crate::media::Codec;
use crate::timeline::{FrameIndex, SampleRange};
use crate::track::{Track, TrackSample, read_exact};
use crate::{Error, ErrorKind, Result};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard};

/// The most bytes one coalesced read of adjacent samples asks the source for.
///
/// Adjacent samples are fetched together so a run costs one range request
/// rather than one per sample, but a single unbounded request would delay the
/// first sample of the run behind the whole of it.
const MAX_COALESCED_READ_BYTES: u64 = 4 * 1024 * 1024;

/// The most bytes between two samples that a coalesced read reads through and
/// discards rather than splitting into two requests.
///
/// A WebM stores each sample in a block of its own, so a few header bytes
/// separate every sample from the next, and the blocks of other tracks lie
/// between a track's samples wherever the file interleaves them. Reading
/// through a gap this small costs less than another round trip to the source
/// (issue #685).
const MAX_COALESCED_GAP_BYTES: u64 = 16 * 1024;

/// Loads a track's compressed samples from a [`ByteSource`] asynchronously,
/// ahead of the synchronous readers that decode them.
///
/// The loader holds the track's index, the source and a cache of loaded
/// samples bounded by `budget_bytes`, evicting the least recently used
/// samples once it is full. [`Self::sample_provider`] and
/// [`Self::audio_packet_provider`] build providers that share the cache, for
/// [`ExactFrameReader::from_provider`] and
/// [`AudioSampleReader::from_provider`]. Those providers never touch the
/// source themselves, so `S` need not be `Send` and its reads may suspend for
/// as long as they like: a browser `fetch` is the case this exists for.
///
/// [`ExactFrameReader::from_provider`]: crate::codec::ExactFrameReader::from_provider
/// [`AudioSampleReader::from_provider`]: crate::audio::AudioSampleReader::from_provider
pub struct TrackSampleLoader<S> {
    track: Track,
    source: S,
    cache: SharedCache,
    /// The cache key of the track's first sample: loaders sharing a cache key
    /// their samples from different bases, so their keys never meet.
    base: usize,
}

/// A byte-budgeted cache of compressed samples that several
/// [`TrackSampleLoader`]s can share, so loaders over different parts of one
/// track - a lazily indexed WebM's cue spans (issue #692) - hold no more
/// between them than one budget allows.
#[derive(Clone)]
pub struct SampleCache(SharedCache);

impl SampleCache {
    pub fn new(budget_bytes: u64) -> Self {
        Self(SharedCache::new(budget_bytes))
    }

    pub fn budget_bytes(&self) -> u64 {
        self.0.budget_bytes
    }

    /// The compressed bytes every loader sharing the cache holds now, which
    /// never exceeds [`Self::budget_bytes`].
    pub fn resident_bytes(&self) -> u64 {
        self.0.lock().resident_bytes
    }
}

impl<S: ByteSource> TrackSampleLoader<S> {
    /// Fails if `budget_bytes` cannot hold the track's largest sample, which
    /// could then never be loaded. Reads no sample data.
    pub fn new(track: Track, source: S, budget_bytes: u64) -> Result<Self> {
        Self::with_cache(track, source, &SampleCache::new(budget_bytes), 0)
    }

    /// A loader for `track` that loads into `cache`, keying its samples from
    /// `base`. Loaders sharing a cache key their samples from bases far enough
    /// apart that their keys never meet: one loader's `base` plus its sample
    /// count at most the next one's `base`.
    ///
    /// Fails if the cache's budget cannot hold the track's largest sample.
    /// Reads no sample data.
    pub fn with_cache(track: Track, source: S, cache: &SampleCache, base: usize) -> Result<Self> {
        let largest = track
            .samples
            .iter()
            .map(|sample| u64::from(sample.size))
            .max()
            .ok_or_else(|| invalid("an on-demand sample loader requires a nonempty track"))?;
        if cache.budget_bytes() < largest {
            return Err(limit(
                "the sample cache budget cannot hold the track's largest sample",
            ));
        }
        Ok(Self {
            track,
            source,
            cache: cache.0.clone(),
            base,
        })
    }

    /// The cache this loader loads into, to share with another.
    pub fn cache(&self) -> SampleCache {
        SampleCache(self.cache.clone())
    }

    /// Adds samples to the end of the track, as indexing more of it finds
    /// them (issue #692). A provider built before keeps the samples it had;
    /// one built after has these too. Fails, adding none, if the budget cannot
    /// hold the largest of them.
    pub fn append(&mut self, samples: &[TrackSample]) -> Result<()> {
        if samples
            .iter()
            .any(|sample| u64::from(sample.size) > self.cache.budget_bytes)
        {
            return Err(limit(
                "the sample cache budget cannot hold the track's largest sample",
            ));
        }
        self.track.samples.extend_from_slice(samples);
        Ok(())
    }

    pub fn track(&self) -> &Track {
        &self.track
    }

    pub fn source(&self) -> &S {
        &self.source
    }

    /// A [`SampleProvider`] for a video track, answering from this loader's
    /// cache. Fails if the track is not a video track.
    pub fn sample_provider(&self) -> Result<PrefetchedSampleProvider> {
        if self.track.kind != TrackKind::Video {
            return Err(unsupported("a sample provider requires a video track"));
        }
        Ok(PrefetchedSampleProvider {
            presentation_index_by_decode: self.track.presentation_index_by_decode()?,
            random_access: self
                .track
                .samples
                .iter()
                .map(|sample| sample.is_sync)
                .collect(),
            cache: self.cache.clone(),
            base: self.base,
        })
    }

    /// An [`AudioPacketProvider`] for an audio track, answering from this
    /// loader's cache, with `decoded_ranges` giving each packet's decoded
    /// interval in decode order.
    ///
    /// The intervals are the caller's because how they are known without
    /// reading every packet depends on the codec, as [`AudioPacketProvider`]
    /// explains. An AAC track should use [`Self::aac_packet_provider`], an
    /// Opus track [`Self::opus_packet_provider`], a Vorbis track
    /// [`Self::vorbis_packet_provider`], a FLAC track
    /// [`Self::flac_packet_provider`], an ALAC track
    /// [`Self::alac_packet_provider`], an MP3 track
    /// [`Self::mp3_packet_provider`] and an AC-3 or E-AC-3 track
    /// [`Self::ac3_packet_provider`], which derive them for the codec.
    /// Fails if the track is not an audio track or `decoded_ranges` does not
    /// have one interval per sample.
    pub fn audio_packet_provider(
        &self,
        decoded_ranges: Vec<SampleRange>,
    ) -> Result<PrefetchedAudioPacketProvider> {
        if self.track.kind != TrackKind::Audio {
            return Err(unsupported(
                "an audio packet provider requires an audio track",
            ));
        }
        if decoded_ranges.len() != self.track.samples.len() {
            return Err(invalid(
                "an audio packet provider needs one decoded interval per sample",
            ));
        }
        Ok(PrefetchedAudioPacketProvider {
            decoded_ranges,
            duration_check: DurationCheck::None,
            cache: self.cache.clone(),
            base: self.base,
        })
    }

    /// An [`AudioPacketProvider`] for an Opus track whose packets' decoded
    /// intervals the caller gives, one per sample in decode order, as
    /// [`Self::opus_packet_provider`] would derive them from the whole
    /// track's sample table: for a track only part of whose table is known
    /// yet (issue #692). Each packet is checked against its interval as
    /// playback reaches it, exactly as there. Reads no packet data. Fails if
    /// the track is not an Opus audio track or `decoded_ranges` does not have
    /// one interval per sample.
    pub fn opus_packet_provider_with_ranges(
        &self,
        decoded_ranges: Vec<SampleRange>,
    ) -> Result<PrefetchedAudioPacketProvider> {
        if self.track.kind != TrackKind::Audio || self.track.codec != Codec::Opus {
            return Err(unsupported(
                "an Opus audio packet provider requires an Opus audio track",
            ));
        }
        let mut provider = self.audio_packet_provider(decoded_ranges)?;
        provider.duration_check = DurationCheck::Opus;
        Ok(provider)
    }

    /// An [`AudioPacketProvider`] for an Opus track, answering from this
    /// loader's cache, without reading every packet to learn its interval.
    ///
    /// Each packet's decoded interval is its sample-table duration, except
    /// the last packet's, which comes from its own table of contents: a muxer
    /// trims the stream's end by shortening that duration. Only that packet's
    /// first two bytes are read here. The table is then checked a packet at a
    /// time, as playback reaches each one: a packet whose table of contents
    /// disagrees with its duration is read as [`ErrorKind::MalformedMedia`],
    /// so a track whose intervals would differ from the ones
    /// [`Track::to_encoded_audio_samples`] gives is refused rather than
    /// played out of time. Fails if the track is not an Opus audio track.
    pub async fn opus_packet_provider(&self) -> Result<PrefetchedAudioPacketProvider> {
        if self.track.kind != TrackKind::Audio || self.track.codec != Codec::Opus {
            return Err(unsupported(
                "an Opus audio packet provider requires an Opus audio track",
            ));
        }
        // `new` refuses an empty track.
        let last_index = self.track.samples.len() - 1;
        let last = &self.track.samples[last_index];
        let mut head = [0_u8; 2];
        let head = &mut head[..(last.size as usize).min(2)];
        self.track
            .read_sample_head(&self.source, last_index, head)
            .await?;
        let decoded_ranges = self
            .track
            .opus_decoded_ranges(crate::opus::opus_packet_samples(head)?)?;
        self.opus_packet_provider_with_ranges(decoded_ranges)
    }

    /// An [`AudioPacketProvider`] for an AAC track, answering from this
    /// loader's cache, with each packet's decoded interval taken from the
    /// track's sample durations.
    ///
    /// The intervals are the ones [`TrackAudioPacketProvider`] and
    /// [`Track::to_encoded_audio_samples`] give the same track, and
    /// building them reads no packet data. Fails if the track is not an AAC
    /// audio track: Opus tracks use [`Self::opus_packet_provider`], and Vorbis
    /// tracks [`Self::vorbis_packet_provider`].
    ///
    /// [`TrackAudioPacketProvider`]: crate::track::TrackAudioPacketProvider
    pub fn aac_packet_provider(&self) -> Result<PrefetchedAudioPacketProvider> {
        if self.track.kind != TrackKind::Audio || self.track.codec != Codec::Aac {
            return Err(unsupported(
                "an AAC audio packet provider requires an AAC audio track",
            ));
        }
        let decoded_ranges = self
            .track
            .aac_decoded_ranges(self.track.audio_sample_rate()?)?;
        self.audio_packet_provider(decoded_ranges)
    }

    /// An [`AudioPacketProvider`] for a FLAC track, answering from this
    /// loader's cache, with each frame's decoded interval its block size: the
    /// sample durations of an MP4 track, or the block sizes a WebM track
    /// records as [`Track::flac_block_sizes`]. The intervals are the ones
    /// [`Track::to_encoded_audio_samples`] gives, and building them reads no
    /// packet data. Fails if the track is not a FLAC audio track.
    pub fn flac_packet_provider(&self) -> Result<PrefetchedAudioPacketProvider> {
        if self.track.kind != TrackKind::Audio || self.track.codec != Codec::Flac {
            return Err(unsupported(
                "a FLAC audio packet provider requires a FLAC audio track",
            ));
        }
        let decoded_ranges = self.track.flac_decoded_ranges()?;
        self.audio_packet_provider(decoded_ranges)
    }

    /// An [`AudioPacketProvider`] for an ALAC track, answering from this
    /// loader's cache, with each frame's decoded interval its length: the
    /// sample durations of an MP4 track, or the lengths a WebM track records
    /// as [`Track::alac_frame_lengths`]. The intervals are the ones
    /// [`Track::to_encoded_audio_samples`] gives, and building them reads no
    /// packet data. Fails if the track is not an ALAC audio track.
    pub fn alac_packet_provider(&self) -> Result<PrefetchedAudioPacketProvider> {
        if self.track.kind != TrackKind::Audio || self.track.codec != Codec::Alac {
            return Err(unsupported(
                "an ALAC audio packet provider requires an ALAC audio track",
            ));
        }
        let decoded_ranges = self.track.alac_decoded_ranges()?;
        self.audio_packet_provider(decoded_ranges)
    }

    /// An [`AudioPacketProvider`] for an MP3 track, answering from this
    /// loader's cache, with each packet's decoded interval taken from its
    /// frame length or the track's sample durations, as
    /// [`Track::to_encoded_audio_samples`] gives them. Reads no packet data.
    /// Fails if the track is not an MP3 audio track.
    pub fn mp3_packet_provider(&self) -> Result<PrefetchedAudioPacketProvider> {
        if self.track.kind != TrackKind::Audio || self.track.codec != Codec::Mp3 {
            return Err(unsupported(
                "an MP3 audio packet provider requires an MP3 audio track",
            ));
        }
        let decoded_ranges = self.track.mp3_decoded_ranges()?;
        self.audio_packet_provider(decoded_ranges)
    }

    /// An [`AudioPacketProvider`] for a PCM track, answering from this
    /// loader's cache, with each packet's decoded interval its size in
    /// frames: the intervals [`Track::to_encoded_audio_samples`] gives, from
    /// the index alone. Fails if the track is not a PCM audio track.
    pub fn pcm_packet_provider(&self) -> Result<PrefetchedAudioPacketProvider> {
        if self.track.kind != TrackKind::Audio || self.track.codec != Codec::Pcm {
            return Err(unsupported(
                "a PCM audio packet provider requires a PCM audio track",
            ));
        }
        let decoded_ranges = self.track.pcm_decoded_ranges()?;
        self.audio_packet_provider(decoded_ranges)
    }

    /// An [`AudioPacketProvider`] for an AC-3 or E-AC-3 track, answering
    /// from this loader's cache, without reading every packet to learn its
    /// interval.
    ///
    /// An AC-3 sync frame always decodes to 1536 samples, and an E-AC-3 one
    /// to 256, 512, 768 or 1536, which its header names. Encoders keep that
    /// count the same for the whole stream, so only the first packet is read
    /// here, and every packet's interval is the samples it decodes to. The
    /// rest are checked a packet at a time, as playback reaches each one: a
    /// packet whose sync frames decode to a different count is read as
    /// [`ErrorKind::MalformedMedia`], so a track whose intervals would differ
    /// from the ones [`Track::to_encoded_audio_samples`] gives is refused
    /// rather than played out of time. Fails if the track is not an AC-3 or
    /// E-AC-3 audio track.
    pub async fn ac3_packet_provider(&self) -> Result<PrefetchedAudioPacketProvider> {
        if self.track.kind != TrackKind::Audio
            || !matches!(self.track.codec, Codec::Ac3 | Codec::Eac3)
        {
            return Err(unsupported(
                "an AC-3 audio packet provider requires an AC-3 or E-AC-3 audio track",
            ));
        }
        // `new` refuses an empty track.
        let first = &self.track.samples[0];
        let size = first.size as usize;
        if size > crate::ac3::MAX_AC3_CONFIG_PACKET_BYTES {
            return Err(Error::new(
                ErrorKind::MalformedMedia,
                "AC-3 packet is larger than any sync frames hold",
            ));
        }
        let mut packet = vec![0_u8; size];
        self.track
            .read_sample_into(&self.source, 0, &mut packet)
            .await?;
        let frame = u64::from(crate::ac3::ac3_packet_samples(&packet)?);
        let decoded_ranges = (0..self.track.samples.len() as u64)
            .map(|index| {
                let start = index
                    .checked_mul(frame)
                    .ok_or_else(|| limit("audio track timing overflow"))?;
                SampleRange::new(start, start + frame)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut provider = self.audio_packet_provider(decoded_ranges)?;
        provider.duration_check = DurationCheck::Ac3;
        Ok(provider)
    }

    /// An [`AudioPacketProvider`] for a Vorbis track, answering from this
    /// loader's cache, without reading any packet to learn its interval.
    ///
    /// A Vorbis packet decodes to a quarter of its block size plus a quarter
    /// of the previous packet's, and its block size is named by the mode
    /// number in its first byte. [`crate::WebmDemuxer`] reads that byte while
    /// scanning each block's header and records it as
    /// [`Track::vorbis_packet_heads`], so the intervals - the ones
    /// [`Track::to_encoded_audio_samples`] gives - come from the index
    /// alone, and a seek needs no earlier packet. Fails if the track is not a
    /// Vorbis audio track, or does not record its packets' first bytes.
    pub fn vorbis_packet_provider(&self) -> Result<PrefetchedAudioPacketProvider> {
        if self.track.kind != TrackKind::Audio || self.track.codec != Codec::Vorbis {
            return Err(unsupported(
                "a Vorbis audio packet provider requires a Vorbis audio track",
            ));
        }
        let decoded_ranges = self.track.vorbis_decoded_ranges()?;
        self.audio_packet_provider(decoded_ranges)
    }

    /// The smallest budget an [`AudioSampleReader`] over `packets`, decoding
    /// `preroll_packets` packets ahead of the first one a request needs, can
    /// make progress through: the largest run of a packet that decodes
    /// samples together with its preroll packets.
    ///
    /// The reader keeps nothing it decodes as preroll, nor a packet that
    /// decodes no samples, so a request that resets the decoder must find its
    /// first packet and every preroll packet before it loaded at once. With
    /// less than this, the loader loads the same prefix of such a run on
    /// every [`Self::load`] and the reader reports
    /// [`ErrorKind::WouldBlock`] for the rest of it each time (issue #694).
    ///
    /// [`AudioSampleReader`]: crate::audio::AudioSampleReader
    pub fn audio_budget_floor(
        &self,
        packets: &PrefetchedAudioPacketProvider,
        preroll_packets: usize,
    ) -> u64 {
        let mut prefix = Vec::with_capacity(self.track.samples.len() + 1);
        prefix.push(0_u64);
        for sample in &self.track.samples {
            prefix.push(prefix[prefix.len() - 1] + u64::from(sample.size));
        }
        (0..packets.len())
            .filter(|&index| !packets.decoded_range(index).is_empty())
            .map(|index| prefix[index + 1] - prefix[index.saturating_sub(preroll_packets)])
            .max()
            .unwrap_or(0)
    }

    /// Fails with [`ErrorKind::ResourceLimit`] if the budget is below
    /// [`Self::audio_budget_floor`], so a reader over `packets` could never
    /// load the packets one of its requests decodes. Reads no packet data.
    pub fn check_audio_budget(
        &self,
        packets: &PrefetchedAudioPacketProvider,
        preroll_packets: usize,
    ) -> Result<()> {
        if self.cache.budget_bytes < self.audio_budget_floor(packets, preroll_packets) {
            return Err(limit(
                "the sample cache budget cannot hold an audio packet together with its preroll \
                 packets",
            ));
        }
        Ok(())
    }

    /// Loads every sample in `required` that is not already loaded, then up
    /// to `readahead` samples after it, as far as the budget allows.
    ///
    /// `required` is clamped to the track. Adjacent samples stored together,
    /// or separated only by a few kilobytes such as a WebM's block headers,
    /// are read together. The samples loaded here are the most recently used,
    /// so making room for them evicts other samples first.
    ///
    /// A `required` run larger than the whole budget - the walk to a frame
    /// deep inside a long group of pictures - is loaded from its start for as
    /// far as it fits, with no readahead. The reader decodes that much, reports
    /// [`ErrorKind::WouldBlock`] for the next sample, and resumes from there,
    /// so the run streams through the budget over several loads rather than
    /// having to fit in it at once.
    pub async fn load(&self, required: Range<usize>, readahead: usize) -> Result<()> {
        let len = self.track.samples.len();
        let required_end = required.end.min(len);
        let start = required.start.min(required_end);
        let mut batch_bytes = 0_u64;
        let mut end = start;
        while end < len && (end < required_end || end - required_end < readahead) {
            let size = u64::from(self.track.samples[end].size);
            if batch_bytes + size > self.cache.budget_bytes {
                break;
            }
            batch_bytes += size;
            end += 1;
        }
        self.fetch(start..end).await
    }

    /// Loads every sample a provider was asked for and did not have since the
    /// last call, returning how many that was.
    ///
    /// This is what a caller awaits after a reader reports
    /// [`ErrorKind::WouldBlock`], before asking the reader again.
    pub async fn load_missing(&self) -> Result<usize> {
        let missing = self.take_missing();
        let count = missing.len();
        let mut indexes = missing.into_iter().peekable();
        while let Some(start) = indexes.next() {
            let mut end = start + 1;
            while indexes.next_if_eq(&end).is_some() {
                end += 1;
            }
            self.load(start..end, 0).await?;
        }
        Ok(count)
    }

    /// Forgets the samples providers have reported missing, as a seek does:
    /// what the old position needed is no longer worth loading.
    pub fn clear_missing(&self) {
        self.take_missing();
    }

    /// Takes the decode indexes of this loader's samples that providers have
    /// reported missing, leaving those of any other loader sharing the cache.
    fn take_missing(&self) -> Vec<usize> {
        let mut cache = self.cache.lock();
        let own: Vec<usize> = cache
            .missing
            .range(self.base..self.base + self.track.samples.len())
            .copied()
            .collect();
        for key in &own {
            cache.missing.remove(key);
        }
        own.into_iter().map(|key| key - self.base).collect()
    }

    pub fn is_loaded(&self, decode_index: usize) -> bool {
        self.cache
            .lock()
            .samples
            .contains_key(&(self.base + decode_index))
    }

    /// The compressed bytes currently held, which never exceeds
    /// [`Self::budget_bytes`]: by every loader sharing the cache.
    pub fn resident_bytes(&self) -> u64 {
        self.cache.lock().resident_bytes
    }

    pub fn budget_bytes(&self) -> u64 {
        self.cache.budget_bytes
    }

    /// Loads the samples of `range` that are not resident and marks the rest
    /// as just used, in order, so the whole range ends up the most recent.
    ///
    /// The cache is never locked across a read, so a provider can still
    /// answer a reader while a load is waiting on the source.
    async fn fetch(&self, range: Range<usize>) -> Result<()> {
        let samples = &self.track.samples;
        let mut index = range.start;
        while index < range.end {
            if self.cache.lock().touch(self.base + index) {
                index += 1;
                continue;
            }
            // A sample gathered from pieces, as an MPEG-TS sample is, is read
            // on its own.
            if self.track.sample_layout.is_some() {
                let mut bytes = vec![0_u8; samples[index].size as usize];
                self.track
                    .read_sample_into(&self.source, index, &mut bytes)
                    .await?;
                self.cache
                    .lock()
                    .insert(self.base + index, Arc::from(bytes));
                index += 1;
                continue;
            }
            let offset = samples[index].offset;
            let mut run_end = index + 1;
            // The bytes from the run's first sample to the end of its last.
            let mut run_bytes = u64::from(samples[index].size);
            while run_end < range.end && !self.is_loaded(run_end) {
                let next = &samples[run_end];
                let Some(gap) = next.offset.checked_sub(offset + run_bytes) else {
                    break;
                };
                let next_bytes = run_bytes + gap + u64::from(next.size);
                if gap > MAX_COALESCED_GAP_BYTES || next_bytes > MAX_COALESCED_READ_BYTES {
                    break;
                }
                run_bytes = next_bytes;
                run_end += 1;
            }
            let mut bytes = vec![
                0_u8;
                usize::try_from(run_bytes).map_err(|_| limit(
                    "coalesced sample read cannot be represented"
                ))?
            ];
            read_exact(&self.source, offset, &mut bytes).await?;
            let mut cache = self.cache.lock();
            for (decode_index, sample) in samples.iter().enumerate().take(run_end).skip(index) {
                let start = (sample.offset - offset) as usize;
                cache.insert(
                    self.base + decode_index,
                    Arc::from(&bytes[start..start + sample.size as usize]),
                );
            }
            index = run_end;
        }
        Ok(())
    }
}

/// A [`SampleProvider`] that answers from a [`TrackSampleLoader`]'s cache and
/// reports [`ErrorKind::WouldBlock`] for a sample that is not loaded yet.
pub struct PrefetchedSampleProvider {
    presentation_index_by_decode: Vec<u64>,
    random_access: Vec<bool>,
    cache: SharedCache,
    /// The cache key of the first sample; see [`TrackSampleLoader::with_cache`].
    base: usize,
}

impl SampleProvider for PrefetchedSampleProvider {
    fn len(&self) -> usize {
        self.random_access.len()
    }

    fn is_random_access(&self, decode_index: usize) -> bool {
        self.random_access[decode_index]
    }

    fn presentation_index(&self, decode_index: usize) -> FrameIndex {
        FrameIndex(self.presentation_index_by_decode[decode_index])
    }

    fn read(&self, decode_index: usize) -> Result<Cow<'_, [u8]>> {
        if decode_index >= self.len() {
            return Err(invalid("sample index is out of range"));
        }
        self.cache.read(self.base + decode_index)
    }
}

/// An [`AudioPacketProvider`] that answers from a [`TrackSampleLoader`]'s
/// cache and reports [`ErrorKind::WouldBlock`] for a packet that is not
/// loaded yet.
pub struct PrefetchedAudioPacketProvider {
    decoded_ranges: Vec<SampleRange>,
    /// How each packet's own duration is checked against its interval, which
    /// came from the sample table or the track's first packet.
    duration_check: DurationCheck,
    cache: SharedCache,
    /// The cache key of the first packet; see [`TrackSampleLoader::with_cache`].
    base: usize,
}

impl AudioPacketProvider for PrefetchedAudioPacketProvider {
    fn len(&self) -> usize {
        self.decoded_ranges.len()
    }

    fn decoded_range(&self, index: usize) -> SampleRange {
        self.decoded_ranges[index]
    }

    fn read(&self, index: usize) -> Result<Cow<'_, [u8]>> {
        if index >= self.len() {
            return Err(invalid("sample index is out of range"));
        }
        let packet = self.cache.read(self.base + index)?;
        let expected = self.decoded_ranges[index].len();
        match self.duration_check {
            DurationCheck::None => {}
            DurationCheck::Opus => {
                if u64::from(crate::opus::opus_packet_samples(&packet)?) != expected {
                    return Err(Error::new(
                        ErrorKind::MalformedMedia,
                        "an Opus packet's duration disagrees with the track's sample table",
                    ));
                }
            }
            DurationCheck::Ac3 => {
                if u64::from(crate::ac3::ac3_packet_samples(&packet)?) != expected {
                    return Err(Error::new(
                        ErrorKind::MalformedMedia,
                        "an AC-3 packet decodes to a different number of samples than the \
                         track's first packet",
                    ));
                }
            }
        }
        Ok(packet)
    }
}

/// How a [`PrefetchedAudioPacketProvider`] checks a packet's own duration
/// against the interval it was given, as playback reaches the packet.
#[derive(Clone, Copy)]
enum DurationCheck {
    /// The intervals are exact; nothing is checked.
    None,
    /// An Opus packet's table of contents must agree with its interval.
    Opus,
    /// An AC-3 or E-AC-3 packet's sync frames must decode to its interval.
    Ac3,
}

/// The cache a [`TrackSampleLoader`] fills and its providers read, shared
/// between them.
#[derive(Clone)]
struct SharedCache {
    state: Arc<Mutex<CacheState>>,
    budget_bytes: u64,
}

struct CacheState {
    /// Loaded samples by decode index, with the use they were last touched at.
    samples: HashMap<usize, (Arc<[u8]>, u64)>,
    /// The same samples by the use they were last touched at, oldest first.
    by_use: BTreeMap<u64, usize>,
    next_use: u64,
    resident_bytes: u64,
    budget_bytes: u64,
    /// Samples a provider was asked for and did not have.
    missing: BTreeSet<usize>,
}

impl SharedCache {
    fn new(budget_bytes: u64) -> Self {
        Self {
            state: Arc::new(Mutex::new(CacheState {
                samples: HashMap::new(),
                by_use: BTreeMap::new(),
                next_use: 0,
                resident_bytes: 0,
                budget_bytes,
                missing: BTreeSet::new(),
            })),
            budget_bytes,
        }
    }

    fn lock(&self) -> MutexGuard<'_, CacheState> {
        // Nothing holding the lock can leave the cache inconsistent partway,
        // so a panic elsewhere while it was held does not invalidate it.
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn read(&self, index: usize) -> Result<Cow<'static, [u8]>> {
        let mut state = self.lock();
        if state.touch(index) {
            return Ok(Cow::Owned(state.samples[&index].0.to_vec()));
        }
        state.missing.insert(index);
        Err(Error::new(
            ErrorKind::WouldBlock,
            "the compressed sample is not loaded yet",
        ))
    }
}

impl CacheState {
    /// Marks a resident sample as the most recently used; `false` if it is
    /// not resident.
    fn touch(&mut self, index: usize) -> bool {
        let next_use = self.next_use;
        let Some((_, last_use)) = self.samples.get_mut(&index) else {
            return false;
        };
        self.by_use.remove(last_use);
        *last_use = next_use;
        self.by_use.insert(next_use, index);
        self.next_use += 1;
        true
    }

    fn insert(&mut self, index: usize, bytes: Arc<[u8]>) {
        if self.touch(index) {
            // A concurrent load got here first.
            return;
        }
        self.resident_bytes += bytes.len() as u64;
        self.samples.insert(index, (bytes, self.next_use));
        self.by_use.insert(self.next_use, index);
        self.next_use += 1;
        self.missing.remove(&index);
        while self.resident_bytes > self.budget_bytes {
            let Some((_, oldest)) = self.by_use.pop_first() else {
                break;
            };
            if let Some((evicted, _)) = self.samples.remove(&oldest) {
                self.resident_bytes -= evicted.len() as u64;
            }
        }
    }
}

fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

fn limit(message: &str) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

fn unsupported(message: &str) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

// The on-demand tests' source that suspends on every read, shared with the
// `zvidlib` crate's tests.
#[cfg(test)]
#[path = "../../../tests/on_demand_support/suspending_source.rs"]
mod suspending_source;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::SampleDependency;
    use crate::prefetch::suspending_source::SuspendingSource;
    use crate::track::TrackSample;
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let mut future = std::pin::pin!(future);
        let mut context = Context::from_waker(Waker::noop());
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
        }
    }

    /// A video track of `sizes.len()` samples stored back to back from
    /// offset 0, every fourth a random-access point, each filled with its own
    /// decode index.
    fn track_and_source(sizes: &[u32]) -> (Track, SuspendingSource) {
        let gaps = vec![0; sizes.len()];
        gapped_track_and_source(sizes, &gaps)
    }

    /// [`track_and_source`] with `gaps[index]` bytes of something else, such
    /// as a WebM block header, stored before each sample.
    fn gapped_track_and_source(sizes: &[u32], gaps: &[usize]) -> (Track, SuspendingSource) {
        let mut bytes = Vec::new();
        let mut samples = Vec::new();
        for (index, &size) in sizes.iter().enumerate() {
            bytes.extend(std::iter::repeat_n(0xff, gaps[index]));
            samples.push(TrackSample {
                offset: bytes.len() as u64,
                size,
                dts: index as u64,
                pts: index as i64,
                duration: 1,
                dependency: SampleDependency::INDEPENDENT,
                is_sync: index % 4 == 0,
            });
            bytes.extend(std::iter::repeat_n(index as u8, size as usize));
        }
        let track = Track {
            id: 1,
            kind: TrackKind::Video,
            codec: Codec::Hevc,
            timescale: 30,
            duration: sizes.len() as u64,
            dimensions: None,
            channels: None,
            sample_rate: None,
            language: None,
            decoder_config: Vec::new(),
            color_description: None,
            color_range: None,
            dolby_vision: None,
            edits: Vec::new(),
            presentation_order: (0..sizes.len()).collect(),
            samples,
            vorbis_packet_heads: Vec::new(),
            flac_block_sizes: Vec::new(),
            alac_frame_lengths: Vec::new(),
            mp3_info_frame: None,
            mpeg_audio_layer: None,
            aac_frame_length: None,
            sample_layout: None,
        };
        let source = SuspendingSource::new(bytes);
        (track, source)
    }

    #[test]
    fn a_provider_reports_an_unloaded_sample_instead_of_blocking() {
        let (track, source) = track_and_source(&[10; 8]);
        let loader = TrackSampleLoader::new(track, source, 1_000).unwrap();
        let provider = loader.sample_provider().unwrap();

        let error = provider.read(3).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::WouldBlock);
        assert_eq!(
            loader.source().reads(),
            0,
            "the provider touched the source"
        );

        assert_eq!(block_on(loader.load_missing()).unwrap(), 1);
        assert_eq!(provider.read(3).unwrap().as_ref(), &[3; 10]);
        // Nothing is missing any more, so nothing more is loaded.
        assert_eq!(block_on(loader.load_missing()).unwrap(), 0);
    }

    #[test]
    fn loading_a_run_coalesces_contiguous_samples_and_adds_readahead() {
        let (track, source) = track_and_source(&[10; 16]);
        let loader = TrackSampleLoader::new(track, source, 1_000).unwrap();
        let provider = loader.sample_provider().unwrap();

        block_on(loader.load(4..7, 3)).unwrap();
        assert_eq!(loader.source().reads(), 1, "the run was not coalesced");
        for index in 4..10 {
            assert_eq!(provider.read(index).unwrap().as_ref(), &[index as u8; 10]);
        }
        assert!(!loader.is_loaded(3));
        assert!(!loader.is_loaded(10));

        // Loading what is already resident reads nothing.
        block_on(loader.load(4..10, 0)).unwrap();
        assert_eq!(loader.source().reads(), 1);
    }

    /// Issue #685: samples a few bytes apart, as a WebM's blocks are, are
    /// still read together, while a gap too large to be worth reading through
    /// splits the run.
    #[test]
    fn loading_a_run_reads_through_small_gaps_between_samples() {
        let mut gaps = vec![12; 8];
        gaps[6] = MAX_COALESCED_GAP_BYTES as usize + 1;
        let (track, source) = gapped_track_and_source(&[10; 8], &gaps);
        let loader = TrackSampleLoader::new(track, source, 1_000).unwrap();
        let provider = loader.sample_provider().unwrap();

        block_on(loader.load(0..6, 0)).unwrap();
        assert_eq!(loader.source().reads(), 1, "the run was not coalesced");
        block_on(loader.load(0..8, 0)).unwrap();
        assert_eq!(loader.source().reads(), 2, "the large gap was read through");
        for index in 0..8 {
            assert_eq!(provider.read(index).unwrap().as_ref(), &[index as u8; 10]);
        }
    }

    #[test]
    fn the_cache_stays_within_its_budget_and_evicts_the_least_recently_used() {
        let (track, source) = track_and_source(&[10; 16]);
        let loader = TrackSampleLoader::new(track, source, 40).unwrap();

        block_on(loader.load(0..4, 0)).unwrap();
        assert_eq!(loader.resident_bytes(), 40);
        block_on(loader.load(8..10, 0)).unwrap();
        assert_eq!(loader.resident_bytes(), 40);
        assert!(!loader.is_loaded(0) && !loader.is_loaded(1));
        assert!(loader.is_loaded(2) && loader.is_loaded(3));
        assert!(loader.is_loaded(8) && loader.is_loaded(9));

        // Readahead stops where it would no longer fit beside the request.
        block_on(loader.load(12..14, 10)).unwrap();
        assert!((12..16).all(|index| loader.is_loaded(index)));
        assert_eq!(loader.resident_bytes(), 40);

        // A run larger than the budget loads from its start as far as it fits.
        block_on(loader.load(0..6, 10)).unwrap();
        assert!((0..4).all(|index| loader.is_loaded(index)));
        assert!(!loader.is_loaded(4) && !loader.is_loaded(5));
        assert_eq!(loader.resident_bytes(), 40);
    }

    /// Issue #692: loaders over different parts of a track share one cache,
    /// so together they hold no more than its budget, and each loads only the
    /// samples its own providers missed.
    #[test]
    fn loaders_sharing_a_cache_share_its_budget_and_keep_their_own_samples() {
        let (track, first_source) = track_and_source(&[10; 8]);
        let (_, second_source) = track_and_source(&[10; 8]);
        let part = |range: std::ops::Range<usize>| Track {
            samples: track.samples[range.clone()].to_vec(),
            presentation_order: (0..range.len()).collect(),
            ..track.clone()
        };
        let cache = SampleCache::new(40);
        let first = TrackSampleLoader::with_cache(part(0..4), first_source, &cache, 0).unwrap();
        let second = TrackSampleLoader::with_cache(part(4..8), second_source, &cache, 4).unwrap();
        let first_provider = first.sample_provider().unwrap();
        let second_provider = second.sample_provider().unwrap();

        first_provider.read(1).unwrap_err();
        second_provider.read(1).unwrap_err();
        // Each loader loads only what its own provider missed.
        assert_eq!(block_on(first.load_missing()).unwrap(), 1);
        assert_eq!(first_provider.read(1).unwrap().as_ref(), &[1; 10]);
        assert_eq!(
            second_provider.read(1).unwrap_err().kind(),
            ErrorKind::WouldBlock
        );
        assert_eq!(block_on(second.load_missing()).unwrap(), 1);
        assert_eq!(second_provider.read(1).unwrap().as_ref(), &[5; 10]);

        block_on(first.load(0..4, 0)).unwrap();
        block_on(second.load(0..4, 0)).unwrap();
        assert_eq!(cache.resident_bytes(), 40);
        assert_eq!(first.resident_bytes(), 40);
        assert!((0..4).all(|index| second.is_loaded(index)));
        assert!((0..4).all(|index| !first.is_loaded(index)));
    }

    #[test]
    fn appended_samples_load_like_the_ones_before_them() {
        let (track, source) = track_and_source(&[10; 8]);
        let mut loader = TrackSampleLoader::new(
            Track {
                samples: track.samples[..3].to_vec(),
                presentation_order: (0..3).collect(),
                ..track.clone()
            },
            source,
            1_000,
        )
        .unwrap();
        let before = loader.sample_provider().unwrap();
        loader.append(&track.samples[3..]).unwrap();
        let after = loader.sample_provider().unwrap();
        assert_eq!((before.len(), after.len()), (3, 8));
        block_on(loader.load(2..6, 0)).unwrap();
        assert_eq!(loader.source().reads(), 1, "the run was not coalesced");
        assert_eq!(after.read(5).unwrap().as_ref(), &[5; 10]);
        assert_eq!(before.read(2).unwrap().as_ref(), &[2; 10]);

        let mut huge = track.samples[0].clone();
        huge.size = 2_000;
        assert_eq!(
            loader.append(&[huge]).unwrap_err().kind(),
            ErrorKind::ResourceLimit
        );
        assert_eq!(loader.track().samples.len(), 8);
    }

    #[test]
    fn a_budget_smaller_than_the_largest_sample_is_refused() {
        let (track, source) = track_and_source(&[10, 50, 10]);
        let error = TrackSampleLoader::new(track, source, 49)
            .err()
            .expect("the budget cannot hold sample 1");
        assert_eq!(error.kind(), ErrorKind::ResourceLimit);
    }

    #[test]
    fn clearing_missing_samples_forgets_what_an_old_position_needed() {
        let (track, source) = track_and_source(&[10; 8]);
        let loader = TrackSampleLoader::new(track, source, 1_000).unwrap();
        let provider = loader.sample_provider().unwrap();
        provider.read(1).unwrap_err();
        loader.clear_missing();
        assert_eq!(block_on(loader.load_missing()).unwrap(), 0);
        assert_eq!(loader.source().reads(), 0);
    }

    #[test]
    fn an_audio_provider_answers_from_the_same_cache() {
        let (mut track, source) = track_and_source(&[4; 4]);
        track.kind = TrackKind::Audio;
        let loader = TrackSampleLoader::new(track, source, 1_000).unwrap();
        assert_eq!(
            loader.sample_provider().err().unwrap().kind(),
            ErrorKind::Unsupported
        );
        let ranges: Vec<_> = (0..4)
            .map(|index| SampleRange::new(index * 1024, (index + 1) * 1024).unwrap())
            .collect();
        assert_eq!(
            loader
                .audio_packet_provider(ranges[..3].to_vec())
                .err()
                .unwrap()
                .kind(),
            ErrorKind::InvalidInput
        );
        let provider = loader.audio_packet_provider(ranges.clone()).unwrap();
        assert_eq!(provider.decoded_range(2), ranges[2]);
        assert_eq!(provider.read(2).unwrap_err().kind(), ErrorKind::WouldBlock);
        block_on(loader.load_missing()).unwrap();
        assert_eq!(provider.read(2).unwrap().as_ref(), &[2; 4]);
    }

    /// Issue #694: the floor is the largest run of a packet that decodes
    /// samples and its preroll packets, so a first packet that decodes nothing,
    /// as a Vorbis stream's does, only counts as another packet's preroll.
    #[test]
    fn an_audio_budget_must_hold_a_packet_with_its_preroll() {
        let (mut track, source) = track_and_source(&[40, 10, 20, 30, 5]);
        track.kind = TrackKind::Audio;
        let loader = TrackSampleLoader::new(track, source, 40).unwrap();
        let mut start = 0;
        let ranges: Vec<_> = [0, 64, 128, 128, 64]
            .into_iter()
            .map(|length| {
                start += length;
                SampleRange::new(start - length, start).unwrap()
            })
            .collect();
        let provider = loader.audio_packet_provider(ranges).unwrap();
        // With no preroll, packet 0's 40 bytes never need to be loaded.
        assert_eq!(loader.audio_budget_floor(&provider, 0), 30);
        // Packets 0 and 1.
        assert_eq!(loader.audio_budget_floor(&provider, 1), 50);
        // Packets 1, 2 and 3 rather than 0, 1 and 2.
        assert_eq!(loader.audio_budget_floor(&provider, 2), 70);
        assert_eq!(loader.audio_budget_floor(&provider, usize::MAX), 105);
        loader.check_audio_budget(&provider, 0).unwrap();
        assert_eq!(
            loader.check_audio_budget(&provider, 1).unwrap_err().kind(),
            ErrorKind::ResourceLimit
        );
    }
}
