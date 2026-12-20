//! Helpers the audio decoder tests share (#824): the generated source PCM the
//! lossless and PCM fixtures were made from, opening a fixture's audio track,
//! FFmpeg reference windows, and on-demand playback through a recording
//! output.

#![allow(dead_code)]

#[path = "../common/audio_backend.rs"]
pub mod audio_backend;

use std::future::Future;
use std::task::{Context, Poll, Waker};

use zvidlib::io::MemorySource;
use zvidlib::{
    AudioDecoder, AudioPacketProvider, AudioSampleReader, AudioTrackTiming, CancellationToken,
    EncodedAudioSample, Limits, Mp4Demuxer, Mp4DemuxerOptions, SampleRange, Track, TrackKind,
    WebmDemuxer, WebmDemuxerOptions,
};

pub fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}

/// The PCM a fixture was made from, as `tests/fixtures/codec/README.md` and
/// `crates/zvidlib-flac-decoder/tests/fixtures/README.md` generate it: per
/// channel, a triangle wave plus xorshift noise, interleaved.
pub struct Source {
    pub channels: u16,
    pub sample_rate: u32,
    /// The integer scale: the decoded `f32` times `2^(bits - 1)` is the
    /// generated integer.
    pub bits: u8,
    pub frames: u64,
    pub amplitude: i64,
    pub step: i64,
    pub step_per_channel: i64,
    pub noise_bits: u32,
}

impl Source {
    pub fn samples(&self) -> Vec<i32> {
        let mut states: Vec<u32> = (0..u32::from(self.channels))
            .map(|channel| 0x9e37_79b9 ^ (channel + 1).wrapping_mul(0x85eb_ca6b))
            .collect();
        let mut samples = Vec::with_capacity(self.frames as usize * usize::from(self.channels));
        for n in 0..self.frames as i64 {
            for (channel, state) in states.iter_mut().enumerate() {
                *state ^= *state << 13;
                *state ^= *state >> 17;
                *state ^= *state << 5;
                let step = self.step + self.step_per_channel * channel as i64;
                let phase = (n * step) % (4 * self.amplitude);
                let triangle = (phase - 2 * self.amplitude).abs() - self.amplitude;
                let noise =
                    i64::from(*state >> (32 - self.noise_bits)) - (1 << (self.noise_bits - 1));
                samples.push((triangle + noise) as i32);
            }
        }
        samples
    }
}

/// Opens the audio track of an MP4 or QuickTime file or, by its `.mkv`
/// name, a Matroska file.
pub fn open(name: &str, bytes: &[u8]) -> zvidlib::Result<(Track, AudioTrackTiming)> {
    let source = MemorySource::new(bytes.to_vec());
    if name.ends_with(".mkv") {
        let demuxer = block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default()))?;
        let track = audio_track(&demuxer.tracks);
        let timing = demuxer.audio_timing(track.id)?;
        Ok((track, timing))
    } else {
        let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default()))?;
        let track = audio_track(&movie.tracks);
        let timing = track.audio_timing(movie.movie_timescale)?;
        Ok((track, timing))
    }
}

fn audio_track(tracks: &[Track]) -> Track {
    tracks
        .iter()
        .find(|track| track.kind == TrackKind::Audio)
        .cloned()
        .expect("an audio track")
}

/// Every packet of `track`, read from the file `bytes` holds.
pub fn eager_packets(track: &Track, bytes: &[u8]) -> Vec<EncodedAudioSample> {
    let source = MemorySource::new(bytes.to_vec());
    block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap()
}

/// A reader that decodes `packets` through `decoder` at `sample_rate` with
/// `channels` channels, under the default limits.
pub fn reader<D: AudioDecoder>(
    decoder: D,
    (sample_rate, channels): (u32, u16),
    timing: AudioTrackTiming,
    preroll_packets: usize,
    packets: Box<dyn AudioPacketProvider>,
) -> AudioSampleReader<D> {
    AudioSampleReader::from_provider(
        decoder,
        packets,
        sample_rate,
        channels,
        timing,
        preroll_packets,
        Limits::default(),
    )
    .unwrap()
}

/// A fixture's audio track, held to the [`Source`] it was made from.
pub struct Fixture {
    pub name: &'static str,
    pub bytes: Vec<u8>,
    pub track: Track,
    pub timing: AudioTrackTiming,
    pub source: &'static Source,
}

impl Fixture {
    pub fn open(name: &'static str, bytes: &[u8], source: &'static Source) -> Self {
        let (track, timing) = open(name, bytes).unwrap();
        Self {
            name,
            bytes: bytes.to_vec(),
            track,
            timing,
            source,
        }
    }

    pub fn eager_packets(&self) -> Vec<EncodedAudioSample> {
        eager_packets(&self.track, &self.bytes)
    }

    /// The integer samples a decoded range holds.
    pub fn integers(&self, samples: &[f32]) -> Vec<i32> {
        integers(self.name, samples, self.source.bits)
    }

    /// The source's samples over `range`.
    pub fn expected(&self, reference: &[i32], range: SampleRange) -> Vec<i32> {
        let channels = usize::from(self.source.channels);
        reference[range.start as usize * channels..range.end as usize * channels].to_vec()
    }
}

/// `samples` scaled by `2^(bits - 1)`, each of which must be an integer.
pub fn integers(name: &str, samples: &[f32], bits: u8) -> Vec<i32> {
    let scale = f64::from(1_u32 << (bits - 1));
    samples
        .iter()
        .map(|&sample| {
            let value = f64::from(sample) * scale;
            assert_eq!(value.fract(), 0.0, "{name}: a sample is not an integer");
            value as i32
        })
        .collect()
}

/// One fixture's reference windows from a file of little-endian `f32`
/// windows: `windows_per_fixture` windows of `window` frames for each
/// fixture in turn, each fixture's interleaved at its channel count.
pub fn reference_windows(
    bytes: &[u8],
    channels: impl IntoIterator<Item = u16>,
    window: u64,
    windows_per_fixture: usize,
    index: usize,
) -> Vec<Vec<f32>> {
    let mut offset = 0;
    let mut windows = Vec::new();
    for (position, channels) in channels.into_iter().enumerate() {
        for _ in 0..windows_per_fixture {
            let len = window as usize * usize::from(channels) * 4;
            if position == index {
                windows.push(
                    bytes[offset..offset + len]
                        .chunks_exact(4)
                        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                        .collect(),
                );
            }
            offset += len;
        }
    }
    assert_eq!(offset, bytes.len(), "reference size");
    windows
}

/// The interleaved samples `reader` decodes for `len` frames from `start`.
pub fn read_range<D: AudioDecoder>(
    reader: &mut AudioSampleReader<D>,
    start: u64,
    len: u64,
) -> Vec<f32> {
    reader
        .get_range(
            SampleRange::new(start, start + len).unwrap(),
            &CancellationToken::new(),
        )
        .unwrap()
        .samples
}

/// The signal-to-noise ratio, in dB, of `actual` against `expected`.
pub fn snr_db(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let signal: f64 = expected.iter().map(|&s| f64::from(s).powi(2)).sum();
    let noise: f64 = actual
        .iter()
        .zip(expected)
        .map(|(&a, &e)| (f64::from(a) - f64::from(e)).powi(2))
        .sum();
    (10.0 * (signal / noise.max(1e-30)).log10()) as f32
}

/// A file whose audio track a reference test decodes, with what FFmpeg
/// reports for it.
pub struct ReferenceFixture {
    pub name: &'static str,
    pub bytes: &'static [u8],
    pub sample_rate: u32,
    pub channels: u16,
    /// FFmpeg's decoded length after trimming.
    pub presentation_length: u64,
}

impl ReferenceFixture {
    /// `name`'s `bytes`, `channels` channels at `sample_rate` Hz decoding to
    /// `presentation_length` frames.
    pub const fn new(
        name: &'static str,
        bytes: &'static [u8],
        (sample_rate, channels): (u32, u16),
        presentation_length: u64,
    ) -> Self {
        Self {
            name,
            bytes,
            sample_rate,
            channels,
            presentation_length,
        }
    }
}

/// [`ReferenceFixture`]s for MP4 and Matroska copies of each stream: every
/// `(directory, stem, (sample_rate, channels), presentation_length)` names
/// `<directory>/<stem>.mp4` and `<directory>/<stem>.mkv` under the package
/// root, which hold the same audio.
#[macro_export]
macro_rules! mp4_and_mkv_fixtures {
    ($(($dir:literal, $stem:literal, $format:expr, $length:expr)),* $(,)?) => {
        [$(
            $crate::audio_support::ReferenceFixture::new(
                concat!($stem, ".mp4"),
                include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/", $dir, "/", $stem, ".mp4")),
                $format,
                $length,
            ),
            $crate::audio_support::ReferenceFixture::new(
                concat!($stem, ".mkv"),
                include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/", $dir, "/", $stem, ".mkv")),
                $format,
                $length,
            ),
        )*]
    };
}

/// How closely a whole decode must match FFmpeg's reference windows.
pub struct ReferenceCheck {
    /// Frames in each reference window.
    pub window: u64,
    /// The signal-to-noise ratio, in dB, every window must reach.
    pub min_snr_db: f32,
    /// How much closer to the reference a window must be than the same
    /// window one sample early or late.
    pub min_alignment_margin_db: f32,
}

impl ReferenceCheck {
    /// Holds `whole`, a decode of `name`'s whole presentation timeline with
    /// `channels` channels, to each `(start, expected)` reference window: it
    /// must reach [`Self::min_snr_db`] there, and beat the same window one
    /// sample early or late by [`Self::min_alignment_margin_db`].
    pub fn assert_windows(
        &self,
        name: &str,
        whole: &[f32],
        channels: u16,
        windows: impl IntoIterator<Item = (u64, Vec<f32>)>,
    ) {
        let channels = usize::from(channels);
        let length = (whole.len() / channels) as u64;
        let at = |offset: u64| {
            let first = offset as usize * channels;
            &whole[first..first + self.window as usize * channels]
        };
        for (start, expected) in windows {
            let snr = snr_db(at(start), &expected);
            assert!(
                snr >= self.min_snr_db,
                "{name} window at {start}: {snr:.1} dB against FFmpeg"
            );
            let mut neighbors = Vec::new();
            if start + self.window < length {
                neighbors.push(snr_db(at(start + 1), &expected));
            }
            if start > 0 {
                neighbors.push(snr_db(at(start - 1), &expected));
            }
            for neighbor in neighbors {
                assert!(
                    snr - neighbor >= self.min_alignment_margin_db,
                    "{name} window at {start}: {snr:.1} dB, but {neighbor:.1} dB a sample off"
                );
            }
        }
    }
}

/// Holds range reads of `name`, a track of `length` frames with `channels`
/// channels, to a decode of the whole track: fresh readers from `open`,
/// which decode from a reset with preroll, at windows on and off frame
/// boundaries, then one reader seeking backwards and forwards.
pub fn assert_range_reads_match_a_whole_decode<D: AudioDecoder>(
    name: &str,
    (length, channels): (u64, u16),
    mut open: impl FnMut() -> AudioSampleReader<D>,
) {
    let channels = usize::from(channels);
    let whole = read_range(&mut open(), 0, length);
    let slice =
        |start: u64, len: u64| &whole[start as usize * channels..(start + len) as usize * channels];
    for (start, len) in [
        (0, 100),
        (1536 * 5 + 7, 999),
        (length / 3, 2048),
        (length - 77, 77),
    ] {
        assert_eq!(
            read_range(&mut open(), start, len),
            slice(start, len),
            "{name} fresh read of {start}+{len}"
        );
    }
    let mut reader = open();
    for (start, len) in [
        (length - 3000, 3000),
        (10, 4000),
        (length / 2, 1),
        (length / 2 - 600, 1200),
    ] {
        assert_eq!(
            read_range(&mut reader, start, len),
            slice(start, len),
            "{name} seek to {start}+{len}"
        );
    }
}

#[cfg(all(feature = "vp9-decoder", any(unix, windows)))]
pub mod player {
    use std::time::Duration;

    use zvidlib::io::MemorySource;
    use zvidlib::{
        AudioDecoder, AudioOutputOpener, AudioSampleReader, CancellationToken, Codec,
        NativeAudioOutput, OnDemandOptions, OnDemandPlayer, PlaybackAudioOutput,
    };

    use super::audio_backend::Backend;

    /// What an on-demand playback test expects of a fixture.
    pub struct OnDemandPlayback {
        pub codec: Codec,
        pub sample_rate: u32,
        pub channels: u16,
        /// Where the player seeks after four tenths of a second of playback.
        pub seek: Duration,
        /// How far a scheduled sample may stray from the eager decode.
        pub tolerance: f32,
    }

    /// Plays `bytes` through `OnDemandPlayer` for four steps of a tenth of a
    /// second, seeks, and checks that the player scheduled audio from the
    /// seek and that every buffer it scheduled holds `eager`'s samples.
    pub fn play_on_demand<D: AudioDecoder>(
        name: &str,
        bytes: &[u8],
        eager: &mut AudioSampleReader<D>,
        expect: &OnDemandPlayback,
    ) {
        let backend = Backend::default();
        let opener_backend = backend.clone();
        let opener: AudioOutputOpener = Box::new(move |_, _| {
            Ok(Box::new(NativeAudioOutput(opener_backend.clone())) as Box<dyn PlaybackAudioOutput>)
        });
        let mut player = OnDemandPlayer::with_output(
            MemorySource::new(bytes.to_vec()),
            OnDemandOptions::default(),
            opener,
        )
        .unwrap();
        assert_eq!(player.sample_rate(), Some(expect.sample_rate), "{name}");
        assert_eq!(player.audio_tracks()[0].codec, expect.codec, "{name}");
        player.play().unwrap();
        for _ in 0..4 {
            *backend.clock.lock().unwrap() += u64::from(expect.sample_rate / 10);
            player.present().unwrap();
        }
        player.seek(expect.seek).unwrap();
        player.present().unwrap();

        let seek_start = expect.seek.as_millis() as u64 * u64::from(expect.sample_rate) / 1_000;
        let buffers = backend.scheduled.lock().unwrap();
        assert!(!buffers.is_empty(), "{name}: no audio was scheduled");
        assert!(
            buffers
                .iter()
                .any(|buffer| buffer.range.start == seek_start),
            "{name}: nothing was scheduled from the seek"
        );
        for buffer in buffers.iter() {
            let expected = eager
                .get_range(buffer.range, &CancellationToken::new())
                .unwrap();
            assert_eq!(buffer.channels, expect.channels, "{name}");
            assert_eq!(buffer.samples.len(), expected.samples.len(), "{name}");
            if expect.tolerance == 0.0 {
                assert!(
                    buffer.samples == expected.samples,
                    "{name}: {:?} differs from the eager decode",
                    buffer.range
                );
            } else {
                let largest = buffer
                    .samples
                    .iter()
                    .zip(&expected.samples)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    largest <= expect.tolerance,
                    "{name}: {:?} differs from the eager decode by {largest}",
                    buffer.range
                );
            }
        }
    }
}
