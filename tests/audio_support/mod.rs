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
    AudioDecoder, AudioPacketProvider, AudioSampleReader, AudioTrackTiming, EncodedAudioSample,
    Limits, Mp4Demuxer, Mp4DemuxerOptions, SampleRange, Track, TrackKind, WebmDemuxer,
    WebmDemuxerOptions,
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
