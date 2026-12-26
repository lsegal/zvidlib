//! AAC tracks read from Matroska (#797).
//!
//! Each Matroska fixture is an MP4 AAC fixture's track copied packet for
//! packet by `tools/aac_matroska/make_fixtures.py`: as an `A_AAC` track whose
//! `CodecPrivate` is the AudioSpecificConfig and whose priming and end trim
//! are `CodecDelay` and `DiscardPadding`, or as a legacy `A_AAC/MPEG4/LC`
//! track with no `CodecPrivate` at all. The same decoder given the same
//! packets and the same trims decodes the same PCM, so every Matroska track
//! is held sample for sample to the MP4 track it came from.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use zvidlib::io::MemorySource;
use zvidlib::{
    AudioSampleReader, CancellationToken, Codec, Limits, NativeAacDecoder, SampleRange, TrackKind,
    WebmDemuxer, WebmDemuxerOptions,
};

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    loop {
        match Pin::new(&mut future).poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

/// The preroll zvidlib's AAC readers use.
const PREROLL: usize = 2;

struct Fixture {
    matroska: &'static str,
    matroska_bytes: &'static [u8],
    mp4_bytes: &'static [u8],
    /// The audio object type, sample rate and channels the track decodes as.
    format: (u8, u32, u16),
    /// The priming and end padding, in frames, the MP4 presents and the
    /// Matroska track trims: AudioToolbox's HE-AAC v2 `.m4a` has no edit
    /// list, so zvidlib presents its whole decode, but FFmpeg reads the
    /// encoder's own gapless metadata and writes it as `CodecDelay` and
    /// `DiscardPadding`.
    mp4_untrimmed: (u64, u64),
}

const FIXTURES: [Fixture; 4] = [
    Fixture {
        matroska: "aac_lc_h264_48k.mkv",
        matroska_bytes: include_bytes!("fixtures/codec/aac_lc_h264_48k.mkv"),
        mp4_bytes: include_bytes!("fixtures/codec/aac_lc_mono_48k.m4a"),
        format: (2, 48_000, 1),
        mp4_untrimmed: (0, 0),
    },
    Fixture {
        matroska: "aac_lc_legacy_48k.mkv",
        matroska_bytes: include_bytes!("fixtures/codec/aac_lc_legacy_48k.mkv"),
        mp4_bytes: include_bytes!("fixtures/codec/aac_lc_mono_48k.m4a"),
        format: (2, 48_000, 1),
        mp4_untrimmed: (0, 0),
    },
    Fixture {
        matroska: "aac_he_v1_stereo_44k.mkv",
        matroska_bytes: include_bytes!("fixtures/codec/aac_he_v1_stereo_44k.mkv"),
        mp4_bytes: include_bytes!("fixtures/codec/aac_he_v1_stereo_44k.m4a"),
        format: (5, 44_100, 2),
        mp4_untrimmed: (0, 0),
    },
    Fixture {
        matroska: "aac_he_v2_44k.mkv",
        matroska_bytes: include_bytes!("fixtures/codec/aac_he_v2_44k.mkv"),
        mp4_bytes: include_bytes!("fixtures/codec/aac_he_v2_44k.m4a"),
        format: (29, 44_100, 2),
        mp4_untrimmed: (4224, 1714),
    },
];

/// An exact-range reader over `bytes`' first audio track, MP4 or Matroska.
fn open_reader(
    name: &str,
    bytes: &[u8],
    format: (u8, u32, u16),
) -> AudioSampleReader<NativeAacDecoder> {
    let limits = Limits::default();
    let source = MemorySource::new(bytes.to_vec());
    let (track, timing) =
        block_on(zvidlib::container::open_audio_track(&source, 0, &limits)).unwrap();
    assert_eq!(track.codec, Codec::Aac, "{name}");
    let config = track.aac_config().unwrap();
    assert_eq!(
        (
            config.audio_object_type,
            config.sample_rate,
            config.channels
        ),
        format,
        "{name}"
    );
    let packets = block_on(track.to_encoded_audio_samples(&source, &limits)).unwrap();
    assert!(
        packets
            .iter()
            .all(|packet| packet.decoded_range.len() == u64::from(config.frame_length())),
        "{name}: every access unit decodes to one frame length"
    );
    AudioSampleReader::new(
        NativeAacDecoder::new(&config, limits).unwrap(),
        packets,
        config.sample_rate,
        config.channels,
        timing,
        PREROLL,
        limits,
    )
    .unwrap()
}

fn read(reader: &mut AudioSampleReader<NativeAacDecoder>, start: u64, len: u64) -> Vec<f32> {
    reader
        .get_range(
            SampleRange::new(start, start + len).unwrap(),
            &CancellationToken::new(),
        )
        .unwrap()
        .samples
}

/// The AAC track is indexed, not skipped, beside any video track.
#[test]
fn matroska_aac_tracks_are_indexed() {
    for fixture in &FIXTURES {
        let source = MemorySource::new(fixture.matroska_bytes.to_vec());
        let demuxer = block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default())).unwrap();
        assert!(
            demuxer.skipped_tracks.is_empty(),
            "{}: {:?}",
            fixture.matroska,
            demuxer.skipped_tracks
        );
        let audio = demuxer
            .tracks
            .iter()
            .find(|track| track.kind == TrackKind::Audio)
            .unwrap();
        assert_eq!(audio.codec, Codec::Aac, "{}", fixture.matroska);
    }
    let source = MemorySource::new(FIXTURES[0].matroska_bytes.to_vec());
    let demuxer = block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default())).unwrap();
    let video = demuxer
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap();
    assert_eq!(video.codec, Codec::H264);
}

/// Every Matroska track presents as many frames as its MP4 source, less any
/// trim only the Matroska track declares, and decodes to the same PCM: whole,
/// and from reads that start mid-stream.
#[test]
fn matroska_aac_tracks_decode_as_their_mp4_source_does() {
    for fixture in &FIXTURES {
        let name = fixture.matroska;
        let mut matroska = open_reader(name, fixture.matroska_bytes, fixture.format);
        let mut mp4 = open_reader(name, fixture.mp4_bytes, fixture.format);
        let (priming, padding) = fixture.mp4_untrimmed;
        let length = mp4.presentation_length() - priming - padding;
        assert_eq!(matroska.presentation_length(), length, "{name}");
        assert!(
            read(&mut matroska, 0, length) == read(&mut mp4, priming, length),
            "{name}: the whole presentation differs from the MP4's"
        );
        for (start, len) in [(length / 2 + 333, 1024), (length - 700, 700), (100, 1)] {
            assert!(
                read(&mut matroska, start, len) == read(&mut mp4, priming + start, len),
                "{name}: {len} frames at {start} differ from the MP4's"
            );
        }
    }
}

/// On-demand playback of the cued H.264 + AAC-LC Matroska plays its MP4
/// source's PCM.
#[cfg(feature = "h264-decoder")]
#[test]
fn plays_a_matroska_aac_track_on_demand_as_its_mp4_source() {
    use std::sync::{Arc, Mutex};
    use zvidlib::{
        AudioBuffer, AudioOutputBackend, AudioOutputOpener, NativeAudioOutput, OnDemandOptions,
        OnDemandPlayer, PlaybackAudioOutput,
    };

    /// Each buffer the output was asked to play: its samples and where they go.
    type Scheduled = Vec<(SampleRange, Vec<f32>)>;

    #[derive(Clone, Default)]
    struct Output {
        clock: Arc<Mutex<u64>>,
        scheduled: Arc<Mutex<Scheduled>>,
    }

    impl AudioOutputBackend for Output {
        fn clock_samples(&self) -> u64 {
            *self.clock.lock().unwrap()
        }
        fn start(&mut self, _: u64) -> zvidlib::Result<()> {
            Ok(())
        }
        fn schedule(&mut self, buffer: AudioBuffer, _: u64) -> zvidlib::Result<()> {
            self.scheduled
                .lock()
                .unwrap()
                .push((buffer.range, buffer.samples));
            Ok(())
        }
        fn cancel_queued(&mut self, _: u64) -> zvidlib::Result<()> {
            Ok(())
        }
        fn stop(&mut self) -> zvidlib::Result<()> {
            Ok(())
        }
    }

    let fixture = &FIXTURES[0];
    let output = Output::default();
    let opener: AudioOutputOpener = {
        let output = output.clone();
        Box::new(move |_, _| {
            Ok(Box::new(NativeAudioOutput(output.clone())) as Box<dyn PlaybackAudioOutput>)
        })
    };
    let mut player = OnDemandPlayer::with_output(
        MemorySource::new(fixture.matroska_bytes.to_vec()),
        OnDemandOptions::default(),
        opener,
    )
    .unwrap();
    player.play().unwrap();
    let mut finished = false;
    for _ in 0..400 {
        *output.clock.lock().unwrap() += 480;
        if player.present().unwrap().finished {
            finished = true;
            break;
        }
    }
    assert!(finished, "playback never reached the end");

    let mut mp4 = open_reader(fixture.matroska, fixture.mp4_bytes, fixture.format);
    let length = mp4.presentation_length();
    let mut played = vec![f32::NAN; length as usize];
    for (range, samples) in output.scheduled.lock().unwrap().iter() {
        assert_eq!(range.len() as usize, samples.len());
        for (position, &sample) in (range.start..range.end).zip(samples) {
            if let Some(slot) = played.get_mut(position as usize) {
                *slot = sample;
            }
        }
    }
    assert!(
        played == read(&mut mp4, 0, length),
        "the played PCM differs from the MP4's"
    );
}
