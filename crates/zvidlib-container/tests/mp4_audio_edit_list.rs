//! An audio track's gapless edit list written by `Mp4Muxer` presents exactly
//! the samples the encoder took in, however many that is (#704): the edit's
//! duration is in the movie timescale, which a millisecond clock would round
//! down to a whole millisecond.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{
    AudioGapless, Codec, EncodedSample, EncoderConfig, SampleDependency, TrackKind,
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

/// An `esds` box for AAC-LC at `sample_rate` (index `frequency_index`),
/// stereo.
fn aac_esds(frequency_index: u8) -> Vec<u8> {
    let asc = [
        (2 << 3) | (frequency_index >> 1),
        ((frequency_index & 1) << 7) | (2 << 3),
    ];
    let decoder_specific = [&[0x05, asc.len() as u8][..], &asc].concat();
    let decoder_config = [
        &[0x04, (13 + decoder_specific.len()) as u8, 0x40, 0x15][..],
        &[0; 11],
        &decoder_specific,
    ]
    .concat();
    let es = [
        &[0x03, (3 + decoder_config.len() + 3) as u8, 0, 0, 0][..],
        &decoder_config,
        &[0x06, 1, 0x02],
    ]
    .concat();
    let payload = [&[0, 0, 0, 0][..], &es].concat();
    [
        &u32::try_from(payload.len() + 8).unwrap().to_be_bytes()[..],
        b"esds",
        &payload,
    ]
    .concat()
}

/// Muxes `frames` of 1024-sample access units with the given trims and
/// returns the presented length the demuxer reads back from the edit list.
fn presented_length(sample_rate: u32, frequency_index: u8, frames: usize, input: u64) -> u64 {
    let priming = 1024_u32;
    let padding = u32::try_from(frames as u64 * 1024 - u64::from(priming) - input).unwrap();
    let mut muxer = block_on(Mp4Muxer::new(
        MemorySink::new(),
        vec![Mp4TrackConfig {
            encoder: EncoderConfig {
                codec: Codec::Aac,
                timescale: sample_rate,
                decoder_config: aac_esds(frequency_index),
            },
            format: Mp4TrackFormat::Audio { channels: 2 },
        }],
        frames,
    ))
    .unwrap();
    for index in 0..frames {
        let dts = (index * 1024) as i64;
        block_on(muxer.write_sample(
            0,
            EncodedSample {
                data: vec![0x21, 0x10, 0x04, 0x60, 0x8c, 0x1c],
                dts,
                pts: dts,
                duration: 1024,
                is_sync: true,
                dependency: SampleDependency::INDEPENDENT,
            },
        ))
        .unwrap();
    }
    muxer
        .set_audio_gapless(0, AudioGapless { priming, padding })
        .unwrap();
    let bytes = block_on(muxer.finish()).unwrap().into_inner();

    let source = MemorySource::new(bytes);
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = movie
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Audio)
        .unwrap();
    let timing = track.audio_timing(movie.movie_timescale).unwrap();
    assert_eq!(timing.priming, priming);
    timing
        .edits
        .iter()
        .map(|edit| edit.presentation.len())
        .sum()
}

#[test]
fn a_gapless_edit_presents_lengths_that_are_not_whole_milliseconds() {
    // 96,333 frames at 48 kHz is 2006.9375 ms; 8,100 at 44.1 kHz is not a
    // whole millisecond either.
    assert_eq!(presented_length(48_000, 3, 96, 96_333), 96_333);
    assert_eq!(presented_length(44_100, 4, 9, 8_100), 8_100);
}
