//! Issue #982 on top of #980: a Dolby Vision profile 5 frame reconstructed
//! by the pure-Rust HEVC decoder is PQ BT.2020, so `zvidlib::tone_map` maps
//! it with its RPU's level 1 metadata. Tone mapped to SDR, the reconstructed
//! frame matches the tone mapped PQ picture the fixture was made from
//! (`tests/fixtures/dolby_vision/dv_p5_iptpqc2_reference.yuv`): luma within
//! 3 of the 8-bit SDR codes, chroma within 10 with a mean error below 0.5.
//! Chroma differs most because reconstruction repeats each reshaped chroma
//! sample over its block where the reference averaged full-resolution chroma,
//! and the differences show at the picture's few sharp color edges.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::task::{Context, Poll, Waker};

use zvidlib::dolby_vision::hevc_sample_rpu;
use zvidlib::io::MemorySource;
use zvidlib::media::{Plane, VideoDimensions};
use zvidlib::tone_map::{HdrSource, ToneMapPath, ToneMapTarget, tone_map};
use zvidlib::{
    CancellationToken, CodecProfile, ColorRange, DecodedVideoFrame, HardwarePreference, Limits,
    Mp4Demuxer, Mp4DemuxerOptions, PixelFormat, TrackKind, VideoDecoderConfig, VideoDecoderFactory,
    VideoFrame, native_hevc_video_decoder_factory,
};

const FIXTURE: &[u8] = include_bytes!("fixtures/dolby_vision/dv_p5_iptpqc2.mp4");
const REFERENCE: &[u8] = include_bytes!("fixtures/dolby_vision/dv_p5_iptpqc2_reference.yuv");
const SIZE: u32 = 64;

fn block_on<F: Future>(future: F) -> F::Output {
    let mut boxed = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    match boxed.as_mut().poll(&mut context) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("unexpected pending future"),
    }
}

/// The first frame, reconstructed, and its RPU's display-management data.
fn first_frame() -> (VideoFrame, zvidlib::dolby_vision::DmData) {
    let source = MemorySource::new(FIXTURE.to_vec());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let video = demuxer
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap();
    let limits = Limits::default();
    let samples = block_on(video.to_encoded_video_samples(&source, &limits)).unwrap();
    let configuration = VideoDecoderConfig {
        codec: video.codec,
        profile: CodecProfile::HevcMain10,
        coded_dimensions: video.dimensions.unwrap(),
        output_format: PixelFormat::Yuv420p10,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: video.decoder_config.clone(),
    };
    let cancellation = CancellationToken::new();
    let mut decoder = native_hevc_video_decoder_factory()
        .create(&configuration, &limits)
        .unwrap();
    let mut frames: Vec<DecodedVideoFrame> = Vec::new();
    for sample in &samples {
        frames.extend(decoder.submit(sample, &cancellation).unwrap());
    }
    frames.extend(decoder.drain(&cancellation).unwrap());
    let frame = frames
        .into_iter()
        .find(|frame| frame.presentation_index == samples[0].presentation_index)
        .unwrap()
        .frame;
    let dm = hevc_sample_rpu(&samples[0].data, 4)
        .unwrap()
        .unwrap()
        .dm
        .unwrap();
    (frame, dm)
}

fn reference_frame() -> VideoFrame {
    let luma = (SIZE * SIZE * 2) as usize;
    let chroma = luma / 4;
    VideoFrame::new(
        VideoDimensions {
            width: SIZE,
            height: SIZE,
        },
        PixelFormat::Yuv420p10,
        ColorRange::Limited,
        vec![
            Plane {
                data: REFERENCE[..luma].to_vec(),
                stride: SIZE as usize * 2,
            },
            Plane {
                data: REFERENCE[luma..luma + chroma].to_vec(),
                stride: SIZE as usize,
            },
            Plane {
                data: REFERENCE[luma + chroma..luma + 2 * chroma].to_vec(),
                stride: SIZE as usize,
            },
        ],
        &Limits::default(),
    )
    .unwrap()
}

#[test]
fn a_reconstructed_profile_5_frame_tone_maps_like_its_pq_source() {
    let limits = Limits::default();
    let (frame, dm) = first_frame();
    let metadata = dm.tone_map_metadata();
    assert_eq!(metadata.level1.map(|l| l.max_pq), Some(3079));

    let source = HdrSource::pq();
    let (decoded, path) = tone_map(
        &frame,
        Some(&metadata),
        &source,
        ToneMapTarget::Sdr,
        &limits,
    )
    .unwrap();
    assert_eq!(path, ToneMapPath::DolbyVision { trim: None });
    let (reference, _) = tone_map(
        &reference_frame(),
        Some(&metadata),
        &source,
        ToneMapTarget::Sdr,
        &limits,
    )
    .unwrap();

    for (index, (a, b)) in decoded.planes.iter().zip(&reference.planes).enumerate() {
        let differences: Vec<u8> = a
            .data
            .iter()
            .zip(&b.data)
            .map(|(x, y)| x.abs_diff(*y))
            .collect();
        let max = differences.iter().copied().max().unwrap();
        let mean =
            differences.iter().map(|&d| f64::from(d)).sum::<f64>() / differences.len() as f64;
        let limit = if index == 0 { 3 } else { 10 };
        assert!(
            max <= limit && mean < 0.5,
            "plane {index}: max {max}, mean {mean}"
        );
    }
}
