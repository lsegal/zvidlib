//! Issue #980: a Dolby Vision profile 5 stream decoded by the pure-Rust HEVC decoder is
//! reconstructed from its IPTPQc2 base layer by its RPUs, and comes out as PQ BT.2020.
//!
//! `tests/fixtures/dolby_vision/dv_p5_iptpqc2.mp4` is a two-frame 64x64 profile 5 stream whose
//! base layer `tools/dolby_vision_profile5/make_fixture.py` wrote forward from a known PQ
//! BT.2020 picture, and `dv_p5_iptpqc2_reference.yuv` is that picture as HDR10 Y'CbCr
//! (limited-range 10-bit BT.2020, 4:2:0). The base layer is coded losslessly, so what the
//! comparison measures is the reconstruction alone.
//!
//! The tolerance: every reconstructed 10-bit Y' sample within 2 code values of the reference
//! and every Cb and Cr sample within 3, with mean absolute errors below 0.5. What remains is
//! the reconstruction's `f32` arithmetic and its interpolated PQ tables, the base layer's own
//! 10-bit quantization, and chroma: reconstruction repeats each reshaped chroma sample over its
//! two by two block, where the reference averaged its full-resolution chroma.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::task::{Context, Poll, Waker};

use zvidlib::dolby_vision::{Rpu, hevc_sample_rpu, is_profile5_rpu};
use zvidlib::io::MemorySource;
use zvidlib::{
    CancellationToken, CodecProfile, ColorDescription, ColorRange, DecodedVideoFrame,
    EncodedVideoSample, HardwarePreference, Limits, Mp4Demuxer, Mp4DemuxerOptions, PixelFormat,
    TrackKind, VideoDecoderConfig, VideoDecoderFactory, VideoFrame,
    native_hevc_video_decoder_factory,
};

const FIXTURE: &[u8] = include_bytes!("fixtures/dolby_vision/dv_p5_iptpqc2.mp4");
const REFERENCE: &[u8] = include_bytes!("fixtures/dolby_vision/dv_p5_iptpqc2_reference.yuv");
const SIZE: usize = 64;

fn block_on<F: Future>(future: F) -> F::Output {
    let mut boxed = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    match boxed.as_mut().poll(&mut context) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("unexpected pending future"),
    }
}

/// The fixture track's `Track::coded_color_description`.
fn coded_color() -> Option<ColorDescription> {
    let source = MemorySource::new(FIXTURE.to_vec());
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let video = demuxer
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap();
    video.coded_color_description()
}

fn track() -> (VideoDecoderConfig, Vec<EncodedVideoSample>) {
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
    (configuration, samples)
}

fn decode(configuration: &VideoDecoderConfig, samples: &[EncodedVideoSample]) -> Vec<VideoFrame> {
    let cancellation = CancellationToken::new();
    let mut decoder = native_hevc_video_decoder_factory()
        .create(configuration, &Limits::default())
        .unwrap();
    let mut frames: Vec<DecodedVideoFrame> = Vec::new();
    for sample in samples {
        frames.extend(decoder.submit(sample, &cancellation).unwrap());
    }
    frames.extend(decoder.drain(&cancellation).unwrap());
    assert_eq!(frames.len(), samples.len());
    frames.sort_by_key(|frame| frame.presentation_index);
    frames.into_iter().map(|frame| frame.frame).collect()
}

/// The 10-bit samples of one plane of a `Yuv420p10` frame.
fn plane(frame: &VideoFrame, index: usize) -> Vec<i32> {
    let width = if index == 0 { SIZE } else { SIZE / 2 };
    let plane = &frame.planes[index];
    (0..width * width)
        .map(|i| {
            let at = (i / width) * plane.stride + (i % width) * 2;
            i32::from(u16::from_le_bytes([plane.data[at], plane.data[at + 1]]))
        })
        .collect()
}

fn reference_plane(index: usize) -> Vec<i32> {
    let (start, len) = match index {
        0 => (0, SIZE * SIZE),
        1 => (SIZE * SIZE, SIZE * SIZE / 4),
        _ => (SIZE * SIZE * 5 / 4, SIZE * SIZE / 4),
    };
    REFERENCE[start * 2..(start + len) * 2]
        .chunks_exact(2)
        .map(|pair| i32::from(u16::from_le_bytes([pair[0], pair[1]])))
        .collect()
}

/// The largest and the mean absolute difference from the reference, per plane.
fn errors(frame: &VideoFrame) -> [(i32, f64); 3] {
    [0, 1, 2].map(|index| {
        let decoded = plane(frame, index);
        let reference = reference_plane(index);
        let differences: Vec<i32> = decoded
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .collect();
        let max = differences.iter().copied().max().unwrap();
        let mean =
            differences.iter().map(|d| f64::from(*d)).sum::<f64>() / differences.len() as f64;
        (max, mean)
    })
}

/// The HEVC sample with its RPU NAL unit removed, so it is the base layer alone.
fn without_rpu(sample: &EncodedVideoSample) -> EncodedVideoSample {
    let mut data = Vec::new();
    let mut at = 0;
    while at + 4 <= sample.data.len() {
        let len = u32::from_be_bytes(sample.data[at..at + 4].try_into().unwrap()) as usize;
        let nal = &sample.data[at..at + 4 + len];
        if (nal[4] >> 1) & 0x3F != 62 {
            data.extend_from_slice(nal);
        }
        at += 4 + len;
    }
    EncodedVideoSample {
        presentation_index: sample.presentation_index,
        random_access: sample.random_access,
        data,
    }
}

#[test]
fn the_fixture_carries_profile_5_rpus_the_second_reusing_the_first() {
    let (_, samples) = track();
    assert_eq!(samples.len(), 2);
    let rpus: Vec<Rpu> = samples
        .iter()
        .map(|sample| hevc_sample_rpu(&sample.data, 4).unwrap().unwrap())
        .collect();
    assert!(is_profile5_rpu(&rpus[0]));
    assert!(rpus[0].mapping.is_some() && rpus[0].dm.is_some());
    assert_eq!(rpus[1].header.prev_vdr_rpu_id, Some(0));
    assert!(rpus[1].mapping.is_none() && rpus[1].dm.is_none());
}

#[test]
fn a_profile_5_frame_reconstructs_to_the_pq_bt2020_reference() {
    let (configuration, samples) = track();
    let frames = decode(&configuration, &samples);
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!(frame.pixel_format, PixelFormat::Yuv420p10);
        assert_eq!(frame.color_range, ColorRange::Limited);
        assert_eq!(frame.color_description, Some(ColorDescription::HDR10));
        let errors = errors(frame);
        eprintln!("frame {index}: (max, mean) absolute error per plane {errors:?}");
        let [(y_max, y_mean), (cb_max, cb_mean), (cr_max, cr_mean)] = errors;
        assert!(
            y_max <= 2 && y_mean < 0.5,
            "frame {index} Y' error {errors:?}"
        );
        assert!(
            cb_max <= 3 && cb_mean < 0.5,
            "frame {index} Cb error {errors:?}"
        );
        assert!(
            cr_max <= 3 && cr_mean < 0.5,
            "frame {index} Cr error {errors:?}"
        );
    }
    // The second frame reuses the first one's RPU, and the pictures are the same.
    assert_eq!(frames[0], frames[1]);
}

#[test]
fn without_its_rpus_the_base_layer_is_far_from_the_reference() {
    let (configuration, samples) = track();
    let samples: Vec<EncodedVideoSample> = samples.iter().map(without_rpu).collect();
    let frames = decode(&configuration, &samples);
    // Not reconstructed, so not tagged HDR10 either (#979).
    assert_eq!(frames[0].color_description, None);
    let [_, (cb_max, _), (cr_max, _)] = errors(&frames[0]);
    // The IPTPQc2 signal read as if it were Y'CbCr: the green and purple cast.
    assert!(
        cb_max > 50 || cr_max > 50,
        "the base layer is too close to the reference"
    );
}

#[test]
fn rgba_output_is_pq_coded_bt2020() {
    let (mut configuration, samples) = track();
    configuration.output_format = PixelFormat::Rgba8;
    let frames = decode(&configuration, &samples);
    let frame = &frames[0];
    assert_eq!(frame.pixel_format, PixelFormat::Rgba8);
    assert_eq!(frame.color_description, Some(ColorDescription::HDR10));
    // The patches along the top row, as the fixture tool draws them in PQ R'G'B'.
    let patches = [
        [0.58, 0.58, 0.58],
        [0.62, 0.30, 0.28],
        [0.30, 0.58, 0.32],
        [0.30, 0.35, 0.62],
    ];
    let plane = &frame.planes[0];
    for (index, expected) in patches.iter().enumerate() {
        let at = 4 * plane.stride + (index * 8 + 4) * 4;
        for channel in 0..3 {
            let got = f64::from(plane.data[at + channel]);
            let want = expected[channel] * 255.0;
            assert!(
                (got - want).abs() <= 2.0,
                "patch {index} channel {channel}: {got} for {want}"
            );
        }
        assert_eq!(plane.data[at + 3], 255);
    }
}

/// A decoder that skipped producing a frame, or was reset for a seek, still reshapes the
/// frames after it.
#[test]
fn reconstruction_survives_suppressed_output_and_reset() {
    let (configuration, samples) = track();
    let expected = decode(&configuration, &samples);
    let cancellation = CancellationToken::new();
    let mut decoder = native_hevc_video_decoder_factory()
        .create(&configuration, &Limits::default())
        .unwrap();
    decoder.set_output_wanted(false);
    let skipped = decoder.submit(&samples[0], &cancellation).unwrap();
    assert!(skipped.is_empty());
    decoder.set_output_wanted(true);
    let mut frames = decoder.submit(&samples[1], &cancellation).unwrap();
    frames.extend(decoder.drain(&cancellation).unwrap());
    let last = frames.last().expect("the second frame");
    assert_eq!(last.frame, expected[1]);

    decoder.reset().unwrap();
    let mut frames = Vec::new();
    for sample in &samples {
        frames.extend(decoder.submit(sample, &cancellation).unwrap());
    }
    frames.extend(decoder.drain(&cancellation).unwrap());
    let frames: Vec<VideoFrame> = frames.into_iter().map(|frame| frame.frame).collect();
    assert_eq!(frames, expected);
}

/// Reconstructed frames keep the configured output format and range, which a reader holds
/// every decoder to.
#[test]
fn an_exact_frame_reader_returns_reconstructed_frames() {
    let (configuration, samples) = track();
    for output_format in [PixelFormat::Yuv420p10, PixelFormat::Rgba8] {
        let mut configuration = configuration.clone();
        configuration.output_format = output_format;
        let expected = decode(&configuration, &samples);
        let mut reader = zvidlib::ExactFrameReader::new(
            &native_hevc_video_decoder_factory(),
            configuration,
            samples.clone(),
            Limits::default(),
        )
        .unwrap()
        .with_color_description(coded_color());
        let cancellation = CancellationToken::new();
        // Profile 5 has no compatible base layer color to override the decoder's tag.
        assert_eq!(reader.color_description(), None);
        for (index, decoded) in expected.iter().enumerate().rev() {
            let frame = reader
                .get(zvidlib::FrameIndex(index as u64), &cancellation)
                .unwrap();
            assert_eq!(frame.pixel_format, output_format);
            assert_eq!(frame.color_description, Some(ColorDescription::HDR10));
            assert_eq!(frame.color_range, ColorRange::Limited);
            assert_eq!(&frame, decoded);
        }
    }
}

/// The sample's length-prefixed RPU NAL unit.
fn rpu_nal(sample: &EncodedVideoSample) -> Vec<u8> {
    let mut at = 0;
    while at + 4 <= sample.data.len() {
        let len = u32::from_be_bytes(sample.data[at..at + 4].try_into().unwrap()) as usize;
        let nal = &sample.data[at..at + 4 + len];
        if (nal[4] >> 1) & 0x3F == 62 {
            return nal.to_vec();
        }
        at += 4 + len;
    }
    panic!("the sample carries no RPU");
}

/// A profile 5 stream whose first RPU reuses a mapping no earlier RPU carried cannot be
/// reshaped, so its frames come out as the base layer, unreshaped, rather than failing.
#[test]
fn frames_whose_rpus_cannot_be_resolved_stay_the_base_layer() {
    let (configuration, samples) = track();
    let reused = rpu_nal(&samples[1]);
    let rpu = hevc_sample_rpu(&reused, 4).unwrap().unwrap();
    assert!(is_profile5_rpu(&rpu));
    assert!(rpu.mapping.is_none());
    // Each picture carries the second frame's RPU, which refers back to a mapping the
    // decoder never saw.
    let samples: Vec<EncodedVideoSample> = samples
        .iter()
        .map(|sample| {
            let mut sample = without_rpu(sample);
            sample.data.extend_from_slice(&reused);
            sample
        })
        .collect();
    let base_layer: Vec<EncodedVideoSample> = samples.iter().map(without_rpu).collect();
    let frames = decode(&configuration, &samples);
    assert_eq!(frames, decode(&configuration, &base_layer));
    assert_eq!(frames[0].color_description, None);
}

/// A frame of a profile 5 stream that carries no RPU is reshaped by the last RPU resolved.
#[test]
fn a_frame_without_an_rpu_reuses_the_last_reshaping() {
    let (configuration, samples) = track();
    let expected = decode(&configuration, &samples);
    let samples = [samples[0].clone(), without_rpu(&samples[1])];
    assert_eq!(decode(&configuration, &samples), expected);
}
