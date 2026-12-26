//! Issue #926: the registered HEVC decoder outputs pictures by the §C.5.2
//! output process, so an IDR picture with `no_output_of_prior_pics_flag`
//! equal to 1 discards the pictures still waiting for output instead of
//! outputting them (the NoOutPrior_B and BUMPING_A conformance streams), and
//! an end-of-sequence NAL unit starts a new coded video sequence without
//! losing a picture.
//!
//! The streams are coded by the crate's own encoder: two groups of pictures
//! with B pictures, so pictures of the first group are still waiting for
//! output when the second group's IDR picture arrives.
#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use zvidlib_core::{
    CancellationToken, Codec, CodecProfile, ColorRange, CpuFrameSource, EncodedSample,
    EncodedVideoSample, FrameIndex, FrameSource, HardwarePreference, Limits, Orientation,
    PixelFormat, Plane, VideoDecoderConfig, VideoDecoderFactory, VideoDimensions,
    VideoEncoderConfig, VideoEncoderFactory, VideoFrame,
};
use zvidlib_hevc_decoder::native_hevc_video_decoder_factory;
use zvidlib_hevc_encoder::native_hevc_video_encoder_factory;

/// Pictures per group of pictures, and groups in the stream.
const GOP: u64 = 8;
const FRAMES: u64 = 2 * GOP;
const SIDE: u32 = 32;
/// NAL unit types (Table 7-1).
const IDR_W_RADL: u8 = 19;
const IDR_N_LP: u8 = 20;
const EOS_NUT: u8 = 36;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = std::pin::pin!(future);
    loop {
        if let Poll::Ready(value) = Pin::new(&mut future).poll(&mut context) {
            return value;
        }
    }
}

/// Frame `index` of a moving test pattern, so every picture differs.
fn frame(index: u64, limits: &Limits) -> VideoFrame {
    let side = SIDE as usize;
    let t = index as f64;
    let mut pixels = vec![0_u8; side * side * 4];
    for (i, pixel) in pixels.chunks_exact_mut(4).enumerate() {
        let (x, y) = ((i % side) as f64, (i / side) as f64);
        let texture = 120.0 + 60.0 * ((x + t * 1.5) * 0.19).sin() * ((y + t) * 0.15).cos();
        let inside = (2.0 + t..10.0 + t).contains(&x) && (4.0..12.0).contains(&y);
        let v = if inside { 220 } else { texture.round() as u8 };
        pixel.copy_from_slice(&[v, v.wrapping_add(25), 255 - v / 2, 255]);
    }
    VideoFrame::new(
        VideoDimensions::new(SIDE, SIDE, limits).unwrap(),
        PixelFormat::Rgba8,
        ColorRange::Limited,
        vec![Plane {
            data: pixels,
            stride: side * 4,
        }],
        limits,
    )
    .unwrap()
}

/// The decoder configuration and decode-order samples of a two-group stream.
fn encode() -> (VideoDecoderConfig, Vec<EncodedVideoSample>) {
    let limits = Limits::default();
    let dimensions = VideoDimensions::new(SIDE, SIDE, &limits).unwrap();
    let mut keyframe_interval = vec![26];
    keyframe_interval.extend_from_slice(&(GOP as u32).to_be_bytes());
    let mut encoder = native_hevc_video_encoder_factory()
        .create(
            &VideoEncoderConfig {
                codec: Codec::Hevc,
                profile: CodecProfile::HevcMain,
                coded_dimensions: dimensions,
                input_format: PixelFormat::Rgba8,
                color_range: ColorRange::Limited,
                hardware: HardwarePreference::Avoid,
                timescale: 30_000,
                frame_duration: 1_001,
                configuration: keyframe_interval,
                color_description: None,
            },
            &limits,
        )
        .unwrap();
    let mut packets: Vec<EncodedSample> = Vec::new();
    for index in 0..FRAMES {
        let frame = frame(index, &limits);
        packets.extend(
            block_on(encoder.encode(
                FrameIndex(index),
                FrameSource::Cpu(CpuFrameSource {
                    frame: &frame,
                    orientation: Orientation::TopLeft,
                }),
            ))
            .unwrap(),
        );
    }
    packets.extend(block_on(encoder.finish()).unwrap());
    assert_eq!(packets.len() as u64, FRAMES);
    let mut presentation: Vec<usize> = (0..packets.len()).collect();
    presentation.sort_by_key(|&index| packets[index].pts);
    let mut indexes = vec![0; packets.len()];
    for (presentation_index, decode_index) in presentation.into_iter().enumerate() {
        indexes[decode_index] = presentation_index as u64;
    }
    let samples = packets
        .into_iter()
        .zip(indexes)
        .map(|(packet, index)| EncodedVideoSample {
            presentation_index: FrameIndex(index),
            random_access: packet.is_sync,
            data: packet.data,
        })
        .collect();
    let configuration = VideoDecoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain,
        coded_dimensions: dimensions,
        output_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: encoder.config().decoder_config.clone(),
    };
    (configuration, samples)
}

/// The decode-order position of the second group's IDR picture.
fn second_idr(samples: &[EncodedVideoSample]) -> usize {
    let sync: Vec<usize> = (0..samples.len())
        .filter(|&index| samples[index].random_access)
        .collect();
    assert_eq!(sync.len(), 2, "the stream has two groups of pictures");
    sync[1]
}

/// Sets `no_output_of_prior_pics_flag` in every IDR slice segment of
/// `sample`: the bit after `first_slice_segment_in_pic_flag`, the first bit
/// of the slice segment header (§7.3.6.1).
fn set_no_output_of_prior_pics(sample: &mut EncodedVideoSample) {
    let mut offset = 0;
    let mut patched = 0;
    while offset < sample.data.len() {
        let length =
            u32::from_be_bytes(sample.data[offset..offset + 4].try_into().unwrap()) as usize;
        let nal = offset + 4;
        let nal_unit_type = (sample.data[nal] >> 1) & 0x3f;
        if matches!(nal_unit_type, IDR_W_RADL | IDR_N_LP) {
            let header = &mut sample.data[nal + 2];
            assert_eq!(*header & 0x40, 0, "the encoder writes the flag as 0");
            *header |= 0x40;
            patched += 1;
        }
        offset = nal + length;
    }
    assert!(patched > 0, "the sample has an IDR slice segment");
}

/// Appends an end-of-sequence NAL unit to `sample`.
fn append_end_of_sequence(sample: &mut EncodedVideoSample) {
    sample.data.extend_from_slice(&2_u32.to_be_bytes());
    sample.data.extend_from_slice(&[EOS_NUT << 1, 1]);
}

/// Every output frame, in output order, through the registered decoder.
fn decode(configuration: &VideoDecoderConfig, samples: &[EncodedVideoSample]) -> Vec<VideoFrame> {
    let mut decoder = native_hevc_video_decoder_factory()
        .create(configuration, &Limits::default())
        .unwrap();
    let cancellation = CancellationToken::new();
    let mut frames = Vec::new();
    for sample in samples {
        frames.extend(decoder.submit(sample, &cancellation).unwrap());
    }
    frames.extend(decoder.drain(&cancellation).unwrap());
    frames.into_iter().map(|decoded| decoded.frame).collect()
}

#[test]
fn every_picture_is_output_when_no_output_of_prior_pics_flag_is_0() {
    let (configuration, samples) = encode();
    assert_eq!(decode(&configuration, &samples).len() as u64, FRAMES);
}

#[test]
fn an_idr_picture_with_no_output_of_prior_pics_flag_discards_the_waiting_pictures() {
    let (configuration, mut samples) = encode();
    let reference = decode(&configuration, &samples);
    let idr = second_idr(&samples);
    set_no_output_of_prior_pics(&mut samples[idr]);
    let frames = decode(&configuration, &samples);

    // The pictures of the first group still waiting for output when the IDR
    // picture arrived are the last ones in output order; the rest of the
    // first group, and all of the second, are output unchanged.
    let discarded = reference.len() - frames.len();
    assert!(
        (1..GOP as usize).contains(&discarded),
        "{discarded} pictures were discarded"
    );
    let kept = GOP as usize - discarded;
    assert!(frames[..kept] == reference[..kept]);
    assert!(frames[kept..] == reference[GOP as usize..]);
}

#[test]
fn an_end_of_sequence_nal_unit_keeps_every_picture_before_it() {
    let (configuration, mut samples) = encode();
    let reference = decode(&configuration, &samples);
    let idr = second_idr(&samples);
    append_end_of_sequence(&mut samples[idr - 1]);
    assert!(decode(&configuration, &samples) == reference);

    // After an end of sequence the IDR picture still honors the flag.
    set_no_output_of_prior_pics(&mut samples[idr]);
    assert!(decode(&configuration, &samples).len() < reference.len());
}
