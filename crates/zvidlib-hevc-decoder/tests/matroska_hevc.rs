//! HEVC read from Matroska (#773): FFmpeg-made `.mkv` remuxes of HEVC Main
//! and Main 10 streams with B-frames decode, frame for frame through
//! `ExactFrameReader::get(n)`, exactly as the same streams in MP4 do.
#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions, Track, WebmDemuxer, WebmDemuxerOptions};
use zvidlib_core::io::MemorySource;
use zvidlib_core::{
    CancellationToken, Codec, CodecProfile, ColorRange, ExactFrameReader, FrameIndex,
    HardwarePreference, Limits, PixelFormat, VideoDecoderConfig, VideoFrame,
};
use zvidlib_hevc_decoder::native_hevc_video_decoder_factory;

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

/// Every frame of `track`, read with `get(n)` in order and then through
/// backward and forward seeks across its groups of pictures.
fn frames(
    track: &Track,
    source: &MemorySource,
    profile: CodecProfile,
    output_format: PixelFormat,
) -> Vec<(u64, VideoFrame)> {
    let limits = Limits::default();
    let configuration = VideoDecoderConfig {
        codec: Codec::Hevc,
        profile,
        coded_dimensions: track.dimensions.expect("a video track has dimensions"),
        output_format,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: track.decoder_config.clone(),
    };
    let factory = native_hevc_video_decoder_factory();
    let samples = block_on(track.to_encoded_video_samples(source, &limits)).unwrap();
    let count = samples.len() as u64;
    let mut reader = ExactFrameReader::new(&factory, configuration, samples, limits).unwrap();
    let cancellation = CancellationToken::new();
    (0..count)
        .chain([count - 1, 2, count / 2 + 1, 0, count - 2])
        .map(|index| {
            let frame = reader.get(FrameIndex(index), &cancellation).unwrap();
            (index, frame)
        })
        .collect()
}

fn assert_mkv_decodes_like_mp4(
    mp4: &[u8],
    mkv: &[u8],
    profile: CodecProfile,
    output_format: PixelFormat,
) {
    let mp4_source = MemorySource::new(mp4.to_vec());
    let mkv_source = MemorySource::new(mkv.to_vec());
    let movie = block_on(Mp4Demuxer::open(&mp4_source, Mp4DemuxerOptions::default())).unwrap();
    let matroska = block_on(WebmDemuxer::open(
        &mkv_source,
        WebmDemuxerOptions::default(),
    ))
    .unwrap();
    assert_eq!(matroska.doc_type, "matroska");
    let (from_mp4, from_mkv) = (&movie.tracks[0], &matroska.tracks[0]);
    assert_eq!(from_mkv.codec, Codec::Hevc);
    // FFmpeg rewrites the record when it muxes Matroska (its parameter-set
    // arrays need not match the MP4's byte for byte), so only its box is
    // compared; the decoded frames below are what must match.
    assert_eq!(&from_mkv.decoder_config[4..8], b"hvcC");
    assert_eq!(from_mkv.samples.len(), from_mp4.samples.len());
    assert!(
        from_mkv
            .samples
            .iter()
            .any(|sample| i64::try_from(sample.dts).unwrap() != sample.pts),
        "the fixture must reorder frames"
    );

    let expected = frames(from_mp4, &mp4_source, profile, output_format);
    let actual = frames(from_mkv, &mkv_source, profile, output_format);
    assert_eq!(actual.len(), expected.len());
    for ((index, actual), (_, expected)) in actual.iter().zip(&expected) {
        assert_eq!(actual.pixel_format, output_format, "frame {index}");
        assert!(actual == expected, "frame {index} differs from the MP4's");
    }
}

#[test]
fn hevc_main_in_matroska_decodes_like_the_same_stream_in_mp4() {
    assert_mkv_decodes_like_mp4(
        include_bytes!("fixtures/bbb_hevc_main_128x72.mp4"),
        include_bytes!("fixtures/bbb_hevc_main_128x72.mkv"),
        CodecProfile::HevcMain,
        PixelFormat::Rgba8,
    );
}

#[test]
fn hevc_main10_in_matroska_decodes_like_the_same_stream_in_mp4() {
    assert_mkv_decodes_like_mp4(
        include_bytes!("fixtures/bbb_hevc_main10_128x72.mp4"),
        include_bytes!("fixtures/bbb_hevc_main10_128x72.mkv"),
        CodecProfile::HevcMain10,
        PixelFormat::Yuv420p10,
    );
}
