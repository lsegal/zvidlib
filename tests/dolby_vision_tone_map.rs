//! Tone mapping driven by real Dolby Vision RPUs (#982): the profile 8.1
//! fixture's per-frame metadata (see `tests/fixtures/dolby_vision/README.md`)
//! through `DmData::tone_map_metadata` into `zvidlib::tone_map`.

use std::future::Future;
use std::task::{Context, Poll, Waker};

use zvidlib::dolby_vision::{DmData, DmLevel, hevc_sample_rpu};
use zvidlib::io::MemorySource;
use zvidlib::media::{ColorRange, PixelFormat, Plane, VideoDimensions, VideoFrame};
use zvidlib::tone_map::{
    DisplayPrimaries, Hdr10Metadata, HdrSource, ToneMapPath, ToneMapTarget, TrimLevel, tone_map,
};
use zvidlib::{Limits, Mp4Demuxer, Mp4DemuxerOptions};

const HEVC_FIXTURE: &[u8] = include_bytes!("fixtures/dolby_vision/dv_p81_hevc.mp4");

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
    }
}

/// Every frame's display-management payload.
fn frames() -> Vec<DmData> {
    let demuxer = block_on(Mp4Demuxer::open(
        &MemorySource::new(HEVC_FIXTURE.to_vec()),
        Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    let track = &demuxer.tracks[0];
    let length_size = usize::from(track.decoder_config[8 + 21] & 3) + 1;
    track
        .samples
        .iter()
        .map(|s| {
            let sample = &HEVC_FIXTURE[s.offset as usize..(s.offset + u64::from(s.size)) as usize];
            hevc_sample_rpu(sample, length_size)
                .unwrap()
                .unwrap()
                .dm
                .unwrap()
        })
        .collect()
}

/// A 2x2 limited-range 10-bit 4:2:0 gray frame of luma `code`.
fn gray(code: u16) -> VideoFrame {
    VideoFrame::new(
        VideoDimensions {
            width: 2,
            height: 2,
        },
        PixelFormat::Yuv420p10,
        ColorRange::Limited,
        vec![
            Plane {
                data: code.to_le_bytes().repeat(4),
                stride: 4,
            },
            Plane {
                data: 512_u16.to_le_bytes().to_vec(),
                stride: 2,
            },
            Plane {
                data: 512_u16.to_le_bytes().to_vec(),
                stride: 2,
            },
        ],
        &Limits::default(),
    )
    .unwrap()
}

#[test]
fn fixture_rpus_give_per_frame_levels_and_resolved_trims() {
    let frames = frames();
    assert_eq!(frames.len(), 4);
    for (n, dm) in frames.iter().enumerate() {
        let n = n as u16;
        let metadata = dm.tone_map_metadata();
        let level1 = metadata.level1.unwrap();
        assert_eq!(
            (level1.min_pq, level1.max_pq, level1.avg_pq),
            (10 + n, 2081 + n, 1229 + n)
        );
        assert_eq!(metadata.level2.len(), 1);
        assert_eq!(metadata.level2[0].target_max_pq, 2851);
        // The level 8 trim for target display 1 is the 100-nit SDR trim.
        let (trim, level) = metadata
            .trim_for(ToneMapTarget::Sdr.peak_pq_code())
            .unwrap();
        assert_eq!(
            (trim.target_max_pq, trim.slope, level),
            (2081, 2048 + n, TrimLevel::Level8)
        );
    }
}

#[test]
fn fixture_level6_becomes_hdr10_static_metadata() {
    let metadata: Vec<_> = frames().iter().map(DmData::tone_map_metadata).collect();
    let hdr10 = Hdr10Metadata::from_dolby_vision(&metadata, DisplayPrimaries::P3_D65, 1000);
    assert_eq!(hdr10.mastering_display.max_luminance, 1000 * 10_000);
    assert_eq!(hdr10.mastering_display.min_luminance, 1);
    assert_eq!(hdr10.content_light_level.max_content_light_level, 1000);
    assert_eq!(hdr10.content_light_level.max_frame_average_light_level, 400);
    // The same values as the x265 `master-display` and `max-cll` the fixture
    // was encoded with.
    assert_eq!(
        hdr10.mastering_display.payload(),
        [
            0x33, 0xC2, 0x86, 0xC4, 0x1D, 0x4C, 0x0B, 0xB8, 0x84, 0xD0, 0x3E, 0x80, 0x3D, 0x13,
            0x40, 0x42, 0x00, 0x98, 0x96, 0x80, 0x00, 0x00, 0x00, 0x01,
        ]
    );
    assert_eq!(
        hdr10.content_light_level.payload(),
        [0x03, 0xE8, 0x01, 0x90]
    );
}

#[test]
fn an_edited_fixture_trim_changes_the_sdr_output() {
    let limits = Limits::default();
    let mut dm = frames().remove(0);
    // A 1000-nit frame, so the frame needs compressing for SDR.
    let mut level1 = dm.level1().unwrap();
    level1.max_pq = 3079;
    dm.set(DmLevel::Level1(level1)).unwrap();
    let before = dm.tone_map_metadata();
    let mut level8 = dm.level8()[0];
    level8.trim_slope = 1638;
    dm.set(DmLevel::Level8(level8)).unwrap();
    let after = dm.tone_map_metadata();

    // 203 nits: HDR reference white.
    let frame = gray(573);
    let source = HdrSource::pq();
    let (plain, path) =
        tone_map(&frame, Some(&before), &source, ToneMapTarget::Sdr, &limits).unwrap();
    assert_eq!(
        path,
        ToneMapPath::DolbyVision {
            trim: Some(TrimLevel::Level8)
        }
    );
    let (trimmed, _) =
        tone_map(&frame, Some(&after), &source, ToneMapTarget::Sdr, &limits).unwrap();
    assert!(trimmed.planes[0].data[0] < plain.planes[0].data[0]);

    // Without the RPU the same frame takes the fallback.
    let (_, path) = tone_map(&frame, None, &source, ToneMapTarget::Sdr, &limits).unwrap();
    assert_eq!(path, ToneMapPath::Fallback);
}
