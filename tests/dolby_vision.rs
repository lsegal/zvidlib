//! Dolby Vision RPUs (#977) read from real HEVC and AV1 streams: FFmpeg's
//! Dolby Vision RPU writer produced both fixtures (see
//! `tests/fixtures/dolby_vision/README.md`), so these tests check zvidlib's
//! parser against another implementation's output, frame by frame.

use std::future::Future;
use std::task::{Context, Poll, Waker};

use zvidlib::dolby_vision::{
    DmLevel, Level1, Level2, Level5, Level6, Level8, Rpu, av1_temporal_unit_rpu, hevc_sample_rpu,
};
use zvidlib::io::MemorySource;
use zvidlib::{Mp4Demuxer, Mp4DemuxerOptions};

const HEVC_FIXTURE: &[u8] = include_bytes!("fixtures/dolby_vision/dv_p81_hevc.mp4");
const AV1_FIXTURE: &[u8] = include_bytes!("fixtures/dolby_vision/dv_p10_av1.mp4");

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
    }
}

/// The fixture's video track's samples and its `hvcC`/`av1C` record.
fn samples(file: &'static [u8]) -> (Vec<&'static [u8]>, Vec<u8>) {
    let demuxer = block_on(Mp4Demuxer::open(
        &MemorySource::new(file.to_vec()),
        Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    let track = &demuxer.tracks[0];
    let samples = track
        .samples
        .iter()
        .map(|s| &file[s.offset as usize..s.offset as usize + s.size as usize])
        .collect();
    (samples, track.decoder_config.clone())
}

fn hevc_rpus() -> Vec<(Vec<u8>, Rpu)> {
    let (samples, hvcc) = samples(HEVC_FIXTURE);
    // The track's decoder configuration is the whole `hvcC` box.
    assert_eq!(&hvcc[4..8], b"hvcC");
    let length_size = usize::from(hvcc[8 + 21] & 3) + 1;
    samples
        .iter()
        .map(|sample| {
            let nal = type_62_nal(sample, length_size);
            let rpu = hevc_sample_rpu(sample, length_size).unwrap().unwrap();
            (nal, rpu)
        })
        .collect()
}

fn type_62_nal(sample: &[u8], length_size: usize) -> Vec<u8> {
    let mut pos = 0;
    while pos < sample.len() {
        let len = sample[pos..pos + length_size]
            .iter()
            .fold(0usize, |acc, b| (acc << 8) | usize::from(*b));
        let nal = &sample[pos + length_size..pos + length_size + len];
        if nal.first().is_some_and(|b| (b >> 1) & 0x3F == 62) {
            return nal.to_vec();
        }
        pos += length_size + len;
    }
    panic!("sample has no type 62 NAL unit");
}

/// The T.35 payload (after `metadata_type`, without the OBU's trailing
/// bits) and RPU of every AV1 sample.
fn av1_rpus() -> Vec<(Vec<u8>, Rpu)> {
    let (samples, _) = samples(AV1_FIXTURE);
    samples
        .iter()
        .map(|sample| {
            let t35 = t35_payload(sample);
            let rpu = av1_temporal_unit_rpu(sample).unwrap().unwrap();
            (t35, rpu)
        })
        .collect()
}

fn t35_payload(sample: &[u8]) -> Vec<u8> {
    let mut pos = 0;
    while pos < sample.len() {
        let header = sample[pos];
        pos += 1 + usize::from(header & 0x04 != 0);
        let mut size = 0usize;
        let mut shift = 0;
        loop {
            let byte = sample[pos];
            pos += 1;
            size |= usize::from(byte & 0x7F) << shift;
            shift += 7;
            if byte & 0x80 == 0 {
                break;
            }
        }
        let payload = &sample[pos..pos + size];
        pos += size;
        if (header >> 3) & 0x0F == 5 && payload[0] == 4 {
            let t35 = &payload[1..];
            // Drop the OBU's trailing bits: a final 0x80 byte here.
            assert_eq!(*t35.last().unwrap(), 0x80);
            return t35[..t35.len() - 1].to_vec();
        }
    }
    panic!("sample has no T.35 metadata OBU");
}

/// The metadata the fixtures' source RPUs carried on frame `frame`.
fn expected_levels(frame: u16) -> (Level1, Level2, Level5, Level6, Level8) {
    (
        Level1 {
            min_pq: 10 + frame,
            max_pq: 2081 + frame,
            avg_pq: 1229 + frame,
        },
        Level2 {
            target_max_pq: 2851,
            trim_slope: 2048 + frame,
            trim_offset: 2048,
            trim_power: 2048,
            trim_chroma_weight: 2048,
            trim_saturation_gain: 2048,
            ms_weight: -1,
        },
        Level5 {
            active_area_left_offset: 0,
            active_area_right_offset: 0,
            active_area_top_offset: 140,
            active_area_bottom_offset: 140,
        },
        Level6 {
            max_display_mastering_luminance: 1000,
            min_display_mastering_luminance: 1,
            max_content_light_level: 1000,
            max_frame_average_light_level: 400,
        },
        Level8 {
            target_display_index: 1,
            trim_slope: 2048 + frame,
            trim_offset: 2048,
            trim_power: 2048,
            trim_chroma_weight: 2048,
            trim_saturation_gain: 2048,
            ms_weight: 2048,
            ..Level8::default()
        },
    )
}

fn assert_levels(rpus: &[Rpu], carriage: &str) {
    assert_eq!(rpus.len(), 4, "{carriage}");
    for (frame, rpu) in rpus.iter().enumerate() {
        let dm = rpu.dm.as_ref().expect("display-management data");
        let (l1, l2, l5, l6, l8) = expected_levels(frame as u16);
        assert_eq!(dm.level1(), Some(l1), "{carriage} frame {frame}");
        assert_eq!(dm.level2(), vec![l2], "{carriage} frame {frame}");
        assert_eq!(dm.level5(), Some(l5), "{carriage} frame {frame}");
        assert_eq!(dm.level6(), Some(l6), "{carriage} frame {frame}");
        assert_eq!(dm.level8(), vec![l8], "{carriage} frame {frame}");
        assert_eq!(dm.source_min_pq, 62);
        assert_eq!(dm.source_max_pq, 3696);
        assert_eq!(dm.signal_bit_depth, 12);

        let header = &rpu.header;
        assert_eq!((header.rpu_type, header.rpu_format), (2, 18));
        assert_eq!(header.vdr_rpu_profile, 1);
        let depths = header
            .sequence_info
            .as_ref()
            .and_then(|s| s.bit_depths.as_ref())
            .unwrap();
        assert_eq!(depths.bl_bit_depth(), 10);
        assert_eq!(depths.vdr_bit_depth(), 12);
        assert!(depths.disable_residual_flag);
        let mapping = rpu.mapping.as_ref().expect("mapping data");
        for component in &mapping.components {
            assert_eq!(component.pivots(), [0, 1023]);
            assert_eq!(component.pieces.len(), 1);
        }
    }
}

#[test]
fn hevc_fixture_rpus_parse_to_their_source_metadata() {
    let rpus: Vec<Rpu> = hevc_rpus().into_iter().map(|(_, rpu)| rpu).collect();
    assert_levels(&rpus, "HEVC");
}

#[test]
fn av1_fixture_rpus_parse_to_their_source_metadata() {
    let rpus: Vec<Rpu> = av1_rpus().into_iter().map(|(_, rpu)| rpu).collect();
    assert_levels(&rpus, "AV1");
}

#[test]
fn unedited_rpus_write_back_byte_identically() {
    for (nal, rpu) in hevc_rpus() {
        assert_eq!(rpu.to_hevc_nal().unwrap(), nal);
        assert_eq!(Rpu::parse(&rpu.to_bytes().unwrap()).unwrap(), rpu);
    }
    for (t35, rpu) in av1_rpus() {
        assert_eq!(rpu.to_av1_t35().unwrap(), t35);
        let obu = rpu.to_av1_metadata_obu().unwrap();
        assert_eq!(av1_temporal_unit_rpu(&obu).unwrap().unwrap(), rpu);
    }
}

#[test]
fn edited_values_survive_a_write_and_parse_with_a_valid_crc() {
    for (nal, mut rpu) in hevc_rpus() {
        let dm = rpu.dm.as_mut().unwrap();
        let mut l1 = dm.level1().unwrap();
        l1.max_pq = 3079;
        dm.set(DmLevel::Level1(l1)).unwrap();
        let mut l6 = dm.level6().unwrap();
        l6.max_content_light_level = 600;
        dm.set(DmLevel::Level6(l6)).unwrap();
        let mut l8 = dm.level8()[0];
        l8.trim_offset = 1900;
        dm.set(DmLevel::Level8(l8)).unwrap();
        let mut l5 = dm.level5().unwrap();
        l5.active_area_top_offset = 0;
        dm.set(DmLevel::Level5(l5)).unwrap();
        let mut l2 = dm.level2()[0];
        l2.trim_power = 1000;
        dm.set(DmLevel::Level2(l2)).unwrap();

        let edited = rpu.to_hevc_nal().unwrap();
        assert_ne!(edited, nal);
        // `from_hevc_nal` checks the CRC, so this parse proves it was
        // recomputed.
        let reparsed = Rpu::from_hevc_nal(&edited).unwrap();
        assert_eq!(reparsed, rpu);
        let dm = reparsed.dm.unwrap();
        assert_eq!(dm.level1().unwrap().max_pq, 3079);
        assert_eq!(dm.level6().unwrap().max_content_light_level, 600);
        assert_eq!(dm.level8()[0].trim_offset, 1900);
        assert_eq!(dm.level5().unwrap().active_area_top_offset, 0);
        assert_eq!(dm.level2()[0].trim_power, 1000);
        // The blocks were rewritten in place, not appended.
        assert_eq!(
            dm.ext_blocks().count(),
            rpu.dm.as_ref().unwrap().ext_blocks().count()
        );
    }
    for (_, mut rpu) in av1_rpus() {
        let dm = rpu.dm.as_mut().unwrap();
        let mut l1 = dm.level1().unwrap();
        l1.avg_pq = 100;
        dm.set(DmLevel::Level1(l1)).unwrap();
        let obu = rpu.to_av1_metadata_obu().unwrap();
        let reparsed = av1_temporal_unit_rpu(&obu).unwrap().unwrap();
        assert_eq!(reparsed.dm.unwrap().level1().unwrap().avg_pq, 100);
    }
}

#[test]
fn a_corrupted_rpu_fails_its_crc() {
    let (nal, _) = hevc_rpus().remove(0);
    let mut corrupted = nal.clone();
    // A byte in the display-management payload, well clear of the header
    // and the emulation-prevention bytes.
    let index = corrupted.len() - 20;
    corrupted[index] ^= 0x10;
    let error = Rpu::from_hevc_nal(&corrupted).unwrap_err();
    assert_eq!(error.kind(), zvidlib::ErrorKind::MalformedMedia);
}
