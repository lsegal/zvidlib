//! The residual writer at 10 bits: HEVC Main 10 I, P and B pictures, and
//! everything about them that depends on the depth — the reconstruction a
//! decoder holds, the extended `SliceQpY` range, the parameter sets, and SAO
//! offsets wider than 8-bit `sao_offset_abs` can carry.

use super::*;
use crate::engine::encoder::recon::sao_offset_max;
use crate::engine::sps::SeqParameterSet;
use zvidlib_bench_support::ffmpeg::{ffmpeg_available, ffmpeg_decode_10bit};

type Planes = (Vec<u16>, Vec<u16>, Vec<u16>);

/// A textured 10-bit frame drifting by a fractional amount every frame, with
/// a bright square moving against it, and detail in the two low bits an
/// 8-bit picture does not have.
fn moving_frame(width: usize, height: usize, index: usize) -> Planes {
    let t = index as f64;
    let texture = |x: f64, y: f64| {
        let (fx, fy) = (x + t * 1.25, y + t * 0.75);
        512.0 + 220.0 * (fx * 0.23).sin() * (fy * 0.17).cos() + 80.0 * (fx * 0.71 + fy * 0.4).sin()
    };
    let (sx, sy) = (8.0 + t * 2.5, 6.0 + t * 1.5);
    let y = (0..width * height)
        .map(|i| {
            let (x, r) = ((i % width) as f64, (i / width) as f64);
            let inside = x >= sx && x < sx + 13.0 && r >= sy && r < sy + 11.0;
            let v = if inside { 940.0 } else { texture(x, r) };
            (v.round() + (i % 3) as f64).clamp(0.0, 1023.0) as u16
        })
        .collect();
    let chroma = |phase: f64| -> Vec<u16> {
        (0..(width / 2) * (height / 2))
            .map(|i| {
                let (x, r) = (
                    (i % (width / 2)) as f64 * 2.0,
                    (i / (width / 2)) as f64 * 2.0,
                );
                let v = 512.0 + 120.0 * ((x + t * 1.25) * 0.09 + phase).sin()
                    - 80.0 * ((r + t * 0.75) * 0.11).cos();
                v.round().clamp(0.0, 1023.0) as u16
            })
            .collect()
    };
    (y, chroma(0.0), chroma(1.7))
}

fn planar(recon: &ReconstructedPicture<u16>) -> Vec<u16> {
    [&recon.y, &recon.cb, &recon.cr]
        .into_iter()
        .flatten()
        .copied()
        .collect()
}

#[derive(Clone, Copy)]
enum Coding {
    Idr,
    P(usize),
    B(usize, usize),
}

/// Anchors every `b_pictures + 1` pictures, each followed by the B pictures
/// shown before it, as the factory orders them.
fn coding_order(count: usize, b_pictures: usize) -> Vec<(usize, Coding)> {
    let mut order = vec![(0, Coding::Idr)];
    let mut anchor = 0;
    while anchor + 1 < count {
        let next = (anchor + b_pictures + 1).min(count - 1);
        order.push((next, Coding::P(anchor)));
        order.extend((anchor + 1..next).map(|i| (i, Coding::B(anchor, next))));
        anchor = next;
    }
    order
}

/// `frames` coded in [`coding_order`]: the Annex B stream in decoding order
/// and each picture's reconstruction in presentation order.
fn encode_sequence(
    frames: &[Planes],
    width: usize,
    height: usize,
    qp: i32,
    rate_constrained: bool,
    b_pictures: usize,
) -> (Vec<u8>, Vec<ReconstructedPicture<u16>>) {
    let mut stream = Vec::new();
    let mut recons: Vec<Option<ReconstructedPicture<u16>>> = vec![None; frames.len()];
    for (index, coding) in coding_order(frames.len(), b_pictures) {
        let (y, cb, cr) = &frames[index];
        let reference = |i: usize| ReferencePicture {
            picture: recons[i].as_ref().expect("anchors are coded first"),
            poc: i as i32,
        };
        let poc = index as i32;
        let (au, recon) = match coding {
            Coding::Idr => encode_idr_residual_au_reordered(
                y,
                cb,
                cr,
                width,
                height,
                qp,
                rate_constrained,
                b_pictures as u32,
            ),
            Coding::P(past) => encode_inter_residual_au(
                y,
                cb,
                cr,
                width,
                height,
                qp,
                rate_constrained,
                poc,
                Prediction::P(reference(past)),
            ),
            Coding::B(past, future) => encode_inter_residual_au(
                y,
                cb,
                cr,
                width,
                height,
                qp,
                rate_constrained,
                poc,
                Prediction::B {
                    past: reference(past),
                    future: reference(future),
                },
            ),
        }
        .unwrap();
        stream.extend_from_slice(&au);
        recons[index] = Some(recon);
    }
    (stream, recons.into_iter().map(Option::unwrap).collect())
}

fn psnr10(source: &Planes, recon: &ReconstructedPicture<u16>) -> f64 {
    let source: Vec<u16> = [&source.0, &source.1, &source.2]
        .into_iter()
        .flatten()
        .copied()
        .collect();
    let sse: f64 = source
        .iter()
        .zip(planar(recon))
        .map(|(&a, b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    10.0 * (1023f64.powi(2) * source.len() as f64 / sse.max(1e-9)).log10()
}

/// The parameter sets of a 10-bit IDR picture declare Main 10: profile 2,
/// `BitDepthY == BitDepthC == 10`, and PCM samples at the full depth.
#[test]
fn ten_bit_parameter_sets_declare_main10() {
    let (y, cb, cr) = moving_frame(32, 32, 0);
    let (au, _) = encode_idr_residual_au(&y, &cb, &cr, 32, 32, 22).unwrap();
    let units = crate::engine::nal::collect_nal_units(&au).unwrap();
    let rbsp = |kind| {
        &units
            .iter()
            .find(|u| u.header.nal_unit_type == kind)
            .expect("parameter set")
            .rbsp
    };
    let sps = SeqParameterSet::parse(rbsp(33)).unwrap();
    assert_eq!(sps.ptl.general_profile_idc, 2);
    assert_eq!(
        (sps.bit_depth_luma_minus8, sps.bit_depth_chroma_minus8),
        (2, 2)
    );
    let pcm = sps.pcm.expect("PCM is enabled");
    assert_eq!(
        (pcm.bit_depth_luma_minus1, pcm.bit_depth_chroma_minus1),
        (9, 9)
    );
    let vps = crate::engine::vps::HevcVps::parse(rbsp(32)).unwrap();
    assert_eq!(vps.ptl.general_profile_idc, 2);
}

/// Every I, P and B picture decodes to exactly the reconstruction the writer
/// predicted the next pictures from, over the whole 10-bit `SliceQpY` range
/// including the six steps below 0 that only a deeper stream has, at both
/// operating points.
#[test]
fn ten_bit_pictures_decode_to_the_encoders_reconstruction() {
    let (width, height) = (64, 48);
    let frames: Vec<Planes> = (0..6).map(|i| moving_frame(width, height, i)).collect();
    for b_pictures in [0, 2] {
        for rate_constrained in [false, true] {
            for qp in [-12, -5, 0, 18, 30, 45, 51] {
                let (stream, recons) =
                    encode_sequence(&frames, width, height, qp, rate_constrained, b_pictures);
                let decoded =
                    crate::engine::sequence::decode_annexb_sequence(&stream).expect("decode");
                assert_eq!(decoded.len(), frames.len(), "qp {qp}: frame count");
                for (index, (frame, recon)) in decoded.iter().zip(&recons).enumerate() {
                    assert!(frame.picture.to_planar_u8().is_none(), "a 10-bit picture");
                    let samples: Vec<u16> = frame
                        .picture
                        .to_planar_le16()
                        .chunks_exact(2)
                        .map(|b| u16::from_le_bytes([b[0], b[1]]))
                        .collect();
                    assert!(
                        samples == planar(recon),
                        "{b_pictures} B, qp {qp}, rate_constrained {rate_constrained}: \
                         picture {index} diverged"
                    );
                }
            }
        }
    }
}

/// FFmpeg, an independent Main 10 decoder, reproduces the writer's 10-bit
/// reconstruction exactly at both ends of the range.
#[test]
fn ffmpeg_reproduces_ten_bit_pictures_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    let (width, height) = (96, 64);
    let frames: Vec<Planes> = (0..7).map(|i| moving_frame(width, height, i)).collect();
    for qp in [-12, 4, 34, 51] {
        let (stream, recons) = encode_sequence(&frames, width, height, qp, qp > 30, 2);
        let decoded = ffmpeg_decode_10bit("hevc", &stream, width, height);
        assert_eq!(decoded.len(), frames.len(), "qp {qp}: frame count");
        for (index, (samples, recon)) in decoded.iter().zip(&recons).enumerate() {
            assert!(
                *samples == planar(recon),
                "qp {qp}: FFmpeg diverged at picture {index}"
            );
        }
    }
}

/// Distortion tracks the quantizer across the extended range: QP 0 is not the
/// finest a 10-bit stream can code, and each step below it buys more.
#[test]
fn ten_bit_distortion_tracks_the_extended_qp_range() {
    let (width, height) = (64, 48);
    let frame = moving_frame(width, height, 0);
    let (y, cb, cr) = &frame;
    let psnr: Vec<f64> = [-12, -6, 0, 12, 24, 36, 51]
        .into_iter()
        .map(|qp| {
            let (_, recon) = encode_idr_residual_au(y, cb, cr, width, height, qp).unwrap();
            psnr10(&frame, &recon)
        })
        .collect();
    for pair in psnr.windows(2) {
        assert!(pair[0] > pair[1], "PSNR is not monotone in QP: {psnr:?}");
    }
    assert!(psnr[0] > 60.0, "QP -12 decoded at {:.2} dB", psnr[0]);
    assert!(psnr[6] > 20.0, "QP 51 decoded at {:.2} dB", psnr[6]);
}

/// `QpBdOffsetY` makes `SliceQpY` mean the same step relative to the sample
/// range at either depth, so the same picture at the same QP lands at about
/// the same PSNR coded at 10 bits as at 8: within a decibel over the whole
/// 8-bit range on this picture.
#[test]
fn equal_qp_codes_equal_quality_at_either_depth() {
    let (width, height) = (64, 48);
    let frame = moving_frame(width, height, 0);
    let (y, cb, cr) = &frame;
    let narrow = |v: &Vec<u16>| {
        v.iter()
            .map(|&s| ((s + 2) >> 2).min(255) as u8)
            .collect::<Vec<u8>>()
    };
    let (y8, cb8, cr8) = (narrow(y), narrow(cb), narrow(cr));
    for qp in [0, 12, 22, 32, 42, 51] {
        let (_, deep) = encode_idr_residual_au(y, cb, cr, width, height, qp).unwrap();
        let (_, shallow) = encode_idr_residual_au(&y8, &cb8, &cr8, width, height, qp).unwrap();
        let psnr10 = psnr10(&frame, &deep);
        let sse8: f64 = [(&y8, &shallow.y), (&cb8, &shallow.cb), (&cr8, &shallow.cr)]
            .into_iter()
            .flat_map(|(a, b)| a.iter().zip(b.iter()))
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        let count = (y8.len() + cb8.len() + cr8.len()) as f64;
        let psnr8 = 10.0 * (255f64.powi(2) * count / sse8.max(1e-9)).log10();
        assert!(
            (psnr10 - psnr8).abs() < 1.5,
            "qp {qp}: 10-bit {psnr10:.2} dB against 8-bit {psnr8:.2} dB"
        );
    }
}

/// The writer takes exactly its depth's `SliceQpY` range: -12..=51 at 10
/// bits, 0..=51 at 8.
#[test]
fn the_qp_range_follows_the_bit_depth() {
    let (y, cb, cr) = moving_frame(16, 16, 0);
    for qp in [-12, 51] {
        assert!(encode_idr_residual_au(&y, &cb, &cr, 16, 16, qp).is_ok());
    }
    for qp in [-13, 52] {
        assert!(encode_idr_residual_au(&y, &cb, &cr, 16, 16, qp).is_err());
    }
    let narrow = |v: &Vec<u16>| v.iter().map(|&s| (s >> 2) as u8).collect::<Vec<u8>>();
    let (y8, cb8, cr8) = (narrow(&y), narrow(&cb), narrow(&cr));
    assert!(encode_idr_residual_au(&y8, &cb8, &cr8, 16, 16, 0).is_ok());
    assert!(encode_idr_residual_au(&y8, &cb8, &cr8, 16, 16, -1).is_err());
}

/// A 10-bit plane's `sao_offset_abs` reaches 31, where an 8-bit one stops at
/// 7: a reconstruction biased 20 below its source on one CTB's band is
/// corrected by a band offset of 20 (with the search free to price it), and
/// the picture SAO filtered with is the source again there.
#[test]
fn ten_bit_sao_offsets_reach_past_the_eight_bit_bound() {
    assert_eq!((sao_offset_max(8), sao_offset_max(10)), (7, 31));
    let (width, height) = (16, 16);
    // A flat source, so every sample of the CTB is in one band and edge
    // offset sees no edges.
    let y = vec![600u16; width * height];
    let c = vec![512u16; width * height / 4];
    let mut recon = ReconstructedPicture {
        y: vec![580u16; width * height],
        cb: c.clone(),
        cr: c.clone(),
        width,
        height,
    };
    let grid = sao_reconstruction(
        &mut recon,
        SourcePlanes {
            y: &y,
            cb: &c,
            cr: &c,
            width,
            height,
        },
        0,
    );
    let luma = grid[0].components[0];
    assert_eq!(luma.sao_type_idx, 1, "band offset");
    assert!(
        luma.offset_val.contains(&20),
        "the offset is the whole bias: {:?}",
        luma.offset_val
    );
    assert!(recon.y == y, "SAO did not restore the source");
}
