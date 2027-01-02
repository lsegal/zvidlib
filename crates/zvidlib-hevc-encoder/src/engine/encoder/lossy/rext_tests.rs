//! The residual and PCM writers under the Format Range Extensions profiles:
//! Main 12, Main 4:2:2 10 and 12, and Main 4:4:4 at 8, 10 and 12 bits — the
//! parameter sets that declare them, and I, P and B pictures that decode to
//! exactly the writer's reconstruction, quantized and lossless, in zvidlib's
//! own decoder and in FFmpeg.

use super::*;
use crate::engine::encoder::pcm::encode_idr_pcm_au;
use crate::engine::encoder::sample::RextSample;
use crate::engine::sps::SeqParameterSet;
use zvidlib_bench_support::ffmpeg::{ffmpeg_available, ffmpeg_decode_planar};

type Main12 = RextSample<12, 1>;
type Main422_10 = RextSample<10, 2>;
type Main422_12 = RextSample<12, 2>;
type Main444 = RextSample<8, 3>;
type Main444_10 = RextSample<10, 3>;
type Main444_12 = RextSample<12, 3>;

type Planes<S> = (Vec<S>, Vec<S>, Vec<S>);

/// A textured frame at `S`'s depth and chroma format, drifting by a
/// fractional amount every frame with a bright square moving against it,
/// with chroma detail at the plane's own resolution and low bits an 8-bit
/// picture does not have.
fn moving_frame<S: Sample>(width: usize, height: usize, index: usize) -> Planes<S> {
    let t = index as f64;
    let max = f64::from(S::MAX_VALUE);
    let scale = max / 1023.0;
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
            S::clip((v * scale).round() as i32 + (i % 3) as i32)
        })
        .collect();
    let (cw, ch) = S::chroma_dims(width, height);
    let (step_x, step_y) = ((width / cw) as f64, (height / ch) as f64);
    let chroma = |phase: f64| -> Vec<S> {
        (0..cw * ch)
            .map(|i| {
                let (x, r) = ((i % cw) as f64 * step_x, (i / cw) as f64 * step_y);
                let v = 512.0
                    + 120.0 * ((x + t * 1.25) * 0.09 + phase).sin()
                    - 80.0 * ((r + t * 0.75) * 0.11).cos()
                    + 40.0 * ((x * 0.6 + r * 0.45) + phase).sin();
                S::clip((v * scale).round() as i32)
            })
            .collect()
    };
    (y, chroma(0.0), chroma(1.7))
}

fn planar<S: Sample>(recon: &ReconstructedPicture<S>) -> Vec<u16> {
    [&recon.y, &recon.cb, &recon.cr]
        .into_iter()
        .flatten()
        .map(|s| s.to_i32() as u16)
        .collect()
}

fn source_planar<S: Sample>(frame: &Planes<S>) -> Vec<u16> {
    [&frame.0, &frame.1, &frame.2]
        .into_iter()
        .flatten()
        .map(|s| s.to_i32() as u16)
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
fn encode_sequence<S: Sample>(
    frames: &[Planes<S>],
    width: usize,
    height: usize,
    qp: i32,
    rate_constrained: bool,
    b_pictures: usize,
) -> (Vec<u8>, Vec<ReconstructedPicture<S>>) {
    let mut stream = Vec::new();
    let mut recons: Vec<Option<ReconstructedPicture<S>>> = vec![None; frames.len()];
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

/// Every picture zvidlib's decoder returns for `stream`, as planar samples.
fn decode<S: Sample>(stream: &[u8]) -> Vec<Vec<u16>> {
    crate::engine::sequence::decode_annexb_sequence(stream)
        .expect("decode")
        .iter()
        .map(|frame| {
            let picture = &frame.picture;
            assert_eq!(picture.chroma_array_type(), S::CHROMA_FORMAT_IDC);
            assert_eq!(picture.bit_depth_luma(), S::BIT_DEPTH);
            assert_eq!(picture.bit_depth_chroma(), S::BIT_DEPTH);
            picture
                .to_planar_le16()
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect()
        })
        .collect()
}

/// FFmpeg's raw `pix_fmt` for `S`'s depth and chroma format.
fn ffmpeg_pix_fmt<S: Sample>() -> String {
    let chroma = match S::CHROMA_FORMAT_IDC {
        1 => "420",
        2 => "422",
        _ => "444",
    };
    match S::BIT_DEPTH {
        8 => format!("yuv{chroma}p"),
        depth => format!("yuv{chroma}p{depth}le"),
    }
}

/// The SPS of `au`, and the nine §7.3.3 Format Range Extensions constraint
/// flags of its `profile_tier_level( )`, read straight out of the RBSP:
/// `general_max_12bit_constraint_flag` first.
fn sps_and_constraints(au: &[u8]) -> (SeqParameterSet, [u8; 9]) {
    let units = crate::engine::nal::collect_nal_units(au).unwrap();
    let rbsp = &units
        .iter()
        .find(|u| u.header.nal_unit_type == 33)
        .expect("SPS")
        .rbsp;
    // Eight bits of SPS header, then profile space, tier and idc (8), the 32
    // compatibility flags and the four source flags.
    let bit = |n: usize| (rbsp[n / 8] >> (7 - n % 8)) & 1;
    let flags = std::array::from_fn(|i| bit(8 + 8 + 32 + 4 + i));
    (SeqParameterSet::parse(rbsp).unwrap(), flags)
}

fn check_parameter_sets<S: Sample>(flags: [u8; 9]) {
    let (width, height) = (32, 32);
    let (y, cb, cr) = moving_frame::<S>(width, height, 0);
    let lossy = encode_idr_residual_au(&y, &cb, &cr, width, height, 22).unwrap().0;
    let pcm = encode_idr_pcm_au(&y, &cb, &cr, width, height).unwrap();
    for au in [lossy, pcm] {
        let (sps, constraints) = sps_and_constraints(&au);
        assert_eq!(sps.ptl.general_profile_idc, 4, "Format Range Extensions");
        assert_eq!(sps.chroma_format_idc, S::CHROMA_FORMAT_IDC);
        let depth = S::BIT_DEPTH - 8;
        assert_eq!(
            (sps.bit_depth_luma_minus8, sps.bit_depth_chroma_minus8),
            (depth, depth)
        );
        let pcm = sps.pcm.expect("PCM is enabled");
        assert_eq!(
            (pcm.bit_depth_luma_minus1, pcm.bit_depth_chroma_minus1),
            (S::BIT_DEPTH - 1, S::BIT_DEPTH - 1)
        );
        assert_eq!(constraints, flags, "Table A.2 constraint flags");
    }
}

/// The parameter sets declare `general_profile_idc` 4 with the Table A.2
/// constraint flags of exactly the profile each depth and chroma format is:
/// max 12-bit, 10-bit, 8-bit, 4:2:2 and 4:2:0, monochrome, intra, one
/// picture only and lower bit rate.
#[test]
fn range_extensions_parameter_sets_declare_their_profile() {
    check_parameter_sets::<Main12>([1, 0, 0, 1, 1, 0, 0, 0, 1]);
    check_parameter_sets::<Main422_10>([1, 1, 0, 1, 0, 0, 0, 0, 1]);
    check_parameter_sets::<Main422_12>([1, 0, 0, 1, 0, 0, 0, 0, 1]);
    check_parameter_sets::<Main444>([1, 1, 1, 0, 0, 0, 0, 0, 1]);
    check_parameter_sets::<Main444_10>([1, 1, 0, 0, 0, 0, 0, 0, 1]);
    check_parameter_sets::<Main444_12>([1, 0, 0, 0, 0, 0, 0, 0, 1]);
}

/// Main and Main 10 keep their own profiles.
#[test]
fn main_and_main10_parameter_sets_are_unchanged() {
    let y = vec![16u8; 256];
    let c = vec![128u8; 64];
    let (sps, _) = sps_and_constraints(&encode_idr_pcm_au(&y, &c, &c, 16, 16).unwrap());
    assert_eq!((sps.ptl.general_profile_idc, sps.chroma_format_idc), (1, 1));
    let y = vec![64u16; 256];
    let c = vec![512u16; 64];
    let (sps, _) = sps_and_constraints(&encode_idr_pcm_au(&y, &c, &c, 16, 16).unwrap());
    assert_eq!((sps.ptl.general_profile_idc, sps.chroma_format_idc), (2, 1));
}

fn check_sequence_decodes<S: Sample>(qps: &[i32]) {
    let (width, height) = (64, 48);
    let frames: Vec<Planes<S>> = (0..5).map(|i| moving_frame(width, height, i)).collect();
    for b_pictures in [0, 2] {
        for rate_constrained in [false, true] {
            for &qp in qps {
                let (stream, recons) =
                    encode_sequence(&frames, width, height, qp, rate_constrained, b_pictures);
                let decoded = decode::<S>(&stream);
                assert_eq!(decoded.len(), frames.len(), "qp {qp}: frame count");
                for (index, (samples, recon)) in decoded.iter().zip(&recons).enumerate() {
                    assert!(
                        *samples == planar(recon),
                        "{}-bit chroma format {}, {b_pictures} B, qp {qp}, rate_constrained \
                         {rate_constrained}: picture {index} diverged",
                        S::BIT_DEPTH,
                        S::CHROMA_FORMAT_IDC,
                    );
                }
            }
        }
    }
}

/// Every I, P and B picture decodes to exactly the reconstruction the writer
/// predicted the next pictures from, across each depth's whole `SliceQpY`
/// range, at both operating points.
#[test]
fn range_extensions_pictures_decode_to_the_encoders_reconstruction() {
    check_sequence_decodes::<Main12>(&[-24, -7, 20, 51]);
    check_sequence_decodes::<Main422_10>(&[-12, 0, 26, 51]);
    check_sequence_decodes::<Main422_12>(&[-24, 10, 40]);
    check_sequence_decodes::<Main444>(&[0, 22, 37, 51]);
    check_sequence_decodes::<Main444_10>(&[-12, 14, 45]);
    check_sequence_decodes::<Main444_12>(&[-24, 30, 51]);
}

fn check_pcm_is_lossless<S: Sample>() {
    let (width, height) = (48, 32);
    let frame = moving_frame::<S>(width, height, 3);
    let (y, cb, cr) = &frame;
    let au = encode_idr_pcm_au(y, cb, cr, width, height).unwrap();
    let decoded = decode::<S>(&au);
    assert_eq!(decoded, [source_planar(&frame)]);
    if ffmpeg_available() {
        let samples = y.len() + cb.len() + cr.len();
        let ffmpeg = ffmpeg_decode_planar("hevc", &au, &ffmpeg_pix_fmt::<S>(), samples);
        assert_eq!(ffmpeg, [source_planar(&frame)], "FFmpeg");
    }
}

/// The lossless PCM writer keeps every sample of every format, in both
/// decoders.
#[test]
fn range_extensions_pcm_pictures_are_lossless() {
    check_pcm_is_lossless::<Main12>();
    check_pcm_is_lossless::<Main422_10>();
    check_pcm_is_lossless::<Main422_12>();
    check_pcm_is_lossless::<Main444>();
    check_pcm_is_lossless::<Main444_10>();
    check_pcm_is_lossless::<Main444_12>();
}

fn check_ffmpeg_reproduces<S: Sample>(qps: &[i32]) {
    let (width, height) = (96, 64);
    let frames: Vec<Planes<S>> = (0..7).map(|i| moving_frame(width, height, i)).collect();
    let samples = {
        let (y, cb, cr) = &frames[0];
        y.len() + cb.len() + cr.len()
    };
    for &qp in qps {
        let (stream, recons) = encode_sequence(&frames, width, height, qp, qp > 30, 2);
        let decoded = ffmpeg_decode_planar("hevc", &stream, &ffmpeg_pix_fmt::<S>(), samples);
        assert_eq!(decoded.len(), frames.len(), "qp {qp}: frame count");
        for (index, (samples, recon)) in decoded.iter().zip(&recons).enumerate() {
            assert!(
                *samples == planar(recon),
                "{}-bit chroma format {}, qp {qp}: FFmpeg diverged at picture {index}",
                S::BIT_DEPTH,
                S::CHROMA_FORMAT_IDC,
            );
        }
    }
}

/// FFmpeg, an independent Range Extensions decoder, reproduces the writer's
/// reconstruction exactly for every format, fine and coarse.
#[test]
fn ffmpeg_reproduces_range_extensions_pictures_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    check_ffmpeg_reproduces::<Main12>(&[-24, 8, 44]);
    check_ffmpeg_reproduces::<Main422_10>(&[-12, 24, 51]);
    check_ffmpeg_reproduces::<Main422_12>(&[-20, 36]);
    check_ffmpeg_reproduces::<Main444>(&[4, 34, 51]);
    check_ffmpeg_reproduces::<Main444_10>(&[-12, 28]);
    check_ffmpeg_reproduces::<Main444_12>(&[-24, 40]);
}

fn psnr<S: Sample>(source: &Planes<S>, recon: &ReconstructedPicture<S>) -> f64 {
    let source = source_planar(source);
    let sse: f64 = source
        .iter()
        .zip(planar(recon))
        .map(|(&a, b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    10.0 * (f64::from(S::MAX_VALUE).powi(2) * source.len() as f64 / sse.max(1e-9)).log10()
}

/// Distortion tracks the quantizer across the 12-bit range, whose finest
/// `SliceQpY` is -24, and with the chroma planes at full resolution.
#[test]
fn range_extensions_distortion_tracks_the_qp_range() {
    fn check<S: Sample>(qps: &[i32]) {
        let (width, height) = (64, 48);
        let frame = moving_frame::<S>(width, height, 0);
        let (y, cb, cr) = &frame;
        let psnr: Vec<f64> = qps
            .iter()
            .map(|&qp| {
                let (_, recon) = encode_idr_residual_au(y, cb, cr, width, height, qp).unwrap();
                psnr(&frame, &recon)
            })
            .collect();
        for pair in psnr.windows(2) {
            assert!(pair[0] > pair[1], "PSNR is not monotone in QP: {psnr:?}");
        }
        assert!(psnr[0] > 60.0, "finest QP decoded at {:.2} dB", psnr[0]);
    }
    check::<Main12>(&[-24, -12, 0, 12, 24, 36, 51]);
    check::<Main422_10>(&[-12, 0, 12, 24, 36, 51]);
    check::<Main444_12>(&[-24, -6, 12, 30, 51]);
}

/// The writer takes exactly its depth's `SliceQpY` range: -24..=51 at 12 bits.
#[test]
fn twelve_bit_qp_range_reaches_minus_24() {
    let (y, cb, cr) = moving_frame::<Main444_12>(16, 16, 0);
    for qp in [-24, 51] {
        assert!(encode_idr_residual_au(&y, &cb, &cr, 16, 16, qp).is_ok());
    }
    for qp in [-25, 52] {
        assert!(encode_idr_residual_au(&y, &cb, &cr, 16, 16, qp).is_err());
    }
}

/// A plane sized for another chroma format is refused rather than misread.
#[test]
fn chroma_planes_must_match_the_chroma_format() {
    let (y, cb, cr) = moving_frame::<Main12>(16, 16, 0);
    // 4:2:2-sized chroma under a 4:2:0 sample type.
    let wide: Vec<Main12> = cb.iter().flat_map(|&s| [s, s]).collect();
    assert!(encode_idr_residual_au(&y, &cb, &cr, 16, 16, 20).is_ok());
    for result in [
        encode_idr_residual_au(&y, &wide, &cr, 16, 16, 20).map(|(au, _)| au),
        encode_idr_pcm_au(&y, &wide, &cr, 16, 16),
    ] {
        assert!(matches!(
            result,
            Err(PcmEncodeError::PlaneSize { plane: "cb", .. })
        ));
    }
}
