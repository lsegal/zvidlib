//! High 10 streams against FFmpeg's H.264 decoder and zvidlib's own: each
//! must reproduce the encoder's 10-bit reconstruction exactly, across the
//! whole `QPY` range down to `-QpBdOffsetY`.

use crate::frame::{FrameEncoder, Picture, PictureType, qp_bd_offset};
use crate::params::StreamParameters;
use crate::tests::{
    annex_b, assert_zvidlib_decodes, coding_order, cropped_at, detailed_picture, moving_picture,
};
use zvidlib_bench_support::ffmpeg::{ffmpeg_available, ffmpeg_decode_10bit};

/// `picture` at 10 bits: each 8-bit sample four times over plus a pattern of
/// the two low bits 8-bit content lacks, with a patch at each end of the
/// range so prediction, interpolation and reconstruction clip at 0 and 1023.
pub(crate) fn ten_bit(
    picture: fn(usize, usize, usize) -> Picture,
) -> impl Fn(usize, usize, usize) -> Picture {
    move |width, height, index| {
        let mut picture = picture(width, height, index);
        for (plane, scale) in [
            (&mut picture.y, 1),
            (&mut picture.cb, 2),
            (&mut picture.cr, 2),
        ] {
            let plane_width = plane.width;
            for (at, sample) in plane.data.iter_mut().enumerate() {
                let (x, y) = (at % plane_width, at / plane_width);
                let low = ((x * 3 + y * 5 + index) % 4) as u16;
                *sample = *sample * 4 + low;
                let (px, py) = ((x * scale + index * 2) % 48, y * scale);
                if px < 10 && py < 10 {
                    *sample = 1023 - low;
                } else if (20..30).contains(&px) && py < 10 {
                    *sample = low;
                }
            }
        }
        picture
    }
}

/// Encodes `frames` 10-bit pictures drawn by `picture` as a High 10 stream,
/// CABAC or CAVLC coded, at `QPY` `qp` (B pictures two coarser), returning
/// the stream's NAL units, parameter sets first, and the cropped
/// reconstructions in output order as zvidlib's decoder lays them out.
fn encode_high10(
    picture: &impl Fn(usize, usize, usize) -> Picture,
    (width, height): (usize, usize),
    (frames, keyframe_interval, b_pictures): (usize, usize, usize),
    qp: i32,
    cabac: bool,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let parameters = StreamParameters {
        width: width as u32,
        height: height as u32,
        level_idc: 40,
        cabac,
        b_pictures: b_pictures > 0,
        transform_8x8: true,
        bit_depth: 10,
        chroma_422: false,
    };
    let mut encoder = FrameEncoder::new(
        width.div_ceil(16),
        height.div_ceil(16),
        cabac,
        b_pictures > 0,
    )
    .with_transform_8x8(true)
    .with_bit_depth(10);
    let mut units = vec![parameters.sps(), parameters.pps()];
    let mut reconstructions = vec![Vec::new(); frames];
    for (index, kind) in coding_order(frames, keyframe_interval, b_pictures) {
        let qp = if kind == PictureType::B {
            (qp + 2).min(51)
        } else {
            qp
        };
        let (nal, coded) = encoder.encode(&picture(width, height, index), kind, index as u64, qp);
        assert_eq!(coded, kind, "frame {index}");
        units.push(nal);
        let recon = encoder.reconstruction().expect("a coded picture");
        reconstructions[index] = cropped_at(recon, width, height, 10);
    }
    (units, reconstructions)
}

/// Encodes with [`encode_high10`] and checks that zvidlib's decoder, and
/// FFmpeg's when `ffmpeg`, reproduce the reconstruction exactly.
fn encode_and_compare(
    picture: &impl Fn(usize, usize, usize) -> Picture,
    size: (usize, usize),
    schedule: (usize, usize, usize),
    qp: i32,
    cabac: bool,
    ffmpeg: bool,
) {
    let (units, expected) = encode_high10(picture, size, schedule, qp, cabac);
    let what = format!("High 10 {size:?} qp {qp} (CABAC {cabac}, schedule {schedule:?})");
    assert_zvidlib_decodes(&units, &expected, &what);
    if !ffmpeg {
        return;
    }
    let (width, height) = size;
    let decoded = ffmpeg_decode_10bit("h264", &annex_b(&units), width, height);
    assert_eq!(decoded.len(), expected.len(), "{what}: FFmpeg frame count");
    for (index, (decoded, expected)) in decoded.iter().zip(&expected).enumerate() {
        let bytes: Vec<u8> = decoded.iter().flat_map(|s| s.to_le_bytes()).collect();
        if let Some(first) = bytes.iter().zip(expected).position(|(a, b)| a != b) {
            let sample = first / 2;
            panic!(
                "{what}: FFmpeg's output frame {index} differs from the reconstruction first at \
                 sample {sample} (luma row {}, column {})",
                sample / width,
                sample % width
            );
        }
    }
}

#[test]
fn zvidlib_and_ffmpeg_reproduce_high10_reconstructions_exactly() {
    let ffmpeg = ffmpeg_available();
    if !ffmpeg {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
    }
    let (moving, detailed) = (ten_bit(moving_picture), ten_bit(detailed_picture));
    // Key frames only, then runs of P pictures and two B pictures between
    // anchors; the whole QPY range, from -QpBdOffsetY to 51; smooth and
    // detailed content; a cropped size; CABAC, which High 10 streams use,
    // and CAVLC.
    for cabac in [true, false] {
        encode_and_compare(&moving, (64, 48), (3, 1, 0), 26, cabac, ffmpeg);
        for qp in [-qp_bd_offset(10), -6, 0, 12, 26, 40, 51] {
            for b_pictures in [0, 2] {
                let schedule = (9, 100, b_pictures);
                encode_and_compare(&moving, (64, 48), schedule, qp, cabac, ffmpeg);
                encode_and_compare(&detailed, (64, 48), schedule, qp, cabac, ffmpeg);
            }
        }
        encode_and_compare(&moving, (70, 38), (10, 4, 2), 22, cabac, ffmpeg);
        encode_and_compare(&detailed, (70, 38), (10, 4, 0), 22, cabac, ffmpeg);
        for qp in [15, 20, 30, 36, 45] {
            encode_and_compare(&moving, (96, 64), (10, 100, 2), qp, cabac, ffmpeg);
        }
    }
}

#[test]
fn finer_high10_quantizers_spend_more_bits_for_closer_reconstructions() {
    let picture = ten_bit(moving_picture);
    let (width, height) = (64, 48);
    let measure = |qp: i32| {
        let (units, reconstructions) =
            encode_high10(&picture, (width, height), (6, 100, 2), qp, true);
        let bytes: usize = units[2..].iter().map(Vec::len).sum();
        // Mean squared luma error against the 10-bit source.
        let mut error = 0.0;
        for (index, recon) in reconstructions.iter().enumerate() {
            let source = cropped_at(&picture(width, height, index), width, height, 10);
            for (a, b) in recon
                .chunks_exact(2)
                .zip(source.chunks_exact(2))
                .take(width * height)
            {
                let a = f64::from(u16::from_le_bytes([a[0], a[1]]));
                let b = f64::from(u16::from_le_bytes([b[0], b[1]]));
                error += (a - b) * (a - b);
            }
        }
        (
            bytes,
            error / (width * height * reconstructions.len()) as f64,
        )
    };
    let results: Vec<_> = [-12, -6, 0, 12, 26, 40, 51].map(measure).into();
    for pair in results.windows(2) {
        let ((fine_bytes, fine_error), (coarse_bytes, coarse_error)) = (pair[0], pair[1]);
        assert!(
            fine_bytes > coarse_bytes && fine_error < coarse_error,
            "{results:?}"
        );
    }
    // Below QP 0 the quantizer steps are finer than any 8-bit stream's:
    // the reconstruction keeps most of the two low bits.
    assert!(results[0].1 < 1.0, "{results:?}");
}
