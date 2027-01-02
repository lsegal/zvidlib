//! 10-bit High 4:2:2 streams against FFmpeg's H.264 decoder and zvidlib's
//! own: each must reproduce the encoder's 10-bit 4:2:2 reconstruction
//! exactly. The 8-bit ones are in `tests`.

use crate::frame::{FrameEncoder, Picture, PictureType, qp_bd_offset};
use crate::high10_tests::ten_bit;
use crate::params::StreamParameters;
use crate::tests::{
    annex_b, assert_zvidlib_decodes, coding_order, cropped_at, detailed_picture, moving_picture,
    split_motion_picture,
};
use zvidlib_bench_support::ffmpeg::{ffmpeg_available, ffmpeg_decode_422_10bit};

/// `picture` with 10-bit 4:2:2 chroma: each 4:2:0 chroma row twice, the
/// second copy offset by a pattern that changes with `index`, so that the
/// chroma has detail and motion of its own at the full vertical resolution.
fn with_422_chroma(picture: Picture, index: usize) -> Picture {
    let (mb_width, mb_height) = (picture.y.width / 16, picture.y.height / 16);
    let mut out = Picture::with_chroma_rows(mb_width, mb_height, 16);
    for (from, to) in [(&picture.cb, &mut out.cb), (&picture.cr, &mut out.cr)] {
        let width = from.width;
        for y in 0..to.height {
            for x in 0..width {
                let base = i32::from(from.data[(y / 2) * width + x]);
                let stripe = if y % 2 == 1 {
                    (((x + y + index) % 7) as i32 - 3) * 24
                } else {
                    0
                };
                to.data[y * width + x] = (base + stripe).clamp(0, 1023) as u16;
            }
        }
    }
    out.y = picture.y;
    out
}

/// Encodes `frames` 10-bit 4:2:2 pictures drawn by `picture` as a High
/// 4:2:2 stream at `QPY` `qp` (B pictures two coarser), returning the
/// stream's NAL units, parameter sets first, and the cropped reconstructions
/// in output order as zvidlib's decoder lays them out.
fn encode(
    picture: &impl Fn(usize, usize, usize) -> Picture,
    (width, height): (usize, usize),
    (frames, keyframe_interval, b_pictures): (usize, usize, usize),
    qp: i32,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let parameters = StreamParameters {
        width: width as u32,
        height: height as u32,
        level_idc: 40,
        cabac: true,
        b_pictures: b_pictures > 0,
        transform_8x8: true,
        bit_depth: 10,
        chroma_422: true,
    };
    let mut encoder = FrameEncoder::new(
        width.div_ceil(16),
        height.div_ceil(16),
        true,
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
        let source = with_422_chroma(picture(width, height, index), index);
        let (nal, coded) = encoder.encode(&source, kind, index as u64, qp);
        assert_eq!(coded, kind, "frame {index}");
        units.push(nal);
        let recon = encoder.reconstruction().expect("a coded picture");
        reconstructions[index] = cropped_at(recon, width, height, 10);
    }
    (units, reconstructions)
}

#[test]
fn zvidlib_and_ffmpeg_reproduce_10_bit_high_422_exactly() {
    let ffmpeg = ffmpeg_available();
    if !ffmpeg {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
    }
    let compare = |picture: &dyn Fn(usize, usize, usize) -> Picture,
                   size: (usize, usize),
                   schedule: (usize, usize, usize),
                   qp: i32| {
        let (units, expected) = encode(&picture, size, schedule, qp);
        let what = format!("10-bit 4:2:2 {size:?} qp {qp} (schedule {schedule:?})");
        assert_zvidlib_decodes(&units, &expected, &what);
        if ffmpeg {
            let (width, height) = size;
            let decoded = ffmpeg_decode_422_10bit("h264", &annex_b(&units), width, height);
            assert_eq!(decoded.len(), expected.len(), "{what}: FFmpeg frame count");
            for (index, (decoded, expected)) in decoded.iter().zip(&expected).enumerate() {
                assert!(
                    decoded == expected,
                    "{what}: FFmpeg's output frame {index} differs from the reconstruction"
                );
            }
        }
    };
    let (moving, detailed, split) = (
        ten_bit(moving_picture),
        ten_bit(detailed_picture),
        ten_bit(split_motion_picture),
    );
    // Key frames only, then runs of P pictures and two B pictures between
    // anchors; the whole QPY range, from -QpBdOffsetY to 51, where the
    // chroma DC quantizer QP'c + 3 reaches 54; smooth, detailed and
    // unevenly moving content; and a cropped size.
    compare(&moving, (64, 48), (3, 1, 0), 26);
    for qp in [-qp_bd_offset(10), -6, 0, 12, 26, 40, 51] {
        for b_pictures in [0, 2] {
            let schedule = (7, 100, b_pictures);
            compare(&moving, (64, 48), schedule, qp);
            compare(&detailed, (64, 48), schedule, qp);
        }
    }
    compare(&moving, (70, 38), (10, 4, 2), 22);
    compare(&detailed, (70, 38), (10, 4, 0), 22);
    for qp in [20, 36] {
        compare(&split, (96, 64), (7, 40, 0), qp);
        compare(&split, (96, 64), (7, 40, 2), qp);
    }
}
