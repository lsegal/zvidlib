//! Whole-stream checks of the encoder against FFmpeg's H.264 decoder and
//! zvidlib's own: each decoder must reproduce the encoder's reconstruction
//! exactly, because the encoder predicts every later picture from it.

use crate::frame::{FrameEncoder, Picture, PictureType, ShapeCounts};
use crate::params::StreamParameters;
use zvidlib_bench_support::ffmpeg::{ffmpeg_available, ffmpeg_decode, ffmpeg_decode_422};
use zvidlib_h264::H264Decoder;

/// The coding tools a test stream uses: CABAC or CAVLC, whether
/// macroblocks may use 8x8 transforms, which makes the stream High profile,
/// and whether its chroma is 4:2:2, which makes it High 4:2:2. A plain
/// `bool` is a CABAC flag without 8x8 transforms.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tools {
    pub(crate) cabac: bool,
    pub(crate) transform_8x8: bool,
    pub(crate) chroma_422: bool,
}

impl From<bool> for Tools {
    fn from(cabac: bool) -> Self {
        Self {
            cabac,
            transform_8x8: false,
            chroma_422: false,
        }
    }
}

/// A stream's NAL units, parameter sets first, decoded by zvidlib's own
/// H.264 decoder into cropped 4:2:0 or 4:2:2 frames in output order, laid out as
/// [`cropped`] lays them.
pub(crate) fn zvidlib_decode(units: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut decoder = H264Decoder::new();
    for unit in units {
        decoder.decode_nal(unit).expect("zvidlib decodes the unit");
        if unit[0] & 0x1F != 7 && unit[0] & 0x1F != 8 {
            // Every picture is one slice.
            decoder
                .end_access_unit()
                .expect("zvidlib finishes the picture");
        }
    }
    decoder.flush().expect("zvidlib flushes the stream");
    decoder
        .take_output()
        .into_iter()
        .map(|picture| picture.planes.concat())
        .collect()
}

/// Asserts that zvidlib's own decoder reproduces `expected` from `units`.
pub(crate) fn assert_zvidlib_decodes(units: &[Vec<u8>], expected: &[Vec<u8>], what: &str) {
    let decoded = zvidlib_decode(units);
    assert_eq!(
        decoded.len(),
        expected.len(),
        "{what}: zvidlib decoded a different frame count"
    );
    for (index, (decoded, expected)) in decoded.iter().zip(expected).enumerate() {
        assert!(
            decoded == expected,
            "{what}: zvidlib's decode of output frame {index} differs from the reconstruction"
        );
    }
}

/// A textured picture with a bright square and a gradient that move by a
/// different amount on each axis every frame, so motion vectors land on
/// fractional positions.
pub(crate) fn moving_picture(width: usize, height: usize, index: usize) -> Picture {
    let mut picture = Picture::new(width.div_ceil(16), height.div_ceil(16));
    let (pw, ph) = (picture.y.width, picture.y.height);
    for y in 0..ph {
        for x in 0..pw {
            // Quarter-sample drift of the texture, rendered by averaging.
            let fx = x as f64 + index as f64 * 1.25;
            let fy = y as f64 + index as f64 * 0.75;
            let texture = 128.0 + 60.0 * (fx * 0.21).sin() * (fy * 0.13).cos() + (fx + fy) * 0.2;
            let square = (x as isize - 10 - index as isize * 3).rem_euclid(pw as isize) < 14
                && (y as isize - 6 - index as isize * 2).rem_euclid(ph as isize) < 12;
            picture.y.data[y * pw + x] = if square {
                235
            } else {
                texture.clamp(16.0, 235.0) as u16
            };
        }
    }
    for y in 0..ph / 2 {
        for x in 0..pw / 2 {
            let fx = x as f64 + index as f64 * 0.6;
            picture.cb.data[y * pw / 2 + x] = (128.0 + 40.0 * (fx * 0.3).sin()) as u16;
            picture.cr.data[y * pw / 2 + x] = (128.0 + 30.0 * (y as f64 * 0.25).cos()) as u16;
        }
    }
    picture
}

/// Detailed content: sharp-edged gratings whose orientation changes from
/// region to region, the kind of texture 4x4 blocks predict better than whole
/// macroblocks. It drifts a sample a frame, and every fourth frame the
/// regions trade orientations, so P pictures meet content the reference
/// cannot predict.
pub(crate) fn detailed_picture(width: usize, height: usize, index: usize) -> Picture {
    let mut picture = Picture::new(width.div_ceil(16), height.div_ceil(16));
    let (pw, ph) = (picture.y.width, picture.y.height);
    let scene = index / 4;
    for y in 0..ph {
        for x in 0..pw {
            let (fx, fy) = ((x + index) as f64, y as f64);
            let region = x / 13 + y / 11 * 3 + scene * 5;
            let angle = region as f64 * 0.7;
            let phase = (fx * angle.cos() + fy * angle.sin()) * 0.9;
            let edge = if phase.sin() > 0.0 { 50.0 } else { -50.0 };
            let value = 128.0 + edge + 20.0 * (fx * 0.05).sin();
            picture.y.data[y * pw + x] = value.clamp(16.0, 235.0) as u16;
        }
    }
    for y in 0..ph / 2 {
        for x in 0..pw / 2 {
            let fx = (x + index / 2) as f64;
            picture.cb.data[y * pw / 2 + x] = (128.0 + 30.0 * (fx * 0.2).sin()) as u16;
            picture.cr.data[y * pw / 2 + x] = (128.0 + 25.0 * (y as f64 * 0.3).cos()) as u16;
        }
    }
    picture
}

/// A picture whose 4x4 blocks are windows onto a detailed texture moving
/// with one of four velocities, laid out so that each macroblock's motion
/// splits a different way: halves across or down, quadrants, 8x4 or 4x8
/// stripes, or a 4x4 checkerboard.
pub(crate) fn split_motion_picture(width: usize, height: usize, index: usize) -> Picture {
    split_motion_with(
        [(1.25, 0.0), (-1.0, 0.75), (0.5, -1.5), (-1.75, -0.5)],
        width,
        height,
        index,
    )
}

/// [`split_motion_picture`] with one of the four regions still, so that
/// spatial direct prediction zeroes some quarters of a macroblock and not
/// others.
pub(crate) fn partly_still_picture(width: usize, height: usize, index: usize) -> Picture {
    split_motion_with(
        [(1.25, 0.0), (0.0, 0.0), (0.5, -1.5), (-1.75, -0.5)],
        width,
        height,
        index,
    )
}

fn split_motion_with(
    velocities: [(f64, f64); 4],
    width: usize,
    height: usize,
    index: usize,
) -> Picture {
    let mut picture = Picture::new(width.div_ceil(16), height.div_ceil(16));
    let (pw, ph) = (picture.y.width, picture.y.height);
    let t = index as f64;
    let cell = |x: usize, y: usize| {
        let pattern = (x / 16 + 2 * (y / 16)) % 6;
        let (bx, by) = ((x % 16) / 4, (y % 16) / 4);
        let base = (x / 16 + y / 16) % 4;
        let part = match pattern {
            0 => by / 2,
            1 => bx / 2,
            2 => (by / 2) * 2 + bx / 2,
            3 => by % 2,
            4 => bx % 2,
            _ => (bx + by) % 2 + 2 * (by / 2),
        };
        velocities[(base + part) % 4]
    };
    let texture = |fx: f64, fy: f64| {
        128.0
            + 45.0 * (fx * 0.61 + fy * 0.17).sin() * (fy * 0.43 - fx * 0.09).cos()
            + 30.0 * (fx * 1.3).sin() * (fy * 0.9).sin()
    };
    for y in 0..ph {
        for x in 0..pw {
            let (vx, vy) = cell(x, y);
            let value = texture(x as f64 - vx * t, y as f64 - vy * t);
            picture.y.data[y * pw + x] = value.clamp(16.0, 235.0) as u16;
        }
    }
    for y in 0..ph / 2 {
        for x in 0..pw / 2 {
            let (vx, vy) = cell(x * 2, y * 2);
            let (fx, fy) = (x as f64 - vx * t / 2.0, y as f64 - vy * t / 2.0);
            picture.cb.data[y * pw / 2 + x] = (128.0 + 30.0 * (fx * 0.5).sin()) as u16;
            picture.cr.data[y * pw / 2 + x] = (128.0 + 25.0 * (fy * 0.45).cos()) as u16;
        }
    }
    picture
}

/// `picture` with 4:2:2 chroma: each 4:2:0 chroma row twice, the second
/// copy of each shifted by a pattern that changes with `index`, so that the
/// chroma has detail and motion of its own at the full vertical resolution.
pub(crate) fn with_422_chroma(picture: &Picture, index: usize) -> Picture {
    let (mb_width, mb_height) = (picture.y.width / 16, picture.y.height / 16);
    let mut out = Picture::with_chroma_rows(mb_width, mb_height, 16);
    out.y = picture.y.clone();
    for (from, to) in [(&picture.cb, &mut out.cb), (&picture.cr, &mut out.cr)] {
        let width = from.width;
        for y in 0..to.height {
            for x in 0..width {
                let base = i32::from(from.data[(y / 2) * width + x]);
                let stripe = if y % 2 == 1 {
                    (((x + y + index) % 7) as i32 - 3) * 6
                } else {
                    0
                };
                to.data[y * width + x] = (base + stripe).clamp(16, 240) as u16;
            }
        }
    }
    out
}

/// The cropped 4:2:0 or 4:2:2 samples of an 8-bit `picture`, as FFmpeg's
/// raw output lays them.
pub(crate) fn cropped(picture: &Picture, width: usize, height: usize) -> Vec<u8> {
    cropped_at(picture, width, height, 8)
}

/// The cropped 4:2:0 or 4:2:2 samples of a `depth`-bit `picture`, as FFmpeg's raw
/// output and zvidlib's decoder lay them: a byte a sample at 8 bits, two
/// little-endian ones above.
pub(crate) fn cropped_at(picture: &Picture, width: usize, height: usize, depth: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 3);
    let mut row = |samples: &[u16]| {
        for &sample in samples {
            if depth > 8 {
                out.extend_from_slice(&sample.to_le_bytes());
            } else {
                out.push(sample as u8);
            }
        }
    };
    for y in 0..height {
        row(&picture.y.data[y * picture.y.width..][..width]);
    }
    let chroma_height = height * picture.chroma_rows() / 16;
    for plane in [&picture.cb, &picture.cr] {
        for y in 0..chroma_height {
            row(&plane.data[y * plane.width..][..width / 2]);
        }
    }
    out
}

pub(crate) fn annex_b(units: &[Vec<u8>]) -> Vec<u8> {
    let mut stream = Vec::new();
    for unit in units {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(unit);
    }
    stream
}

/// Input frame indexes in coding order with how each is coded: every
/// `keyframe_interval` frames an IDR picture, and in Main `b_pictures` B
/// pictures before each anchor, as the encoder schedules them.
pub(crate) fn coding_order(
    frames: usize,
    keyframe_interval: usize,
    b_pictures: usize,
) -> Vec<(usize, PictureType)> {
    let mut order = Vec::new();
    let mut pending = Vec::new();
    let flush = |pending: &mut Vec<usize>, order: &mut Vec<(usize, PictureType)>| {
        if let Some(anchor) = pending.pop() {
            order.push((anchor, PictureType::P));
            order.extend(pending.drain(..).map(|index| (index, PictureType::B)));
        }
    };
    for index in 0..frames {
        if index % keyframe_interval == 0 {
            flush(&mut pending, &mut order);
            order.push((index, PictureType::Idr));
        } else {
            pending.push(index);
            if pending.len() > b_pictures {
                flush(&mut pending, &mut order);
            }
        }
    }
    flush(&mut pending, &mut order);
    order
}

/// Intra4x4 macroblocks the encoder coded in I, P and B pictures, and with
/// 8x8 transforms, Intra8x8 macroblocks in each and inter macroblocks.
#[derive(Default)]
pub(crate) struct Intra4x4Counts {
    i: usize,
    p: usize,
    b: usize,
    intra8x8: [usize; 3],
    inter8x8: usize,
}

/// Encodes `frames` pictures drawn by `picture`, returning the stream's NAL
/// units in decoding order, parameter sets first, and every picture's
/// reconstruction in output order, and adding up its Intra4x4 macroblocks in
/// `counts`. P macroblocks are limited to 16x16 partitions unless
/// `partitions`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pictures(
    picture: fn(usize, usize, usize) -> Picture,
    width: usize,
    height: usize,
    frames: usize,
    keyframe_interval: usize,
    b_pictures: usize,
    tools: impl Into<Tools>,
    partitions: bool,
    qp: impl Fn(PictureType) -> u8,
    counts: &mut Intra4x4Counts,
) -> (Vec<Vec<u8>>, Vec<Picture>) {
    let Tools {
        cabac,
        transform_8x8,
        chroma_422,
    } = tools.into();
    let parameters = StreamParameters {
        width: width as u32,
        height: height as u32,
        level_idc: 40,
        cabac,
        b_pictures: b_pictures > 0,
        transform_8x8,
        bit_depth: 8,
        chroma_422,
    };
    let mut encoder = FrameEncoder::new(
        width.div_ceil(16),
        height.div_ceil(16),
        cabac,
        b_pictures > 0,
    )
    .with_transform_8x8(transform_8x8);
    encoder.set_partitions(partitions);
    let mut units = vec![parameters.sps(), parameters.pps()];
    let mut reconstructions: Vec<Option<Picture>> = vec![None; frames];
    for (index, kind) in coding_order(frames, keyframe_interval, b_pictures) {
        let mut source = picture(width, height, index);
        if chroma_422 {
            source = with_422_chroma(&source, index);
        }
        let (nal, coded) = encoder.encode(&source, kind, index as u64, i32::from(qp(kind)));
        assert_eq!(coded, kind, "frame {index}");
        *match kind {
            PictureType::Idr => &mut counts.i,
            PictureType::P => &mut counts.p,
            PictureType::B => &mut counts.b,
        } += encoder.intra4x4_macroblocks();
        let [intra8x8, inter8x8] = encoder.transform_8x8_macroblocks();
        counts.intra8x8[match kind {
            PictureType::Idr => 0,
            PictureType::P => 1,
            PictureType::B => 2,
        }] += intra8x8;
        counts.inter8x8 += inter8x8;
        units.push(nal);
        reconstructions[index] = encoder.reconstruction().cloned();
    }
    let reconstructions = reconstructions.into_iter().map(Option::unwrap).collect();
    (units, reconstructions)
}

/// [`encode_pictures`] at one quantizer, with the reconstructions cropped.
#[allow(clippy::too_many_arguments)]
fn encode(
    picture: fn(usize, usize, usize) -> Picture,
    width: usize,
    height: usize,
    frames: usize,
    keyframe_interval: usize,
    b_pictures: usize,
    qp: u8,
    tools: impl Into<Tools>,
    counts: &mut Intra4x4Counts,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let (units, reconstructions) = encode_pictures(
        picture,
        width,
        height,
        frames,
        keyframe_interval,
        b_pictures,
        tools,
        true,
        |_| qp,
        counts,
    );
    let expected = reconstructions
        .iter()
        .map(|picture| cropped(picture, width, height))
        .collect();
    (units, expected)
}

#[allow(clippy::too_many_arguments)]
fn encode_and_compare(
    picture: fn(usize, usize, usize) -> Picture,
    width: usize,
    height: usize,
    frames: usize,
    keyframe_interval: usize,
    b_pictures: usize,
    qp: u8,
    tools: impl Into<Tools>,
    counts: &mut Intra4x4Counts,
) {
    let tools = tools.into();
    let (units, expected) = encode(
        picture,
        width,
        height,
        frames,
        keyframe_interval,
        b_pictures,
        qp,
        tools,
        counts,
    );
    let what = format!("{width}x{height} qp {qp} ({tools:?}, {b_pictures} B pictures)");
    assert_zvidlib_decodes(&units, &expected, &what);
    let decoded = if tools.chroma_422 {
        ffmpeg_decode_422("h264", &annex_b(&units), width, height)
    } else {
        ffmpeg_decode("h264", &annex_b(&units), width, height)
    };
    assert_eq!(
        decoded.len(),
        frames,
        "ffmpeg decoded a different frame count"
    );
    for (index, (decoded, expected)) in decoded.iter().zip(&expected).enumerate() {
        if decoded != expected {
            let first = decoded
                .iter()
                .zip(expected)
                .position(|(a, b)| a != b)
                .unwrap();
            panic!(
                "{what}: FFmpeg's output frame {index} differs from the reconstruction first \
                 at sample {first} (luma row {}, column {})",
                first / width,
                first % width
            );
        }
    }
}

#[test]
fn ffmpeg_reproduces_the_reconstruction_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    // Whole macroblocks, then a cropped size; key frames only, then long
    // runs of P frames; fine to coarse quantizers; smooth moving content,
    // then detailed content with scene changes; CAVLC, then CABAC.
    for cabac in [false, true] {
        let counts = &mut Intra4x4Counts::default();
        encode_and_compare(moving_picture, 64, 48, 3, 1, 0, 26, cabac, counts);
        for qp in [0, 12, 26, 40, 51] {
            encode_and_compare(moving_picture, 64, 48, 8, 100, 0, qp, cabac, counts);
            encode_and_compare(detailed_picture, 64, 48, 8, 100, 0, qp, cabac, counts);
        }
        encode_and_compare(moving_picture, 70, 38, 10, 4, 0, 22, cabac, counts);
        encode_and_compare(detailed_picture, 70, 38, 10, 4, 0, 22, cabac, counts);
        // Deblocking strengths in every range: key frames, then P frames, at
        // quantizers where the filter is off (below 16), weak and strong.
        for qp in [15, 20, 30, 36, 45] {
            encode_and_compare(moving_picture, 96, 64, 3, 1, 0, qp, cabac, counts);
            encode_and_compare(moving_picture, 96, 64, 6, 6, 0, qp, cabac, counts);
        }
        assert!(
            counts.i > 0,
            "CABAC {cabac}: no Intra4x4 macroblocks in I pictures"
        );
        assert!(
            counts.p > 0,
            "CABAC {cabac}: no Intra4x4 macroblocks in P pictures"
        );
    }
}

#[test]
fn ffmpeg_reproduces_b_pictures_in_output_order_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    // Two B pictures between anchors, across fine to coarse quantizers; a
    // short GOP whose last frames end it early; a stream that ends with one
    // waiting frame; one and three B pictures; a cropped size; and B
    // pictures' deblocking strengths, which compare reference pictures and
    // both lists' vectors, where the filter is weak and strong. CAVLC, then
    // CABAC. Detailed content with scene changes puts Intra4x4 macroblocks
    // in B pictures.
    for cabac in [false, true] {
        let counts = &mut Intra4x4Counts::default();
        for qp in [0, 12, 26, 40, 51] {
            encode_and_compare(moving_picture, 64, 48, 13, 100, 2, qp, cabac, counts);
            encode_and_compare(detailed_picture, 64, 48, 13, 100, 2, qp, cabac, counts);
        }
        encode_and_compare(moving_picture, 64, 48, 17, 8, 2, 24, cabac, counts);
        encode_and_compare(moving_picture, 80, 64, 11, 100, 2, 30, cabac, counts);
        encode_and_compare(moving_picture, 64, 48, 9, 100, 1, 26, cabac, counts);
        encode_and_compare(moving_picture, 64, 48, 12, 100, 3, 26, cabac, counts);
        encode_and_compare(moving_picture, 70, 38, 14, 6, 2, 22, cabac, counts);
        for qp in [20, 30, 36, 45] {
            encode_and_compare(moving_picture, 96, 64, 10, 100, 2, qp, cabac, counts);
        }
        assert!(
            counts.b > 0,
            "CABAC {cabac}: no Intra4x4 macroblocks in B pictures"
        );
    }
}

/// CABAC codes the same pictures, reconstructed identically, in fewer bits
/// than CAVLC at every quantizer, with and without B pictures.
#[test]
fn cabac_is_smaller_than_cavlc_for_the_same_pictures() {
    for b_pictures in [0, 2] {
        for qp in [12, 26, 40] {
            let counts = &mut Intra4x4Counts::default();
            let (cavlc, cavlc_recon) =
                encode(moving_picture, 96, 64, 12, 6, b_pictures, qp, false, counts);
            let (cabac, cabac_recon) =
                encode(moving_picture, 96, 64, 12, 6, b_pictures, qp, true, counts);
            assert_eq!(cavlc_recon, cabac_recon, "QP {qp} reconstructions differ");
            let bytes = |units: &[Vec<u8>]| units[2..].iter().map(Vec::len).sum::<usize>();
            let (cavlc, cabac) = (bytes(&cavlc), bytes(&cabac));
            assert!(
                cabac < cavlc,
                "QP {qp}, {b_pictures} B pictures: CABAC {cabac} bytes, CAVLC {cavlc}"
            );
        }
    }
}

/// Luma PSNR, in decibels, of `picture` against `source` over the cropped
/// area.
fn luma_psnr(picture: &Picture, source: &Picture, width: usize, height: usize) -> f64 {
    let mut error = 0.0;
    for y in 0..height {
        for x in 0..width {
            let at = y * picture.y.width + x;
            let diff = f64::from(picture.y.data[at]) - f64::from(source.y.data[at]);
            error += diff * diff;
        }
    }
    10.0 * (255.0 * 255.0 / (error / (width * height) as f64).max(1e-9)).log10()
}

/// Total bits and mean luma PSNR of a stream of moving pictures, B pictures
/// two steps coarser than anchors as the encoder codes them, with P and B
/// macroblocks partitioned.
fn rate_and_quality(b_pictures: usize, cabac: bool, qp: u8) -> (f64, f64) {
    let (width, height, frames) = (96, 64, 31);
    let (units, reconstructions) = encode_pictures(
        moving_picture,
        width,
        height,
        frames,
        30,
        b_pictures,
        cabac,
        true,
        |kind| if kind == PictureType::B { qp + 2 } else { qp },
        &mut Intra4x4Counts::default(),
    );
    // The parameter sets are about the same size either way.
    let bits = units[2..].iter().map(|unit| unit.len() * 8).sum::<usize>() as f64;
    let psnr = reconstructions
        .iter()
        .enumerate()
        .map(|(index, picture)| {
            luma_psnr(
                picture,
                &moving_picture(width, height, index),
                width,
                height,
            )
        })
        .sum::<f64>()
        / frames as f64;
    (bits, psnr)
}

#[test]
fn b_pictures_improve_quality_at_equal_bitrate() {
    // P-only quality as a function of rate, from a sweep of quantizers, and
    // the quality B pictures reach at the rates they spend, with each
    // entropy coder.
    for cabac in [false, true] {
        let anchors: Vec<_> = (16..=40)
            .step_by(2)
            .map(|qp| rate_and_quality(0, cabac, qp))
            .collect();
        for qp in [20, 26, 30] {
            let (bits, psnr) = rate_and_quality(2, cabac, qp);
            let at = anchors
                .windows(2)
                .find(|pair| pair[1].0 <= bits && bits <= pair[0].0)
                .unwrap_or_else(|| panic!("{bits} bits is outside the P-only sweep {anchors:?}"));
            let ((high_bits, high_psnr), (low_bits, low_psnr)) = (at[0], at[1]);
            let p_only =
                low_psnr + (high_psnr - low_psnr) * (bits - low_bits) / (high_bits - low_bits);
            eprintln!(
                "qp {qp} (CABAC {cabac}): {bits} bits, {psnr:.2} dB with B pictures, \
                 {p_only:.2} dB without"
            );
            // P-only streams gain more from partitions than anchors three
            // pictures apart do, so the margin is smaller than with 16x16
            // macroblocks alone.
            assert!(
                psnr > p_only + 0.1,
                "qp {qp} (CABAC {cabac}): B pictures reach {psnr:.2} dB at {bits} bits, P \
                 pictures alone {p_only:.2} dB"
            );
        }
    }
}

/// An IDR picture for a key frame, otherwise a P picture.
fn kind(key: bool) -> PictureType {
    if key {
        PictureType::Idr
    } else {
        PictureType::P
    }
}

#[test]
fn deblocking_changes_the_reference() {
    let (width, height) = (64, 48);
    let mut on = FrameEncoder::new(4, 3, false, false);
    let mut off = FrameEncoder::new(4, 3, false, false).without_deblocking();
    for index in 0..3 {
        let source = moving_picture(width, height, index);
        let (filtered, _) = on.encode(&source, kind(index == 0), index as u64, 36);
        let (unfiltered, _) = off.encode(&source, kind(index == 0), index as u64, 36);
        if index == 0 {
            // The filter runs after intra prediction, so a key frame codes
            // the same macroblocks either way; only the slice header differs.
            assert_ne!(filtered, unfiltered);
        }
        assert_ne!(
            on.reconstruction().unwrap().y.data,
            off.reconstruction().unwrap().y.data,
            "frame {index}"
        );
    }
}

/// Bits and mean luma PSNR against the source of `frames` pictures coded
/// with one key frame at `qp`, with or without deblocking.
fn rate_and_psnr(
    width: usize,
    height: usize,
    frames: usize,
    qp: u8,
    deblocking: bool,
) -> (f64, f64) {
    let mut encoder = FrameEncoder::new(width.div_ceil(16), height.div_ceil(16), false, false);
    if !deblocking {
        encoder = encoder.without_deblocking();
    }
    let (mut bits, mut psnr) = (0usize, 0.0);
    for index in 0..frames {
        let source = moving_picture(width, height, index);
        let (nal, _) = encoder.encode(&source, kind(index == 0), index as u64, i32::from(qp));
        bits += nal.len() * 8;
        let recon = encoder.reconstruction().expect("reconstruction");
        let error: f64 = source
            .y
            .data
            .iter()
            .zip(&recon.y.data)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            / source.y.data.len() as f64;
        psnr += 10.0 * (255.0f64 * 255.0 / error.max(1e-3)).log10();
    }
    (bits as f64, psnr / frames as f64)
}

/// PSNR at `bits` on the rate-distortion curve through `points` (sorted by
/// rate), interpolating linearly in the logarithm of the rate.
fn psnr_at(points: &[(f64, f64)], bits: f64) -> f64 {
    let pair = points
        .windows(2)
        .find(|pair| pair[0].0 <= bits && bits <= pair[1].0)
        .expect("the rate lies on the curve");
    let ((r0, p0), (r1, p1)) = (pair[0], pair[1]);
    let t = (bits.ln() - r0.ln()) / (r1.ln() - r0.ln());
    p0 + t * (p1 - p0)
}

#[test]
fn deblocking_raises_psnr_at_equal_bitrate() {
    let curve = |deblocking: bool| -> Vec<(f64, f64)> {
        let mut points: Vec<(f64, f64)> = (20..=50)
            .step_by(3)
            .map(|qp| rate_and_psnr(128, 96, 12, qp, deblocking))
            .collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        points
    };
    let (on, off) = (curve(true), curve(false));
    let low = on[0].0.max(off[0].0);
    let high = on[on.len() - 1].0.min(off[off.len() - 1].0);
    let mut gains = Vec::new();
    for step in 0..=10 {
        let bits = low * (high / low).powf(f64::from(step) / 10.0);
        let gain = psnr_at(&on, bits) - psnr_at(&off, bits);
        assert!(
            gain > -0.05,
            "deblocking lost {:.2} dB at {bits:.0} bits",
            -gain
        );
        gains.push(gain);
    }
    // Blocking is worst, and the filter helps most, at the lowest rates.
    assert!(
        gains[0] > 0.5,
        "only {:.2} dB gained at the lowest rate",
        gains[0]
    );
}

/// Bits and luma PSNR against the source of six frames of detailed content,
/// a key frame every third frame, at `qp`, with or without Intra4x4.
fn detailed_rate_and_psnr(qp: u8, intra4x4: bool) -> (f64, f64) {
    let (width, height, frames) = (96, 64, 6);
    let mut encoder = FrameEncoder::new(width / 16, height / 16, false, false);
    if !intra4x4 {
        encoder = encoder.without_intra4x4();
    }
    let (mut bits, mut squared_error) = (0usize, 0u64);
    for index in 0..frames {
        let source = detailed_picture(width, height, index);
        let (nal, _) = encoder.encode(&source, kind(index % 3 == 0), index as u64, i32::from(qp));
        bits += nal.len() * 8;
        let recon = encoder.reconstruction().expect("reconstruction");
        squared_error += source
            .y
            .data
            .iter()
            .zip(&recon.y.data)
            .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
            .sum::<u64>();
    }
    let mse = squared_error as f64 / (width * height * frames) as f64;
    (bits as f64, 10.0 * (255.0 * 255.0 / mse).log10())
}

#[test]
fn intra4x4_improves_quality_at_equal_bitrate_on_detailed_content() {
    let curve = |intra4x4: bool| -> Vec<(f64, f64)> {
        let mut points: Vec<(f64, f64)> = (20..=40)
            .map(|qp| detailed_rate_and_psnr(qp, intra4x4))
            .collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        points
    };
    let (with, without) = (curve(true), curve(false));
    // The average PSNR difference at rates spread over the range both
    // curves span.
    let low = with[0].0.max(without[0].0);
    let high = with[with.len() - 1].0.min(without[without.len() - 1].0);
    let gain = (0..=10)
        .map(|step| {
            let bits = low * (high / low).powf(f64::from(step) / 10.0);
            psnr_at(&with, bits) - psnr_at(&without, bits)
        })
        .sum::<f64>()
        / 11.0;
    assert!(
        gain > 0.5,
        "Intra4x4 changes PSNR at equal bitrate by {gain:.2} dB on average"
    );
}

/// Encodes `frames` pictures with uneven motion after one key frame, with
/// `b_pictures` B pictures before each anchor, at `level_idc`; checks FFmpeg
/// decodes exactly the reconstruction; and returns which partition shapes
/// the encoder used. With `cycle`, B macroblocks take every `mb_type` in
/// turn rather than the cheapest.
fn compare_split_motion(
    (width, height): (usize, usize),
    frames: usize,
    qp: u8,
    level_idc: u8,
    tools: impl Into<Tools>,
    b_pictures: usize,
) -> ShapeCounts {
    compare_split_motion_with(
        split_motion_picture,
        (width, height),
        frames,
        qp,
        level_idc,
        tools,
        b_pictures,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn compare_split_motion_with(
    picture: fn(usize, usize, usize) -> Picture,
    (width, height): (usize, usize),
    frames: usize,
    qp: u8,
    level_idc: u8,
    tools: impl Into<Tools>,
    b_pictures: usize,
    cycle: bool,
) -> ShapeCounts {
    let tools = tools.into();
    let Tools {
        cabac,
        transform_8x8,
        ..
    } = tools;
    let parameters = StreamParameters {
        width: width as u32,
        height: height as u32,
        level_idc,
        cabac,
        b_pictures: b_pictures > 0,
        transform_8x8,
        bit_depth: 8,
        chroma_422: false,
    };
    let mut encoder = FrameEncoder::new(
        width.div_ceil(16),
        height.div_ceil(16),
        cabac,
        b_pictures > 0,
    )
    .with_level(level_idc)
    .with_transform_8x8(transform_8x8);
    if cycle {
        encoder = encoder.cycle_b_types();
    }
    let mut units = vec![parameters.sps(), parameters.pps()];
    let mut expected = vec![Vec::new(); frames];
    for (index, kind) in coding_order(frames, frames, b_pictures) {
        let source = picture(width, height, index);
        let (nal, coded) = encoder.encode(&source, kind, index as u64, i32::from(qp));
        assert_eq!(coded, kind, "frame {index}");
        units.push(nal);
        expected[index] = cropped(
            encoder.reconstruction().expect("reconstruction"),
            width,
            height,
        );
    }
    let what =
        format!("{width}x{height} qp {qp} level {level_idc} ({tools:?}, {b_pictures} B pictures)");
    assert_zvidlib_decodes(&units, &expected, &what);
    let decoded = ffmpeg_decode("h264", &annex_b(&units), width, height);
    assert!(
        decoded == expected,
        "{what}: FFmpeg's decode differs from the reconstruction"
    );
    encoder.shape_counts
}

#[test]
fn ffmpeg_reproduces_every_partition_shape_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    // Level 3 sets no limit on motion vectors per macroblock pair that
    // partitions reach; level 4 allows 16 per pair. Main profile streams
    // also run with B pictures, whose direct prediction reads the
    // partitioned anchors' vectors.
    for (cabac, b_pictures) in [(false, 0), (true, 0), (true, 2)] {
        for level_idc in [30, 40] {
            for (size, qp) in [((96, 64), 22), ((88, 54), 30)] {
                let counts = compare_split_motion(size, 7, qp, level_idc, cabac, b_pictures);
                // With B pictures only two pictures are P anchors, so not
                // every shape is reached; the decode is what is checked.
                assert!(
                    b_pictures > 0
                        || counts.mb_types.iter().all(|&n| n > 0)
                            && counts.sub_mb_types.iter().all(|&n| n > 0),
                    "level {level_idc} {size:?} qp {qp} (CABAC {cabac}, {b_pictures} B \
                     pictures): a shape went unused: {counts:?}"
                );
            }
        }
    }
}

#[test]
fn ffmpeg_reproduces_every_b_macroblock_type_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    // Every B mb_type and sub_mb_type in turn, with partitioned anchors
    // whose colocated quarters disagree, at a fine and a coarse quantizer
    // and a cropped size, CAVLC then CABAC.
    for cabac in [false, true] {
        let mut total = ShapeCounts::default();
        for (size, qp) in [((96, 64), 22), ((88, 54), 34)] {
            let counts =
                compare_split_motion_with(partly_still_picture, size, 10, qp, 40, cabac, 2, true);
            for (sum, n) in total.b_mb_types.iter_mut().zip(counts.b_mb_types) {
                *sum += n;
            }
            for (sum, n) in total.b_sub_mb_types.iter_mut().zip(counts.b_sub_mb_types) {
                *sum += n;
            }
            total.split_direct += counts.split_direct;
        }
        assert!(
            total.b_mb_types.iter().all(|&n| n > 0) && total.b_sub_mb_types.iter().all(|&n| n > 0),
            "CABAC {cabac}: a B type went unused: {:?} {:?}",
            total.b_mb_types,
            total.b_sub_mb_types
        );
        assert!(
            total.split_direct > 0,
            "CABAC {cabac}: no direct macroblock with quarters moving differently"
        );
    }
}

#[test]
fn b_pictures_choose_partitions_under_uneven_motion() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    // Chosen by cost, B macroblocks under uneven motion use 16x8, 8x16 and
    // B_8x8 partitions, B_8x8 with direct sub-macroblocks among them.
    for cabac in [false, true] {
        let counts =
            compare_split_motion_with(partly_still_picture, (96, 64), 10, 26, 40, cabac, 2, false);
        let halves: usize = counts.b_mb_types[4..22].iter().sum();
        assert!(
            halves > 0 && counts.b_mb_types[22] > 0 && counts.b_sub_mb_types[0] > 0,
            "CABAC {cabac}: {counts:?}"
        );
    }
}

/// Bits and luma PSNR of `frames` pictures with uneven motion coded at `qp`,
/// with or without partitions smaller than 16x16.
fn partition_rate_and_psnr(
    (width, height): (usize, usize),
    frames: usize,
    qp: u8,
    partitions: bool,
) -> (f64, f64) {
    let mut encoder = FrameEncoder::new(width / 16, height / 16, false, false);
    encoder.set_partitions(partitions);
    let (mut bits, mut squared) = (0usize, 0f64);
    for index in 0..frames {
        let source = split_motion_picture(width, height, index);
        let (nal, _) = encoder.encode(&source, kind(index == 0), index as u64, i32::from(qp));
        bits += nal.len() * 8;
        let recon = encoder.reconstruction().expect("reconstruction");
        squared += source
            .y
            .data
            .iter()
            .zip(&recon.y.data)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>();
    }
    let mse = squared / (width * height * frames) as f64;
    (bits as f64, 10.0 * (255.0 * 255.0 / mse).log10())
}

#[test]
fn partitions_improve_quality_at_equal_bitrate_under_uneven_motion() {
    let size = (128, 96);
    let frames = 8;
    let mut curve: Vec<(f64, f64)> = (18..=42)
        .step_by(2)
        .map(|qp| partition_rate_and_psnr(size, frames, qp, false))
        .collect();
    curve.sort_by(|a, b| a.0.total_cmp(&b.0));
    for qp in [24, 30, 36] {
        let (bits, psnr) = partition_rate_and_psnr(size, frames, qp, true);
        let reference = psnr_at(&curve, bits);
        assert!(
            psnr > reference + 0.5,
            "qp {qp}: {psnr:.2} dB with partitions, {reference:.2} dB without at {bits} bits"
        );
    }
}

/// High profile tools: 8x8 transforms, with `cabac` or CAVLC.
fn high(cabac: bool) -> Tools {
    Tools {
        cabac,
        transform_8x8: true,
        chroma_422: false,
    }
}

/// High 4:2:2 tools: CABAC, 8x8 transforms and 4:2:2 chroma.
fn high_422() -> Tools {
    Tools {
        cabac: true,
        transform_8x8: true,
        chroma_422: true,
    }
}

#[test]
fn ffmpeg_and_zvidlib_reproduce_high_profile_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    // As for Baseline and Main: key frames only, then long runs of P
    // pictures, then two B pictures between anchors; fine to coarse
    // quantizers; smooth and detailed content; a cropped size; and the
    // deblocking filter's ranges, whose edges inside 8x8 transform blocks
    // are not filtered. CAVLC codes each 8x8 block as four interleaved 4x4
    // blocks, CABAC as one.
    for cabac in [false, true] {
        let counts = &mut Intra4x4Counts::default();
        encode_and_compare(moving_picture, 64, 48, 3, 1, 0, 26, high(cabac), counts);
        for qp in [0, 12, 26, 40, 51] {
            for b_pictures in [0, 2] {
                encode_and_compare(
                    moving_picture,
                    64,
                    48,
                    9,
                    100,
                    b_pictures,
                    qp,
                    high(cabac),
                    counts,
                );
                encode_and_compare(
                    detailed_picture,
                    64,
                    48,
                    9,
                    100,
                    b_pictures,
                    qp,
                    high(cabac),
                    counts,
                );
            }
        }
        encode_and_compare(moving_picture, 70, 38, 10, 4, 2, 22, high(cabac), counts);
        encode_and_compare(detailed_picture, 70, 38, 10, 4, 0, 22, high(cabac), counts);
        for qp in [15, 20, 30, 36, 45] {
            encode_and_compare(moving_picture, 96, 64, 6, 6, 0, qp, high(cabac), counts);
            encode_and_compare(moving_picture, 96, 64, 10, 100, 2, qp, high(cabac), counts);
        }
        assert!(
            counts.intra8x8.iter().all(|&n| n > 0),
            "CABAC {cabac}: Intra8x8 macroblocks in I, P and B pictures: {:?}",
            counts.intra8x8
        );
        assert!(
            counts.i > 0 && counts.p > 0,
            "CABAC {cabac}: Intra4x4 still chosen where it costs less"
        );
        assert!(
            counts.inter8x8 > 0,
            "CABAC {cabac}: no inter macroblock with 8x8 transforms"
        );
    }
}

#[test]
fn zvidlib_and_ffmpeg_reproduce_high_422_exactly() {
    // 4:2:2 chroma is as tall as the luma: its 2x4 DC transform, taller
    // intra prediction and motion compensation, eight-level DC blocks and
    // extra horizontal deblocking edges must all match the decoders. Key
    // frames only, runs of P pictures, B pictures between anchors, fine to
    // coarse quantizers, smooth, detailed and unevenly moving content, and
    // a cropped size. FFmpeg's comparison is skipped when it is missing.
    let ffmpeg = ffmpeg_available();
    if !ffmpeg {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
    }
    let compare = |picture: Drawing, (width, height), frames, interval, b_pictures, qp| {
        let counts = &mut Intra4x4Counts::default();
        let (units, expected) = encode(
            picture,
            width,
            height,
            frames,
            interval,
            b_pictures,
            qp,
            high_422(),
            counts,
        );
        let what = format!("4:2:2 {width}x{height} qp {qp} ({b_pictures} B pictures)");
        assert_zvidlib_decodes(&units, &expected, &what);
        if ffmpeg {
            let decoded = ffmpeg_decode_422("h264", &annex_b(&units), width, height);
            assert_eq!(decoded.len(), frames, "{what}: FFmpeg's frame count");
            for (index, (decoded, expected)) in decoded.iter().zip(&expected).enumerate() {
                assert!(
                    decoded == expected,
                    "{what}: FFmpeg's output frame {index} differs from the reconstruction"
                );
            }
        }
        counts.intra8x8.iter().sum::<usize>() + counts.inter8x8
    };
    let mut transform_8x8 = 0;
    compare(moving_picture, (64, 48), 3, 1, 0, 26);
    for qp in [0, 12, 26, 40, 51] {
        for b_pictures in [0, 2] {
            for picture in [moving_picture as Drawing, detailed_picture] {
                transform_8x8 += compare(picture, (64, 48), 7, 100, b_pictures, qp);
            }
        }
    }
    compare(moving_picture, (70, 38), 10, 4, 2, 22);
    compare(detailed_picture, (70, 38), 10, 4, 0, 22);
    for qp in [20, 30] {
        compare(split_motion_picture, (96, 64), 7, 40, 0, qp);
        compare(split_motion_picture, (96, 64), 7, 40, 2, qp);
    }
    assert!(transform_8x8 > 0, "4:2:2 streams use 8x8 transforms too");
}

#[test]
fn ffmpeg_and_zvidlib_reproduce_high_profile_partitions_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    // P_8x8 macroblocks with partitions smaller than 8x8 keep 4x4
    // transforms; every other P and B type may use 8x8 ones.
    for (cabac, b_pictures) in [(false, 0), (true, 0), (false, 2), (true, 2)] {
        for (size, qp) in [((96, 64), 22), ((88, 54), 30)] {
            let counts = compare_split_motion(size, 7, qp, 40, high(cabac), b_pictures);
            assert!(
                b_pictures > 0 || counts.sub_mb_types[1..].iter().any(|&n| n > 0),
                "{size:?} qp {qp} (CABAC {cabac}): no sub-8x8 partitions: {counts:?}"
            );
        }
    }
    for cabac in [false, true] {
        compare_split_motion_with(
            partly_still_picture,
            (96, 64),
            10,
            26,
            40,
            high(cabac),
            2,
            true,
        );
    }
}

/// The bytes of the slices of `frames` pictures drawn by `picture`, coded
/// with CABAC and two B pictures between anchors at `qp`, with or without
/// 8x8 transforms, and their mean luma PSNR.
fn main_or_high(
    picture: fn(usize, usize, usize) -> Picture,
    (width, height): (usize, usize),
    frames: usize,
    qp: u8,
    transform_8x8: bool,
) -> (usize, f64) {
    let tools = Tools {
        cabac: true,
        transform_8x8,
        chroma_422: false,
    };
    let counts = &mut Intra4x4Counts::default();
    let (units, reconstructions) = encode_pictures(
        picture,
        width,
        height,
        frames,
        30,
        2,
        tools,
        true,
        |_| qp,
        counts,
    );
    let psnr = reconstructions
        .iter()
        .enumerate()
        .map(|(index, recon)| luma_psnr(recon, &picture(width, height, index), width, height))
        .sum::<f64>()
        / frames as f64;
    (units[2..].iter().map(Vec::len).sum(), psnr)
}

/// Draws picture `index` of a clip at a width and height.
type Drawing = fn(usize, usize, usize) -> Picture;

/// The synthetic clips the High profile comparisons code: smooth motion,
/// uneven motion, partly still uneven motion, and gratings that 4x4 blocks
/// predict better than larger ones.
const HIGH_CLIPS: [(&str, Drawing); 4] = [
    ("moving", moving_picture),
    ("split motion", split_motion_picture),
    ("partly still", partly_still_picture),
    ("detailed", detailed_picture),
];

#[test]
fn high_is_smaller_than_main_at_equal_qp() {
    let mut larger = Vec::new();
    for (name, picture) in HIGH_CLIPS {
        for qp in [18, 22, 26, 30, 34] {
            let (main, main_psnr) = main_or_high(picture, (96, 64), 16, qp, false);
            let (high, high_psnr) = main_or_high(picture, (96, 64), 16, qp, true);
            eprintln!(
                "{name} qp {qp}: Main {main} bytes at {main_psnr:.2} dB, High {high} bytes at \
                 {high_psnr:.2} dB"
            );
            // The gratings rarely gain from 8x8 transforms, so there High
            // pays a few bytes a picture for `transform_size_8x8_flag`, whose
            // contexts start out expecting 8x8 transforms, and only has to
            // stay as good.
            let smaller = if name == "detailed" {
                high * 1000 <= main * 1005 && high_psnr >= main_psnr - 0.05
            } else {
                high < main
            };
            if !smaller {
                larger.push(format!(
                    "{name} qp {qp}: High {high} bytes at {high_psnr:.2} dB, Main {main} at \
                     {main_psnr:.2} dB"
                ));
            }
        }
    }
    assert!(larger.is_empty(), "{larger:#?}");
}

#[test]
fn high_improves_quality_at_equal_bitrate() {
    // Main's quality as a function of rate, from a sweep of quantizers, and
    // the quality High reaches at the rates it spends, coarse quantizers
    // included: there 8x8 transforms keep more of the picture, at a higher
    // rate. The gratings, which only break even, are compared at equal QP
    // instead, where interpolating between quantizers adds no error.
    let mut gains = Vec::new();
    for (name, picture) in &HIGH_CLIPS[..3] {
        let picture = *picture;
        let mut main: Vec<(f64, f64)> = (14..=46)
            .step_by(2)
            .map(|qp| {
                let (bytes, psnr) = main_or_high(picture, (96, 64), 16, qp, false);
                ((bytes * 8) as f64, psnr)
            })
            .collect();
        main.sort_by(|a, b| a.0.total_cmp(&b.0));
        for qp in [20, 28, 36, 42] {
            let (bytes, psnr) = main_or_high(picture, (96, 64), 16, qp, true);
            let bits = (bytes * 8) as f64;
            let gain = psnr - psnr_at(&main, bits);
            eprintln!("{name} qp {qp}: High gains {gain:.2} dB at {bits} bits");
            assert!(gain > 0.05, "{name} qp {qp}: High gains only {gain:.2} dB");
            gains.push(gain);
        }
    }
    let average = gains.iter().sum::<f64>() / gains.len() as f64;
    assert!(
        average > 0.3,
        "High gains {average:.2} dB at equal bitrate on average"
    );
}
