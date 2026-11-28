//! Whole-stream checks of the encoder against FFmpeg's H.264 decoder: the
//! decoder must reproduce the encoder's reconstruction exactly, because the
//! encoder predicts every later picture from it.

use crate::frame::{FrameEncoder, Picture, ShapeCounts};
use crate::params::StreamParameters;
use std::io::Write;
use std::process::{Command, Stdio};

pub(crate) fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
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
                texture.clamp(16.0, 235.0) as u8
            };
        }
    }
    for y in 0..ph / 2 {
        for x in 0..pw / 2 {
            let fx = x as f64 + index as f64 * 0.6;
            picture.cb.data[y * pw / 2 + x] = (128.0 + 40.0 * (fx * 0.3).sin()) as u8;
            picture.cr.data[y * pw / 2 + x] = (128.0 + 30.0 * (y as f64 * 0.25).cos()) as u8;
        }
    }
    picture
}

/// A picture whose 4x4 blocks are windows onto a detailed texture moving
/// with one of four velocities, laid out so that each macroblock's motion
/// splits a different way: halves across or down, quadrants, 8x4 or 4x8
/// stripes, or a 4x4 checkerboard.
pub(crate) fn split_motion_picture(width: usize, height: usize, index: usize) -> Picture {
    const VELOCITIES: [(f64, f64); 4] = [(1.25, 0.0), (-1.0, 0.75), (0.5, -1.5), (-1.75, -0.5)];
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
        VELOCITIES[(base + part) % 4]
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
            picture.y.data[y * pw + x] = value.clamp(16.0, 235.0) as u8;
        }
    }
    for y in 0..ph / 2 {
        for x in 0..pw / 2 {
            let (vx, vy) = cell(x * 2, y * 2);
            let (fx, fy) = (x as f64 - vx * t / 2.0, y as f64 - vy * t / 2.0);
            picture.cb.data[y * pw / 2 + x] = (128.0 + 30.0 * (fx * 0.5).sin()) as u8;
            picture.cr.data[y * pw / 2 + x] = (128.0 + 25.0 * (fy * 0.45).cos()) as u8;
        }
    }
    picture
}

/// Decodes an Annex B stream with FFmpeg to cropped 4:2:0 frames.
pub(crate) fn ffmpeg_decode(stream: &[u8], width: usize, height: usize) -> Vec<Vec<u8>> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
            "-",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("ffmpeg starts");
    let mut stdin = child.stdin.take().expect("ffmpeg stdin");
    let input = stream.to_vec();
    let feeder = std::thread::spawn(move || {
        let _ = stdin.write_all(&input);
    });
    let output = child.wait_with_output().expect("ffmpeg finishes");
    feeder.join().expect("feeder");
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "ffmpeg reported: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let frame = width * height * 3 / 2;
    assert_eq!(
        output.stdout.len() % frame,
        0,
        "ffmpeg returned a partial frame"
    );
    output.stdout.chunks(frame).map(<[u8]>::to_vec).collect()
}

/// The cropped 4:2:0 samples of `picture`, as FFmpeg's raw output lays them.
pub(crate) fn cropped(picture: &Picture, width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 3 / 2);
    for y in 0..height {
        out.extend_from_slice(&picture.y.data[y * picture.y.width..][..width]);
    }
    for plane in [&picture.cb, &picture.cr] {
        for y in 0..height / 2 {
            out.extend_from_slice(&plane.data[y * plane.width..][..width / 2]);
        }
    }
    out
}

fn annex_b(units: &[Vec<u8>]) -> Vec<u8> {
    let mut stream = Vec::new();
    for unit in units {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(unit);
    }
    stream
}

/// How a comparison stream is made.
#[derive(Clone, Copy)]
struct Stream {
    width: usize,
    height: usize,
    frames: usize,
    keyframe_interval: usize,
    qp: u8,
    level_idc: u8,
    content: fn(usize, usize, usize) -> Picture,
}

impl Stream {
    fn new(width: usize, height: usize, frames: usize, keyframe_interval: usize, qp: u8) -> Self {
        Self {
            width,
            height,
            frames,
            keyframe_interval,
            qp,
            level_idc: 40,
            content: moving_picture,
        }
    }
}

fn encode_and_compare(
    width: usize,
    height: usize,
    frames: usize,
    keyframe_interval: usize,
    qp: u8,
) {
    compare(Stream::new(width, height, frames, keyframe_interval, qp));
}

/// Encodes `stream`, checks FFmpeg decodes exactly the reconstruction, and
/// returns which partition shapes the encoder used.
fn compare(stream: Stream) -> ShapeCounts {
    let Stream {
        width,
        height,
        frames,
        keyframe_interval,
        qp,
        level_idc,
        content,
    } = stream;
    let parameters = StreamParameters {
        width: width as u32,
        height: height as u32,
        level_idc,
    };
    let mut encoder = FrameEncoder::new(
        width.div_ceil(16),
        height.div_ceil(16),
        parameters.level_idc,
    );
    let mut units = vec![parameters.sps(), parameters.pps()];
    let mut expected = Vec::new();
    for index in 0..frames {
        let source = content(width, height, index);
        let (nal, _) = encoder.encode(&source, index % keyframe_interval == 0, qp);
        units.push(nal);
        expected.push(cropped(
            encoder.reference().expect("reconstruction"),
            width,
            height,
        ));
    }
    let decoded = ffmpeg_decode(&annex_b(&units), width, height);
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
                "{width}x{height} qp {qp}: frame {index} differs from the reconstruction first \
                 at sample {first} (luma row {}, column {})",
                first / width,
                first % width
            );
        }
    }
    encoder.shape_counts
}

#[test]
fn ffmpeg_reproduces_the_reconstruction_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    // Whole macroblocks, then a cropped size; key frames only, then long
    // runs of P frames; fine to coarse quantizers.
    encode_and_compare(64, 48, 3, 1, 26);
    for qp in [0, 12, 26, 40, 51] {
        encode_and_compare(64, 48, 8, 100, qp);
    }
    encode_and_compare(70, 38, 10, 4, 22);
    // Deblocking strengths in every range: key frames, then P frames, at
    // quantizers where the filter is off (below 16), weak and strong.
    for qp in [15, 20, 30, 36, 45] {
        encode_and_compare(96, 64, 3, 1, qp);
        encode_and_compare(96, 64, 6, 6, qp);
    }
}

#[test]
fn deblocking_changes_the_reference() {
    let (width, height) = (64, 48);
    let mut on = FrameEncoder::new(4, 3, 40);
    let mut off = FrameEncoder::new(4, 3, 40).without_deblocking();
    for index in 0..3 {
        let source = moving_picture(width, height, index);
        let (filtered, _) = on.encode(&source, index == 0, 36);
        let (unfiltered, _) = off.encode(&source, index == 0, 36);
        if index == 0 {
            // The filter runs after intra prediction, so a key frame codes
            // the same macroblocks either way; only the slice header differs.
            assert_ne!(filtered, unfiltered);
        }
        assert_ne!(
            on.reference().unwrap().y.data,
            off.reference().unwrap().y.data,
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
    let mut encoder = FrameEncoder::new(width.div_ceil(16), height.div_ceil(16), 40);
    if !deblocking {
        encoder = encoder.without_deblocking();
    }
    let (mut bits, mut psnr) = (0usize, 0.0);
    for index in 0..frames {
        let source = moving_picture(width, height, index);
        let (nal, _) = encoder.encode(&source, index == 0, qp);
        bits += nal.len() * 8;
        let recon = encoder.reference().expect("reconstruction");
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

#[test]
fn ffmpeg_reproduces_every_partition_shape_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    // Level 3 sets no limit on motion vectors per macroblock pair that
    // partitions reach; level 4 allows 16 per pair.
    for level_idc in [30, 40] {
        for (width, height, qp) in [(96, 64, 22), (88, 54, 30)] {
            let counts = compare(Stream {
                level_idc,
                content: split_motion_picture,
                ..Stream::new(width, height, 6, 100, qp)
            });
            assert!(
                counts.mb_types.iter().all(|&n| n > 0)
                    && counts.sub_mb_types.iter().all(|&n| n > 0),
                "level {level_idc} {width}x{height} qp {qp}: a shape went unused: {counts:?}"
            );
        }
    }
}

/// Bits and luma PSNR of `frames` pictures of `content` coded at `qp`, with
/// or without partitions smaller than 16x16.
fn partition_rate_and_psnr(
    content: fn(usize, usize, usize) -> Picture,
    (width, height): (usize, usize),
    frames: usize,
    qp: u8,
    partitions: bool,
) -> (f64, f64) {
    let mut encoder = FrameEncoder::new(width / 16, height / 16, 40);
    encoder.set_partitions(partitions);
    let (mut bits, mut squared) = (0usize, 0f64);
    for index in 0..frames {
        let source = content(width, height, index);
        let (nal, _) = encoder.encode(&source, index == 0, qp);
        bits += nal.len() * 8;
        let recon = encoder.reference().expect("reconstruction");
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
    // The 16x16-only rate-distortion curve, from coarse to fine.
    let curve: Vec<(f64, f64)> = (18..=42)
        .rev()
        .step_by(2)
        .map(|qp| partition_rate_and_psnr(split_motion_picture, size, frames, qp, false))
        .collect();
    for qp in [24, 30, 36] {
        let (bits, psnr) = partition_rate_and_psnr(split_motion_picture, size, frames, qp, true);
        // The 16x16-only PSNR at the same bit count, interpolated linearly in
        // log rate between the neighboring points of its curve.
        let upper = curve
            .iter()
            .position(|&(b, _)| b >= bits)
            .expect("the 16x16 curve reaches the rate");
        assert!(upper > 0, "qp {qp}: rate {bits} below the 16x16 curve");
        let ((b0, p0), (b1, p1)) = (curve[upper - 1], curve[upper]);
        let at = (bits.ln() - b0.ln()) / (b1.ln() - b0.ln());
        let reference = p0 + (p1 - p0) * at;
        assert!(
            psnr > reference + 0.5,
            "qp {qp}: {psnr:.2} dB with partitions, {reference:.2} dB without at {bits} bits"
        );
    }
}
