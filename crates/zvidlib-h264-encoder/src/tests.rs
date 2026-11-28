//! Whole-stream checks of the encoder against FFmpeg's H.264 decoder: the
//! decoder must reproduce the encoder's reconstruction exactly, because the
//! encoder predicts every later picture from it.

use crate::frame::{FrameEncoder, Picture};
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
            picture.y.data[y * pw + x] = value.clamp(16.0, 235.0) as u8;
        }
    }
    for y in 0..ph / 2 {
        for x in 0..pw / 2 {
            let fx = (x + index / 2) as f64;
            picture.cb.data[y * pw / 2 + x] = (128.0 + 30.0 * (fx * 0.2).sin()) as u8;
            picture.cr.data[y * pw / 2 + x] = (128.0 + 25.0 * (y as f64 * 0.3).cos()) as u8;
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

/// Intra4x4 macroblocks the encoder coded in I and in P pictures.
#[derive(Default)]
struct Intra4x4Counts {
    i: usize,
    p: usize,
}

fn encode_and_compare(
    picture: fn(usize, usize, usize) -> Picture,
    width: usize,
    height: usize,
    frames: usize,
    keyframe_interval: usize,
    qp: u8,
    counts: &mut Intra4x4Counts,
) {
    let parameters = StreamParameters {
        width: width as u32,
        height: height as u32,
        level_idc: 40,
    };
    let mut encoder = FrameEncoder::new(width.div_ceil(16), height.div_ceil(16));
    let mut units = vec![parameters.sps(), parameters.pps()];
    let mut expected = Vec::new();
    for index in 0..frames {
        let source = picture(width, height, index);
        let (nal, idr) = encoder.encode(&source, index % keyframe_interval == 0, qp);
        if idr {
            counts.i += encoder.intra4x4_macroblocks();
        } else {
            counts.p += encoder.intra4x4_macroblocks();
        }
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
}

#[test]
fn ffmpeg_reproduces_the_reconstruction_exactly() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg comparison because ffmpeg is unavailable");
        return;
    }
    // Whole macroblocks, then a cropped size; key frames only, then long
    // runs of P frames; fine to coarse quantizers; smooth moving content,
    // then detailed content with scene changes.
    let mut counts = Intra4x4Counts::default();
    encode_and_compare(moving_picture, 64, 48, 3, 1, 26, &mut counts);
    for qp in [0, 12, 26, 40, 51] {
        encode_and_compare(moving_picture, 64, 48, 8, 100, qp, &mut counts);
        encode_and_compare(detailed_picture, 64, 48, 8, 100, qp, &mut counts);
    }
    encode_and_compare(moving_picture, 70, 38, 10, 4, 22, &mut counts);
    encode_and_compare(detailed_picture, 70, 38, 10, 4, 22, &mut counts);
    assert!(counts.i > 0, "no Intra4x4 macroblocks in I pictures");
    assert!(counts.p > 0, "no Intra4x4 macroblocks in P pictures");
}

/// Bytes and luma PSNR against the source of six frames of detailed
/// content, a key frame every third frame, at `qp`.
fn size_and_psnr(intra4x4: bool, qp: u8) -> (f64, f64) {
    let (width, height, frames) = (96, 64, 6);
    let mut encoder = FrameEncoder::new(width / 16, height / 16);
    if !intra4x4 {
        encoder = encoder.without_intra4x4();
    }
    let (mut bytes, mut squared_error) = (0, 0u64);
    for index in 0..frames {
        let source = detailed_picture(width, height, index);
        let (nal, _) = encoder.encode(&source, index % 3 == 0, qp);
        bytes += nal.len();
        let recon = encoder.reference().expect("reconstruction");
        squared_error += source
            .y
            .data
            .iter()
            .zip(&recon.y.data)
            .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
            .sum::<u64>();
    }
    let mse = squared_error as f64 / (width * height * frames) as f64;
    (bytes as f64, 10.0 * (255.0 * 255.0 / mse).log10())
}

#[test]
fn intra4x4_improves_quality_at_equal_bitrate_on_detailed_content() {
    // Rate-distortion curves over a range of quantizers, sorted by size.
    let curve = |intra4x4: bool| {
        let mut points: Vec<(f64, f64)> = (20..=40).map(|qp| size_and_psnr(intra4x4, qp)).collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        points
    };
    let (without, with) = (curve(false), curve(true));
    // The Intra4x4 curve's PSNR at each Intra16x16-only point's size,
    // interpolated linearly in the logarithm of the size, averaged over the
    // sizes both curves span.
    let mut differences = Vec::new();
    for &(bytes, psnr) in &without {
        let Some(i) = with
            .windows(2)
            .position(|w| w[0].0 <= bytes && bytes <= w[1].0)
        else {
            continue;
        };
        let ((b0, p0), (b1, p1)) = (with[i], with[i + 1]);
        let t = (bytes.ln() - b0.ln()) / (b1.ln() - b0.ln()).max(f64::EPSILON);
        differences.push(p0 + (p1 - p0) * t - psnr);
    }
    assert!(differences.len() >= 10, "the curves barely overlap");
    let gain = differences.iter().sum::<f64>() / differences.len() as f64;
    assert!(
        gain > 0.5,
        "Intra4x4 changes PSNR at equal bitrate by {gain:.2} dB on average"
    );
}
