//! Whole-stream checks of the encoder against FFmpeg's H.264 decoder: the
//! decoder must reproduce the encoder's reconstruction exactly, because the
//! encoder predicts every later picture from it.

use crate::frame::{FrameEncoder, Picture, PictureType};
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

fn encode_and_compare(
    width: usize,
    height: usize,
    frames: usize,
    keyframe_interval: usize,
    qp: u8,
) {
    let parameters = StreamParameters {
        width: width as u32,
        height: height as u32,
        level_idc: 40,
        main: false,
    };
    let mut encoder = FrameEncoder::new(width.div_ceil(16), height.div_ceil(16), false);
    let mut units = vec![parameters.sps(), parameters.pps()];
    let mut expected = Vec::new();
    for index in 0..frames {
        let source = moving_picture(width, height, index);
        let (nal, _) = encoder.encode(&source, if index % keyframe_interval == 0 { PictureType::Idr } else { PictureType::P }, index as u64, qp);
        units.push(nal);
        expected.push(cropped(
            encoder.reconstruction().expect("reconstruction"),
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
    // runs of P frames; fine to coarse quantizers.
    encode_and_compare(64, 48, 3, 1, 26);
    for qp in [0, 12, 26, 40, 51] {
        encode_and_compare(64, 48, 8, 100, qp);
    }
    encode_and_compare(70, 38, 10, 4, 22);
}
