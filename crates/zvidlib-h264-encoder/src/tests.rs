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

/// Encodes `frames` pictures drawn by `picture`, returning the NAL units,
/// parameter sets first, and the encoder's reconstruction of each picture,
/// and adding up its Intra4x4 macroblocks in `counts`.
#[allow(clippy::too_many_arguments)]
fn encode(
    picture: fn(usize, usize, usize) -> Picture,
    width: usize,
    height: usize,
    frames: usize,
    keyframe_interval: usize,
    qp: u8,
    cabac: bool,
    counts: &mut Intra4x4Counts,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let parameters = StreamParameters {
        width: width as u32,
        height: height as u32,
        level_idc: 40,
        cabac,
    };
    let mut encoder = FrameEncoder::new(width.div_ceil(16), height.div_ceil(16), cabac);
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
    (units, expected)
}

#[allow(clippy::too_many_arguments)]
fn encode_and_compare(
    picture: fn(usize, usize, usize) -> Picture,
    width: usize,
    height: usize,
    frames: usize,
    keyframe_interval: usize,
    qp: u8,
    cabac: bool,
    counts: &mut Intra4x4Counts,
) {
    let (units, expected) = encode(
        picture,
        width,
        height,
        frames,
        keyframe_interval,
        qp,
        cabac,
        counts,
    );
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
                "{width}x{height} qp {qp} (CABAC {cabac}): frame {index} differs from the \
                 reconstruction first at sample {first} (luma row {}, column {})",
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
        let mut counts = Intra4x4Counts::default();
        let counts = &mut counts;
        encode_and_compare(moving_picture, 64, 48, 3, 1, 26, cabac, counts);
        for qp in [0, 12, 26, 40, 51] {
            encode_and_compare(moving_picture, 64, 48, 8, 100, qp, cabac, counts);
            encode_and_compare(detailed_picture, 64, 48, 8, 100, qp, cabac, counts);
        }
        encode_and_compare(moving_picture, 70, 38, 10, 4, 22, cabac, counts);
        encode_and_compare(detailed_picture, 70, 38, 10, 4, 22, cabac, counts);
        // Deblocking strengths in every range: key frames, then P frames, at
        // quantizers where the filter is off (below 16), weak and strong.
        for qp in [15, 20, 30, 36, 45] {
            encode_and_compare(moving_picture, 96, 64, 3, 1, qp, cabac, counts);
            encode_and_compare(moving_picture, 96, 64, 6, 6, qp, cabac, counts);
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

/// CABAC codes the same pictures, reconstructed identically, in fewer bits
/// than CAVLC at every quantizer.
#[test]
fn cabac_is_smaller_than_cavlc_for_the_same_pictures() {
    for qp in [12, 26, 40] {
        let counts = &mut Intra4x4Counts::default();
        let (cavlc, cavlc_recon) = encode(moving_picture, 96, 64, 12, 6, qp, false, counts);
        let (cabac, cabac_recon) = encode(moving_picture, 96, 64, 12, 6, qp, true, counts);
        assert_eq!(cavlc_recon, cabac_recon, "QP {qp} reconstructions differ");
        let bytes = |units: &[Vec<u8>]| units[2..].iter().map(Vec::len).sum::<usize>();
        let (cavlc, cabac) = (bytes(&cavlc), bytes(&cabac));
        assert!(cabac < cavlc, "QP {qp}: CABAC {cabac} bytes, CAVLC {cavlc}");
    }
}

#[test]
fn deblocking_changes_the_reference() {
    let (width, height) = (64, 48);
    let mut on = FrameEncoder::new(4, 3, false);
    let mut off = FrameEncoder::new(4, 3, false).without_deblocking();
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
    let mut encoder = FrameEncoder::new(width.div_ceil(16), height.div_ceil(16), false);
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

/// Bits and luma PSNR against the source of six frames of detailed content,
/// a key frame every third frame, at `qp`, with or without Intra4x4.
fn detailed_rate_and_psnr(qp: u8, intra4x4: bool) -> (f64, f64) {
    let (width, height, frames) = (96, 64, 6);
    let mut encoder = FrameEncoder::new(width / 16, height / 16, false);
    if !intra4x4 {
        encoder = encoder.without_intra4x4();
    }
    let (mut bits, mut squared_error) = (0usize, 0u64);
    for index in 0..frames {
        let source = detailed_picture(width, height, index);
        let (nal, _) = encoder.encode(&source, index % 3 == 0, qp);
        bits += nal.len() * 8;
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
