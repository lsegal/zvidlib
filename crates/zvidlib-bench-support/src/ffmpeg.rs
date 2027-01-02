//! FFmpeg as a reference decoder, for the encoder tests that compare its output
//! with the encoder's own reconstruction.

use std::io::Write;
use std::process::{Command, Stdio};

/// Whether an `ffmpeg` binary can be run, so tests that need it can skip.
pub fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Decodes an Annex B stream with FFmpeg to cropped 8-bit 4:2:0 frames.
///
/// `format` is the FFmpeg demuxer that reads the stream: `h264` or `hevc`.
///
/// # Panics
/// When FFmpeg cannot be run, reports anything, or returns a partial frame.
pub fn ffmpeg_decode(format: &str, stream: &[u8], width: usize, height: usize) -> Vec<Vec<u8>> {
    let frame = width * height * 3 / 2;
    decode_raw(format, stream, "yuv420p", frame)
        .chunks(frame)
        .map(<[u8]>::to_vec)
        .collect()
}

/// Decodes an Annex B stream with FFmpeg to cropped 8-bit 4:2:2 frames: the
/// counterpart of [`ffmpeg_decode`] for 4:2:2 streams.
///
/// # Panics
/// As [`ffmpeg_decode`].
pub fn ffmpeg_decode_422(format: &str, stream: &[u8], width: usize, height: usize) -> Vec<Vec<u8>> {
    let frame = width * height * 2;
    decode_raw(format, stream, "yuv422p", frame)
        .chunks(frame)
        .map(<[u8]>::to_vec)
        .collect()
}

/// Decodes an Annex B stream with FFmpeg to cropped 10-bit 4:2:0 frames, each
/// sample in a `u16`: the counterpart of [`ffmpeg_decode`] for Main 10 streams.
///
/// # Panics
/// As [`ffmpeg_decode`].
pub fn ffmpeg_decode_10bit(
    format: &str,
    stream: &[u8],
    width: usize,
    height: usize,
) -> Vec<Vec<u16>> {
    let frame = width * height * 3;
    decode_raw(format, stream, "yuv420p10le", frame)
        .chunks(frame)
        .map(|bytes| {
            bytes
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect()
        })
        .collect()
}

/// Decodes an Annex B stream with FFmpeg to cropped 10-bit 4:2:2 frames as
/// little-endian bytes (FFmpeg's `yuv422p10le` layout, which zvidlib's H.264
/// decoder outputs too): the counterpart of [`ffmpeg_decode_422`] for 10-bit
/// streams.
///
/// # Panics
/// As [`ffmpeg_decode`].
pub fn ffmpeg_decode_422_10bit(
    format: &str,
    stream: &[u8],
    width: usize,
    height: usize,
) -> Vec<Vec<u8>> {
    let frame = width * height * 4;
    decode_raw(format, stream, "yuv422p10le", frame)
        .chunks(frame)
        .map(<[u8]>::to_vec)
        .collect()
}

/// Decodes an Annex B stream with FFmpeg to raw planar frames in FFmpeg's
/// `pix_fmt` (such as `yuv422p10le` or `yuv444p`), each `samples` samples
/// long, every sample widened to a `u16`: 8-bit formats take a byte a
/// sample and the deeper `le` ones two.
///
/// # Panics
/// As [`ffmpeg_decode`].
pub fn ffmpeg_decode_planar(
    format: &str,
    stream: &[u8],
    pix_fmt: &str,
    samples: usize,
) -> Vec<Vec<u16>> {
    let wide = pix_fmt.ends_with("le");
    let frame = if wide { samples * 2 } else { samples };
    decode_raw(format, stream, pix_fmt, frame)
        .chunks(frame)
        .map(|bytes| {
            if wide {
                bytes
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect()
            } else {
                bytes.iter().map(|&b| u16::from(b)).collect()
            }
        })
        .collect()
}

/// `stream` decoded by FFmpeg to raw `pix_fmt` frames of `frame` bytes each.
fn decode_raw(format: &str, stream: &[u8], pix_fmt: &str, frame: usize) -> Vec<u8> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            format,
            "-i",
            "-",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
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
    assert_eq!(
        output.stdout.len() % frame,
        0,
        "ffmpeg returned a partial frame"
    );
    output.stdout
}
