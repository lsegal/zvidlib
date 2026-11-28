//! Issue #717: an H.264 MP4 the browser's `WebCodecs` encoder wrote through
//! `MediaOutput` decodes through FFmpeg, an independent decoder, within a PSNR
//! bound, with its audio intact.
//!
//! The file comes from the browser test
//! `put_encodes_h264_with_audio_through_webcodecs_into_a_playable_mp4`, which
//! logs it when built with `ZVIDLIB_EXPORT_BROWSER_H264=1`; CI's WebAssembly job
//! extracts it and passes its path in `ZVIDLIB_BROWSER_H264_MP4`. Without that
//! variable there is no browser output to check, and the test returns.
#![cfg(not(target_arch = "wasm32"))]

use std::process::Command;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 144;
const FRAMES: u32 = 30;

/// The browser test's luma pattern, regenerated: a diagonal gradient with a
/// bright bar eight pixels further right each frame.
fn luma(x: u32, y: u32, frame: u32) -> u8 {
    if (frame * 8..frame * 8 + 16).contains(&x) {
        return 220;
    }
    (32 + (x + 2 * y) * 128 / (WIDTH + 2 * HEIGHT)) as u8
}

#[test]
fn ffmpeg_decodes_the_browser_h264_output_within_a_psnr_bound() {
    let Some(path) = std::env::var_os("ZVIDLIB_BROWSER_H264_MP4") else {
        return;
    };

    // The luma plane of every frame, as FFmpeg decodes it.
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        .output()
        .expect("ffmpeg must be installed to check the browser's H.264 output");
    assert!(
        output.status.success(),
        "ffmpeg failed to decode the browser's H.264 output: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let frame_size = (WIDTH * HEIGHT) as usize;
    assert_eq!(output.stdout.len(), frame_size * FRAMES as usize);
    let mut squared_error = 0_f64;
    for (frame, plane) in output.stdout.chunks_exact(frame_size).enumerate() {
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let expected = f64::from(luma(x, y, frame as u32));
                let actual = f64::from(plane[(y * WIDTH + x) as usize]);
                squared_error += (expected - actual).powi(2);
            }
        }
    }
    let mse = squared_error / (frame_size as f64 * f64::from(FRAMES));
    let psnr = 10.0 * (255.0_f64.powi(2) / mse.max(f64::EPSILON)).log10();
    // The browser encodes at its default bitrate, which leaves about 31 dB
    // here. A frame decoded in the wrong place moves the bar and costs ~14 dB,
    // so 25 dB still pins every frame.
    assert!(
        psnr > 25.0,
        "FFmpeg decodes the browser's H.264 at {psnr:.1} dB PSNR"
    );

    // The Opus track decodes too: one second of a 0.5-amplitude tone.
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args([
            "-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar", "48000", "-",
        ])
        .output()
        .expect("ffmpeg must decode the audio track");
    assert!(
        output.status.success(),
        "ffmpeg failed to decode the browser output's audio: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let samples: Vec<f32> = output
        .stdout
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert!(samples.len() >= 47_000, "{} audio samples", samples.len());
    let peak = samples
        .iter()
        .fold(0_f32, |peak, sample| peak.max(sample.abs()));
    assert!(peak > 0.3, "the decoded tone peaks at {peak}");
}
