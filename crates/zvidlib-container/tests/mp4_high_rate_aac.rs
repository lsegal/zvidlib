//! AAC tracks above 65,535 Hz through `Mp4Muxer` (#760). The MP4 audio
//! sample entry's 16.16 `samplerate` field cannot hold 88.2 or 96 kHz, so the
//! muxer writes 0 there and the rate travels in the AudioSpecificConfig.
//! FFmpeg encodes real 96 kHz AAC-LC frames, zvidlib muxes them, and both
//! `Mp4Demuxer` and FFmpeg read the file back at 96 kHz. The test skips itself
//! where FFmpeg is not installed.

use std::future::Future;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};
use zvidlib_container::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib_container::{Mp4Demuxer, Mp4DemuxerOptions};
use zvidlib_core::io::{MemorySink, MemorySource};
use zvidlib_core::{Codec, EncodedSample, EncoderConfig, Limits, SampleDependency};

const RATE: u32 = 96_000;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    loop {
        match Pin::new(&mut future).poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn ffmpeg_available() -> bool {
    ["ffmpeg", "ffprobe"].iter().all(|tool| {
        Command::new(tool)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    })
}

/// The raw access units of an ADTS stream.
fn adts_frames(adts: &[u8]) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let mut at = 0;
    while at + 7 <= adts.len() {
        assert_eq!(adts[at], 0xff, "ADTS sync word");
        let length = (usize::from(adts[at + 3] & 3) << 11)
            | (usize::from(adts[at + 4]) << 3)
            | (usize::from(adts[at + 5]) >> 5);
        let header = if adts[at + 1] & 1 == 1 { 7 } else { 9 };
        frames.push(adts[at + header..at + length].to_vec());
        at += length;
    }
    frames
}

/// An `esds` box for AAC-LC stereo at 96 kHz (sampling-frequency index 0).
fn esds_96k_stereo() -> Vec<u8> {
    let mut decoder_config = vec![0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    decoder_config.extend_from_slice(&[0x05, 2, 0x10, 0x10]);
    let mut es = vec![0, 0, 0, 0x04, decoder_config.len() as u8];
    es.extend_from_slice(&decoder_config);
    es.extend_from_slice(&[0x06, 1, 0x02]);
    let mut payload = vec![0, 0, 0, 0, 0x03, es.len() as u8];
    payload.extend_from_slice(&es);
    let mut esds = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
    esds.extend_from_slice(b"esds");
    esds.extend_from_slice(&payload);
    esds
}

#[test]
fn ffmpeg_decodes_a_96_khz_aac_mp4_written_by_zvidlib() {
    if !ffmpeg_available() {
        eprintln!("skipping the FFmpeg round trip because ffmpeg is unavailable");
        return;
    }
    let dir = std::env::temp_dir().join(format!("zvidlib-760-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let adts_path = dir.join("tone.aac");
    let mp4_path = dir.join("tone.mp4");
    let encode = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "lavfi", "-i"])
        .arg(format!("sine=frequency=1000:sample_rate={RATE}:duration=1"))
        .args(["-ac", "2", "-c:a", "aac", "-f", "adts"])
        .arg(&adts_path)
        .output()
        .unwrap();
    assert!(
        encode.status.success(),
        "ffmpeg failed to encode: {}",
        String::from_utf8_lossy(&encode.stderr)
    );
    let frames = adts_frames(&std::fs::read(&adts_path).unwrap());
    assert!(frames.len() > 50, "one second is about 94 frames");
    let frame_count = frames.len();

    let bytes = block_on(async {
        let mut muxer = Mp4Muxer::new(
            MemorySink::new(),
            vec![Mp4TrackConfig {
                encoder: EncoderConfig {
                    codec: Codec::Aac,
                    timescale: RATE,
                    decoder_config: esds_96k_stereo(),
                },
                format: Mp4TrackFormat::Audio { channels: 2 },
            }],
            1_000,
        )
        .await
        .unwrap();
        for (index, data) in frames.into_iter().enumerate() {
            let time = index as i64 * 1_024;
            let sample = EncodedSample {
                data,
                dts: time,
                pts: time,
                duration: 1_024,
                is_sync: true,
                dependency: SampleDependency::INDEPENDENT,
            };
            muxer.write_sample(0, sample).await.unwrap();
        }
        muxer.finish().await.unwrap().into_inner()
    });
    std::fs::write(&mp4_path, &bytes).unwrap();

    let source = MemorySource::new(bytes);
    let demuxer = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = &demuxer.tracks[0];
    assert_eq!(track.sample_rate, Some(RATE));
    assert_eq!(track.audio_sample_rate().unwrap(), RATE);
    let packets = block_on(track.to_encoded_audio_samples(&source, &Limits::default())).unwrap();
    assert_eq!(packets.len(), frame_count);

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&mp4_path)
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&probe.stdout);
    assert!(probe.status.success(), "ffprobe failed: {report}");
    assert!(report.contains("codec_name=aac"), "{report}");
    assert!(report.contains(&format!("sample_rate={RATE}")), "{report}");
    assert!(report.contains("channels=2"), "{report}");

    // Decode every frame; FFmpeg reports any corrupt access unit on stderr.
    let decode = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror", "-i"])
        .arg(&mp4_path)
        .args(["-f", "s16le", "-"])
        .output()
        .unwrap();
    assert!(
        decode.status.success() && decode.stderr.is_empty(),
        "ffmpeg failed to decode: {}",
        String::from_utf8_lossy(&decode.stderr)
    );
    let decoded_frames = decode.stdout.len() / 4;
    assert!(
        decoded_frames as u64 >= u64::from(RATE) * 9 / 10,
        "decoded only {decoded_frames} frames"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
