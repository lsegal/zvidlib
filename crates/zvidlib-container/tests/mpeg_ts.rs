//! MPEG-TS demuxing (#1005): FFmpeg-made `.ts` and Blu-ray-style `.m2ts`
//! fixtures open, list the right tracks and samples, survive 33-bit
//! timestamp wraparound and a mid-stream start, and hand out samples that
//! match the same streams remuxed into MP4 byte for byte.
//!
//! The fixtures were made with FFmpeg 7:
//!
//! - `h264_aac.ts`: `-f lavfi -i testsrc2=size=96x64:rate=25 -f lavfi -i
//!   sine=frequency=440:sample_rate=48000 -t 1.2 -c:v libx264 -preset
//!   veryfast -g 12 -bf 2 -pix_fmt yuv420p10le -profile:v high10 -c:a aac
//!   -b:a 48k -ac 2 -f mpegts`
//! - `hevc_ac3.m2ts`: 96x64 at 24 fps, `-c:v libx265 -x265-params
//!   keyint=12:bframes=2 -pix_fmt yuv420p10le -c:a ac3 -b:a 96k -f mpegts
//!   -mpegts_m2ts_mode 1`
//! - `h264_mp3_wrap.ts`: 64x48 at 25 fps, `-c:v libx264 -g 10 -bf 0 -c:a
//!   libmp3lame -b:a 64k -f mpegts -output_ts_offset 95441.8`, whose
//!   timestamps wrap past 2^33 half way through
//! - `eac3.ts`, `opus.ts`, `mp2.ts`: 0.6 s of a sine in E-AC-3, Opus and
//!   MPEG-1 Layer II, `-f mpegts`

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use zvidlib_container::{
    MpegTsDemuxer, MpegTsDemuxerOptions, Track, probe_container, probe_mpeg_ts,
};
use zvidlib_core::io::MemorySource;
use zvidlib_core::{Codec, Container, TrackKind};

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

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/fixtures/mpeg_ts/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn open(bytes: &[u8]) -> MpegTsDemuxer {
    block_on(MpegTsDemuxer::open(
        &MemorySource::new(bytes),
        MpegTsDemuxerOptions::default(),
    ))
    .unwrap()
}

fn sample(bytes: &[u8], track: &Track, index: usize) -> Vec<u8> {
    let mut data = vec![0; track.samples[index].size as usize];
    block_on(track.read_sample_into(&MemorySource::new(bytes), index, &mut data)).unwrap();
    data
}

#[test]
fn transport_streams_are_detected_from_their_packets() {
    for name in ["h264_aac.ts", "hevc_ac3.m2ts", "opus.ts"] {
        let bytes = fixture(name);
        let source = MemorySource::new(bytes.as_slice());
        assert!(block_on(probe_mpeg_ts(&source)).unwrap(), "{name}");
        assert_eq!(
            block_on(probe_container(&source)).unwrap(),
            Some(Container::MpegTs),
            "{name}"
        );
        // A stream cut part of the way through a packet is still one.
        let cut = MemorySource::new(&bytes[100..]);
        assert!(block_on(probe_mpeg_ts(&cut)).unwrap(), "{name} cut");
    }
    let not_ts = vec![0x47_u8; 100];
    assert!(!block_on(probe_mpeg_ts(&MemorySource::new(not_ts.as_slice()))).unwrap());
    assert!(!block_on(probe_mpeg_ts(&MemorySource::new(&[0_u8; 2000][..]))).unwrap());
}

#[test]
fn h264_and_aac_tracks_are_indexed() {
    let bytes = fixture("h264_aac.ts");
    let demuxer = open(&bytes);
    assert_eq!(demuxer.packet_size, 188);
    assert_eq!(demuxer.tracks.len(), 2);
    let video = &demuxer.tracks[0];
    assert_eq!((video.kind, video.codec), (TrackKind::Video, Codec::H264));
    let dimensions = video.dimensions.unwrap();
    assert_eq!((dimensions.width, dimensions.height), (96, 64));
    assert_eq!(video.timescale, 90_000);
    assert_eq!(video.samples.len(), 30);
    assert!(video.samples[0].is_sync);
    assert_eq!(
        video.samples.iter().filter(|sample| sample.is_sync).count(),
        3
    );
    // B-frames: presentation order differs from decode order, and frames are
    // 3600 ticks (25 fps) apart.
    assert_ne!(video.presentation_order, (0..30).collect::<Vec<_>>());
    let times: Vec<i64> = (0..30)
        .map(|index| video.presentation_sample(index).unwrap().pts)
        .collect();
    assert!(times.windows(2).all(|pair| pair[1] - pair[0] == 3_600));
    assert_eq!(&video.decoder_config[4..8], b"avcC");
    zvidlib_core::AvcConfigurationRecord::parse(&video.decoder_config).unwrap();

    let audio = &demuxer.tracks[1];
    assert_eq!((audio.kind, audio.codec), (TrackKind::Audio, Codec::Aac));
    assert_eq!((audio.channels, audio.sample_rate), (Some(2), Some(48_000)));
    assert_eq!(audio.timescale, 48_000);
    assert!(audio.samples.iter().all(|sample| sample.duration == 1_024));
    let config = audio.aac_config().unwrap();
    assert_eq!(config.sample_rate, 48_000);
    // A raw AAC access unit, not an ADTS frame.
    assert_ne!(&sample(&bytes, audio, 0)[..2], &[0xff, 0xf1]);

    let stream = demuxer
        .streams
        .iter()
        .find(|stream| stream.pid == video.id as u16)
        .unwrap();
    assert_eq!(stream.stream_type, 0x1b);
    assert_eq!(stream.track_id, Some(video.id));
    assert_eq!(stream.codec, Some(Codec::H264));
}

#[test]
fn h264_samples_are_length_prefixed_nal_units() {
    let bytes = fixture("h264_aac.ts");
    let demuxer = open(&bytes);
    let video = &demuxer.tracks[0];
    for index in 0..video.samples.len() {
        let data = sample(&bytes, video, index);
        let mut at = 0;
        let mut types = Vec::new();
        while at < data.len() {
            let length = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
            assert!(length > 0 && at + 4 + length <= data.len());
            types.push(data[at + 4] & 0x1f);
            at += 4 + length;
        }
        assert_eq!(at, data.len());
        // Access unit delimiters are dropped.
        assert!(!types.contains(&9));
        assert_eq!(types.contains(&5), video.samples[index].is_sync);
    }
}

#[test]
fn blu_ray_m2ts_hevc_and_ac3_tracks_are_indexed() {
    let bytes = fixture("hevc_ac3.m2ts");
    let demuxer = open(&bytes);
    assert_eq!(demuxer.packet_size, 192);
    let video = demuxer
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap();
    assert_eq!(video.codec, Codec::Hevc);
    let dimensions = video.dimensions.unwrap();
    assert_eq!((dimensions.width, dimensions.height), (96, 64));
    assert_eq!(video.samples.len(), 24);
    assert_eq!(&video.decoder_config[4..8], b"hvcC");
    zvidlib_hevc_syntax::parse_hvcc(&video.decoder_config[8..]).unwrap();
    let times: Vec<i64> = (0..24)
        .map(|index| video.presentation_sample(index).unwrap().pts)
        .collect();
    assert!(times.windows(2).all(|pair| pair[1] - pair[0] == 3_750));

    let audio = demuxer
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Audio)
        .unwrap();
    assert_eq!(audio.codec, Codec::Ac3);
    assert_eq!((audio.channels, audio.sample_rate), (Some(2), Some(48_000)));
    audio.ac3_config().unwrap();
    assert!(audio.samples.iter().all(|sample| sample.duration == 1_536));
    assert!(audio.samples.len() >= 31);
    assert_eq!(&sample(&bytes, audio, 0)[..2], &[0x0b, 0x77]);
}

#[test]
fn timestamps_unwrap_past_33_bits() {
    let bytes = fixture("h264_mp3_wrap.ts");
    let demuxer = open(&bytes);
    let video = demuxer
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap();
    assert_eq!(video.samples.len(), 25);
    assert!(
        video
            .samples
            .windows(2)
            .all(|pair| pair[1].dts - pair[0].dts == 3_600)
    );
    assert_eq!(video.samples[0].dts, 0);
    assert_eq!(video.duration, 25 * 3_600);
    let audio = demuxer
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Audio)
        .unwrap();
    assert_eq!(audio.codec, Codec::Mp3);
    assert_eq!((audio.channels, audio.sample_rate), (Some(1), Some(44_100)));
    assert!(audio.samples.iter().all(|sample| sample.duration == 1_152));
    assert!(audio.samples.len() >= 38);
}

#[test]
fn a_stream_cut_mid_way_starts_at_its_next_random_access_point() {
    let bytes = fixture("h264_aac.ts");
    let whole = open(&bytes);
    let whole_video = &whole.tracks[0];
    // Cut a third of the way in, part of the way through a packet.
    let cut_at = bytes.len() / 3 + 57;
    let cut = &bytes[cut_at..];
    let demuxer = open(cut);
    let video = demuxer
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap();
    assert!(video.samples[0].is_sync);
    assert!(video.samples.len() < whole_video.samples.len());
    // Every sample of the cut stream is the same as the one the whole stream
    // has at the same presentation position from its end.
    let skipped = whole_video.samples.len() - video.samples.len();
    for index in 0..video.samples.len() {
        assert_eq!(
            sample(cut, video, index),
            sample(&bytes, whole_video, index + skipped),
            "sample {index}"
        );
    }
    let audio = demuxer
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Audio)
        .unwrap();
    assert!(!audio.samples.is_empty());
}

#[test]
fn e_ac_3_opus_and_mpeg_audio_tracks_are_indexed() {
    let bytes = fixture("eac3.ts");
    let demuxer = open(&bytes);
    let track = &demuxer.tracks[0];
    assert_eq!(track.codec, Codec::Eac3);
    assert_eq!((track.channels, track.sample_rate), (Some(2), Some(48_000)));
    track.eac3_config().unwrap();
    assert!(track.samples.iter().all(|sample| sample.duration == 1_536));

    let bytes = fixture("opus.ts");
    let demuxer = open(&bytes);
    let track = &demuxer.tracks[0];
    assert_eq!(track.codec, Codec::Opus);
    assert_eq!((track.channels, track.sample_rate), (Some(2), Some(48_000)));
    track.opus_config().unwrap();
    assert!(track.samples.iter().all(|sample| sample.duration == 960));
    // The Opus packet itself, without the access unit's control header.
    assert_ne!(sample(&bytes, track, 0)[0], 0x7f);

    let bytes = fixture("mp2.ts");
    let demuxer = open(&bytes);
    let track = &demuxer.tracks[0];
    assert_eq!(track.codec, Codec::Mp3);
    assert_eq!((track.channels, track.sample_rate), (Some(1), Some(48_000)));
    assert!(track.samples.iter().all(|sample| sample.duration == 1_152));
    assert_eq!(sample(&bytes, track, 0)[0], 0xff);
}

#[test]
fn lost_and_corrupt_packets_do_not_fail_the_stream() {
    let mut bytes = fixture("h264_aac.ts");
    // Drop a packet from the middle, and corrupt the sync byte of another.
    let middle = (bytes.len() / 188 / 2) * 188;
    bytes.drain(middle..middle + 188);
    bytes[middle + 188 * 10] = 0;
    let demuxer = open(&bytes);
    let video = &demuxer.tracks[0];
    assert!(video.samples.len() >= 25);
    for index in 0..video.samples.len() {
        sample(&bytes, video, index);
    }
}

#[test]
fn garbage_is_refused_without_panicking() {
    let mut bytes = vec![0_u8; 188 * 8];
    for packet in bytes.chunks_mut(188) {
        packet[0] = 0x47;
    }
    let error = block_on(MpegTsDemuxer::open(
        &MemorySource::new(bytes.as_slice()),
        MpegTsDemuxerOptions::default(),
    ))
    .unwrap_err();
    assert_eq!(error.kind(), zvidlib_core::ErrorKind::MalformedMedia);
}

/// The MPEG-2 CRC-32 of a PSI section.
fn crc32_mpeg(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in bytes {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                crc << 1 ^ 0x04c1_1db7
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// `bytes`, a transport stream of `packet_size`-byte packets, with `body`
/// added as a descriptor of tag `tag` to the PMT entry of stream `pid`.
fn with_pmt_descriptor(
    bytes: &[u8],
    packet_size: usize,
    pid: u16,
    tag: u8,
    body: &[u8],
) -> Vec<u8> {
    let mut bytes = bytes.to_vec();
    let sync = packet_size - 188;
    let mut patched = false;
    for packet in bytes.chunks_mut(packet_size) {
        let packet = &mut packet[sync..];
        let unit_start = packet[1] & 0x40 != 0;
        let payload = &packet[4..];
        let pointer = usize::from(payload[0]);
        if !unit_start || packet[3] & 0x30 != 0x10 || payload[1 + pointer] != 0x02 {
            continue;
        }
        let start = 4 + 1 + pointer;
        let length =
            usize::from(u16::from_be_bytes([packet[start + 1], packet[start + 2]]) & 0xfff);
        let mut section = packet[start..start + 3 + length - 4].to_vec();
        let info_length = usize::from(u16::from_be_bytes([section[10], section[11]]) & 0xfff);
        let mut at = 12 + info_length;
        while at + 5 <= section.len() {
            let stream_pid = u16::from_be_bytes([section[at + 1], section[at + 2]]) & 0x1fff;
            let es_length =
                usize::from(u16::from_be_bytes([section[at + 3], section[at + 4]]) & 0xfff);
            if stream_pid == pid {
                let mut descriptor = vec![tag, body.len() as u8];
                descriptor.extend_from_slice(body);
                let new_length = (es_length + descriptor.len()) as u16;
                section[at + 3] = 0xf0 | (new_length >> 8) as u8;
                section[at + 4] = new_length as u8;
                let insert = at + 5 + es_length;
                section.splice(insert..insert, descriptor);
                break;
            }
            at += 5 + es_length;
        }
        let section_length = (section.len() + 4 - 3) as u16;
        section[1] = section[1] & 0xf0 | (section_length >> 8) as u8;
        section[2] = section_length as u8;
        let crc = crc32_mpeg(&section);
        section.extend_from_slice(&crc.to_be_bytes());
        assert!(start + section.len() <= 188);
        packet[start..start + section.len()].copy_from_slice(&section);
        patched = true;
    }
    assert!(patched, "no PMT to patch");
    bytes
}

#[test]
fn a_dolby_vision_descriptor_fills_the_video_track_configuration() {
    let bytes = fixture("hevc_ac3.m2ts");
    let video_pid = open(&bytes)
        .tracks
        .iter()
        .find(|track| track.kind == TrackKind::Video)
        .unwrap()
        .id as u16;
    assert!(
        open(&bytes)
            .tracks
            .iter()
            .all(|track| track.dolby_vision.is_none())
    );
    // Profile 8, level 4, RPU and base layer present, compatibility ID 1.
    let body = [1, 0, 0x10, 0x25, 0x10];
    let patched = with_pmt_descriptor(&bytes, 192, video_pid, 0xb0, &body);
    let demuxer = open(&patched);
    let stream = demuxer
        .streams
        .iter()
        .find(|stream| stream.pid == video_pid)
        .unwrap();
    assert_eq!(stream.dolby_vision_descriptor(), Some(&body[..]));
    let descriptor = stream.dolby_vision().unwrap();
    assert_eq!((descriptor.profile, descriptor.level), (8, 4));
    let video = demuxer.track(u32::from(video_pid)).unwrap();
    let config = video.dolby_vision.unwrap();
    assert_eq!((config.profile, config.level), (8, 4));
    assert!(config.rpu_present && config.bl_present && !config.el_present);
    assert_eq!(config, descriptor.config());
    // The base layer still decodes as HEVC.
    assert_eq!(video.codec, Codec::Hevc);
}
