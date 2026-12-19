//! Tests of the VP9 decoder against libvpx, the reference decoder.

use super::*;
use crate::ErrorKind;
use zvidlib_bench_support::digest::{hex, md5};
use zvidlib_vp9_syntax::{ChunkInspector, FrameShape, chunk_full_range};

/// The MD5 libvpx's test harness computes for a picture: the visible
/// rows of Y, then U, then V.
pub fn picture_md5(picture: &DecodedPicture) -> String {
    let mut bytes = Vec::new();
    for plane in &picture.planes {
        bytes.extend_from_slice(plane);
    }
    hex(&md5(&bytes))
}

/// The frames of an IVF file.
pub fn ivf_frames(data: &[u8]) -> Vec<&[u8]> {
    assert_eq!(&data[..4], b"DKIF", "not an IVF file");
    let header_size = usize::from(u16::from_le_bytes([data[6], data[7]]));
    let mut offset = header_size;
    let mut frames = Vec::new();
    while offset + 12 <= data.len() {
        let size = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 12;
        frames.push(&data[offset..offset + size]);
        offset += size;
    }
    frames
}

#[test]
fn superframe_index_lists_its_frames() {
    // Two frames of 3 and 2 bytes, then a one-byte-magnitude index.
    let marker = 0b1100_0001;
    let data = [1, 2, 3, 4, 5, marker, 3, 2, marker];
    assert_eq!(superframe_index(&data).unwrap(), Some(vec![3, 2]));
    assert_eq!(superframe_index(&[1, 2, 3]).unwrap(), None);
    // A marker without its matching first byte is not an index.
    assert!(superframe_index(&[1, 2, 3, 4, marker]).is_err());
}

#[test]
fn inverse_probability_remapping_table_matches_libvpx() {
    assert_eq!(
        &INV_MAP_TABLE[..21],
        &[
            7, 20, 33, 46, 59, 72, 85, 98, 111, 124, 137, 150, 163, 176, 189, 202, 215, 228, 241,
            254, 1
        ]
    );
    assert_eq!(&INV_MAP_TABLE[248..], &[248, 249, 250, 251, 252, 253, 253]);
}

/// The frames of a WebM file's first video track, in file order: the
/// `SimpleBlock`s and `BlockGroup` `Block`s of every `Cluster`. Only what
/// the libvpx test vectors use is read; lacing is refused.
pub fn webm_frames(data: &[u8]) -> Vec<&[u8]> {
    fn vint(data: &[u8], offset: usize, keep_marker: bool) -> (u64, usize) {
        let first = data[offset];
        let length = first.leading_zeros() as usize + 1;
        assert!(length <= 8, "invalid EBML variable-length integer");
        let mut value = if keep_marker {
            u64::from(first)
        } else {
            u64::from(first) & ((1u64 << (8 - length)) - 1)
        };
        for &byte in &data[offset + 1..offset + length] {
            value = (value << 8) | u64::from(byte);
        }
        (value, length)
    }
    fn walk<'a>(data: &'a [u8], mut offset: usize, end: usize, frames: &mut Vec<&'a [u8]>) {
        while offset < end {
            let (id, id_length) = vint(data, offset, true);
            let (size, size_length) = vint(data, offset + id_length, false);
            let body = offset + id_length + size_length;
            let unknown = size == (1u64 << (7 * size_length)) - 1;
            let body_end = if unknown {
                end
            } else {
                (body + size as usize).min(end)
            };
            match id {
                // Segment, Cluster and BlockGroup hold the blocks.
                0x1853_8067 | 0x1F43_B675 | 0xA0 => walk(data, body, body_end, frames),
                // SimpleBlock and Block.
                0xA3 | 0xA1 => {
                    let (track, track_length) = vint(data, body, false);
                    let flags = data[body + track_length + 2];
                    assert_eq!(flags & 0x06, 0, "laced WebM blocks are not supported");
                    if track == 1 {
                        frames.push(&data[body + track_length + 3..body_end]);
                    }
                }
                _ => {}
            }
            offset = body_end;
        }
    }
    let mut frames = Vec::new();
    walk(data, 0, data.len(), &mut frames);
    frames
}

/// The libvpx VP9 profile 0 test vectors, listed in
/// `crates/zvidlib-vp9-decoder/tests/fixtures/libvpx_vp9_test_vectors.txt` (the profile 0 part of
/// `test/test_vectors.cc`).
const LIBVPX_VECTORS: &str = include_str!("../../tests/fixtures/libvpx_vp9_test_vectors.txt");

/// Decodes every libvpx VP9 profile 0 test vector in the directory named by
/// `ZVIDLIB_VP9_VECTORS` and compares each shown frame with the per-frame
/// MD5 libvpx's own test harness checks (`<vector>.md5` beside the vector).
/// CI downloads the vectors from the WebM project and runs this with
/// `--ignored`. `ZVIDLIB_VP9_VECTOR_FILTER` restricts a run to the vectors
/// whose names contain it.
#[test]
#[ignore = "needs the libvpx test vectors; set ZVIDLIB_VP9_VECTORS"]
fn libvpx_test_vectors() {
    let directory = std::path::PathBuf::from(
        std::env::var("ZVIDLIB_VP9_VECTORS")
            .expect("ZVIDLIB_VP9_VECTORS names the directory holding the libvpx test vectors"),
    );
    let filter = std::env::var("ZVIDLIB_VP9_VECTOR_FILTER").unwrap_or_default();
    let names: Vec<&str> = LIBVPX_VECTORS
        .lines()
        .map(str::trim)
        .filter(|name| !name.is_empty() && name.contains(&filter))
        .collect();
    assert!(!names.is_empty(), "no test vectors match the filter");
    let mut failures = Vec::new();
    for name in &names {
        let path = directory.join(name);
        let data = std::fs::read(&path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
        let expected: Vec<String> = std::fs::read_to_string(directory.join(format!("{name}.md5")))
            .unwrap_or_else(|error| panic!("cannot read the digests of {name}: {error}"))
            .lines()
            .filter_map(|line| line.split_whitespace().next().map(str::to_owned))
            .collect();
        let chunks = if name.ends_with(".ivf") {
            ivf_frames(&data)
        } else {
            webm_frames(&data)
        };
        let mut decoder = Decoder::new(Limits {
            max_width: 65536,
            max_height: 65536,
            max_allocation_bytes: 1 << 32,
            ..Limits::default()
        });
        let mut inspector = ChunkInspector::default();
        let mut shown = 0usize;
        let mut failure = None;
        for (index, chunk) in chunks.into_iter().enumerate() {
            let shape = inspector.inspect(chunk);
            match decoder.decode_chunk(chunk) {
                Ok(Some(picture)) => {
                    if expected.get(shown) != Some(&picture_md5(&picture)) {
                        failure = Some(format!("frame {shown} (chunk {index}) differs"));
                    } else if shape.as_ref().ok().copied().flatten() != Some(shape_of(&picture)) {
                        failure = Some(format!("chunk {index} is inspected as {shape:?}"));
                    }
                    shown += 1;
                }
                Ok(None) => {
                    if !matches!(shape, Ok(None)) {
                        failure = Some(format!("chunk {index} is inspected as {shape:?}"));
                    }
                }
                Err(error) => failure = Some(format!("chunk {index}: {error}")),
            }
            if failure.is_some() {
                break;
            }
        }
        if failure.is_none() && shown != expected.len() {
            failure = Some(format!("{shown} frames shown, {} expected", expected.len()));
        }
        match failure {
            Some(reason) => {
                eprintln!("FAIL {name}: {reason}");
                failures.push(*name);
            }
            None => eprintln!("ok   {name} ({shown} frames)"),
        }
    }
    eprintln!(
        "{} of {} vectors match libvpx",
        names.len() - failures.len(),
        names.len()
    );
    assert!(failures.is_empty(), "mismatching vectors: {failures:?}");
}

const BBB_256X144: &[u8] = include_bytes!("../../tests/fixtures/vp9_bbb_256x144.mp4");
const BBB_250X142: &[u8] = include_bytes!("../../tests/fixtures/vp9_bbb_250x142.mp4");
const BBB_160X90_10BIT: &[u8] = include_bytes!("../../tests/fixtures/vp9_bbb_160x90_10bit.mp4");
const BBB_160X90_12BIT: &[u8] = include_bytes!("../../tests/fixtures/vp9_bbb_160x90_12bit.webm");
const BBB_160X90_444: &[u8] = include_bytes!("../../tests/fixtures/vp9_bbb_160x90_444.mp4");
const BBB_160X90_10BIT_422: &[u8] =
    include_bytes!("../../tests/fixtures/vp9_bbb_160x90_10bit_422.mp4");
const BBB_160X90_RGB: &[u8] = include_bytes!("../../tests/fixtures/vp9_bbb_160x90_rgb.webm");

fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
    use std::task::{Context, Poll, Waker};
    let mut context = Context::from_waker(Waker::noop());
    let mut future = Box::pin(future);
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
    }
}

fn mp4_samples(mp4: &[u8]) -> Vec<crate::EncodedVideoSample> {
    let source = crate::io::MemorySource::new(mp4.to_vec());
    let movie = block_on(crate::Mp4Demuxer::open(
        &source,
        crate::Mp4DemuxerOptions::default(),
    ))
    .unwrap();
    let track = movie.track(1).unwrap();
    assert_eq!(track.codec, crate::Codec::Vp9);
    block_on(track.to_encoded_video_samples(&source, &Limits::default())).unwrap()
}

fn digests(text: &str) -> Vec<crate::FrameDigest> {
    text.lines()
        .map(|line| crate::FrameDigest::from_hex(line.split_once(' ').unwrap().1).unwrap())
        .collect()
}

fn yuv_digest(picture: &DecodedPicture) -> crate::FrameDigest {
    let limits = Limits::default();
    let chroma_width = picture.width.div_ceil(2);
    let frame = crate::VideoFrame::new(
        crate::VideoDimensions::new(picture.width as u32, picture.height as u32, &limits).unwrap(),
        crate::PixelFormat::Yuv420p8,
        if picture.full_range {
            crate::ColorRange::Full
        } else {
            crate::ColorRange::Limited
        },
        picture
            .planes
            .iter()
            .enumerate()
            .map(|(index, plane)| crate::Plane {
                data: plane.clone(),
                stride: if index == 0 {
                    picture.width
                } else {
                    chroma_width
                },
            })
            .collect(),
        &limits,
    )
    .unwrap();
    crate::FrameDigest::from_frame(&frame).unwrap()
}

fn shape_of(picture: &DecodedPicture) -> FrameShape {
    FrameShape {
        width: picture.width,
        height: picture.height,
        color_space: picture.color_space,
        full_range: picture.full_range,
        bit_depth: picture.bit_depth,
        subsampling_x: picture.subsampling_x,
        subsampling_y: picture.subsampling_y,
    }
}

/// Both MP4 fixtures, encoded by libvpx from the bundled sample, decode to
/// exactly the frames libvpx decodes them to. The 256x144 one is a two-pass
/// encode whose superframes carry hidden alternate reference frames, which
/// is checked too so a regenerated fixture cannot quietly lose them; the
/// 250x142 one exercises frame edges that are not a multiple of 8. See
/// `tests/fixtures/codec/README.md`.
#[test]
fn mp4_fixtures_decode_bit_exactly_against_libvpx() {
    for (mp4, expected, size, frames) in [
        (
            BBB_256X144,
            include_str!("../../tests/fixtures/vp9_bbb_256x144_yuv420.sha256"),
            (256, 144),
            48,
        ),
        (
            BBB_250X142,
            include_str!("../../tests/fixtures/vp9_bbb_250x142_yuv420.sha256"),
            (250, 142),
            12,
        ),
    ] {
        let expected = digests(expected);
        let samples = mp4_samples(mp4);
        assert_eq!((samples.len(), expected.len()), (frames, frames));
        let mut decoder = Decoder::new(Limits::default());
        let mut inspector = ChunkInspector::default();
        let mut superframes_with_hidden_frames = 0;
        for (index, sample) in samples.iter().enumerate() {
            if superframe_index(&sample.data)
                .unwrap()
                .is_some_and(|sizes| sizes.len() > 1)
            {
                superframes_with_hidden_frames += 1;
            }
            let shape = inspector.inspect(&sample.data).unwrap();
            let picture = decoder.decode_chunk(&sample.data).unwrap().unwrap();
            assert_eq!(shape, Some(shape_of(&picture)), "frame {index}");
            assert_eq!((picture.width, picture.height), size);
            assert!(!picture.full_range);
            assert_eq!(yuv_digest(&picture), expected[index], "frame {index}");
        }
        if size == (256, 144) {
            assert_eq!(superframes_with_hidden_frames, 4);
        }
        assert_eq!(decoder.frames_shown(), frames as u64);
    }
}

/// The same fixtures decode to libvpx's frames under every instruction set
/// the host supports, scalar included, through `crate::simd`'s override: the
/// test above only exercises the widest one. A vector kernel that diverged
/// from the scalar reference anywhere in a real decode fails here (#570).
#[test]
fn mp4_fixtures_decode_bit_exactly_under_every_instruction_set() {
    let _guard = crate::simd::test_lock();
    for (mp4, expected) in [
        (
            BBB_256X144,
            include_str!("../../tests/fixtures/vp9_bbb_256x144_yuv420.sha256"),
        ),
        (
            BBB_250X142,
            include_str!("../../tests/fixtures/vp9_bbb_250x142_yuv420.sha256"),
        ),
    ] {
        let expected = digests(expected);
        let samples = mp4_samples(mp4);
        for isa in crate::simd::available() {
            crate::simd::set_override(Some(isa));
            assert_eq!(crate::vp9_simd::active_isa(), isa);
            let mut decoder = Decoder::new(Limits::default());
            for (index, sample) in samples.iter().enumerate() {
                let picture = decoder.decode_chunk(&sample.data).unwrap().unwrap();
                assert_eq!(
                    yuv_digest(&picture),
                    expected[index],
                    "{} frame {index}",
                    isa.name()
                );
            }
        }
    }
    crate::simd::set_override(None);
}

#[test]
fn an_inter_frame_after_reset_is_refused_without_panicking() {
    let samples = mp4_samples(BBB_256X144);
    let mut decoder = Decoder::new(Limits::default());
    assert!(decoder.decode_chunk(&samples[0].data).unwrap().is_some());
    decoder.reset();
    let error = decoder.decode_chunk(&samples[2].data).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    // The key frame restarts decoding cleanly.
    assert!(decoder.decode_chunk(&samples[0].data).unwrap().is_some());
}

#[test]
fn show_existing_frame_shows_a_reference_again() {
    let samples = mp4_samples(BBB_256X144);
    let mut decoder = Decoder::new(Limits::default());
    let key = decoder.decode_chunk(&samples[0].data).unwrap().unwrap();
    let next = decoder.decode_chunk(&samples[1].data).unwrap().unwrap();
    assert_ne!(key.planes, next.planes);
    // A key frame refreshes every slot; slot 7 is still the key frame here
    // unless the next frame refreshed it, so pick a slot by looking.
    let shown_before = decoder.frames_shown();
    let mut found = false;
    for slot in 0..8u8 {
        // frame_marker 2, profile 0, show_existing_frame 1, then the slot.
        let picture = decoder.decode_chunk(&[0x88 | slot]).unwrap().unwrap();
        found |= picture.planes == key.planes;
    }
    assert!(found, "some reference slot still holds the key frame");
    assert_eq!(decoder.frames_shown(), shown_before + 8);
    // Output that is not wanted is still counted.
    decoder.set_output_wanted(false);
    assert!(decoder.decode_chunk(&[0x88]).unwrap().is_none());
    assert_eq!(decoder.frames_shown(), shown_before + 9);
}

#[test]
fn the_inspector_follows_show_existing_frame_and_refuses_what_the_decoder_refuses() {
    let samples = mp4_samples(BBB_256X144);
    let mut inspector = ChunkInspector::default();
    // An inter frame before any key frame.
    let error = inspector.inspect(&samples[2].data).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    let key = inspector.inspect(&samples[0].data).unwrap().unwrap();
    assert_eq!((key.width, key.height), (256, 144));
    // A key frame refreshes every slot, so every slot shows its shape.
    for slot in 0..8u8 {
        assert_eq!(inspector.inspect(&[0x88 | slot]).unwrap(), Some(key));
    }
    for data in [&[][..], &[0x00, 0x00], &[0x90, 0x00]] {
        assert!(inspector.inspect(data).is_err(), "{data:?}");
    }
    inspector.reset();
    let error = inspector.inspect(&[0x88]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
}

#[test]
fn damaged_samples_are_rejected_or_decoded_without_panicking() {
    let samples = mp4_samples(BBB_256X144);
    for index in [0usize, 1, 2] {
        let data = &samples[index].data;
        for cut in [
            1,
            2,
            4,
            9,
            16,
            data.len() / 3,
            data.len() / 2,
            data.len() - 1,
        ] {
            let mut decoder = Decoder::new(Limits::default());
            for previous in &samples[..index] {
                decoder.decode_chunk(&previous.data).unwrap();
            }
            let _ = decoder.decode_chunk(&data[..cut]);
        }
        let step = (data.len() / 211).max(1);
        for position in (0..data.len()).step_by(step) {
            for pattern in [0x5a, 0xff, 0x01] {
                let mut decoder = Decoder::new(Limits::default());
                for previous in &samples[..index] {
                    decoder.decode_chunk(&previous.data).unwrap();
                }
                let mut damaged = data.clone();
                damaged[position] ^= pattern;
                let _ = decoder.decode_chunk(&damaged);
                // Whatever the damaged frame did, the decoder keeps working.
                let _ = decoder.decode_chunk(&samples[index + 1].data);
            }
        }
    }
}

#[test]
fn oversized_frames_are_refused_before_allocation() {
    let samples = mp4_samples(BBB_256X144);
    let mut decoder = Decoder::new(Limits {
        max_width: 128,
        ..Limits::default()
    });
    let error = decoder.decode_chunk(&samples[0].data).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}

#[test]
fn the_color_range_of_a_key_frame_is_read_without_decoding_it() {
    let samples = mp4_samples(BBB_256X144);
    assert_eq!(chunk_full_range(&samples[0].data), Some(false));
    // An inter frame, a superframe that starts with one, and junk say nothing.
    assert_eq!(chunk_full_range(&samples[1].data), None);
    assert_eq!(chunk_full_range(&samples[2].data), None);
    assert_eq!(chunk_full_range(&[]), None);
    assert_eq!(chunk_full_range(&[0xff]), None);
    // The same key frame with its color_range bit set. The bit follows the
    // frame marker byte, the 24-bit sync code and the 3-bit color_space.
    let mut full = samples[0].data.clone();
    full[4] |= 0x10;
    assert_eq!(chunk_full_range(&full), Some(true));
}

/// The 256x144 fixture remuxed to WebM (`V_VP9`, no `CodecPrivate`): the
/// WebM demuxer indexes the same 48 chunks, describes the track with the
/// `vpcC` box an MP4 one would carry, and they decode to libvpx's frames.
#[test]
fn webm_vp9_track_decodes_like_its_mp4_original() {
    let source = crate::io::MemorySource::new(
        include_bytes!("../../tests/fixtures/vp9_bbb_256x144.webm").to_vec(),
    );
    let tracks = block_on(crate::container::open_tracks(&source, &Limits::default())).unwrap();
    let track = &tracks[0];
    assert_eq!(track.codec, crate::Codec::Vp9);
    assert_eq!(&track.decoder_config[4..8], b"vpcC");
    let config = crate::Vp9CodecConfig::parse(&track.decoder_config).unwrap();
    assert_eq!((config.profile, config.bit_depth), (0, 8));
    let samples = block_on(track.to_encoded_video_samples(&source, &Limits::default())).unwrap();
    let mp4 = mp4_samples(BBB_256X144);
    assert_eq!(samples.len(), mp4.len());
    let expected = digests(include_str!(
        "../../tests/fixtures/vp9_bbb_256x144_yuv420.sha256"
    ));
    let mut decoder = Decoder::new(Limits::default());
    for (index, (sample, original)) in samples.iter().zip(&mp4).enumerate() {
        assert_eq!(sample.data, original.data, "chunk {index}");
        assert_eq!(
            sample.random_access, original.random_access,
            "chunk {index}"
        );
        let picture = decoder.decode_chunk(&sample.data).unwrap().unwrap();
        assert_eq!(yuv_digest(&picture), expected[index], "frame {index}");
    }
}

/// The SHA-256 of a picture's Y, U and V planes as libvpx writes them out
/// (two little-endian bytes a sample above 8 bits), the digest the
/// `*_yuv.sha256` lines of the profile 2 fixtures hold.
fn planes_sha256(picture: &DecodedPicture) -> String {
    hex(&zvidlib_container::conformance::sha256(
        &picture.planes.concat(),
    ))
}

fn sha256_lines(text: &str) -> Vec<&str> {
    text.lines()
        .map(|line| line.split_once(' ').unwrap().1)
        .collect()
}

/// Issue #706: both profile 2 fixtures, encoded by libvpx from the bundled
/// sample, decode to exactly the 10- and 12-bit samples libvpx decodes them
/// to. The 10-bit MP4 is a two-pass encode whose superframes carry hidden
/// alternate reference frames; the 12-bit one is a WebM track. 90 rows is not
/// a multiple of 8. See `tests/fixtures/README.md`.
#[test]
fn profile_2_fixtures_decode_bit_exactly_against_libvpx() {
    let mp4 = mp4_samples(BBB_160X90_10BIT);
    let webm = webm_frames(BBB_160X90_12BIT);
    for (chunks, expected, bit_depth) in [
        (
            mp4.iter()
                .map(|sample| sample.data.as_slice())
                .collect::<Vec<_>>(),
            include_str!("../../tests/fixtures/vp9_bbb_160x90_10bit_yuv.sha256"),
            10,
        ),
        (
            webm,
            include_str!("../../tests/fixtures/vp9_bbb_160x90_12bit_yuv.sha256"),
            12,
        ),
    ] {
        let expected = sha256_lines(expected);
        assert_eq!(chunks.len(), expected.len());
        let mut decoder = Decoder::new(Limits::default());
        let mut inspector = ChunkInspector::default();
        let mut superframes_with_hidden_frames = 0;
        for (index, chunk) in chunks.iter().enumerate() {
            if superframe_index(chunk)
                .unwrap()
                .is_some_and(|sizes| sizes.len() > 1)
            {
                superframes_with_hidden_frames += 1;
            }
            let shape = inspector.inspect(chunk).unwrap();
            let picture = decoder.decode_chunk(chunk).unwrap().unwrap();
            // The hardware backends read the same shape from the headers.
            assert_eq!(
                shape,
                Some(shape_of(&picture)),
                "{bit_depth}-bit frame {index}"
            );
            assert_eq!((picture.width, picture.height), (160, 90));
            assert_eq!(picture.bit_depth, bit_depth);
            assert_eq!(picture.planes[0].len(), 160 * 90 * 2);
            assert_eq!(
                planes_sha256(&picture),
                expected[index],
                "{bit_depth}-bit frame {index}"
            );
        }
        assert_eq!(decoder.bit_depth(), bit_depth);
        if bit_depth == 10 {
            assert!(superframes_with_hidden_frames > 0);
        }
    }
}

/// A frame may only reference frames of its own bit depth, as libvpx's
/// `valid_ref_frame_img_fmt` requires. Key frames refresh every slot, so
/// only intra-only frames refreshing some can leave slots of another depth
/// behind; the slots are filled with an 8-bit frame directly here. A 10-bit
/// inter frame is refused, and the next key frame decodes again.
#[test]
fn a_frame_referencing_another_bit_depth_is_refused() {
    let high = mp4_samples(BBB_160X90_10BIT);
    let low = mp4_samples(BBB_256X144);
    let mut low_decoder = Decoder::new(Limits::default());
    low_decoder.decode_chunk(&low[0].data).unwrap();
    let mut decoder = Decoder::new(Limits::default());
    assert_eq!(
        decoder
            .decode_chunk(&high[0].data)
            .unwrap()
            .unwrap()
            .bit_depth,
        10
    );
    decoder.refs = low_decoder.refs.clone();
    assert!(
        decoder
            .refs
            .iter()
            .all(|slot| slot.as_ref().unwrap().bit_depth() == 8)
    );
    let error = decoder.decode_chunk(&high[1].data).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    assert!(error.message().contains("bit depth"), "{error:?}");
    assert_eq!(
        decoder
            .decode_chunk(&high[0].data)
            .unwrap()
            .unwrap()
            .bit_depth,
        10
    );
}

/// The inspector the hardware backends read headers with refuses a frame
/// referencing another bit depth, as the decoder does. A 10-bit key frame
/// fills every slot, a hand-written profile 0 intra-only frame then refreshes
/// slot 0 alone and makes the stream 8-bit, and an 8-bit inter frame naming
/// one of the 10-bit slots is refused.
#[test]
fn the_inspector_refuses_a_frame_referencing_another_bit_depth() {
    fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut used = 0;
        for &(value, bits) in fields {
            for bit in (0..bits).rev() {
                if used % 8 == 0 {
                    bytes.push(0);
                }
                if value >> bit & 1 != 0 {
                    *bytes.last_mut().unwrap() |= 0x80 >> (used % 8);
                }
                used += 1;
            }
        }
        bytes
    }
    let high = mp4_samples(BBB_160X90_10BIT);
    let low = mp4_samples(BBB_256X144);
    let intra_only = pack(&[
        (2, 2), // frame_marker
        (0, 2), // profile 0
        (0, 1), // show_existing_frame
        (1, 1), // frame_type: not a key frame
        (0, 1), // show_frame
        (0, 1), // error_resilient_mode
        (1, 1), // intra_only
        (0, 2), // reset_frame_context
        (0x49_83_42, 24),
        (0x01, 8), // refresh_frame_flags: slot 0
        (255, 16), // frame_width_minus_1
        (143, 16), // frame_height_minus_1
        (0, 1),    // render_and_frame_size_different
    ]);

    let mut inspector = ChunkInspector::default();
    let key = inspector.inspect(&high[0].data).unwrap().unwrap();
    assert_eq!(key.bit_depth, 10);
    assert_eq!(inspector.inspect(&intra_only).unwrap(), None);
    assert_eq!(inspector.inspect(&[0x88]).unwrap().unwrap().bit_depth, 8);
    assert_eq!(inspector.inspect(&[0x89]).unwrap(), Some(key));
    let error = inspector.inspect(&low[1].data).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    assert!(error.message().contains("bit depth"), "{error:?}");

    // The same with a 4:4:4 key frame (#884): the intra-only frame makes the
    // stream 4:2:0 and the inter frame names one of the 4:4:4 slots.
    let mut inspector = ChunkInspector::default();
    let key = inspector
        .inspect(&mp4_samples(BBB_160X90_444)[0].data)
        .unwrap()
        .unwrap();
    assert!(!key.subsampling_x && !key.subsampling_y);
    assert_eq!(inspector.inspect(&intra_only).unwrap(), None);
    let error = inspector.inspect(&low[1].data).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    assert!(error.message().contains("subsampling"), "{error:?}");

    // Profile 1 and 3 key frames (#884) whose color configuration names
    // 4:2:0, or sets the reserved bit, are refused by the inspector and the
    // decoder alike; the same header naming 4:4:4 is read.
    let key_frame = |profile: u32, subsampling: u32, reserved: u32| {
        let mut fields = vec![
            (2, 2),            // frame_marker
            (profile & 1, 1),  // profile_low_bit
            (profile >> 1, 1), // profile_high_bit
        ];
        if profile == 3 {
            fields.push((0, 1)); // reserved_zero
        }
        fields.extend([
            (0, 1), // show_existing_frame
            (0, 1), // frame_type: key frame
            (1, 1), // show_frame
            (0, 1), // error_resilient_mode
            (0x49_83_42, 24),
        ]);
        if profile == 3 {
            fields.push((0, 1)); // ten_or_twelve_bit: 10
        }
        fields.extend([
            (1, 3),           // color_space: BT.601
            (0, 1),           // color_range
            (subsampling, 2), // subsampling_x, subsampling_y
            (reserved, 1),    // reserved_zero
            (159, 16),        // frame_width_minus_1
            (89, 16),         // frame_height_minus_1
            (0, 1),           // render_and_frame_size_different
            (0, 32),
        ]);
        pack(&fields)
    };
    for profile in [1, 3] {
        for (subsampling, reserved) in [(0b11, 0), (0b00, 1)] {
            let frame = key_frame(profile, subsampling, reserved);
            let error = ChunkInspector::default().inspect(&frame).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Unsupported, "profile {profile}");
            let error = Decoder::new(Limits::default())
                .decode_chunk(&frame)
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Unsupported, "profile {profile}");
        }
        let shape = ChunkInspector::default()
            .inspect(&key_frame(profile, 0b00, 0))
            .unwrap()
            .unwrap();
        assert_eq!(
            (shape.subsampling_x, shape.subsampling_y, shape.bit_depth),
            (false, false, if profile == 3 { 10 } else { 8 })
        );
    }
}

/// Issue #884: the profile 1 and 3 fixtures, encoded by libvpx from the
/// bundled sample, decode to exactly the samples libvpx decodes them to: an
/// 8-bit 4:4:4 MP4 and a 10-bit 4:2:2 MP4, both two-pass encodes whose
/// superframes carry hidden alternate reference frames, and an 8-bit RGB
/// WebM. The libvpx test vectors cover 4:4:0 and the other bit depths. See
/// `tests/fixtures/README.md`.
#[test]
fn profile_1_and_3_fixtures_decode_bit_exactly_against_libvpx() {
    let samples = |mp4| {
        mp4_samples(mp4)
            .into_iter()
            .map(|sample| sample.data)
            .collect::<Vec<_>>()
    };
    let rgb = webm_frames(BBB_160X90_RGB)
        .into_iter()
        .map(<[u8]>::to_vec)
        .collect::<Vec<_>>();
    for (name, chunks, expected, bit_depth, subsampling, color_space) in [
        (
            "4:4:4",
            samples(BBB_160X90_444),
            include_str!("../../tests/fixtures/vp9_bbb_160x90_444_yuv.sha256"),
            8,
            (false, false),
            0,
        ),
        (
            "10-bit 4:2:2",
            samples(BBB_160X90_10BIT_422),
            include_str!("../../tests/fixtures/vp9_bbb_160x90_10bit_422_yuv.sha256"),
            10,
            (true, false),
            0,
        ),
        (
            "RGB",
            rgb,
            include_str!("../../tests/fixtures/vp9_bbb_160x90_rgb_yuv.sha256"),
            8,
            (false, false),
            zvidlib_vp9_syntax::CS_RGB,
        ),
    ] {
        let expected = sha256_lines(expected);
        assert_eq!(chunks.len(), expected.len(), "{name}");
        assert_eq!(chunk_full_range(&chunks[0]), Some(name == "RGB"), "{name}");
        let mut decoder = Decoder::new(Limits::default());
        let mut inspector = ChunkInspector::default();
        let mut superframes_with_hidden_frames = 0;
        for (index, chunk) in chunks.iter().enumerate() {
            if superframe_index(chunk)
                .unwrap()
                .is_some_and(|sizes| sizes.len() > 1)
            {
                superframes_with_hidden_frames += 1;
            }
            let shape = inspector.inspect(chunk).unwrap();
            let picture = decoder.decode_chunk(chunk).unwrap().unwrap();
            assert_eq!(shape, Some(shape_of(&picture)), "{name} frame {index}");
            assert_eq!((picture.width, picture.height), (160, 90));
            assert_eq!(picture.bit_depth, bit_depth);
            assert_eq!(
                (picture.subsampling_x, picture.subsampling_y),
                subsampling
            );
            assert_eq!(picture.color_space, color_space);
            let bytes = usize::from(bit_depth > 8) + 1;
            let chroma_width = if subsampling.0 { 80 } else { 160 };
            assert_eq!(picture.planes[1].len(), chroma_width * 90 * bytes);
            assert_eq!(
                planes_sha256(&picture),
                expected[index],
                "{name} frame {index}"
            );
        }
        if name != "RGB" {
            assert!(superframes_with_hidden_frames > 0, "{name}");
        }
    }
}

/// An RGB picture's planes are G, B and R, which convert to `Rgba8` as they
/// are, whatever range the conversion is asked for.
#[test]
fn rgb_pictures_convert_their_planes_unchanged() {
    let chunks = webm_frames(BBB_160X90_RGB);
    let picture = Decoder::new(Limits::default())
        .decode_chunk(chunks[0])
        .unwrap()
        .unwrap();
    assert_eq!(picture.color_space, zvidlib_vp9_syntax::CS_RGB);
    assert!(picture.full_range);
    let frame = crate::picture_to_rgba(&picture, &Limits::default()).unwrap();
    assert_eq!(frame.color_range, crate::ColorRange::Full);
    let rgba = &frame.planes[0].data;
    for index in 0..160 * 90 {
        let [g, b, r] = std::array::from_fn(|plane| picture.planes[plane][index]);
        assert_eq!(&rgba[4 * index..4 * index + 4], &[r, g, b, 255], "{index}");
    }
}

/// A frame may only reference frames of its own chroma subsampling, as
/// libvpx's `valid_ref_frame_img_fmt` requires (#884): a 4:4:4 inter frame
/// whose slots hold 4:2:0 frames is refused, and the next key frame decodes
/// again. `the_inspector_refuses_a_frame_referencing_another_bit_depth`
/// checks the inspector.
#[test]
fn a_frame_referencing_another_chroma_subsampling_is_refused() {
    let full = mp4_samples(BBB_160X90_444);
    let low = mp4_samples(BBB_256X144);
    let mut low_decoder = Decoder::new(Limits::default());
    low_decoder.decode_chunk(&low[0].data).unwrap();
    let mut decoder = Decoder::new(Limits::default());
    decoder.decode_chunk(&full[0].data).unwrap().unwrap();
    decoder.refs = low_decoder.refs.clone();
    let error = decoder.decode_chunk(&full[1].data).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    assert!(error.message().contains("subsampling"), "{error:?}");
    let picture = decoder.decode_chunk(&full[0].data).unwrap().unwrap();
    assert!(!picture.subsampling_x && !picture.subsampling_y);
}
