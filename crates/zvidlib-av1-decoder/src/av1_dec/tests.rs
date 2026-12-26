use super::*;
use crate::io::MemorySource;
use crate::{
    ColorRange, EncodedVideoSample, FrameDigest, Mp4Demuxer, Mp4DemuxerOptions, PixelFormat, Plane,
    VideoDimensions, VideoFrame,
};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

const COLOR_AV1: &[u8] = include_bytes!("../../../../examples/media/BigBuckBunny.av1.mp4");

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = std::pin::pin!(future);
    loop {
        if let Poll::Ready(value) = Pin::new(&mut future).poll(&mut context) {
            return value;
        }
    }
}

fn samples() -> Vec<EncodedVideoSample> {
    samples_of(COLOR_AV1)
}

fn samples_of(mp4: &[u8]) -> Vec<EncodedVideoSample> {
    let source = MemorySource::new(mp4.to_vec());
    let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
    let track = movie.track(1).unwrap();
    block_on(track.to_encoded_video_samples(&source, &Limits::default())).unwrap()
}

fn digests(text: &str) -> Vec<FrameDigest> {
    text.lines()
        .map(|line| FrameDigest::from_hex(line.split_once(' ').unwrap().1).unwrap())
        .collect()
}

/// A 10- or 12-bit picture's fingerprint: the SHA-256 of its Y, U and V
/// samples as 16-bit little-endian words, the layout of FFmpeg's
/// `yuv420p10le` raw video (and its 4:2:2, 4:4:4 and 12-bit siblings).
fn yuv420p10le_digest(picture: &DecodedPicture) -> FrameDigest {
    assert!(picture.bit_depth > 8);
    let mut bytes = Vec::new();
    for plane in &picture.planes {
        bytes.extend(plane.iter().flat_map(|v| v.to_le_bytes()));
    }
    FrameDigest(crate::conformance::sha256(&bytes))
}

/// A picture's fingerprint as FFmpeg's raw planar video of its format
/// (`yuv444p`, `yuv422p10le`, `yuv420p12le` and so on): the SHA-256 of its Y,
/// U and V samples, one byte each at 8 bits and otherwise 16-bit
/// little-endian words.
fn raw_digest(picture: &DecodedPicture) -> FrameDigest {
    if picture.bit_depth > 8 {
        return yuv420p10le_digest(picture);
    }
    let bytes: Vec<u8> = picture
        .planes
        .iter()
        .flat_map(|plane| plane.iter().map(|&v| v as u8))
        .collect();
    FrameDigest(crate::conformance::sha256(&bytes))
}

fn yuv_digest(picture: &DecodedPicture) -> FrameDigest {
    if picture.bit_depth == 10 {
        return yuv420p10le_digest(picture);
    }
    assert_eq!(picture.bit_depth, 8);
    let limits = Limits::default();
    let bytes =
        |plane: usize| -> Vec<u8> { picture.planes[plane].iter().map(|&v| v as u8).collect() };
    let chroma_width = picture.width.div_ceil(2);
    let frame = VideoFrame::new(
        VideoDimensions::new(picture.width as u32, picture.height as u32, &limits).unwrap(),
        PixelFormat::Yuv420p8,
        if picture.full_range {
            ColorRange::Full
        } else {
            ColorRange::Limited
        },
        vec![
            Plane {
                data: bytes(0),
                stride: picture.width,
            },
            Plane {
                data: bytes(1),
                stride: chroma_width,
            },
            Plane {
                data: bytes(2),
                stride: chroma_width,
            },
        ],
        &limits,
    )
    .unwrap();
    FrameDigest::from_frame(&frame).unwrap()
}

/// Every frame of the bundled SVT-AV1 color sample (8-bit 4:2:0 Main, with
/// CDF adaptation, CDEF, loop restoration, warped motion, inter-intra and
/// reference frame motion vectors) decodes to exactly the samples an
/// independent decoder produces. The digests are of FFmpeg/libdav1d's decode;
/// see `tests/fixtures/codec/README.md`.
#[test]
fn color_sample_decodes_bit_exactly_against_an_independent_decoder() {
    let expected = digests(include_str!(
        "../../tests/fixtures/big_buck_bunny_av1_yuv420.sha256"
    ));
    assert_eq!(expected.len(), 768);
    let mut decoder = Decoder::new(Limits::default());
    let mut shown = 0;
    for sample in samples() {
        for picture in decoder.decode_temporal_unit(&sample.data).unwrap() {
            assert_eq!((picture.width, picture.height), (960, 540));
            assert!(!picture.monochrome && !picture.full_range);
            assert_eq!(yuv_digest(&picture), expected[shown], "frame {shown}");
            shown += 1;
        }
    }
    assert_eq!(shown, 768);
}

#[test]
fn an_inter_frame_after_reset_is_refused_without_panicking() {
    let samples = samples();
    let mut decoder = Decoder::new(Limits::default());
    assert_eq!(
        decoder
            .decode_temporal_unit(&samples[0].data)
            .unwrap()
            .len(),
        1
    );
    decoder.reset();
    let error = decoder.decode_temporal_unit(&samples[1].data).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    // The key frame restarts decoding cleanly.
    assert_eq!(
        decoder
            .decode_temporal_unit(&samples[0].data)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn damaged_temporal_units_are_rejected_or_decoded_without_panicking() {
    let samples = samples();
    let key = &samples[0].data;
    for cut in [1, 4, 16, key.len() / 3, key.len() / 2, key.len() - 1] {
        let mut decoder = Decoder::new(Limits::default());
        let _ = decoder.decode_temporal_unit(&key[..cut]);
    }
    // Corrupt single bytes throughout the key frame and the frame after it;
    // each must decode to something or fail cleanly.
    for (index, sample) in samples.iter().take(2).enumerate() {
        let step = (sample.data.len() / 97).max(1);
        for position in (0..sample.data.len()).step_by(step) {
            let mut decoder = Decoder::new(Limits::default());
            if index > 0 {
                decoder.decode_temporal_unit(&samples[0].data).unwrap();
            }
            let mut damaged = sample.data.clone();
            damaged[position] ^= 0x5a;
            let _ = decoder.decode_temporal_unit(&damaged);
        }
    }
}

#[test]
fn limits_bound_frame_size_and_obu_count() {
    let samples = samples();
    let small = Limits {
        max_width: 320,
        ..Limits::default()
    };
    let error = Decoder::new(small)
        .decode_temporal_unit(&samples[0].data)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
    let few_blocks = Limits {
        max_av1_blocks_per_frame: 1000,
        ..Limits::default()
    };
    let error = Decoder::new(few_blocks)
        .decode_temporal_unit(&samples[0].data)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
    let one_obu = Limits {
        max_av1_obus_per_unit: 1,
        ..Limits::default()
    };
    let error = Decoder::new(one_obu)
        .decode_temporal_unit(&samples[0].data)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}

/// A small libaom or SVT-AV1 fixture made to reach tools the color sample
/// above never does, with the per-frame digests of FFmpeg/libdav1d's decode
/// of it (film grain applied) and the tools it must reach. See
/// `tests/fixtures/codec/README.md` for how each was made.
struct ToolFixture {
    name: &'static str,
    mp4: &'static [u8],
    digests: &'static str,
    size: (usize, usize),
    tools: u32,
    bit_depth: u8,
    /// Chroma subsampling along x and y: `(true, true)` for 4:2:0.
    subsampling: (bool, bool),
}

macro_rules! tool_fixture {
    ($name:literal, $size:expr, $tools:expr) => {
        ToolFixture {
            name: $name,
            mp4: include_bytes!(concat!("../../tests/fixtures/", $name, ".mp4")),
            digests: include_str!(concat!("../../tests/fixtures/", $name, "_yuv420.sha256")),
            size: $size,
            tools: $tools,
            bit_depth: 8,
            subsampling: (true, true),
        }
    };
}

/// A 10-bit Main fixture (issue #705), whose digests are of libdav1d's
/// `yuv420p10le` output (see `yuv420p10le_digest`).
macro_rules! main10_fixture {
    ($name:literal, $size:expr, $tools:expr) => {
        ToolFixture {
            name: $name,
            mp4: include_bytes!(concat!("../../tests/fixtures/", $name, ".mp4")),
            digests: include_str!(concat!(
                "../../tests/fixtures/",
                $name,
                "_yuv420p10le.sha256"
            )),
            size: $size,
            tools: $tools,
            bit_depth: 10,
            subsampling: (true, true),
        }
    };
}

/// A High- or Professional-profile fixture (issue #885), whose digests are of
/// libdav1d's raw output in FFmpeg's `$format` layout (see `raw_digest`).
macro_rules! profile_fixture {
    ($name:literal, $format:literal, $bit_depth:expr, $subsampling:expr, $tools:expr) => {
        ToolFixture {
            name: $name,
            mp4: include_bytes!(concat!("../../tests/fixtures/", $name, ".mp4")),
            digests: include_str!(concat!(
                "../../tests/fixtures/",
                $name,
                "_",
                $format,
                ".sha256"
            )),
            size: (256, 144),
            tools: $tools,
            bit_depth: $bit_depth,
            subsampling: $subsampling,
        }
    };
}

const PALETTE_INTRABC: ToolFixture = tool_fixture!(
    "av1_palette_intrabc",
    (256, 144),
    coverage::PALETTE | coverage::INTRA_BLOCK_COPY
);
const FILM_GRAIN: ToolFixture = tool_fixture!("av1_film_grain", (256, 144), coverage::FILM_GRAIN);
const SUPERRES: ToolFixture = tool_fixture!("av1_superres", (256, 144), coverage::SUPERRES);
const QMATRIX: ToolFixture = tool_fixture!("av1_qmatrix", (256, 144), coverage::QUANTIZER_MATRIX);
const TILES: ToolFixture = tool_fixture!(
    "av1_tiles",
    (256, 144),
    coverage::MULTIPLE_TILES | coverage::MULTIPLE_TILE_GROUPS | coverage::CONTEXT_UPDATE_TILE_ID
);
const SB128: ToolFixture = tool_fixture!("av1_sb128", (250, 142), coverage::SUPERBLOCK_128);
const SEGMENTATION_DELTAS: ToolFixture = tool_fixture!(
    "av1_segmentation_deltas",
    (256, 144),
    coverage::SEGMENTATION | coverage::DELTA_Q | coverage::DELTA_LF
);
const COMPOUND_FILTERS: ToolFixture = tool_fixture!(
    "av1_compound_filters",
    (256, 144),
    coverage::FILTER_INTRA
        | coverage::WEDGE_COMPOUND
        | coverage::DIFF_WEIGHTED_COMPOUND
        | coverage::DISTANCE_WEIGHTED_COMPOUND
        | coverage::DUAL_FILTER
);

const MAIN10_TOOLS: ToolFixture = main10_fixture!(
    "av1_main10_tools",
    (256, 144),
    coverage::FILTER_INTRA
        | coverage::WEDGE_COMPOUND
        | coverage::DIFF_WEIGHTED_COMPOUND
        | coverage::DISTANCE_WEIGHTED_COMPOUND
        | coverage::DUAL_FILTER
        | coverage::QUANTIZER_MATRIX
);
const MAIN10_FILM_GRAIN: ToolFixture =
    main10_fixture!("av1_main10_film_grain", (256, 144), coverage::FILM_GRAIN);
const MAIN10_PALETTE_INTRABC: ToolFixture = main10_fixture!(
    "av1_main10_palette_intrabc",
    (256, 144),
    coverage::PALETTE | coverage::INTRA_BLOCK_COPY
);
const MAIN10_SUPERRES: ToolFixture =
    main10_fixture!("av1_main10_superres", (256, 144), coverage::SUPERRES);

const COMPOUND_AND_INTRA: u32 = coverage::FILTER_INTRA
    | coverage::WEDGE_COMPOUND
    | coverage::DIFF_WEIGHTED_COMPOUND
    | coverage::QUANTIZER_MATRIX
    | coverage::CHROMA_FROM_LUMA;
const SCREEN_TOOLS: u32 = coverage::PALETTE | coverage::CHROMA_PALETTE | coverage::INTRA_BLOCK_COPY;

const HIGH444_TOOLS: ToolFixture = profile_fixture!(
    "av1_high444_tools",
    "yuv444p",
    8,
    (false, false),
    COMPOUND_AND_INTRA
);
const HIGH444_FILM_GRAIN: ToolFixture = profile_fixture!(
    "av1_high444_film_grain",
    "yuv444p",
    8,
    (false, false),
    coverage::FILM_GRAIN | coverage::CHROMA_FROM_LUMA
);
const HIGH444_10_TOOLS: ToolFixture = profile_fixture!(
    "av1_high444_10_tools",
    "yuv444p10le",
    10,
    (false, false),
    COMPOUND_AND_INTRA
);
const HIGH444_10_PALETTE_INTRABC: ToolFixture = profile_fixture!(
    "av1_high444_10_palette_intrabc",
    "yuv444p10le",
    10,
    (false, false),
    SCREEN_TOOLS
);
const PROFESSIONAL422_TOOLS: ToolFixture = profile_fixture!(
    "av1_professional422_tools",
    "yuv422p",
    8,
    (true, false),
    COMPOUND_AND_INTRA
);
const PROFESSIONAL422_PALETTE_INTRABC: ToolFixture = profile_fixture!(
    "av1_professional422_palette_intrabc",
    "yuv422p",
    8,
    (true, false),
    SCREEN_TOOLS
);
const PROFESSIONAL422_10_FILM_GRAIN: ToolFixture = profile_fixture!(
    "av1_professional422_10_film_grain",
    "yuv422p10le",
    10,
    (true, false),
    coverage::FILM_GRAIN | coverage::CHROMA_FROM_LUMA
);
const PROFESSIONAL420_12_TOOLS: ToolFixture = profile_fixture!(
    "av1_professional420_12_tools",
    "yuv420p12le",
    12,
    (true, true),
    COMPOUND_AND_INTRA
);
const PROFESSIONAL422_12: ToolFixture = profile_fixture!(
    "av1_professional422_12",
    "yuv422p12le",
    12,
    (true, false),
    coverage::CHROMA_FROM_LUMA
);
const PROFESSIONAL444_12_FILM_GRAIN: ToolFixture = profile_fixture!(
    "av1_professional444_12_film_grain",
    "yuv444p12le",
    12,
    (false, false),
    coverage::FILM_GRAIN
);

const PROFILE_FIXTURES: [&ToolFixture; 10] = [
    &HIGH444_TOOLS,
    &HIGH444_FILM_GRAIN,
    &HIGH444_10_TOOLS,
    &HIGH444_10_PALETTE_INTRABC,
    &PROFESSIONAL422_TOOLS,
    &PROFESSIONAL422_PALETTE_INTRABC,
    &PROFESSIONAL422_10_FILM_GRAIN,
    &PROFESSIONAL420_12_TOOLS,
    &PROFESSIONAL422_12,
    &PROFESSIONAL444_12_FILM_GRAIN,
];

const TOOL_FIXTURES: [&ToolFixture; 8] = [
    &PALETTE_INTRABC,
    &FILM_GRAIN,
    &SUPERRES,
    &QMATRIX,
    &TILES,
    &SB128,
    &SEGMENTATION_DELTAS,
    &COMPOUND_FILTERS,
];

/// Decodes every frame of `fixture`, compares each with the independent
/// decoder's, and checks the decode reached the tools the fixture is for.
fn check_tool_fixture(fixture: &ToolFixture) {
    let name = fixture.name;
    let expected = digests(fixture.digests);
    let mut decoder = Decoder::new(Limits::default());
    coverage::take();
    let mut shown = 0;
    for sample in samples_of(fixture.mp4) {
        for picture in decoder.decode_temporal_unit(&sample.data).unwrap() {
            assert_eq!((picture.width, picture.height), fixture.size, "{name}");
            assert!(!picture.monochrome && !picture.full_range, "{name}");
            assert_eq!(picture.bit_depth, fixture.bit_depth, "{name}");
            assert_eq!(
                (picture.subsampling_x, picture.subsampling_y),
                fixture.subsampling,
                "{name}"
            );
            assert!(shown < expected.len(), "{name} shows too many frames");
            let digest = if fixture.subsampling == (true, true) && fixture.bit_depth <= 10 {
                yuv_digest(&picture)
            } else {
                raw_digest(&picture)
            };
            assert_eq!(digest, expected[shown], "{name} frame {shown}");
            shown += 1;
        }
    }
    assert_eq!(shown, expected.len(), "{name}");
    let reached = coverage::take();
    assert_eq!(
        reached & fixture.tools,
        fixture.tools,
        "{name} reached tools {reached:#x}, not all of {:#x}",
        fixture.tools
    );
}

#[test]
fn palette_and_intra_block_copy_decode_bit_exactly() {
    check_tool_fixture(&PALETTE_INTRABC);
}

#[test]
fn film_grain_decodes_bit_exactly() {
    check_tool_fixture(&FILM_GRAIN);
}

#[test]
fn super_resolution_decodes_bit_exactly() {
    check_tool_fixture(&SUPERRES);
}

#[test]
fn quantizer_matrices_decode_bit_exactly() {
    check_tool_fixture(&QMATRIX);
}

#[test]
fn tiles_and_tile_groups_decode_bit_exactly() {
    check_tool_fixture(&TILES);
}

#[test]
fn superblocks_128x128_decode_bit_exactly() {
    check_tool_fixture(&SB128);
}

#[test]
fn segmentation_and_delta_q_and_loop_filter_decode_bit_exactly() {
    check_tool_fixture(&SEGMENTATION_DELTAS);
}

#[test]
fn filter_intra_masked_and_distance_compound_and_dual_filter_decode_bit_exactly() {
    check_tool_fixture(&COMPOUND_FILTERS);
}

#[test]
fn main10_compound_and_intra_tools_decode_bit_exactly() {
    check_tool_fixture(&MAIN10_TOOLS);
}

#[test]
fn main10_film_grain_decodes_bit_exactly() {
    check_tool_fixture(&MAIN10_FILM_GRAIN);
}

#[test]
fn main10_palette_and_intra_block_copy_decode_bit_exactly() {
    check_tool_fixture(&MAIN10_PALETTE_INTRABC);
}

#[test]
fn main10_super_resolution_decodes_bit_exactly() {
    check_tool_fixture(&MAIN10_SUPERRES);
}

/// Issue #885: every High-profile (8- and 10-bit 4:4:4) and
/// Professional-profile (4:2:2, and 12-bit 4:2:0, 4:2:2 and 4:4:4) fixture
/// decodes frame for frame to exactly libdav1d's samples, reaching the tools
/// it was made for: chroma-from-luma, chroma palette and intra block copy at
/// full-resolution and 4:2:2 chroma, and film grain on every chroma layout.
#[test]
fn high_and_professional_profiles_decode_bit_exactly() {
    for fixture in PROFILE_FIXTURES {
        check_tool_fixture(fixture);
    }
}

/// Issue #885: a High-profile identity-matrix (sRGB, coded G, B, R) frame
/// decodes to exactly libdav1d's planes, at full range.
#[test]
fn identity_rgb_444_decodes_bit_exactly() {
    let expected = digests(include_str!(
        "../../tests/fixtures/av1_high444_identity_rgb_gbrp.sha256"
    ));
    let mut decoder = Decoder::new(Limits::default());
    let mut shown = 0;
    for sample in samples_of(include_bytes!(
        "../../tests/fixtures/av1_high444_identity_rgb.mp4"
    )) {
        for picture in decoder.decode_temporal_unit(&sample.data).unwrap() {
            assert!(picture.full_range && !picture.subsampling_x && !picture.subsampling_y);
            assert_eq!(picture.matrix_coefficients, 0);
            assert_eq!(raw_digest(&picture), expected[shown]);
            shown += 1;
        }
    }
    assert_eq!(shown, expected.len());
}

/// Between them the fixtures are required to reach every tool `coverage`
/// tracks, so none is left without a reference check.
#[test]
fn tool_fixtures_cover_every_tracked_tool() {
    let required = TOOL_FIXTURES
        .iter()
        .chain(&PROFILE_FIXTURES)
        .fold(0, |tools, fixture| tools | fixture.tools);
    assert_eq!(required, coverage::ALL);
}
