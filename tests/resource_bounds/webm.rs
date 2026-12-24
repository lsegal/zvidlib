//! Generated WebM amplification inputs: element sizes at the element limit
//! over little or no payload, laced blocks at the most frames a lace holds,
//! and blocks repeated across clusters and tracks.

use crate::{Case, Meter, block_on};
use zvidlib::io::MemorySource;
use zvidlib::{WebmCuedIndex, WebmDemuxer, WebmDemuxerOptions};

const EBML: u32 = 0x1A45_DFA3;
const DOC_TYPE: u32 = 0x4282;
const SEGMENT: u32 = 0x1853_8067;
const INFO: u32 = 0x1549_A966;
const TIMESTAMP_SCALE: u32 = 0x2A_D7B1;
const TRACKS: u32 = 0x1654_AE6B;
const TRACK_ENTRY: u32 = 0xAE;
const TRACK_NUMBER: u32 = 0xD7;
const TRACK_TYPE: u32 = 0x83;
const CODEC_ID: u32 = 0x86;
const CODEC_PRIVATE: u32 = 0x63A2;
const VIDEO: u32 = 0xE0;
const PIXEL_WIDTH: u32 = 0xB0;
const PIXEL_HEIGHT: u32 = 0xBA;
const CLUSTER: u32 = 0x1F43_B675;
const TIMESTAMP: u32 = 0xE7;
const SIMPLE_BLOCK: u32 = 0xA3;
const BLOCK_GROUP: u32 = 0xA0;
const BLOCK: u32 = 0xA1;
const CUES: u32 = 0x1C53_BB6B;
const CUE_POINT: u32 = 0xBB;
const CUE_TIME: u32 = 0xB3;
const CUE_TRACK_POSITIONS: u32 = 0xB7;
const CUE_TRACK: u32 = 0xF7;
const CUE_CLUSTER_POSITION: u32 = 0xF1;

/// `WebmDemuxerOptions::default().max_element_bytes`.
const MAX_ELEMENT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TRACKS: u64 = 64;

fn id(output: &mut Vec<u8>, id: u32) {
    let bytes = id.to_be_bytes();
    let skip = bytes.iter().take_while(|&&byte| byte == 0).count();
    output.extend_from_slice(&bytes[skip..]);
}

/// An eight-byte size, which holds any size this file writes.
fn size(output: &mut Vec<u8>, size: u64) {
    output.push(0x01);
    output.extend_from_slice(&size.to_be_bytes()[1..]);
}

pub fn element(output: &mut Vec<u8>, element: u32, payload: &[u8]) {
    id(output, element);
    size(output, payload.len() as u64);
    output.extend_from_slice(payload);
}

/// An element header declaring `declared` bytes, with no payload after it.
fn header(output: &mut Vec<u8>, element: u32, declared: u64) {
    id(output, element);
    size(output, declared);
}

fn uint(output: &mut Vec<u8>, id_value: u32, value: u64) {
    element(output, id_value, &value.to_be_bytes());
}

fn ebml_header() -> Vec<u8> {
    let mut payload = Vec::new();
    element(&mut payload, DOC_TYPE, b"webm");
    let mut output = Vec::new();
    element(&mut output, EBML, &payload);
    output
}

fn info() -> Vec<u8> {
    let mut payload = Vec::new();
    uint(&mut payload, TIMESTAMP_SCALE, 1_000_000);
    let mut output = Vec::new();
    element(&mut output, INFO, &payload);
    output
}

/// A 2x2 AV1 track.
fn video_entry(number: u64) -> Vec<u8> {
    let mut entry = Vec::new();
    uint(&mut entry, TRACK_NUMBER, number);
    uint(&mut entry, TRACK_TYPE, 1);
    element(&mut entry, CODEC_ID, b"V_AV1");
    element(&mut entry, CODEC_PRIVATE, &[0x81, 0, 0, 0]);
    let mut video = Vec::new();
    uint(&mut video, PIXEL_WIDTH, 2);
    uint(&mut video, PIXEL_HEIGHT, 2);
    element(&mut entry, VIDEO, &video);
    let mut output = Vec::new();
    element(&mut output, TRACK_ENTRY, &entry);
    output
}

fn tracks(count: u64) -> Vec<u8> {
    let entries: Vec<u8> = (1..=count).flat_map(video_entry).collect();
    let mut output = Vec::new();
    element(&mut output, TRACKS, &entries);
    output
}

/// A block's body: its track, timestamp, flags and data.
fn block_body(track: u64, flags: u8, data: &[u8]) -> Vec<u8> {
    let mut body = vec![0x80 | track as u8, 0, 0, flags];
    body.extend_from_slice(data);
    body
}

/// A cluster of `blocks`, each already a complete element.
fn cluster(blocks: &[u8]) -> Vec<u8> {
    let mut payload = Vec::new();
    uint(&mut payload, TIMESTAMP, 0);
    payload.extend_from_slice(blocks);
    let mut output = Vec::new();
    element(&mut output, CLUSTER, &payload);
    output
}

/// A file of `tracks` 2x2 AV1 tracks and the segment children after them.
fn file(track_count: u64, children: &[Vec<u8>]) -> Vec<u8> {
    let mut segment = info();
    segment.extend_from_slice(&tracks(track_count));
    for child in children {
        segment.extend_from_slice(child);
    }
    let mut output = ebml_header();
    element(&mut output, SEGMENT, &segment);
    output
}

/// One-byte key frames, as small as an unlaced `SimpleBlock` gets.
fn tiny_blocks(track: u64, count: usize) -> Vec<u8> {
    let mut blocks = Vec::new();
    let body = block_body(track, 0x80, &[0x12]);
    for _ in 0..count {
        element(&mut blocks, SIMPLE_BLOCK, &body);
    }
    blocks
}

/// A `SimpleBlock` of 256 one-byte frames with `lacing`: 1 Xiph, 2 fixed,
/// 3 EBML.
fn laced_block(track: u64, lacing: u8) -> Vec<u8> {
    let frames = 256_usize;
    let mut data = vec![(frames - 1) as u8];
    match lacing {
        1 => data.extend(std::iter::repeat_n(1_u8, frames - 1)),
        2 => {}
        3 => {
            // The first size as a vint, then signed differences of zero.
            data.push(0x81);
            data.extend(std::iter::repeat_n(0xBF_u8, frames - 2));
        }
        _ => unreachable!("lacing is 1, 2 or 3"),
    }
    data.extend(std::iter::repeat_n(0x12_u8, frames));
    let mut output = Vec::new();
    element(
        &mut output,
        SIMPLE_BLOCK,
        &block_body(track, 0x80 | (lacing << 1), &data),
    );
    output
}

/// Clusters of `blocks` until the file reaches `target` bytes.
fn clusters_until(target: usize, blocks_per_cluster: &[u8]) -> Vec<Vec<u8>> {
    let one = cluster(blocks_per_cluster);
    (0..target.div_ceil(one.len()))
        .map(|_| one.clone())
        .collect()
}

fn open(meter: &mut Meter, label: &str, bytes: Vec<u8>) {
    let len = bytes.len();
    let source = MemorySource::new(bytes);
    meter.measure(label, len, || {
        block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default()))
    });
    meter.measure(&format!("{label} (cued)"), len, || {
        block_on(async {
            let Some(index) = WebmCuedIndex::open(&source, WebmDemuxerOptions::default()).await?
            else {
                return Ok(());
            };
            for span in 0..index.span_count() {
                index.index_span(&source, span).await?;
            }
            zvidlib::Result::Ok(())
        })
    });
}

/// A row measured once per input `inputs` builds.
fn many(
    name: &str,
    covers: &'static [&'static str],
    inputs: impl Fn() -> Vec<Vec<u8>> + 'static,
) -> Case {
    let label = format!("webm/{name}");
    Case::new(label.clone(), covers, move |meter| {
        for (index, bytes) in inputs().into_iter().enumerate() {
            open(meter, &format!("{label} #{index}"), bytes);
        }
    })
}

fn case(
    name: &str,
    covers: &'static [&'static str],
    build: impl Fn() -> Vec<u8> + 'static,
) -> Case {
    let label = format!("webm/{name}");
    Case::new(label.clone(), covers, move |meter| {
        open(meter, &label, build())
    })
}

pub fn cases() -> Vec<Case> {
    const MIB: usize = 1024 * 1024;
    vec![
        case(
            "tiny-simpleblocks",
            &[
                "webm_demux:commit:ensure_allocation:WebM sample index",
                "webm_demux:build_track:ensure_allocation:presentation index",
            ],
            || file(1, &clusters_until(32 * MIB, &tiny_blocks(1, 4096))),
        ),
        case(
            "tiny-blockgroups",
            &["webm_demux:commit:ensure_allocation:WebM sample index"],
            || {
                let mut groups = Vec::new();
                let mut block = Vec::new();
                element(&mut block, BLOCK, &block_body(1, 0, &[0x12]));
                for _ in 0..4096 {
                    element(&mut groups, BLOCK_GROUP, &block);
                }
                file(1, &clusters_until(32 * MIB, &groups))
            },
        ),
        case(
            "tiny-simpleblocks-across-tracks",
            &["webm_demux:commit:ensure_allocation:WebM sample index"],
            || {
                let blocks: Vec<u8> = (1..=MAX_TRACKS)
                    .flat_map(|track| tiny_blocks(track, 64))
                    .collect();
                file(MAX_TRACKS, &clusters_until(32 * MIB, &blocks))
            },
        ),
        // A lace holds up to 256 frames, each as small as one byte, so a
        // laced block is the densest frame index WebM has.
        case(
            "xiph-lacing",
            &["webm_demux:block:ensure_bytes:laced WebM block"],
            || file(1, &clusters_until(32 * MIB, &laced_block(1, 1).repeat(64))),
        ),
        case(
            "fixed-lacing",
            &["webm_demux:block:ensure_bytes:laced WebM block"],
            || file(1, &clusters_until(32 * MIB, &laced_block(1, 2).repeat(64))),
        ),
        case(
            "ebml-lacing",
            &["webm_demux:block:ensure_bytes:laced WebM block"],
            || file(1, &clusters_until(32 * MIB, &laced_block(1, 3).repeat(64))),
        ),
        case(
            "fixed-lacing-across-tracks",
            &["webm_demux:block:ensure_bytes:laced WebM block"],
            || {
                let blocks: Vec<u8> = (1..=MAX_TRACKS)
                    .flat_map(|track| laced_block(track, 2))
                    .collect();
                file(MAX_TRACKS, &clusters_until(32 * MIB, &blocks))
            },
        ),
        // Sizes at the element limit over a truncated payload: the demuxer
        // must not allocate what the source cannot hold.
        many(
            "element-sizes-at-limit",
            &[
                "webm_demux:payload:ensure_bytes:WebM element",
                "webm_demux:block:ensure_bytes:laced WebM block",
            ],
            || {
                let mut inputs = Vec::new();
                for element_id in [INFO, TRACKS, CUES, TRACK_ENTRY] {
                    let mut segment = Vec::new();
                    if element_id == TRACK_ENTRY {
                        header(&mut segment, TRACKS, MAX_ELEMENT_BYTES);
                    }
                    header(&mut segment, element_id, MAX_ELEMENT_BYTES);
                    let mut bytes = ebml_header();
                    header(
                        &mut bytes,
                        SEGMENT,
                        segment.len() as u64 + MAX_ELEMENT_BYTES,
                    );
                    bytes.extend_from_slice(&segment);
                    inputs.push(bytes);
                }
                // A laced block declaring the element limit, many times over.
                let mut blocks = Vec::new();
                for _ in 0..1024 {
                    header(&mut blocks, SIMPLE_BLOCK, MAX_ELEMENT_BYTES);
                    blocks.extend_from_slice(&[0x81, 0, 0, 0x84, 0xff]);
                }
                inputs.push(file(1, &[cluster(&blocks)]));
                inputs
            },
        ),
        // Many cue points over one small cluster.
        case(
            "many-cue-points",
            &["webm_demux:payload:ensure_bytes:WebM element"],
            || {
                let mut points = Vec::new();
                for time in 0..(1_u64 << 18) {
                    let mut positions = Vec::new();
                    uint(&mut positions, CUE_TRACK, 1);
                    uint(&mut positions, CUE_CLUSTER_POSITION, 0);
                    let mut point = Vec::new();
                    uint(&mut point, CUE_TIME, time);
                    element(&mut point, CUE_TRACK_POSITIONS, &positions);
                    element(&mut points, CUE_POINT, &point);
                }
                let mut cues = Vec::new();
                element(&mut cues, CUES, &points);
                file(1, &[cues, cluster(&tiny_blocks(1, 16))])
            },
        ),
    ]
}
