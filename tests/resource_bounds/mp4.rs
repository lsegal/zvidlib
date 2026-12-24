//! Generated MP4 amplification inputs: each sample-table, fragment and edit
//! count at its limit with the least payload the parser accepts, repeated
//! across boxes, fragments and tracks (#948).

use crate::{Case, Meter, block_on};
use zvidlib::io::MemorySource;
use zvidlib::{Mp4Demuxer, Mp4DemuxerOptions};

/// `Mp4DemuxerOptions::default().max_samples_per_track`.
pub const MAX_SAMPLES: u32 = 10_000_000;
/// `Limits::default().max_tracks`.
pub const MAX_TRACKS: u32 = 64;

pub fn boxed(kind: &[u8; 4], payload: impl AsRef<[u8]>) -> Vec<u8> {
    let payload = payload.as_ref();
    let mut bytes = u32::try_from(payload.len() + 8)
        .expect("a box under 4 GB")
        .to_be_bytes()
        .to_vec();
    bytes.extend_from_slice(kind);
    bytes.extend_from_slice(payload);
    bytes
}

pub fn full_box(kind: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut payload = vec![version];
    payload.extend_from_slice(&flags.to_be_bytes()[1..]);
    payload.extend_from_slice(body);
    boxed(kind, payload)
}

pub fn container(kind: &[u8; 4], children: &[Vec<u8>]) -> Vec<u8> {
    boxed(kind, children.concat())
}

fn be(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_be_bytes())
        .collect()
}

/// A table box whose count is `count` and which holds `entries` copies of `entry`.
fn table(kind: &[u8; 4], count: u32, entries: usize, entry: &[u8]) -> Vec<u8> {
    let mut body = count.to_be_bytes().to_vec();
    for _ in 0..entries {
        body.extend_from_slice(entry);
    }
    full_box(kind, 0, 0, &body)
}

/// A 2x2 AV1 track's `stsd`.
fn stsd() -> Vec<u8> {
    let mut entry = vec![0; 78];
    entry[6..8].copy_from_slice(&1_u16.to_be_bytes());
    entry[24..26].copy_from_slice(&2_u16.to_be_bytes());
    entry[26..28].copy_from_slice(&2_u16.to_be_bytes());
    entry.extend_from_slice(&boxed(b"av1C", [0x81, 0, 0, 0]));
    let mut body = 1_u32.to_be_bytes().to_vec();
    body.extend_from_slice(&boxed(b"av01", entry));
    full_box(b"stsd", 0, 0, &body)
}

/// The sample-table boxes of a track with no samples, which a case
/// replaces one by one.
pub struct Stbl {
    pub stts: Vec<u8>,
    pub ctts: Option<Vec<u8>>,
    pub stsc: Vec<u8>,
    pub sizes: Vec<u8>,
    pub offsets: Vec<u8>,
    pub stss: Option<Vec<u8>>,
    pub sdtp: Option<Vec<u8>>,
    pub elst: Option<Vec<u8>>,
}

impl Default for Stbl {
    fn default() -> Self {
        Self {
            stts: table(b"stts", 0, 0, &[]),
            ctts: None,
            stsc: table(b"stsc", 0, 0, &[]),
            sizes: full_box(b"stsz", 0, 0, &[0; 8]),
            offsets: table(b"stco", 0, 0, &[]),
            stss: None,
            sdtp: None,
            elst: None,
        }
    }
}

/// A track whose every sample has one fixed size: `count` samples of one
/// tick each, all in one chunk at offset 0.
pub fn fixed_size_samples(count: u32) -> Stbl {
    Stbl {
        stts: table(b"stts", 1, 1, &be(&[count, 1])),
        stsc: table(b"stsc", 1, 1, &be(&[1, count, 1])),
        sizes: full_box(b"stsz", 0, 0, &be(&[1, count])),
        offsets: table(b"stco", 1, 1, &be(&[0])),
        ..Stbl::default()
    }
}

pub fn trak(id: u32, stbl: Stbl) -> Vec<u8> {
    let mut tkhd = vec![0; 80];
    tkhd[8..12].copy_from_slice(&id.to_be_bytes());
    tkhd[72..76].copy_from_slice(&(2_u32 << 16).to_be_bytes());
    tkhd[76..80].copy_from_slice(&(2_u32 << 16).to_be_bytes());
    let mut mdhd = vec![0; 20];
    mdhd[8..12].copy_from_slice(&1_000_u32.to_be_bytes());
    let mut hdlr = vec![0; 8];
    hdlr[4..8].copy_from_slice(b"vide");
    let mut tables = vec![stsd(), stbl.stts];
    tables.extend(stbl.ctts);
    tables.extend([stbl.stsc, stbl.sizes, stbl.offsets]);
    tables.extend(stbl.stss);
    tables.extend(stbl.sdtp);
    let minf = container(b"minf", &[container(b"stbl", &tables)]);
    let mdia = container(
        b"mdia",
        &[
            full_box(b"mdhd", 0, 0, &mdhd),
            full_box(b"hdlr", 0, 0, &hdlr),
            minf,
        ],
    );
    let mut children = vec![full_box(b"tkhd", 0, 7, &tkhd)];
    if let Some(elst) = stbl.elst {
        children.push(container(b"edts", &[elst]));
    }
    children.push(mdia);
    container(b"trak", &children)
}

/// A movie of `traks`, with `trex` defaults (one tick, one byte) for each
/// of `fragmented` tracks 1 to N.
pub fn moov(traks: Vec<Vec<u8>>, fragmented: u32) -> Vec<u8> {
    let mut mvhd = vec![0; 16];
    mvhd[8..12].copy_from_slice(&1_000_u32.to_be_bytes());
    let mut children = vec![full_box(b"mvhd", 0, 0, &mvhd)];
    children.extend(traks);
    if fragmented > 0 {
        let trex: Vec<Vec<u8>> = (1..=fragmented)
            .map(|id| full_box(b"trex", 0, 0, &be(&[id, 1, 1, 1, 0])))
            .collect();
        children.push(container(b"mvex", &trex));
    }
    container(b"moov", &children)
}

/// A `trun` of `count` samples with no per-sample fields, so every sample
/// takes the defaults and the box is 16 bytes however many it declares.
pub fn empty_trun(count: u32) -> Vec<u8> {
    full_box(b"trun", 0, 0, &count.to_be_bytes())
}

/// A `traf` for `track` whose base is its `moof`.
pub fn traf(track: u32, truns: &[Vec<u8>]) -> Vec<u8> {
    let mut children = vec![full_box(b"tfhd", 0, 0x02_0000, &track.to_be_bytes())];
    children.extend_from_slice(truns);
    container(b"traf", &children)
}

pub fn moof(trafs: &[Vec<u8>]) -> Vec<u8> {
    let mut children = vec![full_box(b"mfhd", 0, 0, &1_u32.to_be_bytes())];
    children.extend_from_slice(trafs);
    container(b"moof", &children)
}

/// A file of `boxes` with a small `mdat` the samples can point into.
pub fn file(boxes: Vec<Vec<u8>>) -> Vec<u8> {
    let mut bytes = boxed(b"ftyp", b"isom\0\0\0\0isom");
    for item in boxes {
        bytes.extend_from_slice(&item);
    }
    bytes.extend_from_slice(&boxed(b"mdat", [0_u8; 64]));
    bytes
}

/// A file of `moov` and an `mdat` of `samples` one-byte samples, laid out
/// so the movie's single chunk points at them: as many samples as the
/// source has bytes, the most #948's budget allows.
pub fn dense_file(moov: impl Fn(u64) -> Vec<u8>, samples: usize) -> Vec<u8> {
    let ftyp = boxed(b"ftyp", b"isom\0\0\0\0isom");
    let offset = (ftyp.len() + moov(0).len() + 8) as u64;
    let mut bytes = ftyp;
    bytes.extend_from_slice(&moov(offset));
    bytes.extend_from_slice(&boxed(b"mdat", vec![0_u8; samples]));
    bytes
}

/// Opens `bytes` as MP4 with the default options, under the meter.
pub fn open(meter: &mut Meter, label: &str, bytes: Vec<u8>) {
    let len = bytes.len();
    let source = MemorySource::new(bytes);
    meter.measure(label, len, || {
        block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default()))
    });
}

/// A row measured once per input `inputs` builds.
fn many(
    name: &str,
    covers: &'static [&'static str],
    inputs: impl Fn() -> Vec<Vec<u8>> + 'static,
) -> Case {
    let label = format!("mp4/{name}");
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
    let label = format!("mp4/{name}");
    Case::new(label.clone(), covers, move |meter| {
        open(meter, &label, build())
    })
}

pub fn cases() -> Vec<Case> {
    vec![
        // #948: flags-0 `trun`s, 16 bytes each, every one declaring the
        // whole per-track sample limit.
        case(
            "trun-flags0-repeated-in-one-traf",
            &[
                "mp4_demux:parse_trun:count:fragment sample",
                "mp4_demux:parse_trun:ensure_allocation:fragment samples",
                "mp4_demux:append_fragments:ensure_allocation:sample index",
            ],
            || {
                let runs: Vec<_> = (0..64).map(|_| empty_trun(MAX_SAMPLES)).collect();
                let moov = moov(vec![trak(1, Stbl::default())], 1);
                file(vec![moov, moof(&[traf(1, &runs)])])
            },
        ),
        case(
            "trun-flags0-across-moofs",
            &[
                "mp4_demux:open:ensure_allocation:movie fragments",
                "mp4_demux:parse_trun:count:fragment sample",
            ],
            || {
                let mut boxes = vec![moov(vec![trak(1, Stbl::default())], 1)];
                for _ in 0..256 {
                    boxes.push(moof(&[traf(1, &[empty_trun(MAX_SAMPLES)])]));
                }
                file(boxes)
            },
        ),
        case(
            "trun-flags0-across-tracks",
            &["mp4_demux:append_fragments:ensure_allocation:sample index"],
            || {
                let traks = (1..=MAX_TRACKS)
                    .map(|id| trak(id, Stbl::default()))
                    .collect();
                let trafs: Vec<_> = (1..=MAX_TRACKS)
                    .map(|id| traf(id, &[empty_trun(MAX_SAMPLES)]))
                    .collect();
                file(vec![moov(traks, MAX_TRACKS), moof(&trafs)])
            },
        ),
        // Many small runs whose total reaches the per-track limit only
        // across fragments.
        case(
            "trun-small-runs-across-moofs",
            &["mp4_demux:append_fragments:ensure_allocation:sample index"],
            || {
                let mut boxes = vec![moov(vec![trak(1, Stbl::default())], 1)];
                let run = empty_trun(MAX_SAMPLES / 4096);
                for _ in 0..4096 {
                    boxes.push(moof(&[traf(1, std::slice::from_ref(&run))]));
                }
                file(boxes)
            },
        ),
        // #948: a fixed-size `stsz` expands to its count however small the
        // box, in every track.
        case(
            "stsz-fixed-one-track",
            &[
                "mp4_demux:parse_stsz:count:sample",
                "mp4_demux:finalize_track:ensure_allocation:sample sizes",
                "mp4_demux:finalize_track:ensure_allocation:sample index",
                "mp4_demux:finalize_track:ensure_allocation:expanded timing table",
                "mp4_demux:open:ensure_allocation:presentation index",
            ],
            || {
                file(vec![moov(
                    vec![trak(1, fixed_size_samples(MAX_SAMPLES))],
                    0,
                )])
            },
        ),
        case(
            "stsz-fixed-across-tracks",
            &["mp4_demux:finalize_track:ensure_allocation:sample sizes"],
            || {
                let traks = (1..=MAX_TRACKS)
                    .map(|id| trak(id, fixed_size_samples(MAX_SAMPLES)))
                    .collect();
                file(vec![moov(traks, 0)])
            },
        ),
        // The densest tables #948 still allows: one sample per source byte,
        // in a sample table and in fragment runs.
        case(
            "stsz-fixed-one-sample-per-byte",
            &["mp4_demux:finalize_track:ensure_allocation:sample index"],
            || {
                let count = 1 << 23;
                dense_file(
                    |offset| {
                        let mut stbl = fixed_size_samples(count);
                        stbl.offsets = full_box(
                            b"co64",
                            0,
                            0,
                            &[&1_u32.to_be_bytes()[..], &offset.to_be_bytes()].concat(),
                        );
                        moov(vec![trak(1, stbl)], 0)
                    },
                    count as usize,
                )
            },
        ),
        case(
            "trun-flags0-one-sample-per-byte",
            &["mp4_demux:append_fragments:ensure_allocation:sample index"],
            || {
                let count = 1 << 23;
                let mut bytes = file(vec![
                    moov(vec![trak(1, Stbl::default())], 1),
                    moof(&[traf(1, &[empty_trun(count)])]),
                ]);
                bytes.extend_from_slice(&boxed(b"mdat", vec![0_u8; count as usize]));
                bytes
            },
        ),
        // Run-length tables whose runs claim far more samples than the
        // track has: each entry is eight bytes, each run up to 2^32 - 1.
        case(
            "stts-large-run-counts",
            &[
                "mp4_demux:parse_u32_pairs:count:label",
                "mp4_demux:parse_u32_pairs:ensure_allocation:label",
            ],
            || {
                let stbl = Stbl {
                    stts: table(b"stts", 4096, 4096, &be(&[u32::MAX, 1])),
                    ..fixed_size_samples(4096)
                };
                file(vec![moov(vec![trak(1, stbl)], 0)])
            },
        ),
        case(
            "ctts-large-run-counts",
            &[
                "mp4_demux:parse_ctts:count:ctts",
                "mp4_demux:parse_ctts:ensure_allocation:ctts",
            ],
            || {
                let stbl = Stbl {
                    ctts: Some(table(b"ctts", 4096, 4096, &be(&[u32::MAX, 1]))),
                    ..fixed_size_samples(4096)
                };
                file(vec![moov(vec![trak(1, stbl)], 0)])
            },
        ),
        case(
            "stsc-large-samples-per-chunk",
            &[
                "mp4_demux:parse_u32_triples:count:stsc",
                "mp4_demux:parse_u32_triples:ensure_allocation:stsc",
            ],
            || {
                let stbl = Stbl {
                    stsc: table(b"stsc", 4096, 4096, &be(&[1, u32::MAX, 1])),
                    ..fixed_size_samples(4096)
                };
                file(vec![moov(vec![trak(1, stbl)], 0)])
            },
        ),
        // Many chunks of one sample each, in `co64` and `stco`.
        case(
            "co64-many-chunks",
            &[
                "mp4_demux:parse_offsets:count:chunk",
                "mp4_demux:parse_offsets:ensure_allocation:chunk offsets",
            ],
            || {
                let chunks = 1 << 20;
                let stbl = Stbl {
                    stsc: table(b"stsc", 1, 1, &be(&[1, 1, 1])),
                    offsets: table(b"co64", chunks, chunks as usize, &[0; 8]),
                    ..fixed_size_samples(chunks)
                };
                file(vec![moov(vec![trak(1, stbl)], 0)])
            },
        ),
        case(
            "stco-many-chunks-across-tracks",
            &["mp4_demux:parse_offsets:count:chunk"],
            || {
                let chunks = 1 << 16;
                let traks = (1..=MAX_TRACKS)
                    .map(|id| {
                        trak(
                            id,
                            Stbl {
                                stsc: table(b"stsc", 1, 1, &be(&[1, 1, 1])),
                                offsets: table(b"stco", chunks, chunks as usize, &[0; 4]),
                                ..fixed_size_samples(chunks)
                            },
                        )
                    })
                    .collect();
                file(vec![moov(traks, 0)])
            },
        ),
        // Explicit tables, which cost input bytes for every entry.
        case(
            "stsz-explicit-sizes",
            &["mp4_demux:parse_stsz:ensure_allocation:sample sizes"],
            || {
                let count = 1 << 20;
                let mut body = be(&[0, count]);
                body.resize(body.len() + count as usize * 4, 0);
                body.chunks_exact_mut(4)
                    .skip(2)
                    .for_each(|size| size[3] = 1);
                let stbl = Stbl {
                    sizes: full_box(b"stsz", 0, 0, &body),
                    ..fixed_size_samples(count)
                };
                file(vec![moov(vec![trak(1, stbl)], 0)])
            },
        ),
        // `stz2` with 4-bit sizes: two samples per input byte, the densest
        // sample table there is.
        case(
            "stz2-4-bit-sizes",
            &[
                "mp4_demux:parse_stz2:count:sample",
                "mp4_demux:parse_stz2:ensure_allocation:sample sizes",
            ],
            || {
                let count = MAX_SAMPLES;
                let mut body = vec![0, 0, 0, 4];
                body.extend_from_slice(&count.to_be_bytes());
                body.resize(body.len() + count as usize / 2, 0x11);
                let stbl = Stbl {
                    sizes: full_box(b"stz2", 0, 0, &body),
                    ..fixed_size_samples(count)
                };
                file(vec![moov(vec![trak(1, stbl)], 0)])
            },
        ),
        case(
            "stss-every-sample",
            &[
                "mp4_demux:parse_sync:count:sync sample",
                "mp4_demux:parse_sync:ensure_allocation:sync samples",
            ],
            || {
                let count = 1 << 20;
                let entries: Vec<u8> = (1..=count).flat_map(u32::to_be_bytes).collect();
                let mut body = count.to_be_bytes().to_vec();
                body.extend_from_slice(&entries);
                let stbl = Stbl {
                    stss: Some(full_box(b"stss", 0, 0, &body)),
                    ..fixed_size_samples(count)
                };
                file(vec![moov(vec![trak(1, stbl)], 0)])
            },
        ),
        case(
            "sdtp-every-sample",
            &["mp4_demux:parse_sdtp:ensure_allocation:sample dependencies"],
            || {
                let count = 1 << 22;
                let stbl = Stbl {
                    sdtp: Some(full_box(b"sdtp", 0, 0, &vec![0; count as usize])),
                    ..fixed_size_samples(count)
                };
                file(vec![moov(vec![trak(1, stbl)], 0)])
            },
        ),
        case(
            "elst-many-edits",
            &[
                "mp4_demux:parse_edts:count:edit",
                "mp4_demux:parse_edts:ensure_allocation:edit list",
            ],
            || {
                let count = 1 << 20;
                let stbl = Stbl {
                    elst: Some(table(b"elst", count, count as usize, &be(&[1, 0, 1 << 16]))),
                    ..fixed_size_samples(16)
                };
                file(vec![moov(vec![trak(1, stbl)], 0)])
            },
        ),
        // Every count at its limit with no entries after it: each parser
        // must fail on the missing payload before allocating for it.
        many(
            "counts-at-limit-with-empty-tables",
            &[
                "mp4_demux:parse_u32_pairs:count:label",
                "mp4_demux:parse_ctts:count:ctts",
                "mp4_demux:parse_u32_triples:count:stsc",
                "mp4_demux:parse_stsz:count:sample",
                "mp4_demux:parse_stz2:count:sample",
                "mp4_demux:parse_offsets:count:chunk",
                "mp4_demux:parse_sync:count:sync sample",
                "mp4_demux:parse_edts:count:edit",
                "mp4_demux:parse_stsd:count:sample description",
            ],
            || {
                let limit = MAX_SAMPLES;
                let mut inputs = Vec::new();
                let variants: Vec<Stbl> = vec![
                    Stbl {
                        stts: table(b"stts", limit, 0, &[]),
                        ..Stbl::default()
                    },
                    Stbl {
                        ctts: Some(table(b"ctts", limit, 0, &[])),
                        ..Stbl::default()
                    },
                    Stbl {
                        stsc: table(b"stsc", limit, 0, &[]),
                        ..Stbl::default()
                    },
                    Stbl {
                        sizes: full_box(b"stsz", 0, 0, &be(&[0, limit])),
                        ..Stbl::default()
                    },
                    Stbl {
                        sizes: full_box(b"stz2", 0, 0, &be(&[16, limit])),
                        ..Stbl::default()
                    },
                    Stbl {
                        offsets: table(b"stco", limit, 0, &[]),
                        ..Stbl::default()
                    },
                    Stbl {
                        offsets: table(b"co64", limit, 0, &[]),
                        ..Stbl::default()
                    },
                    Stbl {
                        stss: Some(table(b"stss", limit, 0, &[])),
                        ..Stbl::default()
                    },
                    Stbl {
                        elst: Some(table(b"elst", limit, 0, &[])),
                        ..Stbl::default()
                    },
                ];
                for stbl in variants {
                    let traks = (1..=MAX_TRACKS)
                        .map(|id| {
                            trak(
                                id,
                                Stbl {
                                    stts: stbl.stts.clone(),
                                    ctts: stbl.ctts.clone(),
                                    stsc: stbl.stsc.clone(),
                                    sizes: stbl.sizes.clone(),
                                    offsets: stbl.offsets.clone(),
                                    stss: stbl.stss.clone(),
                                    sdtp: None,
                                    elst: stbl.elst.clone(),
                                },
                            )
                        })
                        .collect();
                    inputs.push(file(vec![moov(traks, 0)]));
                }
                // An `stsd` claiming 2^32 - 1 entries.
                let mut traks = trak(1, Stbl::default());
                let at = traks
                    .windows(4)
                    .position(|window| window == b"stsd")
                    .expect("an stsd")
                    + 8;
                traks[at..at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
                inputs.push(file(vec![moov(vec![traks], 0)]));
                inputs
            },
        ),
        // Thousands of tiny boxes: the child-box lists and the `mdat` range
        // list grow by one entry per eight input bytes.
        case(
            "many-tiny-boxes",
            &[
                "mp4_demux:children:ensure_allocation:child boxes",
                "mp4_demux:open:ensure_allocation:media data ranges",
            ],
            || {
                let free: Vec<Vec<u8>> = (0..90_000).map(|_| boxed(b"free", [])).collect();
                let mut moov_children = vec![trak(1, Stbl::default())];
                moov_children.extend(free);
                let mut mvhd = vec![0; 16];
                mvhd[8..12].copy_from_slice(&1_000_u32.to_be_bytes());
                moov_children.insert(0, full_box(b"mvhd", 0, 0, &mvhd));
                let mut boxes = vec![container(b"moov", &moov_children)];
                boxes.extend((0..9_000).map(|_| boxed(b"mdat", [])));
                file(boxes)
            },
        ),
        case(
            "cover-art",
            &["mp4_demux:parse_udta_cover_art:ensure_allocation:cover art"],
            || {
                let mut image = vec![0xff, 0xd8, 0xff, 0xe0];
                image.resize(1 << 20, 0);
                let mut data = be(&[13, 0]);
                data.extend_from_slice(&image);
                let covr = container(b"covr", &[boxed(b"data", data)]);
                let ilst = container(b"ilst", &[covr]);
                let mut hdlr = vec![0; 8];
                hdlr[4..8].copy_from_slice(b"mdir");
                let meta = full_box(
                    b"meta",
                    0,
                    0,
                    &[full_box(b"hdlr", 0, 0, &hdlr), ilst].concat(),
                );
                let udta = container(b"udta", &[meta]);
                let mut mvhd = vec![0; 16];
                mvhd[8..12].copy_from_slice(&1_000_u32.to_be_bytes());
                let moov = container(
                    b"moov",
                    &[
                        full_box(b"mvhd", 0, 0, &mvhd),
                        trak(1, fixed_size_samples(16)),
                        udta,
                    ],
                );
                file(vec![moov])
            },
        ),
    ]
}
