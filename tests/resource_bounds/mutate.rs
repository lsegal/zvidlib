//! The checked-in malformed corpus and the repository's media fixtures, run
//! through every container entry point as they are and after a fixed-seed
//! mutation pass of byte flips and length-field inflation.
//!
//! Every file in `tests/resource_bounds/corpus/` is a case input: add one
//! there whenever a mutation, a fuzzer or a report finds an input that
//! breaks a bound, so it stays fixed.

use crate::{Case, Meter, block_on};
use std::path::{Path, PathBuf};
use zvidlib::io::MemorySource;
use zvidlib::{
    DolbyVisionConfig, DolbyVisionDescriptor, Limits, Mp4Demuxer, Mp4DemuxerOptions, WebmCuedIndex,
    WebmDemuxer, WebmDemuxerOptions,
    container::{open_media, probe_container},
};

/// Mutations over the container fixtures, in total.
const ITERATIONS: usize = 10_000;
/// Cases the mutation pass is split into, so its failures name a shard and
/// the shards run in parallel.
const SHARDS: usize = 8;
const SEED: u64 = 0x5eed_0949;

/// A small, fixed-seed xorshift generator.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound.max(1) as u64) as usize
    }
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries
        .filter_map(|entry| Some(entry.ok()?.path()))
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            walk(&path, files);
        } else {
            files.push(path);
        }
    }
}

fn is_container(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| matches!(extension, "mp4" | "m4a" | "mov" | "mkv" | "webm"))
}

/// Every container fixture under `tests/fixtures` and the crates' own
/// `tests/fixtures`.
pub fn container_fixtures() -> Vec<PathBuf> {
    let mut files = Vec::new();
    walk(&root().join("tests/fixtures"), &mut files);
    let mut crates: Vec<PathBuf> = std::fs::read_dir(root().join("crates"))
        .expect("the crates directory")
        .filter_map(|entry| Some(entry.ok()?.path().join("tests/fixtures")))
        .collect();
    crates.sort();
    for dir in crates {
        walk(&dir, &mut files);
    }
    files.retain(|path| is_container(path));
    files
}

pub fn corpus() -> Vec<PathBuf> {
    let mut files = Vec::new();
    walk(&root().join("tests/resource_bounds/corpus"), &mut files);
    files.retain(|path| !path.extension().is_some_and(|extension| extension == "md"));
    files
}

fn name(path: &Path) -> String {
    path.strip_prefix(root())
        .unwrap_or(path)
        .display()
        .to_string()
}

/// Every container entry point on `bytes`, each measured on its own:
/// format detection, `open_media`, both demuxers directly, the cued WebM
/// index with every one of its spans, and the Dolby Vision configuration
/// record and MPEG-TS descriptor parsers, which have no container of their
/// own yet to reach them through.
pub fn every_entry_point(meter: &mut Meter, label: &str, bytes: &[u8]) {
    let len = bytes.len();
    let source = MemorySource::new(bytes.to_vec());
    meter.measure(&format!("{label}: probe_container"), len, || {
        block_on(probe_container(&source))
    });
    meter.measure(&format!("{label}: open_media"), len, || {
        block_on(open_media(&source, &Limits::default()))
    });
    meter.measure(&format!("{label}: Mp4Demuxer::open"), len, || {
        block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default()))
    });
    meter.measure(&format!("{label}: WebmDemuxer::open"), len, || {
        block_on(WebmDemuxer::open(&source, WebmDemuxerOptions::default()))
    });
    meter.measure(&format!("{label}: WebmCuedIndex"), len, || {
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
    meter.measure(&format!("{label}: DolbyVisionConfig::parse"), len, || {
        DolbyVisionConfig::parse(bytes)
    });
    meter.measure(
        &format!("{label}: DolbyVisionConfig::from_box"),
        len,
        || DolbyVisionConfig::from_box(bytes),
    );
    meter.measure(
        &format!("{label}: DolbyVisionDescriptor::parse"),
        len,
        || DolbyVisionDescriptor::parse(bytes),
    );
}

/// Offsets worth inflating: each MP4 box's size, and the words after its
/// header, where a full box keeps its version and flags and then its first
/// count.
fn length_fields(bytes: &[u8]) -> Vec<usize> {
    let mut fields = Vec::new();
    for at in 4..bytes.len().saturating_sub(4) {
        if bytes[at..at + 4]
            .iter()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
            && bytes[at].is_ascii_lowercase()
        {
            for offset in [-4_isize, 4, 8, 12, 16] {
                let field = at as isize + offset;
                if field >= 0 && field as usize + 4 <= bytes.len() {
                    fields.push(field as usize);
                }
            }
        }
    }
    fields
}

/// One mutation of `original`: a few byte flips, a 32-bit field set to a
/// value near a limit, or an EBML size made eight bytes long and huge.
pub fn mutate(rng: &mut Rng, original: &[u8], fields: &[usize]) -> Vec<u8> {
    let mut bytes = original.to_vec();
    if bytes.is_empty() {
        return bytes;
    }
    let values = [
        u32::MAX,
        0x7fff_ffff,
        10_000_000,
        9_999_999,
        0x0100_0000,
        0xffff,
        (original.len() as u32).wrapping_mul(2),
        original.len() as u32,
        0,
        1,
    ];
    let mutations = 1 + rng.below(3);
    for _ in 0..mutations {
        match rng.below(4) {
            0 | 1 => {
                for _ in 0..1 + rng.below(4) {
                    let at = rng.below(bytes.len());
                    bytes[at] ^= 1 << rng.below(8);
                }
            }
            2 if !fields.is_empty() => {
                let at = fields[rng.below(fields.len())];
                let value = values[rng.below(values.len())];
                bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
            }
            _ => {
                // An EBML size: a one-byte length marker and seven bytes.
                let at = rng.below(bytes.len().saturating_sub(8).max(1));
                if at + 8 <= bytes.len() {
                    let value = values[rng.below(values.len())];
                    bytes[at] = 0x01;
                    bytes[at + 1..at + 8].copy_from_slice(&u64::from(value).to_be_bytes()[1..]);
                }
            }
        }
    }
    bytes
}

pub fn cases() -> Vec<Case> {
    let mut cases = vec![
        Case::new("corpus/as-is", &[], |meter| {
            for path in corpus() {
                let bytes = std::fs::read(&path).expect("a corpus file");
                every_entry_point(meter, &name(&path), &bytes);
            }
        }),
        Case::new("fixtures/as-is", &[], |meter| {
            let mut files = container_fixtures();
            walk(&root().join("examples/media"), &mut files);
            files.retain(|path| is_container(path));
            for path in files {
                let bytes = std::fs::read(&path).expect("a fixture");
                every_entry_point(meter, &name(&path), &bytes);
            }
        }),
    ];
    for shard in 0..SHARDS {
        cases.push(Case::new(
            format!("fixtures/mutated-{shard}"),
            &[],
            move |meter| {
                let mut inputs: Vec<(String, Vec<u8>)> = container_fixtures()
                    .into_iter()
                    .chain(corpus())
                    .map(|path| (name(&path), std::fs::read(&path).expect("an input")))
                    .collect();
                inputs.retain(|(_, bytes)| !bytes.is_empty());
                let fields: Vec<Vec<usize>> = inputs
                    .iter()
                    .map(|(_, bytes)| length_fields(bytes))
                    .collect();
                let mut rng = Rng::new(SEED ^ ((shard as u64 + 1) << 32));
                let per_shard = ITERATIONS / SHARDS;
                for iteration in 0..per_shard {
                    let pick = rng.below(inputs.len());
                    let (name, original) = &inputs[pick];
                    let mutant = mutate(&mut rng, original, &fields[pick]);
                    crate::alloc::set_iteration(iteration);
                    every_entry_point(
                        meter,
                        &format!("{name} mutation {iteration} (shard {shard}, seed {SEED:#x})"),
                        &mutant,
                    );
                }
            },
        ));
    }
    cases
}
