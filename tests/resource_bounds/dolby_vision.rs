//! The Dolby Vision RPU entry points (#977): every RPU the Dolby Vision
//! fixtures carry, run through each parser as it is, after a fixed-seed
//! mutation pass, and as generated inputs that claim the most extension
//! blocks and the longest blocks their bits can code.

use crate::mutate::Rng;
use crate::{Case, Meter, block_on};
use zvidlib::dolby_vision::{Rpu, av1_temporal_unit_rpu, hevc_annex_b_rpu, hevc_sample_rpu};
use zvidlib::io::MemorySource;
use zvidlib::{Mp4Demuxer, Mp4DemuxerOptions};

const ITERATIONS: usize = 4_000;
const SEED: u64 = 0x5eed_0977;

const FIXTURES: [&str; 2] = [
    "tests/fixtures/dolby_vision/dv_p81_hevc.mp4",
    "tests/fixtures/dolby_vision/dv_p10_av1.mp4",
];

/// Each fixture's video samples.
fn samples(path: &str) -> Vec<Vec<u8>> {
    let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
        .expect("a Dolby Vision fixture");
    let demuxer = block_on(Mp4Demuxer::open(
        &MemorySource::new(bytes.clone()),
        Mp4DemuxerOptions::default(),
    ))
    .expect("the fixture opens");
    demuxer.tracks[0]
        .samples
        .iter()
        .map(|s| bytes[s.offset as usize..s.offset as usize + s.size as usize].to_vec())
        .collect()
}

/// Every RPU parser on `bytes`, each measured on its own.
fn every_entry_point(meter: &mut Meter, label: &str, bytes: &[u8]) {
    let len = bytes.len();
    meter.measure(&format!("{label}: Rpu::parse"), len, || Rpu::parse(bytes));
    meter.measure(&format!("{label}: Rpu::from_hevc_nal"), len, || {
        Rpu::from_hevc_nal(bytes)
    });
    meter.measure(&format!("{label}: Rpu::from_av1_t35"), len, || {
        Rpu::from_av1_t35(bytes)
    });
    meter.measure(&format!("{label}: hevc_sample_rpu"), len, || {
        hevc_sample_rpu(bytes, 4)
    });
    meter.measure(&format!("{label}: hevc_annex_b_rpu"), len, || {
        hevc_annex_b_rpu(bytes)
    });
    meter.measure(&format!("{label}: av1_temporal_unit_rpu"), len, || {
        av1_temporal_unit_rpu(bytes)
    });
    // A parsed RPU writes back within the same bound.
    if let Ok(rpu) = Rpu::parse(bytes) {
        meter.measure(&format!("{label}: Rpu::to_bytes"), len, || rpu.to_bytes());
    }
}

/// One mutation: a few bit flips, or a run of zero bytes, which makes the
/// next Exp-Golomb code as long as the reader allows.
fn mutate(rng: &mut Rng, original: &[u8]) -> Vec<u8> {
    let mut bytes = original.to_vec();
    if bytes.is_empty() {
        return bytes;
    }
    for _ in 0..1 + rng.below(3) {
        if rng.below(3) == 0 {
            let at = rng.below(bytes.len());
            let end = (at + 1 + rng.below(5)).min(bytes.len());
            bytes[at..end].fill(0);
        } else {
            let at = rng.below(bytes.len());
            bytes[at] ^= 1 << rng.below(8);
        }
    }
    bytes
}

/// An RPU header with no mapping data (`use_prev_vdr_rpu_flag`) and the
/// display-management payload up to its extension blocks, then `blocks`
/// as given, then a CRC that matches. Its bits are written one by one.
fn amplifying_rpu(blocks: impl FnOnce(&mut Vec<bool>)) -> Vec<u8> {
    let mut bits = Vec::new();
    let u = |bits: &mut Vec<bool>, n: u32, v: u64| {
        for i in (0..n).rev() {
            bits.push(i < 64 && (v >> i) & 1 == 1);
        }
    };
    u(&mut bits, 6, 2); // rpu_type
    u(&mut bits, 11, 18); // rpu_format
    u(&mut bits, 8, 0x10); // vdr_rpu_profile 1, level 0
    u(&mut bits, 1, 0); // no sequence info
    u(&mut bits, 1, 1); // vdr_dm_metadata_present_flag
    u(&mut bits, 1, 1); // use_prev_vdr_rpu_flag
    u(&mut bits, 1, 1); // prev_vdr_rpu_id 0
    u(&mut bits, 3, 0b111); // DM ids and scene refresh: 0, 0, 0
    u(&mut bits, 9 * 16 + 3 * 32 + 9 * 16 + 16 * 3 + 32, 0);
    u(&mut bits, 5 + 2 + 2 + 2 + 12 + 12 + 10, 0);
    blocks(&mut bits);
    while bits.len() % 8 != 0 {
        bits.push(false);
    }
    let mut bytes: Vec<u8> = bits
        .chunks(8)
        .map(|byte| {
            byte.iter()
                .fold(0u8, |acc, bit| (acc << 1) | u8::from(*bit))
        })
        .collect();
    let crc = crc32(&bytes);
    bytes.extend_from_slice(&crc.to_be_bytes());
    bytes
}

fn push_ue(bits: &mut Vec<bool>, value: u64) {
    let code = value + 1;
    let len = 64 - code.leading_zeros();
    bits.extend(std::iter::repeat_n(false, len as usize - 1));
    for i in (0..len).rev() {
        bits.push((code >> i) & 1 == 1);
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn amplification(meter: &mut Meter) {
    // The largest block count a 32-bit Exp-Golomb code holds, followed by
    // as many zero-length blocks as a megabyte has room for.
    let many = amplifying_rpu(|bits| {
        push_ue(bits, u64::from(u32::MAX) - 1);
        while bits.len() % 8 != 0 {
            bits.push(false);
        }
        for _ in 0..(1 << 20) {
            push_ue(bits, 0);
            bits.extend(std::iter::repeat_n(false, 8));
        }
    });
    every_entry_point(meter, "generated: most extension blocks", &many);
    // One block claiming the longest payload an Exp-Golomb code holds.
    let long = amplifying_rpu(|bits| {
        push_ue(bits, 1);
        while bits.len() % 8 != 0 {
            bits.push(false);
        }
        push_ue(bits, u64::from(u32::MAX) - 1);
        bits.extend(std::iter::repeat_n(true, 8));
        bits.extend(std::iter::repeat_n(false, 64));
    });
    every_entry_point(meter, "generated: longest extension block", &long);
}

pub fn cases() -> Vec<Case> {
    vec![
        Case::new("dolby-vision/fixtures", &[], |meter| {
            for path in FIXTURES {
                for (index, sample) in samples(path).iter().enumerate() {
                    every_entry_point(meter, &format!("{path} sample {index}"), sample);
                }
            }
        }),
        Case::new("dolby-vision/mutated", &[], |meter| {
            let samples: Vec<Vec<u8>> = FIXTURES.iter().flat_map(|path| samples(path)).collect();
            // The bare RPUs too, whose mutants get a matching CRC so they
            // reach the parser's body instead of failing the check.
            let rpus: Vec<Vec<u8>> = samples
                .iter()
                .filter_map(|sample| {
                    let rpu = hevc_sample_rpu(sample, 4)
                        .ok()
                        .flatten()
                        .or_else(|| av1_temporal_unit_rpu(sample).ok().flatten())?;
                    rpu.to_bytes().ok()
                })
                .collect();
            assert!(!rpus.is_empty(), "the fixtures carry RPUs");
            let inputs: Vec<(bool, Vec<u8>)> = samples
                .into_iter()
                .map(|sample| (false, sample))
                .chain(rpus.into_iter().map(|rpu| (true, rpu)))
                .collect();
            let mut rng = Rng::new(SEED);
            for iteration in 0..ITERATIONS {
                let pick = rng.below(inputs.len());
                let (bare, original) = &inputs[pick];
                let mut mutant = mutate(&mut rng, original);
                if *bare && mutant.len() > 4 {
                    let body = mutant.len() - 4;
                    let crc = crc32(&mutant[..body]);
                    mutant[body..].copy_from_slice(&crc.to_be_bytes());
                }
                crate::alloc::set_iteration(iteration);
                every_entry_point(
                    meter,
                    &format!("sample {pick} mutation {iteration} (seed {SEED:#x})"),
                    &mutant,
                );
            }
        }),
        Case::new("dolby-vision/generated", &[], amplification),
    ]
}
