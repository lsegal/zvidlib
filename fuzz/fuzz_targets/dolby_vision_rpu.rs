//! Every Dolby Vision RPU parser on arbitrary bytes. An RPU that parses must
//! write back to bytes that parse to the same RPU.

#![no_main]

use libfuzzer_sys::fuzz_target;
use zvidlib::dolby_vision::{Rpu, av1_temporal_unit_rpu, hevc_annex_b_rpu, hevc_sample_rpu};

fn check_round_trip(rpu: &Rpu) {
    let bytes = rpu.to_bytes().expect("a parsed RPU writes back");
    assert_eq!(&Rpu::parse(&bytes).expect("written RPU parses"), rpu);
    let nal = rpu
        .to_hevc_nal()
        .expect("a parsed RPU writes as a NAL unit");
    assert_eq!(
        &Rpu::from_hevc_nal(&nal).expect("written NAL unit parses"),
        rpu
    );
    let t35 = rpu.to_av1_t35().expect("a parsed RPU writes as T.35");
    assert_eq!(&Rpu::from_av1_t35(&t35).expect("written T.35 parses"), rpu);
}

fuzz_target!(|data: &[u8]| {
    // The CRC would stop almost every input at the check, so the body is
    // also given a CRC that matches.
    let mut fixed = data.to_vec();
    if fixed.len() > 4 {
        let body = fixed.len() - 4;
        let crc = crc32(&fixed[..body]);
        fixed[body..].copy_from_slice(&crc.to_be_bytes());
    }
    for input in [data, fixed.as_slice()] {
        if let Ok(rpu) = Rpu::parse(input) {
            check_round_trip(&rpu);
        }
    }
    for rpu in [
        Rpu::from_hevc_nal(data).ok(),
        Rpu::from_av1_t35(data).ok(),
        hevc_sample_rpu(data, 4).ok().flatten(),
        hevc_annex_b_rpu(data).ok().flatten(),
        av1_temporal_unit_rpu(data).ok().flatten(),
    ]
    .into_iter()
    .flatten()
    {
        check_round_trip(&rpu);
    }
});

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
