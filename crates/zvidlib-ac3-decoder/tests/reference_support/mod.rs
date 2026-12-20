//! Comparison against FFmpeg's reference windows, shared by the AC-3 and
//! E-AC-3 reference tests.

/// Frames in each reference window.
pub const WINDOW: usize = 512;

/// The signal-to-noise ratio, in dB, every window must reach against FFmpeg's
/// decode. The decoders agree to about 135 dB, float rounding; a decode that
/// gets any coefficient wrong falls far below this.
pub const MIN_SNR_DB: f64 = 110.0;

pub struct Fixture {
    pub name: &'static str,
    pub bytes: &'static [u8],
    pub sample_rate: u32,
    pub channels: u16,
}

fn window_starts(length: usize) -> [usize; 3] {
    [0, length / 2 + 333, length - WINDOW]
}

/// The three FFmpeg windows recorded in `reference` for `fixtures[index]`.
fn reference_windows(reference: &[u8], fixtures: &[Fixture], index: usize) -> Vec<Vec<f32>> {
    let samples: Vec<f32> = reference
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("four bytes")))
        .collect();
    let mut offset = 0;
    let mut windows = Vec::new();
    for (position, fixture) in fixtures.iter().enumerate() {
        let len = WINDOW * usize::from(fixture.channels);
        for _ in 0..3 {
            if position == index {
                windows.push(samples[offset..offset + len].to_vec());
            }
            offset += len;
        }
    }
    assert_eq!(offset, samples.len(), "reference size");
    windows
}

fn snr_db(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut signal = 0.0_f64;
    let mut noise = 0.0_f64;
    for (&a, &e) in actual.iter().zip(expected) {
        signal += f64::from(e) * f64::from(e);
        noise += (f64::from(a) - f64::from(e)).powi(2);
    }
    assert!(signal > 0.0, "reference window is silent");
    10.0 * (signal / noise.max(1e-30)).log10()
}

/// Asserts that `pcm`, the whole decode of `fixtures[index]`, reaches
/// [`MIN_SNR_DB`] in each of the windows `reference` records for it.
pub fn assert_matches_reference(reference: &[u8], fixtures: &[Fixture], index: usize, pcm: &[f32]) {
    let fixture = &fixtures[index];
    let channels = usize::from(fixture.channels);
    let length = pcm.len() / channels;
    for (start, expected) in window_starts(length)
        .into_iter()
        .zip(reference_windows(reference, fixtures, index))
    {
        let actual = &pcm[start * channels..(start + WINDOW) * channels];
        let snr = snr_db(actual, &expected);
        assert!(
            snr >= MIN_SNR_DB,
            "{} window at {start}: {snr:.1} dB against FFmpeg",
            fixture.name
        );
    }
}
