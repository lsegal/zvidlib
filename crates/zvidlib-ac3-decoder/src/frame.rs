//! Decoding one AC-3 sync frame's six audio blocks (A/52 sections 5.4.3
//! and 7) into PCM.

use crate::bits::BitReader;
use crate::block::{BlockState, FrameSyntax, MAX_BLOCKS, codec, decode_block};
use crate::dither::Dither;
use crate::header::{Ac3FrameHeader, check_crc, read_frame_header};
use crate::tables::CHANNEL_MAP;
use crate::transform::ChannelTransform;
use crate::Result;

/// The samples one audio block decodes to per channel.
pub(crate) const BLOCK_SAMPLES: usize = 256;
/// Five full-bandwidth channels and the LFE channel.
pub(crate) const OUTPUT_CHANNELS: usize = 6;

/// Decoder state that carries from one frame to the next: the transform
/// overlap.
pub(crate) struct DecoderState {
    pub(crate) transforms: Vec<ChannelTransform>,
}

impl DecoderState {
    pub(crate) fn new() -> Self {
        Self {
            transforms: vec![ChannelTransform::new(); OUTPUT_CHANNELS],
        }
    }

    pub(crate) fn reset(&mut self) {
        for transform in &mut self.transforms {
            transform.reset();
        }
    }
}

/// Decodes one complete sync frame into `1536 * channels` interleaved
/// samples in [`CHANNEL_MAP`] order.
pub(crate) fn decode_frame(
    state: &mut DecoderState,
    frame: &[u8],
) -> Result<(Ac3FrameHeader, Vec<f32>)> {
    // Seeded from the rest of the packet, as FFmpeg seeds it.
    let mut dither = Dither::from_frame(frame);
    let mut bits = BitReader::new(frame);
    let parsed = read_frame_header(frame, &mut bits)?;
    let header = parsed.header;
    if frame.len() < header.frame_bytes {
        return Err(codec("AC-3 packet is shorter than its sync frame"));
    }
    let frame = &frame[..header.frame_bytes];
    check_crc(frame)?;

    let syntax = FrameSyntax::ac3();
    let mut block = BlockState::new(header.acmod, header.lfe, parsed.fscod, &syntax);

    let channels = usize::from(header.channels);
    let map = CHANNEL_MAP[usize::from(header.acmod)][usize::from(header.lfe)];
    let mut output = vec![0.0_f32; MAX_BLOCKS * BLOCK_SAMPLES * channels];
    let mut pcm = [0.0_f32; BLOCK_SAMPLES];
    for index in 0..MAX_BLOCKS {
        decode_block(&mut block, &syntax, &mut dither, &mut bits, index)?;
        for (out_channel, &decoded) in map.iter().enumerate() {
            let channel = decoded + 1;
            state.transforms[decoded].block(
                &block.coefficients[channel],
                block.short_block[channel],
                &mut pcm,
            );
            let base = index * BLOCK_SAMPLES * channels + out_channel;
            for (i, &sample) in pcm.iter().enumerate() {
                output[base + i * channels] = sample;
            }
        }
    }
    Ok((header, output))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a stream's audio blocks signal, read block by block.
    #[derive(Default)]
    struct BlockSummary {
        blocks: usize,
        /// Blocks with `blksw` set on at least one channel.
        short_blocks: usize,
        /// Blocks in which the two dual-mono programs' gains differ.
        distinct_program_gains: usize,
    }

    fn summarize(mut stream: &[u8]) -> BlockSummary {
        let mut summary = BlockSummary::default();
        while !stream.is_empty() {
            let mut bits = BitReader::new(stream);
            let parsed = read_frame_header(stream, &mut bits).expect("frame header");
            let frame = &stream[..parsed.header.frame_bytes];
            let mut dither = Dither::from_frame(frame);
            let syntax = FrameSyntax::ac3();
            let header = parsed.header;
            let mut block = BlockState::new(header.acmod, header.lfe, parsed.fscod, &syntax);
            for index in 0..MAX_BLOCKS {
                decode_block(&mut block, &syntax, &mut dither, &mut bits, index).expect("block");
                summary.blocks += 1;
                summary.short_blocks += usize::from(block.short_block.contains(&true));
                summary.distinct_program_gains +=
                    usize::from(block.dynamic_range[0] != block.dynamic_range[1]);
            }
            stream = &stream[parsed.header.frame_bytes..];
        }
        summary
    }

    /// The block-switching fixture switches some blocks, not all, to the
    /// 256-point transform, so it covers the short transform, the overlap
    /// into and out of short blocks, and long blocks between them.
    #[test]
    fn blksw_fixture_mixes_short_and_long_blocks() {
        let summary = summarize(include_bytes!("../tests/fixtures/ac3_stereo_blksw_48k.ac3"));
        assert!(summary.short_blocks > 0, "no block sets blksw");
        assert!(
            summary.short_blocks < summary.blocks,
            "every block sets blksw"
        );
    }

    /// The dual-mono fixture's second program carries its own `dynrng2`
    /// gains, which differ from the first program's.
    #[test]
    fn dual_mono_fixture_carries_its_own_second_program_gains() {
        let stream = include_bytes!("../tests/fixtures/ac3_dual_mono_44k.ac3");
        let header = crate::parse_ac3_frame_header(stream).expect("header");
        assert_eq!(header.acmod, 0);
        let summary = summarize(stream);
        assert!(
            summary.distinct_program_gains > 0,
            "dynrng2 always equals dynrng"
        );
    }
}
