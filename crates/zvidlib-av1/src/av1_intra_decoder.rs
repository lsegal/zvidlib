//! Dependency-free reconstruction of bounded AV1 Main-profile intra frames.
//! The implemented syntax is the standards-compliant reduced-still, 8-bit
//! monochrome, single-tile subset used by zvidlib's native AV1 encoder.
//! Every other syntax branch is rejected explicitly.
//!
//! Two quantization profiles are supported, selected by `base_q_idx` (spec
//! §5.9.12 `quantization_params`):
//!
//! - `base_q_idx == 0` (`CodedLossless`): every 4x4 block is reconstructed
//!   with the normative inverse Walsh-Hadamard transform
//!   ([`crate::inverse_wht_4x4`]). Lossless streams never signal
//!   `loop_filter_params` (spec §5.9.11: `CodedLossless` forces every loop
//!   filter level to 0), so deblocking is unreachable on this path, matching
//!   the spec.
//! - `base_q_idx != 0` (non-lossless): each coding block signals its own
//!   `tx_size` through spec §5.11.16 `read_tx_size` over the square
//!   transforms this crate's kernels implement (`TX_4X4` through
//!   `TX_64X64`), under either `TX_MODE_LARGEST` or `TX_MODE_SELECT` as
//!   the frame header's `tx_mode_select` bit selects, and its `tx_type`
//!   through the full spec §5.11.47 `get_tx_set` / §5.11.48 `read_tx_type`
//!   derivation (`TX_SET_INTRA_1` or `TX_SET_INTRA_2` as `reduced_tx_set`
//!   and the transform size select; `TX_32X32` and above are
//!   `TX_SET_DCTONLY` and signal no `tx_type` at all), including the
//!   half-identity `V_DCT`/`H_DCT` types `TX_SET_INTRA_1` also contains.
//!   Coefficients are
//!   dequantized per spec §7.12 (`get_dc_quant`/`get_ac_quant`) and inverse
//!   transformed ([`crate::av1_intra::inverse_transform`]). `loop_filter_params`
//!   is parsed and the chosen per-block transform sizes are recorded into a
//!   [`crate::av1_filters::TxSizeGrid`] so [`crate::av1_filters::deblock_frame`]
//!   can select the correct filter length at each edge (spec §7.14.5).
//!   [`decode_av1_lossless_intra_with_tx_sizes`] exposes both the
//!   deblocked frame and the grid that produced it.

use crate::av1_cdf as cdf;
use crate::av1_filters::{FilterFrame, FilterPlane, LoopFilterParams, TxSizeGrid, deblock_frame};
// The tests below reach these through `use super::*`.
#[cfg(test)]
use crate::av1_intra::{Av1IntraMode, Av1TxType, get_ac_quant, get_dc_quant, inverse_transform};
#[cfg(test)]
use crate::av1_luma_tile::CoeffBlock;
use crate::av1_luma_tile::{
    HeaderBits, LumaTile, LumaTileParams, SuperblockDecoder, TxPrediction, read_intra_y_mode,
    require_bit, tile_log2,
};
use crate::{
    Av1FrameType, Av1IntraFrame, Av1Obu, Av1ObuType, Av1Parser, Av1SyntaxSupport, ColorRange,
    Error, ErrorKind, Limits, Result, VideoDimensions, VideoFrame,
};

/// Decodes one low-overhead AV1 temporal unit into validated YUV planes.
/// Equivalent to [`decode_av1_lossless_intra_with_tx_sizes`] for callers
/// that do not need the per-block transform-size metadata.
pub fn decode_av1_lossless_intra(bytes: &[u8], limits: &Limits) -> Result<VideoFrame> {
    decode_av1_lossless_intra_with_tx_sizes(bytes, limits).map(|(frame, _)| frame)
}

/// Decodes one low-overhead AV1 temporal unit into validated YUV planes,
/// also returning the [`TxSizeGrid`] recording the transform size chosen
/// for every 4x4 luma unit. For `base_q_idx == 0` (lossless) streams every
/// unit is `TX_4X4` (lossless AV1 streams never signal `loop_filter_params`,
/// per spec §5.9.11, so the frame is returned unfiltered). For
/// `base_q_idx != 0` streams, the grid reflects the real per-block
/// `read_tx_size` choice and the frame has already been passed through
/// [`deblock_frame`] using the parsed `loop_filter_params`.
pub fn decode_av1_lossless_intra_with_tx_sizes(
    bytes: &[u8],
    limits: &Limits,
) -> Result<(VideoFrame, TxSizeGrid)> {
    if limits.max_av1_blocks_per_frame == 0 {
        return Err(resource("AV1 reconstruction block limit must be nonzero"));
    }
    let mut parser = Av1Parser::new(*limits)?;
    let obus = parser.parse_low_overhead(bytes)?;
    let sequence_count = obus
        .iter()
        .filter(|obu| matches!(obu, Av1Obu::SequenceHeader { .. }))
        .count();
    let frame_count = obus
        .iter()
        .filter(|obu| matches!(obu, Av1Obu::Frame { .. }))
        .count();
    if sequence_count != 1 || frame_count != 1 {
        return Err(malformed_error(
            "AV1 intra unit must contain exactly one sequence header and one frame OBU",
        ));
    }
    for obu in &obus {
        match obu {
            Av1Obu::SequenceHeader { .. }
            | Av1Obu::Frame { .. }
            | Av1Obu::TemporalDelimiter { .. }
            | Av1Obu::Metadata { .. } => {}
            Av1Obu::Skipped { header, .. } if header.obu_type == Av1ObuType::Padding => {}
            _ => {
                return Err(unsupported(
                    "AV1 intra unit contains an unsupported OBU type",
                ));
            }
        }
    }
    let sequence = obus
        .iter()
        .find_map(|obu| match obu {
            Av1Obu::SequenceHeader { sequence, .. } => Some(sequence),
            _ => None,
        })
        .ok_or_else(|| malformed_error("AV1 intra unit has no sequence header"))?;
    if sequence.support != Av1SyntaxSupport::MainProfile
        || sequence.color_config.bit_depth != 8
        || !sequence.color_config.monochrome
        || !sequence.reduced_still_picture_header
    {
        return Err(unsupported(
            "AV1 intra decoder supports reduced-still Main-profile 8-bit monochrome streams",
        ));
    }
    if sequence.enable_superres
        || sequence.enable_cdef
        || sequence.enable_restoration
        || sequence.film_grain_params_present
    {
        return Err(unsupported(
            "AV1 intra decoder does not support super-resolution, filters, restoration, or film grain",
        ));
    }
    let (frame, payload) = obus
        .iter()
        .find_map(|obu| match obu {
            Av1Obu::Frame { frame, payload, .. } => Some((frame, payload.as_slice())),
            _ => None,
        })
        .ok_or_else(|| malformed_error("AV1 intra unit has no frame OBU"))?;
    if frame.frame_type != Av1FrameType::Key || !frame.show_frame || !frame.disable_cdf_update {
        return Err(unsupported(
            "AV1 intra decoder requires a shown key frame with static CDFs",
        ));
    }
    let dimensions =
        VideoDimensions::new(sequence.max_frame_width, sequence.max_frame_height, limits)?;
    let width = usize::try_from(dimensions.width)
        .map_err(|_| resource("AV1 frame width is not representable"))?;
    let height = usize::try_from(dimensions.height)
        .map_err(|_| resource("AV1 frame height is not representable"))?;
    let mi_cols = 2usize
        .checked_mul(width.saturating_add(7) >> 3)
        .ok_or_else(|| resource("AV1 MI column count overflows"))?;
    let mi_rows = 2usize
        .checked_mul(height.saturating_add(7) >> 3)
        .ok_or_else(|| resource("AV1 MI row count overflows"))?;
    let header = parse_supported_frame_header(payload, mi_cols, mi_rows)?;
    let tile = payload
        .get(header.tile_offset..)
        .ok_or_else(|| malformed_error("AV1 tile data is truncated"))?;
    let mut decoder = LosslessTileDecoder::new(
        tile,
        width,
        height,
        mi_cols,
        mi_rows,
        header.base_q_idx,
        header.tx_mode_select,
        header.reduced_tx_set,
        limits,
    )?;
    let luma = decoder.decode()?;
    let tx_sizes = decoder.luma.tx_sizes;
    let range = if sequence.color_config.color_range {
        ColorRange::Full
    } else {
        ColorRange::Limited
    };
    let mut video_frame =
        Av1IntraFrame::from_luma(dimensions, luma, range, limits)?.into_video_frame(limits)?;
    if header.base_q_idx != 0 {
        let mut filter_frame = FilterFrame::new_monochrome(FilterPlane::from_samples(
            width,
            height,
            video_frame.planes[0].data.clone(),
            limits,
        )?);
        deblock_frame(&mut filter_frame, &header.loop_filter, Some(&tx_sizes))?;
        video_frame.planes[0].data = filter_frame.y.data;
    }
    Ok((video_frame, tx_sizes))
}

/// The subset of `uncompressed_header()` this decoder parses, plus the tile
/// data's byte offset.
struct SupportedFrameHeader {
    base_q_idx: u8,
    loop_filter: LoopFilterParams,
    /// `tx_mode == TX_MODE_SELECT` (spec §5.9.20 `read_tx_mode`); `false`
    /// is `TX_MODE_LARGEST`, and lossless frames force `TX_MODE_ONLY_4X4`
    /// with no bit read.
    tx_mode_select: bool,
    /// `reduced_tx_set` (spec §5.9.2), the frame-level input to
    /// [`cdf::get_tx_set`].
    reduced_tx_set: bool,
    tile_offset: usize,
}

fn parse_supported_frame_header(
    payload: &[u8],
    mi_cols: usize,
    mi_rows: usize,
) -> Result<SupportedFrameHeader> {
    let mut bits = HeaderBits::new(payload);
    require_bit(&mut bits, true, "disable_cdf_update")?;
    require_bit(&mut bits, false, "allow_screen_content_tools")?;
    require_bit(&mut bits, false, "render_and_frame_size_different")?;
    require_bit(&mut bits, true, "uniform_tile_spacing_flag")?;
    let sb_cols = mi_cols.saturating_add(15) >> 4;
    let sb_rows = mi_rows.saturating_add(15) >> 4;
    if tile_log2(1, sb_cols.min(64)) > 0 {
        require_bit(&mut bits, false, "increment_tile_cols_log2")?;
    }
    if tile_log2(1, sb_rows.min(64)) > 0 {
        require_bit(&mut bits, false, "increment_tile_rows_log2")?;
    }
    // quantization_params() (spec §5.9.12): base_q_idx selects between the
    // lossless (WHT) and non-lossless (dequantized DCT/IDTX) reconstruction
    // paths below. delta_q_y_dc/using_qmatrix are only ever signaled by this
    // decoder's encoder as 0 (no per-block delta-Q or quantizer-matrix
    // support), regardless of losslessness, so they stay required-false.
    let base_q_idx = u8::try_from(bits.read(8, "base_q_idx")?).expect("8 bits fit u8");
    let lossless = base_q_idx == 0;
    require_bit(&mut bits, false, "delta_q_y_dc")?;
    require_bit(&mut bits, false, "using_qmatrix")?;
    // segmentation_params()
    require_bit(&mut bits, false, "segmentation_enabled")?;
    // delta_q_params() (spec §5.9.17): `delta_q_present` is read for *every*
    // frame with `base_q_idx > 0`, whatever segmentation signaled - it is
    // gated on the quantizer alone. Missing it left every non-lossless frame
    // header one bit short from this point on, which an independent decoder
    // (ffmpeg 7.1's dav1d) rejects while parsing the header rather than
    // silently mis-decoding. This decoder never signals per-block delta-Q, so
    // the bit is required to be 0, and delta_lf_params() (§5.9.18) is then
    // absent entirely because it is gated on `delta_q_present`.
    if base_q_idx > 0 {
        require_bit(&mut bits, false, "delta_q_present")?;
    }
    // loop_filter_params() (spec §5.9.11): `CodedLossless` (base_q_idx == 0
    // with every delta-Q field 0, which is exactly this decoder's lossless
    // path) forces every filter level to 0 with no bits read at all. The
    // non-lossless path parses a minimal but real subset: two luma levels
    // (vertical/horizontal), and when they're not both zero, the two chroma
    // levels, a 3-bit sharpness, and (deliberately out of scope for this
    // bounded decoder, see the module docs) no per-reference delta syntax —
    // `loop_filter_delta_enabled` is required to be 0.
    let loop_filter = if lossless {
        LoopFilterParams::DISABLED
    } else {
        let y_vertical_level =
            u8::try_from(bits.read(6, "loop_filter_level[0]")?).expect("6 bits fit u8");
        let y_horizontal_level =
            u8::try_from(bits.read(6, "loop_filter_level[1]")?).expect("6 bits fit u8");
        let (u_level, v_level) = if y_vertical_level != 0 || y_horizontal_level != 0 {
            let u_level =
                u8::try_from(bits.read(6, "loop_filter_level[2]")?).expect("6 bits fit u8");
            let v_level =
                u8::try_from(bits.read(6, "loop_filter_level[3]")?).expect("6 bits fit u8");
            (u_level, v_level)
        } else {
            (0, 0)
        };
        let sharpness =
            u8::try_from(bits.read(3, "loop_filter_sharpness")?).expect("3 bits fit u8");
        require_bit(&mut bits, false, "loop_filter_delta_enabled")?;
        LoopFilterParams {
            y_vertical_level,
            y_horizontal_level,
            u_level,
            v_level,
            sharpness,
        }
    };
    // cdef_params(), lr_params(): skipped because the sequence header is
    // required to have enable_cdef == 0 and enable_restoration == 0.
    // read_tx_mode() (spec §5.9.20): CodedLossless forces TX_MODE_ONLY_4X4
    // with no bit read at all; otherwise a single `tx_mode_select` bit
    // chooses between TX_MODE_LARGEST (one transform per coding block,
    // sized Max_Tx_Size_Rect[MiSize]) and TX_MODE_SELECT (a per-block
    // `tx_depth` symbol, read by `LosslessTileDecoder::read_tx_size`).
    let tx_mode_select = if lossless {
        false
    } else {
        bits.read(1, "tx_mode_select")? != 0
    };
    // reduced_tx_set (spec §5.9.2): selects between the full `get_tx_set`
    // derivation and its reduced form; both are decoded here.
    let reduced_tx_set = bits.read(1, "reduced_tx_set")? != 0;
    while bits.position() & 7 != 0 {
        require_bit(&mut bits, false, "frame header byte alignment")?;
    }
    Ok(SupportedFrameHeader {
        base_q_idx,
        loop_filter,
        tx_mode_select,
        reduced_tx_set,
        tile_offset: bits.position() / 8,
    })
}

struct LosslessTileDecoder<'a> {
    luma: LumaTile<'a>,
}

impl<'a> LosslessTileDecoder<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tile: &'a [u8],
        width: usize,
        height: usize,
        mi_cols: usize,
        mi_rows: usize,
        base_q_idx: u8,
        tx_mode_select: bool,
        reduced_tx_set: bool,
        limits: &Limits,
    ) -> Result<Self> {
        let params = LumaTileParams {
            width,
            height,
            mi_cols,
            mi_rows,
            base_q_idx,
            tx_mode_select,
            reduced_tx_set,
            decoder: "intra",
        };
        Ok(Self {
            luma: LumaTile::new(tile, params, limits)?,
        })
    }

    fn decode(&mut self) -> Result<Vec<u8>> {
        self.decode_superblocks()
    }

    /// Decodes one transform block's coefficient levels (spec §5.11.39),
    /// reading its `tx_type` for an intra `tx_type_mode`.
    #[cfg(test)]
    fn decode_coefficient_levels(
        &mut self,
        x4: usize,
        y4: usize,
        block_width: usize,
        size: usize,
        scan: &[usize],
        tx_type_mode: Option<Av1IntraMode>,
    ) -> Result<(Vec<i32>, bool, Option<Av1TxType>)> {
        let block = CoeffBlock {
            x4,
            y4,
            block_width,
            size,
        };
        self.luma
            .decode_coefficient_levels(block, scan, tx_type_mode.map(TxPrediction::Intra))
    }
}

impl<'a> SuperblockDecoder<'a> for LosslessTileDecoder<'a> {
    fn tile_mut(&mut self) -> &mut LumaTile<'a> {
        &mut self.luma
    }

    /// An unskipped intra coding block: `skip`, `y_mode`, `tx_size`, then
    /// its transform blocks. Every block this decoder reconstructs is intra,
    /// so the `tx_depth` context it leaves is its transform extent.
    fn decode_block(&mut self, row: usize, column: usize, block_width: usize) -> Result<()> {
        let tile = &mut self.luma;
        if tile.symbols.symbol(&cdf::SKIP[0])? != 0 {
            return Err(unsupported("AV1 skipped intra blocks are not supported"));
        }
        let mode = read_intra_y_mode(
            tile.symbols.symbol(&cdf::INTRA_FRAME_Y_MODE_DC_DC)?,
            "intra",
        )?;
        let units = block_width / 4;
        tile.set_block_size(row, column, units);
        let tx_width = tile.read_tx_size(row, column, block_width)?;
        tile.set_tx_context(row, column, units, tx_width);
        tile.decode_transform_blocks(
            row,
            column,
            block_width,
            tx_width,
            TxPrediction::Intra(mode),
        )
    }
}

fn malformed_error(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

fn resource(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::av1_inter_decoder::test_encoder::{BitWriter, SymbolEncoder};

    #[test]
    fn rejects_missing_sequence_and_zero_work_limit() {
        assert_eq!(
            decode_av1_lossless_intra(&[0x32, 0], &Limits::default())
                .unwrap_err()
                .kind(),
            ErrorKind::MalformedMedia
        );
        let limits = Limits {
            max_av1_blocks_per_frame: 0,
            ..Limits::default()
        };
        assert_eq!(
            decode_av1_lossless_intra(&[0], &limits).unwrap_err().kind(),
            ErrorKind::ResourceLimit
        );
    }

    const FRAME_DIM: u32 = 16;

    /// Appends one OBU (`obu_header` with no extension and always a size
    /// field, followed by a leb128 payload length), mirroring the helper of
    /// the same name in [`crate::av1_inter_decoder`]'s own tests.
    fn push_obu(stream: &mut Vec<u8>, obu_type: u8, payload: &[u8]) {
        stream.push((obu_type << 3) | 0x02);
        let mut len = payload.len() as u64;
        loop {
            let mut byte = (len & 0x7f) as u8;
            len >>= 7;
            if len != 0 {
                byte |= 0x80;
            }
            stream.push(byte);
            if len == 0 {
                break;
            }
        }
        stream.extend_from_slice(payload);
    }

    /// A reduced-still, 8-bit monochrome sequence header for a
    /// `width x height` frame, matching every bound
    /// `decode_av1_lossless_intra_with_tx_sizes` requires.
    fn sequence_header_payload(width: u32, height: u32) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.bits(0, 3); // seq_profile = Main
        w.bits(1, 1); // still_picture
        w.bits(1, 1); // reduced_still_picture_header
        w.bits(0, 5); // seq_level_idx (<= 7, so no seq_tier bit)
        let width_bits = (u32::BITS - (width - 1).leading_zeros()).max(1) as usize;
        let height_bits = (u32::BITS - (height - 1).leading_zeros()).max(1) as usize;
        w.bits(width_bits as u32 - 1, 4); // frame_width_bits_minus_1
        w.bits(height_bits as u32 - 1, 4); // frame_height_bits_minus_1
        w.bits(width - 1, width_bits); // max_frame_width_minus_1
        w.bits(height - 1, height_bits); // max_frame_height_minus_1
        w.bits(0, 1); // use_128x128_superblock
        w.bits(0, 1); // enable_filter_intra
        w.bits(0, 1); // enable_intra_edge_filter
        w.bits(0, 1); // enable_superres
        w.bits(0, 1); // enable_cdef
        w.bits(0, 1); // enable_restoration
        // color_config()
        w.bits(0, 1); // high_bitdepth -> 8-bit
        w.bits(1, 1); // mono_chrome
        w.bits(0, 1); // color_description_present_flag
        w.bits(0, 1); // color_range (monochrome path only reads this flag)
        w.bits(0, 1); // film_grain_params_present
        w.bits(1, 1); // trailing_one_bit
        w.into_bytes()
    }

    /// Frame-header bits up to and including `loop_filter_params()`,
    /// matching `parse_supported_frame_header` exactly for a reduced-still
    /// key frame.
    fn frame_header_payload(
        base_q_idx: u8,
        loop_filter: Option<(u8, u8, u8, u8, u8)>,
        tx_mode_select: bool,
        reduced_tx_set: bool,
    ) -> Vec<u8> {
        frame_header_payload_with_delta_q(
            base_q_idx,
            loop_filter,
            tx_mode_select,
            reduced_tx_set,
            false,
        )
    }

    /// [`frame_header_payload`] with an explicit `delta_q_present`, so the
    /// tests can build the one header shape `parse_supported_frame_header`
    /// must reject.
    fn frame_header_payload_with_delta_q(
        base_q_idx: u8,
        loop_filter: Option<(u8, u8, u8, u8, u8)>,
        tx_mode_select: bool,
        reduced_tx_set: bool,
        delta_q_present: bool,
    ) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.bits(1, 1); // disable_cdf_update = 1
        w.bits(0, 1); // allow_screen_content_tools
        w.bits(0, 1); // render_and_frame_size_different
        w.bits(1, 1); // uniform_tile_spacing_flag
        // mi_cols = mi_rows = 4 for a 16x16 frame -> sb_cols = sb_rows = 1,
        // so tile_log2(1, 1) == 0 and no increment bits are read.
        w.bits(base_q_idx.into(), 8); // base_q_idx
        w.bits(0, 1); // delta_q_y_dc
        w.bits(0, 1); // using_qmatrix
        w.bits(0, 1); // segmentation_enabled
        // delta_q_params() (spec §5.9.17) sits between segmentation_params()
        // and loop_filter_params(), and is present for every frame with
        // base_q_idx > 0.
        if base_q_idx != 0 {
            w.bits(u32::from(delta_q_present), 1); // delta_q_present
        }
        if let Some((y_v, y_h, u, v, sharpness)) = loop_filter {
            w.bits(y_v.into(), 6);
            w.bits(y_h.into(), 6);
            if y_v != 0 || y_h != 0 {
                w.bits(u.into(), 6);
                w.bits(v.into(), 6);
            }
            w.bits(sharpness.into(), 3);
            w.bits(0, 1); // loop_filter_delta_enabled
        }
        if base_q_idx != 0 {
            // read_tx_mode(): only present when the frame is not
            // CodedLossless.
            w.bits(u32::from(tx_mode_select), 1);
        }
        w.bits(u32::from(reduced_tx_set), 1); // reduced_tx_set
        w.byte_align();
        w.into_bytes()
    }

    /// A non-lossless 16x16 tile: the top-level 64/32-unit partitions are
    /// forced splits with no symbol read (mi_cols = mi_rows = 4 is smaller
    /// than every half-block threshold above bsl=2), landing on a real
    /// `PARTITION_W16` read that selects SPLIT into four 8x8 coding blocks.
    /// Each 8x8 block reads `PARTITION_W8` = NONE, `skip` = 0, `DC_PRED`,
    /// then (because `base_q_idx != 0`) a `tx_type` symbol and one 8x8
    /// transform's coefficients. Blocks (0,0) and (2,2) (mi coordinates)
    /// carry a large DC coefficient of opposite sign (`DCT_DCT`); blocks
    /// (0,2) and (2,0) are `TXB_SKIP`. Because DC_PRED inherits from
    /// already-reconstructed neighbor samples, a single dark block would
    /// otherwise cascade through every later DC-predicted block and leave
    /// the whole plane flat; alternating a strong positive DC onto block
    /// (2,2) (diagonal from block (0,0), so neither of its own two DC_PRED
    /// neighbors is block (0,0) directly) keeps a real, non-cascading step
    /// edge in the final reconstruction for [`deblock_frame`] to smooth.
    ///
    /// Each 8x8 block holds a single 8x8 transform, so the transform covers
    /// the whole coding block and `getTXBSkipCtx` (spec §8.3.2) returns
    /// context 0 for every one of them without consulting a neighbor - the
    /// `above_level`/`left_level` recurrence never gets a say.
    fn non_lossless_key_frame_tile(
        base_q_idx: u8,
        tx_set: cdf::Av1TxSet,
        tx_type_symbol: usize,
    ) -> Vec<u8> {
        // The transform covers the whole 8x8 coding block.
        const CONTEXTS: [usize; 4] = [0, 0, 0, 0];
        let qctx = cdf::coeff_qctx(base_q_idx);
        let tx_ctx = cdf::coeff_tx_size_ctx(8);
        let mut e = SymbolEncoder::new();
        e.symbol(&cdf::PARTITION_W16[0], 3); // SPLIT into four 8x8 blocks
        for (block, &context) in CONTEXTS.iter().enumerate() {
            e.symbol(&cdf::PARTITION_W8[0], 0); // NONE -> decode_block(_, _, 8)
            e.symbol(&cdf::SKIP[0], 0); // skip = 0
            e.symbol(&cdf::INTRA_FRAME_Y_MODE_DC_DC, 0); // DC_PRED
            if block == 0 || block == 3 {
                e.symbol(cdf::txb_skip_cdf(qctx, tx_ctx, context), 0); // not skipped
                // read_tx_type: §5.11.39 reads `transform_type()` right after
                // `all_zero` and before `eob_pt`, so an 8x8 DC_PRED block's
                // set-appropriate `tx_type` symbol comes here.
                e.symbol(cdf::tx_type_cdf(tx_set, 8, 0).unwrap(), tx_type_symbol);
                e.symbol(cdf::eob_pt_cdf(qctx, 8, 0), 0); // eob_point = 1 -> eob = 1
                e.symbol(cdf::coeff_base_eob_cdf(qctx, tx_ctx, 0, 0), 2); // level = 3 (max base)
                e.symbol(cdf::coeff_br_cdf(qctx, tx_ctx, 0, 0), 3); // +3, keep extending
                e.symbol(cdf::coeff_br_cdf(qctx, tx_ctx, 0, 0), 3); // +3, keep extending
                e.symbol(cdf::coeff_br_cdf(qctx, tx_ctx, 0, 0), 3); // +3, keep extending
                e.symbol(cdf::coeff_br_cdf(qctx, tx_ctx, 0, 0), 2); // +2, stop (level = 14)
                // block 0 negative, block 3 positive
                e.symbol(cdf::dc_sign_cdf(qctx, 0, 0), usize::from(block == 0));
            } else {
                e.symbol(cdf::txb_skip_cdf(qctx, tx_ctx, context), 1); // skipped -> all zero
            }
        }
        e.finish()
    }

    /// Wraps `sequence_header_payload()` and `non_lossless_key_frame_tile()`
    /// into a complete low-overhead temporal unit.
    fn non_lossless_key_frame_temporal_unit(
        base_q_idx: u8,
        loop_filter: Option<(u8, u8, u8, u8, u8)>,
        reduced_tx_set: bool,
        tx_set: cdf::Av1TxSet,
        tx_type_symbol: usize,
    ) -> Vec<u8> {
        let mut payload = frame_header_payload(base_q_idx, loop_filter, false, reduced_tx_set);
        payload.extend_from_slice(&non_lossless_key_frame_tile(
            base_q_idx,
            tx_set,
            tx_type_symbol,
        ));

        let mut stream = Vec::new();
        push_obu(&mut stream, 2, &[]); // temporal delimiter
        push_obu(
            &mut stream,
            1,
            &sequence_header_payload(FRAME_DIM, FRAME_DIM),
        );
        push_obu(&mut stream, 6, &payload); // Frame OBU
        stream
    }

    /// Every transform type the intra sets of spec §5.11.48 can signal and
    /// this crate has a kernel for must reach that kernel from a bitstream.
    ///
    /// The fixture's block (0,0) is the frame's first 8x8 block: `DC_PRED`
    /// with no neighbors predicts a flat 128, and the tile codes a single
    /// DC coefficient at level -14, so the block's reconstruction is
    /// exactly `128 + inverse_transform(..., tx_type, ...)` for whichever
    /// type was signaled. Every loop filter level is 0 so `deblock_frame`
    /// leaves the raw reconstruction alone.
    #[test]
    fn every_signaled_intra_transform_type_reconstructs_through_its_kernel() {
        let limits = Limits::default();
        let mut coefficients = vec![0i32; 64];
        coefficients[0] = -14;
        let mut seen = Vec::new();
        for (reduced_tx_set, symbol, tx_type) in [
            // TX_SET_INTRA_2: {IDTX, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST}.
            (true, 0, Av1TxType::Idtx),
            (true, 1, Av1TxType::DctDct),
            (true, 2, Av1TxType::AdstAdst),
            (true, 3, Av1TxType::AdstDct),
            (true, 4, Av1TxType::DctAdst),
            // TX_SET_INTRA_1 at 8x8: the five above in this set's order,
            // plus the half-identity V_DCT/H_DCT entries only it contains.
            (false, 0, Av1TxType::Idtx),
            (false, 1, Av1TxType::DctDct),
            (false, 4, Av1TxType::AdstAdst),
            (false, 5, Av1TxType::AdstDct),
            (false, 6, Av1TxType::DctAdst),
            (false, 2, Av1TxType::VDct),
            (false, 3, Av1TxType::HDct),
        ] {
            let set = if reduced_tx_set {
                cdf::Av1TxSet::Intra2
            } else {
                cdf::Av1TxSet::Intra1
            };
            let stream = non_lossless_key_frame_temporal_unit(
                40,
                Some((0, 0, 0, 0, 0)),
                reduced_tx_set,
                set,
                symbol,
            );
            let frame = decode_av1_lossless_intra(&stream, &limits).unwrap();
            let residuals = inverse_transform(
                &coefficients,
                8,
                tx_type,
                get_dc_quant(40),
                get_ac_quant(40),
            );
            let stride = frame.planes[0].stride;
            let block: Vec<u8> = (0..8)
                .flat_map(|row| {
                    let start = row * stride;
                    frame.planes[0].data[start..start + 8].to_vec()
                })
                .collect();
            let expected: Vec<u8> = residuals
                .iter()
                .map(|&residual| (128 + i32::from(residual)).clamp(0, 255) as u8)
                .collect();
            assert_eq!(block, expected, "{tx_type:?} (reduced = {reduced_tx_set})");
            seen.push((tx_type, block));
        }
        // Every distinct kernel must produce a distinct block, or the
        // assertions above would pass on a decoder that ignored `tx_type`
        // entirely - while the same type signaled out of either set must
        // reconstruct identically.
        for (index, (tx_type, block)) in seen.iter().enumerate() {
            for (other, earlier) in &seen[..index] {
                if other == tx_type {
                    assert_eq!(block, earlier, "{tx_type:?} depends on its set");
                } else {
                    assert_ne!(block, earlier, "{tx_type:?} is not distinguishable");
                }
            }
        }
    }

    /// An `IDTX` stream must reconstruct at the spec's scaled-identity
    /// magnitude, not at the raw dequantized one this crate used to emit.
    ///
    /// The expected block is derived here from `identity_scale` and
    /// `transform_shift` directly rather than by calling `inverse_transform`,
    /// so a regression that reverted both the kernel and its caller would
    /// still fail this. The fixture is the one above: block (0,0) predicts a
    /// flat 128 and the tile codes a single DC coefficient at level -14, so
    /// only that block's first sample carries the transform's output.
    #[test]
    fn an_idtx_stream_reconstructs_at_the_scaled_identity_magnitude() {
        let limits = Limits::default();
        let stream = non_lossless_key_frame_temporal_unit(
            40,
            Some((0, 0, 0, 0, 0)),
            true,
            cdf::Av1TxSet::Intra2,
            0, // TX_SET_INTRA_2 symbol 0 is IDTX.
        );
        let frame = decode_av1_lossless_intra(&stream, &limits).unwrap();

        let scale = crate::av1_intra::identity_scale(8);
        let shift = crate::av1_intra::transform_shift(8);
        let dequantized = -14i64 * i64::from(get_dc_quant(40));
        let row = (dequantized * scale + (1 << 13)) >> 14;
        let column = (row * scale + (1 << 13)) >> 14;
        let residual = (column + (1 << (shift - 1))) >> shift;
        // The old unscaled pass-through would have reconstructed the
        // dequantized coefficient itself.
        assert_ne!(residual, dequantized);

        let stride = frame.planes[0].stride;
        assert_eq!(
            i32::from(frame.planes[0].data[0]),
            (128 + residual as i32).clamp(0, 255)
        );
        // The identity spreads nothing, so the rest of the block is the
        // prediction alone.
        for row_index in 0..8 {
            for column_index in 0..8 {
                if (row_index, column_index) == (0, 0) {
                    continue;
                }
                assert_eq!(
                    frame.planes[0].data[row_index * stride + column_index],
                    128,
                    "IDTX spread its DC coefficient to ({row_index}, {column_index})"
                );
            }
        }
    }

    #[test]
    fn non_lossless_stream_decodes_with_an_8x8_transform_and_nonzero_dc() {
        let limits = Limits::default();
        let stream = non_lossless_key_frame_temporal_unit(
            40,
            Some((30, 30, 0, 0, 0)),
            true,
            cdf::Av1TxSet::Intra2,
            1,
        );
        let (frame, tx_sizes) = decode_av1_lossless_intra_with_tx_sizes(&stream, &limits).unwrap();
        assert_eq!(
            (frame.dimensions.width, frame.dimensions.height),
            (FRAME_DIM, FRAME_DIM)
        );
        // Every coding block in this fixture is 8x8 (TX_MODE_LARGEST picks
        // an 8x8 transform for any coding block that size or larger), so
        // the whole grid should record non-default (non-4x4) transforms.
        let mut expected = TxSizeGrid::new(FRAME_DIM as usize, FRAME_DIM as usize);
        expected.set_block(0, 0, 8, 8);
        expected.set_block(8, 0, 8, 8);
        expected.set_block(0, 8, 8, 8);
        expected.set_block(8, 8, 8, 8);
        assert_eq!(tx_sizes, expected);
    }

    #[test]
    fn non_lossless_tx_size_grid_reaches_deblock_frame_and_changes_the_result() {
        let limits = Limits::default();
        let stream = non_lossless_key_frame_temporal_unit(
            40,
            Some((30, 30, 0, 0, 0)),
            true,
            cdf::Av1TxSet::Intra2,
            1,
        );
        let (frame, tx_sizes) = decode_av1_lossless_intra_with_tx_sizes(&stream, &limits).unwrap();

        // Re-run the reconstruction without deblocking (base_q_idx == 0
        // reuses the exact same tile decoder path) by decoding the
        // unfiltered plane directly, to compare against the filtered
        // output above and confirm deblocking actually changed samples.
        let mut parser = Av1Parser::new(limits).unwrap();
        let obus = parser.parse_low_overhead(&stream).unwrap();
        let sequence = obus
            .iter()
            .find_map(|obu| match obu {
                Av1Obu::SequenceHeader { sequence, .. } => Some(sequence),
                _ => None,
            })
            .unwrap();
        let (_, payload) = obus
            .iter()
            .find_map(|obu| match obu {
                Av1Obu::Frame { frame, payload, .. } => Some((frame, payload.as_slice())),
                _ => None,
            })
            .unwrap();
        let dimensions =
            VideoDimensions::new(sequence.max_frame_width, sequence.max_frame_height, &limits)
                .unwrap();
        let width = dimensions.width as usize;
        let height = dimensions.height as usize;
        let mi_cols = 2 * ((width + 7) >> 3);
        let mi_rows = 2 * ((height + 7) >> 3);
        let header = parse_supported_frame_header(payload, mi_cols, mi_rows).unwrap();
        let tile = &payload[header.tile_offset..];
        let mut decoder = LosslessTileDecoder::new(
            tile,
            width,
            height,
            mi_cols,
            mi_rows,
            header.base_q_idx,
            header.tx_mode_select,
            header.reduced_tx_set,
            &limits,
        )
        .unwrap();
        let unfiltered_luma = decoder.decode().unwrap();

        assert_ne!(unfiltered_luma, frame.planes[0].data);

        // The grid genuinely reaches deblock_frame end to end: build a
        // fresh FilterFrame from the unfiltered reconstruction and confirm
        // running deblock_frame with the decoded (non-default) TxSizeGrid
        // reproduces the same filtered output the decoder already returned.
        let mut filter_frame = FilterFrame::new_monochrome(
            FilterPlane::from_samples(width, height, unfiltered_luma.clone(), &limits).unwrap(),
        );
        deblock_frame(&mut filter_frame, &header.loop_filter, Some(&tx_sizes)).unwrap();
        assert_eq!(filter_frame.y.data, frame.planes[0].data);
    }

    /// A frame exactly one 64x64 superblock across, so `PARTITION_NONE`
    /// yields a single 64x64 coding block and `read_tx_size` can reach
    /// every transform size this crate's kernels implement.
    const SUPERBLOCK_DIM: u32 = 64;
    /// The quantizer index the large-transform fixtures below code at.
    const SUPERBLOCK_Q: u8 = 40;

    /// Wraps a hand-authored single-superblock tile into a complete
    /// low-overhead temporal unit at [`SUPERBLOCK_DIM`], with every loop
    /// filter level 0 so `deblock_frame` is a no-op and the assertions
    /// below see the raw reconstruction.
    fn superblock_temporal_unit(tile: &[u8], tx_mode_select: bool) -> Vec<u8> {
        let mut payload =
            frame_header_payload(SUPERBLOCK_Q, Some((0, 0, 0, 0, 0)), tx_mode_select, true);
        payload.extend_from_slice(tile);
        let mut stream = Vec::new();
        push_obu(&mut stream, 2, &[]); // temporal delimiter
        push_obu(
            &mut stream,
            1,
            &sequence_header_payload(SUPERBLOCK_DIM, SUPERBLOCK_DIM),
        );
        push_obu(&mut stream, 6, &payload); // Frame OBU
        stream
    }

    /// The symbols shared by every fixture below: one `PARTITION_NONE`
    /// 64x64 coding block, not skipped, `DC_PRED`.
    fn superblock_prefix(e: &mut SymbolEncoder) {
        e.symbol(&cdf::PARTITION_W64[0], 0); // PARTITION_NONE
        e.symbol(&cdf::SKIP[0], 0); // skip = 0
        e.symbol(&cdf::INTRA_FRAME_Y_MODE_DC_DC, 0); // DC_PRED
    }

    /// Codes one transform block holding a single positive DC coefficient
    /// of level 4 (`COEFF_BASE_EOB` = 3, then one `COEFF_BR` increment of
    /// 1, which is below 3 and so terminates the range extension).
    ///
    /// `size` is the transform's own side length, which selects both the
    /// coefficient CDFs' transform-size context and (capped at 32, since a
    /// 64x64 transform codes only its upper-left quadrant) the `eob_pt`
    /// class.
    fn encode_dc_only_transform_block(
        e: &mut SymbolEncoder,
        skip_context: usize,
        size: usize,
        level: i32,
    ) {
        assert!(
            (3..=14).contains(&level),
            "level is coded without a golomb tail"
        );
        let qctx = cdf::coeff_qctx(SUPERBLOCK_Q);
        let tx_ctx = cdf::coeff_tx_size_ctx(size);
        e.symbol(cdf::txb_skip_cdf(qctx, tx_ctx, skip_context), 0); // not skipped
        // eob_point = 1 -> eob = 1
        e.symbol(cdf::eob_pt_cdf(qctx, size.min(32), 0), 0);
        e.symbol(cdf::coeff_base_eob_cdf(qctx, tx_ctx, 0, 0), 2); // level = 3 (max base)
        // The base-range extension carries the rest, three at a time.
        let mut remaining = level - 3;
        for _ in 0..4 {
            let increment = remaining.min(3);
            e.symbol(cdf::coeff_br_cdf(qctx, tx_ctx, 0, 0), increment as usize);
            remaining -= increment;
            if increment < 3 {
                break;
            }
        }
        assert_eq!(remaining, 0, "the base range covers this level");
        e.symbol(cdf::dc_sign_cdf(qctx, 0, 0), 0); // positive
    }

    /// The reconstruction a `size x size` transform carrying DC level 4
    /// produces on top of the 128 DC prediction an unbordered block gets.
    fn dc_only_reconstruction(size: usize, level: i32) -> Vec<u8> {
        let mut coefficients = vec![0i32; size * size];
        coefficients[0] = level;
        let residuals = inverse_transform(
            &coefficients,
            size,
            Av1TxType::DctDct,
            get_dc_quant(SUPERBLOCK_Q),
            get_ac_quant(SUPERBLOCK_Q),
        );
        residuals
            .iter()
            .map(|&residual| (128 + i32::from(residual)).clamp(0, 255) as u8)
            .collect()
    }

    #[test]
    fn tx_mode_largest_reaches_the_64_point_kernel_from_a_bitstream() {
        let mut e = SymbolEncoder::new();
        superblock_prefix(&mut e);
        // TX_MODE_LARGEST: no tx_depth symbol, so Max_Tx_Size_Rect for a
        // 64x64 block selects TX_64X64. Its coefficients are coded in the
        // upper-left 32x32 quadrant only, hence the 32-wide eob_pt class,
        // and TX_64X64's transform set is TX_SET_DCTONLY, so no tx_type
        // symbol follows the coefficients either. The transform covers the
        // whole coding block, so `getTXBSkipCtx` is 0.
        encode_dc_only_transform_block(&mut e, 0, 64, 14);
        let stream = superblock_temporal_unit(&e.finish(), false);

        let limits = Limits::default();
        let (frame, tx_sizes) = decode_av1_lossless_intra_with_tx_sizes(&stream, &limits).unwrap();
        assert_eq!(
            (frame.dimensions.width, frame.dimensions.height),
            (SUPERBLOCK_DIM, SUPERBLOCK_DIM)
        );
        let mut expected = TxSizeGrid::new(SUPERBLOCK_DIM as usize, SUPERBLOCK_DIM as usize);
        expected.set_block(0, 0, 64, 64);
        assert_eq!(tx_sizes, expected);
        // The plane really came through the 64-point inverse DCT: a lone
        // DC coefficient spreads a constant offset over all 64x64 samples.
        assert_eq!(frame.planes[0].data, dc_only_reconstruction(64, 14));
        assert_ne!(frame.planes[0].data[0], 128);
    }

    #[test]
    fn tx_mode_select_signals_a_32_point_transform_and_reconstructs_through_it() {
        let mut e = SymbolEncoder::new();
        superblock_prefix(&mut e);
        e.symbol(cdf::tx_depth_cdf(64, 0).0, 1); // tx_depth = 1 -> TX_32X32
        // The first of the block's four 32x32 transforms carries a DC
        // coefficient; the other three are TXB_SKIP. Their skip contexts
        // follow the same `set_coefficient_context` recurrence the decoder
        // walks: the coded transform leaves its clamped cumulative level
        // (4) on 4x4 columns/rows 0..8, so the transforms to its right and
        // below each see exactly one nonzero, greater-than-3 neighbor
        // (context 3), and the last one sees neither (context 1).
        encode_dc_only_transform_block(&mut e, 1, 32, 4);
        for context in [3, 3, 1] {
            // skipped -> all zero
            e.symbol(
                cdf::txb_skip_cdf(
                    cdf::coeff_qctx(SUPERBLOCK_Q),
                    cdf::coeff_tx_size_ctx(32),
                    context,
                ),
                1,
            );
        }
        let stream = superblock_temporal_unit(&e.finish(), true);

        let limits = Limits::default();
        let (frame, tx_sizes) = decode_av1_lossless_intra_with_tx_sizes(&stream, &limits).unwrap();
        let mut expected = TxSizeGrid::new(SUPERBLOCK_DIM as usize, SUPERBLOCK_DIM as usize);
        for (x, y) in [(0, 0), (32, 0), (0, 32), (32, 32)] {
            expected.set_block(x, y, 32, 32);
        }
        assert_eq!(tx_sizes, expected);

        let reconstruction = dc_only_reconstruction(32, 4);
        let width = SUPERBLOCK_DIM as usize;
        for row in 0..32 {
            assert_eq!(
                &frame.planes[0].data[row * width..row * width + 32],
                &reconstruction[row * 32..row * 32 + 32],
                "row {row}"
            );
        }
    }

    #[test]
    fn tx_mode_select_depth_two_signals_16x16_transforms() {
        let mut e = SymbolEncoder::new();
        superblock_prefix(&mut e);
        e.symbol(cdf::tx_depth_cdf(64, 0).0, 2); // tx_depth = 2 -> TX_16X16
        // All sixteen 16x16 transforms are skipped, so every one of them
        // sees zeroed level contexts and codes at skip context 1.
        for _ in 0..16 {
            e.symbol(
                cdf::txb_skip_cdf(cdf::coeff_qctx(SUPERBLOCK_Q), cdf::coeff_tx_size_ctx(16), 1),
                1,
            );
        }
        let stream = superblock_temporal_unit(&e.finish(), true);

        let limits = Limits::default();
        let (frame, tx_sizes) = decode_av1_lossless_intra_with_tx_sizes(&stream, &limits).unwrap();
        let mut expected = TxSizeGrid::new(SUPERBLOCK_DIM as usize, SUPERBLOCK_DIM as usize);
        for y in (0..64).step_by(16) {
            for x in (0..64).step_by(16) {
                expected.set_block(x, y, 16, 16);
            }
        }
        assert_eq!(tx_sizes, expected);
        // Every transform block is skipped, so the frame is the flat 128
        // DC prediction an unbordered first block starts from.
        assert!(frame.planes[0].data.iter().all(|&sample| sample == 128));
    }

    /// Spec §5.9.17 reads `delta_q_present` for every frame with
    /// `base_q_idx > 0`, whatever segmentation signaled. Leaving it out
    /// left every non-lossless header one bit short from `delta_q_params`
    /// onward, which ffmpeg 7.1's dav1d rejects outright
    /// (`zero_bit out of range`) rather than mis-decoding.
    #[test]
    fn a_non_lossless_frame_header_carries_delta_q_present() {
        // The bit is present and 0 in every non-lossless fixture, and the
        // frame decodes.
        let stream = non_lossless_key_frame_temporal_unit(
            40,
            Some((0, 0, 0, 0, 0)),
            true,
            cdf::Av1TxSet::Intra2,
            0,
        );
        assert!(decode_av1_lossless_intra(&stream, &Limits::default()).is_ok());

        // Reading the header without that bit would consume
        // `loop_filter_level[0]`'s first bit as `delta_q_present`, so a
        // header that sets the bit must be rejected rather than silently
        // shifting every later field.
        let mut payload =
            frame_header_payload_with_delta_q(40, Some((0, 0, 0, 0, 0)), false, true, true);
        payload.extend_from_slice(&non_lossless_key_frame_tile(40, cdf::Av1TxSet::Intra2, 0));
        let mut rejected = Vec::new();
        push_obu(&mut rejected, 2, &[]);
        push_obu(
            &mut rejected,
            1,
            &sequence_header_payload(FRAME_DIM, FRAME_DIM),
        );
        push_obu(&mut rejected, 6, &payload);
        assert!(decode_av1_lossless_intra(&rejected, &Limits::default()).is_err());
    }

    /// A lossless frame reads no `delta_q_present` bit at all: the header
    /// bytes are unchanged by the fix, so existing lossless streams keep
    /// decoding bit-for-bit as before.
    #[test]
    fn a_lossless_frame_header_reads_no_delta_q_present_bit() {
        assert_eq!(
            frame_header_payload(0, None, false, true),
            frame_header_payload_with_delta_q(0, None, false, true, true),
            "base_q_idx == 0 must not encode delta_q_present at all"
        );
    }

    #[test]
    fn a_transform_block_hanging_off_the_coded_frame_is_rejected() {
        // A 40x40 frame is 10 MI units across, so the forced-split rules
        // still let a 64x64 PARTITION_NONE block through (8 < 10) even
        // though the coded plane is only 40 samples wide. The resulting
        // TX_64X64 would write outside the reconstruction buffer.
        let mut e = SymbolEncoder::new();
        superblock_prefix(&mut e);
        encode_dc_only_transform_block(&mut e, 0, 64, 14);
        let tile = e.finish();
        let mut payload = frame_header_payload(SUPERBLOCK_Q, Some((0, 0, 0, 0, 0)), false, true);
        payload.extend_from_slice(&tile);
        let mut stream = Vec::new();
        push_obu(&mut stream, 2, &[]);
        push_obu(&mut stream, 1, &sequence_header_payload(40, 40));
        push_obu(&mut stream, 6, &payload);

        assert_eq!(
            decode_av1_lossless_intra(&stream, &Limits::default())
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
    }
}

/// Focused, lower-level tests of [`LosslessTileDecoder::decode_coefficient_levels`]
/// in isolation from the full partition/prediction pipeline exercised by
/// `mod tests` above.
#[cfg(test)]
mod coefficient_level_tests {
    use super::LosslessTileDecoder;
    use crate::Limits;
    use crate::av1_cdf as cdf;
    use crate::av1_inter_decoder::test_encoder::SymbolEncoder;

    #[test]
    fn decodes_a_golomb_extended_negative_dc_coefficient() {
        let mut e = SymbolEncoder::new();
        // A 16x16 coding block holding an 8x8 transform, so the transform
        // does not cover the block and the neighbor-derived skip context 1
        // (no nonzero neighbor yet) applies.
        let qctx = cdf::coeff_qctx(40);
        let tx_ctx = cdf::coeff_tx_size_ctx(8);
        e.symbol(cdf::txb_skip_cdf(qctx, tx_ctx, 1), 0); // not skipped
        e.symbol(cdf::eob_pt_cdf(qctx, 8, 0), 0); // eob_point = 1 -> eob = 1
        e.symbol(cdf::coeff_base_eob_cdf(qctx, tx_ctx, 0, 0), 2); // level = 3 (max base)
        e.symbol(cdf::coeff_br_cdf(qctx, tx_ctx, 0, 0), 3); // +3, keep extending
        e.symbol(cdf::coeff_br_cdf(qctx, tx_ctx, 0, 0), 3); // +3, keep extending
        e.symbol(cdf::coeff_br_cdf(qctx, tx_ctx, 0, 0), 3); // +3, keep extending
        e.symbol(cdf::coeff_br_cdf(qctx, tx_ctx, 0, 0), 2); // +2, stop (level = 14)
        e.symbol(cdf::dc_sign_cdf(qctx, 0, 1), 1); // negative
        let bytes = e.finish();
        let limits = Limits::default();
        let mut decoder =
            LosslessTileDecoder::new(&bytes, 16, 16, 4, 4, 40, false, true, &limits).unwrap();
        let scan = cdf::up_right_diagonal_scan(8);
        let (levels, skipped, _) = decoder
            .decode_coefficient_levels(0, 0, 16, 8, &scan, None)
            .unwrap();
        assert!(!skipped);
        assert_eq!(levels[0], -14);
    }

    /// Spec §8.3.2's `getTXBSkipCtx` returns context 0 outright when the
    /// transform covers the whole coding block, without consulting a
    /// neighbor. The two calls below decode the same coefficients from
    /// bitstreams that differ only in which `Txb_Skip_Cdf` context coded
    /// the `all_zero` symbol, and each only decodes under the context its
    /// own block geometry selects.
    #[test]
    fn a_block_sized_transform_codes_txb_skip_at_context_zero() {
        let qctx = cdf::coeff_qctx(40);
        let tx_ctx = cdf::coeff_tx_size_ctx(8);
        let encode = |context: usize| {
            let mut e = SymbolEncoder::new();
            e.symbol(cdf::txb_skip_cdf(qctx, tx_ctx, context), 0); // not skipped
            e.symbol(cdf::eob_pt_cdf(qctx, 8, 0), 0); // eob_point = 1 -> eob = 1
            e.symbol(cdf::coeff_base_eob_cdf(qctx, tx_ctx, 0, 0), 0); // level = 1
            e.symbol(cdf::dc_sign_cdf(qctx, 0, 0), 0); // positive
            e.finish()
        };
        let limits = Limits::default();
        let scan = cdf::up_right_diagonal_scan(8);

        // An 8x8 transform filling an 8x8 coding block: whole-block, so
        // context 0.
        let bytes = encode(0);
        let mut decoder =
            LosslessTileDecoder::new(&bytes, 16, 16, 4, 4, 40, false, true, &limits).unwrap();
        let (levels, skipped, _) = decoder
            .decode_coefficient_levels(0, 0, 8, 8, &scan, None)
            .unwrap();
        assert!(!skipped);
        assert_eq!(levels[0], 1);

        // The same 8x8 transform inside a 16x16 coding block is not
        // whole-block, so the neighbor-derived context 1 applies instead.
        let bytes = encode(1);
        let mut decoder =
            LosslessTileDecoder::new(&bytes, 16, 16, 4, 4, 40, false, true, &limits).unwrap();
        let (levels, skipped, _) = decoder
            .decode_coefficient_levels(0, 0, 16, 8, &scan, None)
            .unwrap();
        assert!(!skipped);
        assert_eq!(levels[0], 1);
    }
}
