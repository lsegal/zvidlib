//! Dolby Vision reference processing units (RPUs): the per-frame metadata a
//! Dolby Vision stream carries, parsed, edited and written back.
//!
//! An HEVC Dolby Vision stream carries one RPU per access unit in a NAL unit
//! of type 62, and an AV1 one in an ITU-T T.35 metadata OBU (country code
//! `0xB5`, Dolby's provider code `0x003B`) wrapped in an EMDF container.
//! [`hevc_sample_rpu`], [`hevc_annex_b_rpu`] and [`av1_temporal_unit_rpu`]
//! find a frame's RPU in an MP4 or Matroska sample, an Annex B access unit
//! or an AV1 temporal unit; [`Rpu::from_hevc_nal`] and [`Rpu::from_av1_t35`]
//! parse one carried unit, and [`Rpu::to_hevc_nal`], [`Rpu::to_av1_t35`] and
//! [`Rpu::to_av1_metadata_obu`] write it back.
//!
//! [`Rpu`] holds the whole RPU: its header, the mapping curves and NLQ
//! parameters profile 5 and 7 reconstruction needs, and the
//! display-management payload with its extension blocks. Display-management
//! levels 1 (frame min/max/avg PQ), 2 (trims per target peak), 5 (active
//! area), 6 (static MaxCLL/MaxFALL and mastering luminance) and 8 (content
//! mapping version 4.0 trims per target display) are typed through
//! [`DmLevel`]; every other level (3, 4, 9, 10, 11, 254, 255 and any future
//! one) is kept as the raw payload bits of its [`ExtBlock`].
//!
//! An RPU parsed and written without edits comes back byte for byte.
//! Edits go through the public fields or [`DmData::set`], and
//! [`Rpu::to_bytes`] recomputes `rpu_data_crc32`:
//!
//! ```
//! # fn edit(nal: &[u8]) -> zvidlib::Result<Vec<u8>> {
//! use zvidlib::dolby_vision::{DmLevel, Rpu};
//!
//! let mut rpu = Rpu::from_hevc_nal(nal)?;
//! if let Some(dm) = rpu.dm.as_mut() {
//!     if let Some(mut l1) = dm.level1() {
//!         l1.max_pq = l1.max_pq.min(3079); // cap the frame at 1000 cd/m²
//!         dm.set(DmLevel::Level1(l1))?;
//!     }
//! }
//! rpu.to_hevc_nal()
//! # }
//! ```
//!
//! [`Profile5Reshaper`] and [`Profile5Reshaping`] reconstruct a profile 5
//! base layer: they reshape the IPT-PQ-c2 picture by its RPU and convert it
//! to PQ BT.2020, which the native HEVC decoder does by default.
//! [`Profile7Composer`] composes profile 7 (dual layer) pictures: the base
//! layer reshaped through the RPU's mapping curves plus the enhancement
//! layer's residual through its NLQ parameters, or the base layer unchanged
//! with a [`FallbackReason`] when that is not possible. With the
//! `hevc-decoder` feature, `Profile7Decoder` decodes both layers of a
//! single- or dual-track profile 7 stream with the native HEVC decoder and
//! composes them.
//!
//! With the `hevc-decoder` feature, `dolby_vision_video_decoder_factory`
//! decodes a Dolby Vision track on the platform's own Dolby Vision decoder
//! where the platform reports one (VideoToolbox on macOS, a Media Foundation
//! decoder MFT on Windows) and on the pure-Rust decoder otherwise;
//! [`DolbyVisionDecodePath`] lists the paths and which profiles each takes,
//! and [`webcodecs_codec_string`] gives the codec string a browser's
//! `WebCodecs` Dolby Vision decoder is asked for.
//!
//! This is an implementation of the public Dolby Vision bitstream syntax.
//! [`DmData::tone_map_metadata`] hands a frame's levels 1, 2, 6 and 8 to
//! [`crate::tone_map`], which tone maps the reconstructed or composed picture
//! to SDR or HDR10.
//!
//! The stream-level signaling is here too: [`DolbyVisionConfig`], the
//! decoder configuration record the MP4 and Matroska demuxers report in
//! [`crate::Track::dolby_vision`], the [`DolbyVisionProfile`] it declares,
//! and [`DolbyVisionDescriptor`], the MPEG-TS `DOVI_video_stream_descriptor`.

mod bits;
mod carriage;
mod compose;
#[cfg(feature = "hevc-decoder")]
pub(crate) mod decoder;
mod dm;
mod platform;
#[cfg(all(feature = "hevc-decoder", not(target_arch = "wasm32")))]
mod platform_decoder;
#[cfg(feature = "hevc-decoder")]
mod profile7;
mod reshape;
mod rpu;
#[cfg(test)]
mod tests;
mod tone_map;

pub use zvidlib_container::dolby_vision::{
    DOVI_VIDEO_STREAM_DESCRIPTOR_TAG, DolbyVisionConfig, DolbyVisionDescriptor, DolbyVisionProfile,
    MATROSKA_BLOCK_ADD_ID_TYPE_DVCC, MATROSKA_BLOCK_ADD_ID_TYPE_DVVC,
    MATROSKA_BLOCK_ADD_ID_TYPE_DVWC,
};

pub use carriage::{
    HEVC_RPU_NAL_TYPE, av1_temporal_unit_rpu, base_layer_sample, hevc_annex_b_rpu, hevc_sample_rpu,
};
pub use compose::{Composition, CompositionOutcome, Enhancement, FallbackReason, Profile7Composer};
pub use dm::{DmData, DmLevel, ExtBlock, Level1, Level2, Level5, Level6, Level8};
#[allow(unused_imports)]
pub(crate) use platform::{Candidate, Selected, select};
pub use platform::{DolbyVisionDecodePath, webcodecs_codec_string};
#[cfg(all(feature = "hevc-decoder", not(target_arch = "wasm32")))]
pub use platform_decoder::{
    DolbyVisionDecoder, DolbyVisionDecoderFactory, dolby_vision_video_decoder_factory,
};
#[cfg(feature = "hevc-decoder")]
pub use profile7::{
    ComposedVideoFrame, HEVC_EL_NAL_TYPE, Profile7AccessUnit, Profile7Decoder,
    split_profile7_sample,
};
pub use reshape::{Profile5Reshaper, Profile5Reshaping, is_profile5_rpu};
pub use rpu::{
    BitDepths, Coefficient, MAX_PIVOTS, MappingComponent, MappingPiece, NlqParams, RawBits, Rpu,
    RpuHeader, RpuMapping, SequenceInfo, UnsignedCoefficient,
};
