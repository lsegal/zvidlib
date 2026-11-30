//! The AV1 coding tools zvidlib's AV1 encoder and its bounded reference
//! decoders share: entropy coding and CDFs, transforms, intra prediction,
//! motion compensation and the in-loop filters, with the runtime-dispatched
//! SIMD kernels that vectorize them.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib),
//! which re-exports its public items under the paths documented there. Depend
//! on `zvidlib` rather than on this crate directly.

#[doc(hidden)]
pub mod av1_cdf;
#[cfg(test)]
mod av1_cdf_previous_slices;
mod av1_cdf_tables;
#[doc(hidden)]
pub mod av1_coeff_ctx;
/// The encoder-side transform and coefficient-context pieces the SIMD kernels
/// in [`av1_simd`] vectorize; the rest of the encoder is `zvidlib-av1-encoder`.
#[doc(hidden)]
pub mod av1_encoder {
    pub mod cdf;
    pub mod transform;
    pub mod wht;
}
pub mod av1_entropy;
pub mod av1_filters;
pub mod av1_inter_decoder;
pub mod av1_intra;
pub mod av1_intra_decoder;
pub mod av1_intra_pred;
#[doc(hidden)]
pub mod av1_itx;
mod av1_luma_tile;
pub mod av1_mc;
pub mod av1_simd;

#[allow(unused_imports)]
use zvidlib_av1_syntax as av1;
#[allow(unused_imports)]
use zvidlib_av1_syntax::*;
#[allow(unused_imports)]
use zvidlib_color::yuv_to_rgba;
#[allow(unused_imports)]
use zvidlib_core::*;
// The containers and conformance harness the tests read their fixtures with.
#[cfg(test)]
#[allow(unused_imports)]
use zvidlib_container::*;

pub use av1_encoder::transform::forward_transform;
pub use av1_entropy::{AV1_CDF_MAX, Av1SymbolDecoder, validate_cdf};
pub use av1_filters::{
    CdefStrength, FilmGrainParams, FilterFrame, FilterPlane, LoopFilterParams, MatrixCoefficients,
    RestorationUnit, TxSizeGrid, apply_film_grain, apply_restoration_unit, cdef_frame,
    convert_to_rgba8, deblock_frame, super_resolution_upscale,
};
pub use av1_inter_decoder::Av1InterDecoder;
pub use av1_intra::{
    Av1IntraBlock, Av1IntraFrame, Av1IntraMode, Av1TxType, Tx1d, get_ac_quant, get_dc_quant,
    inverse_transform, inverse_wht_4x4,
};
pub use av1_intra_decoder::{decode_av1_lossless_intra, decode_av1_lossless_intra_with_tx_sizes};
pub use av1_intra_pred::{
    Av1IntraSimd, SmoothMode, add_residual_row, av1_intra_simd, directional_row, paeth_row,
    smooth_row, sum_samples,
};
pub use av1_simd::SimdIsa;

/// The SIMD dispatch sites in this crate, each with the instruction set it
/// resolves to right now. `zvidlib::simd::active_by_site` reports every crate's
/// sites together and documents what each one covers.
#[doc(hidden)]
#[must_use]
pub fn simd_sites() -> Vec<(&'static str, SimdIsa)> {
    vec![
        ("av1_simd", av1_simd::active_isa()),
        ("av1_mc", from_mc_level(av1_mc::default_level())),
        (
            "av1_intra_pred",
            from_intra_simd(av1_intra_pred::av1_intra_simd()),
        ),
        ("av1_coeff_ctx", av1_simd::coeff::active_isa()),
    ]
}

fn from_mc_level(isa: av1_mc::SimdLevel) -> SimdIsa {
    use av1_mc::SimdLevel as Isa;
    match isa {
        Isa::Scalar => SimdIsa::Scalar,
        Isa::Sse41 => SimdIsa::Sse41,
        Isa::Avx2 => SimdIsa::Avx2,
        Isa::Neon => SimdIsa::Neon,
    }
}

fn from_intra_simd(isa: av1_intra_pred::Av1IntraSimd) -> SimdIsa {
    use av1_intra_pred::Av1IntraSimd as Isa;
    match isa {
        Isa::Scalar => SimdIsa::Scalar,
        Isa::Sse41 => SimdIsa::Sse41,
        Isa::Avx2 => SimdIsa::Avx2,
        Isa::Neon => SimdIsa::Neon,
    }
}
