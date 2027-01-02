//! Color conversion shared by zvidlib's video codecs and its platform hardware
//! backends: the reconstructed 8-bit YUV frame and its `Rgba8` output
//! conversion used by the AV1, VP8 and VP9 decoders, the HEVC decoder's output
//! conversion, and the `Rgba8` to YUV 4:2:0 input conversion the HEVC and VP8
//! encoders share.
//!
//! This is an internal crate of [zvidlib](https://crates.io/crates/zvidlib).
//! Depend on `zvidlib` rather than on this crate directly.

#[doc(hidden)]
pub mod color_convert;
// On wasm32 only the scalar path exists, so the vector kernels' scalar tails
// go unused there; the HEVC engine module this came from allowed that for the
// whole engine.
#[doc(hidden)]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub mod colorconv;
pub mod frame;
mod kernel_isa;
pub mod tone_map;
#[doc(hidden)]
pub mod yuv_to_rgba;

#[allow(unused_imports)]
use zvidlib_core::*;

pub use frame::{FilterFrame, FilterPlane, MatrixCoefficients, convert_to_rgba8};

/// The SIMD dispatch sites in this crate, each with the instruction set it
/// resolves to right now. `zvidlib::simd::active_by_site` reports every crate's
/// sites together and documents what each one covers.
#[doc(hidden)]
#[must_use]
pub fn simd_sites() -> Vec<(&'static str, SimdIsa)> {
    #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
    let mut sites = Vec::new();
    // The HEVC conversions have no vector backend on `wasm32`.
    #[cfg(not(target_arch = "wasm32"))]
    {
        sites.push(("hevc_colorconv", colorconv::isa().as_simd_isa()));
        sites.push((
            "hevc_color_convert",
            color_convert::detected_isa().as_simd_isa(),
        ));
    }
    sites.push(("yuv_to_rgba", yuv_to_rgba::detected_isa().as_simd_isa()));
    sites
}
