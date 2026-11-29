//! Runtime instruction-set detection shared by the [`crate::color_convert`] and
//! [`crate::yuv_to_rgba`] kernels, which vectorize over the same backends.

use std::sync::OnceLock;

use crate::simd::SimdIsa;

/// The instruction-set backend the conversion runs on.
///
/// Only the variants the target architecture can execute are compiled in;
/// [`Isa::Scalar`] is always available and is the bit-exactness reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Isa {
    /// Portable scalar fallback — the bit-exactness reference.
    Scalar,
    /// x86_64 SSE4.1 (`pmulld` / `pminsd` / `pmaxsd`), 4 pixels per step.
    #[cfg(target_arch = "x86_64")]
    Sse41,
    /// x86_64 AVX2, 8 pixels per step.
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// AArch64 NEON, 4 pixels per step.
    #[cfg(target_arch = "aarch64")]
    Neon,
}

/// Detects the widest backend the running CPU supports, once per process.
///
/// A [`crate::simd::set_override`] override is consulted ahead of the cache on
/// every call, so pinning an instruction set still reaches this kernel after
/// detection has resolved.
#[must_use]
pub fn detected_isa() -> Isa {
    if let Some(isa) = overridden_isa() {
        return isa;
    }
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(detect)
}

/// Maps the crate-wide SIMD override, if any, onto this module's [`Isa`].
#[inline]
fn overridden_isa() -> Option<Isa> {
    use crate::simd::SimdIsa;
    Some(match crate::simd::override_isa()? {
        SimdIsa::Scalar => Isa::Scalar,
        #[cfg(target_arch = "x86_64")]
        SimdIsa::Sse41 => Isa::Sse41,
        #[cfg(target_arch = "x86_64")]
        SimdIsa::Avx2 => Isa::Avx2,
        #[cfg(target_arch = "aarch64")]
        SimdIsa::Neon => Isa::Neon,
        #[allow(unreachable_patterns)]
        _ => Isa::Scalar,
    })
}

fn detect() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return Isa::Avx2;
        }
        if is_x86_feature_detected!("sse4.1") {
            return Isa::Sse41;
        }
        Isa::Scalar
    }
    #[cfg(target_arch = "aarch64")]
    {
        Isa::Neon
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Isa::Scalar
    }
}

impl Isa {
    /// This instruction set in the crate-wide vocabulary of `zvidlib::simd`.
    #[doc(hidden)]
    #[must_use]
    pub fn as_simd_isa(self) -> SimdIsa {
        SimdIsa::from(self)
    }
}

impl From<Isa> for SimdIsa {
    fn from(isa: Isa) -> Self {
        match isa {
            Isa::Scalar => Self::Scalar,
            #[cfg(target_arch = "x86_64")]
            Isa::Sse41 => Self::Sse41,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => Self::Avx2,
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => Self::Neon,
        }
    }
}
