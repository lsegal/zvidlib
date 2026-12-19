//! The decoder's own error type, mapped to `zvidlib_core::Error` at the
//! crate boundary.

use std::fmt;

/// Why a stream could not be decoded.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum H264Error {
    /// The bitstream violates the H.264 syntax or semantics.
    Malformed(String),
    /// The stream is valid H.264 but uses a coding tool this decoder does not
    /// implement: interlaced coding, a chroma format other than 4:2:0 or 4:0:0, a bit
    /// depth other than 8, or a profile outside Constrained Baseline, Main and
    /// High.
    Unsupported(String),
    /// Decoding the stream would exceed the configured resource limits.
    ResourceLimit(String),
}

impl fmt::Display for H264Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(message) => write!(f, "malformed H.264 stream: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported H.264 stream: {message}"),
            Self::ResourceLimit(message) => write!(f, "H.264 resource limit: {message}"),
        }
    }
}

impl std::error::Error for H264Error {}

pub(crate) type Res<T> = Result<T, H264Error>;

pub(crate) fn malformed(message: impl Into<String>) -> H264Error {
    H264Error::Malformed(message.into())
}

pub(crate) fn unsupported(message: impl Into<String>) -> H264Error {
    H264Error::Unsupported(message.into())
}
