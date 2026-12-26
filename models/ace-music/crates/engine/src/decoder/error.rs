//! Error definitions for `ace-music-decoder` (`clade:DES-438`).

use thiserror::Error;

use crate::metal_runtime::MetalError;

/// Unified error type for EAR-VAE2 2D decoding, centered iSTFT, and BS.1770 mastering.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DecoderError {
    /// Underlying Metal runtime failure.
    #[error(transparent)]
    Metal(#[from] MetalError),

    /// Invalid audio tensor shape, frame count, or parameter.
    #[error("invalid decoder shape or parameter: {0}")]
    Shape(String),

    /// FFT / iSTFT transform error.
    #[error("iSTFT execution error: {0}")]
    Istft(String),

    /// Output WAV/PCM serialization I/O error.
    #[error("audio write error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<tensa_core::BackendError> for DecoderError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(MetalError::from(err))
    }
}

/// Convenience `Result` alias for `ace-music-decoder`.
pub type DecoderResult<T> = Result<T, DecoderError>;
