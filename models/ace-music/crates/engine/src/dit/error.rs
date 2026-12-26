//! Error definitions for `ace-music-dit` (`clade:DES-438`).

use thiserror::Error;

use crate::metal_runtime::MetalError;

/// Unified error type for `DiT` conditioning, Threefry2x32 noise, AB3 solving, and Metal dispatch.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DitError {
    /// Underlying Metal runtime error.
    #[error(transparent)]
    Metal(#[from] MetalError),

    /// Invalid tensor shape, frame count, or solver configuration.
    #[error("invalid DiT configuration or shape: {0}")]
    Shape(String),

    /// Numerical instability (NaN/Inf in ODE latent or velocity).
    #[error("numerical instability in DiT ODE solver: {0}")]
    NumericalInstability(String),

    /// Missing or invalid mandatory Layers 18–23 Audio Refiner weights (`clade:RES-186` §4.2).
    #[error("missing or invalid mandatory DiT Audio Refiner weights on layer {0}")]
    MissingRefiner(usize),
}

impl From<tensa_core::BackendError> for DitError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(MetalError::from(err))
    }
}

/// Convenience `Result` alias for `ace-music-dit`.
pub type DitResult<T> = Result<T, DitError>;
