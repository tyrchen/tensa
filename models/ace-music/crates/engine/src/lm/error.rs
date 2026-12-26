//! Error definitions for `ace-music-lm` (`clade:DES-438`).

use thiserror::Error;

use crate::{core::CoreError, metal_runtime::MetalError};

/// Unified error type for Looped Qwen3.5-2B LM execution, sampling, stage FSM, and `DSpark`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LmError {
    /// Underlying core domain or configuration error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Underlying native Metal runtime error.
    #[error(transparent)]
    Metal(#[from] MetalError),

    /// Numerical instability detected (NaN/Inf logits or zero total sampling mass).
    #[error("numerical instability during LM decoding: {0}")]
    NumericalInstability(String),

    /// Stage `<think>` YAML metadata could not be parsed after retries.
    #[error("plan stage YAML parse error: {0}")]
    PlanParse(String),

    /// Sequence length exceeded `LM_CONTEXT_LIMIT` (24,576 tokens).
    #[error("LM context length exceeded: {current} > {limit}")]
    ContextOverflow {
        /// Attempted sequence length.
        current: usize,
        /// Configured context limit.
        limit: usize,
    },

    /// Model configuration or checkpoint weights are incompatible.
    #[error("invalid LM configuration: {0}")]
    Config(String),
}

impl From<tensa_core::BackendError> for LmError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(MetalError::from(err))
    }
}

/// Convenience `Result` alias for `ace-music-lm`.
pub type LmResult<T> = Result<T, LmError>;
