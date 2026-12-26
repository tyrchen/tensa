//! Error definitions for `ltx-core`.

use thiserror::Error;

/// Core domain error type for LTX-2.5 geometry, schedule, and configuration validation.
#[derive(Debug, Error)]
pub enum LtfxError {
    /// Invalid dimension, alignment, or shape parameter.
    #[error("invalid shape: {0}")]
    InvalidShape(String),

    /// Invalid configuration or sampling parameter.
    #[error("invalid config: {0}")]
    InvalidConfig(String),
}
