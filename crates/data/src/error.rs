//! Domain error types for `tensa-data` (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use thiserror::Error;

/// Fallible result type for dataset and dataloader operations.
pub type Result<T> = std::result::Result<T, DataError>;

/// Errors returned by `tensa-data`.
#[derive(Debug, Error)]
pub enum DataError {
    /// Filesystem I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// JSONL parsing failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Image decoding failure.
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),

    /// WAV audio decoding failure.
    #[error("wav error: {0}")]
    Wav(#[from] hound::Error),

    /// Index out of bounds or invalid dataset configuration.
    #[error("data error: {0}")]
    InvalidData(String),

    /// Lance columnar storage or Arrow conversion failure.
    #[cfg(feature = "lance")]
    #[error("lance error: {0}")]
    Lance(String),
}
