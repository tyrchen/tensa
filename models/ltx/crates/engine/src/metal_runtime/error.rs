//! Error types for `ltx-metal-runtime`.

use thiserror::Error;

/// Errors returned by Apple Metal device setup, buffer allocation, safetensors loading,
/// and GPU kernel dispatch.
#[derive(Debug, Error)]
pub enum MetalError {
    /// No Metal GPU device available on this host.
    #[error("no Metal GPU device available")]
    NoDevice,

    /// Metal device, queue, library, or pipeline initialization failure.
    #[error("metal init error: {0}")]
    Init(String),

    /// Requested shader kernel function was not found in the embedded `.metallib`.
    #[error("missing Metal kernel function: {0}")]
    MissingKernel(String),

    /// Command buffer execution failed on the GPU.
    #[error("metal execution error: {0}")]
    Execution(String),

    /// Invalid tensor dimensions, alignment, or buffer slice bounds.
    #[error("metal shape/bounds error: {0}")]
    Shape(String),

    /// Malformed or incompatible `.safetensors` / `.comfy_quant` checkpoint.
    #[error("safetensors error: {0}")]
    Safetensors(String),

    /// Underlying filesystem I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<tensa_core::BackendError> for MetalError {
    fn from(err: tensa_core::BackendError) -> Self {
        match tensa_model_kit::runtime::classify_backend_error(err, false) {
            tensa_model_kit::runtime::BackendErrorClass::NoDevice => Self::NoDevice,
            tensa_model_kit::runtime::BackendErrorClass::Init(msg) => Self::Init(msg),
            tensa_model_kit::runtime::BackendErrorClass::MissingKernel(msg) => {
                Self::MissingKernel(msg)
            }
            tensa_model_kit::runtime::BackendErrorClass::Execution(msg) => Self::Execution(msg),
            tensa_model_kit::runtime::BackendErrorClass::Shape(msg) => Self::Shape(msg),
            tensa_model_kit::runtime::BackendErrorClass::Io(source) => Self::Io(source),
            other => Self::Execution(format!("{other:?}")),
        }
    }
}
