//! Zero-MLX native Apple Metal AOT compute runtime for `cohere-transcribe-rs`, backed by the
//! shared `tensa-metal` GPU context and isolated `MetalLibrary` (`clade:RFC-109`, `clade:DES-405`).
//!
//! All raw `objc2-metal` FFI stays inside `tensa-metal`; this crate enforces
//! `#![forbid(unsafe_code)]`.
pub mod context;
pub mod loader;
pub mod ops;

use thiserror::Error;

#[cfg(target_os = "macos")]
include!(concat!(env!("OUT_DIR"), "/cohere_transcribe_metallib.rs"));

/// Embedded NVIDIA CUDA C++ source bundle for Cohere Transcribe 2 (NVRTC-compiled at load time).
#[cfg(feature = "cuda")]
pub const COHERE_TRANSCRIBE_CUDA_BUNDLE: tensa_core::CudaSourceBundle =
    tensa_core::CudaSourceBundle {
        name: "cohere_transcribe_kernels.cu",
        prelude_name: "common.cuh",
        prelude: tensa_ops::TENSA_CUDA_PRELUDE,
        sources: &[
            ("dense_ops.cu", include_str!("../../cuda/dense_ops.cu")),
            (
                "conformer_ops.cu",
                include_str!("../../cuda/conformer_ops.cu"),
            ),
            ("decoder_ops.cu", include_str!("../../cuda/decoder_ops.cu")),
            ("align_ops.cu", include_str!("../../cuda/align_ops.cu")),
        ],
    };

/// Errors produced by the Cohere Transcribe Metal runtime and safetensors loader.
#[derive(Debug, Error)]
pub enum MetalError {
    /// No Metal GPU device was available on this host.
    #[error("no Apple Metal GPU device found")]
    NoDevice,
    /// Failed to create or run a Metal object (queue, library, residency set, buffer, batch).
    #[error("Metal initialization failed: {0}")]
    Init(String),
    /// Requested compute pipeline/kernel was not found in the embedded `.metallib`.
    #[error("missing Metal kernel '{0}'")]
    MissingKernel(String),
    /// Safetensors header or tensor lookup error.
    #[error("safetensors error: {0}")]
    Safetensors(String),
    /// Buffer bounds or shape mismatch.
    #[error("invalid buffer/tensor shape: {0}")]
    Shape(String),
    /// Underlying I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<tensa_core::BackendError> for MetalError {
    fn from(err: tensa_core::BackendError) -> Self {
        match tensa_model_kit::runtime::classify_backend_error(err, true) {
            tensa_model_kit::runtime::BackendErrorClass::NoDevice => Self::NoDevice,
            tensa_model_kit::runtime::BackendErrorClass::MissingKernel(name) => {
                Self::MissingKernel(name)
            }
            tensa_model_kit::runtime::BackendErrorClass::Shape(msg) => Self::Shape(msg),
            tensa_model_kit::runtime::BackendErrorClass::Io(source) => Self::Io(source),
            tensa_model_kit::runtime::BackendErrorClass::Init(msg)
            | tensa_model_kit::runtime::BackendErrorClass::Execution(msg) => Self::Init(msg),
            other => Self::Init(format!("{other:?}")),
        }
    }
}

pub use context::{
    CommandBatch, DeviceContext, MetalBuffer, MetalContext, MetalResidencySet, ScratchArena,
};
pub use loader::{SafetensorsReader, WeightMatrix};
pub use ops::MetalOps;
