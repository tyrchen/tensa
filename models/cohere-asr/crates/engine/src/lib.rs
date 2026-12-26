#![forbid(unsafe_code)]
//! Cohere Transcribe 2.0 native Metal/CUDA speech-to-text, verbatim/clean filler diffing,
//! and word-level forced alignment engine (`clade:RFC-157`).

/// Audio frontend, Viterbi CTC + boundary DP alignment, filler diffing, and subtitle export.
pub mod core;
/// End-to-end Cohere Transcribe 2.0 speech-to-text and alignment engine.
pub mod engine;
/// Native Metal/CUDA runtime, static arena allocator, safetensors loader, and fused compute
/// kernels.
pub mod metal_runtime;

pub use engine::*;
