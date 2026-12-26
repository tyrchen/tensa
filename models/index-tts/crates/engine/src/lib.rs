#![forbid(unsafe_code)]
//! IndexTTS-2.5 native Metal/CUDA speech synthesis, voice cloning, and speech director engine
//! (`clade:RFC-157`).

/// IndexTTS-2.5 inference engine and DSP/frontend library.
pub mod core;
/// Validated speech controls and optional pacing annotation director.
pub mod director;
/// Native Metal/CUDA AOT runtime, unified-memory arena, safetensors/GGUF loader, and compute
/// kernels.
pub mod metal_runtime;
