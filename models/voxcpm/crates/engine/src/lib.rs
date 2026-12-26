#![forbid(unsafe_code)]
//! VoxCPM2 native Metal/CUDA text-to-speech and voice cloning engine (`clade:RFC-157`).

/// VoxCPM2 inference engine, streaming synthesis, voice cloning, and audio DSP.
pub mod core;
/// Native Metal/CUDA AOT runtime, unified-memory arena, safetensors loader, and compute kernels.
pub mod metal_runtime;

pub use core::*;
