#![forbid(unsafe_code)]
//! Unlimited-SVG native Metal/CUDA image-to-SVG vectorization engine (`clade:RFC-157`).

/// Domain types, image preprocessing, and SVG extraction/validation.
pub mod core;
/// End-to-end Unlimited-SVG image-to-SVG inference engine.
pub mod engine;
/// Native Metal/CUDA AOT runtime, static arena allocator, safetensors loader, and fused Vision +
/// MoE kernels.
pub mod metal_runtime;

pub use engine::*;
