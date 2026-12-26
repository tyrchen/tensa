//! Consolidated Wan 2.2 FP8 / TI2V-5B native video generation engine (`clade:RFC-157`,
//! `clade:DES-522`).
#![forbid(unsafe_code)]

/// Core configs, FlowMatch scheduler, 3D RoPE, FP8/LoRA loader, and shared kernels.
pub mod core;
/// 3D Diffusion Transformer with RoPE-3D, AdaLN-Zero, and MoE dual-expert switching.
pub mod dit;
/// End-to-end T2V / I2V generation pipeline, checkpoint discovery, and MP4 muxer.
pub mod pipeline;
/// UMT5-XXL text encoder and tokenizer.
pub mod umt5;
/// Causal 3D VAE encoder/decoder.
pub mod vae;
