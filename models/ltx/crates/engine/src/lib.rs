//! Consolidated LTX-2.5 native audio-video generation engine (`clade:RFC-157`, `clade:DES-522`).
#![forbid(unsafe_code)]

/// Core latent shapes, patchifiers, sigma schedules, and Split-RoPE frequency grids.
pub mod core;
/// Dual-stream Audio-Video Diffusion Transformer and 1D Embeddings Connectors.
pub mod dit;
/// Gemma text encoder and FeatureExtractorV2.
pub mod gemma;
/// Native Metal / CUDA runtime, safetensors loader, and compute kernels.
pub mod metal_runtime;
/// Three-stage memory-managed generation pipeline and MP4 muxer.
pub mod pipeline;
/// ConvVideoDecoder, Spatial LatentUpsampler, AudioVaeDecoder, and BigVGAN vocoder.
pub mod vae;
