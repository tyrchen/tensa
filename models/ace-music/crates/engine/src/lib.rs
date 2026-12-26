//! Consolidated ACE-Music-V1-Flash music generation engine (`clade:RFC-157`, `clade:DES-522`).
#![forbid(unsafe_code)]

/// Domain types, configuration, validation, and model manifest contracts.
pub mod core;
/// EAR-VAE2 2D spectrogram decoder, iSTFT, and BS.1770 mastering.
pub mod decoder;
/// 2B Flow-Matching DiT, Threefry2x32 noise, and AB3 solver.
pub mod dit;
/// Looped Qwen3.5-2B language model, GDN state manager, and sampler.
pub mod lm;
/// Native Apple Metal / CUDA runtime, arena allocator, and compute kernels.
pub mod metal_runtime;
/// Streaming & whole-song orchestration pipeline and `MusicActor`.
pub mod pipeline;
