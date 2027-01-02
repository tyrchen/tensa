//! Pure-Rust FLUX.1-schnell (Apache 2.0) text-to-image & runtime `.safetensors` LoRA engine
//! built on `tensa-core` + `tensa-ops` (Apple Metal & NVIDIA CUDA).
#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod lora;
pub mod pipeline;
pub mod rope;
pub mod vae;

/// Default Hugging Face repository ID for FLUX.1-schnell (Apache 2.0).
pub const DEFAULT_MODEL_REPO: &str = "black-forest-labs/FLUX.1-schnell";

pub use config::{
    FluxConfig, ImageGenConfig, LoraSpec, SCHNELL_4STEP_SIGMAS, flux_euler_step_f32, parse_size_str,
};
pub use error::{FluxError, Result};
pub use lora::{LoraAdapter, LoraLayer, merge_loras_into_bf16};
pub use pipeline::{FluxCheckpointPaths, FluxPipeline, GeneratedImage};
pub use rope::{FluxRopeTable, precompute_flux_rope};
pub use tensa_model_kit::diffusion::{AutoencoderKlConfig, AutoencoderKlDecoder, VaeTileConfig};
pub use tensa_ops::RuntimeLoraOverlay;
pub use vae::{
    FLUX_VAE_SCALING_FACTOR, FLUX_VAE_SHIFT_FACTOR, FluxVaeSummary, group_norm_silu_chw,
    inspect_flux_vae, unpatchify_and_unscale_latent, upsample_nearest_2x_chw,
};
