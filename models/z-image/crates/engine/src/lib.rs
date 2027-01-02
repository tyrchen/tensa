//! Native backend-generic **Z-Image-Turbo** (Tongyi-MAI 6B S3-DiT) image generation engine
//! (`tensa-z-image`, `clade:RFC-176`, `clade:DES-604`).
//!
//! Runs natively across Apple Silicon Metal (Metal 2/3/4 NAX), NVIDIA CUDA (SM75+ Tensor Cores),
//! and host CPU with `#![forbid(unsafe_code)]` and zero custom shaders by composing:
//! - [`tensa_ops::SharedDiffusionOps`] (`timestep_sinusoidal_embed_f32`, `adaln_modulate_bf16`,
//!   `gated_residual_add_bf16`, `rope_nd_bf16`), [`tensa_ops::SharedTrainOps`],
//!   [`tensa_ops::SharedGgufOps`], and [`tensa_ops::SharedQuantOps`].
//! - [`tensa_model_kit::diffusion`] (`FlowMatchEulerScheduler`, `FlowMatchConfig`, `DiTConfig`,
//!   `InProcessConditioner`, `apply_cfg`, `try_build_2d_patch_positions`).
//! - [`tensa_model_kit::ModelWeightLoader::open_auto`] (SafeTensors BF16/F16/F32, 2D Block-FP8
//!   `128x128`, MLX affine Q4/Q8, and native packed GGUF).
//! - [`tensa_model_kit::BlueprintDecoderModel`] wrapped as [`Qwen3TextConditioner`] for in-process
//!   prompt conditioning.
#![forbid(unsafe_code)]

pub mod conditioner;
pub mod config;
pub mod dit;
pub mod error;
pub mod ops;
pub mod pipeline;
pub mod vae;
pub mod weights;

pub use conditioner::{PrecomputedConditioner, Qwen3TextConditioner};
pub use config::{
    MAX_GEN_STEPS, MAX_IMAGE_SIDE_PX, VAE_SPATIAL_SCALE, ZImageConfig, ZImageGenOptions,
};
pub use dit::{
    ZImageTransformer, build_z_image_positions, patchify_latent_f32, unpatchify_latent_f32,
};
pub use error::{Result, ZImageError};
pub use ops::ZImageOps;
pub use pipeline::{ZImageOutput, ZImagePipeline, sample_gaussian_latent};
pub use tensa_model_kit::diffusion::{AutoencoderKlConfig, AutoencoderKlDecoder, VaeTileConfig};
pub use vae::{
    LatentVaeDecoder, LinearPreviewVaeDecoder, Z_IMAGE_VAE_SCALING_FACTOR,
    Z_IMAGE_VAE_SHIFT_FACTOR, ZImageRgb, unscale_latent_inplace,
};
pub use weights::{
    AdaLnChunks, ZImageAdaLnModulation, ZImageBlockWeights, ZImageCaptionEmbedderWeights,
    ZImageFinalLayerWeights, ZImageLinear, ZImageLinearLayer, ZImageTimestepEmbedderWeights,
    ZImageTransformerWeights,
};
