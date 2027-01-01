//! Reusable DiT / Flow-Matching diffusion pipeline toolkit (`clade:RFC-176`, `clade:DES-603`).
//!
//! Consolidates the non-model-specific diffusion scheduling, guidance, configuration,
//! in-process text conditioning, and 2D/3D rotary grid primitives shared across image and video
//! DiT engines (`FLUX.2`, `Z-Image-Turbo`, `Qwen-Image`, `SD3.5`, `Wan`, `LTX`):
//! - [`scheduler`]: [`FlowMatchEulerScheduler`], [`FlowMatchConfig`], [`DiffusionGuidanceConfig`],
//!   [`compute_flux_time_shift`], [`apply_time_shift`], [`apply_exp_time_shift`], [`apply_cfg`],
//!   and [`add_noise`].
//! - [`dit`]: [`DiTConfig`], [`ConditioningEmbeddings`], [`InProcessConditioner`],
//!   [`build_2d_patch_positions`], [`build_3d_video_positions`], [`try_build_2d_patch_positions`],
//!   and [`try_build_3d_video_positions`].
#![forbid(unsafe_code)]

pub mod dit;
pub mod scheduler;
pub mod vae;

pub use dit::{
    ConditioningEmbeddings, DiTConfig, InProcessConditioner, build_2d_patch_positions,
    build_3d_video_positions, try_build_2d_patch_positions, try_build_3d_video_positions,
};
pub use scheduler::{
    DiffusionGuidanceConfig, FlowMatchConfig, FlowMatchEulerScheduler, add_noise, apply_cfg,
    apply_exp_time_shift, apply_time_shift, compute_flux_time_shift,
};
pub use vae::{
    AutoencoderKlConfig, AutoencoderKlDecoder, DEFAULT_VAE_SCALING_FACTOR,
    DEFAULT_VAE_SHIFT_FACTOR, VaeTileConfig,
};
