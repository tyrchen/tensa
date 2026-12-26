//! Core LTX-2.5 domain types, latent geometry, sigma schedules, Ancestral Euler SDE,
//! and 3D/1D Split-RoPE frequency grid generators (`clade:DES-419`).

pub mod error;
pub mod patchify;
pub mod rope;
pub mod schedule;
pub mod types;

pub use error::LtfxError;
pub use patchify::{AudioPatchifier, VideoPatchifier};
pub use rope::{
    RopeFreqs, RopeType, generate_freq_grid_f64, precompute_1d_split_rope, precompute_3d_split_rope,
};
pub use schedule::{
    ANCESTRAL_ETA, ANCESTRAL_NOISE_SEED_OFFSET, ANCESTRAL_S_NOISE,
    ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET, DISTILLED_SIGMA_VALUES, STAGE_2_DISTILLED_SIGMA_VALUES,
    TDP_DISTILLED_SIGMA_VALUES, ancestral_euler_step_f32, apply_frame_conditioning_f32,
    euler_step_f32,
};
pub use types::{
    AudioLatentShape, DType, FrameImage, GenerationConfig, ImageConditioning, QualityPreset,
    QuantFormat, SpatioTemporalScaleFactors, VideoLatentShape,
};
