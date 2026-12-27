//! Pure-Rust GPU `F5-TTS` (`SWivid/F5-TTS` v1 Base) Diffusion Transformer (OT-CFM) inference
//! and LoRA fine-tuning engine on `tensa` (Metal 4 NAX & CUDA), built directly on `tensa-nn`
//! and `tensa-autograd` fused super-ops and paired with `tensa-audio-train::Vocos24k`.
#![forbid(unsafe_code)]

pub mod dit;
pub mod tokenizer;

pub use dit::{
    F5Config, F5DiT, MEL_LOG_FLOOR, PreparedRef, SampleProfile, epss_timesteps, vocos_mel_f5,
};
pub use tensa_nn::{LoraConfig, LoraLinear};
pub use tokenizer::{F5Tokenizer, normalize_zh_numbers};
