//! Backend-generic **Qwen3-ASR** inference engine (`tensa-qwen3-asr`, `clade:DES-509`).
//!
//! Runs the complete `Qwen3-ASR` stack (`AuT` 3-layer Conv2d + Windowed `AudioTower` + Qwen3 Text
//! Decoder + Dual-Path Audio/Decoder `LoRA` + L1/L2 Incremental Audio & KV Prefix Cache + Sparse
//! GPU Logit Biasing + Fused GPU `argmax + LogSumExp`) across Apple Silicon (macOS Metal 2/3/4,
//! iOS Metal 3.1) and NVIDIA CUDA with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

pub mod audio;
pub mod config;
pub mod decoder;
mod decoder_types;
pub mod engine;
pub mod error;
pub mod train_spec;
mod weights;

use std::{path::Path, sync::Arc};

pub use audio::AsrAudioCache;
pub use config::{
    AsrAudioConfig, AsrQuantConfig, AsrTextConfig, AsrVoiceConfig, asr_feat_out_len,
    build_sinusoidal_pos_emb_f16,
};
pub use engine::Qwen3Asr;
pub use error::{AsrError, Result};
pub use train_spec::Qwen3AsrDualSiteSpec;

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl Qwen3Asr<tensa_metal::MetalContext> {
    /// Opens the default Apple Metal device, compiles FP16 `tensa-ops` inference & audio
    /// pipelines, and loads a quantized `Qwen3-ASR` voice pack from `dir`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError`] if Metal initialization or weight loading fails.
    pub fn load_metal(dir: &Path, max_kv_slots: usize) -> Result<Self> {
        let ctx = Arc::new(tensa_metal::MetalContext::new()?);
        let ops_lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&ctx))?;
        let infer_ops = tensa_ops::SharedInferOps::from_library(
            ops_lib.library(),
            tensa_ops::ActivationDType::F16,
        )?;
        let audio_ops = tensa_ops::SharedAudioInferOps::from_library(
            ops_lib.library(),
            tensa_ops::ActivationDType::F16,
        )?;
        Self::load_with_backend(ctx, infer_ops, audio_ops, dir, max_kv_slots)
    }
}

#[cfg(feature = "cuda")]
impl Qwen3Asr<tensa_cuda::CudaContext> {
    /// Opens the default NVIDIA CUDA device, compiles FP16 `tensa-ops` inference & audio
    /// pipelines via NVRTC, and loads a quantized `Qwen3-ASR` voice pack from `dir`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError`] if CUDA initialization or weight loading fails.
    pub fn load_cuda(dir: &Path, max_kv_slots: usize) -> Result<Self> {
        let ctx = Arc::new(<tensa_cuda::CudaContext as tensa_core::Backend>::open()?);
        let ops_lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&ctx))?;
        let infer_ops = tensa_ops::SharedInferOps::from_library(
            ops_lib.library(),
            tensa_ops::ActivationDType::F16,
        )?;
        let audio_ops = tensa_ops::SharedAudioInferOps::from_library(
            ops_lib.library(),
            tensa_ops::ActivationDType::F16,
        )?;
        Self::load_with_backend(ctx, infer_ops, audio_ops, dir, max_kv_slots)
    }
}
