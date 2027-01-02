//! Backend-generic **Qwen3** inference facade (`tensa-qwen3`, `clade:DES-509`) consolidated onto
//! [`tensa_model_kit::BlueprintDecoderModel`].
#![forbid(unsafe_code)]

pub mod bidir;
pub mod causal;
pub mod embed_rerank;
pub mod error;
pub mod weights;

use std::{path::Path, sync::Arc};

pub use bidir::BidirQwen3;
pub use causal::CausalQwen3;
pub use embed_rerank::{
    DEFAULT_RERANK_INSTRUCTION, QWEN3_RERANK_SUFFIX, Qwen3EmbedBackbone, Qwen3EmbedOptions,
    Qwen3Embedder, Qwen3Pooling, Qwen3Reranker, RerankHit, format_qwen3_embed_instruction,
    format_qwen3_rerank_prefix, format_qwen3_rerank_prompt, pool_hidden_states,
    postprocess_embedding, rank_scores, yes_no_log_odds_score,
};
pub use error::{Qwen3Error, Result};
pub use tensa_model_kit::blueprint::{BlueprintLoraOverlay, BlueprintLoraTarget};
pub use weights::{
    QuantConfig, QuantLinear, Qwen3Config, WeightSpan, convert_bytes_to_f16, plan_f16_norm,
    plan_f16_norm_exact, plan_quant_linear, require_quant_dims,
};

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl BidirQwen3<tensa_metal::MetalContext> {
    /// Loads a bidirectional Qwen3 model on the default Apple Metal device.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] on Metal or weight loading failure.
    pub fn load_metal(
        model_dir: &Path,
        explicit_st_file: Option<&Path>,
        max_seq_len: usize,
    ) -> Result<Self> {
        Self::load_from_dir(
            Arc::new(tensa_metal::MetalContext::new()?),
            model_dir,
            explicit_st_file,
            max_seq_len,
        )
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl CausalQwen3<tensa_metal::MetalContext> {
    /// Loads a causal Qwen3 model on the default Apple Metal device.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] on Metal or weight loading failure.
    pub fn load_metal(model_dir: &Path, max_kv_slots: usize) -> Result<Self> {
        Self::load_with_metal_context(
            Arc::new(tensa_metal::MetalContext::new()?),
            model_dir,
            max_kv_slots,
        )
    }

    /// Loads a causal Qwen3 model onto an existing shared Apple Metal context.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] on pipeline compilation or weight loading failure.
    pub fn load_with_metal_context(
        ctx: Arc<tensa_metal::MetalContext>,
        model_dir: &Path,
        max_kv_slots: usize,
    ) -> Result<Self> {
        Self::load_from_dir(ctx, model_dir, max_kv_slots)
    }
}

#[cfg(feature = "cuda")]
impl BidirQwen3<tensa_cuda::CudaContext> {
    /// Loads a bidirectional Qwen3 model on the default NVIDIA CUDA device.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] on CUDA or weight loading failure.
    pub fn load_cuda(
        model_dir: &Path,
        explicit_st_file: Option<&Path>,
        max_seq_len: usize,
    ) -> Result<Self> {
        Self::load_from_dir(
            Arc::new(<tensa_cuda::CudaContext as tensa_core::Backend>::open()?),
            model_dir,
            explicit_st_file,
            max_seq_len,
        )
    }
}

#[cfg(feature = "cuda")]
impl CausalQwen3<tensa_cuda::CudaContext> {
    /// Loads a causal Qwen3 model on the default NVIDIA CUDA device.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] on CUDA or weight loading failure.
    pub fn load_cuda(model_dir: &Path, max_kv_slots: usize) -> Result<Self> {
        Self::load_with_cuda_context(
            Arc::new(<tensa_cuda::CudaContext as tensa_core::Backend>::open()?),
            model_dir,
            max_kv_slots,
        )
    }

    /// Loads a causal Qwen3 model onto an existing shared NVIDIA CUDA context.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] on NVRTC compilation or weight loading failure.
    pub fn load_with_cuda_context(
        ctx: Arc<tensa_cuda::CudaContext>,
        model_dir: &Path,
        max_kv_slots: usize,
    ) -> Result<Self> {
        Self::load_from_dir(ctx, model_dir, max_kv_slots)
    }
}
