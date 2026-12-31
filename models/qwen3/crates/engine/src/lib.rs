//! Backend-generic quantized **Qwen3** inference engine (`tensa-qwen3`, `clade:DES-509`).
//!
//! Runs natively on Apple Silicon (macOS Metal 2/3/4 and iOS Metal 3.1) and NVIDIA CUDA via
//! `tensa-ops` (`SharedInferOps<B>`) with `#![forbid(unsafe_code)]` and zero tokenizer coupling:
//! - [`BidirQwen3<B>`]: unmasked bidirectional Qwen3 encoder backbone.
//! - [`CausalQwen3<B>`]: causal Qwen3 decoder with hot-mounted [`LoraAdapter<B>`], O(1) linear KV
//!   prefix caching, chunked prefill, batch 2-stage GPU `argmax` (for `k=8` PLD speculative
//!   verification), and idle `trim_memory()`.
#![forbid(unsafe_code)]

pub mod bidir;
pub mod causal;
pub mod dispatch;
pub mod embed_rerank;
pub mod error;
pub mod lora;
pub mod weights;

use std::{path::Path, sync::Arc};

pub use bidir::BidirQwen3;
pub use causal::CausalQwen3;
pub use dispatch::{compute_scratch_bytes, encode_lora_pair, encode_quant_matmul};
pub use embed_rerank::{
    DEFAULT_RERANK_INSTRUCTION, QWEN3_RERANK_SUFFIX, Qwen3EmbedBackbone, Qwen3EmbedOptions,
    Qwen3Embedder, Qwen3Pooling, Qwen3Reranker, RerankHit, format_qwen3_embed_instruction,
    format_qwen3_rerank_prefix, format_qwen3_rerank_prompt, pool_hidden_states,
    postprocess_embedding, rank_scores, yes_no_log_odds_score,
};
pub use error::{Qwen3Error, Result};
pub use lora::{LoraAdapter, LoraLayer, LoraPair, load_lora_adapter};
pub use weights::{
    LoadedQwen3Weights, QuantConfig, QuantLinear, Qwen3Config, Qwen3LayerWeights, WeightSpan,
    convert_bytes_to_f16, load_qwen3_weights, plan_f16_norm, plan_f16_norm_exact,
    plan_interleaved_gate_up, plan_quant_linear, require_quant_dims,
};

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl BidirQwen3<tensa_metal::MetalContext> {
    /// Opens the default Apple Metal device, compiles FP16 `tensa-ops` inference pipelines, and
    /// loads a bidirectional quantized Qwen3 model from `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen3Error`] if Metal initialization or weight loading fails.
    pub fn load_metal(
        model_dir: &Path,
        explicit_st_file: Option<&Path>,
        max_seq_len: usize,
    ) -> Result<Self> {
        let ctx = Arc::new(tensa_metal::MetalContext::new()?);
        let ops_lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&ctx))?;
        let ops = tensa_ops::SharedInferOps::from_library(
            ops_lib.library(),
            tensa_ops::ActivationDType::F16,
        )?;
        Self::load_with_backend(ctx, ops, model_dir, explicit_st_file, max_seq_len)
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl CausalQwen3<tensa_metal::MetalContext> {
    /// Opens the default Apple Metal device, compiles FP16 `tensa-ops` inference pipelines, and
    /// loads a causal quantized Qwen3 model from `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen3Error`] if Metal initialization or weight loading fails.
    pub fn load_metal(model_dir: &Path, max_kv_slots: usize) -> Result<Self> {
        let ctx = Arc::new(tensa_metal::MetalContext::new()?);
        Self::load_with_metal_context(ctx, model_dir, max_kv_slots)
    }

    /// Loads a causal quantized Qwen3 model onto an existing shared Apple Metal context.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen3Error`] if pipeline compilation or weight loading fails.
    pub fn load_with_metal_context(
        ctx: Arc<tensa_metal::MetalContext>,
        model_dir: &Path,
        max_kv_slots: usize,
    ) -> Result<Self> {
        let ops_lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&ctx))?;
        let ops = tensa_ops::SharedInferOps::from_library(
            ops_lib.library(),
            tensa_ops::ActivationDType::F16,
        )?;
        Self::load_with_backend(ctx, ops, model_dir, max_kv_slots)
    }
}

#[cfg(feature = "cuda")]
impl BidirQwen3<tensa_cuda::CudaContext> {
    /// Opens the default NVIDIA CUDA device, compiles FP16 `tensa-ops` inference pipelines via
    /// NVRTC, and loads a bidirectional quantized Qwen3 model from `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen3Error`] if CUDA initialization or weight loading fails.
    pub fn load_cuda(
        model_dir: &Path,
        explicit_st_file: Option<&Path>,
        max_seq_len: usize,
    ) -> Result<Self> {
        let ctx = Arc::new(<tensa_cuda::CudaContext as tensa_core::Backend>::open()?);
        let ops_lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&ctx))?;
        let ops = tensa_ops::SharedInferOps::from_library(
            ops_lib.library(),
            tensa_ops::ActivationDType::F16,
        )?;
        Self::load_with_backend(ctx, ops, model_dir, explicit_st_file, max_seq_len)
    }
}

#[cfg(feature = "cuda")]
impl CausalQwen3<tensa_cuda::CudaContext> {
    /// Opens the default NVIDIA CUDA device, compiles FP16 `tensa-ops` inference pipelines via
    /// NVRTC, and loads a causal quantized Qwen3 model from `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen3Error`] if CUDA initialization or weight loading fails.
    pub fn load_cuda(model_dir: &Path, max_kv_slots: usize) -> Result<Self> {
        let ctx = Arc::new(<tensa_cuda::CudaContext as tensa_core::Backend>::open()?);
        Self::load_with_cuda_context(ctx, model_dir, max_kv_slots)
    }

    /// Loads a causal quantized Qwen3 model onto an existing shared NVIDIA CUDA context.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen3Error`] if NVRTC compilation or weight loading fails.
    pub fn load_with_cuda_context(
        ctx: Arc<tensa_cuda::CudaContext>,
        model_dir: &Path,
        max_kv_slots: usize,
    ) -> Result<Self> {
        let ops_lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&ctx))?;
        let ops = tensa_ops::SharedInferOps::from_library(
            ops_lib.library(),
            tensa_ops::ActivationDType::F16,
        )?;
        Self::load_with_backend(ctx, ops, model_dir, max_kv_slots)
    }
}
