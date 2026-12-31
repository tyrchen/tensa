//! Backend-generic FP16/BF16 inference primitives (`clade:DES-509`).
//!
//! [`SharedInferOps<B>`] provides zero-allocation, pre-compiled compute dispatchers over any
//! [`tensa_core::Backend`] (Apple Metal 2.4/3.1/4.0, iOS Metal 3.1, and NVIDIA CUDA):
//! - MLX-affine quantized embeddings (`Q4`/`Q6`/`Q8`), `M == 1` QMV (`Q3`/`Q4`/`Q6`/`Q8` + fused
//!   interleaved Gate+Up SwiGLU), zero-spill fixed-`M` (`M = 2..=8`) QMM, and hardware-tiled QMM
//! - RMSNorm, fused QK-Norm + Neox RoPE + KV pool scatter, zero-copy tree-paged GQA attention,
//!   4-simdgroup split-KV causal GQA attention (`FlashDecoding`)
//! - SwiGLU (split & interleaved), low-rank LoRA down/up-add with arbitrary column stride/offset,
//!   in-place sparse logit biasing, and two-stage parallel GPU argmax / argmax+LogSumExp
#![forbid(unsafe_code)]

mod attn_lora;
mod params;
mod quant;

use std::fmt;

pub use params::*;
use tensa_core::{Backend, KernelLibrary, Result};

/// Pre-compiled backend-generic FP16 or BF16 inference compute pipelines.
///
/// All kernels are resolved once in [`Self::from_library`] and stored directly in struct fields so
/// hot-path dispatches perform zero allocations, zero locks, and zero string lookups.
pub struct SharedInferOps<B: Backend> {
    dtype: ActivationDType,
    // Quantized embeddings
    pub(crate) embed_q4: B::Kernel,
    pub(crate) embed_q6: B::Kernel,
    pub(crate) embed_q8: B::Kernel,
    // M == 1 QMV
    pub(crate) qmv_3b: B::Kernel,
    pub(crate) qmv_4b: B::Kernel,
    pub(crate) qmv_6b: B::Kernel,
    pub(crate) qmv_8b: B::Kernel,
    pub(crate) qmv_narrow_4b: B::Kernel,
    pub(crate) qmv_gate_up_3b: B::Kernel,
    pub(crate) qmv_gate_up_4b: B::Kernel,
    // M = 2..=8 zero-spill QMM (index `m - 2`)
    pub(crate) qmm_m_3b: [B::Kernel; 7],
    pub(crate) qmm_m_4b: [B::Kernel; 7],
    pub(crate) qmm_m_6b: [B::Kernel; 7],
    pub(crate) qmm_m_8b: [B::Kernel; 7],
    pub(crate) qmm_gate_up_m_3b: [B::Kernel; 7],
    pub(crate) qmm_gate_up_m_4b: [B::Kernel; 7],
    // Hardware-tiled QMM (`BM=32, BN=32`)
    pub(crate) qmm_tiled_3b: B::Kernel,
    pub(crate) qmm_tiled_4b: B::Kernel,
    pub(crate) qmm_tiled_6b: B::Kernel,
    pub(crate) qmm_tiled_8b: B::Kernel,
    // Attention, norms, activations, LoRA, sparse bias, argmax+LSE
    pub(crate) rms_norm: B::Kernel,
    pub(crate) qk_norm_rope_scatter_kv: B::Kernel,
    pub(crate) paged_gqa_attn: B::Kernel,
    pub(crate) causal_gqa_attn: B::Kernel,
    pub(crate) residual_add: B::Kernel,
    pub(crate) copy: B::Kernel,
    pub(crate) swiglu_split: B::Kernel,
    pub(crate) swiglu_interleaved: B::Kernel,
    pub(crate) lora_down: B::Kernel,
    pub(crate) lora_up_add: B::Kernel,
    pub(crate) apply_sparse_biases: B::Kernel,
    pub(crate) argmax_stage1: B::Kernel,
    pub(crate) argmax_stage2: B::Kernel,
    pub(crate) argmax_lse_stage1: B::Kernel,
    pub(crate) argmax_lse_stage2: B::Kernel,
    pub(crate) sample_topk: B::Kernel,
    pub(crate) sample_codec0: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedInferOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedInferOps")
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
    }
}

fn load_m_family<B: Backend>(
    lib: &B::Library,
    prefix: &str,
    bits: u32,
    suffix: &str,
) -> Result<[B::Kernel; 7]> {
    Ok([
        lib.kernel(&format!("{prefix}_m2_{bits}b_{suffix}"))?,
        lib.kernel(&format!("{prefix}_m3_{bits}b_{suffix}"))?,
        lib.kernel(&format!("{prefix}_m4_{bits}b_{suffix}"))?,
        lib.kernel(&format!("{prefix}_m5_{bits}b_{suffix}"))?,
        lib.kernel(&format!("{prefix}_m6_{bits}b_{suffix}"))?,
        lib.kernel(&format!("{prefix}_m7_{bits}b_{suffix}"))?,
        lib.kernel(&format!("{prefix}_m8_{bits}b_{suffix}"))?,
    ])
}

impl<B: Backend> SharedInferOps<B> {
    /// Resolves and caches all inference compute pipelines for `dtype` (`F16` or `Bf16`) from an
    /// already-loaded `tensa-ops` kernel library.
    ///
    /// # Errors
    ///
    /// Returns [`tensa_core::BackendError`] if any required kernel is missing from `lib` or fails
    /// pipeline compilation.
    pub fn from_library(lib: &B::Library, dtype: ActivationDType) -> Result<Self> {
        let s = dtype.kernel_suffix();
        Ok(Self {
            dtype,
            embed_q4: lib.kernel(&format!("infer_embed_lookup_q4_{s}"))?,
            embed_q6: lib.kernel(&format!("infer_embed_lookup_q6_{s}"))?,
            embed_q8: lib.kernel(&format!("infer_embed_lookup_q8_{s}"))?,
            qmv_3b: lib.kernel(&format!("infer_qmv_affine_3b_{s}"))?,
            qmv_4b: lib.kernel(&format!("infer_qmv_affine_4b_{s}"))?,
            qmv_6b: lib.kernel(&format!("infer_qmv_affine_6b_{s}"))?,
            qmv_8b: lib.kernel(&format!("infer_qmv_affine_8b_{s}"))?,
            qmv_narrow_4b: lib.kernel(&format!("infer_qmv_narrow_4b_{s}"))?,
            qmv_gate_up_3b: lib.kernel(&format!("infer_qmv_gate_up_swiglu_3b_{s}"))?,
            qmv_gate_up_4b: lib.kernel(&format!("infer_qmv_gate_up_swiglu_4b_{s}"))?,
            qmm_m_3b: load_m_family::<B>(lib, "infer_qmm", 3, s)?,
            qmm_m_4b: load_m_family::<B>(lib, "infer_qmm", 4, s)?,
            qmm_m_6b: load_m_family::<B>(lib, "infer_qmm", 6, s)?,
            qmm_m_8b: load_m_family::<B>(lib, "infer_qmm", 8, s)?,
            qmm_gate_up_m_3b: load_m_family::<B>(lib, "infer_qmm_gate_up", 3, s)?,
            qmm_gate_up_m_4b: load_m_family::<B>(lib, "infer_qmm_gate_up", 4, s)?,
            qmm_tiled_3b: lib.kernel(&format!("infer_qmm_tiled_3b_{s}"))?,
            qmm_tiled_4b: lib.kernel(&format!("infer_qmm_tiled_4b_{s}"))?,
            qmm_tiled_6b: lib.kernel(&format!("infer_qmm_tiled_6b_{s}"))?,
            qmm_tiled_8b: lib.kernel(&format!("infer_qmm_tiled_8b_{s}"))?,
            rms_norm: lib.kernel(&format!("infer_rms_norm_{s}"))?,
            qk_norm_rope_scatter_kv: lib.kernel(&format!("infer_qk_norm_rope_scatter_kv_{s}"))?,
            paged_gqa_attn: lib.kernel(&format!("infer_paged_gqa_attn_{s}"))?,
            causal_gqa_attn: lib.kernel(&format!("infer_causal_gqa_attn_{s}"))?,
            residual_add: lib.kernel(&format!("infer_residual_add_{s}"))?,
            copy: lib.kernel(&format!("infer_copy_{s}"))?,
            swiglu_split: lib.kernel(&format!("infer_swiglu_split_{s}"))?,
            swiglu_interleaved: lib.kernel(&format!("infer_swiglu_interleaved_{s}"))?,
            lora_down: lib.kernel(&format!("infer_lora_down_{s}"))?,
            lora_up_add: lib.kernel(&format!("infer_lora_up_add_{s}"))?,
            apply_sparse_biases: lib.kernel(&format!("infer_apply_sparse_biases_{s}"))?,
            argmax_stage1: lib.kernel(&format!("infer_argmax_stage1_{s}"))?,
            argmax_stage2: lib.kernel("infer_argmax_stage2_f32")?,
            argmax_lse_stage1: lib.kernel(&format!("infer_argmax_lse_stage1_{s}"))?,
            argmax_lse_stage2: lib.kernel("infer_argmax_lse_stage2_f32")?,
            sample_topk: lib.kernel(&format!("infer_sample_topk_{s}"))?,
            sample_codec0: lib.kernel(&format!("infer_sample_codec0_{s}"))?,
        })
    }

    /// Activation dtype (`F16` or `Bf16`) bound to this dispatcher instance.
    #[must_use]
    pub const fn dtype(&self) -> ActivationDType {
        self.dtype
    }
}
