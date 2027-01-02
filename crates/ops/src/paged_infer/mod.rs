//! Generic paged-KV continuous-batching inference kernels (`clade:RFC-172`, `clade:DES-581`).
//!
//! [`SharedPagedInferOps<B>`] provides backend-neutral GPU/CPU dispatchers shared across
//! `tensa-lm-train`'s `ContinuousBatchEngine` on Apple Metal 2/3/4, NVIDIA CUDA (SM75/SM80+),
//! and CPU:
//! - [`SharedPagedInferOps::paged_kv_scatter_bf16`] & [`Self::paged_kv_scatter_fp8`]: scatters
//!   `[num_tokens, n_kv_heads, head_dim]` K/V states into block-paged per-layer pools `[num_blocks,
//!   n_kv_heads, BLOCK_SIZE=16, head_dim]`, skipping padded `u32::MAX` slots for zero-side-effect
//!   CUDA Graph buckets.
//! - [`SharedPagedInferOps::paged_gqa_decode_bf16`] & [`Self::paged_gqa_decode_fp8`]: 4-warp
//!   Split-KV FlashDecoding online-softmax paged GQA attention supporting `head_dim <= 256` and
//!   both bucketed decode and chunked prefill over prefix-cached blocks.
//! - [`SharedPagedInferOps::gather_rows_bf16`]: extracts final-token rows `[M, D]` from packed
//!   chunked-prefill activations `[S, D]` before `lm_head`.
//! - [`SharedPagedInferOps::argmax_rows_stage1_bf16`]: two-stage parallel GPU argmax returning `[B]
//!   u32` (zero full-vocab D2H logits transfer).
//! - [`SharedPagedInferOps::gumbel_max_rows_stage1_bf16`]: exact counter-based Philox4x32-10
//!   Gumbel-Max categorical GPU sampling for `temperature > 0` (zero full-vocab D2H transfer).
#![forbid(unsafe_code)]

mod attention;
mod params;

use std::{fmt, sync::Arc};

use tensa_core::{Backend, BackendError, KernelEncoder, KernelLibrary, Result};

pub use self::params::{
    ArgmaxRowsParams, GatherRowsParams, GumbelMaxRowsParams, PAGED_INFER_MAX_HEAD_DIM,
    PAGED_KV_BLOCK_SIZE, PAGED_SCATTER_SKIP_SLOT, PAGED_SPLITKV_MAX_SPLITS, PagedGqaDecodeParams,
    PagedGqaPrefillParams, PagedGqaSplitKvParams, PagedKvScatterParams,
    PagedQkvNormRopeScatterParams, recommended_argmax_blocks, recommended_splitkv_splits,
};

/// Pre-compiled backend-generic paged-KV continuous-batching compute pipelines.
pub struct SharedPagedInferOps<B: Backend> {
    paged_kv_scatter_bf16: B::Kernel,
    paged_kv_scatter_fp8: B::Kernel,
    paged_qkv_norm_rope_scatter_bf16: Option<B::Kernel>,
    paged_qkv_packed_norm_rope_scatter_bf16: Option<B::Kernel>,
    paged_qkv_packed_norm_rope_scatter_fp8: Option<B::Kernel>,
    paged_gqa_decode_bf16: B::Kernel,
    paged_gqa_decode_splitkv_pass1_bf16: Option<B::Kernel>,
    paged_gqa_decode_splitkv_reduce_bf16: Option<B::Kernel>,
    paged_gqa_prefill_fa2_d64_bf16: Option<B::Kernel>,
    paged_gqa_prefill_fa2_d128_bf16: Option<B::Kernel>,
    paged_gqa_prefill_fa2_d64_fp8: Option<B::Kernel>,
    paged_gqa_prefill_fa2_d128_fp8: Option<B::Kernel>,
    paged_gqa_decode_fp8: B::Kernel,
    paged_gqa_decode_splitkv_pass1_fp8: Option<B::Kernel>,
    gather_rows_bf16: B::Kernel,
    argmax_stage1_bf16: B::Kernel,
    gumbel_max_stage1_bf16: B::Kernel,
    argmax_stage2_f32: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedPagedInferOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedPagedInferOps")
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedPagedInferOps<B> {
    /// Resolves and caches all paged-inference kernels from a loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing or fails pipeline compilation.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Self::from_library_for_device(lib, false)
    }

    /// Resolves and caches all paged-inference kernels with explicit SM80+ Tensor Core FA2
    /// prefill gating (`enable_sm80_fa2` must be `true` only on SM80+ CUDA GPUs).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing or fails pipeline compilation.
    pub fn from_library_for_device(lib: &B::Library, enable_sm80_fa2: bool) -> Result<Self> {
        Ok(Self {
            paged_kv_scatter_bf16: lib.kernel("paged_kv_scatter_bf16")?,
            paged_kv_scatter_fp8: lib.kernel("paged_kv_scatter_fp8")?,
            paged_qkv_norm_rope_scatter_bf16: lib.kernel("paged_qkv_norm_rope_scatter_bf16").ok(),
            paged_qkv_packed_norm_rope_scatter_bf16: lib
                .kernel("paged_qkv_packed_norm_rope_scatter_bf16")
                .ok(),
            paged_qkv_packed_norm_rope_scatter_fp8: lib
                .kernel("paged_qkv_packed_norm_rope_scatter_fp8")
                .ok(),
            paged_gqa_decode_bf16: lib.kernel("paged_gqa_decode_bf16")?,
            paged_gqa_decode_splitkv_pass1_bf16: lib
                .kernel("paged_gqa_decode_splitkv_pass1_bf16")
                .ok(),
            paged_gqa_decode_splitkv_reduce_bf16: lib
                .kernel("paged_gqa_decode_splitkv_reduce_bf16")
                .ok(),
            paged_gqa_prefill_fa2_d64_bf16: enable_sm80_fa2
                .then(|| lib.kernel("paged_gqa_prefill_fa2_d64_bf16").ok())
                .flatten(),
            paged_gqa_prefill_fa2_d128_bf16: enable_sm80_fa2
                .then(|| lib.kernel("paged_gqa_prefill_fa2_d128_bf16").ok())
                .flatten(),
            paged_gqa_prefill_fa2_d64_fp8: enable_sm80_fa2
                .then(|| lib.kernel("paged_gqa_prefill_fa2_d64_fp8").ok())
                .flatten(),
            paged_gqa_prefill_fa2_d128_fp8: enable_sm80_fa2
                .then(|| lib.kernel("paged_gqa_prefill_fa2_d128_fp8").ok())
                .flatten(),
            paged_gqa_decode_fp8: lib.kernel("paged_gqa_decode_fp8")?,
            paged_gqa_decode_splitkv_pass1_fp8: lib
                .kernel("paged_gqa_decode_splitkv_pass1_fp8")
                .ok(),
            gather_rows_bf16: lib.kernel("paged_gather_rows_bf16")?,
            argmax_stage1_bf16: lib.kernel("paged_argmax_rows_stage1_bf16")?,
            gumbel_max_stage1_bf16: lib.kernel("paged_gumbel_max_rows_stage1_bf16")?,
            argmax_stage2_f32: lib.kernel("paged_argmax_rows_stage2_f32")?,
        })
    }

    /// Returns whether two-pass Split-KV BF16 paged GQA decode kernels are available on this
    /// backend.
    #[must_use]
    pub const fn has_splitkv_bf16(&self) -> bool {
        self.paged_gqa_decode_splitkv_pass1_bf16.is_some()
            && self.paged_gqa_decode_splitkv_reduce_bf16.is_some()
    }

    /// Returns whether two-pass Split-KV FP8 E4M3 paged GQA decode kernels are available on this
    /// backend.
    #[must_use]
    pub const fn has_splitkv_fp8(&self) -> bool {
        self.paged_gqa_decode_splitkv_pass1_fp8.is_some()
            && self.paged_gqa_decode_splitkv_reduce_bf16.is_some()
    }

    /// Returns whether the fused Q/K RMSNorm + RoPE + paged BF16 KV scatter kernel is available.
    #[must_use]
    pub const fn has_fused_qkv_norm_rope_scatter_bf16(&self) -> bool {
        self.paged_qkv_norm_rope_scatter_bf16.is_some()
    }

    /// Returns whether the fused packed-QKV (`[T, q_dim + 2 * kv_dim]`) RMSNorm + RoPE + paged
    /// BF16 KV scatter kernel is available.
    #[must_use]
    pub const fn has_fused_qkv_packed_norm_rope_scatter_bf16(&self) -> bool {
        self.paged_qkv_packed_norm_rope_scatter_bf16.is_some()
    }

    /// Returns whether the fused packed-QKV (`[T, q_dim + 2 * kv_dim]`) RMSNorm + RoPE + FP8
    /// E4M3 paged KV scatter kernel is available.
    #[must_use]
    pub const fn has_fused_qkv_packed_norm_rope_scatter_fp8(&self) -> bool {
        self.paged_qkv_packed_norm_rope_scatter_fp8.is_some()
    }

    /// Returns whether SM80+ Tensor Core paged FA2 prefill kernels (`head_dim <= 128`) are
    /// available on this device.
    #[must_use]
    pub const fn has_prefill_fa2_bf16(&self) -> bool {
        self.paged_gqa_prefill_fa2_d64_bf16.is_some()
            && self.paged_gqa_prefill_fa2_d128_bf16.is_some()
    }

    /// Returns whether SM80+ Tensor Core FP8 E4M3 paged FA2 prefill kernels (`head_dim <= 128`)
    /// are available on this device.
    #[must_use]
    pub const fn has_prefill_fa2_fp8(&self) -> bool {
        self.paged_gqa_prefill_fa2_d64_fp8.is_some()
            && self.paged_gqa_prefill_fa2_d128_fp8.is_some()
    }

    /// Gathers `out_rows` BF16 rows specified by `row_indices[0..out_rows]` from `src[total_rows,
    /// cols]` into `dst[out_rows, cols]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        row_indices: B::View<'_>,
        dst: B::View<'_>,
        params: GatherRowsParams,
    ) -> Result<()> {
        if params.out_rows == 0 || params.cols == 0 {
            return Ok(());
        }
        let cols = params.cols as usize;
        enc.set_kernel(&self.gather_rows_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, row_indices)?;
        enc.set_buffer(2, dst)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((cols, params.out_rows as usize, 1), (cols.min(256), 1, 1))
    }

    /// Two-stage parallel GPU row-wise argmax over BF16 `logits[rows, vocab_size]`, writing
    /// `out_ids[rows]` (`u32`) with deterministic lowest-index tie-breaking.
    ///
    /// `partial_vals` (`f32`) and `partial_idxs` (`u32`) must each hold at least
    /// `rows * num_blocks` elements. Caller must insert a barrier if stage 1 and stage 2 run in a
    /// concurrent command batch.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `num_blocks == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows_stage1_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        params: ArgmaxRowsParams,
    ) -> Result<()> {
        if params.rows == 0 || params.vocab_size == 0 {
            return Ok(());
        }
        if params.num_blocks == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_argmax_rows_stage1_bf16",
                reason: "num_blocks must be >= 1".to_owned(),
            });
        }
        enc.set_kernel(&self.argmax_stage1_bf16)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, partial_vals)?;
        enc.set_buffer(2, partial_idxs)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.num_blocks as usize, params.rows as usize, 1),
            (256, 1, 1),
        )
    }

    /// Stage 1 of exact GPU Philox4x32-10 Gumbel-Max categorical sampling over BF16
    /// `logits[rows, vocab_size]`. Pair with [`Self::argmax_rows_stage2_f32`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `num_blocks == 0` or `inv_temp <= 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn gumbel_max_rows_stage1_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        params: GumbelMaxRowsParams,
    ) -> Result<()> {
        if params.rows == 0 || params.vocab_size == 0 {
            return Ok(());
        }
        if params.num_blocks == 0 || !params.inv_temp.is_finite() || params.inv_temp <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_gumbel_max_rows_stage1_bf16",
                reason: format!(
                    "requires num_blocks >= 1 and finite inv_temp > 0, got num_blocks={}, \
                     inv_temp={}",
                    params.num_blocks, params.inv_temp
                ),
            });
        }
        enc.set_kernel(&self.gumbel_max_stage1_bf16)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, partial_vals)?;
        enc.set_buffer(2, partial_idxs)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.num_blocks as usize, params.rows as usize, 1),
            (256, 1, 1),
        )
    }

    /// Stage 2 final reduction over `[rows, num_blocks]` partial `(max_val, argmax_idx)` pairs into
    /// `out_ids[rows]` (`u32`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `num_blocks == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows_stage2_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_ids: B::View<'_>,
        params: ArgmaxRowsParams,
    ) -> Result<()> {
        if params.rows == 0 || params.vocab_size == 0 {
            return Ok(());
        }
        if params.num_blocks == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_argmax_rows_stage2_f32",
                reason: "num_blocks must be >= 1".to_owned(),
            });
        }
        enc.set_kernel(&self.argmax_stage2_f32)?;
        enc.set_buffer(0, partial_vals)?;
        enc.set_buffer(1, partial_idxs)?;
        enc.set_buffer(2, out_ids)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((1, params.rows as usize, 1), (256, 1, 1))
    }
}

/// Backend extension loading [`SharedPagedInferOps`] generically across CPU, Apple Metal, and
/// NVIDIA CUDA without per-backend `#[cfg]` branching in downstream inference engines.
pub trait PagedInferBackend: Backend {
    /// Loads [`SharedPagedInferOps`] bound to this compute context.
    ///
    /// # Errors
    ///
    /// Propagates shader library loading or kernel lookup errors.
    fn load_paged_infer_ops(self: &Arc<Self>) -> Result<SharedPagedInferOps<Self>>;
}

#[cfg(feature = "cpu")]
impl PagedInferBackend for tensa_cpu::CpuContext {
    fn load_paged_infer_ops(self: &Arc<Self>) -> Result<SharedPagedInferOps<Self>> {
        SharedPagedInferOps::from_library(crate::cpu::shared_cpu_library())
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl PagedInferBackend for tensa_metal::MetalContext {
    fn load_paged_infer_ops(self: &Arc<Self>) -> Result<SharedPagedInferOps<Self>> {
        let lib = crate::metal::SharedOpsLibrary::load(Arc::clone(self))?;
        SharedPagedInferOps::from_library(lib.library())
    }
}

#[cfg(feature = "cuda")]
impl PagedInferBackend for tensa_cuda::CudaContext {
    fn load_paged_infer_ops(self: &Arc<Self>) -> Result<SharedPagedInferOps<Self>> {
        let lib = crate::cuda::SharedOpsLibrary::load(Arc::clone(self))?;
        SharedPagedInferOps::from_library_for_device(lib.library(), self.caps().has_matrix_units)
    }
}
