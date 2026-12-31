//! Attention, normalization, RoPE, SwiGLU, LoRA, sparse logit biasing, and argmax+LSE dispatchers
//! for [`SharedInferOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::{
    InferArgmaxParams, InferCausalAttnParams, InferLoraDownParams, InferLoraUpAddParams,
    InferNormParams, InferPagedAttnParams, InferQkRopeParams, InferSampleCodec0Params,
    InferSampleTopKParams, InferSparseBiasParams, InferSwiGluParams, SharedInferOps,
};

impl<B: Backend> SharedInferOps<B> {
    /// Encodes single-simdgroup zero-barrier RMSNorm over `[m, d]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn rms_norm<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        y: B::View<'_>,
        params: InferNormParams,
    ) -> Result<()> {
        if params.m == 0 || params.d == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.rms_norm)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((params.m as usize, 1, 1), (32, 1, 1))
    }

    /// Encodes fused per-head QK RMSNorm + Neox RoPE + in-place KV pool scatter.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim` is not a multiple of 64 in `64..=256`.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_scatter_kv<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        rope_offsets: B::View<'_>,
        write_slots: B::View<'_>,
        q_out: B::View<'_>,
        k_pool: B::View<'_>,
        v_pool: B::View<'_>,
        params: InferQkRopeParams,
    ) -> Result<()> {
        if params.m == 0 || (params.n_heads == 0 && params.n_kv == 0) {
            return Ok(());
        }
        if params.head_dim == 0 || params.head_dim > 256 || !params.head_dim.is_multiple_of(64) {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::qk_norm_rope_scatter_kv",
                reason: format!(
                    "head_dim {} must be a multiple of 64 in 64..=256",
                    params.head_dim
                ),
            });
        }
        let half_d = (params.head_dim / 2) as usize;
        enc.set_kernel(&self.qk_norm_rope_scatter_kv)?;
        enc.set_buffer(0, qkv)?;
        enc.set_buffer(1, q_norm_w)?;
        enc.set_buffer(2, k_norm_w)?;
        enc.set_buffer(3, rope_offsets)?;
        enc.set_buffer(4, write_slots)?;
        enc.set_buffer(5, q_out)?;
        enc.set_buffer(6, k_pool)?;
        enc.set_buffer(7, v_pool)?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups(
            (
                (params.n_heads + params.n_kv) as usize,
                params.m as usize,
                1,
            ),
            (half_d, 1, 1),
        )
    }

    /// Encodes zero-copy tree-indexed / bidirectional paged GQA attention (online FP32 softmax).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if head geometry is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_attn<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k_pool: B::View<'_>,
        v_pool: B::View<'_>,
        slot_tables: B::View<'_>,
        seq_lens: B::View<'_>,
        out: B::View<'_>,
        params: InferPagedAttnParams,
    ) -> Result<()> {
        if params.m == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.n_kv == 0
            || !params.n_heads.is_multiple_of(params.n_kv)
            || params.head_dim == 0
            || params.head_dim > 128
            || !params.head_dim.is_multiple_of(4)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::paged_gqa_attn",
                reason: format!(
                    "invalid GQA geometry: n_heads={}, n_kv={}, head_dim={}",
                    params.n_heads, params.n_kv, params.head_dim
                ),
            });
        }
        enc.set_kernel(&self.paged_gqa_attn)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_pool)?;
        enc.set_buffer(2, v_pool)?;
        enc.set_buffer(3, slot_tables)?;
        enc.set_buffer(4, seq_lens)?;
        enc.set_buffer(5, out)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((params.n_heads as usize, params.m as usize, 1), (32, 1, 1))
    }

    /// Encodes 4-simdgroup split-KV contiguous causal GQA attention (`FlashDecoding`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if head geometry is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_attn<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k_pool: B::View<'_>,
        v_pool: B::View<'_>,
        out: B::View<'_>,
        params: InferCausalAttnParams,
    ) -> Result<()> {
        if params.m == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.n_kv == 0
            || !params.n_heads.is_multiple_of(params.n_kv)
            || params.head_dim == 0
            || params.head_dim > 128
            || !params.head_dim.is_multiple_of(4)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::causal_gqa_attn",
                reason: format!(
                    "invalid GQA geometry: n_heads={}, n_kv={}, head_dim={}",
                    params.n_heads, params.n_kv, params.head_dim
                ),
            });
        }
        enc.set_kernel(&self.causal_gqa_attn)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_pool)?;
        enc.set_buffer(2, v_pool)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((params.n_heads as usize, params.m as usize, 1), (128, 1, 1))
    }

    /// Encodes elementwise in-place residual add `x[i] += delta[i]` for `count` elements.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn residual_add<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        delta: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let n = count as usize;
        enc.set_kernel(&self.residual_add)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, delta)?;
        enc.set_bytes(2, &count)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes elementwise copy `dst[i] = src[i]` for `count` activation elements.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn copy<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let n = count as usize;
        enc.set_kernel(&self.copy)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &count)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes split SwiGLU (`gate = row[0..inter]`, `up = row[inter..2*inter]`).
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn swiglu_split<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        params: InferSwiGluParams,
    ) -> Result<()> {
        if params.m == 0 || params.inter == 0 {
            return Ok(());
        }
        let inter = params.inter as usize;
        enc.set_kernel(&self.swiglu_split)?;
        enc.set_buffer(0, gate_up)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((inter, params.m as usize, 1), (inter.min(256), 1, 1))
    }

    /// Encodes interleaved SwiGLU (`gate = row[2*i]`, `up = row[2*i + 1]`).
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn swiglu_interleaved<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate_up_interleaved: B::View<'_>,
        out: B::View<'_>,
        params: InferSwiGluParams,
    ) -> Result<()> {
        if params.m == 0 || params.inter == 0 {
            return Ok(());
        }
        let inter = params.inter as usize;
        enc.set_kernel(&self.swiglu_interleaved)?;
        enc.set_buffer(0, gate_up_interleaved)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((inter, params.m as usize, 1), (inter.min(256), 1, 1))
    }

    /// Encodes LoRA down-projection `low[m, r] = scale * dot(x[m], A[r])` into an FP32 buffer.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn lora_down<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        a_mat: B::View<'_>,
        low: B::View<'_>,
        params: InferLoraDownParams,
    ) -> Result<()> {
        if params.m == 0 || params.r == 0 || params.k == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.lora_down)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, a_mat)?;
        enc.set_buffer(2, low)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((params.r as usize, params.m as usize, 1), (32, 1, 1))
    }

    /// Encodes LoRA up-projection residual add `y += low @ B^T` with optional column offset/stride.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn lora_up_add<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        low: B::View<'_>,
        b_mat: B::View<'_>,
        y: B::View<'_>,
        params: InferLoraUpAddParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 || params.r == 0 {
            return Ok(());
        }
        let n = params.n as usize;
        enc.set_kernel(&self.lora_up_add)?;
        enc.set_buffer(0, low)?;
        enc.set_buffer(1, b_mat)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, params.m as usize, 1), (n.min(256), 1, 1))
    }

    /// Applies sparse additive FP32 biases to `logits[row, col]` in-place.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn apply_sparse_biases<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        entries: B::View<'_>,
        params: InferSparseBiasParams,
    ) -> Result<()> {
        if params.count == 0 || params.vocab_size == 0 {
            return Ok(());
        }
        let n = params.count as usize;
        enc.set_kernel(&self.apply_sparse_biases)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, entries)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes two-stage parallel GPU argmax over `[m, n]` logits -> `out_ids[m]`.
    ///
    /// `partial_vals` (`f32`) and `partial_idxs` (`u32`) must each hold at least
    /// `m * num_blocks` elements.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `num_blocks == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_two_stage<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_ids: B::View<'_>,
        params: InferArgmaxParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 {
            return Ok(());
        }
        if params.num_blocks == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::argmax_two_stage",
                reason: "num_blocks must be >= 1".to_owned(),
            });
        }
        enc.set_kernel(&self.argmax_stage1)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, partial_vals)?;
        enc.set_buffer(2, partial_idxs)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.num_blocks as usize, params.m as usize, 1),
            (256, 1, 1),
        )?;

        enc.set_kernel(&self.argmax_stage2)?;
        enc.set_buffer(0, partial_vals)?;
        enc.set_buffer(1, partial_idxs)?;
        enc.set_buffer(2, out_ids)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((1, params.m as usize, 1), (256, 1, 1))
    }

    /// Encodes two-stage fused GPU argmax + exact `LogSumExp` over `[m, n]` logits, writing
    /// `out_ids[m]` (`u32`) and `out_lps[m] = -ln(sum_j exp(x_j - max))` (`f32`).
    ///
    /// `partial_vals`, `partial_idxs`, and `partial_sums` must each hold at least `m * num_blocks`
    /// elements.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `num_blocks == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_lse_two_stage<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        partial_sums: B::View<'_>,
        out_ids: B::View<'_>,
        out_lps: B::View<'_>,
        params: InferArgmaxParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 {
            return Ok(());
        }
        if params.num_blocks == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::argmax_lse_two_stage",
                reason: "num_blocks must be >= 1".to_owned(),
            });
        }
        enc.set_kernel(&self.argmax_lse_stage1)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, partial_vals)?;
        enc.set_buffer(2, partial_idxs)?;
        enc.set_buffer(3, partial_sums)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(
            (params.num_blocks as usize, params.m as usize, 1),
            (256, 1, 1),
        )?;

        enc.set_kernel(&self.argmax_lse_stage2)?;
        enc.set_buffer(0, partial_vals)?;
        enc.set_buffer(1, partial_idxs)?;
        enc.set_buffer(2, partial_sums)?;
        enc.set_buffer(3, out_ids)?;
        enc.set_buffer(4, out_lps)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((1, params.m as usize, 1), (256, 1, 1))
    }

    /// Encodes single-threadgroup zero-sync GPU Top-K stochastic sampling over `[n]` logits
    /// (`n <= 4096`, `top_k <= 64`), writing the sampled token index directly into `out_id[0]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `n == 0 || n > 4096` or `top_k == 0 || top_k > 64`.
    pub fn sample_topk<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        out_id: B::View<'_>,
        params: InferSampleTopKParams,
    ) -> Result<()> {
        if params.n == 0 || params.n > 4096 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::sample_topk",
                reason: format!("vocab size n={} must be in 1..=4096", params.n),
            });
        }
        if params.top_k == 0 || params.top_k > 64 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::sample_topk",
                reason: format!("top_k={} must be in 1..=64", params.top_k),
            });
        }
        enc.set_kernel(&self.sample_topk)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, out_id)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Encodes single-threadgroup zero-sync GPU acoustic `Codec0` sampling over
    /// `logits[0..n_acoustic]` with optional `seen_bits` bitmask repetition penalty, exact Top-K,
    /// and nucleus Top-P, writing the sampled token index directly into `out_id[0]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `n_acoustic` is outside `1..=4096` or `top_k` is
    /// outside `1..=64` when stochastic (`inv_temperature > 0.0`).
    pub fn sample_codec0<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        seen_bits: B::View<'_>,
        out_id: B::View<'_>,
        params: InferSampleCodec0Params,
    ) -> Result<()> {
        if params.n_acoustic == 0 || params.n_acoustic > 4096 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::sample_codec0",
                reason: format!("n_acoustic={} must be in 1..=4096", params.n_acoustic),
            });
        }
        if params.inv_temperature > 0.0 && (params.top_k == 0 || params.top_k > 64) {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::sample_codec0",
                reason: format!("top_k={} must be in 1..=64", params.top_k),
            });
        }
        enc.set_kernel(&self.sample_codec0)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, seen_bits)?;
        enc.set_buffer(2, out_id)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }
}
