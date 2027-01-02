//! Core backend-neutral BF16 transformer, activation, norm, RoPE, and attention dispatchers.
#![forbid(unsafe_code)]

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{
        ActiveKernel, BufferSlice, MovieRollGpu, ScopedBatch, SharedBuffer,
        ops::{Scalar, to_u32, u32s},
    },
};

impl MovieRollGpu {
    /// Selects the optimal FlashAttention-2 or scalar attention pipeline & grid for `sdpa_bf16`
    /// and `causal_gqa_bf16`.
    #[allow(clippy::too_many_arguments)]
    fn select_fa2<'a>(
        &'a self,
        q_len: usize,
        min_len: usize,
        heads: usize,
        head_dim: usize,
        scalar: &'a ActiveKernel,
        #[cfg(feature = "cuda")] fa2_d64: &'a ActiveKernel,
        #[cfg(feature = "cuda")] fa2_d128: &'a ActiveKernel,
        #[cfg(all(target_os = "macos", not(feature = "cuda")))] fa2_metal: &'a ActiveKernel,
        #[cfg(all(target_os = "macos", not(feature = "cuda")))] fa2_nax: Option<&'a ActiveKernel>,
    ) -> (&'a ActiveKernel, (usize, usize, usize)) {
        #[cfg(feature = "cuda")]
        if self.rt.compute_capability() >= (8, 0) && min_len >= 16 {
            let p = if head_dim <= 64 { fa2_d64 } else { fa2_d128 };
            return (p, (heads, q_len.div_ceil(64), 1));
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        if min_len >= 16 {
            if let Some(nax) = fa2_nax {
                return (nax, (heads, q_len.div_ceil(64), 1));
            }
            if head_dim == 64 || head_dim == 128 {
                return (fa2_metal, (heads, q_len.div_ceil(32), 1));
            }
        }
        (scalar, (q_len, heads, 1))
    }

    /// Executes `Y[M, N] = X[M, K] @ W[N, K]^T + bias` in BF16 via `SharedBf16Ops` Tensor Cores.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        w: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        Ok(self.ops.linear_bf16(batch, x, w, bias, y, m, k, n, true)?)
    }

    /// Dispatches BF16 token embedding lookup via `SharedBf16Ops`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_bf16(
        &self,
        batch: &ScopedBatch,
        ids: BufferSlice<'_>,
        weight: &SharedBuffer,
        out: BufferSlice<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
    ) -> Result<()> {
        Ok(self
            .ops
            .embed_lookup_bf16(batch, ids, weight, out, seq_len, embed_dim, vocab_size, 1.0)?)
    }

    /// Dispatches per-row BF16 RMSNorm via `SharedBf16Ops`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        y: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        Ok(self
            .ops
            .rmsnorm_bf16(batch, x, weight, y, rows, d_dim, eps)?)
    }

    /// Dispatches per-head QK-RMSNorm over `[rows, head_dim]` via `SharedBf16Ops`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_head_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || head_dim == 0 {
            return Ok(());
        }
        Ok(self
            .ops
            .rmsnorm_bf16_slices(batch, x, weight, out, rows, head_dim, eps)?)
    }

    /// Dispatches elementwise SwiGLU `out = silu(gate) * up` via `SharedBf16Ops`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on dispatch error.
    pub fn swiglu_bf16(
        &self,
        batch: &ScopedBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        Ok(self.ops.swiglu_bf16(batch, gate, up, out, count)?)
    }

    /// Dispatches elementwise `out = silu(x)` via `SharedBf16Ops`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on dispatch error.
    pub fn silu_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        Ok(self.ops.silu_bf16(batch, x, out, count)?)
    }

    /// Dispatches elementwise GEGLU `out = gelu_tanh(gate) * up` for ByT5 FFN.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    pub fn geglu_bf16(
        &self,
        batch: &ScopedBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let t_u = to_u32(total, "total")?;
        self.dispatch_1d(batch, &self.geglu_bf16, total, &[gate, up, out], &[t_u]);
        Ok(())
    }

    /// Dispatches elementwise BF16 add `out = a + b` via `SharedBf16Ops`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    pub fn add_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        out: BufferSlice<'_>,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        Ok(self.ops.add_scaled_bf16(batch, a, b, out, 1.0, total)?)
    }

    /// Copies `total` BF16 elements from `src` to `dst` on device via `tensa-ops`
    /// `infer_copy_bf16`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    pub fn copy_bf16(
        &self,
        batch: &ScopedBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let t_u = to_u32(total, "total")?;
        self.dispatch_1d(batch, &self.copy_bf16, total, &[src, dst], &[t_u]);
        Ok(())
    }

    /// Dispatches affine LayerNorm over `[rows, dim]` BF16 via `tensa-ops`
    /// `audio_infer_layer_norm_bf16` (1-warp zero-barrier).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_affine_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        bias: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let [m, d] = u32s([rows, dim], "layernorm")?;
        let params = tensa_ops::AudioInferNormParams { m, d, eps };
        batch.set_pipeline(&self.layernorm_affine_bf16);
        for (i, s) in [x, weight, bias, out].into_iter().enumerate() {
            batch.set_slice(i, s);
        }
        batch.set_bytes(4, &params);
        batch.dispatch_threadgroups((rows, 1, 1), (32, 1, 1));
        Ok(())
    }

    /// Broadcasts `row_bias[dim]` onto every row of `x[rows, dim]` BF16 via `tensa-ops`
    /// `infer_copy_bf16` + `bias_add_rows_bf16`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    pub fn add_row_bias_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        row_bias: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let total = rows * dim;
        if total == 0 {
            return Ok(());
        }
        let params = u32s([rows, dim], "add_row_bias")?;
        self.copy_bf16(batch, x, out, total)?;
        self.dispatch_u32(
            batch,
            &self.add_row_bias_bf16,
            (dim.div_ceil(16), rows.div_ceil(16), 1),
            (16, 16, 1),
            &[out, row_bias],
            &params,
        );
        Ok(())
    }

    /// Dispatches `mr_adaln_modulate_bf16` over `[rows, dim]` with contiguous `[frames, dim]`
    /// modulation tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        tpf: usize,
        eps: f32,
    ) -> Result<()> {
        self.adaln_modulate_strided_bf16(batch, x, shift, scale, out, rows, dim, tpf, eps, dim)
    }

    /// Dispatches `mr_adaln_modulate_bf16` over `[rows, dim]` reading per-frame `shift`/`scale`
    /// with row stride `mod_stride` (e.g. `6 * dim` for fused `Mod6`).
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_strided_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        tpf: usize,
        eps: f32,
        mod_stride: usize,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let [d_u, tpf_u, ms_u] = u32s([dim, tpf.max(1), mod_stride.max(dim)], "adaln")?;
        self.dispatch_scalars(
            batch,
            &self.adaln_modulate_bf16,
            (rows, 1, 1),
            (256, 1, 1),
            &[x, shift, scale, out],
            &[
                Scalar::U(d_u),
                Scalar::U(tpf_u),
                Scalar::F(eps),
                Scalar::U(ms_u),
            ],
        );
        Ok(())
    }

    /// Dispatches `mr_gate_residual_bf16`: `out = res + upd * gate[row / tpf]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_residual_bf16(
        &self,
        batch: &ScopedBatch,
        res: BufferSlice<'_>,
        upd: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        tpf: usize,
    ) -> Result<()> {
        self.gate_residual_strided_bf16(batch, res, upd, gate, out, rows, dim, tpf, dim)
    }

    /// Dispatches gated residual addition with per-frame `gate` row stride `mod_stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_residual_strided_bf16(
        &self,
        batch: &ScopedBatch,
        res: BufferSlice<'_>,
        upd: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        tpf: usize,
        mod_stride: usize,
    ) -> Result<()> {
        let total = rows * dim;
        if total == 0 {
            return Ok(());
        }
        let use_vec8 = dim.is_multiple_of(8)
            && mod_stride.is_multiple_of(8)
            && [res, upd, gate, out]
                .iter()
                .all(|s| s.offset().is_multiple_of(16));
        let (pipe, params, grid) = if use_vec8 {
            (
                &self.gate_residual_vec8_bf16,
                u32s([rows, dim / 8, tpf.max(1), mod_stride / 8], "gate_res_vec8")?,
                ((dim / 8).div_ceil(256), rows, 1),
            )
        } else {
            (
                &self.gate_residual_bf16,
                u32s([total, dim, tpf.max(1), mod_stride.max(dim)], "gate_res")?,
                (total.div_ceil(256), 1, 1),
            )
        };
        self.dispatch_u32(
            batch,
            pipe,
            grid,
            (256, 1, 1),
            &[res, upd, gate, out],
            &params,
        );
        Ok(())
    }

    /// Fused Split-QKV + per-head QK-RMSNorm from `[tokens, 3 * H]` into `(q_out, k_out, v_out)`
    /// (`[tokens, H]` each), executing 1 warp per `(token, head)` with zero barriers.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_qk_norm_bf16(
        &self,
        batch: &ScopedBatch,
        qkv: BufferSlice<'_>,
        q_norm: BufferSlice<'_>,
        k_norm: BufferSlice<'_>,
        q_out: BufferSlice<'_>,
        k_out: BufferSlice<'_>,
        v_out: BufferSlice<'_>,
        tokens: usize,
        heads_num: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let total_heads = tokens * heads_num;
        if total_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let [tok_u, h_u, d_u] = u32s([tokens, heads_num, head_dim], "split_qkv")?;
        self.dispatch_scalars(
            batch,
            &self.split_qkv_qk_norm_bf16,
            (total_heads.div_ceil(4), 1, 1),
            (128, 1, 1),
            &[qkv, q_norm, k_norm, q_out, k_out, v_out],
            &[
                Scalar::U(tok_u),
                Scalar::U(h_u),
                Scalar::U(d_u),
                Scalar::F(eps),
            ],
        );
        Ok(())
    }

    /// Dispatches 3D interleaved axial RoPE `mr_rope_3d_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_3d_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cos_f32: BufferSlice<'_>,
        sin_f32: BufferSlice<'_>,
        out: BufferSlice<'_>,
        num_tokens: usize,
        heads_num: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total = num_tokens * heads_num * (head_dim / 2);
        if total == 0 {
            return Ok(());
        }
        let params = u32s([num_tokens, heads_num, head_dim], "rope_3d")?;
        self.dispatch_1d(
            batch,
            &self.rope_3d_bf16,
            total,
            &[x, cos_f32, sin_f32, out],
            &params,
        );
        Ok(())
    }

    /// Applies Qwen2 1D RoPE in place over `[seq_len, heads, head_dim]` BF16.
    pub fn rope_1d_qwen_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        seq_len: usize,
        heads: usize,
        head_dim: usize,
        rope_theta: f32,
    ) -> Result<()> {
        let total = seq_len * heads * (head_dim / 2);
        if total == 0 {
            return Ok(());
        }
        let [s_u, h_u, d_u] = u32s([seq_len, heads, head_dim], "rope_1d")?;
        self.dispatch_scalars(
            batch,
            &self.rope_1d_qwen_bf16,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &[x],
            &[
                Scalar::U(s_u),
                Scalar::U(h_u),
                Scalar::U(d_u),
                Scalar::F(rope_theta),
            ],
        );
        Ok(())
    }

    /// Dispatches `mr_gelu_tanh_bf16` (or 128-bit `mr_gelu_tanh_vec8_bf16` on CUDA) over `total`
    /// BF16 elements.
    pub fn gelu_tanh_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let use_vec8 = total.is_multiple_of(8)
            && x.offset().is_multiple_of(16)
            && out.offset().is_multiple_of(16);
        let (pipe, count) = if use_vec8 {
            (&self.gelu_tanh_vec8_bf16, total / 8)
        } else {
            (&self.gelu_tanh_bf16, total)
        };
        let count_u = to_u32(count, "total")?;
        self.dispatch_1d(batch, pipe, count, &[x, out], &[count_u]);
        Ok(())
    }

    /// Dequantizes rowwise INT8 weight `[rows, cols]` + `scales [rows]` into BF16 `out`.
    pub fn dequant_i8_rowwise_bf16(
        &self,
        batch: &ScopedBatch,
        w_i8: BufferSlice<'_>,
        scales_f32: BufferSlice<'_>,
        out_bf16: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let total = rows * cols;
        if total == 0 {
            return Ok(());
        }
        let params = u32s([rows, cols], "dequant_i8")?;
        self.dispatch_1d(
            batch,
            &self.dequant_i8_rowwise_bf16,
            total,
            &[w_i8, scales_f32, out_bf16],
            &params,
        );
        Ok(())
    }

    /// Dispatches online-softmax multi-head SDPA `mr_sdpa_bf16` over NHD BF16 buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        q_len: usize,
        k_len: usize,
        heads_num: usize,
        head_dim: usize,
    ) -> Result<()> {
        if q_len == 0 || k_len == 0 {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 128 {
            return Err(MovieRollError::InvalidConfig(format!(
                "mr_sdpa_bf16 requires head_dim in 1..=128, got {head_dim}"
            )));
        }
        let [ql, kl, h_u, d_u] = u32s([q_len, k_len, heads_num, head_dim], "sdpa")?;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let (pipe, grid) = self.select_fa2(
            q_len,
            q_len.min(k_len),
            heads_num,
            head_dim,
            &self.sdpa_bf16,
            #[cfg(feature = "cuda")]
            &self.sdpa_fa2_d64_bf16,
            #[cfg(feature = "cuda")]
            &self.sdpa_fa2_d128_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            &self.sdpa_fa2_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            self.sdpa_fa2_nax_bf16.as_ref(),
        );
        self.dispatch_scalars(
            batch,
            pipe,
            grid,
            (128, 1, 1),
            &[q, k, v, out],
            &[
                Scalar::U(ql),
                Scalar::U(kl),
                Scalar::U(h_u),
                Scalar::U(d_u),
                Scalar::F(scale),
            ],
        );
        Ok(())
    }

    /// Dispatches online-softmax multi-head SDPA with additive `[heads, q_len, k_len]` f32 bias.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bias_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        bias_f32: BufferSlice<'_>,
        out: BufferSlice<'_>,
        q_len: usize,
        k_len: usize,
        heads_num: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if q_len == 0 || k_len == 0 {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 128 {
            return Err(MovieRollError::InvalidConfig(format!(
                "mr_sdpa_bias_bf16 requires head_dim in 1..=128, got {head_dim}"
            )));
        }
        let [ql, kl, h_u, d_u] = u32s([q_len, k_len, heads_num, head_dim], "sdpa_bias")?;
        self.dispatch_scalars(
            batch,
            &self.sdpa_bias_bf16,
            (q_len, heads_num, 1),
            (128, 1, 1),
            &[q, k, v, bias_f32, out],
            &[
                Scalar::U(ql),
                Scalar::U(kl),
                Scalar::U(h_u),
                Scalar::U(d_u),
                Scalar::F(scale),
            ],
        );
        Ok(())
    }

    /// Dispatches causal GQA attention `mr_causal_gqa_bf16` for `Qwen2.5-VL-7B` prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        seq_len: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 128 {
            return Err(MovieRollError::InvalidConfig(format!(
                "mr_causal_gqa_bf16 requires head_dim in 1..=128, got {head_dim}"
            )));
        }
        if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
            return Err(MovieRollError::InvalidConfig(format!(
                "mr_causal_gqa_bf16 requires kv_heads > 0 dividing q_heads ({q_heads} / \
                 {kv_heads})"
            )));
        }
        let [s_u, qh_u, kvh_u, d_u] = u32s([seq_len, q_heads, kv_heads, head_dim], "causal_gqa")?;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let (pipe, grid) = self.select_fa2(
            seq_len,
            seq_len,
            q_heads,
            head_dim,
            &self.causal_gqa_bf16,
            #[cfg(feature = "cuda")]
            &self.causal_gqa_fa2_d64_bf16,
            #[cfg(feature = "cuda")]
            &self.causal_gqa_fa2_d128_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            &self.causal_gqa_fa2_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            self.causal_gqa_fa2_nax_bf16.as_ref(),
        );
        self.dispatch_scalars(
            batch,
            pipe,
            grid,
            (128, 1, 1),
            &[q, k, v, out],
            &[
                Scalar::U(s_u),
                Scalar::U(qh_u),
                Scalar::U(kvh_u),
                Scalar::U(d_u),
                Scalar::F(scale),
            ],
        );
        Ok(())
    }
}
