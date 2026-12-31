//! Forward norm, residual, embedding, PLE, RoPE, QKV-write, GeGLU, elementwise, and
//! gather/scatter kernel wrappers on [`Gemma4Kernels`].

use tensa_core::{DeviceBuffer, KernelEncoder, Result as CoreResult};

use super::{Gemma4Backend, Gemma4Kernels};
use crate::params::{
    ClampParams, ElemParams, EmbedGatherParams, GatherRowsParams, GegluSplitParams,
    PleCombineParams, QNormRopeParams, QkvNormRopeSplitParams, QkvWriteKvParams,
    ResidualAddRmsNormParams, RmsNormClampedParams, RmsNormParams, RmsNormResidualAddRmsNormParams,
    RmsNormResidualAddScaledParams, RopeParamsGpu, ScatterRowsParams,
};

impl<B: Gemma4Backend> Gemma4Kernels<B> {
    /// Encodes Gemma 4 RMSNorm (weighted when `w` is `Some`, parameter-free `v_norm` when `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: Option<B::View<'_>>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
    ) -> CoreResult<()> {
        let params = RmsNormParams {
            s,
            d,
            has_weight: u32::from(w.is_some()),
            eps,
        };
        batch.set_kernel(&self.rmsnorm_bf16)?;
        batch.set_buffer(0, x)?;
        match w {
            Some(v) => batch.set_buffer(1, v)?,
            None => batch.set_buffer(1, self.dummy_buf.view())?,
        }
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes Gemma 4 RMSNorm with optional pre- and post-norm finite clamps (Vision Tower).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_clamped(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        params: RmsNormClampedParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.rmsnorm_clamped_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused `hidden = (hidden + delta) * scalar` + `out = RMSNorm(hidden, w, eps)`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add_rmsnorm(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
    ) -> CoreResult<()> {
        self.residual_add_rmsnorm_clamped(
            batch, hidden, delta, w, out, s, d, eps, scalar, -1e30, 1e30,
        )
    }

    /// Encodes fused `hidden = (hidden + delta) * scalar` + `out = clamp(RMSNorm(hidden, w, eps))`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add_rmsnorm_clamped(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
        out_lo: f32,
        out_hi: f32,
    ) -> CoreResult<()> {
        let params = ResidualAddRmsNormParams {
            s,
            d,
            eps,
            scalar,
            out_lo,
            out_hi,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.residual_add_rmsnorm_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_buffer(2, w)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes scaled BF16 embedding table lookup.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_gather_scaled(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        table: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        vocab: u32,
        scale: f32,
    ) -> CoreResult<()> {
        let params = EmbedGatherParams { s, d, vocab, scale };
        batch.set_kernel(&self.embed_gather_scaled_bf16)?;
        batch.set_buffer(0, token_ids)?;
        batch.set_buffer(1, table)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (d as usize).min(256);
        batch.dispatch_threads((d as usize, s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes fused PLE projection scale + RMSNorm + token PLE combine + layer-major `[L, S, P]`
    /// transpose.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_combine(
        &self,
        batch: &mut B::Batch,
        ctx_ple: B::View<'_>,
        tok_ple: B::View<'_>,
        norm_w: B::View<'_>,
        out_layer_major: B::View<'_>,
        s: u32,
        num_layers: u32,
        ple_dim: u32,
        eps: f32,
        ctx_scale: f32,
    ) -> CoreResult<()> {
        let params = PleCombineParams {
            s,
            num_layers,
            ple_dim,
            eps,
            ctx_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(&self.ple_combine_bf16)?;
        batch.set_buffer(0, ctx_ple)?;
        batch.set_buffer(1, tok_ple)?;
        batch.set_buffer(2, norm_w)?;
        batch.set_buffer(3, out_layer_major)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((1, num_layers as usize, s as usize), (256, 1, 1))
    }

    /// Encodes projection-only Per-Layer Embedding normalization + `[S, L, P] -> [L, S, P]`
    /// transpose (`clade:DES-512`, EmbeddingGemma 2).
    #[allow(clippy::too_many_arguments)]
    pub fn ple_proj_only(
        &self,
        batch: &mut B::Batch,
        ctx_ple: B::View<'_>,
        norm_w: B::View<'_>,
        out_layer_major: B::View<'_>,
        s: u32,
        num_layers: u32,
        ple_dim: u32,
        eps: f32,
        ctx_scale: f32,
    ) -> CoreResult<()> {
        let params = PleCombineParams {
            s,
            num_layers,
            ple_dim,
            eps,
            ctx_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(&self.ple_proj_only_bf16)?;
        batch.set_buffer(0, ctx_ple)?;
        batch.set_buffer(1, norm_w)?;
        batch.set_buffer(2, out_layer_major)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, num_layers as usize, s as usize), (256, 1, 1))
    }

    /// Encodes in-place half-rotated RoPE on `[S, H, D]` using `pos_ids[s]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_half(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        s: u32,
        heads: u32,
        head_dim: u32,
    ) -> CoreResult<()> {
        let params = RopeParamsGpu {
            s,
            heads,
            head_dim,
            _pad: 0,
        };
        batch.set_kernel(&self.rope_half_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, pos_ids)?;
        batch.set_buffer(2, cos_tbl)?;
        batch.set_buffer(3, sin_tbl)?;
        batch.set_bytes(4, &params)?;
        let half_d = (head_dim / 2) as usize;
        batch.dispatch_threads(
            (half_d, heads as usize, s as usize),
            (half_d.min(128), 1, 1),
        )
    }

    /// Encodes fused QKV split + per-head `q_norm` / `k_norm` / `v_norm` + RoPE on Q & K.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_norm_rope_split(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out: B::View<'_>,
        k_out: B::View<'_>,
        v_out: B::View<'_>,
        params: QkvNormRopeSplitParams,
    ) -> CoreResult<()> {
        let total_heads = params.n_heads
            + if params.k_eq_v != 0 {
                params.kv_heads
            } else {
                2 * params.kv_heads
            };
        batch.set_kernel(&self.qkv_norm_rope_split_bf16)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, pos_ids)?;
        batch.set_buffer(4, cos_tbl)?;
        batch.set_buffer(5, sin_tbl)?;
        batch.set_buffer(6, q_out)?;
        batch.set_buffer(7, k_out)?;
        batch.set_buffer(8, v_out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((total_heads as usize, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes `out[i] = gelu_pytorch_tanh(gate[i]) * up[i]`.
    pub fn geglu_mul(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: u32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar: 1.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.geglu_mul_bf16)?;
        batch.set_buffer(0, gate)?;
        batch.set_buffer(1, up)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes fused split GeGLU reading `[m, 2 * inter]` gate+up projection -> `[m, inter]`.
    pub fn geglu_split(
        &self,
        batch: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        m: u32,
        inter: u32,
    ) -> CoreResult<()> {
        let params = GegluSplitParams {
            m,
            inter,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.geglu_split_bf16)?;
        batch.set_buffer(0, gate_up)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (inter as usize).min(256);
        batch.dispatch_threads((inter as usize, m as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes elementwise BF16 clamp `out[i] = clamp(x[i], lo, hi)`.
    pub fn clamp_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        out: B::View<'_>,
        count: u32,
        lo: f32,
        hi: f32,
    ) -> CoreResult<()> {
        let params = ClampParams {
            count,
            lo,
            hi,
            _pad: 0,
        };
        batch.set_kernel(&self.clamp_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes `hidden[i] = (hidden[i] + delta[i]) * scalar`.
    pub fn residual_add_scaled(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        count: u32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.residual_add_scaled_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes `x[i] *= scalar` in place.
    pub fn scale_inplace(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        count: u32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.scale_inplace_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_bytes(1, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes row gather across `num_slices` slices (`1` for `hidden`, `num_layers` for PLE).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        row_indices: B::View<'_>,
        dst: B::View<'_>,
        num_rows: u32,
        width: u32,
        num_slices: u32,
        src_layer_stride: u32,
        dst_layer_stride: u32,
    ) -> CoreResult<()> {
        let params = GatherRowsParams {
            num_rows,
            width,
            src_layer_stride,
            dst_layer_stride,
        };
        batch.set_kernel(&self.gather_rows_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, row_indices)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (width as usize).min(256);
        batch.dispatch_threads(
            (width as usize, num_rows as usize, num_slices as usize),
            (tg_x, 1, 1),
        )
    }

    /// Encodes GPU row scatter (`dst[dst_row_offset + r, d] = src[r, d]`).
    pub fn scatter_rows(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        num_rows: u32,
        width: u32,
        dst_row_offset: u32,
    ) -> CoreResult<()> {
        let params = ScatterRowsParams {
            num_rows,
            width,
            dst_row_offset,
            _pad: 0,
        };
        batch.set_kernel(&self.scatter_rows_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (width as usize).min(256);
        batch.dispatch_threads((width as usize, num_rows as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes fused post-subblock RMSNorm(`delta`, `post_w`) + residual add into `hidden` +
    /// pre-next-subblock RMSNorm(`hidden`, `pre_w`) into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_residual_add_rmsnorm(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        post_w: B::View<'_>,
        pre_w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = RmsNormResidualAddRmsNormParams { s, d, eps, scalar };
        batch.set_kernel(&self.rmsnorm_residual_add_rmsnorm_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_buffer(2, post_w)?;
        batch.set_buffer(3, pre_w)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused post-subblock RMSNorm(`delta`, `post_w`) + residual add + `scalar` into
    /// `hidden`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_residual_add_scaled(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        post_w: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = RmsNormResidualAddScaledParams { s, d, eps, scalar };
        batch.set_kernel(&self.rmsnorm_residual_add_scaled_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_buffer(2, post_w)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused per-head Q-norm + RoPE for KV-shared layers (`pos = start_pos + s`).
    #[allow(clippy::too_many_arguments)]
    pub fn q_norm_rope(
        &self,
        batch: &mut B::Batch,
        q_in: B::View<'_>,
        q_norm_w: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out: B::View<'_>,
        params: QNormRopeParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.q_norm_rope_bf16)?;
        batch.set_buffer(0, q_in)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, cos_tbl)?;
        batch.set_buffer(3, sin_tbl)?;
        batch.set_buffer(4, q_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((params.n_heads as usize, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused QKV split + per-head norm + RoPE + direct scatter into ring/linear KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_norm_rope_write_kv(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: QkvWriteKvParams,
    ) -> CoreResult<()> {
        let total_heads = params.n_heads
            + if params.k_eq_v != 0 {
                params.kv_heads
            } else {
                2 * params.kv_heads
            };
        batch.set_kernel(&self.qkv_norm_rope_write_kv_bf16)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, cos_tbl)?;
        batch.set_buffer(4, sin_tbl)?;
        batch.set_buffer(5, q_out)?;
        batch.set_buffer(6, k_cache)?;
        batch.set_buffer(7, v_cache)?;
        batch.set_bytes(8, &params)?;
        batch.dispatch_threadgroups((total_heads as usize, params.s as usize, 1), (256, 1, 1))
    }
}
