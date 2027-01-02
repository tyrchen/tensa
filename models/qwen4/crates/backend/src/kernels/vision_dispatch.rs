//! Vision encoder and M-RoPE / RoPE-offset QSA kernel dispatch wrappers on [`Qwen4Kernels`].

use tensa_core::{Backend, BackendError, CommandList, Result};

use super::Qwen4Kernels;
use crate::params::{
    IndexerMropeParams, IndexerRopeOffsetParams, QsaMropeParams, QsaRopeOffsetParams,
    VisionAttnParams, VisionGemmParams, VisionNormParams, VisionPosInterpParams,
    VisionRope2dParams, VisionScatterParams,
};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Tiled BF16 GEMM + bias + epilogue (`none | gelu_tanh | gelu_erf | residual_add`)
    /// for Qwen4's Vision Tower (`clade:DES-508`), backed by `tensa-ops`
    /// `SharedDenseBf16Ops::linear_bf16` (Metal 4 NAX / CUDA SM80+ Tensor Cores).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors or invalid zero dimensions.
    pub fn vision_bf16_gemm_bias(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        residual: B::View<'_>,
        y: B::View<'_>,
        params: VisionGemmParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 || params.k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "vision_bf16_gemm_bias",
                reason: format!(
                    "zero dimension m={} n={} k={}",
                    params.m, params.n, params.k
                ),
            });
        }
        let Some(ops) = &self.ops else {
            return Err(BackendError::InvalidArgs {
                kernel: "vision_bf16_gemm_bias",
                reason: "tensa-ops dense_bf16 library unavailable on this backend".to_owned(),
            });
        };
        let count = params
            .m
            .checked_mul(params.n)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "vision_bf16_gemm_bias",
                reason: format!("m * n overflow: m={} n={}", params.m, params.n),
            })?;
        ops.dense_bf16.linear_bf16(
            batch,
            x,
            w,
            Some(bias),
            B::reborrow(y),
            params.m as usize,
            params.k as usize,
            params.n as usize,
            true,
        )?;
        match params.epilogue {
            0 => Ok(()),
            1 | 2 => {
                batch.barrier()?;
                self.vision.gelu_bf16(batch, y, count, params.epilogue)
            }
            3 => {
                batch.barrier()?;
                ops.dense_bf16.add_scaled_bf16(
                    batch,
                    B::reborrow(y),
                    residual,
                    y,
                    1.0,
                    count as usize,
                )
            }
            other => Err(BackendError::InvalidArgs {
                kernel: "vision_bf16_gemm_bias",
                reason: format!("unsupported vision epilogue {other}"),
            }),
        }
    }

    /// 4-tap bilinear `pos_embed` gather + in-place add for Qwen4's Vision Tower
    /// (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn vision_pos_interp_add(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        pos_table: B::View<'_>,
        interp_indices: B::View<'_>,
        interp_weights: B::View<'_>,
        params: VisionPosInterpParams,
    ) -> Result<()> {
        self.vision.pos_interp_add(
            batch,
            hidden,
            pos_table,
            interp_indices,
            interp_weights,
            params,
        )
    }

    /// Standard FP32-reduced LayerNorm (`eps = 1e-6`) for Qwen4's Vision Tower (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn vision_layernorm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        params: VisionNormParams,
    ) -> Result<()> {
        self.vision.layernorm(batch, x, w, b, y, params)
    }

    /// Fused QKV unpack + 2D Axial Vision RoPE (`head_dim = 72`) -> BSHD Q/K/V (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn vision_qkv_rope2d_split(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        pos_hw: B::View<'_>,
        inv_freq: B::View<'_>,
        q_out: B::View<'_>,
        k_out: B::View<'_>,
        v_out: B::View<'_>,
        params: VisionRope2dParams,
    ) -> Result<()> {
        self.vision
            .qkv_rope2d_split(batch, qkv, pos_hw, inv_freq, q_out, k_out, v_out, params)
    }

    /// Packed `cu_seqlens` Bidirectional FlashAttention-2 for Qwen4's Vision Tower
    /// (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn vision_bidir_flash_attn(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        cu_seqlens: B::View<'_>,
        out: B::View<'_>,
        params: VisionAttnParams,
    ) -> Result<()> {
        self.vision
            .bidir_flash_attn(batch, q, k, v, cu_seqlens, out, params)
    }

    /// Scatters merged visual embeddings into 4-stream HC residual `h_stream[S, HC*D]`
    /// (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn vision_scatter_hc_tile(
        &self,
        batch: &mut B::Batch,
        vis_embeds: B::View<'_>,
        vis_slots: B::View<'_>,
        h_stream: B::View<'_>,
        params: VisionScatterParams,
    ) -> Result<()> {
        self.vision
            .scatter_hc_tile(batch, vis_embeds, vis_slots, h_stream, params)
    }

    /// QSA Q/K RMSNorm + 3D Interleaved MRoPE + direct contiguous KV-cache write (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_qk_mrope_kv(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        pos_ids_3d: B::View<'_>,
        q_out: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: QsaMropeParams,
    ) -> Result<()> {
        self.vision.qsa_qk_mrope_kv(
            batch, proj_all, q_w, k_w, pos_ids_3d, q_out, k_cache, v_cache, params,
        )
    }

    /// QSA Q/K RMSNorm + decoupled 1D RoPE offset + direct contiguous KV-cache write
    /// (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_qk_rope_offset_kv(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_out: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: QsaRopeOffsetParams,
    ) -> Result<()> {
        self.vision
            .qsa_qk_rope_offset_kv(batch, proj_all, q_w, k_w, q_out, k_cache, v_cache, params)
    }

    /// QSA sparse indexer block update using exact group-start 3D Interleaved MRoPE
    /// (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_indexer_update_blocks_mrope(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        block_pos0: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerMropeParams,
    ) -> Result<()> {
        self.vision.indexer_update_blocks_mrope(
            batch, proj_all, k_norm_w, block_pos0, pending_k, block_keys, params,
        )
    }

    /// QSA sparse indexer query prep using 3D Interleaved MRoPE (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_indexer_prep_q_mrope(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        pos_ids_3d: B::View<'_>,
        q_idx_out: B::View<'_>,
        params: IndexerMropeParams,
    ) -> Result<()> {
        self.vision
            .indexer_prep_q_mrope(batch, proj_all, q_norm_w, pos_ids_3d, q_idx_out, params)
    }

    /// QSA sparse indexer block-key update for post-image 1D decode/continuation with
    /// `rope_delta != 0` and exact straddling 3D block anchor (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_indexer_update_blocks_rope_offset(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerRopeOffsetParams,
    ) -> Result<()> {
        self.vision.indexer_update_blocks_rope_offset(
            batch, proj_all, k_norm_w, pending_k, block_keys, params,
        )
    }

    /// QSA sparse indexer query prep for post-image 1D decode/continuation using logical
    /// position `prev_offset + s + rope_delta` (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_indexer_prep_q_rope_offset(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        q_idx_out: B::View<'_>,
        params: IndexerRopeOffsetParams,
    ) -> Result<()> {
        self.vision
            .indexer_prep_q_rope_offset(batch, proj_all, q_norm_w, q_idx_out, params)
    }
}
