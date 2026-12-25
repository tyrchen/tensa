//! Vision Tower & Interleaved MRoPE / QSA Indexer 3D kernel launchers (`clade:DES-508`).

use tensa_core::{Backend, BackendError, KernelEncoder, KernelLibrary, Result};

use crate::params::{
    IndexerMropeParams, IndexerRopeOffsetParams, QsaMropeParams, QsaRopeOffsetParams,
    VisionAttnParams, VisionGemmParams, VisionNormParams, VisionPosInterpParams,
    VisionRope2dParams, VisionScatterParams,
};

/// Compiled Metal / CUDA pipelines for Qwen4's Vision Tower and 3D Interleaved MRoPE.
#[derive(Debug)]
pub(crate) struct VisionKernels<B: Backend> {
    bf16_gemm_bias: B::Kernel,
    pos_interp_add: B::Kernel,
    layernorm: B::Kernel,
    qkv_rope2d_split: B::Kernel,
    bidir_flash_attn: B::Kernel,
    scatter_hc_tile: B::Kernel,
    qsa_qk_mrope_kv: B::Kernel,
    qsa_qk_rope_offset_kv: B::Kernel,
    indexer_update_mrope: B::Kernel,
    indexer_prep_q_mrope: B::Kernel,
    indexer_update_rope_offset: B::Kernel,
    indexer_prep_q_rope_offset: B::Kernel,
}

#[allow(clippy::too_many_arguments)]
impl<B: Backend> VisionKernels<B> {
    pub(crate) fn load(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            bf16_gemm_bias: lib.kernel("vision_bf16_gemm_bias_native")?,
            pos_interp_add: lib.kernel("vision_pos_interp_add_bf16_native")?,
            layernorm: lib.kernel("vision_layernorm_bf16_native")?,
            qkv_rope2d_split: lib.kernel("vision_qkv_rope2d_split_bf16_native")?,
            bidir_flash_attn: lib.kernel("vision_bidir_flash_attn_bf16_native")?,
            scatter_hc_tile: lib.kernel("vision_scatter_hc_tile_bf16_native")?,
            qsa_qk_mrope_kv: lib.kernel("qsa_qk_norm_mrope_kv_write_native")?,
            qsa_qk_rope_offset_kv: lib.kernel("qsa_qk_norm_rope_offset_kv_write_native")?,
            indexer_update_mrope: lib.kernel("qsa_indexer_update_blocks_mrope_native")?,
            indexer_prep_q_mrope: lib.kernel("qsa_indexer_prep_q_mrope_native")?,
            indexer_update_rope_offset: lib
                .kernel("qsa_indexer_update_blocks_rope_offset_native")?,
            indexer_prep_q_rope_offset: lib.kernel("qsa_indexer_prep_q_rope_offset_native")?,
        })
    }

    pub(crate) fn bf16_gemm_bias(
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
                kernel: "vision_bf16_gemm_bias_native",
                reason: format!(
                    "zero dimension m={} n={} k={}",
                    params.m, params.n, params.k
                ),
            });
        }
        batch.set_kernel(&self.bf16_gemm_bias)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, bias)?;
        batch.set_buffer(3, residual)?;
        batch.set_buffer(4, y)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups(
            (
                (params.n as usize).div_ceil(64),
                (params.m as usize).div_ceil(64),
                1,
            ),
            (32, 4, 1),
        )
    }

    pub(crate) fn pos_interp_add(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        pos_table: B::View<'_>,
        interp_indices: B::View<'_>,
        interp_weights: B::View<'_>,
        params: VisionPosInterpParams,
    ) -> Result<()> {
        if params.n == 0 || params.d == 0 || params.table_len == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "vision_pos_interp_add_bf16_native",
                reason: "zero dimension".to_owned(),
            });
        }
        batch.set_kernel(&self.pos_interp_add)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, pos_table)?;
        batch.set_buffer(2, interp_indices)?;
        batch.set_buffer(3, interp_weights)?;
        batch.set_bytes(4, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads((params.d as usize, params.n as usize, 1), (tg_x, 1, 1))
    }

    pub(crate) fn layernorm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        params: VisionNormParams,
    ) -> Result<()> {
        if params.n == 0 || params.d == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "vision_layernorm_bf16_native",
                reason: "zero dimension".to_owned(),
            });
        }
        batch.set_kernel(&self.layernorm)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, b)?;
        batch.set_buffer(3, y)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((params.n as usize, 1, 1), (256, 1, 1))
    }

    pub(crate) fn qkv_rope2d_split(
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
        if params.n == 0
            || params.num_heads == 0
            || params.head_dim == 0
            || !params.head_dim.is_multiple_of(4)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "vision_qkv_rope2d_split_bf16_native",
                reason: format!(
                    "invalid dims n={} h={} hd={}",
                    params.n, params.num_heads, params.head_dim
                ),
            });
        }
        batch.set_kernel(&self.qkv_rope2d_split)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, pos_hw)?;
        batch.set_buffer(2, inv_freq)?;
        batch.set_buffer(3, q_out)?;
        batch.set_buffer(4, k_out)?;
        batch.set_buffer(5, v_out)?;
        batch.set_bytes(6, &params)?;
        let half_d = (params.head_dim / 2) as usize;
        let tg_x = half_d.min(64);
        batch.dispatch_threads(
            (half_d, params.num_heads as usize, params.n as usize),
            (tg_x, 1, 1),
        )
    }

    pub(crate) fn bidir_flash_attn(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        cu_seqlens: B::View<'_>,
        out: B::View<'_>,
        params: VisionAttnParams,
    ) -> Result<()> {
        if params.n == 0
            || params.num_imgs == 0
            || params.num_heads == 0
            || params.head_dim == 0
            || params.head_dim > 128
        {
            return Err(BackendError::InvalidArgs {
                kernel: "vision_bidir_flash_attn_bf16_native",
                reason: format!(
                    "invalid dims n={} imgs={} h={} hd={}",
                    params.n, params.num_imgs, params.num_heads, params.head_dim
                ),
            });
        }
        batch.set_kernel(&self.bidir_flash_attn)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k)?;
        batch.set_buffer(2, v)?;
        batch.set_buffer(3, cu_seqlens)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups(
            (
                1,
                params.num_heads as usize,
                (params.n as usize).div_ceil(32),
            ),
            (32, 4, 1),
        )
    }

    pub(crate) fn scatter_hc_tile(
        &self,
        batch: &mut B::Batch,
        vis_embeds: B::View<'_>,
        vis_slots: B::View<'_>,
        h_stream: B::View<'_>,
        params: VisionScatterParams,
    ) -> Result<()> {
        if params.num_vis == 0 {
            return Ok(());
        }
        if params.d == 0 || params.hc == 0 || params.s == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "vision_scatter_hc_tile_bf16_native",
                reason: "zero dimension".to_owned(),
            });
        }
        batch.set_kernel(&self.scatter_hc_tile)?;
        batch.set_buffer(0, vis_embeds)?;
        batch.set_buffer(1, vis_slots)?;
        batch.set_buffer(2, h_stream)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads(
            (params.d as usize, params.num_vis as usize, 1),
            (tg_x, 1, 1),
        )
    }

    pub(crate) fn qsa_qk_mrope_kv(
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
        let b = params.base;
        if b.s == 0 || b.hq == 0 || b.hk == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_qk_norm_mrope_kv_write_native",
                reason: "zero sequence or head count".to_owned(),
            });
        }
        batch.set_kernel(&self.qsa_qk_mrope_kv)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, pos_ids_3d)?;
        batch.set_buffer(4, q_out)?;
        batch.set_buffer(5, k_cache)?;
        batch.set_buffer(6, v_cache)?;
        batch.set_bytes(7, &params)?;
        let head_slots = (b.hq + 2 * b.hk) as usize;
        batch.dispatch_threadgroups((1, head_slots, b.s as usize), (32, 1, 1))
    }

    pub(crate) fn qsa_qk_rope_offset_kv(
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
        let b = params.base;
        if b.s == 0 || b.hq == 0 || b.hk == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_qk_norm_rope_offset_kv_write_native",
                reason: "zero sequence or head count".to_owned(),
            });
        }
        batch.set_kernel(&self.qsa_qk_rope_offset_kv)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_out)?;
        batch.set_buffer(4, k_cache)?;
        batch.set_buffer(5, v_cache)?;
        batch.set_bytes(6, &params)?;
        let head_slots = (b.hq + 2 * b.hk) as usize;
        batch.dispatch_threadgroups((1, head_slots, b.s as usize), (32, 1, 1))
    }

    pub(crate) fn indexer_update_blocks_mrope(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        block_pos0: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerMropeParams,
    ) -> Result<()> {
        let b = params.base;
        if b.s == 0 || b.r == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_update_blocks_mrope_native",
                reason: "zero s or r".to_owned(),
            });
        }
        let prev_blocks = b.prev_offset / b.r;
        let new_blocks = b.n_blocks.saturating_sub(prev_blocks);
        batch.set_kernel(&self.indexer_update_mrope)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, k_norm_w)?;
        batch.set_buffer(2, block_pos0)?;
        batch.set_buffer(3, pending_k)?;
        batch.set_buffer(4, block_keys)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, (new_blocks.max(1)) as usize, 1), (32, 1, 1))
    }

    pub(crate) fn indexer_prep_q_mrope(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        pos_ids_3d: B::View<'_>,
        q_idx_out: B::View<'_>,
        params: IndexerMropeParams,
    ) -> Result<()> {
        let b = params.base;
        if b.s == 0 || b.n_heads == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_prep_q_mrope_native",
                reason: "zero s or n_heads".to_owned(),
            });
        }
        batch.set_kernel(&self.indexer_prep_q_mrope)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, pos_ids_3d)?;
        batch.set_buffer(3, q_idx_out)?;
        batch.set_bytes(4, &params)?;
        let tg_y = (b.n_heads as usize).min(4);
        batch.dispatch_threadgroups(
            (1, (b.n_heads as usize).div_ceil(tg_y), b.s as usize),
            (32, tg_y, 1),
        )
    }

    pub(crate) fn indexer_update_blocks_rope_offset(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerRopeOffsetParams,
    ) -> Result<()> {
        let b = params.base;
        if b.s == 0 || b.r == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_update_blocks_rope_offset_native",
                reason: "zero s or r".to_owned(),
            });
        }
        let prev_blocks = b.prev_offset / b.r;
        let new_blocks = b.n_blocks.saturating_sub(prev_blocks);
        batch.set_kernel(&self.indexer_update_rope_offset)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, k_norm_w)?;
        batch.set_buffer(2, pending_k)?;
        batch.set_buffer(3, block_keys)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((1, (new_blocks.max(1)) as usize, 1), (32, 1, 1))
    }

    pub(crate) fn indexer_prep_q_rope_offset(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        q_idx_out: B::View<'_>,
        params: IndexerRopeOffsetParams,
    ) -> Result<()> {
        let b = params.base;
        if b.s == 0 || b.n_heads == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_prep_q_rope_offset_native",
                reason: "zero s or n_heads".to_owned(),
            });
        }
        batch.set_kernel(&self.indexer_prep_q_rope_offset)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, q_idx_out)?;
        batch.set_bytes(3, &params)?;
        let tg_y = (b.n_heads as usize).min(4);
        batch.dispatch_threadgroups(
            (1, (b.n_heads as usize).div_ceil(tg_y), b.s as usize),
            (32, tg_y, 1),
        )
    }
}
