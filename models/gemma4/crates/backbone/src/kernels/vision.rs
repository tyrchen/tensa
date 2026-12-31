//! Vision Tower GPU kernel wrappers on [`Gemma4Kernels`].

use tensa_core::{DeviceBuffer, KernelEncoder, Result as CoreResult};

use super::{Gemma4Backend, Gemma4Kernels};
use crate::params::{
    VisionGegluSplitParams, VisionPoolParams, VisionPosAddParams, VisionQkvSplitParams,
    VisionRope2dParams, VisionSdpaParams,
};

impl<B: Gemma4Backend> Gemma4Kernels<B> {
    /// Encodes fused Vision Tower QKV output-clamp + per-head norm + 2D RoPE + split.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_qkv_clamp_norm_rope_split(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        inv_freq: B::View<'_>,
        q_out: B::View<'_>,
        k_out: B::View<'_>,
        v_out: B::View<'_>,
        params: VisionQkvSplitParams,
    ) -> CoreResult<()> {
        let num_patches = (params.patch_w as usize) * (params.patch_h as usize);
        batch.set_kernel(&self.vision_qkv_clamp_norm_rope_split_bf16)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, inv_freq)?;
        batch.set_buffer(4, q_out)?;
        batch.set_buffer(5, k_out)?;
        batch.set_buffer(6, v_out)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups((params.heads as usize, num_patches, 1), (32, 3, 1))
    }

    /// Encodes fused Vision Tower split-GeGLU with gate/up output clamps + down_proj input clamp.
    pub fn vision_geglu_clamped_split(
        &self,
        batch: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        params: VisionGegluSplitParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.vision_geglu_clamped_split_bf16)?;
        batch.set_buffer(0, gate_up)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (params.inter as usize).min(256);
        batch.dispatch_threads((params.inter as usize, params.m as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes Gemma 4 ViT 2D patch position embedding addition.
    pub fn vision_patch_pos_add(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        pos_table: B::View<'_>,
        params: VisionPosAddParams,
    ) -> CoreResult<()> {
        let num_patches = (params.patch_w as usize) * (params.patch_h as usize);
        let d = params.hidden_size as usize;
        batch.set_kernel(&self.vision_patch_pos_add_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, pos_table)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((d, num_patches, 1), (d.min(256), 1, 1))
    }

    /// Encodes Gemma 4 ViT 2D axial RoPE in place on `[N, H, D_h]`.
    pub fn vision_rope_2d(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        inv_freq: B::View<'_>,
        params: VisionRope2dParams,
    ) -> CoreResult<()> {
        let quarter = (params.head_dim / 4) as usize;
        let num_patches = (params.patch_w as usize) * (params.patch_h as usize);
        batch.set_kernel(&self.vision_rope_2d_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, inv_freq)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads(
            (quarter, params.heads as usize, num_patches),
            (quarter.min(64), 1, 1),
        )
    }

    /// Encodes hardware-accelerated FlashAttention-2 bidirectional ViT SDPA:
    /// - Metal 4 NAX (`BQ=32`, `mpp::tensor_ops::matmul2d`) / CUDA SM80+ Tensor Core (`BQ=64`,
    ///   `mma.sync.aligned.m16n8k16`) when `head_dim == 64`
    /// - Portable tiled fallback otherwise (`head_dim == 64` or general `head_dim <= 128`).
    #[allow(clippy::too_many_arguments)]
    pub fn vision_bidir_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        params: VisionSdpaParams,
    ) -> CoreResult<()> {
        if params.head_dim == 64
            && let Some(nax) = &self.vision_bidir_sdpa_d64_nax_bf16
        {
            let bq = if self.is_cuda { 64 } else { 32 };
            batch.set_kernel(nax)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            return batch.dispatch_threadgroups(
                (
                    1,
                    (params.seq_len as usize).div_ceil(bq),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            );
        }
        if params.head_dim == 64 {
            batch.set_kernel(&self.vision_bidir_sdpa_d64_bf16)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            batch.dispatch_threadgroups(
                (
                    1,
                    (params.seq_len as usize).div_ceil(32),
                    params.n_heads as usize,
                ),
                (32, 8, 1),
            )
        } else {
            batch.set_kernel(&self.vision_bidir_sdpa_general_bf16)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            batch.dispatch_threadgroups(
                (
                    1,
                    (params.seq_len as usize).div_ceil(8),
                    params.n_heads as usize,
                ),
                (32, 8, 1),
            )
        }
    }

    /// Encodes Gemma 4 ViT `k x k` spatial average pooler + `sqrt(hidden_size)` + optional
    /// standardization.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_pool_scale(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        std_bias: Option<B::View<'_>>,
        std_scale: Option<B::View<'_>>,
        out: B::View<'_>,
        params: VisionPoolParams,
    ) -> CoreResult<()> {
        let soft_w = (params.patch_w / params.kernel) as usize;
        let soft_h = (params.patch_h / params.kernel) as usize;
        let num_soft = soft_w * soft_h;
        let d = params.hidden_size as usize;
        batch.set_kernel(&self.vision_pool_scale_bf16)?;
        batch.set_buffer(0, hidden)?;
        match std_bias {
            Some(b) => batch.set_buffer(1, b)?,
            None => batch.set_buffer(1, self.dummy_buf.view())?,
        }
        match std_scale {
            Some(s) => batch.set_buffer(2, s)?,
            None => batch.set_buffer(2, self.dummy_buf.view())?,
        }
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((d, num_soft, 1), (d.min(256), 1, 1))
    }
}
