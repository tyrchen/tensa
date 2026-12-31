//! Dense BF16 2-matrix ReLU² sparse MoE dispatch paths (single-token, grouped, and fused
//! shared-expert residual add) for [`SharedRelu2MoeOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, CommandList, DeviceView, KernelEncoder, Result};

use super::{
    MoeDownSharedAddParams, Relu2MoeParams, SharedRelu2MoeOps, check_len, checked_bytes,
    validate_moe_basic,
};
use crate::{
    nvfp::NvfpMoeParams,
    nvfp_moe_grouped::{NVFP_MOE_GROUPED_MAX_EXPERTS, NVFP_MOE_TILE_BYTES},
};

impl<B: Backend> SharedRelu2MoeOps<B> {
    /// Encodes full BF16 2-matrix ReLU² MoE (`up_relu2` + `down_combine`) into `out_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_moe_forward_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w1_bf16: B::View<'_>,
        w2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::bf16_moe_forward_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let pairs = t * k;
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1",
            w1_bf16.len_bytes(),
            checked_bytes(K, &[e, inter, d], 2)?,
        )?;
        check_len(
            K,
            "w2",
            w2_bf16.len_bytes(),
            checked_bytes(K, &[e, d, inter], 2)?,
        )?;
        check_len(
            K,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, inter], 2)?,
        )?;
        check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;

        enc.set_kernel(&self.bf16_up_relu2)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1_bf16)?;
        enc.set_buffer(2, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(3, B::reborrow(inter_bf16))?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((inter.div_ceil(4), pairs, 1), (128, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(&self.bf16_down_combine)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_bf16)?;
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, topk_w_f32)?;
        enc.set_buffer(4, out_f32)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(4), t, 1), (128, 1, 1))
    }

    /// Encodes BF16 routed `up + ReLU²` stage (`x_bf16 [T, D] -> inter_bf16 [T*K, I]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_moe_up_relu2_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w1_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        inter_bf16: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::bf16_moe_up_relu2_bf16";
        validate_moe_basic(K, &p)?;
        let pairs = (p.num_tokens as usize) * (p.top_k as usize);
        let inter = p.inter_dim as usize;
        enc.set_kernel(&self.bf16_up_relu2)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1_bf16)?;
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, inter_bf16)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((inter.div_ceil(4), pairs, 1), (128, 1, 1))
    }

    /// Encodes BF16 routed `down + combine` stage (`inter_bf16 [T*K, I] -> out_f32 [T, D]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_moe_down_combine_f32(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        w2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        out_f32: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::bf16_moe_down_combine_f32";
        validate_moe_basic(K, &p)?;
        let d = p.hidden_dim as usize;
        let t = p.num_tokens as usize;
        enc.set_kernel(&self.bf16_down_combine)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_bf16)?;
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, topk_w_f32)?;
        enc.set_buffer(4, out_f32)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(4), t, 1), (128, 1, 1))
    }

    /// Encodes BF16 2-matrix ReLU² MoE (`up_relu2` + `down_combine`) into `out_f32`, automatically
    /// using CSR expert-grouped SM80+ Tensor Core execution when `T >= 2`, optional tile scratch
    /// is supplied, and the backend provides the grouped BF16 kernels.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_moe_forward_grouped_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w1_bf16: B::View<'_>,
        w2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::bf16_moe_forward_grouped_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let pairs = t * k;

        if t >= 2
            && e <= NVFP_MOE_GROUPED_MAX_EXPERTS
            && let Some((tiles_buf, tile_count_buf, partial_out_f32)) = grouped_scratch
            && let (Some(up_simt), Some(dn_simt)) =
                (&self.bf16_up_relu2_grouped, &self.bf16_down_grouped)
        {
            check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
            check_len(
                K,
                "w1",
                w1_bf16.len_bytes(),
                checked_bytes(K, &[e, inter, d], 2)?,
            )?;
            check_len(
                K,
                "w2",
                w2_bf16.len_bytes(),
                checked_bytes(K, &[e, d, inter], 2)?,
            )?;
            check_len(
                K,
                "topk_idx",
                topk_idx_u32.len_bytes(),
                checked_bytes(K, &[pairs], 4)?,
            )?;
            check_len(
                K,
                "topk_w",
                topk_w_f32.len_bytes(),
                checked_bytes(K, &[pairs], 4)?,
            )?;
            check_len(
                K,
                "inter",
                inter_bf16.len_bytes(),
                checked_bytes(K, &[pairs, inter], 2)?,
            )?;
            check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;
            check_len(
                K,
                "tiles",
                tiles_buf.len_bytes(),
                checked_bytes(K, &[pairs], NVFP_MOE_TILE_BYTES)?,
            )?;
            check_len(K, "tile_count", tile_count_buf.len_bytes(), 12)?;
            check_len(
                K,
                "partial_out",
                partial_out_f32.len_bytes(),
                checked_bytes(K, &[pairs, d], 4)?,
            )?;

            let tile_p = NvfpMoeParams {
                num_tokens: p.num_tokens,
                top_k: p.top_k,
                hidden_dim: p.hidden_dim,
                inter_dim: p.inter_dim,
                gate_softcap: 0.0,
                up_softcap: 0.0,
                outer_denom: 1.0,
                num_experts: p.num_experts,
            };

            let use_nax = self.bf16_up_relu2_grouped_nax.is_some()
                && self.bf16_down_grouped_nax.is_some()
                && d.is_multiple_of(8)
                && inter.is_multiple_of(8);
            let mut p_grouped = p;
            p_grouped.pad0 = u32::from(use_nax);

            let tiles_bytes = pairs * 16;
            let sorted_bytes = pairs * 4;
            let tiles_v = tiles_buf.subslice(0, tiles_bytes)?;
            let sorted_v = tiles_buf.subslice(tiles_bytes, sorted_bytes)?;

            let use_atomic_down = self.moe_zero_f32.is_some()
                && self.bf16_down_grouped_atomic.is_some()
                && (!use_nax || self.bf16_down_grouped_nax_atomic.is_some());

            enc.set_kernel(&self.mlx_build_tiles)?;
            enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(1, B::reborrow(tiles_v))?;
            enc.set_buffer(2, B::reborrow(sorted_v))?;
            enc.set_buffer(3, B::reborrow(tile_count_buf))?;
            enc.set_bytes(4, &p_grouped)?;
            enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;

            if use_atomic_down && let Some(ref k_zero) = self.moe_zero_f32 {
                let count_u32 = u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "moe_zero_f32 count overflow".to_owned(),
                })?;
                enc.set_kernel(k_zero)?;
                enc.set_buffer(0, B::reborrow(out_f32))?;
                enc.set_bytes(1, &count_u32)?;
                enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
            }
            enc.barrier()?;

            let simt_tile_bound = if use_nax {
                e.min(pairs).max(1)
            } else {
                pairs.min(pairs / 8 + e).max(1)
            };
            let nax_tile_bound = (pairs / 3).min(pairs / 32 + e);

            enc.set_kernel(up_simt)?;
            enc.set_buffer(0, B::reborrow(x_bf16))?;
            enc.set_buffer(1, B::reborrow(w1_bf16))?;
            enc.set_buffer(2, B::reborrow(tiles_v))?;
            enc.set_buffer(3, B::reborrow(sorted_v))?;
            enc.set_buffer(4, B::reborrow(tile_count_buf))?;
            enc.set_buffer(5, B::reborrow(inter_bf16))?;
            enc.set_bytes(6, &p_grouped)?;
            enc.dispatch_threadgroups((inter.div_ceil(4), simt_tile_bound, 1), (128, 1, 1))?;

            if let Some(ref nax_up) = self.bf16_up_relu2_grouped_nax
                && use_nax
                && nax_tile_bound > 0
            {
                enc.set_kernel(nax_up)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w1_bf16)?;
                enc.set_buffer(2, B::reborrow(tiles_v))?;
                enc.set_buffer(3, B::reborrow(sorted_v))?;
                enc.set_buffer(4, B::reborrow(tile_count_buf))?;
                enc.set_buffer(5, B::reborrow(inter_bf16))?;
                enc.set_bytes(6, &p_grouped)?;
                enc.dispatch_threadgroups((inter.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
            }
            enc.barrier()?;

            if use_atomic_down && let Some(ref dn_simt_a) = self.bf16_down_grouped_atomic {
                enc.set_kernel(dn_simt_a)?;
                enc.set_buffer(0, B::reborrow(inter_bf16))?;
                enc.set_buffer(1, B::reborrow(w2_bf16))?;
                enc.set_buffer(2, B::reborrow(tiles_v))?;
                enc.set_buffer(3, B::reborrow(sorted_v))?;
                enc.set_buffer(4, B::reborrow(tile_count_buf))?;
                enc.set_buffer(5, B::reborrow(topk_w_f32))?;
                enc.set_buffer(6, B::reborrow(out_f32))?;
                enc.set_bytes(7, &p_grouped)?;
                enc.dispatch_threadgroups((d.div_ceil(4), simt_tile_bound, 1), (128, 1, 1))?;

                if let Some(ref nax_dn_a) = self.bf16_down_grouped_nax_atomic
                    && use_nax
                    && nax_tile_bound > 0
                {
                    enc.set_kernel(nax_dn_a)?;
                    enc.set_buffer(0, inter_bf16)?;
                    enc.set_buffer(1, w2_bf16)?;
                    enc.set_buffer(2, tiles_v)?;
                    enc.set_buffer(3, sorted_v)?;
                    enc.set_buffer(4, tile_count_buf)?;
                    enc.set_buffer(5, topk_w_f32)?;
                    enc.set_buffer(6, out_f32)?;
                    enc.set_bytes(7, &p_grouped)?;
                    enc.dispatch_threadgroups((d.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
                }
                return Ok(());
            }

            enc.set_kernel(dn_simt)?;
            enc.set_buffer(0, B::reborrow(inter_bf16))?;
            enc.set_buffer(1, B::reborrow(w2_bf16))?;
            enc.set_buffer(2, B::reborrow(tiles_v))?;
            enc.set_buffer(3, B::reborrow(sorted_v))?;
            enc.set_buffer(4, B::reborrow(tile_count_buf))?;
            enc.set_buffer(5, B::reborrow(topk_w_f32))?;
            enc.set_buffer(6, B::reborrow(partial_out_f32))?;
            enc.set_bytes(7, &p_grouped)?;
            enc.dispatch_threadgroups((d.div_ceil(4), simt_tile_bound, 1), (128, 1, 1))?;

            if let Some(ref nax_dn) = self.bf16_down_grouped_nax
                && use_nax
                && nax_tile_bound > 0
            {
                enc.set_kernel(nax_dn)?;
                enc.set_buffer(0, inter_bf16)?;
                enc.set_buffer(1, w2_bf16)?;
                enc.set_buffer(2, tiles_v)?;
                enc.set_buffer(3, sorted_v)?;
                enc.set_buffer(4, tile_count_buf)?;
                enc.set_buffer(5, topk_w_f32)?;
                enc.set_buffer(6, B::reborrow(partial_out_f32))?;
                enc.set_bytes(7, &p_grouped)?;
                enc.dispatch_threadgroups((d.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
            }
            enc.barrier()?;

            enc.set_kernel(&self.reduce_pairs)?;
            enc.set_buffer(0, partial_out_f32)?;
            enc.set_buffer(1, topk_idx_u32)?;
            enc.set_buffer(2, out_f32)?;
            enc.set_bytes(3, &tile_p)?;
            return enc.dispatch_threadgroups((d.div_ceil(256), t, 1), (256, 1, 1));
        }

        self.bf16_moe_forward_f32(
            enc,
            x_bf16,
            w1_bf16,
            w2_bf16,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            p,
        )
    }

    /// Encodes fused post-MoE `routed_down + shared_down + residual_add` for dense BF16 weights,
    /// updating `hidden_bf16` in place without materializing intermediate `out_f32` or
    /// `shared_out_bf16`. Returns `Ok(true)` when dispatched, or `Ok(false)` if unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_bf16_moe_down_shared_add_bf16(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        w2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        shared_inter_bf16: B::View<'_>,
        sh_w2_bf16: B::View<'_>,
        hidden_bf16: B::View<'_>,
        p: MoeDownSharedAddParams,
    ) -> Result<bool> {
        const K: &str = "SharedRelu2MoeOps::try_bf16_moe_down_shared_add_bf16";
        let Some(ref kern) = self.bf16_down_shared_add else {
            return Ok(false);
        };
        if p.num_tokens == 0
            || p.top_k == 0
            || p.hidden_dim == 0
            || p.inter_dim == 0
            || p.num_experts == 0
            || p.top_k > p.num_experts
        {
            return Ok(false);
        }
        let t = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let pairs = t * (p.top_k as usize);
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, p.inter_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "hidden",
            hidden_bf16.len_bytes(),
            checked_bytes(K, &[t, d], 2)?,
        )?;
        enc.set_kernel(kern)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_bf16)?;
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, topk_w_f32)?;
        enc.set_buffer(4, shared_inter_bf16)?;
        enc.set_buffer(5, sh_w2_bf16)?;
        enc.set_buffer(6, hidden_bf16)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(4), t, 1), (128, 1, 1))?;
        Ok(true)
    }
}
