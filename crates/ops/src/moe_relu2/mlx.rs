//! MLX-Affine Q4/Q8 and Marlin MLX4 2-matrix ReLU² sparse MoE dispatch paths for
//! [`SharedRelu2MoeOps`].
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
    /// Encodes 3D stacked MLX-Affine Q4 or Q8 2-matrix ReLU² MoE (`switch_mlp.{fc1,fc2}`).
    ///
    /// When `bits == 4`, `T >= 2`, and `grouped_scratch` is supplied, automatically runs
    /// expert-grouped tile execution reading each active expert weight once per up to 8 tokens.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits`/`group_size` or undersized
    /// buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_moe_relu2_forward_f32(
        &self,
        enc: &mut B::Batch,
        bits: u32,
        x_bf16: B::View<'_>,
        w1_q: B::View<'_>,
        s1_bf16: B::View<'_>,
        z1_bf16: B::View<'_>,
        w2_q: B::View<'_>,
        s2_bf16: B::View<'_>,
        z2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::mlx_moe_relu2_forward_f32";
        validate_moe_basic(K, &p)?;
        if !matches!(bits, 4 | 8) || !matches!(p.group_size, 32 | 64 | 128) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "unsupported MLX MoE bits={bits}, group_size={}",
                    p.group_size
                ),
            });
        }
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let gs = p.group_size as usize;
        if !d.is_multiple_of(gs) || !inter.is_multiple_of(gs) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "hidden_dim ({d}) and inter_dim ({inter}) must be multiples of group_size \
                     ({gs})"
                ),
            });
        }
        let pairs = t * k;
        let w1_cols = (d * bits as usize) / 8;
        let w2_cols = (inter * bits as usize) / 8;
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1_q",
            w1_q.len_bytes(),
            checked_bytes(K, &[e, inter, w1_cols], 1)?,
        )?;
        check_len(
            K,
            "s1",
            s1_bf16.len_bytes(),
            checked_bytes(K, &[e, inter, d / gs], 2)?,
        )?;
        check_len(
            K,
            "z1",
            z1_bf16.len_bytes(),
            checked_bytes(K, &[e, inter, d / gs], 2)?,
        )?;
        check_len(
            K,
            "w2_q",
            w2_q.len_bytes(),
            checked_bytes(K, &[e, d, w2_cols], 1)?,
        )?;
        check_len(
            K,
            "s2",
            s2_bf16.len_bytes(),
            checked_bytes(K, &[e, d, inter / gs], 2)?,
        )?;
        check_len(
            K,
            "z2",
            z2_bf16.len_bytes(),
            checked_bytes(K, &[e, d, inter / gs], 2)?,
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

        if bits == 4
            && t >= 2
            && e <= NVFP_MOE_GROUPED_MAX_EXPERTS
            && let Some((tiles_buf, tile_count_buf, partial_out_f32)) = grouped_scratch
        {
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

            let use_nax = self.mlx_up_relu2_grouped_nax_4b.is_some()
                && self.mlx_down_grouped_nax_4b.is_some()
                && d.is_multiple_of(32)
                && inter.is_multiple_of(32);
            let simt_max: usize = if t <= 16 { 8 } else { 4 };
            let mut p_grouped = p;
            p_grouped.pad0 = if use_nax { simt_max as u32 } else { 0 };

            // Partition `tiles_buf` (`>= pairs * 40` bytes) into 16-byte-aligned CSR slices:
            //   - `tiles_v`:  `pairs * 16` bytes (`MlxMoeTile[pairs]`)
            //   - `sorted_v`: `pairs * 4`  bytes (`u32[pairs]`)
            let tiles_bytes = pairs * 16;
            let sorted_bytes = pairs * 4;
            let tiles_v = tiles_buf.subslice(0, tiles_bytes)?;
            let sorted_v = tiles_buf.subslice(tiles_bytes, sorted_bytes)?;

            let use_atomic_down = self.moe_zero_f32.is_some()
                && self.mlx_down_grouped_atomic_4b.is_some()
                && (!use_nax || self.mlx_down_grouped_nax_atomic_4b.is_some());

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

            // Tight guaranteed Y-grid bounds:
            //   - NAX mode (`BM = 32`): at most 1 SIMT tile (`cnt <= simt_max`) per expert ->
            //     `min(E, pairs)`, and at most `min(pairs / (simt_max + 1), pairs / 32 + E)` NAX
            //     tiles.
            //   - SIMT fallback (`BM = 8`): at most `min(pairs, pairs / 8 + E)` tiles total.
            let simt_tile_bound = if use_nax {
                e.min(pairs).max(1)
            } else {
                pairs.min(pairs / 8 + e).max(1)
            };
            let nax_tile_bound = (pairs / (simt_max + 1)).min(pairs / 32 + e);

            enc.set_kernel(&self.mlx_up_relu2_grouped_4b)?;
            enc.set_buffer(0, B::reborrow(x_bf16))?;
            enc.set_buffer(1, B::reborrow(w1_q))?;
            enc.set_buffer(2, B::reborrow(s1_bf16))?;
            enc.set_buffer(3, B::reborrow(z1_bf16))?;
            enc.set_buffer(4, B::reborrow(tiles_v))?;
            enc.set_buffer(5, B::reborrow(sorted_v))?;
            enc.set_buffer(6, B::reborrow(tile_count_buf))?;
            enc.set_buffer(7, B::reborrow(inter_bf16))?;
            enc.set_bytes(8, &p_grouped)?;
            enc.dispatch_threadgroups((inter.div_ceil(16), simt_tile_bound, 1), (128, 1, 1))?;

            if let Some(ref nax_up) = self.mlx_up_relu2_grouped_nax_4b
                && use_nax
                && nax_tile_bound > 0
            {
                enc.set_kernel(nax_up)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w1_q)?;
                enc.set_buffer(2, s1_bf16)?;
                enc.set_buffer(3, z1_bf16)?;
                enc.set_buffer(4, B::reborrow(tiles_v))?;
                enc.set_buffer(5, B::reborrow(sorted_v))?;
                enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                enc.set_buffer(7, B::reborrow(inter_bf16))?;
                enc.set_bytes(8, &p_grouped)?;
                enc.dispatch_threadgroups((inter.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
            }
            enc.barrier()?;

            if use_atomic_down && let Some(ref dn_simt_a) = self.mlx_down_grouped_atomic_4b {
                enc.set_kernel(dn_simt_a)?;
                enc.set_buffer(0, B::reborrow(inter_bf16))?;
                enc.set_buffer(1, B::reborrow(w2_q))?;
                enc.set_buffer(2, B::reborrow(s2_bf16))?;
                enc.set_buffer(3, B::reborrow(z2_bf16))?;
                enc.set_buffer(4, B::reborrow(tiles_v))?;
                enc.set_buffer(5, B::reborrow(sorted_v))?;
                enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                enc.set_buffer(7, B::reborrow(topk_w_f32))?;
                enc.set_buffer(8, B::reborrow(out_f32))?;
                enc.set_bytes(9, &p_grouped)?;
                enc.dispatch_threadgroups((d.div_ceil(16), simt_tile_bound, 1), (128, 1, 1))?;

                if let Some(ref nax_dn_a) = self.mlx_down_grouped_nax_atomic_4b
                    && use_nax
                    && nax_tile_bound > 0
                {
                    enc.set_kernel(nax_dn_a)?;
                    enc.set_buffer(0, inter_bf16)?;
                    enc.set_buffer(1, w2_q)?;
                    enc.set_buffer(2, s2_bf16)?;
                    enc.set_buffer(3, z2_bf16)?;
                    enc.set_buffer(4, tiles_v)?;
                    enc.set_buffer(5, sorted_v)?;
                    enc.set_buffer(6, tile_count_buf)?;
                    enc.set_buffer(7, topk_w_f32)?;
                    enc.set_buffer(8, out_f32)?;
                    enc.set_bytes(9, &p_grouped)?;
                    enc.dispatch_threadgroups((d.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
                }
                return Ok(());
            }

            enc.set_kernel(&self.mlx_down_grouped_4b)?;
            enc.set_buffer(0, B::reborrow(inter_bf16))?;
            enc.set_buffer(1, B::reborrow(w2_q))?;
            enc.set_buffer(2, B::reborrow(s2_bf16))?;
            enc.set_buffer(3, B::reborrow(z2_bf16))?;
            enc.set_buffer(4, B::reborrow(tiles_v))?;
            enc.set_buffer(5, B::reborrow(sorted_v))?;
            enc.set_buffer(6, B::reborrow(tile_count_buf))?;
            enc.set_buffer(7, B::reborrow(topk_w_f32))?;
            enc.set_buffer(8, B::reborrow(partial_out_f32))?;
            enc.set_bytes(9, &p_grouped)?;
            enc.dispatch_threadgroups((d.div_ceil(16), simt_tile_bound, 1), (128, 1, 1))?;

            if let Some(ref nax_dn) = self.mlx_down_grouped_nax_4b
                && use_nax
                && nax_tile_bound > 0
            {
                enc.set_kernel(nax_dn)?;
                enc.set_buffer(0, inter_bf16)?;
                enc.set_buffer(1, w2_q)?;
                enc.set_buffer(2, s2_bf16)?;
                enc.set_buffer(3, z2_bf16)?;
                enc.set_buffer(4, tiles_v)?;
                enc.set_buffer(5, sorted_v)?;
                enc.set_buffer(6, tile_count_buf)?;
                enc.set_buffer(7, topk_w_f32)?;
                enc.set_buffer(8, B::reborrow(partial_out_f32))?;
                enc.set_bytes(9, &p_grouped)?;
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

        let (up_k, down_k, rows_per_tg) = if bits == 4 {
            (&self.mlx_up_relu2_4b, &self.mlx_down_combine_4b, 8usize)
        } else {
            (&self.mlx_up_relu2_8b, &self.mlx_down_combine_8b, 4usize)
        };

        enc.set_kernel(up_k)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1_q)?;
        enc.set_buffer(2, s1_bf16)?;
        enc.set_buffer(3, z1_bf16)?;
        enc.set_buffer(4, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(5, B::reborrow(inter_bf16))?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((inter.div_ceil(rows_per_tg), pairs, 1), (128, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(down_k)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_q)?;
        enc.set_buffer(2, s2_bf16)?;
        enc.set_buffer(3, z2_bf16)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, topk_w_f32)?;
        enc.set_buffer(6, out_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(rows_per_tg), t, 1), (128, 1, 1))
    }

    /// Encodes only the up+ReLU² stage of MLX-Affine Q4/Q8 sparse MoE (allows overlapping
    /// `relu2_bf16(shared_inter)` concurrently with routed `up` on `T == 1` decode).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_moe_up_relu2_bf16(
        &self,
        enc: &mut B::Batch,
        bits: u32,
        x_bf16: B::View<'_>,
        w1_q: B::View<'_>,
        s1_bf16: B::View<'_>,
        z1_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        inter_bf16: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::mlx_moe_up_relu2_bf16";
        validate_moe_basic(K, &p)?;
        let (up_k, rows_per_tg) = if bits == 4 {
            (&self.mlx_up_relu2_4b, 8usize)
        } else if bits == 8 {
            (&self.mlx_up_relu2_8b, 4usize)
        } else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("unsupported MLX MoE bit width {bits}"),
            });
        };
        let pairs = (p.num_tokens as usize) * (p.top_k as usize);
        let inter = p.inter_dim as usize;
        enc.set_kernel(up_k)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1_q)?;
        enc.set_buffer(2, s1_bf16)?;
        enc.set_buffer(3, z1_bf16)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, inter_bf16)?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((inter.div_ceil(rows_per_tg), pairs, 1), (128, 1, 1))
    }

    /// Encodes only the down+combine stage of MLX-Affine Q4/Q8 sparse MoE (allows overlapping
    /// `shared_down` concurrently with routed `down` on `T == 1` decode).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_moe_down_combine_f32(
        &self,
        enc: &mut B::Batch,
        bits: u32,
        inter_bf16: B::View<'_>,
        w2_q: B::View<'_>,
        s2_bf16: B::View<'_>,
        z2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        out_f32: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::mlx_moe_down_combine_f32";
        validate_moe_basic(K, &p)?;
        let (down_k, rows_per_tg) = if bits == 4 {
            (&self.mlx_down_combine_4b, 8usize)
        } else if bits == 8 {
            (&self.mlx_down_combine_8b, 4usize)
        } else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("unsupported MLX MoE bit width {bits}"),
            });
        };
        let d = p.hidden_dim as usize;
        let t = p.num_tokens as usize;
        enc.set_kernel(down_k)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_q)?;
        enc.set_buffer(2, s2_bf16)?;
        enc.set_buffer(3, z2_bf16)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, topk_w_f32)?;
        enc.set_buffer(6, out_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(rows_per_tg), t, 1), (128, 1, 1))
    }

    /// Encodes fused post-MoE `routed_down + shared_down + residual_add` for MLX 4-bit weights,
    /// updating `hidden_bf16` in place without materializing intermediate `out_f32` or
    /// `shared_out_bf16`. Returns `Ok(true)` when dispatched, or `Ok(false)` if unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_mlx_moe_down_shared_add_4b_bf16(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        w2_q: B::View<'_>,
        s2_bf16: B::View<'_>,
        z2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        shared_inter_bf16: B::View<'_>,
        sh_w2_q: B::View<'_>,
        sh_s2_bf16: B::View<'_>,
        sh_z2_bf16: B::View<'_>,
        hidden_bf16: B::View<'_>,
        p: MoeDownSharedAddParams,
    ) -> Result<bool> {
        const K: &str = "SharedRelu2MoeOps::try_mlx_moe_down_shared_add_4b_bf16";
        let Some(ref kern) = self.mlx_down_shared_add_4b else {
            return Ok(false);
        };
        if p.num_tokens == 0
            || p.top_k == 0
            || p.hidden_dim == 0
            || p.inter_dim == 0
            || p.num_experts == 0
            || p.top_k > p.num_experts
            || !matches!(p.group_size, 32 | 64 | 128)
            || !p.inter_dim.is_multiple_of(p.group_size)
            || !p.inter_dim.is_multiple_of(8)
        {
            return Ok(false);
        }
        if p.shared_inter_dim > 0
            && (!matches!(p.shared_group_size, 32 | 64 | 128)
                || !p.shared_inter_dim.is_multiple_of(p.shared_group_size)
                || !p.shared_inter_dim.is_multiple_of(8))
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
        enc.set_buffer(1, w2_q)?;
        enc.set_buffer(2, s2_bf16)?;
        enc.set_buffer(3, z2_bf16)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, topk_w_f32)?;
        enc.set_buffer(6, shared_inter_bf16)?;
        enc.set_buffer(7, sh_w2_q)?;
        enc.set_buffer(8, sh_s2_bf16)?;
        enc.set_buffer(9, sh_z2_bf16)?;
        enc.set_buffer(10, hidden_bf16)?;
        enc.set_bytes(11, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(8), t, 1), (128, 1, 1))?;
        Ok(true)
    }

    /// Returns `true` when this backend has the CUDA SM80+ Marlin MLX-Affine Q4 MoE kernels.
    #[must_use]
    pub const fn supports_mlx_marlin_moe(&self) -> bool {
        self.mlx_marlin_up_relu2_b1.is_some()
            && self.mlx_marlin_down_combine_b1.is_some()
            && self.mlx_marlin_up_relu2_csr_32x64.is_some()
            && self.mlx_marlin_down_csr_32x64_atomic.is_some()
    }

    /// Encodes Marlin tile-repacked MLX-Affine Q4 2-matrix ReLU² MoE on CUDA SM80+:
    /// - `T == 1` (or without grouped scratch): 512-byte coalesced Marlin B=1 GEMV + direct atomic
    ///   Down (`mlx_moe_marlin_{up_relu2,down_combine}_b1_*`).
    /// - `T >= 2` (with grouped scratch): single CSR 32x64x64 SM80+ Tensor Core pass (`pad0 = 32`,
    ///   zero `sB` SMEM, zero `PartialOut`, zero `reduce_pairs`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported device, non-multiple dims, or
    /// undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_moe_marlin_forward_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w1m: B::View<'_>,
        sb1m: B::View<'_>,
        w2m: B::View<'_>,
        sb2m: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::mlx_moe_marlin_forward_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let pairs = t * k;
        if !d.is_multiple_of(64) || !inter.is_multiple_of(64) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "Marlin MLX4 MoE requires hidden_dim % 64 == 0 and inter_dim % 64 == 0, got \
                     ({d}, {inter})"
                ),
            });
        }
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1m",
            w1m.len_bytes(),
            checked_bytes(K, &[e, inter / 16, d / 64, 32 * 16], 1)?,
        )?;
        check_len(
            K,
            "sb1m",
            sb1m.len_bytes(),
            checked_bytes(K, &[e, inter / 16, d / 64, 8 * 16], 1)?,
        )?;
        check_len(
            K,
            "w2m",
            w2m.len_bytes(),
            checked_bytes(K, &[e, d / 16, inter / 64, 32 * 16], 1)?,
        )?;
        check_len(
            K,
            "sb2m",
            sb2m.len_bytes(),
            checked_bytes(K, &[e, d / 16, inter / 64, 8 * 16], 1)?,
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

        let Some(ref k_zero) = self.moe_zero_f32 else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "moe_zero_f32 CUDA kernel unavailable".to_owned(),
            });
        };
        let count_u32 = u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "moe_zero_f32 count overflow".to_owned(),
        })?;

        if t >= 2
            && e <= NVFP_MOE_GROUPED_MAX_EXPERTS
            && let Some((tiles_buf, tile_count_buf, _partial_out_f32)) = grouped_scratch
            && let (Some(k_up), Some(k_dn)) = (
                self.mlx_marlin_up_relu2_csr_32x64.as_ref(),
                self.mlx_marlin_down_csr_32x64_atomic.as_ref(),
            )
        {
            check_len(
                K,
                "tiles",
                tiles_buf.len_bytes(),
                checked_bytes(K, &[pairs], NVFP_MOE_TILE_BYTES)?,
            )?;
            check_len(K, "tile_count", tile_count_buf.len_bytes(), 12)?;
            let mut p_grouped = p;
            // Mode 32: simt_max = 0, tc_tile = 32 (all active experts in 1 TC dispatch).
            p_grouped.pad0 = 32;
            let tiles_bytes = pairs * 16;
            let sorted_bytes = pairs * 4;
            let tiles_v = tiles_buf.subslice(0, tiles_bytes)?;
            let sorted_v = tiles_buf.subslice(tiles_bytes, sorted_bytes)?;
            let nax_tile_bound = pairs.min(pairs / 32 + e).max(1);

            enc.set_kernel(&self.mlx_build_tiles)?;
            enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(1, B::reborrow(tiles_v))?;
            enc.set_buffer(2, B::reborrow(sorted_v))?;
            enc.set_buffer(3, B::reborrow(tile_count_buf))?;
            enc.set_bytes(4, &p_grouped)?;
            enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;

            enc.set_kernel(k_zero)?;
            enc.set_buffer(0, B::reborrow(out_f32))?;
            enc.set_bytes(1, &count_u32)?;
            enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(k_up)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w1m)?;
            enc.set_buffer(2, sb1m)?;
            enc.set_buffer(3, B::reborrow(tiles_v))?;
            enc.set_buffer(4, B::reborrow(sorted_v))?;
            enc.set_buffer(5, B::reborrow(tile_count_buf))?;
            enc.set_buffer(6, B::reborrow(inter_bf16))?;
            enc.set_bytes(7, &p_grouped)?;
            enc.dispatch_threadgroups((inter.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(k_dn)?;
            enc.set_buffer(0, inter_bf16)?;
            enc.set_buffer(1, w2m)?;
            enc.set_buffer(2, sb2m)?;
            enc.set_buffer(3, tiles_v)?;
            enc.set_buffer(4, sorted_v)?;
            enc.set_buffer(5, tile_count_buf)?;
            enc.set_buffer(6, topk_w_f32)?;
            enc.set_buffer(7, out_f32)?;
            enc.set_bytes(8, &p_grouped)?;
            return enc.dispatch_threadgroups((d.div_ceil(64), nax_tile_bound, 1), (128, 1, 1));
        }

        let (Some(k_up), Some(k_dn)) = (
            self.mlx_marlin_up_relu2_b1.as_ref(),
            self.mlx_marlin_down_combine_b1.as_ref(),
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "Marlin MLX4 MoE CUDA kernels unavailable on this device".to_owned(),
            });
        };
        enc.set_kernel(k_up)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1m)?;
        enc.set_buffer(2, sb1m)?;
        enc.set_buffer(3, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(4, B::reborrow(inter_bf16))?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((inter / 16, pairs, 1), (128, 1, 1))?;

        enc.set_kernel(k_zero)?;
        enc.set_buffer(0, B::reborrow(out_f32))?;
        enc.set_bytes(1, &count_u32)?;
        enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(k_dn)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2m)?;
        enc.set_buffer(2, sb2m)?;
        enc.set_buffer(3, topk_idx_u32)?;
        enc.set_buffer(4, topk_w_f32)?;
        enc.set_buffer(5, out_f32)?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((d / 16, pairs, 1), (128, 1, 1))
    }
}
