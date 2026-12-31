//! Marlin tile-repacked NVFP4 2-matrix ReLU² sparse MoE dispatch paths for
//! [`SharedRelu2MoeOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, CommandList, DeviceView, KernelEncoder, Result};

use super::{Relu2MoeParams, SharedRelu2MoeOps, check_len, checked_bytes, validate_moe_basic};
use crate::nvfp_moe_grouped::{NVFP_MOE_GROUPED_MAX_EXPERTS, NVFP_MOE_TILE_BYTES};

impl<B: Backend> SharedRelu2MoeOps<B> {
    /// Encodes Marlin tile-repacked NVFP4 2-matrix ReLU² MoE (`W1m`/`W2m` repacked per expert via
    /// [`crate::repack_nvfp4_marlin_2d`]): B=1 sequential HBM bursts for `T == 1`, `8x128` 4-stage
    /// `mma_trans` BF16 TC persistent grid for batched decode/warm (`pairs < E * 16`), and
    /// `64x128` 256-thr BF16 TC persistent grid for long prefill (`pairs >= E * 16`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported device, invalid shapes, or buffer
    /// sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_relu2_marlin_forward_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w1m: B::View<'_>,
        ws1m: B::View<'_>,
        amax1: B::View<'_>,
        w2m: B::View<'_>,
        ws2m: B::View<'_>,
        amax2: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::nvfp4_moe_relu2_marlin_forward_f32";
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
                    "Marlin NVFP4 MoE requires d%64==0 and inter%64==0, got ({d}, {inter})"
                ),
            });
        }
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1m",
            w1m.len_bytes(),
            checked_bytes(K, &[e, inter, d / 2], 1)?,
        )?;
        check_len(
            K,
            "ws1m",
            ws1m.len_bytes(),
            checked_bytes(K, &[e, inter, d / 16], 1)?,
        )?;
        check_len(K, "amax1", amax1.len_bytes(), checked_bytes(K, &[e], 4)?)?;
        check_len(
            K,
            "w2m",
            w2m.len_bytes(),
            checked_bytes(K, &[e, d, inter / 2], 1)?,
        )?;
        check_len(
            K,
            "ws2m",
            ws2m.len_bytes(),
            checked_bytes(K, &[e, d, inter / 16], 1)?,
        )?;
        check_len(K, "amax2", amax2.len_bytes(), checked_bytes(K, &[e], 4)?)?;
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

        if t >= 2
            && e <= NVFP_MOE_GROUPED_MAX_EXPERTS
            && let Some((tiles_buf, tile_count_buf, _partial_out_f32)) = grouped_scratch
            && let Some(ref k_zero) = self.moe_zero_f32
        {
            check_len(
                K,
                "tiles",
                tiles_buf.len_bytes(),
                checked_bytes(K, &[pairs], NVFP_MOE_TILE_BYTES)?,
            )?;
            check_len(K, "tile_count", tile_count_buf.len_bytes(), 12)?;
            let use_64x128 = pairs >= e * 16
                && self.nvfp4_marlin_up_relu2_csr_64x128.is_some()
                && self.nvfp4_marlin_down_csr_64x128_atomic.is_some();
            if let (Some(k_up), Some(k_dn), pad0_mode, tc_tile_m, bn, threads, max_ctas) =
                if use_64x128 {
                    (
                        self.nvfp4_marlin_up_relu2_csr_64x128.as_ref(),
                        self.nvfp4_marlin_down_csr_64x128_atomic.as_ref(),
                        64u32,
                        64usize,
                        128usize,
                        256usize,
                        648usize,
                    )
                } else {
                    (
                        self.nvfp4_marlin_up_relu2_csr_8x128.as_ref(),
                        self.nvfp4_marlin_down_csr_8x128_atomic.as_ref(),
                        80u32,
                        8usize,
                        128usize,
                        256usize,
                        648usize,
                    )
                }
            {
                let mut p_grouped = p;
                p_grouped.pad0 = pad0_mode;
                let tiles_bytes = pairs * 16;
                let sorted_bytes = pairs * 4;
                let tiles_v = tiles_buf.subslice(0, tiles_bytes)?;
                let sorted_v = tiles_buf.subslice(tiles_bytes, sorted_bytes)?;
                let nax_tile_bound = pairs.min(pairs / tc_tile_m + e).max(1);

                enc.set_kernel(&self.mlx_build_tiles)?;
                enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
                enc.set_buffer(1, B::reborrow(tiles_v))?;
                enc.set_buffer(2, B::reborrow(sorted_v))?;
                enc.set_buffer(3, B::reborrow(tile_count_buf))?;
                enc.set_bytes(4, &p_grouped)?;
                enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;

                let count_u32 = u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "moe_zero_f32 count overflow".to_owned(),
                })?;
                enc.set_kernel(k_zero)?;
                enc.set_buffer(0, B::reborrow(out_f32))?;
                enc.set_bytes(1, &count_u32)?;
                enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
                enc.barrier()?;

                let up_ctas = (inter.div_ceil(bn) * nax_tile_bound).min(max_ctas);
                enc.set_kernel(k_up)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w1m)?;
                enc.set_buffer(2, ws1m)?;
                enc.set_buffer(3, amax1)?;
                enc.set_buffer(4, B::reborrow(tiles_v))?;
                enc.set_buffer(5, B::reborrow(sorted_v))?;
                enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                enc.set_buffer(7, B::reborrow(inter_bf16))?;
                enc.set_bytes(8, &p_grouped)?;
                enc.dispatch_threadgroups((up_ctas, 1, 1), (threads, 1, 1))?;
                enc.barrier()?;

                let dn_ctas = (d.div_ceil(bn) * nax_tile_bound).min(max_ctas);
                enc.set_kernel(k_dn)?;
                enc.set_buffer(0, inter_bf16)?;
                enc.set_buffer(1, w2m)?;
                enc.set_buffer(2, ws2m)?;
                enc.set_buffer(3, amax2)?;
                enc.set_buffer(4, tiles_v)?;
                enc.set_buffer(5, sorted_v)?;
                enc.set_buffer(6, tile_count_buf)?;
                enc.set_buffer(7, topk_w_f32)?;
                enc.set_buffer(8, B::reborrow(out_f32))?;
                enc.set_bytes(9, &p_grouped)?;
                return enc.dispatch_threadgroups((dn_ctas, 1, 1), (threads, 1, 1));
            }
        }

        let (Some(k_up), Some(k_dn), Some(k_zero)) = (
            self.nvfp4_marlin_up_relu2_b1.as_ref(),
            self.nvfp4_marlin_down_combine_b1.as_ref(),
            self.moe_zero_f32.as_ref(),
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "Marlin NVFP4 MoE CUDA kernels unavailable on this device".to_owned(),
            });
        };
        enc.set_kernel(k_up)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1m)?;
        enc.set_buffer(2, ws1m)?;
        enc.set_buffer(3, amax1)?;
        enc.set_buffer(4, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(5, B::reborrow(inter_bf16))?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((inter / 16, pairs, 1), (128, 1, 1))?;

        let count_u32 = u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "moe_zero_f32 count overflow".to_owned(),
        })?;
        enc.set_kernel(k_zero)?;
        enc.set_buffer(0, B::reborrow(out_f32))?;
        enc.set_bytes(1, &count_u32)?;
        enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(k_dn)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2m)?;
        enc.set_buffer(2, ws2m)?;
        enc.set_buffer(3, amax2)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, topk_w_f32)?;
        enc.set_buffer(6, out_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((d / 16, pairs, 1), (128, 1, 1))
    }
}
