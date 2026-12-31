//! Dense GEMM, fused SwiGLU, and Hyper-Connection Marlin kernel launchers.

use tensa_core::{Backend, BackendError, DeviceBuffer, KernelEncoder, Result};

use super::{MarlinGemmParams, MarlinHcUpParams, MarlinKernels, MarlinView};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> MarlinKernels<B> {
    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` using direct Marlin GEMV (`M <= 4`),
    /// narrow-N `BN=32` 2-warp Marlin Tensor Core GEMM (`M >= 5 && N <= 512`), or standard `BN=64`
    /// 3-stage `cp.async` Marlin Tensor Core GEMM.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub(crate) fn qmm_marlin(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MarlinView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let k_tiles = (w.in_dim as usize) / 64;
        if m <= 2 {
            let kernel = match w.bits {
                4 => &self.qmv_4b,
                8 => &self.qmv_8b,
                _ => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "qmv_marlin",
                        reason: format!("unsupported Marlin bit-width {}", w.bits),
                    });
                }
            };
            let n_tiles = (w.out_dim as usize).div_ceil(16);
            let split_k = self.choose_qmv_split_k(n_tiles, k_tiles);
            let params = MarlinGemmParams {
                m,
                n: w.out_dim,
                k: w.in_dim,
                split_k,
            };
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_marlin)?;
            batch.set_buffer(2, w.sb_marlin)?;
            batch.set_buffer(3, y)?;
            batch.set_buffer(4, self.partial.view())?;
            batch.set_buffer(5, self.done.view())?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups((n_tiles, 1, split_k as usize), (32, 4, 1));
        }

        if w.out_dim <= 512 {
            // Zero-Split-K narrow-N path (`clade:RFC-132` P2): for `M >= 48` (e.g. `hc.down`
            // `N=260, K=8192` at `M=64/96/128`), `BN=16, BM=16` spawns 68/102/136 CTAs with 8
            // warps (4-bit) / 4 warps (8-bit) splitting `K` inside SMEM — eliminating global
            // `partial` writes, `__threadfence()`, `atomicAdd(done)`, and K-loop CTA barriers!
            if m >= 48 && k_tiles >= 4 && matches!(w.bits, 4 | 8) {
                let (kernel, warps) = if w.bits == 4 {
                    (&self.gemm_bn16_k4_4b, 8_usize)
                } else {
                    (&self.gemm_bn16_k4_8b, 4_usize)
                };
                let tg_x = (w.out_dim as usize).div_ceil(16);
                let tg_y = (m as usize).div_ceil(16);
                let params = MarlinGemmParams {
                    m,
                    n: w.out_dim,
                    k: w.in_dim,
                    split_k: 1,
                };
                batch.set_kernel(kernel)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_marlin)?;
                batch.set_buffer(2, w.sb_marlin)?;
                batch.set_buffer(3, y)?;
                batch.set_buffer(4, self.partial.view())?;
                batch.set_buffer(5, self.done.view())?;
                batch.set_bytes(6, &params)?;
                return batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, warps, 1));
            }
            // Keep BM=16 up to M<=32 (`clade:RFC-131` M1): for narrow-N projections such as
            // `hc.down` (`N=260, K=8192`) at `M=32`, BM=16 doubles `tg_y` (1->2) so `split_k`
            // halves (12->6) with higher SM occupancy (8 vs 6 CTAs/SM); at `M in 33..47`, BM=32
            // halves sA staging traffic.
            let (bm, kernel) = match (m <= 32, w.bits) {
                (true, 4) => (16_usize, &self.gemm_bn32_16_4b),
                (false, 4) => (32_usize, &self.gemm_bn32_32_4b),
                (true, 8) => (16_usize, &self.gemm_bn32_16_8b),
                (false, 8) => (32_usize, &self.gemm_bn32_32_8b),
                _ => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "qmm_marlin_bn32",
                        reason: format!("unsupported Marlin bit-width {}", w.bits),
                    });
                }
            };
            let tg_x = (w.out_dim as usize).div_ceil(32);
            let tg_y = (m as usize).div_ceil(bm);
            let total_tiles = tg_x.saturating_mul(tg_y);
            let split_k = self.choose_split_k(total_tiles, k_tiles);
            let params = MarlinGemmParams {
                m,
                n: w.out_dim,
                k: w.in_dim,
                split_k,
            };
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_marlin)?;
            batch.set_buffer(2, w.sb_marlin)?;
            batch.set_buffer(3, y)?;
            batch.set_buffer(4, self.partial.view())?;
            batch.set_buffer(5, self.done.view())?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups((tg_x, tg_y, split_k as usize), (32, 2, 1));
        }

        let tg_x = (w.out_dim as usize).div_ceil(64);
        let sm_target = (self.sm_count as usize).max(108);
        // For 4-bit wide projections at `M >= 48` where `BM=48` already fills >=80% of SMs
        // (`gdn.in_proj`, `qsa.in_proj`, `lm_head` at `M=96`), use `BM=48` with `split_k=1` to
        // cut weight-dequant ALU by 33% and pair with `(tg_y, tg_x)` L2 weight reuse
        // (`clade:RFC-132`).
        let use_bm48 = w.bits == 4
            && m >= 48
            && tg_x
                .saturating_mul((m as usize).div_ceil(48))
                .saturating_mul(5)
                >= sm_target.saturating_mul(4);
        let (bm, kernel, split_k) = if use_bm48 {
            (48_usize, &self.gemm48_4b, 1_u32)
        } else {
            // Prefer lower-register BM=16 (`61` regs -> 6 CTAs/SM, zero split-K atomic overhead!)
            // when BM=32 would leave >20% of SMs idle (`clade:RFC-131`, `clade:RFC-132`).
            let use_bm16 = m <= 16
                || (m <= 96
                    && tg_x
                        .saturating_mul((m as usize).div_ceil(32))
                        .saturating_mul(5)
                        < sm_target.saturating_mul(4));
            let (bm, kernel) = match (use_bm16, w.bits) {
                (true, 4) => (16_usize, &self.gemm16_4b),
                (false, 4) => (32_usize, &self.gemm32_4b),
                (true, 8) => (16_usize, &self.gemm16_8b),
                (false, 8) => (32_usize, &self.gemm32_8b),
                _ => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "qmm_marlin",
                        reason: format!("unsupported Marlin bit-width {}", w.bits),
                    });
                }
            };
            let tg_y = (m as usize).div_ceil(bm);
            let total_tiles = tg_x.saturating_mul(tg_y);
            let split_k = self.choose_split_k(total_tiles, k_tiles);
            (bm, kernel, split_k)
        };
        let tg_y = (m as usize).div_ceil(bm);
        let params = MarlinGemmParams {
            m,
            n: w.out_dim,
            k: w.in_dim,
            split_k,
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_marlin)?;
        batch.set_buffer(2, w.sb_marlin)?;
        batch.set_buffer(3, y)?;
        batch.set_buffer(4, self.partial.view())?;
        batch.set_buffer(5, self.done.view())?;
        batch.set_bytes(6, &params)?;
        // Dispatch `(tg_y, tg_x, split_k)` so all M-tiles sharing one `n_block` co-schedule
        // back-to-back on neighboring SMs for 100% L2 cache reuse on `w_marlin` (`clade:RFC-132`).
        batch.dispatch_threadgroups((tg_y, tg_x, split_k as usize), (32, 4, 1))
    }

    /// Encodes fused `y [M, I] = silu(x @ W_gate^T) * (x @ W_up^T)` using paired Marlin weights.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub(crate) fn qmm_marlin_swiglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MarlinView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let k_tiles = (w.in_dim as usize) / 64;
        if m <= 2 {
            let kernel = match w.bits {
                4 => &self.qmv_swiglu_4b,
                8 => &self.qmv_swiglu_8b,
                _ => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "qmv_marlin_swiglu",
                        reason: format!("unsupported Marlin bit-width {}", w.bits),
                    });
                }
            };
            let pair_tiles = (w.out_dim as usize).div_ceil(8);
            let split_k = self.choose_qmv_split_k(pair_tiles, k_tiles);
            let params = MarlinGemmParams {
                m,
                n: w.out_dim,
                k: w.in_dim,
                split_k,
            };
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_marlin)?;
            batch.set_buffer(2, w.sb_marlin)?;
            batch.set_buffer(3, y)?;
            batch.set_buffer(4, self.partial.view())?;
            batch.set_buffer(5, self.done.view())?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups((pair_tiles, 1, split_k as usize), (32, 4, 1));
        }
        let (bm, kernel) = match (m <= 16, w.bits) {
            (true, 4) => (16_usize, &self.swiglu16_4b),
            (false, 4) => (32_usize, &self.swiglu32_4b),
            (true, 8) => (16_usize, &self.swiglu16_8b),
            (false, 8) => (32_usize, &self.swiglu32_8b),
            _ => {
                return Err(BackendError::InvalidArgs {
                    kernel: "qmm_marlin_swiglu",
                    reason: format!("unsupported Marlin bit-width {}", w.bits),
                });
            }
        };
        let tg_x = (w.out_dim as usize).div_ceil(32);
        let tg_y = (m as usize).div_ceil(bm);
        let total_tiles = tg_x.saturating_mul(tg_y);
        let split_k = self.choose_split_k(total_tiles, k_tiles);
        let params = MarlinGemmParams {
            m,
            n: w.out_dim,
            k: w.in_dim,
            split_k,
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_marlin)?;
        batch.set_buffer(2, w.sb_marlin)?;
        batch.set_buffer(3, y)?;
        batch.set_buffer(4, self.partial.view())?;
        batch.set_buffer(5, self.done.view())?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((tg_x, tg_y, split_k as usize), (32, 4, 1))
    }

    /// Encodes fused `hc_scale_silu + hc.up (Marlin) + hc_post_mix + inject` for any `S >= 1`
    /// (`HC == 4`, `D % 16 == 0`, `lowrank % 64 == 0`). Uses direct Marlin GEMV for `S <= 4` and
    /// low-SMEM `BM=16` (`256` CTAs at `B=32`, zero wave-tail!) for `S >= 5`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_up_post_mix_marlin(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: MarlinView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        let params = MarlinHcUpParams {
            s,
            hc,
            d,
            lowrank,
            down_dim,
            emit_inject: u32::from(emit_inject),
        };
        let tg_x = (d as usize).div_ceil(16);
        if s <= 2 {
            let kernel = match up.bits {
                4 => &self.hc_up_gemv_4b,
                8 => &self.hc_up_gemv_8b,
                _ => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "hc_up_post_mix_marlin_gemv",
                        reason: format!("unsupported Marlin bit-width {}", up.bits),
                    });
                }
            };
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, down)?;
            batch.set_buffer(1, normed)?;
            batch.set_buffer(2, up.w_marlin)?;
            batch.set_buffer(3, up.sb_marlin)?;
            batch.set_buffer(4, mixed_out)?;
            batch.set_buffer(5, inject_out)?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups((tg_x, 1, 1), (32, 4, 1));
        }
        // Use BM=16 (`hc_up16_*`, 4 CTAs/SM -> 432 CTAs/wave) through `S<=32` (`clade:RFC-131` M1):
        // at `S=32` (`256` CTAs), BM=16 finishes in ONE wave (0 wave tail!) and the second M-tile
        // hits A100's 40 MB L2 cache for `hc.up` (`2.16 MB`), whereas BM=32 (`128` CTAs on 108 SMs)
        // suffers a 1.18-wave tail across all 81 HC layers! For `S>=33` (`S=64, 96`), BM=32 with
        // 4 CTAs/SM launches `256`/`384` CTAs in a single wave.
        let (bm, kernel) = match (s <= 32, up.bits) {
            (true, 4) => (16_usize, &self.hc_up16_4b),
            (false, 4) => (32_usize, &self.hc_up32_4b),
            (true, 8) => (16_usize, &self.hc_up16_8b),
            (false, 8) => (32_usize, &self.hc_up32_8b),
            _ => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_up_post_mix_marlin",
                    reason: format!("unsupported Marlin bit-width {}", up.bits),
                });
            }
        };
        let tg_y = (s as usize).div_ceil(bm);
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, down)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, up.w_marlin)?;
        batch.set_buffer(3, up.sb_marlin)?;
        batch.set_buffer(4, mixed_out)?;
        batch.set_buffer(5, inject_out)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))
    }

    /// Fused SM80+ HC `[none | bf16 | f32 inject] + grouped RMSNorm -> normed_out + Marlin
    /// down_proj` (`S <= 4`, `HC == 4`, `D <= 2048 && D % 128 == 0`, `bits in {4, 8}`,
    /// `clade:RFC-129` M1 Fusion A).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_inject_norm_down_marlin(
        &self,
        batch: &mut B::Batch,
        h_in: B::View<'_>,
        h_out: B::View<'_>,
        prev_x: B::View<'_>,
        inject: B::View<'_>,
        w_norm: B::View<'_>,
        normed_out: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        down_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        inject_mode: u32,
        eps: f32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MarlinHcInjectNormDownParams {
            s: u32,
            hc: u32,
            d: u32,
            n: u32,
            inject_mode: u32,
            eps: f32,
        }
        let kernel = match down_marlin.bits {
            4 => &self.hc_inject_norm_down_4b,
            8 => &self.hc_inject_norm_down_8b,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_inject_norm_down_marlin",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        let p = MarlinHcInjectNormDownParams {
            s,
            hc,
            d,
            n: down_marlin.out_dim,
            inject_mode,
            eps,
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, h_in)?;
        batch.set_buffer(1, h_out)?;
        batch.set_buffer(2, prev_x)?;
        batch.set_buffer(3, inject)?;
        batch.set_buffer(4, w_norm)?;
        batch.set_buffer(5, normed_out)?;
        batch.set_buffer(6, down_marlin.w_marlin)?;
        batch.set_buffer(7, down_marlin.sb_marlin)?;
        batch.set_buffer(8, down_out)?;
        batch.set_bytes(9, &p)?;
        let n_tiles = (down_marlin.out_dim as usize).div_ceil(16);
        batch.dispatch_threadgroups((n_tiles, s as usize, 1), (32, 8, 1))
    }
}
