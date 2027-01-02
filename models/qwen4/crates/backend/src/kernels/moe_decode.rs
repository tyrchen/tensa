//! MoE router, Top-K, bucket-sort, shared-expert, GGUF, 3-bit, and paged MoE launchers.

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, QuantView, Result,
};
use tensa_ops::GgufMoeView;

use super::{FUSED_ATOMIC_MAX_S, Qwen4Kernels};
use crate::params::{ExpertPagedLayout, MoeParams};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes fused native GGUF 3D MoE Top-K `gate_proj + up_proj + SwiGLU` directly from packed
    /// GGUF expert stacks (`Q8_0`, `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if GGUF MoE pipelines were not loaded, or propagates
    /// argument/encoding errors.
    pub fn gguf_moe_gate_up_swiglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        w_gate: GgufMoeView<'_, B>,
        w_up: GgufMoeView<'_, B>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let gguf = self
            .ops
            .as_ref()
            .and_then(|o| o.gguf_moe.as_ref())
            .ok_or_else(|| BackendError::Pipeline {
                name: "gguf_moe".to_owned(),
                reason: "GGUF MoE pipelines not loaded (use Qwen4Kernels::load_with_gguf_moe)"
                    .to_owned(),
            })?;
        gguf.moe_gate_up_swiglu_bf16(
            batch,
            x,
            top_idx,
            w_gate,
            w_up,
            inter_out,
            params.s as usize,
            params.top_k as usize,
        )
    }

    /// Encodes fused native GGUF 3D MoE Top-K `down_proj + weighted_sum` into `routed_out_buf`
    /// (`[S, D]` BF16), followed by `moe_combine_shared` (`out = routed + sigmoid(sh_gate) *
    /// shared_out`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if GGUF MoE pipelines were not loaded, or propagates
    /// argument/encoding errors.
    pub fn gguf_moe_down_combine_shared(
        &self,
        batch: &mut B::Batch,
        inter_in: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        w_down: GgufMoeView<'_, B>,
        routed_out_buf: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let gguf = self
            .ops
            .as_ref()
            .and_then(|o| o.gguf_moe.as_ref())
            .ok_or_else(|| BackendError::Pipeline {
                name: "gguf_moe".to_owned(),
                reason: "GGUF MoE pipelines not loaded (use Qwen4Kernels::load_with_gguf_moe)"
                    .to_owned(),
            })?;
        gguf.moe_down_weighted_sum_bf16(
            batch,
            inter_in,
            top_idx,
            top_weights,
            w_down,
            routed_out_buf,
            params.s as usize,
            params.top_k as usize,
        )?;
        batch.barrier()?;

        let combine_p = MoeParams { top_k: 1, ..params };
        batch.set_kernel(&self.moe_combine_shared)?;
        batch.set_buffer(0, routed_out_buf)?;
        batch.set_buffer(1, shared_out)?;
        batch.set_buffer(2, shared_gate_logit)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &combine_p)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
    }

    /// Encodes mega-fused `S = 1` MoE shared expert `gate_proj + up_proj + SwiGLU +
    /// shared_expert_gate` in ONE single dispatch (eliminating 80 dispatches/token!).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `gate_up.bits != shared_gate.bits` or
    /// unsupported bits.
    pub fn moe_shared_fused(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_up: QuantView<'_, B>,
        shared_gate: QuantView<'_, B>,
        act_out: B::View<'_>,
        gate_out: B::View<'_>,
        d: u32,
        inter_dim: u32,
    ) -> Result<()> {
        self.moe_shared_fused_m(
            batch,
            x,
            gate_up,
            shared_gate,
            act_out,
            gate_out,
            1,
            d,
            inter_dim,
        )
    }

    /// Whether [`Self::moe_shared_fused_m`] supports this sequence length and bit-width pair.
    #[must_use]
    pub const fn can_fuse_moe_shared_m(&self, s: u32, gu_bits: u32, sg_bits: u32) -> bool {
        if gu_bits != sg_bits || !matches!(gu_bits, 8 | 6 | 4) {
            return false;
        }
        matches!(s, 1..=4)
            || (self.moe_shared_fused_small_m.is_some()
                && s >= 5
                && s <= self.quant.tuning().small_m_fused_max_s)
    }

    /// Encodes mega-fused `S = 1..4` (or `5..=small_m_fused_max_s` on Metal) MoE shared expert
    /// `gate_proj + up_proj + SwiGLU + shared_expert_gate` in one dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `s` or bit-widths are unsupported.
    pub fn moe_shared_fused_m(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_up: QuantView<'_, B>,
        shared_gate: QuantView<'_, B>,
        act_out: B::View<'_>,
        gate_out: B::View<'_>,
        s: u32,
        d: u32,
        inter_dim: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SharedFusedParams {
            d: u32,
            i: u32,
            g_gu: u32,
            g_sg: u32,
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SharedSmallMParams {
            s: u32,
            d: u32,
            i: u32,
            g_gu: u32,
            g_sg: u32,
        }
        if gate_up.bits != shared_gate.bits {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_shared_fused",
                reason: format!(
                    "mismatched bits: gate_up={} vs shared_gate={}",
                    gate_up.bits, shared_gate.bits
                ),
            });
        }
        let slot = match gate_up.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "moe_shared_fused",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        if s >= 5
            && s <= self.quant.tuning().small_m_fused_max_s
            && let Some(kernels) = &self.moe_shared_fused_small_m
        {
            batch.set_kernel(&kernels[slot])?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_up.w_q)?;
            batch.set_buffer(2, gate_up.scales)?;
            batch.set_buffer(3, gate_up.biases)?;
            batch.set_buffer(4, shared_gate.w_q)?;
            batch.set_buffer(5, shared_gate.scales)?;
            batch.set_buffer(6, shared_gate.biases)?;
            batch.set_buffer(7, act_out)?;
            batch.set_buffer(8, gate_out)?;
            batch.set_bytes(
                9,
                &SharedSmallMParams {
                    s,
                    d,
                    i: inter_dim,
                    g_gu: gate_up.group_size,
                    g_sg: shared_gate.group_size,
                },
            )?;
            let num_sgs = (inter_dim as usize).div_ceil(2) + 1;
            let grid_y = num_sgs.div_ceil(4) * 4;
            return batch.dispatch_threads((32, grid_y, 1), (32, 4, 1));
        }
        if !(1..=4).contains(&s) {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_shared_fused",
                reason: format!("unsupported s={s} (expected 1..=4)"),
            });
        }
        batch.set_kernel(&self.moe_shared_fused[(s - 1) as usize][slot])?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, gate_up.w_q)?;
        batch.set_buffer(2, gate_up.scales)?;
        batch.set_buffer(3, gate_up.biases)?;
        batch.set_buffer(4, shared_gate.w_q)?;
        batch.set_buffer(5, shared_gate.scales)?;
        batch.set_buffer(6, shared_gate.biases)?;
        batch.set_buffer(7, act_out)?;
        batch.set_buffer(8, gate_out)?;
        batch.set_bytes(
            9,
            &SharedFusedParams {
                d,
                i: inter_dim,
                g_gu: gate_up.group_size,
                g_sg: shared_gate.group_size,
            },
        )?;
        // One SIMD group per `rows.moe_shared` activation rows, plus the shared-gate group.
        let rows = self.quant.tuning().rows.moe_shared.max(1) as usize;
        let num_sgs = (inter_dim as usize).div_ceil(rows) + 1;
        let grid_y = num_sgs.div_ceil(4) * 4;
        batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))
    }

    /// Encodes ONLY the parallel BF16 MoE router matvec (`logits[S, E] = x @ gate_w^T`), so callers
    /// inside a concurrent encoder can overlap it with `moe_shared_fused`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_router_mv(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_w_bf16: B::View<'_>,
        logits_scratch: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        if params.e == 0 || !params.e.is_multiple_of(32) || params.e > 512 || params.top_k > 16 {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_router_matvec_bf16_native",
                reason: format!("unsupported E={} top_k={}", params.e, params.top_k),
            });
        }
        if params.s >= 64 && params.d.is_multiple_of(64) {
            batch.set_kernel(&self.moe_router_gemm)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_w_bf16)?;
            batch.set_buffer(2, logits_scratch)?;
            batch.set_bytes(3, &params)?;
            batch.dispatch_threadgroups(
                (
                    (params.e as usize).div_ceil(64),
                    (params.s as usize).div_ceil(64),
                    1,
                ),
                (32, 4, 1),
            )
        } else if params.s >= 5
            && params.d.is_multiple_of(256)
            && let Some(router_nax) = &self.moe_router_nax
        {
            batch.set_kernel(router_nax)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_w_bf16)?;
            batch.set_buffer(2, logits_scratch)?;
            batch.set_bytes(3, &params)?;
            batch.dispatch_threadgroups(
                (
                    (params.e as usize).div_ceil(16),
                    (params.s as usize).div_ceil(16),
                    1,
                ),
                (32, 4, 1),
            )
        } else {
            batch.set_kernel(&self.moe_router_mv)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_w_bf16)?;
            batch.set_buffer(2, logits_scratch)?;
            batch.set_bytes(3, &params)?;
            let rows = self.quant.tuning().rows.moe_router.max(1) as usize;
            let num_sgs = (params.e as usize).div_ceil(rows);
            let grid_y = num_sgs.div_ceil(4) * 4;
            batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
        }
    }

    /// Encodes ONLY Top-K + Softmax over `logits[S, E]` so callers inside a concurrent encoder can
    /// overlap it with `shared_down`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_topk8(
        &self,
        batch: &mut B::Batch,
        logits_scratch: B::View<'_>,
        top_idx_out: B::View<'_>,
        top_weights_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        batch.set_kernel(&self.moe_topk8)?;
        batch.set_buffer(0, logits_scratch)?;
        batch.set_buffer(1, top_idx_out)?;
        batch.set_buffer(2, top_weights_out)?;
        batch.set_bytes(3, &params)?;
        let tg_y = (params.s as usize).min(8);
        batch.dispatch_threads((32, params.s as usize, 1), (32, tg_y, 1))
    }

    /// Whether the single-TG fused `moe_topk8_bucket_sort_native` kernel is available and supports
    /// `params` (`S <= 8`, `E <= 256`, `top_k <= 16`).
    #[must_use]
    pub const fn can_fuse_moe_topk_bucket_sort(&self, params: MoeParams) -> bool {
        self.moe_topk8_bucket_sort.is_some()
            && params.s > 0
            && params.s <= 8
            && params.e > 0
            && params.e <= 256
            && params.e.is_multiple_of(32)
            && params.top_k > 0
            && params.top_k <= 16
    }

    /// Encodes single-TG fused Top-K softmax + expert bucket sort for `S <= 8`
    /// (`clade:RES-236` P1-4), eliminating one kernel dispatch and one full-GPU barrier per layer.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_topk8_bucket_sort(
        &self,
        batch: &mut B::Batch,
        logits_scratch: B::View<'_>,
        top_idx_out: B::View<'_>,
        top_weights_out: B::View<'_>,
        expert_offsets_out: B::View<'_>,
        sorted_slots_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        if let Some(kernel) = &self.moe_topk8_bucket_sort
            && self.can_fuse_moe_topk_bucket_sort(params)
        {
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, logits_scratch)?;
            batch.set_buffer(1, top_idx_out)?;
            batch.set_buffer(2, top_weights_out)?;
            batch.set_buffer(3, expert_offsets_out)?;
            batch.set_buffer(4, sorted_slots_out)?;
            batch.set_bytes(5, &params)?;
            return batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        }
        self.moe_topk8(batch, logits_scratch, top_idx_out, top_weights_out, params)?;
        batch.barrier()?;
        batch.set_kernel(&self.moe_bucket_sort)?;
        batch.set_buffer(0, top_idx_out)?;
        batch.set_buffer(1, expert_offsets_out)?;
        batch.set_buffer(2, sorted_slots_out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Whether `encode_moe_block` should dispatch expert-grouped sorted prefill MoE for sequence
    /// length `s` on this backend.
    #[must_use]
    pub const fn prefer_grouped_moe(&self, s: u32) -> bool {
        s >= self.quant.tuning().grouped_moe_min_s
    }

    /// Whether the fused MoE `router + top-k softmax` kernel supports this shape.
    #[must_use]
    pub const fn can_fuse_moe_router_topk(&self, params: MoeParams) -> bool {
        let tc_ok = self.moe_router_topk_tc.is_some()
            && params.s >= 5
            && params.d.is_multiple_of(64)
            && params.s.div_ceil(16) <= FUSED_ATOMIC_MAX_S;
        // On Metal, keep `S >= grouped_moe_min_s` on the Metal 4 NAX router GEMM + fused
        // `moe_topk8_bucket_sort` path so speculative verify (`S = 4..8`) and prefill keep full
        // NAX/bucket-sort fusion while `S = 1..3` eliminate Stage 2 completely.
        let mv_max_s = if !self.quant.tuning().marlin_sm80 && self.moe_router_nax.is_some() {
            let min_g = self.quant.tuning().grouped_moe_min_s;
            if min_g > 1 { min_g - 1 } else { 1 }
        } else {
            FUSED_ATOMIC_MAX_S
        };
        let mv_ok = self.moe_router_topk_fused.is_some() && params.s <= mv_max_s;
        (tc_ok || mv_ok)
            && params.s > 0
            && params.e > 0
            && params.e.is_multiple_of(32)
            && params.e <= 512
            && params.top_k > 0
            && params.top_k <= 16
    }

    /// Encodes full-GPU parallel BF16 MoE router matvec + Top-K selection + Softmax. Uses the
    /// SM80+ Tensor Core fused kernel for `S >= 5` or single-launch atomic matvec kernel for
    /// `S <= 4` when enabled by the backend, otherwise falls back to `moe_router_mv` + `moe_topk8`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_router_topk(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_w_bf16: B::View<'_>,
        logits_scratch: B::View<'_>,
        top_idx_out: B::View<'_>,
        top_weights_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        if self.can_fuse_moe_router_topk(params)
            && params.s >= 5
            && params.d.is_multiple_of(64)
            && params.s.div_ceil(16) <= FUSED_ATOMIC_MAX_S
            && let (Some(tc_kernel), Some(done)) = (&self.moe_router_topk_tc, &self.moe_router_done)
        {
            let blocks_x = (params.e as usize).div_ceil(16);
            let blocks_y = (params.s as usize).div_ceil(16);
            batch.set_kernel(tc_kernel)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_w_bf16)?;
            batch.set_buffer(2, logits_scratch)?;
            batch.set_buffer(3, top_idx_out)?;
            batch.set_buffer(4, top_weights_out)?;
            batch.set_buffer(5, done.view())?;
            batch.set_bytes(6, &params)?;
            batch.dispatch_threadgroups((blocks_x, blocks_y, 1), (32, 2, 1))?;
            batch.barrier()?;
            return self.moe_topk8(batch, logits_scratch, top_idx_out, top_weights_out, params);
        }
        if let (Some(kernel), Some(done)) = (&self.moe_router_topk_fused, &self.moe_router_done)
            && self.can_fuse_moe_router_topk(params)
            && params.s <= FUSED_ATOMIC_MAX_S
        {
            let rows = self.quant.tuning().rows.moe_router.max(1) as usize;
            let blocks_x = (params.e as usize).div_ceil(rows * 4);
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_w_bf16)?;
            batch.set_buffer(2, logits_scratch)?;
            batch.set_buffer(3, top_idx_out)?;
            batch.set_buffer(4, top_weights_out)?;
            batch.set_buffer(5, done.view())?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups((blocks_x, params.s as usize, 1), (32, 4, 1));
        }
        self.moe_router_mv(batch, x, gate_w_bf16, logits_scratch, params)?;
        batch.barrier()?;
        self.moe_topk8(batch, logits_scratch, top_idx_out, top_weights_out, params)
    }

    /// Encodes fused 3-bit g64 routed MoE `gate_proj + up_proj + SwiGLU` (`clade:DES-477` V4-P5).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if 3-bit MoE kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_swiglu_3b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(k) = &self.p4.moe_gate_up_swiglu_3b else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_gate_up_swiglu_3b",
                reason: "3-bit MoE kernels unavailable on this backend".to_owned(),
            });
        };
        let num_sgs = (params.i as usize).div_ceil(2);
        let grid_y = num_sgs.div_ceil(4) * 4;
        let grid_z = (params.s as usize) * (params.top_k as usize);
        batch.set_kernel(k)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, gate_w)?;
        batch.set_buffer(3, gate_s)?;
        batch.set_buffer(4, gate_b)?;
        batch.set_buffer(5, up_w)?;
        batch.set_buffer(6, up_s)?;
        batch.set_buffer(7, up_b)?;
        batch.set_buffer(8, inter_out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threads((32, grid_y, grid_z), (32, 4, 1))
    }

    /// Encodes fused 3-bit g64 routed MoE `down_proj + weighted combine + sigmoid(shared_gate) *
    /// shared_out` (`clade:DES-477` V4-P5).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if 3-bit MoE kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_combine_3b(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(k) = &self.p4.moe_down_combine_3b else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_down_combine_3b",
                reason: "3-bit MoE kernels unavailable on this backend".to_owned(),
            });
        };
        let num_sgs = (params.d as usize).div_ceil(4);
        let grid_y = num_sgs.div_ceil(4) * 4;
        batch.set_kernel(k)?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, down_w)?;
        batch.set_buffer(4, down_s)?;
        batch.set_buffer(5, down_b)?;
        batch.set_buffer(6, shared_out)?;
        batch.set_buffer(7, shared_gate_logit)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes indirect GPU-pointer paged 4-bit g64 MoE `gate + up + SwiGLU` over SLRU slab slots.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if paged MoE kernels are unavailable.
    pub fn moe_gate_up_swiglu_4b_paged(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        expert_addrs: B::View<'_>,
        miss_flag: B::View<'_>,
        inter_out: B::View<'_>,
        params: MoeParams,
        layout: ExpertPagedLayout,
    ) -> Result<()> {
        let Some(k) = &self.moe_gate_up_swiglu_4b_paged else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_gate_up_swiglu_4b_paged",
                reason: "paged MoE kernels unavailable on this backend".to_owned(),
            });
        };
        let nr = self.quant.tuning().rows.moe_gate_up as usize;
        let rows_grid = (params.i as usize).div_ceil(nr);
        let slots = (params.s as usize) * (params.top_k as usize);
        batch.set_kernel(k)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, expert_addrs)?;
        batch.set_buffer(3, miss_flag)?;
        batch.set_buffer(4, inter_out)?;
        batch.set_bytes(5, &params)?;
        batch.set_bytes(6, &layout)?;
        batch.dispatch_threads((32, rows_grid, slots), (32, 4.min(rows_grid.max(1)), 1))
    }

    /// Encodes indirect GPU-pointer paged 4-bit g64 MoE `down_proj + weighted_sum + shared`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if paged MoE kernels are unavailable.
    pub fn moe_down_combine_4b_paged(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        expert_addrs: B::View<'_>,
        miss_flag: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
        layout: ExpertPagedLayout,
    ) -> Result<()> {
        let Some(k) = &self.moe_down_combine_4b_paged else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_down_combine_4b_paged",
                reason: "paged MoE kernels unavailable on this backend".to_owned(),
            });
        };
        let nr = self.quant.tuning().rows.moe_down as usize;
        let rows_grid = (params.d as usize).div_ceil(nr);
        batch.set_kernel(k)?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, expert_addrs)?;
        batch.set_buffer(4, miss_flag)?;
        batch.set_buffer(5, shared_out)?;
        batch.set_buffer(6, shared_gate_logit)?;
        batch.set_buffer(7, out)?;
        batch.set_bytes(8, &params)?;
        batch.set_bytes(9, &layout)?;
        batch.dispatch_threads(
            (32, rows_grid, params.s as usize),
            (32, 4.min(rows_grid.max(1)), 1),
        )
    }
}
