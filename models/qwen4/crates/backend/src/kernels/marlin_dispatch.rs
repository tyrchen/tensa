//! SM80+ Marlin weight repack, dense GEMM, HC, and MoE dispatch wrappers on [`Qwen4Kernels`].

use tensa_core::{Backend, BackendError, CommandList, KernelEncoder, QuantWeight, Result};

use super::{MarlinView, MarlinWeight, Qwen4Kernels};
use crate::params::MoeParams;

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Repacks a standard 2-D affine quantized weight `[N, K]` (`bits in {4, 8}`, `K % 64 == 0`)
    /// on GPU into [`MarlinWeight`].
    ///
    /// # Errors
    ///
    /// Propagates validation, allocation, or encoder errors.
    pub fn marlin_repack_linear(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        w: &QuantWeight<B>,
    ) -> Result<MarlinWeight<B>> {
        let Some(m) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "marlin_repack_linear",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        m.repack_linear(dev, batch, w)
    }

    /// Repacks a 3-D affine quantized stack `[E, N, K]` (`bits in {4, 8}`, `K % 64 == 0`) on GPU
    /// into [`MarlinWeight`].
    ///
    /// # Errors
    ///
    /// Propagates validation, allocation, or encoder errors.
    pub fn marlin_repack_3d(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        e: u32,
        n: u32,
        k: u32,
        bits: u32,
        g: u32,
    ) -> Result<MarlinWeight<B>> {
        let Some(m) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "marlin_repack_3d",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        m.repack_3d(dev, batch, w_q, scales, biases, e, n, k, bits, g)
    }

    /// Repacks paired `(gate[E, I, K], up[E, I, K])` weights into one fused Marlin gate+up weight.
    ///
    /// # Errors
    ///
    /// Propagates validation, allocation, or encoder errors.
    pub fn marlin_repack_gate_up(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        e: u32,
        i: u32,
        k: u32,
        bits: u32,
        g: u32,
    ) -> Result<MarlinWeight<B>> {
        let Some(m) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "marlin_repack_gate_up",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        m.repack_gate_up(
            dev, batch, gate_w, gate_s, gate_b, up_w, up_s, up_b, e, i, k, bits, g,
        )
    }

    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` via SM80+ Zero-SMEM Marlin GEMM.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qmm_marlin(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MarlinView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "qmm_marlin",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.qmm_marlin(batch, x, w, y, m)
    }

    /// Encodes fused `y [M, I] = silu(x @ W_gate^T) * (x @ W_up^T)` via SM80+ Marlin GEMM.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qmm_marlin_swiglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MarlinView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "qmm_marlin_swiglu",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.qmm_marlin_swiglu(batch, x, w, y, m)
    }

    /// Encodes fused HC `scale_silu + hc.up (Marlin) + post_mix + inject` for any `S >= 1`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn hc_up_post_mix_marlin(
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
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_post_mix_marlin",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.hc_up_post_mix_marlin(
            batch,
            down,
            normed,
            up,
            mixed_out,
            inject_out,
            s,
            hc,
            d,
            lowrank,
            down_dim,
            emit_inject,
        )
    }

    /// Encodes Stage 1 of Dynamic Marlin MoE (`moe_build_marlin_tasks_native`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_build_marlin_tasks(
        &self,
        batch: &mut B::Batch,
        top_idx: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_build_marlin_tasks",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_build_tasks(batch, top_idx, expert_offsets, sorted_slots, params)
    }

    /// Encodes Stages 2–4 of Dynamic Marlin MoE (`gate_up_swiglu` -> `down` -> `combine_shared`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_marlin_exec_and_combine_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_exec_and_combine_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_gate_up_swiglu_4b(batch, x, sorted_slots, gu_marlin, inter_buf, params)?;
        batch.barrier()?;
        mk.moe_down_4b(
            batch,
            inter_buf,
            sorted_slots,
            top_weights,
            down_marlin,
            expert_out_buf,
            params,
        )?;
        batch.barrier()?;
        batch.set_kernel(&self.moe_combine_shared)?;
        batch.set_buffer(0, expert_out_buf)?;
        batch.set_buffer(1, shared_out)?;
        batch.set_buffer(2, shared_gate_logit)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
    }

    /// Split-queue hybrid persistent Marlin MoE with L2-hot FP32 `atomicAdd` accumulation into
    /// `accum_f32 [S, D]` (eliminates `expert_out` HBM traffic and `moe_combine_shared`!).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_marlin_exec_f32_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        inter_buf: B::View<'_>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_exec_f32_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_exec_f32_4b(
            batch,
            x,
            sorted_slots,
            top_weights,
            gu_marlin,
            down_marlin,
            shared_out,
            shared_gate_logit,
            inter_buf,
            accum_f32,
            params,
        )
    }

    /// Seeds the L2-hot FP32 MoE accumulator `accum_f32 [S, D]` with
    /// `sigmoid(shared_gate_logit) * shared_out` (used in dual-branch DAG overlap, `clade:RFC-129`
    /// M1).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_seed_accum_f32(
        &self,
        batch: &mut B::Batch,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_seed_accum_f32",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_seed_accum_f32(batch, shared_out, shared_gate_logit, accum_f32, params)
    }

    /// Split-queue hybrid persistent Marlin MoE Gate+Up+SwiGLU stage (`clade:RFC-129` M1 Branch 0).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_marlin_gate_up_f32_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        inter_buf: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_gate_up_f32_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_gate_up_f32_4b(batch, x, sorted_slots, gu_marlin, inter_buf, params)
    }

    /// Unified single-kernel persistent Marlin MoE Down (`BN=128`, 3-stage `cp.async`, zero
    /// `atomicAdd`) writing L2-hot BF16 `expert_out [S * top_k, D]` followed by fused
    /// `moe_combine_shared` (`clade:RFC-132` P0).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_marlin_down_and_combine_4b(
        &self,
        batch: &mut B::Batch,
        inter_buf: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_down_and_combine_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_down_4b(
            batch,
            inter_buf,
            sorted_slots,
            top_weights,
            down_marlin,
            expert_out_buf,
            params,
        )?;
        batch.barrier()?;
        batch.set_kernel(&self.moe_combine_shared)?;
        batch.set_buffer(0, expert_out_buf)?;
        batch.set_buffer(1, shared_out)?;
        batch.set_buffer(2, shared_gate_logit)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
    }

    /// Split-queue hybrid persistent Marlin MoE Down + L2-hot FP32 `atomicAdd` into pre-seeded
    /// `accum_f32` (`clade:RFC-129` M1 post-join).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_marlin_down_f32_4b(
        &self,
        batch: &mut B::Batch,
        inter_buf: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_down_f32_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_down_f32_4b(
            batch,
            inter_buf,
            sorted_slots,
            top_weights,
            down_marlin,
            accum_f32,
            params,
        )
    }

    /// Small-S (`S <= 2`) direct Marlin MoE Gate+Up+SwiGLU GEMV stage (`clade:RFC-129` M1 Branch
    /// 0).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_marlin_gemv_gate_up_swiglu_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        inter_buf: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_gemv_gate_up_swiglu_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_gemv_gate_up_swiglu_4b(batch, x, top_idx, gu_marlin, inter_buf, params)
    }

    /// Small-S (`S <= 2`) direct Marlin MoE Down + shared combine GEMV stage (`clade:RFC-129` M1
    /// post-join).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_marlin_gemv_down_combine_4b(
        &self,
        batch: &mut B::Batch,
        inter_buf: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_gemv_down_combine_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_gemv_down_combine_4b(
            batch,
            inter_buf,
            top_idx,
            top_weights,
            down_marlin,
            shared_out,
            shared_gate_logit,
            out,
            params,
        )
    }

    /// Small-S (`S <= 2`) direct Marlin MoE GEMV path: `moe_marlin_gemv_gate_up_swiglu_4b` ->
    /// `moe_marlin_gemv_down_combine_4b` (skips task queue, `expert_out`, and
    /// `moe_combine_shared`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_marlin_gemv_exec_and_combine_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        inter_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_gemv_exec_and_combine_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_gemv_gate_up_swiglu_4b(batch, x, top_idx, gu_marlin, inter_buf, params)?;
        batch.barrier()?;
        mk.moe_gemv_down_combine_4b(
            batch,
            inter_buf,
            top_idx,
            top_weights,
            down_marlin,
            shared_out,
            shared_gate_logit,
            out,
            params,
        )
    }
}
