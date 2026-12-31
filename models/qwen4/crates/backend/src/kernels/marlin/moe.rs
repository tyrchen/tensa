//! Persistent and small-batch Marlin MoE kernel launchers (`marlin_ops.cu`).

use tensa_core::{Backend, CommandList, DeviceBuffer, KernelEncoder, Result};

use super::{MARLIN_MOE_MAX_TASKS, MarlinKernels, MarlinMoeParams, MarlinView};
use crate::params::MoeParams;

#[allow(clippy::too_many_arguments)]
impl<B: Backend> MarlinKernels<B> {
    /// Step 1 of Dynamic Marlin MoE: bucket-sorts `top_idx` into `expert_offsets` + `sorted_slots`
    /// and emits the flat compacted `BM=16` non-empty task queue into internal `moe_tasks`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub(crate) fn moe_build_tasks(
        &self,
        batch: &mut B::Batch,
        top_idx: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let mp = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: 1,
        };
        batch.set_kernel(&self.moe_build_tasks)?;
        batch.set_buffer(0, top_idx)?;
        batch.set_buffer(1, expert_offsets)?;
        batch.set_buffer(2, sorted_slots)?;
        batch.set_buffer(3, self.moe_tasks.view())?;
        batch.set_buffer(4, self.moe_tasks_meta.view())?;
        batch.set_bytes(5, &mp)?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Step 2 of Dynamic Marlin MoE: persistent `8 * sm_count` 2-warp CTA grid executing paired
    /// `gate_up_swiglu` over compacted non-empty tasks (`BN_OUT=16`, 3-stage `cp.async`, zero empty
    /// blocks).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gate_up_swiglu_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let max_tasks = (params.s as usize)
            .saturating_mul(params.top_k as usize)
            .min(MARLIN_MOE_MAX_TASKS / 2);
        let n_blocks = (params.i as usize).div_ceil(64);
        let max_work = max_tasks.saturating_mul(n_blocks);
        let persistent = (self.sm_count as usize).saturating_mul(6);
        let grid_x = max_work.min(persistent).max(1);
        let mp = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(grid_x).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_gate_up_4b)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, sorted_slots)?;
        batch.set_buffer(2, self.moe_tasks.view())?;
        batch.set_buffer(3, self.moe_tasks_meta.view())?;
        batch.set_buffer(4, gu_marlin.w_marlin)?;
        batch.set_buffer(5, gu_marlin.sb_marlin)?;
        batch.set_buffer(6, inter_out)?;
        batch.set_bytes(7, &mp)?;
        batch.dispatch_threadgroups((grid_x, 1, 1), (32, 4, 1))
    }

    /// Step 3 of Dynamic Marlin MoE: persistent `8 * sm_count` 2-warp CTA grid executing weighted
    /// `down_proj` over compacted non-empty tasks (`BN=32`, 3-stage `cp.async`, zero empty blocks).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_down_4b(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        expert_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let max_tasks = (params.s as usize)
            .saturating_mul(params.top_k as usize)
            .min(MARLIN_MOE_MAX_TASKS / 2);
        let n_blocks = (params.d as usize).div_ceil(128);
        let max_work = max_tasks.saturating_mul(n_blocks);
        let persistent = (self.sm_count as usize).saturating_mul(6);
        let grid_x = max_work.min(persistent).max(1);
        let mp = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(grid_x).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_down_4b)?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, sorted_slots)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, self.moe_tasks.view())?;
        batch.set_buffer(4, self.moe_tasks_meta.view())?;
        batch.set_buffer(5, down_marlin.w_marlin)?;
        batch.set_buffer(6, down_marlin.sb_marlin)?;
        batch.set_buffer(7, expert_out)?;
        batch.set_bytes(8, &mp)?;
        batch.dispatch_threadgroups((grid_x, 1, 1), (32, 4, 1))
    }

    /// Seeds the L2-hot FP32 MoE accumulator `accum_f32 [S, D]` with
    /// `sigmoid(shared_gate_logit) * shared_out` (`clade:RFC-129` M1 Branch 1 tail).
    pub(crate) fn moe_seed_accum_f32(
        &self,
        batch: &mut B::Batch,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let seed_p = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: 1,
        };
        batch.set_kernel(&self.moe_seed_accum_f32)?;
        batch.set_buffer(0, shared_out)?;
        batch.set_buffer(1, shared_gate_logit)?;
        batch.set_buffer(2, accum_f32)?;
        batch.set_bytes(3, &seed_p)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (32, 4, 1))
    }

    /// Split-queue hybrid persistent Marlin MoE Gate+Up+SwiGLU (`moe_gate_up_small_4b` ||
    /// `moe_gate_up_4b`, `clade:RFC-129` M1 Branch 0 tail).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gate_up_f32_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let max_tasks = (params.s as usize)
            .saturating_mul(params.top_k as usize)
            .min(MARLIN_MOE_MAX_TASKS / 2);

        if params.s < 16 {
            let small_gu_warps = max_tasks.saturating_mul((params.i as usize).div_ceil(8));
            let small_gu_grid = small_gu_warps
                .div_ceil(4)
                .min((self.sm_count as usize).saturating_mul(8))
                .max(1);
            let small_gu_p = MarlinMoeParams {
                s: params.s,
                d: params.d,
                i: params.i,
                e: params.e,
                top_k: params.top_k,
                grid_x: u32::try_from(small_gu_grid).unwrap_or(u32::MAX),
            };
            batch.set_kernel(&self.moe_gate_up_small_4b)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, sorted_slots)?;
            batch.set_buffer(2, self.moe_tasks.view())?;
            batch.set_buffer(3, self.moe_tasks_meta.view())?;
            batch.set_buffer(4, gu_marlin.w_marlin)?;
            batch.set_buffer(5, gu_marlin.sb_marlin)?;
            batch.set_buffer(6, inter_out)?;
            batch.set_bytes(7, &small_gu_p)?;
            batch.dispatch_threadgroups((small_gu_grid, 1, 1), (32, 4, 1))?;
        }

        let tc_gu_blocks = (params.i as usize).div_ceil(64);
        let tc_gu_grid = max_tasks
            .saturating_mul(tc_gu_blocks)
            .min((self.sm_count as usize).saturating_mul(6))
            .max(1);
        let tc_gu_p = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(tc_gu_grid).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_gate_up_4b)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, sorted_slots)?;
        batch.set_buffer(2, self.moe_tasks.view())?;
        batch.set_buffer(3, self.moe_tasks_meta.view())?;
        batch.set_buffer(4, gu_marlin.w_marlin)?;
        batch.set_buffer(5, gu_marlin.sb_marlin)?;
        batch.set_buffer(6, inter_out)?;
        batch.set_bytes(7, &tc_gu_p)?;
        batch.dispatch_threadgroups((tc_gu_grid, 1, 1), (32, 4, 1))
    }

    /// Split-queue hybrid persistent Marlin MoE Down + L2-hot FP32 `atomicAdd` into pre-seeded
    /// `accum_f32` (`moe_down_small_f32_4b` || `moe_down_f32_4b`, `clade:RFC-129` M1 post-join).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_down_f32_4b(
        &self,
        batch: &mut B::Batch,
        inter_out: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let max_tasks = (params.s as usize)
            .saturating_mul(params.top_k as usize)
            .min(MARLIN_MOE_MAX_TASKS / 2);

        if params.s < 16 {
            let small_dn_warps = max_tasks.saturating_mul((params.d as usize).div_ceil(16));
            let small_dn_grid = small_dn_warps
                .div_ceil(4)
                .min((self.sm_count as usize).saturating_mul(8))
                .max(1);
            let small_dn_p = MarlinMoeParams {
                s: params.s,
                d: params.d,
                i: params.i,
                e: params.e,
                top_k: params.top_k,
                grid_x: u32::try_from(small_dn_grid).unwrap_or(u32::MAX),
            };
            batch.set_kernel(&self.moe_down_small_f32_4b)?;
            batch.set_buffer(0, inter_out)?;
            batch.set_buffer(1, sorted_slots)?;
            batch.set_buffer(2, top_weights)?;
            batch.set_buffer(3, self.moe_tasks.view())?;
            batch.set_buffer(4, self.moe_tasks_meta.view())?;
            batch.set_buffer(5, down_marlin.w_marlin)?;
            batch.set_buffer(6, down_marlin.sb_marlin)?;
            batch.set_buffer(7, accum_f32)?;
            batch.set_bytes(8, &small_dn_p)?;
            batch.dispatch_threadgroups((small_dn_grid, 1, 1), (32, 4, 1))?;
        }

        let tc_dn_blocks = (params.d as usize).div_ceil(64);
        let tc_dn_grid = max_tasks
            .saturating_mul(tc_dn_blocks)
            .min((self.sm_count as usize).saturating_mul(6))
            .max(1);
        let tc_dn_p = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(tc_dn_grid).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_down_f32_4b)?;
        batch.set_buffer(0, inter_out)?;
        batch.set_buffer(1, sorted_slots)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, self.moe_tasks.view())?;
        batch.set_buffer(4, self.moe_tasks_meta.view())?;
        batch.set_buffer(5, down_marlin.w_marlin)?;
        batch.set_buffer(6, down_marlin.sb_marlin)?;
        batch.set_buffer(7, accum_f32)?;
        batch.set_bytes(8, &tc_dn_p)?;
        batch.dispatch_threadgroups((tc_dn_grid, 1, 1), (32, 4, 1))
    }

    /// Split-queue hybrid persistent Marlin MoE with L2-hot FP32 `atomicAdd` accumulation:
    /// - Stage A (concurrent): `moe_seed_accum_f32` || `moe_gate_up_small_4b` || `moe_gate_up_4b`
    /// - Barrier
    /// - Stage B (concurrent): `moe_down_small_f32_4b` || `moe_down_f32_4b` -> `accum_f32 [S, D]`
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_exec_f32_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        inter_out: B::View<'_>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        self.moe_seed_accum_f32(batch, shared_out, shared_gate_logit, accum_f32, params)?;
        self.moe_gate_up_f32_4b(batch, x, sorted_slots, gu_marlin, inter_out, params)?;
        batch.barrier()?;
        self.moe_down_f32_4b(
            batch,
            inter_out,
            sorted_slots,
            top_weights,
            down_marlin,
            accum_f32,
            params,
        )
    }

    /// Small-S (`S <= 2`) direct Marlin MoE Gate+Up+SwiGLU GEMV (`(I/8, top_k, S)` CTAs, zero task
    /// queue).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gemv_gate_up_swiglu_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let pair_tiles = (params.i as usize).div_ceil(8);
        let mp = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(pair_tiles).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_gemv_gate_up_4b)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, gu_marlin.w_marlin)?;
        batch.set_buffer(3, gu_marlin.sb_marlin)?;
        batch.set_buffer(4, inter_out)?;
        batch.set_bytes(5, &mp)?;
        batch.dispatch_threadgroups(
            (pair_tiles, params.top_k as usize, params.s as usize),
            (32, 4, 1),
        )
    }

    /// Small-S (`S <= 2`) fused Marlin MoE Down + Weighted Sum + Shared Combine GEMV (zero
    /// `expert_out` DRAM round-trip, zero `moe_combine_shared` launch).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gemv_down_combine_4b(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        block_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let n_tiles = (params.d as usize).div_ceil(16);
        let mp = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(n_tiles).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_gemv_down_combine_4b)?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, down_marlin.w_marlin)?;
        batch.set_buffer(4, down_marlin.sb_marlin)?;
        batch.set_buffer(5, shared_out)?;
        batch.set_buffer(6, shared_gate_logit)?;
        batch.set_buffer(7, block_out)?;
        batch.set_bytes(8, &mp)?;
        batch.dispatch_threadgroups((n_tiles, params.s as usize, 1), (32, 4, 1))
    }
}
