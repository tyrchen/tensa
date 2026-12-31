//! Grouped and batched 4-bit MoE decode/prefill and Metal 4.1 chained NAX launchers.

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, QuantView, Result,
};

use super::Qwen4Kernels;
use crate::params::MoeParams;

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes fused 4-bit g64 MoE `gate_proj + up_proj + SwiGLU` reading `x` once.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_gate_up_swiglu_4b(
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
        let rows = self.quant.tuning().rows.moe_gate_up.max(1) as usize;
        let num_sgs = (params.i as usize).div_ceil(rows);
        let grid_y =
            num_sgs
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "encode_moe_gate_up_swiglu_4b",
                    reason: format!("grid_y overflow for i={}", params.i),
                })?;
        let grid_z = params
            .s
            .checked_mul(params.top_k)
            .map(|v| v as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_moe_gate_up_swiglu_4b",
                reason: format!("grid_z overflow: s={}, top_k={}", params.s, params.top_k),
            })?;
        batch.set_kernel(&self.moe_gate_up_swiglu_4b)?;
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

    /// Encodes fused 4-bit g64 MoE 8-expert `down_proj + weighted_sum + sigmoid(shared_gate) *
    /// shared_out` in one dispatch (zero `[S, 8, D]` intermediate DRAM buffer!).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_down_combine_4b(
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
        batch.set_kernel(&self.moe_down_combine_4b)?;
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
        let rows = self.quant.tuning().rows.moe_down.max(1) as usize;
        let num_sgs = (params.d as usize).div_ceil(rows);
        let grid_y =
            num_sgs
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "encode_moe_down_combine_4b",
                    reason: format!("grid_y overflow for d={}", params.d),
                })?;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Whether the fused MoE `down_combine + shared_down` kernel supports this shape and weight.
    #[must_use]
    pub const fn can_fuse_moe_shared_down(
        &self,
        params: MoeParams,
        shared_inter: u32,
        shared_bits: u32,
        shared_g: u32,
    ) -> bool {
        self.moe_down_shared_combine.is_some()
            && params.s > 0
            && params.s <= 4
            && shared_inter > 0
            && shared_inter.is_multiple_of(shared_g)
            && matches!(shared_bits, 8 | 6 | 4)
            && matches!(shared_g, 64 | 128)
    }

    /// Encodes fused 4-bit g64 MoE 8-expert `down_proj + weighted_sum + sigmoid(shared_gate) *
    /// (shared_act @ shared_down^T)` in ONE dispatch, eliminating the standalone `shared_down`
    /// launch and `[S, D]` `shared_out` DRAM round-trip.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the backend did not enable the fused kernel or
    /// the shape/bit-width is unsupported.
    pub fn moe_down_shared_combine(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_act: B::View<'_>,
        shared_down: QuantView<'_, B>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeDownSharedParams {
            base: MoeParams,
            shared_i: u32,
            shared_g: u32,
        }
        let Some(kernels) = &self.moe_down_shared_combine else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_down_shared_combine",
                reason: "fused MoE down+shared_down kernel not loaded on this backend".to_owned(),
            });
        };
        if !self.can_fuse_moe_shared_down(
            params,
            shared_down.in_dim,
            shared_down.bits,
            shared_down.group_size,
        ) {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_down_shared_combine",
                reason: format!(
                    "unsupported shape s={} shared_i={} bits={} g={}",
                    params.s, shared_down.in_dim, shared_down.bits, shared_down.group_size
                ),
            });
        }
        let slot = match shared_down.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "moe_down_shared_combine",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, down_w)?;
        batch.set_buffer(4, down_s)?;
        batch.set_buffer(5, down_b)?;
        batch.set_buffer(6, shared_act)?;
        batch.set_buffer(7, shared_down.w_q)?;
        batch.set_buffer(8, shared_down.scales)?;
        batch.set_buffer(9, shared_down.biases)?;
        batch.set_buffer(10, shared_gate_logit)?;
        batch.set_buffer(11, out)?;
        batch.set_bytes(
            12,
            &MoeDownSharedParams {
                base: params,
                shared_i: shared_down.in_dim,
                shared_g: shared_down.group_size,
            },
        )?;
        let rows = self.quant.tuning().rows.moe_down.max(1) as usize;
        let num_sgs = (params.d as usize).div_ceil(rows);
        let grid_y =
            num_sgs
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "moe_down_shared_combine",
                    reason: format!("grid_y overflow for d={}", params.d),
                })?;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes Expert-Grouped Sorted 4-bit MoE Prefill (`S >= 8`, up to `S = 512`):
    /// 1. `moe_bucket_sort_native` -> groups all `S * top_k` token-expert pairs by expert (`< 5
    ///    us`)
    /// 2. `moe_grouped_gate_up_swiglu_4b` -> reads each expert's 4-bit `gate/up` ONCE per 16 tokens
    /// 3. `moe_grouped_down_4b` -> reads each expert's 4-bit `down` ONCE per 16 tokens
    /// 4. `moe_combine_shared_native` -> reduces `top_k` weighted outputs + `sigmoid(shared_gate) *
    ///    shared_out`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_grouped_prefill_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        self.moe_grouped_prefill_4b_inner(
            batch,
            x,
            top_idx,
            top_weights,
            gate_w,
            gate_s,
            gate_b,
            up_w,
            up_s,
            up_b,
            down_w,
            down_s,
            down_b,
            shared_out,
            shared_gate_logit,
            expert_offsets,
            sorted_slots,
            inter_buf,
            expert_out_buf,
            out,
            params,
            false,
        )
    }

    /// Like [`Self::moe_grouped_prefill_4b`], skipping `moe_bucket_sort` when `expert_offsets` and
    /// `sorted_slots` were already populated by [`Self::moe_topk8_bucket_sort`].
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_prefill_4b_presorted(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        self.moe_grouped_prefill_4b_inner(
            batch,
            x,
            top_idx,
            top_weights,
            gate_w,
            gate_s,
            gate_b,
            up_w,
            up_s,
            up_b,
            down_w,
            down_s,
            down_b,
            shared_out,
            shared_gate_logit,
            expert_offsets,
            sorted_slots,
            inter_buf,
            expert_out_buf,
            out,
            params,
            true,
        )
    }

    /// Encodes routed MoE experts only, leaving the shared expert branch independent so callers
    /// (such as external heterogeneous prefill accelerators, `clade:DES-566`) can overlap the
    /// shared branch on another compute unit before calling [`Self::moe_finish_shared`].
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_routed_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        self.moe_grouped_routed_4b_inner(
            batch,
            x,
            top_idx,
            top_weights,
            gate_w,
            gate_s,
            gate_b,
            up_w,
            up_s,
            up_b,
            down_w,
            down_s,
            down_b,
            expert_offsets,
            sorted_slots,
            inter_buf,
            expert_out_buf,
            params,
            false,
        )
    }

    /// Joins routed expert outputs with a completed shared expert branch (`clade:DES-566`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_finish_shared(
        &self,
        batch: &mut B::Batch,
        expert_out_buf: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        // 4. Vectorized `bfloat4` reduction across `top_k` slots + `sigmoid(shared_gate) *
        //    shared_out`.
        batch.set_kernel(&self.moe_combine_shared)?;
        batch.set_buffer(0, expert_out_buf)?;
        batch.set_buffer(1, shared_out)?;
        batch.set_buffer(2, shared_gate_logit)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_prefill_4b_inner(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
        presorted: bool,
    ) -> Result<()> {
        self.moe_grouped_routed_4b_inner(
            batch,
            x,
            top_idx,
            top_weights,
            gate_w,
            gate_s,
            gate_b,
            up_w,
            up_s,
            up_b,
            down_w,
            down_s,
            down_b,
            expert_offsets,
            sorted_slots,
            inter_buf,
            expert_out_buf,
            params,
            presorted,
        )?;
        self.moe_finish_shared(
            batch,
            expert_out_buf,
            shared_out,
            shared_gate_logit,
            out,
            params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_routed_4b_inner(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        params: MoeParams,
        presorted: bool,
    ) -> Result<()> {
        if !presorted {
            // 1. Counting sort `S * top_k` slots into 256 expert buckets on GPU.
            batch.set_kernel(&self.moe_bucket_sort)?;
            batch.set_buffer(0, top_idx)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_bytes(3, &params)?;
            batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
            batch.barrier()?;
        }

        let grid_z = if self.quant.tuning().grouped_moe_compact_experts {
            (params.e as usize).min((params.s as usize).saturating_mul(params.top_k as usize))
        } else {
            params.e as usize
        };

        if params.s <= self.quant.tuning().compact_moe_qmv_max_s
            && let Some((compact_gu, compact_dn)) = &self.moe_compact_qmv_4b
        {
            // 2. Zero-TG-memory compact active-expert fused `gate_proj + up_proj + SwiGLU` (NR=2).
            let gu_grid_y = (params.i as usize)
                .div_ceil(2)
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "moe_compact_qmv_gate_up_4b",
                    reason: format!("grid_y overflow for i={}", params.i),
                })?;
            batch.set_kernel(compact_gu)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_buffer(3, gate_w)?;
            batch.set_buffer(4, gate_s)?;
            batch.set_buffer(5, gate_b)?;
            batch.set_buffer(6, up_w)?;
            batch.set_buffer(7, up_s)?;
            batch.set_buffer(8, up_b)?;
            batch.set_buffer(9, inter_buf)?;
            batch.set_bytes(10, &params)?;
            batch.dispatch_threads((32, gu_grid_y, grid_z), (32, 4, 1))?;
            batch.barrier()?;

            // 3. Zero-TG-memory compact active-expert `down_proj` (NR=4, single weight load for
            //    K=512).
            let dn_grid_y = (params.d as usize)
                .div_ceil(4)
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "moe_compact_qmv_down_4b",
                    reason: format!("grid_y overflow for d={}", params.d),
                })?;
            batch.set_kernel(compact_dn)?;
            batch.set_buffer(0, inter_buf)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_buffer(3, top_weights)?;
            batch.set_buffer(4, down_w)?;
            batch.set_buffer(5, down_s)?;
            batch.set_buffer(6, down_b)?;
            batch.set_buffer(7, expert_out_buf)?;
            batch.set_bytes(8, &params)?;
            batch.dispatch_threads((32, dn_grid_y, grid_z), (32, 4, 1))?;
            batch.barrier()?;
        } else if self.p4.use_chained_moe
            && params.e <= 256
            && let (Some(zero_k), Some(chain_k), Some(sync_buf)) = (
                &self.p4.moe_chained_zero,
                &self.p4.moe_chained_nax,
                &self.p4.moe_chained_sync,
            )
        {
            // Opt-in Metal 4.1 deadlock-free chained NAX MoE (`TENSA_CHAINED_MOE=1`,
            // `clade:DES-476` P4): eliminates the chip-wide barrier between `gate_up` and `down`!
            batch.set_kernel(zero_k)?;
            batch.set_buffer(0, sync_buf.view())?;
            batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
            batch.barrier()?;

            let gu_tiles = (params.i as usize).div_ceil(64);
            let dn_tiles = (params.d as usize).div_ceil(64);
            batch.set_kernel(chain_k)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_buffer(3, top_weights)?;
            batch.set_buffer(4, gate_w)?;
            batch.set_buffer(5, gate_s)?;
            batch.set_buffer(6, gate_b)?;
            batch.set_buffer(7, up_w)?;
            batch.set_buffer(8, up_s)?;
            batch.set_buffer(9, up_b)?;
            batch.set_buffer(10, down_w)?;
            batch.set_buffer(11, down_s)?;
            batch.set_buffer(12, down_b)?;
            batch.set_buffer(13, inter_buf)?;
            batch.set_buffer(14, expert_out_buf)?;
            batch.set_buffer(15, sync_buf.view())?;
            batch.set_bytes(16, &params)?;
            batch.dispatch_threadgroups((gu_tiles.max(dn_tiles), 1, grid_z), (32, 4, 1))?;
            batch.barrier()?;
        } else {
            // Split hot experts across `grid.y` M-tiles for large prefill batches (`S >= 256`) on
            // backends whose grouped MoE kernels stride `tgid.y`/`num_tgs.y` (`clade:DES-566`).
            let m_splits = if self.quant.tuning().grouped_moe_m_tile_splits && params.s >= 256 {
                ((params.s as usize) / 128).clamp(1, 8)
            } else {
                1
            };

            // 2. Expert-grouped tiled fused `gate_proj + up_proj + SwiGLU` (`TM=32, BN=64, BK=64`).
            batch.set_kernel(&self.moe_grouped_gate_up_4b)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_buffer(3, gate_w)?;
            batch.set_buffer(4, gate_s)?;
            batch.set_buffer(5, gate_b)?;
            batch.set_buffer(6, up_w)?;
            batch.set_buffer(7, up_s)?;
            batch.set_buffer(8, up_b)?;
            batch.set_buffer(9, inter_buf)?;
            batch.set_bytes(10, &params)?;
            let gu_bn = self.quant.tuning().grouped_moe_gate_up_bn.max(1) as usize;
            batch.dispatch_threadgroups(
                ((params.i as usize).div_ceil(gu_bn), m_splits, grid_z),
                (32, 4, 1),
            )?;
            batch.barrier()?;

            // 3. Expert-grouped tiled `down_proj` (`TM=32, BN=64, BK=64`).
            batch.set_kernel(&self.moe_grouped_down_4b)?;
            batch.set_buffer(0, inter_buf)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_buffer(3, top_weights)?;
            batch.set_buffer(4, down_w)?;
            batch.set_buffer(5, down_s)?;
            batch.set_buffer(6, down_b)?;
            batch.set_buffer(7, expert_out_buf)?;
            batch.set_bytes(8, &params)?;
            let dn_bn = self.quant.tuning().grouped_moe_down_bn.max(1) as usize;
            batch.dispatch_threadgroups(
                ((params.d as usize).div_ceil(dn_bn), m_splits, grid_z),
                (32, 4, 1),
            )?;
            batch.barrier()?;
        }

        Ok(())
    }

    /// Directly invokes Metal 4.1 deadlock-free chained NAX grouped MoE (`gate+up+SwiGLU` ->
    /// coherent handoff -> `down_proj * top_weights`) for parity/stress tests (`clade:DES-476` P4).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if chained NAX MoE is unavailable (e.g. Metal 3).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_chained_grouped_nax_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let (Some(zero_k), Some(chain_k), Some(sync_buf)) = (
            &self.p4.moe_chained_zero,
            &self.p4.moe_chained_nax,
            &self.p4.moe_chained_sync,
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_chained_grouped_nax_4b",
                reason: "Metal 4.1 chained NAX MoE unavailable on this backend/tier".to_owned(),
            });
        };
        let grid_z =
            (params.e as usize).min((params.s as usize).saturating_mul(params.top_k as usize));
        batch.set_kernel(zero_k)?;
        batch.set_buffer(0, sync_buf.view())?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
        batch.barrier()?;

        let gu_tiles = (params.i as usize).div_ceil(64);
        let dn_tiles = (params.d as usize).div_ceil(64);
        batch.set_kernel(chain_k)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, expert_offsets)?;
        batch.set_buffer(2, sorted_slots)?;
        batch.set_buffer(3, top_weights)?;
        batch.set_buffer(4, gate_w)?;
        batch.set_buffer(5, gate_s)?;
        batch.set_buffer(6, gate_b)?;
        batch.set_buffer(7, up_w)?;
        batch.set_buffer(8, up_s)?;
        batch.set_buffer(9, up_b)?;
        batch.set_buffer(10, down_w)?;
        batch.set_buffer(11, down_s)?;
        batch.set_buffer(12, down_b)?;
        batch.set_buffer(13, inter_buf)?;
        batch.set_buffer(14, expert_out_buf)?;
        batch.set_buffer(15, sync_buf.view())?;
        batch.set_bytes(16, &params)?;
        batch.dispatch_threadgroups((gu_tiles.max(dn_tiles), 1, grid_z), (32, 4, 1))
    }
}
