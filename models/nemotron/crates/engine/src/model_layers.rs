//! Per-layer forward encoders (`Mamba-2`, `ReLU² MoE`, `NoPE GQA`, `Dense MLP`) for
//! [`NemotronEngine`] (`clade:RFC-160`, `clade:PLAN-122`).
//!
//! Separated from `model.rs` to keep core engine modules concise and well within the 1,100-line
//! boundary gate.
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    KvHadamardParams, KvRotQuant4bParams, MAMBA2_MAX_CHUNK_SIZE, MOE_ROUTER_MAX_EXPERTS,
    Mamba2ConvParams, Mamba2NormParams, Mamba2SsmParams, MoeFusedRouterParams,
    MoeSigmoidRouterParams, NopeAttnParams, NopeKvAppendParams, kv_rot_4b_group_size,
};

use crate::{
    cache::{AttnLayerCache, NemotronCache},
    config::{AttnSlotIdx, LayerSlot, MambaSlotIdx, MlpSlotIdx, MoeSlotIdx},
    error::{NemotronError, Result},
    model::{NemotronEngine, SPLIT_KV_MIN_LEN},
    model_scratch::{MAX_CHUNKS_PER_WINDOW, MAX_KV_SPLITS},
    speculative::SpeculativeMambaStage,
    weights::NemotronLinearTag,
};

impl<B: Backend> NemotronEngine<B> {
    pub(crate) fn encode_backbone_with_stage(
        &self,
        enc: &mut B::Batch,
        t: usize,
        cache: &NemotronCache<B>,
        spec_stage: Option<&SpeculativeMambaStage<B>>,
    ) -> Result<()> {
        let d = self.cfg.hidden_size;
        let eps = self.cfg.norm_eps;
        let side = self.weights.side_weights();
        let start_pos = cache.seq_len();
        let num_layers = self.schedule.slots.len();

        let ids_view = self.scratch.token_ids_host.slice(0, t * 4)?;
        let hidden_view = self.scratch.hidden_bf16.slice(0, t * d * 2)?;
        let norm_view = self.scratch.norm_bf16.slice(0, t * d * 2)?;
        let delta_view = self.scratch.delta_bf16.slice(0, t * d * 2)?;

        self.weights
            .embed_bf16(enc, &self.ops, ids_view, hidden_view, t)?;
        enc.barrier()?;

        if num_layers == 0 {
            self.ops
                .rmsnorm_bf16(enc, hidden_view, side.norm_f.view(), norm_view, t, d, eps)?;
            enc.barrier()?;
            return Ok(());
        }

        // Initial pre-RMSNorm for layer 0.
        self.ops.rmsnorm_bf16(
            enc,
            hidden_view,
            side.layer_norms[0].view(),
            norm_view,
            t,
            d,
            eps,
        )?;
        enc.barrier()?;

        for (l, slot) in self.schedule.slots.iter().enumerate() {
            let next_norm_w = if l + 1 < num_layers {
                side.layer_norms[l + 1].view()
            } else {
                side.norm_f.view()
            };
            match *slot {
                LayerSlot::Mamba { slot: ms, .. } => {
                    self.encode_mamba_layer(enc, ms, norm_view, delta_view, t, cache, spec_stage)?;
                    enc.barrier()?;
                    self.ops.add_rmsnorm_bf16(
                        enc,
                        hidden_view,
                        delta_view,
                        next_norm_w,
                        hidden_view,
                        norm_view,
                        1.0,
                        t,
                        d,
                        eps,
                    )?;
                }
                LayerSlot::Moe { slot: es, .. } => {
                    self.encode_moe_layer_and_norm(
                        enc,
                        es,
                        hidden_view,
                        norm_view,
                        next_norm_w,
                        t,
                        eps,
                    )?;
                }
                LayerSlot::Attention { slot: aslot, .. } => {
                    self.encode_attn_layer(enc, aslot, norm_view, delta_view, t, start_pos, cache)?;
                    enc.barrier()?;
                    self.ops.add_rmsnorm_bf16(
                        enc,
                        hidden_view,
                        delta_view,
                        next_norm_w,
                        hidden_view,
                        norm_view,
                        1.0,
                        t,
                        d,
                        eps,
                    )?;
                }
                LayerSlot::Mlp { slot: mps, .. } => {
                    self.encode_mlp_layer(enc, mps, norm_view, delta_view, t)?;
                    enc.barrier()?;
                    self.ops.add_rmsnorm_bf16(
                        enc,
                        hidden_view,
                        delta_view,
                        next_norm_w,
                        hidden_view,
                        norm_view,
                        1.0,
                        t,
                        d,
                        eps,
                    )?;
                }
            }
            enc.barrier()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mamba_layer(
        &self,
        enc: &mut B::Batch,
        slot: MambaSlotIdx,
        norm_bf16: B::View<'_>,
        delta_bf16: B::View<'_>,
        t: usize,
        cache: &NemotronCache<B>,
        spec_stage: Option<&SpeculativeMambaStage<B>>,
    ) -> Result<()> {
        let side = self
            .weights
            .side_weights()
            .mamba
            .get(slot.0)
            .ok_or_else(|| {
                NemotronError::InvalidArgument(format!("missing Mamba side {slot:?}"))
            })?;
        let state = cache.mamba_slot(slot)?;

        let in_stride = self.cfg.mamba_in_proj_dim();
        let d_inner = self.cfg.mamba_d_inner();
        let conv_dim = self.cfg.mamba_conv_dim();

        let proj_in = self
            .scratch
            .mamba_in_proj_bf16
            .slice(0, t * in_stride * 2)?;
        let x_bc = self.scratch.mamba_x_bc_bf16.slice(0, t * conv_dim * 2)?;
        let y_f32 = self.scratch.mamba_y_f32.slice(0, t * d_inner * 4)?;
        let normed_bf16 = self.scratch.mamba_normed_bf16.slice(0, t * d_inner * 2)?;

        // 1. Fused input projection [T, in_proj_dim] = [z | x_B_C | dt]
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::MambaIn(slot),
            norm_bf16,
            proj_in,
            t,
        )?;
        enc.barrier()?;

        // 2. Causal Conv1d + optional bias + SiLU -> x_bc & next conv_state
        let (conv_prev, conv_next) = state.conv_views();
        let conv_p = Mamba2ConvParams {
            num_tokens: t as u32,
            in_stride: in_stride as u32,
            conv_off: d_inner as u32,
            conv_dim: conv_dim as u32,
            conv_k: self.cfg.conv_kernel as u32,
            has_bias: u32::from(side.conv_b.is_some()),
            pad0: 0,
            pad1: 0,
        };
        if let Some(stage) = spec_stage
            && (2..=4).contains(&t)
        {
            self.ops.mamba2.conv1d_silu_verify_bf16(
                enc,
                proj_in,
                conv_prev,
                side.conv_w.view(),
                side.conv_b.as_ref().map(DeviceBuffer::view),
                x_bc,
                conv_next,
                stage.conv_stage_view(slot)?,
                conv_p,
            )?;
        } else {
            self.ops.mamba2.conv1d_silu_bf16(
                enc,
                proj_in,
                conv_prev,
                side.conv_w.view(),
                side.conv_b.as_ref().map(DeviceBuffer::view),
                x_bc,
                conv_next,
                conv_p,
            )?;
        }
        enc.barrier()?;

        // 3. Selective SSM recurrence (T == 1 step, 2..=4 zero-replay verify, or Chunked SSD)
        let (dt_min, dt_max) = self.cfg.time_step_limit;
        let chunk_q = self.cfg.chunk_size.clamp(1, MAMBA2_MAX_CHUNK_SIZE);
        if t == 1 {
            let ssm_p = Mamba2SsmParams {
                num_tokens: 1,
                in_stride: in_stride as u32,
                dt_off: (d_inner + conv_dim) as u32,
                conv_dim: conv_dim as u32,
                num_heads: self.cfg.mamba_num_heads as u32,
                d_head: self.cfg.mamba_head_dim as u32,
                n_state: self.cfg.ssm_state_size as u32,
                n_groups: self.cfg.n_groups as u32,
                chunk_size: chunk_q as u32,
                num_chunks: 1,
                dt_min,
                dt_max,
            };
            self.ops.mamba2.ssm_step_f32(
                enc,
                x_bc,
                proj_in,
                side.a_log.view(),
                side.dt_bias.view(),
                side.d_skip.view(),
                state.ssm_state_f32.view(),
                y_f32,
                ssm_p,
            )?;
        } else if let Some(stage) = spec_stage
            && (2..=4).contains(&t)
        {
            let ssm_p = Mamba2SsmParams {
                num_tokens: t as u32,
                in_stride: in_stride as u32,
                dt_off: (d_inner + conv_dim) as u32,
                conv_dim: conv_dim as u32,
                num_heads: self.cfg.mamba_num_heads as u32,
                d_head: self.cfg.mamba_head_dim as u32,
                n_state: self.cfg.ssm_state_size as u32,
                n_groups: self.cfg.n_groups as u32,
                chunk_size: chunk_q as u32,
                num_chunks: 1,
                dt_min,
                dt_max,
            };
            self.ops.mamba2.ssm_verify_f32(
                enc,
                x_bc,
                proj_in,
                side.a_log.view(),
                side.dt_bias.view(),
                side.d_skip.view(),
                state.ssm_state_f32.view(),
                stage.ssm_stage_view(slot)?,
                y_f32,
                ssm_p,
            )?;
        } else {
            let win_max_tokens = MAX_CHUNKS_PER_WINDOW * chunk_q;
            let mut win_start = 0usize;
            while win_start < t {
                let win_len = (t - win_start).min(win_max_tokens);
                let win_chunks = win_len.div_ceil(chunk_q);
                let x_bc_w = self
                    .scratch
                    .mamba_x_bc_bf16
                    .slice(win_start * conv_dim * 2, win_len * conv_dim * 2)?;
                let proj_w = self
                    .scratch
                    .mamba_in_proj_bf16
                    .slice(win_start * in_stride * 2, win_len * in_stride * 2)?;
                let y_w = self
                    .scratch
                    .mamba_y_f32
                    .slice(win_start * d_inner * 4, win_len * d_inner * 4)?;
                let ssm_p = Mamba2SsmParams {
                    num_tokens: win_len as u32,
                    in_stride: in_stride as u32,
                    dt_off: (d_inner + conv_dim) as u32,
                    conv_dim: conv_dim as u32,
                    num_heads: self.cfg.mamba_num_heads as u32,
                    d_head: self.cfg.mamba_head_dim as u32,
                    n_state: self.cfg.ssm_state_size as u32,
                    n_groups: self.cfg.n_groups as u32,
                    chunk_size: chunk_q as u32,
                    num_chunks: win_chunks as u32,
                    dt_min,
                    dt_max,
                };
                self.ops.mamba2.chunked_ssd_window_f32(
                    enc,
                    x_bc_w,
                    proj_w,
                    side.a_log.view(),
                    side.dt_bias.view(),
                    side.d_skip.view(),
                    state.ssm_state_f32.view(),
                    self.scratch.mamba_dt_f32.view(),
                    self.scratch.mamba_acs_f32.view(),
                    self.scratch.mamba_chunk_states_f32.view(),
                    y_w,
                    ssm_p,
                )?;
                win_start += win_len;
                if win_start < t {
                    enc.barrier()?;
                }
            }
        }
        enc.barrier()?;

        // 4. MambaRMSNormGated (norm_before_gate = false, eps = norm_eps)
        let norm_p = Mamba2NormParams {
            num_tokens: t as u32,
            in_stride: in_stride as u32,
            d_inner: d_inner as u32,
            n_groups: self.cfg.n_groups as u32,
            eps: self.cfg.norm_eps,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        self.ops.mamba2.grouped_rmsnorm_gated_bf16(
            enc,
            y_f32,
            proj_in,
            side.gated_norm_w.view(),
            normed_bf16,
            norm_p,
        )?;
        enc.barrier()?;

        // 5. Output projection [T, D]
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::MambaOut(slot),
            normed_bf16,
            delta_bf16,
            t,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_layer_and_norm(
        &self,
        enc: &mut B::Batch,
        slot: MoeSlotIdx,
        hidden_bf16: B::View<'_>,
        norm_bf16: B::View<'_>,
        next_norm_w: B::View<'_>,
        t: usize,
        eps: f32,
    ) -> Result<()> {
        let router = self
            .weights
            .side_weights()
            .moe_routers
            .get(slot.0)
            .ok_or_else(|| {
                NemotronError::InvalidArgument(format!("missing MoE router {slot:?}"))
            })?;
        let d = self.cfg.hidden_size;
        let e = self.cfg.n_routed_experts;
        let k = self.cfg.num_experts_per_tok;
        let pairs = t * k;

        let logits_bf16 = self.scratch.moe_router_logits_bf16.slice(0, t * e * 2)?;
        let topk_idx = self.scratch.moe_topk_idx_u32.slice(0, pairs * 4)?;
        let topk_w = self.scratch.moe_topk_w_f32.slice(0, pairs * 4)?;
        let inter_bf16 = self
            .scratch
            .moe_inter_bf16
            .slice(0, pairs * self.cfg.moe_intermediate_size * 2)?;
        let out_f32 = self.scratch.moe_out_f32.slice(0, t * d * 4)?;

        let has_shared = self.cfg.n_shared_experts == 1;
        let i_sh = self.cfg.moe_shared_expert_intermediate_size;
        let sh_out_opt = if has_shared {
            Some(self.scratch.moe_shared_out_bf16.slice(0, t * d * 2)?)
        } else {
            None
        };

        if t <= 4 && e <= MOE_ROUTER_MAX_EXPERTS {
            // Decode & speculative verify (`1 <= t <= 4`) concurrent DAG:
            //   - On Metal (narrower GPU, low launch overhead): single-dispatch fused
            //     `linear_sigmoid_bias_topk_bf16` || `shared_up`.
            //   - On CUDA (wide 100+ SM GPUs like Blackwell): `linear_bf16` fans out across `ceil(E
            //     / 8)` CTAs in parallel (`bf16_gemv` / `bf16_gemv_smallm`) overlapped with
            //     `shared_up`, followed by direct `sigmoid_bias_topk_bf16` (no `bf16_to_f32` cast)
            //     overlapped with `relu2(sh_inter)`.
            //   Using identical ungrouped routed kernels for `1 <= t <= 4` avoids 46 CSR
            //   tile-build/reduce dispatches on verify steps AND keeps T=2..=4 numerically
            //   identical to T=1.
            if self.ops.is_cuda {
                self.ops.linear_bf16(
                    enc,
                    norm_bf16,
                    router.gate_w_bf16.view(),
                    logits_bf16,
                    t,
                    d,
                    e,
                )?;
                if has_shared {
                    let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
                    self.weights.linear_bf16(
                        enc,
                        &self.ops,
                        NemotronLinearTag::MoeSharedUp(slot),
                        norm_bf16,
                        sh_inter,
                        t,
                    )?;
                }
                enc.barrier()?;

                let rp = MoeSigmoidRouterParams {
                    num_tokens: t as u32,
                    num_experts: e as u32,
                    top_k: k as u32,
                    n_group: self.cfg.n_group as u32,
                    topk_group: self.cfg.topk_group as u32,
                    has_bias: u32::from(router.e_score_correction_bias.is_some()),
                    norm_topk_prob: u32::from(self.cfg.norm_topk_prob),
                    route_scale: self.cfg.routed_scaling_factor,
                    norm_eps: 1e-20,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                self.ops.router.sigmoid_bias_topk_bf16(
                    enc,
                    logits_bf16,
                    router
                        .e_score_correction_bias
                        .as_ref()
                        .map(DeviceBuffer::view),
                    topk_idx,
                    topk_w,
                    rp,
                )?;
                if has_shared {
                    let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
                    self.ops
                        .relu2_moe
                        .relu2_bf16(enc, sh_inter, sh_inter, t * i_sh)?;
                }
                enc.barrier()?;

                if has_shared && self.weights.supports_split_moe_small() {
                    let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
                    let sh_out = self.scratch.moe_shared_out_bf16.slice(0, t * d * 2)?;
                    self.weights.moe_routed_up_small_bf16(
                        enc, &self.ops, slot, norm_bf16, topk_idx, inter_bf16, t,
                    )?;
                    self.weights.linear_bf16(
                        enc,
                        &self.ops,
                        NemotronLinearTag::MoeSharedDown(slot),
                        sh_inter,
                        sh_out,
                        t,
                    )?;
                    enc.barrier()?;

                    self.weights.moe_routed_down_small_f32(
                        enc, &self.ops, slot, inter_bf16, topk_idx, topk_w, out_f32, t,
                    )?;
                } else {
                    if has_shared {
                        let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
                        let sh_out = self.scratch.moe_shared_out_bf16.slice(0, t * d * 2)?;
                        self.weights.linear_bf16(
                            enc,
                            &self.ops,
                            NemotronLinearTag::MoeSharedDown(slot),
                            sh_inter,
                            sh_out,
                            t,
                        )?;
                    }
                    self.weights.moe_routed_f32(
                        enc, &self.ops, slot, norm_bf16, topk_idx, topk_w, inter_bf16, out_f32,
                        None, t,
                    )?;
                }
                enc.barrier()?;

                self.ops.relu2_moe.add3_f32_bf16_rmsnorm_bf16(
                    enc,
                    hidden_bf16,
                    out_f32,
                    sh_out_opt,
                    next_norm_w,
                    norm_bf16,
                    t,
                    d,
                    eps,
                )?;
                return Ok(());
            }

            let fp = MoeFusedRouterParams {
                num_tokens: t as u32,
                hidden_dim: d as u32,
                num_experts: e as u32,
                top_k: k as u32,
                n_group: self.cfg.n_group as u32,
                topk_group: self.cfg.topk_group as u32,
                has_bias: u32::from(router.e_score_correction_bias.is_some()),
                norm_topk_prob: u32::from(self.cfg.norm_topk_prob),
                route_scale: self.cfg.routed_scaling_factor,
                norm_eps: 1e-20,
                pad0: 0,
                pad1: 0,
            };
            self.ops.router.linear_sigmoid_bias_topk_bf16(
                enc,
                norm_bf16,
                router.gate_w_bf16.view(),
                router
                    .e_score_correction_bias
                    .as_ref()
                    .map(DeviceBuffer::view),
                topk_idx,
                topk_w,
                fp,
            )?;
            if has_shared {
                let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
                self.weights.linear_bf16(
                    enc,
                    &self.ops,
                    NemotronLinearTag::MoeSharedUp(slot),
                    norm_bf16,
                    sh_inter,
                    t,
                )?;
            }
            enc.barrier()?;

            if has_shared && self.weights.supports_split_moe_small() {
                let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
                let sh_out = self.scratch.moe_shared_out_bf16.slice(0, t * d * 2)?;
                self.ops
                    .relu2_moe
                    .relu2_bf16(enc, sh_inter, sh_inter, t * i_sh)?;
                self.weights.moe_routed_up_small_bf16(
                    enc, &self.ops, slot, norm_bf16, topk_idx, inter_bf16, t,
                )?;
                enc.barrier()?;

                self.weights.linear_bf16(
                    enc,
                    &self.ops,
                    NemotronLinearTag::MoeSharedDown(slot),
                    sh_inter,
                    sh_out,
                    t,
                )?;
                self.weights.moe_routed_down_small_f32(
                    enc, &self.ops, slot, inter_bf16, topk_idx, topk_w, out_f32, t,
                )?;
            } else {
                if has_shared {
                    let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
                    let sh_out = self.scratch.moe_shared_out_bf16.slice(0, t * d * 2)?;
                    self.ops
                        .relu2_moe
                        .relu2_bf16(enc, sh_inter, sh_inter, t * i_sh)?;
                    enc.barrier()?;
                    self.weights.linear_bf16(
                        enc,
                        &self.ops,
                        NemotronLinearTag::MoeSharedDown(slot),
                        sh_inter,
                        sh_out,
                        t,
                    )?;
                }
                self.weights.moe_routed_f32(
                    enc, &self.ops, slot, norm_bf16, topk_idx, topk_w, inter_bf16, out_f32, None, t,
                )?;
            }
            enc.barrier()?;

            self.ops.relu2_moe.add3_f32_bf16_rmsnorm_bf16(
                enc,
                hidden_bf16,
                out_f32,
                sh_out_opt,
                next_norm_w,
                norm_bf16,
                t,
                d,
                eps,
            )?;
            return Ok(());
        }

        // Prefill path (T > 4): overlap router linear with shared_up, then direct BF16
        // sigmoid_bias_topk_bf16 (zero bf16_to_f32 cast/barrier) with relu2(sh_inter).
        self.ops.linear_bf16(
            enc,
            norm_bf16,
            router.gate_w_bf16.view(),
            logits_bf16,
            t,
            d,
            e,
        )?;
        if has_shared {
            let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
            self.weights.linear_bf16(
                enc,
                &self.ops,
                NemotronLinearTag::MoeSharedUp(slot),
                norm_bf16,
                sh_inter,
                t,
            )?;
        }
        enc.barrier()?;

        let rp = MoeSigmoidRouterParams {
            num_tokens: t as u32,
            num_experts: e as u32,
            top_k: k as u32,
            n_group: self.cfg.n_group as u32,
            topk_group: self.cfg.topk_group as u32,
            has_bias: u32::from(router.e_score_correction_bias.is_some()),
            norm_topk_prob: u32::from(self.cfg.norm_topk_prob),
            route_scale: self.cfg.routed_scaling_factor,
            norm_eps: 1e-20,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        self.ops.router.sigmoid_bias_topk_bf16(
            enc,
            logits_bf16,
            router
                .e_score_correction_bias
                .as_ref()
                .map(DeviceBuffer::view),
            topk_idx,
            topk_w,
            rp,
        )?;
        if has_shared {
            let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
            self.ops
                .relu2_moe
                .relu2_bf16(enc, sh_inter, sh_inter, t * i_sh)?;
        }
        enc.barrier()?;

        if has_shared {
            let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
            let sh_out = self.scratch.moe_shared_out_bf16.slice(0, t * d * 2)?;
            self.weights.linear_bf16(
                enc,
                &self.ops,
                NemotronLinearTag::MoeSharedDown(slot),
                sh_inter,
                sh_out,
                t,
            )?;
        }

        let grouped = if t >= 2 {
            Some((
                self.scratch.moe_tiles_buf.view(),
                self.scratch.moe_tile_count_buf.view(),
                self.scratch.moe_partial_out_f32.view(),
            ))
        } else {
            None
        };
        self.weights.moe_routed_f32(
            enc, &self.ops, slot, norm_bf16, topk_idx, topk_w, inter_bf16, out_f32, grouped, t,
        )?;
        enc.barrier()?;

        self.ops.relu2_moe.add3_f32_bf16_rmsnorm_bf16(
            enc,
            hidden_bf16,
            out_f32,
            sh_out_opt,
            next_norm_w,
            norm_bf16,
            t,
            d,
            eps,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_attn_layer(
        &self,
        enc: &mut B::Batch,
        slot: AttnSlotIdx,
        norm_bf16: B::View<'_>,
        delta_bf16: B::View<'_>,
        t: usize,
        start_pos: usize,
        cache: &NemotronCache<B>,
    ) -> Result<()> {
        let hq = self.cfg.num_attention_heads;
        let hkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;

        let q = self.scratch.attn_q_bf16.slice(0, t * hq * hd * 2)?;
        let k = self.scratch.attn_k_bf16.slice(0, t * hkv * hd * 2)?;
        let v = self.scratch.attn_v_bf16.slice(0, t * hkv * hd * 2)?;
        let o = self.scratch.attn_out_bf16.slice(0, t * hq * hd * 2)?;

        // 1. Q, K, V projections (100% NoPE: no RoPE, no QK-Norm)
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnQ(slot),
            norm_bf16,
            q,
            t,
        )?;
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnK(slot),
            norm_bf16,
            k,
            t,
        )?;
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnV(slot),
            norm_bf16,
            v,
            t,
        )?;
        enc.barrier()?;

        // 2. Append KV + NoPE causal GQA FlashAttention / Split-KV FlashDecoding
        self.encode_attn_core(enc, slot, q, k, v, o, t, start_pos, cache)?;
        enc.barrier()?;

        // 3. Output projection [T, D]
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnO(slot),
            o,
            delta_bf16,
            t,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_attn_core(
        &self,
        enc: &mut B::Batch,
        slot: AttnSlotIdx,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        t: usize,
        start_pos: usize,
        cache: &NemotronCache<B>,
    ) -> Result<()> {
        let hq = self.cfg.num_attention_heads;
        let hkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let kv_len = start_pos + t;
        let scale = 1.0 / (hd as f32).sqrt();

        let num_splits = if t == 1 && kv_len >= SPLIT_KV_MIN_LEN {
            if self.ops.is_cuda() {
                // Fixed Split-KV partition count on CUDA keeps the `GraphCache` grid signature
                // 100% invariant from `kv_len = 256` to `32,768` (empty splits early-exit in O(1)),
                // avoiding `cuGraphInstantiate` stalls every 128 tokens.
                16u32.min(MAX_KV_SPLITS as u32)
            } else {
                kv_len.div_ceil(128).clamp(2, MAX_KV_SPLITS) as u32
            }
        } else {
            1
        };
        let attn_p = NopeAttnParams {
            q_len: t as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            n_heads: hq as u32,
            n_kv_heads: hkv as u32,
            head_dim: hd as u32,
            num_splits,
            group_size: kv_rot_4b_group_size(hd) as u32,
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };

        match cache.attn_slot(slot)? {
            AttnLayerCache::Bf16 {
                k: k_cache,
                v: v_cache,
            } => {
                let app_p = NopeKvAppendParams {
                    num_tokens: t as u32,
                    n_kv_heads: hkv as u32,
                    head_dim: hd as u32,
                    start_pos: start_pos as u32,
                    capacity: cache.max_context() as u32,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                self.ops.nope_attn.kv_append_bf16(
                    enc,
                    k,
                    v,
                    k_cache.view(),
                    v_cache.view(),
                    app_p,
                )?;
                enc.barrier()?;
                if t == 1 && kv_len >= SPLIT_KV_MIN_LEN {
                    self.ops.nope_attn.gqa_decode_splitkv_bf16(
                        enc,
                        q,
                        k_cache.view(),
                        v_cache.view(),
                        self.scratch.attn_split_o_f32.view(),
                        self.scratch.attn_split_lse_f32.view(),
                        o,
                        attn_p,
                    )?;
                } else {
                    self.ops.nope_attn.gqa_attn_bf16(
                        enc,
                        q,
                        k_cache.view(),
                        v_cache.view(),
                        o,
                        attn_p,
                    )?;
                }
            }
            AttnLayerCache::RotQ4 {
                k_packed,
                k_meta,
                v_packed,
                v_meta,
                group_size,
            } => {
                let rot_p = KvRotQuant4bParams {
                    num_tokens: t as u32,
                    n_kv_heads: hkv as u32,
                    head_dim: hd as u32,
                    group_size: *group_size as u32,
                    start_pos: start_pos as u32,
                    capacity: cache.max_context() as u32,
                    page_size: 0,
                    num_pages: 0,
                };
                let had_p = KvHadamardParams {
                    num_rows: (t * hq) as u32,
                    head_dim: hd as u32,
                    pad0: 0,
                    pad1: 0,
                };
                self.ops.kv_rot.rot_quant_4b_bf16(
                    enc,
                    k,
                    None,
                    k_packed.view(),
                    k_meta.view(),
                    rot_p,
                )?;
                self.ops.kv_rot.rot_quant_4b_bf16(
                    enc,
                    v,
                    None,
                    v_packed.view(),
                    v_meta.view(),
                    rot_p,
                )?;
                self.ops.kv_rot.hadamard_rot_bf16(enc, q, q, had_p)?;
                enc.barrier()?;
                if t == 1 && kv_len >= SPLIT_KV_MIN_LEN {
                    self.ops.nope_attn.gqa_decode_splitkv_rotq4_bf16(
                        enc,
                        q,
                        k_packed.view(),
                        k_meta.view(),
                        v_packed.view(),
                        v_meta.view(),
                        self.scratch.attn_split_o_f32.view(),
                        self.scratch.attn_split_lse_f32.view(),
                        o,
                        attn_p,
                    )?;
                } else {
                    self.ops.nope_attn.gqa_attn_rotq4_bf16(
                        enc,
                        q,
                        k_packed.view(),
                        k_meta.view(),
                        v_packed.view(),
                        v_meta.view(),
                        o,
                        attn_p,
                    )?;
                }
                enc.barrier()?;
                // Self-inverse FWHT on output O.
                self.ops.kv_rot.hadamard_rot_bf16(enc, o, o, had_p)?;
            }
        }
        Ok(())
    }

    pub(crate) fn encode_mlp_layer(
        &self,
        enc: &mut B::Batch,
        slot: MlpSlotIdx,
        norm_bf16: B::View<'_>,
        delta_bf16: B::View<'_>,
        t: usize,
    ) -> Result<()> {
        let inter = self.cfg.intermediate_size;
        let h = self.scratch.mlp_inter_bf16.slice(0, t * inter * 2)?;
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::MlpUp(slot),
            norm_bf16,
            h,
            t,
        )?;
        enc.barrier()?;
        self.ops.relu2_moe.relu2_bf16(enc, h, h, t * inter)?;
        enc.barrier()?;
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::MlpDown(slot),
            h,
            delta_bf16,
            t,
        )
    }
}
