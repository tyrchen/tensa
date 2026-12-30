//! Per-stage GPU latency X-ray profiler for [`NemotronEngine`] (`clade:RFC-160`).
#![forbid(unsafe_code)]

use std::time::Instant;

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    MAMBA2_MAX_CHUNK_SIZE, MOE_ROUTER_MAX_EXPERTS, Mamba2ConvParams, Mamba2NormParams,
    Mamba2SsmParams, MoeFusedRouterParams, MoeSigmoidRouterParams,
};

use crate::{
    cache::{NemotronCache, SsmStateBuffer},
    config::LayerSlot,
    error::{NemotronError, Result},
    model::NemotronEngine,
    weights::NemotronLinearTag,
};

/// Per-component GPU execution latency breakdown (in milliseconds) returned by
/// [`NemotronEngine::profile_chunk`].
#[derive(Debug, Clone, Copy, Default)]
pub struct NemotronProfileBreakdown {
    /// Total tokens evaluated.
    pub num_tokens: usize,
    /// Embedding + initial RMSNorm time (ms).
    pub embed_ms: f64,
    /// All Mamba-2 `in_proj` + `out_proj` linear projections (ms).
    pub mamba_proj_ms: f64,
    /// All Mamba-2 `conv1d` + SSM/Chunked SSD + `MambaRMSNormGated` kernels (ms).
    pub mamba_ssm_ms: f64,
    /// All MoE router linear + Sigmoid-Bias Top-K kernels (ms).
    pub moe_router_ms: f64,
    /// All MoE routed expert kernels (ms).
    pub moe_routed_ms: f64,
    /// All MoE shared expert kernels (ms).
    pub moe_shared_ms: f64,
    /// All Attention `Q/K/V/O` linear projections (ms).
    pub attn_proj_ms: f64,
    /// All NoPE KV append + Attention/Split-KV kernels (ms).
    pub attn_core_ms: f64,
    /// All fused residual add + RMSNorm dispatches (ms).
    pub norm_ms: f64,
    /// Final LM-head projection / argmax (ms).
    pub lm_head_ms: f64,
}

impl<B: Backend> NemotronEngine<B> {
    /// Profiles one chunk (`1 <= tokens.len() <= PREFILL_CHUNK_SIZE`) with per-stage GPU
    /// synchronization to expose exact kernel bottlenecks.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn profile_chunk(
        &mut self,
        tokens: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<NemotronProfileBreakdown> {
        self.validate_tokens_and_budget(tokens, cache)?;
        let t = tokens.len();
        if t > self.scratch.max_chunk {
            return Err(NemotronError::InvalidArgument(format!(
                "profile_chunk len {t} exceeds max_chunk {}",
                self.scratch.max_chunk
            )));
        }
        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, tokens)?;
        if t == 1 {
            self.prepare_solo_attn_devpos(cache)?;
        }

        let mut p = NemotronProfileBreakdown {
            num_tokens: t,
            ..NemotronProfileBreakdown::default()
        };
        let d = self.cfg.hidden_size;
        let eps = self.cfg.norm_eps;
        let side = self.weights.side_weights();
        let start_pos = cache.seq_len();
        let num_layers = self.schedule.slots.len();

        let ids_view = self.scratch.token_ids_host.slice(0, t * 4)?;
        let hidden_view = self.scratch.hidden_bf16.slice(0, t * d * 2)?;
        let norm_view = self.scratch.norm_bf16.slice(0, t * d * 2)?;
        let delta_view = self.scratch.delta_bf16.slice(0, t * d * 2)?;

        let t0 = Instant::now();
        {
            let mut enc = self.dev.begin_unretained_batch()?;
            self.weights
                .embed_bf16(&mut enc, &self.ops, ids_view, hidden_view, t)?;
            enc.barrier()?;
            self.ops.rmsnorm_bf16(
                &mut enc,
                hidden_view,
                side.layer_norms[0].view(),
                norm_view,
                t,
                d,
                eps,
            )?;
            enc.commit_and_wait()?;
        }
        p.embed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        for (l, slot) in self.schedule.slots.iter().enumerate() {
            match *slot {
                LayerSlot::Mamba { slot: ms, .. } => {
                    let s_m = &side.mamba[ms.0];
                    let state = cache.mamba_slot(ms)?;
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

                    let ts = Instant::now();
                    {
                        let mut enc = self.dev.begin_unretained_batch()?;
                        self.weights.linear_bf16(
                            &mut enc,
                            &self.ops,
                            NemotronLinearTag::MambaIn(ms),
                            norm_view,
                            proj_in,
                            t,
                        )?;
                        enc.commit_and_wait()?;
                    }
                    p.mamba_proj_ms += ts.elapsed().as_secs_f64() * 1000.0;

                    let ts = Instant::now();
                    {
                        let mut enc = self.dev.begin_unretained_batch()?;
                        let (conv_prev, conv_next) = state.conv_views();
                        self.ops.mamba2.conv1d_silu_bf16(
                            &mut enc,
                            proj_in,
                            conv_prev,
                            s_m.conv_w.view(),
                            s_m.conv_b.as_ref().map(DeviceBuffer::view),
                            x_bc,
                            conv_next,
                            Mamba2ConvParams {
                                num_tokens: t as u32,
                                in_stride: in_stride as u32,
                                conv_off: d_inner as u32,
                                conv_dim: conv_dim as u32,
                                conv_k: self.cfg.conv_kernel as u32,
                                has_bias: u32::from(s_m.conv_b.is_some()),
                                pad0: 0,
                                pad1: 0,
                            },
                        )?;
                        enc.barrier()?;
                        let (dt_min, dt_max) = self.cfg.time_step_limit;
                        let chunk_q = self.cfg.chunk_size.clamp(1, MAMBA2_MAX_CHUNK_SIZE);
                        let ssm_rows = self.cfg.mamba_num_heads * self.cfg.mamba_head_dim;
                        let ns = self.cfg.ssm_state_size;
                        let ssm_elems = ssm_rows * ns;
                        if t == 1 {
                            let ssm_p = Mamba2SsmParams {
                                num_tokens: 1,
                                in_stride: in_stride as u32,
                                dt_off: (d_inner + conv_dim) as u32,
                                conv_dim: conv_dim as u32,
                                num_heads: self.cfg.mamba_num_heads as u32,
                                d_head: self.cfg.mamba_head_dim as u32,
                                n_state: ns as u32,
                                n_groups: self.cfg.n_groups as u32,
                                chunk_size: chunk_q as u32,
                                num_chunks: 1,
                                dt_min,
                                dt_max,
                            };
                            match state.ssm_state() {
                                SsmStateBuffer::Fp32(buf) => {
                                    self.ops.mamba2.ssm_step_f32(
                                        &mut enc,
                                        x_bc,
                                        proj_in,
                                        s_m.a_log.view(),
                                        s_m.dt_bias.view(),
                                        s_m.d_skip.view(),
                                        buf.view(),
                                        y_f32,
                                        ssm_p,
                                    )?;
                                }
                                SsmStateBuffer::Fp16(buf) => {
                                    self.ops.mamba2.ssm_step_f16(
                                        &mut enc,
                                        x_bc,
                                        proj_in,
                                        s_m.a_log.view(),
                                        s_m.dt_bias.view(),
                                        s_m.d_skip.view(),
                                        buf.view(),
                                        y_f32,
                                        ssm_p,
                                    )?;
                                }
                                SsmStateBuffer::Int8PerRow { data, scales } => {
                                    self.ops.mamba2.ssm_step_i8(
                                        &mut enc,
                                        x_bc,
                                        proj_in,
                                        s_m.a_log.view(),
                                        s_m.dt_bias.view(),
                                        s_m.d_skip.view(),
                                        data.view(),
                                        scales.view(),
                                        y_f32,
                                        ssm_p,
                                    )?;
                                }
                            }
                        } else {
                            let st_f32 = match state.ssm_state() {
                                SsmStateBuffer::Fp32(buf) => buf.view(),
                                SsmStateBuffer::Fp16(buf) => {
                                    self.ops.mamba2.ssm_state_f16_to_f32(
                                        &mut enc,
                                        buf.view(),
                                        self.scratch.mamba_ssm_f32_tmp.view(),
                                        ssm_elems,
                                    )?;
                                    enc.barrier()?;
                                    self.scratch.mamba_ssm_f32_tmp.view()
                                }
                                SsmStateBuffer::Int8PerRow { data, scales } => {
                                    self.ops.mamba2.ssm_state_i8_to_f32(
                                        &mut enc,
                                        data.view(),
                                        scales.view(),
                                        self.scratch.mamba_ssm_f32_tmp.view(),
                                        ssm_rows,
                                        ns,
                                    )?;
                                    enc.barrier()?;
                                    self.scratch.mamba_ssm_f32_tmp.view()
                                }
                            };
                            self.ops.mamba2.chunked_ssd_window_f32(
                                &mut enc,
                                x_bc,
                                proj_in,
                                s_m.a_log.view(),
                                s_m.dt_bias.view(),
                                s_m.d_skip.view(),
                                st_f32,
                                self.scratch.mamba_dt_f32.view(),
                                self.scratch.mamba_acs_f32.view(),
                                self.scratch.mamba_chunk_states_f32.view(),
                                y_f32,
                                Mamba2SsmParams {
                                    num_tokens: t as u32,
                                    in_stride: in_stride as u32,
                                    dt_off: (d_inner + conv_dim) as u32,
                                    conv_dim: conv_dim as u32,
                                    num_heads: self.cfg.mamba_num_heads as u32,
                                    d_head: self.cfg.mamba_head_dim as u32,
                                    n_state: ns as u32,
                                    n_groups: self.cfg.n_groups as u32,
                                    chunk_size: chunk_q as u32,
                                    num_chunks: t.div_ceil(chunk_q) as u32,
                                    dt_min,
                                    dt_max,
                                },
                            )?;
                            match state.ssm_state() {
                                SsmStateBuffer::Fp32(_) => {}
                                SsmStateBuffer::Fp16(buf) => {
                                    enc.barrier()?;
                                    self.ops.mamba2.ssm_state_f32_to_f16(
                                        &mut enc,
                                        self.scratch.mamba_ssm_f32_tmp.view(),
                                        buf.view(),
                                        ssm_elems,
                                    )?;
                                }
                                SsmStateBuffer::Int8PerRow { data, scales } => {
                                    enc.barrier()?;
                                    self.ops.mamba2.ssm_state_f32_to_i8(
                                        &mut enc,
                                        self.scratch.mamba_ssm_f32_tmp.view(),
                                        data.view(),
                                        scales.view(),
                                        ssm_rows,
                                        ns,
                                    )?;
                                }
                            }
                        }
                        enc.barrier()?;
                        self.ops.mamba2.grouped_rmsnorm_gated_bf16(
                            &mut enc,
                            y_f32,
                            proj_in,
                            s_m.gated_norm_w.view(),
                            normed_bf16,
                            Mamba2NormParams {
                                num_tokens: t as u32,
                                in_stride: in_stride as u32,
                                d_inner: d_inner as u32,
                                n_groups: self.cfg.n_groups as u32,
                                eps,
                                pad0: 0,
                                pad1: 0,
                                pad2: 0,
                            },
                        )?;
                        enc.commit_and_wait()?;
                    }
                    p.mamba_ssm_ms += ts.elapsed().as_secs_f64() * 1000.0;

                    let ts = Instant::now();
                    {
                        let mut enc = self.dev.begin_unretained_batch()?;
                        self.weights.linear_bf16(
                            &mut enc,
                            &self.ops,
                            NemotronLinearTag::MambaOut(ms),
                            normed_bf16,
                            delta_view,
                            t,
                        )?;
                        enc.commit_and_wait()?;
                    }
                    p.mamba_proj_ms += ts.elapsed().as_secs_f64() * 1000.0;
                }
                LayerSlot::Moe { slot: es, .. } => {
                    let router = &side.moe_routers[es.0];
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

                    let ts = Instant::now();
                    {
                        let mut enc = self.dev.begin_unretained_batch()?;
                        if t == 1 && !self.ops.is_cuda && e <= MOE_ROUTER_MAX_EXPERTS {
                            self.ops.router.linear_sigmoid_bias_topk_bf16(
                                &mut enc,
                                norm_view,
                                router.gate_w_bf16.view(),
                                router
                                    .e_score_correction_bias
                                    .as_ref()
                                    .map(DeviceBuffer::view),
                                topk_idx,
                                topk_w,
                                MoeFusedRouterParams {
                                    num_tokens: 1,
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
                                },
                            )?;
                        } else {
                            self.ops.linear_bf16(
                                &mut enc,
                                norm_view,
                                router.gate_w_bf16.view(),
                                logits_bf16,
                                t,
                                d,
                                e,
                            )?;
                            enc.barrier()?;
                            self.ops.router.sigmoid_bias_topk_bf16(
                                &mut enc,
                                logits_bf16,
                                router
                                    .e_score_correction_bias
                                    .as_ref()
                                    .map(DeviceBuffer::view),
                                topk_idx,
                                topk_w,
                                MoeSigmoidRouterParams {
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
                                },
                            )?;
                        }
                        enc.commit_and_wait()?;
                    }
                    p.moe_router_ms += ts.elapsed().as_secs_f64() * 1000.0;

                    let ts = Instant::now();
                    {
                        let mut enc = self.dev.begin_unretained_batch()?;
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
                            &mut enc, &self.ops, es, norm_view, topk_idx, topk_w, inter_bf16,
                            out_f32, grouped, t,
                        )?;
                        enc.barrier()?;
                        if self.cfg.n_shared_experts == 0 {
                            self.ops.f32_to_bf16(&mut enc, out_f32, delta_view, t * d)?;
                        }
                        enc.commit_and_wait()?;
                    }
                    p.moe_routed_ms += ts.elapsed().as_secs_f64() * 1000.0;

                    if self.cfg.n_shared_experts == 1 {
                        let i_sh = self.cfg.moe_shared_expert_intermediate_size;
                        let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
                        let sh_out = self.scratch.moe_shared_out_bf16.slice(0, t * d * 2)?;
                        let ts = Instant::now();
                        {
                            let mut enc = self.dev.begin_unretained_batch()?;
                            self.weights.linear_bf16(
                                &mut enc,
                                &self.ops,
                                NemotronLinearTag::MoeSharedUp(es),
                                norm_view,
                                sh_inter,
                                t,
                            )?;
                            enc.barrier()?;
                            self.ops.relu2_moe.relu2_bf16(
                                &mut enc,
                                sh_inter,
                                sh_inter,
                                t * i_sh,
                            )?;
                            enc.barrier()?;
                            self.weights.linear_bf16(
                                &mut enc,
                                &self.ops,
                                NemotronLinearTag::MoeSharedDown(es),
                                sh_inter,
                                sh_out,
                                t,
                            )?;
                            enc.barrier()?;
                            self.ops.relu2_moe.add_f32_bf16_to_bf16(
                                &mut enc,
                                out_f32,
                                sh_out,
                                delta_view,
                                t * d,
                            )?;
                            enc.commit_and_wait()?;
                        }
                        p.moe_shared_ms += ts.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                LayerSlot::Attention { slot: aslot, .. } => {
                    let hq = self.cfg.num_attention_heads;
                    let hkv = self.cfg.num_key_value_heads;
                    let hd = self.cfg.head_dim;
                    let q = self.scratch.attn_q_bf16.slice(0, t * hq * hd * 2)?;
                    let k = self.scratch.attn_k_bf16.slice(0, t * hkv * hd * 2)?;
                    let v = self.scratch.attn_v_bf16.slice(0, t * hkv * hd * 2)?;
                    let o = self.scratch.attn_out_bf16.slice(0, t * hq * hd * 2)?;

                    let ts = Instant::now();
                    {
                        let mut enc = self.dev.begin_unretained_batch()?;
                        self.weights.linear_bf16(
                            &mut enc,
                            &self.ops,
                            NemotronLinearTag::AttnQ(aslot),
                            norm_view,
                            q,
                            t,
                        )?;
                        self.weights.linear_bf16(
                            &mut enc,
                            &self.ops,
                            NemotronLinearTag::AttnK(aslot),
                            norm_view,
                            k,
                            t,
                        )?;
                        self.weights.linear_bf16(
                            &mut enc,
                            &self.ops,
                            NemotronLinearTag::AttnV(aslot),
                            norm_view,
                            v,
                            t,
                        )?;
                        enc.commit_and_wait()?;
                    }
                    p.attn_proj_ms += ts.elapsed().as_secs_f64() * 1000.0;

                    let ts = Instant::now();
                    {
                        let mut enc = self.dev.begin_unretained_batch()?;
                        self.encode_attn_core(&mut enc, aslot, q, k, v, o, t, start_pos, cache)?;
                        enc.commit_and_wait()?;
                    }
                    p.attn_core_ms += ts.elapsed().as_secs_f64() * 1000.0;

                    let ts = Instant::now();
                    {
                        let mut enc = self.dev.begin_unretained_batch()?;
                        self.weights.linear_bf16(
                            &mut enc,
                            &self.ops,
                            NemotronLinearTag::AttnO(aslot),
                            o,
                            delta_view,
                            t,
                        )?;
                        enc.commit_and_wait()?;
                    }
                    p.attn_proj_ms += ts.elapsed().as_secs_f64() * 1000.0;
                }
                LayerSlot::Mlp { slot: mps, .. } => {
                    let ts = Instant::now();
                    {
                        let mut enc = self.dev.begin_unretained_batch()?;
                        self.encode_mlp_layer(&mut enc, mps, norm_view, delta_view, t)?;
                        enc.commit_and_wait()?;
                    }
                    p.moe_shared_ms += ts.elapsed().as_secs_f64() * 1000.0;
                }
            }

            let next_norm_w = if l + 1 < num_layers {
                side.layer_norms[l + 1].view()
            } else {
                side.norm_f.view()
            };
            let ts = Instant::now();
            {
                let mut enc = self.dev.begin_unretained_batch()?;
                self.ops.add_rmsnorm_bf16(
                    &mut enc,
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
                enc.commit_and_wait()?;
            }
            p.norm_ms += ts.elapsed().as_secs_f64() * 1000.0;
        }

        let ts = Instant::now();
        {
            let mut enc = self.dev.begin_unretained_batch()?;
            let last_norm = self.scratch.norm_bf16.slice((t - 1) * d * 2, d * 2)?;
            let _ = self.weights.lm_head_argmax_u32(
                &mut enc,
                &self.ops,
                last_norm,
                self.scratch.argmax_partial_vals.view(),
                self.scratch.argmax_partial_idxs.view(),
                self.scratch.argmax_out_host.view(),
            )?;
            enc.commit_and_wait()?;
        }
        p.lm_head_ms = ts.elapsed().as_secs_f64() * 1000.0;
        Self::commit_cache_after_batch(tokens, cache);
        Ok(p)
    }
}
