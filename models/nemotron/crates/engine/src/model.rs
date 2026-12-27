//! Backend-generic `NemotronEngine<B>` and bounded pre-allocated `NemotronScratch<B>`
//! executing the dynamic 52-layer hybrid Mamba-2 + ReLU² MoE + NoPE Attention schedule
//! (`clade:RFC-160`, `clade:PLAN-122`).
//!
//! Every prefill chunk or single-token decode step encodes the ENTIRE model forward pass into a
//! SINGLE GPU command batch (zero mid-forward host synchronization, fused `add_rmsnorm_bf16`
//! residual+RMSNorm, and zero-logit-materialization fused GPU `lm_head_argmax` on greedy decode).
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    KvHadamardParams, KvRotQuant4bParams, MAMBA2_MAX_CHUNK_SIZE, MOE_ROUTER_MAX_EXPERTS,
    Mamba2ConvParams, Mamba2NormParams, Mamba2SsmParams, MoeFusedRouterParams,
    MoeSigmoidRouterParams, NopeAttnParams, NopeKvAppendParams, kv_rot_4b_group_size,
};

use crate::{
    cache::{AttnLayerCache, NemotronCache, NemotronKvPrecision},
    config::{LayerSlot, NemotronConfig, NemotronSchedule},
    error::{NemotronError, Result},
    model_scratch::{MAX_CHUNKS_PER_WINDOW, MAX_KV_SPLITS, NemotronScratch},
    ops::{NemotronBackend, NemotronOps},
    weights::{
        NemotronLinearTag, NemotronWeightBackend, NemotronWeightFormat, load_nemotron_weights,
    },
};

/// Default chunk size for long prefills (`4 * 128 = 512` tokens = 1 Chunked SSD window).
pub const PREFILL_CHUNK_SIZE: usize = 512;

/// Minimum cached KV length at which `T == 1` decode switches to Split-KV FlashDecoding.
const SPLIT_KV_MIN_LEN: usize = 256;

/// Core `NemotronH` GPU inference engine generic over Apple Metal and NVIDIA CUDA.
#[derive(Debug)]
pub struct NemotronEngine<B: Backend> {
    pub(crate) dev: Arc<B>,
    pub(crate) cfg: NemotronConfig,
    pub(crate) schedule: NemotronSchedule,
    pub(crate) ops: NemotronOps<B>,
    pub(crate) weights: Arc<dyn NemotronWeightBackend<B>>,
    pub(crate) scratch: NemotronScratch<B>,
}

impl<B: NemotronBackend> NemotronEngine<B> {
    /// Loads `config.json`, detects weight format (`MLX-Affine` / `ModelOpt NVFP4` / `BF16`),
    /// loads all weights onto `dev`, and initializes `tensa-ops` pipelines + bounded scratch.
    ///
    /// # Errors
    ///
    /// Propagates config, weight, shader, or allocation errors.
    pub fn load_from_dir(dev: Arc<B>, dir: &Path) -> Result<Self> {
        let cfg = NemotronConfig::from_checkpoint_dir(dir)?;
        let ops = dev.load_nemotron_ops()?;
        let weights = load_nemotron_weights(dev.as_ref(), dir, &cfg)?;
        Self::from_parts(dev, cfg, ops, weights, PREFILL_CHUNK_SIZE)
    }
}

impl<B: Backend> NemotronEngine<B> {
    /// Builds an engine from pre-loaded components (useful for custom chunk sizes or tests).
    ///
    /// # Errors
    ///
    /// Propagates scratch buffer allocation errors.
    pub fn from_parts(
        dev: Arc<B>,
        cfg: NemotronConfig,
        ops: NemotronOps<B>,
        weights: Arc<dyn NemotronWeightBackend<B>>,
        max_chunk: usize,
    ) -> Result<Self> {
        let schedule = cfg.schedule();
        let scratch = NemotronScratch::new(dev.as_ref(), &cfg, &schedule, max_chunk)?;
        Ok(Self {
            dev,
            cfg,
            schedule,
            ops,
            weights,
            scratch,
        })
    }

    /// Reference to the backend device.
    #[must_use]
    pub fn device(&self) -> &Arc<B> {
        &self.dev
    }

    /// Parsed and validated model configuration.
    #[must_use]
    pub fn config(&self) -> &NemotronConfig {
        &self.cfg
    }

    /// Precomputed 52-layer block schedule.
    #[must_use]
    pub fn schedule(&self) -> &NemotronSchedule {
        &self.schedule
    }

    /// Active checkpoint weight format.
    #[must_use]
    pub fn weight_format(&self) -> NemotronWeightFormat {
        self.weights.format()
    }

    /// Total GPU-resident bytes held by weights + scratch (excluding per-session cache).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.weights.resident_bytes() + self.scratch.memory_bytes()
    }

    /// Allocates a fresh zeroed hybrid cache for `max_context` tokens.
    ///
    /// # Errors
    ///
    /// Propagates cache validation or GPU allocation errors.
    pub fn new_cache(
        &self,
        max_context: usize,
        precision: NemotronKvPrecision,
    ) -> Result<NemotronCache<B>> {
        NemotronCache::new(
            self.dev.as_ref(),
            &self.cfg,
            &self.schedule,
            max_context,
            precision,
        )
    }

    /// Runs a forward pass over `tokens` (automatically chunking at `max_chunk`), updates `cache`,
    /// and returns the FP32 logits `[vocab_size]` for the **last** token in `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] on empty `tokens`, out-of-range token IDs, or
    /// context overflow; returns [`NemotronError::Numerical`] if non-finite logits are produced.
    pub fn forward_last_logits_f32(
        &mut self,
        tokens: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<Vec<f32>> {
        self.validate_tokens_and_budget(tokens, cache)?;
        let chunk_sz = self.scratch.max_chunk;
        let total = tokens.len();
        let mut offset = 0usize;
        while offset < total {
            let end = (offset + chunk_sz).min(total);
            let is_last = end == total;
            let slice = &tokens[offset..end];
            if is_last {
                return self.run_chunk_with_logits(slice, cache);
            }
            self.run_chunk_no_logits(slice, cache)?;
            offset = end;
        }
        Err(NemotronError::InvalidArgument(
            "tokens must not be empty".to_owned(),
        ))
    }

    /// Runs a prefill chunk updating `cache` without computing LM-head logits (for intermediate
    /// chunks when caller manages cancellation between chunks).
    ///
    /// # Errors
    ///
    /// Returns validation, context-overflow, or backend execution errors.
    pub fn prefill_chunk_no_logits(
        &mut self,
        tokens: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<()> {
        self.validate_tokens_and_budget(tokens, cache)?;
        let chunk_sz = self.scratch.max_chunk;
        for chunk in tokens.chunks(chunk_sz) {
            self.run_chunk_no_logits(chunk, cache)?;
        }
        Ok(())
    }

    /// Single-token (`T == 1`) greedy decode fast path.
    ///
    /// Encodes all 52 layers + fused GPU `lm_head_argmax` into a SINGLE command batch and reads
    /// back only the 4-byte winning token ID (zero 256 KiB logits copy). Falls back cleanly to
    /// [`Self::forward_last_logits_f32`] if the weight backend does not support fused argmax.
    ///
    /// # Errors
    ///
    /// Propagates validation, context-overflow, numerical, or GPU errors.
    pub fn decode_greedy_step(&mut self, token: u32, cache: &mut NemotronCache<B>) -> Result<u32> {
        let tokens = [token];
        self.validate_tokens_and_budget(&tokens, cache)?;
        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, &tokens)?;

        let mut enc = self.dev.begin_unretained_batch()?;
        self.encode_backbone(&mut enc, 1, cache)?;

        let d = self.cfg.hidden_size;
        let last_norm = self.scratch.norm_bf16.slice(0, d * 2)?;
        let used_fused = self.weights.lm_head_argmax_u32(
            &mut enc,
            &self.ops,
            last_norm,
            self.scratch.argmax_partial_vals.view(),
            self.scratch.argmax_partial_idxs.view(),
            self.scratch.argmax_out_host.view(),
        )?;

        if used_fused {
            enc.commit_and_wait()?;
            Self::commit_cache_after_batch(&tokens, cache);
            let best = self.scratch.argmax_out_host.read_scalar::<u32>(0)?;
            if (best as usize) >= self.cfg.vocab_size {
                return Err(NemotronError::Numerical(format!(
                    "fused GPU argmax produced out-of-range token {best}"
                )));
            }
            return Ok(best);
        }

        // Fallback when weight backend doesn't provide fused GPU argmax (e.g. NVFP4 lm_head).
        self.weights.lm_head_bf16(
            &mut enc,
            &self.ops,
            last_norm,
            self.scratch.logits_bf16.view(),
            1,
        )?;
        enc.barrier()?;
        self.ops.bf16_to_f32(
            &mut enc,
            self.scratch.logits_bf16.view(),
            self.scratch.logits_f32_host.view(),
            self.cfg.vocab_size,
        )?;
        enc.commit_and_wait()?;
        Self::commit_cache_after_batch(&tokens, cache);

        let logits = self.read_validated_logits()?;
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        Ok(best_id)
    }

    pub(crate) fn validate_tokens_and_budget(
        &self,
        tokens: &[u32],
        cache: &NemotronCache<B>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(NemotronError::InvalidArgument(
                "tokens must not be empty".to_owned(),
            ));
        }
        for &tok in tokens {
            if (tok as usize) >= self.cfg.vocab_size {
                return Err(NemotronError::InvalidArgument(format!(
                    "token id {tok} out of vocab range 0..{}",
                    self.cfg.vocab_size
                )));
            }
        }
        let end_pos = cache
            .seq_len()
            .checked_add(tokens.len())
            .ok_or_else(|| NemotronError::InvalidArgument("seq_len overflow".to_owned()))?;
        if end_pos > cache.max_context() {
            return Err(NemotronError::ContextExceeded {
                requested: end_pos,
                max_context: cache.max_context(),
            });
        }
        Ok(())
    }

    fn run_chunk_no_logits(&mut self, chunk: &[u32], cache: &mut NemotronCache<B>) -> Result<()> {
        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, chunk)?;
        let mut enc = self.dev.begin_unretained_batch()?;
        self.encode_backbone(&mut enc, chunk.len(), cache)?;
        enc.commit_and_wait()?;
        Self::commit_cache_after_batch(chunk, cache);
        Ok(())
    }

    fn run_chunk_with_logits(
        &mut self,
        chunk: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<Vec<f32>> {
        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, chunk)?;
        let mut enc = self.dev.begin_unretained_batch()?;
        self.encode_backbone(&mut enc, chunk.len(), cache)?;

        let d = self.cfg.hidden_size;
        let last_off = (chunk.len() - 1) * d * 2;
        let last_norm = self.scratch.norm_bf16.slice(last_off, d * 2)?;
        self.weights.lm_head_bf16(
            &mut enc,
            &self.ops,
            last_norm,
            self.scratch.logits_bf16.view(),
            1,
        )?;
        enc.barrier()?;
        self.ops.bf16_to_f32(
            &mut enc,
            self.scratch.logits_bf16.view(),
            self.scratch.logits_f32_host.view(),
            self.cfg.vocab_size,
        )?;
        enc.commit_and_wait()?;
        Self::commit_cache_after_batch(chunk, cache);
        self.read_validated_logits()
    }

    pub(crate) fn commit_cache_after_batch(chunk: &[u32], cache: &mut NemotronCache<B>) {
        for m in cache.mamba_slots_mut() {
            m.swap_conv();
        }
        cache.commit_tokens(chunk);
    }

    fn read_validated_logits(&self) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.cfg.vocab_size];
        self.scratch.logits_f32_host.read_into(&mut out)?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err(NemotronError::Numerical(
                "non-finite logit produced by NemotronEngine".to_owned(),
            ));
        }
        Ok(out)
    }

    fn encode_backbone(
        &self,
        enc: &mut B::Batch,
        t: usize,
        cache: &NemotronCache<B>,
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
            match *slot {
                LayerSlot::Mamba { slot: ms, .. } => {
                    self.encode_mamba_layer(enc, ms, norm_view, delta_view, t, cache)?;
                }
                LayerSlot::Moe { slot: es, .. } => {
                    self.encode_moe_layer(enc, es, norm_view, delta_view, t)?;
                }
                LayerSlot::Attention { slot: aslot, .. } => {
                    self.encode_attn_layer(enc, aslot, norm_view, delta_view, t, start_pos, cache)?;
                }
                LayerSlot::Mlp { slot: mps, .. } => {
                    self.encode_mlp_layer(enc, mps, norm_view, delta_view, t)?;
                }
            }
            enc.barrier()?;

            // Fused residual add + next pre-RMSNorm (or final `norm_f` on the last layer).
            let next_norm_w = if l + 1 < num_layers {
                side.layer_norms[l + 1].view()
            } else {
                side.norm_f.view()
            };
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
            enc.barrier()?;
        }
        Ok(())
    }

    fn encode_mamba_layer(
        &self,
        enc: &mut B::Batch,
        slot: crate::config::MambaSlotIdx,
        norm_bf16: B::View<'_>,
        delta_bf16: B::View<'_>,
        t: usize,
        cache: &NemotronCache<B>,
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
        enc.barrier()?;

        // 3. Selective SSM recurrence (T == 1 step or T >= 2 windowed Chunked SSD)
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

    fn encode_moe_layer(
        &self,
        enc: &mut B::Batch,
        slot: crate::config::MoeSlotIdx,
        norm_bf16: B::View<'_>,
        delta_bf16: B::View<'_>,
        t: usize,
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
        let logits_f32 = self.scratch.moe_router_logits_f32.slice(0, t * e * 4)?;
        let topk_idx = self.scratch.moe_topk_idx_u32.slice(0, pairs * 4)?;
        let topk_w = self.scratch.moe_topk_w_f32.slice(0, pairs * 4)?;
        let inter_bf16 = self
            .scratch
            .moe_inter_bf16
            .slice(0, pairs * self.cfg.moe_intermediate_size * 2)?;
        let out_f32 = self.scratch.moe_out_f32.slice(0, t * d * 4)?;

        let has_shared = self.cfg.n_shared_experts == 1;
        let i_sh = self.cfg.moe_shared_expert_intermediate_size;

        if t == 1 && e <= MOE_ROUTER_MAX_EXPERTS {
            // Decode fast path: single-dispatch fused BF16 router || shared_up (eliminates
            // linear_bf16 + bf16_to_f32 + 2 barriers and overlaps shared_down with routed_up!).
            let fp = MoeFusedRouterParams {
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
                let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, i_sh * 2)?;
                self.weights.linear_bf16(
                    enc,
                    &self.ops,
                    NemotronLinearTag::MoeSharedUp(slot),
                    norm_bf16,
                    sh_inter,
                    1,
                )?;
            }
            enc.barrier()?;

            if has_shared {
                let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, i_sh * 2)?;
                let sh_out = self.scratch.moe_shared_out_bf16.slice(0, d * 2)?;
                self.ops
                    .relu2_moe
                    .relu2_bf16(enc, sh_inter, sh_inter, i_sh)?;
                enc.barrier()?;
                // Overlap shared_down with routed_up inside `moe_routed_f32`!
                self.weights.linear_bf16(
                    enc,
                    &self.ops,
                    NemotronLinearTag::MoeSharedDown(slot),
                    sh_inter,
                    sh_out,
                    1,
                )?;
            }

            self.weights.moe_routed_f32(
                enc, &self.ops, slot, norm_bf16, topk_idx, topk_w, inter_bf16, out_f32, None, 1,
            )?;
            enc.barrier()?;

            if has_shared {
                let sh_out = self.scratch.moe_shared_out_bf16.slice(0, d * 2)?;
                self.ops
                    .relu2_moe
                    .add_f32_bf16_to_bf16(enc, out_f32, sh_out, delta_bf16, d)?;
            } else {
                self.ops.f32_to_bf16(enc, out_f32, delta_bf16, d)?;
            }
            return Ok(());
        }

        // 1. Overlap Router linear [T, E] and Shared Expert up-projection (both read `norm_bf16`
        //    into disjoint scratch buffers -> 1 barrier instead of 2!).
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

        // 2. Overlap logits BF16->F32 and Shared Expert ReLU² (disjoint buffers -> 1 barrier!).
        self.ops.bf16_to_f32(enc, logits_bf16, logits_f32, t * e)?;
        if has_shared {
            let sh_inter = self.scratch.moe_shared_inter_bf16.slice(0, t * i_sh * 2)?;
            self.ops
                .relu2_moe
                .relu2_bf16(enc, sh_inter, sh_inter, t * i_sh)?;
        }
        enc.barrier()?;

        // 3. Overlap Sigmoid-Bias Top-K Router and Shared Expert down-projection (disjoint buffers
        //    -> hides shared_down behind routing + cuts 2 more barriers!).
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
        self.ops.router.sigmoid_bias_topk_f32(
            enc,
            logits_f32,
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
        enc.barrier()?;

        // 4. Routed 2-matrix ReLU² MoE (32-token CSR grouped NAX for T >= 2, NR=2 for T == 1)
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

        // 5. Fused routed F32 + shared BF16 -> delta_bf16 (or plain F32 -> BF16 when no shared).
        if has_shared {
            let sh_out = self.scratch.moe_shared_out_bf16.slice(0, t * d * 2)?;
            self.ops
                .relu2_moe
                .add_f32_bf16_to_bf16(enc, out_f32, sh_out, delta_bf16, t * d)?;
        } else {
            self.ops.f32_to_bf16(enc, out_f32, delta_bf16, t * d)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_attn_layer(
        &self,
        enc: &mut B::Batch,
        slot: crate::config::AttnSlotIdx,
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
        slot: crate::config::AttnSlotIdx,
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
            kv_len.div_ceil(128).clamp(2, MAX_KV_SPLITS) as u32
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
        slot: crate::config::MlpSlotIdx,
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
