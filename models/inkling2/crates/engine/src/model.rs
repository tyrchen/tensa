//! Full 48-logical-layer looped forward execution engine for `tensa-inkling2`
//! (`clade:DES-525` §5.1, `clade:RES-289`).

use std::{collections::BTreeMap, path::Path, sync::Arc};

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{QkL2ClipLogScaleParams, SharedNvfpOps};

use crate::{
    cache::LoopedStateCache,
    config::Inkling2Config,
    error::{Inkling2Error, Result},
    kernels::{
        InkAttnResParams, InkDynamicSConvParams, InkKvAppendParams, InkMoeRouterParams,
        InkRelBiasAttnParams, InkRmsNormParams, InkStaticSConvParams, Inkling2Backend,
        Inkling2Kernels,
    },
    model_aux::{ForwardOutput, apply_message_gate},
    schedule::{LayerAttentionKind, LoopedSchedule},
    weights::{
        Inkling2WeightBackend, LayerAttnNorms, LayerKvSConv, LinearTag, OfficialMixedWeights,
    },
};

/// Complete `inkling2_loop` inference model bound to a GPU backend `B`.
#[derive(Debug)]
pub struct Inkling2Model<B: Backend> {
    dev: Arc<B>,
    cfg: Inkling2Config,
    schedule: LoopedSchedule,
    nvfp_ops: SharedNvfpOps<B>,
    kernels: Inkling2Kernels<B>,
    weights: Box<dyn Inkling2WeightBackend<B>>,
}

impl<B: Inkling2Backend> Inkling2Model<B> {
    /// Loads an official `Inkling-2` safetensors checkpoint directory onto GPU device `dev`.
    ///
    /// # Errors
    ///
    /// Propagates configuration, safetensors, shader, or GPU allocation errors.
    pub fn load_official(dev: Arc<B>, dir: &Path) -> Result<Self> {
        let cfg = Inkling2Config::load_from_dir(dir)?;
        let schedule = LoopedSchedule::from_config(&cfg.text_config)?;
        let (nvfp_ops, kernels) = dev.load_inkling2_ops()?;
        let weights = OfficialMixedWeights::load_from_dir(dev.as_ref(), dir, &cfg.text_config)?;
        Ok(Self {
            dev,
            cfg,
            schedule,
            nvfp_ops,
            kernels,
            weights: Box::new(weights),
        })
    }

    /// Constructs a model from a pre-built custom [`Inkling2WeightBackend`] (e.g. requantized or
    /// future `FV51` plugin).
    ///
    /// # Errors
    ///
    /// Propagates configuration or shader compilation errors.
    pub fn from_weight_backend(
        dev: Arc<B>,
        cfg: Inkling2Config,
        weights: Box<dyn Inkling2WeightBackend<B>>,
    ) -> Result<Self> {
        cfg.validate()?;
        let schedule = LoopedSchedule::from_config(&cfg.text_config)?;
        let (nvfp_ops, kernels) = dev.load_inkling2_ops()?;
        Ok(Self {
            dev,
            cfg,
            schedule,
            nvfp_ops,
            kernels,
            weights,
        })
    }
}

impl<B: Backend> Inkling2Model<B> {
    /// Model configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &Inkling2Config {
        &self.cfg
    }

    /// Precomputed 24 -> 48 looped execution schedule.
    #[inline]
    #[must_use]
    pub const fn schedule(&self) -> &LoopedSchedule {
        &self.schedule
    }

    /// Reference to the underlying GPU context.
    #[inline]
    #[must_use]
    pub const fn device(&self) -> &Arc<B> {
        &self.dev
    }

    /// Reference to model-private GPU kernels (useful for cache snapshotting/rollback).
    #[inline]
    #[must_use]
    pub const fn kernels(&self) -> &Inkling2Kernels<B> {
        &self.kernels
    }

    /// Allocates a fresh [`LoopedStateCache`] sized for `max_seq_len` tokens.
    ///
    /// # Errors
    ///
    /// Propagates invalid-size or GPU allocation errors.
    pub fn alloc_cache(&self, max_seq_len: usize) -> Result<LoopedStateCache<B>> {
        LoopedStateCache::allocate(
            self.dev.as_ref(),
            &self.cfg.text_config,
            &self.schedule,
            max_seq_len,
        )
    }

    /// Runs a full 48-logical-layer forward pass for `token_ids` (Prefill when `len > 1`, Decode
    /// when `len == 1`), updating `cache` atomically upon success.
    ///
    /// Set `capture_visits = true` only for layerwise conformance diagnostics (adds per-layer
    /// syncs to download the last token's hidden state).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] if `token_ids` is empty or exceeds cache capacity,
    /// or propagates GPU execution errors.
    pub fn forward_tokens(
        &self,
        token_ids: &[u32],
        cache: &mut LoopedStateCache<B>,
        capture_visits: bool,
    ) -> Result<ForwardOutput> {
        let t_len = token_ids.len();
        if t_len == 0 {
            return Err(Inkling2Error::InvalidArgs(
                "token_ids must be non-empty".to_owned(),
            ));
        }
        let start_pos = cache.committed_len();
        let end_pos = start_pos
            .checked_add(t_len)
            .ok_or_else(|| Inkling2Error::InvalidArgs("position overflow".to_owned()))?;
        if end_pos > cache.max_seq_len() {
            return Err(Inkling2Error::InvalidArgs(format!(
                "sequence length {end_pos} exceeds cache capacity {}",
                cache.max_seq_len()
            )));
        }

        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let rel_dim = tc.num_attention_heads * tc.d_rel;
        let max_blocks = self.schedule.max_block_stack_depth();

        // Upload token IDs & absolute position IDs
        let tok_buf = self.dev.device_buffer_from_slice(token_ids)?;
        let pos_vec: Vec<u32> = (start_pos..end_pos).map(|p| p as u32).collect();
        let pos_buf = self.dev.device_buffer_from_slice(&pos_vec)?;

        // Allocate reusable per-call activation scratch buffers
        let cur_bf16 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 2, Placement::Host)?;
        let cur_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Host)?;
        let block_res_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Device)?;
        let mid_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Device)?;

        // Block stacks: active + prelude snapshot + previous-pass bank
        let stack_bytes = max_blocks * t_len * d * 4;
        let blocks_buf = self
            .dev
            .alloc_zeroed_buffer(stack_bytes, Placement::Device)?;
        let prelude_cur = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Device)?;
        let prelude_blocks = self
            .dev
            .alloc_zeroed_buffer(stack_bytes, Placement::Device)?;
        let prev_bank_blocks = self
            .dev
            .alloc_zeroed_buffer(stack_bytes, Placement::Device)?;
        let prev_bank_out = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Device)?;

        // AttnRes & MessageGate scratch
        let attn_mix_f32 = self
            .dev
            .alloc_zeroed_buffer(3 * t_len * d * 4, Placement::Device)?;
        let msgs_f32 = self
            .dev
            .alloc_zeroed_buffer(4 * t_len * d * 4, Placement::Device)?;
        let mg_cat_bf16 = self
            .dev
            .alloc_zeroed_buffer(t_len * 2 * d * 2, Placement::Device)?;
        let mg_z_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * tc.loop_config.gate_rank * 4, Placement::Device)?;
        let mg_fg_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Device)?;
        let mg_gain_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Device)?;
        let hq_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Device)?;
        let hk_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Device)?;
        let hv_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Device)?;
        let hq_bf16 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 2, Placement::Device)?;
        let hk_bf16 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 2, Placement::Device)?;
        let hv_bf16 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 2, Placement::Device)?;

        // Attention & SConv scratch
        let q_buf = self
            .dev
            .alloc_zeroed_buffer(t_len * q_dim * 2, Placement::Device)?;
        let k_raw = self
            .dev
            .alloc_zeroed_buffer(t_len * kv_dim * 2, Placement::Device)?;
        let k_conv = self
            .dev
            .alloc_zeroed_buffer(t_len * kv_dim * 2, Placement::Device)?;
        let v_raw = self
            .dev
            .alloc_zeroed_buffer(t_len * kv_dim * 2, Placement::Device)?;
        let v_conv = self
            .dev
            .alloc_zeroed_buffer(t_len * kv_dim * 2, Placement::Device)?;
        let r_buf = self
            .dev
            .alloc_zeroed_buffer(t_len * rel_dim * 2, Placement::Device)?;
        let sink_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * tc.num_attention_heads * 4, Placement::Device)?;
        let dyn_w_f32 = self.dev.alloc_zeroed_buffer(
            t_len * tc.num_key_value_heads * tc.sconv_kernel_size * 4,
            Placement::Device,
        )?;
        let attn_out_bf16 = self
            .dev
            .alloc_zeroed_buffer(t_len * q_dim * 2, Placement::Device)?;
        let gate_bf16 = self
            .dev
            .alloc_zeroed_buffer(t_len * q_dim * 2, Placement::Device)?;
        let wo_bf16 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 2, Placement::Device)?;
        let delta_f32 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 4, Placement::Device)?;

        // MoE scratch
        let router_logits = self
            .dev
            .alloc_zeroed_buffer(t_len * tc.n_routed_experts * 4, Placement::Device)?;
        let topk_idx = self
            .dev
            .alloc_zeroed_buffer(t_len * tc.num_experts_per_tok * 4, Placement::Device)?;
        let topk_w = self
            .dev
            .alloc_zeroed_buffer(t_len * tc.num_experts_per_tok * 4, Placement::Device)?;
        let moe_inter = self.dev.alloc_zeroed_buffer(
            t_len * tc.num_experts_per_tok * tc.intermediate_size * 2,
            Placement::Device,
        )?;
        let moe_bf16 = self
            .dev
            .alloc_zeroed_buffer(t_len * d * 2, Placement::Device)?;

        // Output logits buffer (Host placement so we can read back directly)
        let eff_vocab = tc.effective_vocab_size();
        let logits_buf = self
            .dev
            .alloc_zeroed_buffer(t_len * eff_vocab * 4, Placement::Host)?;

        let mut visit_hidden_states = BTreeMap::new();
        let side = self.weights.side_weights();
        let block_stride_bytes = t_len * d * 4;
        let inv_static = 1.0_f32 / ((tc.sconv_kernel_size + 1) as f32).sqrt();
        let inv_dynamic = 1.0_f32 / ((2 * tc.sconv_kernel_size + 1) as f32).sqrt();

        // Step 0: NormedEmbedding -> cur_bf16 -> cur_f32
        {
            let mut batch = self.dev.begin_batch()?;
            self.weights.embed_norm_bf16(
                &mut batch,
                &self.kernels,
                tok_buf.view(),
                cur_bf16.view(),
                t_len,
                tc.rms_norm_eps,
            )?;
            self.kernels
                .bf16_to_f32(&mut batch, cur_bf16.view(), cur_f32.view(), t_len * d)?;
            batch.commit_and_wait()?;
        }

        let mut n_blocks = 0usize;
        let mut n_pre_blocks = 0usize;
        let mut n_prev_bank_blocks = 0usize;

        // Main loop across all logical steps (48 for Inkling-2-Mini)
        for &step in self.schedule.steps() {
            let mut batch = self.dev.begin_batch()?;
            let phys = step.phys;
            let slot = step.slot;
            let side_l = side.layers.get(phys.as_usize()).ok_or_else(|| {
                Inkling2Error::InvalidArgs(format!("missing side weights for {:?}", phys))
            })?;
            let kv_slot = cache.kv_slot(slot)?;

            // Snapshot prelude state immediately before entering Pass 0 of looped core
            if step.captures_prelude {
                self.kernels
                    .copy_f32(&mut batch, cur_f32.view(), prelude_cur.view(), t_len * d)?;
                if n_blocks > 0 {
                    self.kernels.copy_f32(
                        &mut batch,
                        blocks_buf.slice(0, n_blocks * block_stride_bytes)?,
                        prelude_blocks.slice(0, n_blocks * block_stride_bytes)?,
                        n_blocks * t_len * d,
                    )?;
                }
                n_pre_blocks = n_blocks;
            }

            // On loop restart (pass >= 1, r == 0): capture previous pass's bank with `+1` offset
            // skipping the block pushed at core_start, then restore prelude state!
            if step.is_loop_restart {
                let bank_start = n_pre_blocks + 1;
                n_prev_bank_blocks = n_blocks.saturating_sub(bank_start);
                if n_prev_bank_blocks > 0 {
                    self.kernels.copy_f32(
                        &mut batch,
                        blocks_buf.slice(
                            bank_start * block_stride_bytes,
                            n_prev_bank_blocks * block_stride_bytes,
                        )?,
                        prev_bank_blocks.slice(0, n_prev_bank_blocks * block_stride_bytes)?,
                        n_prev_bank_blocks * t_len * d,
                    )?;
                }
                self.kernels.copy_f32(
                    &mut batch,
                    cur_f32.view(),
                    prev_bank_out.view(),
                    t_len * d,
                )?;
                // Restore prelude state
                self.kernels
                    .copy_f32(&mut batch, prelude_cur.view(), cur_f32.view(), t_len * d)?;
                if n_pre_blocks > 0 {
                    self.kernels.copy_f32(
                        &mut batch,
                        prelude_blocks.slice(0, n_pre_blocks * block_stride_bytes)?,
                        blocks_buf.slice(0, n_pre_blocks * block_stride_bytes)?,
                        n_pre_blocks * t_len * d,
                    )?;
                }
                n_blocks = n_pre_blocks;
            }

            // Compute cross-pass messages[4] when pass > 0
            let has_messages = step.loop_rel_idx.is_some();
            if let Some(rel_idx) = step.loop_rel_idx {
                let mq = side.message_queries.get(rel_idx as usize).ok_or_else(|| {
                    Inkling2Error::InvalidArgs(format!("missing message query {rel_idx}"))
                })?;
                let bank_view = if n_prev_bank_blocks > 0 {
                    Some(prev_bank_blocks.slice(0, n_prev_bank_blocks * block_stride_bytes)?)
                } else {
                    None
                };
                self.kernels.attn_res_mix_f32(
                    &mut batch,
                    bank_view,
                    prev_bank_out.view(),
                    mq.view(),
                    msgs_f32.view(),
                    InkAttnResParams {
                        num_tokens: t_len as u32,
                        hidden_dim: d as u32,
                        num_blocks: n_prev_bank_blocks as u32,
                        num_queries: 4,
                        eps: tc.rms_norm_eps,
                        pad: 0,
                    },
                )?;
            }

            // Save block_residual = cur_f32
            self.kernels
                .copy_f32(&mut batch, cur_f32.view(), block_res_f32.view(), t_len * d)?;

            // 1. Attention input via AttnRes
            let is_swa = step.attn_kind.is_sliding();
            let blocks_active_view = if n_blocks > 0 {
                Some(blocks_buf.slice(0, n_blocks * block_stride_bytes)?)
            } else {
                None
            };
            if let Some(ref aq) = side_l.attn_res_query {
                let nq = if is_swa { 1u32 } else { 3u32 };
                self.kernels.attn_res_mix_f32(
                    &mut batch,
                    blocks_active_view,
                    cur_f32.view(),
                    aq.view(),
                    attn_mix_f32.view(),
                    InkAttnResParams {
                        num_tokens: t_len as u32,
                        hidden_dim: d as u32,
                        num_blocks: n_blocks as u32,
                        num_queries: nq,
                        eps: tc.rms_norm_eps,
                        pad: 0,
                    },
                )?;
                if is_swa {
                    self.kernels.copy_f32(
                        &mut batch,
                        attn_mix_f32.slice(0, block_stride_bytes)?,
                        hq_f32.view(),
                        t_len * d,
                    )?;
                    self.kernels
                        .copy_f32(&mut batch, hq_f32.view(), hk_f32.view(), t_len * d)?;
                    self.kernels
                        .copy_f32(&mut batch, hq_f32.view(), hv_f32.view(), t_len * d)?;
                } else {
                    self.kernels.copy_f32(
                        &mut batch,
                        attn_mix_f32.slice(0, block_stride_bytes)?,
                        hq_f32.view(),
                        t_len * d,
                    )?;
                    self.kernels.copy_f32(
                        &mut batch,
                        attn_mix_f32.slice(block_stride_bytes, block_stride_bytes)?,
                        hk_f32.view(),
                        t_len * d,
                    )?;
                    self.kernels.copy_f32(
                        &mut batch,
                        attn_mix_f32.slice(2 * block_stride_bytes, block_stride_bytes)?,
                        hv_f32.view(),
                        t_len * d,
                    )?;
                }
            } else {
                // Layer 0 has no attention_input AttnRes
                self.kernels
                    .copy_f32(&mut batch, cur_f32.view(), hq_f32.view(), t_len * d)?;
                self.kernels
                    .copy_f32(&mut batch, cur_f32.view(), hk_f32.view(), t_len * d)?;
                self.kernels
                    .copy_f32(&mut batch, cur_f32.view(), hv_f32.view(), t_len * d)?;
            }

            // 2. Apply cross-pass MessageGate to Q, K, V inputs (pass >= 1)
            if has_messages {
                for (c, h_buf) in [&hq_f32, &hk_f32, &hv_f32].into_iter().enumerate() {
                    let msg_view = msgs_f32.slice(c * block_stride_bytes, block_stride_bytes)?;
                    apply_message_gate(
                        self.weights.as_ref(),
                        &self.kernels,
                        &mut batch,
                        phys,
                        c as u8,
                        h_buf.view(),
                        msg_view,
                        h_buf.view(),
                        mg_cat_bf16.view(),
                        mg_z_f32.view(),
                        mg_fg_f32.view(),
                        mg_gain_f32.view(),
                        t_len,
                        tc,
                    )?;
                }
            }

            // 3. Pre-attention RMSNorm -> hq_bf16 / hk_bf16 / hv_bf16
            let norm_p = InkRmsNormParams {
                num_rows: t_len as u32,
                dim: d as u32,
                eps: tc.rms_norm_eps,
                pad: 0,
            };
            match &side_l.attn_norms {
                LayerAttnNorms::Sliding { norm } => {
                    self.kernels.rmsnorm_f32_to_bf16(
                        &mut batch,
                        hq_f32.view(),
                        norm.view(),
                        hq_bf16.view(),
                        norm_p,
                    )?;
                    if has_messages {
                        self.kernels.rmsnorm_f32_to_bf16(
                            &mut batch,
                            hk_f32.view(),
                            norm.view(),
                            hk_bf16.view(),
                            norm_p,
                        )?;
                        self.kernels.rmsnorm_f32_to_bf16(
                            &mut batch,
                            hv_f32.view(),
                            norm.view(),
                            hv_bf16.view(),
                            norm_p,
                        )?;
                    }
                }
                LayerAttnNorms::Full {
                    q_norm,
                    k_norm,
                    v_norm,
                } => {
                    self.kernels.rmsnorm_f32_to_bf16(
                        &mut batch,
                        hq_f32.view(),
                        q_norm.view(),
                        hq_bf16.view(),
                        norm_p,
                    )?;
                    self.kernels.rmsnorm_f32_to_bf16(
                        &mut batch,
                        hk_f32.view(),
                        k_norm.view(),
                        hk_bf16.view(),
                        norm_p,
                    )?;
                    self.kernels.rmsnorm_f32_to_bf16(
                        &mut batch,
                        hv_f32.view(),
                        v_norm.view(),
                        hv_bf16.view(),
                        norm_p,
                    )?;
                }
            }
            let (hk_in, hv_in) = if is_swa && !has_messages {
                (hq_bf16.view(), hq_bf16.view())
            } else {
                (hk_bf16.view(), hv_bf16.view())
            };

            // 4. Q, R projections + ScaledL2Clip (+ LogScale on Full layers)
            self.weights.linear_proj(
                &mut batch,
                &self.kernels,
                LinearTag::AttnQ,
                phys,
                hq_bf16.view(),
                q_buf.view(),
                t_len,
                false,
                false,
            )?;
            self.weights.linear_proj(
                &mut batch,
                &self.kernels,
                LinearTag::AttnRel,
                phys,
                hq_bf16.view(),
                r_buf.view(),
                t_len,
                false,
                false,
            )?;
            let (has_log, log_floor, log_alpha, swa_win) = match step.attn_kind {
                LayerAttentionKind::Sliding { window_size } => {
                    (0u32, 1.0f32, 0.0f32, window_size as u32)
                }
                LayerAttentionKind::Full {
                    log_scale_floor,
                    log_scale_alpha,
                } => (1u32, log_scale_floor as f32, log_scale_alpha, 0u32),
            };
            let pos_opt = (has_log != 0).then(|| pos_buf.view());
            self.nvfp_ops.qk_l2_clip_log_scale(
                &mut batch,
                q_buf.view(),
                Some(side_l.q_clip_scale.view()),
                pos_opt,
                q_buf.view(),
                QkL2ClipLogScaleParams {
                    num_tokens: t_len as u32,
                    n_heads: tc.num_attention_heads as u32,
                    head_dim: tc.head_dim as u32,
                    has_scale: 1,
                    has_log_scale: has_log,
                    threshold: tc.qk_l2_clip_threshold,
                    eps: 1e-6,
                    log_floor,
                    log_alpha,
                    pad: 0,
                },
                false,
            )?;
            self.nvfp_ops.qk_l2_clip_log_scale(
                &mut batch,
                r_buf.view(),
                Some(side_l.rel_clip_scale.view()),
                pos_opt,
                r_buf.view(),
                QkL2ClipLogScaleParams {
                    num_tokens: t_len as u32,
                    n_heads: tc.num_attention_heads as u32,
                    head_dim: tc.d_rel as u32,
                    has_scale: 1,
                    has_log_scale: has_log,
                    threshold: tc.rel_l2_clip_threshold,
                    eps: 1e-6,
                    log_floor,
                    log_alpha,
                    pad: 0,
                },
                false,
            )?;

            // 5. K, V projections + Static/Dynamic SConv + K L2Clip + V UnweightedRMSNorm
            self.weights.linear_proj(
                &mut batch,
                &self.kernels,
                LinearTag::AttnK,
                phys,
                hk_in,
                k_raw.view(),
                t_len,
                false,
                false,
            )?;
            self.weights.linear_proj(
                &mut batch,
                &self.kernels,
                LinearTag::AttnV,
                phys,
                hv_in,
                v_raw.view(),
                t_len,
                false,
                false,
            )?;
            match &side_l.kv_sconv {
                LayerKvSConv::Static { k_weight, v_weight } => {
                    let sp = InkStaticSConvParams {
                        num_tokens: t_len as u32,
                        channels: kv_dim as u32,
                        kernel_size: tc.sconv_kernel_size as u32,
                        inv_scale: inv_static,
                    };
                    self.kernels.sconv_static_bf16(
                        &mut batch,
                        k_raw.view(),
                        k_weight.view(),
                        cache.conv_state_view(slot, 0)?,
                        k_conv.view(),
                        sp,
                    )?;
                    self.kernels.sconv_static_bf16(
                        &mut batch,
                        v_raw.view(),
                        v_weight.view(),
                        cache.conv_state_view(slot, 1)?,
                        v_conv.view(),
                        sp,
                    )?;
                }
                LayerKvSConv::Dynamic { k_static, v_static } => {
                    let dp = InkDynamicSConvParams {
                        num_tokens: t_len as u32,
                        n_kv_heads: tc.num_key_value_heads as u32,
                        head_dim: tc.head_dim as u32,
                        kernel_size: tc.sconv_kernel_size as u32,
                        inv_scale: inv_dynamic,
                        pad: 0,
                    };
                    self.weights.linear_proj(
                        &mut batch,
                        &self.kernels,
                        LinearTag::DynKConvProj,
                        phys,
                        hk_in,
                        dyn_w_f32.view(),
                        t_len,
                        false,
                        true,
                    )?;
                    self.kernels.sconv_dynamic_bf16(
                        &mut batch,
                        k_raw.view(),
                        k_static.view(),
                        dyn_w_f32.view(),
                        cache.conv_state_view(slot, 0)?,
                        k_conv.view(),
                        dp,
                    )?;
                    self.weights.linear_proj(
                        &mut batch,
                        &self.kernels,
                        LinearTag::DynVConvProj,
                        phys,
                        hv_in,
                        dyn_w_f32.view(),
                        t_len,
                        false,
                        true,
                    )?;
                    self.kernels.sconv_dynamic_bf16(
                        &mut batch,
                        v_raw.view(),
                        v_static.view(),
                        dyn_w_f32.view(),
                        cache.conv_state_view(slot, 1)?,
                        v_conv.view(),
                        dp,
                    )?;
                }
            }
            self.nvfp_ops.qk_l2_clip_log_scale(
                &mut batch,
                k_conv.view(),
                None,
                None,
                k_conv.view(),
                QkL2ClipLogScaleParams {
                    num_tokens: t_len as u32,
                    n_heads: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    has_scale: 0,
                    has_log_scale: 0,
                    threshold: tc.qk_l2_clip_threshold,
                    eps: 1e-6,
                    log_floor: 1.0,
                    log_alpha: 0.0,
                    pad: 0,
                },
                false,
            )?;
            self.kernels.unweighted_rmsnorm_bf16(
                &mut batch,
                v_conv.view(),
                v_conv.view(),
                InkRmsNormParams {
                    num_rows: (t_len * tc.num_key_value_heads) as u32,
                    dim: tc.head_dim as u32,
                    eps: tc.rms_norm_eps,
                    pad: 0,
                },
            )?;

            // 6. Append K/V into logical slot & run Fused RelBias + 0-Sink Attention
            self.kernels.kv_append_bf16(
                &mut batch,
                k_conv.view(),
                v_conv.view(),
                kv_slot.k.view(),
                kv_slot.v.view(),
                InkKvAppendParams {
                    num_tokens: t_len as u32,
                    n_kv_heads: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    start_pos: start_pos as u32,
                    max_seq_len: cache.max_seq_len() as u32,
                    pad: 0,
                },
            )?;
            self.weights.linear_proj(
                &mut batch,
                &self.kernels,
                LinearTag::AttnSink,
                phys,
                hq_bf16.view(),
                sink_f32.view(),
                t_len,
                false,
                true,
            )?;
            self.kernels.relbias_attn_bf16(
                &mut batch,
                q_buf.view(),
                kv_slot.k.view(),
                kv_slot.v.view(),
                r_buf.view(),
                side_l.rel_logits_proj_t.view(),
                sink_f32.view(),
                attn_out_bf16.view(),
                InkRelBiasAttnParams {
                    q_len: t_len as u32,
                    kv_len: end_pos as u32,
                    q_offset: start_pos as u32,
                    n_heads: tc.num_attention_heads as u32,
                    n_kv_heads: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    d_rel: tc.d_rel as u32,
                    rel_extent: tc.rel_extent as u32,
                    swa_window: swa_win,
                    scale: 1.0_f32 / (tc.head_dim as f32).sqrt(),
                },
            )?;

            // 7. Sigmoid Output Gate -> Wo -> post_attention_sconv
            self.weights.linear_proj(
                &mut batch,
                &self.kernels,
                LinearTag::AttnGate,
                phys,
                hq_bf16.view(),
                gate_bf16.view(),
                t_len,
                false,
                false,
            )?;
            self.kernels.sigmoid_gate_mul_bf16(
                &mut batch,
                attn_out_bf16.view(),
                gate_bf16.view(),
                attn_out_bf16.view(),
                t_len * q_dim,
            )?;
            self.weights.linear_proj(
                &mut batch,
                &self.kernels,
                LinearTag::AttnO,
                phys,
                attn_out_bf16.view(),
                wo_bf16.view(),
                t_len,
                false,
                false,
            )?;
            self.kernels.sconv_static_f32(
                &mut batch,
                wo_bf16.view(),
                side_l.attn_post_sconv.view(),
                cache.conv_state_view(slot, 2)?,
                delta_f32.view(),
                InkStaticSConvParams {
                    num_tokens: t_len as u32,
                    channels: d as u32,
                    kernel_size: tc.sconv_kernel_size as u32,
                    inv_scale: inv_static,
                },
            )?;

            // 8. Block boundary residual semantics (`clade:RES-289` §2)
            if step.is_block_boundary {
                self.kernels.copy_f32(
                    &mut batch,
                    block_res_f32.view(),
                    blocks_buf.slice(n_blocks * block_stride_bytes, block_stride_bytes)?,
                    t_len * d,
                )?;
                n_blocks += 1;
                self.kernels
                    .copy_f32(&mut batch, delta_f32.view(), mid_f32.view(), t_len * d)?;
            } else {
                self.kernels.add_f32(
                    &mut batch,
                    block_res_f32.view(),
                    delta_f32.view(),
                    mid_f32.view(),
                    t_len * d,
                )?;
            }

            // 9. MLP AttnRes -> optional MessageGate -> mlp_norm -> Sparse MoE -> post_mlp_sconv
            self.kernels.attn_res_mix_f32(
                &mut batch,
                Some(blocks_buf.slice(0, n_blocks * block_stride_bytes)?),
                mid_f32.view(),
                side_l.mlp_res_query.view(),
                hq_f32.view(),
                InkAttnResParams {
                    num_tokens: t_len as u32,
                    hidden_dim: d as u32,
                    num_blocks: n_blocks as u32,
                    num_queries: 1,
                    eps: tc.rms_norm_eps,
                    pad: 0,
                },
            )?;
            if has_messages {
                let mlp_msg = msgs_f32.slice(3 * block_stride_bytes, block_stride_bytes)?;
                apply_message_gate(
                    self.weights.as_ref(),
                    &self.kernels,
                    &mut batch,
                    phys,
                    3,
                    hq_f32.view(),
                    mlp_msg,
                    hq_f32.view(),
                    mg_cat_bf16.view(),
                    mg_z_f32.view(),
                    mg_fg_f32.view(),
                    mg_gain_f32.view(),
                    t_len,
                    tc,
                )?;
            }
            self.kernels.rmsnorm_f32_to_bf16(
                &mut batch,
                hq_f32.view(),
                side_l.mlp_norm.view(),
                hq_bf16.view(),
                norm_p,
            )?;

            // Router (FP32) + MoE Experts (NVFP4 or MXFP8 + SiTU-GLU)
            self.weights.linear_proj(
                &mut batch,
                &self.kernels,
                LinearTag::MoeRouter,
                phys,
                hq_bf16.view(),
                router_logits.view(),
                t_len,
                false,
                true,
            )?;
            self.kernels.moe_router_f32(
                &mut batch,
                router_logits.view(),
                side_l.moe_router_bias.as_ref().map(DeviceBuffer::view),
                topk_idx.view(),
                topk_w.view(),
                InkMoeRouterParams {
                    num_tokens: t_len as u32,
                    num_experts: tc.n_routed_experts as u32,
                    top_k: tc.num_experts_per_tok as u32,
                    has_bias: u32::from(side_l.moe_router_bias.is_some()),
                    route_scale: tc.route_scale,
                    norm_eps: 1e-20,
                },
            )?;
            self.weights.moe_forward_f32(
                &mut batch,
                &self.nvfp_ops,
                phys,
                hq_bf16.view(),
                topk_idx.view(),
                topk_w.view(),
                moe_inter.view(),
                delta_f32.view(),
                t_len,
            )?;
            // Cast MoE FP32 output -> BF16 to match transformers `.to(dt)` before post_mlp_sconv
            self.kernels
                .f32_to_bf16(&mut batch, delta_f32.view(), moe_bf16.view(), t_len * d)?;
            self.kernels.sconv_static_f32(
                &mut batch,
                moe_bf16.view(),
                side_l.mlp_post_sconv.view(),
                cache.conv_state_view(slot, 3)?,
                delta_f32.view(),
                InkStaticSConvParams {
                    num_tokens: t_len as u32,
                    channels: d as u32,
                    kernel_size: tc.sconv_kernel_size as u32,
                    inv_scale: inv_static,
                },
            )?;

            // Residual add + BF16 round-trip matching layer output cast `(residual +
            // hidden_states).to(dtype)`
            self.kernels.add_f32(
                &mut batch,
                mid_f32.view(),
                delta_f32.view(),
                cur_f32.view(),
                t_len * d,
            )?;
            self.kernels
                .f32_to_bf16(&mut batch, cur_f32.view(), cur_bf16.view(), t_len * d)?;
            self.kernels
                .bf16_to_f32(&mut batch, cur_bf16.view(), cur_f32.view(), t_len * d)?;

            batch.commit_and_wait()?;

            if capture_visits {
                let all_f32: Vec<f32> = cur_f32.to_vec()?;
                let last_start = (t_len - 1) * d;
                let key = format!("visit_{}_p{}_s{}", step.visit.0, phys.0, slot.0);
                visit_hidden_states.insert(key, all_f32[last_start..last_start + d].to_vec());
            }
        }

        // Final AttnRes -> Final RMSNorm -> Unembed (FP32) -> Final Logit Softcap
        {
            let mut batch = self.dev.begin_batch()?;
            self.kernels.attn_res_mix_f32(
                &mut batch,
                Some(blocks_buf.slice(0, n_blocks * block_stride_bytes)?),
                cur_f32.view(),
                side.output_res_query.view(),
                hq_f32.view(),
                InkAttnResParams {
                    num_tokens: t_len as u32,
                    hidden_dim: d as u32,
                    num_blocks: n_blocks as u32,
                    num_queries: 1,
                    eps: tc.rms_norm_eps,
                    pad: 0,
                },
            )?;
            self.kernels.rmsnorm_f32_to_bf16(
                &mut batch,
                hq_f32.view(),
                side.final_norm.view(),
                hq_bf16.view(),
                InkRmsNormParams {
                    num_rows: t_len as u32,
                    dim: d as u32,
                    eps: tc.rms_norm_eps,
                    pad: 0,
                },
            )?;
            self.weights.lm_head_f32(
                &mut batch,
                &self.kernels,
                hq_bf16.view(),
                logits_buf.view(),
                t_len,
            )?;
            if tc.final_logit_softcapping > 0.0 {
                self.nvfp_ops.softcap(
                    &mut batch,
                    logits_buf.view(),
                    logits_buf.view(),
                    t_len * eff_vocab,
                    tc.final_logit_softcapping,
                    true,
                )?;
            }
            batch.commit_and_wait()?;
        }

        cache.advance(t_len)?;
        let logits: Vec<f32> = logits_buf.to_vec()?;
        Ok(ForwardOutput {
            logits,
            num_tokens: t_len,
            vocab_size: eff_vocab,
            visit_hidden_states,
        })
    }
}
