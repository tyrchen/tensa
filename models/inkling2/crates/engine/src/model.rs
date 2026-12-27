//! Full 48-logical-layer looped forward execution engine for `tensa-inkling2`
//! (`clade:DES-525` §5.1, `clade:RES-289`).

use std::{collections::BTreeMap, path::Path, sync::Arc};

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{QkL2ClipLogScaleParams, SharedKvRotOps, SharedLowBitOps, SharedNvfpOps};

use crate::{
    cache::{KvPrecision, LoopedStateCache},
    config::Inkling2Config,
    error::{Inkling2Error, Result},
    fa_kernels::Inkling2FaKernels,
    kernels::{
        InkAttnResParams, InkMoeRouterParams, InkRmsNormParams, InkStaticSConvParams,
        Inkling2Backend, Inkling2Kernels,
    },
    model_aux::{
        ForwardOutput, ForwardScratch, apply_message_gate, encode_kv_append_and_fa,
        encode_kv_sconv_and_clip,
    },
    requant::{RequantConfig, RequantizedWeights},
    schedule::{LayerAttentionKind, LoopedSchedule},
    weights::{Inkling2WeightBackend, LayerAttnNorms, LinearTag, OfficialMixedWeights},
};

/// Complete `inkling2_loop` inference model bound to a GPU backend `B`.
#[derive(Debug)]
pub struct Inkling2Model<B: Backend> {
    dev: Arc<B>,
    cfg: Inkling2Config,
    schedule: LoopedSchedule,
    nvfp_ops: SharedNvfpOps<B>,
    kv_rot_ops: SharedKvRotOps<B>,
    lowbit_ops: Arc<SharedLowBitOps<B>>,
    kernels: Inkling2Kernels<B>,
    fa_kernels: Inkling2FaKernels<B>,
    weights: Box<dyn Inkling2WeightBackend<B>>,
}

impl<B: Inkling2Backend> Inkling2Model<B> {
    /// Loads an official `Inkling-2` safetensors checkpoint directory onto GPU device `dev`.
    ///
    /// Automatically detects pre-converted `tensa-inkling2-q2-eora-v1` checkpoints when
    /// `requant_config.json` is present alongside `config.json`.
    ///
    /// # Errors
    ///
    /// Propagates configuration, safetensors, shader, or GPU allocation errors.
    pub fn load_official(dev: Arc<B>, dir: &Path) -> Result<Self> {
        let cfg = Inkling2Config::load_from_dir(dir)?;
        let schedule = LoopedSchedule::from_config(&cfg.text_config)?;
        let (nvfp_ops, kv_rot_ops, lowbit_ops, kernels, fa_kernels) = dev.load_inkling2_ops()?;
        let lowbit_ops = Arc::new(lowbit_ops);
        let weights: Box<dyn Inkling2WeightBackend<B>> =
            if dir.join("requant_config.json").is_file() {
                Box::new(RequantizedWeights::load_from_requant_dir(
                    dev.as_ref(),
                    Arc::clone(&lowbit_ops),
                    dir,
                    &cfg.text_config,
                )?)
            } else {
                Box::new(OfficialMixedWeights::load_from_dir(
                    dev.as_ref(),
                    dir,
                    &cfg.text_config,
                )?)
            };
        Ok(Self {
            dev,
            cfg,
            schedule,
            nvfp_ops,
            kv_rot_ops,
            lowbit_ops,
            kernels,
            fa_kernels,
            weights,
        })
    }

    /// Loads an official checkpoint directory and requantizes its MoE experts on the fly into
    /// Block-Hadamard 2-bit/ternary + EoRA format (`clade:PLAN-121` Phase 4.2).
    ///
    /// # Errors
    ///
    /// Propagates configuration, quantization, shader, or GPU allocation errors.
    pub fn load_requantized(dev: Arc<B>, dir: &Path, rcfg: RequantConfig) -> Result<Self> {
        let cfg = Inkling2Config::load_from_dir(dir)?;
        let schedule = LoopedSchedule::from_config(&cfg.text_config)?;
        let (nvfp_ops, kv_rot_ops, lowbit_ops, kernels, fa_kernels) = dev.load_inkling2_ops()?;
        let lowbit_ops = Arc::new(lowbit_ops);
        let weights = RequantizedWeights::from_official_dir(
            dev.as_ref(),
            Arc::clone(&lowbit_ops),
            dir,
            &cfg.text_config,
            rcfg,
        )?;
        Ok(Self {
            dev,
            cfg,
            schedule,
            nvfp_ops,
            kv_rot_ops,
            lowbit_ops,
            kernels,
            fa_kernels,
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
        let (nvfp_ops, kv_rot_ops, lowbit_ops, kernels, fa_kernels) = dev.load_inkling2_ops()?;
        Ok(Self {
            dev,
            cfg,
            schedule,
            nvfp_ops,
            kv_rot_ops,
            lowbit_ops: Arc::new(lowbit_ops),
            kernels,
            fa_kernels,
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

    /// Reference to fused RelBias FlashAttention & Ring/Paged KV kernels.
    #[inline]
    #[must_use]
    pub const fn fa_kernels(&self) -> &Inkling2FaKernels<B> {
        &self.fa_kernels
    }

    /// Reference to shared Block-Hadamard & 2-bit/EoRA low-bit ops.
    #[inline]
    #[must_use]
    pub const fn lowbit_ops(&self) -> &Arc<SharedLowBitOps<B>> {
        &self.lowbit_ops
    }

    /// Reference to the active pluggable weight backend.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &dyn Inkling2WeightBackend<B> {
        self.weights.as_ref()
    }

    /// GPU-resident weight footprint in bytes.
    #[inline]
    #[must_use]
    pub fn resident_weight_bytes(&self) -> u64 {
        self.weights.resident_bytes()
    }

    /// Allocates a fresh BF16 [`LoopedStateCache`] sized for `max_seq_len` tokens.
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

    /// Allocates a fresh [`LoopedStateCache`] with explicit Full-layer [`KvPrecision`].
    ///
    /// # Errors
    ///
    /// Propagates invalid-size, alignment, or GPU allocation errors.
    pub fn alloc_cache_with_precision(
        &self,
        max_seq_len: usize,
        precision: KvPrecision,
    ) -> Result<LoopedStateCache<B>> {
        LoopedStateCache::allocate_with_precision(
            self.dev.as_ref(),
            &self.cfg.text_config,
            &self.schedule,
            max_seq_len,
            precision,
        )
    }

    /// Runs a full 48-logical-layer forward pass for `token_ids` (Prefill when `len > 1`, Decode
    /// when `len == 1`), returning logits for all `T` tokens and updating `cache` atomically upon
    /// success (zero torn SConv state on failure).
    ///
    /// Set `capture_visits = true` only for layerwise conformance diagnostics (adds per-layer
    /// syncs to download the last token's hidden state).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] if `token_ids` is empty, contains an out-of-range
    /// token ID, exceeds cache capacity, or mismatches cache geometry, or propagates GPU errors.
    pub fn forward_tokens(
        &self,
        token_ids: &[u32],
        cache: &mut LoopedStateCache<B>,
        capture_visits: bool,
    ) -> Result<ForwardOutput> {
        self.forward_inner(token_ids, cache, capture_visits, false, &[])
    }

    /// Runs a full 48-logical-layer forward pass and computes `lm_head` + `softcap` only for the
    /// final token (`num_tokens == 1`), avoiding `[T, vocab_size]` Host allocation on long
    /// prefills.
    ///
    /// # Errors
    ///
    /// Same validation and GPU error semantics as [`Self::forward_tokens`].
    pub fn forward_tokens_last_logits(
        &self,
        token_ids: &[u32],
        cache: &mut LoopedStateCache<B>,
        capture_visits: bool,
    ) -> Result<ForwardOutput> {
        self.forward_inner(token_ids, cache, capture_visits, true, &[])
    }

    /// Runs a full 48-logical-layer forward pass while capturing the final token's FP32 hidden
    /// state at each 1-indexed visit step in `tap_visit_ids` (e.g. `[5, 23, 41, 48]`) inside the
    /// single GPU command batch with zero extra host syncs (`clade:PLAN-121` Phase 4.1).
    ///
    /// # Errors
    ///
    /// Same validation and GPU error semantics as [`Self::forward_tokens`].
    pub fn forward_tokens_with_taps(
        &self,
        token_ids: &[u32],
        cache: &mut LoopedStateCache<B>,
        capture_visits: bool,
        last_logits_only: bool,
        tap_visit_ids: &[usize],
    ) -> Result<ForwardOutput> {
        self.forward_inner(
            token_ids,
            cache,
            capture_visits,
            last_logits_only,
            tap_visit_ids,
        )
    }

    fn forward_inner(
        &self,
        token_ids: &[u32],
        cache: &mut LoopedStateCache<B>,
        capture_visits: bool,
        last_logits_only: bool,
        tap_visit_ids: &[usize],
    ) -> Result<ForwardOutput> {
        let t_len = token_ids.len();
        if t_len == 0 {
            return Err(Inkling2Error::InvalidArgs(
                "token_ids must be non-empty".to_owned(),
            ));
        }
        let tc = &self.cfg.text_config;
        cache.check_geometry(tc, &self.schedule)?;
        if let Some((idx, &tok)) = token_ids
            .iter()
            .enumerate()
            .find(|&(_, &id)| (id as usize) >= tc.vocab_size)
        {
            return Err(Inkling2Error::InvalidArgs(format!(
                "token_ids[{idx}] = {tok} out of range (vocab_size = {})",
                tc.vocab_size
            )));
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
        // Grow Full-attention paged KV pools on demand before entering GPU batch
        cache.ensure_pages_for(self.dev.as_ref(), &self.kernels, end_pos)?;

        let d = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let max_blocks = self.schedule.max_block_stack_depth();
        let eff_vocab = tc.effective_vocab_size();

        // Upload token IDs & absolute position IDs
        let tok_buf = self.dev.device_buffer_from_slice(token_ids)?;
        let pos_vec: Vec<u32> = (start_pos..end_pos).map(|p| p as u32).collect();
        let pos_buf = self.dev.device_buffer_from_slice(&pos_vec)?;

        let ForwardScratch {
            cur_bf16,
            cur_f32,
            block_res_f32,
            mid_f32,
            blocks_buf,
            prelude_cur,
            prelude_blocks,
            prev_bank_blocks,
            prev_bank_out,
            attn_mix_f32,
            msgs_f32,
            mg_cat_bf16,
            mg_z_f32,
            mg_fg_f32,
            mg_gain_f32,
            hq_f32,
            hk_f32,
            hv_f32,
            hq_bf16,
            hk_bf16,
            hv_bf16,
            q_buf,
            q_rot_buf,
            k_raw,
            k_conv,
            v_raw,
            v_conv,
            r_buf,
            sink_f32,
            dyn_w_f32,
            attn_out_bf16,
            fa_partial_o,
            fa_partial_m,
            fa_partial_l,
            gate_bf16,
            wo_bf16,
            delta_f32,
            router_logits,
            topk_idx,
            topk_w,
            moe_inter,
            moe_bf16,
            logits_buf,
            block_stride_bytes,
            logit_rows,
        } = ForwardScratch::allocate(self.dev.as_ref(), tc, t_len, max_blocks, last_logits_only)?;

        // Optional GPU buffer for zero-sync MTP tap capture (last token [n_taps, D] FP32)
        let total_visits = self.schedule.steps().len();
        for &vid in tap_visit_ids {
            if vid == 0 || vid > total_visits {
                return Err(Inkling2Error::InvalidArgs(format!(
                    "tap_visit_id {vid} out of 1..={total_visits}"
                )));
            }
        }
        let tap_buf = (!tap_visit_ids.is_empty())
            .then(|| {
                let bytes = crate::model_aux::checked_size(&[tap_visit_ids.len(), d, 4])?;
                Ok::<_, Inkling2Error>(
                    self.dev
                        .alloc_zeroed_buffer(bytes, tensa_core::Placement::Host)?,
                )
            })
            .transpose()?;

        let mut visit_hidden_states = BTreeMap::new();
        let side = self.weights.side_weights();
        let inv_static = 1.0_f32 / ((tc.sconv_kernel_size + 1) as f32).sqrt();
        let inv_dynamic = 1.0_f32 / ((2 * tc.sconv_kernel_size + 1) as f32).sqrt();

        // Single GPU batch when `!capture_visits` (1 commit_and_wait for all 48 layers!).
        // All SConv writes target `conv_staging` copied from `conv_active`, so mid-forward errors
        // never corrupt committed SConv history.
        let mut batch = self.dev.begin_batch()?;
        {
            let (src_conv, dst_conv, conv_floats) = cache.conv_staging_copy_views();
            self.kernels
                .copy_f32(&mut batch, src_conv, dst_conv, conv_floats)?;
        }

        // Step 0: NormedEmbedding -> cur_bf16 -> cur_f32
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

        let mut n_blocks = 0usize;
        let mut n_pre_blocks = 0usize;
        let mut n_prev_bank_blocks = 0usize;

        // Main loop across all logical steps (48 for Inkling-2-Mini)
        for &step in self.schedule.steps() {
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
            encode_kv_sconv_and_clip(
                &mut batch,
                self.weights.as_ref(),
                &self.kernels,
                &self.nvfp_ops,
                &side_l.kv_sconv,
                cache,
                phys,
                slot,
                hk_in,
                hv_in,
                k_raw.view(),
                v_raw.view(),
                dyn_w_f32.view(),
                k_conv.view(),
                v_conv.view(),
                tc,
                t_len,
                inv_static,
                inv_dynamic,
            )?;

            // 6. Append K/V into logical slot (Ring SWA / Paged Full BF16 / Paged Full RotQ4) & run
            //    Fused RelBias + 0-Sink FlashAttention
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
            encode_kv_append_and_fa(
                &mut batch,
                &self.fa_kernels,
                &self.kv_rot_ops,
                kv_slot,
                q_buf.view(),
                q_rot_buf.view(),
                k_conv.view(),
                v_conv.view(),
                r_buf.view(),
                side_l.rel_logits_proj_t.view(),
                sink_f32.view(),
                fa_partial_o.view(),
                fa_partial_m.view(),
                fa_partial_l.view(),
                attn_out_bf16.view(),
                tc,
                phys,
                t_len,
                start_pos,
                end_pos,
                swa_win,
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
                cache.conv_staging_view(slot, 2)?,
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
            let mlp_blocks_view = (n_blocks > 0)
                .then(|| blocks_buf.slice(0, n_blocks * block_stride_bytes))
                .transpose()?;
            self.kernels.attn_res_mix_f32(
                &mut batch,
                mlp_blocks_view,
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
                cache.conv_staging_view(slot, 3)?,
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

            if let Some(ref tb) = tap_buf {
                let visit_1idx = step.visit.0 as usize + 1;
                for (tap_slot, &target_v) in tap_visit_ids.iter().enumerate() {
                    if target_v == visit_1idx {
                        self.kernels.copy_f32(
                            &mut batch,
                            cur_f32.slice((t_len - 1) * d * 4, d * 4)?,
                            tb.slice(tap_slot * d * 4, d * 4)?,
                            d,
                        )?;
                    }
                }
            }

            if capture_visits {
                batch.commit_and_wait()?;
                let all_f32: Vec<f32> = cur_f32.to_vec()?;
                let last_start = (t_len - 1) * d;
                let key = format!("visit_{}_p{}_s{}", step.visit.0, phys.0, slot.0);
                if let Some(slice) = all_f32.get(last_start..last_start + d) {
                    visit_hidden_states.insert(key, slice.to_vec());
                }
                batch = self.dev.begin_batch()?;
            }
        }

        // Final AttnRes -> Final RMSNorm -> Unembed (FP32) -> Final Logit Softcap
        let final_blocks = (n_blocks > 0)
            .then(|| blocks_buf.slice(0, n_blocks * block_stride_bytes))
            .transpose()?;
        self.kernels.attn_res_mix_f32(
            &mut batch,
            final_blocks,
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
        let lm_in_view = if last_logits_only {
            hq_bf16.slice((t_len - 1) * d * 2, d * 2)?
        } else {
            hq_bf16.view()
        };
        self.weights.lm_head_f32(
            &mut batch,
            &self.kernels,
            lm_in_view,
            logits_buf.view(),
            logit_rows,
        )?;
        if tc.final_logit_softcapping > 0.0 {
            self.nvfp_ops.softcap(
                &mut batch,
                logits_buf.view(),
                logits_buf.view(),
                logit_rows * eff_vocab,
                tc.final_logit_softcapping,
                true,
            )?;
        }
        batch.commit_and_wait()?;

        // Atomically publish staged SConv state & advance committed_len ONLY after GPU completion
        cache.commit_staging_and_advance(t_len)?;
        let logits: Vec<f32> = logits_buf.to_vec()?;
        let mtp_taps = if let Some(ref tb) = tap_buf {
            let flat: Vec<f32> = tb.to_vec()?;
            (0..tap_visit_ids.len())
                .map(|i| flat.get(i * d..(i + 1) * d).unwrap_or(&[]).to_vec())
                .collect()
        } else {
            Vec::new()
        };
        Ok(ForwardOutput {
            logits,
            num_tokens: logit_rows,
            vocab_size: eff_vocab,
            visit_hidden_states,
            mtp_taps,
        })
    }
}
