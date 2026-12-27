//! Full 48-logical-layer looped forward execution engine for `tensa-inkling2`
//! (`clade:DES-525` §5.1, `clade:RES-289`).

use std::{collections::BTreeMap, path::Path, sync::Arc};

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{SharedKvRotOps, SharedLowBitOps, SharedNvfpOps};

use crate::{
    cache::{KvPrecision, LoopedStateCache},
    config::Inkling2Config,
    error::{Inkling2Error, Result},
    fa_kernels::Inkling2FaKernels,
    kernels::{InkAttnResParams, InkRmsNormParams, Inkling2Backend, Inkling2Kernels},
    model_aux::{
        ForwardInput, ForwardOutput, ForwardScratch, apply_message_gate, collect_forward_output,
        encode_attn_output_sconv, encode_final_head, encode_kv_append_and_fa,
        encode_kv_sconv_and_clip, encode_layer_moe, encode_qr_proj_and_clip,
        scatter_image_embeds_bf16,
    },
    requant::{RequantConfig, RequantizedWeights},
    schedule::LoopedSchedule,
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
        self.forward_inner(
            ForwardInput::Tokens(token_ids),
            cache,
            capture_visits,
            false,
            &[],
        )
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
        self.forward_inner(
            ForwardInput::Tokens(token_ids),
            cache,
            capture_visits,
            true,
            &[],
        )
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
            ForwardInput::Tokens(token_ids),
            cache,
            capture_visits,
            last_logits_only,
            tap_visit_ids,
        )
    }

    /// Computes normed text token embeddings (`[token_ids.len(), hidden_size]` raw BF16 bits)
    /// through `NormedEmbedding` (`embed + embed_norm`).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on empty/out-of-range tokens, or GPU errors.
    pub fn embed_text_tokens_bf16(&self, token_ids: &[u32]) -> Result<Vec<u16>> {
        if token_ids.is_empty() {
            return Err(Inkling2Error::InvalidArgs(
                "token_ids must be non-empty".to_owned(),
            ));
        }
        let tc = &self.cfg.text_config;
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
        let t_len = token_ids.len();
        let tok_buf = self.dev.device_buffer_from_slice(token_ids)?;
        let out_bytes = crate::model_aux::checked_size(&[t_len, tc.hidden_size, 2])?;
        let out_buf = self
            .dev
            .alloc_zeroed_buffer(out_bytes, tensa_core::Placement::Host)?;
        let mut batch = self.dev.begin_batch()?;
        self.weights.embed_norm_bf16(
            &mut batch,
            &self.kernels,
            tok_buf.view(),
            out_buf.view(),
            t_len,
            tc.rms_norm_eps,
        )?;
        batch.commit_and_wait()?;
        Ok(out_buf.to_vec()?)
    }

    /// Runs a full 48-logical-layer forward pass directly from pre-assembled `[num_tokens,
    /// hidden_size]` BF16 input embeddings, **bypassing `embed_norm`** (`clade:RES-289#s7`).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on shape/capacity mismatch or propagates GPU errors.
    pub fn forward_inputs_embeds(
        &self,
        embeds_bf16: &[u16],
        num_tokens: usize,
        cache: &mut LoopedStateCache<B>,
        last_logits_only: bool,
    ) -> Result<ForwardOutput> {
        self.forward_inner(
            ForwardInput::EmbedsBf16 {
                embeds: embeds_bf16,
                num_tokens,
            },
            cache,
            false,
            last_logits_only,
            &[],
        )
    }

    /// Runs multimodal prefill over `token_ids` with image embeddings scattered at `image_spans`
    /// (`(start_token_idx, &[f32])`): text positions pass through `embed_norm`, while image spans
    /// bypass `embed_norm` directly (`clade:RES-289#s7`, `clade:DES-525` §5.1).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on invalid spans/tokens/capacity or GPU errors.
    pub fn forward_multimodal(
        &self,
        token_ids: &[u32],
        image_spans: &[(usize, &[f32])],
        cache: &mut LoopedStateCache<B>,
        last_logits_only: bool,
    ) -> Result<ForwardOutput> {
        if image_spans.is_empty() {
            return self.forward_inner(
                ForwardInput::Tokens(token_ids),
                cache,
                false,
                last_logits_only,
                &[],
            );
        }
        let mut embeds = self.embed_text_tokens_bf16(token_ids)?;
        scatter_image_embeds_bf16(
            &mut embeds,
            token_ids.len(),
            self.cfg.text_config.hidden_size,
            image_spans,
        )?;
        self.forward_inputs_embeds(&embeds, token_ids.len(), cache, last_logits_only)
    }

    fn forward_inner(
        &self,
        input: ForwardInput<'_>,
        cache: &mut LoopedStateCache<B>,
        capture_visits: bool,
        last_logits_only: bool,
        tap_visit_ids: &[usize],
    ) -> Result<ForwardOutput> {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let t_len = match input {
            ForwardInput::Tokens(ids) => ids.len(),
            ForwardInput::EmbedsBf16 { embeds, num_tokens } => {
                let expected = crate::model_aux::checked_size(&[num_tokens, d])?;
                if embeds.len() != expected {
                    return Err(Inkling2Error::InvalidArgs(format!(
                        "embeds_bf16 len {} != expected {expected}",
                        embeds.len()
                    )));
                }
                if !embeds.iter().all(|&b| half::bf16::from_bits(b).is_finite()) {
                    return Err(Inkling2Error::InvalidArgs(
                        "embeds_bf16 contains non-finite BF16 values".to_owned(),
                    ));
                }
                num_tokens
            }
        };
        if t_len == 0 {
            return Err(Inkling2Error::InvalidArgs(
                "input sequence must be non-empty".to_owned(),
            ));
        }
        cache.check_geometry(tc, &self.schedule)?;
        if let ForwardInput::Tokens(token_ids) = input
            && let Some((idx, &tok)) = token_ids
                .iter()
                .enumerate()
                .find(|&(_, &id)| (id as usize) >= tc.vocab_size)
        {
            return Err(Inkling2Error::InvalidArgs(format!(
                "token_ids[{idx}] = {tok} out of range (vocab_size = {})",
                tc.vocab_size
            )));
        }
        let total_visits = self.schedule.steps().len();
        for &vid in tap_visit_ids {
            if vid == 0 || vid > total_visits {
                return Err(Inkling2Error::InvalidArgs(format!(
                    "tap_visit_id {vid} out of 1..={total_visits}"
                )));
            }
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

        let max_blocks = self.schedule.max_block_stack_depth();
        let eff_vocab = tc.effective_vocab_size();

        let tok_buf = match input {
            ForwardInput::Tokens(ids) => Some(self.dev.device_buffer_from_slice(ids)?),
            ForwardInput::EmbedsBf16 { .. } => None,
        };
        let embeds_in_buf = match input {
            ForwardInput::EmbedsBf16 { embeds, .. } => {
                Some(self.dev.device_buffer_from_slice(embeds)?)
            }
            ForwardInput::Tokens(_) => None,
        };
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
        let tap_buf = (!tap_visit_ids.is_empty())
            .then(|| {
                let bytes = crate::model_aux::checked_size(&[tap_visit_ids.len(), d, 4])?;
                Ok::<_, Inkling2Error>(
                    self.dev
                        .alloc_zeroed_buffer(bytes, tensa_core::Placement::Host)?,
                )
            })
            .transpose()?;

        // Mutate KV page tables / SWA snapshot only after all input, tap, and scratch validation
        // succeeds (Full Lifecycle Closure atomicity).
        cache.ensure_pages_for(self.dev.as_ref(), &self.kernels, end_pos)?;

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

        // Step 0: NormedEmbedding (tokens) OR direct bypass (multimodal inputs_embeds) -> cur_f32
        if let Some(ref tb) = tok_buf {
            self.weights.embed_norm_bf16(
                &mut batch,
                &self.kernels,
                tb.view(),
                cur_bf16.view(),
                t_len,
                tc.rms_norm_eps,
            )?;
            self.kernels
                .bf16_to_f32(&mut batch, cur_bf16.view(), cur_f32.view(), t_len * d)?;
        } else if let Some(ref eb) = embeds_in_buf {
            self.kernels
                .bf16_to_f32(&mut batch, eb.view(), cur_f32.view(), t_len * d)?;
        }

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
            let swa_win = encode_qr_proj_and_clip(
                &mut batch,
                self.weights.as_ref(),
                &self.kernels,
                &self.nvfp_ops,
                side_l,
                phys,
                step.attn_kind,
                hq_bf16.view(),
                q_buf.view(),
                r_buf.view(),
                &pos_buf,
                tc,
                t_len,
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
            encode_attn_output_sconv(
                &mut batch,
                self.weights.as_ref(),
                &self.kernels,
                side_l,
                cache,
                phys,
                slot,
                hq_bf16.view(),
                attn_out_bf16.view(),
                gate_bf16.view(),
                wo_bf16.view(),
                delta_f32.view(),
                tc,
                t_len,
                inv_static,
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

            // Router (FP32) + MoE Experts (NVFP4/MXFP8/Requant + SiTU-GLU) + post_mlp_sconv
            encode_layer_moe(
                &mut batch,
                self.weights.as_ref(),
                &self.kernels,
                &self.nvfp_ops,
                side_l,
                cache,
                phys,
                slot,
                hq_bf16.view(),
                router_logits.view(),
                topk_idx.view(),
                topk_w.view(),
                moe_inter.view(),
                delta_f32.view(),
                moe_bf16.view(),
                tc,
                t_len,
                inv_static,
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
        encode_final_head::<B>(
            &mut batch,
            &self.kernels,
            &self.nvfp_ops,
            self.weights.as_ref(),
            tc,
            side,
            &blocks_buf,
            n_blocks,
            block_stride_bytes,
            &cur_f32,
            &hq_f32,
            &hq_bf16,
            &logits_buf,
            t_len,
            last_logits_only,
        )?;
        batch.commit_and_wait()?;

        // Atomically publish staged SConv state & advance committed_len ONLY after GPU completion
        cache.commit_staging_and_advance(t_len)?;
        collect_forward_output::<B>(
            &logits_buf,
            tap_buf.as_ref(),
            tap_visit_ids.len(),
            d,
            logit_rows,
            eff_vocab,
            visit_hidden_states,
        )
    }
}
