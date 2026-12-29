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
        ForwardInput, ForwardOutput, ForwardScratch, apply_message_gate, apply_message_gate_qkv,
        collect_forward_output, encode_attn_output_sconv, encode_attn_qkv_and_sconv,
        encode_final_head, encode_kv_append_and_fa, encode_layer_moe, scatter_image_embeds_bf16,
    },
    requant::{RequantConfig, RequantizedWeights},
    schedule::LoopedSchedule,
    weights::{Inkling2WeightBackend, LayerAttnNorms, OfficialMixedWeights},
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

    /// Reference to official MTP DFlare + zero-replay SConv rollback GPU kernels.
    #[inline]
    pub(crate) const fn mtp_kernels(&self) -> &crate::mtp_kernels::Inkling2MtpKernels<B> {
        self.kernels.mtp_kernels()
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

    /// Returns `true` when this model can execute T=1 greedy decode via fused zero-copy GPU
    /// LM-head argmax (`4 B` D2H instead of `[eff_vocab]` FP32 logits + softcap + CPU scan,
    /// `clade:DES-541` #I7).
    #[inline]
    #[must_use]
    pub fn supports_greedy_gpu_argmax(&self) -> bool {
        self.kernels.quant_ops().is_some() && self.weights.unembed_view().is_some()
    }

    /// Runs a single-token (`T == 1`) forward pass and returns the greedy argmax token ID directly
    /// from the GPU (`4 B` readback, skipping `[eff_vocab]` logit materialization and monotonic
    /// softcap, `clade:DES-541` #I7).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] if `token_id` is out of range, cache capacity is
    /// exceeded, or zero-copy argmax is unsupported on this weight backend.
    pub fn forward_token_greedy_argmax(
        &self,
        token_id: u32,
        cache: &mut LoopedStateCache<B>,
    ) -> Result<u32> {
        if !self.supports_greedy_gpu_argmax() {
            return Err(Inkling2Error::InvalidArgs(
                "greedy GPU argmax unavailable for this weight backend".to_owned(),
            ));
        }
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        cache.check_geometry(tc, &self.schedule)?;
        if (token_id as usize) >= tc.vocab_size {
            return Err(Inkling2Error::InvalidArgs(format!(
                "token_id = {token_id} out of range (vocab_size = {})",
                tc.vocab_size
            )));
        }
        let start_pos = cache.committed_len();
        let end_pos = start_pos
            .checked_add(1)
            .ok_or_else(|| Inkling2Error::InvalidArgs("position overflow".to_owned()))?;
        if end_pos > cache.max_seq_len() {
            return Err(Inkling2Error::InvalidArgs(format!(
                "sequence length {end_pos} exceeds cache capacity {}",
                cache.max_seq_len()
            )));
        }
        let max_blocks = self.schedule.max_block_stack_depth();
        let eff_vocab = tc.effective_vocab_size();
        let block_stride_bytes = crate::model_aux::checked_size(&[1, d, 4])?;
        let mut scratch =
            cache.take_or_alloc_scratch(self.dev.as_ref(), tc, 1, max_blocks, 1, 0)?;
        let res = self
            .run_forward_with_scratch(
                ForwardInput::Tokens(&[token_id]),
                cache,
                &mut scratch,
                1,
                start_pos,
                end_pos,
                block_stride_bytes,
                1,
                eff_vocab,
                false,
                true,
                &[],
                false,
                true,
                true,
            )
            .and_then(|_| Ok(scratch.argmax_out_idx.read_scalar::<u32>(0)?));
        cache.put_scratch(scratch);
        res
    }

    /// Runs a full 48-logical-layer forward pass while capturing the final token's FP32 hidden
    /// state at each 1-indexed visit step in `tap_visit_ids` with zero extra host syncs.
    pub fn forward_tokens_with_taps(
        &self,
        token_ids: &[u32],
        cache: &mut LoopedStateCache<B>,
        capture_visits: bool,
        last_logits_only: bool,
        tap_visit_ids: &[usize],
    ) -> Result<ForwardOutput> {
        let inp = ForwardInput::Tokens(token_ids);
        self.forward_inner(inp, cache, capture_visits, last_logits_only, tap_visit_ids)
    }

    /// Zero-copy speculative verify forward: fuses the pre-verify SConv checkpoint snapshot into
    /// the SAME GPU command buffer as the 48-layer forward pass and leaves `[T, eff_vocab]` FP32
    /// logits in Unified Memory `cache.scratch_logits_slice(...)` without copying 6.4 MB into a
    /// heap `Vec<f32>`.
    pub(crate) fn forward_verify_in_place(
        &self,
        token_ids: &[u32],
        cache: &mut LoopedStateCache<B>,
        tap_visit_ids: &[usize],
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let t_len = token_ids.len();
        if t_len == 0 {
            return Err(Inkling2Error::InvalidArgs(
                "verify token_ids must be non-empty".to_owned(),
            ));
        }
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
        let block_stride_bytes = crate::model_aux::checked_size(&[t_len, d, 4])?;
        let mut scratch = cache.take_or_alloc_scratch(
            self.dev.as_ref(),
            tc,
            t_len,
            max_blocks,
            t_len,
            tap_visit_ids.len(),
        )?;
        let res = self.run_forward_with_scratch(
            ForwardInput::Tokens(token_ids),
            cache,
            &mut scratch,
            t_len,
            start_pos,
            end_pos,
            block_stride_bytes,
            t_len,
            eff_vocab,
            false,
            false,
            tap_visit_ids,
            true,
            true,
            false,
        );
        cache.put_scratch(scratch);
        res.map(|_| ())
    }

    /// Computes normed text token embeddings (`[token_ids.len(), hidden_size]` raw BF16 bits)
    /// through `NormedEmbedding` (`embed + embed_norm`).
    pub fn embed_text_tokens_bf16(&self, token_ids: &[u32]) -> Result<Vec<u16>> {
        if token_ids.is_empty() {
            return Err(Inkling2Error::InvalidArgs(
                "token_ids must be non-empty".into(),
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
    pub fn forward_inputs_embeds(
        &self,
        embeds_bf16: &[u16],
        num_tokens: usize,
        cache: &mut LoopedStateCache<B>,
        last_logits_only: bool,
    ) -> Result<ForwardOutput> {
        let inp = ForwardInput::EmbedsBf16 {
            embeds: embeds_bf16,
            num_tokens,
        };
        self.forward_inner(inp, cache, false, last_logits_only, &[])
    }

    /// Runs multimodal prefill over `token_ids` with image embeddings scattered at `image_spans`
    /// (`(start_token_idx, &[f32])`): text positions pass through `embed_norm`, while image spans
    /// bypass `embed_norm` directly (`clade:RES-289#s7`, `clade:DES-525` §5.1).
    pub fn forward_multimodal(
        &self,
        token_ids: &[u32],
        image_spans: &[(usize, &[f32])],
        cache: &mut LoopedStateCache<B>,
        last_logits_only: bool,
    ) -> Result<ForwardOutput> {
        self.forward_multimodal_with_taps(token_ids, image_spans, cache, last_logits_only, &[])
    }

    /// Runs multimodal prefill like [`Self::forward_multimodal`] while capturing optional
    /// last-token MTP tap hidden states at 1-indexed `tap_visit_ids`.
    pub fn forward_multimodal_with_taps(
        &self,
        token_ids: &[u32],
        image_spans: &[(usize, &[f32])],
        cache: &mut LoopedStateCache<B>,
        last_logits_only: bool,
        tap_visit_ids: &[usize],
    ) -> Result<ForwardOutput> {
        if image_spans.is_empty() {
            let inp = ForwardInput::Tokens(token_ids);
            return self.forward_inner(inp, cache, false, last_logits_only, tap_visit_ids);
        }
        let mut embeds = self.embed_text_tokens_bf16(token_ids)?;
        scatter_image_embeds_bf16(
            &mut embeds,
            token_ids.len(),
            self.cfg.text_config.hidden_size,
            image_spans,
        )?;
        let inp = ForwardInput::EmbedsBf16 {
            embeds: &embeds,
            num_tokens: token_ids.len(),
        };
        self.forward_inner(inp, cache, false, last_logits_only, tap_visit_ids)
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
        let logit_rows = if last_logits_only { 1 } else { t_len };
        let block_stride_bytes = crate::model_aux::checked_size(&[t_len, d, 4])?;

        let mut scratch = cache.take_or_alloc_scratch(
            self.dev.as_ref(),
            tc,
            t_len,
            max_blocks,
            logit_rows,
            tap_visit_ids.len(),
        )?;
        let res = self.run_forward_with_scratch(
            input,
            cache,
            &mut scratch,
            t_len,
            start_pos,
            end_pos,
            block_stride_bytes,
            logit_rows,
            eff_vocab,
            capture_visits,
            last_logits_only,
            tap_visit_ids,
            false,
            false,
            false,
        );
        cache.put_scratch(scratch);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_forward_with_scratch(
        &self,
        input: ForwardInput<'_>,
        cache: &mut LoopedStateCache<B>,
        scratch: &mut ForwardScratch<B>,
        t_len: usize,
        start_pos: usize,
        end_pos: usize,
        block_stride_bytes: usize,
        logit_rows: usize,
        eff_vocab: usize,
        capture_visits: bool,
        last_logits_only: bool,
        tap_visit_ids: &[usize],
        fused_snapshot: bool,
        skip_host_collect: bool,
        use_greedy_gpu_argmax: bool,
    ) -> Result<ForwardOutput> {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;

        let is_tokens = match input {
            ForwardInput::Tokens(ids) => {
                scratch.tok_buf.write_slice(ids)?;
                true
            }
            ForwardInput::EmbedsBf16 { embeds, .. } => {
                scratch.embeds_in_buf.write_slice(embeds)?;
                false
            }
        };
        let pos_vec: Vec<u32> = (start_pos..end_pos).map(|p| p as u32).collect();
        scratch.pos_buf.write_slice(&pos_vec)?;

        // Mutate KV page tables / SWA snapshot only after all input, tap, and scratch validation
        // succeeds (Full Lifecycle Closure atomicity).
        cache.ensure_pages_for(self.dev.as_ref(), &self.kernels, end_pos)?;
        let total_visits = self.schedule.steps().len();
        if !tap_visit_ids.is_empty() {
            cache.ensure_mtp_taps_buf(self.dev.as_ref(), tap_visit_ids.len(), t_len)?;
        }
        let record_trace = !last_logits_only
            && t_len > 1
            && t_len <= crate::mtp::MAX_SAFE_DRAFT_TOKENS + 1
            && cache.can_record_sconv_trace();
        if record_trace {
            cache.ensure_conv_trace(self.dev.as_ref(), t_len)?;
        }

        let ForwardScratch {
            tok_buf,
            pos_buf,
            embeds_in_buf,
            tap_buf,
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
            dyn_k_w_f32,
            dyn_v_w_f32,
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
            logits_bf16_buf,
            logits_buf,
            argmax_p_vals,
            argmax_p_idxs,
            argmax_out_idx,
            ..
        } = scratch;

        let mut visit_hidden_states = BTreeMap::new();
        let side = self.weights.side_weights();
        let inv_static = 1.0_f32 / ((tc.sconv_kernel_size + 1) as f32).sqrt();
        let inv_dynamic = 1.0_f32 / ((2 * tc.sconv_kernel_size + 1) as f32).sqrt();

        // Single concurrent Metal 4 / CUDA batch (`caller_keeps_alive = true`): independent
        // projections & transforms run in parallel with explicit minimal barriers.
        let mut batch = self.dev.begin_concurrent_batch(true)?;
        {
            let (src_conv, dst_conv, conv_floats) = cache.conv_staging_copy_views();
            self.kernels
                .copy_f32(&mut batch, src_conv, dst_conv, conv_floats)?;
            if fused_snapshot {
                let (src_ck, dst_ck, ck_floats) = cache.conv_checkpoint_copy_views();
                self.kernels
                    .copy_f32(&mut batch, src_ck, dst_ck, ck_floats)?;
            }
        }

        // Step 0: NormedEmbedding (tokens) OR direct bypass (multimodal inputs_embeds) -> cur_f32
        if is_tokens {
            self.weights.embed_norm_bf16(
                &mut batch,
                &self.kernels,
                tok_buf.view(),
                cur_bf16.view(),
                t_len,
                tc.rms_norm_eps,
            )?;
            batch.barrier()?;
            self.kernels
                .bf16_to_f32(&mut batch, cur_bf16.view(), cur_f32.view(), t_len * d)?;
        } else {
            self.kernels.bf16_to_f32(
                &mut batch,
                embeds_in_buf.view(),
                cur_f32.view(),
                t_len * d,
            )?;
        }
        batch.barrier()?;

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
                batch.barrier()?;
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
                batch.barrier()?;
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
                batch.barrier()?;
                n_blocks = n_pre_blocks;
            }

            // Concurrent Wave: save block_residual, compute cross-pass messages[4], and run
            // AttnRes attention input mixing simultaneously!
            self.kernels
                .copy_f32(&mut batch, cur_f32.view(), block_res_f32.view(), t_len * d)?;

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

            let is_swa = step.attn_kind.is_sliding();
            let blocks_active_view = if n_blocks > 0 {
                Some(blocks_buf.slice(0, n_blocks * block_stride_bytes)?)
            } else {
                None
            };
            if let Some(ref aq) = side_l.attn_res_query {
                let nq = if is_swa { 1u32 } else { 3u32 };
                let mix_dst = if is_swa {
                    attn_mix_f32.slice(0, block_stride_bytes)?
                } else {
                    attn_mix_f32.view()
                };
                self.kernels.attn_res_mix_f32(
                    &mut batch,
                    blocks_active_view,
                    cur_f32.view(),
                    aq.view(),
                    mix_dst,
                    InkAttnResParams {
                        num_tokens: t_len as u32,
                        hidden_dim: d as u32,
                        num_blocks: n_blocks as u32,
                        num_queries: nq,
                        eps: tc.rms_norm_eps,
                        pad: 0,
                    },
                )?;
            }
            batch.barrier()?;

            // Populate hq/hk/hv without redundant copies; when `has_messages`, Q/K/V MessageGates
            // run concurrently in 4 waves reading disjoint `h_in` -> writing `[hq_f32, hk_f32,
            // hv_f32]`.
            let norm_p = InkRmsNormParams {
                num_rows: t_len as u32,
                dim: d as u32,
                eps: tc.rms_norm_eps,
                pad: 0,
            };
            if has_messages {
                let h_in = if side_l.attn_res_query.is_some() {
                    if is_swa {
                        let s0 = attn_mix_f32.slice(0, block_stride_bytes)?;
                        [
                            s0,
                            attn_mix_f32.slice(0, block_stride_bytes)?,
                            attn_mix_f32.slice(0, block_stride_bytes)?,
                        ]
                    } else {
                        [
                            attn_mix_f32.slice(0, block_stride_bytes)?,
                            attn_mix_f32.slice(block_stride_bytes, block_stride_bytes)?,
                            attn_mix_f32.slice(2 * block_stride_bytes, block_stride_bytes)?,
                        ]
                    }
                } else {
                    [cur_f32.view(), cur_f32.view(), cur_f32.view()]
                };
                apply_message_gate_qkv(
                    self.weights.as_ref(),
                    &self.kernels,
                    &mut batch,
                    phys,
                    h_in,
                    msgs_f32,
                    [hq_f32.view(), hk_f32.view(), hv_f32.view()],
                    mg_cat_bf16,
                    mg_z_f32,
                    mg_fg_f32,
                    mg_gain_f32,
                    t_len,
                    tc,
                )?;
                match &side_l.attn_norms {
                    LayerAttnNorms::Sliding { norm } => {
                        self.kernels.rmsnorm_f32_to_bf16(
                            &mut batch,
                            hq_f32.view(),
                            norm.view(),
                            hq_bf16.view(),
                            norm_p,
                        )?;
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
            } else {
                match &side_l.attn_norms {
                    LayerAttnNorms::Sliding { norm } => {
                        let q_src = if side_l.attn_res_query.is_some() {
                            attn_mix_f32.slice(0, block_stride_bytes)?
                        } else {
                            cur_f32.view()
                        };
                        self.kernels.rmsnorm_f32_to_bf16(
                            &mut batch,
                            q_src,
                            norm.view(),
                            hq_bf16.view(),
                            norm_p,
                        )?;
                    }
                    LayerAttnNorms::Full {
                        q_norm,
                        k_norm,
                        v_norm,
                    } => {
                        let (qs, ks, vs) = if side_l.attn_res_query.is_some() {
                            (
                                attn_mix_f32.slice(0, block_stride_bytes)?,
                                attn_mix_f32.slice(block_stride_bytes, block_stride_bytes)?,
                                attn_mix_f32.slice(2 * block_stride_bytes, block_stride_bytes)?,
                            )
                        } else {
                            (cur_f32.view(), cur_f32.view(), cur_f32.view())
                        };
                        self.kernels.rmsnorm_f32_to_bf16(
                            &mut batch,
                            qs,
                            q_norm.view(),
                            hq_bf16.view(),
                            norm_p,
                        )?;
                        self.kernels.rmsnorm_f32_to_bf16(
                            &mut batch,
                            ks,
                            k_norm.view(),
                            hk_bf16.view(),
                            norm_p,
                        )?;
                        self.kernels.rmsnorm_f32_to_bf16(
                            &mut batch,
                            vs,
                            v_norm.view(),
                            hv_bf16.view(),
                            norm_p,
                        )?;
                    }
                }
            }
            batch.barrier()?;

            let (hk_in, hv_in) = if is_swa && !has_messages {
                (hq_bf16.view(), hq_bf16.view())
            } else {
                (hk_bf16.view(), hv_bf16.view())
            };

            // 4–5. Concurrent Q/R/K/V/Sink/Gate/DynConv projections -> Q/R L2-Clip & K/V SConv ->
            //      K L2-Clip & V UnweightedRMSNorm
            let swa_win = encode_attn_qkv_and_sconv(
                &mut batch,
                self.weights.as_ref(),
                &self.kernels,
                &self.nvfp_ops,
                side_l,
                cache,
                phys,
                slot,
                step.attn_kind,
                hq_bf16.view(),
                hk_in,
                hv_in,
                q_buf.view(),
                r_buf.view(),
                k_raw.view(),
                v_raw.view(),
                sink_f32.view(),
                gate_bf16.view(),
                dyn_k_w_f32.view(),
                dyn_v_w_f32.view(),
                k_conv.view(),
                v_conv.view(),
                pos_buf,
                tc,
                t_len,
                inv_static,
                inv_dynamic,
                record_trace,
            )?;

            // 6. Append K/V into logical slot & run Fused RelBias + 0-Sink FlashAttention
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

            // 7. Sigmoid Output Gate (gate_bf16 already computed concurrently) -> Wo ->
            //    post_attention_sconv
            encode_attn_output_sconv(
                &mut batch,
                self.weights.as_ref(),
                &self.kernels,
                side_l,
                cache,
                phys,
                slot,
                attn_out_bf16.view(),
                gate_bf16.view(),
                wo_bf16.view(),
                delta_f32.view(),
                tc,
                t_len,
                inv_static,
                record_trace,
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
            batch.barrier()?;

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
            batch.barrier()?;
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
            batch.barrier()?;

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
                record_trace,
            )?;

            // Fused residual add + BF16 round-trip (`cur_f32 = bf16(mid_f32 + delta_f32)`):
            // 1 dispatch instead of 3 across all 48 layers.
            self.kernels.add_bf16_round_f32(
                &mut batch,
                mid_f32.view(),
                delta_f32.view(),
                cur_f32.view(),
                t_len * d,
            )?;
            batch.barrier()?;

            if !tap_visit_ids.is_empty() {
                let visit_1idx = step.visit.0 as usize + 1;
                let mut copied_tap = false;
                for (tap_slot, &target_v) in tap_visit_ids.iter().enumerate() {
                    if target_v == visit_1idx && target_v < total_visits {
                        self.kernels.f32_to_bf16(
                            &mut batch,
                            cur_f32.view(),
                            cache.mtp_taps_slot_view(tap_slot, t_len)?,
                            t_len * d,
                        )?;
                        self.kernels.copy_f32(
                            &mut batch,
                            cur_f32.slice((t_len - 1) * d * 4, d * 4)?,
                            tap_buf.slice(tap_slot * d * 4, d * 4)?,
                            d,
                        )?;
                        copied_tap = true;
                    }
                }
                if copied_tap {
                    batch.barrier()?;
                }
            }

            if capture_visits {
                batch.commit_and_wait()?;
                let mut all_f32 = vec![0.0_f32; t_len * d];
                cur_f32.read_into(&mut all_f32)?;
                let last_start = (t_len - 1) * d;
                let key = format!("visit_{}_p{}_s{}", step.visit.0, phys.0, slot.0);
                if let Some(slice) = all_f32.get(last_start..last_start + d) {
                    visit_hidden_states.insert(key, slice.to_vec());
                }
                batch = self.dev.begin_concurrent_batch(true)?;
            }
        }

        // Final AttnRes -> Final RMSNorm -> Final Tap (visit == total_visits) -> Unembed -> Softcap
        encode_final_head::<B>(
            &mut batch,
            &self.kernels,
            &self.nvfp_ops,
            self.weights.as_ref(),
            tc,
            side,
            cache,
            blocks_buf,
            n_blocks,
            block_stride_bytes,
            cur_f32,
            hq_f32,
            hq_bf16,
            tap_buf,
            tap_visit_ids,
            total_visits,
            logits_bf16_buf,
            logits_buf,
            use_greedy_gpu_argmax.then_some((argmax_p_vals, argmax_p_idxs, argmax_out_idx)),
            t_len,
            last_logits_only,
        )?;
        batch.commit_and_wait()?;

        // Atomically publish staged SConv state & advance committed_len ONLY after GPU completion
        if fused_snapshot {
            cache.mark_snapshot_at(start_pos);
        }
        cache.commit_staging_and_advance(t_len)?;
        if skip_host_collect {
            return Ok(ForwardOutput {
                logits: Vec::new(),
                num_tokens: 0,
                vocab_size: eff_vocab,
                visit_hidden_states,
                mtp_taps: Vec::new(),
            });
        }
        collect_forward_output::<B>(
            logits_buf,
            (!tap_visit_ids.is_empty()).then_some(tap_buf),
            tap_visit_ids.len(),
            d,
            logit_rows,
            eff_vocab,
            visit_hidden_states,
        )
    }
}
