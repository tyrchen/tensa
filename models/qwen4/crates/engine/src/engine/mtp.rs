//! Embedded 1-layer Lightning MTP (Multi-Token Prediction) draft head, 3-bit `151,680` shortlist
//! projection, 6-gram Prompt Lookup hybrid drafter, and GPU sampling configuration
//! (`clade:DES-398` Phase M3).

use std::sync::Arc;

use tensa_qwen4_backend::{
    Backend, BatchedMtpSampleParams, CommandList, DeviceBuffer, DeviceView, EmbedParams,
    HcNormParams, IndexerParams, MTP_SPARSE_DIST_M, QsaParams, QuantWeight, Qwen4Backend,
    Qwen4Kernels, Qwen4QuantExt, SafetensorsRepo, SampleParams,
};

use crate::{
    core::{DenseBits, FinishReason, SamplingParams},
    engine::{
        cache::{LayerCache, Scratch},
        config::TextConfig,
        error::Result,
        model::{
            GatedResidual, Layer, LinearWeight, Mixer, MoeRoutedWeights, PendingInject,
            encode_hc_block, encode_moe_block, encode_qsa_block, encode_qsa_block_nvme,
            encode_qsa_block_with_mrope, load_hc, load_moe, load_qsa, load_quant_linear,
        },
        vision::MultimodalQsaView,
        vocab::VocabProjectionMap,
    },
};

/// Default zero-copy draft shortlist vocabulary (`151,680` covers 99.9%+ of EN, Code, CJK, and
/// chat tokens in Qwen4's 248,320 vocabulary, cutting 3-bit `draft_lm_head` bandwidth by 39%!).
pub const DRAFT_SHORTLIST_VOCAB: u32 = 151_680;

/// Counts the draft tokens a verify pass confirms (sample-and-match, `clade:RFC-136`).
///
/// `verify_ids` is the verify input `[last_committed, d_1, .., d_k]` and `targets[j]` is the token
/// the main model itself picked (argmax, or a sample from its own filtered distribution) after
/// position `j`. Draft `d_{j+1}` is kept only while it equals `targets[j]`; the first mismatch ends
/// the cycle and `targets[accepted]` is emitted in its place. Every emitted token is therefore the
/// main model's own draw given a prefix it also drew, so the output distribution equals plain
/// token-by-token decoding for any draft source and any sampler setting.
#[must_use]
pub(crate) fn matched_draft_len(verify_ids: &[i32], targets: &[u32]) -> usize {
    verify_ids
        .iter()
        .skip(1)
        .zip(targets)
        .take_while(|&(&drafted, &target)| u32::try_from(drafted).is_ok_and(|d| d == target))
        .count()
}

/// GPU sampling configuration for decode & Lightning MTP speculative decoding.
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    /// Sampling temperature (`0.0` = deterministic greedy argmax).
    pub temperature: f32,
    /// Top-P nucleus probability threshold (`1.0` = disabled).
    pub top_p: f32,
    /// Top-K candidate cap (`0` = disabled).
    pub top_k: u32,
    /// Min-P relative probability floor (`0.0` = disabled).
    pub min_p: f32,
    /// Repetition penalty (`1.0` = disabled).
    pub repetition_penalty: f32,
    /// OpenAI-style presence penalty (`0.0` = disabled).
    pub presence_penalty: f32,
    /// OpenAI-style frequency penalty (`0.0` = disabled).
    pub frequency_penalty: f32,
    /// Deterministic RNG seed for reproducible stochastic decoding.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
        }
    }
}

impl SamplingConfig {
    /// Converts validated HTTP/CLI [`SamplingParams`] into GPU [`SamplingConfig`].
    #[must_use]
    pub fn from_sampling_params(params: &SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(42, |d| d.as_nanos() as u64)
        });
        Self {
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: u32::try_from(params.top_k).unwrap_or(0),
            min_p: params.min_p,
            repetition_penalty: params.repetition_penalty,
            presence_penalty: params.presence_penalty,
            frequency_penalty: params.frequency_penalty,
            seed,
        }
    }

    /// Returns `true` when sampling is strictly greedy (`temperature <= 0.0`).
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Returns `true` if any history penalty is active.
    #[must_use]
    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() > 1e-6
            || self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
    }

    /// Converts to GPU [`SampleParams`] for `s` rows over vocabulary `vocab` at `step_seed`.
    #[must_use]
    pub fn to_gpu_params(
        &self,
        s: u32,
        vocab: u32,
        src_is_f32: bool,
        step_seed: u32,
    ) -> SampleParams {
        self.to_gpu_params_full(s, vocab, vocab, src_is_f32, step_seed)
    }

    /// Converts to GPU [`SampleParams`] with explicit `full_vocab` for compacted vocabulary
    /// remapping (`clade:DES-399`).
    #[must_use]
    pub fn to_gpu_params_full(
        &self,
        s: u32,
        active_vocab: u32,
        full_vocab: u32,
        src_is_f32: bool,
        step_seed: u32,
    ) -> SampleParams {
        SampleParams {
            s,
            v: active_vocab,
            src_is_f32: u32::from(src_is_f32),
            top_k: self.top_k,
            inv_temp: if self.temperature > 0.0 {
                1.0 / self.temperature
            } else {
                0.0
            },
            top_p: self.top_p.clamp(1e-4, 1.0),
            min_p: self.min_p.clamp(0.0, 0.9999),
            rng_seed: step_seed,
            use_vocab_map: 0,
            full_vocab,
        }
    }
}

/// Performance & acceptance telemetry for one Lightning MTP generation run.
#[derive(Debug, Clone)]
pub struct MtpReport {
    /// Emitted output token IDs.
    pub token_ids: Vec<u32>,
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Time to first token in seconds.
    pub ttft_secs: f64,
    /// Steady-state decode duration in seconds (excluding first token).
    pub decode_secs: f64,
    /// Total speculative draft tokens proposed.
    pub total_drafted: usize,
    /// Total speculative draft tokens accepted by the 40-layer main model.
    pub total_accepted: usize,
    /// Total speculative verify cycles executed.
    pub verify_cycles: usize,
    /// Cycles satisfied at zero GPU draft cost by the 6-gram Prompt Lookup drafter.
    pub prompt_lookup_cycles: usize,
    /// Mean host CPU encoding latency per verify cycle in microseconds.
    pub mean_encode_us: f64,
}

impl MtpReport {
    /// Steady-state decode throughput in tokens/sec.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn decode_tok_per_sec(&self) -> f64 {
        let n = self.token_ids.len().saturating_sub(1);
        if n == 0 || self.decode_secs <= 0.0 {
            0.0
        } else {
            (n as f64) / self.decode_secs
        }
    }

    /// Mean tokens committed per verify cycle (`1.0 + accepted / cycles`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mean_tokens_per_cycle(&self) -> f64 {
        if self.verify_cycles == 0 {
            1.0
        } else {
            1.0 + (self.total_accepted as f64) / (self.verify_cycles as f64)
        }
    }

    /// Draft acceptance rate in `[0.0, 1.0]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            (self.total_accepted as f64) / (self.total_drafted as f64)
        }
    }
}

/// Result returned by [`GrammarDriver::next_mask`] on each decode step.
#[derive(Debug)]
pub enum MaskAction {
    /// Allow all vocabulary tokens unconstrained (e.g. inside `<think>...</think>`).
    Unconstrained,
    /// Restrict logits to tokens whose bit is set in the compact `u32` bitmask.
    Bitmask(Vec<u32>),
    /// Grammar reached a mandatory stop state; terminate generation cleanly.
    Stop,
}

/// Stateful grammar controller driving constrained decoding (`llguidance`).
pub trait GrammarDriver {
    /// Returns the allowed-token mask for the next decode position.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if mask computation fails.
    fn next_mask(&mut self) -> std::result::Result<MaskAction, String>;

    /// Commits one accepted token into the grammar state.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if `tok` violates the active grammar.
    fn commit_token(&mut self, tok: u32) -> std::result::Result<(), String>;

    /// Returns `true` when this driver supports [`Self::rollback`] for speculative multi-token
    /// verification (`clade:DES-478` V5-P1).
    fn supports_speculative(&self) -> bool {
        false
    }

    /// Rolls back the last `num_tokens` speculatively committed tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying grammar state cannot roll back `num_tokens`.
    fn rollback(&mut self, num_tokens: usize) -> std::result::Result<(), String> {
        if num_tokens == 0 {
            Ok(())
        } else {
            Err("grammar driver does not support speculative rollback".to_owned())
        }
    }

    /// Returns deterministically forced fast-forward tokens at the current grammar state
    /// (Jump-Forward decoding; empty when unconstrained or multiple branches exist).
    fn compute_ff_tokens(&mut self) -> Vec<u32> {
        Vec::new()
    }
}

impl GrammarDriver for () {
    fn next_mask(&mut self) -> std::result::Result<MaskAction, String> {
        Ok(MaskAction::Unconstrained)
    }

    fn commit_token(&mut self, _tok: u32) -> std::result::Result<(), String> {
        Ok(())
    }
}

/// Telemetry returned by [`crate::engine::Qwen4Model::generate_server_stream`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StreamGenerationStats {
    /// Total prompt tokens (including cached prefix).
    pub prompt_tokens: usize,
    /// Prompt tokens skipped via `/v1/state/fork` or automatic prefix cache reuse.
    pub cached_prefix_tokens: usize,
    /// Number of newly generated tokens emitted.
    pub generated_tokens: usize,
    /// Generated token IDs emitted to the caller.
    pub generated_ids: Vec<u32>,
    /// Exact generated token IDs actually fed into `ModelCache` (invariant:
    /// `prompt_tokens + cached_generated_ids.len() == cache.processed_tokens as usize`).
    pub cached_generated_ids: Vec<u32>,
    /// Time to first token in seconds.
    pub ttft_secs: f64,
    /// Decode duration after the first token in seconds.
    pub decode_secs: f64,
    /// Terminal stop reason.
    pub finish_reason: FinishReason,
    /// Whether embedded Lightning MTP speculative decoding ran.
    pub mtp_used: bool,
    /// Total draft tokens proposed by MTP.
    pub mtp_total_drafts: usize,
    /// Total draft tokens accepted by the 40-layer main model.
    pub mtp_accepted_drafts: usize,
    /// Number of MTP verify passes executed.
    pub mtp_verify_steps: usize,
}

impl Default for StreamGenerationStats {
    fn default() -> Self {
        Self {
            prompt_tokens: 0,
            cached_prefix_tokens: 0,
            generated_tokens: 0,
            generated_ids: Vec::new(),
            cached_generated_ids: Vec::new(),
            ttft_secs: 0.0,
            decode_secs: 0.0,
            finish_reason: FinishReason::Stop,
            mtp_used: false,
            mtp_total_drafts: 0,
            mtp_accepted_drafts: 0,
            mtp_verify_steps: 0,
        }
    }
}

impl StreamGenerationStats {
    /// Constructs telemetry for a request cancelled before prefill started.
    #[must_use]
    pub fn cancelled(prompt_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            finish_reason: FinishReason::Cancelled,
            ..Self::default()
        }
    }

    /// Steady-state decode throughput in tokens/sec (excluding first token prefill).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn decode_tok_per_sec(&self) -> f64 {
        let n = self.generated_tokens.saturating_sub(1);
        if n == 0 || self.decode_secs <= 0.0 {
            0.0
        } else {
            (n as f64) / self.decode_secs
        }
    }

    /// Fraction of drafted tokens accepted (`0.0..=1.0`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mtp_acceptance_rate(&self) -> f64 {
        if self.mtp_total_drafts == 0 {
            0.0
        } else {
            (self.mtp_accepted_drafts as f64) / (self.mtp_total_drafts as f64)
        }
    }
}

/// Minimum n-gram length for zero-cost Prompt Lookup drafting (`clade:DES-476` P5: strict 4-gram
/// prevents 3-gram false positives on prose/JSON while preserving exact code/edit continuations).
pub const PROMPT_LOOKUP_MIN_NGRAM: usize = 4;

/// Maximum n-gram length tried first by [`PromptLookupDrafter`].
pub const PROMPT_LOOKUP_MAX_NGRAM: usize = 6;

/// Zero-cost 6-gram..4-gram Prompt Lookup hybrid drafter (for refactoring, editing, and structured
/// repetition where exact suffix matches give 0.00 ms drafting!). Its drafts carry no probability,
/// which sample-and-match verification does not need, so it serves greedy and sampled decoding.
#[derive(Debug, Default)]
pub struct PromptLookupDrafter {
    history: Vec<u32>,
}

impl PromptLookupDrafter {
    /// Seeds history with the prompt tokens.
    #[must_use]
    pub fn new(prompt_ids: &[u32]) -> Self {
        Self {
            history: prompt_ids.to_vec(),
        }
    }

    /// Appends newly committed tokens.
    pub fn extend(&mut self, toks: &[u32]) {
        self.history.extend_from_slice(toks);
    }

    /// Attempts to propose `k` continuation tokens by finding the most recent exact suffix match
    /// of length `6` down to strict `4` (`PROMPT_LOOKUP_MIN_NGRAM`) inside `history`.
    #[must_use]
    pub fn try_draft(&self, k: usize) -> Option<Vec<u32>> {
        let n = self.history.len();
        if k == 0 || n < PROMPT_LOOKUP_MIN_NGRAM + k + 1 {
            return None;
        }
        for ngram in (PROMPT_LOOKUP_MIN_NGRAM..=PROMPT_LOOKUP_MAX_NGRAM).rev() {
            if n < ngram + k + 1 {
                continue;
            }
            let needle = &self.history[n - ngram..n];
            let search_end = n - ngram - k;
            // Scan backwards from the most recent occurrence for freshest code/variable matches.
            let mut i = search_end;
            loop {
                if &self.history[i..i + ngram] == needle {
                    return Some(self.history[i + ngram..i + ngram + k].to_vec());
                }
                if i == 0 {
                    break;
                }
                i -= 1;
            }
        }
        None
    }
}

/// Embedded 1-layer Lightning MTP draft head + 3-bit `151,680` shortlist
/// `draft_lm_head`.
#[derive(Debug)]
pub struct MtpHead<B: Backend> {
    /// Full-vector RMSNorm (`[D]`) applied to token embeddings before `fc_embedding`.
    pub(crate) pre_fc_norm_embedding: B::Buffer,
    /// Full-vector RMSNorm (`[HC * D]`) applied to 4-stream hidden state before `fc_hidden`.
    pub(crate) pre_fc_norm_hidden: B::Buffer,
    /// Embedding linear projection `[D, D]`.
    pub(crate) fc_embedding: LinearWeight<B>,
    /// Per-stream hidden linear projection `[D, D]` (applied to `[S * HC, D]`).
    pub(crate) fc_hidden: LinearWeight<B>,
    /// Single QSA + 256-expert MoE + 4-stream HC decoder layer (`mtp.layers.0`).
    pub(crate) layer: Layer<B>,
    /// Final MTP Hyper-Connection mixer (`mtp.hyper_connection_mixer`).
    pub(crate) final_hc: GatedResidual<B>,
    /// 3-bit (Metal) or 4-bit Marlin (SM80+ CUDA) GPU-compressed shortlist `draft_lm_head`.
    pub(crate) draft_lm_head: LinearWeight<B>,
    /// Active shortlist row count (`min(151_680, vocab_size)`, or full `active_vocab` when
    /// `--vocab-filter zh-en` is enabled).
    pub(crate) shortlist_vocab: u32,
    /// Optional shared compact-to-original vocabulary map (`clade:DES-399`).
    pub(crate) vocab_map: Option<Arc<VocabProjectionMap<B>>>,
}

impl<B: Qwen4Backend> MtpHead<B> {
    /// Detects and loads embedded `mtp.*` draft-head weights from `repo`, building the 3-bit
    /// `draft_lm_head` on GPU from `lm_head` in ~20 ms.
    ///
    /// Returns `Ok(None)` cleanly if the checkpoint does not include an embedded MTP head.
    ///
    /// # Errors
    ///
    /// Propagates safetensors or GPU allocation/requantization errors.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load(
        ctx: &B,
        kernels: &Qwen4Kernels<B>,
        repo: &SafetensorsRepo,
        tc: &TextConfig,
        lm_head: &QuantWeight<B>,
        fold_one: bool,
        dense_bits: DenseBits,
        vocab_map: Option<Arc<VocabProjectionMap<B>>>,
    ) -> Result<Option<Self>> {
        let pfx = if repo.meta("mtp.fc_embedding.weight").is_some() {
            "mtp."
        } else if repo.meta("model.mtp.fc_embedding.weight").is_some() {
            "model.mtp."
        } else {
            return Ok(None);
        };

        let d = tc.hidden_size;
        let pre_fc_norm_embedding = repo.load_bf16_norm_weight(
            ctx,
            &format!("{pfx}pre_fc_norm_embedding.weight"),
            fold_one,
        )?;
        let pre_fc_norm_hidden =
            repo.load_bf16_norm_weight(ctx, &format!("{pfx}pre_fc_norm_hidden.weight"), fold_one)?;
        let mut fc_embedding = load_quant_linear(ctx, repo, &format!("{pfx}fc_embedding"), d)?;
        let mut fc_hidden = load_quant_linear(ctx, repo, &format!("{pfx}fc_hidden"), d)?;

        let lp = format!("{pfx}layers.0");
        let mut attn_hc = load_hc(
            ctx,
            repo,
            &format!("{lp}.attn_hyper_connection"),
            tc,
            fold_one,
            true,
        )?;
        let mut qsa = load_qsa(ctx, repo, &format!("{lp}.self_attn"), tc, fold_one)?;
        let mut mlp_hc = load_hc(
            ctx,
            repo,
            &format!("{lp}.mlp_hyper_connection"),
            tc,
            fold_one,
            true,
        )?;
        let mut mlp = load_moe(ctx, repo, &format!("{lp}.mlp"), tc)?;

        let mut final_hc = load_hc(
            ctx,
            repo,
            &format!("{pfx}hyper_connection_mixer"),
            tc,
            fold_one,
            false,
        )?;

        // Lossless MTP draft-layer dense compression (`clade:DES-399`, batched in 1 B::Batch
        // via `clade:RFC-69`): the main model strictly verifies all drafted tokens, so compressing
        // MTP's dense projections matches `--dense-bits` with zero output drift.
        if let Some(dense_target) = dense_bits.target_bits() {
            let mut to_compress: Vec<&mut QuantWeight<B>> = Vec::with_capacity(12);
            to_compress.push(&mut fc_embedding);
            to_compress.push(&mut fc_hidden);
            for lw in [
                &mut attn_hc.down,
                &mut attn_hc.up,
                &mut qsa.in_proj,
                &mut qsa.o_proj,
                &mut mlp_hc.down,
                &mut mlp_hc.up,
                &mut mlp.shared_gate_up,
                &mut mlp.shared_down,
                &mut final_hc.down,
                &mut final_hc.up,
            ] {
                if let Some(raw) = lw.as_raw_mut() {
                    to_compress.push(raw);
                }
            }
            let _ =
                QuantWeight::compress_batch_in_place(ctx, kernels, &mut to_compress, dense_target)?;
        }

        // Build shortlist `draft_lm_head` on GPU ONLY for the active `shortlist_vocab` rows:
        // 4-bit Marlin on SM80+ CUDA (167 MiB -> ~0.10 ms + higher acceptance!) or 3-bit on Metal.
        let shortlist_vocab = if vocab_map.is_some() {
            lm_head.out_dim
        } else {
            DRAFT_SHORTLIST_VOCAB.min(lm_head.out_dim)
        };
        let draft_bits_target = if kernels.has_marlin() { 4 } else { 3 };
        let draft_lm_head_raw =
            lm_head.requantize_rows(ctx, kernels, draft_bits_target, shortlist_vocab)?;

        // Repack MTP dense + 256-expert MoE + 4-bit `draft_lm_head` into SM80+ Marlin tiles so
        // batched MTP drafting runs in ~0.45 ms!
        let (fc_embedding, fc_hidden, draft_lm_head) = if kernels.has_marlin() {
            let can_marlin = |q: &QuantWeight<B>| {
                matches!(q.bits, 4 | 6 | 8)
                    && matches!(q.group_size, 64 | 128)
                    && q.in_dim.is_multiple_of(64)
            };
            let mut batch = ctx.begin_batch()?;
            let new_fc_emb = if can_marlin(&fc_embedding) {
                Some(kernels.marlin_repack_linear(ctx, &mut batch, &fc_embedding)?)
            } else {
                None
            };
            let new_fc_hid = if can_marlin(&fc_hidden) {
                Some(kernels.marlin_repack_linear(ctx, &mut batch, &fc_hidden)?)
            } else {
                None
            };
            let new_draft_lm = if can_marlin(&draft_lm_head_raw) {
                Some(kernels.marlin_repack_linear(ctx, &mut batch, &draft_lm_head_raw)?)
            } else {
                None
            };
            let repack_hc_inline = |hc_w: &mut GatedResidual<B>,
                                    batch: &mut B::Batch|
             -> Result<(Option<_>, Option<_>)> {
                let d_m = match &hc_w.down {
                    LinearWeight::Raw(q) if can_marlin(q) => {
                        Some(kernels.marlin_repack_linear(ctx, batch, q)?)
                    }
                    _ => None,
                };
                let u_m = match &hc_w.up {
                    LinearWeight::Raw(q)
                        if can_marlin(q)
                            && tc.hc_count == 4
                            && tc.hidden_size.is_multiple_of(16)
                            && tc.hc_lowrank_dim.is_multiple_of(64) =>
                    {
                        Some(kernels.marlin_repack_linear(ctx, batch, q)?)
                    }
                    _ => None,
                };
                Ok((d_m, u_m))
            };
            let (ahc_d, ahc_u) = repack_hc_inline(&mut attn_hc, &mut batch)?;
            let (mhc_d, mhc_u) = repack_hc_inline(&mut mlp_hc, &mut batch)?;
            let (fhc_d, fhc_u) = repack_hc_inline(&mut final_hc, &mut batch)?;
            let new_qsa_in = match &qsa.in_proj {
                LinearWeight::Raw(q) if can_marlin(q) => {
                    Some(kernels.marlin_repack_linear(ctx, &mut batch, q)?)
                }
                _ => None,
            };
            let new_qsa_o = match &qsa.o_proj {
                LinearWeight::Raw(q) if can_marlin(q) => {
                    Some(kernels.marlin_repack_linear(ctx, &mut batch, q)?)
                }
                _ => None,
            };
            let new_sh_gu = match &mlp.shared_gate_up {
                LinearWeight::Raw(q)
                    if can_marlin(q)
                        && q.out_dim == tc.shared_expert_intermediate_size * 2
                        && tc.shared_expert_intermediate_size.is_multiple_of(8) =>
                {
                    let half_i = tc.shared_expert_intermediate_size;
                    let w_half = (half_i as usize) * (q.in_dim as usize) * (q.bits as usize) / 8;
                    let sb_half = (half_i as usize) * ((q.in_dim / q.group_size) as usize) * 2;
                    Some(kernels.marlin_repack_gate_up(
                        ctx,
                        &mut batch,
                        q.w_q.slice(0, w_half)?,
                        q.scales.slice(0, sb_half)?,
                        q.biases.slice(0, sb_half)?,
                        q.w_q.slice(w_half, w_half)?,
                        q.scales.slice(sb_half, sb_half)?,
                        q.biases.slice(sb_half, sb_half)?,
                        1,
                        half_i,
                        q.in_dim,
                        q.bits,
                        q.group_size,
                    )?)
                }
                _ => None,
            };
            let new_sh_down = match &mlp.shared_down {
                LinearWeight::Raw(q) if can_marlin(q) => {
                    Some(kernels.marlin_repack_linear(ctx, &mut batch, q)?)
                }
                _ => None,
            };
            let new_routed = match &mlp.routed {
                MoeRoutedWeights::Raw {
                    switch_gate_w,
                    switch_gate_s,
                    switch_gate_b,
                    switch_up_w,
                    switch_up_s,
                    switch_up_b,
                    switch_down_w,
                    switch_down_s,
                    switch_down_b,
                } if tc.hidden_size.is_multiple_of(64)
                    && tc.moe_intermediate_size.is_multiple_of(64) =>
                {
                    let gu = kernels.marlin_repack_gate_up(
                        ctx,
                        &mut batch,
                        switch_gate_w.view(),
                        switch_gate_s.view(),
                        switch_gate_b.view(),
                        switch_up_w.view(),
                        switch_up_s.view(),
                        switch_up_b.view(),
                        tc.num_experts,
                        tc.moe_intermediate_size,
                        tc.hidden_size,
                        4,
                        64,
                    )?;
                    let down = kernels.marlin_repack_3d(
                        ctx,
                        &mut batch,
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        tc.num_experts,
                        tc.hidden_size,
                        tc.moe_intermediate_size,
                        4,
                        64,
                    )?;
                    Some((gu, down))
                }
                _ => None,
            };
            batch.commit_and_wait()?;
            if let Some(m) = ahc_d {
                attn_hc.down = LinearWeight::Marlin(m);
            }
            if let Some(m) = ahc_u {
                attn_hc.up = LinearWeight::Marlin(m);
            }
            if let Some(m) = mhc_d {
                mlp_hc.down = LinearWeight::Marlin(m);
            }
            if let Some(m) = mhc_u {
                mlp_hc.up = LinearWeight::Marlin(m);
            }
            if let Some(m) = fhc_d {
                final_hc.down = LinearWeight::Marlin(m);
            }
            if let Some(m) = fhc_u {
                final_hc.up = LinearWeight::Marlin(m);
            }
            if let Some(m) = new_qsa_in {
                qsa.in_proj = LinearWeight::Marlin(m);
            }
            if let Some(m) = new_qsa_o {
                qsa.o_proj = LinearWeight::Marlin(m);
            }
            if let Some(m) = new_sh_gu {
                mlp.shared_gate_up = LinearWeight::Marlin(m);
            }
            if let Some(m) = new_sh_down {
                mlp.shared_down = LinearWeight::Marlin(m);
            }
            if let Some((gu, down)) = new_routed {
                mlp.routed = MoeRoutedWeights::Marlin { gu, down };
            }
            (
                new_fc_emb.map_or(LinearWeight::Raw(fc_embedding), LinearWeight::Marlin),
                new_fc_hid.map_or(LinearWeight::Raw(fc_hidden), LinearWeight::Marlin),
                new_draft_lm.map_or(LinearWeight::Raw(draft_lm_head_raw), LinearWeight::Marlin),
            )
        } else {
            (
                LinearWeight::Raw(fc_embedding),
                LinearWeight::Raw(fc_hidden),
                LinearWeight::Raw(draft_lm_head_raw),
            )
        };

        tracing::info!(
            shortlist_vocab,
            draft_bits = draft_lm_head.bits(),
            dense_bits = %dense_bits,
            vocab_filtered = vocab_map.is_some(),
            "loaded embedded Lightning MTP head + shortlist draft_lm_head"
        );

        Ok(Some(Self {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layer: Layer {
                ple: None,
                attn_hc,
                mixer: Mixer::Qsa(qsa),
                mlp_hc,
                mlp,
            },
            final_hc,
            draft_lm_head,
            shortlist_vocab,
            vocab_map,
        }))
    }
}

impl<B: Backend> MtpHead<B> {
    /// Collects all weight `B::Buffer` references for inclusion in the backend residency set.
    pub(crate) fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        fn push_qw<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, q: &'a QuantWeight<B>) {
            v.push(&q.w_q);
            v.push(&q.scales);
            v.push(&q.biases);
        }
        fn push_hc<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, h: &'a GatedResidual<B>) {
            v.push(&h.hc_norm);
            h.down.push_buffers(v);
            h.up.push_buffers(v);
        }
        out.push(&self.pre_fc_norm_embedding);
        out.push(&self.pre_fc_norm_hidden);
        self.fc_embedding.push_buffers(out);
        self.fc_hidden.push_buffers(out);
        push_hc(out, &self.layer.attn_hc);
        push_hc(out, &self.layer.mlp_hc);
        if let Mixer::Qsa(q) = &self.layer.mixer {
            q.in_proj.push_buffers(out);
            out.push(&q.q_norm);
            out.push(&q.k_norm);
            out.push(&q.idx_q_norm);
            out.push(&q.idx_k_norm);
            q.o_proj.push_buffers(out);
        }
        out.push(&self.layer.mlp.gate_w);
        self.layer.mlp.routed.push_buffers(out);
        self.layer.mlp.shared_gate_up.push_buffers(out);
        self.layer.mlp.shared_down.push_buffers(out);
        push_qw(out, &self.layer.mlp.shared_gate);
        push_hc(out, &self.final_hc);
        self.draft_lm_head.push_buffers(out);
    }

    /// Encodes one Lightning MTP step (`s` tokens) into `batch`:
    /// - If `out_draft_tok` is `None`: **prime mode** (advances `mtp_cache` only, skips `final_hc`
    ///   & `draft_lm_head`!).
    /// - If `out_draft_tok` is `Some(tok_buf)`: computes the final position's `h_last` (copied into
    ///   `out_h_last` if provided) AND drafts the next token as the argmax of the 3-bit `151,680`
    ///   shortlist `draft_lm_head`. Drafts are always the head's most likely token: the verify pass
    ///   keeps a draft only when the main model draws the same token, so the likeliest draft is the
    ///   one most often kept.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_step(
        &self,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<B::View<'_>>,
    ) -> Result<()> {
        self.encode_step_inner(
            None,
            batch,
            pipes,
            tc,
            embed,
            hidden_in,
            next_token_ids,
            s,
            mtp_cache,
            scratch,
            out_h_last,
            out_draft,
            None,
            0,
            (None, [0, 0, 0]),
            None,
        )
    }

    /// Like [`Self::encode_step`], additionally supporting on-demand NVMe cold-page paging on the
    /// 11th MTP QSA layer when `mtp_cache` is `LayerCache::QsaPagedQ4` with an attached cold store.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder, NVMe IO, or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_step_nvme(
        &self,
        ctx: &B,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        host_tok_idx_buf: &mut Option<B::Buffer>,
        q4_accum_buf: &mut Option<B::Buffer>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<B::View<'_>>,
    ) -> Result<()> {
        self.encode_step_nvme_with_vocab(
            ctx,
            batch,
            pipes,
            tc,
            embed,
            hidden_in,
            next_token_ids,
            s,
            mtp_cache,
            scratch,
            host_tok_idx_buf,
            q4_accum_buf,
            out_h_last,
            out_draft,
            None,
        )
    }

    /// Like [`Self::encode_step_nvme`], additionally capping the active row-prefix of raw
    /// `draft_lm_head` to `draft_vocab_limit` (lossless adaptive BPE vocabulary tiering,
    /// `clade:RES-236` P1-6).
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder, NVMe IO, or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_step_nvme_with_vocab(
        &self,
        ctx: &B,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        host_tok_idx_buf: &mut Option<B::Buffer>,
        q4_accum_buf: &mut Option<B::Buffer>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<B::View<'_>>,
        draft_vocab_limit: Option<u32>,
    ) -> Result<()> {
        self.encode_step_inner(
            Some((ctx, host_tok_idx_buf, q4_accum_buf)),
            batch,
            pipes,
            tc,
            embed,
            hidden_in,
            next_token_ids,
            s,
            mtp_cache,
            scratch,
            out_h_last,
            out_draft,
            draft_vocab_limit,
            0,
            (None, [0, 0, 0]),
            None,
        )
    }

    /// Multimodal-aware variant of [`Self::encode_step_nvme_with_vocab`] supporting both 3D
    /// Interleaved MRoPE prefill (`mm_qsa = Some(...)`) and decoupled 1D decode offset
    /// (`rope_delta != 0`, `clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder, NVMe IO, or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_step_nvme_with_mrope(
        &self,
        ctx: &B,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        host_tok_idx_buf: &mut Option<B::Buffer>,
        q4_accum_buf: &mut Option<B::Buffer>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<B::View<'_>>,
        draft_vocab_limit: Option<u32>,
        rope_delta: i32,
        straddle_anchor: (Option<u32>, [i32; 3]),
        mm_qsa: Option<MultimodalQsaView<'_, B>>,
    ) -> Result<()> {
        self.encode_step_inner(
            Some((ctx, host_tok_idx_buf, q4_accum_buf)),
            batch,
            pipes,
            tc,
            embed,
            hidden_in,
            next_token_ids,
            s,
            mtp_cache,
            scratch,
            out_h_last,
            out_draft,
            draft_vocab_limit,
            rope_delta,
            straddle_anchor,
            mm_qsa,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn encode_step_inner(
        &self,
        nvme_ctx: Option<(&B, &mut Option<B::Buffer>, &mut Option<B::Buffer>)>,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<B::View<'_>>,
        draft_vocab_limit: Option<u32>,
        rope_delta: i32,
        straddle_anchor: (Option<u32>, [i32; 3]),
        mm_qsa: Option<MultimodalQsaView<'_, B>>,
    ) -> Result<()> {
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let a = &scratch.arena;

        let emb_v = a.view(scratch.mtp_emb)?;
        let emb_norm_v = a.view(scratch.mtp_emb_norm)?;
        let proj_emb_v = a.view(scratch.mtp_proj_emb)?;
        let hid_norm_v = a.view(scratch.mtp_hid_norm)?;
        let proj_hid_v = a.view(scratch.mtp_proj_hid)?;
        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let block_out_v = a.view(scratch.block_out)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let logits_v = a.view(scratch.logits)?;

        // 1+2. Concurrent MTP input branches (`clade:RFC-69`):
        //      Stage A: `[embed_tile || pre_fc_norm_hidden]`
        //      Stage B: `[pre_fc_norm_embedding || fc_hidden]`
        //      Stage C: `fc_embedding`
        pipes.embedding_tile(
            batch,
            next_token_ids,
            embed.w_q.view(),
            embed.scales.view(),
            embed.biases.view(),
            emb_v,
            EmbedParams {
                s,
                d,
                hc: 1,
                bits: embed.bits,
                g: embed.group_size,
            },
        )?;
        pipes.rms_norm_full(
            batch,
            hidden_in,
            self.pre_fc_norm_hidden.view(),
            hid_norm_v,
            s,
            hc * d,
            tc.rms_norm_eps,
        )?;
        batch.barrier()?;

        pipes.rms_norm_full(
            batch,
            emb_v,
            self.pre_fc_norm_embedding.view(),
            emb_norm_v,
            s,
            d,
            tc.rms_norm_eps,
        )?;
        self.fc_hidden
            .encode_matmul(pipes, batch, hid_norm_v, proj_hid_v, s * hc)?;
        batch.barrier()?;

        self.fc_embedding
            .encode_matmul(pipes, batch, emb_norm_v, proj_emb_v, s)?;
        batch.barrier()?;

        // 3. Broadcast add -> `h_stream[S, HC*D]`
        pipes.mtp_add_broadcast(batch, proj_emb_v, proj_hid_v, h_view, s, hc, d)?;
        batch.barrier()?;

        // 4. Single MTP DecoderLayer (`attn_hc` -> `QSA` -> `mlp_hc` -> `256-expert MoE`)
        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.attn_hc,
            h_view,
            h_alt_view,
            None,
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        if let Mixer::Qsa(qsa) = &self.layer.mixer {
            if mm_qsa.is_some() || rope_delta != 0 {
                encode_qsa_block_with_mrope(
                    batch,
                    pipes,
                    tc,
                    qsa,
                    mtp_cache,
                    scratch,
                    s,
                    rope_delta,
                    straddle_anchor,
                    mm_qsa,
                )?;
            } else if let Some((ctx, host_tok_idx_buf, q4_accum_buf)) = nvme_ctx {
                encode_qsa_block_nvme(
                    ctx,
                    batch,
                    pipes,
                    tc,
                    qsa,
                    mtp_cache,
                    scratch,
                    host_tok_idx_buf,
                    q4_accum_buf,
                    s,
                )?;
            } else {
                encode_qsa_block(batch, pipes, tc, qsa, mtp_cache, scratch, s)?;
            }
        }

        // Prime-only mode stops right after updating `mtp_cache` — skips 256-expert MoE + HC!
        let Some(draft_tok_out) = out_draft else {
            return Ok(());
        };

        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.mlp_hc,
            h_view,
            h_alt_view,
            Some(PendingInject::Bf16(block_out_v, inj_a_v)),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_b_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        let moe_f32 = encode_moe_block(batch, pipes, tc, &self.layer.mlp, scratch, s)?;

        // 5. Final MTP `hyper_connection_mixer` on the last position (`proj_s = 1`) -> updates
        //    `h_tail` with the deferred MLP residual AND computes `mixed_v[1, D]`!
        let moe_accum_v = a.view(scratch.moe_accum_f32)?;
        let (h_tail, h_alt_tail, pending_tail) = if s > 1 {
            let last = (s - 1) as usize;
            let inj_tail = inj_b_v.subslice(last * hc as usize * 2, hc as usize * 2)?;
            let pend = if moe_f32 {
                PendingInject::F32(
                    moe_accum_v.subslice(last * d as usize * 4, d as usize * 4)?,
                    inj_tail,
                )
            } else {
                PendingInject::Bf16(
                    block_out_v.subslice(last * d as usize * 2, d as usize * 2)?,
                    inj_tail,
                )
            };
            (
                h_view.subslice(last * (hc * d) as usize * 2, (hc * d) as usize * 2)?,
                h_alt_view.subslice(last * (hc * d) as usize * 2, (hc * d) as usize * 2)?,
                pend,
            )
        } else {
            let pend = if moe_f32 {
                PendingInject::F32(moe_accum_v, inj_b_v)
            } else {
                PendingInject::Bf16(block_out_v, inj_b_v)
            };
            (h_view, h_alt_view, pend)
        };
        let final_h_tail = encode_hc_block(
            batch,
            pipes,
            &self.final_hc,
            h_tail,
            h_alt_tail,
            Some(pending_tail),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            HcNormParams {
                s: 1,
                hc,
                d,
                eps: tc.rms_norm_eps,
            },
            lr,
        )?;
        // Concurrent: `[copy final_h_tail -> out_h_last || 3-bit shortlist draft_lm_head]`!
        if let Some(h_dst) = out_h_last {
            pipes.copy_bf16_slice(batch, final_h_tail, h_dst, 0, 0, hc * d)?;
        }

        // 6. Shortlist `draft_lm_head` + GPU argmax (emitting original IDs!)
        let c2o = self.vocab_map.as_ref().map(|m| m.compact_to_orig.view());
        let active_vocab = match (&self.draft_lm_head, c2o) {
            (LinearWeight::Raw(_), None) => draft_vocab_limit
                .map_or(self.shortlist_vocab, |limit| {
                    limit.clamp(1024, self.shortlist_vocab)
                }),
            _ => self.shortlist_vocab,
        };
        match &self.draft_lm_head {
            LinearWeight::Marlin(mw) => {
                pipes.qmm_marlin(batch, mixed_v, mw.as_view(), logits_v, 1)?;
            }
            LinearWeight::Raw(q) => {
                let shortlist_w = q.slice_rows_view(active_vocab)?;
                pipes.qmv_or_qmm(batch, mixed_v, shortlist_w, logits_v, 1)?;
            }
            LinearWeight::Mxfp(mx) => {
                pipes.mxfp_matmul(batch, mixed_v, mx.as_view(), logits_v, 1)?;
            }
        }
        batch.barrier()?;
        pipes.argmax_bf16_mapped(batch, logits_v, draft_tok_out, c2o, 1, active_vocab)?;
        batch.barrier()?;
        Ok(())
    }

    /// Encodes one pointer-table batched Lightning MTP step across `s` independent sequences:
    /// - `out_draft_toks == None`: **prime-only mode** (advances `mtp_qsa_slots` KV caches and
    ///   stops before MoE / `final_hc` / `draft_lm_head`, taking `< 0.08 ms`).
    /// - `out_draft_toks == Some(dst)`: **batched draft mode** (runs 1-layer QSA + Marlin MoE +
    ///   `final_hc` + shortlist `draft_lm_head` + GPU argmax across all `s` sequences in ONE
    ///   command list -> `~0.45 ms`!).
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_batched_step(
        &self,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_qsa_slots: B::View<'_>,
        scratch: &Scratch<B>,
        out_draft_toks: Option<B::View<'_>>,
        out_h: Option<B::View<'_>>,
    ) -> Result<()> {
        self.encode_batched_step_sampled(
            batch,
            pipes,
            tc,
            embed,
            hidden_in,
            next_token_ids,
            s,
            mtp_qsa_slots,
            scratch,
            out_draft_toks,
            out_h,
            None,
        )
    }

    /// Batched MTP step supporting both greedy (`stochastic_draft = None`) and per-slot stochastic
    /// drafting emitting sparse truncated distributions `Q_s` (`clade:RFC-129` M2).
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_batched_step_sampled(
        &self,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_qsa_slots: B::View<'_>,
        scratch: &Scratch<B>,
        out_draft_toks: Option<B::View<'_>>,
        out_h: Option<B::View<'_>>,
        stochastic_draft: Option<(B::View<'_>, B::View<'_>, u32)>,
    ) -> Result<()> {
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let a = &scratch.arena;

        let emb_v = a.view(scratch.mtp_emb)?;
        let emb_norm_v = a.view(scratch.mtp_emb_norm)?;
        let proj_emb_v = a.view(scratch.mtp_proj_emb)?;
        let hid_norm_v = a.view(scratch.mtp_hid_norm)?;
        let proj_hid_v = a.view(scratch.mtp_proj_hid)?;
        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;
        let block_out_v = a.view(scratch.block_out)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let logits_v = a.view(scratch.logits)?;

        // 1. Concurrent: [embed_tile || pre_fc_norm_hidden]
        pipes.embedding_tile(
            batch,
            next_token_ids,
            embed.w_q.view(),
            embed.scales.view(),
            embed.biases.view(),
            emb_v,
            EmbedParams {
                s,
                d,
                hc: 1,
                bits: embed.bits,
                g: embed.group_size,
            },
        )?;
        pipes.rms_norm_full(
            batch,
            hidden_in,
            self.pre_fc_norm_hidden.view(),
            hid_norm_v,
            s,
            hc * d,
            tc.rms_norm_eps,
        )?;
        batch.barrier()?;

        // 2. Concurrent: [pre_fc_norm_embedding || fc_hidden]
        pipes.rms_norm_full(
            batch,
            emb_v,
            self.pre_fc_norm_embedding.view(),
            emb_norm_v,
            s,
            d,
            tc.rms_norm_eps,
        )?;
        self.fc_hidden
            .encode_matmul(pipes, batch, hid_norm_v, proj_hid_v, s * hc)?;
        batch.barrier()?;

        self.fc_embedding
            .encode_matmul(pipes, batch, emb_norm_v, proj_emb_v, s)?;
        batch.barrier()?;

        pipes.mtp_add_broadcast(batch, proj_emb_v, proj_hid_v, h_view, s, hc, d)?;
        batch.barrier()?;

        // 3. Attention HC + Batched Pointer-Table QSA
        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.attn_hc,
            h_view,
            h_alt_view,
            None,
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }

        if let Mixer::Qsa(qsa) = &self.layer.mixer {
            qsa.in_proj
                .encode_matmul(pipes, batch, mixed_v, in_proj_v, s)?;
            batch.barrier()?;
            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_p = QsaParams {
                s,
                hq: tc.num_attention_heads,
                hk: tc.num_key_value_heads,
                d: tc.head_dim,
                in_stride: qsa.in_proj.out_dim(),
                k_off: qsa.splits[0],
                v_off: qsa.splits[1],
                rotary_dim,
                offset: 0,
                max_ctx: 0,
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.head_dim as f32).sqrt().recip(),
            };
            pipes.qsa_qk_rope_kv_batched(
                batch,
                in_proj_v,
                qsa.q_norm.view(),
                qsa.k_norm.view(),
                q_v,
                mtp_qsa_slots,
                qsa_p,
            )?;
            batch.barrier()?;

            // Prime-only mode stops right after appending K/V into `mtp_layer`!
            if out_draft_toks.is_none() {
                return Ok(());
            }

            pipes.qsa_dense_sdpa_gated_batched(
                batch,
                q_v,
                in_proj_v,
                mtp_qsa_slots,
                attn_gated_v,
                qsa_p,
            )?;
            batch.barrier()?;
            qsa.o_proj
                .encode_matmul(pipes, batch, attn_gated_v, block_out_v, s)?;
            batch.barrier()?;
        }

        let Some(draft_toks_out) = out_draft_toks else {
            return Ok(());
        };

        // 4. MLP HC + 256-expert Marlin MoE
        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.mlp_hc,
            h_view,
            h_alt_view,
            Some(PendingInject::Bf16(block_out_v, inj_a_v)),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_b_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        let moe_f32 = encode_moe_block(batch, pipes, tc, &self.layer.mlp, scratch, s)?;
        let moe_accum_v = a.view(scratch.moe_accum_f32)?;

        // 5. Final MTP HC (`s = B`) + 4-bit Marlin Shortlist `draft_lm_head` + Argmax
        let final_h = encode_hc_block(
            batch,
            pipes,
            &self.final_hc,
            h_view,
            h_alt_view,
            Some(if moe_f32 {
                PendingInject::F32(moe_accum_v, inj_b_v)
            } else {
                PendingInject::Bf16(block_out_v, inj_b_v)
            }),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            norm_p,
            lr,
        )?;
        if let Some(h_dst) = out_h {
            pipes.copy_bf16_slice(batch, final_h, h_dst, 0, 0, s * hc * d)?;
        }
        let c2o = self.vocab_map.as_ref().map(|m| m.compact_to_orig.view());
        self.draft_lm_head
            .encode_matmul(pipes, batch, mixed_v, logits_v, s)?;
        batch.barrier()?;
        if let Some((slot_descs, draft_dist_out, stage_salt)) = stochastic_draft {
            pipes.mtp_draft_sample_batched(
                batch,
                logits_v,
                slot_descs,
                c2o,
                draft_toks_out,
                draft_dist_out,
                BatchedMtpSampleParams {
                    b: s,
                    v: self.shortlist_vocab,
                    use_vocab_map: u32::from(c2o.is_some()),
                    sparse_m: MTP_SPARSE_DIST_M,
                    stage_salt,
                    mode: 0,
                },
            )?;
        } else {
            pipes.argmax_bf16_mapped(
                batch,
                logits_v,
                draft_toks_out,
                c2o,
                s,
                self.shortlist_vocab,
            )?;
        }
        batch.barrier()?;
        Ok(())
    }

    /// Packed multi-prompt MTP prefill prime (`clade:RFC-132`): runs the dense input projections
    /// (`embedding_tile`, `rms_norm`, `fc_hidden`, `fc_embedding`, `mtp_add_broadcast`, `attn_hc`,
    /// `qsa.in_proj`) ONCE across all `total_s` packed tokens instead of `B` serial `encode_step`
    /// passes (eliminating `B`-way redundant MTP weight reads AND skipping thrown-away
    /// `qsa_dense_gated` + `qsa.o_proj`!), then appends each prompt's `[off .. off + len - 1]`
    /// shifted keys/values directly into its `mtp_layer` cache.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_batched_prefill_prime(
        &self,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_packed: B::View<'_>,
        shifted_ids_packed: B::View<'_>,
        total_s: u32,
        offsets: &[usize],
        lens: &[u32],
        mtp_caches: &mut [Option<&mut LayerCache<B>>],
        scratch: &Scratch<B>,
    ) -> Result<()> {
        if total_s == 0 || !lens.iter().any(|&l| l > 1) {
            return Ok(());
        }
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let a = &scratch.arena;

        let emb_v = a.view(scratch.mtp_emb)?;
        let emb_norm_v = a.view(scratch.mtp_emb_norm)?;
        let proj_emb_v = a.view(scratch.mtp_proj_emb)?;
        let hid_norm_v = a.view(scratch.mtp_hid_norm)?;
        let proj_hid_v = a.view(scratch.mtp_proj_hid)?;
        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let inj_a_v = a.view(scratch.inject_a)?;

        // 1. Packed MTP input fusion across all `total_s` tokens (1x weight read!).
        pipes.embedding_tile(
            batch,
            shifted_ids_packed,
            embed.w_q.view(),
            embed.scales.view(),
            embed.biases.view(),
            emb_v,
            EmbedParams {
                s: total_s,
                d,
                hc: 1,
                bits: embed.bits,
                g: embed.group_size,
            },
        )?;
        pipes.rms_norm_full(
            batch,
            hidden_packed,
            self.pre_fc_norm_hidden.view(),
            hid_norm_v,
            total_s,
            hc * d,
            tc.rms_norm_eps,
        )?;
        batch.barrier()?;

        pipes.rms_norm_full(
            batch,
            emb_v,
            self.pre_fc_norm_embedding.view(),
            emb_norm_v,
            total_s,
            d,
            tc.rms_norm_eps,
        )?;
        self.fc_hidden
            .encode_matmul(pipes, batch, hid_norm_v, proj_hid_v, total_s * hc)?;
        batch.barrier()?;

        self.fc_embedding
            .encode_matmul(pipes, batch, emb_norm_v, proj_emb_v, total_s)?;
        batch.barrier()?;

        pipes.mtp_add_broadcast(batch, proj_emb_v, proj_hid_v, h_view, total_s, hc, d)?;
        batch.barrier()?;

        // 2. Packed Attention HC + QSA `in_proj` across all `total_s` tokens.
        let norm_p = HcNormParams {
            s: total_s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.attn_hc,
            h_view,
            h_alt_view,
            None,
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }

        if let Mixer::Qsa(qsa) = &self.layer.mixer {
            qsa.in_proj
                .encode_matmul(pipes, batch, mixed_v, in_proj_v, total_s)?;
            batch.barrier()?;

            let in_stride_bytes = (qsa.in_proj.out_dim() as usize) * 2;
            let q_row_bytes = (tc.num_attention_heads as usize) * (tc.head_dim as usize) * 2;
            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_scale = (tc.head_dim as f32).sqrt().recip();
            let idx_scale = (tc.indexer_head_dim as f32).sqrt().recip();
            let r_idx = tc.indexer_compress_ratio.max(1);

            // 3. Concurrent per-prompt K/V + indexer append ONLY (zero wasted SDPA or o_proj!).
            for (pi, mtp_opt) in mtp_caches.iter_mut().enumerate() {
                let len = lens[pi];
                if len <= 1 {
                    continue;
                }
                let Some(LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    pending_k,
                    block_keys,
                    max_ctx,
                    offset,
                }) = mtp_opt.as_deref_mut()
                else {
                    continue;
                };
                let off = offsets[pi];
                let prefix_len = len - 1;
                let prefix_u = prefix_len as usize;
                let new_off = *offset + prefix_len;
                let in_slice =
                    in_proj_v.subslice(off * in_stride_bytes, prefix_u * in_stride_bytes)?;
                pipes.qsa_indexer_update(
                    batch,
                    in_slice,
                    qsa.idx_k_norm.view(),
                    pending_k.view(),
                    block_keys.view(),
                    IndexerParams {
                        s: prefix_len,
                        in_stride: qsa.in_proj.out_dim(),
                        idx_off: qsa.splits[2],
                        n_heads: tc.indexer_n_heads,
                        head_dim: tc.indexer_head_dim,
                        rotary_dim,
                        r: r_idx,
                        prev_offset: *offset,
                        n_blocks: new_off / r_idx,
                        block_topk: tc.indexer_budget / r_idx,
                        eps: tc.rms_norm_eps,
                        log_theta_inv,
                        scale: idx_scale,
                    },
                )?;
                pipes.qsa_qk_rope_kv(
                    batch,
                    in_slice,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v.subslice(off * q_row_bytes, prefix_u * q_row_bytes)?,
                    k_cache.view(),
                    v_cache.view(),
                    QsaParams {
                        s: prefix_len,
                        hq: tc.num_attention_heads,
                        hk: tc.num_key_value_heads,
                        d: tc.head_dim,
                        in_stride: qsa.in_proj.out_dim(),
                        k_off: qsa.splits[0],
                        v_off: qsa.splits[1],
                        rotary_dim,
                        offset: *offset,
                        max_ctx: *max_ctx,
                        eps: tc.rms_norm_eps,
                        log_theta_inv,
                        scale: qsa_scale,
                    },
                )?;
                *offset = new_off;
            }
            batch.barrier()?;
        }
        Ok(())
    }
}

/// Zero-GPU-overhead sliding-window detector for degenerate token repetition loops (e.g. an
/// agent trapped emitting the same phrase or tool call verbatim until `max_tokens`).
///
/// Thresholds are deliberately conservative so legitimate repetitive code, markdown tables, or
/// JSON arrays never false-positive, while runaway loops halt cleanly within ~64–128 tokens
/// without disabling Lightning MTP speculative decoding.
#[derive(Debug, Default)]
pub struct DegenerateLoopDetector {
    recent: Vec<u32>,
}

impl DegenerateLoopDetector {
    const WINDOW_KEEP: usize = 512;
    const WINDOW_TRIM_AT: usize = 768;
    const MAX_PERIOD: usize = 64;

    /// Creates an empty detector.
    #[must_use]
    pub fn new() -> Self {
        Self {
            recent: Vec::with_capacity(256),
        }
    }

    /// Appends `tok` and returns `Some(period)` if the tail exhibits a degenerate repeating cycle.
    pub fn push(&mut self, tok: u32) -> Option<usize> {
        self.recent.push(tok);
        if self.recent.len() > Self::WINDOW_TRIM_AT {
            let drain_n = self.recent.len() - Self::WINDOW_KEEP;
            self.recent.drain(..drain_n);
        }
        let n = self.recent.len();
        let max_p = Self::MAX_PERIOD.min(n / 6);
        for p in 1..=max_p {
            // Fast reject on the very last element before checking full blocks.
            if self.recent[n - 1] != self.recent[n - 1 - p] {
                continue;
            }
            let (min_reps, min_total) = match p {
                1 => (64, 64),
                2..=8 => (16, 64),
                _ => (6, 128),
            };
            let need_len = (p * min_reps).max(min_total);
            if n < need_len {
                continue;
            }
            let pattern = &self.recent[n - p..n];
            let mut matched_len = p;
            while matched_len + p <= n
                && &self.recent[n - matched_len - p..n - matched_len] == pattern
            {
                matched_len += p;
                if matched_len >= need_len {
                    return Some(p);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DegenerateLoopDetector, PROMPT_LOOKUP_MIN_NGRAM, PromptLookupDrafter, matched_draft_len,
    };

    /// Deterministic uniform draws in `[0, 1)` (SplitMix64) for the sampling simulation below.
    struct Uniform(u64);

    impl Uniform {
        #[allow(clippy::cast_precision_loss)]
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
        }

        fn pick(&mut self, dist: &[f64; 3]) -> u32 {
            let u = self.next();
            if u < dist[0] {
                0
            } else if u < dist[0] + dist[1] {
                1
            } else {
                2
            }
        }
    }

    /// Toy main model: the next-token distribution depends on the previous token.
    const fn target_dist(prev: u32) -> [f64; 3] {
        match prev {
            0 => [0.5, 0.3, 0.2],
            1 => [0.1, 0.6, 0.3],
            _ => [0.25, 0.25, 0.5],
        }
    }

    #[test]
    fn test_should_require_strict_4gram_match_in_prompt_lookup_drafter() {
        assert_eq!(PROMPT_LOOKUP_MIN_NGRAM, 4);
        // Only a 3-gram suffix `[10, 11, 12]` matches earlier history -> must return `None`!
        let only_3gram = PromptLookupDrafter::new(&[10, 11, 12, 99, 100, 1, 2, 10, 11, 12]);
        assert_eq!(only_3gram.try_draft(2), None);

        // Strict 4-gram suffix `[10, 11, 12, 13]` matches -> returns most recent continuation!
        let mut with_4gram = PromptLookupDrafter::new(&[
            10, 11, 12, 13, 50, 51, 9, 10, 11, 12, 13, 60, 61, 7, 10, 11, 12,
        ]);
        with_4gram.extend(&[13]);
        assert_eq!(with_4gram.try_draft(2), Some(vec![60, 61]));
    }

    #[test]
    fn test_should_count_matching_draft_prefix() {
        // verify_ids = [last_committed, d1, d2, d3]; targets[j] follows position j.
        assert_eq!(matched_draft_len(&[9, 4, 5, 6], &[4, 5, 6, 7]), 3);
        assert_eq!(matched_draft_len(&[9, 4, 5, 6], &[4, 8, 6, 7]), 1);
        assert_eq!(matched_draft_len(&[9, 4, 5, 6], &[3, 5, 6, 7]), 0);
        assert_eq!(matched_draft_len(&[9], &[4]), 0);
        assert_eq!(matched_draft_len(&[9, -1], &[u32::MAX, 0]), 0);
    }

    #[test]
    fn test_should_keep_target_distribution_under_sample_and_match() {
        // Drafts come from a deliberately wrong, overconfident drafter (always token 0, then a
        // skewed draw), yet the emitted pair must follow p(x) * p(y | x) of the toy main model.
        let mut rng = Uniform(2026);
        let mut counts = [[0_u32; 3]; 3];
        let rounds = 400_000_u32;
        for _ in 0..rounds {
            let mut out: Vec<u32> = Vec::with_capacity(2);
            let mut last = 2_u32;
            while out.len() < 2 {
                let d1 = 0_u32;
                let d2 = rng.pick(&[0.8, 0.1, 0.1]);
                // Verify pass: the main model draws its own token after each input position.
                let t0 = rng.pick(&target_dist(last));
                let t1 = rng.pick(&target_dist(d1));
                let t2 = rng.pick(&target_dist(d2));
                let verify_ids = [
                    i32::try_from(last).unwrap_or(0),
                    0,
                    i32::try_from(d2).unwrap_or(0),
                ];
                let targets = [t0, t1, t2];
                let accepted = matched_draft_len(&verify_ids, &targets);
                for &d in &[d1, d2][..accepted] {
                    out.push(d);
                }
                out.push(targets[accepted]);
                last = targets[accepted];
            }
            counts[out[0] as usize][out[1] as usize] += 1;
        }
        let first = target_dist(2);
        for x in 0..3_u32 {
            let second = target_dist(x);
            for y in 0..3_usize {
                let expected = first[x as usize] * second[y];
                let got = f64::from(counts[x as usize][y]) / f64::from(rounds);
                assert!(
                    (got - expected).abs() < 0.004,
                    "pair ({x}, {y}): got {got:.4}, expected {expected:.4}"
                );
            }
        }
    }

    #[test]
    fn test_should_detect_single_short_and_long_degenerate_loops() {
        // 1. Single-token loop (64 identical tokens)
        let mut d1 = DegenerateLoopDetector::new();
        let mut hit = None;
        for _ in 0..70 {
            if let Some(p) = d1.push(42) {
                hit = Some(p);
                break;
            }
        }
        assert_eq!(hit, Some(1));

        // 2. Short 4-token cycle repeated 16 times (64 tokens)
        let mut d4 = DegenerateLoopDetector::new();
        let mut hit4 = None;
        for i in 0..80_u32 {
            if let Some(p) = d4.push(100 + (i % 4)) {
                hit4 = Some(p);
                break;
            }
        }
        assert_eq!(hit4, Some(4));

        // 3. Long 24-token sentence repeated 6 times (144 tokens)
        let mut d24 = DegenerateLoopDetector::new();
        let mut hit24 = None;
        for i in 0..200_u32 {
            if let Some(p) = d24.push(1000 + (i % 24)) {
                hit24 = Some(p);
                break;
            }
        }
        assert_eq!(hit24, Some(24));
    }

    #[test]
    fn test_should_not_false_positive_on_normal_or_moderately_repetitive_code() {
        let mut d = DegenerateLoopDetector::new();
        // 10 lines of identical 12-token boilerplate (120 tokens < 128 min_total) with slight
        // variation
        for line in 0..40_u32 {
            for col in 0..12_u32 {
                let tok = if col == 11 { 5000 + line } else { col + 10 };
                assert_eq!(d.push(tok), None);
            }
        }
        // Short burst of 20 spaces / newlines (< 64)
        for _ in 0..20 {
            assert_eq!(d.push(198), None);
        }
    }

    #[test]
    fn test_should_adapt_mtp_k_with_hysteresis_and_probe() {
        use super::AdaptiveMtpController;
        let mut ctrl = AdaptiveMtpController::new(None);
        // Starts at K=2 for B <= 32 (`clade:RFC-131` M3), K=1 for B > 32.
        assert_eq!(ctrl.choose_k(4, true), 2);
        assert_eq!(ctrl.choose_k(16, true), 2);
        assert_eq!(ctrl.choose_k(32, true), 2);
        assert_eq!(ctrl.choose_k(64, true), 1);

        // Low acceptance rate drops K=2 -> K=1 -> K=0 only after min hold (>= 8 steps).
        let mut c2 = AdaptiveMtpController::new(None);
        for _ in 0..7 {
            assert_eq!(c2.choose_k(4, true), 2);
            c2.observe(0, 8);
        }
        // Step 8 crosses min_hold and drops from 2 -> 1.
        c2.observe(0, 8);
        assert_eq!(c2.choose_k(4, true), 1);
        for _ in 0..8 {
            c2.observe(0, 4);
        }
        assert_eq!(c2.choose_k(4, true), 0);

        // First call above already counted as step 1 at K=0; next 30 stay 0, step 32 probes K=1.
        for _ in 0..30 {
            assert_eq!(c2.choose_k(4, true), 0);
        }
        assert_eq!(c2.choose_k(4, true), 1);
        // High acceptance on probe immediately recovers to K=1!
        c2.observe(4, 4);
        assert_eq!(c2.choose_k(4, true), 1);

        // Throughput-driven downgrade (`clade:RFC-131` M3): if K=2 measures lower sustained tok/s
        // than K=1 on a high-batch workload even at moderate acceptance, step down after min_hold.
        let mut tp = AdaptiveMtpController::new(None);
        // Seed K=1 baseline throughput (~2400 tok/s: 32 + 24 = 56 tok in 23.3 ms), which counts as
        // step 1 of the hold window. Next 6 observations keep K=2; step 8 drops K=2 -> K=1.
        tp.observe_with_cycle_ms(24, 32, 32, 1, 23.3);
        for _ in 0..6 {
            assert_eq!(tp.choose_k(32, true), 2);
            tp.observe_with_cycle_ms(32, 64, 32, 2, 32.0);
        }
        assert_eq!(tp.choose_k(32, true), 2);
        tp.observe_with_cycle_ms(32, 64, 32, 2, 32.0);
        assert_eq!(tp.choose_k(32, true), 1);

        // Cross-bucket isolation (`clade:RFC-132`): observing lower aggregate tok/s at B=4 must
        // NEVER poison B=32 into downgrading K=2 -> K=1!
        let mut cross = AdaptiveMtpController::new(None);
        for _ in 0..10 {
            cross.observe_with_cycle_ms(6, 8, 4, 2, 10.0); // ~1000 tok/s aggregate at B=4
        }
        assert_eq!(cross.choose_k(32, true), 2);
        // Switching to B=32 clears B=4's EWMA throughput bucket; one K=1 sample + high K=2 samples
        // at B=32 must stay at K=2.
        cross.observe_with_cycle_ms(22, 32, 32, 1, 22.0); // ~2454 tok/s at B=32
        for _ in 0..10 {
            cross.observe_with_cycle_ms(42, 64, 32, 2, 23.0); // ~3217 tok/s at B=32
        }
        assert_eq!(cross.choose_k(32, true), 2);

        // Explicit override always wins (capped by capability).
        let mut ov = AdaptiveMtpController::new(Some(0));
        assert_eq!(ov.choose_k(4, true), 0);
        ov.observe(8, 8);
        assert_eq!(ov.choose_k(4, true), 0);
        let mut ov3 = AdaptiveMtpController::new(Some(3));
        assert_eq!(ov3.choose_k_max(32, 3), 3);
        assert_eq!(ov3.choose_k_max(32, 2), 2);

        // Automatic mode never promotes K=2 -> K=3 (`clade:RFC-132`): K=3 is opt-in via explicit
        // `TENSA_BATCHED_MTP_K=3` override so B=8 runs cannot poison subsequent B=16/32 bursts.
        let mut c3 = AdaptiveMtpController::new(None);
        for _ in 0..16 {
            c3.observe_with_cycle_ms(52, 64, 8, 2, 12.0);
        }
        assert_eq!(c3.choose_k_max(8, 3), 2);
    }

    #[test]
    fn test_should_select_optimal_depth_via_dinkelbach_across_hardware_and_regimes() {
        use super::{AdaptiveDraftVocab, DinkelbachDepthModel};

        // 1. Non-NAX chip (e.g. M2 Max): high marginal verify cost (c0=16 ms, c1=5.5 ms/draft),
        //    moderate acceptance -> should prefer K=1 or K=2, NOT K=3!
        let mut m2 = DinkelbachDepthModel::new_enabled(3);
        for step in 0..24 {
            let k = m2.choose_k(3);
            let cycle_ms = 16.0 + 5.5 * (k as f32);
            let acc = match (k, step % 4) {
                (0, _) => 0,
                (1, 0) => 0,
                (1, _) => 1,
                (2, 0) => 0,
                (2, 1) => 1,
                (2, _) => 2,
                (_, 0) => 0,
                (_, 1) => 1,
                (_, 2) => 2,
                _ => 2,
            };
            m2.observe(k, acc.min(k), cycle_ms);
        }
        let steady_k = m2.choose_k(3);
        assert!(
            steady_k <= 2,
            "non-NAX high-slope hardware should avoid K=3, got K={steady_k} (c0={:.2}, c1={:.2}, \
             pos_acc={:?})",
            m2.c0_ms,
            m2.c1_ms,
            m2.pos_acc,
        );

        // 2. M5 Pro NAX chip: low marginal cost (c0=11.0 ms, c1=1.4 ms/draft), high-acceptance code
        //    -> should sustain K=3!
        let mut m5_code = DinkelbachDepthModel::new_enabled(3);
        for _ in 0..20 {
            let k = m5_code.choose_k(3);
            let cycle_ms = 11.0 + 1.4 * (k as f32);
            m5_code.observe(k, k, cycle_ms);
        }
        assert_eq!(m5_code.choose_k(3), 3);

        // 3. Collapsed acceptance (0% accepted) -> drops all the way to K=0.
        let mut collapse = DinkelbachDepthModel::new_enabled(3);
        for _ in 0..24 {
            let k = collapse.choose_k(3);
            let cycle_ms = 11.0 + 3.0 * (k as f32);
            collapse.observe(k, 0, cycle_ms);
        }
        assert_eq!(collapse.choose_k(3), 0);

        // 4. Adaptive BPE vocabulary tiering widens monotonically and ignores out-of-shortlist IDs.
        let mut vocab = AdaptiveDraftVocab::new_enabled();
        assert_eq!(vocab.active_vocab(151_680), 32_768);
        vocab.observe_tokens(&[100, 15_000, 248_044], 151_680);
        assert_eq!(vocab.active_vocab(151_680), 32_768);
        vocab.observe_tokens(&[40_000], 151_680);
        assert_eq!(vocab.active_vocab(151_680), 49_152);
        vocab.observe_tokens(&[120_000], 151_680);
        assert_eq!(vocab.active_vocab(151_680), 151_680);
    }
}

/// Online Dinkelbach renewal-reward depth controller for solo Lightning MTP (`clade:RES-236` P0-1).
///
/// Learns the hardware-specific `draft(k) + verify(k+1)` latency curve `L(k) = c0 + c1 * k` via
/// damped EWLS blended with per-depth empirical EMAs (with calibrated outlier spike rejection),
/// tracks per-position conditional acceptance rates `p_j = P(accept_j | accept_{<j})`, and picks
/// `argmax_{k in 0..=max_k} [ (1 + sum_{i=1..k} prod_{t<i} p_t) - R * L(k) ]` every cycle.
#[derive(Debug, Clone)]
pub struct DinkelbachDepthModel {
    enabled: bool,
    warmup_steps: u8,
    c0_ms: f32,
    c1_ms: f32,
    s_w: f32,
    s_k: f32,
    s_k2: f32,
    s_y: f32,
    s_ky: f32,
    ema_ms_by_k: [f32; 5],
    seen_by_k: [f32; 5],
    pos_acc: [f32; 4],
    ema_toks: f32,
    ema_ms: f32,
    total_obs: u32,
    steps_since_probe: u32,
}

impl DinkelbachDepthModel {
    const EWLS_DECAY: f32 = 0.92;
    const ACC_ALPHA: f32 = 0.18;
    const PROBE_INTERVAL_K0: u32 = 24;
    const PROBE_INTERVAL_UP: u32 = 16;

    /// Creates a new online depth model, honoring `TENSA_MTP_FIXED_DEPTH=1` opt-out.
    #[must_use]
    pub fn new(max_k: usize) -> Self {
        let fixed = std::env::var("TENSA_MTP_FIXED_DEPTH")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if fixed {
            Self::new_disabled(max_k)
        } else {
            Self::new_enabled(max_k)
        }
    }

    /// Creates an always-enabled model (useful for deterministic unit tests).
    #[must_use]
    pub fn new_enabled(max_k: usize) -> Self {
        let c0 = 11.0_f32;
        let c1 = 2.0_f32;
        let w = 1.5_f32;
        let k_mean = (max_k.min(3) as f32) * 0.5;
        let k_var = 1.5_f32;
        let s_k = w * k_mean;
        let s_k2 = w * (k_mean * k_mean + k_var);
        let s_y = w * (c0 + c1 * k_mean);
        let s_ky = c0 * s_k + c1 * s_k2;
        Self {
            enabled: true,
            warmup_steps: 0,
            c0_ms: c0,
            c1_ms: c1,
            s_w: w,
            s_k,
            s_k2,
            s_y,
            s_ky,
            ema_ms_by_k: [0.0; 5],
            seen_by_k: [0.0; 5],
            pos_acc: [0.75, 0.65, 0.55, 0.45],
            ema_toks: 2.2,
            ema_ms: c0 + c1 * 2.0,
            total_obs: 0,
            steps_since_probe: 0,
        }
    }

    /// Creates a pass-through disabled model that always returns `max_k`.
    #[must_use]
    pub fn new_disabled(max_k: usize) -> Self {
        let mut s = Self::new_enabled(max_k);
        s.enabled = false;
        s
    }

    /// Predicts cycle latency in milliseconds for speculative depth `k`.
    #[must_use]
    pub fn predict_cycle_ms(&self, k: usize) -> f32 {
        let lin = self.c0_ms + self.c1_ms * (k as f32);
        if k < self.ema_ms_by_k.len() && self.seen_by_k[k] > 0.0 {
            let alpha = self.seen_by_k[k] / (self.seen_by_k[k] + 1.5);
            alpha * self.ema_ms_by_k[k] + (1.0 - alpha) * lin
        } else {
            lin
        }
    }

    /// Current long-run throughput estimate in tokens/ms.
    #[must_use]
    pub fn rate_tok_per_ms(&self) -> f32 {
        (self.ema_toks / self.ema_ms.max(0.5)).clamp(0.01, 4.0)
    }

    /// Picks the Dinkelbach-optimal speculative depth `k in 0..=cap_k` for the upcoming cycle.
    pub fn choose_k(&mut self, cap_k: usize) -> usize {
        let cap = cap_k.min(4);
        if !self.enabled || cap == 0 {
            return cap;
        }
        if self.warmup_steps == 0 {
            self.warmup_steps = 1;
            return cap;
        }
        if self.warmup_steps == 1 && cap >= 2 {
            self.warmup_steps = 2;
            return cap - 1;
        }
        self.warmup_steps = 2;

        let rate = self.rate_tok_per_ms();
        let min_step = 0.25 * self.c1_ms;
        let mut best_k = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut cum = 1.0_f32;
        let mut expected = 1.0_f32;
        let mut cur_ms = 0.0_f32;

        for k in 0..=cap {
            let base = self.predict_cycle_ms(k);
            cur_ms = if k == 0 {
                base
            } else {
                base.max(cur_ms + min_step)
            };
            if k > 0 {
                cum *= self.pos_acc[k - 1].clamp(0.01, 0.99);
                expected += cum;
            }
            let val = expected - rate * cur_ms;
            if val > best_val {
                best_val = val;
                best_k = k;
            }
        }

        if best_k < cap {
            self.steps_since_probe = self.steps_since_probe.saturating_add(1);
            let interval = if best_k == 0 {
                Self::PROBE_INTERVAL_K0
            } else {
                Self::PROBE_INTERVAL_UP
            };
            if self.steps_since_probe >= interval {
                self.steps_since_probe = 0;
                return (best_k + 1).min(cap);
            }
        } else {
            self.steps_since_probe = 0;
        }
        best_k
    }

    /// Updates latency regression, per-depth EMA, and per-position conditional acceptance after a
    /// completed cycle of depth `k_used` with `accepted <= k_used` accepted drafts.
    pub fn observe(&mut self, k_used: usize, accepted: usize, cycle_ms: f32) {
        if !self.enabled || !cycle_ms.is_finite() || cycle_ms <= 0.1 || cycle_ms > 500.0 {
            return;
        }
        let k = k_used.min(4);
        let acc = accepted.min(k);
        let kf = k as f32;

        if self.total_obs == 0 {
            let est_c1 = (cycle_ms * 0.12).clamp(0.2, 12.0);
            let est_c0 = (cycle_ms - est_c1 * kf).clamp(0.5, 150.0);
            self.c0_ms = est_c0;
            self.c1_ms = est_c1;
            let w = 0.5_f32;
            self.s_w = w;
            self.s_k = w * kf;
            self.s_k2 = w * (kf * kf + 1.0);
            self.s_y = w * cycle_ms;
            self.s_ky = est_c0 * self.s_k + est_c1 * self.s_k2;
            self.ema_ms = cycle_ms;
            self.ema_toks = 1.0 + (acc as f32);
        }

        let lin = self.c0_ms + self.c1_ms * kf;
        let accept_timing = self.total_obs < 4 || cycle_ms <= (lin * 1.75).max(15.0);
        if accept_timing {
            self.total_obs = self.total_obs.saturating_add(1);
            let d = Self::EWLS_DECAY;
            self.s_w = self.s_w * d + 1.0;
            self.s_k = self.s_k * d + kf;
            self.s_k2 = self.s_k2 * d + kf * kf;
            self.s_y = self.s_y * d + cycle_ms;
            self.s_ky = self.s_ky * d + kf * cycle_ms;
            let det = self.s_w * self.s_k2 - self.s_k * self.s_k;
            if det > 0.20 {
                let c0 = (self.s_k2 * self.s_y - self.s_k * self.s_ky) / det;
                let c1 = (self.s_w * self.s_ky - self.s_k * self.s_y) / det;
                if c0.is_finite() && c1.is_finite() {
                    self.c0_ms = c0.clamp(0.5, 150.0);
                    self.c1_ms = c1.clamp(0.05, 40.0);
                }
            }
            let prev = self.seen_by_k[k];
            let w_new = prev * 0.85 + 1.0;
            self.ema_ms_by_k[k] = if prev == 0.0 {
                cycle_ms
            } else {
                (self.ema_ms_by_k[k] * prev * 0.85 + cycle_ms) / w_new
            };
            self.seen_by_k[k] = w_new.min(12.0);
            let toks = 1.0 + (acc as f32);
            self.ema_toks = 0.88 * self.ema_toks + 0.12 * toks;
            self.ema_ms = 0.88 * self.ema_ms + 0.12 * cycle_ms;
        }

        for p in self.pos_acc.iter_mut().take(acc.min(4)) {
            *p = (1.0 - Self::ACC_ALPHA) * *p + Self::ACC_ALPHA;
        }
        if acc < k && acc < 4 {
            self.pos_acc[acc] *= 1.0 - Self::ACC_ALPHA;
        }
    }
}

/// Lossless self-adapting BPE vocabulary row-prefix tier tracker for `draft_lm_head`
/// (`clade:RES-236` P1-6).
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveDraftVocab {
    enabled: bool,
    seen_max_regular: u32,
}

impl AdaptiveDraftVocab {
    const TIERS: [u32; 6] = [
        32_768,
        49_152,
        65_536,
        81_920,
        98_304,
        DRAFT_SHORTLIST_VOCAB,
    ];

    /// Creates a tracker honoring `TENSA_MTP_FULL_SHORTLIST=1` opt-out.
    #[must_use]
    pub fn new() -> Self {
        let full = std::env::var("TENSA_MTP_FULL_SHORTLIST")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self {
            enabled: !full,
            seen_max_regular: 0,
        }
    }

    /// Creates an always-enabled tracker (for tests).
    #[must_use]
    pub const fn new_enabled() -> Self {
        Self {
            enabled: true,
            seen_max_regular: 0,
        }
    }

    /// Observes a slice of prompt or verified tokens (ignoring special IDs `>= shortlist_vocab`).
    pub fn observe_tokens(&mut self, tokens: &[u32], shortlist_vocab: u32) {
        for &tok in tokens {
            if tok < shortlist_vocab && tok > self.seen_max_regular {
                self.seen_max_regular = tok;
            }
        }
    }

    /// Returns the active `draft_lm_head` row count (`<= shortlist_vocab`).
    #[must_use]
    pub fn active_vocab(&self, shortlist_vocab: u32) -> u32 {
        if !self.enabled {
            return shortlist_vocab;
        }
        for &tier in &Self::TIERS {
            if self.seen_max_regular < tier && tier <= shortlist_vocab {
                return tier;
            }
        }
        shortlist_vocab
    }
}

impl Default for AdaptiveDraftVocab {
    fn default() -> Self {
        Self::new()
    }
}

/// EWMA acceptance-rate & throughput-driven controller with hysteresis that dynamically selects
/// Batched MTP depth `K in {0, 1, 2}` (`clade:RFC-129` M2, `clade:RFC-131` M3, `clade:RFC-132`).
///
/// - Respects an explicit `TENSA_BATCHED_MTP_K` override (`0..=3`) when provided.
/// - Unlocks `K = 2` up to `B <= 32` (`S <= 96`), where MoE weight reads grow only `+9.7%` vs `S =
///   64` while delivering `+25–30%` more tokens per cycle.
/// - Enforces a minimum hold window (`>= 8` steps) and hysteresis bands (`0.55 / 0.65` for `B <=
///   8`, `0.45 / 0.58` for `B in 9..=32`, `0.25 / 0.33` for `K=1 <-> K=0`) plus same-bucket
///   sustained `tok/s` comparison so CUDA Graph caches never thrash and small-batch throughputs
///   never poison high-batch bursts.
/// - Periodically probes `K=1` every 32 steps while in `K=0` so high-entropy bursts automatically
///   recover speculative speedups once entropy drops.
#[derive(Debug, Clone)]
pub struct AdaptiveMtpController {
    override_k: Option<usize>,
    ewma_accept: f32,
    ewma_tps_k1: Option<f32>,
    ewma_tps_k2: Option<f32>,
    last_batch_bucket: usize,
    current_k: usize,
    steps_in_state: usize,
    steps_at_k0: usize,
    probing_from_k0: bool,
}

impl AdaptiveMtpController {
    const MIN_HOLD_STEPS: usize = 8;
    const K0_PROBE_INTERVAL: usize = 32;
    const EWMA_ALPHA: f32 = 0.15;
    /// Maximum batch size eligible for automatic `K = 2` (`S <= 96`).
    const MAX_AUTO_K2_BATCH: usize = 32;

    const fn batch_bucket(batch_size: usize) -> usize {
        match batch_size {
            0 => 0,
            1..=4 => 1,
            5..=8 => 2,
            9..=16 => 3,
            17..=32 => 4,
            _ => 5,
        }
    }

    /// Creates a controller with optional fixed `K` override (`0`, `1`, `2`, or `3`).
    #[must_use]
    pub const fn new(override_k: Option<usize>) -> Self {
        Self {
            override_k,
            ewma_accept: 0.70,
            ewma_tps_k1: None,
            ewma_tps_k2: None,
            last_batch_bucket: 0,
            current_k: 2,
            steps_in_state: 0,
            steps_at_k0: 0,
            probing_from_k0: false,
        }
    }

    /// Returns the current EWMA draft acceptance ratio in `[0.0, 1.0]`.
    #[must_use]
    pub const fn ewma_accept(&self) -> f32 {
        self.ewma_accept
    }

    /// Chooses speculative depth `K in {0, 1, 2}` for the upcoming step of batch size `batch_size`.
    pub fn choose_k(&mut self, batch_size: usize, can_k2: bool) -> usize {
        self.choose_k_max(batch_size, if can_k2 { 2 } else { 1 })
    }

    /// Chooses speculative depth `K in {0..=max_k}` (`max_k <= 3`, `clade:RFC-132` P3) for the
    /// upcoming step of batch size `batch_size`.
    pub fn choose_k_max(&mut self, batch_size: usize, max_k: usize) -> usize {
        let cap_k = max_k.min(3);
        if let Some(k) = self.override_k {
            return k.min(cap_k);
        }
        if self.current_k == 0 {
            self.steps_at_k0 = self.steps_at_k0.saturating_add(1);
            if self.steps_at_k0 >= Self::K0_PROBE_INTERVAL {
                self.steps_at_k0 = 0;
                self.probing_from_k0 = true;
                return 1.min(cap_k);
            }
            return 0;
        }
        if self.current_k >= 2 && batch_size > Self::MAX_AUTO_K2_BATCH {
            return 1.min(cap_k);
        }
        self.current_k.min(cap_k)
    }

    /// Updates the controller with `(accepted_drafts, total_drafted)` observed in the last step.
    pub fn observe(&mut self, accepted_drafts: usize, total_drafted: usize) {
        self.observe_inner(accepted_drafts, total_drafted, 0, self.current_k, None);
    }

    /// Updates the controller with `(accepted_drafts, total_drafted, batch_size, k_used, cycle_ms)`
    /// so high-batch workloads (`B in 9..=32`) adapt on both draft acceptance and real sustained
    /// `tok/s` within the same batch-size bucket (`clade:RFC-131` M3, `clade:RFC-132`).
    pub fn observe_with_cycle_ms(
        &mut self,
        accepted_drafts: usize,
        total_drafted: usize,
        batch_size: usize,
        k_used: usize,
        cycle_ms: f32,
    ) {
        let tps = if cycle_ms > 0.05 && batch_size > 0 {
            let emitted = batch_size.saturating_add(accepted_drafts) as f32;
            Some(emitted * 1000.0 / cycle_ms)
        } else {
            None
        };
        self.observe_inner(accepted_drafts, total_drafted, batch_size, k_used, tps);
    }

    fn observe_inner(
        &mut self,
        accepted_drafts: usize,
        total_drafted: usize,
        batch_size: usize,
        k_used: usize,
        cycle_tps: Option<f32>,
    ) {
        if self.override_k.is_some() || total_drafted == 0 {
            return;
        }
        let bucket = Self::batch_bucket(batch_size);
        if bucket != 0 && bucket != self.last_batch_bucket {
            self.last_batch_bucket = bucket;
            self.ewma_tps_k1 = None;
            self.ewma_tps_k2 = None;
        }
        if let Some(tps) = cycle_tps {
            let slot = match k_used {
                1 => Some(&mut self.ewma_tps_k1),
                2 => Some(&mut self.ewma_tps_k2),
                _ => None,
            };
            if let Some(target) = slot {
                *target = Some(match *target {
                    Some(prev) => (1.0 - Self::EWMA_ALPHA) * prev + Self::EWMA_ALPHA * tps,
                    None => tps,
                });
            }
        }
        let ratio = (accepted_drafts as f32 / total_drafted as f32).clamp(0.0, 1.0);
        if self.probing_from_k0 {
            self.probing_from_k0 = false;
            if ratio >= 0.33 {
                self.current_k = 1;
                self.ewma_accept = ratio.max(0.40);
                self.steps_in_state = 0;
                self.steps_at_k0 = 0;
            }
            return;
        }

        self.ewma_accept = (1.0 - Self::EWMA_ALPHA) * self.ewma_accept + Self::EWMA_ALPHA * ratio;
        self.steps_in_state = self.steps_in_state.saturating_add(1);
        if self.steps_in_state < Self::MIN_HOLD_STEPS {
            return;
        }

        let (k2_drop_floor, k2_rise_ceil) = if batch_size > 8 {
            (0.45_f32, 0.58_f32)
        } else {
            (0.55_f32, 0.65_f32)
        };
        let k2_slower_than_k1 = match (self.ewma_tps_k2, self.ewma_tps_k1) {
            (Some(t2), Some(t1)) => t2 < t1 * 0.95,
            _ => false,
        };

        match self.current_k {
            2 if self.ewma_accept < k2_drop_floor || k2_slower_than_k1 => {
                self.current_k = 1;
                self.steps_in_state = 0;
            }
            1 if self.ewma_accept < 0.25 => {
                self.current_k = 0;
                self.steps_in_state = 0;
                self.steps_at_k0 = 0;
            }
            1 if self.ewma_accept > k2_rise_ceil && !k2_slower_than_k1 => {
                self.current_k = 2;
                self.steps_in_state = 0;
            }
            _ => {}
        }
    }
}
