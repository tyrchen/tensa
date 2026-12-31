//! Composable transformer block configuration (`TransformerBlockConfig`) and unified
//! autoregressive decode session (`AutoregressiveDecodeSession<B>`) combining
//! [`UnifiedKvCache<B>`], [`DecodeStepGraph<B>`], [`tensa_ops::speculative`], and
//! [`SamplerConfig`].
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tensa_ops::{
    DecodeStepGraph, DecodeStepGraphStats, NgramSpecDrafter, SpeculativeDecoderConfig,
    SpeculativeRng, SpeculativeSamplingMode, SpeculativeStats, verify_draft_tokens_full_logits,
};

use crate::{
    error::{ModelKitError, Result},
    kv_cache::{KvCacheConfig, KvCacheSnapshot, KvDType, KvLayerLayout, UnifiedKvCache},
    sampler::{SamplerConfig, SamplingRng, apply_repetition_penalty, sample_next_token},
};

/// RMSNorm placement strategy within a transformer decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormPlacement {
    /// Standard Pre-RMSNorm before attention and MLP (Llama, Qwen, Mistral).
    #[default]
    PreNorm,
    /// Classic Post-RMSNorm after residual addition.
    PostNorm,
    /// Both Pre-RMSNorm and Post-RMSNorm around attention and MLP (Gemma 2 / Gemma 4).
    PreAndPostNorm,
}

/// Feed-forward MLP activation family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MlpActivation {
    /// Gated SiLU (`silu(gate) * up`, Llama / Qwen).
    #[default]
    SwiGlu,
    /// Gated GELU (`gelu_tanh(gate) * up`, Gemma).
    GeGlu,
    /// Squared ReLU (`relu(x)^2`, Nemotron-H / Primer).
    Relu2,
}

/// Composable architectural specification for one transformer decoder layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerBlockConfig {
    /// Model hidden width `D`.
    pub hidden_size: usize,
    /// Number of query attention heads (`H_q`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`H_kv`, `1` for MQA, `< H_q` for GQA, `== H_q` for
    /// MHA).
    pub num_kv_heads: usize,
    /// Per-head dimension (`D_h`, even for RoPE).
    pub head_dim: usize,
    /// MLP intermediate hidden dimension.
    pub intermediate_size: usize,
    /// Pre-Norm, Post-Norm, or Pre+Post-Norm placement.
    pub norm_placement: NormPlacement,
    /// RMSNorm numerical stability epsilon (`> 0`).
    pub rms_norm_eps: f32,
    /// Whether per-head QK-RMSNorm is applied before RoPE (Qwen3 / Gemma 4).
    pub qk_norm: bool,
    /// Rotary Position Embedding base frequency (`theta > 0`).
    pub rope_theta: f32,
    /// Feed-forward MLP activation (`SwiGlu`, `GeGlu`, or `Relu2`).
    pub mlp_activation: MlpActivation,
    /// Attention KV cache layout (`Full` or `SlidingWindow`).
    pub attention_layout: KvLayerLayout,
}

impl TransformerBlockConfig {
    /// Validates all architectural invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid dimensions, GQA ratio, RoPE/norm
    /// constants, or sliding window size.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.num_attention_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.intermediate_size == 0
        {
            return Err(ModelKitError::InvalidConfig(
                "all transformer block dimensions must be > 0".to_owned(),
            ));
        }
        if !self.num_attention_heads.is_multiple_of(self.num_kv_heads) {
            return Err(ModelKitError::InvalidConfig(format!(
                "num_attention_heads ({}) must be a multiple of num_kv_heads ({})",
                self.num_attention_heads, self.num_kv_heads
            )));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(ModelKitError::InvalidConfig(format!(
                "head_dim ({}) must be even for RoPE",
                self.head_dim
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "rms_norm_eps must be finite and > 0, got {}",
                self.rms_norm_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "rope_theta must be finite and > 0, got {}",
                self.rope_theta
            )));
        }
        if let KvLayerLayout::SlidingWindow { window_size } = self.attention_layout
            && window_size == 0
        {
            return Err(ModelKitError::InvalidConfig(
                "sliding window_size must be > 0".to_owned(),
            ));
        }
        Ok(())
    }

    /// Number of query heads sharing each KV head (`num_attention_heads / num_kv_heads`).
    #[must_use]
    pub const fn gqa_ratio(&self) -> usize {
        match self.num_attention_heads.checked_div(self.num_kv_heads) {
            Some(ratio) => ratio,
            None => 0,
        }
    }

    /// Returns `true` when the block uses Multi-Query Attention (`num_kv_heads == 1 < H_q`).
    #[must_use]
    pub const fn is_mqa(&self) -> bool {
        self.num_kv_heads == 1 && self.num_attention_heads > 1
    }

    /// Returns `true` when the block uses Grouped-Query Attention (`1 < num_kv_heads < H_q`).
    #[must_use]
    pub const fn is_gqa(&self) -> bool {
        self.num_kv_heads > 1 && self.num_kv_heads < self.num_attention_heads
    }

    /// Total query projection output width (`num_attention_heads * head_dim`).
    #[must_use]
    pub const fn q_proj_dim(&self) -> usize {
        self.num_attention_heads.saturating_mul(self.head_dim)
    }

    /// Total key/value projection output width (`num_kv_heads * head_dim`).
    #[must_use]
    pub const fn kv_proj_dim(&self) -> usize {
        self.num_kv_heads.saturating_mul(self.head_dim)
    }

    /// Whether the MLP uses a gated dual-projection (`gate_proj` + `up_proj`).
    #[must_use]
    pub const fn has_gated_mlp(&self) -> bool {
        matches!(
            self.mlp_activation,
            MlpActivation::SwiGlu | MlpActivation::GeGlu
        )
    }

    /// Byte size of one token's K (or V) row for `dtype`.
    #[must_use]
    pub const fn kv_row_bytes(&self, dtype: KvDType) -> usize {
        self.kv_proj_dim().saturating_mul(dtype.byte_size())
    }
}

/// Outcome of one speculative decode step in [`AutoregressiveDecodeSession<B>`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeStepOutcome {
    /// Emitted token IDs (`1..=1 + drafted_tokens`).
    pub emitted_tokens: Vec<u32>,
    /// Number of proposed draft tokens accepted without rejection.
    pub accepted_drafts: usize,
    /// Number of draft tokens proposed for this step (`0` when running 1-token decode).
    pub drafted_tokens: usize,
    /// `true` when at least one draft token was rejected and the KV cache was rolled back in
    /// $O(1)$.
    pub rolled_back: bool,
}

/// Immutable prefix snapshot of an [`AutoregressiveDecodeSession<B>`] (KV cache + token history).
pub struct SessionPrefixSnapshot<B: Backend> {
    kv: KvCacheSnapshot<B>,
    history: Vec<u32>,
    generated: Vec<u32>,
}

impl<B: Backend> fmt::Debug for SessionPrefixSnapshot<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionPrefixSnapshot")
            .field("kv", &self.kv)
            .field("history_len", &self.history.len())
            .field("generated_len", &self.generated.len())
            .finish()
    }
}

impl<B: Backend> SessionPrefixSnapshot<B> {
    /// Logical sequence length captured in this prefix snapshot.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.kv.seq_len()
    }

    /// Token history captured in this snapshot.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Underlying [`KvCacheSnapshot<B>`].
    #[must_use]
    pub const fn kv_snapshot(&self) -> &KvCacheSnapshot<B> {
        &self.kv
    }
}

/// Backend-generic autoregressive decoding session combining [`UnifiedKvCache<B>`],
/// [`DecodeStepGraph<B>`], [`NgramSpecDrafter`] + lossless speculative verification, and
/// [`SamplerConfig`] + [`SamplingRng`].
pub struct AutoregressiveDecodeSession<B: Backend> {
    dev: Arc<B>,
    kv_cache: UnifiedKvCache<B>,
    step_graph: DecodeStepGraph<B>,
    drafter: NgramSpecDrafter,
    spec_rng: SpeculativeRng,
    sampler_config: SamplerConfig,
    sampler_rng: SamplingRng,
    history: Vec<u32>,
    generated: Vec<u32>,
}

impl<B: Backend> fmt::Debug for AutoregressiveDecodeSession<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoregressiveDecodeSession")
            .field("kv_cache", &self.kv_cache)
            .field("step_graph", &self.step_graph)
            .field("sampler_config", &self.sampler_config)
            .field("history_len", &self.history.len())
            .field("generated_len", &self.generated.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> AutoregressiveDecodeSession<B> {
    /// Creates a new autoregressive decode session bound to `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] if `kv_config`, `sampler_config`, or `spec_config` fails
    /// validation, or if GPU buffer allocation fails.
    pub fn new(
        dev: Arc<B>,
        kv_config: KvCacheConfig,
        sampler_config: SamplerConfig,
        spec_config: SpeculativeDecoderConfig,
    ) -> Result<Self> {
        sampler_config.validate()?;
        if spec_config.enabled {
            spec_config.validate()?;
        }
        let kv_cache = UnifiedKvCache::new(dev.as_ref(), kv_config)?;
        let step_graph = DecodeStepGraph::new(Arc::clone(&dev));
        let drafter = NgramSpecDrafter::from_config(spec_config);
        let sampler_rng = SamplingRng::new(sampler_config.seed);
        let spec_rng = SpeculativeRng::new(sampler_config.seed ^ 0xD6E8_FEB8_6659_FD93);
        Ok(Self {
            dev,
            kv_cache,
            step_graph,
            drafter,
            spec_rng,
            sampler_config,
            sampler_rng,
            history: Vec::new(),
            generated: Vec::new(),
        })
    }

    /// Borrows the underlying compute device.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        &self.dev
    }

    /// Borrows the [`UnifiedKvCache<B>`].
    #[must_use]
    pub const fn kv_cache(&self) -> &UnifiedKvCache<B> {
        &self.kv_cache
    }

    /// Mutably borrows the [`UnifiedKvCache<B>`].
    #[must_use]
    pub const fn kv_cache_mut(&mut self) -> &mut UnifiedKvCache<B> {
        &mut self.kv_cache
    }

    /// Borrows the [`DecodeStepGraph<B>`].
    #[must_use]
    pub const fn step_graph(&self) -> &DecodeStepGraph<B> {
        &self.step_graph
    }

    /// Mutably borrows the [`DecodeStepGraph<B>`].
    #[must_use]
    pub const fn step_graph_mut(&mut self) -> &mut DecodeStepGraph<B> {
        &mut self.step_graph
    }

    /// Active sampling configuration.
    #[must_use]
    pub const fn sampler_config(&self) -> SamplerConfig {
        self.sampler_config
    }

    /// Cumulative speculative decoding telemetry.
    #[must_use]
    pub const fn spec_stats(&self) -> SpeculativeStats {
        self.drafter.stats()
    }

    /// Graph capture/replay telemetry.
    #[must_use]
    pub const fn graph_stats(&self) -> DecodeStepGraphStats {
        self.step_graph.stats()
    }

    /// Full prompt + generated token history.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Tokens generated so far (excluding prompt tokens).
    #[must_use]
    pub fn generated(&self) -> &[u32] {
        &self.generated
    }

    /// Current KV cache sequence length.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.kv_cache.seq_len()
    }

    /// Resets KV cache, token history, speculative drafter, PRNGs, and captured decode graph.
    ///
    /// # Errors
    ///
    /// Propagates KV cache reset errors.
    pub fn reset(&mut self) -> Result<()> {
        self.kv_cache.clear(self.dev.as_ref())?;
        self.step_graph.invalidate();
        self.drafter.reset();
        self.sampler_rng = SamplingRng::new(self.sampler_config.seed);
        self.spec_rng = SpeculativeRng::new(self.sampler_config.seed ^ 0xD6E8_FEB8_6659_FD93);
        self.history.clear();
        self.generated.clear();
        Ok(())
    }

    /// Runs prompt prefill via `forward_prefill`, commits the prompt into [`UnifiedKvCache<B>`],
    /// and samples the first generated token ID.
    ///
    /// `forward_prefill(&mut UnifiedKvCache<B>, &[u32])` writes KV rows for `prompt_tokens` and
    /// returns the final-position FP32 vocabulary logits.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on empty prompts,
    /// [`ModelKitError::CacheCapacityExceeded`] if the prompt overflows KV capacity, or propagates
    /// forward/sampling errors.
    pub fn prefill<F>(&mut self, prompt_tokens: &[u32], mut forward_prefill: F) -> Result<u32>
    where
        F: FnMut(&mut UnifiedKvCache<B>, &[u32]) -> Result<Vec<f32>>,
    {
        if prompt_tokens.is_empty() {
            return Err(ModelKitError::InvalidInput(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        if prompt_tokens.len() > self.kv_cache.max_seq_len() {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: prompt_tokens.len(),
                capacity: self.kv_cache.max_seq_len(),
            });
        }
        self.reset()?;
        let prompt_len_u32 = u32::try_from(prompt_tokens.len()).map_err(|_| {
            ModelKitError::InvalidInput("prompt length exceeds u32::MAX".to_owned())
        })?;
        self.kv_cache
            .prepare_step_pos(self.dev.as_ref(), 0, prompt_len_u32)?;
        let mut logits = forward_prefill(&mut self.kv_cache, prompt_tokens)?;
        self.kv_cache.advance(self.dev.as_ref(), prompt_tokens)?;
        self.history.extend_from_slice(prompt_tokens);

        let first_tok = sample_next_token(
            &mut logits,
            &self.history,
            &self.sampler_config,
            &mut self.sampler_rng,
        )?;
        self.generated.push(first_tok);
        self.history.push(first_tok);
        Ok(first_tok)
    }

    /// Executes one 1-token autoregressive decode step through [`DecodeStepGraph<B>`], updating
    /// the fixed-address [`DevicePosTable`](tensa_ops::DevicePosTable) before step execution and
    /// sampling the next token ID.
    ///
    /// `forward_step(&mut UnifiedKvCache<B>, token_id)` computes the single-token forward pass for
    /// `token_id` at `kv_cache.seq_len()` and writes vocabulary logits into `logits_out`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if called before [`Self::prefill`],
    /// [`ModelKitError::CacheCapacityExceeded`] if cache is full, or propagates forward/sampling
    /// errors.
    pub fn decode_step<F>(&mut self, graph_key: u64, mut forward_step: F) -> Result<u32>
    where
        F: FnMut(&mut UnifiedKvCache<B>, u32, &mut Vec<f32>) -> Result<()>,
    {
        let input_tok = *self.history.last().ok_or_else(|| {
            ModelKitError::InvalidInput("decode_step called before prefill".to_owned())
        })?;
        let pos = self.kv_cache.seq_len();
        if pos >= self.kv_cache.max_seq_len() {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: pos.saturating_add(1),
                capacity: self.kv_cache.max_seq_len(),
            });
        }
        let pos_u32 = u32::try_from(pos)
            .map_err(|_| ModelKitError::InvalidInput("seq_len exceeds u32::MAX".to_owned()))?;
        self.kv_cache
            .prepare_step_pos(self.dev.as_ref(), pos_u32, pos_u32.saturating_add(1))?;

        let mut logits = Vec::new();
        let kv_ref = &mut self.kv_cache;
        self.step_graph
            .run_or_capture_sync(graph_key, || forward_step(kv_ref, input_tok, &mut logits))?;
        self.kv_cache.advance(self.dev.as_ref(), &[input_tok])?;

        let next_tok = sample_next_token(
            &mut logits,
            &self.history,
            &self.sampler_config,
            &mut self.sampler_rng,
        )?;
        self.generated.push(next_tok);
        self.history.push(next_tok);
        Ok(next_tok)
    }

    /// Executes one speculative draft-and-verify step using [`NgramSpecDrafter`] +
    /// [`verify_draft_tokens_full_logits`] with automatic $O(1)$ KV cache rollback on rejection.
    ///
    /// `forward_verify(&mut UnifiedKvCache<B>, verify_tokens)` evaluates the batch
    /// `[cur_tok, d_0, ..., d_{K-1}]` at `base_seq_len..base_seq_len + K + 1`, returning flattened
    /// `(K + 1) * vocab_size` FP32 logits.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on invalid state, capacity overflow, non-finite logits, or
    /// rollback error.
    pub fn speculative_step<F>(
        &mut self,
        max_new_tokens: usize,
        vocab_size: usize,
        mut forward_verify: F,
    ) -> Result<DecodeStepOutcome>
    where
        F: FnMut(&mut UnifiedKvCache<B>, &[u32]) -> Result<Vec<f32>>,
    {
        if max_new_tokens == 0 || vocab_size == 0 {
            return Err(ModelKitError::InvalidInput(
                "max_new_tokens and vocab_size must be > 0".to_owned(),
            ));
        }
        let cur_tok = *self.history.last().ok_or_else(|| {
            ModelKitError::InvalidInput("speculative_step called before prefill".to_owned())
        })?;
        let base_seq_len = self.kv_cache.seq_len();
        let remaining_cap = self.kv_cache.max_seq_len().saturating_sub(base_seq_len);
        if remaining_cap == 0 {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: base_seq_len.saturating_add(1),
                capacity: self.kv_cache.max_seq_len(),
            });
        }

        // Disable multi-token speculation if any sliding-window layer would wrap during the verify
        // batch (preserving exact O(1) rollback soundness).
        let can_rollback_drafts =
            self.kv_cache
                .config()
                .layer_layouts
                .iter()
                .all(|layout| match *layout {
                    KvLayerLayout::Full => true,
                    KvLayerLayout::SlidingWindow { window_size } => {
                        let ring_cap = window_size.min(self.kv_cache.max_seq_len());
                        base_seq_len
                            .saturating_add(1)
                            .saturating_add(self.drafter.config().max_draft_tokens)
                            <= ring_cap
                    }
                });

        let draft_limit = if can_rollback_drafts {
            max_new_tokens
                .saturating_sub(1)
                .min(remaining_cap.saturating_sub(1))
        } else {
            0
        };
        let drafts = self.drafter.propose(&self.history, draft_limit);
        let drafted_len = drafts.len();

        let mut verify_tokens = Vec::with_capacity(1 + drafted_len);
        verify_tokens.push(cur_tok);
        verify_tokens.extend_from_slice(&drafts);

        let start_u32 = u32::try_from(base_seq_len)
            .map_err(|_| ModelKitError::InvalidInput("seq_len exceeds u32::MAX".to_owned()))?;
        let end_u32 = u32::try_from(base_seq_len.saturating_add(verify_tokens.len()))
            .map_err(|_| ModelKitError::InvalidInput("verify end exceeds u32::MAX".to_owned()))?;
        self.kv_cache
            .prepare_step_pos(self.dev.as_ref(), start_u32, end_u32)?;

        let mut logits_rows = forward_verify(&mut self.kv_cache, &verify_tokens)?;
        self.kv_cache.advance(self.dev.as_ref(), &verify_tokens)?;

        // Apply repetition penalty row-by-row when active.
        if (self.sampler_config.repetition_penalty - 1.0).abs() > 1e-6 {
            let mut rolling_hist = self.history.clone();
            for row_idx in 0..verify_tokens.len() {
                if row_idx > 0 {
                    rolling_hist.push(drafts[row_idx - 1]);
                }
                let start = row_idx.saturating_mul(vocab_size);
                let end = start.saturating_add(vocab_size);
                if let Some(row) = logits_rows.get_mut(start..end) {
                    apply_repetition_penalty(
                        row,
                        &rolling_hist,
                        self.sampler_config.repetition_penalty,
                    );
                }
            }
        }

        let mode = SpeculativeSamplingMode::from_sampling(
            self.sampler_config.temperature,
            self.sampler_config.top_p,
            self.sampler_config.top_k,
        );
        let outcome = verify_draft_tokens_full_logits(
            &drafts,
            &logits_rows,
            vocab_size,
            mode,
            &mut self.spec_rng,
        )?;
        if drafted_len > 0 {
            self.drafter
                .record_outcome(drafted_len, outcome.accepted_drafts);
        }

        let rolled_back = outcome.needs_rollback(drafted_len);
        if rolled_back {
            let target_len = base_seq_len.saturating_add(outcome.committed_input_len());
            self.kv_cache.truncate(self.dev.as_ref(), target_len)?;
        }

        self.generated.extend_from_slice(&outcome.emitted_tokens);
        self.history.extend_from_slice(&outcome.emitted_tokens);

        Ok(DecodeStepOutcome {
            emitted_tokens: outcome.emitted_tokens,
            accepted_drafts: outcome.accepted_drafts,
            drafted_tokens: drafted_len,
            rolled_back,
        })
    }

    /// Captures an isolated prefix snapshot of both KV cache and token history.
    ///
    /// # Errors
    ///
    /// Propagates [`UnifiedKvCache::snapshot`] errors.
    pub fn snapshot_prefix(&self) -> Result<SessionPrefixSnapshot<B>> {
        let kv = self.kv_cache.snapshot(self.dev.as_ref())?;
        Ok(SessionPrefixSnapshot {
            kv,
            history: self.history.clone(),
            generated: self.generated.clone(),
        })
    }

    /// Restores both KV cache and token history from `snap` and invalidates any stale decode graph.
    ///
    /// # Errors
    ///
    /// Propagates [`UnifiedKvCache::restore`] errors.
    pub fn restore_prefix(&mut self, snap: &SessionPrefixSnapshot<B>) -> Result<()> {
        self.kv_cache.restore(self.dev.as_ref(), &snap.kv)?;
        self.step_graph.invalidate();
        self.drafter.reset();
        self.history.clear();
        self.history.extend_from_slice(&snap.history);
        self.generated.clear();
        self.generated.extend_from_slice(&snap.generated);
        Ok(())
    }
}
