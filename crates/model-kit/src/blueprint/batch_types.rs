//! Configuration, prompt, telemetry, and longest-common-prefix KV snapshot cache types for
//! [`super::batch::BlueprintContinuousBatchEngine`].
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use half::bf16;
use tensa_core::Backend;
use tensa_ops::{MRoPePositions, MRoPeSectionSpec};

use crate::{
    error::{ModelKitError, Result},
    kv_cache::{KvCacheSnapshot, KvQuantMode},
    sampler::SamplerConfig,
};

/// Maximum concurrent sequences supported by [`super::batch::BlueprintContinuousBatchEngine<B>`].
pub const MAX_BLUEPRINT_BATCH_SEQS: usize = 32;

/// Configuration for [`super::batch::BlueprintContinuousBatchEngine<B>`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlueprintBatchConfig {
    /// Maximum number of concurrent active sequence slots (`1..=32`).
    pub max_num_seqs: usize,
    /// Maximum logical sequence length (prompt + generated) per slot.
    pub max_seq_len: usize,
    /// Runtime KV cache quantization mode (`Bf16`, `Fp8E4m3`, `Int8`, `RotQ4`).
    pub kv_mode: KvQuantMode,
    /// Maximum number of cached prompt-prefix KV snapshots (`0` disables prefix caching).
    pub prefix_cache_capacity: usize,
    /// Maximum prefill tokens processed per forward chunk.
    pub max_prefill_chunk: usize,
}

impl Default for BlueprintBatchConfig {
    fn default() -> Self {
        Self {
            max_num_seqs: 8,
            max_seq_len: 4096,
            kv_mode: KvQuantMode::Bf16,
            prefix_cache_capacity: 16,
            max_prefill_chunk: 64,
        }
    }
}

impl BlueprintBatchConfig {
    /// Sets `max_num_seqs` (`1..=32`).
    #[must_use]
    pub const fn with_max_num_seqs(mut self, max_num_seqs: usize) -> Self {
        self.max_num_seqs = max_num_seqs;
        self
    }

    /// Sets `max_seq_len`.
    #[must_use]
    pub const fn with_max_seq_len(mut self, max_seq_len: usize) -> Self {
        self.max_seq_len = max_seq_len;
        self
    }

    /// Sets `kv_mode`.
    #[must_use]
    pub const fn with_kv_mode(mut self, kv_mode: KvQuantMode) -> Self {
        self.kv_mode = kv_mode;
        self
    }

    /// Sets `prefix_cache_capacity`.
    #[must_use]
    pub const fn with_prefix_cache_capacity(mut self, capacity: usize) -> Self {
        self.prefix_cache_capacity = capacity;
        self
    }

    /// Validates all fields against supported bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on out-of-range values.
    pub fn validate(&self) -> Result<()> {
        if self.max_num_seqs == 0 || self.max_num_seqs > MAX_BLUEPRINT_BATCH_SEQS {
            return Err(ModelKitError::InvalidConfig(format!(
                "max_num_seqs {} must be in 1..={MAX_BLUEPRINT_BATCH_SEQS}",
                self.max_num_seqs
            )));
        }
        if self.max_seq_len == 0 {
            return Err(ModelKitError::InvalidConfig(
                "max_seq_len must be >= 1".to_owned(),
            ));
        }
        if self.max_prefill_chunk == 0 {
            return Err(ModelKitError::InvalidConfig(
                "max_prefill_chunk must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Prompt payload submitted to [`super::batch::BlueprintContinuousBatchEngine::submit`].
pub enum BlueprintBatchPrompt<B: Backend> {
    /// Standard text-only prompt token IDs (eligible for prefix KV cache reuse).
    Tokens(Vec<u32>),
    /// Multimodal prompt with pre-merged host BF16 embeddings and optional 3D mRoPE coordinates.
    EmbedsBf16 {
        /// Prompt token IDs (including image placeholder tokens) for repetition/history tracking.
        prompt_tokens: Vec<u32>,
        /// Pre-merged row-major `[seq_len, hidden_size]` BF16 embeddings.
        embeds_bf16: Vec<bf16>,
        /// Optional 3D mRoPE positions (`[seq_len * 3]` + `rope_delta`).
        mrope_positions: Option<MRoPePositions>,
        /// Optional 3D mRoPE section layout.
        mrope_spec: Option<MRoPeSectionSpec>,
    },
    /// Zero-host-bounce GPU-direct multimodal prompt splicing device-resident projected visual
    /// tokens `(dst_tok, src_vis, n_tok)` directly into decoder embeddings.
    VisualSpans {
        /// Prompt token IDs (including image placeholder tokens).
        prompt_tokens: Vec<u32>,
        /// Device-resident BF16 projected visual embeddings `[total_vis_tokens, hidden_size]`.
        visual_buf: Arc<B::Buffer>,
        /// Visual spans `(dst_token_start, src_visual_start, num_tokens)`.
        spans: Vec<(usize, usize, usize)>,
        /// Optional 3D mRoPE positions (`[seq_len * 3]` + `rope_delta`).
        mrope_positions: Option<MRoPePositions>,
        /// Optional 3D mRoPE section layout.
        mrope_spec: Option<MRoPeSectionSpec>,
    },
}

impl<B: Backend> fmt::Debug for BlueprintBatchPrompt<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tokens(toks) => f.debug_tuple("Tokens").field(&toks.len()).finish(),
            Self::EmbedsBf16 { prompt_tokens, .. } => f
                .debug_struct("EmbedsBf16")
                .field("seq_len", &prompt_tokens.len())
                .finish_non_exhaustive(),
            Self::VisualSpans {
                prompt_tokens,
                spans,
                ..
            } => f
                .debug_struct("VisualSpans")
                .field("seq_len", &prompt_tokens.len())
                .field("spans", spans)
                .finish_non_exhaustive(),
        }
    }
}

impl<B: Backend> BlueprintBatchPrompt<B> {
    /// Returns the prompt token IDs backing this request.
    #[must_use]
    pub fn prompt_tokens(&self) -> &[u32] {
        match self {
            Self::Tokens(t)
            | Self::EmbedsBf16 {
                prompt_tokens: t, ..
            }
            | Self::VisualSpans {
                prompt_tokens: t, ..
            } => t,
        }
    }
}

/// Request submitted to [`super::batch::BlueprintContinuousBatchEngine<B>`].
#[derive(Debug)]
pub struct BlueprintBatchRequest<B: Backend> {
    /// Text or multimodal prompt payload.
    pub prompt: BlueprintBatchPrompt<B>,
    /// Maximum number of completion tokens to generate (`>= 1`).
    pub max_new_tokens: usize,
    /// Per-request sampling configuration.
    pub sampler: SamplerConfig,
    /// Additional EOS / stop token IDs beyond `blueprint.eos_token_ids`.
    pub stop_token_ids: Vec<u32>,
}

/// Terminal completion reason for a request in [`super::batch::BlueprintContinuousBatchEngine<B>`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlueprintBatchFinishReason {
    /// Stopped on an EOS or explicit stop token ID.
    Stop,
    /// Reached `max_new_tokens` or `max_seq_len`.
    Length,
    /// Cancelled via [`super::batch::BlueprintContinuousBatchEngine::cancel`] or callback
    /// returning `false`.
    Cancelled,
}

/// Completed request summary returned from
/// [`super::batch::BlueprintContinuousBatchEngine::step_with_callback`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlueprintBatchFinished {
    /// Unique request identifier returned by
    /// [`super::batch::BlueprintContinuousBatchEngine::submit`].
    pub request_id: u64,
    /// Total prompt token count.
    pub prompt_tokens: usize,
    /// Prompt tokens served directly from the prefix KV cache without recomputation.
    pub cached_prompt_tokens: usize,
    /// All generated token IDs (including any terminal EOS token emitted before stopping).
    pub generated_tokens: Vec<u32>,
    /// Terminal completion reason.
    pub finish_reason: BlueprintBatchFinishReason,
}

/// Runtime telemetry counters for [`super::batch::BlueprintContinuousBatchEngine<B>`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlueprintBatchStats {
    /// Currently occupied active KV slots (`0` when idle or all requests finished/cancelled).
    pub active_slots: usize,
    /// Requests queued waiting for a free KV slot.
    pub waiting_requests: usize,
    /// Cached prompt-prefix snapshots currently resident in the prefix cache.
    pub prefix_cache_entries: usize,
    /// Total prefix cache hits across all admitted requests.
    pub prefix_cache_hits: u64,
    /// Total prompt tokens skipped via prefix KV cache reuse.
    pub prefix_cache_tokens_reused: u64,
    /// Total batched decode iterations executed (`B >= 1`).
    pub batched_decode_steps: u64,
    /// Peak concurrent decode batch size observed.
    pub peak_batch_size: usize,
    /// Total decode tokens produced across all requests.
    pub total_decode_tokens: u64,
}

struct PrefixEntry<B: Backend> {
    tokens: Vec<u32>,
    snapshot: KvCacheSnapshot<B>,
    last_used: u64,
}

pub(crate) struct PrefixKvCache<B: Backend> {
    capacity: usize,
    clock: u64,
    entries: Vec<PrefixEntry<B>>,
}

impl<B: Backend> PrefixKvCache<B> {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            clock: 0,
            entries: Vec::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn lookup(&mut self, prompt: &[u32]) -> Option<(&KvCacheSnapshot<B>, usize)> {
        if self.capacity == 0 || prompt.len() < 2 {
            return None;
        }
        let max_reuse = prompt.len().saturating_sub(1);
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let lcp = entry
                .tokens
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(max_reuse);
            if lcp > 0 && best.is_none_or(|(_, best_lcp)| lcp > best_lcp) {
                best = Some((idx, lcp));
            }
        }
        let (idx, lcp) = best?;
        self.clock = self.clock.saturating_add(1);
        self.entries[idx].last_used = self.clock;
        Some((&self.entries[idx].snapshot, lcp))
    }

    pub(crate) fn insert(&mut self, tokens: Vec<u32>, snapshot: KvCacheSnapshot<B>) {
        if self.capacity == 0 || tokens.is_empty() {
            return;
        }
        self.clock = self.clock.saturating_add(1);
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.tokens == tokens || tokens.starts_with(&e.tokens))
        {
            self.entries[pos] = PrefixEntry {
                tokens,
                snapshot,
                last_used: self.clock,
            };
            return;
        }
        if self.entries.len() >= self.capacity
            && let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
        {
            self.entries.swap_remove(evict_idx);
        }
        self.entries.push(PrefixEntry {
            tokens,
            snapshot,
            last_used: self.clock,
        });
    }
}
