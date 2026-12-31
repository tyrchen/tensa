//! Backend-generic hybrid decoder scaffolding (`HybridDecoderConfig`, `HybridModelRunner<B>`,
//! `HybridDecoderSession<B>`, `HybridDecoderEngine<B, R>`) unifying [`UnifiedStateCache<B>`]
//! with [`SamplerConfig`] / [`SamplingRng`], stop-token handling, and prefix snapshot/restore
//! (`clade:RFC-176`, `clade:DES-603`).
//!
//! Eliminates decode-loop boilerplate for hybrid models combining arbitrary sequences of
//! full attention, sliding-window attention, MLA, recurrent SSM/GDN, block-sparse attention,
//! and optional sparse MoE FFN layers.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tensa_ops::SharedInferOps;

use crate::{
    error::{ModelKitError, Result},
    kv_cache::KvDType,
    sampler::{SamplerConfig, SamplingRng, sample_next_token},
    state_cache::{StateCacheConfig, StateCacheSnapshot, StateLayerLayout, UnifiedStateCache},
};

/// Optional sparse Mixture-of-Experts FFN metadata attached to a [`HybridLayerKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MoeLayerMetadata {
    /// Total routed experts (`>= 1`).
    pub num_experts: usize,
    /// Active experts routed per token (`1..=num_experts`).
    pub top_k: usize,
    /// Always-active shared experts (`0` if none).
    pub num_shared_experts: usize,
    /// Per-expert FFN intermediate width (`>= 1`).
    pub expert_intermediate_size: usize,
}

impl MoeLayerMetadata {
    /// Validates MoE routing and dimension invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid expert counts or widths.
    pub fn validate(self, layer_idx: usize) -> Result<()> {
        if self.num_experts == 0
            || self.top_k == 0
            || self.top_k > self.num_experts
            || self.expert_intermediate_size == 0
        {
            return Err(ModelKitError::InvalidConfig(format!(
                "layer {layer_idx} invalid MoeLayerMetadata: num_experts={}, top_k={}, \
                 expert_intermediate_size={}",
                self.num_experts, self.top_k, self.expert_intermediate_size
            )));
        }
        Ok(())
    }
}

/// Architectural kind of one hybrid decoder layer, mirroring [`StateLayerLayout`] plus optional
/// sparse MoE metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HybridLayerKind {
    /// Standard full causal GQA/MHA layer.
    FullKv {
        /// Number of KV heads.
        num_kv_heads: usize,
        /// Per-head dimension.
        head_dim: usize,
        /// Optional MoE FFN metadata.
        moe: Option<MoeLayerMetadata>,
    },
    /// Sliding-window ring-buffered attention layer.
    SlidingWindowKv {
        /// Number of KV heads.
        num_kv_heads: usize,
        /// Per-head dimension.
        head_dim: usize,
        /// Sliding window size (`>= 1`).
        window_size: usize,
        /// Optional MoE FFN metadata.
        moe: Option<MoeLayerMetadata>,
    },
    /// Compressed Multi-Head Latent Attention (MLA) layer.
    LatentMlaKv {
        /// Compressed KV latent width.
        kv_lora_rank: usize,
        /// Shared RoPE key width.
        rope_dim: usize,
        /// Optional MoE FFN metadata.
        moe: Option<MoeLayerMetadata>,
    },
    /// Recurrent state-space / linear-attention layer (Mamba-2, Gated DeltaNet, KDA).
    RecurrentSsm {
        /// Short causal depthwise conv channels.
        conv_channels: usize,
        /// Short causal depthwise conv kernel width.
        conv_kernel: usize,
        /// Number of recurrent state heads.
        state_heads: usize,
        /// Per-head key/state dimension.
        state_dim: usize,
        /// Per-head value dimension.
        value_dim: usize,
        /// Optional MoE FFN metadata.
        moe: Option<MoeLayerMetadata>,
    },
    /// Block-sparse attention layer (QSA / NSA / DSA) with compressed block keys.
    BlockSparseKv {
        /// Number of KV heads.
        num_kv_heads: usize,
        /// Per-head dimension.
        head_dim: usize,
        /// Tokens pooled per block key (`>= 1`).
        block_size: usize,
        /// Selected blocks per query (`>= 1`).
        top_k_blocks: usize,
        /// Optional MoE FFN metadata.
        moe: Option<MoeLayerMetadata>,
    },
}

impl HybridLayerKind {
    /// Converts this decoder layer spec into its corresponding [`StateLayerLayout`].
    #[must_use]
    pub const fn to_state_layout(self) -> StateLayerLayout {
        match self {
            Self::FullKv {
                num_kv_heads,
                head_dim,
                ..
            } => StateLayerLayout::FullKv {
                num_kv_heads,
                head_dim,
            },
            Self::SlidingWindowKv {
                num_kv_heads,
                head_dim,
                window_size,
                ..
            } => StateLayerLayout::SlidingWindowKv {
                num_kv_heads,
                head_dim,
                window_size,
            },
            Self::LatentMlaKv {
                kv_lora_rank,
                rope_dim,
                ..
            } => StateLayerLayout::LatentMlaKv {
                kv_lora_rank,
                rope_dim,
            },
            Self::RecurrentSsm {
                conv_channels,
                conv_kernel,
                state_heads,
                state_dim,
                value_dim,
                ..
            } => StateLayerLayout::RecurrentSsm {
                conv_channels,
                conv_kernel,
                state_heads,
                state_dim,
                value_dim,
            },
            Self::BlockSparseKv {
                num_kv_heads,
                head_dim,
                block_size,
                ..
            } => StateLayerLayout::BlockSparseKv {
                num_kv_heads,
                head_dim,
                block_size,
            },
        }
    }

    /// Returns the optional sparse MoE metadata for this layer.
    #[must_use]
    pub const fn moe(self) -> Option<MoeLayerMetadata> {
        match self {
            Self::FullKv { moe, .. }
            | Self::SlidingWindowKv { moe, .. }
            | Self::LatentMlaKv { moe, .. }
            | Self::RecurrentSsm { moe, .. }
            | Self::BlockSparseKv { moe, .. } => moe,
        }
    }

    /// Validates both the state layout and any optional MoE / sparse block parameters.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid layer parameters.
    pub fn validate(self, layer_idx: usize) -> Result<()> {
        self.to_state_layout().validate(layer_idx)?;
        if let Self::BlockSparseKv { top_k_blocks, .. } = self
            && top_k_blocks == 0
        {
            return Err(ModelKitError::InvalidConfig(format!(
                "layer {layer_idx} BlockSparseKv top_k_blocks must be > 0"
            )));
        }
        if let Some(moe) = self.moe() {
            moe.validate(layer_idx)?;
        }
        Ok(())
    }
}

/// Architectural and runtime configuration for [`HybridDecoderSession<B>`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridDecoderConfig {
    /// Ordered per-layer specifications.
    pub layers: Vec<HybridLayerKind>,
    /// Model vocabulary size (expected length of returned logits).
    pub vocab_size: usize,
    /// Maximum logical sequence length supported.
    pub max_seq_len: usize,
    /// Storage dtype for KV / MLA / BlockSparse state tensors.
    pub kv_dtype: KvDType,
    /// Storage dtype for recurrent SSM conv and state tensors.
    pub recurrent_state_dtype: KvDType,
    /// Token IDs that terminate autoregressive generation when emitted.
    pub stop_tokens: Vec<u32>,
}

impl HybridDecoderConfig {
    /// Constructs a hybrid decoder configuration with default BF16 KV and FP32 recurrent state.
    #[must_use]
    pub fn new(layers: Vec<HybridLayerKind>, vocab_size: usize, max_seq_len: usize) -> Self {
        Self {
            layers,
            vocab_size,
            max_seq_len,
            kv_dtype: KvDType::Bf16,
            recurrent_state_dtype: KvDType::F32,
            stop_tokens: Vec::new(),
        }
    }

    /// Sets EOS / stop token IDs that end generation.
    #[must_use]
    pub fn with_stop_tokens(mut self, stop_tokens: Vec<u32>) -> Self {
        self.stop_tokens = stop_tokens;
        self
    }

    /// Sets KV / MLA / BlockSparse tensor storage dtype.
    #[must_use]
    pub const fn with_kv_dtype(mut self, dtype: KvDType) -> Self {
        self.kv_dtype = dtype;
        self
    }

    /// Sets recurrent SSM state tensor storage dtype.
    #[must_use]
    pub const fn with_recurrent_state_dtype(mut self, dtype: KvDType) -> Self {
        self.recurrent_state_dtype = dtype;
        self
    }

    /// Converts this decoder configuration into its matching [`StateCacheConfig`].
    #[must_use]
    pub fn to_state_cache_config(&self) -> StateCacheConfig {
        StateCacheConfig {
            layer_layouts: self.layers.iter().map(|l| l.to_state_layout()).collect(),
            max_seq_len: self.max_seq_len,
            kv_dtype: self.kv_dtype,
            recurrent_state_dtype: self.recurrent_state_dtype,
        }
    }

    /// Returns `true` if `token_id` is listed in `stop_tokens`.
    #[must_use]
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        self.stop_tokens.contains(&token_id)
    }

    /// Returns `true` if any layer has sparse MoE metadata.
    #[must_use]
    pub fn has_moe_layers(&self) -> bool {
        self.layers.iter().any(|l| l.moe().is_some())
    }

    /// Returns `true` if any layer is recurrent.
    #[must_use]
    pub fn has_recurrent_layers(&self) -> bool {
        self.layers
            .iter()
            .any(|l| l.to_state_layout().is_recurrent())
    }

    /// Validates all decoder and state cache invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid dimensions, MoE bounds, or overflow.
    pub fn validate(&self) -> Result<()> {
        if self.layers.is_empty() {
            return Err(ModelKitError::InvalidConfig(
                "HybridDecoderConfig layers must not be empty".to_owned(),
            ));
        }
        if self.vocab_size == 0 {
            return Err(ModelKitError::InvalidConfig(
                "HybridDecoderConfig vocab_size must be > 0".to_owned(),
            ));
        }
        for (idx, &layer) in self.layers.iter().enumerate() {
            layer.validate(idx)?;
        }
        self.to_state_cache_config().validate()
    }
}

/// Model-execution contract consumed by [`HybridDecoderSession<B>`].
///
/// Implementations write updated per-layer state into `cache` at `cache.seq_len()..` for
/// `token_ids` and return final-position FP32 vocabulary logits of length `vocab_size`.
/// [`HybridDecoderSession`] advances `cache.seq_len()` after `forward_logits` returns, so
/// implementations must not call `cache.advance(...)` themselves.
pub trait HybridModelRunner<B: Backend> {
    /// Evaluates `token_ids` against `cache` and returns final-position FP32 logits.
    ///
    /// # Errors
    ///
    /// Propagates model execution or backend errors.
    fn forward_logits(
        &mut self,
        token_ids: &[u32],
        cache: &mut UnifiedStateCache<B>,
    ) -> Result<Vec<f32>>;
}

/// Closure adapter implementing [`HybridModelRunner<B>`] for ergonomic testing and thin wrappers.
pub struct HybridStepFn<F>(F);

impl<F> HybridStepFn<F> {
    /// Wraps a step closure as a [`HybridModelRunner`].
    #[must_use]
    pub const fn new(f: F) -> Self {
        Self(f)
    }
}

impl<F> fmt::Debug for HybridStepFn<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HybridStepFn").finish_non_exhaustive()
    }
}

impl<B, F> HybridModelRunner<B> for HybridStepFn<F>
where
    B: Backend,
    F: FnMut(&[u32], &mut UnifiedStateCache<B>) -> Result<Vec<f32>>,
{
    fn forward_logits(
        &mut self,
        token_ids: &[u32],
        cache: &mut UnifiedStateCache<B>,
    ) -> Result<Vec<f32>> {
        (self.0)(token_ids, cache)
    }
}

/// Result of a single prefill or decode step in [`HybridDecoderSession<B>`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridDecodeStep {
    /// Sampled token ID.
    pub token_id: u32,
    /// `true` if `token_id` matched a configured stop token.
    pub is_stop: bool,
    /// Committed logical sequence length in [`UnifiedStateCache<B>`] after processing input
    /// tokens.
    pub seq_len: usize,
}

/// Outcome of an end-to-end generation loop in [`HybridDecoderSession<B>`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridGenerateOutcome {
    /// Generated token IDs (excluding prompt tokens; includes stop token if emitted unless caller
    /// strips it).
    pub generated_tokens: Vec<u32>,
    /// `true` if generation terminated because a configured stop token was sampled.
    pub stopped_by_eos: bool,
    /// The matching stop token ID when `stopped_by_eos` is `true`.
    pub stop_token: Option<u32>,
    /// Final logical sequence length committed in [`UnifiedStateCache<B>`].
    pub final_seq_len: usize,
}

/// Immutable prefix snapshot of a [`HybridDecoderSession<B>`] (heterogeneous state cache + token
/// history + deterministic sampler RNG state).
pub struct HybridPrefixSnapshot<B: Backend> {
    state: StateCacheSnapshot<B>,
    history: Vec<u32>,
    generated: Vec<u32>,
    stopped: bool,
    sampler_rng_state: u64,
}

impl<B: Backend> fmt::Debug for HybridPrefixSnapshot<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HybridPrefixSnapshot")
            .field("state", &self.state)
            .field("history_len", &self.history.len())
            .field("generated_len", &self.generated.len())
            .field("stopped", &self.stopped)
            .finish()
    }
}

impl<B: Backend> HybridPrefixSnapshot<B> {
    /// Logical sequence length captured in this snapshot.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.state.seq_len()
    }

    /// Full prompt + generated token history captured in this snapshot.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Underlying heterogeneous [`StateCacheSnapshot<B>`].
    #[must_use]
    pub const fn state_snapshot(&self) -> &StateCacheSnapshot<B> {
        &self.state
    }
}

/// Backend-generic hybrid autoregressive decode session combining [`UnifiedStateCache<B>`],
/// [`SamplerConfig`] / [`SamplingRng`], stop-token handling, and full-layer prefix
/// snapshot/restore.
pub struct HybridDecoderSession<B: Backend> {
    dev: Arc<B>,
    config: HybridDecoderConfig,
    state_cache: UnifiedStateCache<B>,
    sampler_config: SamplerConfig,
    sampler_rng: SamplingRng,
    history: Vec<u32>,
    generated: Vec<u32>,
    stopped: bool,
}

impl<B: Backend> fmt::Debug for HybridDecoderSession<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HybridDecoderSession")
            .field("state_cache", &self.state_cache)
            .field("sampler_config", &self.sampler_config)
            .field("history_len", &self.history.len())
            .field("generated_len", &self.generated.len())
            .field("stopped", &self.stopped)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> HybridDecoderSession<B> {
    /// Creates a new [`HybridDecoderSession<B>`] bound to `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] if `config` or `sampler_config` fails validation, or if device
    /// state allocation fails.
    pub fn new(
        dev: Arc<B>,
        config: HybridDecoderConfig,
        sampler_config: SamplerConfig,
    ) -> Result<Self> {
        config.validate()?;
        sampler_config.validate()?;
        let state_cache = UnifiedStateCache::new(dev.as_ref(), config.to_state_cache_config())?;
        let sampler_rng = SamplingRng::new(sampler_config.seed);
        Ok(Self {
            dev,
            config,
            state_cache,
            sampler_config,
            sampler_rng,
            history: Vec::new(),
            generated: Vec::new(),
            stopped: false,
        })
    }

    /// Underlying compute device.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        &self.dev
    }

    /// Decoder structural configuration.
    #[must_use]
    pub const fn config(&self) -> &HybridDecoderConfig {
        &self.config
    }

    /// Shared reference to the heterogeneous [`UnifiedStateCache<B>`].
    #[must_use]
    pub const fn state_cache(&self) -> &UnifiedStateCache<B> {
        &self.state_cache
    }

    /// Mutable reference to the heterogeneous [`UnifiedStateCache<B>`].
    #[must_use]
    pub const fn state_cache_mut(&mut self) -> &mut UnifiedStateCache<B> {
        &mut self.state_cache
    }

    /// Active sampling configuration.
    #[must_use]
    pub const fn sampler_config(&self) -> SamplerConfig {
        self.sampler_config
    }

    /// Full prompt + generated token history.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Generated tokens (excluding prompt tokens).
    #[must_use]
    pub fn generated(&self) -> &[u32] {
        &self.generated
    }

    /// Current committed sequence length in [`UnifiedStateCache<B>`].
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.state_cache.seq_len()
    }

    /// Returns `true` if a configured stop token was already emitted.
    #[must_use]
    pub const fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Resets state cache (zeroing all recurrent SSM buffers), token history, stop flag, and RNG.
    ///
    /// # Errors
    ///
    /// Propagates state cache reset errors.
    pub fn reset(&mut self) -> Result<()> {
        self.state_cache.reset(self.dev.as_ref())?;
        self.sampler_rng = SamplingRng::new(self.sampler_config.seed);
        self.history.clear();
        self.generated.clear();
        self.stopped = false;
        Ok(())
    }

    /// Runs prompt prefill via `runner`, advances [`UnifiedStateCache<B>`], and samples the first
    /// generated token.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on empty prompts or mismatched logit length,
    /// [`ModelKitError::CacheCapacityExceeded`] if prompt exceeds `max_seq_len`, or propagates
    /// runner/sampling errors.
    pub fn prefill<R: HybridModelRunner<B>>(
        &mut self,
        prompt_tokens: &[u32],
        runner: &mut R,
    ) -> Result<HybridDecodeStep> {
        if prompt_tokens.is_empty() {
            return Err(ModelKitError::InvalidInput(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        if prompt_tokens.len() > self.config.max_seq_len {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: prompt_tokens.len(),
                capacity: self.config.max_seq_len,
            });
        }
        self.reset()?;
        let mut logits = runner.forward_logits(prompt_tokens, &mut self.state_cache)?;
        self.validate_logits_len(&logits)?;
        let seq_len = self.state_cache.advance(prompt_tokens.len())?;
        self.history.extend_from_slice(prompt_tokens);

        let token_id = sample_next_token(
            &mut logits,
            &self.history,
            &self.sampler_config,
            &mut self.sampler_rng,
        )?;
        let is_stop = self.config.is_stop_token(token_id);
        self.stopped = is_stop;
        self.generated.push(token_id);
        self.history.push(token_id);
        Ok(HybridDecodeStep {
            token_id,
            is_stop,
            seq_len,
        })
    }

    /// Executes one single-token autoregressive decode step feeding the previously sampled token
    /// into `runner`, advancing [`UnifiedStateCache<B>`], and sampling the next token.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if called before [`Self::prefill`], if generation
    /// already hit a stop token, or if logit length mismatches; returns
    /// [`ModelKitError::CacheCapacityExceeded`] when `seq_len == max_seq_len`.
    pub fn decode_step<R: HybridModelRunner<B>>(
        &mut self,
        runner: &mut R,
    ) -> Result<HybridDecodeStep> {
        if self.stopped {
            return Err(ModelKitError::InvalidInput(
                "decode_step called after stop token was emitted".to_owned(),
            ));
        }
        let input_tok = *self.history.last().ok_or_else(|| {
            ModelKitError::InvalidInput("decode_step called before prefill".to_owned())
        })?;
        if self.state_cache.seq_len() >= self.config.max_seq_len {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: self.state_cache.seq_len().saturating_add(1),
                capacity: self.config.max_seq_len,
            });
        }
        let mut logits = runner.forward_logits(&[input_tok], &mut self.state_cache)?;
        self.validate_logits_len(&logits)?;
        let seq_len = self.state_cache.advance(1)?;

        let token_id = sample_next_token(
            &mut logits,
            &self.history,
            &self.sampler_config,
            &mut self.sampler_rng,
        )?;
        let is_stop = self.config.is_stop_token(token_id);
        self.stopped = is_stop;
        self.generated.push(token_id);
        self.history.push(token_id);
        Ok(HybridDecodeStep {
            token_id,
            is_stop,
            seq_len,
        })
    }

    /// Runs `prefill` followed by up to `max_new_tokens - 1` `decode_step` calls, stopping early
    /// on any configured stop token or when `max_seq_len` is reached.
    ///
    /// # Errors
    ///
    /// Propagates prefill, decode, or validation errors.
    pub fn generate<R: HybridModelRunner<B>>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        runner: &mut R,
    ) -> Result<HybridGenerateOutcome> {
        if max_new_tokens == 0 {
            return Err(ModelKitError::InvalidInput(
                "max_new_tokens must be > 0".to_owned(),
            ));
        }
        let first = self.prefill(prompt_tokens, runner)?;
        if first.is_stop {
            return Ok(HybridGenerateOutcome {
                generated_tokens: self.generated.clone(),
                stopped_by_eos: true,
                stop_token: Some(first.token_id),
                final_seq_len: self.state_cache.seq_len(),
            });
        }
        self.continue_generate(max_new_tokens - 1, runner)
    }

    /// Continues generating up to `max_additional_tokens` from the current session state (e.g.
    /// after [`Self::restore_prefix`]).
    ///
    /// # Errors
    ///
    /// Propagates decode errors.
    pub fn continue_generate<R: HybridModelRunner<B>>(
        &mut self,
        max_additional_tokens: usize,
        runner: &mut R,
    ) -> Result<HybridGenerateOutcome> {
        let mut stop_token = None;
        for _ in 0..max_additional_tokens {
            if self.stopped || self.state_cache.seq_len() >= self.config.max_seq_len {
                break;
            }
            let step = self.decode_step(runner)?;
            if step.is_stop {
                stop_token = Some(step.token_id);
                break;
            }
        }
        Ok(HybridGenerateOutcome {
            generated_tokens: self.generated.clone(),
            stopped_by_eos: self.stopped,
            stop_token,
            final_seq_len: self.state_cache.seq_len(),
        })
    }

    /// Captures an isolated prefix snapshot across all heterogeneous state layers, token history,
    /// and sampler RNG state.
    ///
    /// # Errors
    ///
    /// Propagates [`UnifiedStateCache::snapshot`] errors.
    pub fn snapshot_prefix(&self) -> Result<HybridPrefixSnapshot<B>> {
        let state = self.state_cache.snapshot(self.dev.as_ref())?;
        Ok(HybridPrefixSnapshot {
            state,
            history: self.history.clone(),
            generated: self.generated.clone(),
            stopped: self.stopped,
            sampler_rng_state: self.sampler_rng.state(),
        })
    }

    /// Captures an isolated prefix snapshot using zero-host-bounce GPU D2D buffer copies.
    ///
    /// # Errors
    ///
    /// Propagates [`UnifiedStateCache::snapshot_d2d`] errors.
    pub fn snapshot_prefix_d2d(&self, ops: &SharedInferOps<B>) -> Result<HybridPrefixSnapshot<B>> {
        let state = self.state_cache.snapshot_d2d(self.dev.as_ref(), ops)?;
        Ok(HybridPrefixSnapshot {
            state,
            history: self.history.clone(),
            generated: self.generated.clone(),
            stopped: self.stopped,
            sampler_rng_state: self.sampler_rng.state(),
        })
    }

    /// Restores all heterogeneous state layers, token history, stop flag, and RNG state from
    /// `snap`.
    ///
    /// # Errors
    ///
    /// Propagates [`UnifiedStateCache::restore`] errors.
    pub fn restore_prefix(&mut self, snap: &HybridPrefixSnapshot<B>) -> Result<()> {
        self.state_cache.restore(self.dev.as_ref(), &snap.state)?;
        self.apply_restored_meta(snap);
        Ok(())
    }

    /// Restores all heterogeneous state layers from `snap` using zero-host-bounce GPU D2D copies.
    ///
    /// # Errors
    ///
    /// Propagates [`UnifiedStateCache::restore_d2d`] errors.
    pub fn restore_prefix_d2d(
        &mut self,
        ops: &SharedInferOps<B>,
        snap: &HybridPrefixSnapshot<B>,
    ) -> Result<()> {
        self.state_cache
            .restore_d2d(self.dev.as_ref(), ops, &snap.state)?;
        self.apply_restored_meta(snap);
        Ok(())
    }

    /// Attempts $O(1)$ rollback of the state cache to `new_seq_len`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::SnapshotMismatch`] if the session contains recurrent SSM layers or
    /// wrapped sliding windows that require [`Self::restore_prefix`] instead.
    pub fn rollback_to(&mut self, new_seq_len: usize) -> Result<()> {
        self.state_cache.truncate(new_seq_len)?;
        let prompt_len = self.history.len().saturating_sub(self.generated.len());
        let new_history_len = new_seq_len.min(self.history.len());
        self.history.truncate(new_history_len);
        let new_gen_len = new_history_len.saturating_sub(prompt_len);
        self.generated.truncate(new_gen_len);
        self.stopped = self
            .generated
            .last()
            .is_some_and(|&t| self.config.is_stop_token(t));
        Ok(())
    }

    fn validate_logits_len(&self, logits: &[f32]) -> Result<()> {
        if logits.len() != self.config.vocab_size {
            return Err(ModelKitError::InvalidInput(format!(
                "runner returned {} logits, expected vocab_size={}",
                logits.len(),
                self.config.vocab_size
            )));
        }
        Ok(())
    }

    fn apply_restored_meta(&mut self, snap: &HybridPrefixSnapshot<B>) {
        self.history.clear();
        self.history.extend_from_slice(&snap.history);
        self.generated.clear();
        self.generated.extend_from_slice(&snap.generated);
        self.stopped = snap.stopped;
        self.sampler_rng = SamplingRng::from_raw_state(snap.sampler_rng_state);
    }
}

/// Turnkey hybrid decoder engine owning both a [`HybridDecoderSession<B>`] and a concrete
/// [`HybridModelRunner<B>`].
pub struct HybridDecoderEngine<B: Backend, R: HybridModelRunner<B>> {
    session: HybridDecoderSession<B>,
    runner: R,
}

impl<B: Backend, R: HybridModelRunner<B> + fmt::Debug> fmt::Debug for HybridDecoderEngine<B, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HybridDecoderEngine")
            .field("session", &self.session)
            .field("runner", &self.runner)
            .finish()
    }
}

impl<B: Backend, R: HybridModelRunner<B>> HybridDecoderEngine<B, R> {
    /// Creates a new [`HybridDecoderEngine<B, R>`] wrapping `runner`.
    ///
    /// # Errors
    ///
    /// Propagates [`HybridDecoderSession::new`] errors.
    pub fn new(
        dev: Arc<B>,
        config: HybridDecoderConfig,
        sampler_config: SamplerConfig,
        runner: R,
    ) -> Result<Self> {
        let session = HybridDecoderSession::new(dev, config, sampler_config)?;
        Ok(Self { session, runner })
    }

    /// Borrows the underlying [`HybridDecoderSession<B>`].
    #[must_use]
    pub const fn session(&self) -> &HybridDecoderSession<B> {
        &self.session
    }

    /// Mutably borrows the underlying [`HybridDecoderSession<B>`].
    #[must_use]
    pub const fn session_mut(&mut self) -> &mut HybridDecoderSession<B> {
        &mut self.session
    }

    /// Borrows the underlying model runner.
    #[must_use]
    pub const fn runner(&self) -> &R {
        &self.runner
    }

    /// Mutably borrows the underlying model runner.
    #[must_use]
    pub const fn runner_mut(&mut self) -> &mut R {
        &mut self.runner
    }

    /// Runs prompt prefill and returns the first sampled token step.
    ///
    /// # Errors
    ///
    /// Propagates [`HybridDecoderSession::prefill`] errors.
    pub fn prefill(&mut self, prompt_tokens: &[u32]) -> Result<HybridDecodeStep> {
        self.session.prefill(prompt_tokens, &mut self.runner)
    }

    /// Runs a single autoregressive decode step.
    ///
    /// # Errors
    ///
    /// Propagates [`HybridDecoderSession::decode_step`] errors.
    pub fn decode_step(&mut self) -> Result<HybridDecodeStep> {
        self.session.decode_step(&mut self.runner)
    }

    /// Runs full prefill + decode generation up to `max_new_tokens`.
    ///
    /// # Errors
    ///
    /// Propagates [`HybridDecoderSession::generate`] errors.
    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
    ) -> Result<HybridGenerateOutcome> {
        self.session
            .generate(prompt_tokens, max_new_tokens, &mut self.runner)
    }

    /// Continues generation from the current state (e.g. after restoring a prefix snapshot).
    ///
    /// # Errors
    ///
    /// Propagates [`HybridDecoderSession::continue_generate`] errors.
    pub fn continue_generate(
        &mut self,
        max_additional_tokens: usize,
    ) -> Result<HybridGenerateOutcome> {
        self.session
            .continue_generate(max_additional_tokens, &mut self.runner)
    }

    /// Captures a prefix snapshot of the session's heterogeneous state cache and history.
    ///
    /// # Errors
    ///
    /// Propagates [`HybridDecoderSession::snapshot_prefix`] errors.
    pub fn snapshot_prefix(&self) -> Result<HybridPrefixSnapshot<B>> {
        self.session.snapshot_prefix()
    }

    /// Restores a previously captured prefix snapshot.
    ///
    /// # Errors
    ///
    /// Propagates [`HybridDecoderSession::restore_prefix`] errors.
    pub fn restore_prefix(&mut self, snap: &HybridPrefixSnapshot<B>) -> Result<()> {
        self.session.restore_prefix(snap)
    }

    /// Resets the engine session state and zeroes all recurrent state buffers.
    ///
    /// # Errors
    ///
    /// Propagates [`HybridDecoderSession::reset`] errors.
    pub fn reset(&mut self) -> Result<()> {
        self.session.reset()
    }
}
