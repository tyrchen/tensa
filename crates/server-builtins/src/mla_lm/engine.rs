//! Backend-generic monomorphized absorbed-MLA + DeepSeekMoE decoding engine for
//! `tensa-mla-lm` (`clade:RFC-176`, `clade:DES-604`).
//!
//! All hot-path decoding (`MlaLmModel::<B>::forward_logits`, `UnifiedStateCache::<B>`,
//! `sample_next_token`, `OwnedIncrementalDecoder`, `StopSequenceTracker`) runs statically
//! monomorphized with zero extra locks or dynamic dispatch per token.
#![forbid(unsafe_code)]

use std::{
    fmt,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

use tensa_mla_lm::{MlaLmBackend, MlaLmConfig, MlaLmModel};
use tensa_model_kit::UnifiedStateCache;
use tokenizers::Tokenizer;

pub use crate::chat_runtime::token_lm::{
    TokenLmDelta as MlaLmDelta, TokenLmGenerationOptions as MlaLmGenerationOptions,
    TokenLmGenerationResult as MlaLmGenerationResult, TokenLmMessage as MlaLmMessage,
    TokenLmPromptEncoder as MlaLmPromptEncoder, TokenLmRole as MlaLmRole,
};
use crate::chat_runtime::{
    ChatApiError,
    token_lm::{PromptDialect, TokenLmStepper, run_token_lm_decode},
};

/// Default prefill scratch token capacity allocated at model load time.
const INITIAL_SCRATCH_TOKENS: usize = 256;

fn build_mla_encoder(tokenizer: Arc<Tokenizer>, cfg: &MlaLmConfig) -> MlaLmPromptEncoder {
    let dialect = if tokenizer.token_to_id("<｜User｜>").is_some()
        && tokenizer.token_to_id("<｜Assistant｜>").is_some()
    {
        PromptDialect::DeepSeek
    } else if tokenizer.token_to_id("<|im_start|>").is_some()
        && tokenizer.token_to_id("<|im_end|>").is_some()
    {
        PromptDialect::ChatMl
    } else {
        PromptDialect::Plain
    };
    MlaLmPromptEncoder::build(
        tokenizer,
        dialect,
        &[
            "<｜begin▁of▁sentence｜>",
            "<|begin_of_sentence|>",
            "<|bos|>",
            "<s>",
        ],
        &cfg.eos_token_ids,
        &[
            "<｜end▁of▁sentence｜>",
            "<|end_of_sentence|>",
            "<|im_end|>",
            "<|EOT|>",
            "<|eos|>",
            "</s>",
        ],
    )
}

/// Statically monomorphized absorbed-MLA + DeepSeekMoE inference engine over backend `B`.
pub struct MlaLmEngine<B: MlaLmBackend> {
    model: MlaLmModel<B>,
    cache: UnifiedStateCache<B>,
    encoder: MlaLmPromptEncoder,
    last_tokens: Vec<u32>,
    max_context: usize,
    memory_bytes: u64,
}

impl<B: MlaLmBackend> fmt::Debug for MlaLmEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlaLmEngine")
            .field("model", &self.model)
            .field("max_context", &self.max_context)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: MlaLmBackend> MlaLmEngine<B> {
    /// Loads a DeepSeek-V2 / DeepSeek-V3 / Moonlight checkpoint from `model_dir` onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on config, weight, tokenizer, or cache allocation
    /// failure.
    pub fn load(dev: Arc<B>, model_dir: &Path, max_context: usize) -> Result<Self, String> {
        let model = MlaLmModel::load_auto(Arc::clone(&dev), model_dir, INITIAL_SCRATCH_TOKENS)
            .map_err(|e| format!("failed to load mla-lm weights: {e}"))?;
        let encoder = MlaLmPromptEncoder::load_from_dir(model_dir, |tok| {
            build_mla_encoder(tok, model.config())
        })?;
        Self::from_model(model, encoder, max_context)
    }

    /// Wraps an already-loaded [`MlaLmModel<B>`] and [`MlaLmPromptEncoder`] into a serving engine.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if the MLA latent KV cache cannot be allocated.
    pub fn from_model(
        model: MlaLmModel<B>,
        encoder: MlaLmPromptEncoder,
        max_context: usize,
    ) -> Result<Self, String> {
        let effective_ctx = max_context
            .min(model.config().max_position_embeddings)
            .max(1);
        let cache_cfg = model.config().to_state_cache_config(effective_ctx);
        let cache = UnifiedStateCache::new(model.dev().as_ref(), cache_cfg)
            .map_err(|e| format!("failed to allocate MLA latent KV cache: {e}"))?;
        let weight_bytes = u64::try_from(model.weights().memory_bytes()).unwrap_or(u64::MAX);
        let kv_per_tok = (model.config().num_hidden_layers as u64)
            .saturating_mul((model.config().kv_lora_rank + model.config().qk_rope_head_dim) as u64)
            .saturating_mul(2);
        let kv_bytes = kv_per_tok.saturating_mul(effective_ctx as u64);
        let memory_bytes = weight_bytes.saturating_add(kv_bytes);
        Ok(Self {
            model,
            cache,
            encoder,
            last_tokens: Vec::new(),
            max_context: effective_ctx,
            memory_bytes,
        })
    }

    /// Total estimated device bytes held by weights and compressed MLA KV cache.
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// Effective context window capacity in tokens.
    #[must_use]
    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    /// Shared prompt encoder for lock-free tokenization and token counting.
    #[must_use]
    pub fn prompt_encoder(&self) -> MlaLmPromptEncoder {
        self.encoder.clone()
    }

    /// Underlying validated [`MlaLmConfig`].
    #[must_use]
    pub const fn config(&self) -> &MlaLmConfig {
        self.model.config()
    }

    /// Executes absorbed-MLA prefill (with $O(1)$ prefix reuse when possible) followed by
    /// autoregressive decode, invoking `on_delta` for every completed UTF-8 text fragment.
    ///
    /// # Errors
    ///
    /// Returns [`ChatApiError`] on validation, context overflow, sampling, or GPU execution error.
    pub fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        opts: &MlaLmGenerationOptions,
        cancel: &AtomicBool,
        on_delta: impl FnMut(MlaLmDelta),
    ) -> Result<MlaLmGenerationResult, ChatApiError>
    where
        B: 'static,
    {
        run_token_lm_decode(self, prompt_tokens, opts, cancel, on_delta)
    }
}

impl<B: MlaLmBackend + 'static> TokenLmStepper for MlaLmEngine<B> {
    fn encoder(&self) -> &MlaLmPromptEncoder {
        &self.encoder
    }

    fn max_context(&self) -> usize {
        self.max_context
    }

    fn seq_len(&self) -> usize {
        self.cache.seq_len()
    }

    fn prefill(&mut self, prompt_tokens: &[u32]) -> Result<(Vec<f32>, usize), ChatApiError> {
        let common_prefix = self
            .last_tokens
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        // Always evaluate at least the final prompt token so we obtain fresh logits.
        let reuse_len = common_prefix.min(prompt_tokens.len().saturating_sub(1));
        let cached_prompt_tokens = if reuse_len > 0 && self.cache.can_truncate_o1(reuse_len) {
            self.cache
                .truncate(reuse_len)
                .map_err(|e| ChatApiError::internal(format!("MLA KV truncate failed: {e}")))?;
            reuse_len
        } else {
            self.cache
                .reset(self.model.dev().as_ref())
                .map_err(|e| ChatApiError::internal(format!("MLA KV reset failed: {e}")))?;
            0
        };
        let prefill_slice = &prompt_tokens[cached_prompt_tokens..];
        let logits = self
            .model
            .forward_logits(prefill_slice, &mut self.cache)
            .map_err(|e| ChatApiError::internal(format!("MLA prefill forward failed: {e}")))?;
        self.cache
            .advance(prefill_slice.len())
            .map_err(|e| ChatApiError::internal(format!("MLA KV advance failed: {e}")))?;
        Ok((logits, cached_prompt_tokens))
    }

    fn decode_step(&mut self, token: u32) -> Result<Vec<f32>, ChatApiError> {
        let logits = self
            .model
            .forward_logits(&[token], &mut self.cache)
            .map_err(|e| ChatApiError::internal(format!("MLA decode forward failed: {e}")))?;
        self.cache
            .advance(1)
            .map_err(|e| ChatApiError::internal(format!("MLA KV advance failed: {e}")))?;
        Ok(logits)
    }

    fn on_finish(&mut self, history: &[u32]) {
        // Persist exact prefix covered by the live KV cache for subsequent turns.
        let committed = self.cache.seq_len().min(history.len());
        self.last_tokens = history[..committed].to_vec();
    }
}
