//! Causal Qwen3 autoregressive facade (`CausalQwen3<B>`) over
//! [`tensa_model_kit::BlueprintDecoderModel`], [`tensa_model_kit::BlueprintSession`], and
//! [`tensa_model_kit::blueprint::BlueprintLoraOverlay`].

use std::{path::Path, sync::Arc};

use tensa_core::{Backend, BackendError};
use tensa_model_kit::{
    BlueprintDecoderModel, BlueprintOpsBackend, BlueprintSession, SamplerConfig,
    blueprint::BlueprintLoraOverlay,
};

use crate::{
    error::Result,
    weights::{Qwen3Config, load_qwen3_blueprint_auto},
};

/// Causal Qwen3 engine with hot-mounted LoRA, O(1) linear KV prefix caching, chunked prefill,
/// batch GPU `argmax`, and idle [`Self::trim_memory`], powered by `tensa-model-kit`.
#[derive(Debug)]
pub struct CausalQwen3<B: Backend> {
    ctx: Arc<B>,
    config: Qwen3Config,
    model: Arc<BlueprintDecoderModel<B>>,
    max_kv_slots: usize,
    session: Option<BlueprintSession<B>>,
    lora: Option<Arc<BlueprintLoraOverlay<B>>>,
    cached_prefix: Vec<u32>,
    cached_prefix_last_logits: Vec<f32>,
}

impl<B: Backend> CausalQwen3<B> {
    /// Loads a causal Qwen3 checkpoint (BF16, MLX Q4/Q8, AWQ, GPTQ, FP8, NVFP4, or GGUF) from
    /// `model_dir`.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] on config, weight, or pipeline initialization failure.
    pub fn load_from_dir(ctx: Arc<B>, model_dir: &Path, max_kv_slots: usize) -> Result<Self>
    where
        B: BlueprintOpsBackend,
    {
        let max_slots = max_kv_slots.max(64);
        let (config, model) =
            load_qwen3_blueprint_auto(Arc::clone(&ctx), model_dir, None, max_slots)?;
        Ok(Self {
            ctx,
            config,
            model,
            max_kv_slots: max_slots,
            session: None,
            lora: None,
            cached_prefix: Vec::new(),
            cached_prefix_last_logits: Vec::new(),
        })
    }

    /// Mounts a `.safetensors` LoRA adapter with scaling `scale` and invalidates cached KV prefix.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] if loading or base-model shape validation fails.
    pub fn mount_lora(&mut self, _id: &str, path: &Path, scale: f32) -> Result<()> {
        let overlay = Arc::new(BlueprintLoraOverlay::load_safetensors(
            self.ctx.as_ref(),
            path,
            self.config.num_hidden_layers,
            scale,
        )?);
        self.ensure_session()?
            .set_lora_overlay(Some(Arc::clone(&overlay)))?;
        self.lora = Some(overlay);
        self.clear_prefix();
        Ok(())
    }

    /// Detaches any mounted LoRA adapter and invalidates the cached KV prefix.
    pub fn unmount_lora(&mut self) {
        if let Some(ref mut sess) = self.session {
            let _ = sess.set_lora_overlay(None);
        }
        self.ctx.with_autoreleasepool(|| {
            self.lora = None;
        });
        self.clear_prefix();
    }

    /// Returns parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        &self.config
    }

    /// Returns the active device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Returns total device/host weight footprint in bytes.
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.model.memory_bytes()
    }

    /// Maximum supported KV sequence length.
    #[must_use]
    pub const fn max_kv_slots(&self) -> usize {
        self.max_kv_slots
    }

    /// Releases device-private KV pool and scratchpad arena while idle and clears prefix state.
    pub fn trim_memory(&mut self) {
        self.ctx.with_autoreleasepool(|| {
            self.session = None;
        });
        self.clear_prefix();
    }

    fn clear_prefix(&mut self) {
        self.cached_prefix.clear();
        self.cached_prefix_last_logits.clear();
    }

    fn ensure_session(&mut self) -> Result<&mut BlueprintSession<B>> {
        if self.session.is_none() {
            let mut sess = self
                .model
                .new_session(self.max_kv_slots, SamplerConfig::greedy())?;
            if let Some(ref lo) = self.lora {
                sess.set_lora_overlay(Some(Arc::clone(lo)))?;
            }
            self.session = Some(sess);
        }
        self.session
            .as_mut()
            .ok_or_else(|| BackendError::Execution("causal session not initialized".into()).into())
    }

    /// Computes longest reusable KV prefix length against `prompt_ids` (O(1) zero-copy).
    #[must_use]
    pub fn checkout_prefix_lcp(&self, prompt_ids: &[u32], min_reusable: usize) -> usize {
        if self.session.is_none() || prompt_ids.len() <= 1 {
            return 0;
        }
        let common = self
            .cached_prefix
            .iter()
            .zip(prompt_ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_ids.len().saturating_sub(1));
        if common >= min_reusable { common } else { 0 }
    }

    /// Records `prompt_ids[..keep_len]` as the active linear KV prefix (O(1) zero-copy).
    pub fn save_prefix(&mut self, prompt_ids: &[u32], max_keep: usize) {
        let keep = prompt_ids
            .len()
            .min(max_keep)
            .min(self.max_kv_slots.saturating_sub(1));
        self.cached_prefix.clear();
        self.cached_prefix.extend_from_slice(&prompt_ids[..keep]);
        self.cached_prefix_last_logits.clear();
    }

    /// Ensures `prefix_ids` is cached in slots `0..prefix_ids.len()` and returns last-token logits.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] on empty/overflowing prefix or execution failure.
    pub fn ensure_prefix_with_logits(&mut self, prefix_ids: &[u32]) -> Result<&[f32]> {
        if prefix_ids.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel: "CausalQwen3::ensure_prefix_with_logits",
                reason: "empty prefix".into(),
            }
            .into());
        }
        if self.session.is_some()
            && self.cached_prefix == prefix_ids
            && self.cached_prefix_last_logits.len() == self.config.vocab_size
        {
            return Ok(&self.cached_prefix_last_logits);
        }
        let lcp = self.checkout_prefix_lcp(prefix_ids, 1);
        let logits = self.forward_last_logits(&prefix_ids[lcp..], lcp)?;
        self.cached_prefix.clear();
        self.cached_prefix.extend_from_slice(prefix_ids);
        self.cached_prefix_last_logits = logits;
        Ok(&self.cached_prefix_last_logits)
    }

    fn prepare_span(
        &mut self,
        kernel: &'static str,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<()> {
        let end_pos = start_pos
            .checked_add(tokens.len())
            .filter(|&end| !tokens.is_empty() && end <= self.max_kv_slots)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "invalid token span start_pos={start_pos}, len={}, max={}",
                    tokens.len(),
                    self.max_kv_slots
                ),
            })?;
        let _ = end_pos;
        if start_pos < self.cached_prefix.len() {
            self.cached_prefix.truncate(start_pos);
            self.cached_prefix_last_logits.clear();
        }
        Ok(())
    }

    /// Runs chunked causal forward over `tokens` at `start_pos`, returning last-token FP32 logits.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] on invalid span or execution failure.
    pub fn forward_last_logits(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        self.prepare_span("CausalQwen3::forward_last_logits", tokens, start_pos)?;
        Ok(self
            .ensure_session()?
            .forward_logits_at(tokens, start_pos)?)
    }

    /// Runs chunked causal forward over `tokens` at `start_pos`, returning last-token FP32 hidden.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] on invalid span or execution failure.
    pub fn forward_last_hidden_f32(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        self.prepare_span("CausalQwen3::forward_last_hidden_f32", tokens, start_pos)?;
        Ok(self
            .ensure_session()?
            .forward_hidden_f32_at(tokens, start_pos, false, false)?)
    }

    /// Runs chunked causal forward over `tokens` at `start_pos`, returning all FP32 hidden states.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] on invalid span or execution failure.
    pub fn forward_hidden_f32(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        self.prepare_span("CausalQwen3::forward_hidden_f32", tokens, start_pos)?;
        Ok(self
            .ensure_session()?
            .forward_hidden_f32_at(tokens, start_pos, true, false)?)
    }

    /// Runs causal forward over `tokens` at `start_pos`, returning per-position greedy `argmax`
    /// IDs.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] on invalid span or execution failure.
    pub fn forward_argmax_seq(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.prepare_span("CausalQwen3::forward_argmax_seq", tokens, start_pos)?;
        Ok(self
            .ensure_session()?
            .forward_argmax_seq_at(tokens, start_pos)?)
    }

    /// Scores `suffix_ids` after a cached prefix (plus optional `closure_weight * log_sum_exp`).
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] if prefix logits are missing, span overflows, or execution
    /// fails.
    pub fn score_candidate_after_prefix(
        &mut self,
        prefix_len: usize,
        suffix_ids: &[u32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<f32> {
        if suffix_ids.is_empty() {
            return Ok(0.0);
        }
        if self.cached_prefix_last_logits.len() != self.config.vocab_size
            || prefix_len.saturating_add(suffix_ids.len()) > self.max_kv_slots
        {
            return Err(BackendError::InvalidArgs {
                kernel: "CausalQwen3::score_candidate_after_prefix",
                reason: "prefix logits uninitialized or candidate exceeds max_kv_slots".into(),
            }
            .into());
        }
        let mut total_lp = log_prob_of_set(&self.cached_prefix_last_logits, &suffix_ids[..1]);
        let has_closure = closure_weight > 0.0 && !closure_token_ids.is_empty();
        let eval_len = if has_closure {
            suffix_ids.len()
        } else {
            suffix_ids.len() - 1
        };
        for pos in 0..eval_len {
            let logits = self.forward_last_logits(&suffix_ids[pos..=pos], prefix_len + pos)?;
            if pos + 1 < suffix_ids.len() {
                total_lp += log_prob_of_set(&logits, &suffix_ids[pos + 1..pos + 2]);
            } else {
                total_lp += closure_weight * log_prob_of_set(&logits, closure_token_ids);
            }
        }
        Ok(total_lp)
    }
}

fn log_sum_exp(vals: impl Iterator<Item = f32> + Clone) -> f32 {
    let max_v = vals.clone().fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return f32::NEG_INFINITY;
    }
    let sum: f64 = vals.map(|v| f64::from(v - max_v).exp()).sum();
    #[allow(clippy::cast_possible_truncation)]
    let lse = max_v + (sum.ln() as f32);
    lse
}

fn log_prob_of_set(logits: &[f32], ids: &[u32]) -> f32 {
    let sub = log_sum_exp(
        ids.iter()
            .filter_map(|&id| logits.get(id as usize).copied()),
    );
    if !sub.is_finite() {
        return -30.0;
    }
    let all = log_sum_exp(logits.iter().copied());
    if all.is_finite() { sub - all } else { sub }
}
