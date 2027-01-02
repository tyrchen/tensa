//! Unmasked bidirectional Qwen3 encoder facade (`BidirQwen3<B>`) over
//! [`tensa_model_kit::BlueprintDecoderModel`].

use std::{path::Path, sync::Arc};

use half::f16;
use tensa_core::{Backend, BackendError};
use tensa_model_kit::{
    BlueprintDecoderModel, BlueprintOpsBackend, BlueprintSession, SamplerConfig,
};

use crate::{
    error::Result,
    weights::{Qwen3Config, load_qwen3_blueprint_auto},
};

/// Unmasked bidirectional Qwen3 encoder backbone powered by `tensa-model-kit`.
#[derive(Debug)]
pub struct BidirQwen3<B: Backend> {
    ctx: Arc<B>,
    config: Qwen3Config,
    model: Arc<BlueprintDecoderModel<B>>,
    max_seq_len: usize,
    session: Option<BlueprintSession<B>>,
}

impl<B: Backend> BidirQwen3<B> {
    /// Loads a bidirectional Qwen3 checkpoint from `model_dir` (and optional `explicit_st_file`).
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] on config, weight, or pipeline initialization failure.
    pub fn load_from_dir(
        ctx: Arc<B>,
        model_dir: &Path,
        explicit_st_file: Option<&Path>,
        max_seq_len: usize,
    ) -> Result<Self>
    where
        B: BlueprintOpsBackend,
    {
        let max_seq = max_seq_len.max(16);
        let (config, model) =
            load_qwen3_blueprint_auto(Arc::clone(&ctx), model_dir, explicit_st_file, max_seq)?;
        Ok(Self {
            ctx,
            config,
            model,
            max_seq_len: max_seq,
            session: None,
        })
    }

    /// Returns parsed model hyperparameters.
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

    /// Returns maximum supported sequence length.
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Releases device-private KV pool and scratchpad arena while idle.
    pub fn trim_memory(&mut self) {
        self.ctx.with_autoreleasepool(|| {
            self.session = None;
        });
    }

    /// Runs one unmasked bidirectional forward pass returning FP32 `[seq_len, hidden_size]`.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] if `token_ids.len() > max_seq_len` or execution fails.
    pub fn forward_hidden_f32(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }
        if self.session.is_none() {
            self.session = Some(
                self.model
                    .new_session(self.max_seq_len, SamplerConfig::greedy())?,
            );
        }
        let sess = self
            .session
            .as_mut()
            .ok_or_else(|| BackendError::Execution("bidir session not initialized".into()))?;
        Ok(sess.forward_hidden_f32_at(token_ids, 0, true, true)?)
    }

    /// Runs one unmasked bidirectional forward pass returning FP16 `[seq_len, hidden_size]`.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] if `token_ids.len() > max_seq_len` or execution fails.
    pub fn forward_hidden_f16(&mut self, token_ids: &[u32]) -> Result<Vec<f16>> {
        Ok(self
            .forward_hidden_f32(token_ids)?
            .into_iter()
            .map(f16::from_f32)
            .collect())
    }
}
