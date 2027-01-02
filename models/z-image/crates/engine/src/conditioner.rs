//! In-process Qwen3 text conditioner and deterministic precomputed conditioner for
//! `tensa-z-image` (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]

use std::{
    fmt,
    path::Path,
    sync::{Arc, Mutex},
};

use half::bf16;
use tensa_core::Backend;
use tensa_model_kit::{
    BlueprintDecoderModel, BlueprintSession, ModelKitError, SamplerConfig,
    diffusion::{ConditioningEmbeddings, InProcessConditioner},
};
use tokenizers::Tokenizer;

use crate::error::{Result, ZImageError};

/// Default fallback token ID used when an empty negative prompt produces zero tokens.
const DEFAULT_FALLBACK_TOKEN_ID: u32 = 151_643;

/// In-process `Qwen3` text encoder implementing [`InProcessConditioner<B>`] on top of
/// [`BlueprintDecoderModel<B>`].
///
/// Extracts post-final-norm hidden states via [`BlueprintSession::prefill_hidden_f32`] and uploads
/// BF16 embeddings directly to `B` with zero Python runtime or external API dependency.
pub struct Qwen3TextConditioner<B: Backend> {
    dev: Arc<B>,
    session: Mutex<BlueprintSession<B>>,
    tokenizer: Tokenizer,
    max_seq_len: usize,
    cap_feat_dim: usize,
    fallback_token_id: u32,
}

impl<B: Backend> fmt::Debug for Qwen3TextConditioner<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen3TextConditioner")
            .field("device", &self.dev.device_name())
            .field("max_seq_len", &self.max_seq_len)
            .field("cap_feat_dim", &self.cap_feat_dim)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> Qwen3TextConditioner<B> {
    /// Wraps a loaded [`BlueprintDecoderModel<B>`] and Hugging Face `tokenizer.json` into an
    /// in-process Z-Image prompt conditioner.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::InvalidConfig`] if `max_seq_len == 0` or `cap_feat_dim == 0`, or
    /// [`ZImageError::ModelKit`] if session allocation fails.
    pub fn new(
        dev: Arc<B>,
        model: Arc<BlueprintDecoderModel<B>>,
        tokenizer: Tokenizer,
        max_seq_len: usize,
        cap_feat_dim: usize,
    ) -> Result<Self> {
        if max_seq_len == 0 || cap_feat_dim == 0 {
            return Err(ZImageError::InvalidConfig(
                "max_seq_len and cap_feat_dim must be > 0".to_owned(),
            ));
        }
        let session = model.new_session(max_seq_len, SamplerConfig::greedy())?;
        let fallback_token_id = tokenizer
            .token_to_id("<|endoftext|>")
            .or_else(|| tokenizer.token_to_id("<|im_end|>"))
            .unwrap_or(DEFAULT_FALLBACK_TOKEN_ID);
        Ok(Self {
            dev,
            session: Mutex::new(session),
            tokenizer,
            max_seq_len,
            cap_feat_dim,
            fallback_token_id,
        })
    }

    /// Loads `tokenizer.json` from `tokenizer_path` and pairs it with `model`.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::Tokenizer`] if `tokenizer_path` cannot be loaded.
    pub fn from_tokenizer_file(
        dev: Arc<B>,
        model: Arc<BlueprintDecoderModel<B>>,
        tokenizer_path: &Path,
        max_seq_len: usize,
        cap_feat_dim: usize,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| ZImageError::Tokenizer(format!("failed to load tokenizer: {e}")))?;
        Self::new(dev, model, tokenizer, max_seq_len, cap_feat_dim)
    }

    /// Maximum prompt sequence length enforced before running the text encoder.
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Expected output feature width (`cap_feat_dim`, `2560` for Z-Image-Turbo / Qwen3-4B).
    #[must_use]
    pub const fn cap_feat_dim(&self) -> usize {
        self.cap_feat_dim
    }
}

impl<B: Backend> InProcessConditioner<B> for Qwen3TextConditioner<B> {
    fn encode_prompt(&self, prompt: &str) -> tensa_model_kit::Result<ConditioningEmbeddings<B>> {
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| ModelKitError::InvalidInput(format!("tokenization failed: {e}")))?;
        let mut ids: Vec<u32> = encoding.get_ids().to_vec();
        if ids.is_empty() {
            ids.push(self.fallback_token_id);
        }
        if ids.len() > self.max_seq_len {
            ids.truncate(self.max_seq_len);
        }
        let seq_len = ids.len();

        let hidden_f32 = {
            let mut guard = self.session.lock().map_err(|_| {
                ModelKitError::InvalidInput("Qwen3TextConditioner mutex poisoned".to_owned())
            })?;
            guard.prefill_hidden_f32(&ids)?
        };

        let expected = seq_len.checked_mul(self.cap_feat_dim).ok_or_else(|| {
            ModelKitError::InvalidInput("seq_len * cap_feat_dim overflow".to_owned())
        })?;
        if hidden_f32.len() != expected {
            return Err(ModelKitError::InvalidInput(format!(
                "Qwen3 hidden output len {} != expected {} (seq_len={seq_len}, cap_feat_dim={})",
                hidden_f32.len(),
                expected,
                self.cap_feat_dim
            )));
        }

        let bf16_vals: Vec<bf16> = hidden_f32.into_iter().map(bf16::from_f32).collect();
        let buf = self.dev.device_buffer_from_slice(&bf16_vals)?;
        ConditioningEmbeddings::new(buf, seq_len, self.cap_feat_dim, None, 0, 2)
    }
}

/// Deterministic prompt-hashed or precomputed conditioner implementing [`InProcessConditioner<B>`]
/// for fast offline conditioning and deterministic end-to-end testing without loading Qwen3
/// weights.
pub struct PrecomputedConditioner<B: Backend> {
    dev: Arc<B>,
    seq_len: usize,
    cap_feat_dim: usize,
    fixed_embedding: Option<Vec<bf16>>,
}

impl<B: Backend> fmt::Debug for PrecomputedConditioner<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrecomputedConditioner")
            .field("device", &self.dev.device_name())
            .field("seq_len", &self.seq_len)
            .field("cap_feat_dim", &self.cap_feat_dim)
            .field("has_fixed_embedding", &self.fixed_embedding.is_some())
            .finish()
    }
}

impl<B: Backend> PrecomputedConditioner<B> {
    /// Creates a deterministic prompt-hashed conditioner emitting `[seq_len, cap_feat_dim]` BF16
    /// tensors whose values depend reproducibly on the prompt string (so conditional and
    /// unconditional passes produce distinct embeddings).
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::InvalidConfig`] if `seq_len == 0` or `cap_feat_dim == 0`.
    pub fn deterministic(dev: Arc<B>, seq_len: usize, cap_feat_dim: usize) -> Result<Self> {
        if seq_len == 0 || cap_feat_dim == 0 {
            return Err(ZImageError::InvalidConfig(
                "seq_len and cap_feat_dim must be > 0".to_owned(),
            ));
        }
        Ok(Self {
            dev,
            seq_len,
            cap_feat_dim,
            fixed_embedding: None,
        })
    }

    /// Creates a conditioner returning a fixed precomputed `[seq_len, cap_feat_dim]` FP32 embedding
    /// (converted to BF16 once at construction).
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::InvalidInput`] on zero dims or length mismatch.
    pub fn from_fixed_f32(
        dev: Arc<B>,
        seq_len: usize,
        cap_feat_dim: usize,
        embedding_f32: &[f32],
    ) -> Result<Self> {
        let expected = seq_len.checked_mul(cap_feat_dim).ok_or_else(|| {
            ZImageError::InvalidInput("seq_len * cap_feat_dim overflow".to_owned())
        })?;
        if seq_len == 0 || cap_feat_dim == 0 || embedding_f32.len() != expected {
            return Err(ZImageError::InvalidInput(format!(
                "expected {expected} floats for [{seq_len}, {cap_feat_dim}], got {}",
                embedding_f32.len()
            )));
        }
        let bf16_vals: Vec<bf16> = embedding_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        Ok(Self {
            dev,
            seq_len,
            cap_feat_dim,
            fixed_embedding: Some(bf16_vals),
        })
    }
}

fn hash_prompt_fnv1a(prompt: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in prompt.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl<B: Backend> InProcessConditioner<B> for PrecomputedConditioner<B> {
    fn encode_prompt(&self, prompt: &str) -> tensa_model_kit::Result<ConditioningEmbeddings<B>> {
        let total = self.seq_len.checked_mul(self.cap_feat_dim).ok_or_else(|| {
            ModelKitError::InvalidInput("seq_len * cap_feat_dim overflow".to_owned())
        })?;
        let data = if let Some(fixed) = &self.fixed_embedding {
            fixed.clone()
        } else {
            let mut state = hash_prompt_fnv1a(prompt) ^ 0x9e37_79b9_7f4a_7c15;
            let mut out = Vec::with_capacity(total);
            for _ in 0..total {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                let unit = ((z >> 40) as f32) / ((1_u32 << 24) as f32);
                out.push(bf16::from_f32((unit - 0.5) * 0.5));
            }
            out
        };
        let buf = self.dev.device_buffer_from_slice(&data)?;
        ConditioningEmbeddings::new(buf, self.seq_len, self.cap_feat_dim, None, 0, 2)
    }
}
