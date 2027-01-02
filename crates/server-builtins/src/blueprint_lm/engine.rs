//! Backend-generic monomorphized declarative CausalLM decoding engine for
//! [`tensa_model_kit::BlueprintDecoderModel<B>`] (`llama`, `mistral`, `qwen2`, `qwen3`,
//! `qwen3_moe`, `mixtral`, `glm4`, `chatglm`, `gemma2`, `gemma3`).
//!
//! All hot-path decoding (`BlueprintSession<B>`, `UnifiedKvCache<B>`, `DecodeStepGraph<B>`,
//! `sample_next_token`, `OwnedIncrementalDecoder`, `StopSequenceTracker`) runs statically
//! monomorphized with zero extra locks or dynamic dispatch per token.
#![forbid(unsafe_code)]

use std::{
    fmt,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

use tensa::ops::LoadTimeQuantBits;
use tensa_core::Backend;
use tensa_model_kit::{
    BlueprintDecoderModel, BlueprintOpsBackend, BlueprintSession, DecoderBlueprint, DecoderFamily,
    KvQuantMode, SamplerConfig,
};
use tokenizers::Tokenizer;

use super::kv_mode::default_kv_quant_mode;
pub use crate::chat_runtime::token_lm::{
    TokenLmDelta as BlueprintLmDelta, TokenLmGenerationOptions as BlueprintLmGenerationOptions,
    TokenLmGenerationResult as BlueprintLmGenerationResult, TokenLmMessage as BlueprintLmMessage,
    TokenLmPromptEncoder as BlueprintPromptEncoder, TokenLmRole as BlueprintLmRole,
};
use crate::chat_runtime::{
    ChatApiError,
    token_lm::{PromptDialect, TokenLmStepper, run_token_lm_decode},
};

pub(crate) fn build_blueprint_encoder(
    tokenizer: Arc<Tokenizer>,
    bp: &DecoderBlueprint,
) -> BlueprintPromptEncoder {
    let dialect = if tokenizer.token_to_id("<|im_start|>").is_some()
        && tokenizer.token_to_id("<|im_end|>").is_some()
    {
        PromptDialect::ChatMl
    } else if tokenizer.token_to_id("<|start_header_id|>").is_some()
        && tokenizer.token_to_id("<|eot_id|>").is_some()
    {
        PromptDialect::Llama3
    } else if tokenizer.token_to_id("<|user|>").is_some()
        && tokenizer.token_to_id("<|assistant|>").is_some()
    {
        PromptDialect::Glm4
    } else if tokenizer.token_to_id("<start_of_turn>").is_some()
        && tokenizer.token_to_id("<end_of_turn>").is_some()
    {
        PromptDialect::Gemma
    } else if matches!(bp.family, DecoderFamily::Mistral | DecoderFamily::Mixtral)
        && tokenizer.token_to_id("[INST]").is_some()
    {
        PromptDialect::MistralInst
    } else {
        PromptDialect::Plain
    };
    BlueprintPromptEncoder::build(
        tokenizer,
        dialect,
        &[
            "<|begin_of_text|>",
            "<bos>",
            "<|bos|>",
            "<s>",
            "[gMASK]<sop>",
        ],
        &bp.eos_token_ids,
        &[
            "<|im_end|>",
            "<|endoftext|>",
            "<|eot_id|>",
            "<|end_of_text|>",
            "<end_of_turn>",
            "<eos>",
            "<|eos|>",
            "<|user|>",
            "<|observation|>",
            "</s>",
        ],
    )
}

/// Statically monomorphized declarative CausalLM serving engine over backend `B`.
pub struct BlueprintLmEngine<B: Backend> {
    model: Arc<BlueprintDecoderModel<B>>,
    session: BlueprintSession<B>,
    encoder: BlueprintPromptEncoder,
    max_context: usize,
    memory_bytes: u64,
}

impl<B: Backend> fmt::Debug for BlueprintLmEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintLmEngine")
            .field("model", &self.model)
            .field("max_context", &self.max_context)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BlueprintLmEngine<B> {
    /// Loads a blueprint decoder checkpoint onto any GPU backend implementing
    /// [`BlueprintOpsBackend`] (`MetalContext` or `CudaContext`).
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on config, weight, tokenizer, or KV allocation failure.
    pub fn load_gpu(
        dev: Arc<B>,
        model_dir: &Path,
        max_context: usize,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self, String>
    where
        B: BlueprintOpsBackend,
    {
        Self::load_gpu_with_kv_mode(
            dev,
            model_dir,
            max_context,
            default_quant,
            default_kv_quant_mode(),
        )
    }

    /// Loads a blueprint decoder checkpoint onto a GPU backend with an explicit runtime
    /// [`KvQuantMode`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on config, weight, tokenizer, or KV allocation failure.
    pub fn load_gpu_with_kv_mode(
        dev: Arc<B>,
        model_dir: &Path,
        max_context: usize,
        default_quant: LoadTimeQuantBits,
        kv_mode: KvQuantMode,
    ) -> Result<Self, String>
    where
        B: BlueprintOpsBackend,
    {
        let model = Arc::new(
            BlueprintDecoderModel::load_from_dir(dev, model_dir, default_quant)
                .map_err(|e| format!("failed to load blueprint decoder weights: {e}"))?
                .with_kv_mode(kv_mode),
        );
        let encoder = BlueprintPromptEncoder::load_from_dir(model_dir, |tok| {
            build_blueprint_encoder(tok, model.blueprint())
        })?;
        Self::from_model_with_kv_mode(model, encoder, max_context, kv_mode)
    }

    /// Loads a blueprint decoder checkpoint onto a CPU backend (`DeviceKind::Cpu`) for
    /// deterministic verification and testing.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on config, weight, tokenizer, or KV allocation failure.
    pub fn load_cpu(dev: Arc<B>, model_dir: &Path, max_context: usize) -> Result<Self, String> {
        Self::load_cpu_with_kv_mode(dev, model_dir, max_context, default_kv_quant_mode())
    }

    /// Loads a blueprint decoder checkpoint onto a CPU backend with an explicit [`KvQuantMode`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on config, weight, tokenizer, or KV allocation failure.
    pub fn load_cpu_with_kv_mode(
        dev: Arc<B>,
        model_dir: &Path,
        max_context: usize,
        kv_mode: KvQuantMode,
    ) -> Result<Self, String> {
        let model = Arc::new(
            BlueprintDecoderModel::load_from_dir_with_library(
                dev,
                None,
                model_dir,
                LoadTimeQuantBits::None,
            )
            .map_err(|e| format!("failed to load CPU blueprint decoder weights: {e}"))?
            .with_kv_mode(kv_mode),
        );
        let encoder = BlueprintPromptEncoder::load_from_dir(model_dir, |tok| {
            build_blueprint_encoder(tok, model.blueprint())
        })?;
        Self::from_model_with_kv_mode(model, encoder, max_context, kv_mode)
    }

    /// Wraps an already-loaded [`BlueprintDecoderModel<B>`] and [`BlueprintPromptEncoder`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if the session KV cache cannot be allocated.
    pub fn from_model(
        model: Arc<BlueprintDecoderModel<B>>,
        encoder: BlueprintPromptEncoder,
        max_context: usize,
    ) -> Result<Self, String> {
        let kv_mode = model.kv_mode();
        Self::from_model_with_kv_mode(model, encoder, max_context, kv_mode)
    }

    /// Wraps an already-loaded [`BlueprintDecoderModel<B>`] with an explicit [`KvQuantMode`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if the session KV cache cannot be allocated.
    pub fn from_model_with_kv_mode(
        model: Arc<BlueprintDecoderModel<B>>,
        encoder: BlueprintPromptEncoder,
        max_context: usize,
        kv_mode: KvQuantMode,
    ) -> Result<Self, String> {
        let effective_ctx = max_context
            .min(model.blueprint().max_position_embeddings)
            .max(1);
        let session = model
            .new_session_with_kv_mode(effective_ctx, SamplerConfig::default(), kv_mode)
            .map_err(|e| format!("failed to allocate blueprint KV cache: {e}"))?;
        let weight_bytes = u64::try_from(model.memory_bytes()).unwrap_or(u64::MAX);
        let kv_bytes = u64::try_from(session.kv_cache().total_bytes()).unwrap_or(u64::MAX);
        let memory_bytes = weight_bytes.saturating_add(kv_bytes);
        Ok(Self {
            model,
            session,
            encoder,
            max_context: effective_ctx,
            memory_bytes,
        })
    }

    /// Active runtime [`KvQuantMode`].
    #[must_use]
    pub const fn kv_mode(&self) -> KvQuantMode {
        self.session.kv_quant_mode()
    }

    /// Realized KV cache compression ratio vs lossless BF16.
    #[must_use]
    pub fn kv_compression_ratio(&self) -> f64 {
        self.session.kv_cache().compression_ratio_vs_bf16()
    }

    /// Total estimated device bytes held by weights and KV cache.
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
    pub fn prompt_encoder(&self) -> BlueprintPromptEncoder {
        self.encoder.clone()
    }

    /// Borrows the resident [`BlueprintDecoderModel<B>`].
    #[must_use]
    pub const fn model(&self) -> &Arc<BlueprintDecoderModel<B>> {
        &self.model
    }

    /// Underlying validated [`DecoderBlueprint`].
    #[must_use]
    pub fn blueprint(&self) -> &DecoderBlueprint {
        self.model.blueprint()
    }

    /// Executes prefill (with $O(1)$ KV prefix reuse when possible) followed by autoregressive
    /// decode, invoking `on_delta` for every completed UTF-8 text fragment.
    ///
    /// # Errors
    ///
    /// Returns [`ChatApiError`] on validation, context overflow, sampling, or GPU execution error.
    pub fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        opts: &BlueprintLmGenerationOptions,
        cancel: &AtomicBool,
        on_delta: impl FnMut(BlueprintLmDelta),
    ) -> Result<BlueprintLmGenerationResult, ChatApiError>
    where
        B: 'static,
    {
        run_token_lm_decode(self, prompt_tokens, opts, cancel, on_delta)
    }
}

impl<B: Backend + 'static> TokenLmStepper for BlueprintLmEngine<B> {
    fn encoder(&self) -> &BlueprintPromptEncoder {
        &self.encoder
    }

    fn max_context(&self) -> usize {
        self.max_context
    }

    fn seq_len(&self) -> usize {
        self.session.seq_len()
    }

    fn prefill(&mut self, prompt_tokens: &[u32]) -> Result<(Vec<f32>, usize), ChatApiError> {
        self.session
            .prefill_with_prefix_reuse_logits(prompt_tokens)
            .map_err(|e| ChatApiError::internal(format!("blueprint prefill forward failed: {e}")))
    }

    fn decode_step(&mut self, token: u32) -> Result<Vec<f32>, ChatApiError> {
        self.session
            .decode_step_logits(token)
            .map_err(|e| ChatApiError::internal(format!("blueprint decode forward failed: {e}")))
    }
}
