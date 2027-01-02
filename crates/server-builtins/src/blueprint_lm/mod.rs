//! Native declarative CausalLM (`llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `mixtral`,
//! `glm4`, `chatglm`, `gemma2`, `gemma3`) chat server backend powered by
//! [`tensa_model_kit::BlueprintDecoderModel`] and [`crate::chat_runtime`].
#![forbid(unsafe_code)]

pub mod batch_runner;
pub mod batch_service;
pub mod engine;
pub mod kv_mode;
pub mod vlm_adapter;
pub mod vlm_engine;
pub mod vlm_service;

use std::{collections::BTreeMap, path::PathBuf, sync::Arc, time::Duration};

use tensa::ops::LoadTimeQuantBits;
use tensa_core::Backend;
use tensa_model_kit::KvQuantMode;
use tensa_runtime::{
    LoadedModel, ModelDescriptor, ModelLoader, Result as RuntimeResult, RuntimeError,
};

pub use self::{
    batch_runner::{
        BlueprintBatchRunner, BlueprintVlmBatchRunner, DEFAULT_BLUEPRINT_MAX_BATCH_SEQS,
    },
    batch_service::{
        ContinuousBlueprintLmModelLoader, DirectBlueprintLmExecutor,
        LoadedContinuousBlueprintLmModel, OnDemandContinuousBlueprintLmExecutor,
    },
    engine::{
        BlueprintLmDelta, BlueprintLmEngine, BlueprintLmGenerationOptions,
        BlueprintLmGenerationResult, BlueprintLmMessage, BlueprintLmRole, BlueprintPromptEncoder,
    },
    kv_mode::{
        BlueprintKvHealthContributor, default_kv_quant_mode, from_kv_quant_mode,
        set_default_kv_quant_mode, to_kv_quant_mode,
    },
    vlm_adapter::{BLUEPRINT_VLM_CAPABILITY_GROUP, BlueprintVlm, BlueprintVlmChatBackend},
    vlm_engine::{
        BlueprintVlmEngine, BlueprintVlmMessage, BlueprintVlmPart,
        DEFAULT_BLUEPRINT_VLM_MAX_BODY_BYTES, MAX_VLM_IMAGE_BASE64_CHARS,
        MAX_VLM_IMAGE_DECODED_BYTES, MAX_VLM_IMAGE_EDGE, MAX_VLM_IMAGE_PIXELS,
        MAX_VLM_IMAGES_PER_REQUEST, OwnedRgbImage, decode_inline_image_uri,
        validate_vlm_inline_image,
    },
    vlm_service::{
        BlueprintVlmAppState, BlueprintVlmChatInput, BlueprintVlmExecutor, BlueprintVlmMetrics,
        BlueprintVlmModelLoader, DirectBlueprintVlmExecutor, LoadedBlueprintVlmModel,
    },
};
pub use crate::chat_runtime::token_lm::TokenLmExecutor as BlueprintLmExecutor;
use crate::chat_runtime::{
    ChatApiError, ChatBoxFuture,
    token_lm::{
        LoadedTokenLmModel, TokenLmAppState, TokenLmChatInput, TokenLmCompletionInput,
        TokenLmFamily, TokenLmStreamEvent, record_token_lm_generation,
    },
};

/// Default maximum HTTP request body size for Blueprint LM chat requests (16 MiB).
pub const DEFAULT_BLUEPRINT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum logical context window when not explicitly configured.
pub const DEFAULT_BLUEPRINT_MAX_CONTEXT: usize = 32_768;

/// Boxed `Send` future returned by object-safe [`BlueprintLmExecutor`] methods.
pub type BoxFuture<'a, T> = ChatBoxFuture<'a, T>;
/// Structured API error matching OpenAI and Anthropic JSON error envelopes.
pub type BlueprintLmApiError = ChatApiError;
/// Chat generation request payload passed to [`BlueprintLmExecutor`].
pub type BlueprintLmChatInput = TokenLmChatInput;
/// Raw text completion request payload passed to [`BlueprintLmExecutor`].
pub type BlueprintLmCompletionInput = TokenLmCompletionInput;
/// Streaming event sent from the inference worker to the HTTP SSE responder.
pub type BlueprintLmStreamEvent = TokenLmStreamEvent;

crate::define_family_metrics!(BlueprintLmFamily, BlueprintLmMetrics, "blueprint_lm");

impl TokenLmFamily for BlueprintLmFamily {
    const FAMILY_SLUG: &'static str = "blueprint-lm";
    const LABEL: &'static str = "Blueprint LM";
    type GpuEngine = BlueprintLmEngine<tensa::DefaultBackend>;

    fn matches_model(model_id: &str, requested: &str) -> bool {
        let trimmed = requested.trim();
        trimmed == model_id || trimmed.eq_ignore_ascii_case("blueprint-lm")
    }
}

impl BlueprintLmMetrics {
    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, res: &BlueprintLmGenerationResult, elapsed: Duration) {
        record_token_lm_generation(self, res, elapsed);
    }
}

/// GPU-resident Blueprint LM chat model managed by [`tensa_runtime::ModelManager`].
pub type LoadedBlueprintLmModel = LoadedTokenLmModel<BlueprintLmFamily>;

/// Shared application state attached to `tensa-server` for Blueprint LM chat endpoints.
pub type BlueprintLmAppState = TokenLmAppState<BlueprintLmFamily>;

/// On-demand [`ModelLoader`] loading a declarative Blueprint LM checkpoint onto
/// [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct BlueprintLmModelLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    max_context: usize,
    default_quant: LoadTimeQuantBits,
    kv_mode: KvQuantMode,
    metrics: Arc<BlueprintLmMetrics>,
}

impl BlueprintLmModelLoader {
    /// Creates an on-demand loader for `model_dir`.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        max_context: usize,
        default_quant: LoadTimeQuantBits,
        metrics: Arc<BlueprintLmMetrics>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            max_context,
            default_quant,
            kv_mode: default_kv_quant_mode(),
            metrics,
        }
    }

    /// Overrides the runtime [`KvQuantMode`] used when allocating the KV cache.
    #[must_use]
    pub const fn with_kv_mode(mut self, kv_mode: KvQuantMode) -> Self {
        self.kv_mode = kv_mode;
        self
    }
}

impl ModelLoader for BlueprintLmModelLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let engine = self
            .backend
            .with_autoreleasepool(|| {
                BlueprintLmEngine::load_gpu_with_kv_mode(
                    Arc::clone(&self.backend),
                    &model_dir,
                    self.max_context,
                    self.default_quant,
                    self.kv_mode,
                )
            })
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason,
            })?;
        let memory_bytes = engine.resident_bytes();
        let bp = engine.blueprint();
        let mut runtime_metadata = BTreeMap::new();
        runtime_metadata.insert("engine".to_owned(), "tensa-model-kit-blueprint".to_owned());
        runtime_metadata.insert("model_type".to_owned(), bp.model_type.clone());
        runtime_metadata.insert("family".to_owned(), format!("{:?}", bp.family));
        runtime_metadata.insert("layers".to_owned(), bp.num_layers().to_string());
        runtime_metadata.insert("max_ctx".to_owned(), engine.max_context().to_string());
        runtime_metadata.insert(
            "kvCacheMode".to_owned(),
            engine.kv_mode().as_str().to_owned(),
        );
        runtime_metadata.insert(
            "kvCompressionRatio".to_owned(),
            format!("{:.2}x", engine.kv_compression_ratio()),
        );
        Ok(Box::new(LoadedBlueprintLmModel::new(
            engine,
            Arc::clone(&self.backend),
            Arc::clone(&self.metrics),
            model_id,
            memory_bytes,
            runtime_metadata,
        )))
    }
}
