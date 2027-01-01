//! Native MLA-LM (`deepseek_v2`, `deepseek_v3`, `moonlight`) absorbed Multi-Head Latent
//! Attention + DeepSeekMoE chat server backend integrated with [`tensa_runtime::ModelManager`]
//! and [`crate::chat_runtime`] (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]

pub mod engine;

use std::{collections::BTreeMap, path::PathBuf, sync::Arc, time::Duration};

use tensa_core::Backend;
use tensa_runtime::{
    LoadedModel, ModelDescriptor, ModelLoader, Result as RuntimeResult, RuntimeError,
};

pub use self::engine::{
    MlaLmDelta, MlaLmEngine, MlaLmGenerationOptions, MlaLmGenerationResult, MlaLmMessage,
    MlaLmPromptEncoder, MlaLmRole,
};
pub use crate::chat_runtime::token_lm::TokenLmExecutor as MlaLmExecutor;
use crate::chat_runtime::{
    ChatApiError, ChatBoxFuture,
    token_lm::{
        DirectTokenLmExecutor, LoadedTokenLmModel, TokenLmAppState, TokenLmChatInput,
        TokenLmCompletionInput, TokenLmFamily, TokenLmStreamEvent, record_token_lm_generation,
    },
};

/// Default maximum HTTP request body size for MLA-LM chat requests (16 MiB).
pub const DEFAULT_MLA_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum logical context window when not explicitly configured.
pub const DEFAULT_MLA_MAX_CONTEXT: usize = 32_768;

/// Boxed `Send` future returned by object-safe [`MlaLmExecutor`] methods.
pub type BoxFuture<'a, T> = ChatBoxFuture<'a, T>;
/// Structured API error matching OpenAI and Anthropic JSON error envelopes.
pub type MlaLmApiError = ChatApiError;
/// Chat generation request payload passed to [`MlaLmExecutor`].
pub type MlaLmChatInput = TokenLmChatInput;
/// Raw text completion request payload passed to [`MlaLmExecutor`].
pub type MlaLmCompletionInput = TokenLmCompletionInput;
/// Streaming event sent from the inference worker to the HTTP SSE responder.
pub type MlaLmStreamEvent = TokenLmStreamEvent;

crate::define_family_metrics!(MlaLmFamily, MlaLmMetrics, "mla_lm");

impl TokenLmFamily for MlaLmFamily {
    const FAMILY_SLUG: &'static str = "mla-lm";
    const LABEL: &'static str = "MLA-LM";
    type GpuEngine = MlaLmEngine<tensa::DefaultBackend>;

    fn matches_model(model_id: &str, requested: &str) -> bool {
        let trimmed = requested.trim();
        if trimmed == model_id {
            return true;
        }
        let lower = trimmed.to_ascii_lowercase();
        lower == "mla-lm"
            || lower.starts_with("deepseek-v2")
            || lower.starts_with("deepseek-v3")
            || lower.starts_with("deepseek-r1")
            || lower.starts_with("moonlight")
    }
}

impl MlaLmMetrics {
    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, res: &MlaLmGenerationResult, elapsed: Duration) {
        record_token_lm_generation(self, res, elapsed);
    }
}

/// GPU-resident MLA-LM chat model managed by [`tensa_runtime::ModelManager`].
pub type LoadedMlaLmModel = LoadedTokenLmModel<MlaLmFamily>;

/// Direct backend-generic [`MlaLmExecutor`] wrapping a resident [`MlaLmEngine<B>`].
pub type DirectMlaLmExecutor<B> = DirectTokenLmExecutor<MlaLmEngine<B>, MlaLmFamily>;

/// Shared application state attached to `tensa-server` for MLA-LM chat endpoints.
pub type MlaLmAppState = TokenLmAppState<MlaLmFamily>;

/// On-demand [`ModelLoader`] loading an absorbed MLA-LM checkpoint onto [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct MlaLmModelLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    max_context: usize,
    metrics: Arc<MlaLmMetrics>,
}

impl MlaLmModelLoader {
    /// Creates an on-demand loader for `model_dir`.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        max_context: usize,
        metrics: Arc<MlaLmMetrics>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            max_context,
            metrics,
        }
    }
}

impl ModelLoader for MlaLmModelLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let engine = self
            .backend
            .with_autoreleasepool(|| {
                MlaLmEngine::load(Arc::clone(&self.backend), &model_dir, self.max_context)
            })
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason,
            })?;
        let memory_bytes = engine.resident_bytes();
        let cfg = engine.config();
        let mut runtime_metadata = BTreeMap::new();
        runtime_metadata.insert("model_type".to_owned(), cfg.model_type.clone());
        runtime_metadata.insert("kv_lora_rank".to_owned(), cfg.kv_lora_rank.to_string());
        runtime_metadata.insert("max_ctx".to_owned(), engine.max_context().to_string());
        runtime_metadata.insert(
            "n_routed_experts".to_owned(),
            cfg.n_routed_experts.to_string(),
        );
        Ok(Box::new(LoadedMlaLmModel::new(
            engine,
            Arc::clone(&self.backend),
            Arc::clone(&self.metrics),
            model_id,
            memory_bytes,
            runtime_metadata,
        )))
    }
}
