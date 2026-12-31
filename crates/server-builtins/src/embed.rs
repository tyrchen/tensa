//! OpenAI-compatible & multimodal vector embeddings plugin (`POST /v1/embeddings`) backed by
//! `google/embeddinggemma-2`, `Qwen3-Embedding-*`, and [`tensa_runtime::ModelManager`]
//! (`clade:DES-512`, `clade:DES-604`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tensa_embedding_gemma2::{
    EmbedInput, EmbedLoadOptions, EmbedOptions, EmbedPart, EmbeddingGemma2Model,
};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    host::{HostError, RegistrationMode},
    plugin::{CapabilityPlugin, PluginContext, PluginRegistration},
    routes::{api_error, parse_keep_alive_header},
};

#[cfg(feature = "rerank")]
pub use crate::detectors::{
    DEFAULT_QWEN3_EMBED_MAX_KV_SLOTS, Qwen3EmbedLoader, Qwen3EmbedderBackend,
};

const MIB: u64 = 1024 * 1024;
/// Default model ID advertised for `google/embeddinggemma-2`.
pub const DEFAULT_EMBED_MODEL_ID: &str = "embeddinggemma-2";
/// Official Hugging Face repository for `EmbeddingGemma 2`.
pub const EMBEDDING_GEMMA2_HF_REPO: &str = "google/embeddinggemma-2";

/// Hard DoS bounds on `POST /v1/embeddings` inputs (`AGENTS.md` Safety & Security).
const MAX_BATCH_SIZE: usize = 128;
const MAX_TEXT_BYTES: usize = 128 * 1024;
const MAX_PARTS_PER_ITEM: usize = 64;
const MAX_IMAGES_PER_ITEM: usize = 8;
const MAX_TOTAL_IMAGES: usize = 16;
const MAX_TASK_BYTES: usize = 64;
const MAX_TITLE_BYTES: usize = 1024;
const MAX_USER_BYTES: usize = 256;
const MAX_MODEL_ID_BYTES: usize = 128;
const MAX_IMAGE_URI_BYTES: usize = 24 * 1024 * 1024;
/// Maximum concurrent in-flight embedding requests allowed into the blocking GPU worker pool
/// (`AGENTS.md` concurrency cap).
const MAX_CONCURRENT_EMBED_REQUESTS: usize = 4;
const EMBED_CAPABILITIES: &[ModelCapability] = &[ModelCapability::Embed];

/// Supported OpenAI embedding response formats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EncodingFormat {
    /// JSON array of IEEE-754 `f32` values (default).
    #[default]
    Float,
    /// Standard base64 encoding of little-endian IEEE-754 `f32` bytes (OpenAI spec).
    Base64,
}

/// Image URL object inside an OpenAI multimodal content part.
#[derive(Debug, Clone, Deserialize)]
pub struct ImageUrlObject {
    /// Must be a `data:image/<subtype>;base64,<payload>` data URI (outbound HTTP(S) URLs are
    /// rejected to prevent SSRF).
    pub url: String,
}

/// One multimodal part inside a structured `input` item.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MultimodalContentPart {
    /// Text segment.
    Text {
        /// UTF-8 text content.
        text: String,
    },
    /// OpenAI-style inline data URI image.
    ImageUrl {
        /// Image URL wrapper.
        image_url: ImageUrlObject,
    },
    /// Shorthand inline base64 image.
    Image {
        /// Raw base64 or `data:image/*;base64,...` payload.
        data: String,
    },
}

/// OpenAI-compatible + multimodal `input` union for `POST /v1/embeddings`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInputField {
    /// Single UTF-8 string.
    SingleText(String),
    /// Single pre-tokenized token ID list.
    SingleTokens(Vec<u32>),
    /// Single multimodal content array.
    SingleMultimodal(Vec<MultimodalContentPart>),
    /// Batch of UTF-8 strings.
    BatchText(Vec<String>),
    /// Batch of pre-tokenized token ID lists.
    BatchTokens(Vec<Vec<u32>>),
    /// Batch of multimodal items.
    BatchMultimodal(Vec<Vec<MultimodalContentPart>>),
}

/// Request body accepted by `POST /v1/embeddings`.
#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingsRequest {
    /// Optional model ID (defaults to the first registered embedding model).
    #[serde(default)]
    pub model: Option<String>,
    /// Input text(s), token sequence(s), or multimodal part array(s).
    pub input: EmbeddingInputField,
    /// Optional Matryoshka (MRL) output dimension truncation (`1..=hidden_size`).
    #[serde(default)]
    pub dimensions: Option<usize>,
    /// Output encoding format: `"float"` (default) or `"base64"`.
    #[serde(default)]
    pub encoding_format: EncodingFormat,
    /// Optional task instruction / SentenceTransformers prompt alias.
    #[serde(default, alias = "prompt_name", alias = "promptName")]
    pub task: Option<String>,
    /// Optional document title (`"title: {title} | text: {text}"`).
    #[serde(default)]
    pub title: Option<String>,
    /// Whether to L2-normalize returned vectors (defaults to `true`).
    #[serde(default = "default_true")]
    pub normalize: bool,
    /// Optional opaque end-user identifier accepted for OpenAI SDK compatibility.
    #[serde(default)]
    pub user: Option<String>,
}

const fn default_true() -> bool {
    true
}

/// Serialized embedding vector in either JSON float array or base64 little-endian f32 format.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum EmbeddingVectorPayload {
    /// Dense `f32` array (`encoding_format = "float"`).
    Float(Vec<f32>),
    /// Base64-encoded little-endian IEEE-754 `f32` bytes (`encoding_format = "base64"`).
    Base64(String),
}

/// One element of `data` in an OpenAI `POST /v1/embeddings` response.
#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingDataItem {
    /// Always `"embedding"`.
    pub object: &'static str,
    /// Zero-based position matching the input batch.
    pub index: usize,
    /// Encoded dense vector.
    pub embedding: EmbeddingVectorPayload,
}

/// Token usage summary returned by `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingsUsage {
    /// Total input tokens encoded (including vision soft tokens).
    pub prompt_tokens: usize,
    /// Identical to `prompt_tokens` per OpenAI Embeddings API specification.
    pub total_tokens: usize,
}

/// OpenAI-compatible JSON response returned by `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingsResponse {
    /// Always `"list"`.
    pub object: &'static str,
    /// Embedding records in input order.
    pub data: Vec<EmbeddingDataItem>,
    /// Model ID that produced the embeddings.
    pub model: String,
    /// Token accounting.
    pub usage: EmbeddingsUsage,
}

/// Encodes an `f32` slice into OpenAI's little-endian IEEE-754 base64 representation.
#[must_use]
pub fn encode_f32_base64(vec: &[f32]) -> String {
    let bytes: Vec<u8> = vec.iter().flat_map(|v| v.to_le_bytes()).collect();
    BASE64_STANDARD.encode(bytes)
}

fn validate_inline_image_payload(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_IMAGE_URI_BYTES {
        return Err(format!(
            "image payload must be non-empty and <= {MAX_IMAGE_URI_BYTES} bytes"
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    if ["http://", "https://", "file://", "ftp://"]
        .iter()
        .any(|p| lower.starts_with(p))
    {
        return Err(
            "remote or filesystem image URLs are rejected for security (SSRF); pass a \
             `data:image/<type>;base64,...` data URI or raw base64 payload"
                .to_owned(),
        );
    }
    if lower.starts_with("data:") && !lower.starts_with("data:image/") {
        return Err("data URI must use an `image/*` media type".to_owned());
    }
    Ok(trimmed.to_owned())
}

fn validate_and_convert_request(
    req: &EmbeddingsRequest,
) -> Result<(Vec<EmbedInput>, EmbedOptions), String> {
    for (field, val, max) in [
        ("model", req.model.as_deref(), MAX_MODEL_ID_BYTES),
        ("task", req.task.as_deref(), MAX_TASK_BYTES),
        ("title", req.title.as_deref(), MAX_TITLE_BYTES),
        ("user", req.user.as_deref(), MAX_USER_BYTES),
    ] {
        if val.is_some_and(|s| s.len() > max) {
            return Err(format!("`{field}` exceeds {max} bytes"));
        }
    }
    if req.dimensions == Some(0) {
        return Err("`dimensions` must be >= 1".to_owned());
    }

    let mut total_images = 0_usize;
    let push_image = |raw: &str,
                      item_images: &mut usize,
                      total_images: &mut usize,
                      out: &mut Vec<EmbedPart>|
     -> Result<(), String> {
        *item_images += 1;
        *total_images += 1;
        if *item_images > MAX_IMAGES_PER_ITEM || *total_images > MAX_TOTAL_IMAGES {
            return Err(format!(
                "image count exceeds limit ({MAX_IMAGES_PER_ITEM}/item, {MAX_TOTAL_IMAGES}/batch)"
            ));
        }
        out.push(EmbedPart::ImageBase64(validate_inline_image_payload(raw)?));
        Ok(())
    };
    let convert_parts = |parts: &[MultimodalContentPart],
                         total_images: &mut usize|
     -> Result<EmbedInput, String> {
        if parts.is_empty() || parts.len() > MAX_PARTS_PER_ITEM {
            return Err(format!(
                "multimodal input item part count must be in 1..={MAX_PARTS_PER_ITEM}, got {}",
                parts.len()
            ));
        }
        let mut out = Vec::with_capacity(parts.len());
        let (mut item_text_bytes, mut item_images) = (0_usize, 0_usize);
        for part in parts {
            match part {
                MultimodalContentPart::Text { text } => {
                    item_text_bytes = item_text_bytes.saturating_add(text.len());
                    if item_text_bytes > MAX_TEXT_BYTES {
                        return Err(format!("input text exceeds maximum {MAX_TEXT_BYTES} bytes"));
                    }
                    out.push(EmbedPart::Text(text.clone()));
                }
                MultimodalContentPart::ImageUrl {
                    image_url: ImageUrlObject { url: raw },
                }
                | MultimodalContentPart::Image { data: raw } => {
                    push_image(raw, &mut item_images, total_images, &mut out)?;
                }
            }
        }
        Ok(EmbedInput::Multimodal(out))
    };

    let check_batch = |len: usize| -> Result<(), String> {
        if len == 0 || len > MAX_BATCH_SIZE {
            return Err(format!(
                "input batch size must be in 1..={MAX_BATCH_SIZE}, got {len}"
            ));
        }
        Ok(())
    };
    let check_text = |s: &String| -> Result<EmbedInput, String> {
        (s.len() <= MAX_TEXT_BYTES)
            .then(|| EmbedInput::Text(s.clone()))
            .ok_or_else(|| format!("input text exceeds maximum {MAX_TEXT_BYTES} bytes"))
    };
    let check_tokens = |ids: &Vec<u32>| -> Result<EmbedInput, String> {
        (!ids.is_empty() && ids.len() <= tensa_embedding_gemma2::MAX_SEQ_LEN)
            .then(|| EmbedInput::Tokens(ids.clone()))
            .ok_or_else(|| {
                format!(
                    "token input length must be in 1..={}, got {}",
                    tensa_embedding_gemma2::MAX_SEQ_LEN,
                    ids.len()
                )
            })
    };

    let inputs = match &req.input {
        EmbeddingInputField::SingleText(s) => vec![check_text(s)?],
        EmbeddingInputField::BatchText(list) => {
            check_batch(list.len())?;
            list.iter().map(check_text).collect::<Result<Vec<_>, _>>()?
        }
        EmbeddingInputField::SingleTokens(ids) => vec![check_tokens(ids)?],
        EmbeddingInputField::BatchTokens(lists) => {
            check_batch(lists.len())?;
            lists
                .iter()
                .map(check_tokens)
                .collect::<Result<Vec<_>, _>>()?
        }
        EmbeddingInputField::SingleMultimodal(parts) => {
            vec![convert_parts(parts, &mut total_images)?]
        }
        EmbeddingInputField::BatchMultimodal(items) => {
            check_batch(items.len())?;
            items
                .iter()
                .map(|p| convert_parts(p, &mut total_images))
                .collect::<Result<Vec<_>, _>>()?
        }
    };

    Ok((
        inputs,
        EmbedOptions {
            dimensions: req.dimensions,
            normalize: req.normalize,
            task: req.task.clone(),
            title: req.title.clone(),
        },
    ))
}

/// GPU-resident `EmbeddingGemma 2` model managed by [`ModelManager`].
pub struct LoadedEmbeddingGemma2 {
    model: Option<Arc<EmbeddingGemma2Model<tensa::DefaultBackend>>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    runtime_metadata: BTreeMap<String, String>,
}

impl fmt::Debug for LoadedEmbeddingGemma2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedEmbeddingGemma2")
            .field("model_id", &self.model_id)
            .field("loaded", &self.model.is_some())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl Drop for LoadedEmbeddingGemma2 {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.model.take();
        });
    }
}

impl LoadedModel for LoadedEmbeddingGemma2 {
    fn capabilities(&self) -> &[ModelCapability] {
        EMBED_CAPABILITIES
    }
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }
    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        self.runtime_metadata.clone()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand loader for `google/embeddinggemma-2`.
#[derive(Debug)]
pub struct EmbeddingGemma2Loader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    load_vision: bool,
}

impl EmbeddingGemma2Loader {
    /// Creates a new on-demand `EmbeddingGemma 2` loader.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        load_vision: bool,
    ) -> Self {
        Self {
            backend,
            model_dir,
            load_vision,
        }
    }
}

impl ModelLoader for EmbeddingGemma2Loader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let mut load_opts = EmbedLoadOptions::default();
        load_opts.load_vision = self.load_vision;
        let model =
            EmbeddingGemma2Model::load(Arc::clone(&self.backend), &self.model_dir, load_opts)
                .map_err(|err| RuntimeError::LoadFailed {
                    id: desc.id.clone(),
                    reason: err.to_string(),
                })?;
        let memory_bytes = model.memory_bytes() as u64;
        let vis = if self.load_vision {
            "enabled"
        } else {
            "disabled"
        };
        Ok(Box::new(LoadedEmbeddingGemma2 {
            model: Some(Arc::new(model)),
            backend: Arc::clone(&self.backend),
            model_id: desc.id.clone(),
            memory_bytes,
            runtime_metadata: BTreeMap::from([("vision".to_owned(), vis.to_owned())]),
        }))
    }
}

/// Output produced by any [`TextEmbedBackend`] serving `POST /v1/embeddings` (`clade:DES-604`).
#[derive(Debug, Clone)]
pub struct TextEmbedBatch {
    /// Dense float embedding vectors in input order.
    pub embeddings: Vec<Vec<f32>>,
    /// Total input tokens encoded across the batch.
    pub prompt_tokens: usize,
}

/// Object-safe synchronous embedding backend for multi-backend `POST /v1/embeddings` routing
/// (e.g. `Qwen3-Embedding-*` alongside `EmbeddingGemma 2`, `clade:DES-604`).
pub trait TextEmbedBackend: fmt::Debug + Send + Sync + 'static {
    /// Encodes a validated batch of inputs using `opts`.
    ///
    /// # Errors
    /// Returns a human-readable error if the input kind is unsupported or inference fails.
    fn embed_batch(
        &self,
        inputs: &[EmbedInput],
        opts: &EmbedOptions,
    ) -> Result<TextEmbedBatch, String>;

    /// Approximate GPU or host memory footprint in bytes.
    fn memory_bytes(&self) -> u64;

    /// Optional runtime metadata reported via `/v1/runtime/models`.
    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::new()
    }
}

/// Resident text-embedding model (wrapping [`TextEmbedBackend`], such as `Qwen3-Embedding-*`)
/// managed by [`ModelManager`] alongside [`LoadedEmbeddingGemma2`].
#[derive(Debug)]
pub struct Qwen3EmbedModel {
    backend: Option<Arc<dyn TextEmbedBackend>>,
    gpu_backend: Option<Arc<tensa::DefaultBackend>>,
    model_id: String,
    memory_bytes: u64,
    runtime_metadata: BTreeMap<String, String>,
}

impl Qwen3EmbedModel {
    /// Wraps any [`TextEmbedBackend`] (including mock backends in tests) as a [`LoadedModel`].
    #[must_use]
    pub fn new(model_id: impl Into<String>, backend: Arc<dyn TextEmbedBackend>) -> Self {
        Self {
            memory_bytes: backend.memory_bytes(),
            runtime_metadata: backend.runtime_metadata(),
            backend: Some(backend),
            gpu_backend: None,
            model_id: model_id.into(),
        }
    }

    /// Wraps a GPU-backed [`TextEmbedBackend`] so dropping drains the backend autorelease pool.
    #[must_use]
    pub fn with_gpu_backend(
        model_id: impl Into<String>,
        backend: Arc<dyn TextEmbedBackend>,
        gpu_backend: Arc<tensa::DefaultBackend>,
    ) -> Self {
        let mut loaded = Self::new(model_id, backend);
        loaded.gpu_backend = Some(gpu_backend);
        loaded
    }

    /// Returns the registered model ID.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    fn backend(&self) -> Option<Arc<dyn TextEmbedBackend>> {
        self.backend.as_ref().map(Arc::clone)
    }
}

impl Drop for Qwen3EmbedModel {
    fn drop(&mut self) {
        if let Some(ref gpu) = self.gpu_backend {
            gpu.with_autoreleasepool(|| {
                let _ = self.backend.take();
            });
        } else {
            let _ = self.backend.take();
        }
    }
}

impl LoadedModel for Qwen3EmbedModel {
    fn capabilities(&self) -> &[ModelCapability] {
        EMBED_CAPABILITIES
    }
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }
    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        self.runtime_metadata.clone()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Builds the `/v1` sub-router exposing `POST /embeddings` across all registered embedding
/// backends (`EmbeddingGemma 2` and `Qwen3-Embedding-*`).
pub(crate) fn build_embed_v1_router(
    models: ModelManager,
    default_model_id: Option<String>,
    default_keep_alive_s: u64,
) -> Router {
    Router::new()
        .route("/embeddings", post(post_embeddings))
        .with_state(EmbedRouterState {
            models,
            default_model_id,
            default_keep_alive_s,
            worker_semaphore: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_EMBED_REQUESTS)),
        })
}

#[derive(Debug, Clone)]
struct EmbedRouterState {
    models: ModelManager,
    default_model_id: Option<String>,
    default_keep_alive_s: u64,
    worker_semaphore: Arc<tokio::sync::Semaphore>,
}

enum EmbedBackendHandle {
    Gemma(Arc<EmbeddingGemma2Model<tensa::DefaultBackend>>),
    Text(Arc<dyn TextEmbedBackend>),
}

async fn post_embeddings(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<EmbedRouterState>,
    headers: HeaderMap,
    Json(req): Json<EmbeddingsRequest>,
) -> Response {
    let (inputs, opts) = match validate_and_convert_request(&req) {
        Ok(parsed) => parsed,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let Some(requested_id) =
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| state.default_model_id.clone())
            .or_else(|| {
                state
                    .models
                    .list_models()
                    .into_iter()
                    .find(|m| {
                        matches!(
                            m.descriptor.family.as_str(),
                            "embedding-gemma2" | "qwen3-embedding"
                        )
                    })
                    .map(|m| m.descriptor.id)
            })
    else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_not_available",
            "no embedding model is cached locally; run `tensa pull embeddinggemma-2` or pass \
             `--embed-model-dir <DIR>` to `tensa serve`",
        );
    };
    let Ok(permit) = state.worker_semaphore.clone().acquire_owned().await else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "embedding worker pool is shutting down",
        );
    };
    let keep_alive = parse_keep_alive_header(&headers).or_else(|| {
        catalog
            .is_none()
            .then(|| std::time::Duration::from_secs(state.default_keep_alive_s))
    });
    let lease = match state
        .models
        .acquire(
            &requested_id,
            AcquireOptions {
                keep_alive,
                pin: false,
            },
        )
        .await
    {
        Ok(lease) => lease,
        Err(err) => return tensa_server::routes::error_response(err),
    };

    let backend_handle = if let Some(loaded) = lease.downcast_ref::<LoadedEmbeddingGemma2>() {
        loaded
            .model
            .as_ref()
            .map(Arc::clone)
            .map(EmbedBackendHandle::Gemma)
    } else if let Some(loaded) = lease.downcast_ref::<Qwen3EmbedModel>() {
        loaded.backend().map(EmbedBackendHandle::Text)
    } else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{requested_id}` does not support /v1/embeddings"),
        );
    };
    let Some(backend_handle) = backend_handle else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            format!("model `{requested_id}` is unloading"),
        );
    };

    let encoding_format = req.encoding_format;
    let result = tokio::task::spawn_blocking(move || {
        let (_permit, _lease) = (permit, lease);
        match backend_handle {
            EmbedBackendHandle::Gemma(model) => model
                .embed_batch(&inputs, &opts)
                .map(|b| TextEmbedBatch {
                    embeddings: b.embeddings,
                    prompt_tokens: b.prompt_tokens,
                })
                .map_err(|e| e.to_string()),
            EmbedBackendHandle::Text(backend) => backend.embed_batch(&inputs, &opts),
        }
    })
    .await;

    match result {
        Ok(Ok(batch)) => {
            let data = batch
                .embeddings
                .into_iter()
                .enumerate()
                .map(|(index, vec)| EmbeddingDataItem {
                    object: "embedding",
                    index,
                    embedding: match encoding_format {
                        EncodingFormat::Float => EmbeddingVectorPayload::Float(vec),
                        EncodingFormat::Base64 => {
                            EmbeddingVectorPayload::Base64(encode_f32_base64(&vec))
                        }
                    },
                })
                .collect();
            let usage = EmbeddingsUsage {
                prompt_tokens: batch.prompt_tokens,
                total_tokens: batch.prompt_tokens,
            };
            (
                StatusCode::OK,
                Json(EmbeddingsResponse {
                    object: "list",
                    data,
                    model: requested_id,
                    usage,
                }),
            )
                .into_response()
        }
        Ok(Err(err)) => api_error(StatusCode::BAD_REQUEST, "invalid_request_error", err),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("embedding worker failed: {err}"),
        ),
    }
}

/// Resolves the Hugging Face hub cache root using the same precedence as `tensa pull`:
/// `HF_HUB_CACHE` > `$HF_HOME/hub` > `$HOME/.cache/huggingface/hub`.
fn resolve_hf_hub_cache_dir(
    hf_hub_cache: Option<std::ffi::OsString>,
    hf_home: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
) -> Option<PathBuf> {
    hf_hub_cache
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            hf_home
                .filter(|v| !v.is_empty())
                .map(|p| PathBuf::from(p).join("hub"))
        })
        .or_else(|| {
            home.filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        })
}

/// Resolves the newest cached Hugging Face snapshot for `google/embeddinggemma-2`.
#[allow(clippy::disallowed_methods)]
fn find_cached_embed_snapshot(repo_id: &str) -> Option<PathBuf> {
    let hub = resolve_hf_hub_cache_dir(
        std::env::var_os("HF_HUB_CACHE"),
        std::env::var_os("HF_HOME"),
        std::env::var_os("HOME"),
    )?;
    let snapshots = hub
        .join(format!("models--{}", repo_id.replace('/', "--")))
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_complete_embed_dir(p))
        .collect();
    dirs.sort();
    dirs.pop()
}

pub(crate) fn is_complete_embed_dir(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join("config.json").is_file()
        && dir.join("tokenizer.json").is_file()
        && (dir.join("model.safetensors").is_file()
            || dir.join("model.safetensors.index.json").is_file())
}

/// Open-Closed [`CapabilityPlugin`] registering `google/embeddinggemma-2` and mounting
/// `POST /v1/embeddings` (`clade:DES-512`).
#[derive(Debug)]
pub struct EmbeddingGemma2Plugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
    load_vision: bool,
}

impl EmbeddingGemma2Plugin {
    /// Creates a new `EmbeddingGemma 2` plugin with optional explicit checkpoint directory.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: Option<PathBuf>,
        model_id: String,
        load_vision: bool,
    ) -> Self {
        Self {
            backend,
            model_dir,
            model_id,
            load_vision,
        }
    }
}

impl CapabilityPlugin for EmbeddingGemma2Plugin {
    fn name(&self) -> &'static str {
        "embedding-gemma2"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        self.register_with(ctx, RegistrationMode::Serve)
            .map(Some)
            .map_err(|err| err.to_string())
    }
}

impl EmbeddingGemma2Plugin {
    pub(crate) fn register_with(
        &self,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        let resolved_dir = self
            .model_dir
            .clone()
            .or_else(|| find_cached_embed_snapshot(EMBEDDING_GEMMA2_HF_REPO));

        let default_model_id = if let Some(dir) = resolved_dir {
            let loader = Arc::new(EmbeddingGemma2Loader::new(
                Arc::clone(&self.backend),
                dir.clone(),
                self.load_vision,
            ));
            crate::adapters::insert_model(
                ctx.models,
                ModelDescriptor {
                    id: self.model_id.clone(),
                    family: "embedding-gemma2".to_owned(),
                    capabilities: EMBED_CAPABILITIES.to_vec(),
                    estimated_bytes: if self.load_vision { 950 } else { 600 } * MIB,
                    source_path: Some(dir),
                    default_keep_alive_s: Some(ctx.default_keep_alive_s),
                },
                loader,
            )?;
            Some(self.model_id.clone())
        } else {
            None
        };

        // Always mount `POST /v1/embeddings` so callers receive a structured JSON 503 with
        // installation instructions when no embedding model is cached locally yet.
        Ok(PluginRegistration {
            registered_models: default_model_id.iter().cloned().collect(),
            advertised_capabilities: if default_model_id.is_some() {
                vec!["embed".to_owned()]
            } else {
                Vec::new()
            },
            v1_router: (mode != RegistrationMode::Additional).then(|| {
                build_embed_v1_router(
                    ctx.models.clone(),
                    default_model_id,
                    ctx.default_keep_alive_s,
                )
            }),
            ..PluginRegistration::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::{
        body::{Body, to_bytes},
        http::{Request, StatusCode},
    };
    use tensa_runtime::{MemoryDriver, ModelManager, RuntimeConfig};
    use tower::ServiceExt;

    use super::*;

    #[derive(Debug)]
    struct DummyDriver;
    impl MemoryDriver for DummyDriver {
        fn device_name(&self) -> String {
            "TestGPU".to_owned()
        }
        fn device_kind(&self) -> tensa_core::DeviceKind {
            tensa_core::DeviceKind::Metal
        }
        fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
            None
        }
        fn recommended_max_working_set_bytes(&self) -> u64 {
            16 * 1024 * 1024 * 1024
        }
        fn current_allocated_bytes(&self) -> u64 {
            0
        }
        fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
            f();
        }
    }

    async fn post_embed(router: Router, body: &str) -> (StatusCode, String) {
        let resp = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_owned()))
                    .expect("req"),
            )
            .await
            .expect("call");
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 64 * 1024).await.expect("bytes");
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    #[test]
    fn test_should_parse_openai_text_tokens_multimodal_and_reject_ssrf() {
        let parse =
            |v: serde_json::Value| serde_json::from_value::<EmbeddingsRequest>(v).expect("parse");

        let (inputs, opts) = validate_and_convert_request(&parse(serde_json::json!({
            "model": "embeddinggemma-2",
            "input": "Costco receipt",
            "dimensions": 256,
            "task": "query"
        })))
        .expect("valid single");
        assert_eq!(inputs.len(), 1);
        assert_eq!(opts.dimensions, Some(256));
        assert_eq!(opts.task.as_deref(), Some("query"));
        assert!(opts.normalize);

        let batch_req = parse(
            serde_json::json!({"input": ["one", "two", "three"], "encoding_format": "base64"}),
        );
        assert_eq!(batch_req.encoding_format, EncodingFormat::Base64);
        assert_eq!(
            validate_and_convert_request(&batch_req)
                .expect("batch")
                .0
                .len(),
            3
        );

        let mm_req = parse(serde_json::json!({"input": [
            {"type": "text", "text": "a receipt photo"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]}));
        assert_eq!(
            validate_and_convert_request(&mm_req).expect("mm").0.len(),
            1
        );

        let ssrf_err = validate_and_convert_request(&parse(serde_json::json!({"input": [
            {"type": "image_url", "image_url": {"url": "https://169.254.169.254/latest/meta-data/"}}
        ]})))
        .expect_err("must reject remote URL");
        assert!(ssrf_err.contains("SSRF"), "unexpected error: {ssrf_err}");

        let big: Vec<String> = (0..=MAX_BATCH_SIZE).map(|i| format!("item {i}")).collect();
        let too_many_parts: Vec<_> = (0..=MAX_PARTS_PER_ITEM)
            .map(|_| serde_json::json!({"type": "text", "text": ""}))
            .collect();
        let too_many_tokens = vec![2_u32; tensa_embedding_gemma2::MAX_SEQ_LEN + 1];
        for invalid in [
            serde_json::json!({"input": "hello", "dimensions": 0}),
            serde_json::json!({"input": big}),
            serde_json::json!({"input": too_many_parts}),
            serde_json::json!({"input": too_many_tokens}),
        ] {
            assert!(validate_and_convert_request(&parse(invalid)).is_err());
        }
    }

    #[test]
    fn test_should_encode_base64_f32_and_resolve_hf_hub_cache() {
        use std::ffi::OsString;
        let vec = [1.0_f32, -0.5_f32, 0.25_f32];
        let decoded = BASE64_STANDARD
            .decode(encode_f32_base64(&vec))
            .expect("b64");
        let roundtrip: Vec<f32> = decoded
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(roundtrip, vec);

        let s = OsString::from;
        for (hub, hf, home, expected) in [
            (
                Some(s("/custom/hub")),
                Some(s("/hf")),
                Some(s("/u")),
                Some("/custom/hub"),
            ),
            (None, Some(s("/hf")), Some(s("/u")), Some("/hf/hub")),
            (None, None, Some(s("/u")), Some("/u/.cache/huggingface/hub")),
            (None, None, None, None),
        ] {
            assert_eq!(
                resolve_hf_hub_cache_dir(hub, hf, home),
                expected.map(PathBuf::from)
            );
        }
    }

    #[derive(Debug)]
    struct MockQwen3Embed;
    impl TextEmbedBackend for MockQwen3Embed {
        fn embed_batch(
            &self,
            inputs: &[EmbedInput],
            opts: &EmbedOptions,
        ) -> Result<TextEmbedBatch, String> {
            let dim = opts.dimensions.unwrap_or(4);
            let mut embeddings = Vec::with_capacity(inputs.len());
            let mut prompt_tokens = 0_usize;
            for item in inputs {
                let (toks, val) = match item {
                    EmbedInput::Text(s) => (s.split_whitespace().count().max(1), s.len() as f32),
                    EmbedInput::Tokens(ids) => (ids.len(), ids.len() as f32),
                    EmbedInput::Multimodal(_) => return Err("text or tokens only".to_owned()),
                };
                prompt_tokens += toks;
                embeddings.push(vec![val; dim]);
            }
            Ok(TextEmbedBatch {
                embeddings,
                prompt_tokens,
            })
        }
        fn memory_bytes(&self) -> u64 {
            64 * 1024 * 1024
        }
    }
    impl ModelLoader for MockQwen3Embed {
        fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
            Ok(Box::new(Qwen3EmbedModel::new(
                desc.id.clone(),
                Arc::new(Self),
            )))
        }
    }

    #[tokio::test]
    async fn test_should_return_503_when_no_model_and_route_qwen3_embed_model() {
        let empty = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
        let (s, text) = post_embed(
            build_embed_v1_router(empty, None, 300),
            r#"{"input":"hello"}"#,
        )
        .await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
        assert!(text.contains("embeddinggemma-2"), "body={text}");

        let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
        models.register_model(
            ModelDescriptor {
                id: "qwen3-embedding-0.6b".to_owned(),
                family: "qwen3-embedding".to_owned(),
                capabilities: EMBED_CAPABILITIES.to_vec(),
                estimated_bytes: 64 * 1024 * 1024,
                source_path: None,
                default_keep_alive_s: Some(300),
            },
            Arc::new(MockQwen3Embed),
        );
        let router = build_embed_v1_router(models, None, 300);

        let (status, raw) = post_embed(
            router.clone(),
            r#"{"model":"qwen3-embedding-0.6b","input":["hello","world wide"],"dimensions":3}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let body: serde_json::Value = serde_json::from_str(&raw).expect("json");
        assert_eq!(body["model"], "qwen3-embedding-0.6b");
        assert_eq!(body["data"].as_array().map(Vec::len), Some(2));
        assert_eq!(
            body["data"][0]["embedding"],
            serde_json::json!([5.0, 5.0, 5.0])
        );
        assert_eq!(body["usage"]["prompt_tokens"], 3);
        assert_eq!(
            post_embed(router, r#"{"input":"fallback"}"#).await.0,
            StatusCode::OK
        );
    }
}
