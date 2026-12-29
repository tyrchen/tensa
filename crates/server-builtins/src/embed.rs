//! OpenAI-compatible & multimodal vector embeddings plugin (`POST /v1/embeddings`) backed by
//! `google/embeddinggemma-2` and [`tensa_runtime::ModelManager`] (`clade:DES-512`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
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
    /// Text segment (`{"type": "text", "text": "..."}`).
    Text {
        /// UTF-8 text content.
        text: String,
    },
    /// OpenAI-style inline data URI image (`{"type": "image_url", "image_url": {"url":
    /// "data:image/..."}}`).
    ImageUrl {
        /// Image URL wrapper.
        image_url: ImageUrlObject,
    },
    /// Shorthand inline base64 image (`{"type": "image", "data": "..."}`).
    Image {
        /// Raw base64 or `data:image/*;base64,...` payload.
        data: String,
    },
}

/// OpenAI-compatible + multimodal `input` union for `POST /v1/embeddings`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInputField {
    /// Single UTF-8 string (`"hello world"`).
    SingleText(String),
    /// Single pre-tokenized token ID list (`[2, 17534, 1]`).
    SingleTokens(Vec<u32>),
    /// Single multimodal content array (`[{"type": "text", ...}, {"type": "image_url", ...}]`).
    SingleMultimodal(Vec<MultimodalContentPart>),
    /// Batch of UTF-8 strings (`["hello", "world"]`).
    BatchText(Vec<String>),
    /// Batch of pre-tokenized token ID lists (`[[2, 10, 1], [2, 20, 1]]`).
    BatchTokens(Vec<Vec<u32>>),
    /// Batch of multimodal items.
    BatchMultimodal(Vec<Vec<MultimodalContentPart>>),
}

/// Request body accepted by `POST /v1/embeddings`.
#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingsRequest {
    /// Optional model ID (defaults to the first registered embedding model, e.g.
    /// `"embeddinggemma-2"`).
    #[serde(default)]
    pub model: Option<String>,
    /// Input text(s), token sequence(s), or multimodal part array(s).
    pub input: EmbeddingInputField,
    /// Optional Matryoshka (MRL) output dimension truncation (`1..=768`, e.g. `128`, `256`,
    /// `512`, `768`).
    #[serde(default)]
    pub dimensions: Option<usize>,
    /// Output encoding format: `"float"` (default) or `"base64"`.
    #[serde(default)]
    pub encoding_format: EncodingFormat,
    /// Optional SentenceTransformers task prompt alias (`"query"`, `"document"`,
    /// `"Retrieval-query"`, `"Retrieval-document"`, `"STS"`, `"Classification"`, etc.).
    #[serde(default, alias = "prompt_name", alias = "promptName")]
    pub task: Option<String>,
    /// Optional document title (formats `"title: {title} | text: {text}"`).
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
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(vec));
    for &v in vec {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    BASE64_STANDARD.encode(bytes)
}

fn validate_inline_image_payload(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("image payload must not be empty".to_owned());
    }
    if trimmed.len() > MAX_IMAGE_URI_BYTES {
        return Err(format!(
            "image payload exceeds maximum size of {MAX_IMAGE_URI_BYTES} bytes"
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file://")
        || lower.starts_with("ftp://")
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
    if let Some(ref m) = req.model
        && m.len() > MAX_MODEL_ID_BYTES
    {
        return Err(format!("`model` exceeds {MAX_MODEL_ID_BYTES} bytes"));
    }
    if let Some(ref task) = req.task
        && task.len() > MAX_TASK_BYTES
    {
        return Err(format!("`task` exceeds {MAX_TASK_BYTES} bytes"));
    }
    if let Some(ref title) = req.title
        && title.len() > MAX_TITLE_BYTES
    {
        return Err(format!("`title` exceeds {MAX_TITLE_BYTES} bytes"));
    }
    if let Some(ref user) = req.user
        && user.len() > MAX_USER_BYTES
    {
        return Err(format!("`user` exceeds {MAX_USER_BYTES} bytes"));
    }
    if let Some(dim) = req.dimensions
        && dim == 0
    {
        return Err("`dimensions` must be >= 1".to_owned());
    }

    let mut total_images = 0_usize;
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
        let mut item_text_bytes = 0_usize;
        let mut item_images = 0_usize;
        for part in parts {
            match part {
                MultimodalContentPart::Text { text } => {
                    item_text_bytes = item_text_bytes.saturating_add(text.len());
                    if item_text_bytes > MAX_TEXT_BYTES {
                        return Err(format!("input text exceeds maximum {MAX_TEXT_BYTES} bytes"));
                    }
                    out.push(EmbedPart::Text(text.clone()));
                }
                MultimodalContentPart::ImageUrl { image_url } => {
                    item_images += 1;
                    *total_images += 1;
                    if item_images > MAX_IMAGES_PER_ITEM {
                        return Err(format!(
                            "at most {MAX_IMAGES_PER_ITEM} images allowed per input item"
                        ));
                    }
                    if *total_images > MAX_TOTAL_IMAGES {
                        return Err(format!(
                            "at most {MAX_TOTAL_IMAGES} total images allowed per batch"
                        ));
                    }
                    out.push(EmbedPart::ImageBase64(validate_inline_image_payload(
                        &image_url.url,
                    )?));
                }
                MultimodalContentPart::Image { data } => {
                    item_images += 1;
                    *total_images += 1;
                    if item_images > MAX_IMAGES_PER_ITEM {
                        return Err(format!(
                            "at most {MAX_IMAGES_PER_ITEM} images allowed per input item"
                        ));
                    }
                    if *total_images > MAX_TOTAL_IMAGES {
                        return Err(format!(
                            "at most {MAX_TOTAL_IMAGES} total images allowed per batch"
                        ));
                    }
                    out.push(EmbedPart::ImageBase64(validate_inline_image_payload(data)?));
                }
            }
        }
        Ok(EmbedInput::Multimodal(out))
    };

    let inputs = match &req.input {
        EmbeddingInputField::SingleText(s) => {
            if s.len() > MAX_TEXT_BYTES {
                return Err(format!("input text exceeds maximum {MAX_TEXT_BYTES} bytes"));
            }
            vec![EmbedInput::Text(s.clone())]
        }
        EmbeddingInputField::BatchText(list) => {
            if list.is_empty() || list.len() > MAX_BATCH_SIZE {
                return Err(format!(
                    "input batch size must be in 1..={MAX_BATCH_SIZE}, got {}",
                    list.len()
                ));
            }
            let mut out = Vec::with_capacity(list.len());
            for s in list {
                if s.len() > MAX_TEXT_BYTES {
                    return Err(format!("input text exceeds maximum {MAX_TEXT_BYTES} bytes"));
                }
                out.push(EmbedInput::Text(s.clone()));
            }
            out
        }
        EmbeddingInputField::SingleTokens(ids) => {
            if ids.is_empty() || ids.len() > tensa_embedding_gemma2::MAX_SEQ_LEN {
                return Err(format!(
                    "token input length must be in 1..={}, got {}",
                    tensa_embedding_gemma2::MAX_SEQ_LEN,
                    ids.len()
                ));
            }
            vec![EmbedInput::Tokens(ids.clone())]
        }
        EmbeddingInputField::BatchTokens(lists) => {
            if lists.is_empty() || lists.len() > MAX_BATCH_SIZE {
                return Err(format!(
                    "input batch size must be in 1..={MAX_BATCH_SIZE}, got {}",
                    lists.len()
                ));
            }
            let mut out = Vec::with_capacity(lists.len());
            for ids in lists {
                if ids.is_empty() || ids.len() > tensa_embedding_gemma2::MAX_SEQ_LEN {
                    return Err(format!(
                        "token input length must be in 1..={}, got {}",
                        tensa_embedding_gemma2::MAX_SEQ_LEN,
                        ids.len()
                    ));
                }
                out.push(EmbedInput::Tokens(ids.clone()));
            }
            out
        }
        EmbeddingInputField::SingleMultimodal(parts) => {
            vec![convert_parts(parts, &mut total_images)?]
        }
        EmbeddingInputField::BatchMultimodal(items) => {
            if items.is_empty() || items.len() > MAX_BATCH_SIZE {
                return Err(format!(
                    "input batch size must be in 1..={MAX_BATCH_SIZE}, got {}",
                    items.len()
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for parts in items {
                out.push(convert_parts(parts, &mut total_images)?);
            }
            out
        }
    };

    let opts = EmbedOptions {
        dimensions: req.dimensions,
        normalize: req.normalize,
        task: req.task.clone(),
        title: req.title.clone(),
    };
    Ok((inputs, opts))
}

/// GPU-resident `EmbeddingGemma 2` model managed by [`ModelManager`].
pub struct LoadedEmbeddingGemma2 {
    model: Option<Arc<EmbeddingGemma2Model<tensa::DefaultBackend>>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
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

impl LoadedEmbeddingGemma2 {
    fn model(&self) -> Option<Arc<EmbeddingGemma2Model<tensa::DefaultBackend>>> {
        self.model.as_ref().map(Arc::clone)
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
        &self.capabilities
    }

    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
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
        let runtime_metadata = std::collections::BTreeMap::from([(
            "vision".to_owned(),
            if self.load_vision {
                "enabled".to_owned()
            } else {
                "disabled".to_owned()
            },
        )]);
        Ok(Box::new(LoadedEmbeddingGemma2 {
            model: Some(Arc::new(model)),
            backend: Arc::clone(&self.backend),
            model_id: desc.id.clone(),
            memory_bytes,
            capabilities: vec![ModelCapability::Embed],
            runtime_metadata,
        }))
    }
}

#[derive(Debug, Clone)]
struct EmbedRouterState {
    models: ModelManager,
    default_model_id: Option<String>,
    default_keep_alive_s: u64,
    worker_semaphore: Arc<tokio::sync::Semaphore>,
}

fn embed_v1_router(state: EmbedRouterState) -> Router {
    Router::new()
        .route("/embeddings", post(post_embeddings))
        .with_state(state)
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

    let requested_id =
        match tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| state.default_model_id.clone())
        {
            Some(id) => id,
            None => {
                return api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "model_not_available",
                    "no EmbeddingGemma 2 model is cached locally; run `tensa pull \
                     embeddinggemma-2` or pass `--embed-model-dir <DIR>` to `tensa serve`",
                );
            }
        };

    let Ok(permit) = state.worker_semaphore.clone().acquire_owned().await else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "embedding worker pool is shutting down",
        );
    };

    // Hosted checkpoints carry their own TTL in the runtime descriptor.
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

    let Some(loaded) = lease.downcast_ref::<LoadedEmbeddingGemma2>() else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{requested_id}` does not support /v1/embeddings"),
        );
    };
    let Some(model) = loaded.model() else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            format!("model `{requested_id}` is unloading"),
        );
    };

    let encoding_format = req.encoding_format;
    let model_id_for_resp = requested_id.clone();
    // Move both `permit` and `lease` into the blocking worker so client cancellation cannot drop
    // the model lease or concurrency slot while GPU inference is still in flight.
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _lease = lease;
        model.embed_batch(&inputs, &opts)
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
            (
                StatusCode::OK,
                Json(EmbeddingsResponse {
                    object: "list",
                    data,
                    model: model_id_for_resp,
                    usage: EmbeddingsUsage {
                        prompt_tokens: batch.prompt_tokens,
                        total_tokens: batch.prompt_tokens,
                    },
                }),
            )
                .into_response()
        }
        Ok(Err(err)) => api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            err.to_string(),
        ),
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
    if let Some(hub) = hf_hub_cache.filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(hub));
    }
    if let Some(hf) = hf_home.filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(hf).join("hub"));
    }
    home.filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
}

/// Resolves the newest cached Hugging Face snapshot for `google/embeddinggemma-2`.
#[allow(clippy::disallowed_methods)]
fn find_cached_embed_snapshot(repo_id: &str) -> Option<PathBuf> {
    let hub = resolve_hf_hub_cache_dir(
        std::env::var_os("HF_HUB_CACHE"),
        std::env::var_os("HF_HOME"),
        std::env::var_os("HOME"),
    )?;
    let folder = format!("models--{}", repo_id.replace('/', "--"));
    let snapshots = hub.join(folder).join("snapshots");
    let entries = std::fs::read_dir(&snapshots).ok()?;
    let mut dirs: Vec<PathBuf> = entries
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

        let mut registered = Vec::new();
        let default_model_id = if let Some(dir) = resolved_dir {
            let estimated_bytes = if self.load_vision {
                950 * MIB
            } else {
                600 * MIB
            };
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
                    capabilities: vec![ModelCapability::Embed],
                    estimated_bytes,
                    source_path: Some(dir.clone()),
                    default_keep_alive_s: Some(ctx.default_keep_alive_s),
                },
                loader,
            )?;
            tracing::info!(
                model = %self.model_id,
                dir = %dir.display(),
                load_vision = self.load_vision,
                "registered on-demand EmbeddingGemma 2 multimodal embedding model"
            );
            registered.push(self.model_id.clone());
            Some(self.model_id.clone())
        } else {
            None
        };

        let advertised_capabilities = if default_model_id.is_some() {
            vec!["embed".to_owned()]
        } else {
            Vec::new()
        };

        // Always mount `POST /v1/embeddings` so callers receive a structured JSON 503 with
        // installation instructions when no embedding model is cached locally yet.
        Ok(PluginRegistration {
            registered_models: registered,
            advertised_capabilities,
            preload_models: Vec::new(),
            v1_router: (mode != RegistrationMode::Additional).then(|| {
                embed_v1_router(EmbedRouterState {
                    models: ctx.models.clone(),
                    default_model_id,
                    default_keep_alive_s: ctx.default_keep_alive_s,
                    worker_semaphore: Arc::new(tokio::sync::Semaphore::new(
                        MAX_CONCURRENT_EMBED_REQUESTS,
                    )),
                })
            }),
            root_router: None,
            max_body_bytes: None,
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

    #[test]
    fn test_should_parse_openai_text_tokens_multimodal_and_reject_ssrf() {
        // 1. Single string
        let req: EmbeddingsRequest = serde_json::from_value(serde_json::json!({
            "model": "embeddinggemma-2",
            "input": "Costco receipt",
            "dimensions": 256,
            "task": "query"
        }))
        .expect("parse single");
        let (inputs, opts) = validate_and_convert_request(&req).expect("valid single");
        assert_eq!(inputs.len(), 1);
        assert_eq!(opts.dimensions, Some(256));
        assert_eq!(opts.task.as_deref(), Some("query"));
        assert!(opts.normalize);

        // 2. Batch strings
        let req: EmbeddingsRequest = serde_json::from_value(serde_json::json!({
            "input": ["one", "two", "three"],
            "encoding_format": "base64"
        }))
        .expect("parse batch");
        assert_eq!(req.encoding_format, EncodingFormat::Base64);
        let (inputs, _) = validate_and_convert_request(&req).expect("valid batch");
        assert_eq!(inputs.len(), 3);

        // 3. Multimodal data URI
        let req: EmbeddingsRequest = serde_json::from_value(serde_json::json!({
            "input": [
                {"type": "text", "text": "a receipt photo"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]
        }))
        .expect("parse multimodal");
        let (inputs, _) = validate_and_convert_request(&req).expect("valid multimodal");
        assert_eq!(inputs.len(), 1);

        // 4. Reject SSRF remote URL
        let ssrf_req: EmbeddingsRequest = serde_json::from_value(serde_json::json!({
            "input": [
                {"type": "image_url", "image_url": {"url": "https://169.254.169.254/latest/meta-data/"}}
            ]
        }))
        .expect("parse ssrf");
        let err = validate_and_convert_request(&ssrf_req).expect_err("must reject remote URL");
        assert!(err.contains("SSRF"), "unexpected error: {err}");

        // 5. Reject zero dimensions
        let bad_dim: EmbeddingsRequest = serde_json::from_value(serde_json::json!({
            "input": "hello",
            "dimensions": 0
        }))
        .expect("parse bad dim");
        assert!(validate_and_convert_request(&bad_dim).is_err());

        // 6. Reject oversized batch
        let big: Vec<String> = (0..=MAX_BATCH_SIZE).map(|i| format!("item {i}")).collect();
        let bad_batch: EmbeddingsRequest = serde_json::from_value(serde_json::json!({
            "input": big
        }))
        .expect("parse oversized batch");
        assert!(validate_and_convert_request(&bad_batch).is_err());

        // 7. Reject excessive empty multimodal parts before cloning
        let too_many_parts: Vec<serde_json::Value> = (0..=MAX_PARTS_PER_ITEM)
            .map(|_| serde_json::json!({"type": "text", "text": ""}))
            .collect();
        let bad_parts: EmbeddingsRequest = serde_json::from_value(serde_json::json!({
            "input": too_many_parts
        }))
        .expect("parse excessive parts");
        assert!(validate_and_convert_request(&bad_parts).is_err());

        // 8. Reject oversized token sequence at HTTP boundary
        let too_many_tokens = vec![2_u32; tensa_embedding_gemma2::MAX_SEQ_LEN + 1];
        let bad_tokens: EmbeddingsRequest = serde_json::from_value(serde_json::json!({
            "input": too_many_tokens
        }))
        .expect("parse oversized tokens");
        assert!(validate_and_convert_request(&bad_tokens).is_err());
    }

    #[test]
    fn test_should_encode_base64_f32_little_endian_matching_openai() {
        let vec = [1.0_f32, -0.5_f32, 0.25_f32];
        let b64 = encode_f32_base64(&vec);
        let decoded = BASE64_STANDARD.decode(&b64).expect("decode b64");
        assert_eq!(decoded.len(), 12);
        let roundtrip: Vec<f32> = decoded
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(roundtrip, vec);
    }

    #[tokio::test]
    async fn test_should_return_503_when_no_embedding_model_is_cached() {
        let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
        let router = embed_v1_router(EmbedRouterState {
            models,
            default_model_id: None,
            default_keep_alive_s: 300,
            worker_semaphore: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_EMBED_REQUESTS)),
        });
        let resp = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"input":"hello"}"#))
                    .expect("req"),
            )
            .await
            .expect("call");
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(resp.into_body(), 64 * 1024).await.expect("body");
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("embeddinggemma-2"), "body={text}");
    }

    #[test]
    fn test_should_resolve_hf_hub_cache_with_hf_hub_cache_and_hf_home_precedence() {
        use std::ffi::OsString;

        assert_eq!(
            resolve_hf_hub_cache_dir(
                Some(OsString::from("/custom/hub")),
                Some(OsString::from("/hf_home")),
                Some(OsString::from("/home/u")),
            ),
            Some(PathBuf::from("/custom/hub"))
        );
        assert_eq!(
            resolve_hf_hub_cache_dir(
                None,
                Some(OsString::from("/hf_home")),
                Some(OsString::from("/home/u")),
            ),
            Some(PathBuf::from("/hf_home/hub"))
        );
        assert_eq!(
            resolve_hf_hub_cache_dir(None, None, Some(OsString::from("/home/u"))),
            Some(PathBuf::from("/home/u/.cache/huggingface/hub"))
        );
        assert_eq!(resolve_hf_hub_cache_dir(None, None, None), None);
    }
}
