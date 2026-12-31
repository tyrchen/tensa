//! Cohere / Jina / vLLM-compatible document reranking plugin (`POST /v1/rerank`) backed by
//! `Qwen3-Reranker` and [`tensa_runtime::ModelManager`] (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    cmp::Ordering,
    collections::BTreeMap,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering as AtomicOrdering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
#[cfg(feature = "rerank")]
use std::{path::PathBuf, sync::Mutex};

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
};
use serde::{Deserialize, Serialize};
#[cfg(any(target_os = "macos", feature = "cuda"))]
use tensa_core::Backend;
#[cfg(feature = "rerank")]
use tensa_qwen3::{CausalQwen3, QWEN3_RERANK_SUFFIX, Qwen3Reranker, format_qwen3_rerank_prefix};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
};
#[cfg(feature = "rerank")]
use tensa_runtime::{Result as RuntimeResult, RuntimeError};
use tensa_server::{
    host::{HostError, RegistrationMode},
    plugin::{CapabilityPlugin, PluginContext, PluginRegistration},
    routes::{api_error, parse_keep_alive_header},
};

/// Default model ID advertised for `Qwen3-Reranker`.
pub const DEFAULT_RERANK_MODEL_ID: &str = "qwen3-reranker";
/// Official Hugging Face repository for `Qwen/Qwen3-Reranker-0.6B`.
pub const QWEN3_RERANKER_HF_REPO: &str = "Qwen/Qwen3-Reranker-0.6B";
/// Default KV cache capacity per rerank query-document prompt.
#[cfg(feature = "rerank")]
pub const DEFAULT_RERANK_MAX_KV_SLOTS: usize = 8192;
#[cfg(feature = "rerank")]
const MIB: u64 = 1024 * 1024;
const RERANK_CAPABILITIES: &[ModelCapability] = &[ModelCapability::Embed];

/// Hard DoS bounds on `POST /v1/rerank` inputs (`AGENTS.md` Safety & Security).
pub const MAX_DOCUMENTS: usize = 128;
/// Maximum byte length of `query` (`32 KiB`).
pub const MAX_QUERY_BYTES: usize = 32 * 1024;
/// Maximum byte length of each document (`128 KiB`).
pub const MAX_DOC_BYTES: usize = 128 * 1024;
/// Maximum byte length of optional `instruction` (`4 KiB`).
pub const MAX_INSTRUCTION_BYTES: usize = 4096;
/// Maximum byte length of optional `model` identifier (`128` bytes).
pub const MAX_MODEL_ID_BYTES: usize = 128;
/// Maximum concurrent in-flight rerank requests allowed into the blocking GPU worker pool.
pub const MAX_CONCURRENT_RERANK_REQUESTS: usize = 4;

static RERANK_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_rerank_id() -> String {
    let seq = RERANK_REQ_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    format!("rerank-{ts_ms:x}-{seq:04x}")
}

/// Object-form document payload (`{"text": "..."}`) used in Cohere / Jina / vLLM rerank APIs.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct RerankDocumentObject {
    /// UTF-8 document text.
    pub text: String,
}

/// Alias for echoed document payloads returned when `return_documents = true`.
pub type RerankReturnedDocument = RerankDocumentObject;

/// One candidate document in `POST /v1/rerank` (plain string or `{"text": "..."}` object).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum RerankDocumentInput {
    /// Plain UTF-8 string (`"doc text"`).
    Text(String),
    /// Structured object form (`{"text": "doc text"}`).
    Object(RerankDocumentObject),
}

impl RerankDocumentInput {
    /// Borrows the underlying UTF-8 document text.
    #[must_use]
    pub fn as_text(&self) -> &str {
        match self {
            Self::Text(s) => s,
            Self::Object(obj) => &obj.text,
        }
    }
}

/// Request body accepted by `POST /v1/rerank`.
#[derive(Debug, Clone, Deserialize)]
pub struct RerankRequest {
    /// Optional model ID (defaults to the first registered reranker model).
    #[serde(default)]
    pub model: Option<String>,
    /// Query text to score documents against.
    pub query: String,
    /// Candidate documents to rerank (`1..=MAX_DOCUMENTS`).
    pub documents: Vec<RerankDocumentInput>,
    /// Optional limit on the number of top-ranked results returned (`>= 1`).
    #[serde(default)]
    pub top_n: Option<usize>,
    /// Whether to echo the matched document text inside each result item.
    #[serde(default)]
    pub return_documents: bool,
    /// Optional custom task instruction overriding the default `Qwen3-Reranker` instruction.
    #[serde(default)]
    pub instruction: Option<String>,
}

/// One ranked result entry returned by `POST /v1/rerank`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResultItem {
    /// Zero-based index of the document in the caller's `documents` array.
    pub index: usize,
    /// Relevance score in `[0.0, 1.0]` (higher is more relevant).
    pub relevance_score: f32,
    /// Optional echoed document payload when `return_documents = true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankReturnedDocument>,
}

/// Token accounting returned by `POST /v1/rerank`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankUsage {
    /// Total input tokens scored across all candidate query-document pairs.
    pub total_tokens: usize,
}

/// Cohere / Jina / vLLM-compatible response returned by `POST /v1/rerank`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResponse {
    /// Unique request identifier.
    pub id: String,
    /// Model ID that scored the request.
    pub model: String,
    /// Candidate results ordered by descending `relevance_score` with lowest-index tie-breaks.
    pub results: Vec<RerankResultItem>,
    /// Token usage summary.
    pub usage: RerankUsage,
}

fn validate_rerank_request(req: &RerankRequest) -> Result<Vec<String>, String> {
    if let Some(ref m) = req.model
        && (m.len() > MAX_MODEL_ID_BYTES || m.bytes().any(|b| b < 0x20 || b == 0x7f))
    {
        return Err(format!(
            "`model` must be <= {MAX_MODEL_ID_BYTES} bytes with no control characters"
        ));
    }
    if req.query.trim().is_empty() || req.query.len() > MAX_QUERY_BYTES {
        return Err(format!(
            "`query` must be non-empty and <= {MAX_QUERY_BYTES} bytes"
        ));
    }
    if req.documents.is_empty() || req.documents.len() > MAX_DOCUMENTS {
        return Err(format!(
            "`documents` count must be in 1..={MAX_DOCUMENTS}, got {}",
            req.documents.len()
        ));
    }
    if req.top_n == Some(0) {
        return Err("`top_n` must be >= 1".to_owned());
    }
    if req
        .instruction
        .as_ref()
        .is_some_and(|s| s.len() > MAX_INSTRUCTION_BYTES)
    {
        return Err(format!(
            "`instruction` exceeds {MAX_INSTRUCTION_BYTES} bytes"
        ));
    }
    let mut documents = Vec::with_capacity(req.documents.len());
    for (idx, doc) in req.documents.iter().enumerate() {
        let text = doc.as_text();
        if text.len() > MAX_DOC_BYTES {
            return Err(format!("`documents[{idx}]` exceeds {MAX_DOC_BYTES} bytes"));
        }
        documents.push(text.to_owned());
    }
    Ok(documents)
}

fn sort_rerank_scores(scores: &[f32], top_n: Option<usize>) -> Vec<(usize, f32)> {
    let mut ranked: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|(ia, a), (ib, b)| {
        let ord = match (a.is_nan(), b.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => b.partial_cmp(a).unwrap_or(Ordering::Equal),
        };
        ord.then_with(|| ia.cmp(ib))
    });
    if let Some(limit) = top_n {
        ranked.truncate(limit);
    }
    ranked
}

/// Output produced by one [`RerankBackend::score_documents`] invocation.
#[derive(Debug, Clone)]
pub struct RerankOutput {
    /// Relevance score per document in input order (`scores.len() == documents.len()`).
    pub scores: Vec<f32>,
    /// Total input tokens processed across all query-document pairs.
    pub total_tokens: usize,
}

/// Object-safe synchronous scoring backend for `POST /v1/rerank`.
pub trait RerankBackend: fmt::Debug + Send + Sync + 'static {
    /// Scores each document in `documents` against `query` (with optional `instruction`).
    ///
    /// # Errors
    /// Returns a human-readable error if tokenization or model inference fails.
    fn score_documents(
        &self,
        query: &str,
        documents: &[String],
        instruction: Option<&str>,
    ) -> Result<RerankOutput, String>;

    /// Approximate GPU or host memory footprint in bytes.
    fn memory_bytes(&self) -> u64;

    /// Optional runtime metadata reported via `/v1/runtime/models`.
    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::new()
    }
}

/// Resident reranker handle managed by [`ModelManager`].
#[derive(Debug)]
pub struct LoadedReranker {
    backend: Option<Arc<dyn RerankBackend>>,
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    gpu_backend: Option<Arc<tensa::DefaultBackend>>,
    model_id: String,
    memory_bytes: u64,
    runtime_metadata: BTreeMap<String, String>,
}

impl LoadedReranker {
    /// Wraps any [`RerankBackend`] (including unit-test / mock scorers) as a [`LoadedModel`].
    #[must_use]
    pub fn new(model_id: impl Into<String>, backend: Arc<dyn RerankBackend>) -> Self {
        Self {
            memory_bytes: backend.memory_bytes(),
            runtime_metadata: backend.runtime_metadata(),
            backend: Some(backend),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            gpu_backend: None,
            model_id: model_id.into(),
        }
    }

    /// Wraps a GPU-backed [`RerankBackend`] so dropping drains the backend autorelease pool.
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    #[must_use]
    pub fn with_gpu_backend(
        model_id: impl Into<String>,
        backend: Arc<dyn RerankBackend>,
        gpu_backend: Arc<tensa::DefaultBackend>,
    ) -> Self {
        let mut loaded = Self::new(model_id, backend);
        loaded.gpu_backend = Some(gpu_backend);
        loaded
    }

    /// Returns the registered model ID for this loaded reranker.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    fn backend(&self) -> Option<Arc<dyn RerankBackend>> {
        self.backend.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedReranker {
    fn drop(&mut self) {
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        if let Some(ref gpu) = self.gpu_backend {
            gpu.with_autoreleasepool(|| {
                let _ = self.backend.take();
            });
            return;
        }
        let _ = self.backend.take();
    }
}

impl LoadedModel for LoadedReranker {
    fn capabilities(&self) -> &[ModelCapability] {
        RERANK_CAPABILITIES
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

/// GPU-resident `Qwen3-Reranker` backend built on [`tensa_qwen3::Qwen3Reranker`].
#[cfg(feature = "rerank")]
#[derive(Debug)]
pub struct Qwen3RerankerBackend {
    tokenizer: tokenizers::Tokenizer,
    reranker: Mutex<Qwen3Reranker<tensa::DefaultBackend>>,
    memory_bytes: u64,
    max_kv_slots: usize,
    yes_token_id: u32,
    no_token_id: u32,
}

#[cfg(feature = "rerank")]
fn resolve_single_token_id(tokenizer: &tokenizers::Tokenizer, token: &str) -> Result<u32, String> {
    if let Some(id) = tokenizer.token_to_id(token) {
        return Ok(id);
    }
    let enc = tokenizer
        .encode(token, false)
        .map_err(|e| format!("failed to tokenize `{token}`: {e}"))?;
    match enc.get_ids() {
        [id] => Ok(*id),
        ids => Err(format!("`{token}` must map to 1 token, got {}", ids.len())),
    }
}

#[cfg(feature = "rerank")]
impl RerankBackend for Qwen3RerankerBackend {
    fn score_documents(
        &self,
        query: &str,
        documents: &[String],
        instruction: Option<&str>,
    ) -> Result<RerankOutput, String> {
        let encode = |text: &str, label: &str| -> Result<Vec<u32>, String> {
            self.tokenizer
                .encode(text, false)
                .map(|enc| enc.get_ids().to_vec())
                .map_err(|e| format!("{label} tokenization failed: {e}"))
        };
        let prefix = encode(&format_qwen3_rerank_prefix(instruction, query), "prefix")?;
        let suffix = encode(QWEN3_RERANK_SUFFIX, "suffix")?;
        let overhead = prefix
            .len()
            .checked_add(suffix.len())
            .ok_or_else(|| "rerank prompt token overflow".to_owned())?;
        if overhead >= self.max_kv_slots {
            return Err(format!(
                "query + instruction ({overhead} tokens) exceeds max_kv_slots ({})",
                self.max_kv_slots
            ));
        }
        let max_doc = self.max_kv_slots - overhead;
        let mut pairs = Vec::with_capacity(documents.len());
        let mut total_tokens = 0_usize;
        for doc in documents {
            let raw = encode(doc, "document")?;
            let doc_slice = raw.get(..raw.len().min(max_doc)).unwrap_or(&[]);
            let cap = overhead
                .checked_add(doc_slice.len())
                .ok_or_else(|| "rerank pair token overflow".to_owned())?;
            let mut pair = Vec::with_capacity(cap);
            pair.extend_from_slice(&prefix);
            pair.extend_from_slice(doc_slice);
            pair.extend_from_slice(&suffix);
            total_tokens = total_tokens.saturating_add(pair.len());
            pairs.push(pair);
        }
        let mut guard = self
            .reranker
            .lock()
            .map_err(|_| "qwen3 reranker mutex poisoned".to_owned())?;
        let mut scores = Vec::with_capacity(pairs.len());
        for pair in &pairs {
            let s = guard
                .score_pair_tokens(pair)
                .map_err(|e| format!("qwen3 reranker forward failed: {e}"))?;
            scores.push(s);
        }
        Ok(RerankOutput {
            scores,
            total_tokens,
        })
    }

    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([
            ("engine".to_owned(), "tensa-qwen3".to_owned()),
            ("max_kv_slots".to_owned(), self.max_kv_slots.to_string()),
            ("yes_token_id".to_owned(), self.yes_token_id.to_string()),
            ("no_token_id".to_owned(), self.no_token_id.to_string()),
        ])
    }
}

/// On-demand [`ModelLoader`] for quantized `Qwen3-Reranker` checkpoints sharing the host GPU.
#[cfg(feature = "rerank")]
#[derive(Debug)]
pub struct Qwen3RerankLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    max_kv_slots: usize,
}

#[cfg(feature = "rerank")]
impl Qwen3RerankLoader {
    /// Creates a new on-demand `Qwen3-Reranker` loader.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        max_kv_slots: usize,
    ) -> Self {
        Self {
            backend,
            model_dir,
            max_kv_slots,
        }
    }
}

#[cfg(feature = "rerank")]
impl ModelLoader for Qwen3RerankLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let load_err = |reason: String| RuntimeError::LoadFailed {
            id: desc.id.clone(),
            reason,
        };
        let tok_path = self.model_dir.join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| load_err(format!("failed to load {}: {e}", tok_path.display())))?;
        let yes_token_id = resolve_single_token_id(&tokenizer, "yes").map_err(load_err)?;
        let no_token_id = resolve_single_token_id(&tokenizer, "no").map_err(load_err)?;

        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let causal = CausalQwen3::load_with_metal_context(
            Arc::clone(&self.backend),
            &self.model_dir,
            self.max_kv_slots,
        )
        .map_err(|e| load_err(e.to_string()))?;

        #[cfg(feature = "cuda")]
        let causal = CausalQwen3::load_with_cuda_context(
            Arc::clone(&self.backend),
            &self.model_dir,
            self.max_kv_slots,
        )
        .map_err(|e| load_err(e.to_string()))?;

        let memory_bytes = u64::try_from(causal.weight_bytes()).unwrap_or(u64::MAX);
        let max_kv_slots = causal.max_kv_slots();
        let reranker = Qwen3Reranker::new(causal, yes_token_id, no_token_id)
            .map_err(|e| load_err(e.to_string()))?;
        let engine = Arc::new(Qwen3RerankerBackend {
            tokenizer,
            reranker: Mutex::new(reranker),
            memory_bytes,
            max_kv_slots,
            yes_token_id,
            no_token_id,
        });
        Ok(Box::new(LoadedReranker::with_gpu_backend(
            desc.id.clone(),
            engine,
            Arc::clone(&self.backend),
        )))
    }
}

#[derive(Debug, Clone)]
struct RerankRouterState {
    models: ModelManager,
    default_model_id: Option<String>,
    default_keep_alive_s: u64,
    worker_semaphore: Arc<tokio::sync::Semaphore>,
}

/// Builds the `/v1` sub-router exposing `POST /rerank`.
pub fn build_rerank_v1_router(
    models: ModelManager,
    default_model_id: Option<String>,
    default_keep_alive_s: u64,
) -> Router {
    Router::new()
        .route("/rerank", post(post_rerank))
        .with_state(RerankRouterState {
            models,
            default_model_id,
            default_keep_alive_s,
            worker_semaphore: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_RERANK_REQUESTS)),
        })
}

async fn post_rerank(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<RerankRouterState>,
    headers: HeaderMap,
    Json(req): Json<RerankRequest>,
) -> Response {
    let documents = match validate_rerank_request(&req) {
        Ok(docs) => docs,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let Some(requested_id) =
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| state.default_model_id.clone())
    else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_not_available",
            "no Qwen3-Reranker model is cached locally; register a reranker checkpoint",
        );
    };
    let Ok(permit) = state.worker_semaphore.clone().acquire_owned().await else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "rerank worker pool is shutting down",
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
    let Some(loaded) = lease.downcast_ref::<LoadedReranker>() else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{requested_id}` does not support /v1/rerank"),
        );
    };
    let Some(backend) = loaded.backend() else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            format!("model `{requested_id}` is unloading"),
        );
    };

    let (query, top_n, return_documents, instruction) =
        (req.query, req.top_n, req.return_documents, req.instruction);
    let worker_docs = documents.clone();
    let result = tokio::task::spawn_blocking(move || {
        let (_permit, _lease) = (permit, lease);
        backend.score_documents(&query, &worker_docs, instruction.as_deref())
    })
    .await;

    match result {
        Ok(Ok(output)) if output.scores.len() != documents.len() => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!(
                "rerank backend returned {} scores for {} documents",
                output.scores.len(),
                documents.len()
            ),
        ),
        Ok(Ok(output)) => {
            let results = sort_rerank_scores(&output.scores, top_n)
                .into_iter()
                .map(|(index, relevance_score)| RerankResultItem {
                    index,
                    relevance_score,
                    document: return_documents
                        .then(|| documents.get(index).cloned())
                        .flatten()
                        .map(|text| RerankReturnedDocument { text }),
                })
                .collect();
            (
                StatusCode::OK,
                Json(RerankResponse {
                    id: next_rerank_id(),
                    model: requested_id,
                    results,
                    usage: RerankUsage {
                        total_tokens: output.total_tokens,
                    },
                }),
            )
                .into_response()
        }
        Ok(Err(err)) => api_error(StatusCode::BAD_REQUEST, "invalid_request_error", err),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("rerank worker failed: {err}"),
        ),
    }
}

#[cfg(feature = "rerank")]
#[allow(clippy::disallowed_methods)]
fn find_cached_rerank_snapshot(repo_id: &str) -> Option<PathBuf> {
    let env_dir = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let hub = env_dir("HF_HUB_CACHE")
        .or_else(|| env_dir("HF_HOME").map(|p| p.join("hub")))
        .or_else(|| env_dir("HOME").map(|p| p.join(".cache/huggingface/hub")))?;
    let snapshots = hub
        .join(format!("models--{}", repo_id.replace('/', "--")))
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.join("config.json").is_file()
                && p.join("tokenizer.json").is_file()
                && (p.join("model.safetensors").is_file()
                    || p.join("model.safetensors.index.json").is_file())
        })
        .collect();
    dirs.sort();
    dirs.pop()
}

#[derive(Debug)]
enum RerankPluginSource {
    #[cfg(feature = "rerank")]
    Qwen3 {
        backend: Arc<tensa::DefaultBackend>,
        model_dir: Option<PathBuf>,
        model_id: String,
        max_kv_slots: usize,
    },
    Custom {
        model_id: String,
        loader: Arc<dyn ModelLoader>,
        estimated_bytes: u64,
    },
}

/// Open-Closed [`CapabilityPlugin`] registering a reranker model and mounting `POST /v1/rerank`.
#[derive(Debug)]
pub struct RerankPlugin {
    source: RerankPluginSource,
}

impl RerankPlugin {
    /// Creates a `Qwen3-Reranker` plugin with optional explicit checkpoint directory.
    #[cfg(feature = "rerank")]
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: Option<PathBuf>,
        model_id: String,
    ) -> Self {
        Self {
            source: RerankPluginSource::Qwen3 {
                backend,
                model_dir,
                model_id,
                max_kv_slots: DEFAULT_RERANK_MAX_KV_SLOTS,
            },
        }
    }

    /// Overrides the maximum KV sequence capacity for `Qwen3-Reranker` checkpoints.
    #[cfg(feature = "rerank")]
    #[must_use]
    pub fn with_max_kv_slots(mut self, max_kv_slots: usize) -> Self {
        if let RerankPluginSource::Qwen3 {
            max_kv_slots: ref mut slots,
            ..
        } = self.source
        {
            *slots = max_kv_slots;
        }
        self
    }

    /// Creates a rerank plugin backed by any custom [`ModelLoader`] returning [`LoadedReranker`].
    #[must_use]
    pub fn with_loader(
        model_id: impl Into<String>,
        loader: Arc<dyn ModelLoader>,
        estimated_bytes: u64,
    ) -> Self {
        Self {
            source: RerankPluginSource::Custom {
                model_id: model_id.into(),
                loader,
                estimated_bytes,
            },
        }
    }

    pub(crate) fn register_with(
        &self,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        type ModelSpec = (
            String,
            u64,
            Option<std::path::PathBuf>,
            Arc<dyn ModelLoader>,
        );
        let spec: Option<ModelSpec> = match &self.source {
            #[cfg(feature = "rerank")]
            RerankPluginSource::Qwen3 {
                backend,
                model_dir,
                model_id,
                max_kv_slots,
            } => model_dir
                .clone()
                .or_else(|| find_cached_rerank_snapshot(QWEN3_RERANKER_HF_REPO))
                .map(|dir| {
                    let loader: Arc<dyn ModelLoader> = Arc::new(Qwen3RerankLoader::new(
                        Arc::clone(backend),
                        dir.clone(),
                        *max_kv_slots,
                    ));
                    (model_id.clone(), 700 * MIB, Some(dir), loader)
                }),
            RerankPluginSource::Custom {
                model_id,
                loader,
                estimated_bytes,
            } => Some((model_id.clone(), *estimated_bytes, None, Arc::clone(loader))),
        };
        let default_model_id = if let Some((id, estimated_bytes, source_path, loader)) = spec {
            tensa_server::kit::insert_model(
                ctx.models,
                ModelDescriptor {
                    id: id.clone(),
                    family: "qwen3-reranker".to_owned(),
                    capabilities: RERANK_CAPABILITIES.to_vec(),
                    estimated_bytes,
                    source_path,
                    default_keep_alive_s: Some(ctx.default_keep_alive_s),
                },
                loader,
            )?;
            Some(id)
        } else {
            None
        };
        let advertised_capabilities = if default_model_id.is_some() {
            vec!["rerank".to_owned()]
        } else {
            Vec::new()
        };
        Ok(PluginRegistration {
            registered_models: default_model_id.iter().cloned().collect(),
            advertised_capabilities,
            v1_router: (mode != RegistrationMode::Additional).then(|| {
                build_rerank_v1_router(
                    ctx.models.clone(),
                    default_model_id,
                    ctx.default_keep_alive_s,
                )
            }),
            ..PluginRegistration::default()
        })
    }
}

impl CapabilityPlugin for RerankPlugin {
    fn name(&self) -> &'static str {
        "qwen3-reranker"
    }
    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        self.register_with(ctx, RegistrationMode::Serve)
            .map(Some)
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;

    use axum::{
        body::{Body, to_bytes},
        http::{Request, StatusCode},
    };
    use tensa_runtime::{
        ArtifactStore, JobManager, MemoryDriver, ModelManager, Result as RuntimeResult,
        RuntimeConfig,
    };
    use tensa_server::{PluginRegistry, TensaServerState};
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

    #[derive(Debug)]
    struct MockRerankBackend;
    impl RerankBackend for MockRerankBackend {
        fn score_documents(
            &self,
            query: &str,
            documents: &[String],
            instruction: Option<&str>,
        ) -> Result<RerankOutput, String> {
            let terms: Vec<String> = query
                .split_whitespace()
                .map(str::to_ascii_lowercase)
                .collect();
            let boost = if instruction.is_some_and(|s| s.contains("boost")) {
                0.05_f32
            } else {
                0.0
            };
            #[allow(clippy::cast_precision_loss)]
            let denom = terms.len().max(1) as f32;
            let mut total_tokens = 0_usize;
            let scores = documents
                .iter()
                .map(|doc| {
                    let lower = doc.to_ascii_lowercase();
                    #[allow(clippy::cast_precision_loss)]
                    let hits = terms.iter().filter(|t| lower.contains(t.as_str())).count() as f32;
                    total_tokens += terms.len() + doc.split_whitespace().count();
                    (hits / denom + boost).min(1.0)
                })
                .collect();
            Ok(RerankOutput {
                scores,
                total_tokens,
            })
        }
        fn memory_bytes(&self) -> u64 {
            1024 * 1024
        }
    }

    #[derive(Debug)]
    struct WrongModel;
    impl LoadedModel for WrongModel {
        fn memory_bytes(&self) -> u64 {
            1024
        }
        fn capabilities(&self) -> &[ModelCapability] {
            &[ModelCapability::Chat]
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[derive(Debug)]
    struct MockLoader(bool);
    impl ModelLoader for MockLoader {
        fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
            if self.0 {
                Ok(Box::new(LoadedReranker::new(
                    desc.id.clone(),
                    Arc::new(MockRerankBackend),
                )))
            } else {
                Ok(Box::new(WrongModel))
            }
        }
    }

    fn mount_mock_rerank_router() -> Router {
        let dir = tempfile::tempdir().expect("tempdir");
        let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
        let mut state = TensaServerState::new(
            models.clone(),
            JobManager::new(),
            ArtifactStore::open(dir.path()).expect("artifacts"),
            "0.20.0",
        );
        let registry = PluginRegistry::new().with_plugin(RerankPlugin::with_loader(
            "qwen3-reranker-mock",
            Arc::new(MockLoader(true)),
            1024 * 1024,
        ));
        let mut ctx = PluginContext {
            models: &models,
            server_state: &mut state,
            data_dir: dir.path(),
            default_keep_alive_s: 300,
        };
        let applied = registry.register_all(&mut ctx).expect("register plugin");
        assert_eq!(applied.registered_models, vec!["qwen3-reranker-mock"]);
        assert_eq!(applied.advertised_capabilities, vec!["rerank"]);
        applied
            .extensions
            .v1_routers
            .into_iter()
            .next()
            .expect("router")
    }

    async fn post_json(
        router: Router,
        payload: serde_json::Value,
    ) -> (StatusCode, serde_json::Value) {
        let resp = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/rerank")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .expect("req"),
            )
            .await
            .expect("resp");
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.expect("body");
        (status, serde_json::from_slice(&bytes).expect("json"))
    }

    #[tokio::test]
    async fn test_should_rerank_and_support_top_n_return_docs_and_objects() {
        let router = mount_mock_rerank_router();
        let (status, body) = post_json(
            router.clone(),
            serde_json::json!({
                "query": "rust async metal",
                "documents": ["python guide", "rust async metal gpu", "rust metal shader", "rust metal kernels"],
                "top_n": 3,
                "return_documents": true,
                "instruction": "boost relevance"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "body={body}");
        let indices = |r: &RerankResponse| r.results.iter().map(|x| x.index).collect::<Vec<_>>();
        let parsed: RerankResponse = serde_json::from_value(body).expect("parse response");
        assert_eq!(parsed.model, "qwen3-reranker-mock");
        assert!(parsed.id.starts_with("rerank-") && parsed.usage.total_tokens > 0);
        assert_eq!(indices(&parsed), vec![1, 2, 3]);
        assert!(parsed.results[0].relevance_score > parsed.results[1].relevance_score);
        assert_eq!(
            parsed.results[0].document.as_ref().map(|d| d.text.as_str()),
            Some("rust async metal gpu")
        );

        let (s2, b2) = post_json(
            router.clone(),
            serde_json::json!({"query": "rust", "documents": ["no", "rust"]}),
        )
        .await;
        assert_eq!(
            (s2, &b2["results"][0]["index"]),
            (StatusCode::OK, &serde_json::json!(1))
        );
        assert!(b2["results"][0].get("document").is_none());

        let (s3, b3) = post_json(
            router,
            serde_json::json!({
                "query": "tokio runtime",
                "documents": [{"text": "unrelated"}, {"text": "tokio runtime scheduling"}, "tokio tasks"],
                "return_documents": true
            }),
        )
        .await;
        assert_eq!(s3, StatusCode::OK, "body={b3}");
        let p3: RerankResponse = serde_json::from_value(b3).expect("parse obj response");
        assert_eq!(indices(&p3), vec![1, 2, 0]);
        assert_eq!(
            p3.results[0].document.as_ref().map(|d| d.text.as_str()),
            Some("tokio runtime scheduling")
        );
    }

    #[tokio::test]
    async fn test_should_reject_invalid_rerank_inputs_with_400() {
        let router = mount_mock_rerank_router();
        let too_many: Vec<String> = (0..=MAX_DOCUMENTS).map(|i| format!("doc {i}")).collect();
        let cases = [
            serde_json::json!({"query": "hello", "documents": []}),
            serde_json::json!({"query": "hello", "documents": too_many}),
            serde_json::json!({"query": "q".repeat(MAX_QUERY_BYTES + 1), "documents": ["ok"]}),
            serde_json::json!({"query": "   ", "documents": ["ok"]}),
            serde_json::json!({"query": "hello", "documents": ["d".repeat(MAX_DOC_BYTES + 1)]}),
            serde_json::json!({"query": "hello", "documents": ["ok"], "instruction": "i".repeat(MAX_INSTRUCTION_BYTES + 1)}),
            serde_json::json!({"model": "m".repeat(MAX_MODEL_ID_BYTES + 1), "query": "hello", "documents": ["ok"]}),
            serde_json::json!({"query": "hello", "documents": ["ok"], "top_n": 0}),
        ];
        for (idx, payload) in cases.into_iter().enumerate() {
            let (status, body) = post_json(router.clone(), payload).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "case {idx}: body={body}");
        }
    }

    #[tokio::test]
    async fn test_should_handle_missing_and_incompatible_rerank_models() {
        let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
        let (status, body) = post_json(
            build_rerank_v1_router(models.clone(), None, 300),
            serde_json::json!({"query": "hello", "documents": ["world"]}),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body={body}");
        assert_eq!(body["code"], "model_not_available");

        let (status, body) = post_json(mount_mock_rerank_router(), serde_json::json!({"model": "does-not-exist", "query": "hello", "documents": ["world"]})).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "body={body}");
        assert_eq!(body["code"], "not_found");

        models.register_model(
            ModelDescriptor {
                id: "chat-only".to_owned(),
                family: "chat".to_owned(),
                capabilities: vec![ModelCapability::Chat],
                estimated_bytes: 1024,
                source_path: None,
                default_keep_alive_s: Some(60),
            },
            Arc::new(MockLoader(false)),
        );
        let (status, body) = post_json(
            build_rerank_v1_router(models, Some("chat-only".to_owned()), 300),
            serde_json::json!({"query": "hello", "documents": ["world"]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
        assert_eq!(body["code"], "invalid_request_error");
    }
}
