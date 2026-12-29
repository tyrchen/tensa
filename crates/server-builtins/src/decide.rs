//! On-demand Strands Decider v2 System-1 structured decision plugin (`POST /v1/decide`) backed by
//! [`tensa_runtime::ModelManager`] (`clade:RFC-135`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    fmt,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
};
use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    host::{HostError, RegistrationMode},
    plugin::{CapabilityPlugin, PluginContext, PluginRegistration},
    routes::{api_error, parse_keep_alive_header},
};
use tensa_strands_decider::{DecideRequest, StrandsDeciderModel};

const GIB: u64 = 1024 * 1024 * 1024;
const MAX_ADAPTER_ID_BYTES: usize = 64;
const MAX_ADAPTER_PATH_BYTES: usize = 1024;
const MAX_ADAPTER_CONFIG_BYTES: u64 = 64 * 1024;
const MAX_ADAPTER_WEIGHTS_BYTES: u64 = 2 * GIB;

/// Declarative specification for a zero-overhead merged PEFT LoRA adapter on Strands Decider v2.
#[derive(Debug, Clone)]
pub struct DeciderAdapterSpec {
    /// Registered model ID exposed via `/v1/runtime/models` and selectable via `POST /v1/decide`.
    pub id: String,
    /// Directory containing `adapter_config.json` and `adapter_model.safetensors`.
    pub adapter_dir: PathBuf,
    /// Optional base decider model ID (defaults to the first registered decider checkpoint).
    pub base_model_id: Option<String>,
}

/// Parses a CLI / env adapter specification of the form `NAME=PATH` or `NAME@BASE_ID=PATH`.
///
/// # Errors
///
/// Returns an error string when the specification is malformed or contains invalid identifiers.
pub fn parse_decider_adapter_spec(raw: &str) -> Result<DeciderAdapterSpec, String> {
    let trimmed = raw.trim();
    let Some((lhs, rhs)) = trimmed.split_once('=') else {
        return Err(format!(
            "invalid --decider-adapter `{raw}`: expected `NAME=PATH` or `NAME@BASE_ID=PATH`"
        ));
    };
    let (raw_id, base_model_id) = match lhs.split_once('@') {
        Some((id_part, base_part)) => (id_part, Some(validate_adapter_id(base_part)?)),
        None => (lhs, None),
    };
    let id = validate_adapter_id(raw_id)?;
    let path_str = rhs.trim();
    if path_str.is_empty() || path_str.len() > MAX_ADAPTER_PATH_BYTES {
        return Err(format!(
            "invalid adapter path for `{id}`: path must be 1..={MAX_ADAPTER_PATH_BYTES} bytes"
        ));
    }
    Ok(DeciderAdapterSpec {
        id,
        adapter_dir: PathBuf::from(path_str),
        base_model_id,
    })
}

pub(crate) fn validate_adapter_id(raw: &str) -> Result<String, String> {
    let id = raw.trim();
    if id.is_empty() || id.len() > MAX_ADAPTER_ID_BYTES {
        return Err(format!(
            "adapter model id must be 1..={MAX_ADAPTER_ID_BYTES} bytes"
        ));
    }
    if id == "." || id == ".." || id == "strands-decider-latest" {
        return Err(format!("adapter model id `{id}` is reserved"));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(format!(
            "adapter model id `{id}` must match ^[a-zA-Z0-9._-]+$"
        ));
    }
    Ok(id.to_owned())
}

#[allow(clippy::disallowed_methods)]
pub(crate) fn validate_adapter_dir(raw: &Path) -> Result<PathBuf, String> {
    let raw_str = raw.to_string_lossy();
    if raw_str.is_empty() || raw_str.len() > MAX_ADAPTER_PATH_BYTES {
        return Err(format!(
            "adapterDir must be 1..={MAX_ADAPTER_PATH_BYTES} bytes"
        ));
    }
    if raw_str.bytes().any(|b| b == 0) {
        return Err("adapterDir must not contain NUL bytes".to_owned());
    }
    for comp in raw.components() {
        if matches!(comp, Component::ParentDir) {
            return Err("adapterDir must not contain `..` path traversal components".to_owned());
        }
    }
    if !raw.is_dir() {
        return Err(format!(
            "adapterDir `{}` does not exist or is not a directory",
            raw.display()
        ));
    }
    let canonical = std::fs::canonicalize(raw).map_err(|err| {
        format!(
            "failed to canonicalize adapterDir `{}`: {err}",
            raw.display()
        )
    })?;
    let cfg_path = canonical.join("adapter_config.json");
    let st_path = canonical.join("adapter_model.safetensors");
    let cfg_meta = std::fs::metadata(&cfg_path).map_err(|_| {
        format!(
            "adapterDir `{}` is missing `adapter_config.json`",
            canonical.display()
        )
    })?;
    if !cfg_meta.is_file() || cfg_meta.len() > MAX_ADAPTER_CONFIG_BYTES {
        return Err(format!(
            "`adapter_config.json` must be a regular file <= {MAX_ADAPTER_CONFIG_BYTES} bytes"
        ));
    }
    let st_meta = std::fs::metadata(&st_path).map_err(|_| {
        format!(
            "adapterDir `{}` is missing `adapter_model.safetensors`",
            canonical.display()
        )
    })?;
    if !st_meta.is_file() || st_meta.len() > MAX_ADAPTER_WEIGHTS_BYTES {
        return Err(format!(
            "`adapter_model.safetensors` must be a regular file <= {MAX_ADAPTER_WEIGHTS_BYTES} \
             bytes"
        ));
    }
    Ok(canonical)
}

/// Built-in Strands Decider v2 catalog `(model_id, hf_repo_id, estimated_gib)`.
const BUILTIN_DECIDER_REPOS: &[(&str, &str, u64)] = &[
    (
        "strands-decider-e2b",
        "StrandsAgents/strands-decider-E2B-gemma4-v2-2611",
        9,
    ),
    (
        "strands-decider-e4b",
        "StrandsAgents/strands-decider-E4B-gemma4-v2-2611",
        15,
    ),
    (
        "strands-decider-12b",
        "StrandsAgents/strands-decider-12B-gemma4-v2-2611",
        23,
    ),
];

/// Resident GPU Strands Decider v2 handle managed by [`ModelManager`].
pub struct LoadedStrandsDecider {
    model: Option<Arc<StrandsDeciderModel<tensa::DefaultBackend>>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
}

impl std::fmt::Debug for LoadedStrandsDecider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedStrandsDecider")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl LoadedStrandsDecider {
    fn model(&self) -> Option<Arc<StrandsDeciderModel<tensa::DefaultBackend>>> {
        self.model.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedStrandsDecider {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.model.take();
        });
    }
}

impl LoadedModel for LoadedStrandsDecider {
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

/// On-demand loader for a Gemma 4 Strands Decider v2 checkpoint directory, with optional
/// zero-overhead in-place PEFT LoRA adapter fusion on load (`clade:RES-233`, P3).
#[derive(Debug)]
pub struct StrandsDeciderLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    adapter_dir: Option<PathBuf>,
}

impl ModelLoader for StrandsDeciderLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let model =
            StrandsDeciderModel::load(Arc::clone(&self.backend), &model_dir).map_err(|err| {
                RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: err.to_string(),
                }
            })?;
        let merged_adapters = if let Some(ref adapter_dir) = self.adapter_dir {
            model
                .apply_peft_adapter(adapter_dir)
                .map_err(|err| RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: format!(
                        "failed to apply PEFT adapter `{}`: {err}",
                        adapter_dir.display()
                    ),
                })?
        } else {
            0
        };
        let memory_bytes = model.memory_bytes() as u64;
        tracing::info!(
            model_id = %model_id,
            memory_mib = memory_bytes / (1024 * 1024),
            dir = %model_dir.display(),
            merged_adapters,
            "loaded Strands Decider v2 model"
        );
        let mut runtime_metadata = std::collections::BTreeMap::new();
        if let Some(ref adapter_dir) = self.adapter_dir {
            let label = adapter_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("peft");
            runtime_metadata.insert("adapter".to_owned(), label.to_owned());
            runtime_metadata.insert("merged_layers".to_owned(), merged_adapters.to_string());
        } else {
            runtime_metadata.insert("adapter".to_owned(), "base".to_owned());
        }
        Ok(Box::new(LoadedStrandsDecider {
            model: Some(Arc::new(model)),
            backend: Arc::clone(&self.backend),
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Decide],
            runtime_metadata,
        }))
    }
}

type AdapterLoaderFactory = Arc<dyn Fn(PathBuf, PathBuf) -> Arc<dyn ModelLoader> + Send + Sync>;

/// Request body for `POST /v1/decide/adapters` dynamic zero-overhead PEFT adapter registration.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RegisterAdapterRequest {
    /// New model identifier exposed on `/v1/decide` and `/v1/runtime/models`.
    pub id: String,
    /// Local directory containing `adapter_config.json` and `adapter_model.safetensors`.
    pub adapter_dir: String,
    /// Optional base Strands Decider model ID (defaults to the server's default decider model).
    #[serde(default)]
    pub base_model_id: Option<String>,
}

/// Response body returned by `POST /v1/decide/adapters` (HTTP 201 Created).
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RegisterAdapterResponse {
    /// Registered adapter-backed model identifier.
    pub id: String,
    /// Base Strands Decider model identifier whose checkpoint weights are fused on load.
    pub base_model_id: String,
    /// Canonicalized local PEFT adapter directory.
    pub adapter_dir: String,
    /// Registration status (`"registered"`).
    pub status: &'static str,
}

/// Shared router state for `POST /v1/decide` and `POST /v1/decide/adapters`.
#[derive(Clone)]
pub struct DecideRouterState {
    models: ModelManager,
    default_model_id: Option<String>,
    default_keep_alive_s: u64,
    loader_factory: Option<AdapterLoaderFactory>,
}

impl fmt::Debug for DecideRouterState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecideRouterState")
            .field("default_model_id", &self.default_model_id)
            .field("default_keep_alive_s", &self.default_keep_alive_s)
            .field("has_loader_factory", &self.loader_factory.is_some())
            .finish_non_exhaustive()
    }
}

/// Builds the `/v1` sub-router exposing `POST /v1/decide` and `POST /v1/decide/adapters`.
pub fn decide_v1_router(state: DecideRouterState) -> Router {
    Router::new()
        .route("/decide", post(post_decide))
        .route("/decide/adapters", post(post_register_adapter))
        .with_state(state)
}

async fn post_register_adapter(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<DecideRouterState>,
    Json(req): Json<RegisterAdapterRequest>,
) -> Response {
    let adapter_id = match validate_adapter_id(&req.id) {
        Ok(id) => id,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let canonical_dir = match validate_adapter_dir(Path::new(&req.adapter_dir)) {
        Ok(dir) => dir,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let Some(ref factory) = state.loader_factory else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            "adapter registration is unavailable on this router instance",
        );
    };

    let base_id =
        match tensa_server::chat_catalog::requested_id(&catalog, req.base_model_id.as_deref()) {
            Some(raw) => match validate_adapter_id(raw) {
                Ok(id) => id,
                Err(msg) => {
                    return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
                }
            },
            None => match state.default_model_id.as_deref() {
                Some(id) => id.to_owned(),
                None => {
                    return api_error(
                        StatusCode::NOT_FOUND,
                        "model_not_found",
                        NO_DECIDER_MODEL_HINT,
                    );
                }
            },
        };

    let existing = state.models.list_models();
    if existing.iter().any(|m| m.descriptor.id == adapter_id)
        || catalog.as_ref().is_some_and(|c| {
            c.aliases.contains_key(&adapter_id) || c.entries.contains_key(&adapter_id)
        })
    {
        return api_error(
            StatusCode::CONFLICT,
            "model_already_exists",
            format!("model `{adapter_id}` is already registered"),
        );
    }

    let Some(base_snapshot) = existing
        .iter()
        .find(|m| m.descriptor.id == base_id && m.descriptor.family == "strands-decider")
    else {
        return api_error(
            StatusCode::NOT_FOUND,
            "model_not_found",
            format!("base Strands Decider model `{base_id}` is not registered"),
        );
    };

    let Some(base_dir) = base_snapshot.descriptor.source_path.clone() else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("base model `{base_id}` has no local checkpoint directory"),
        );
    };

    let loader = factory(base_dir.clone(), canonical_dir.clone());
    state.models.register_model(
        ModelDescriptor {
            id: adapter_id.clone(),
            family: "strands-decider".to_owned(),
            capabilities: vec![ModelCapability::Decide],
            estimated_bytes: base_snapshot.descriptor.estimated_bytes,
            source_path: Some(base_dir),
            default_keep_alive_s: base_snapshot
                .descriptor
                .default_keep_alive_s
                .or(Some(state.default_keep_alive_s)),
        },
        loader,
    );

    tracing::info!(
        adapter_id = %adapter_id,
        base_model_id = %base_id,
        adapter_dir = %canonical_dir.display(),
        "registered zero-overhead Strands Decider PEFT adapter"
    );

    (
        StatusCode::CREATED,
        Json(RegisterAdapterResponse {
            id: adapter_id,
            base_model_id: base_id,
            adapter_dir: canonical_dir.display().to_string(),
            status: "registered",
        }),
    )
        .into_response()
}

const NO_DECIDER_MODEL_HINT: &str = "no Strands Decider v2 model is cached locally; run `tensa \
                                     pull strands-decider-e2b` (or `strands-decider-e4b` / \
                                     `strands-decider-12b`) and restart `tensa serve`";

async fn post_decide(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<DecideRouterState>,
    headers: HeaderMap,
    Json(req): Json<DecideRequest>,
) -> Response {
    let keep_alive = parse_keep_alive_header(&headers);
    let requested_id =
        match tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "strands-decider-latest")
        {
            Some(id) => id.to_owned(),
            None => match state.default_model_id.as_deref() {
                Some(id) => id.to_owned(),
                None => {
                    return api_error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "model_unavailable",
                        NO_DECIDER_MODEL_HINT,
                    );
                }
            },
        };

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
        Ok(l) => l,
        Err(err) => {
            let msg = if state.default_model_id.is_none() {
                format!("{err}; {NO_DECIDER_MODEL_HINT}")
            } else {
                err.to_string()
            };
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "model_unavailable", msg);
        }
    };

    let Some(loaded) = lease.downcast_ref::<LoadedStrandsDecider>() else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{requested_id}` does not support /v1/decide"),
        );
    };
    let Some(model) = loaded.model() else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            format!("model `{requested_id}` is unloading"),
        );
    };

    let model_id_for_resp = requested_id.clone();
    let result = tokio::task::spawn_blocking(move || model.decide(&req, &model_id_for_resp)).await;
    drop(lease);

    match result {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err(err)) => api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            err.to_string(),
        ),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("decide worker failed: {err}"),
        ),
    }
}

/// Resolves the newest cached HuggingFace snapshot containing `decision_config.json` and
/// `readout.safetensors`. Called once synchronously during startup plugin registration.
#[allow(clippy::disallowed_methods)]
fn find_cached_decider_snapshot(model_id: &str, repo_id: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
    let folder = format!("models--{}", repo_id.replace('/', "--"));
    let snapshots = hub.join(folder).join("snapshots");
    let entries = std::fs::read_dir(&snapshots).ok()?;
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut missing_decision_cfg: Option<PathBuf> = None;
    for p in entries.flatten().map(|e| e.path()) {
        if !p.is_dir()
            || !p.join("config.json").is_file()
            || !p.join("readout.safetensors").is_file()
        {
            continue;
        }
        if p.join("decision_config.json").is_file() {
            dirs.push(p);
        } else {
            missing_decision_cfg = Some(p);
        }
    }
    dirs.sort();
    if let Some(found) = dirs.pop() {
        return Some(found);
    }
    if let Some(incomplete) = missing_decision_cfg {
        tracing::warn!(
            model_id,
            dir = %incomplete.display(),
            "cached Strands Decider v2 snapshot is missing `decision_config.json`; re-run `tensa \
             pull {model_id}` to fetch it"
        );
    }
    None
}

/// Open-Closed [`CapabilityPlugin`] registering cached Strands Decider v2 checkpoints
/// (`E2B` / `E4B` / `12B`), zero-overhead merged PEFT LoRA adapters, and mounting
/// `POST /v1/decide` + `POST /v1/decide/adapters`.
#[derive(Debug)]
pub struct StrandsDeciderPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
    adapters: Vec<DeciderAdapterSpec>,
}

impl StrandsDeciderPlugin {
    /// Creates a new Strands Decider v2 plugin with optional explicit local checkpoint override.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: Option<PathBuf>,
        model_id: String,
    ) -> Self {
        Self {
            backend,
            model_dir,
            model_id,
            adapters: Vec::new(),
        }
    }

    /// Attaches startup PEFT LoRA adapters merged in-place at load time with zero inference
    /// overhead (`clade:RES-233`, P3).
    #[must_use]
    pub fn with_adapters(mut self, adapters: Vec<DeciderAdapterSpec>) -> Self {
        self.adapters = adapters;
        self
    }
}

impl CapabilityPlugin for StrandsDeciderPlugin {
    fn name(&self) -> &'static str {
        "strands-decider"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        self.register_with(ctx, RegistrationMode::Serve)
            .map(Some)
            .map_err(|err| err.to_string())
    }
}

impl StrandsDeciderPlugin {
    pub(crate) fn register_with(
        &self,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        let mut registered: Vec<String> = Vec::new();
        let mut base_sources: Vec<(String, PathBuf, u64)> = Vec::new();

        if let Some(ref explicit_dir) = self.model_dir {
            let loader = Arc::new(StrandsDeciderLoader {
                backend: Arc::clone(&self.backend),
                model_dir: explicit_dir.clone(),
                adapter_dir: None,
            });
            crate::adapters::insert_model(
                ctx.models,
                ModelDescriptor {
                    id: self.model_id.clone(),
                    family: "strands-decider".to_owned(),
                    capabilities: vec![ModelCapability::Decide],
                    estimated_bytes: 9 * GIB,
                    source_path: Some(explicit_dir.clone()),
                    default_keep_alive_s: Some(ctx.default_keep_alive_s),
                },
                loader,
            )?;
            registered.push(self.model_id.clone());
            base_sources.push((self.model_id.clone(), explicit_dir.clone(), 9 * GIB));
        } else {
            for &(id, repo, est_gib) in BUILTIN_DECIDER_REPOS {
                if let Some(dir) = find_cached_decider_snapshot(id, repo) {
                    let loader = Arc::new(StrandsDeciderLoader {
                        backend: Arc::clone(&self.backend),
                        model_dir: dir.clone(),
                        adapter_dir: None,
                    });
                    crate::adapters::insert_model(
                        ctx.models,
                        ModelDescriptor {
                            id: id.to_owned(),
                            family: "strands-decider".to_owned(),
                            capabilities: vec![ModelCapability::Decide],
                            estimated_bytes: est_gib * GIB,
                            source_path: Some(dir.clone()),
                            default_keep_alive_s: Some(ctx.default_keep_alive_s),
                        },
                        loader,
                    )?;
                    registered.push(id.to_owned());
                    base_sources.push((id.to_owned(), dir, est_gib * GIB));
                }
            }
        }

        let default_model_id = registered.first().cloned();

        for spec in &self.adapters {
            let adapter_id =
                validate_adapter_id(&spec.id).map_err(HostError::InvalidConfiguration)?;
            if registered.iter().any(|existing| existing == &adapter_id) {
                return Err(HostError::InvalidConfiguration(format!(
                    "duplicate Strands Decider adapter model id `{adapter_id}`"
                )));
            }
            let canonical_adapter =
                validate_adapter_dir(&spec.adapter_dir).map_err(HostError::InvalidConfiguration)?;
            let target_base = spec
                .base_model_id
                .as_deref()
                .or(default_model_id.as_deref())
                .ok_or_else(|| {
                    format!(
                        "cannot register adapter `{adapter_id}`: no base Strands Decider model is \
                         cached locally"
                    )
                })
                .map_err(HostError::InvalidConfiguration)?;
            let (_, base_dir, est_bytes) = base_sources
                .iter()
                .find(|(id, _, _)| id == target_base)
                .ok_or_else(|| {
                    format!("adapter `{adapter_id}` references unknown base model `{target_base}`")
                })
                .map_err(HostError::InvalidConfiguration)?;
            let loader = Arc::new(StrandsDeciderLoader {
                backend: Arc::clone(&self.backend),
                model_dir: base_dir.clone(),
                adapter_dir: Some(canonical_adapter.clone()),
            });
            crate::adapters::insert_model(
                ctx.models,
                ModelDescriptor {
                    id: adapter_id.clone(),
                    family: "strands-decider".to_owned(),
                    capabilities: vec![ModelCapability::Decide],
                    estimated_bytes: *est_bytes,
                    source_path: Some(base_dir.clone()),
                    default_keep_alive_s: Some(ctx.default_keep_alive_s),
                },
                loader,
            )?;
            tracing::info!(
                adapter_id = %adapter_id,
                base_model_id = %target_base,
                adapter_dir = %canonical_adapter.display(),
                "registered startup Strands Decider PEFT adapter"
            );
            registered.push(adapter_id);
        }

        let advertised_capabilities = if default_model_id.is_some() {
            vec!["decide".to_owned()]
        } else {
            Vec::new()
        };

        let backend_for_factory = Arc::clone(&self.backend);
        let loader_factory: AdapterLoaderFactory = Arc::new(move |model_dir, adapter_dir| {
            Arc::new(StrandsDeciderLoader {
                backend: Arc::clone(&backend_for_factory),
                model_dir,
                adapter_dir: Some(adapter_dir),
            })
        });

        // Always mount `POST /v1/decide` so callers receive a structured JSON 503 error instead of
        // falling through to the Studio SPA fallback (405 Method Not Allowed with an empty body)
        // when no Strands Decider checkpoint is cached locally yet.
        Ok(PluginRegistration {
            registered_models: registered,
            advertised_capabilities,
            preload_models: Vec::new(),
            v1_router: (mode != RegistrationMode::Additional).then(|| {
                decide_v1_router(DecideRouterState {
                    models: ctx.models.clone(),
                    default_model_id,
                    default_keep_alive_s: ctx.default_keep_alive_s,
                    loader_factory: Some(loader_factory),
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

    use super::{DecideRouterState, decide_v1_router};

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

    #[tokio::test]
    async fn test_should_return_json_503_when_no_decider_model_is_registered() {
        let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());

        for payload in [
            serde_json::json!({
                "model": "strands-decider-e2b",
                "state": "test ticket",
                "questions": {
                    "urgent": {
                        "type": "noul",
                        "instructions": "Is this urgent?"
                    }
                }
            }),
            serde_json::json!({
                "state": "test ticket",
                "questions": {
                    "urgent": {
                        "type": "noul",
                        "instructions": "Is this urgent?"
                    }
                }
            }),
        ] {
            let app = decide_v1_router(DecideRouterState {
                models: models.clone(),
                default_model_id: None,
                default_keep_alive_s: 300,
                loader_factory: None,
            });

            let req = Request::builder()
                .method("POST")
                .uri("/decide")
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .expect("build request");

            let resp = app.oneshot(req).await.expect("service call");
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

            let body = to_bytes(resp.into_body(), 64 * 1024)
                .await
                .expect("read body");
            let json: serde_json::Value =
                serde_json::from_slice(&body).expect("response must be valid JSON");
            let msg = json.get("error").and_then(|v| v.as_str()).unwrap_or("");
            assert!(
                msg.contains("tensa pull strands-decider-e2b"),
                "unexpected error message: {json}"
            );
            assert_eq!(
                json.get("code").and_then(|v| v.as_str()),
                Some("model_unavailable")
            );
        }
    }

    #[derive(Debug)]
    struct DummyLoader;

    impl tensa_runtime::ModelLoader for DummyLoader {
        fn load(
            &self,
            desc: &tensa_runtime::ModelDescriptor,
        ) -> tensa_runtime::Result<Box<dyn tensa_runtime::LoadedModel>> {
            Err(tensa_runtime::RuntimeError::LoadFailed {
                id: desc.id.clone(),
                reason: "dummy loader".to_owned(),
            })
        }
    }

    #[tokio::test]
    #[allow(clippy::disallowed_methods)]
    async fn test_should_register_valid_peft_adapter_and_reject_invalid_requests() {
        use std::path::PathBuf;

        let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
        models.register_model(
            tensa_runtime::ModelDescriptor {
                id: "strands-decider-e2b".to_owned(),
                family: "strands-decider".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Decide],
                estimated_bytes: 9 * 1024 * 1024 * 1024,
                source_path: Some(PathBuf::from("/tmp/base-model")),
                default_keep_alive_s: Some(300),
            },
            Arc::new(DummyLoader),
        );

        let tmp_dir =
            std::env::temp_dir().join(format!("tensa_decide_adapter_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create adapter dir");
        std::fs::write(
            tmp_dir.join("adapter_config.json"),
            r#"{"r": 16, "lora_alpha": 32.0}"#,
        )
        .expect("write adapter_config");
        std::fs::write(tmp_dir.join("adapter_model.safetensors"), b"dummy")
            .expect("write safetensors");

        let state = DecideRouterState {
            models: models.clone(),
            default_model_id: Some("strands-decider-e2b".to_owned()),
            default_keep_alive_s: 300,
            loader_factory: Some(Arc::new(|_, _| Arc::new(DummyLoader))),
        };

        // 1. Valid registration -> 201 Created
        let resp = decide_v1_router(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/decide/adapters")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "id": "banking77-lora",
                            "adapterDir": tmp_dir.display().to_string(),
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("call");
        assert_eq!(resp.status(), StatusCode::CREATED);
        assert!(
            models
                .list_models()
                .iter()
                .any(|m| m.descriptor.id == "banking77-lora"),
            "registered adapter must appear in ModelManager catalog"
        );

        // 2. Duplicate registration -> 409 Conflict
        let resp_dup = decide_v1_router(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/decide/adapters")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "id": "banking77-lora",
                            "adapterDir": tmp_dir.display().to_string(),
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("call");
        assert_eq!(resp_dup.status(), StatusCode::CONFLICT);

        // 3. Invalid ID (whitespace / shell chars) -> 400 Bad Request
        let resp_bad_id = decide_v1_router(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/decide/adapters")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "id": "bad id; rm -rf /",
                            "adapterDir": tmp_dir.display().to_string(),
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("call");
        assert_eq!(resp_bad_id.status(), StatusCode::BAD_REQUEST);

        // 4. Path traversal `..` -> 400 Bad Request
        let resp_trav = decide_v1_router(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/decide/adapters")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "id": "evil-adapter",
                            "adapterDir": format!("{}/../etc", tmp_dir.display()),
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("call");
        assert_eq!(resp_trav.status(), StatusCode::BAD_REQUEST);

        // 5. Missing adapter_model.safetensors -> 400 Bad Request
        std::fs::remove_file(tmp_dir.join("adapter_model.safetensors")).expect("rm st");
        let resp_missing = decide_v1_router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/decide/adapters")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "id": "incomplete-adapter",
                            "adapterDir": tmp_dir.display().to_string(),
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("call");
        assert_eq!(resp_missing.status(), StatusCode::BAD_REQUEST);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_should_parse_decider_adapter_specs() {
        let s1 = super::parse_decider_adapter_spec("banking77=/tmp/b77").expect("parse");
        assert_eq!(s1.id, "banking77");
        assert_eq!(s1.base_model_id, None);
        assert_eq!(s1.adapter_dir.to_string_lossy(), "/tmp/b77");

        let s2 =
            super::parse_decider_adapter_spec("b77-e4b@strands-decider-e4b=/tmp/b77").expect("ok");
        assert_eq!(s2.id, "b77-e4b");
        assert_eq!(s2.base_model_id.as_deref(), Some("strands-decider-e4b"));

        assert!(super::parse_decider_adapter_spec("missing_equals").is_err());
        assert!(super::parse_decider_adapter_spec("bad/id=/tmp/x").is_err());
    }
}
