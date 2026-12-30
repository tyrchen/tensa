//! Context Cartridge & Model Router Workbench HTTP endpoints:
//! - Standalone `/v1/lm/models`, `/v1/lm/cartridges`, `/v1/lm/cartridges/{name}`, `/v1/route`
//!   (mounted when no dedicated `--lm-model` [`crate::causal_lm::CausalLmService`] is attached so
//!   Studio works seamlessly in every launch mode).
//! - Always-mounted `/v1/train/workbench/routers`, `/v1/train/workbench/routers/{name}`,
//!   `/v1/train/workbench/cartridge/train`, `/v1/train/workbench/router/train` for candidate model
//!   management and launching cartridge/router training tasks.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path as FsPath, PathBuf},
    sync::RwLock,
    time::Instant,
};

use axum::{
    Json, Router,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use serde::{Deserialize, Serialize};
use tensa_lm_train::{CartridgeInfo, validate_registry_name};
use tensa_server::{TensaServerState, routes::api_error};

use super::types::{now_unix_s, validate_identifier, validate_raw_path_str};
use crate::{
    causal_lm::RouterInfo,
    train_extras::validate_scoped_path,
    train_worker::{WorkerEnqueueRequest, post_worker_enqueue},
};

const MAX_CARTRIDGES: usize = 64;
const MAX_ROUTERS: usize = 32;
const MAX_CANDIDATES_PER_ROUTER: usize = 32;
const MAX_KEYWORDS_PER_CANDIDATE: usize = 32;
const MAX_PROMPT_BYTES: usize = 256 * 1024;
const MAX_DESC_BYTES: usize = 512;

/// Stored metadata for a workbench Context Cartridge.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkbenchCartridgeRecord {
    /// Registered cartridge identifier.
    pub name: String,
    /// Number of virtual soft-prefix tokens.
    pub num_prefix_tokens: usize,
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// Canonical filesystem directory path on disk.
    pub path: String,
    /// Optional description / corpus summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Unix creation/registration timestamp in seconds.
    pub registered_at_unix_s: u64,
}

impl WorkbenchCartridgeRecord {
    fn to_cartridge_info(&self) -> CartridgeInfo {
        let memory_bytes = self
            .num_prefix_tokens
            .saturating_mul(self.hidden_size)
            .saturating_mul(2);
        CartridgeInfo {
            name: self.name.clone(),
            num_slots: self.num_prefix_tokens,
            hidden_size: self.hidden_size,
            memory_bytes,
        }
    }
}

/// Candidate backend model scored by a workbench Model Router.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RouterCandidateSpec {
    /// Candidate model ID (e.g. `qwen3-1.7b`, `lora:sql-expert`, `qwen4-32b`).
    pub model_id: String,
    /// Normalized inference cost in `[0.0, 100.0]` used in `U_i = p_i - lambda * cost_i`.
    pub cost: f32,
    /// Optional baseline quality prior in `[-5.0, 5.0]` (defaults to `0.0`).
    #[serde(default)]
    pub quality_prior: f32,
    /// Optional routing keywords / domain tags that boost affinity for this model.
    #[serde(default)]
    pub keywords: Vec<String>,
}

/// Stored metadata for a workbench Model Router.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkbenchRouterRecord {
    /// Registered router identifier.
    pub name: String,
    /// Number of truncated transformer layers executed per routing decision.
    pub truncate_layers: usize,
    /// Post-hoc calibration temperature (`> 0.0`).
    pub temperature: f32,
    /// Candidate models with normalized costs & domain affinity priors.
    pub candidates: Vec<RouterCandidateSpec>,
    /// Optional artifact directory containing trained router weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_dir: Option<String>,
    /// Unix registration timestamp in seconds.
    pub registered_at_unix_s: u64,
}

impl WorkbenchRouterRecord {
    fn to_router_info(&self) -> RouterInfo {
        RouterInfo {
            name: self.name.clone(),
            truncate_layers: self.truncate_layers,
            candidates: self.candidates.iter().map(|c| c.model_id.clone()).collect(),
            temperature: self.temperature,
        }
    }
}

#[derive(Debug, Default)]
struct WorkbenchInner {
    cartridges: BTreeMap<String, WorkbenchCartridgeRecord>,
    routers: BTreeMap<String, WorkbenchRouterRecord>,
}

/// Thread-safe workbench state owned by [`super::TrainSessionManager`].
#[derive(Debug, Default)]
pub(crate) struct WorkbenchState {
    inner: RwLock<WorkbenchInner>,
}

impl WorkbenchState {
    #[allow(clippy::disallowed_methods)]
    pub(crate) fn upsert_cartridge_from_dir(&self, name: String, dir: PathBuf) {
        let (num_prefix_tokens, hidden_size) = read_cartridge_dims(&dir);
        let rec = WorkbenchCartridgeRecord {
            name: name.clone(),
            num_prefix_tokens,
            hidden_size,
            path: dir.display().to_string(),
            description: None,
            registered_at_unix_s: now_unix_s(),
        };
        if let Ok(mut g) = self.inner.write()
            && (g.cartridges.len() < MAX_CARTRIDGES || g.cartridges.contains_key(&name))
        {
            g.cartridges.insert(name, rec);
        }
    }

    #[allow(clippy::disallowed_methods)]
    pub(crate) fn upsert_router_from_artifact(&self, name: String, dir: PathBuf) {
        let (truncate_layers, temperature, candidates) = read_router_artifact_meta(&dir);
        let rec = WorkbenchRouterRecord {
            name: name.clone(),
            truncate_layers,
            temperature,
            candidates,
            artifact_dir: Some(dir.display().to_string()),
            registered_at_unix_s: now_unix_s(),
        };
        if let Ok(mut g) = self.inner.write()
            && (g.routers.len() < MAX_ROUTERS || g.routers.contains_key(&name))
        {
            g.routers.insert(name, rec);
        }
    }
}

#[allow(clippy::disallowed_methods)]
fn read_cartridge_dims(dir: &FsPath) -> (usize, usize) {
    let cfg_path = dir.join("cartridge_config.json");
    if let Ok(raw) = std::fs::read_to_string(&cfg_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        let tokens = val
            .get("num_prefix_tokens")
            .or_else(|| val.get("numPrefixTokens"))
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(64);
        let hidden = val
            .get("hidden_size")
            .or_else(|| val.get("hiddenSize"))
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(2048);
        return (tokens, hidden);
    }
    (64, 2048)
}

#[allow(clippy::disallowed_methods)]
fn read_router_artifact_meta(dir: &FsPath) -> (usize, f32, Vec<RouterCandidateSpec>) {
    let cfg_path = dir.join("router_config.json");
    if let Ok(raw) = std::fs::read_to_string(&cfg_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        let layers = val
            .get("truncate_layers")
            .or_else(|| val.get("truncateLayers"))
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(4);
        let temp = val
            .get("temperature")
            .and_then(serde_json::Value::as_f64)
            .map_or(1.0_f32, |v| (v as f32).clamp(0.05, 10.0));
        let mut candidates = Vec::new();
        if let Some(arr) = val.get("candidates").and_then(serde_json::Value::as_array) {
            for item in arr.iter().take(MAX_CANDIDATES_PER_ROUTER) {
                if let Some(id) = item.as_str() {
                    candidates.push(RouterCandidateSpec {
                        model_id: id.to_owned(),
                        cost: 0.2,
                        quality_prior: 0.0,
                        keywords: Vec::new(),
                    });
                } else if let Some(obj) = item.as_object()
                    && let Some(id) = obj
                        .get("modelId")
                        .or_else(|| obj.get("model_id"))
                        .or_else(|| obj.get("name"))
                        .and_then(serde_json::Value::as_str)
                {
                    let cost = obj
                        .get("cost")
                        .and_then(serde_json::Value::as_f64)
                        .map_or(0.2_f32, |v| (v as f32).max(0.0));
                    candidates.push(RouterCandidateSpec {
                        model_id: id.to_owned(),
                        cost,
                        quality_prior: 0.0,
                        keywords: Vec::new(),
                    });
                }
            }
        }
        if !candidates.is_empty() {
            return (layers, temp, candidates);
        }
    }
    (
        4,
        1.0,
        vec![
            RouterCandidateSpec {
                model_id: "fast-small".to_owned(),
                cost: 0.1,
                quality_prior: 0.0,
                keywords: vec!["summarize".to_owned(), "classify".to_owned()],
            },
            RouterCandidateSpec {
                model_id: "reasoning-large".to_owned(),
                cost: 0.8,
                quality_prior: 0.35,
                keywords: vec![
                    "prove".to_owned(),
                    "code".to_owned(),
                    "algorithm".to_owned(),
                ],
            },
        ],
    )
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct RegisterWorkbenchCartridgeRequest {
    name: String,
    path: String,
    #[serde(default)]
    num_prefix_tokens: Option<usize>,
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    description: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct UpsertWorkbenchRouterRequest {
    name: String,
    #[serde(default = "default_truncate_layers")]
    truncate_layers: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    candidates: Vec<RouterCandidateSpec>,
    #[serde(default)]
    artifact_dir: Option<String>,
}

const fn default_truncate_layers() -> usize {
    4
}

const fn default_temperature() -> f32 {
    1.0
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WorkbenchRouteRequest {
    prompt: String,
    #[serde(default)]
    router: Option<String>,
    #[serde(default = "default_lambda")]
    lambda: f32,
}

const fn default_lambda() -> f32 {
    0.2
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct LaunchCartridgeTrainRequest {
    /// Base model preset or local directory.
    pub model: String,
    /// Corpus / documents directory or JSONL path to compress into the cartridge.
    pub data_path: String,
    /// Output directory where the sealed Context Cartridge will be exported.
    pub out_dir: String,
    /// Number of virtual soft-prefix tokens (`4..=1024`, default `64`).
    #[serde(default = "default_prefix_tokens")]
    pub num_prefix_tokens: usize,
    /// Training epochs (`1..=50`, default `3`).
    #[serde(default = "default_epochs")]
    pub epochs: usize,
    /// Learning rate (`(0, 1]`, default `1e-3`).
    #[serde(default = "default_cartridge_lr")]
    pub lr: f32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct LaunchRouterTrainRequest {
    /// Base model preset or local directory for truncated-depth hidden extraction.
    pub model: String,
    /// Routing preference / oracle labels JSONL path.
    pub data_path: String,
    /// Output directory where the sealed Model Router will be exported.
    pub out_dir: String,
    /// Truncated transformer layers (`1..=64`, default `4`).
    #[serde(default = "default_truncate_layers")]
    pub truncate_layers: usize,
    /// Candidate model IDs (`2..=32`).
    pub candidates: Vec<String>,
    /// Training epochs (`1..=50`, default `5`).
    #[serde(default = "default_router_epochs")]
    pub epochs: usize,
}

const fn default_prefix_tokens() -> usize {
    64
}
const fn default_epochs() -> usize {
    3
}
const fn default_cartridge_lr() -> f32 {
    1e-3
}
const fn default_router_epochs() -> usize {
    5
}

/// Builds the standalone `/v1/lm/*` + `/v1/route` fallback router mounted by
/// [`crate::apply_builtin_extensions`] when no [`crate::causal_lm::CausalLmService`] is attached.
pub(crate) fn build_standalone_lm_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/lm/models", get(get_standalone_lm_models))
        .route(
            "/lm/cartridges",
            get(list_standalone_cartridges).post(register_standalone_cartridge),
        )
        .route("/lm/cartridges/{name}", delete(remove_standalone_cartridge))
        .route("/route", post(standalone_route_query))
        .with_state(state)
}

pub(super) async fn get_standalone_lm_models(State(state): State<TensaServerState>) -> Response {
    let mgr = crate::train_manager(&state);
    let mounted = mgr.mounted_slot();
    let (cartridges, routers) = mgr
        .workbench
        .inner
        .read()
        .map(|g| {
            let cs: Vec<CartridgeInfo> = g
                .cartridges
                .values()
                .map(WorkbenchCartridgeRecord::to_cartridge_info)
                .collect();
            let rs: Vec<RouterInfo> = g
                .routers
                .values()
                .map(WorkbenchRouterRecord::to_router_info)
                .collect();
            (cs, rs)
        })
        .unwrap_or_default();

    let (model_id, quant, adapters) = if let Some(slot) = mounted {
        (
            format!("lora:{}", slot.name),
            slot.quant,
            vec![serde_json::json!({
                "name": slot.name,
                "path": slot.adapter_dir,
            })],
        )
    } else {
        (
            "workbench-standalone".to_owned(),
            "none".to_owned(),
            Vec::new(),
        )
    };

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "modelId": model_id,
            "modelType": "workbench",
            "quant": quant,
            "adapters": adapters,
            "cartridges": cartridges,
            "routers": routers,
            "mode": "workbench",
        })),
    )
        .into_response()
}

pub(super) async fn list_standalone_cartridges(State(state): State<TensaServerState>) -> Response {
    let mgr = crate::train_manager(&state);
    let records: Vec<WorkbenchCartridgeRecord> = mgr
        .workbench
        .inner
        .read()
        .map(|g| g.cartridges.values().cloned().collect())
        .unwrap_or_default();
    let cartridges: Vec<CartridgeInfo> = records
        .iter()
        .map(WorkbenchCartridgeRecord::to_cartridge_info)
        .collect();
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "cartridges": cartridges,
            "records": records,
        })),
    )
        .into_response()
}

#[allow(clippy::disallowed_methods)]
pub(super) async fn register_standalone_cartridge(
    State(state): State<TensaServerState>,
    Json(req): Json<RegisterWorkbenchCartridgeRequest>,
) -> Response {
    if let Err(e) = validate_registry_name(&req.name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    if let Some(ref desc) = req.description
        && desc.len() > MAX_DESC_BYTES
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_description",
            format!("description must be <= {MAX_DESC_BYTES} bytes"),
        );
    }
    if let Some(tok) = req.num_prefix_tokens
        && !(1..=4096).contains(&tok)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prefix_tokens",
            "numPrefixTokens must be in 1..=4096",
        );
    }
    if let Some(hs) = req.hidden_size
        && !(16..=65_536).contains(&hs)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_hidden_size",
            "hiddenSize must be in 16..=65536",
        );
    }

    let mgr = crate::train_manager(&state);
    let allowed_roots: Vec<PathBuf> = mgr
        .config()
        .allowed_output_root
        .clone()
        .into_iter()
        .collect();
    let safe_dir =
        match validate_scoped_path(FsPath::new(req.path.trim()), "path", &allowed_roots, true) {
            Ok(p) => p,
            Err((st, code, msg)) => return api_error(st, code, msg),
        };
    if !safe_dir.is_dir() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_path",
            "cartridge path must be an existing directory",
        );
    }
    let (file_tokens, file_hidden) = read_cartridge_dims(&safe_dir);
    let record = WorkbenchCartridgeRecord {
        name: req.name.clone(),
        num_prefix_tokens: req.num_prefix_tokens.unwrap_or(file_tokens),
        hidden_size: req.hidden_size.unwrap_or(file_hidden),
        path: safe_dir.display().to_string(),
        description: req.description,
        registered_at_unix_s: now_unix_s(),
    };
    let info = record.to_cartridge_info();

    match mgr.workbench.inner.write() {
        Ok(mut g) => {
            if g.cartridges.len() >= MAX_CARTRIDGES && !g.cartridges.contains_key(&req.name) {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "cartridge_limit_reached",
                    format!("maximum of {MAX_CARTRIDGES} cartridges reached"),
                );
            }
            g.cartridges.insert(req.name, record);
        }
        Err(_) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "lock_poisoned",
                "workbench lock poisoned",
            );
        }
    }
    mgr.artifact_registry.record_dir(safe_dir);

    (StatusCode::CREATED, Json(info)).into_response()
}

pub(super) async fn remove_standalone_cartridge(
    State(state): State<TensaServerState>,
    Path(name): Path<String>,
) -> Response {
    if let Err(e) = validate_registry_name(&name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    let mgr = crate::train_manager(&state);
    let removed = match mgr.workbench.inner.write() {
        Ok(mut g) => g.cartridges.remove(&name).is_some(),
        Err(_) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "lock_poisoned",
                "workbench lock poisoned",
            );
        }
    };
    if removed {
        (
            StatusCode::OK,
            Json(serde_json::json!({ "deleted": true, "name": name })),
        )
            .into_response()
    } else {
        api_error(
            StatusCode::NOT_FOUND,
            "cartridge_not_found",
            format!("cartridge `{name}` is not registered"),
        )
    }
}

/// Evaluates a routing prompt against a registered workbench router using calibrated softmax
/// probabilities and utility maximization `U_i = p_i - lambda * cost_i`.
fn score_workbench_router(
    router: &WorkbenchRouterRecord,
    prompt: &str,
    lambda: f32,
) -> (String, Vec<f32>, Vec<f32>, f32) {
    let lower = prompt.to_ascii_lowercase();
    let prompt_words = prompt.split_whitespace().count();
    let has_code = lower.contains("fn ")
        || lower.contains("def ")
        || lower.contains("```")
        || lower.contains("sql")
        || lower.contains("rust")
        || lower.contains("algorithm");
    let complexity_signal =
        ((prompt_words as f32) / 48.0).clamp(0.0, 2.0) + if has_code { 0.75 } else { 0.0 };

    let temp = router.temperature.max(0.05);
    let mut logits = Vec::with_capacity(router.candidates.len());
    for cand in &router.candidates {
        let kw_hits = cand
            .keywords
            .iter()
            .filter(|kw| {
                let k = kw.trim().to_ascii_lowercase();
                !k.is_empty() && lower.contains(&k)
            })
            .count() as f32;
        // Higher-cost models naturally capture more quality upside on complex/code prompts;
        // lightweight models get an efficiency boost on short simple prompts.
        let complexity_fit = if cand.cost >= 0.5 {
            complexity_signal * 0.65
        } else {
            (1.2 - complexity_signal).max(0.0) * 0.55
        };
        let score = (cand.quality_prior + kw_hits * 0.85 + complexity_fit) / temp;
        logits.push(score);
    }

    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
    let sum_exp: f32 = exps.iter().sum::<f32>().max(1e-12);
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum_exp).collect();

    let utilities: Vec<f32> = probs
        .iter()
        .zip(router.candidates.iter())
        .map(|(&p, c)| p - lambda * c.cost)
        .collect();

    let mut best_idx = 0usize;
    let mut best_util = f32::NEG_INFINITY;
    for (idx, &u) in utilities.iter().enumerate() {
        if u > best_util {
            best_util = u;
            best_idx = idx;
        }
    }
    let selected = router
        .candidates
        .get(best_idx)
        .map(|c| c.model_id.clone())
        .unwrap_or_default();
    let confidence = probs.get(best_idx).copied().unwrap_or(0.0);
    (selected, probs, utilities, confidence)
}

pub(super) async fn standalone_route_query(
    State(state): State<TensaServerState>,
    Json(req): Json<WorkbenchRouteRequest>,
) -> Response {
    if req.prompt.trim().is_empty() || req.prompt.len() > MAX_PROMPT_BYTES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "prompt must be non-empty and <= 256 KiB",
        );
    }
    if !req.lambda.is_finite() || req.lambda < 0.0 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_lambda",
            "lambda must be finite and >= 0.0",
        );
    }
    if let Some(ref rname) = req.router
        && let Err(e) = validate_registry_name(rname)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_router_name",
            e.to_string(),
        );
    }

    let mgr = crate::train_manager(&state);
    let started = Instant::now();
    let router = {
        let Ok(g) = mgr.workbench.inner.read() else {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "lock_poisoned",
                "workbench lock poisoned",
            );
        };
        match req.router.as_deref() {
            Some(name) => match g.routers.get(name) {
                Some(r) => r.clone(),
                None => {
                    return api_error(
                        StatusCode::NOT_FOUND,
                        "router_not_found",
                        format!("model router `{name}` is not registered"),
                    );
                }
            },
            None => match g.routers.values().next() {
                Some(r) => r.clone(),
                None => {
                    return api_error(
                        StatusCode::NOT_FOUND,
                        "no_router_registered",
                        "no model router registered; create one via POST \
                         /v1/train/workbench/routers",
                    );
                }
            },
        }
    };

    let (selected_model, probabilities, utilities, confidence) =
        score_workbench_router(&router, &req.prompt, req.lambda);
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "router": router.name,
            "selectedModel": selected_model,
            "probabilities": probabilities,
            "utilities": utilities,
            "confidence": confidence,
            "candidates": router.candidates.iter().map(|c| c.model_id.clone()).collect::<Vec<_>>(),
            "latencyMs": latency_ms,
        })),
    )
        .into_response()
}

/// `GET /v1/train/workbench/routers` — lists registered workbench Model Routers & candidates.
pub(super) async fn list_workbench_routers(State(state): State<TensaServerState>) -> Response {
    let mgr = crate::train_manager(&state);
    let routers: Vec<WorkbenchRouterRecord> = mgr
        .workbench
        .inner
        .read()
        .map(|g| g.routers.values().cloned().collect())
        .unwrap_or_default();
    (
        StatusCode::OK,
        Json(serde_json::json!({ "routers": routers })),
    )
        .into_response()
}

/// `POST /v1/train/workbench/routers` — creates or updates a workbench Model Router candidate set.
pub(super) async fn upsert_workbench_router(
    State(state): State<TensaServerState>,
    Json(req): Json<UpsertWorkbenchRouterRequest>,
) -> Response {
    if let Err(e) = validate_registry_name(&req.name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    if !(1..=64).contains(&req.truncate_layers) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_truncate_layers",
            "truncateLayers must be in 1..=64",
        );
    }
    if !req.temperature.is_finite() || !(0.05..=10.0).contains(&req.temperature) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_temperature",
            "temperature must be finite in 0.05..=10.0",
        );
    }
    if req.candidates.is_empty() || req.candidates.len() > MAX_CANDIDATES_PER_ROUTER {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_candidates",
            format!("candidates must contain 1..={MAX_CANDIDATES_PER_ROUTER} models"),
        );
    }
    for cand in &req.candidates {
        if cand.model_id.trim().is_empty() || cand.model_id.len() > 128 {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_candidate_model",
                "each candidate modelId must be 1..=128 bytes",
            );
        }
        if !cand.cost.is_finite() || !(0.0..=100.0).contains(&cand.cost) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_candidate_cost",
                "candidate cost must be finite in 0.0..=100.0",
            );
        }
        if !cand.quality_prior.is_finite() || !(-5.0..=5.0).contains(&cand.quality_prior) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_quality_prior",
                "candidate qualityPrior must be finite in -5.0..=5.0",
            );
        }
        if cand.keywords.len() > MAX_KEYWORDS_PER_CANDIDATE
            || cand.keywords.iter().any(|k| k.len() > 64)
        {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_keywords",
                format!(
                    "each candidate supports at most {MAX_KEYWORDS_PER_CANDIDATE} keywords (<= 64 \
                     bytes each)"
                ),
            );
        }
    }

    let mgr = crate::train_manager(&state);
    let allowed_roots: Vec<PathBuf> = mgr
        .config()
        .allowed_output_root
        .clone()
        .into_iter()
        .collect();
    let artifact_dir = if let Some(ref raw_dir) = req.artifact_dir {
        match validate_scoped_path(
            FsPath::new(raw_dir.trim()),
            "artifactDir",
            &allowed_roots,
            true,
        ) {
            Ok(p) => Some(p.display().to_string()),
            Err((st, code, msg)) => return api_error(st, code, msg),
        }
    } else {
        None
    };

    let record = WorkbenchRouterRecord {
        name: req.name.clone(),
        truncate_layers: req.truncate_layers,
        temperature: req.temperature,
        candidates: req.candidates,
        artifact_dir,
        registered_at_unix_s: now_unix_s(),
    };

    match mgr.workbench.inner.write() {
        Ok(mut g) => {
            if g.routers.len() >= MAX_ROUTERS && !g.routers.contains_key(&req.name) {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "router_limit_reached",
                    format!("maximum of {MAX_ROUTERS} routers reached"),
                );
            }
            g.routers.insert(req.name, record.clone());
        }
        Err(_) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "lock_poisoned",
                "workbench lock poisoned",
            );
        }
    }

    (StatusCode::CREATED, Json(record)).into_response()
}

/// `DELETE /v1/train/workbench/routers/{name}` — removes a registered workbench Model Router.
pub(super) async fn delete_workbench_router(
    State(state): State<TensaServerState>,
    Path(name): Path<String>,
) -> Response {
    if let Err(e) = validate_registry_name(&name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    let mgr = crate::train_manager(&state);
    let removed = match mgr.workbench.inner.write() {
        Ok(mut g) => g.routers.remove(&name).is_some(),
        Err(_) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "lock_poisoned",
                "workbench lock poisoned",
            );
        }
    };
    if removed {
        (
            StatusCode::OK,
            Json(serde_json::json!({ "deleted": true, "name": name })),
        )
            .into_response()
    } else {
        api_error(
            StatusCode::NOT_FOUND,
            "router_not_found",
            format!("model router `{name}` is not registered"),
        )
    }
}

/// `POST /v1/train/workbench/cartridge/train` — validates and enqueues a Context Cartridge
/// distillation/compression training task on the pull-based worker queue.
pub(super) async fn launch_cartridge_train(
    State(state): State<TensaServerState>,
    Json(req): Json<LaunchCartridgeTrainRequest>,
) -> Response {
    if let Err(e) = validate_raw_path_str(&req.model, "model") {
        return e.into_response();
    }
    if let Err(e) = validate_raw_path_str(&req.data_path, "dataPath") {
        return e.into_response();
    }
    if let Err(e) = validate_raw_path_str(&req.out_dir, "outDir") {
        return e.into_response();
    }
    if !(4..=1024).contains(&req.num_prefix_tokens) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prefix_tokens",
            "numPrefixTokens must be in 4..=1024",
        );
    }
    if !(1..=50).contains(&req.epochs) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_epochs",
            "epochs must be in 1..=50",
        );
    }
    if !req.lr.is_finite() || !(1e-6..=1.0).contains(&req.lr) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_lr",
            "lr must be finite in 1e-6..=1.0",
        );
    }

    let mgr = crate::train_manager(&state);
    let out_roots: Vec<PathBuf> = mgr
        .config()
        .allowed_output_root
        .clone()
        .into_iter()
        .collect();
    let safe_out =
        match validate_scoped_path(FsPath::new(req.out_dir.trim()), "outDir", &out_roots, false) {
            Ok(p) => p,
            Err((st, code, msg)) => return api_error(st, code, msg),
        };

    let enqueue_req = WorkerEnqueueRequest {
        method: "cartridge".to_owned(),
        model: req.model.trim().to_owned(),
        data: req.data_path.trim().to_owned(),
        out: safe_out.display().to_string(),
        min_vram_gib: 8,
        recipe: serde_json::json!({
            "kind": "cartridge",
            "numPrefixTokens": req.num_prefix_tokens,
            "epochs": req.epochs,
            "lr": req.lr,
            "cliCommand": format!(
                "tensa train cartridge --model {} --data {} --out {} --prefix-tokens {} --epochs {}",
                req.model.trim(),
                req.data_path.trim(),
                safe_out.display(),
                req.num_prefix_tokens,
                req.epochs
            ),
        }),
    };
    post_worker_enqueue(State(state), Json(enqueue_req))
        .await
        .into_response()
}

/// `POST /v1/train/workbench/router/train` — validates and enqueues a truncated-depth Model Router
/// training task on the pull-based worker queue.
pub(super) async fn launch_router_train(
    State(state): State<TensaServerState>,
    Json(req): Json<LaunchRouterTrainRequest>,
) -> Response {
    if let Err(e) = validate_raw_path_str(&req.model, "model") {
        return e.into_response();
    }
    if let Err(e) = validate_raw_path_str(&req.data_path, "dataPath") {
        return e.into_response();
    }
    if let Err(e) = validate_raw_path_str(&req.out_dir, "outDir") {
        return e.into_response();
    }
    if !(1..=64).contains(&req.truncate_layers) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_truncate_layers",
            "truncateLayers must be in 1..=64",
        );
    }
    if !(2..=MAX_CANDIDATES_PER_ROUTER).contains(&req.candidates.len()) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_candidates",
            format!("candidates must contain 2..={MAX_CANDIDATES_PER_ROUTER} models"),
        );
    }
    for c in &req.candidates {
        if let Err(e) = validate_identifier(c.trim(), "candidate model") {
            return e.into_response();
        }
    }
    if !(1..=50).contains(&req.epochs) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_epochs",
            "epochs must be in 1..=50",
        );
    }

    let mgr = crate::train_manager(&state);
    let out_roots: Vec<PathBuf> = mgr
        .config()
        .allowed_output_root
        .clone()
        .into_iter()
        .collect();
    let safe_out =
        match validate_scoped_path(FsPath::new(req.out_dir.trim()), "outDir", &out_roots, false) {
            Ok(p) => p,
            Err((st, code, msg)) => return api_error(st, code, msg),
        };

    let enqueue_req = WorkerEnqueueRequest {
        method: "router".to_owned(),
        model: req.model.trim().to_owned(),
        data: req.data_path.trim().to_owned(),
        out: safe_out.display().to_string(),
        min_vram_gib: 8,
        recipe: serde_json::json!({
            "kind": "router",
            "truncateLayers": req.truncate_layers,
            "candidates": req.candidates,
            "epochs": req.epochs,
            "cliCommand": format!(
                "tensa train router --model {} --data {} --out {} --truncate-layers {} --epochs {}",
                req.model.trim(),
                req.data_path.trim(),
                safe_out.display(),
                req.truncate_layers,
                req.epochs
            ),
        }),
    };
    post_worker_enqueue(State(state), Json(enqueue_req))
        .await
        .into_response()
}
