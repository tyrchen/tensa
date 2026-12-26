//! Axum handlers for the tensa unified platform API (`clade:RFC-109`).

use std::{convert::Infallible, time::Duration};

use axum::{
    Json,
    body::Body,
    extract::{Path, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream::{self, Stream, StreamExt};
use serde::{Deserialize, Serialize};
use tensa_runtime::{AcquireOptions, ModelCapability, ModelSnapshot, RuntimeError};
use tokio::io::AsyncReadExt;

use crate::{
    TensaServerState,
    chat_catalog::{Catalog, ChatCatalog, ChatEntry},
    host::OpenAiModelCard,
};

/// Structured JSON error envelope returned by platform endpoints.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ErrorBody {
    error: String,
    code: &'static str,
}

/// HTTP header allowing callers to override per-request model keep-alive TTL in seconds
/// (`0` unloads immediately on completion, `-1` pins until explicit unload, `60`/`60s`/`5m`).
pub const KEEP_ALIVE_HEADER: &str = "x-tensa-keep-alive";

/// Parses an optional `X-Tensa-Keep-Alive` header into a [`Duration`].
#[must_use]
pub fn parse_keep_alive_header(headers: &HeaderMap) -> Option<Duration> {
    let raw = headers.get(KEEP_ALIVE_HEADER)?.to_str().ok()?.trim();
    if raw == "-1" {
        return Some(Duration::MAX);
    }
    if let Some(mins) = raw.strip_suffix('m') {
        return mins
            .trim()
            .parse::<u64>()
            .ok()
            .map(|m| Duration::from_secs(m.saturating_mul(60)));
    }
    let secs_str = raw.strip_suffix('s').unwrap_or(raw).trim();
    secs_str.parse::<u64>().ok().map(Duration::from_secs)
}

/// Builds a structured JSON API error response.
pub fn api_error(status: StatusCode, code: &'static str, msg: impl Into<String>) -> Response {
    (
        status,
        Json(ErrorBody {
            error: msg.into(),
            code,
        }),
    )
        .into_response()
}

pub(crate) fn error_response(err: RuntimeError) -> Response {
    match err {
        RuntimeError::ModelNotFound(_)
        | RuntimeError::JobNotFound(_)
        | RuntimeError::ArtifactNotFound(_) => (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: err.to_string(),
                code: "not_found",
            }),
        )
            .into_response(),
        RuntimeError::MemoryBudgetExceeded { retry_after_s, .. } => {
            let mut resp = (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorBody {
                    error: err.to_string(),
                    code: "memory_budget_exceeded",
                }),
            )
                .into_response();
            if let Ok(val) = HeaderValue::from_str(&retry_after_s.to_string()) {
                resp.headers_mut().insert(header::RETRY_AFTER, val);
            }
            resp
        }
        RuntimeError::ModelBusy { .. } => (
            StatusCode::CONFLICT,
            Json(ErrorBody {
                error: err.to_string(),
                code: "model_busy",
            }),
        )
            .into_response(),
        RuntimeError::InvalidArgument(_) => (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: err.to_string(),
                code: "invalid_argument",
            }),
        )
            .into_response(),
        RuntimeError::LoadFailed { .. }
        | RuntimeError::Backend(_)
        | RuntimeError::Sqlite(_)
        | RuntimeError::Io(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: err.to_string(),
                code: "internal_error",
            }),
        )
            .into_response(),
    }
}

/// `GET /health`
pub async fn health(State(state): State<TensaServerState>) -> impl IntoResponse {
    health_body(&state)
}

fn health_body(state: &TensaServerState) -> Json<serde_json::Value> {
    let status = state.models.status();
    #[cfg(feature = "qwen4")]
    if let Some(ref chat) = state.chat {
        let cfg = chat.config.load();
        let mut aliases: Vec<&str> = cfg.aliases.keys().map(String::as_str).collect();
        aliases.sort_unstable();
        let engine_info = chat
            .try_actor_if_loaded()
            .map(|(handle, _lease)| handle.info().clone());
        return Json(serde_json::json!({
            "status": "ok",
            "service": "tensa",
            "version": state.version,
            "device": status.device_name,
            "backend": status.backend,
            "loadedModels": status.loaded_models,
            "loaded": engine_info.is_some(),
            "engine": engine_info,
            "models": aliases,
        }));
    }
    let mut obj = match serde_json::json!({
        "status": "ok",
        "service": "tensa",
        "version": state.version,
        "device": status.device_name,
        "backend": status.backend,
        "loadedModels": status.loaded_models,
    }) {
        serde_json::Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    for contributor in &state.health_contributors {
        contributor.enrich_health(&mut obj);
    }
    Json(serde_json::Value::Object(obj))
}

pub(crate) async fn catalog_health(state: State<TensaServerState>, catalog: Catalog) -> Response {
    let Some(catalog) = catalog else {
        return health(state).await.into_response();
    };
    let Json(mut body) = health_body(&state);
    let models = state.models.list_models();
    body["models"] = serde_json::json!(catalog.names(&models));
    Json(body).into_response()
}

pub(crate) async fn catalog_models(state: State<TensaServerState>, catalog: Catalog) -> Response {
    let Some(catalog) = catalog else {
        return list_models(state).await.into_response();
    };
    let models = state.models.list_models();
    let data: Vec<_> = catalog
        .names(&models)
        .into_iter()
        .filter_map(|id| catalog.card(id, &models))
        .collect();
    Json(serde_json::json!({"object": "list", "data": data})).into_response()
}

pub(crate) async fn catalog_model(
    state: State<TensaServerState>,
    Path(id): Path<String>,
    catalog: Catalog,
) -> Response {
    let Some(catalog) = catalog else {
        return get_model(state, Path(id)).await;
    };
    match catalog.card(&id, &state.models.list_models()) {
        Some(card) => Json(card).into_response(),
        None => error_response(RuntimeError::ModelNotFound(id)),
    }
}

impl ChatCatalog {
    fn names<'a>(&'a self, models: &'a [ModelSnapshot]) -> std::collections::BTreeSet<&'a str> {
        models
            .iter()
            .map(|m| m.descriptor.id.as_str())
            .chain(self.entries.keys().map(String::as_str))
            .chain(self.aliases.keys().map(String::as_str))
            .collect()
    }

    fn card(&self, name: &str, models: &[ModelSnapshot]) -> Option<OpenAiModelCard> {
        let find = |id: &str| {
            models
                .binary_search_by(|m| m.descriptor.id.as_str().cmp(id))
                .ok()
                .and_then(|index| models.get(index))
        };
        let canonical = self.canonical(name);
        let snapshot = find(canonical);
        let entry = self.lookup(name);
        #[cfg(feature = "qwen4")]
        if let Some((id, ChatEntry::Qwen4(qwen))) = entry {
            let cfg = qwen.config.load();
            let alias = cfg.resolve_alias(name)?;
            return Some(OpenAiModelCard {
                id: name.to_owned(),
                object: "model",
                owned_by: "qwen4".into(),
                description: Some(alias.description.clone()),
                reasoning_effort: serde_json::to_value(alias.reasoning_effort).ok(),
                tensa: find(id).cloned(),
            });
        }
        #[allow(irrefutable_let_patterns)]
        if let Some((id, ChatEntry::Custom(backend))) = entry {
            let backing = find(id);
            if let Some(card) = backend.model_card(name, id, backing) {
                return Some(card);
            }
            return Some(OpenAiModelCard {
                id: name.to_owned(),
                object: "model",
                owned_by: backend.family().to_owned(),
                description: None,
                reasoning_effort: None,
                tensa: backing.cloned(),
            });
        }
        let family = match snapshot {
            Some(m) => m.descriptor.family.clone(),
            #[cfg(feature = "train")]
            None if matches!(entry, Some((_, ChatEntry::CausalLm(_)))) => "causal_lm".into(),
            None => return None,
        };
        Some(OpenAiModelCard {
            id: name.to_owned(),
            object: "model",
            owned_by: family,
            description: None,
            reasoning_effort: None,
            tensa: snapshot.cloned(),
        })
    }
}

/// `GET /v1/models` — OpenAI-compatible model listing combining registered runtime models and
/// chat virtual aliases (enriched with live `tensa` runtime state).
pub async fn list_models(State(state): State<TensaServerState>) -> impl IntoResponse {
    let runtime_models = state.models.list_models();
    let mut data: Vec<OpenAiModelCard> = Vec::new();
    let mut seen = std::collections::HashSet::new();

    #[cfg(feature = "qwen4")]
    if let Some(ref chat) = state.chat {
        let cfg = chat.config.load();
        let backing_snap = match &chat.backend {
            crate::qwen4::ChatBackend::OnDemand { model_id, .. } => runtime_models
                .iter()
                .find(|m| m.descriptor.id == *model_id)
                .cloned(),
            crate::qwen4::ChatBackend::Fixed(_) => None,
        };
        let mut names: Vec<&String> = cfg.aliases.keys().collect();
        names.sort();
        for name in names {
            if let Some(alias) = cfg.aliases.get(name) {
                seen.insert(name.clone());
                data.push(OpenAiModelCard {
                    id: name.clone(),
                    object: "model",
                    owned_by: "qwen4".to_owned(),
                    description: Some(alias.description.clone()),
                    reasoning_effort: serde_json::to_value(alias.reasoning_effort).ok(),
                    tensa: backing_snap.clone(),
                });
            }
        }
    }

    for backend in &state.chat_backends {
        for card in backend.legacy_model_cards(&runtime_models) {
            if seen.insert(card.id.clone()) {
                data.push(card);
            }
        }
    }

    for snap in runtime_models {
        if seen.insert(snap.descriptor.id.clone()) {
            data.push(OpenAiModelCard {
                id: snap.descriptor.id.clone(),
                object: "model",
                owned_by: snap.descriptor.family.clone(),
                description: None,
                reasoning_effort: None,
                tensa: Some(snap),
            });
        }
    }

    Json(serde_json::json!({
        "object": "list",
        "data": data,
    }))
}

/// `GET /v1/models/{id}`
pub async fn get_model(State(state): State<TensaServerState>, Path(id): Path<String>) -> Response {
    let runtime_models = state.models.list_models();
    #[cfg(feature = "qwen4")]
    if let Some(ref chat) = state.chat {
        let cfg = chat.config.load();
        if let Some(alias) = cfg.resolve_alias(&id) {
            let backing_snap = match &chat.backend {
                crate::qwen4::ChatBackend::OnDemand { model_id, .. } => runtime_models
                    .iter()
                    .find(|m| m.descriptor.id == *model_id)
                    .cloned(),
                crate::qwen4::ChatBackend::Fixed(_) => None,
            };
            return Json(OpenAiModelCard {
                id,
                object: "model",
                owned_by: "qwen4".to_owned(),
                description: Some(alias.description.clone()),
                reasoning_effort: serde_json::to_value(alias.reasoning_effort).ok(),
                tensa: backing_snap,
            })
            .into_response();
        }
    }

    for backend in &state.chat_backends {
        if let Some(card) = backend
            .legacy_model_cards(&runtime_models)
            .into_iter()
            .find(|c| c.id == id)
        {
            return Json(card).into_response();
        }
    }

    match runtime_models.into_iter().find(|m| m.descriptor.id == id) {
        Some(snap) => Json(OpenAiModelCard {
            id: snap.descriptor.id.clone(),
            object: "model",
            owned_by: snap.descriptor.family.clone(),
            description: None,
            reasoning_effort: None,
            tensa: Some(snap),
        })
        .into_response(),
        None => error_response(RuntimeError::ModelNotFound(id)),
    }
}

/// `GET /v1/runtime/status`
pub async fn runtime_status(State(state): State<TensaServerState>) -> impl IntoResponse {
    Json(state.models.status())
}

/// `GET /v1/runtime/models`
pub async fn runtime_models(State(state): State<TensaServerState>) -> impl IntoResponse {
    Json(serde_json::json!({
        "models": state.models.list_models(),
    }))
}

/// Request body for `POST /v1/runtime/models/load`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadModelRequest {
    /// Model identifier to load.
    pub model_id: String,
    /// Pin the model against LRU eviction and TTL expiry.
    #[serde(default)]
    pub pin: bool,
    /// Optional idle TTL override in seconds (`0` = unload immediately after use).
    pub keep_alive_s: Option<u64>,
}

/// `POST /v1/runtime/models/load`
pub async fn runtime_load_model(
    State(state): State<TensaServerState>,
    Json(req): Json<LoadModelRequest>,
) -> Response {
    let opts = AcquireOptions {
        keep_alive: req.keep_alive_s.map(Duration::from_secs),
        pin: req.pin,
    };
    match state.models.preload(&req.model_id, opts).await {
        Ok(snapshot) => Json(snapshot).into_response(),
        Err(err) => error_response(err),
    }
}

/// Request body for `POST /v1/runtime/models/unload`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnloadModelRequest {
    /// Specific model identifier to unload.
    pub model_id: Option<String>,
    /// When `true`, unload every idle model in the runtime.
    #[serde(default)]
    pub all: bool,
}

/// `POST /v1/runtime/models/unload`
pub async fn runtime_unload_model(
    State(state): State<TensaServerState>,
    Json(req): Json<UnloadModelRequest>,
) -> Response {
    if req.all {
        let unloaded = state.models.unload_all_idle().await;
        return Json(serde_json::json!({
            "unloadedCount": unloaded,
            "status": state.models.status(),
        }))
        .into_response();
    }
    let Some(id) = req.model_id else {
        return error_response(RuntimeError::InvalidArgument(
            "provide either 'modelId' or 'all: true'".to_owned(),
        ));
    };
    match state.models.unload(&id).await {
        Ok(unloaded) => Json(serde_json::json!({
            "modelId": id,
            "unloaded": unloaded,
            "status": state.models.status(),
        }))
        .into_response(),
        Err(err) => error_response(err),
    }
}

/// `GET /v1/runtime/events` — Server-Sent Events stream of model load/unload & memory updates.
pub async fn runtime_events(
    State(state): State<TensaServerState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let initial = serde_json::json!({
        "type": "snapshot",
        "status": state.models.status(),
        "models": state.models.list_models(),
    });
    let initial_stream = stream::once(async move {
        Ok::<Event, Infallible>(Event::default().event("snapshot").data(initial.to_string()))
    });

    let rx = state.models.subscribe_events();
    let shutdown_rx = state.shutdown.subscribe();
    let live_stream = stream::unfold((rx, shutdown_rx), |(mut rx, mut shutdown_rx)| async move {
        loop {
            if *shutdown_rx.borrow() {
                return None;
            }
            tokio::select! {
                biased;
                () = crate::wait_shutdown_rx(&mut shutdown_rx) => return None,
                recv = rx.recv() => match recv {
                    Ok(ev) => {
                        let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_owned());
                        return Some((Ok(Event::default().event("runtime").data(data)), (rx, shutdown_rx)));
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                }
            }
        }
    });

    Sse::new(initial_stream.chain(live_stream)).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("ping"),
    )
}

/// `GET /v1/jobs`
pub async fn list_jobs(State(state): State<TensaServerState>) -> impl IntoResponse {
    Json(serde_json::json!({
        "jobs": state.jobs.list(),
    }))
}

/// `GET /v1/jobs/{id}`
pub async fn get_job(State(state): State<TensaServerState>, Path(id): Path<String>) -> Response {
    match state.jobs.get(&id) {
        Ok(job) => Json(job).into_response(),
        Err(err) => error_response(err),
    }
}

/// `POST /v1/jobs/{id}/cancel`
pub async fn cancel_job(State(state): State<TensaServerState>, Path(id): Path<String>) -> Response {
    match state.jobs.cancel(&id) {
        Ok(job) => Json(job).into_response(),
        Err(err) => error_response(err),
    }
}

/// `GET /v1/jobs/{id}/events`
pub async fn job_events(State(state): State<TensaServerState>, Path(id): Path<String>) -> Response {
    let (snapshot, rx) = match state.jobs.subscribe(&id) {
        Ok(pair) => pair,
        Err(err) => return error_response(err),
    };
    let already_terminal = snapshot.state.is_terminal();
    let initial_data = serde_json::to_string(&snapshot).unwrap_or_else(|_| "{}".to_owned());
    let initial = stream::once(async move {
        Ok::<Event, Infallible>(Event::default().event("job").data(initial_data))
    });
    let shutdown_rx = state.shutdown.subscribe();
    let live = stream::unfold(
        (rx, shutdown_rx, already_terminal),
        |(mut rx, mut shutdown_rx, finished)| async move {
            if finished || *shutdown_rx.borrow() {
                return None;
            }
            loop {
                tokio::select! {
                    biased;
                    () = crate::wait_shutdown_rx(&mut shutdown_rx) => return None,
                    recv = rx.recv() => match recv {
                        Ok(ev) => {
                            let data = serde_json::to_string(&ev.job)
                                .unwrap_or_else(|_| "{}".to_owned());
                            let is_terminal = ev.job.state.is_terminal();
                            let event = Event::default().event("job").data(data);
                            return Some((Ok(event), (rx, shutdown_rx, is_terminal)));
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                    }
                }
            }
        },
    );
    Sse::new(initial.chain(live))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

/// `GET /v1/artifacts/{id}` — streams an immutable UUID-addressed media artifact in 64 KiB
/// chunks with immutable browser cache headers so large WAV/MP4 files avoid full-buffer peaks and
/// instant Studio replays hit the local cache.
pub async fn get_artifact(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    let (meta, path) = match state.artifacts.get_async(&id).await {
        Ok(found) => found,
        Err(err) => return error_response(err),
    };
    let file = match tokio::fs::File::open(&path).await {
        Ok(f) => f,
        Err(err) => return error_response(RuntimeError::Io(err)),
    };
    let content_len = file.metadata().await.map_or(meta.size_bytes, |m| m.len());
    let byte_stream = stream::try_unfold(file, |mut f| async move {
        let mut buf = vec![0_u8; 64 * 1024];
        let n = f.read(&mut buf).await?;
        if n == 0 {
            Ok::<_, std::io::Error>(None)
        } else {
            buf.truncate(n);
            Ok(Some((buf, f)))
        }
    });
    let mut headers = HeaderMap::new();
    if let Ok(ct) = HeaderValue::from_str(&meta.mime_type) {
        headers.insert(header::CONTENT_TYPE, ct);
    }
    if let Ok(cl) = HeaderValue::from_str(&content_len.to_string()) {
        headers.insert(header::CONTENT_LENGTH, cl);
    }
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, max-age=31536000, immutable"),
    );
    (StatusCode::OK, headers, Body::from_stream(byte_stream)).into_response()
}

/// `GET /v1/artifacts/{id}/meta`
pub async fn get_artifact_meta(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    match state.artifacts.get_async(&id).await {
        Ok((meta, _)) => {
            let url = format!("/v1/artifacts/{}", meta.id);
            Json(tensa_runtime::HistoryEntry {
                artifact: meta,
                url,
            })
            .into_response()
        }
        Err(err) => error_response(err),
    }
}

/// `DELETE /v1/artifacts/{id}`
pub async fn delete_artifact(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    match state.artifacts.delete(&id).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(err) => error_response(err),
    }
}

/// Query filters for `GET /v1/history`.
#[derive(Debug, Deserialize)]
pub struct HistoryQuery {
    /// Optional capability slug filter (`chat`, `tts`, `asr`, `music`, `video`, `svg`).
    pub capability: Option<String>,
    /// Maximum number of entries to return (default 50).
    pub limit: Option<usize>,
}

/// `GET /v1/history`
pub async fn list_history(
    State(state): State<TensaServerState>,
    Query(query): Query<HistoryQuery>,
) -> Response {
    let cap = match query.capability.as_deref() {
        None | Some("") => None,
        Some("chat") => Some(ModelCapability::Chat),
        Some("tts") => Some(ModelCapability::Tts),
        Some("asr") => Some(ModelCapability::Asr),
        Some("music") => Some(ModelCapability::Music),
        Some("video") => Some(ModelCapability::Video),
        Some("svg") => Some(ModelCapability::Svg),
        Some("embed") => Some(ModelCapability::Embed),
        Some(other) => {
            return error_response(RuntimeError::InvalidArgument(format!(
                "unknown capability '{other}'"
            )));
        }
    };
    match state
        .artifacts
        .list_history_async(cap, query.limit.unwrap_or(50))
        .await
    {
        Ok(items) => Json(serde_json::json!({ "items": items })).into_response(),
        Err(err) => error_response(err),
    }
}

/// Resolves a model ID supporting `capability` from [`TensaServerState::models`].
///
/// Honors an explicit `requested` ID when registered with `capability`, otherwise falls back to
/// the first registered model exposing `capability`, or returns a `503 Service Unavailable` API
/// error using `error_code` and `missing_hint`.
pub fn resolve_model_for_capability(
    state: &TensaServerState,
    requested: Option<&str>,
    capability: ModelCapability,
    error_code: &'static str,
    missing_hint: &str,
) -> Result<String, Response> {
    let snapshots = state.models.list_models();
    if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty())
        && snapshots
            .iter()
            .any(|m| m.descriptor.id == req && m.descriptor.capabilities.contains(&capability))
    {
        return Ok(req.to_owned());
    }
    snapshots
        .into_iter()
        .find(|m| m.descriptor.capabilities.contains(&capability))
        .map(|m| m.descriptor.id)
        .ok_or_else(|| api_error(StatusCode::SERVICE_UNAVAILABLE, error_code, missing_hint))
}
