//! Unified multi-model chat & metrics dispatcher (`clade:RFC-157`, `clade:DES-522`).
//!
//! Mounts a single set of OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`)
//! and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) routes and dispatches across all
//! registered [`ChatBackend`] implementations without compile-time coupling to any model crate.
#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::{self as axum_mw, Next},
    response::{IntoResponse, Response},
    routing::post,
};
use serde_json::{Value, json};

use crate::{TensaServerState, chat_catalog::Catalog, host::ChatBackend};

/// Returns `true` if at least one [`ChatBackend`] is attached.
#[must_use]
pub fn has_any_chat_backend(state: &TensaServerState) -> bool {
    !state.chat_backends.is_empty()
}

/// Returns `true` if any Prometheus metrics-producing backend is attached.
#[must_use]
pub fn has_any_metrics_backend(state: &TensaServerState) -> bool {
    state
        .chat_backends
        .iter()
        .any(|b| b.prometheus_samples().is_some() || b.render_prometheus().is_some())
        || state
            .metrics_sources
            .iter()
            .any(|s| s.render_prometheus().is_some())
}

/// Axum middleware enforcing host-level authentication and rate limiting BEFORE JSON body
/// buffering and parsing, protecting every unified chat backend.
async fn unified_chat_guard_middleware(
    State(state): State<TensaServerState>,
    req: Request,
    next: Next,
) -> Response {
    for guard in &state.request_guards {
        if let Err(resp) = guard.check(req.headers()) {
            return resp;
        }
    }
    next.run(req).await
}

/// Builds the unified `/v1` chat sub-router routing OpenAI & Anthropic endpoints by `model`.
pub fn build_unified_chat_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/chat/completions", post(dispatch_chat_completions))
        .route("/completions", post(dispatch_completions))
        .route("/responses", post(dispatch_responses))
        .route("/messages", post(dispatch_anthropic_messages))
        .route(
            "/messages/count_tokens",
            post(dispatch_anthropic_count_tokens),
        )
        .layer(axum_mw::from_fn_with_state(
            state.clone(),
            unified_chat_guard_middleware,
        ))
        .with_state(state)
}

pub(crate) async fn catalog_metrics(state: State<TensaServerState>, catalog: Catalog) -> Response {
    if let Some(ref catalog) = catalog
        && catalog.entries.len() > 1
    {
        return metrics_response(crate::chat_metrics::multiple(catalog)).into_response();
    }
    unified_metrics(state).await.into_response()
}

/// Unified `GET /metrics` endpoint aggregating Prometheus text from every attached backend.
pub async fn unified_metrics(State(state): State<TensaServerState>) -> impl IntoResponse {
    let mut body = String::new();

    for backend in &state.chat_backends {
        if let Some(chunk) = backend.render_prometheus() {
            if !body.is_empty() && !body.ends_with('\n') {
                body.push('\n');
            }
            body.push_str(&chunk);
        }
    }

    for source in &state.metrics_sources {
        if let Some(chunk) = source.render_prometheus() {
            if !body.is_empty() && !body.ends_with('\n') {
                body.push('\n');
            }
            body.push_str(&chunk);
        }
    }

    metrics_response(body)
}

fn metrics_response(body: String) -> impl IntoResponse {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

fn json_error(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": kind,
                "message": message.into(),
                "code": kind,
            }
        })),
    )
        .into_response()
}

#[derive(Debug, Clone)]
pub(crate) struct DefaultChatModel(pub String);

fn with_default(mut body: Value, default: Option<axum::Extension<DefaultChatModel>>) -> Value {
    if let Some(axum::Extension(DefaultChatModel(id))) = default
        && let Some(object) = body.as_object_mut()
    {
        object.entry("model").or_insert(Value::String(id));
    }
    body
}

fn extract_requested_model(body: &Value) -> Option<&str> {
    body.get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn endpoint_eligible(backend: &Arc<dyn ChatBackend>, allow_chat_only: bool) -> bool {
    let endpoints = backend.supported_endpoints();
    if allow_chat_only {
        endpoints.chat_completions
    } else {
        endpoints.supports_extended()
    }
}

#[allow(clippy::result_large_err)]
fn resolve_target(
    state: &TensaServerState,
    catalog: Catalog,
    body: &mut Value,
    allow_chat_only: bool,
    endpoint_path: &str,
) -> Result<Arc<dyn ChatBackend>, Response> {
    let requested = extract_requested_model(body);
    let Some(axum::Extension(catalog)) = catalog.filter(|c| !c.entries.is_empty()) else {
        return legacy_target(state, requested, allow_chat_only);
    };
    if body
        .get("model")
        .is_some_and(|v| !v.is_string() && !v.is_null())
    {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "model must be a string",
        ));
    }
    let (id, backend) = if let Some(name) = requested {
        if let Some(found) = catalog.lookup(name) {
            found
        } else if let Some(overlay) = state.chat_backends.iter().find(|b| {
            !b.is_fallback_eligible()
                && b.matches_legacy_model(name)
                && endpoint_eligible(b, allow_chat_only)
        }) {
            return Ok(Arc::clone(overlay));
        } else {
            return Err(unknown_model(name));
        }
    } else if let Some(found) = catalog
        .default
        .as_deref()
        .and_then(|name| catalog.lookup(name))
        .filter(|(_, b)| endpoint_eligible(b, allow_chat_only))
    {
        found
    } else {
        let mut choices = catalog
            .entries
            .iter()
            .filter(|(_, b)| endpoint_eligible(b, allow_chat_only));
        let (id, backend) = choices.next().ok_or_else(unavailable)?;
        if choices.next().is_some() {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "specify a model for this endpoint",
            ));
        }
        (id.as_str(), backend)
    };
    if !endpoint_eligible(backend, allow_chat_only) {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            backend.unsupported_endpoint_message(endpoint_path),
        ));
    }
    let model = backend.rewrite_model_field(id, requested);
    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".into(), Value::String(model));
    }
    Ok(Arc::clone(backend))
}

fn unknown_model(model: &str) -> Response {
    json_error(
        StatusCode::NOT_FOUND,
        "not_found_error",
        format!("unknown model `{model}`"),
    )
}

fn unavailable() -> Response {
    json_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "service_unavailable_error",
        "no chat model backend configured on this server",
    )
}

#[allow(clippy::result_large_err)]
fn legacy_target(
    state: &TensaServerState,
    requested: Option<&str>,
    allow_chat_only: bool,
) -> Result<Arc<dyn ChatBackend>, Response> {
    if let Some(model) = requested {
        for backend in &state.chat_backends {
            if backend.matches_legacy_model(model) && endpoint_eligible(backend, allow_chat_only) {
                return Ok(Arc::clone(backend));
            }
        }
    }
    let mut entries = state
        .chat_backends
        .iter()
        .filter(|b| b.is_fallback_eligible() && endpoint_eligible(b, allow_chat_only))
        .cloned();
    let first = entries.next();
    if let Some(model) = requested
        && (first.is_none() || entries.next().is_some())
    {
        return Err(unknown_model(model));
    }
    first.ok_or_else(unavailable)
}

async fn dispatch_chat_completions(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    catalog: Catalog,
    default: Option<axum::Extension<DefaultChatModel>>,
    Json(body): Json<Value>,
) -> Response {
    let mut body = with_default(body, default);
    let target = match resolve_target(&state, catalog, &mut body, true, "/v1/chat/completions") {
        Ok(t) => t,
        Err(resp) => return resp,
    };
    target.chat_completions(headers, body).await
}

async fn dispatch_completions(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    catalog: Catalog,
    default: Option<axum::Extension<DefaultChatModel>>,
    Json(body): Json<Value>,
) -> Response {
    let mut body = with_default(body, default);
    let target = match resolve_target(&state, catalog, &mut body, false, "/v1/completions") {
        Ok(t) => t,
        Err(resp) => return resp,
    };
    target.completions(headers, body).await
}

async fn dispatch_responses(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    catalog: Catalog,
    default: Option<axum::Extension<DefaultChatModel>>,
    Json(body): Json<Value>,
) -> Response {
    let mut body = with_default(body, default);
    let target = match resolve_target(&state, catalog, &mut body, false, "/v1/responses") {
        Ok(t) => t,
        Err(resp) => return resp,
    };
    target.responses(headers, body).await
}

async fn dispatch_anthropic_messages(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    catalog: Catalog,
    default: Option<axum::Extension<DefaultChatModel>>,
    Json(body): Json<Value>,
) -> Response {
    let mut body = with_default(body, default);
    let target = match resolve_target(&state, catalog, &mut body, false, "/v1/messages") {
        Ok(t) => t,
        Err(resp) => return resp,
    };
    target.anthropic_messages(headers, body).await
}

async fn dispatch_anthropic_count_tokens(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    catalog: Catalog,
    default: Option<axum::Extension<DefaultChatModel>>,
    Json(body): Json<Value>,
) -> Response {
    let mut body = with_default(body, default);
    let target = match resolve_target(
        &state,
        catalog,
        &mut body,
        false,
        "/v1/messages/count_tokens",
    ) {
        Ok(t) => t,
        Err(resp) => return resp,
    };
    target.anthropic_count_tokens(headers, body).await
}
