//! Unified multi-model chat & metrics dispatcher (`clade:DES-479` §3.4).
//!
//! Mounts a single set of OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`)
//! and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) routes and inspects the request's
//! `"model"` field once at the handler layer — without any body-rebuffering middleware — to route
//! cleanly across registered chat backends (`gemma4`, `qwen4`, and `causal_lm`).
#![forbid(unsafe_code)]

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
#[cfg(feature = "qwen4")]
use axum::{
    extract::Request,
    middleware::{self as axum_mw, Next},
};
use serde_json::{Value, json};

use crate::{
    TensaServerState,
    chat_catalog::{Catalog, ChatEntry},
};

/// Returns `true` if at least one chat backend (`qwen4`, `gemma4`, or `causal_lm`) is attached.
#[must_use]
pub fn has_any_chat_backend(state: &TensaServerState) -> bool {
    #[cfg(feature = "qwen4")]
    if state.chat.is_some() {
        return true;
    }
    #[cfg(feature = "gemma4")]
    if state.gemma_chat.is_some() {
        return true;
    }
    #[cfg(feature = "train")]
    if state.causal_lm.is_some() {
        return true;
    }
    let _ = state;
    false
}

/// Returns `true` if any Prometheus metrics-producing chat backend (`qwen4` or `gemma4`) is
/// attached.
#[must_use]
pub fn has_any_metrics_backend(state: &TensaServerState) -> bool {
    #[cfg(feature = "qwen4")]
    if state.chat.is_some() {
        return true;
    }
    #[cfg(feature = "gemma4")]
    if state.gemma_chat.is_some() {
        return true;
    }
    let _ = state;
    false
}

/// Axum middleware enforcing authentication and GCRA rate limiting BEFORE JSON body buffering
/// and parsing, protecting every unified chat backend (`qwen4`, `gemma4`, `causal_lm`).
#[cfg(feature = "qwen4")]
async fn unified_chat_guard_middleware(
    State(state): State<TensaServerState>,
    req: Request,
    next: Next,
) -> Response {
    if let Some(ref qwen) = state.chat {
        if let Err(err) = crate::qwen4::middleware::check_auth(qwen, req.headers()) {
            return err.into_response();
        }
        if let Err(err) = crate::qwen4::middleware::check_rate_limit(qwen) {
            return err.into_response();
        }
    }
    next.run(req).await
}

/// Builds the unified `/v1` chat sub-router routing OpenAI & Anthropic endpoints by `model`.
pub fn build_unified_chat_v1_router(state: TensaServerState) -> Router {
    let router = Router::new()
        .route("/chat/completions", post(dispatch_chat_completions))
        .route("/completions", post(dispatch_completions))
        .route("/responses", post(dispatch_responses))
        .route("/messages", post(dispatch_anthropic_messages))
        .route(
            "/messages/count_tokens",
            post(dispatch_anthropic_count_tokens),
        );
    #[cfg(feature = "qwen4")]
    let router = router.layer(axum_mw::from_fn_with_state(
        state.clone(),
        unified_chat_guard_middleware,
    ));
    router.with_state(state)
}

pub(crate) async fn catalog_metrics(state: State<TensaServerState>, catalog: Catalog) -> Response {
    #[cfg(any(feature = "qwen4", feature = "gemma4"))]
    if let Some(ref catalog) = catalog
        && catalog.entries.len() > 1
    {
        return metrics_response(crate::chat_metrics::multiple(catalog)).into_response();
    }
    let _ = catalog;
    unified_metrics(state).await.into_response()
}

/// Unified `GET /metrics` endpoint aggregating Prometheus text from every attached chat backend.
pub async fn unified_metrics(State(state): State<TensaServerState>) -> impl IntoResponse {
    #[cfg_attr(not(any(feature = "qwen4", feature = "gemma4")), allow(unused_mut))]
    let mut body = String::new();

    #[cfg(feature = "qwen4")]
    if let Some(ref chat) = state.chat {
        body.push_str(&chat.metrics.render_prometheus());
    }

    #[cfg(feature = "gemma4")]
    if let Some(ref gemma) = state.gemma_chat {
        if !body.is_empty() && !body.ends_with('\n') {
            body.push('\n');
        }
        body.push_str(&gemma.metrics.render_prometheus());
    }

    let _ = state;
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

#[allow(clippy::result_large_err)]
fn resolve_target(
    state: &TensaServerState,
    catalog: Catalog,
    body: &mut Value,
    allow_causal: bool,
) -> Result<ChatEntry, Response> {
    let requested = extract_requested_model(body);
    let Some(axum::Extension(catalog)) = catalog.filter(|c| !c.entries.is_empty()) else {
        return legacy_target(state, requested, allow_causal);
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
    let (id, entry) = if let Some(name) = requested {
        catalog.lookup(name).ok_or_else(|| unknown_model(name))?
    } else if let Some(found) = catalog
        .default
        .as_deref()
        .and_then(|name| catalog.lookup(name))
        .filter(|(_, e)| e.eligible(allow_causal))
    {
        found
    } else {
        let mut choices = catalog
            .entries
            .iter()
            .filter(|(_, e)| e.eligible(allow_causal));
        let (id, entry) = choices.next().ok_or_else(unavailable)?;
        if choices.next().is_some() {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "specify a model for this endpoint",
            ));
        }
        (id.as_str(), entry)
    };
    if !entry.eligible(allow_causal) {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Causal LM only supports /v1/chat/completions",
        ));
    }
    // Qwen must see the virtual alias to apply its reasoning and sampling
    // settings. Other protocols expect a runtime ID, including LM adapter suffixes.
    let model = match entry {
        #[cfg(feature = "qwen4")]
        ChatEntry::Qwen4(_) => requested.unwrap_or(id).to_owned(),
        #[cfg(feature = "train")]
        ChatEntry::CausalLm(_) => requested
            .filter(|name| catalog.canonical(name) != id)
            .and_then(|name| name.rsplit_once(':'))
            .map_or_else(|| id.to_owned(), |(_, adapter)| format!("{id}:{adapter}")),
        #[cfg(feature = "gemma4")]
        ChatEntry::Gemma4(_) => id.to_owned(),
        #[cfg(not(any(feature = "qwen4", feature = "gemma4", feature = "train")))]
        _ => id.to_owned(),
    };
    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".into(), Value::String(model));
    }
    Ok(entry.clone())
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

#[allow(unused_variables, clippy::result_large_err)]
fn legacy_target(
    state: &TensaServerState,
    requested: Option<&str>,
    allow_causal: bool,
) -> Result<ChatEntry, Response> {
    #[cfg(feature = "qwen4")]
    let qwen = state.chat.as_ref();
    #[cfg(feature = "gemma4")]
    let gemma = state.gemma_chat.as_ref();
    #[cfg(feature = "train")]
    let lm = state.causal_lm.as_ref().filter(|_| allow_causal);

    if let Some(model) = requested {
        #[cfg(feature = "gemma4")]
        if let Some(gemma) = gemma.filter(|g| g.matches_model(model)) {
            return Ok(ChatEntry::Gemma4(gemma.clone().into()));
        }
        #[cfg(feature = "qwen4")]
        if let Some(qwen) = qwen.filter(|q| q.config.load().resolve_alias(model).is_some()) {
            return Ok(ChatEntry::Qwen4(qwen.clone().into()));
        }
        #[cfg(feature = "train")]
        if let Some(lm) = lm.filter(|l| l.matches_model(model)) {
            return Ok(ChatEntry::CausalLm(lm.clone().into()));
        }
    }
    // A lone backend performs its own validation, even for an unknown model.
    let entries: &[Option<ChatEntry>] = &[
        #[cfg(feature = "qwen4")]
        qwen.map(|q| ChatEntry::Qwen4(q.clone().into())),
        #[cfg(feature = "gemma4")]
        gemma.map(|g| ChatEntry::Gemma4(g.clone().into())),
        #[cfg(feature = "train")]
        lm.map(|l| ChatEntry::CausalLm(l.clone().into())),
    ];
    let mut entries = entries.iter().flatten().cloned();
    let first = entries.next();
    if let Some(model) = requested
        && (first.is_none() || entries.next().is_some())
    {
        return Err(unknown_model(model));
    }
    first.ok_or_else(unavailable)
}

#[allow(unused_variables)]
async fn dispatch_chat_completions(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    catalog: Catalog,
    default: Option<axum::Extension<DefaultChatModel>>,
    Json(body): Json<Value>,
) -> Response {
    let mut body = with_default(body, default);
    let target = match resolve_target(&state, catalog, &mut body, true) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    match target {
        #[cfg(feature = "qwen4")]
        ChatEntry::Qwen4(qwen) => {
            let qwen = qwen.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid chat completions request: {err}"),
                    );
                }
            };
            match crate::qwen4::routes::openai::chat_completions(State(qwen), headers, Json(req))
                .await
            {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
        #[cfg(feature = "gemma4")]
        ChatEntry::Gemma4(gemma) => {
            let gemma = gemma.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid Gemma 4 chat completions request: {err}"),
                    );
                }
            };
            match crate::gemma4::protocol::handle_chat_completions(gemma, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
        #[cfg(feature = "train")]
        ChatEntry::CausalLm(service) => {
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid Causal LM chat completions request: {err}"),
                    );
                }
            };
            crate::causal_lm::chat_for_service(&service, req).await
        }
    }
}

#[allow(unused_variables)]
async fn dispatch_completions(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    catalog: Catalog,
    default: Option<axum::Extension<DefaultChatModel>>,
    Json(body): Json<Value>,
) -> Response {
    let mut body = with_default(body, default);
    let target = match resolve_target(&state, catalog, &mut body, false) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    match target {
        #[cfg(feature = "qwen4")]
        ChatEntry::Qwen4(qwen) => {
            let qwen = qwen.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid completions request: {err}"),
                    );
                }
            };
            match crate::qwen4::routes::openai::completions(State(qwen), headers, Json(req)).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
        #[cfg(feature = "gemma4")]
        ChatEntry::Gemma4(gemma) => {
            let gemma = gemma.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid Gemma 4 completions request: {err}"),
                    );
                }
            };
            match crate::gemma4::protocol::handle_completions(gemma, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
        #[cfg(feature = "train")]
        ChatEntry::CausalLm(_) => json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Causal LM backend only supports `/v1/chat/completions` and `/v1/lm/*`",
        ),
    }
}

#[allow(unused_variables)]
async fn dispatch_responses(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    catalog: Catalog,
    default: Option<axum::Extension<DefaultChatModel>>,
    Json(body): Json<Value>,
) -> Response {
    let mut body = with_default(body, default);
    let target = match resolve_target(&state, catalog, &mut body, false) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    match target {
        #[cfg(feature = "qwen4")]
        ChatEntry::Qwen4(qwen) => {
            let qwen = qwen.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid responses request: {err}"),
                    );
                }
            };
            match crate::qwen4::routes::responses::create_response(State(qwen), headers, Json(req))
                .await
            {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
        #[cfg(feature = "gemma4")]
        ChatEntry::Gemma4(gemma) => {
            let gemma = gemma.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid Gemma 4 responses request: {err}"),
                    );
                }
            };
            match crate::gemma4::protocol::handle_responses(gemma, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
        #[cfg(feature = "train")]
        ChatEntry::CausalLm(_) => json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Causal LM backend does not support `/v1/responses`",
        ),
    }
}

#[allow(unused_variables)]
async fn dispatch_anthropic_messages(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    catalog: Catalog,
    default: Option<axum::Extension<DefaultChatModel>>,
    Json(body): Json<Value>,
) -> Response {
    let mut body = with_default(body, default);
    let target = match resolve_target(&state, catalog, &mut body, false) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    match target {
        #[cfg(feature = "qwen4")]
        ChatEntry::Qwen4(qwen) => {
            let qwen = qwen.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid Anthropic messages request: {err}"),
                    );
                }
            };
            match crate::qwen4::routes::anthropic::create_message(State(qwen), headers, Json(req))
                .await
            {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
        #[cfg(feature = "gemma4")]
        ChatEntry::Gemma4(gemma) => {
            let gemma = gemma.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid Gemma 4 Anthropic messages request: {err}"),
                    );
                }
            };
            match crate::gemma4::protocol::handle_anthropic_messages(gemma, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
        #[cfg(feature = "train")]
        ChatEntry::CausalLm(_) => json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Causal LM backend does not support `/v1/messages`",
        ),
    }
}

#[allow(unused_variables)]
async fn dispatch_anthropic_count_tokens(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    catalog: Catalog,
    default: Option<axum::Extension<DefaultChatModel>>,
    Json(body): Json<Value>,
) -> Response {
    let mut body = with_default(body, default);
    let target = match resolve_target(&state, catalog, &mut body, false) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    match target {
        #[cfg(feature = "qwen4")]
        ChatEntry::Qwen4(qwen) => {
            let qwen = qwen.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid Anthropic count_tokens request: {err}"),
                    );
                }
            };
            match crate::qwen4::routes::anthropic::count_tokens(State(qwen), Json(req)).await {
                Ok(resp) => resp.into_response(),
                Err(err) => err.into_response(),
            }
        }
        #[cfg(feature = "gemma4")]
        ChatEntry::Gemma4(gemma) => {
            let gemma = gemma.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("invalid Gemma 4 Anthropic count_tokens request: {err}"),
                    );
                }
            };
            match crate::gemma4::protocol::handle_anthropic_count_tokens(gemma, headers, req).await
            {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
        #[cfg(feature = "train")]
        ChatEntry::CausalLm(_) => json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Causal LM backend does not support `/v1/messages/count_tokens`",
        ),
    }
}
