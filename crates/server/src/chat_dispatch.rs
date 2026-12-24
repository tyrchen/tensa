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
use serde_json::{Value, json};

use crate::TensaServerState;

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
        .with_state(state)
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
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatTarget {
    #[cfg(feature = "qwen4")]
    Qwen4,
    #[cfg(feature = "gemma4")]
    Gemma4,
    #[cfg(feature = "train")]
    CausalLm,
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

fn extract_requested_model(body: &Value) -> Option<&str> {
    body.get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

#[cfg(feature = "qwen4")]
fn enforce_qwen4_auth_if_configured(
    state: &TensaServerState,
    headers: &HeaderMap,
) -> Result<(), Response> {
    if let Some(ref qwen) = state.chat {
        crate::qwen4::middleware::check_auth(qwen, headers).map_err(IntoResponse::into_response)?;
    }
    Ok(())
}

#[cfg(not(feature = "qwen4"))]
fn enforce_qwen4_auth_if_configured(
    _state: &TensaServerState,
    _headers: &HeaderMap,
) -> Result<(), Response> {
    Ok(())
}

#[allow(unused_variables, clippy::result_large_err)]
fn resolve_target(
    state: &TensaServerState,
    requested_model: Option<&str>,
    allow_causal_lm: bool,
) -> Result<ChatTarget, Response> {
    #[cfg(feature = "qwen4")]
    let has_qwen = state.chat.is_some();
    #[cfg(not(feature = "qwen4"))]
    let has_qwen = false;

    #[cfg(feature = "gemma4")]
    let has_gemma = state.gemma_chat.is_some();
    #[cfg(not(feature = "gemma4"))]
    let has_gemma = false;

    #[cfg(feature = "train")]
    let has_causal = allow_causal_lm && state.causal_lm.is_some();
    #[cfg(not(feature = "train"))]
    let has_causal = false;

    if let Some(model) = requested_model {
        #[cfg(feature = "gemma4")]
        if let Some(ref gemma) = state.gemma_chat
            && gemma.matches_model(model)
        {
            return Ok(ChatTarget::Gemma4);
        }

        #[cfg(feature = "qwen4")]
        if let Some(ref qwen) = state.chat
            && qwen.config.load().resolve_alias(model).is_some()
        {
            return Ok(ChatTarget::Qwen4);
        }

        #[cfg(feature = "train")]
        if allow_causal_lm
            && let Some(ref lm) = state.causal_lm
            && lm.matches_model(model)
        {
            return Ok(ChatTarget::CausalLm);
        }

        // Preserve single-backend validation order (e.g. Qwen4 checks `messages` before alias).
        #[cfg(feature = "qwen4")]
        if has_qwen && !has_gemma && !has_causal {
            return Ok(ChatTarget::Qwen4);
        }
        #[cfg(feature = "gemma4")]
        if has_gemma && !has_qwen && !has_causal {
            return Ok(ChatTarget::Gemma4);
        }
        #[cfg(feature = "train")]
        if has_causal && !has_qwen && !has_gemma {
            return Ok(ChatTarget::CausalLm);
        }

        return Err(json_error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            format!("unknown model `{model}`"),
        ));
    }

    // No explicit model requested: pick the default attached backend.
    #[cfg(feature = "qwen4")]
    if has_qwen {
        return Ok(ChatTarget::Qwen4);
    }
    #[cfg(feature = "gemma4")]
    if has_gemma {
        return Ok(ChatTarget::Gemma4);
    }
    #[cfg(feature = "train")]
    if has_causal {
        return Ok(ChatTarget::CausalLm);
    }

    Err(json_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "service_unavailable_error",
        "no chat model backend configured on this server",
    ))
}

#[allow(unused_variables)]
async fn dispatch_chat_completions(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = enforce_qwen4_auth_if_configured(&state, &headers) {
        return resp;
    }
    let target = match resolve_target(&state, extract_requested_model(&body), true) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    match target {
        #[cfg(feature = "qwen4")]
        ChatTarget::Qwen4 => {
            let Some(qwen) = state.chat.clone() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable_error",
                    "Qwen4 backend unavailable",
                );
            };
            if let Err(err) = crate::qwen4::middleware::check_rate_limit(&qwen) {
                return err.into_response();
            }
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
        ChatTarget::Gemma4 => {
            let Some(gemma) = state.gemma_chat.clone() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable_error",
                    "Gemma 4 backend unavailable",
                );
            };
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
        ChatTarget::CausalLm => {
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
            crate::causal_lm::chat_completions(State(state), Json(req)).await
        }
    }
}

#[allow(unused_variables)]
async fn dispatch_completions(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = enforce_qwen4_auth_if_configured(&state, &headers) {
        return resp;
    }
    let target = match resolve_target(&state, extract_requested_model(&body), false) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    match target {
        #[cfg(feature = "qwen4")]
        ChatTarget::Qwen4 => {
            let Some(qwen) = state.chat.clone() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable_error",
                    "Qwen4 backend unavailable",
                );
            };
            if let Err(err) = crate::qwen4::middleware::check_rate_limit(&qwen) {
                return err.into_response();
            }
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
        ChatTarget::Gemma4 => {
            let Some(gemma) = state.gemma_chat.clone() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable_error",
                    "Gemma 4 backend unavailable",
                );
            };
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
        ChatTarget::CausalLm => json_error(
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
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = enforce_qwen4_auth_if_configured(&state, &headers) {
        return resp;
    }
    let target = match resolve_target(&state, extract_requested_model(&body), false) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    match target {
        #[cfg(feature = "qwen4")]
        ChatTarget::Qwen4 => {
            let Some(qwen) = state.chat.clone() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable_error",
                    "Qwen4 backend unavailable",
                );
            };
            if let Err(err) = crate::qwen4::middleware::check_rate_limit(&qwen) {
                return err.into_response();
            }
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
        ChatTarget::Gemma4 => {
            let Some(gemma) = state.gemma_chat.clone() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable_error",
                    "Gemma 4 backend unavailable",
                );
            };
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
        ChatTarget::CausalLm => json_error(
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
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = enforce_qwen4_auth_if_configured(&state, &headers) {
        return resp;
    }
    let target = match resolve_target(&state, extract_requested_model(&body), false) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    match target {
        #[cfg(feature = "qwen4")]
        ChatTarget::Qwen4 => {
            let Some(qwen) = state.chat.clone() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable_error",
                    "Qwen4 backend unavailable",
                );
            };
            if let Err(err) = crate::qwen4::middleware::check_rate_limit(&qwen) {
                return err.into_response();
            }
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
        ChatTarget::Gemma4 => {
            let Some(gemma) = state.gemma_chat.clone() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable_error",
                    "Gemma 4 backend unavailable",
                );
            };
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
        ChatTarget::CausalLm => json_error(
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
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = enforce_qwen4_auth_if_configured(&state, &headers) {
        return resp;
    }
    let target = match resolve_target(&state, extract_requested_model(&body), false) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    match target {
        #[cfg(feature = "qwen4")]
        ChatTarget::Qwen4 => {
            let Some(qwen) = state.chat.clone() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable_error",
                    "Qwen4 backend unavailable",
                );
            };
            if let Err(err) = crate::qwen4::middleware::check_rate_limit(&qwen) {
                return err.into_response();
            }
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
        ChatTarget::Gemma4 => {
            let Some(gemma) = state.gemma_chat.clone() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable_error",
                    "Gemma 4 backend unavailable",
                );
            };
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
        ChatTarget::CausalLm => json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Causal LM backend does not support `/v1/messages/count_tokens`",
        ),
    }
}
