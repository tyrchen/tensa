//! HTTP/SSE routes, OpenAI-compatible chat completion handlers, and artifact path validation
//! for [`CausalLmService`].

use std::{
    path::{Component, Path as FsPath, PathBuf},
    sync::Arc,
};

use axum::{
    Json, Router,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use serde::Deserialize;
use tensa_lm_train::{ChatMessage, SamplingParams, validate_registry_name};
use tensa_server::{TensaServerState, routes::api_error};
use tokio::sync::{mpsc, oneshot};

use super::{ActorCmd, CausalLmService, StreamTokenEvent};
use crate::chat_runtime::{
    ChatCompletionOutput, ChatFinishReason, ChatStreamDelta, ChatStreamEvent, ChatUsage,
    new_wire_id,
    openai::{
        ChatSseConfig, ChatSseUsageMode, OpenAiStreamOptions, build_chat_completion_json,
        build_chat_completion_sse, json_ok, validate_max_tokens, validate_message_count,
        validate_prompt_bytes, validate_sampling_bounds,
    },
    unix_timestamp,
};

const MAX_MESSAGES: usize = 128;
const MAX_PROMPT_BYTES: usize = 256 * 1024;
const MAX_NEW_TOKENS_CAP: usize = 4096;
const MAX_PATH_BYTES: usize = 512;

/// Validates and optionally sandboxes a user-supplied artifact directory path.
#[allow(clippy::disallowed_methods)]
fn validate_artifact_path(
    raw: &str,
    allowed_root: Option<&FsPath>,
) -> Result<PathBuf, (StatusCode, String)> {
    if raw.is_empty() || raw.len() > MAX_PATH_BYTES || raw.contains('\0') {
        return Err((
            StatusCode::BAD_REQUEST,
            "path must be non-empty, <= 512 bytes, and contain no NUL bytes".to_owned(),
        ));
    }
    let candidate = PathBuf::from(raw);
    for comp in candidate.components() {
        if matches!(comp, Component::ParentDir) {
            return Err((
                StatusCode::BAD_REQUEST,
                "path traversal (`..`) is forbidden".to_owned(),
            ));
        }
    }
    let canonical = std::fs::canonicalize(&candidate).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            format!("artifact directory `{raw}` is not accessible: {e}"),
        )
    })?;
    if !canonical.is_dir() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("artifact path `{raw}` must be a directory"),
        ));
    }
    if let Some(root) = allowed_root {
        let canonical_root = std::fs::canonicalize(root).map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("server artifact root misconfigured: {e}"),
            )
        })?;
        if !canonical.starts_with(&canonical_root) {
            return Err((
                StatusCode::FORBIDDEN,
                format!(
                    "artifact path `{raw}` escapes allowed root `{}`",
                    canonical_root.display()
                ),
            ));
        }
    }
    Ok(canonical)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenAiMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LmChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<OpenAiMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<OpenAiStreamOptions>,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    cartridge: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    stop: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    n: Option<usize>,
    #[serde(default)]
    #[allow(dead_code)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    #[allow(dead_code)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    #[allow(dead_code)]
    user: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RegisterArtifactRequest {
    name: String,
    path: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RouteRequest {
    prompt: String,
    #[serde(default)]
    router: Option<String>,
    #[serde(default = "default_lambda")]
    lambda: f32,
}

const fn default_lambda() -> f32 {
    0.2
}

/// Builds the `/v1` router for dense Causal LM inference, hot LoRA/Cartridge registration, and
/// Model Router decisions.
///
/// When `mount_openai_chat_root` is `true` (i.e., no Qwen4 chat state is active), also mounts
/// `POST /chat/completions` directly so OpenAI SDKs work without changing the endpoint path.
pub fn build_causal_lm_v1_router(state: TensaServerState, mount_openai_chat_root: bool) -> Router {
    let mut r = Router::new()
        .route("/lm/models", get(get_lm_models))
        .route("/lm/chat/completions", post(chat_completions))
        .route("/lm/adapters", get(list_adapters).post(register_adapter))
        .route("/lm/adapters/{name}", delete(remove_adapter))
        .route(
            "/lm/cartridges",
            get(list_cartridges).post(register_cartridge),
        )
        .route("/lm/cartridges/{name}", delete(remove_cartridge))
        .route("/route", post(route_query));
    if mount_openai_chat_root {
        r = r.route("/chat/completions", post(chat_completions));
    }
    r.with_state(state)
}

fn require_service(state: &TensaServerState) -> Result<Arc<CausalLmService>, Response> {
    crate::causal_lm_service(state).ok_or_else(|| {
        api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "causal_lm_unconfigured",
            "no Causal LM model configured; start `tensa serve --lm-model <dir>`",
        )
    })
}

async fn ask_actor<T>(
    svc: &CausalLmService,
    build: impl FnOnce(oneshot::Sender<T>) -> ActorCmd,
) -> Result<T, Response> {
    let (tx, rx) = oneshot::channel();
    if svc.tx.send(build(tx)).await.is_err() {
        return Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        ));
    }
    rx.await.map_err(|_| {
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped reply",
        )
    })
}

async fn get_lm_models(State(state): State<TensaServerState>) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    match ask_actor(&svc, |reply| ActorCmd::Status { reply }).await {
        Ok(status) => (StatusCode::OK, Json(status)).into_response(),
        Err(resp) => resp,
    }
}

async fn list_adapters(State(state): State<TensaServerState>) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    match ask_actor(&svc, |reply| ActorCmd::Status { reply }).await {
        Ok(status) => (
            StatusCode::OK,
            Json(serde_json::json!({ "adapters": status.adapters })),
        )
            .into_response(),
        Err(resp) => resp,
    }
}

async fn register_adapter(
    State(state): State<TensaServerState>,
    Json(req): Json<RegisterArtifactRequest>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if let Err(e) = validate_registry_name(&req.name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    let dir = match validate_artifact_path(&req.path, svc.allowed_artifact_root.as_deref()) {
        Ok(d) => d,
        Err((code, msg)) => return api_error(code, "invalid_path", msg),
    };
    match ask_actor(&svc, |reply| ActorCmd::RegisterAdapter {
        name: req.name,
        dir,
        reply,
    })
    .await
    {
        Ok(Ok(info)) => (StatusCode::CREATED, Json(info)).into_response(),
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, "adapter_load_failed", e),
        Err(resp) => resp,
    }
}

async fn remove_adapter(
    State(state): State<TensaServerState>,
    Path(name): Path<String>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if let Err(e) = validate_registry_name(&name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    match ask_actor(&svc, |reply| ActorCmd::RemoveAdapter {
        name: name.clone(),
        reply,
    })
    .await
    {
        Ok(true) => (
            StatusCode::OK,
            Json(serde_json::json!({ "deleted": true, "name": name })),
        )
            .into_response(),
        Ok(false) => api_error(
            StatusCode::NOT_FOUND,
            "adapter_not_found",
            format!("adapter `{name}` is not registered"),
        ),
        Err(resp) => resp,
    }
}

async fn list_cartridges(State(state): State<TensaServerState>) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    match ask_actor(&svc, |reply| ActorCmd::Status { reply }).await {
        Ok(status) => (
            StatusCode::OK,
            Json(serde_json::json!({ "cartridges": status.cartridges })),
        )
            .into_response(),
        Err(resp) => resp,
    }
}

async fn register_cartridge(
    State(state): State<TensaServerState>,
    Json(req): Json<RegisterArtifactRequest>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if let Err(e) = validate_registry_name(&req.name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    let dir = match validate_artifact_path(&req.path, svc.allowed_artifact_root.as_deref()) {
        Ok(d) => d,
        Err((code, msg)) => return api_error(code, "invalid_path", msg),
    };
    match ask_actor(&svc, |reply| ActorCmd::RegisterCartridge {
        name: req.name,
        dir,
        reply,
    })
    .await
    {
        Ok(Ok(info)) => (StatusCode::CREATED, Json(info)).into_response(),
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, "cartridge_load_failed", e),
        Err(resp) => resp,
    }
}

async fn remove_cartridge(
    State(state): State<TensaServerState>,
    Path(name): Path<String>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if let Err(e) = validate_registry_name(&name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    match ask_actor(&svc, |reply| ActorCmd::RemoveCartridge {
        name: name.clone(),
        reply,
    })
    .await
    {
        Ok(true) => (
            StatusCode::OK,
            Json(serde_json::json!({ "deleted": true, "name": name })),
        )
            .into_response(),
        Ok(false) => api_error(
            StatusCode::NOT_FOUND,
            "cartridge_not_found",
            format!("cartridge `{name}` is not registered"),
        ),
        Err(resp) => resp,
    }
}

async fn route_query(
    State(state): State<TensaServerState>,
    Json(req): Json<RouteRequest>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if req.prompt.is_empty() || req.prompt.len() > MAX_PROMPT_BYTES {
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
    match ask_actor(&svc, |reply| ActorCmd::Route {
        router_name: req.router,
        prompt: req.prompt,
        lambda: req.lambda,
        reply,
    })
    .await
    {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, "route_failed", e),
        Err(resp) => resp,
    }
}

async fn chat_completions(
    State(state): State<TensaServerState>,
    Json(req): Json<LmChatRequest>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    chat_for_service(&svc, req).await
}

/// OpenAI-compatible chat dispatch against a hot-mounted training adapter service, tolerating
/// standard OpenAI optional parameters (`stream_options`, `reasoning_effort`, `stop`, etc.) sent
/// by Studio Chat and third-party OpenAI SDKs.
pub(crate) async fn chat_for_mounted_adapter(
    svc: &CausalLmService,
    body: serde_json::Value,
    response_model: String,
    forced_adapter: Option<String>,
    default_system_prompt: Option<String>,
) -> Response {
    let Some(obj) = body.as_object() else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "chat completions body must be a JSON object",
        );
    };
    let Some(raw_msgs) = obj.get("messages").and_then(serde_json::Value::as_array) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_messages",
            "`messages` array is required",
        );
    };
    let mut messages = Vec::with_capacity(raw_msgs.len() + 1);
    for item in raw_msgs {
        let role = item
            .get("role")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("user")
            .to_owned();
        let content = match item.get("content") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| {
                    p.get("text")
                        .and_then(serde_json::Value::as_str)
                        .or_else(|| p.as_str())
                })
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        messages.push(OpenAiMessage { role, content });
    }
    if !messages.iter().any(|m| m.role == "system")
        && let Some(sys) = default_system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        messages.insert(
            0,
            OpenAiMessage {
                role: "system".to_owned(),
                content: sys.to_owned(),
            },
        );
    }

    let max_tokens = obj
        .get("max_tokens")
        .or_else(|| obj.get("max_completion_tokens"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let temperature = obj
        .get("temperature")
        .and_then(serde_json::Value::as_f64)
        .map(|v| v as f32);
    let top_p = obj
        .get("top_p")
        .and_then(serde_json::Value::as_f64)
        .map(|v| v as f32);
    let top_k = obj
        .get("top_k")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let seed = obj.get("seed").and_then(serde_json::Value::as_u64);
    let stream = obj
        .get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let stream_options = obj
        .get("stream_options")
        .and_then(|v| serde_json::from_value::<OpenAiStreamOptions>(v.clone()).ok());

    let req = LmChatRequest {
        model: Some(response_model),
        messages,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        stream,
        stream_options,
        reasoning_effort: None,
        stop: None,
        n: None,
        frequency_penalty: None,
        presence_penalty: None,
        user: None,
        adapter: forced_adapter,
        cartridge: None,
    };
    chat_for_service(svc, req).await
}

fn map_lm_stream_event(ev: StreamTokenEvent) -> Option<ChatStreamEvent> {
    if ev.finished {
        let finish_reason = ev
            .finish_reason
            .as_deref()
            .map_or(ChatFinishReason::Stop, |s| {
                ChatFinishReason::from_wire_str(s, false)
            });
        Some(ChatStreamEvent::Done(ChatCompletionOutput {
            text: String::new(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            finish_reason,
            matched_stop: None,
            usage: ChatUsage {
                prompt_tokens: ev.prompt_tokens,
                completion_tokens: ev.completion_tokens,
                cached_tokens: 0,
            },
        }))
    } else {
        Some(ChatStreamEvent::Delta(ChatStreamDelta::Text(ev.delta)))
    }
}

pub(crate) async fn chat_for_service(svc: &CausalLmService, req: LmChatRequest) -> Response {
    if let Err(err) = validate_message_count(req.messages.len(), MAX_MESSAGES) {
        return api_error(err.status, "invalid_messages", err.message);
    }
    let total_bytes: usize = req.messages.iter().map(|m| m.content.len()).sum();
    if let Err(err) = validate_prompt_bytes(total_bytes, MAX_PROMPT_BYTES) {
        return api_error(err.status, "prompt_too_large", err.message);
    }
    let max_new_tokens =
        match validate_max_tokens(req.max_tokens.unwrap_or(256), MAX_NEW_TOKENS_CAP) {
            Ok(n) => n,
            Err(err) => return api_error(err.status, "invalid_max_tokens", err.message),
        };
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(1.0);
    if let Err(err) = validate_sampling_bounds(temperature, 5.0, top_p) {
        let code = if err.message.contains("temperature") {
            "invalid_temperature"
        } else {
            "invalid_top_p"
        };
        return api_error(err.status, code, err.message);
    }

    // Resolve optional adapter from either explicit `adapter` field or `model: "base:adapter"`.
    let adapter = if let Some(a) = req.adapter {
        Some(a)
    } else if let Some(ref m) = req.model {
        if m == svc.model_id() {
            None
        } else if let Some(suffix) = m
            .strip_prefix(svc.model_id())
            .and_then(|s| s.strip_prefix(':'))
        {
            Some(suffix.to_owned())
        } else {
            // Retain the legacy single-service endpoint's permissive base name.
            m.split_once(':').map(|(_, a)| a.to_owned())
        }
    } else {
        None
    };
    if let Some(ref a) = adapter
        && let Err(e) = validate_registry_name(a)
    {
        return api_error(StatusCode::BAD_REQUEST, "invalid_adapter", e.to_string());
    }
    if let Some(ref c) = req.cartridge
        && let Err(e) = validate_registry_name(c)
    {
        return api_error(StatusCode::BAD_REQUEST, "invalid_cartridge", e.to_string());
    }

    let messages: Vec<ChatMessage> = req
        .messages
        .into_iter()
        .map(|m| ChatMessage {
            role: m.role,
            content: m.content,
        })
        .collect();
    let params = SamplingParams {
        max_new_tokens,
        temperature,
        top_k: req.top_k.unwrap_or(0),
        top_p,
        stop_token_ids: Vec::new(),
    };
    let seed = req.seed.unwrap_or(42);
    let resp_model = req.model.unwrap_or_else(|| svc.model_id.clone());
    let completion_id = new_wire_id("chatcmpl", '-');
    let created = unix_timestamp();

    if req.stream {
        let (stx, srx) = mpsc::unbounded_channel::<StreamTokenEvent>();
        let (ready_tx, ready_rx) = oneshot::channel();
        let (reply_tx, _reply_rx) = oneshot::channel();
        if svc
            .tx
            .send(ActorCmd::Generate {
                messages,
                params,
                adapter,
                cartridge: req.cartridge,
                seed,
                ready_tx: Some(ready_tx),
                stream_tx: Some(stx),
                reply: reply_tx,
            })
            .await
            .is_err()
        {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "actor_stopped",
                "Causal LM worker exited",
            );
        }
        match ready_rx.await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return api_error(StatusCode::BAD_REQUEST, "generation_failed", e),
            Err(_) => {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "actor_stopped",
                    "Causal LM worker dropped precheck reply",
                );
            }
        }

        let usage_mode = if req.stream_options.is_none_or(|s| s.include_usage) {
            ChatSseUsageMode::InlineFinalChunk
        } else {
            ChatSseUsageMode::None
        };
        return build_chat_completion_sse(
            ChatSseConfig {
                id: completion_id,
                model: resp_model,
                created,
                emit_initial_role: false,
                usage_mode,
                include_cached_details: false,
                emit_done_on_error: false,
                keep_alive_secs: None,
            },
            srx,
            None,
            None,
            map_lm_stream_event,
        );
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    if svc
        .tx
        .send(ActorCmd::Generate {
            messages,
            params,
            adapter,
            cartridge: req.cartridge,
            seed,
            ready_tx: None,
            stream_tx: None,
            reply: reply_tx,
        })
        .await
        .is_err()
    {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        );
    }

    match reply_rx.await {
        Ok(Ok(gen_res)) => {
            let output = ChatCompletionOutput {
                text: gen_res.text,
                reasoning: String::new(),
                tool_calls: Vec::new(),
                finish_reason: ChatFinishReason::from_wire_str(&gen_res.finish_reason, false),
                matched_stop: None,
                usage: ChatUsage {
                    prompt_tokens: gen_res.prompt_tokens,
                    completion_tokens: gen_res.completion_tokens,
                    cached_tokens: 0,
                },
            };
            json_ok(build_chat_completion_json(
                &completion_id,
                created,
                &resp_model,
                &output,
                false,
                false,
            ))
        }
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, "generation_failed", e),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped reply",
        ),
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_should_reject_path_traversal_and_escape_outside_allowed_root() {
        let tmp = tempfile::tempdir().expect("tmp");
        let allowed = tmp.path().join("allowed");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&allowed).expect("allowed");
        std::fs::create_dir_all(&outside).expect("outside");

        let traversal = validate_artifact_path("../etc", Some(&allowed));
        assert!(matches!(traversal, Err((StatusCode::BAD_REQUEST, _))));

        let escaped = validate_artifact_path(outside.to_str().expect("utf8"), Some(&allowed));
        assert!(matches!(escaped, Err((StatusCode::FORBIDDEN, _))));

        let ok = validate_artifact_path(allowed.to_str().expect("utf8"), Some(&allowed));
        assert!(ok.is_ok());
    }

    #[test]
    fn test_should_deserialize_openai_stream_options_and_optional_fields() {
        let payload = serde_json::json!({
            "model": "qwen3-1.7b-bf16",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true},
            "reasoning_effort": "low",
            "stop": ["\n\n"],
            "n": 1,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "user": "bench"
        });
        let req: LmChatRequest = serde_json::from_value(payload).expect("deserialize");
        assert!(req.stream);
        assert_eq!(
            req.stream_options,
            Some(OpenAiStreamOptions {
                include_usage: true
            })
        );
    }
}
