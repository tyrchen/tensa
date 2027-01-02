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
use serde_json::{Value, json};
use tensa_lm_train::{ChatMessage, SamplingParams, validate_registry_name};
use tensa_server::{TensaServerState, routes::api_error};
use tokio::sync::{mpsc, oneshot};

use super::{ActorCmd, ArtifactKind, CausalLmService, GenerateRequest, RawStreamEvent};
use crate::chat_runtime::{
    ChatCompletionOutput, ChatStreamDelta, ChatStreamEvent, ChatUsage, OwnedIncrementalDecoder,
    new_wire_id,
    openai::{
        ChatSseConfig, ChatSseUsageMode, OpenAiChatRequest, build_chat_completion_json,
        build_chat_completion_sse, extract_text_content, json_ok, validate_max_tokens,
        validate_message_count, validate_prompt_bytes, validate_sampling_bounds,
    },
    unix_timestamp,
};

const MAX_MESSAGES: usize = 128;
const MAX_PROMPT_BYTES: usize = 256 * 1024;
const MAX_NEW_TOKENS_CAP: usize = 4096;
const MAX_PATH_BYTES: usize = 512;

fn bad_req(code: &'static str, msg: impl Into<String>) -> Response {
    api_error(StatusCode::BAD_REQUEST, code, msg)
}

fn actor_err(msg: impl Into<String>) -> Response {
    api_error(StatusCode::INTERNAL_SERVER_ERROR, "actor_stopped", msg)
}

/// Validates and optionally sandboxes a user-supplied artifact directory path.
#[allow(clippy::disallowed_methods)]
fn validate_artifact_path(raw: &str, allowed_root: Option<&FsPath>) -> Result<PathBuf, Response> {
    if raw.is_empty() || raw.len() > MAX_PATH_BYTES || raw.contains('\0') {
        return Err(bad_req(
            "invalid_path",
            "path must be non-empty, <= 512 bytes, and contain no NUL bytes",
        ));
    }
    let candidate = PathBuf::from(raw);
    if candidate
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(bad_req(
            "invalid_path",
            "path traversal (`..`) is forbidden",
        ));
    }
    let canonical = std::fs::canonicalize(&candidate).map_err(|e| {
        bad_req(
            "invalid_path",
            format!("artifact directory `{raw}` is not accessible: {e}"),
        )
    })?;
    if !canonical.is_dir() {
        return Err(bad_req(
            "invalid_path",
            format!("artifact path `{raw}` must be a directory"),
        ));
    }
    if let Some(root) = allowed_root {
        let canonical_root = std::fs::canonicalize(root).map_err(|e| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "invalid_path",
                format!("server artifact root misconfigured: {e}"),
            )
        })?;
        if !canonical.starts_with(&canonical_root) {
            return Err(api_error(
                StatusCode::FORBIDDEN,
                "invalid_path",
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
pub(crate) struct LmChatRequest {
    #[serde(flatten)]
    openai: OpenAiChatRequest,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    cartridge: Option<String>,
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
    let mut r =
        Router::new()
            .route(
                "/lm/models",
                get(|State(s): State<TensaServerState>| async move {
                    Ok::<_, Response>(
                        (StatusCode::OK, Json(fetch_status(&s).await?)).into_response(),
                    )
                }),
            )
            .route("/lm/chat/completions", post(chat_completions))
            .route(
                "/lm/adapters",
                get(|State(s): State<TensaServerState>| async move {
                    Ok::<_, Response>(json_ok(
                        json!({ "adapters": fetch_status(&s).await?.adapters }),
                    ))
                })
                .post(
                    |State(s): State<TensaServerState>,
                     Json(req): Json<RegisterArtifactRequest>| async move {
                        register_artifact(&s, req, ArtifactKind::Adapter).await
                    },
                ),
            )
            .route(
                "/lm/adapters/{name}",
                delete(
                    |State(s): State<TensaServerState>, Path(name): Path<String>| async move {
                        remove_artifact(&s, name, ArtifactKind::Adapter).await
                    },
                ),
            )
            .route(
                "/lm/cartridges",
                get(|State(s): State<TensaServerState>| async move {
                    Ok::<_, Response>(json_ok(
                        json!({ "cartridges": fetch_status(&s).await?.cartridges }),
                    ))
                })
                .post(
                    |State(s): State<TensaServerState>,
                     Json(req): Json<RegisterArtifactRequest>| async move {
                        register_artifact(&s, req, ArtifactKind::Cartridge).await
                    },
                ),
            )
            .route(
                "/lm/cartridges/{name}",
                delete(
                    |State(s): State<TensaServerState>, Path(name): Path<String>| async move {
                        remove_artifact(&s, name, ArtifactKind::Cartridge).await
                    },
                ),
            )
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
    svc.ask(build).await.map_err(actor_err)
}

async fn fetch_status(state: &TensaServerState) -> Result<super::CausalLmStatus, Response> {
    let svc = require_service(state)?;
    ask_actor(&svc, |reply| ActorCmd::Status { reply }).await
}

async fn register_artifact(
    state: &TensaServerState,
    req: RegisterArtifactRequest,
    kind: ArtifactKind,
) -> Result<Response, Response> {
    let svc = require_service(state)?;
    validate_registry_name(&req.name).map_err(|e| bad_req("invalid_name", e.to_string()))?;
    let dir = validate_artifact_path(&req.path, svc.allowed_artifact_root.as_deref())?;
    let info = ask_actor(&svc, |reply| ActorCmd::RegisterArtifact {
        kind,
        name: req.name,
        dir,
        reply,
    })
    .await?
    .map_err(|e| bad_req(kind.meta().1, e))?;
    Ok((StatusCode::CREATED, Json(info)).into_response())
}

async fn remove_artifact(
    state: &TensaServerState,
    name: String,
    kind: ArtifactKind,
) -> Result<Response, Response> {
    let svc = require_service(state)?;
    validate_registry_name(&name).map_err(|e| bad_req("invalid_name", e.to_string()))?;
    let removed = ask_actor(&svc, |reply| ActorCmd::RemoveArtifact {
        kind,
        name: name.clone(),
        reply,
    })
    .await?;
    if removed {
        Ok(json_ok(json!({ "deleted": true, "name": name })))
    } else {
        let (label, _, code) = kind.meta();
        Err(api_error(
            StatusCode::NOT_FOUND,
            code,
            format!("{label} `{name}` is not registered"),
        ))
    }
}

async fn route_query(
    State(state): State<TensaServerState>,
    Json(req): Json<RouteRequest>,
) -> Result<Response, Response> {
    let svc = require_service(&state)?;
    if req.prompt.is_empty() || req.prompt.len() > MAX_PROMPT_BYTES {
        return Err(bad_req(
            "invalid_prompt",
            "prompt must be non-empty and <= 256 KiB",
        ));
    }
    if !req.lambda.is_finite() || req.lambda < 0.0 {
        return Err(bad_req(
            "invalid_lambda",
            "lambda must be finite and >= 0.0",
        ));
    }
    if let Some(ref rname) = req.router {
        validate_registry_name(rname).map_err(|e| bad_req("invalid_router_name", e.to_string()))?;
    }
    let resp = ask_actor(&svc, |reply| ActorCmd::Route {
        router_name: req.router,
        prompt: req.prompt,
        lambda: req.lambda,
        reply,
    })
    .await?
    .map_err(|e| bad_req("route_failed", e))?;
    Ok((StatusCode::OK, Json(resp)).into_response())
}

async fn chat_completions(
    State(state): State<TensaServerState>,
    Json(req): Json<LmChatRequest>,
) -> Result<Response, Response> {
    let svc = require_service(&state)?;
    Ok(chat_for_service(&svc, req).await)
}

/// OpenAI-compatible chat dispatch against a hot-mounted training adapter service, tolerating
/// standard OpenAI optional parameters (`stream_options`, `reasoning_effort`, `stop`, etc.) sent
/// by Studio Chat and third-party OpenAI SDKs.
pub(crate) async fn chat_for_mounted_adapter(
    svc: &CausalLmService,
    body: Value,
    response_model: String,
    forced_adapter: Option<String>,
    default_system_prompt: Option<String>,
) -> Response {
    if !body.is_object() {
        return bad_req(
            "invalid_request",
            "chat completions body must be a JSON object",
        );
    }
    if body.get("messages").and_then(Value::as_array).is_none() {
        return bad_req("invalid_messages", "`messages` array is required");
    }
    let Ok(mut openai) = serde_json::from_value::<OpenAiChatRequest>(body) else {
        return bad_req("invalid_request", "invalid chat completions request body");
    };
    let has_system = openai
        .messages
        .iter()
        .any(|m| m.get("role").and_then(Value::as_str) == Some("system"));
    if !has_system
        && let Some(sys) = default_system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        openai
            .messages
            .insert(0, json!({ "role": "system", "content": sys }));
    }
    openai.model = Some(response_model);
    chat_for_service(
        svc,
        LmChatRequest {
            openai,
            adapter: forced_adapter,
            cartridge: None,
        },
    )
    .await
}

fn resolve_adapter(svc: &CausalLmService, req: &LmChatRequest) -> Option<String> {
    if let Some(ref a) = req.adapter {
        return Some(a.clone());
    }
    let m = req.openai.model.as_deref()?;
    if m == svc.model_id() {
        return None;
    }
    m.strip_prefix(svc.model_id())
        .and_then(|s| s.strip_prefix(':'))
        .or_else(|| m.split_once(':').map(|(_, a)| a))
        .map(str::to_owned)
}

pub(crate) async fn chat_for_service(svc: &CausalLmService, req: LmChatRequest) -> Response {
    chat_for_service_inner(svc, req)
        .await
        .unwrap_or_else(|resp| resp)
}

async fn chat_for_service_inner(
    svc: &CausalLmService,
    req: LmChatRequest,
) -> Result<Response, Response> {
    validate_message_count(req.openai.messages.len(), MAX_MESSAGES)
        .map_err(|err| api_error(err.status, "invalid_messages", err.message))?;

    let messages: Vec<ChatMessage> = req
        .openai
        .messages
        .iter()
        .map(|item| ChatMessage {
            role: item
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user")
                .to_owned(),
            content: item
                .get("content")
                .map(extract_text_content)
                .unwrap_or_default(),
        })
        .collect();
    let total_bytes: usize = messages.iter().map(|m| m.content.len()).sum();
    validate_prompt_bytes(total_bytes, MAX_PROMPT_BYTES)
        .map_err(|err| api_error(err.status, "prompt_too_large", err.message))?;

    let max_new_tokens = validate_max_tokens(
        req.openai
            .max_completion_tokens
            .or(req.openai.max_tokens)
            .unwrap_or(256),
        MAX_NEW_TOKENS_CAP,
    )
    .map_err(|err| api_error(err.status, "invalid_max_tokens", err.message))?;
    let temperature = req.openai.temperature.unwrap_or(0.0);
    let top_p = req.openai.top_p.unwrap_or(1.0);
    validate_sampling_bounds(temperature, 5.0, top_p).map_err(|err| {
        let code = if err.message.contains("temperature") {
            "invalid_temperature"
        } else {
            "invalid_top_p"
        };
        api_error(err.status, code, err.message)
    })?;

    let adapter = resolve_adapter(svc, &req);
    if let Some(ref a) = adapter {
        validate_registry_name(a).map_err(|e| bad_req("invalid_adapter", e.to_string()))?;
    }
    if let Some(ref c) = req.cartridge {
        validate_registry_name(c).map_err(|e| bad_req("invalid_cartridge", e.to_string()))?;
    }

    // Encode chat template + BPE prompt in parallel on the Tokio worker thread (off the GPU actor
    // critical path!).
    let prompt_ids = svc
        .encode_prompt(&messages)
        .map_err(|e| bad_req("generation_failed", e))?;

    let params = SamplingParams {
        max_new_tokens,
        temperature,
        top_k: req.openai.top_k.unwrap_or(0),
        top_p,
        stop_token_ids: svc.eos_token_ids().to_vec(),
    };
    let seed = req.openai.seed.unwrap_or(42);
    let resp_model = req.openai.model.unwrap_or_else(|| svc.model_id.clone());
    let completion_id = new_wire_id("chatcmpl", '-');
    let created = unix_timestamp();

    if req.openai.stream {
        let (raw_tx, mut raw_rx) = mpsc::unbounded_channel::<RawStreamEvent>();
        let (ready_tx, ready_rx) = oneshot::channel();
        svc.tx
            .send(ActorCmd::Generate(GenerateRequest {
                prompt_ids,
                params,
                adapter,
                cartridge: req.cartridge,
                seed,
                ready_tx: Some(ready_tx),
                stream_tx: Some(raw_tx),
                reply: None,
            }))
            .await
            .map_err(|_| actor_err("Causal LM worker exited"))?;

        ready_rx
            .await
            .map_err(|_| actor_err("Causal LM worker dropped precheck reply"))?
            .map_err(|e| bad_req("generation_failed", e))?;

        let (sse_tx, srx) = mpsc::unbounded_channel::<ChatStreamEvent>();
        let token_decoder = svc.token_decoder();
        tokio::spawn(async move {
            let mut inc = OwnedIncrementalDecoder::new();
            loop {
                let maybe_ev = tokio::select! {
                    biased;
                    () = sse_tx.closed() => break,
                    ev = raw_rx.recv() => ev,
                };
                let Some(ev) = maybe_ev else {
                    break;
                };
                match ev {
                    RawStreamEvent::Token(tok_id) => {
                        let delta = inc
                            .push(tok_id, |ids| token_decoder(ids))
                            .unwrap_or_default();
                        if !delta.is_empty()
                            && sse_tx
                                .send(ChatStreamEvent::Delta(ChatStreamDelta::Text(delta)))
                                .is_err()
                        {
                            break;
                        }
                    }
                    RawStreamEvent::Done {
                        prompt_tokens,
                        completion_tokens,
                        finish_reason,
                    } => {
                        let _ = sse_tx.send(ChatStreamEvent::Done(ChatCompletionOutput {
                            text: String::new(),
                            reasoning: String::new(),
                            tool_calls: Vec::new(),
                            finish_reason,
                            matched_stop: None,
                            usage: ChatUsage {
                                prompt_tokens,
                                completion_tokens,
                                cached_tokens: 0,
                            },
                        }));
                        break;
                    }
                }
            }
        });

        let usage_mode = if req.openai.stream_options.is_none_or(|s| s.include_usage) {
            ChatSseUsageMode::InlineFinalChunk
        } else {
            ChatSseUsageMode::None
        };
        return Ok(build_chat_completion_sse(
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
            Some,
        ));
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    svc.tx
        .send(ActorCmd::Generate(GenerateRequest {
            prompt_ids,
            params,
            adapter,
            cartridge: req.cartridge,
            seed,
            ready_tx: None,
            stream_tx: None,
            reply: Some(reply_tx),
        }))
        .await
        .map_err(|_| actor_err("Causal LM worker exited"))?;

    let raw_output = reply_rx
        .await
        .map_err(|_| actor_err("Causal LM worker dropped reply"))?
        .map_err(|e| bad_req("generation_failed", e))?;
    let text = svc
        .decode_tokens(&raw_output.completion_ids)
        .map_err(|e| bad_req("generation_failed", e))?;
    let output = ChatCompletionOutput {
        text,
        reasoning: String::new(),
        tool_calls: Vec::new(),
        finish_reason: raw_output.finish_reason,
        matched_stop: None,
        usage: ChatUsage {
            prompt_tokens: raw_output.prompt_tokens,
            completion_tokens: raw_output.completion_ids.len(),
            cached_tokens: 0,
        },
    };
    Ok(json_ok(build_chat_completion_json(
        &completion_id,
        created,
        &resp_model,
        &output,
        false,
        false,
    )))
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use crate::chat_runtime::openai::OpenAiStreamOptions;

    #[test]
    fn test_should_reject_path_traversal_and_escape_outside_allowed_root() {
        let tmp = tempfile::tempdir().expect("tmp");
        let allowed = tmp.path().join("allowed");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&allowed).expect("allowed");
        std::fs::create_dir_all(&outside).expect("outside");

        let traversal = validate_artifact_path("../etc", Some(&allowed));
        assert_eq!(traversal.unwrap_err().status(), StatusCode::BAD_REQUEST);

        let escaped = validate_artifact_path(outside.to_str().expect("utf8"), Some(&allowed));
        assert_eq!(escaped.unwrap_err().status(), StatusCode::FORBIDDEN);

        let ok = validate_artifact_path(allowed.to_str().expect("utf8"), Some(&allowed));
        assert!(ok.is_ok());
    }

    #[test]
    fn test_should_deserialize_openai_stream_options_and_optional_fields() {
        let payload = json!({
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
        assert!(req.openai.stream);
        assert_eq!(
            req.openai.stream_options,
            Some(OpenAiStreamOptions {
                include_usage: true
            })
        );
    }
}
