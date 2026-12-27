//! OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) protocol adapters for
//! Inkling-2 (`clade:PLAN-121` Phase 3.4, `clade:DES-525`).
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    http::HeaderMap,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_inkling2::{
    ChatMessage, ChatRole, FinishReason, GenerationOptions, MAX_CHAT_MESSAGES, MAX_IMAGES,
    MAX_STOP_BYTES, MAX_STOP_SEQUENCES, MAX_TOOLS, ReasoningEffort, SessionId, StreamDelta,
    ToolCallRecord, ToolDefinition, is_valid_tool_name, validate_inline_image_uri,
};
use tensa_server::routes::parse_keep_alive_header;
use tokio::sync::{mpsc, watch};
use uuid::Uuid;

use super::{
    Inkling2ApiError, Inkling2AppState, Inkling2ChatInput, Inkling2CompletionInput,
    Inkling2RequestGuard, Inkling2StreamEvent,
};
pub use super::{
    protocol_anthropic::{
        AnthropicMessagesRequest, handle_anthropic_count_tokens, handle_anthropic_messages,
    },
    protocol_responses::{OpenAiResponsesRequest, handle_responses},
};

const MAX_COMPLETION_PROMPT_BYTES: usize = 2 * 1024 * 1024;
pub(super) const MAX_CONTENT_PARTS: usize = 128;
pub(super) const DEFAULT_CHAT_MAX_TOKENS: usize = 2048;
const DEFAULT_COMPLETION_MAX_TOKENS: usize = 512;

pub(super) fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(super) fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

pub(super) fn session_from_headers(headers: &HeaderMap) -> SessionId {
    headers
        .get("x-tensa-session-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| Uuid::parse_str(s.trim()).ok())
        .map_or_else(SessionId::new, SessionId)
}

pub(super) fn keep_alive_from_headers(headers: &HeaderMap) -> Option<Duration> {
    parse_keep_alive_header(headers)
}

/// Stop-sequence parameter accepting either a single string or a list of strings.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopSpec {
    /// Single stop string.
    Single(String),
    /// Multiple stop strings.
    Multiple(Vec<String>),
}

pub(super) fn parse_stop_spec(spec: Option<StopSpec>) -> Result<Vec<String>, Inkling2ApiError> {
    let stops = match spec {
        None => Vec::new(),
        Some(StopSpec::Single(s)) => vec![s],
        Some(StopSpec::Multiple(v)) => v,
    };
    if stops.len() > MAX_STOP_SEQUENCES {
        return Err(Inkling2ApiError::bad_request(format!(
            "at most {MAX_STOP_SEQUENCES} stop sequences are accepted"
        )));
    }
    for s in &stops {
        if s.is_empty() || s.len() > MAX_STOP_BYTES {
            return Err(Inkling2ApiError::bad_request(format!(
                "each stop sequence must be 1..={MAX_STOP_BYTES} bytes"
            )));
        }
    }
    Ok(stops)
}

pub(super) fn parse_reasoning_effort(
    raw: Option<&str>,
    enable_thinking: Option<bool>,
) -> Result<ReasoningEffort, Inkling2ApiError> {
    if enable_thinking == Some(false) {
        return Ok(ReasoningEffort::None);
    }
    let parsed = match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("auto" | "medium") => ReasoningEffort::Medium,
        Some("none" | "off" | "disabled") => ReasoningEffort::None,
        Some("low") => ReasoningEffort::Low,
        Some("high" | "xhigh" | "on" | "enabled") => ReasoningEffort::High,
        Some(other) => {
            return Err(Inkling2ApiError::bad_request(format!(
                "invalid reasoning_effort `{other}` (expected auto, off, none, low, medium, high, \
                 or xhigh)"
            )));
        }
    };
    if enable_thinking == Some(true) && parsed == ReasoningEffort::None {
        return Ok(ReasoningEffort::Medium);
    }
    Ok(parsed)
}

pub(super) fn validate_and_count_image(
    raw: &str,
    image_count: &mut usize,
) -> Result<String, Inkling2ApiError> {
    validate_inline_image_uri(raw).map_err(|e| Inkling2ApiError::bad_request(e.to_string()))?;
    *image_count = image_count.saturating_add(1);
    if *image_count > MAX_IMAGES {
        return Err(Inkling2ApiError::bad_request(format!(
            "at most {MAX_IMAGES} images are accepted per request"
        )));
    }
    Ok(raw.trim().to_owned())
}

fn openai_finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::LoopDetected => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
        _ => "stop",
    }
}

pub(super) fn extract_text_content(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
            out
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

pub(super) fn extract_content_and_images(
    val: &Value,
    image_count: &mut usize,
) -> Result<(String, Vec<String>), Inkling2ApiError> {
    let Some(parts) = val.as_array() else {
        return Ok((extract_text_content(val), Vec::new()));
    };
    if parts.len() > MAX_CONTENT_PARTS {
        return Err(Inkling2ApiError::bad_request(format!(
            "at most {MAX_CONTENT_PARTS} content parts are accepted per message"
        )));
    }
    let mut text = String::new();
    let mut images = Vec::new();
    for p in parts {
        let kind = p.get("type").and_then(Value::as_str).unwrap_or("text");
        match kind {
            "text" | "input_text" | "output_text" => {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    text.push_str(t);
                }
            }
            "image_url" | "input_image" => {
                let raw_url = p
                    .get("image_url")
                    .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                    .or_else(|| p.get("url").and_then(Value::as_str))
                    .ok_or_else(|| {
                        Inkling2ApiError::bad_request(format!(
                            "`{kind}` content part missing `image_url`"
                        ))
                    })?;
                images.push(validate_and_count_image(raw_url, image_count)?);
            }
            _ => {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    text.push_str(t);
                }
            }
        }
    }
    Ok((text, images))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_options(
    max_tokens: Option<usize>,
    default_max: usize,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    reasoning_effort: ReasoningEffort,
    thinking_budget: Option<usize>,
    stop_sequences: Vec<String>,
) -> Result<GenerationOptions, Inkling2ApiError> {
    let mut opts = GenerationOptions::default();
    opts.max_tokens = max_tokens.unwrap_or(default_max);
    opts.temperature = temperature.unwrap_or(0.7);
    opts.top_p = top_p.unwrap_or(0.95);
    opts.top_k = top_k.unwrap_or(64);
    opts.reasoning_effort = reasoning_effort;
    opts.thinking_budget = thinking_budget;
    opts.stop_sequences = stop_sequences;
    opts.validate()
        .map_err(|e| Inkling2ApiError::bad_request(e.to_string()))?;
    Ok(opts)
}

fn openai_tool_calls_json(calls: &[ToolCallRecord]) -> Vec<Value> {
    calls
        .iter()
        .map(|tc| {
            json!({
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": tc.arguments,
                }
            })
        })
        .collect()
}

// ============================================================================
// 1. OpenAI POST /v1/chat/completions
// ============================================================================

/// OpenAI chat completion request subset supported by Inkling-2.
#[derive(Debug, Deserialize)]
pub struct OpenAiChatRequest {
    /// Target model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// Conversation messages.
    pub messages: Vec<OpenAiMessage>,
    /// Tool schemas.
    #[serde(default)]
    pub tools: Vec<OpenAiTool>,
    /// Number of choices (only `1` is supported).
    #[serde(default)]
    pub n: Option<usize>,
    /// Max completion tokens (`max_completion_tokens` takes precedence when provided).
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// OpenAI v2 alias for `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-P nucleus cutoff.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-K cutoff.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Reasoning effort (`auto`, `off`, `none`, `low`, `medium`, `high`, `xhigh`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Optional explicit boolean thinking toggle (compatible with Studio / Gemma 4 / Qwen 4).
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Optional explicit thinking token budget override.
    #[serde(default)]
    pub thinking_budget: Option<usize>,
    /// Stop string(s).
    #[serde(default)]
    pub stop: Option<StopSpec>,
    /// Whether to stream SSE chunks.
    #[serde(default)]
    pub stream: bool,
}

/// One OpenAI chat message.
#[derive(Debug, Deserialize)]
pub struct OpenAiMessage {
    /// Role (`system`, `developer`, `user`, `assistant`, `tool`).
    pub role: String,
    /// String or array content.
    #[serde(default)]
    pub content: Value,
    /// Optional prior reasoning text.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// Optional assistant tool calls.
    #[serde(default)]
    pub tool_calls: Vec<OpenAiInboundToolCall>,
    /// Optional tool call ID for `role = "tool"`.
    #[serde(default)]
    pub tool_call_id: Option<String>,
    /// Optional tool name for `role = "tool"`.
    #[serde(default)]
    pub name: Option<String>,
}

/// Inbound assistant tool call.
#[derive(Debug, Deserialize)]
pub struct OpenAiInboundToolCall {
    /// Optional call ID.
    #[serde(default)]
    pub id: Option<String>,
    /// Function descriptor.
    pub function: OpenAiInboundFunction,
}

/// Function name & JSON arguments.
#[derive(Debug, Deserialize)]
pub struct OpenAiInboundFunction {
    /// Function name.
    pub name: String,
    /// JSON arguments string.
    #[serde(default)]
    pub arguments: String,
}

/// OpenAI tool definition envelope.
#[derive(Debug, Deserialize)]
pub struct OpenAiTool {
    /// Function schema.
    pub function: OpenAiToolFunction,
}

/// OpenAI tool function schema.
#[derive(Debug, Deserialize)]
pub struct OpenAiToolFunction {
    /// Tool name.
    pub name: String,
    /// Optional description.
    #[serde(default)]
    pub description: String,
    /// JSON Schema parameters.
    #[serde(default)]
    pub parameters: Value,
}

fn convert_openai_messages(raw: &[OpenAiMessage]) -> Result<Vec<ChatMessage>, Inkling2ApiError> {
    if raw.is_empty() || raw.len() > MAX_CHAT_MESSAGES {
        return Err(Inkling2ApiError::bad_request(format!(
            "messages count {} must be in 1..={MAX_CHAT_MESSAGES}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut image_count = 0usize;
    for m in raw {
        let role = match m.role.as_str() {
            "system" | "developer" => ChatRole::System,
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            "tool" => ChatRole::Tool,
            other => {
                return Err(Inkling2ApiError::bad_request(format!(
                    "unsupported message role `{other}`"
                )));
            }
        };
        if role == ChatRole::Tool
            && let Some(ref name) = m.name
            && !is_valid_tool_name(name)
        {
            return Err(Inkling2ApiError::bad_request(format!(
                "invalid tool message name {name:?}"
            )));
        }
        let (text, images) = extract_content_and_images(&m.content, &mut image_count)?;
        if !images.is_empty() && role != ChatRole::User {
            return Err(Inkling2ApiError::bad_request(
                "image content parts are only supported on `user` messages",
            ));
        }
        let mut msg = ChatMessage::with_images(role, text, images);
        msg.thinking = m.reasoning_content.clone();
        msg.tool_call_id = m.tool_call_id.clone();
        for tc in &m.tool_calls {
            if !is_valid_tool_name(&tc.function.name) {
                return Err(Inkling2ApiError::bad_request(format!(
                    "invalid assistant tool call name {:?}",
                    tc.function.name
                )));
            }
            let mut rec =
                ToolCallRecord::new(tc.function.name.clone(), tc.function.arguments.clone());
            if let Some(ref id) = tc.id {
                rec.id = id.clone();
            }
            msg.tool_calls.push(rec);
        }
        out.push(msg);
    }
    Ok(out)
}

fn convert_openai_tools(raw: &[OpenAiTool]) -> Result<Vec<ToolDefinition>, Inkling2ApiError> {
    if raw.len() > MAX_TOOLS {
        return Err(Inkling2ApiError::bad_request(format!(
            "at most {MAX_TOOLS} tools supported"
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    for t in raw {
        if !is_valid_tool_name(&t.function.name) {
            return Err(Inkling2ApiError::bad_request(format!(
                "invalid tool name {:?}",
                t.function.name
            )));
        }
        let mut def = serde_json::from_value::<ToolDefinition>(json!({
            "name": t.function.name,
            "description": t.function.description,
            "parameters": t.function.parameters,
        }))
        .map_err(|e| Inkling2ApiError::bad_request(e.to_string()))?;
        def.name = t.function.name.clone();
        out.push(def);
    }
    Ok(out)
}

/// Handles `POST /v1/chat/completions` for Inkling-2 (streaming SSE or JSON).
pub async fn handle_chat_completions(
    state: Inkling2AppState,
    headers: HeaderMap,
    req: OpenAiChatRequest,
) -> Result<Response, Inkling2ApiError> {
    if let Some(n) = req.n
        && n != 1
    {
        return Err(Inkling2ApiError::bad_request(
            "Inkling-2 supports only n = 1",
        ));
    }
    let keep_alive = keep_alive_from_headers(&headers);
    let session_id = session_from_headers(&headers);
    let effort = parse_reasoning_effort(req.reasoning_effort.as_deref(), req.enable_thinking)?;
    let stops = parse_stop_spec(req.stop)?;
    let messages = convert_openai_messages(&req.messages)?;
    let tools = convert_openai_tools(&req.tools)?;
    let options = build_options(
        req.max_completion_tokens.or(req.max_tokens),
        DEFAULT_CHAT_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        effort,
        req.thinking_budget,
        stops,
    )?;
    let model_name = state.resolve_model_id(req.model.as_deref())?;
    let input = Inkling2ChatInput {
        session_id,
        messages,
        tools,
        options,
        keep_alive,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let mut shutdown_rx = state.shutdown.subscribe();
    let mut guard = Inkling2RequestGuard::new(Arc::clone(&state.metrics), Arc::clone(&cancel));

    if req.stream {
        let rx = tokio::select! {
            biased;
            () = tensa_server::wait_shutdown_rx(&mut shutdown_rx) => {
                cancel.store(true, Ordering::Release);
                return Err(Inkling2ApiError::service_unavailable("server shutting down", 1));
            }
            res = state.executor.generate_chat_stream(input, Arc::clone(&cancel)) => match res {
                Ok(rx) => rx,
                Err(err) => {
                    guard.mark_failed();
                    return Err(err);
                }
            }
        };
        let resp_id = new_id("chatcmpl");
        let created = unix_timestamp();
        return Ok(build_openai_chat_sse(
            rx,
            shutdown_rx,
            resp_id,
            model_name,
            created,
            guard,
        ));
    }

    let res = tokio::select! {
        biased;
        () = tensa_server::wait_shutdown_rx(&mut shutdown_rx) => {
            cancel.store(true, Ordering::Release);
            return Err(Inkling2ApiError::service_unavailable("server shutting down", 1));
        }
        res = state.executor.generate_chat(input, Arc::clone(&cancel)) => match res {
            Ok(res) => res,
            Err(err) => {
                guard.mark_failed();
                return Err(err);
            }
        }
    };
    guard.mark_completed();
    let mut message = json!({
        "role": "assistant",
        "content": res.text,
    });
    if !res.thinking.is_empty()
        && let Some(obj) = message.as_object_mut()
    {
        obj.insert("reasoning_content".into(), Value::String(res.thinking));
    }
    if !res.tool_calls.is_empty()
        && let Some(obj) = message.as_object_mut()
    {
        obj.insert(
            "tool_calls".into(),
            Value::Array(openai_tool_calls_json(&res.tool_calls)),
        );
    }
    Ok(Json(json!({
        "id": new_id("chatcmpl"),
        "object": "chat.completion",
        "created": unix_timestamp(),
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": openai_finish_reason(res.finish_reason),
        }],
        "usage": {
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.prompt_tokens + res.completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": res.cached_prefix_tokens,
            },
        }
    }))
    .into_response())
}

fn build_openai_chat_sse(
    rx: mpsc::Receiver<Inkling2StreamEvent>,
    shutdown_rx: watch::Receiver<bool>,
    resp_id: String,
    model_name: String,
    created: u64,
    guard: Inkling2RequestGuard,
) -> Response {
    struct State {
        rx: mpsc::Receiver<Inkling2StreamEvent>,
        shutdown_rx: watch::Receiver<bool>,
        resp_id: String,
        model_name: String,
        created: u64,
        guard: Inkling2RequestGuard,
        sent_role: bool,
        tool_idx: usize,
        pending: VecDeque<Event>,
        done: bool,
    }

    let st = State {
        rx,
        shutdown_rx,
        resp_id,
        model_name,
        created,
        guard,
        sent_role: false,
        tool_idx: 0,
        pending: VecDeque::new(),
        done: false,
    };

    let s = stream::unfold(st, |mut st| async move {
        if let Some(ev) = st.pending.pop_front() {
            return Some((Ok::<Event, Infallible>(ev), st));
        }
        if st.done {
            return None;
        }
        if !st.sent_role {
            st.sent_role = true;
            let chunk = json!({
                "id": st.resp_id,
                "object": "chat.completion.chunk",
                "created": st.created,
                "model": st.model_name,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant" },
                    "finish_reason": Value::Null,
                }],
            });
            return Some((Ok(Event::default().data(chunk.to_string())), st));
        }
        let next_ev = tokio::select! {
            biased;
            () = tensa_server::wait_shutdown_rx(&mut st.shutdown_rx) => {
                return None;
            }
            ev = st.rx.recv() => ev,
        };
        match next_ev {
            Some(Inkling2StreamEvent::Delta(delta)) => {
                let delta_json = match delta {
                    StreamDelta::Thinking(t) => json!({ "reasoning_content": t }),
                    StreamDelta::Text(t) => json!({ "content": t }),
                    StreamDelta::ToolCall(tc) => {
                        let idx = st.tool_idx;
                        st.tool_idx += 1;
                        json!({
                            "tool_calls": [{
                                "index": idx,
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                }
                            }]
                        })
                    }
                    _ => json!({}),
                };
                let chunk = json!({
                    "id": st.resp_id,
                    "object": "chat.completion.chunk",
                    "created": st.created,
                    "model": st.model_name,
                    "choices": [{
                        "index": 0,
                        "delta": delta_json,
                        "finish_reason": Value::Null,
                    }],
                });
                Some((Ok(Event::default().data(chunk.to_string())), st))
            }
            Some(Inkling2StreamEvent::Done(res)) => {
                st.guard.mark_completed();
                st.done = true;
                let final_chunk = json!({
                    "id": st.resp_id,
                    "object": "chat.completion.chunk",
                    "created": st.created,
                    "model": st.model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": openai_finish_reason(res.finish_reason),
                    }],
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": res.cached_prefix_tokens,
                        },
                    }
                });
                st.pending.push_back(Event::default().data("[DONE]"));
                Some((Ok(Event::default().data(final_chunk.to_string())), st))
            }
            Some(Inkling2StreamEvent::Error(err)) => {
                st.guard.mark_failed();
                st.done = true;
                let payload = json!({ "error": { "type": err.kind, "message": err.message } });
                st.pending.push_back(Event::default().data("[DONE]"));
                Some((Ok(Event::default().data(payload.to_string())), st))
            }
            None => {
                st.guard.mark_failed();
                st.done = true;
                Some((Ok(Event::default().data("[DONE]")), st))
            }
        }
    });
    Sse::new(s)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

// ============================================================================
// 2. OpenAI POST /v1/completions & POST /v1/responses
// ============================================================================

/// OpenAI legacy text completion request.
#[derive(Debug, Deserialize)]
pub struct OpenAiCompletionRequest {
    /// Target model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// Raw text prompt.
    pub prompt: String,
    /// Max tokens.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-P.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-K.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Stop string(s).
    #[serde(default)]
    pub stop: Option<StopSpec>,
    /// Stream SSE flag.
    #[serde(default)]
    pub stream: bool,
}

/// Handles `POST /v1/completions` for Inkling-2.
pub async fn handle_completions(
    state: Inkling2AppState,
    headers: HeaderMap,
    req: OpenAiCompletionRequest,
) -> Result<Response, Inkling2ApiError> {
    if req.prompt.is_empty() || req.prompt.len() > MAX_COMPLETION_PROMPT_BYTES {
        return Err(Inkling2ApiError::bad_request(
            "prompt must be non-empty and within 2 MiB",
        ));
    }
    let keep_alive = keep_alive_from_headers(&headers);
    let session_id = session_from_headers(&headers);
    let stops = parse_stop_spec(req.stop)?;
    let options = build_options(
        req.max_tokens,
        DEFAULT_COMPLETION_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        ReasoningEffort::None,
        Some(0),
        stops,
    )?;
    let model_name = state.resolve_model_id(req.model.as_deref())?;
    let input = Inkling2CompletionInput {
        session_id,
        prompt: req.prompt,
        options,
        keep_alive,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let mut shutdown_rx = state.shutdown.subscribe();
    let mut guard = Inkling2RequestGuard::new(Arc::clone(&state.metrics), Arc::clone(&cancel));
    if req.stream {
        let rx = tokio::select! {
            biased;
            () = tensa_server::wait_shutdown_rx(&mut shutdown_rx) => {
                cancel.store(true, Ordering::Release);
                return Err(Inkling2ApiError::service_unavailable("server shutting down", 1));
            }
            res = state.executor.generate_completion_stream(input, Arc::clone(&cancel)) => match res {
                Ok(rx) => rx,
                Err(err) => {
                    guard.mark_failed();
                    return Err(err);
                }
            }
        };
        return Ok(build_openai_completion_sse(
            rx,
            shutdown_rx,
            new_id("cmpl"),
            model_name,
            unix_timestamp(),
            guard,
        ));
    }
    let res = tokio::select! {
        biased;
        () = tensa_server::wait_shutdown_rx(&mut shutdown_rx) => {
            cancel.store(true, Ordering::Release);
            return Err(Inkling2ApiError::service_unavailable("server shutting down", 1));
        }
        res = state.executor.generate_completion(input, Arc::clone(&cancel)) => match res {
            Ok(res) => res,
            Err(err) => {
                guard.mark_failed();
                return Err(err);
            }
        }
    };
    guard.mark_completed();
    Ok(Json(json!({
        "id": new_id("cmpl"),
        "object": "text_completion",
        "created": unix_timestamp(),
        "model": model_name,
        "choices": [{
            "index": 0,
            "text": res.text,
            "finish_reason": openai_finish_reason(res.finish_reason),
        }],
        "usage": {
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.prompt_tokens + res.completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": res.cached_prefix_tokens,
            },
        }
    }))
    .into_response())
}

fn build_openai_completion_sse(
    rx: mpsc::Receiver<Inkling2StreamEvent>,
    shutdown_rx: watch::Receiver<bool>,
    resp_id: String,
    model_name: String,
    created: u64,
    guard: Inkling2RequestGuard,
) -> Response {
    struct State {
        rx: mpsc::Receiver<Inkling2StreamEvent>,
        shutdown_rx: watch::Receiver<bool>,
        resp_id: String,
        model_name: String,
        created: u64,
        guard: Inkling2RequestGuard,
        pending: VecDeque<Event>,
        done: bool,
    }

    let st = State {
        rx,
        shutdown_rx,
        resp_id,
        model_name,
        created,
        guard,
        pending: VecDeque::new(),
        done: false,
    };

    let s = stream::unfold(st, |mut st| async move {
        if let Some(ev) = st.pending.pop_front() {
            return Some((Ok::<Event, Infallible>(ev), st));
        }
        if st.done {
            return None;
        }
        let next_ev = tokio::select! {
            biased;
            () = tensa_server::wait_shutdown_rx(&mut st.shutdown_rx) => {
                return None;
            }
            ev = st.rx.recv() => ev,
        };
        match next_ev {
            Some(Inkling2StreamEvent::Delta(StreamDelta::Text(text))) => {
                let chunk = json!({
                    "id": st.resp_id,
                    "object": "text_completion",
                    "created": st.created,
                    "model": st.model_name,
                    "choices": [{ "index": 0, "text": text, "finish_reason": Value::Null }],
                });
                Some((Ok(Event::default().data(chunk.to_string())), st))
            }
            Some(Inkling2StreamEvent::Delta(_)) => Some((Ok(Event::default().comment("skip")), st)),
            Some(Inkling2StreamEvent::Done(res)) => {
                st.guard.mark_completed();
                st.done = true;
                let final_chunk = json!({
                    "id": st.resp_id,
                    "object": "text_completion",
                    "created": st.created,
                    "model": st.model_name,
                    "choices": [{
                        "index": 0,
                        "text": "",
                        "finish_reason": openai_finish_reason(res.finish_reason),
                    }],
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": res.cached_prefix_tokens,
                        },
                    }
                });
                st.pending.push_back(Event::default().data("[DONE]"));
                Some((Ok(Event::default().data(final_chunk.to_string())), st))
            }
            Some(Inkling2StreamEvent::Error(err)) => {
                st.guard.mark_failed();
                st.done = true;
                let payload = json!({ "error": { "type": err.kind, "message": err.message } });
                st.pending.push_back(Event::default().data("[DONE]"));
                Some((Ok(Event::default().data(payload.to_string())), st))
            }
            None => {
                st.guard.mark_failed();
                st.done = true;
                Some((Ok(Event::default().data("[DONE]")), st))
            }
        }
    });
    Sse::new(s)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}
