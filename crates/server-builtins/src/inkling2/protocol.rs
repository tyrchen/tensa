//! OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) protocol adapters for
//! Inkling-2 (`clade:PLAN-121` Phase 3.4, `clade:DES-525`).
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{Arc, atomic::AtomicBool},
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
    ChatMessage, ChatRole, FinishReason, GenerationOptions, MAX_CHAT_MESSAGES, MAX_STOP_BYTES,
    MAX_STOP_SEQUENCES, MAX_TOOLS, ReasoningEffort, SessionId, StreamDelta, ToolCallRecord,
    ToolDefinition, is_valid_tool_name,
};
use tensa_server::routes::parse_keep_alive_header;
use tokio::sync::mpsc;
use uuid::Uuid;

pub use super::protocol_anthropic::{
    AnthropicMessagesRequest, handle_anthropic_count_tokens, handle_anthropic_messages,
};
use super::{
    Inkling2ApiError, Inkling2AppState, Inkling2ChatInput, Inkling2CompletionInput,
    Inkling2RequestGuard, Inkling2StreamEvent,
};

const MAX_COMPLETION_PROMPT_BYTES: usize = 2 * 1024 * 1024;
pub(super) const DEFAULT_CHAT_MAX_TOKENS: usize = 2048;
const DEFAULT_COMPLETION_MAX_TOKENS: usize = 512;

fn unix_timestamp() -> u64 {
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

fn parse_reasoning_effort(raw: Option<&str>) -> Result<ReasoningEffort, Inkling2ApiError> {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None => Ok(ReasoningEffort::Medium),
        Some("none" | "off" | "disabled") => Ok(ReasoningEffort::None),
        Some("low") => Ok(ReasoningEffort::Low),
        Some("medium") => Ok(ReasoningEffort::Medium),
        Some("high") => Ok(ReasoningEffort::High),
        Some(other) => Err(Inkling2ApiError::bad_request(format!(
            "invalid reasoning_effort `{other}` (expected none, low, medium, or high)"
        ))),
    }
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
    /// Reasoning effort (`none`, `low`, `medium`, `high`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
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
        let mut msg = ChatMessage::text(role, extract_text_content(&m.content));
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
    let effort = parse_reasoning_effort(req.reasoning_effort.as_deref())?;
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
    let mut guard = Inkling2RequestGuard::new(Arc::clone(&state.metrics), Arc::clone(&cancel));

    if req.stream {
        match state.executor.generate_chat_stream(input, cancel).await {
            Ok(rx) => {
                let resp_id = new_id("chatcmpl");
                let created = unix_timestamp();
                return Ok(build_openai_chat_sse(
                    rx, resp_id, model_name, created, guard,
                ));
            }
            Err(err) => {
                guard.mark_failed();
                return Err(err);
            }
        }
    }

    let res = match state.executor.generate_chat(input, cancel).await {
        Ok(res) => res,
        Err(err) => {
            guard.mark_failed();
            return Err(err);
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
        }
    }))
    .into_response())
}

fn build_openai_chat_sse(
    rx: mpsc::Receiver<Inkling2StreamEvent>,
    resp_id: String,
    model_name: String,
    created: u64,
    guard: Inkling2RequestGuard,
) -> Response {
    struct State {
        rx: mpsc::Receiver<Inkling2StreamEvent>,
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
        match st.rx.recv().await {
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
    let mut guard = Inkling2RequestGuard::new(Arc::clone(&state.metrics), Arc::clone(&cancel));
    if req.stream {
        match state
            .executor
            .generate_completion_stream(input, cancel)
            .await
        {
            Ok(rx) => {
                return Ok(build_openai_completion_sse(
                    rx,
                    new_id("cmpl"),
                    model_name,
                    unix_timestamp(),
                    guard,
                ));
            }
            Err(err) => {
                guard.mark_failed();
                return Err(err);
            }
        }
    }
    let res = match state.executor.generate_completion(input, cancel).await {
        Ok(res) => res,
        Err(err) => {
            guard.mark_failed();
            return Err(err);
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
        }
    }))
    .into_response())
}

fn build_openai_completion_sse(
    rx: mpsc::Receiver<Inkling2StreamEvent>,
    resp_id: String,
    model_name: String,
    created: u64,
    guard: Inkling2RequestGuard,
) -> Response {
    struct State {
        rx: mpsc::Receiver<Inkling2StreamEvent>,
        resp_id: String,
        model_name: String,
        created: u64,
        guard: Inkling2RequestGuard,
        pending: VecDeque<Event>,
        done: bool,
    }

    let st = State {
        rx,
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
        match st.rx.recv().await {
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

/// OpenAI `/v1/responses` request subset.
#[derive(Debug, Deserialize)]
pub struct OpenAiResponsesRequest {
    /// Target model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// String or message array input.
    pub input: Value,
    /// Optional system instructions.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Max output tokens.
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    /// Temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-P.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Stream flag.
    #[serde(default)]
    pub stream: bool,
}

/// Handles `POST /v1/responses` for Inkling-2.
pub async fn handle_responses(
    state: Inkling2AppState,
    headers: HeaderMap,
    req: OpenAiResponsesRequest,
) -> Result<Response, Inkling2ApiError> {
    let keep_alive = keep_alive_from_headers(&headers);
    let session_id = session_from_headers(&headers);
    let mut messages = Vec::new();
    if let Some(ref sys) = req.instructions
        && !sys.is_empty()
    {
        messages.push(ChatMessage::text(ChatRole::System, sys.clone()));
    }
    messages.push(ChatMessage::text(
        ChatRole::User,
        extract_text_content(&req.input),
    ));
    let options = build_options(
        req.max_output_tokens,
        DEFAULT_CHAT_MAX_TOKENS,
        req.temperature,
        req.top_p,
        None,
        ReasoningEffort::Medium,
        None,
        Vec::new(),
    )?;
    let model_name = state.resolve_model_id(req.model.as_deref())?;
    let input = Inkling2ChatInput {
        session_id,
        messages,
        tools: Vec::new(),
        options,
        keep_alive,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard = Inkling2RequestGuard::new(Arc::clone(&state.metrics), Arc::clone(&cancel));
    if req.stream {
        match state.executor.generate_chat_stream(input, cancel).await {
            Ok(rx) => {
                return Ok(build_openai_responses_sse(
                    rx,
                    new_id("resp"),
                    model_name,
                    unix_timestamp(),
                    guard,
                ));
            }
            Err(err) => {
                guard.mark_failed();
                return Err(err);
            }
        }
    }
    let res = match state.executor.generate_chat(input, cancel).await {
        Ok(res) => res,
        Err(err) => {
            guard.mark_failed();
            return Err(err);
        }
    };
    guard.mark_completed();
    let mut output = Vec::new();
    if !res.text.is_empty() || res.tool_calls.is_empty() {
        output.push(json!({
            "id": new_id("msg"),
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": res.text }],
        }));
    }
    for tc in &res.tool_calls {
        output.push(json!({
            "id": tc.id,
            "call_id": tc.id,
            "type": "function_call",
            "name": tc.name,
            "arguments": tc.arguments,
        }));
    }
    Ok(Json(json!({
        "id": new_id("resp"),
        "object": "response",
        "created_at": unix_timestamp(),
        "status": "completed",
        "model": model_name,
        "output": output,
        "output_text": res.text,
        "usage": {
            "input_tokens": res.prompt_tokens,
            "output_tokens": res.completion_tokens,
            "total_tokens": res.prompt_tokens + res.completion_tokens,
        }
    }))
    .into_response())
}

fn build_openai_responses_sse(
    rx: mpsc::Receiver<Inkling2StreamEvent>,
    resp_id: String,
    model_name: String,
    created: u64,
    guard: Inkling2RequestGuard,
) -> Response {
    struct State {
        rx: mpsc::Receiver<Inkling2StreamEvent>,
        resp_id: String,
        model_name: String,
        created: u64,
        guard: Inkling2RequestGuard,
        started: bool,
        pending: VecDeque<Event>,
        done: bool,
    }

    let st = State {
        rx,
        resp_id,
        model_name,
        created,
        guard,
        started: false,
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
        if !st.started {
            st.started = true;
            let payload = json!({
                "type": "response.created",
                "response": {
                    "id": st.resp_id,
                    "object": "response",
                    "created_at": st.created,
                    "status": "in_progress",
                    "model": st.model_name,
                    "output": [],
                }
            });
            return Some((
                Ok(Event::default()
                    .event("response.created")
                    .data(payload.to_string())),
                st,
            ));
        }
        match st.rx.recv().await {
            Some(Inkling2StreamEvent::Delta(StreamDelta::Thinking(t))) => {
                let payload = json!({
                    "type": "response.reasoning_summary_text.delta",
                    "delta": t,
                });
                Some((
                    Ok(Event::default()
                        .event("response.reasoning_summary_text.delta")
                        .data(payload.to_string())),
                    st,
                ))
            }
            Some(Inkling2StreamEvent::Delta(StreamDelta::Text(t))) => {
                let payload = json!({
                    "type": "response.output_text.delta",
                    "delta": t,
                });
                Some((
                    Ok(Event::default()
                        .event("response.output_text.delta")
                        .data(payload.to_string())),
                    st,
                ))
            }
            Some(Inkling2StreamEvent::Delta(StreamDelta::ToolCall(tc))) => {
                let payload = json!({
                    "type": "response.output_item.done",
                    "item": {
                        "id": tc.id,
                        "call_id": tc.id,
                        "type": "function_call",
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                });
                Some((
                    Ok(Event::default()
                        .event("response.output_item.done")
                        .data(payload.to_string())),
                    st,
                ))
            }
            Some(Inkling2StreamEvent::Delta(_)) => Some((Ok(Event::default().comment("skip")), st)),
            Some(Inkling2StreamEvent::Done(res)) => {
                st.guard.mark_completed();
                st.done = true;
                let mut output = Vec::new();
                if !res.text.is_empty() || res.tool_calls.is_empty() {
                    output.push(json!({
                        "id": new_id("msg"),
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": res.text }],
                    }));
                }
                for tc in &res.tool_calls {
                    output.push(json!({
                        "id": tc.id,
                        "call_id": tc.id,
                        "type": "function_call",
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }));
                }
                let payload = json!({
                    "type": "response.completed",
                    "response": {
                        "id": st.resp_id,
                        "object": "response",
                        "created_at": st.created,
                        "status": "completed",
                        "model": st.model_name,
                        "output": output,
                        "output_text": res.text,
                        "usage": {
                            "input_tokens": res.prompt_tokens,
                            "output_tokens": res.completion_tokens,
                            "total_tokens": res.prompt_tokens + res.completion_tokens,
                        }
                    }
                });
                Some((
                    Ok(Event::default()
                        .event("response.completed")
                        .data(payload.to_string())),
                    st,
                ))
            }
            Some(Inkling2StreamEvent::Error(err)) => {
                st.guard.mark_failed();
                st.done = true;
                let payload = json!({
                    "type": "error",
                    "error": { "type": err.kind, "message": err.message },
                });
                Some((
                    Ok(Event::default().event("error").data(payload.to_string())),
                    st,
                ))
            }
            None => {
                st.guard.mark_failed();
                None
            }
        }
    });
    Sse::new(s)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}
