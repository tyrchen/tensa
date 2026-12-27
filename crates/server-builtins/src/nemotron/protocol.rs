//! OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic
//! (`/v1/messages`, `/v1/messages/count_tokens`) protocol handlers for `Nemotron-H`
//! (`clade:RFC-160`, `clade:PLAN-122` Phase 3).
#![forbid(unsafe_code)]

use std::{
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
use tensa_nemotron::{
    ChatMessage, ChatRole, FinishReason, GenerationOptions, NemotronSessionId, SamplingParams,
    StreamDelta, ToolCallRecord, ToolDefinition,
};
use tokio::sync::mpsc;
use uuid::Uuid;

use super::{
    NemotronApiError, NemotronAppState, NemotronChatInput, NemotronCompletionInput,
    NemotronMetrics, NemotronStreamEvent,
};

const MAX_TOKENS_LIMIT: usize = 65_536;

/// RAII cancellation & in-flight metrics guard dropped when an HTTP request or SSE stream closes.
struct StreamLifecycleGuard {
    cancel: Arc<AtomicBool>,
    metrics: Arc<NemotronMetrics>,
    completed: bool,
}

impl Drop for StreamLifecycleGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.cancel.store(true, Ordering::Relaxed);
            self.metrics.record_cancelled();
        }
        self.metrics.dec_in_flight();
    }
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn session_from_headers(headers: &HeaderMap) -> NemotronSessionId {
    headers
        .get("x-tensa-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .map_or_else(
            || NemotronSessionId::new(format!("req-{}", Uuid::new_v4())),
            NemotronSessionId::new,
        )
}

fn keep_alive_from_headers(headers: &HeaderMap) -> Option<Duration> {
    headers
        .get("x-tensa-keep-alive")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(Duration::from_secs)
}

fn openai_finish_reason(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Stop | FinishReason::StopSequence => "stop",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Length | FinishReason::RepetitionLoop => "length",
        FinishReason::Cancelled | _ => "stop",
    }
}

fn anthropic_stop_reason(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Stop => "end_turn",
        FinishReason::StopSequence => "stop_sequence",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Length | FinishReason::RepetitionLoop => "max_tokens",
        FinishReason::Cancelled | _ => "end_turn",
    }
}

fn parse_stop_field(stop: Option<Value>) -> Vec<String> {
    match stop {
        Some(Value::String(s)) if !s.is_empty() => vec![s],
        Some(Value::Array(arr)) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn extract_text_content(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(Value::as_str) == Some("text") {
                    p.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(""),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

// ============================================================================
// OpenAI /v1/chat/completions
// ============================================================================

/// OpenAI `/v1/chat/completions` request subset supported by Nemotron-H.
#[derive(Debug, Deserialize)]
pub struct OpenAiChatRequest {
    /// Requested model ID or alias.
    pub model: Option<String>,
    /// Conversation history.
    pub messages: Vec<Value>,
    /// Optional tool declarations.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Stream SSE chunks when `true`.
    #[serde(default)]
    pub stream: bool,
    /// Maximum generated tokens (`max_completion_tokens` takes precedence if set).
    pub max_tokens: Option<usize>,
    /// OpenAI reasoning-model alias for `max_tokens`.
    pub max_completion_tokens: Option<usize>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Nucleus sampling cutoff.
    pub top_p: Option<f32>,
    /// Optional Top-K cutoff.
    pub top_k: Option<usize>,
    /// Optional repetition penalty.
    pub repetition_penalty: Option<f32>,
    /// Optional deterministic seed.
    pub seed: Option<u64>,
    /// Stop string or array of stop strings.
    pub stop: Option<Value>,
    /// Explicit thinking toggle (OpenAI/vLLM `chat_template_kwargs.enable_thinking` or top-level).
    pub enable_thinking: Option<bool>,
    /// Reasoning effort (`"none"` disables thinking; `"low"|"medium"|"high"` enables it).
    pub reasoning_effort: Option<String>,
    /// Optional vLLM-compatible `chat_template_kwargs` object.
    pub chat_template_kwargs: Option<Value>,
}

fn parse_openai_messages(raw: &[Value]) -> Result<Vec<ChatMessage>, NemotronApiError> {
    if raw.is_empty() {
        return Err(NemotronApiError::bad_request("messages must not be empty"));
    }
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        let role_str = item
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| NemotronApiError::bad_request("message missing string `role`"))?;
        let role = match role_str {
            "system" | "developer" => ChatRole::System,
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            "tool" => ChatRole::Tool,
            other => {
                return Err(NemotronApiError::bad_request(format!(
                    "unsupported message role `{other}`"
                )));
            }
        };
        let content = item
            .get("content")
            .map(extract_text_content)
            .unwrap_or_default();
        let reasoning_content = item
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let tool_call_id = item
            .get("tool_call_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let mut tool_calls = Vec::new();
        if let Some(arr) = item.get("tool_calls").and_then(Value::as_array) {
            for tc in arr {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("call_0")
                    .to_owned();
                let fn_obj = tc.get("function").unwrap_or(tc);
                let name = fn_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let args = match fn_obj.get("arguments") {
                    Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                        .unwrap_or_else(|_| Value::String(s.clone())),
                    Some(v) => v.clone(),
                    None => json!({}),
                };
                if !name.is_empty() {
                    tool_calls.push(ToolCallRecord {
                        id,
                        name,
                        arguments: args,
                    });
                }
            }
        }
        out.push(ChatMessage {
            role,
            content,
            reasoning_content,
            tool_calls,
            tool_call_id,
        });
    }
    Ok(out)
}

fn parse_openai_tools(raw: &[Value]) -> Vec<ToolDefinition> {
    raw.iter()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name")?.as_str()?.to_owned();
            let description = f
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let parameters = f
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            Some(ToolDefinition {
                name,
                description,
                parameters,
            })
        })
        .collect()
}

fn resolve_enable_thinking(
    explicit: Option<bool>,
    effort: Option<&str>,
    kwargs: Option<&Value>,
) -> bool {
    if let Some(v) = explicit {
        return v;
    }
    if let Some(v) = kwargs
        .and_then(|k| k.get("enable_thinking"))
        .and_then(Value::as_bool)
    {
        return v;
    }
    if let Some(e) = effort {
        return !matches!(e.trim().to_ascii_lowercase().as_str(), "none" | "off" | "0");
    }
    true
}

/// Handles `POST /v1/chat/completions` for Nemotron-H.
///
/// # Errors
///
/// Returns [`NemotronApiError`] on invalid payloads, overload, or inference failure.
pub async fn handle_chat_completions(
    state: NemotronAppState,
    headers: HeaderMap,
    req: OpenAiChatRequest,
) -> Result<Response, NemotronApiError> {
    if *state.shutdown.subscribe().borrow() {
        return Err(NemotronApiError::service_unavailable(
            "server shutting down",
            1,
        ));
    }
    let messages = parse_openai_messages(&req.messages)?;
    let tools = parse_openai_tools(&req.tools);
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(4096)
        .min(MAX_TOKENS_LIMIT);
    let enable_thinking = resolve_enable_thinking(
        req.enable_thinking,
        req.reasoning_effort.as_deref(),
        req.chat_template_kwargs.as_ref(),
    );
    let mut sampling = SamplingParams::default();
    if let Some(t) = req.temperature {
        sampling.temperature = t;
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p;
    }
    if let Some(k) = req.top_k {
        sampling.top_k = k;
    }
    if let Some(rp) = req.repetition_penalty {
        sampling.repetition_penalty = rp;
    }
    if let Some(seed) = req.seed {
        sampling.seed = seed;
    }
    let options = GenerationOptions {
        max_tokens,
        sampling,
        enable_thinking,
        stop_sequences: parse_stop_field(req.stop),
        ..GenerationOptions::default()
    };
    let input = NemotronChatInput {
        session_id: session_from_headers(&headers),
        messages,
        tools,
        options,
        keep_alive: keep_alive_from_headers(&headers),
    };
    let model_name = req.model.unwrap_or_else(|| state.model_id.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    state.metrics.inc_in_flight();

    if !req.stream {
        let mut guard = StreamLifecycleGuard {
            cancel: Arc::clone(&cancel),
            metrics: Arc::clone(&state.metrics),
            completed: false,
        };
        let res = state
            .executor
            .generate_chat(input, Arc::clone(&cancel))
            .await
            .inspect_err(|_| state.metrics.record_failure())?;
        guard.completed = true;
        return Ok(build_openai_chat_json(&model_name, &res).into_response());
    }

    let rx = state
        .executor
        .generate_chat_stream(input, Arc::clone(&cancel))
        .await
        .inspect_err(|_| {
            state.metrics.record_failure();
            state.metrics.dec_in_flight();
        })?;
    let guard = StreamLifecycleGuard {
        cancel,
        metrics: Arc::clone(&state.metrics),
        completed: false,
    };
    Ok(build_openai_chat_sse(model_name, rx, guard).into_response())
}

fn build_openai_chat_json(model: &str, res: &tensa_nemotron::GenerationResult) -> Json<Value> {
    let mut msg = serde_json::Map::new();
    msg.insert("role".to_owned(), json!("assistant"));
    msg.insert("content".to_owned(), json!(res.text));
    if !res.reasoning.is_empty() {
        msg.insert("reasoning_content".to_owned(), json!(res.reasoning));
    }
    if !res.tool_calls.is_empty() {
        let calls: Vec<Value> = res
            .tool_calls
            .iter()
            .map(|tc| {
                let args_str =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": { "name": tc.name, "arguments": args_str }
                })
            })
            .collect();
        msg.insert("tool_calls".to_owned(), Value::Array(calls));
    }
    Json(json!({
        "id": format!("chatcmpl-{}", Uuid::new_v4().simple()),
        "object": "chat.completion",
        "created": unix_secs(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg),
            "finish_reason": openai_finish_reason(res.finish_reason),
        }],
        "usage": {
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.prompt_tokens + res.completion_tokens,
            "prompt_tokens_details": { "cached_tokens": res.cached_prompt_tokens }
        }
    }))
}

fn build_openai_chat_sse(
    model: String,
    rx: mpsc::Receiver<NemotronStreamEvent>,
    guard: StreamLifecycleGuard,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    let id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_secs();
    struct SseState {
        id: String,
        created: u64,
        model: String,
        rx: mpsc::Receiver<NemotronStreamEvent>,
        guard: StreamLifecycleGuard,
        tool_idx: usize,
        finished: bool,
    }
    let st = SseState {
        id,
        created,
        model,
        rx,
        guard,
        tool_idx: 0,
        finished: false,
    };
    let s = stream::unfold(st, |mut st| async move {
        if st.finished {
            return None;
        }
        match st.rx.recv().await {
            Some(NemotronStreamEvent::Delta(delta)) => {
                let delta_obj = match delta {
                    StreamDelta::Reasoning(r) => json!({ "reasoning_content": r }),
                    StreamDelta::Text(t) => json!({ "content": t }),
                    StreamDelta::ToolCall(tc) => {
                        let idx = st.tool_idx;
                        st.tool_idx += 1;
                        let args_str = serde_json::to_string(&tc.arguments)
                            .unwrap_or_else(|_| "{}".to_owned());
                        json!({
                            "tool_calls": [{
                                "index": idx,
                                "id": tc.id,
                                "type": "function",
                                "function": { "name": tc.name, "arguments": args_str }
                            }]
                        })
                    }
                    _ => json!({}),
                };
                let chunk = json!({
                    "id": st.id,
                    "object": "chat.completion.chunk",
                    "created": st.created,
                    "model": st.model,
                    "choices": [{
                        "index": 0,
                        "delta": delta_obj,
                        "finish_reason": Value::Null,
                    }]
                });
                Some((Ok(Event::default().data(chunk.to_string())), st))
            }
            Some(NemotronStreamEvent::Done(done)) => {
                st.guard.completed = true;
                st.finished = true;
                let chunk = json!({
                    "id": st.id,
                    "object": "chat.completion.chunk",
                    "created": st.created,
                    "model": st.model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": openai_finish_reason(done.finish_reason),
                    }],
                    "usage": {
                        "prompt_tokens": done.prompt_tokens,
                        "completion_tokens": done.completion_tokens,
                        "total_tokens": done.prompt_tokens + done.completion_tokens,
                        "prompt_tokens_details": { "cached_tokens": done.cached_prompt_tokens }
                    }
                });
                Some((Ok(Event::default().data(chunk.to_string())), st))
            }
            Some(NemotronStreamEvent::Error(err)) => {
                st.guard.completed = true;
                st.guard.metrics.record_failure();
                st.finished = true;
                let payload = json!({ "error": { "type": err.kind, "message": err.message } });
                Some((Ok(Event::default().data(payload.to_string())), st))
            }
            None => {
                st.finished = true;
                Some((Ok(Event::default().data("[DONE]")), st))
            }
        }
    });
    Sse::new(s).keep_alive(KeepAlive::default())
}

// ============================================================================
// OpenAI /v1/completions & /v1/responses
// ============================================================================

/// OpenAI `/v1/completions` request subset.
#[derive(Debug, Deserialize)]
pub struct OpenAiCompletionRequest {
    /// Requested model ID.
    pub model: Option<String>,
    /// Raw text prompt.
    pub prompt: Value,
    /// Maximum generated tokens.
    pub max_tokens: Option<usize>,
    /// Temperature.
    pub temperature: Option<f32>,
    /// Top-P.
    pub top_p: Option<f32>,
    /// Stop sequences.
    pub stop: Option<Value>,
    /// Stream SSE chunks when `true`.
    #[serde(default)]
    pub stream: bool,
}

/// Handles `POST /v1/completions` for Nemotron-H.
///
/// # Errors
///
/// Returns [`NemotronApiError`] on invalid payloads or inference failure.
pub async fn handle_completions(
    state: NemotronAppState,
    headers: HeaderMap,
    req: OpenAiCompletionRequest,
) -> Result<Response, NemotronApiError> {
    let prompt = match req.prompt {
        Value::String(s) => s,
        Value::Array(arr) if !arr.is_empty() => arr[0]
            .as_str()
            .ok_or_else(|| NemotronApiError::bad_request("prompt array must contain strings"))?
            .to_owned(),
        _ => {
            return Err(NemotronApiError::bad_request(
                "prompt must be a non-empty string",
            ));
        }
    };
    let mut sampling = SamplingParams::default();
    if let Some(t) = req.temperature {
        sampling.temperature = t;
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p;
    }
    let input = NemotronCompletionInput {
        session_id: session_from_headers(&headers),
        prompt,
        options: GenerationOptions {
            max_tokens: req.max_tokens.unwrap_or(1024).min(MAX_TOKENS_LIMIT),
            sampling,
            enable_thinking: false,
            stop_sequences: parse_stop_field(req.stop),
            ..GenerationOptions::default()
        },
        keep_alive: keep_alive_from_headers(&headers),
    };
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    state.metrics.inc_in_flight();

    if !req.stream {
        let mut guard = StreamLifecycleGuard {
            cancel: Arc::clone(&cancel),
            metrics: Arc::clone(&state.metrics),
            completed: false,
        };
        let res = state
            .executor
            .generate_completion(input, cancel)
            .await
            .inspect_err(|_| state.metrics.record_failure())?;
        guard.completed = true;
        return Ok(Json(json!({
            "id": format!("cmpl-{}", Uuid::new_v4().simple()),
            "object": "text_completion",
            "created": unix_secs(),
            "model": model,
            "choices": [{
                "text": res.text,
                "index": 0,
                "finish_reason": openai_finish_reason(res.finish_reason),
            }],
            "usage": {
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.prompt_tokens + res.completion_tokens,
            }
        }))
        .into_response());
    }

    let rx = state
        .executor
        .generate_completion_stream(input, Arc::clone(&cancel))
        .await
        .inspect_err(|_| {
            state.metrics.record_failure();
            state.metrics.dec_in_flight();
        })?;
    let guard = StreamLifecycleGuard {
        cancel,
        metrics: Arc::clone(&state.metrics),
        completed: false,
    };
    Ok(build_openai_chat_sse(model, rx, guard).into_response())
}

/// OpenAI `/v1/responses` request subset.
#[derive(Debug, Deserialize)]
pub struct OpenAiResponsesRequest {
    /// Model ID.
    pub model: Option<String>,
    /// Input string or message list.
    pub input: Value,
    /// Optional system instructions.
    pub instructions: Option<String>,
    /// Maximum output tokens.
    pub max_output_tokens: Option<usize>,
    /// Temperature.
    pub temperature: Option<f32>,
    /// Top-P.
    pub top_p: Option<f32>,
    /// Optional tool declarations.
    #[serde(default)]
    pub tools: Vec<Value>,
}

/// Handles `POST /v1/responses` for Nemotron-H.
///
/// # Errors
///
/// Returns [`NemotronApiError`] on invalid payloads or inference failure.
pub async fn handle_responses(
    state: NemotronAppState,
    headers: HeaderMap,
    req: OpenAiResponsesRequest,
) -> Result<Response, NemotronApiError> {
    let mut messages = Vec::new();
    if let Some(sys) = req.instructions
        && !sys.is_empty()
    {
        messages.push(ChatMessage::text(ChatRole::System, sys));
    }
    match req.input {
        Value::String(s) => messages.push(ChatMessage::text(ChatRole::User, s)),
        Value::Array(arr) => messages.extend(parse_openai_messages(&arr)?),
        _ => {
            return Err(NemotronApiError::bad_request(
                "input must be string or message array",
            ));
        }
    }
    let mut sampling = SamplingParams::default();
    if let Some(t) = req.temperature {
        sampling.temperature = t;
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p;
    }
    let input = NemotronChatInput {
        session_id: session_from_headers(&headers),
        messages,
        tools: parse_openai_tools(&req.tools),
        options: GenerationOptions {
            max_tokens: req.max_output_tokens.unwrap_or(4096).min(MAX_TOKENS_LIMIT),
            sampling,
            ..GenerationOptions::default()
        },
        keep_alive: keep_alive_from_headers(&headers),
    };
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    state.metrics.inc_in_flight();
    let mut guard = StreamLifecycleGuard {
        cancel: Arc::clone(&cancel),
        metrics: Arc::clone(&state.metrics),
        completed: false,
    };
    let res = state
        .executor
        .generate_chat(input, cancel)
        .await
        .inspect_err(|_| state.metrics.record_failure())?;
    guard.completed = true;

    let mut output = Vec::new();
    if !res.reasoning.is_empty() {
        output.push(json!({
            "type": "reasoning",
            "summary": [{ "type": "summary_text", "text": res.reasoning }]
        }));
    }
    output.push(json!({
        "type": "message",
        "role": "assistant",
        "content": [{ "type": "output_text", "text": res.text }]
    }));
    for tc in &res.tool_calls {
        let args = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
        output.push(json!({
            "type": "function_call",
            "call_id": tc.id,
            "name": tc.name,
            "arguments": args
        }));
    }
    Ok(Json(json!({
        "id": format!("resp_{}", Uuid::new_v4().simple()),
        "object": "response",
        "created_at": unix_secs(),
        "status": "completed",
        "model": model,
        "output": output,
        "output_text": res.text,
        "usage": {
            "input_tokens": res.prompt_tokens,
            "output_tokens": res.completion_tokens,
            "total_tokens": res.prompt_tokens + res.completion_tokens
        }
    }))
    .into_response())
}

// ============================================================================
// Anthropic /v1/messages & /v1/messages/count_tokens
// ============================================================================

/// Anthropic `/v1/messages` request subset.
#[derive(Debug, Deserialize)]
pub struct AnthropicMessagesRequest {
    /// Requested model ID.
    pub model: Option<String>,
    /// Optional system prompt (string or content blocks).
    pub system: Option<Value>,
    /// Conversation messages.
    pub messages: Vec<Value>,
    /// Optional Anthropic tool declarations.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Maximum tokens to generate.
    pub max_tokens: Option<usize>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Top-P.
    pub top_p: Option<f32>,
    /// Top-K.
    pub top_k: Option<usize>,
    /// Stop sequences.
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    /// Stream Anthropic SSE events when `true`.
    #[serde(default)]
    pub stream: bool,
    /// Anthropic extended thinking config (`{"type": "enabled" | "disabled"}`).
    pub thinking: Option<Value>,
}

fn parse_anthropic_messages(
    system: Option<&Value>,
    raw: &[Value],
) -> Result<Vec<ChatMessage>, NemotronApiError> {
    let mut out = Vec::new();
    if let Some(sys) = system {
        let s = extract_text_content(sys);
        if !s.is_empty() {
            out.push(ChatMessage::text(ChatRole::System, s));
        }
    }
    for m in raw {
        let role = match m.get("role").and_then(Value::as_str) {
            Some("user") => ChatRole::User,
            Some("assistant") => ChatRole::Assistant,
            other => {
                return Err(NemotronApiError::bad_request(format!(
                    "unsupported Anthropic role `{other:?}`"
                )));
            }
        };
        let mut text = String::new();
        let mut reasoning = None;
        let mut tool_calls = Vec::new();
        match m.get("content") {
            Some(Value::String(s)) => text.push_str(s),
            Some(Value::Array(blocks)) => {
                for b in blocks {
                    match b.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(t) = b.get("text").and_then(Value::as_str) {
                                text.push_str(t);
                            }
                        }
                        Some("thinking") => {
                            if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                                reasoning = Some(t.to_owned());
                            }
                        }
                        Some("tool_use") => {
                            let id = b
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("call_0")
                                .to_owned();
                            let name = b
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned();
                            let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                            if !name.is_empty() {
                                tool_calls.push(ToolCallRecord {
                                    id,
                                    name,
                                    arguments: input,
                                });
                            }
                        }
                        Some("tool_result") => {
                            let call_id = b
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .map(ToOwned::to_owned);
                            let content = b
                                .get("content")
                                .map(extract_text_content)
                                .unwrap_or_default();
                            out.push(ChatMessage {
                                role: ChatRole::Tool,
                                content,
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: call_id,
                            });
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        if !text.is_empty() || reasoning.is_some() || !tool_calls.is_empty() {
            out.push(ChatMessage {
                role,
                content: text,
                reasoning_content: reasoning,
                tool_calls,
                tool_call_id: None,
            });
        }
    }
    if out.is_empty() {
        return Err(NemotronApiError::bad_request("messages must not be empty"));
    }
    Ok(out)
}

fn parse_anthropic_tools(raw: &[Value]) -> Vec<ToolDefinition> {
    raw.iter()
        .filter_map(|t| {
            let name = t.get("name")?.as_str()?.to_owned();
            let description = t
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let parameters = t
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            Some(ToolDefinition {
                name,
                description,
                parameters,
            })
        })
        .collect()
}

fn anthropic_enable_thinking(thinking: Option<&Value>) -> bool {
    match thinking.and_then(|v| v.get("type")).and_then(Value::as_str) {
        Some("disabled") => false,
        Some("enabled") | None => true,
        _ => true,
    }
}

/// Handles `POST /v1/messages` (Anthropic Messages API) for Nemotron-H.
///
/// # Errors
///
/// Returns [`NemotronApiError`] on invalid payloads, overload, or inference failure.
pub async fn handle_anthropic_messages(
    state: NemotronAppState,
    headers: HeaderMap,
    req: AnthropicMessagesRequest,
) -> Result<Response, NemotronApiError> {
    let messages = parse_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let tools = parse_anthropic_tools(&req.tools);
    let enable_thinking = anthropic_enable_thinking(req.thinking.as_ref());
    let mut sampling = SamplingParams::default();
    if let Some(t) = req.temperature {
        sampling.temperature = t;
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p;
    }
    if let Some(k) = req.top_k {
        sampling.top_k = k;
    }
    let input = NemotronChatInput {
        session_id: session_from_headers(&headers),
        messages,
        tools,
        options: GenerationOptions {
            max_tokens: req.max_tokens.unwrap_or(4096).min(MAX_TOKENS_LIMIT),
            sampling,
            enable_thinking,
            stop_sequences: req.stop_sequences,
            ..GenerationOptions::default()
        },
        keep_alive: keep_alive_from_headers(&headers),
    };
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    state.metrics.inc_in_flight();

    if !req.stream {
        let mut guard = StreamLifecycleGuard {
            cancel: Arc::clone(&cancel),
            metrics: Arc::clone(&state.metrics),
            completed: false,
        };
        let res = state
            .executor
            .generate_chat(input, cancel)
            .await
            .inspect_err(|_| state.metrics.record_failure())?;
        guard.completed = true;
        let mut blocks = Vec::new();
        if !res.reasoning.is_empty() {
            blocks.push(json!({ "type": "thinking", "thinking": res.reasoning }));
        }
        if !res.text.is_empty() || res.tool_calls.is_empty() {
            blocks.push(json!({ "type": "text", "text": res.text }));
        }
        for tc in &res.tool_calls {
            blocks.push(json!({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": tc.arguments
            }));
        }
        return Ok(Json(json!({
            "id": format!("msg_{}", Uuid::new_v4().simple()),
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": blocks,
            "stop_reason": anthropic_stop_reason(res.finish_reason),
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": res.prompt_tokens,
                "output_tokens": res.completion_tokens,
                "cache_read_input_tokens": res.cached_prompt_tokens
            }
        }))
        .into_response());
    }

    let rx = state
        .executor
        .generate_chat_stream(input, Arc::clone(&cancel))
        .await
        .inspect_err(|_| {
            state.metrics.record_failure();
            state.metrics.dec_in_flight();
        })?;
    let guard = StreamLifecycleGuard {
        cancel,
        metrics: Arc::clone(&state.metrics),
        completed: false,
    };
    let msg_id = format!("msg_{}", Uuid::new_v4().simple());
    struct AnthSse {
        msg_id: String,
        model: String,
        rx: mpsc::Receiver<NemotronStreamEvent>,
        guard: StreamLifecycleGuard,
        started: bool,
        finished: bool,
        block_idx: usize,
    }
    let st = AnthSse {
        msg_id,
        model,
        rx,
        guard,
        started: false,
        finished: false,
        block_idx: 0,
    };
    let s = stream::unfold(st, |mut st| async move {
        if st.finished {
            return None;
        }
        if !st.started {
            st.started = true;
            let payload = json!({
                "type": "message_start",
                "message": {
                    "id": st.msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": st.model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "usage": { "input_tokens": 0, "output_tokens": 0 }
                }
            });
            return Some((
                Ok::<Event, Infallible>(
                    Event::default()
                        .event("message_start")
                        .data(payload.to_string()),
                ),
                st,
            ));
        }
        match st.rx.recv().await {
            Some(NemotronStreamEvent::Delta(delta)) => {
                let idx = st.block_idx;
                let payload = match delta {
                    StreamDelta::Reasoning(r) => json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "thinking_delta", "thinking": r }
                    }),
                    StreamDelta::Text(t) => json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "text_delta", "text": t }
                    }),
                    StreamDelta::ToolCall(tc) => {
                        st.block_idx += 1;
                        json!({
                            "type": "content_block_start",
                            "index": st.block_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": tc.arguments
                            }
                        })
                    }
                    _ => json!({ "type": "ping" }),
                };
                Some((
                    Ok(Event::default()
                        .event("content_block_delta")
                        .data(payload.to_string())),
                    st,
                ))
            }
            Some(NemotronStreamEvent::Done(done)) => {
                st.guard.completed = true;
                st.finished = true;
                let payload = json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": anthropic_stop_reason(done.finish_reason) },
                    "usage": { "output_tokens": done.completion_tokens }
                });
                Some((
                    Ok(Event::default()
                        .event("message_delta")
                        .data(payload.to_string())),
                    st,
                ))
            }
            Some(NemotronStreamEvent::Error(err)) => {
                st.guard.completed = true;
                st.guard.metrics.record_failure();
                st.finished = true;
                let payload = json!({ "type": "error", "error": { "type": err.kind, "message": err.message } });
                Some((
                    Ok(Event::default().event("error").data(payload.to_string())),
                    st,
                ))
            }
            None => {
                st.finished = true;
                Some((
                    Ok(Event::default()
                        .event("message_stop")
                        .data(json!({"type": "message_stop"}).to_string())),
                    st,
                ))
            }
        }
    });
    Ok(Sse::new(s).keep_alive(KeepAlive::default()).into_response())
}

/// Anthropic `/v1/messages/count_tokens` request subset.
#[derive(Debug, Deserialize)]
pub struct AnthropicCountTokensRequest {
    /// Optional system prompt.
    pub system: Option<Value>,
    /// Messages.
    pub messages: Vec<Value>,
    /// Optional tools.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Optional thinking config.
    pub thinking: Option<Value>,
}

/// Handles `POST /v1/messages/count_tokens` for Nemotron-H.
///
/// # Errors
///
/// Returns [`NemotronApiError`] on invalid payloads or tokenization failure.
pub async fn handle_anthropic_count_tokens(
    state: NemotronAppState,
    headers: HeaderMap,
    req: AnthropicCountTokensRequest,
) -> Result<Response, NemotronApiError> {
    let messages = parse_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let tools = parse_anthropic_tools(&req.tools);
    let enable_thinking = anthropic_enable_thinking(req.thinking.as_ref());
    let count = state
        .executor
        .count_chat_tokens(
            messages,
            tools,
            enable_thinking,
            keep_alive_from_headers(&headers),
        )
        .await?;
    Ok(Json(json!({ "input_tokens": count })).into_response())
}
