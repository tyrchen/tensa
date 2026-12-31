//! OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) protocol adapters for
//! Inkling-2 (`clade:PLAN-121` Phase 3.4, `clade:DES-525`), delegating shared wire envelopes,
//! SSE framing, validation, and lifecycle guards to [`crate::chat_runtime`].
#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use axum::{http::HeaderMap, response::Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_inkling2::{
    ChatMessage, ChatRole, FinishReason, GenerationOptions, GenerationResult, MAX_CHAT_MESSAGES,
    MAX_IMAGES, MAX_STOP_BYTES, MAX_STOP_SEQUENCES, MAX_TOOLS, ReasoningEffort, SessionId,
    StreamDelta, ToolCallRecord, ToolDefinition, is_valid_tool_name, validate_inline_image_uri,
};
use uuid::Uuid;

use super::{
    Inkling2ApiError, Inkling2AppState, Inkling2ChatInput, Inkling2CompletionInput,
    Inkling2StreamEvent,
};
pub use super::{
    protocol_anthropic::{
        AnthropicMessagesRequest, handle_anthropic_count_tokens, handle_anthropic_messages,
    },
    protocol_responses::{OpenAiResponsesRequest, handle_responses},
};
pub use crate::chat_runtime::openai::StopSpec;
use crate::chat_runtime::{
    ChatCompletionOutput, ChatFinishReason, ChatStreamDelta, ChatStreamEvent, ChatToolCall,
    ChatUsage, RequestLifecycleGuard, keep_alive_from_headers, new_wire_id,
    openai::{
        ChatSseConfig, ChatSseUsageMode, DEFAULT_MAX_CONTENT_PARTS, TextCompletionSseConfig,
        build_chat_completion_json, build_chat_completion_sse,
        build_text_completion_json_with_details, build_text_completion_sse,
        extract_completion_prompt, extract_image_url, json_ok, validate_message_count,
        validate_stop_spec,
    },
    unix_timestamp,
};

const MAX_COMPLETION_PROMPT_BYTES: usize = 2 * 1024 * 1024;
pub(super) const MAX_CONTENT_PARTS: usize = DEFAULT_MAX_CONTENT_PARTS;
pub(super) const DEFAULT_CHAT_MAX_TOKENS: usize = 2048;
const DEFAULT_COMPLETION_MAX_TOKENS: usize = 512;
pub(super) const INKLING2_SSE_KEEP_ALIVE_SECS: u64 = 15;

pub(super) fn session_from_headers(headers: &HeaderMap) -> SessionId {
    headers
        .get("x-tensa-session-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| Uuid::parse_str(s.trim()).ok())
        .map_or_else(SessionId::new, SessionId)
}

pub(super) fn parse_stop_spec(spec: Option<StopSpec>) -> Result<Vec<String>, Inkling2ApiError> {
    validate_stop_spec(spec, MAX_STOP_SEQUENCES, MAX_STOP_BYTES)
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
                    .and_then(extract_image_url)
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

fn parse_tool_arguments(raw: &str) -> Value {
    match serde_json::from_str::<Value>(raw) {
        Ok(val @ Value::Object(_)) => val,
        _ => json!({ "raw": raw }),
    }
}

pub(super) fn map_inkling2_tool_call(tc: &ToolCallRecord) -> ChatToolCall {
    ChatToolCall {
        id: tc.id.clone(),
        name: tc.name.clone(),
        arguments: parse_tool_arguments(&tc.arguments),
    }
}

pub(super) fn map_inkling2_output(res: &GenerationResult) -> ChatCompletionOutput {
    let finish_reason = match res.finish_reason {
        FinishReason::Stop | FinishReason::LoopDetected => ChatFinishReason::Stop,
        FinishReason::Length => ChatFinishReason::Length,
        FinishReason::ToolCalls => ChatFinishReason::ToolCalls,
        _ => ChatFinishReason::Stop,
    };
    ChatCompletionOutput {
        text: res.text.clone(),
        reasoning: res.thinking.clone(),
        tool_calls: res.tool_calls.iter().map(map_inkling2_tool_call).collect(),
        finish_reason,
        matched_stop: None,
        usage: ChatUsage {
            prompt_tokens: res.prompt_tokens,
            completion_tokens: res.completion_tokens,
            cached_tokens: res.cached_prefix_tokens,
        },
    }
}

pub(super) fn map_inkling2_stream_event(ev: Inkling2StreamEvent) -> Option<ChatStreamEvent> {
    match ev {
        Inkling2StreamEvent::Delta(delta) => match delta {
            StreamDelta::Thinking(t) => Some(ChatStreamEvent::Delta(ChatStreamDelta::Reasoning(t))),
            StreamDelta::Text(t) => Some(ChatStreamEvent::Delta(ChatStreamDelta::Text(t))),
            StreamDelta::ToolCall(tc) => Some(ChatStreamEvent::Delta(ChatStreamDelta::ToolCall(
                map_inkling2_tool_call(&tc),
            ))),
            _ => None,
        },
        Inkling2StreamEvent::Done(done) => Some(ChatStreamEvent::Done(map_inkling2_output(&done))),
        Inkling2StreamEvent::Error(err) => Some(ChatStreamEvent::Error(err)),
    }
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
    validate_message_count(raw.len(), MAX_CHAT_MESSAGES)?;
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
    let mut guard = RequestLifecycleGuard::new_track_incomplete(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );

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
        return Ok(build_chat_completion_sse(
            ChatSseConfig {
                id: new_wire_id("chatcmpl", '_'),
                model: model_name,
                created: unix_timestamp(),
                emit_initial_role: true,
                usage_mode: ChatSseUsageMode::InlineFinalChunk,
                include_cached_details: true,
                emit_done_on_error: true,
                keep_alive_secs: Some(INKLING2_SSE_KEEP_ALIVE_SECS),
            },
            rx,
            Some(shutdown_rx),
            Some(guard),
            map_inkling2_stream_event,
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
    Ok(json_ok(build_chat_completion_json(
        &new_wire_id("chatcmpl", '_'),
        unix_timestamp(),
        &model_name,
        &map_inkling2_output(&res),
        false,
        true,
    )))
}

// ============================================================================
// 2. OpenAI POST /v1/completions
// ============================================================================

/// OpenAI legacy text completion request.
#[derive(Debug, Deserialize)]
pub struct OpenAiCompletionRequest {
    /// Target model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// Raw text prompt (string or single-element string array).
    pub prompt: Value,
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
    let prompt = extract_completion_prompt(req.prompt, true, Some(MAX_COMPLETION_PROMPT_BYTES))?;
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
        prompt,
        options,
        keep_alive,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let mut shutdown_rx = state.shutdown.subscribe();
    let mut guard = RequestLifecycleGuard::new_track_incomplete(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );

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
        return Ok(build_text_completion_sse(
            TextCompletionSseConfig {
                id: new_wire_id("cmpl", '_'),
                model: model_name,
                created: unix_timestamp(),
                include_final_usage: true,
                emit_done_on_error: true,
                keep_alive_secs: Some(INKLING2_SSE_KEEP_ALIVE_SECS),
            },
            rx,
            Some(shutdown_rx),
            Some(guard),
            map_inkling2_stream_event,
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
    Ok(json_ok(build_text_completion_json_with_details(
        &new_wire_id("cmpl", '_'),
        unix_timestamp(),
        &model_name,
        &map_inkling2_output(&res),
        true,
    )))
}
