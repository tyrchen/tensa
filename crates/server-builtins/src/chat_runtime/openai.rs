//! Unified OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) request schemas,
//! boundary validators, JSON response builders, and SSE stream emitters shared across `nemotron`,
//! `gemma4`, `inkling2`, `qwen4`, and `causal_lm`.
#![forbid(unsafe_code)]

mod sse;

use axum::{
    Json,
    response::{IntoResponse, Response, sse::Event},
};
use serde::Deserialize;
use serde_json::{Value, json};

pub use self::sse::{
    ChatSseConfig, ChatSseUsageMode, TextCompletionSseConfig, build_chat_completion_sse,
    build_responses_sse, build_text_completion_sse, collect_chat_stream_output,
};
#[cfg(feature = "qwen4")]
pub(crate) use self::sse::{
    ChatSseExtras, TextCompletionSseExtras, build_chat_completion_sse_with_extras,
    build_text_completion_sse_with_extras,
};
use super::{
    ChatApiError, ChatCompletionOutput, ChatToolCall, NormalizedToolDef, ResolvedToolChoice,
    new_wire_id,
};

/// Default upper bound on messages per OpenAI chat request.
pub const DEFAULT_MAX_CHAT_MESSAGES: usize = 1024;
/// Default upper bound on multimodal content parts per message.
pub const DEFAULT_MAX_CONTENT_PARTS: usize = 128;
/// Default upper bound on stop sequences per request.
pub const DEFAULT_MAX_STOP_SEQUENCES: usize = 64;
/// Default maximum UTF-8 byte length per stop sequence.
pub const DEFAULT_MAX_STOP_BYTES: usize = 4096;
/// Default maximum `max_tokens` ceiling.
pub const DEFAULT_MAX_TOKENS_CAP: usize = 65_536;
/// Canonical SSE termination frame (`data: [DONE]\n\n`).
pub const SSE_DONE_FRAME: &str = "data: [DONE]\n\n";

/// OpenAI `stream_options` object (`{"include_usage": true}`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiStreamOptions {
    /// Include a token usage object at the end of SSE streaming.
    #[serde(default)]
    pub include_usage: bool,
}

/// OpenAI `stop` parameter accepting either a single string or an array of strings.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum StopSpec {
    /// Single stop sequence.
    Single(String),
    /// Multiple stop sequences.
    Multiple(Vec<String>),
}

/// Reasoning effort sub-object used by OpenAI `/v1/responses`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ResponsesReasoning {
    /// Effort level (`"none"`, `"low"`, `"medium"`, `"high"`, etc.).
    #[serde(default)]
    pub effort: Option<String>,
}

/// Unified OpenAI `/v1/chat/completions` request accepted by `gemma4`, `nemotron`, and future
/// chat families.
#[derive(Debug, Deserialize)]
pub struct OpenAiChatRequest {
    /// Requested model ID or alias.
    #[serde(default)]
    pub model: Option<String>,
    /// Conversation history.
    pub messages: Vec<Value>,
    /// Optional function tool declarations.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Optional OpenAI `tool_choice` directive.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Optional structured output format (`text`, `json_object`, `json_schema`).
    #[serde(default)]
    pub response_format: Option<Value>,
    /// Stream SSE chunks when `true`.
    #[serde(default)]
    pub stream: bool,
    /// Optional OpenAI `stream_options`.
    #[serde(default)]
    pub stream_options: Option<OpenAiStreamOptions>,
    /// Maximum generated tokens (`max_completion_tokens` takes precedence when set).
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// OpenAI reasoning-model alias for `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// Number of choices requested (only `1` supported).
    #[serde(default)]
    pub n: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling cutoff.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Optional Top-K cutoff.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Optional repetition penalty.
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    /// Optional deterministic seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Stop string or array of stop strings.
    #[serde(default)]
    pub stop: Option<Value>,
    /// Explicit thinking toggle.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Reasoning effort (`"none"` disables thinking; `"low"|"medium"|"high"` enables it).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Optional explicit thinking token budget override.
    #[serde(default)]
    pub thinking_budget: Option<usize>,
    /// Optional vLLM-compatible `chat_template_kwargs` object.
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
}

/// Unified OpenAI `/v1/completions` request accepted by `gemma4` and `nemotron`.
#[derive(Debug, Deserialize)]
pub struct OpenAiCompletionRequest {
    /// Requested model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// Raw text prompt (string or single-element string array).
    pub prompt: Value,
    /// Maximum generated tokens.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling cutoff.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Optional Top-K cutoff.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Number of choices requested (only `1` supported).
    #[serde(default)]
    pub n: Option<usize>,
    /// Stop sequence string or array.
    #[serde(default)]
    pub stop: Option<Value>,
    /// Optional deterministic seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Stream SSE chunks when `true`.
    #[serde(default)]
    pub stream: bool,
}

/// Unified OpenAI `/v1/responses` request accepted by `gemma4` and `nemotron`.
#[derive(Debug, Deserialize)]
pub struct OpenAiResponsesRequest {
    /// Requested model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// Input string or structured item list.
    pub input: Value,
    /// Optional system instructions.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Optional tool declarations.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Optional tool choice directive.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Optional reasoning configuration.
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    /// Maximum output tokens.
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling cutoff.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Optional Top-K cutoff.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Stop sequences.
    #[serde(default)]
    pub stop: Option<Value>,
    /// Optional deterministic seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Stream Responses SSE events when `true`.
    #[serde(default)]
    pub stream: bool,
}

/// Validates an OpenAI / Responses message role against the strict allowlist and normalizes
/// `"developer"` -> `"system"`.
///
/// # Errors
///
/// Returns `400 Bad Request` on unsupported roles.
pub fn validate_and_normalize_openai_role(role: &str) -> Result<String, ChatApiError> {
    match role {
        "system" | "developer" => Ok("system".to_owned()),
        "user" | "assistant" | "tool" => Ok(role.to_owned()),
        other => Err(ChatApiError::bad_request(format!(
            "unsupported message role `{other}` (expected `system`, `developer`, `user`, \
             `assistant`, or `tool`)"
        ))),
    }
}

/// Validates and normalizes an OpenAI [`StopSpec`] with bounded count and byte length.
///
/// # Errors
///
/// Returns `400 Bad Request` on count/length violations.
pub fn validate_stop_spec(
    spec: Option<StopSpec>,
    max_count: usize,
    max_bytes: usize,
) -> Result<Vec<String>, ChatApiError> {
    let stops = match spec {
        None => Vec::new(),
        Some(StopSpec::Single(s)) => vec![s],
        Some(StopSpec::Multiple(v)) => v,
    };
    if stops.len() > max_count {
        return Err(ChatApiError::bad_request(format!(
            "at most {max_count} stop sequences are accepted"
        )));
    }
    for s in &stops {
        if s.is_empty() || s.len() > max_bytes {
            return Err(ChatApiError::bad_request(format!(
                "each stop sequence must be 1..={max_bytes} bytes"
            )));
        }
    }
    Ok(stops)
}

/// Validates a raw JSON `stop` field (`null`, string, or array of strings) with strict bounds.
///
/// # Errors
///
/// Returns `400 Bad Request` on malformed types or length violations.
pub fn validate_stop_value(
    stop: Option<Value>,
    max_count: usize,
    max_bytes: usize,
) -> Result<Vec<String>, ChatApiError> {
    let spec = match stop {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(StopSpec::Single(s)),
        Some(Value::Array(arr)) => Some(StopSpec::Multiple(
            arr.into_iter()
                .map(|item| {
                    item.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| ChatApiError::bad_request("stop entries must be strings"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        )),
        Some(_) => {
            return Err(ChatApiError::bad_request(
                "stop must be a string or array of strings",
            ));
        }
    };
    validate_stop_spec(spec, max_count, max_bytes)
}

/// Permissively extracts non-empty stop strings from a raw JSON `stop` field.
#[must_use]
pub fn parse_stop_value(stop: Option<Value>) -> Vec<String> {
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

/// Validates that `count` lies within `1..=max_messages`.
///
/// # Errors
///
/// Returns `400 Bad Request` when empty or over the cap.
pub fn validate_message_count(count: usize, max_messages: usize) -> Result<(), ChatApiError> {
    if count == 0 || count > max_messages {
        return Err(ChatApiError::bad_request(format!(
            "messages length must be 1..={max_messages}"
        )));
    }
    Ok(())
}

/// Validates that combined prompt/message UTF-8 bytes do not exceed `max_bytes`.
///
/// # Errors
///
/// Returns `400 Bad Request` when `total_bytes > max_bytes`.
pub fn validate_prompt_bytes(total_bytes: usize, max_bytes: usize) -> Result<(), ChatApiError> {
    if total_bytes > max_bytes {
        return Err(ChatApiError::bad_request(format!(
            "combined prompt content exceeds {max_bytes} byte limit"
        )));
    }
    Ok(())
}

/// Validates that `max_tokens` lies within `1..=cap`.
///
/// # Errors
///
/// Returns `400 Bad Request` when `0` or greater than `cap`.
pub fn validate_max_tokens(max_tokens: usize, cap: usize) -> Result<usize, ChatApiError> {
    if max_tokens == 0 || max_tokens > cap {
        return Err(ChatApiError::bad_request(format!(
            "max_tokens must be in 1..={cap}"
        )));
    }
    Ok(max_tokens)
}

/// Validates `temperature` (`[0.0, max_temp]`) and `top_p` (`(0.0, 1.0]`).
///
/// # Errors
///
/// Returns `400 Bad Request` on NaN/infinite or out-of-range sampling parameters.
pub fn validate_sampling_bounds(
    temperature: f32,
    max_temp: f32,
    top_p: f32,
) -> Result<(), ChatApiError> {
    if !temperature.is_finite() || !(0.0..=max_temp).contains(&temperature) {
        return Err(ChatApiError::bad_request(format!(
            "temperature must be finite and in [0.0, {max_temp}]"
        )));
    }
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
        return Err(ChatApiError::bad_request(
            "top_p must be finite and in (0.0, 1.0]",
        ));
    }
    Ok(())
}

/// Extracts a single text prompt from OpenAI `/v1/completions` `prompt` (`string | [string]`).
///
/// # Errors
///
/// Returns `400 Bad Request` on invalid prompt shape or byte-limit violation.
pub fn extract_completion_prompt(
    prompt: Value,
    require_single_element: bool,
    max_bytes: Option<usize>,
) -> Result<String, ChatApiError> {
    let text = match prompt {
        Value::String(s) => s,
        Value::Array(arr) if !arr.is_empty() => {
            if require_single_element && arr.len() != 1 {
                return Err(ChatApiError::bad_request(
                    "batch prompt arrays with length != 1 are not supported",
                ));
            }
            arr[0]
                .as_str()
                .ok_or_else(|| ChatApiError::bad_request("prompt array must contain strings"))?
                .to_owned()
        }
        _ => {
            return Err(ChatApiError::bad_request(
                "prompt must be a non-empty string",
            ));
        }
    };
    if let Some(limit) = max_bytes
        && (text.is_empty() || text.len() > limit)
    {
        return Err(ChatApiError::bad_request(format!(
            "prompt must be 1..={limit} bytes"
        )));
    }
    Ok(text)
}

/// Flattens an OpenAI message `content` JSON value (string or content-part array) into plain text.
#[must_use]
pub fn extract_text_content(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                (p.get("type").and_then(Value::as_str) == Some("text"))
                    .then(|| p.get("text").and_then(Value::as_str))
                    .flatten()
            })
            .collect::<Vec<_>>()
            .join(""),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Resolves reasoning/thinking mode from explicit flags, `chat_template_kwargs`, and effort.
///
/// # Errors
///
/// Returns `400 Bad Request` when `strict_effort` is `true` and `reasoning_effort` is unknown.
pub fn resolve_enable_thinking(
    explicit: Option<bool>,
    reasoning_effort: Option<&str>,
    chat_template_kwargs: Option<&Value>,
    strict_effort: bool,
) -> Result<bool, ChatApiError> {
    if let Some(v) = explicit {
        return Ok(v);
    }
    if let Some(v) = chat_template_kwargs
        .and_then(|k| k.get("enable_thinking"))
        .and_then(Value::as_bool)
    {
        return Ok(v);
    }
    let Some(effort) = reasoning_effort.map(str::trim) else {
        return Ok(true);
    };
    match effort.to_ascii_lowercase().as_str() {
        "off" | "none" | "disabled" | "0" => Ok(false),
        "low" | "medium" | "high" | "xhigh" | "on" | "enabled" | "auto" => Ok(true),
        other if strict_effort => Err(ChatApiError::bad_request(format!(
            "unsupported reasoning_effort `{other}`"
        ))),
        _ => Ok(true),
    }
}

/// Parses an OpenAI `tool_choice` JSON value into a [`ResolvedToolChoice`].
///
/// # Errors
///
/// Returns `400 Bad Request` on malformed or invalid tool-choice names.
pub fn parse_openai_tool_choice(
    raw: Option<Value>,
    validate_name: Option<fn(&str) -> bool>,
) -> Result<ResolvedToolChoice, ChatApiError> {
    let Some(val) = raw else {
        return Ok(ResolvedToolChoice::Auto);
    };
    if let Some(s) = val.as_str() {
        return match s {
            "auto" => Ok(ResolvedToolChoice::Auto),
            "none" => Ok(ResolvedToolChoice::None),
            "required" => Ok(ResolvedToolChoice::Required),
            other => Err(ChatApiError::bad_request(format!(
                "unsupported tool_choice `{other}`"
            ))),
        };
    }
    if let Some(obj) = val.as_object() {
        if let Some(kind) = obj.get("type").and_then(Value::as_str)
            && kind != "function"
        {
            return Err(ChatApiError::bad_request(format!(
                "unsupported tool_choice.type `{kind}` (expected `function`)"
            )));
        }
        let name = obj
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .or_else(|| obj.get("name").and_then(Value::as_str))
            .filter(|n| !n.is_empty());
        if let Some(name) = name {
            if let Some(check) = validate_name
                && !check(name)
            {
                return Err(ChatApiError::bad_request(format!(
                    "invalid tool_choice function name `{name}`"
                )));
            }
            return Ok(ResolvedToolChoice::Named(name.to_owned()));
        }
    }
    Err(ChatApiError::bad_request("malformed tool_choice object"))
}

/// Parses OpenAI `tools` JSON array elements into [`NormalizedToolDef`] entries.
///
/// # Errors
///
/// Returns `400 Bad Request` on strict validation failures.
pub fn parse_openai_tools(
    raw: &[Value],
    strict: bool,
    max_tools: Option<usize>,
    validate_name: Option<fn(&str) -> bool>,
) -> Result<Vec<NormalizedToolDef>, ChatApiError> {
    if let Some(cap) = max_tools
        && raw.len() > cap
    {
        return Err(ChatApiError::bad_request(format!(
            "at most {cap} tools are accepted"
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    for t in raw {
        if strict
            && let Some(kind) = t.get("type").and_then(Value::as_str)
            && kind != "function"
        {
            return Err(ChatApiError::bad_request(format!(
                "unsupported tool type `{kind}` (only `function` is supported)"
            )));
        }
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(Value::as_str) else {
            if strict {
                return Err(ChatApiError::bad_request(
                    "tool definition missing `function.name`",
                ));
            }
            continue;
        };
        if let Some(check) = validate_name
            && !check(name)
        {
            return Err(ChatApiError::bad_request(format!(
                "invalid tool name `{name}`"
            )));
        }
        out.push(NormalizedToolDef {
            name: name.to_owned(),
            description: f
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            parameters: f.get("parameters").cloned(),
        });
    }
    Ok(out)
}

/// Extracts an image URL string from either `"data:..."` or `{"url": "data:..."}`.
#[must_use]
pub fn extract_image_url(val: &Value) -> Option<&str> {
    val.as_str()
        .or_else(|| val.get("url").and_then(Value::as_str))
}

/// Formats a single OpenAI SSE frame (`data: {...}\n\n`).
#[must_use]
pub fn format_sse_data(payload: &Value) -> String {
    format!("data: {payload}\n\n")
}

/// Wraps a JSON payload into an Axum SSE `Event`.
pub fn sse_data_event(payload: &Value) -> Event {
    Event::default().data(payload.to_string())
}

/// Returns the canonical OpenAI `data: [DONE]` Axum SSE `Event`.
pub fn sse_done_event() -> Event {
    Event::default().data("[DONE]")
}

/// Serializes normalized tool calls into OpenAI `tool_calls` JSON array elements.
#[must_use]
pub fn serialize_openai_tool_calls(tool_calls: &[ChatToolCall]) -> Vec<Value> {
    tool_calls
        .iter()
        .map(|tc| {
            let id = if tc.id.is_empty() {
                new_wire_id("call", '_')
            } else {
                tc.id.clone()
            };
            let args_str = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
            json!({
                "id": id,
                "type": "function",
                "function": { "name": tc.name, "arguments": args_str }
            })
        })
        .collect()
}

/// Builds a `usage` JSON object for OpenAI chat completions.
#[must_use]
pub fn build_openai_usage_json(
    output: &ChatCompletionOutput,
    include_cached_details: bool,
) -> Value {
    let mut usage = json!({
        "prompt_tokens": output.usage.prompt_tokens,
        "completion_tokens": output.usage.completion_tokens,
        "total_tokens": output.usage.total_tokens(),
    });
    if include_cached_details && let Some(obj) = usage.as_object_mut() {
        obj.insert(
            "prompt_tokens_details".to_owned(),
            json!({ "cached_tokens": output.usage.cached_tokens }),
        );
    }
    usage
}

/// Builds a non-streaming OpenAI `chat.completion` JSON payload.
#[must_use]
pub fn build_chat_completion_json(
    id: &str,
    created: u64,
    model: &str,
    output: &ChatCompletionOutput,
    null_content_on_tool_calls: bool,
    include_cached_details: bool,
) -> Value {
    let content =
        if null_content_on_tool_calls && output.text.is_empty() && !output.tool_calls.is_empty() {
            Value::Null
        } else {
            Value::String(output.text.clone())
        };
    let mut message = serde_json::Map::new();
    message.insert("role".to_owned(), Value::String("assistant".to_owned()));
    message.insert("content".to_owned(), content);
    if !output.reasoning.is_empty() {
        message.insert(
            "reasoning_content".to_owned(),
            Value::String(output.reasoning.clone()),
        );
    }
    if !output.tool_calls.is_empty() {
        message.insert(
            "tool_calls".to_owned(),
            Value::Array(serialize_openai_tool_calls(&output.tool_calls)),
        );
    }
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": output.finish_reason.as_openai_str(),
        }],
        "usage": build_openai_usage_json(output, include_cached_details),
    })
}

/// Builds a single OpenAI `chat.completion.chunk` JSON object.
#[must_use]
pub fn build_chat_completion_chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
    usage: Option<Value>,
) -> Value {
    let mut chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason.map_or(Value::Null, |r| Value::String(r.to_owned())),
        }],
    });
    if let Some(u) = usage
        && let Some(obj) = chunk.as_object_mut()
    {
        obj.insert("usage".to_owned(), u);
    }
    chunk
}

/// Builds a non-streaming OpenAI legacy `text_completion` JSON payload.
#[must_use]
pub fn build_text_completion_json(
    id: &str,
    created: u64,
    model: &str,
    output: &ChatCompletionOutput,
) -> Value {
    build_text_completion_json_with_details(id, created, model, output, false)
}

/// Builds a non-streaming OpenAI legacy `text_completion` JSON payload with optional
/// `prompt_tokens_details.cached_tokens`.
#[must_use]
pub fn build_text_completion_json_with_details(
    id: &str,
    created: u64,
    model: &str,
    output: &ChatCompletionOutput,
    include_cached_details: bool,
) -> Value {
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "text": output.text,
            "finish_reason": output.finish_reason.as_openai_str(),
        }],
        "usage": build_openai_usage_json(output, include_cached_details),
    })
}

/// Builds an OpenAI `/v1/responses` JSON payload.
#[must_use]
pub fn build_responses_json(
    response_id: &str,
    model_id: &str,
    created: u64,
    output: &ChatCompletionOutput,
    msg_item_id: Option<&str>,
    emitted_calls: &[(String, String)],
    detailed: bool,
) -> Value {
    let mut items = Vec::new();
    if !output.reasoning.is_empty() {
        let mut r = json!({
            "type": "reasoning",
            "summary": [{ "type": "summary_text", "text": output.reasoning }],
        });
        if detailed && let Some(obj) = r.as_object_mut() {
            obj.insert("id".to_owned(), json!(new_wire_id("rs", '_')));
            obj.insert("status".to_owned(), json!("completed"));
        }
        items.push(r);
    }
    if !detailed || !output.text.is_empty() || output.tool_calls.is_empty() {
        let mut content = json!({ "type": "output_text", "text": output.text });
        if detailed && let Some(c) = content.as_object_mut() {
            c.insert("annotations".to_owned(), json!([]));
        }
        let mut msg = json!({ "type": "message", "role": "assistant", "content": [content] });
        if detailed && let Some(m) = msg.as_object_mut() {
            m.insert(
                "id".to_owned(),
                json!(msg_item_id.map_or_else(|| new_wire_id("msg", '_'), str::to_owned)),
            );
            m.insert("status".to_owned(), json!("completed"));
        }
        items.push(msg);
    }
    for (idx, tc) in output.tool_calls.iter().enumerate() {
        let args_str = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
        let (fc_id, call_id) = emitted_calls.get(idx).cloned().unwrap_or_else(|| {
            let cid = if tc.id.is_empty() {
                new_wire_id("call", '_')
            } else {
                tc.id.clone()
            };
            (new_wire_id("fc", '_'), cid)
        });
        let mut fc = json!({
            "type": "function_call",
            "call_id": call_id,
            "name": tc.name,
            "arguments": args_str,
        });
        if detailed && let Some(obj) = fc.as_object_mut() {
            obj.insert("id".to_owned(), json!(fc_id));
            obj.insert("status".to_owned(), json!("completed"));
        }
        items.push(fc);
    }

    let mut usage = json!({
        "input_tokens": output.usage.prompt_tokens,
        "output_tokens": output.usage.completion_tokens,
        "total_tokens": output.usage.total_tokens(),
    });
    if detailed && let Some(obj) = usage.as_object_mut() {
        obj.insert(
            "input_tokens_details".to_owned(),
            json!({ "cached_tokens": output.usage.cached_tokens }),
        );
    }
    let is_incomplete = detailed && output.finish_reason == super::ChatFinishReason::Length;
    let status_str = if is_incomplete {
        "incomplete"
    } else {
        "completed"
    };
    let mut resp = json!({
        "id": response_id,
        "object": "response",
        "created_at": created,
        "status": status_str,
        "model": model_id,
        "output": items,
        "output_text": output.text,
        "usage": usage,
    });
    if is_incomplete && let Some(obj) = resp.as_object_mut() {
        obj.insert(
            "incomplete_details".to_owned(),
            json!({ "reason": "max_output_tokens" }),
        );
    }
    resp
}

/// Builds a full OpenAI `/v1/responses` envelope (with optional `previous_response_id`,
/// `incomplete_details`, `usage`, `state_id`, and `error`) for stateful engines such as Qwen4.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build_responses_envelope(
    id: &str,
    created_at: u64,
    model: &str,
    status: &str,
    incomplete_reason: Option<&str>,
    previous_response_id: Option<&str>,
    output: &[Value],
    output_text: &str,
    usage: Option<Value>,
    saved_state_id: Option<&str>,
    error: Option<Value>,
) -> Value {
    let mut obj = json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_reason.map(|r| json!({ "reason": r })),
        "model": model,
        "output": output,
        "output_text": output_text,
        "previous_response_id": previous_response_id,
    });
    if let Some(u) = usage
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("usage".to_owned(), u);
    }
    if let Some(sid) = saved_state_id
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("state_id".to_owned(), json!(sid));
    }
    obj
}

/// Convenience helper converting an OpenAI JSON [`Value`] payload into an Axum `200 OK` response.
#[must_use]
pub fn json_ok(payload: Value) -> Response {
    Json(payload).into_response()
}
