//! OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic
//! (`/v1/messages`, `/v1/messages/count_tokens`) protocol adapters for Gemma 4 (`clade:DES-479`).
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
use tensa_gemma4::{
    ChatContent, ChatMessage, ContentPart, GenerationOptions, GenerationResult, MAX_IMAGE_CHARS,
    MAX_IMAGES, MAX_TOOLS, ResponseFormat, StreamDelta, ToolCallRecord, ToolDefinition,
    is_valid_tool_name, push_native_value,
};
use tensa_server::routes::parse_keep_alive_header;
use tokio::sync::{mpsc, watch};
use uuid::Uuid;

use super::{
    Gemma4ApiError, Gemma4AppState, Gemma4ChatInput, Gemma4CompletionInput, Gemma4RequestGuard,
    Gemma4StreamEvent,
};

const MAX_CHAT_MESSAGES: usize = 1024;
const MAX_CONTENT_PARTS: usize = 128;
const MAX_STOP_SEQUENCES: usize = 64;
const MAX_STOP_BYTES: usize = 4096;
const MAX_COMPLETION_PROMPT_BYTES: usize = 2 * 1024 * 1024;
const DEFAULT_CHAT_MAX_TOKENS: usize = 2048;
const DEFAULT_COMPLETION_MAX_TOKENS: usize = 512;

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

// ---------------------------------------------------------------------------
// Shared validation & conversion helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopSpec {
    Single(String),
    Multiple(Vec<String>),
}

fn parse_stop_spec(spec: Option<StopSpec>) -> Result<Vec<String>, Gemma4ApiError> {
    let stops = match spec {
        None => Vec::new(),
        Some(StopSpec::Single(s)) => vec![s],
        Some(StopSpec::Multiple(v)) => v,
    };
    if stops.len() > MAX_STOP_SEQUENCES {
        return Err(Gemma4ApiError::bad_request(format!(
            "at most {MAX_STOP_SEQUENCES} stop sequences are accepted"
        )));
    }
    for s in &stops {
        if s.is_empty() || s.len() > MAX_STOP_BYTES {
            return Err(Gemma4ApiError::bad_request(format!(
                "each stop sequence must be 1..={MAX_STOP_BYTES} bytes"
            )));
        }
    }
    Ok(stops)
}

fn validate_inline_image(raw: &str, image_count: &mut usize) -> Result<String, Gemma4ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_IMAGE_CHARS {
        return Err(Gemma4ApiError::bad_request(
            "image payload must be non-empty and within 16 MiB base64 limit",
        ));
    }
    let lower_prefix = trimmed.get(..16).unwrap_or(trimmed).to_ascii_lowercase();
    if lower_prefix.starts_with("http://")
        || lower_prefix.starts_with("https://")
        || lower_prefix.starts_with("file://")
        || lower_prefix.starts_with("ftp://")
        || (lower_prefix.starts_with("data:") && !lower_prefix.starts_with("data:image/"))
    {
        return Err(Gemma4ApiError::bad_request(
            "remote HTTP(S), file://, ftp://, or non-image URLs are not fetched by tensa-server; \
             pass inline base64 `data:image/...;base64,...` data instead",
        ));
    }
    *image_count = image_count.saturating_add(1);
    if *image_count > MAX_IMAGES {
        return Err(Gemma4ApiError::bad_request(format!(
            "at most {MAX_IMAGES} images are accepted per request"
        )));
    }
    Ok(trimmed.to_owned())
}

fn build_generation_options(
    max_tokens: Option<usize>,
    default_max_tokens: usize,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    stop_sequences: Vec<String>,
) -> Result<GenerationOptions, Gemma4ApiError> {
    let opts = GenerationOptions {
        max_tokens: max_tokens.unwrap_or(default_max_tokens),
        temperature: temperature.unwrap_or(1.0),
        top_p: top_p.unwrap_or(0.95),
        top_k: top_k.unwrap_or(64),
        stop_sequences,
    };
    opts.validate(0)
        .map_err(|e| Gemma4ApiError::bad_request(e.to_string()))?;
    Ok(opts)
}

fn append_native_tool_call(parts: &mut Vec<ContentPart>, name: &str, args: &Value) {
    parts.push(ContentPart::Control("<|tool_call>".to_owned()));
    parts.push(ContentPart::Text(format!("call:{name}")));
    push_native_value(parts, args);
    parts.push(ContentPart::Control("<tool_call|>".to_owned()));
}

fn append_native_tool_response(parts: &mut Vec<ContentPart>, name: &str, content: &str) {
    parts.push(ContentPart::Control("<|tool_response>".to_owned()));
    parts.push(ContentPart::Text(format!("response:{name}{{result:")));
    let val = serde_json::from_str::<Value>(content)
        .unwrap_or_else(|_| Value::String(content.to_owned()));
    push_native_value(parts, &val);
    parts.push(ContentPart::Text("}".to_owned()));
    parts.push(ContentPart::Control("<tool_response|>".to_owned()));
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ResolvedToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

fn apply_tool_choice(
    choice: &ResolvedToolChoice,
    tools: &mut Vec<ToolDefinition>,
    messages: &mut Vec<ChatMessage>,
) -> Result<(), Gemma4ApiError> {
    match choice {
        ResolvedToolChoice::Auto => Ok(()),
        ResolvedToolChoice::None => {
            tools.clear();
            Ok(())
        }
        ResolvedToolChoice::Required => {
            if tools.is_empty() {
                return Err(Gemma4ApiError::bad_request(
                    "tool_choice `required` requires at least one tool definition",
                ));
            }
            messages.push(ChatMessage {
                role: "system".to_owned(),
                content: ChatContent::Text(
                    "You must invoke one of the declared tools in this turn.".to_owned(),
                ),
            });
            Ok(())
        }
        ResolvedToolChoice::Named(name) => {
            let Some(found) = tools.iter().find(|t| t.name == *name).cloned() else {
                return Err(Gemma4ApiError::bad_request(format!(
                    "tool_choice references undeclared tool `{name}`"
                )));
            };
            *tools = vec![found];
            messages.push(ChatMessage {
                role: "system".to_owned(),
                content: ChatContent::Text(format!(
                    "You must invoke the tool `{name}` in this turn."
                )),
            });
            Ok(())
        }
    }
}

fn parse_openai_tool_choice(raw: Option<Value>) -> Result<ResolvedToolChoice, Gemma4ApiError> {
    let Some(val) = raw else {
        return Ok(ResolvedToolChoice::Auto);
    };
    if let Some(s) = val.as_str() {
        return match s {
            "auto" => Ok(ResolvedToolChoice::Auto),
            "none" => Ok(ResolvedToolChoice::None),
            "required" => Ok(ResolvedToolChoice::Required),
            other => Err(Gemma4ApiError::bad_request(format!(
                "unsupported tool_choice `{other}`"
            ))),
        };
    }
    if let Some(obj) = val.as_object() {
        let name = obj
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .or_else(|| obj.get("name").and_then(Value::as_str));
        if let Some(name) = name {
            if !is_valid_tool_name(name) {
                return Err(Gemma4ApiError::bad_request(format!(
                    "invalid tool_choice function name `{name}`"
                )));
            }
            return Ok(ResolvedToolChoice::Named(name.to_owned()));
        }
    }
    Err(Gemma4ApiError::bad_request("malformed tool_choice object"))
}

fn resolve_openai_thinking(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<bool, Gemma4ApiError> {
    if let Some(explicit) = enable_thinking {
        return Ok(explicit);
    }
    let Some(effort) = reasoning_effort.map(str::trim) else {
        return Ok(true);
    };
    match effort.to_ascii_lowercase().as_str() {
        "off" | "none" | "disabled" => Ok(false),
        "low" | "medium" | "high" | "xhigh" | "on" | "enabled" | "auto" => Ok(true),
        other => Err(Gemma4ApiError::bad_request(format!(
            "unsupported reasoning_effort `{other}`"
        ))),
    }
}

async fn collect_stream_result(
    mut rx: mpsc::Receiver<Gemma4StreamEvent>,
    mut shutdown_rx: watch::Receiver<bool>,
    _guard: Gemma4RequestGuard,
) -> Result<GenerationResult, Gemma4ApiError> {
    loop {
        tokio::select! {
            biased;
            _ = tensa_server::wait_shutdown_rx(&mut shutdown_rx) => {
                return Err(Gemma4ApiError::service_unavailable("server shutting down", 1));
            }
            ev = rx.recv() => match ev {
                Some(Gemma4StreamEvent::Finished(done)) => return Ok(done),
                Some(Gemma4StreamEvent::Error(err)) => return Err(err),
                Some(Gemma4StreamEvent::Delta(_) | Gemma4StreamEvent::Progress(_)) => {}
                None => {
                    return Err(Gemma4ApiError::internal(
                        "Gemma 4 generation stream terminated without result",
                    ));
                }
            }
        }
    }
}

fn serialize_tool_calls_openai(tool_calls: &[ToolCallRecord]) -> Vec<Value> {
    tool_calls
        .iter()
        .map(|tc| {
            let args_str = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
            json!({
                "id": new_id("call"),
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": args_str,
                }
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. OpenAI Chat Completions (`POST /v1/chat/completions`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiImageUrl {
    Url(String),
    Object { url: String },
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Deserialize)]
struct OpenAiContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<OpenAiImageUrl>,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolCall {
    #[serde(default)]
    id: Option<String>,
    function: OpenAiToolFunction,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolFunction {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Debug, Deserialize)]
struct OpenAiMessage {
    role: String,
    #[serde(default)]
    content: Option<OpenAiContent>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OpenAiToolCall>,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolDef {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    function: Option<OpenAiToolDefFn>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    parameters: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolDefFn {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    parameters: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct OpenAiStreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// Request body for OpenAI `POST /v1/chat/completions` on Gemma 4.
#[derive(Debug, Deserialize)]
pub struct Gemma4OpenAiChatRequest {
    #[serde(default)]
    response_format: Option<ResponseFormat>,
    #[serde(default)]
    model: Option<String>,
    messages: Vec<OpenAiMessage>,
    #[serde(default)]
    tools: Vec<OpenAiToolDef>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    n: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<OpenAiStreamOptions>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
}

fn convert_openai_tools(
    raw_tools: Vec<OpenAiToolDef>,
) -> Result<Vec<ToolDefinition>, Gemma4ApiError> {
    if raw_tools.len() > MAX_TOOLS {
        return Err(Gemma4ApiError::bad_request(format!(
            "at most {MAX_TOOLS} tools are accepted"
        )));
    }
    let mut out = Vec::with_capacity(raw_tools.len());
    for t in raw_tools {
        if let Some(ref kind) = t.kind
            && kind != "function"
        {
            return Err(Gemma4ApiError::bad_request(format!(
                "unsupported tool type `{kind}` (only `function` is supported)"
            )));
        }
        let (name, description, parameters) = if let Some(f) = t.function {
            (f.name, f.description.unwrap_or_default(), f.parameters)
        } else if let Some(name) = t.name {
            (name, t.description.unwrap_or_default(), t.parameters)
        } else {
            return Err(Gemma4ApiError::bad_request(
                "tool definition missing `function.name`",
            ));
        };
        if !is_valid_tool_name(&name) {
            return Err(Gemma4ApiError::bad_request(format!(
                "invalid tool name `{name}`"
            )));
        }
        out.push(ToolDefinition {
            name,
            description,
            parameters,
        });
    }
    Ok(out)
}

fn convert_openai_messages(
    raw_messages: Vec<OpenAiMessage>,
) -> Result<Vec<ChatMessage>, Gemma4ApiError> {
    if raw_messages.is_empty() || raw_messages.len() > MAX_CHAT_MESSAGES {
        return Err(Gemma4ApiError::bad_request(format!(
            "messages length must be 1..={MAX_CHAT_MESSAGES}"
        )));
    }

    let mut call_id_to_name = std::collections::HashMap::<String, String>::new();
    let mut image_count = 0_usize;
    let mut out = Vec::with_capacity(raw_messages.len());

    for msg in raw_messages {
        let role = match msg.role.as_str() {
            "system" | "developer" => "system",
            "user" => "user",
            "assistant" | "model" => "model",
            "tool" => "tool",
            other => {
                return Err(Gemma4ApiError::bad_request(format!(
                    "unsupported message role `{other}`"
                )));
            }
        };

        let mut parts: Vec<ContentPart> = Vec::new();
        let mut plain_text_buf = String::new();

        if let Some(content) = msg.content {
            match content {
                OpenAiContent::Text(s) => {
                    if !s.is_empty() {
                        plain_text_buf.push_str(&s);
                        parts.push(ContentPart::Text(s));
                    }
                }
                OpenAiContent::Parts(raw_parts) => {
                    if raw_parts.len() > MAX_CONTENT_PARTS {
                        return Err(Gemma4ApiError::bad_request(format!(
                            "at most {MAX_CONTENT_PARTS} content parts are accepted per message"
                        )));
                    }
                    for part in raw_parts {
                        match part.kind.as_str() {
                            "text" | "input_text" | "output_text" => {
                                if let Some(text) = part.text
                                    && !text.is_empty()
                                {
                                    plain_text_buf.push_str(&text);
                                    parts.push(ContentPart::Text(text));
                                }
                            }
                            "image_url" | "input_image" => {
                                let url = match part.image_url {
                                    Some(OpenAiImageUrl::Url(u)) => u,
                                    Some(OpenAiImageUrl::Object { url }) => url,
                                    None => {
                                        return Err(Gemma4ApiError::bad_request(
                                            "image_url part missing `image_url.url`",
                                        ));
                                    }
                                };
                                let valid = validate_inline_image(&url, &mut image_count)?;
                                parts.push(ContentPart::Image(valid));
                            }
                            other => {
                                return Err(Gemma4ApiError::bad_request(format!(
                                    "unsupported content part type `{other}`"
                                )));
                            }
                        }
                    }
                }
            }
        }

        if role == "tool" {
            let fn_name = msg
                .name
                .as_deref()
                .or_else(|| {
                    msg.tool_call_id
                        .as_deref()
                        .and_then(|id| call_id_to_name.get(id).map(String::as_str))
                })
                .unwrap_or("tool");
            if !is_valid_tool_name(fn_name) {
                return Err(Gemma4ApiError::bad_request(format!(
                    "invalid tool response function name `{fn_name}`"
                )));
            }
            let mut tool_parts = Vec::new();
            append_native_tool_response(&mut tool_parts, fn_name, &plain_text_buf);
            out.push(ChatMessage {
                role: "user".to_owned(),
                content: ChatContent::Parts(tool_parts),
            });
            continue;
        }

        if role == "model" && !msg.tool_calls.is_empty() {
            for tc in msg.tool_calls {
                if !is_valid_tool_name(&tc.function.name) {
                    return Err(Gemma4ApiError::bad_request(format!(
                        "invalid tool_call function name `{}`",
                        tc.function.name
                    )));
                }
                if let Some(id) = tc.id {
                    call_id_to_name.insert(id, tc.function.name.clone());
                }
                let args = match tc.function.arguments {
                    Value::String(s) => serde_json::from_str::<Value>(&s)
                        .unwrap_or_else(|_| Value::Object(serde_json::Map::new())),
                    other => other,
                };
                append_native_tool_call(&mut parts, &tc.function.name, &args);
            }
        }

        out.push(ChatMessage {
            role: role.to_owned(),
            content: ChatContent::Parts(parts),
        });
    }

    Ok(out)
}

/// Handles `POST /v1/chat/completions` on Gemma 4 (JSON + streaming SSE).
pub async fn handle_chat_completions(
    state: Gemma4AppState,
    headers: HeaderMap,
    req: Gemma4OpenAiChatRequest,
) -> Result<Response, Gemma4ApiError> {
    if let Some(n) = req.n
        && n != 1
    {
        return Err(Gemma4ApiError::bad_request("only `n = 1` is supported"));
    }

    let model_id = state.resolve_model_id(req.model.as_deref())?;
    let keep_alive = parse_keep_alive_header(&headers);
    let response_format = req.response_format.unwrap_or_default();
    response_format
        .validate_bounds()
        .map_err(|e| Gemma4ApiError::bad_request(e.to_string()))?;
    let structured = response_format != ResponseFormat::Text;
    let enable_thinking =
        if structured && req.enable_thinking.is_none() && req.reasoning_effort.is_none() {
            false
        } else {
            resolve_openai_thinking(req.enable_thinking, req.reasoning_effort.as_deref())?
        };
    let stops = parse_stop_spec(req.stop)?;
    if structured && (enable_thinking || !req.tools.is_empty() || !stops.is_empty()) {
        return Err(Gemma4ApiError::bad_request(
            "JSON output excludes reasoning, tools and stop strings",
        ));
    }
    let max_tokens = req.max_completion_tokens.or(req.max_tokens);
    let options = build_generation_options(
        max_tokens,
        DEFAULT_CHAT_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        stops,
    )?;

    let mut messages = convert_openai_messages(req.messages)?;
    let mut tools = convert_openai_tools(req.tools)?;
    let tool_choice = parse_openai_tool_choice(req.tool_choice)?;
    apply_tool_choice(&tool_choice, &mut tools, &mut messages)?;

    let cancel = Arc::new(AtomicBool::new(false));
    let guard = Gemma4RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics));
    let rx = state
        .executor
        .start_chat_stream(Gemma4ChatInput {
            response_format,
            model_id: model_id.clone(),
            keep_alive,
            messages,
            tools,
            enable_thinking,
            options,
            seed: req.seed,
            cancel,
        })
        .await?;

    let completion_id = new_id("chatcmpl");
    let created = unix_timestamp();

    if !req.stream {
        let done = collect_stream_result(rx, state.shutdown.subscribe(), guard).await?;
        let mut message = json!({
            "role": "assistant",
            "content": if done.text.is_empty() && !done.tool_calls.is_empty() {
                Value::Null
            } else {
                Value::String(done.text.clone())
            },
        });
        if let Some(obj) = message.as_object_mut() {
            if !done.thinking.is_empty() {
                obj.insert(
                    "reasoning_content".to_owned(),
                    Value::String(done.thinking.clone()),
                );
            }
            if !done.tool_calls.is_empty() {
                obj.insert(
                    "tool_calls".to_owned(),
                    Value::Array(serialize_tool_calls_openai(&done.tool_calls)),
                );
            }
        }
        return Ok(Json(json!({
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": done.finish_reason,
            }],
            "usage": {
                "prompt_tokens": done.prompt_tokens,
                "completion_tokens": done.generated_tokens,
                "total_tokens": done.prompt_tokens.saturating_add(done.generated_tokens),
                "prompt_tokens_details": {
                    "cached_tokens": done.cached_prefix_tokens,
                }
            }
        }))
        .into_response());
    }

    let include_usage = req.stream_options.is_some_and(|s| s.include_usage);
    let shutdown_rx = state.shutdown.subscribe();

    struct OpenAiChatStreamState {
        rx: mpsc::Receiver<Gemma4StreamEvent>,
        shutdown_rx: watch::Receiver<bool>,
        _guard: Gemma4RequestGuard,
        pending: VecDeque<Event>,
        id: String,
        model: String,
        created: u64,
        include_usage: bool,
        sent_role: bool,
        tool_call_index: usize,
        done: bool,
    }

    let init = OpenAiChatStreamState {
        rx,
        shutdown_rx,
        _guard: guard,
        pending: VecDeque::new(),
        id: completion_id,
        model: model_id,
        created,
        include_usage,
        sent_role: false,
        tool_call_index: 0,
        done: false,
    };

    let sse_stream = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.done {
                return None;
            }
            if !st.sent_role {
                st.sent_role = true;
                let chunk = json!({
                    "id": st.id,
                    "object": "chat.completion.chunk",
                    "created": st.created,
                    "model": st.model,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant" },
                        "finish_reason": Value::Null,
                    }],
                });
                st.pending
                    .push_back(Event::default().data(chunk.to_string()));
                continue;
            }

            let next_ev = tokio::select! {
                biased;
                _ = tensa_server::wait_shutdown_rx(&mut st.shutdown_rx) => {
                    return None;
                }
                ev = st.rx.recv() => ev,
            };

            match next_ev {
                Some(Gemma4StreamEvent::Delta(delta)) => {
                    let delta_json = match delta {
                        StreamDelta::Text(text) => json!({ "content": text }),
                        StreamDelta::Thinking(thought) => json!({ "reasoning_content": thought }),
                        StreamDelta::ToolCall { name, arguments } => {
                            let idx = st.tool_call_index;
                            st.tool_call_index = st.tool_call_index.saturating_add(1);
                            let args_str = serde_json::to_string(&arguments)
                                .unwrap_or_else(|_| "{}".to_owned());
                            json!({
                                "tool_calls": [{
                                    "index": idx,
                                    "id": new_id("call"),
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": args_str,
                                    }
                                }]
                            })
                        }
                    };
                    let chunk = json!({
                        "id": st.id,
                        "object": "chat.completion.chunk",
                        "created": st.created,
                        "model": st.model,
                        "choices": [{
                            "index": 0,
                            "delta": delta_json,
                            "finish_reason": Value::Null,
                        }],
                    });
                    st.pending
                        .push_back(Event::default().data(chunk.to_string()));
                }
                Some(Gemma4StreamEvent::Progress(_)) => {}
                Some(Gemma4StreamEvent::Finished(done)) => {
                    let final_chunk = json!({
                        "id": st.id,
                        "object": "chat.completion.chunk",
                        "created": st.created,
                        "model": st.model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": done.finish_reason,
                        }],
                    });
                    st.pending
                        .push_back(Event::default().data(final_chunk.to_string()));
                    if st.include_usage {
                        let usage_chunk = json!({
                            "id": st.id,
                            "object": "chat.completion.chunk",
                            "created": st.created,
                            "model": st.model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": done.prompt_tokens,
                                "completion_tokens": done.generated_tokens,
                                "total_tokens": done.prompt_tokens.saturating_add(done.generated_tokens),
                                "prompt_tokens_details": {
                                    "cached_tokens": done.cached_prefix_tokens,
                                }
                            }
                        });
                        st.pending
                            .push_back(Event::default().data(usage_chunk.to_string()));
                    }
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.done = true;
                }
                Some(Gemma4StreamEvent::Error(err)) => {
                    let err_chunk = json!({
                        "error": {
                            "type": err.kind,
                            "message": err.message,
                        }
                    });
                    st.pending
                        .push_back(Event::default().data(err_chunk.to_string()));
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.done = true;
                }
                None => {
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.done = true;
                }
            }
        }
    });

    Ok(Sse::new(sse_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response())
}

// ---------------------------------------------------------------------------
// 2. OpenAI Legacy Completions (`POST /v1/completions`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum CompletionPrompt {
    Single(String),
    Multiple(Vec<String>),
}

/// Request body for legacy OpenAI `POST /v1/completions` on Gemma 4.
#[derive(Debug, Deserialize)]
pub struct Gemma4OpenAiCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: CompletionPrompt,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    n: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
}

/// Handles `POST /v1/completions` on Gemma 4 (JSON + streaming SSE).
pub async fn handle_completions(
    state: Gemma4AppState,
    headers: HeaderMap,
    req: Gemma4OpenAiCompletionRequest,
) -> Result<Response, Gemma4ApiError> {
    if let Some(n) = req.n
        && n != 1
    {
        return Err(Gemma4ApiError::bad_request("only `n = 1` is supported"));
    }
    let prompt_text = match req.prompt {
        CompletionPrompt::Single(s) => s,
        CompletionPrompt::Multiple(mut v) if v.len() == 1 => v.remove(0),
        CompletionPrompt::Multiple(_) => {
            return Err(Gemma4ApiError::bad_request(
                "batch prompt arrays with length != 1 are not supported",
            ));
        }
    };
    if prompt_text.is_empty() || prompt_text.len() > MAX_COMPLETION_PROMPT_BYTES {
        return Err(Gemma4ApiError::bad_request(format!(
            "prompt must be 1..={MAX_COMPLETION_PROMPT_BYTES} bytes"
        )));
    }

    let model_id = state.resolve_model_id(req.model.as_deref())?;
    let keep_alive = parse_keep_alive_header(&headers);
    let stops = parse_stop_spec(req.stop)?;
    let options = build_generation_options(
        req.max_tokens,
        DEFAULT_COMPLETION_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        stops,
    )?;

    let cancel = Arc::new(AtomicBool::new(false));
    let guard = Gemma4RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics));
    let rx = state
        .executor
        .start_completion_stream(Gemma4CompletionInput {
            model_id: model_id.clone(),
            keep_alive,
            prompt: prompt_text,
            options,
            seed: req.seed,
            cancel,
        })
        .await?;

    let id = new_id("cmpl");
    let created = unix_timestamp();

    if !req.stream {
        let done = collect_stream_result(rx, state.shutdown.subscribe(), guard).await?;
        return Ok(Json(json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "text": done.text,
                "finish_reason": done.finish_reason,
            }],
            "usage": {
                "prompt_tokens": done.prompt_tokens,
                "completion_tokens": done.generated_tokens,
                "total_tokens": done.prompt_tokens.saturating_add(done.generated_tokens),
            }
        }))
        .into_response());
    }

    let shutdown_rx = state.shutdown.subscribe();
    struct CompletionStreamState {
        rx: mpsc::Receiver<Gemma4StreamEvent>,
        shutdown_rx: watch::Receiver<bool>,
        _guard: Gemma4RequestGuard,
        pending: VecDeque<Event>,
        id: String,
        model: String,
        created: u64,
        done: bool,
    }

    let init = CompletionStreamState {
        rx,
        shutdown_rx,
        _guard: guard,
        pending: VecDeque::new(),
        id,
        model: model_id,
        created,
        done: false,
    };

    let sse_stream = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.done {
                return None;
            }
            let next_ev = tokio::select! {
                biased;
                _ = tensa_server::wait_shutdown_rx(&mut st.shutdown_rx) => {
                    return None;
                }
                ev = st.rx.recv() => ev,
            };
            match next_ev {
                Some(Gemma4StreamEvent::Delta(StreamDelta::Text(text))) => {
                    let chunk = json!({
                        "id": st.id,
                        "object": "text_completion",
                        "created": st.created,
                        "model": st.model,
                        "choices": [{
                            "index": 0,
                            "text": text,
                            "finish_reason": Value::Null,
                        }],
                    });
                    st.pending
                        .push_back(Event::default().data(chunk.to_string()));
                }
                Some(Gemma4StreamEvent::Delta(_) | Gemma4StreamEvent::Progress(_)) => {}
                Some(Gemma4StreamEvent::Finished(done)) => {
                    let final_chunk = json!({
                        "id": st.id,
                        "object": "text_completion",
                        "created": st.created,
                        "model": st.model,
                        "choices": [{
                            "index": 0,
                            "text": "",
                            "finish_reason": done.finish_reason,
                        }],
                    });
                    st.pending
                        .push_back(Event::default().data(final_chunk.to_string()));
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.done = true;
                }
                Some(Gemma4StreamEvent::Error(err)) => {
                    st.pending.push_back(
                        Event::default().data(
                            json!({ "error": { "type": err.kind, "message": err.message } })
                                .to_string(),
                        ),
                    );
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.done = true;
                }
                None => {
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.done = true;
                }
            }
        }
    });

    Ok(Sse::new(sse_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response())
}

// ---------------------------------------------------------------------------
// 3. OpenAI Responses API (`POST /v1/responses`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesInput {
    Text(String),
    Items(Vec<ResponsesInputItem>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesContent {
    Text(String),
    Parts(Vec<ResponsesContentPart>),
}

#[derive(Debug, Deserialize)]
struct ResponsesContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<OpenAiImageUrl>,
}

#[derive(Debug, Deserialize)]
struct ResponsesInputItem {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    content: Option<ResponsesContent>,
    #[serde(default)]
    call_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<Value>,
    #[serde(default)]
    output: Option<ResponsesContent>,
}

#[derive(Debug, Deserialize)]
struct ResponsesReasoning {
    #[serde(default)]
    effort: Option<String>,
}

/// Request body for OpenAI Responses API (`POST /v1/responses`) on Gemma 4.
#[derive(Debug, Deserialize)]
pub struct Gemma4ResponsesRequest {
    #[serde(default)]
    model: Option<String>,
    input: ResponsesInput,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    tools: Vec<OpenAiToolDef>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
}

fn convert_responses_content(
    content: ResponsesContent,
    image_count: &mut usize,
) -> Result<(Vec<ContentPart>, String), Gemma4ApiError> {
    let mut parts = Vec::new();
    let mut plain = String::new();
    match content {
        ResponsesContent::Text(s) => {
            if !s.is_empty() {
                plain.push_str(&s);
                parts.push(ContentPart::Text(s));
            }
        }
        ResponsesContent::Parts(raw) => {
            if raw.len() > MAX_CONTENT_PARTS {
                return Err(Gemma4ApiError::bad_request(format!(
                    "at most {MAX_CONTENT_PARTS} content parts are accepted"
                )));
            }
            for p in raw {
                match p.kind.as_str() {
                    "input_text" | "output_text" | "text" => {
                        if let Some(t) = p.text
                            && !t.is_empty()
                        {
                            plain.push_str(&t);
                            parts.push(ContentPart::Text(t));
                        }
                    }
                    "input_image" | "image_url" => {
                        let url = match p.image_url {
                            Some(OpenAiImageUrl::Url(u)) => u,
                            Some(OpenAiImageUrl::Object { url }) => url,
                            None => {
                                return Err(Gemma4ApiError::bad_request(
                                    "input_image item missing `image_url`",
                                ));
                            }
                        };
                        parts.push(ContentPart::Image(validate_inline_image(
                            &url,
                            image_count,
                        )?));
                    }
                    other => {
                        return Err(Gemma4ApiError::bad_request(format!(
                            "unsupported responses content part `{other}`"
                        )));
                    }
                }
            }
        }
    }
    Ok((parts, plain))
}

fn convert_responses_input(
    instructions: Option<String>,
    input: ResponsesInput,
) -> Result<Vec<ChatMessage>, Gemma4ApiError> {
    let mut messages = Vec::new();
    if let Some(inst) = instructions
        && !inst.trim().is_empty()
    {
        messages.push(ChatMessage {
            role: "system".to_owned(),
            content: ChatContent::Text(inst),
        });
    }
    let mut image_count = 0_usize;
    let mut call_id_to_name = std::collections::HashMap::<String, String>::new();

    match input {
        ResponsesInput::Text(text) => {
            messages.push(ChatMessage {
                role: "user".to_owned(),
                content: ChatContent::Text(text),
            });
        }
        ResponsesInput::Items(items) => {
            if items.is_empty() || items.len() > MAX_CHAT_MESSAGES {
                return Err(Gemma4ApiError::bad_request(format!(
                    "input items length must be 1..={MAX_CHAT_MESSAGES}"
                )));
            }
            for item in items {
                let kind = item.kind.as_deref().unwrap_or("message");
                match kind {
                    "message" => {
                        let role = match item.role.as_deref().unwrap_or("user") {
                            "system" | "developer" => "system",
                            "user" => "user",
                            "assistant" | "model" => "model",
                            other => {
                                return Err(Gemma4ApiError::bad_request(format!(
                                    "unsupported responses role `{other}`"
                                )));
                            }
                        };
                        let parts = match item.content {
                            Some(c) => convert_responses_content(c, &mut image_count)?.0,
                            None => Vec::new(),
                        };
                        messages.push(ChatMessage {
                            role: role.to_owned(),
                            content: ChatContent::Parts(parts),
                        });
                    }
                    "function_call" => {
                        let name = item.name.ok_or_else(|| {
                            Gemma4ApiError::bad_request("function_call item missing `name`")
                        })?;
                        if !is_valid_tool_name(&name) {
                            return Err(Gemma4ApiError::bad_request(format!(
                                "invalid function_call name `{name}`"
                            )));
                        }
                        if let Some(cid) = item.call_id {
                            call_id_to_name.insert(cid, name.clone());
                        }
                        let args = match item.arguments {
                            Some(Value::String(s)) => serde_json::from_str::<Value>(&s)
                                .unwrap_or_else(|_| Value::Object(serde_json::Map::new())),
                            Some(other) => other,
                            None => Value::Object(serde_json::Map::new()),
                        };
                        let mut parts = Vec::new();
                        append_native_tool_call(&mut parts, &name, &args);
                        messages.push(ChatMessage {
                            role: "model".to_owned(),
                            content: ChatContent::Parts(parts),
                        });
                    }
                    "function_call_output" => {
                        let fn_name = item
                            .name
                            .as_deref()
                            .or_else(|| {
                                item.call_id
                                    .as_deref()
                                    .and_then(|id| call_id_to_name.get(id).map(String::as_str))
                            })
                            .unwrap_or("tool");
                        if !is_valid_tool_name(fn_name) {
                            return Err(Gemma4ApiError::bad_request(format!(
                                "invalid function_call_output name `{fn_name}`"
                            )));
                        }
                        let plain = match item.output {
                            Some(c) => convert_responses_content(c, &mut image_count)?.1,
                            None => String::new(),
                        };
                        let mut parts = Vec::new();
                        append_native_tool_response(&mut parts, fn_name, &plain);
                        messages.push(ChatMessage {
                            role: "user".to_owned(),
                            content: ChatContent::Parts(parts),
                        });
                    }
                    other => {
                        return Err(Gemma4ApiError::bad_request(format!(
                            "unsupported responses input item type `{other}`"
                        )));
                    }
                }
            }
        }
    }

    Ok(messages)
}

fn build_responses_object(
    response_id: &str,
    model_id: &str,
    created: u64,
    done: &GenerationResult,
    msg_item_id: Option<&str>,
    emitted_calls: &[(String, String)],
) -> Value {
    let mut output = Vec::new();
    if !done.thinking.is_empty() {
        output.push(json!({
            "id": new_id("rs"),
            "type": "reasoning",
            "status": "completed",
            "summary": [{
                "type": "summary_text",
                "text": done.thinking,
            }],
        }));
    }
    if !done.text.is_empty() || done.tool_calls.is_empty() {
        let mid = msg_item_id.map_or_else(|| new_id("msg"), str::to_owned);
        output.push(json!({
            "id": mid,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": done.text,
                "annotations": [],
            }],
        }));
    }
    for (idx, tc) in done.tool_calls.iter().enumerate() {
        let args_str = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
        let (fc_id, call_id) = emitted_calls
            .get(idx)
            .cloned()
            .unwrap_or_else(|| (new_id("fc"), new_id("call")));
        output.push(json!({
            "id": fc_id,
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": tc.name,
            "arguments": args_str,
        }));
    }

    json!({
        "id": response_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "model": model_id,
        "output": output,
        "output_text": done.text,
        "usage": {
            "input_tokens": done.prompt_tokens,
            "input_tokens_details": {
                "cached_tokens": done.cached_prefix_tokens,
            },
            "output_tokens": done.generated_tokens,
            "total_tokens": done.prompt_tokens.saturating_add(done.generated_tokens),
        }
    })
}

/// Handles OpenAI Responses API (`POST /v1/responses`) on Gemma 4 (JSON + streaming SSE).
pub async fn handle_responses(
    state: Gemma4AppState,
    headers: HeaderMap,
    req: Gemma4ResponsesRequest,
) -> Result<Response, Gemma4ApiError> {
    let model_id = state.resolve_model_id(req.model.as_deref())?;
    let keep_alive = parse_keep_alive_header(&headers);
    let enable_thinking = resolve_openai_thinking(
        None,
        req.reasoning.as_ref().and_then(|r| r.effort.as_deref()),
    )?;
    let stops = parse_stop_spec(req.stop)?;
    let options = build_generation_options(
        req.max_output_tokens,
        DEFAULT_CHAT_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        stops,
    )?;

    let mut messages = convert_responses_input(req.instructions, req.input)?;
    let mut tools = convert_openai_tools(req.tools)?;
    let tool_choice = parse_openai_tool_choice(req.tool_choice)?;
    apply_tool_choice(&tool_choice, &mut tools, &mut messages)?;

    let cancel = Arc::new(AtomicBool::new(false));
    let guard = Gemma4RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics));
    let rx = state
        .executor
        .start_chat_stream(Gemma4ChatInput {
            response_format: ResponseFormat::Text,
            model_id: model_id.clone(),
            keep_alive,
            messages,
            tools,
            enable_thinking,
            options,
            seed: req.seed,
            cancel,
        })
        .await?;

    let response_id = new_id("resp");
    let created = unix_timestamp();

    if !req.stream {
        let done = collect_stream_result(rx, state.shutdown.subscribe(), guard).await?;
        return Ok(Json(build_responses_object(
            &response_id,
            &model_id,
            created,
            &done,
            None,
            &[],
        ))
        .into_response());
    }

    let shutdown_rx = state.shutdown.subscribe();
    struct ResponsesStreamState {
        rx: mpsc::Receiver<Gemma4StreamEvent>,
        shutdown_rx: watch::Receiver<bool>,
        _guard: Gemma4RequestGuard,
        pending: VecDeque<Event>,
        response_id: String,
        model_id: String,
        created: u64,
        msg_item_id: String,
        emitted_calls: Vec<(String, String)>,
        sent_created: bool,
        done: bool,
    }

    let init = ResponsesStreamState {
        rx,
        shutdown_rx,
        _guard: guard,
        pending: VecDeque::new(),
        response_id,
        model_id,
        created,
        msg_item_id: new_id("msg"),
        emitted_calls: Vec::new(),
        sent_created: false,
        done: false,
    };

    let sse_stream = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.done {
                return None;
            }
            if !st.sent_created {
                st.sent_created = true;
                let created_ev = json!({
                    "type": "response.created",
                    "response": {
                        "id": st.response_id,
                        "object": "response",
                        "created_at": st.created,
                        "status": "in_progress",
                        "model": st.model_id,
                        "output": [],
                    }
                });
                st.pending.push_back(
                    Event::default()
                        .event("response.created")
                        .data(created_ev.to_string()),
                );
                continue;
            }

            let next_ev = tokio::select! {
                biased;
                _ = tensa_server::wait_shutdown_rx(&mut st.shutdown_rx) => {
                    return None;
                }
                ev = st.rx.recv() => ev,
            };

            match next_ev {
                Some(Gemma4StreamEvent::Delta(StreamDelta::Thinking(thought))) => {
                    let payload = json!({
                        "type": "response.reasoning_summary_text.delta",
                        "delta": thought,
                    });
                    st.pending.push_back(
                        Event::default()
                            .event("response.reasoning_summary_text.delta")
                            .data(payload.to_string()),
                    );
                }
                Some(Gemma4StreamEvent::Delta(StreamDelta::Text(text))) => {
                    let payload = json!({
                        "type": "response.output_text.delta",
                        "item_id": st.msg_item_id,
                        "delta": text,
                    });
                    st.pending.push_back(
                        Event::default()
                            .event("response.output_text.delta")
                            .data(payload.to_string()),
                    );
                }
                Some(Gemma4StreamEvent::Delta(StreamDelta::ToolCall { name, arguments })) => {
                    let args_str =
                        serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_owned());
                    let fc_id = new_id("fc");
                    let call_id = new_id("call");
                    st.emitted_calls.push((fc_id.clone(), call_id.clone()));
                    let payload = json!({
                        "type": "response.output_item.done",
                        "item": {
                            "id": fc_id,
                            "type": "function_call",
                            "status": "completed",
                            "call_id": call_id,
                            "name": name,
                            "arguments": args_str,
                        }
                    });
                    st.pending.push_back(
                        Event::default()
                            .event("response.output_item.done")
                            .data(payload.to_string()),
                    );
                }
                Some(Gemma4StreamEvent::Progress(_)) => {}
                Some(Gemma4StreamEvent::Finished(done)) => {
                    let resp_obj = build_responses_object(
                        &st.response_id,
                        &st.model_id,
                        st.created,
                        &done,
                        Some(&st.msg_item_id),
                        &st.emitted_calls,
                    );
                    let completed = json!({
                        "type": "response.completed",
                        "response": resp_obj,
                    });
                    st.pending.push_back(
                        Event::default()
                            .event("response.completed")
                            .data(completed.to_string()),
                    );
                    st.done = true;
                }
                Some(Gemma4StreamEvent::Error(err)) => {
                    let failed = json!({
                        "type": "response.failed",
                        "error": { "type": err.kind, "message": err.message },
                    });
                    st.pending.push_back(
                        Event::default()
                            .event("response.failed")
                            .data(failed.to_string()),
                    );
                    st.done = true;
                }
                None => {
                    st.done = true;
                }
            }
        }
    });

    Ok(Sse::new(sse_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response())
}

// ---------------------------------------------------------------------------
// 4. Anthropic Messages API (`POST /v1/messages` & `/v1/messages/count_tokens`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicTextBlock {
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicImageSource {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    media_type: Option<String>,
    #[serde(default)]
    data: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicContentBlock {
    Text {
        text: String,
    },
    Thinking {
        #[allow(dead_code)]
        thinking: String,
    },
    RedactedThinking {},
    ToolUse {
        id: String,
        name: String,
        #[serde(default)]
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<AnthropicToolResultContent>,
    },
    Image {
        source: AnthropicImageSource,
    },
    #[serde(other)]
    Unsupported,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: AnthropicContent,
}

#[derive(Debug, Deserialize)]
struct AnthropicToolDef {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    kind: String,
}

/// Request body for Anthropic `POST /v1/messages` on Gemma 4.
#[derive(Debug, Deserialize)]
pub struct Gemma4AnthropicMessagesRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    tools: Vec<AnthropicToolDef>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    stream: bool,
}

/// Request body for Anthropic `POST /v1/messages/count_tokens` on Gemma 4.
#[derive(Debug, Deserialize)]
pub struct Gemma4AnthropicCountTokensRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    tools: Vec<AnthropicToolDef>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
}

fn resolve_anthropic_thinking(
    cfg: Option<&AnthropicThinkingConfig>,
) -> Result<bool, Gemma4ApiError> {
    match cfg.map(|c| c.kind.as_str()) {
        None | Some("enabled" | "adaptive") => Ok(true),
        Some("disabled") => Ok(false),
        Some(other) => Err(Gemma4ApiError::bad_request(format!(
            "unsupported Anthropic thinking.type `{other}`"
        ))),
    }
}

fn parse_anthropic_tool_choice(raw: Option<Value>) -> Result<ResolvedToolChoice, Gemma4ApiError> {
    let Some(val) = raw else {
        return Ok(ResolvedToolChoice::Auto);
    };
    let Some(obj) = val.as_object() else {
        return Err(Gemma4ApiError::bad_request(
            "Anthropic tool_choice must be an object",
        ));
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("auto") => Ok(ResolvedToolChoice::Auto),
        Some("none") => Ok(ResolvedToolChoice::None),
        Some("any") => Ok(ResolvedToolChoice::Required),
        Some("tool") => {
            let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
                Gemma4ApiError::bad_request("tool_choice.type=`tool` needs `name`")
            })?;
            if !is_valid_tool_name(name) {
                return Err(Gemma4ApiError::bad_request(format!(
                    "invalid tool_choice name `{name}`"
                )));
            }
            Ok(ResolvedToolChoice::Named(name.to_owned()))
        }
        other => Err(Gemma4ApiError::bad_request(format!(
            "unsupported Anthropic tool_choice type `{other:?}`"
        ))),
    }
}

fn convert_anthropic_tools(
    raw_tools: Vec<AnthropicToolDef>,
) -> Result<Vec<ToolDefinition>, Gemma4ApiError> {
    if raw_tools.len() > MAX_TOOLS {
        return Err(Gemma4ApiError::bad_request(format!(
            "at most {MAX_TOOLS} tools are accepted"
        )));
    }
    let mut out = Vec::with_capacity(raw_tools.len());
    for t in raw_tools {
        if !is_valid_tool_name(&t.name) {
            return Err(Gemma4ApiError::bad_request(format!(
                "invalid tool name `{}`",
                t.name
            )));
        }
        out.push(ToolDefinition {
            name: t.name,
            description: t.description.unwrap_or_default(),
            parameters: t.input_schema,
        });
    }
    Ok(out)
}

fn convert_anthropic_messages(
    system: Option<AnthropicSystem>,
    raw_messages: Vec<AnthropicMessage>,
) -> Result<Vec<ChatMessage>, Gemma4ApiError> {
    if raw_messages.is_empty() || raw_messages.len() > MAX_CHAT_MESSAGES {
        return Err(Gemma4ApiError::bad_request(format!(
            "messages length must be 1..={MAX_CHAT_MESSAGES}"
        )));
    }

    let mut out = Vec::with_capacity(raw_messages.len() + 1);
    if let Some(sys) = system {
        let sys_text = match sys {
            AnthropicSystem::Text(s) => s,
            AnthropicSystem::Blocks(blocks) => {
                if blocks.len() > MAX_CONTENT_PARTS {
                    return Err(Gemma4ApiError::bad_request(format!(
                        "at most {MAX_CONTENT_PARTS} system blocks are accepted"
                    )));
                }
                blocks
                    .into_iter()
                    .map(|b| b.text)
                    .collect::<Vec<_>>()
                    .join("\n")
            }
        };
        if !sys_text.trim().is_empty() {
            out.push(ChatMessage {
                role: "system".to_owned(),
                content: ChatContent::Text(sys_text),
            });
        }
    }

    let mut call_id_to_name = std::collections::HashMap::<String, String>::new();
    let mut image_count = 0_usize;

    for msg in raw_messages {
        let role = match msg.role.as_str() {
            "user" => "user",
            "assistant" => "model",
            other => {
                return Err(Gemma4ApiError::bad_request(format!(
                    "unsupported Anthropic role `{other}`"
                )));
            }
        };
        let mut parts = Vec::new();
        match msg.content {
            AnthropicContent::Text(s) => {
                if !s.is_empty() {
                    parts.push(ContentPart::Text(s));
                }
            }
            AnthropicContent::Blocks(blocks) => {
                if blocks.len() > MAX_CONTENT_PARTS {
                    return Err(Gemma4ApiError::bad_request(format!(
                        "at most {MAX_CONTENT_PARTS} content blocks are accepted per message"
                    )));
                }
                for block in blocks {
                    match block {
                        AnthropicContentBlock::Text { text } => {
                            if !text.is_empty() {
                                parts.push(ContentPart::Text(text));
                            }
                        }
                        AnthropicContentBlock::Thinking { .. }
                        | AnthropicContentBlock::RedactedThinking {} => {}
                        AnthropicContentBlock::ToolUse { id, name, input } => {
                            if !is_valid_tool_name(&name) {
                                return Err(Gemma4ApiError::bad_request(format!(
                                    "invalid tool_use name `{name}`"
                                )));
                            }
                            call_id_to_name.insert(id, name.clone());
                            append_native_tool_call(&mut parts, &name, &input);
                        }
                        AnthropicContentBlock::ToolResult {
                            tool_use_id,
                            content,
                        } => {
                            let fn_name = call_id_to_name
                                .get(&tool_use_id)
                                .map_or("tool", String::as_str);
                            let text = match content {
                                None => String::new(),
                                Some(AnthropicToolResultContent::Text(s)) => s,
                                Some(AnthropicToolResultContent::Blocks(bs)) => {
                                    if bs.len() > MAX_CONTENT_PARTS {
                                        return Err(Gemma4ApiError::bad_request(format!(
                                            "at most {MAX_CONTENT_PARTS} tool_result blocks are \
                                             accepted"
                                        )));
                                    }
                                    bs.into_iter()
                                        .map(|b| b.text)
                                        .collect::<Vec<_>>()
                                        .join("\n")
                                }
                            };
                            append_native_tool_response(&mut parts, fn_name, &text);
                        }
                        AnthropicContentBlock::Image { source } => {
                            if source.kind != "base64" {
                                return Err(Gemma4ApiError::bad_request(
                                    "only `base64` Anthropic image sources are supported",
                                ));
                            }
                            let data = source.data.ok_or_else(|| {
                                Gemma4ApiError::bad_request("image source missing `data`")
                            })?;
                            let media = source.media_type.as_deref().unwrap_or("image/png").trim();
                            if !matches!(
                                media,
                                "image/png" | "image/jpeg" | "image/webp" | "image/gif"
                            ) {
                                return Err(Gemma4ApiError::bad_request(format!(
                                    "unsupported Anthropic image media_type `{media}`"
                                )));
                            }
                            let uri = format!("data:{media};base64,{data}");
                            parts.push(ContentPart::Image(validate_inline_image(
                                &uri,
                                &mut image_count,
                            )?));
                        }
                        AnthropicContentBlock::Unsupported => {}
                    }
                }
            }
        }
        out.push(ChatMessage {
            role: role.to_owned(),
            content: ChatContent::Parts(parts),
        });
    }

    Ok(out)
}

fn anthropic_stop_reason(done: &GenerationResult) -> (&'static str, Option<&str>) {
    if done.finish_reason == "tool_calls" {
        ("tool_use", None)
    } else if done.finish_reason == "length" {
        ("max_tokens", None)
    } else if let Some(ref seq) = done.matched_stop {
        ("stop_sequence", Some(seq.as_str()))
    } else {
        ("end_turn", None)
    }
}

/// Handles Anthropic `POST /v1/messages/count_tokens` on Gemma 4.
pub async fn handle_anthropic_count_tokens(
    state: Gemma4AppState,
    headers: HeaderMap,
    req: Gemma4AnthropicCountTokensRequest,
) -> Result<Response, Gemma4ApiError> {
    let model_id = state.resolve_model_id(req.model.as_deref())?;
    let keep_alive = parse_keep_alive_header(&headers);
    let enable_thinking = resolve_anthropic_thinking(req.thinking.as_ref())?;
    let mut messages = convert_anthropic_messages(req.system, req.messages)?;
    let mut tools = convert_anthropic_tools(req.tools)?;
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice)?;
    apply_tool_choice(&tool_choice, &mut tools, &mut messages)?;

    let count = state
        .executor
        .count_chat_tokens(model_id, keep_alive, messages, tools, enable_thinking)
        .await?;

    Ok(Json(json!({ "input_tokens": count })).into_response())
}

/// Handles Anthropic `POST /v1/messages` on Gemma 4 (JSON + streaming SSE).
pub async fn handle_anthropic_messages(
    state: Gemma4AppState,
    headers: HeaderMap,
    req: Gemma4AnthropicMessagesRequest,
) -> Result<Response, Gemma4ApiError> {
    let model_id = state.resolve_model_id(req.model.as_deref())?;
    let keep_alive = parse_keep_alive_header(&headers);
    let enable_thinking = resolve_anthropic_thinking(req.thinking.as_ref())?;
    let stops = parse_stop_spec(req.stop_sequences.map(StopSpec::Multiple))?;
    let options = build_generation_options(
        req.max_tokens,
        DEFAULT_CHAT_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        stops,
    )?;

    let mut messages = convert_anthropic_messages(req.system, req.messages)?;
    let mut tools = convert_anthropic_tools(req.tools)?;
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice)?;
    apply_tool_choice(&tool_choice, &mut tools, &mut messages)?;

    let cancel = Arc::new(AtomicBool::new(false));
    let guard = Gemma4RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics));
    let rx = state
        .executor
        .start_chat_stream(Gemma4ChatInput {
            response_format: ResponseFormat::Text,
            model_id: model_id.clone(),
            keep_alive,
            messages,
            tools,
            enable_thinking,
            options,
            seed: None,
            cancel,
        })
        .await?;

    let msg_id = new_id("msg");

    if !req.stream {
        let done = collect_stream_result(rx, state.shutdown.subscribe(), guard).await?;
        let mut content = Vec::new();
        if !done.thinking.is_empty() {
            content.push(json!({
                "type": "thinking",
                "thinking": done.thinking,
            }));
        }
        if !done.text.is_empty() || done.tool_calls.is_empty() {
            content.push(json!({
                "type": "text",
                "text": done.text,
            }));
        }
        for tc in &done.tool_calls {
            content.push(json!({
                "type": "tool_use",
                "id": new_id("toolu"),
                "name": tc.name,
                "input": tc.arguments,
            }));
        }
        let (stop_reason, stop_seq) = anthropic_stop_reason(&done);
        return Ok(Json(json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq,
            "usage": {
                "input_tokens": done.prompt_tokens,
                "cache_read_input_tokens": done.cached_prefix_tokens,
                "output_tokens": done.generated_tokens,
            }
        }))
        .into_response());
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum OpenBlock {
        Thinking,
        Text,
    }

    struct AnthropicStreamState {
        rx: mpsc::Receiver<Gemma4StreamEvent>,
        shutdown_rx: watch::Receiver<bool>,
        _guard: Gemma4RequestGuard,
        pending: VecDeque<Event>,
        msg_id: String,
        model_id: String,
        sent_start: bool,
        block_index: usize,
        open_block: Option<OpenBlock>,
        done: bool,
    }

    impl AnthropicStreamState {
        fn close_open_block(&mut self) {
            if self.open_block.take().is_some() {
                let stop_ev = json!({
                    "type": "content_block_stop",
                    "index": self.block_index,
                });
                self.pending.push_back(
                    Event::default()
                        .event("content_block_stop")
                        .data(stop_ev.to_string()),
                );
                self.block_index = self.block_index.saturating_add(1);
            }
        }

        fn ensure_block(&mut self, kind: OpenBlock) {
            if self.open_block == Some(kind) {
                return;
            }
            self.close_open_block();
            let block_json = match kind {
                OpenBlock::Thinking => json!({ "type": "thinking", "thinking": "" }),
                OpenBlock::Text => json!({ "type": "text", "text": "" }),
            };
            let start_ev = json!({
                "type": "content_block_start",
                "index": self.block_index,
                "content_block": block_json,
            });
            self.pending.push_back(
                Event::default()
                    .event("content_block_start")
                    .data(start_ev.to_string()),
            );
            self.open_block = Some(kind);
        }
    }

    let init = AnthropicStreamState {
        rx,
        shutdown_rx: state.shutdown.subscribe(),
        _guard: guard,
        pending: VecDeque::new(),
        msg_id,
        model_id,
        sent_start: false,
        block_index: 0,
        open_block: None,
        done: false,
    };

    let sse_stream = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.done {
                return None;
            }
            if !st.sent_start {
                st.sent_start = true;
                let start_ev = json!({
                    "type": "message_start",
                    "message": {
                        "id": st.msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": st.model_id,
                        "content": [],
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": {
                            "input_tokens": 0,
                            "output_tokens": 0,
                        }
                    }
                });
                st.pending.push_back(
                    Event::default()
                        .event("message_start")
                        .data(start_ev.to_string()),
                );
                continue;
            }

            let next_ev = tokio::select! {
                biased;
                _ = tensa_server::wait_shutdown_rx(&mut st.shutdown_rx) => {
                    return None;
                }
                ev = st.rx.recv() => ev,
            };

            match next_ev {
                Some(Gemma4StreamEvent::Delta(StreamDelta::Thinking(thought))) => {
                    st.ensure_block(OpenBlock::Thinking);
                    let delta_ev = json!({
                        "type": "content_block_delta",
                        "index": st.block_index,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": thought,
                        }
                    });
                    st.pending.push_back(
                        Event::default()
                            .event("content_block_delta")
                            .data(delta_ev.to_string()),
                    );
                }
                Some(Gemma4StreamEvent::Delta(StreamDelta::Text(text))) => {
                    st.ensure_block(OpenBlock::Text);
                    let delta_ev = json!({
                        "type": "content_block_delta",
                        "index": st.block_index,
                        "delta": {
                            "type": "text_delta",
                            "text": text,
                        }
                    });
                    st.pending.push_back(
                        Event::default()
                            .event("content_block_delta")
                            .data(delta_ev.to_string()),
                    );
                }
                Some(Gemma4StreamEvent::Delta(StreamDelta::ToolCall { name, arguments })) => {
                    st.close_open_block();
                    let idx = st.block_index;
                    let args_str =
                        serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_owned());
                    let start_ev = json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": new_id("toolu"),
                            "name": name,
                            "input": {},
                        }
                    });
                    let delta_ev = json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": args_str,
                        }
                    });
                    let stop_ev = json!({
                        "type": "content_block_stop",
                        "index": idx,
                    });
                    st.pending.push_back(
                        Event::default()
                            .event("content_block_start")
                            .data(start_ev.to_string()),
                    );
                    st.pending.push_back(
                        Event::default()
                            .event("content_block_delta")
                            .data(delta_ev.to_string()),
                    );
                    st.pending.push_back(
                        Event::default()
                            .event("content_block_stop")
                            .data(stop_ev.to_string()),
                    );
                    st.block_index = st.block_index.saturating_add(1);
                }
                Some(Gemma4StreamEvent::Progress(_)) => {}
                Some(Gemma4StreamEvent::Finished(done)) => {
                    st.close_open_block();
                    let (stop_reason, stop_seq) = anthropic_stop_reason(&done);
                    let msg_delta = json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": stop_reason,
                            "stop_sequence": stop_seq,
                        },
                        "usage": {
                            "input_tokens": done.prompt_tokens,
                            "cache_read_input_tokens": done.cached_prefix_tokens,
                            "output_tokens": done.generated_tokens,
                        }
                    });
                    st.pending.push_back(
                        Event::default()
                            .event("message_delta")
                            .data(msg_delta.to_string()),
                    );
                    st.pending.push_back(
                        Event::default()
                            .event("message_stop")
                            .data(json!({ "type": "message_stop" }).to_string()),
                    );
                    st.done = true;
                }
                Some(Gemma4StreamEvent::Error(err)) => {
                    st.close_open_block();
                    let err_ev = json!({
                        "type": "error",
                        "error": {
                            "type": err.kind,
                            "message": err.message,
                        }
                    });
                    st.pending
                        .push_back(Event::default().event("error").data(err_ev.to_string()));
                    st.done = true;
                }
                None => {
                    st.close_open_block();
                    st.pending.push_back(
                        Event::default()
                            .event("message_stop")
                            .data(json!({ "type": "message_stop" }).to_string()),
                    );
                    st.done = true;
                }
            }
        }
    });

    Ok(Sse::new(sse_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response())
}
