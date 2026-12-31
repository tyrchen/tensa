//! OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) protocol adapters for
//! Gemma 4 (`clade:DES-479`), delegating shared wire schemas, validation, JSON builders, and SSE
//! emitters to [`crate::chat_runtime::openai`].
#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::AtomicBool};

use axum::{http::HeaderMap, response::Response};
use serde_json::Value;
use tensa_gemma4::{
    ChatContent, ChatMessage, ContentPart, GenerationOptions, GenerationResult, MAX_IMAGE_CHARS,
    MAX_IMAGES, MAX_TOOLS, ResponseFormat, StreamDelta, ToolDefinition, is_valid_tool_name,
    push_native_value,
};

pub use super::anthropic::{
    Gemma4AnthropicCountTokensRequest, Gemma4AnthropicMessagesRequest,
    handle_anthropic_count_tokens, handle_anthropic_messages,
};
use super::{
    Gemma4ApiError, Gemma4AppState, Gemma4ChatInput, Gemma4CompletionInput, Gemma4StreamEvent,
};
use crate::chat_runtime::{
    ChatCompletionOutput, ChatFinishReason, ChatStreamDelta, ChatStreamEvent, ChatToolCall,
    ChatUsage, NormalizedToolDef, RequestLifecycleGuard, ResolvedToolChoice,
    keep_alive_from_headers, new_wire_id,
    openai::{
        ChatSseConfig, ChatSseUsageMode, DEFAULT_MAX_CHAT_MESSAGES, DEFAULT_MAX_CONTENT_PARTS,
        DEFAULT_MAX_STOP_BYTES, DEFAULT_MAX_STOP_SEQUENCES, OpenAiChatRequest,
        OpenAiCompletionRequest, OpenAiResponsesRequest, TextCompletionSseConfig,
        build_chat_completion_json, build_chat_completion_sse, build_responses_json,
        build_responses_sse, build_text_completion_json, build_text_completion_sse,
        collect_chat_stream_output, extract_completion_prompt, extract_image_url, json_ok,
        parse_openai_tool_choice, parse_openai_tools, resolve_enable_thinking,
        validate_message_count, validate_stop_value,
    },
    unix_timestamp,
};

/// Request body for OpenAI `POST /v1/chat/completions` on Gemma 4.
pub type Gemma4OpenAiChatRequest = OpenAiChatRequest;
/// Request body for legacy OpenAI `POST /v1/completions` on Gemma 4.
pub type Gemma4OpenAiCompletionRequest = OpenAiCompletionRequest;
/// Request body for OpenAI Responses API (`POST /v1/responses`) on Gemma 4.
pub type Gemma4ResponsesRequest = OpenAiResponsesRequest;

pub(super) const MAX_COMPLETION_PROMPT_BYTES: usize = 2 * 1024 * 1024;
pub(super) const DEFAULT_CHAT_MAX_TOKENS: usize = 2048;
pub(super) const DEFAULT_COMPLETION_MAX_TOKENS: usize = 512;
pub(super) const GEMMA4_SSE_KEEP_ALIVE_SECS: u64 = 15;

// ---------------------------------------------------------------------------
// Shared Gemma 4 domain conversion & normalization helpers
// ---------------------------------------------------------------------------

pub(super) fn map_gemma_output(done: GenerationResult) -> ChatCompletionOutput {
    let finish_reason =
        ChatFinishReason::from_wire_str(&done.finish_reason, done.matched_stop.is_some());
    let tool_calls = done
        .tool_calls
        .into_iter()
        .map(|tc| ChatToolCall {
            id: String::new(),
            name: tc.name,
            arguments: tc.arguments,
        })
        .collect();
    ChatCompletionOutput {
        text: done.text,
        reasoning: done.thinking,
        tool_calls,
        finish_reason,
        matched_stop: done.matched_stop,
        usage: ChatUsage {
            prompt_tokens: done.prompt_tokens,
            completion_tokens: done.generated_tokens,
            cached_tokens: done.cached_prefix_tokens,
        },
    }
}

pub(super) fn map_gemma_stream_event(ev: Gemma4StreamEvent) -> Option<ChatStreamEvent> {
    match ev {
        Gemma4StreamEvent::Delta(StreamDelta::Text(text)) => {
            Some(ChatStreamEvent::Delta(ChatStreamDelta::Text(text)))
        }
        Gemma4StreamEvent::Delta(StreamDelta::Thinking(thought)) => {
            Some(ChatStreamEvent::Delta(ChatStreamDelta::Reasoning(thought)))
        }
        Gemma4StreamEvent::Delta(StreamDelta::ToolCall { name, arguments }) => Some(
            ChatStreamEvent::Delta(ChatStreamDelta::ToolCall(ChatToolCall {
                id: String::new(),
                name,
                arguments,
            })),
        ),
        Gemma4StreamEvent::Progress(_) => None,
        Gemma4StreamEvent::Finished(done) => Some(ChatStreamEvent::Done(map_gemma_output(done))),
        Gemma4StreamEvent::Error(err) => Some(ChatStreamEvent::Error(err)),
    }
}

pub(super) fn to_gemma_tools(defs: Vec<NormalizedToolDef>) -> Vec<ToolDefinition> {
    defs.into_iter()
        .map(|d| ToolDefinition {
            name: d.name,
            description: d.description,
            parameters: d.parameters,
        })
        .collect()
}

pub(super) fn validate_inline_image(
    raw: &str,
    image_count: &mut usize,
) -> Result<String, Gemma4ApiError> {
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

pub(super) fn build_generation_options(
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

pub(super) fn append_native_tool_call(parts: &mut Vec<ContentPart>, name: &str, args: &Value) {
    parts.push(ContentPart::Control("<|tool_call>".to_owned()));
    parts.push(ContentPart::Text(format!("call:{name}")));
    push_native_value(parts, args);
    parts.push(ContentPart::Control("<tool_call|>".to_owned()));
}

pub(super) fn append_native_tool_response(parts: &mut Vec<ContentPart>, name: &str, content: &str) {
    parts.push(ContentPart::Control("<|tool_response>".to_owned()));
    parts.push(ContentPart::Text(format!("response:{name}{{result:")));
    let val = serde_json::from_str::<Value>(content)
        .unwrap_or_else(|_| Value::String(content.to_owned()));
    push_native_value(parts, &val);
    parts.push(ContentPart::Text("}".to_owned()));
    parts.push(ContentPart::Control("<tool_response|>".to_owned()));
}

pub(super) fn apply_tool_choice(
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

fn convert_content_value(
    content: Option<&Value>,
    image_count: &mut usize,
) -> Result<(Vec<ContentPart>, String), Gemma4ApiError> {
    let mut parts = Vec::new();
    let mut plain = String::new();
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => {
            if !s.is_empty() {
                plain.push_str(s);
                parts.push(ContentPart::Text(s.clone()));
            }
        }
        Some(Value::Array(raw_parts)) => {
            if raw_parts.len() > DEFAULT_MAX_CONTENT_PARTS {
                return Err(Gemma4ApiError::bad_request(format!(
                    "at most {DEFAULT_MAX_CONTENT_PARTS} content parts are accepted per message"
                )));
            }
            for part in raw_parts {
                let kind = part
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Gemma4ApiError::bad_request("content part missing `type`"))?;
                match kind {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = part.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            plain.push_str(t);
                            parts.push(ContentPart::Text(t.to_owned()));
                        }
                    }
                    "image_url" | "input_image" => {
                        let url = part
                            .get("image_url")
                            .and_then(extract_image_url)
                            .ok_or_else(|| {
                                Gemma4ApiError::bad_request(
                                    "image_url part missing `image_url.url`",
                                )
                            })?;
                        parts.push(ContentPart::Image(validate_inline_image(url, image_count)?));
                    }
                    other => {
                        return Err(Gemma4ApiError::bad_request(format!(
                            "unsupported content part type `{other}`"
                        )));
                    }
                }
            }
        }
        Some(_) => {
            return Err(Gemma4ApiError::bad_request(
                "message content must be a string or content part array",
            ));
        }
    }
    Ok((parts, plain))
}

fn convert_openai_messages(raw_messages: &[Value]) -> Result<Vec<ChatMessage>, Gemma4ApiError> {
    validate_message_count(raw_messages.len(), DEFAULT_MAX_CHAT_MESSAGES)?;
    let mut call_id_to_name = std::collections::HashMap::<String, String>::new();
    let mut image_count = 0_usize;
    let mut out = Vec::with_capacity(raw_messages.len());

    for msg in raw_messages {
        let role_str = msg
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| Gemma4ApiError::bad_request("message missing string `role`"))?;
        let role = match role_str {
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

        let (mut parts, plain_text_buf) =
            convert_content_value(msg.get("content"), &mut image_count)?;

        if role == "tool" {
            let fn_name = msg
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| {
                    msg.get("tool_call_id")
                        .and_then(Value::as_str)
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

        if role == "model"
            && let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array)
        {
            for tc in tcs {
                let f = tc.get("function").unwrap_or(tc);
                let name = f.get("name").and_then(Value::as_str).ok_or_else(|| {
                    Gemma4ApiError::bad_request("tool_call missing function name")
                })?;
                if !is_valid_tool_name(name) {
                    return Err(Gemma4ApiError::bad_request(format!(
                        "invalid tool_call function name `{name}`"
                    )));
                }
                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                    call_id_to_name.insert(id.to_owned(), name.to_owned());
                }
                let args = match f.get("arguments") {
                    Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                        .unwrap_or_else(|_| Value::Object(serde_json::Map::new())),
                    Some(other) => other.clone(),
                    None => Value::Object(serde_json::Map::new()),
                };
                append_native_tool_call(&mut parts, name, &args);
            }
        }

        out.push(ChatMessage {
            role: role.to_owned(),
            content: ChatContent::Parts(parts),
        });
    }

    Ok(out)
}

fn convert_responses_input(
    instructions: Option<String>,
    input: Value,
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
        Value::String(text) => messages.push(ChatMessage {
            role: "user".to_owned(),
            content: ChatContent::Text(text),
        }),
        Value::Array(items) => {
            validate_message_count(items.len(), DEFAULT_MAX_CHAT_MESSAGES)?;
            for item in items {
                let kind = item
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("message");
                match kind {
                    "message" => {
                        let role = match item.get("role").and_then(Value::as_str).unwrap_or("user")
                        {
                            "system" | "developer" => "system",
                            "user" => "user",
                            "assistant" | "model" => "model",
                            other => {
                                return Err(Gemma4ApiError::bad_request(format!(
                                    "unsupported responses role `{other}`"
                                )));
                            }
                        };
                        let (parts, _) =
                            convert_content_value(item.get("content"), &mut image_count)?;
                        messages.push(ChatMessage {
                            role: role.to_owned(),
                            content: ChatContent::Parts(parts),
                        });
                    }
                    "function_call" => {
                        let name = item.get("name").and_then(Value::as_str).ok_or_else(|| {
                            Gemma4ApiError::bad_request("function_call item missing `name`")
                        })?;
                        if !is_valid_tool_name(name) {
                            return Err(Gemma4ApiError::bad_request(format!(
                                "invalid function_call name `{name}`"
                            )));
                        }
                        if let Some(cid) = item.get("call_id").and_then(Value::as_str) {
                            call_id_to_name.insert(cid.to_owned(), name.to_owned());
                        }
                        let args = match item.get("arguments") {
                            Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                                .unwrap_or_else(|_| Value::Object(serde_json::Map::new())),
                            Some(other) => other.clone(),
                            None => Value::Object(serde_json::Map::new()),
                        };
                        let mut parts = Vec::new();
                        append_native_tool_call(&mut parts, name, &args);
                        messages.push(ChatMessage {
                            role: "model".to_owned(),
                            content: ChatContent::Parts(parts),
                        });
                    }
                    "function_call_output" => {
                        let fn_name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .or_else(|| {
                                item.get("call_id")
                                    .and_then(Value::as_str)
                                    .and_then(|id| call_id_to_name.get(id).map(String::as_str))
                            })
                            .unwrap_or("tool");
                        if !is_valid_tool_name(fn_name) {
                            return Err(Gemma4ApiError::bad_request(format!(
                                "invalid function_call_output name `{fn_name}`"
                            )));
                        }
                        let (_, plain) =
                            convert_content_value(item.get("output"), &mut image_count)?;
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
        _ => {
            return Err(Gemma4ApiError::bad_request(
                "input must be a string or array of items",
            ));
        }
    }

    Ok(messages)
}

// ---------------------------------------------------------------------------
// 1. OpenAI Chat Completions (`POST /v1/chat/completions`)
// ---------------------------------------------------------------------------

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
    let keep_alive = keep_alive_from_headers(&headers);
    let response_format: ResponseFormat = match req.response_format {
        None | Some(Value::Null) => ResponseFormat::default(),
        Some(v) => serde_json::from_value(v)
            .map_err(|e| Gemma4ApiError::bad_request(format!("invalid response_format: {e}")))?,
    };
    response_format
        .validate_bounds()
        .map_err(|e| Gemma4ApiError::bad_request(e.to_string()))?;
    let structured = response_format != ResponseFormat::Text;
    let enable_thinking =
        if structured && req.enable_thinking.is_none() && req.reasoning_effort.is_none() {
            false
        } else {
            resolve_enable_thinking(
                req.enable_thinking,
                req.reasoning_effort.as_deref(),
                None,
                true,
            )?
        };
    let stops = validate_stop_value(req.stop, DEFAULT_MAX_STOP_SEQUENCES, DEFAULT_MAX_STOP_BYTES)?;
    if structured && (enable_thinking || !req.tools.is_empty() || !stops.is_empty()) {
        return Err(Gemma4ApiError::bad_request(
            "JSON output excludes reasoning, tools and stop strings",
        ));
    }
    let options = build_generation_options(
        req.max_completion_tokens.or(req.max_tokens),
        DEFAULT_CHAT_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        stops,
    )?;

    let mut messages = convert_openai_messages(&req.messages)?;
    let mut tools = to_gemma_tools(parse_openai_tools(
        &req.tools,
        true,
        Some(MAX_TOOLS),
        Some(is_valid_tool_name),
    )?);
    let tool_choice = parse_openai_tool_choice(req.tool_choice, Some(is_valid_tool_name))?;
    apply_tool_choice(&tool_choice, &mut tools, &mut messages)?;

    let cancel = Arc::new(AtomicBool::new(false));
    let guard = RequestLifecycleGuard::new_cancel_on_drop(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );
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

    let completion_id = new_wire_id("chatcmpl", '_');
    let created = unix_timestamp();
    if !req.stream {
        let done = collect_chat_stream_output(
            rx,
            Some(state.shutdown.subscribe()),
            Some(guard),
            map_gemma_stream_event,
        )
        .await?;
        return Ok(json_ok(build_chat_completion_json(
            &completion_id,
            created,
            &model_id,
            &done,
            true,
            true,
        )));
    }

    let usage_mode = if req.stream_options.is_some_and(|s| s.include_usage) {
        ChatSseUsageMode::SeparateUsageChunk
    } else {
        ChatSseUsageMode::None
    };
    Ok(build_chat_completion_sse(
        ChatSseConfig {
            id: completion_id,
            model: model_id,
            created,
            emit_initial_role: true,
            usage_mode,
            include_cached_details: true,
            emit_done_on_error: true,
            keep_alive_secs: Some(GEMMA4_SSE_KEEP_ALIVE_SECS),
        },
        rx,
        Some(state.shutdown.subscribe()),
        Some(guard),
        map_gemma_stream_event,
    ))
}

// ---------------------------------------------------------------------------
// 2. OpenAI Legacy Completions (`POST /v1/completions`)
// ---------------------------------------------------------------------------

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
    let prompt_text =
        extract_completion_prompt(req.prompt, true, Some(MAX_COMPLETION_PROMPT_BYTES))?;
    let model_id = state.resolve_model_id(req.model.as_deref())?;
    let keep_alive = keep_alive_from_headers(&headers);
    let stops = validate_stop_value(req.stop, DEFAULT_MAX_STOP_SEQUENCES, DEFAULT_MAX_STOP_BYTES)?;
    let options = build_generation_options(
        req.max_tokens,
        DEFAULT_COMPLETION_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        stops,
    )?;

    let cancel = Arc::new(AtomicBool::new(false));
    let guard = RequestLifecycleGuard::new_cancel_on_drop(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );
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

    let id = new_wire_id("cmpl", '_');
    let created = unix_timestamp();
    if !req.stream {
        let done = collect_chat_stream_output(
            rx,
            Some(state.shutdown.subscribe()),
            Some(guard),
            map_gemma_stream_event,
        )
        .await?;
        return Ok(json_ok(build_text_completion_json(
            &id, created, &model_id, &done,
        )));
    }
    Ok(build_text_completion_sse(
        TextCompletionSseConfig {
            id,
            model: model_id,
            created,
            include_final_usage: false,
            emit_done_on_error: true,
            keep_alive_secs: Some(GEMMA4_SSE_KEEP_ALIVE_SECS),
        },
        rx,
        Some(state.shutdown.subscribe()),
        Some(guard),
        map_gemma_stream_event,
    ))
}

// ---------------------------------------------------------------------------
// 3. OpenAI Responses API (`POST /v1/responses`)
// ---------------------------------------------------------------------------

/// Handles OpenAI Responses API (`POST /v1/responses`) on Gemma 4 (JSON + streaming SSE).
pub async fn handle_responses(
    state: Gemma4AppState,
    headers: HeaderMap,
    req: Gemma4ResponsesRequest,
) -> Result<Response, Gemma4ApiError> {
    let model_id = state.resolve_model_id(req.model.as_deref())?;
    let keep_alive = keep_alive_from_headers(&headers);
    let enable_thinking = resolve_enable_thinking(
        None,
        req.reasoning.as_ref().and_then(|r| r.effort.as_deref()),
        None,
        true,
    )?;
    let stops = validate_stop_value(req.stop, DEFAULT_MAX_STOP_SEQUENCES, DEFAULT_MAX_STOP_BYTES)?;
    let options = build_generation_options(
        req.max_output_tokens,
        DEFAULT_CHAT_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        stops,
    )?;

    let mut messages = convert_responses_input(req.instructions, req.input)?;
    let mut tools = to_gemma_tools(parse_openai_tools(
        &req.tools,
        true,
        Some(MAX_TOOLS),
        Some(is_valid_tool_name),
    )?);
    let tool_choice = parse_openai_tool_choice(req.tool_choice, Some(is_valid_tool_name))?;
    apply_tool_choice(&tool_choice, &mut tools, &mut messages)?;

    let cancel = Arc::new(AtomicBool::new(false));
    let guard = RequestLifecycleGuard::new_cancel_on_drop(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );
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

    let response_id = new_wire_id("resp", '_');
    let created = unix_timestamp();
    if !req.stream {
        let done = collect_chat_stream_output(
            rx,
            Some(state.shutdown.subscribe()),
            Some(guard),
            map_gemma_stream_event,
        )
        .await?;
        return Ok(json_ok(build_responses_json(
            &response_id,
            &model_id,
            created,
            &done,
            None,
            &[],
            true,
        )));
    }
    Ok(build_responses_sse(
        response_id,
        model_id,
        created,
        Some(GEMMA4_SSE_KEEP_ALIVE_SECS),
        rx,
        Some(state.shutdown.subscribe()),
        Some(guard),
        map_gemma_stream_event,
    ))
}
