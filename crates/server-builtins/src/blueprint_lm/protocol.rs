//! OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic
//! (`/v1/messages`, `/v1/messages/count_tokens`) protocol handlers for declarative
//! [`tensa_model_kit::BlueprintDecoderModel`], built directly on [`crate::chat_runtime`] with
//! zero HTTP/SSE duplication.
#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::AtomicBool};

use axum::{http::HeaderMap, response::Response};
use serde_json::Value;
use tensa_model_kit::SamplerConfig;

use super::{
    BlueprintLmApiError, BlueprintLmAppState, BlueprintLmChatInput, BlueprintLmCompletionInput,
    BlueprintLmDelta, BlueprintLmGenerationOptions, BlueprintLmGenerationResult,
    BlueprintLmMessage, BlueprintLmRole, BlueprintLmStreamEvent,
};
use crate::chat_runtime::{
    ChatCompletionOutput, ChatEngineBackend, ChatStreamDelta, ChatStreamEvent, ChatUsage,
    RequestLifecycleGuard,
    anthropic::{
        AnthropicSseConfig, NormalizedAnthropicBlock, build_anthropic_count_tokens_response,
        build_anthropic_message_json, build_anthropic_messages_sse, extract_anthropic_system,
        parse_anthropic_messages, resolve_anthropic_thinking_value,
    },
    keep_alive_from_headers, new_wire_id,
    openai::{
        ChatSseConfig, ChatSseUsageMode, DEFAULT_MAX_TOKENS_CAP, TextCompletionSseConfig,
        build_chat_completion_json, build_chat_completion_sse, build_responses_json,
        build_text_completion_json, build_text_completion_sse, extract_completion_prompt,
        extract_text_content, json_ok, parse_stop_value, resolve_enable_thinking,
    },
    unix_timestamp,
};
pub use crate::chat_runtime::{
    anthropic::{AnthropicCountTokensRequest, AnthropicMessagesRequest},
    openai::{OpenAiChatRequest, OpenAiCompletionRequest, OpenAiResponsesRequest},
};

const MAX_TOKENS_LIMIT: usize = DEFAULT_MAX_TOKENS_CAP;

fn map_output(res: &BlueprintLmGenerationResult) -> ChatCompletionOutput {
    ChatCompletionOutput {
        text: res.text.clone(),
        reasoning: String::new(),
        tool_calls: Vec::new(),
        finish_reason: res.finish_reason,
        matched_stop: res.matched_stop.clone(),
        usage: ChatUsage {
            prompt_tokens: res.prompt_tokens,
            completion_tokens: res.completion_tokens,
            cached_tokens: res.cached_prompt_tokens,
        },
    }
}

fn map_stream_event(ev: BlueprintLmStreamEvent) -> Option<ChatStreamEvent> {
    match ev {
        BlueprintLmStreamEvent::Delta(BlueprintLmDelta::Text(t)) => {
            Some(ChatStreamEvent::Delta(ChatStreamDelta::Text(t)))
        }
        BlueprintLmStreamEvent::Done(done) => Some(ChatStreamEvent::Done(map_output(&done))),
        BlueprintLmStreamEvent::Error(err) => Some(ChatStreamEvent::Error(err)),
    }
}

fn build_sampler(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
) -> Result<SamplerConfig, BlueprintLmApiError> {
    let mut cfg = SamplerConfig::default();
    if let Some(t) = temperature {
        if !t.is_finite() || t < 0.0 {
            return Err(BlueprintLmApiError::bad_request(format!(
                "invalid temperature `{t}`: must be finite and >= 0"
            )));
        }
        cfg.temperature = t;
    }
    if let Some(p) = top_p {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(BlueprintLmApiError::bad_request(format!(
                "invalid top_p `{p}`: must be in (0, 1]"
            )));
        }
        cfg.top_p = p;
    }
    if let Some(k) = top_k {
        cfg.top_k = k;
    }
    if let Some(rp) = repetition_penalty {
        if !rp.is_finite() || rp <= 0.0 {
            return Err(BlueprintLmApiError::bad_request(format!(
                "invalid repetition_penalty `{rp}`: must be finite and > 0"
            )));
        }
        cfg.repetition_penalty = rp;
    }
    if let Some(s) = seed {
        cfg.seed = s;
    }
    Ok(cfg)
}

fn parse_openai_messages(raw: &[Value]) -> Result<Vec<BlueprintLmMessage>, BlueprintLmApiError> {
    if raw.is_empty() {
        return Err(BlueprintLmApiError::bad_request(
            "messages must not be empty",
        ));
    }
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        let role_str = item
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| BlueprintLmApiError::bad_request("message missing string `role`"))?;
        let role = match role_str {
            "system" | "developer" => BlueprintLmRole::System,
            "user" => BlueprintLmRole::User,
            "assistant" => BlueprintLmRole::Assistant,
            "tool" => BlueprintLmRole::Tool,
            other => {
                return Err(BlueprintLmApiError::bad_request(format!(
                    "unsupported message role `{other}`"
                )));
            }
        };
        let content = item
            .get("content")
            .map(extract_text_content)
            .unwrap_or_default();
        out.push(BlueprintLmMessage { role, content });
    }
    Ok(out)
}

fn convert_anthropic_messages(
    system: Option<&Value>,
    raw: &[Value],
) -> Result<Vec<BlueprintLmMessage>, BlueprintLmApiError> {
    let mut out = Vec::new();
    if let Some(sys) = extract_anthropic_system(system)? {
        out.push(BlueprintLmMessage::text(BlueprintLmRole::System, sys));
    }
    for m in parse_anthropic_messages(raw, false, None)? {
        let role = if m.role == "assistant" {
            BlueprintLmRole::Assistant
        } else {
            BlueprintLmRole::User
        };
        let mut text = String::new();
        for block in m.blocks {
            match block {
                NormalizedAnthropicBlock::Text(t) | NormalizedAnthropicBlock::Thinking(t) => {
                    text.push_str(&t);
                }
                NormalizedAnthropicBlock::ToolResult { content, .. } => {
                    out.push(BlueprintLmMessage::text(BlueprintLmRole::Tool, content));
                }
                NormalizedAnthropicBlock::ToolUse { .. }
                | NormalizedAnthropicBlock::ImageDataUri(_) => {}
            }
        }
        if !text.is_empty() {
            out.push(BlueprintLmMessage::text(role, text));
        }
    }
    if out.is_empty() {
        return Err(BlueprintLmApiError::bad_request(
            "messages must not be empty",
        ));
    }
    Ok(out)
}

/// Handles `POST /v1/chat/completions` for Blueprint LM.
///
/// # Errors
///
/// Returns [`BlueprintLmApiError`] on invalid payloads, overload, shutdown, or inference failure.
pub async fn handle_chat_completions(
    state: BlueprintLmAppState,
    headers: HeaderMap,
    req: OpenAiChatRequest,
) -> Result<Response, BlueprintLmApiError> {
    state.check_not_shutting_down()?;
    if req.n.is_some_and(|n| n != 1) {
        return Err(BlueprintLmApiError::bad_request(
            "only `n = 1` is supported",
        ));
    }
    let messages = parse_openai_messages(&req.messages)?;
    let enable_thinking = resolve_enable_thinking(
        req.enable_thinking,
        req.reasoning_effort.as_deref(),
        req.chat_template_kwargs.as_ref(),
        false,
    )?;
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(2048)
        .min(MAX_TOKENS_LIMIT);
    if max_tokens == 0 {
        return Err(BlueprintLmApiError::bad_request("max_tokens must be >= 1"));
    }
    let sampler = build_sampler(
        req.temperature,
        req.top_p,
        req.top_k,
        req.repetition_penalty,
        req.seed,
    )?;
    let input = BlueprintLmChatInput {
        messages,
        options: BlueprintLmGenerationOptions {
            max_tokens,
            sampler,
            stop_sequences: parse_stop_value(req.stop),
            enable_thinking,
        },
        keep_alive: keep_alive_from_headers(&headers),
    };
    let model_name = req.model.unwrap_or_else(|| state.model_id.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard = RequestLifecycleGuard::new_track_incomplete(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );
    let id = new_wire_id("chatcmpl", '-');
    let created = unix_timestamp();

    if !req.stream {
        let res = state
            .executor
            .generate_chat(input, cancel)
            .await
            .inspect_err(|_| guard.mark_failed())?;
        guard.mark_completed();
        return Ok(json_ok(build_chat_completion_json(
            &id,
            created,
            &model_name,
            &map_output(&res),
            false,
            true,
        )));
    }

    let rx = state
        .executor
        .generate_chat_stream(input, cancel)
        .await
        .inspect_err(|_| guard.mark_failed())?;
    let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
    let usage_mode = if include_usage {
        ChatSseUsageMode::SeparateUsageChunk
    } else {
        ChatSseUsageMode::InlineFinalChunk
    };
    Ok(build_chat_completion_sse(
        ChatSseConfig {
            id,
            model: model_name,
            created,
            emit_initial_role: false,
            usage_mode,
            include_cached_details: true,
            emit_done_on_error: false,
            keep_alive_secs: None,
        },
        rx,
        None,
        Some(guard),
        map_stream_event,
    ))
}

/// Handles `POST /v1/completions` for Blueprint LM.
///
/// # Errors
///
/// Returns [`BlueprintLmApiError`] on invalid payloads, shutdown, or inference failure.
pub async fn handle_completions(
    state: BlueprintLmAppState,
    headers: HeaderMap,
    req: OpenAiCompletionRequest,
) -> Result<Response, BlueprintLmApiError> {
    state.check_not_shutting_down()?;
    let prompt = extract_completion_prompt(req.prompt, false, None)?;
    let max_tokens = req.max_tokens.unwrap_or(1024).min(MAX_TOKENS_LIMIT);
    if max_tokens == 0 {
        return Err(BlueprintLmApiError::bad_request("max_tokens must be >= 1"));
    }
    let sampler = build_sampler(req.temperature, req.top_p, req.top_k, None, req.seed)?;
    let input = BlueprintLmCompletionInput {
        prompt,
        options: BlueprintLmGenerationOptions {
            max_tokens,
            sampler,
            stop_sequences: parse_stop_value(req.stop),
            enable_thinking: false,
        },
        keep_alive: keep_alive_from_headers(&headers),
    };
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard = RequestLifecycleGuard::new_track_incomplete(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );
    let id = new_wire_id("cmpl", '-');
    let created = unix_timestamp();

    if !req.stream {
        let res = state
            .executor
            .generate_completion(input, cancel)
            .await
            .inspect_err(|_| guard.mark_failed())?;
        guard.mark_completed();
        return Ok(json_ok(build_text_completion_json(
            &id,
            created,
            &model,
            &map_output(&res),
        )));
    }

    let rx = state
        .executor
        .generate_completion_stream(input, cancel)
        .await
        .inspect_err(|_| guard.mark_failed())?;
    Ok(build_text_completion_sse(
        TextCompletionSseConfig {
            id,
            model,
            created,
            include_final_usage: true,
            emit_done_on_error: false,
            keep_alive_secs: None,
        },
        rx,
        None,
        Some(guard),
        map_stream_event,
    ))
}

/// Handles `POST /v1/responses` for Blueprint LM.
///
/// # Errors
///
/// Returns [`BlueprintLmApiError`] on invalid payloads, shutdown, or inference failure.
pub async fn handle_responses(
    state: BlueprintLmAppState,
    headers: HeaderMap,
    req: OpenAiResponsesRequest,
) -> Result<Response, BlueprintLmApiError> {
    state.check_not_shutting_down()?;
    let mut messages = Vec::new();
    if let Some(sys) = req.instructions
        && !sys.is_empty()
    {
        messages.push(BlueprintLmMessage::text(BlueprintLmRole::System, sys));
    }
    match req.input {
        Value::String(s) => messages.push(BlueprintLmMessage::text(BlueprintLmRole::User, s)),
        Value::Array(arr) => messages.extend(parse_openai_messages(&arr)?),
        _ => {
            return Err(BlueprintLmApiError::bad_request(
                "input must be string or message array",
            ));
        }
    }
    let max_tokens = req.max_output_tokens.unwrap_or(2048).min(MAX_TOKENS_LIMIT);
    let sampler = build_sampler(req.temperature, req.top_p, req.top_k, None, req.seed)?;
    let input = BlueprintLmChatInput {
        messages,
        options: BlueprintLmGenerationOptions {
            max_tokens,
            sampler,
            stop_sequences: parse_stop_value(req.stop),
            enable_thinking: false,
        },
        keep_alive: keep_alive_from_headers(&headers),
    };
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard = RequestLifecycleGuard::new_track_incomplete(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );
    let res = state
        .executor
        .generate_chat(input, cancel)
        .await
        .inspect_err(|_| guard.mark_failed())?;
    guard.mark_completed();
    let response_id = new_wire_id("resp", '_');
    Ok(json_ok(build_responses_json(
        &response_id,
        &model,
        unix_timestamp(),
        &map_output(&res),
        None,
        &[],
        false,
    )))
}

/// Handles `POST /v1/messages` (Anthropic Messages API) for Blueprint LM.
///
/// # Errors
///
/// Returns [`BlueprintLmApiError`] on invalid payloads, shutdown, or inference failure.
pub async fn handle_anthropic_messages(
    state: BlueprintLmAppState,
    headers: HeaderMap,
    req: AnthropicMessagesRequest,
) -> Result<Response, BlueprintLmApiError> {
    state.check_not_shutting_down()?;
    let messages = convert_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let enable_thinking = resolve_anthropic_thinking_value(req.thinking.as_ref(), false)?;
    let max_tokens = req.max_tokens.unwrap_or(2048).min(MAX_TOKENS_LIMIT);
    let sampler = build_sampler(req.temperature, req.top_p, req.top_k, None, None)?;
    let input = BlueprintLmChatInput {
        messages,
        options: BlueprintLmGenerationOptions {
            max_tokens,
            sampler,
            stop_sequences: req.stop_sequences.unwrap_or_default(),
            enable_thinking,
        },
        keep_alive: keep_alive_from_headers(&headers),
    };
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard = RequestLifecycleGuard::new_track_incomplete(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );
    let msg_id = new_wire_id("msg", '_');

    if !req.stream {
        let res = state
            .executor
            .generate_chat(input, cancel)
            .await
            .inspect_err(|_| guard.mark_failed())?;
        guard.mark_completed();
        return Ok(json_ok(build_anthropic_message_json(
            &msg_id,
            &model,
            &map_output(&res),
        )));
    }

    let rx = state
        .executor
        .generate_chat_stream(input, cancel)
        .await
        .inspect_err(|_| guard.mark_failed())?;
    Ok(build_anthropic_messages_sse(
        AnthropicSseConfig {
            msg_id,
            model_id: model,
            keep_alive_secs: None,
        },
        rx,
        None,
        Some(guard),
        map_stream_event,
    ))
}

/// Handles `POST /v1/messages/count_tokens` for Blueprint LM.
///
/// # Errors
///
/// Returns [`BlueprintLmApiError`] on shutdown, invalid payloads, or tokenization failure.
pub async fn handle_anthropic_count_tokens(
    state: BlueprintLmAppState,
    headers: HeaderMap,
    req: AnthropicCountTokensRequest,
) -> Result<Response, BlueprintLmApiError> {
    state.check_not_shutting_down()?;
    let messages = convert_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let enable_thinking = resolve_anthropic_thinking_value(req.thinking.as_ref(), false)?;
    let count = state
        .executor
        .count_chat_tokens(messages, enable_thinking, keep_alive_from_headers(&headers))
        .await?;
    Ok(build_anthropic_count_tokens_response(count))
}
