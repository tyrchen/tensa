//! OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic
//! (`/v1/messages`, `/v1/messages/count_tokens`) protocol handlers for `Nemotron-H`
//! (`clade:RFC-160`, `clade:PLAN-122` Phase 3), backed by [`crate::chat_runtime`].
#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::AtomicBool};

use axum::{http::HeaderMap, response::Response};
use serde_json::{Value, json};
use tensa_nemotron::{
    ChatMessage, ChatRole, FinishReason, GenerationOptions, GenerationResult, NemotronSessionId,
    SamplingParams, StreamDelta, ToolCallRecord, ToolDefinition,
};

pub use super::anthropic::{
    AnthropicCountTokensRequest, AnthropicMessagesRequest, handle_anthropic_count_tokens,
    handle_anthropic_messages,
};
use super::{
    NemotronApiError, NemotronAppState, NemotronChatInput, NemotronCompletionInput,
    NemotronStreamEvent,
};
pub use crate::chat_runtime::openai::{
    OpenAiChatRequest, OpenAiCompletionRequest, OpenAiResponsesRequest,
};
use crate::chat_runtime::{
    ChatCompletionOutput, ChatEngineBackend, ChatFinishReason, ChatStreamDelta, ChatStreamEvent,
    ChatToolCall, ChatUsage, NormalizedToolDef, RequestLifecycleGuard, keep_alive_from_headers,
    new_wire_id,
    openai::{
        ChatSseConfig, ChatSseUsageMode, DEFAULT_MAX_TOKENS_CAP, TextCompletionSseConfig,
        build_chat_completion_json, build_chat_completion_sse, build_responses_json,
        build_text_completion_json, build_text_completion_sse, extract_completion_prompt,
        extract_text_content, json_ok, parse_openai_tools, parse_stop_value,
        resolve_enable_thinking,
    },
    unix_timestamp,
};

pub(super) const MAX_TOKENS_LIMIT: usize = DEFAULT_MAX_TOKENS_CAP;

pub(super) fn session_from_headers(headers: &HeaderMap) -> NemotronSessionId {
    headers
        .get("x-tensa-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .map_or_else(
            || NemotronSessionId::new(new_wire_id("req", '-')),
            NemotronSessionId::new,
        )
}

pub(super) fn to_nemotron_tools(defs: Vec<NormalizedToolDef>) -> Vec<ToolDefinition> {
    defs.into_iter()
        .map(|d| ToolDefinition {
            name: d.name,
            description: d.description,
            parameters: d
                .parameters
                .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
        })
        .collect()
}

pub(super) fn map_nemotron_output(res: &GenerationResult) -> ChatCompletionOutput {
    let finish_reason = match res.finish_reason {
        FinishReason::Stop => ChatFinishReason::Stop,
        FinishReason::StopSequence => ChatFinishReason::StopSequence,
        FinishReason::ToolCalls => ChatFinishReason::ToolCalls,
        FinishReason::Length | FinishReason::RepetitionLoop => ChatFinishReason::Length,
        FinishReason::Cancelled | _ => ChatFinishReason::Cancelled,
    };
    ChatCompletionOutput {
        text: res.text.clone(),
        reasoning: res.reasoning.clone(),
        tool_calls: res
            .tool_calls
            .iter()
            .map(|tc| ChatToolCall {
                id: tc.id.clone(),
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            })
            .collect(),
        finish_reason,
        matched_stop: None,
        usage: ChatUsage {
            prompt_tokens: res.prompt_tokens,
            completion_tokens: res.completion_tokens,
            cached_tokens: res.cached_prompt_tokens,
        },
    }
}

pub(super) fn map_nemotron_stream_event(ev: NemotronStreamEvent) -> Option<ChatStreamEvent> {
    match ev {
        NemotronStreamEvent::Delta(delta) => match delta {
            StreamDelta::Reasoning(r) => {
                Some(ChatStreamEvent::Delta(ChatStreamDelta::Reasoning(r)))
            }
            StreamDelta::Text(t) => Some(ChatStreamEvent::Delta(ChatStreamDelta::Text(t))),
            StreamDelta::ToolCall(tc) => Some(ChatStreamEvent::Delta(ChatStreamDelta::ToolCall(
                ChatToolCall {
                    id: tc.id,
                    name: tc.name,
                    arguments: tc.arguments,
                },
            ))),
            _ => None,
        },
        NemotronStreamEvent::Done(done) => Some(ChatStreamEvent::Done(map_nemotron_output(&done))),
        NemotronStreamEvent::Error(err) => Some(ChatStreamEvent::Error(err)),
    }
}

fn build_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
) -> SamplingParams {
    let mut sampling = SamplingParams::default();
    if let Some(t) = temperature {
        sampling.temperature = t;
    }
    if let Some(p) = top_p {
        sampling.top_p = p;
    }
    if let Some(k) = top_k {
        sampling.top_k = k;
    }
    if let Some(rp) = repetition_penalty {
        sampling.repetition_penalty = rp;
    }
    if let Some(s) = seed {
        sampling.seed = s;
    }
    sampling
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
    state.check_not_shutting_down()?;
    let messages = parse_openai_messages(&req.messages)?;
    let tools = to_nemotron_tools(parse_openai_tools(&req.tools, false, None, None)?);
    let enable_thinking = resolve_enable_thinking(
        req.enable_thinking,
        req.reasoning_effort.as_deref(),
        req.chat_template_kwargs.as_ref(),
        false,
    )?;
    let input = NemotronChatInput {
        session_id: session_from_headers(&headers),
        messages,
        tools,
        options: GenerationOptions {
            max_tokens: req
                .max_completion_tokens
                .or(req.max_tokens)
                .unwrap_or(4096)
                .min(MAX_TOKENS_LIMIT),
            sampling: build_sampling(
                req.temperature,
                req.top_p,
                req.top_k,
                req.repetition_penalty,
                req.seed,
            ),
            enable_thinking,
            stop_sequences: parse_stop_value(req.stop),
            ..GenerationOptions::default()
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
            &map_nemotron_output(&res),
            false,
            true,
        )));
    }

    let rx = state
        .executor
        .generate_chat_stream(input, cancel)
        .await
        .inspect_err(|_| guard.mark_failed())?;
    Ok(build_chat_completion_sse(
        ChatSseConfig {
            id,
            model: model_name,
            created,
            emit_initial_role: false,
            usage_mode: ChatSseUsageMode::InlineFinalChunk,
            include_cached_details: true,
            emit_done_on_error: false,
            keep_alive_secs: None,
        },
        rx,
        None,
        Some(guard),
        map_nemotron_stream_event,
    ))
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
    state.check_not_shutting_down()?;
    let prompt = extract_completion_prompt(req.prompt, false, None)?;
    let input = NemotronCompletionInput {
        session_id: session_from_headers(&headers),
        prompt,
        options: GenerationOptions {
            max_tokens: req.max_tokens.unwrap_or(1024).min(MAX_TOKENS_LIMIT),
            sampling: build_sampling(req.temperature, req.top_p, req.top_k, None, req.seed),
            enable_thinking: false,
            stop_sequences: parse_stop_value(req.stop),
            ..GenerationOptions::default()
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
            &map_nemotron_output(&res),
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
        map_nemotron_stream_event,
    ))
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
    state.check_not_shutting_down()?;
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
    let input = NemotronChatInput {
        session_id: session_from_headers(&headers),
        messages,
        tools: to_nemotron_tools(parse_openai_tools(&req.tools, false, None, None)?),
        options: GenerationOptions {
            max_tokens: req.max_output_tokens.unwrap_or(4096).min(MAX_TOKENS_LIMIT),
            sampling: build_sampling(req.temperature, req.top_p, req.top_k, None, req.seed),
            ..GenerationOptions::default()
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
        &map_nemotron_output(&res),
        None,
        &[],
        false,
    )))
}
