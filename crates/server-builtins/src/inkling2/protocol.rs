//! OpenAI & Anthropic protocol adapter for Inkling-2 (`clade:PLAN-121` Phase 3.4,
//! `clade:DES-525`), implementing [`crate::chat_runtime::dispatch::ChatProtocolService`].
#![forbid(unsafe_code)]

use axum::http::HeaderMap;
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
use crate::chat_runtime::{
    ChatBoxFuture, ChatCompletionOutput, ChatFinishReason, ChatStreamDelta, ChatStreamEvent,
    ChatToolCall, ChatUsage, NormalizedToolDef,
    dispatch::{
        ChatProtocolService, NormalizedChatRequest, NormalizedCompletionRequest, ProtocolPolicy,
    },
    messages::{MessageParsePolicy, NormalizedMessage, NormalizedRole},
};

const DEFAULT_CHAT_MAX_TOKENS: usize = 2048;
const DEFAULT_COMPLETION_MAX_TOKENS: usize = 512;

fn session_from_headers(headers: &HeaderMap) -> SessionId {
    headers
        .get("x-tensa-session-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| Uuid::parse_str(s.trim()).ok())
        .map_or_else(SessionId::new, SessionId)
}

fn parse_reasoning_effort(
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
    Ok(
        if enable_thinking == Some(true) && parsed == ReasoningEffort::None {
            ReasoningEffort::Medium
        } else {
            parsed
        },
    )
}

fn parse_anthropic_thinking(
    raw: Option<&Value>,
) -> Result<(ReasoningEffort, Option<usize>), Inkling2ApiError> {
    let Some(val) = raw else {
        return Ok((ReasoningEffort::Medium, None));
    };
    let kind = val.get("type").and_then(Value::as_str).unwrap_or("");
    let budget = val
        .get("budget_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    if kind.eq_ignore_ascii_case("disabled") {
        Ok((ReasoningEffort::None, Some(0)))
    } else if kind.eq_ignore_ascii_case("enabled") || kind.eq_ignore_ascii_case("adaptive") {
        let effort = if budget == Some(0) {
            ReasoningEffort::None
        } else {
            ReasoningEffort::High
        };
        Ok((effort, budget))
    } else {
        Err(Inkling2ApiError::bad_request(format!(
            "invalid Anthropic thinking.type {kind:?} (expected `enabled`, `adaptive`, or \
             `disabled`)"
        )))
    }
}

fn validate_and_count_image(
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

#[allow(clippy::too_many_arguments)]
fn build_options(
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

fn to_inkling2_tools(
    defs: Vec<NormalizedToolDef>,
) -> Result<Vec<ToolDefinition>, Inkling2ApiError> {
    defs.into_iter()
        .map(|t| {
            let mut def: ToolDefinition = serde_json::from_value(json!({
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters.unwrap_or(Value::Null),
            }))
            .map_err(|e| Inkling2ApiError::bad_request(e.to_string()))?;
            def.name = t.name;
            Ok(def)
        })
        .collect()
}

fn map_tool_call(tc: &ToolCallRecord) -> ChatToolCall {
    let arguments = match serde_json::from_str::<Value>(&tc.arguments) {
        Ok(val @ Value::Object(_)) => val,
        _ => json!({ "raw": tc.arguments }),
    };
    ChatToolCall {
        id: tc.id.clone(),
        name: tc.name.clone(),
        arguments,
    }
}

fn map_inkling2_output(res: &GenerationResult) -> ChatCompletionOutput {
    let finish_reason = match res.finish_reason {
        FinishReason::Length => ChatFinishReason::Length,
        FinishReason::ToolCalls => ChatFinishReason::ToolCalls,
        FinishReason::Stop | FinishReason::LoopDetected | _ => ChatFinishReason::Stop,
    };
    ChatCompletionOutput {
        text: res.text.clone(),
        reasoning: res.thinking.clone(),
        tool_calls: res.tool_calls.iter().map(map_tool_call).collect(),
        finish_reason,
        matched_stop: None,
        usage: ChatUsage {
            prompt_tokens: res.prompt_tokens,
            completion_tokens: res.completion_tokens,
            cached_tokens: res.cached_prefix_tokens,
        },
    }
}

fn lower_messages(msgs: Vec<NormalizedMessage>, default_args: &str) -> Vec<ChatMessage> {
    msgs.into_iter()
        .map(|m| {
            let role = match m.role {
                NormalizedRole::System => ChatRole::System,
                NormalizedRole::User => ChatRole::User,
                NormalizedRole::Assistant => ChatRole::Assistant,
                NormalizedRole::Tool => ChatRole::Tool,
            };
            let (reasoning, tool_call_id) = (m.reasoning.clone(), m.tool_call_id.clone());
            let tool_calls = m
                .tool_calls
                .iter()
                .map(|tc| {
                    let mut rec =
                        ToolCallRecord::new(tc.name.clone(), tc.arguments_as_string(default_args));
                    if let Some(ref id) = tc.id {
                        rec.id = id.clone();
                    }
                    rec
                })
                .collect();
            let (text, images) = m.into_text_and_images();
            let mut msg = ChatMessage::with_images(role, text, images);
            msg.thinking = reasoning;
            msg.tool_call_id = tool_call_id;
            msg.tool_calls = tool_calls;
            msg
        })
        .collect()
}

impl ChatProtocolService for Inkling2AppState {
    type ChatReq = Inkling2ChatInput;
    type CompletionReq = Inkling2CompletionInput;
    type StreamItem = Inkling2StreamEvent;

    const POLICY: ProtocolPolicy = {
        let mut p = ProtocolPolicy::strict_multimodal(
            "inkling2",
            "Inkling-2",
            MessageParsePolicy {
                max_messages: MAX_CHAT_MESSAGES,
                accept_images: true,
                reject_non_user_images: true,
                allow_image_part_top_url: true,
                validate_tool_name: Some(is_valid_tool_name),
                validate_image: Some(validate_and_count_image),
                strict_tool_call_name: true,
                strict_responses_items: true,
                require_non_empty_responses_string: true,
                ..MessageParsePolicy::LENIENT_TEXT
            },
            MAX_TOOLS,
            MAX_STOP_SEQUENCES,
            MAX_STOP_BYTES,
        );
        p.select_shutdown = true;
        p.completion_json_include_cached_details = true;
        p
    };

    fn map_stream_event(item: Self::StreamItem) -> Option<ChatStreamEvent> {
        match item {
            Inkling2StreamEvent::Delta(delta) => match delta {
                StreamDelta::Thinking(t) => {
                    Some(ChatStreamEvent::Delta(ChatStreamDelta::Reasoning(t)))
                }
                StreamDelta::Text(t) => Some(ChatStreamEvent::Delta(ChatStreamDelta::Text(t))),
                StreamDelta::ToolCall(tc) => Some(ChatStreamEvent::Delta(
                    ChatStreamDelta::ToolCall(map_tool_call(&tc)),
                )),
                _ => None,
            },
            Inkling2StreamEvent::Done(done) => {
                Some(ChatStreamEvent::Done(map_inkling2_output(&done)))
            }
            Inkling2StreamEvent::Error(err) => Some(ChatStreamEvent::Error(err)),
        }
    }

    fn lower_chat(
        &self,
        headers: &HeaderMap,
        req: NormalizedChatRequest,
    ) -> Result<Self::ChatReq, Inkling2ApiError> {
        let (effort, budget) = if req.is_anthropic {
            parse_anthropic_thinking(req.anthropic_thinking.as_ref())?
        } else {
            (
                parse_reasoning_effort(req.reasoning_effort.as_deref(), req.enable_thinking)?,
                req.thinking_budget,
            )
        };
        let default_args = if req.is_responses || req.is_anthropic {
            "{}"
        } else {
            ""
        };
        let options = build_options(
            req.max_tokens,
            DEFAULT_CHAT_MAX_TOKENS,
            req.temperature,
            req.top_p,
            req.top_k,
            effort,
            budget,
            req.stop_sequences,
        )?;
        Ok(Inkling2ChatInput {
            session_id: session_from_headers(headers),
            messages: lower_messages(req.messages, default_args),
            tools: to_inkling2_tools(req.tools)?,
            options,
            keep_alive: req.keep_alive,
        })
    }

    fn lower_completion(
        &self,
        headers: &HeaderMap,
        req: NormalizedCompletionRequest,
    ) -> Result<Self::CompletionReq, Inkling2ApiError> {
        let options = build_options(
            req.max_tokens,
            DEFAULT_COMPLETION_MAX_TOKENS,
            req.temperature,
            req.top_p,
            req.top_k,
            ReasoningEffort::None,
            Some(0),
            req.stop_sequences,
        )?;
        Ok(Inkling2CompletionInput {
            session_id: session_from_headers(headers),
            prompt: req.prompt,
            options,
            keep_alive: req.keep_alive,
        })
    }

    fn count_tokens(
        &self,
        req: NormalizedChatRequest,
    ) -> ChatBoxFuture<'_, Result<usize, Inkling2ApiError>> {
        Box::pin(async move {
            let (effort, _) = parse_anthropic_thinking(req.anthropic_thinking.as_ref())?;
            self.executor
                .count_chat_tokens(
                    lower_messages(req.messages, "{}"),
                    to_inkling2_tools(req.tools)?,
                    effort,
                    req.keep_alive,
                )
                .await
        })
    }

    crate::impl_chat_protocol_executor_forward!(map_inkling2_output);
}
