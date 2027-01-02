//! OpenAI & Anthropic protocol adapter for `Nemotron-H` (`clade:RFC-160`, `clade:PLAN-122`
//! Phase 3), implementing [`crate::chat_runtime::dispatch::ChatProtocolService`].
#![forbid(unsafe_code)]

use axum::http::HeaderMap;
use serde_json::json;
use tensa_nemotron::{
    ChatMessage, ChatRole, FinishReason, GenerationOptions, GenerationResult, NemotronSessionId,
    SamplingParams, StreamDelta, ToolCallRecord, ToolDefinition,
};

use super::{
    NemotronApiError, NemotronAppState, NemotronChatInput, NemotronCompletionInput,
    NemotronStreamEvent,
};
use crate::chat_runtime::{
    ChatBoxFuture, ChatCompletionOutput, ChatFinishReason, ChatStreamDelta, ChatStreamEvent,
    ChatToolCall, ChatUsage, NormalizedToolDef,
    anthropic::resolve_anthropic_thinking_value,
    dispatch::{
        ChatProtocolService, NormalizedChatRequest, NormalizedCompletionRequest, ProtocolPolicy,
    },
    messages::{NormalizedMessage, NormalizedRole},
    new_wire_id,
    openai::{DEFAULT_MAX_TOKENS_CAP, resolve_enable_thinking},
};

fn session_from_headers(headers: &HeaderMap) -> NemotronSessionId {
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

fn to_nemotron_tools(defs: Vec<NormalizedToolDef>) -> Vec<ToolDefinition> {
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

fn map_nemotron_output(res: &GenerationResult) -> ChatCompletionOutput {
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

fn build_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
) -> SamplingParams {
    let mut s = SamplingParams::default();
    if let Some(v) = temperature {
        s.temperature = v;
    }
    if let Some(v) = top_p {
        s.top_p = v;
    }
    if let Some(v) = top_k {
        s.top_k = v;
    }
    if let Some(v) = repetition_penalty {
        s.repetition_penalty = v;
    }
    if let Some(v) = seed {
        s.seed = v;
    }
    s
}

fn lower_messages(msgs: Vec<NormalizedMessage>) -> Vec<ChatMessage> {
    msgs.into_iter()
        .map(|m| {
            let role = match m.role {
                NormalizedRole::System => ChatRole::System,
                NormalizedRole::User => ChatRole::User,
                NormalizedRole::Assistant => ChatRole::Assistant,
                NormalizedRole::Tool => ChatRole::Tool,
            };
            let content = m.text();
            let tool_calls = m
                .tool_calls
                .into_iter()
                .map(|tc| ToolCallRecord {
                    id: tc.id.clone().unwrap_or_else(|| "call_0".to_owned()),
                    name: tc.name.clone(),
                    arguments: tc.arguments_as_value(),
                })
                .collect();
            ChatMessage {
                role,
                content,
                reasoning_content: m.reasoning,
                tool_calls,
                tool_call_id: m.tool_call_id,
            }
        })
        .collect()
}

impl ChatProtocolService for NemotronAppState {
    type ChatReq = NemotronChatInput;
    type CompletionReq = NemotronCompletionInput;
    type StreamItem = NemotronStreamEvent;

    const POLICY: ProtocolPolicy =
        ProtocolPolicy::lenient_base("nemotron", "nemotron", "Nemotron-H");

    fn map_stream_event(item: Self::StreamItem) -> Option<ChatStreamEvent> {
        match item {
            NemotronStreamEvent::Delta(delta) => match delta {
                StreamDelta::Reasoning(r) => {
                    Some(ChatStreamEvent::Delta(ChatStreamDelta::Reasoning(r)))
                }
                StreamDelta::Text(t) => Some(ChatStreamEvent::Delta(ChatStreamDelta::Text(t))),
                StreamDelta::ToolCall(tc) => Some(ChatStreamEvent::Delta(
                    ChatStreamDelta::ToolCall(ChatToolCall {
                        id: tc.id,
                        name: tc.name,
                        arguments: tc.arguments,
                    }),
                )),
                _ => None,
            },
            NemotronStreamEvent::Done(done) => {
                Some(ChatStreamEvent::Done(map_nemotron_output(&done)))
            }
            NemotronStreamEvent::Error(err) => Some(ChatStreamEvent::Error(err)),
        }
    }

    fn lower_chat(
        &self,
        headers: &HeaderMap,
        req: NormalizedChatRequest,
    ) -> Result<Self::ChatReq, NemotronApiError> {
        let enable_thinking = if req.is_anthropic {
            resolve_anthropic_thinking_value(req.anthropic_thinking.as_ref(), false)?
        } else if req.is_responses {
            GenerationOptions::default().enable_thinking
        } else {
            resolve_enable_thinking(
                req.enable_thinking,
                req.reasoning_effort.as_deref(),
                req.chat_template_kwargs.as_ref(),
                false,
            )?
        };
        Ok(NemotronChatInput {
            session_id: session_from_headers(headers),
            messages: lower_messages(req.messages),
            tools: to_nemotron_tools(req.tools),
            options: GenerationOptions {
                max_tokens: req.max_tokens.unwrap_or(4096).min(DEFAULT_MAX_TOKENS_CAP),
                sampling: build_sampling(
                    req.temperature,
                    req.top_p,
                    req.top_k,
                    req.repetition_penalty,
                    req.seed,
                ),
                enable_thinking,
                stop_sequences: req.stop_sequences,
                ..GenerationOptions::default()
            },
            keep_alive: req.keep_alive,
        })
    }

    fn lower_completion(
        &self,
        headers: &HeaderMap,
        req: NormalizedCompletionRequest,
    ) -> Result<Self::CompletionReq, NemotronApiError> {
        Ok(NemotronCompletionInput {
            session_id: session_from_headers(headers),
            prompt: req.prompt,
            options: GenerationOptions {
                max_tokens: req.max_tokens.unwrap_or(1024).min(DEFAULT_MAX_TOKENS_CAP),
                sampling: build_sampling(req.temperature, req.top_p, req.top_k, None, req.seed),
                enable_thinking: false,
                stop_sequences: req.stop_sequences,
                ..GenerationOptions::default()
            },
            keep_alive: req.keep_alive,
        })
    }

    fn count_tokens(
        &self,
        req: NormalizedChatRequest,
    ) -> ChatBoxFuture<'_, Result<usize, NemotronApiError>> {
        Box::pin(async move {
            let enable_thinking =
                resolve_anthropic_thinking_value(req.anthropic_thinking.as_ref(), false)?;
            self.executor
                .count_chat_tokens(
                    lower_messages(req.messages),
                    to_nemotron_tools(req.tools),
                    enable_thinking,
                    req.keep_alive,
                )
                .await
        })
    }

    crate::impl_chat_protocol_executor_forward!(map_nemotron_output);
}
