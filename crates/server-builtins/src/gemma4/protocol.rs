//! OpenAI & Anthropic protocol adapter for Gemma 4 (`clade:DES-479`), implementing
//! [`crate::chat_runtime::dispatch::ChatProtocolService`] on top of [`crate::chat_runtime`].
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use axum::http::HeaderMap;
use serde_json::Value;
use tensa_gemma4::{
    ChatContent, ChatMessage, ContentPart, GenerationOptions, GenerationResult, MAX_IMAGE_CHARS,
    MAX_IMAGES, MAX_TOOLS, ResponseFormat, StreamDelta, ToolDefinition, is_valid_tool_name,
    push_native_value,
};
use tokio::sync::mpsc;

use super::{
    Gemma4ApiError, Gemma4AppState, Gemma4ChatInput, Gemma4CompletionInput, Gemma4StreamEvent,
};
use crate::chat_runtime::{
    ChatBoxFuture, ChatCompletionOutput, ChatFinishReason, ChatStreamDelta, ChatStreamEvent,
    ChatToolCall, ChatUsage, NormalizedToolDef, ResolvedToolChoice,
    anthropic::resolve_anthropic_thinking_value,
    dispatch::{
        ChatProtocolService, NormalizedChatRequest, NormalizedCompletionRequest, ProtocolPolicy,
    },
    messages::{MessageParsePolicy, NormalizedContentPart, NormalizedMessage, NormalizedRole},
    openai::{
        ChatSseUsageMode, DEFAULT_MAX_CHAT_MESSAGES, DEFAULT_MAX_STOP_BYTES,
        DEFAULT_MAX_STOP_SEQUENCES, resolve_enable_thinking,
    },
};

const DEFAULT_CHAT_MAX_TOKENS: usize = 2048;
const DEFAULT_COMPLETION_MAX_TOKENS: usize = 512;

/// Prepared Gemma 4 chat generation request (cancellation handle attached at dispatch time).
#[derive(Debug)]
pub struct PreparedGemma4Chat {
    response_format: ResponseFormat,
    model_id: String,
    keep_alive: Option<Duration>,
    messages: Vec<ChatMessage>,
    tools: Vec<ToolDefinition>,
    enable_thinking: bool,
    options: GenerationOptions,
    seed: Option<u64>,
}

/// Prepared Gemma 4 raw completion request (cancellation handle attached at dispatch time).
#[derive(Debug)]
pub struct PreparedGemma4Completion {
    model_id: String,
    keep_alive: Option<Duration>,
    prompt: String,
    options: GenerationOptions,
    seed: Option<u64>,
}

fn validate_inline_image(raw: &str, image_count: &mut usize) -> Result<String, Gemma4ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_IMAGE_CHARS {
        return Err(Gemma4ApiError::bad_request(
            "image payload must be non-empty and within 16 MiB base64 limit",
        ));
    }
    let lower = trimmed.get(..16).unwrap_or(trimmed).to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file://")
        || lower.starts_with("ftp://")
        || (lower.starts_with("data:") && !lower.starts_with("data:image/"))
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

fn build_options(
    max_tokens: Option<usize>,
    default_max: usize,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    stop_sequences: Vec<String>,
) -> Result<GenerationOptions, Gemma4ApiError> {
    let opts = GenerationOptions {
        max_tokens: max_tokens.unwrap_or(default_max),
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

fn lower_tools_and_messages(
    msgs: Vec<NormalizedMessage>,
    raw_tools: Vec<NormalizedToolDef>,
    choice: &ResolvedToolChoice,
) -> Result<(Vec<ChatMessage>, Vec<ToolDefinition>), Gemma4ApiError> {
    let mut call_id_to_name = HashMap::<String, String>::new();
    let mut out = Vec::with_capacity(msgs.len());
    for msg in msgs {
        if msg.role == NormalizedRole::Tool {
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
            let mut parts = Vec::new();
            append_native_tool_response(&mut parts, fn_name, &msg.text());
            out.push(ChatMessage {
                role: "user".to_owned(),
                content: ChatContent::Parts(parts),
            });
            continue;
        }
        let role = match msg.role {
            NormalizedRole::System => "system",
            NormalizedRole::User => "user",
            NormalizedRole::Assistant => "model",
            NormalizedRole::Tool => unreachable!(),
        };
        let mut parts: Vec<ContentPart> = msg
            .parts
            .into_iter()
            .map(|p| match p {
                NormalizedContentPart::Text(t) => ContentPart::Text(t),
                NormalizedContentPart::Image(u) => ContentPart::Image(u),
            })
            .collect();
        if msg.role == NormalizedRole::Assistant {
            for tc in msg.tool_calls {
                if let Some(id) = tc.id.clone() {
                    call_id_to_name.insert(id, tc.name.clone());
                }
                append_native_tool_call(&mut parts, &tc.name, &tc.arguments_as_object());
            }
        }
        out.push(ChatMessage {
            role: role.to_owned(),
            content: ChatContent::Parts(parts),
        });
    }
    let mut tools: Vec<ToolDefinition> = raw_tools
        .into_iter()
        .map(|d| ToolDefinition {
            name: d.name,
            description: d.description,
            parameters: d.parameters,
        })
        .collect();
    match choice {
        ResolvedToolChoice::Auto => {}
        ResolvedToolChoice::None => tools.clear(),
        ResolvedToolChoice::Required => {
            if tools.is_empty() {
                return Err(Gemma4ApiError::bad_request(
                    "tool_choice `required` requires at least one tool definition",
                ));
            }
            out.push(ChatMessage {
                role: "system".to_owned(),
                content: ChatContent::Text(
                    "You must invoke one of the declared tools in this turn.".to_owned(),
                ),
            });
        }
        ResolvedToolChoice::Named(name) => {
            let Some(found) = tools.iter().find(|t| t.name == *name).cloned() else {
                return Err(Gemma4ApiError::bad_request(format!(
                    "tool_choice references undeclared tool `{name}`"
                )));
            };
            tools = vec![found];
            out.push(ChatMessage {
                role: "system".to_owned(),
                content: ChatContent::Text(format!(
                    "You must invoke the tool `{name}` in this turn."
                )),
            });
        }
    }
    Ok((out, tools))
}

fn map_gemma_output(done: GenerationResult) -> ChatCompletionOutput {
    let finish_reason =
        ChatFinishReason::from_wire_str(&done.finish_reason, done.matched_stop.is_some());
    ChatCompletionOutput {
        text: done.text,
        reasoning: done.thinking,
        tool_calls: done
            .tool_calls
            .into_iter()
            .map(|tc| ChatToolCall {
                id: String::new(),
                name: tc.name,
                arguments: tc.arguments,
            })
            .collect(),
        finish_reason,
        matched_stop: done.matched_stop,
        usage: ChatUsage {
            prompt_tokens: done.prompt_tokens,
            completion_tokens: done.generated_tokens,
            cached_tokens: done.cached_prefix_tokens,
        },
    }
}

impl ChatProtocolService for Gemma4AppState {
    type ChatReq = PreparedGemma4Chat;
    type CompletionReq = PreparedGemma4Completion;
    type StreamItem = Gemma4StreamEvent;

    const POLICY: ProtocolPolicy = {
        let mut p = ProtocolPolicy::strict_multimodal(
            "gemma4",
            "Gemma 4",
            MessageParsePolicy {
                max_messages: DEFAULT_MAX_CHAT_MESSAGES,
                allow_model_role: true,
                accept_images: true,
                strict_content_parts: true,
                validate_tool_name: Some(is_valid_tool_name),
                validate_image: Some(validate_inline_image),
                strict_tool_call_name: true,
                strict_responses_items: true,
                ..MessageParsePolicy::LENIENT_TEXT
            },
            MAX_TOOLS,
            DEFAULT_MAX_STOP_SEQUENCES,
            DEFAULT_MAX_STOP_BYTES,
        );
        p.reject_completion_n_gt_1 = true;
        p.parse_tool_choice = true;
        p.track_incomplete = false;
        p.null_content_on_tool_calls = true;
        p.chat_sse_default_usage_mode = ChatSseUsageMode::None;
        p.chat_sse_separate_usage_when_requested = true;
        p.completion_sse_include_final_usage = false;
        p
    };

    fn map_stream_event(item: Self::StreamItem) -> Option<ChatStreamEvent> {
        match item {
            Gemma4StreamEvent::Delta(StreamDelta::Text(t)) => {
                Some(ChatStreamEvent::Delta(ChatStreamDelta::Text(t)))
            }
            Gemma4StreamEvent::Delta(StreamDelta::Thinking(t)) => {
                Some(ChatStreamEvent::Delta(ChatStreamDelta::Reasoning(t)))
            }
            Gemma4StreamEvent::Delta(StreamDelta::ToolCall { name, arguments }) => Some(
                ChatStreamEvent::Delta(ChatStreamDelta::ToolCall(ChatToolCall {
                    id: String::new(),
                    name,
                    arguments,
                })),
            ),
            Gemma4StreamEvent::Progress(_) => None,
            Gemma4StreamEvent::Finished(done) => {
                Some(ChatStreamEvent::Done(map_gemma_output(done)))
            }
            Gemma4StreamEvent::Error(err) => Some(ChatStreamEvent::Error(err)),
        }
    }

    fn lower_chat(
        &self,
        _headers: &HeaderMap,
        req: NormalizedChatRequest,
    ) -> Result<Self::ChatReq, Gemma4ApiError> {
        let response_format: ResponseFormat = match req.response_format {
            None | Some(Value::Null) => ResponseFormat::default(),
            Some(v) => serde_json::from_value(v).map_err(|e| {
                Gemma4ApiError::bad_request(format!("invalid response_format: {e}"))
            })?,
        };
        response_format
            .validate_bounds()
            .map_err(|e| Gemma4ApiError::bad_request(e.to_string()))?;
        let structured = response_format != ResponseFormat::Text;
        let enable_thinking = if req.is_anthropic {
            resolve_anthropic_thinking_value(req.anthropic_thinking.as_ref(), true)?
        } else if structured && req.enable_thinking.is_none() && req.reasoning_effort.is_none() {
            false
        } else {
            resolve_enable_thinking(
                req.enable_thinking,
                req.reasoning_effort.as_deref(),
                None,
                true,
            )?
        };
        if structured
            && (enable_thinking || !req.tools.is_empty() || !req.stop_sequences.is_empty())
        {
            return Err(Gemma4ApiError::bad_request(
                "JSON output excludes reasoning, tools and stop strings",
            ));
        }
        let options = build_options(
            req.max_tokens,
            DEFAULT_CHAT_MAX_TOKENS,
            req.temperature,
            req.top_p,
            req.top_k,
            req.stop_sequences,
        )?;
        let (messages, tools) =
            lower_tools_and_messages(req.messages, req.tools, &req.tool_choice)?;
        Ok(PreparedGemma4Chat {
            response_format,
            model_id: req.model_id,
            keep_alive: req.keep_alive,
            messages,
            tools,
            enable_thinking,
            options,
            seed: req.seed,
        })
    }

    fn lower_completion(
        &self,
        _headers: &HeaderMap,
        req: NormalizedCompletionRequest,
    ) -> Result<Self::CompletionReq, Gemma4ApiError> {
        let options = build_options(
            req.max_tokens,
            DEFAULT_COMPLETION_MAX_TOKENS,
            req.temperature,
            req.top_p,
            req.top_k,
            req.stop_sequences,
        )?;
        Ok(PreparedGemma4Completion {
            model_id: req.model_id,
            keep_alive: req.keep_alive,
            prompt: req.prompt,
            options,
            seed: req.seed,
        })
    }

    fn count_tokens(
        &self,
        req: NormalizedChatRequest,
    ) -> ChatBoxFuture<'_, Result<usize, Gemma4ApiError>> {
        Box::pin(async move {
            let enable_thinking =
                resolve_anthropic_thinking_value(req.anthropic_thinking.as_ref(), true)?;
            let (messages, tools) =
                lower_tools_and_messages(req.messages, req.tools, &req.tool_choice)?;
            self.executor
                .count_chat_tokens(
                    req.model_id,
                    req.keep_alive,
                    messages,
                    tools,
                    enable_thinking,
                )
                .await
        })
    }

    fn start_chat_stream(
        &self,
        req: Self::ChatReq,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<Self::StreamItem>, Gemma4ApiError>> {
        self.executor.start_chat_stream(Gemma4ChatInput {
            response_format: req.response_format,
            model_id: req.model_id,
            keep_alive: req.keep_alive,
            messages: req.messages,
            tools: req.tools,
            enable_thinking: req.enable_thinking,
            options: req.options,
            seed: req.seed,
            cancel,
        })
    }

    fn start_completion_stream(
        &self,
        req: Self::CompletionReq,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<Self::StreamItem>, Gemma4ApiError>> {
        self.executor
            .start_completion_stream(Gemma4CompletionInput {
                model_id: req.model_id,
                keep_alive: req.keep_alive,
                prompt: req.prompt,
                options: req.options,
                seed: req.seed,
                cancel,
            })
    }
}
