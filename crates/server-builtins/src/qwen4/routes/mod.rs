//! HTTP route handlers for OpenAI, Anthropic, `/v1/state/*`, health, and Prometheus metrics.

pub mod anthropic;
pub mod contexts;
pub mod conversations;
pub(crate) mod multimodal;
pub mod openai;
pub mod responses;
pub mod sandbox;
pub mod state;

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use axum::{
    Json,
    extract::State,
    http::{StatusCode, header},
    response::IntoResponse,
};
use serde_json::json;
use tensa_qwen4::{
    core::{
        ChatMessage, FinishReason, ReasoningEffort, ResponseConstraint, StateId, ToolDefinition,
        VERSION,
    },
    tokenizer::{
        EncodedChatPrompt, GuidanceMatcher, IncrementalDecoder, Qwen4Tokenizer, StreamDelta,
        StreamEventParser, ToolParamSchemas,
    },
};
use tensa_runtime::ModelLease;
use tokio::{
    sync::{OwnedSemaphorePermit, mpsc},
    task,
};

use super::{
    AppState, LazyGuidanceFactory, actor::TokenEvent, metrics::ServerMetrics, middleware::ApiError,
};
pub(crate) use crate::chat_runtime::{
    ChatCompletionOutput, ChatFinishReason, ChatToolCall, ChatUsage, ResolvedToolChoice,
    openai::{DEFAULT_MAX_CONTENT_PARTS as MAX_CONTENT_PARTS, validate_and_normalize_openai_role},
    unix_timestamp,
};

/// Maximum simultaneous MTP-burst tokens coalesced into a single SSE decode+frame pass.
pub(crate) const MAX_SSE_COALESCE_TOKENS: usize = 16;

/// Maps a Qwen4 [`FinishReason`] into the shared [`ChatFinishReason`].
#[must_use]
pub(crate) fn map_qwen4_finish_reason(reason: FinishReason) -> ChatFinishReason {
    match reason {
        FinishReason::Stop => ChatFinishReason::Stop,
        FinishReason::StopSequence => ChatFinishReason::StopSequence,
        FinishReason::ToolCalls => ChatFinishReason::ToolCalls,
        FinishReason::Length => ChatFinishReason::Length,
        FinishReason::Cancelled => ChatFinishReason::Cancelled,
    }
}

/// Drains up to [`MAX_SSE_COALESCE_TOKENS`] consecutive `TokenEvent::Token` items into `batch`,
/// stashing any trailing terminal event in `deferred_terminal` for the next poll iteration.
pub(crate) fn drain_token_burst(
    first_id: u32,
    rx: &mut mpsc::UnboundedReceiver<TokenEvent>,
    batch: &mut Vec<u32>,
    deferred_terminal: &mut Option<TokenEvent>,
) {
    batch.clear();
    batch.push(first_id);
    while batch.len() < MAX_SSE_COALESCE_TOKENS {
        match rx.try_recv() {
            Ok(TokenEvent::Token(id)) => batch.push(id),
            Ok(other) => {
                *deferred_terminal = Some(other);
                break;
            }
            Err(_) => break,
        }
    }
}

/// Normalized non-streaming generation output shared across OpenAI Chat, Responses, and Anthropic
/// Messages endpoints.
pub(crate) struct CollectedGeneration {
    pub(crate) output: ChatCompletionOutput,
    pub(crate) saved_state_id: Option<StateId>,
}

/// Collects a non-streaming Qwen4 token stream through [`IncrementalDecoder`] / bulk decode and
/// [`StreamEventParser`], cancelling the GPU actor immediately on stop-sequence match.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn collect_parsed_generation(
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: Qwen4Tokenizer,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
) -> Result<CollectedGeneration, ApiError> {
    let has_stops = !stop_sequences.is_empty();
    let mut decoder = has_stops.then(|| IncrementalDecoder::new(tokenizer.clone()));
    let mut bulk_ids: Vec<u32> = if has_stops {
        Vec::new()
    } else {
        Vec::with_capacity(256)
    };
    let mut parser =
        StreamEventParser::new(starts_in_thinking, stop_sequences).with_tool_schemas(tool_schemas);
    let mut reasoning = String::new();
    let mut text = String::new();
    let mut tool_calls: Vec<ChatToolCall> = Vec::new();

    let mut apply = |deltas: Vec<StreamDelta>| {
        for d in deltas {
            match d {
                StreamDelta::Thinking(t) => reasoning.push_str(&t),
                StreamDelta::Text(t) => text.push_str(&t),
                StreamDelta::ToolCall(tc) => tool_calls.push(ChatToolCall {
                    id: tc.id,
                    name: tc.name,
                    arguments: tc.arguments,
                }),
            }
        }
    };

    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token(id) => {
                if let Some(ref mut dec) = decoder {
                    let s = dec
                        .push(id)
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    let parsed = parser.push(&s);
                    apply(parsed.deltas);
                    if parsed.hit_stop_sequence {
                        guard.cancel_now();
                    }
                } else {
                    bulk_ids.push(id);
                }
            }
            TokenEvent::Done {
                stats,
                saved_state_id,
            } => {
                if let Some(ref mut dec) = decoder {
                    let tail = dec
                        .finish()
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    apply(parser.push(&tail).deltas);
                } else if !bulk_ids.is_empty() {
                    let full = tokenizer
                        .decode(&bulk_ids, false)
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    apply(parser.push(&full).deltas);
                }
                apply(parser.finish().deltas);

                let matched_stop = parser.matched_stop_sequence().map(str::to_owned);
                let finish_reason = if matched_stop.is_some() {
                    ChatFinishReason::StopSequence
                } else if !tool_calls.is_empty() {
                    ChatFinishReason::ToolCalls
                } else {
                    map_qwen4_finish_reason(stats.finish_reason)
                };
                return Ok(CollectedGeneration {
                    output: ChatCompletionOutput {
                        text,
                        reasoning,
                        tool_calls,
                        finish_reason,
                        matched_stop,
                        usage: ChatUsage {
                            prompt_tokens: stats.prompt_tokens,
                            completion_tokens: stats.generated_tokens,
                            cached_tokens: stats.cached_prefix_tokens,
                        },
                    },
                    saved_state_id,
                });
            }
            TokenEvent::Error(err) => return Err(ApiError::from(err)),
        }
    }

    Err(ApiError::internal(
        "inference stream terminated unexpectedly",
    ))
}

/// Validates the optional request `cache` directive (`"auto"` / `"drop"`).
///
/// `"drop"` lets ephemeral one-shot requests still read existing prefix-cache hits while skipping
/// prefix-cache insertion so they never evict hot multi-agent contexts (`clade:DES-476` P5).
pub(crate) fn parse_cache_drop(raw: Option<&str>) -> Result<bool, ApiError> {
    match raw.map(str::trim) {
        None | Some("" | "auto" | "default") => Ok(false),
        Some("drop") => Ok(true),
        Some(other) => Err(ApiError::bad_request(format!(
            "unsupported cache mode `{other}` (expected `auto` or `drop`)"
        ))),
    }
}

/// Stable fingerprint string reported in OpenAI responses for client cache / telemetry parity.
pub(crate) fn system_fingerprint() -> String {
    format!("fp_qwen4_rs_{VERSION}")
}

/// Maximum tool definitions accepted per request.
pub(crate) const MAX_TOOLS: usize = 256;

/// Validates and applies `choice` against `tools` and `messages`:
/// - `None`: clears `tools` so the chat template omits `<tools>`.
/// - `Required`: verifies `tools` is non-empty (unless continuing an already-tooled state) and adds
///   a concise directive without breaking continuation header stripping.
/// - `Named(name)`: verifies `name` exists in `tools` (unless continuing an already-tooled state),
///   narrows `tools` to that tool, and adds a concise directive.
pub(crate) fn apply_tool_choice(
    choice: &ResolvedToolChoice,
    tools: &mut Vec<ToolDefinition>,
    messages: &mut Vec<ChatMessage>,
    is_continuation: bool,
) -> Result<(), ApiError> {
    match choice {
        ResolvedToolChoice::Auto => Ok(()),
        ResolvedToolChoice::None => {
            tools.clear();
            if is_continuation {
                append_continuation_directive(
                    messages,
                    "Do not call any tools in this turn; respond in plain text only.",
                );
            }
            Ok(())
        }
        ResolvedToolChoice::Required => {
            if !is_continuation && tools.is_empty() {
                return Err(ApiError::bad_request(
                    "tool_choice requires at least one tool in `tools`",
                ));
            }
            let directive = "You must respond by calling one of the provided functions using the \
                             required tool call format.";
            if is_continuation {
                append_continuation_directive(messages, directive);
            } else {
                append_system_directive(messages, directive);
            }
            Ok(())
        }
        ResolvedToolChoice::Named(target) => {
            if !is_continuation {
                let matched = tools.iter().position(|t| {
                    t.function
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|n| n == target)
                });
                let Some(idx) = matched else {
                    return Err(ApiError::bad_request(format!(
                        "tool_choice specifies unknown tool `{target}`"
                    )));
                };
                let chosen = tools.swap_remove(idx);
                tools.clear();
                tools.push(chosen);
            }
            let directive = format!(
                "You must respond by calling the function `{target}` using the required tool call \
                 format."
            );
            if is_continuation {
                append_continuation_directive(messages, &directive);
            } else {
                append_system_directive(messages, &directive);
            }
            Ok(())
        }
    }
}

fn append_system_directive(messages: &mut Vec<ChatMessage>, directive: &str) {
    if let Some(first) = messages
        .first_mut()
        .filter(|m| m.role == "system" || m.role == "developer")
    {
        if !first.content.is_empty() {
            first.content.push_str("\n\n");
        }
        first.content.push_str(directive);
    } else {
        messages.insert(
            0,
            ChatMessage {
                role: "system".to_owned(),
                content: directive.to_owned(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        );
    }
}

/// Appends a tool-selection directive onto the trailing user/tool turn on a continuation request
/// so `render_chat_continuation` never receives a synthetic leading `system` message.
fn append_continuation_directive(messages: &mut Vec<ChatMessage>, directive: &str) {
    if let Some(last) = messages
        .last_mut()
        .filter(|m| m.role == "user" || m.role == "tool")
    {
        if !last.content.is_empty() {
            last.content.push_str("\n\n");
        }
        last.content.push_str(directive);
    } else {
        messages.push(ChatMessage {
            role: "user".to_owned(),
            content: directive.to_owned(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
    }
}

/// Byte threshold above which chat template rendering + BPE tokenization is offloaded to
/// Tokio's blocking pool so concurrent SSE streams and `/health` probes stay jitter-free.
const INLINE_TOKENIZE_BYTE_LIMIT: usize = 2048;

/// Estimates total character payload of a chat request to choose inline vs `spawn_blocking`.
fn estimate_chat_bytes(messages: &[ChatMessage], tools: &[ToolDefinition]) -> usize {
    let msg_bytes: usize = messages
        .iter()
        .map(|m| m.content.len() + m.reasoning_content.as_ref().map_or(0, String::len))
        .sum();
    msg_bytes + tools.len().saturating_mul(256)
}

/// Tokenizes a chat conversation and optionally compiles an `llguidance` matcher, running
/// inline for tiny low-latency prompts (`<= 2 KiB` without grammar) and offloading heavier work
/// to `tokio::task::spawn_blocking` so Tokio workers never stall active SSE streams.
///
/// When `is_continuation == true` (`state_id` is present), renders only the incremental messages
/// without duplicating the leading system/tools header (`clade:REV-57` C3). Otherwise computes
/// mid-prefill prefix-cache checkpoint offsets (`clade:REV-57` C2).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn prepare_prompt_and_guidance(
    tokenizer: &Qwen4Tokenizer,
    guidance: Option<&LazyGuidanceFactory>,
    messages: Vec<ChatMessage>,
    tools: Vec<ToolDefinition>,
    effort: ReasoningEffort,
    add_generation_prompt: bool,
    is_continuation: bool,
    constraint: Option<ResponseConstraint>,
) -> Result<(EncodedChatPrompt, Option<GuidanceMatcher>), ApiError> {
    let encode_sync = move |tok: &Qwen4Tokenizer,
                            msgs: &[ChatMessage],
                            ts: &[ToolDefinition]|
          -> Result<EncodedChatPrompt, ApiError> {
        if is_continuation {
            let token_ids = tok
                .encode_chat_continuation(msgs, effort, add_generation_prompt)
                .map_err(|e| ApiError::bad_request(e.to_string()))?;
            Ok(EncodedChatPrompt {
                token_ids,
                checkpoint_offsets: Vec::new(),
            })
        } else {
            tok.encode_chat_with_checkpoints(msgs, ts, effort, add_generation_prompt)
                .map_err(|e| ApiError::bad_request(e.to_string()))
        }
    };

    if constraint.is_none() && estimate_chat_bytes(&messages, &tools) <= INLINE_TOKENIZE_BYTE_LIMIT
    {
        let encoded = encode_sync(tokenizer, &messages, &tools)?;
        return Ok((encoded, None));
    }

    let tok = tokenizer.clone();
    let gf = guidance.cloned();
    task::spawn_blocking(move || {
        let matcher = match constraint {
            Some(ref c) => {
                let factory = gf
                    .as_ref()
                    .and_then(LazyGuidanceFactory::get_or_init)
                    .ok_or_else(|| {
                        ApiError::bad_request("structured output guidance engine is unavailable")
                    })?;
                Some(
                    factory
                        .create_matcher(c)
                        .map_err(|e| ApiError::bad_request(e.to_string()))?,
                )
            }
            None => None,
        };
        let encoded = encode_sync(&tok, &messages, &tools)?;
        Ok((encoded, matcher))
    })
    .await
    .map_err(|e| ApiError::internal(format!("prompt preparation task failed: {e}")))?
}

/// RAII guard held for the lifetime of an inference request or SSE stream.
///
/// Automatically triggers GPU cancellation when a streaming client disconnects mid-response,
/// releases the concurrency semaphore permit, and decrements the in-flight gauge.
#[derive(Debug)]
pub struct RequestGuard {
    cancel: Arc<AtomicBool>,
    metrics: Arc<ServerMetrics>,
    _permit: OwnedSemaphorePermit,
    lease: Option<ModelLease>,
}

impl RequestGuard {
    /// Creates a new request guard and increments the in-flight metric.
    #[must_use]
    pub fn new(
        cancel: Arc<AtomicBool>,
        metrics: Arc<ServerMetrics>,
        permit: OwnedSemaphorePermit,
    ) -> Self {
        metrics.inc_in_flight();
        Self {
            cancel,
            metrics,
            _permit: permit,
            lease: None,
        }
    }

    /// Attaches a [`ModelLease`] so the backing model stays resident in GPU memory for the full
    /// lifetime of this request or SSE stream.
    pub fn attach_lease(&mut self, lease: Option<ModelLease>) {
        self.lease = lease;
    }

    /// Signals cancellation explicitly (e.g. on stop-sequence match).
    pub fn cancel_now(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.metrics.dec_in_flight();
    }
}

/// `GET /health` readiness endpoint reporting live GPU actor status, hardware, NAX, and loaded
/// model info (`clade:REV-57` N4: returns `503 Service Unavailable` if the actor thread exited).
pub async fn health(State(state): State<AppState>) -> impl IntoResponse {
    if !state.is_healthy() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "unhealthy",
                "version": VERSION,
                "error": "inference actor thread is not running",
            })),
        );
    }
    let cfg = state.config.load();
    let mut aliases: Vec<&str> = cfg.aliases.keys().map(String::as_str).collect();
    aliases.sort_unstable();
    let engine_info = state
        .try_actor_if_loaded()
        .map(|(handle, _lease)| handle.info().clone());
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "version": VERSION,
            "loaded": engine_info.is_some(),
            "engine": engine_info,
            "models": aliases,
        })),
    )
}

/// Appends a text part after optional deterministic multimodal placeholders, inserting a newline
/// separator when needed so adjacent placeholder and text tokens stay prefix-cache stable
/// (`clade:RES-236` P2-7).
pub(crate) fn push_text_part(out: &mut String, after_placeholder: &mut bool, text: &str) {
    if text.is_empty() {
        return;
    }
    if *after_placeholder && !text.starts_with('\n') && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(text);
    *after_placeholder = false;
}

/// Appends a deterministic placeholder for a multimodal attachment in text-only Qwen4 routes so
/// multi-turn agent clients (e.g. Claude Code / OpenAI SDKs) stay prefix-cache stable instead of
/// failing with 400 (`clade:RES-236` P2-7).
pub(crate) fn push_multimodal_placeholder(
    out: &mut String,
    after_placeholder: &mut bool,
    placeholder: &str,
) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(placeholder);
    *after_placeholder = true;
}

/// `GET /metrics` Prometheus text exposition endpoint.
pub async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        state.metrics.render_prometheus(),
    )
}
