//! HTTP route handlers for OpenAI, Anthropic, `/v1/state/*`, health, and Prometheus metrics.

pub mod anthropic;
pub mod contexts;
pub mod conversations;
pub(crate) mod multimodal;
pub mod openai;
pub mod responses;
pub mod sandbox;
pub mod state;

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    extract::State,
    http::{StatusCode, header},
    response::IntoResponse,
};
use serde_json::json;
use tensa_qwen4::{
    core::{ChatMessage, ReasoningEffort, ResponseConstraint, ToolDefinition, VERSION},
    tokenizer::{EncodedChatPrompt, GuidanceMatcher, Qwen4Tokenizer},
};
use tensa_runtime::ModelLease;
use tokio::{sync::OwnedSemaphorePermit, task};

use super::{AppState, LazyGuidanceFactory, metrics::ServerMetrics, middleware::ApiError};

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

/// Current UNIX epoch seconds.
pub(crate) fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Canonical resolved tool-selection policy shared across OpenAI Chat, Responses, and Anthropic
/// Messages endpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResolvedToolChoice {
    /// Model may choose whether to call any provided tool (default).
    Auto,
    /// Suppresses all tool definitions so the model replies in plain text only.
    None,
    /// Model must invoke at least one provided tool.
    Required,
    /// Model must invoke the specific named tool.
    Named(String),
}

/// Maximum tool definitions accepted per request.
pub(crate) const MAX_TOOLS: usize = 256;

/// Maximum content blocks/parts accepted inside a single message.
pub(crate) const MAX_CONTENT_PARTS: usize = 128;

/// Validates an OpenAI / Responses message role against the strict allowlist and normalizes
/// `"developer"` -> `"system"` so Qwen4's chat template and prefix-cache system-header checkpoints
/// stay injection-proof and consistent.
pub(crate) fn validate_and_normalize_openai_role(role: &str) -> Result<String, ApiError> {
    match role {
        "system" | "developer" => Ok("system".to_owned()),
        "user" | "assistant" | "tool" => Ok(role.to_owned()),
        other => Err(ApiError::bad_request(format!(
            "unsupported message role `{other}` (expected `system`, `developer`, `user`, \
             `assistant`, or `tool`)"
        ))),
    }
}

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
