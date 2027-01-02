//! Unified 5-endpoint OpenAI + Anthropic HTTP protocol dispatcher shared across built-in chat
//! model families (`mla_lm`, `blueprint_lm`, `gemma4`, `nemotron`, `inkling2`).
#![forbid(unsafe_code)]

use std::{
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use axum::{http::HeaderMap, response::Response};
use serde_json::Value;
use tokio::sync::{mpsc, watch};

use super::{
    ChatApiError, ChatBoxFuture, ChatCompletionOutput, ChatEngineBackend, ChatStreamEvent,
    NormalizedToolDef, RequestLifecycleGuard, ResolvedToolChoice,
    anthropic::{
        AnthropicCountTokensRequest, AnthropicMessagesRequest, AnthropicSseConfig,
        build_anthropic_count_tokens_response, build_anthropic_message_json,
        build_anthropic_messages_sse, parse_anthropic_tool_choice, parse_anthropic_tools,
    },
    keep_alive_from_headers,
    messages::{
        MessageParsePolicy, NormalizedMessage, parse_anthropic_as_messages, parse_openai_messages,
        parse_responses_messages,
    },
    new_wire_id,
    openai::{
        ChatSseConfig, ChatSseUsageMode, DEFAULT_MAX_STOP_BYTES, DEFAULT_MAX_STOP_SEQUENCES,
        OpenAiChatRequest, OpenAiCompletionRequest, OpenAiResponsesRequest, StopSpec,
        TextCompletionSseConfig, build_chat_completion_json, build_chat_completion_sse,
        build_responses_json, build_responses_sse, build_text_completion_json_with_details,
        build_text_completion_sse, collect_chat_stream_output, extract_completion_prompt, json_ok,
        parse_openai_tool_choice, parse_openai_tools, parse_stop_value, validate_stop_spec,
        validate_stop_value,
    },
    unix_timestamp,
};

const STRICT_MAX_COMPLETION_PROMPT_BYTES: usize = 2 * 1024 * 1024;
const STRICT_SSE_KEEP_ALIVE_SECS: u64 = 15;

/// Normalized chat/responses/Anthropic request handed to [`ChatProtocolService::lower_chat`] and
/// [`ChatProtocolService::count_tokens`].
#[derive(Debug, Default)]
pub struct NormalizedChatRequest {
    /// Resolved target model ID.
    pub model_id: String,
    /// Optional keep-alive TTL from `X-Tensa-Keep-Alive`.
    pub keep_alive: Option<Duration>,
    /// Normalized conversation messages.
    pub messages: Vec<NormalizedMessage>,
    /// Normalized function tool declarations.
    pub tools: Vec<NormalizedToolDef>,
    /// Normalized tool-choice directive.
    pub tool_choice: ResolvedToolChoice,
    /// Optional OpenAI `response_format` JSON value.
    pub response_format: Option<Value>,
    /// Optional max output tokens.
    pub max_tokens: Option<usize>,
    /// Optional sampling temperature.
    pub temperature: Option<f32>,
    /// Optional Top-P cutoff.
    pub top_p: Option<f32>,
    /// Optional Top-K cutoff.
    pub top_k: Option<usize>,
    /// Optional repetition penalty.
    pub repetition_penalty: Option<f32>,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
    /// Validated/normalized stop sequences.
    pub stop_sequences: Vec<String>,
    /// Explicit thinking toggle (OpenAI Chat).
    pub enable_thinking: Option<bool>,
    /// Reasoning effort string (OpenAI Chat / Responses).
    pub reasoning_effort: Option<String>,
    /// Optional explicit thinking token budget.
    pub thinking_budget: Option<usize>,
    /// Optional `chat_template_kwargs`.
    pub chat_template_kwargs: Option<Value>,
    /// Optional Anthropic `thinking` JSON object.
    pub anthropic_thinking: Option<Value>,
    /// True when originating from `/v1/responses`.
    pub is_responses: bool,
    /// True when originating from `/v1/messages*`.
    pub is_anthropic: bool,
}

/// Normalized legacy `/v1/completions` request handed to [`ChatProtocolService::lower_completion`].
#[derive(Debug)]
pub struct NormalizedCompletionRequest {
    /// Resolved target model ID.
    pub model_id: String,
    /// Optional keep-alive TTL from `X-Tensa-Keep-Alive`.
    pub keep_alive: Option<Duration>,
    /// Raw text prompt.
    pub prompt: String,
    /// Optional max output tokens.
    pub max_tokens: Option<usize>,
    /// Optional sampling temperature.
    pub temperature: Option<f32>,
    /// Optional Top-P cutoff.
    pub top_p: Option<f32>,
    /// Optional Top-K cutoff.
    pub top_k: Option<usize>,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
    /// Validated/normalized stop sequences.
    pub stop_sequences: Vec<String>,
}

/// Declarative per-family HTTP/SSE and validation policy for [`ChatProtocolService`].
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub struct ProtocolPolicy {
    /// Host routing family slug.
    pub family: &'static str,
    /// Prometheus exposition prefix.
    pub prometheus_prefix: &'static str,
    /// Human-readable family label used in bad-request diagnostics.
    pub label: &'static str,
    /// Strict multimodal profile (`gemma4`, `inkling2`): enforces 404 on unknown models, strict
    /// tools/stops/single-prompt bounds, `'_'` wire IDs, 15s SSE keep-alive, streaming shutdown,
    /// initial role chunk, `[DONE]` on error, and detailed streaming `/v1/responses`.
    pub strict: bool,
    /// Message & content-part parsing policy.
    pub msg_policy: MessageParsePolicy,
    /// Reject `n != 1` on `/v1/chat/completions`.
    pub reject_chat_n_gt_1: bool,
    /// Reject `n != 1` on `/v1/completions`.
    pub reject_completion_n_gt_1: bool,
    /// Optional upper bound on tool declarations.
    pub max_tools: Option<usize>,
    /// Parse `tool_choice` into [`ResolvedToolChoice`].
    pub parse_tool_choice: bool,
    /// Stop-sequence count and byte bounds (applied when `strict == true`).
    pub max_stop_count: usize,
    /// Stop-sequence max UTF-8 bytes (applied when `strict == true`).
    pub max_stop_bytes: usize,
    /// Track incomplete drops as cancellations/failures.
    pub track_incomplete: bool,
    /// Race executor futures against `shutdown_rx` via `tokio::select!`.
    pub select_shutdown: bool,
    /// Emit `content: null` in OpenAI chat JSON when text is empty and tool calls are present.
    pub null_content_on_tool_calls: bool,
    /// Usage chunk mode when `stream_options.include_usage` is not explicitly set.
    pub chat_sse_default_usage_mode: ChatSseUsageMode,
    /// Emit a separate trailing usage chunk when `stream_options.include_usage == true`.
    pub chat_sse_separate_usage_when_requested: bool,
    /// Include `prompt_tokens_details.cached_tokens` in non-streaming `/v1/completions` JSON.
    pub completion_json_include_cached_details: bool,
    /// Include `usage` on the final `/v1/completions` SSE chunk.
    pub completion_sse_include_final_usage: bool,
}

impl ProtocolPolicy {
    /// Base lenient text-serving policy (`nemotron`, `mla_lm`, `blueprint_lm`).
    pub const fn lenient_base(
        family: &'static str,
        prometheus_prefix: &'static str,
        label: &'static str,
    ) -> Self {
        Self {
            family,
            prometheus_prefix,
            label,
            strict: false,
            msg_policy: MessageParsePolicy::LENIENT_TEXT,
            reject_chat_n_gt_1: false,
            reject_completion_n_gt_1: false,
            max_tools: None,
            parse_tool_choice: false,
            max_stop_count: DEFAULT_MAX_STOP_SEQUENCES,
            max_stop_bytes: DEFAULT_MAX_STOP_BYTES,
            track_incomplete: true,
            select_shutdown: false,
            null_content_on_tool_calls: false,
            chat_sse_default_usage_mode: ChatSseUsageMode::InlineFinalChunk,
            chat_sse_separate_usage_when_requested: false,
            completion_json_include_cached_details: false,
            completion_sse_include_final_usage: true,
        }
    }

    /// Base strict multimodal policy (`gemma4`, `inkling2`).
    pub const fn strict_multimodal(
        family: &'static str,
        label: &'static str,
        msg_policy: MessageParsePolicy,
        max_tools: usize,
        max_stop_count: usize,
        max_stop_bytes: usize,
    ) -> Self {
        Self {
            family,
            prometheus_prefix: family,
            label,
            strict: true,
            msg_policy,
            reject_chat_n_gt_1: true,
            reject_completion_n_gt_1: false,
            max_tools: Some(max_tools),
            parse_tool_choice: false,
            max_stop_count,
            max_stop_bytes,
            track_incomplete: true,
            select_shutdown: false,
            null_content_on_tool_calls: false,
            chat_sse_default_usage_mode: ChatSseUsageMode::InlineFinalChunk,
            chat_sse_separate_usage_when_requested: false,
            completion_json_include_cached_details: false,
            completion_sse_include_final_usage: true,
        }
    }

    const fn id_sep(&self) -> char {
        if self.strict { '_' } else { '-' }
    }

    const fn keep_alive_secs(&self) -> Option<u64> {
        if self.strict {
            Some(STRICT_SSE_KEEP_ALIVE_SECS)
        } else {
            None
        }
    }
}

/// Family-specific request lowering and execution contract driven by the shared 5-endpoint
/// HTTP handlers in this module.
pub trait ChatProtocolService: ChatEngineBackend + 'static {
    /// Family-specific chat generation request payload.
    type ChatReq: Send;
    /// Family-specific raw text completion request payload.
    type CompletionReq: Send;
    /// Underlying streaming channel event item emitted by the family's executor.
    type StreamItem: Send + 'static;

    /// Wire-format, validation, and lifecycle policy for this family.
    const POLICY: ProtocolPolicy;

    /// Maps one family stream item into the canonical [`ChatStreamEvent`].
    fn map_stream_event(item: Self::StreamItem) -> Option<ChatStreamEvent>;
    /// Lowers a normalized chat/responses/Anthropic request into `Self::ChatReq`.
    fn lower_chat(
        &self,
        headers: &HeaderMap,
        req: NormalizedChatRequest,
    ) -> Result<Self::ChatReq, ChatApiError>;
    /// Lowers a normalized legacy completion request into `Self::CompletionReq`.
    fn lower_completion(
        &self,
        headers: &HeaderMap,
        req: NormalizedCompletionRequest,
    ) -> Result<Self::CompletionReq, ChatApiError>;
    /// Counts prompt tokens for a normalized Anthropic `count_tokens` request.
    fn count_tokens(
        &self,
        req: NormalizedChatRequest,
    ) -> ChatBoxFuture<'_, Result<usize, ChatApiError>>;
    /// Starts streaming chat generation.
    fn start_chat_stream(
        &self,
        req: Self::ChatReq,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<Self::StreamItem>, ChatApiError>>;
    /// Starts streaming raw completion generation.
    fn start_completion_stream(
        &self,
        req: Self::CompletionReq,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<Self::StreamItem>, ChatApiError>>;
    /// Executes non-streaming chat generation (defaults to collecting [`Self::start_chat_stream`]).
    fn run_chat(
        &self,
        req: Self::ChatReq,
        cancel: Arc<AtomicBool>,
        shutdown_rx: Option<watch::Receiver<bool>>,
    ) -> ChatBoxFuture<'_, Result<ChatCompletionOutput, ChatApiError>> {
        Box::pin(async move {
            let rx = self.start_chat_stream(req, cancel).await?;
            collect_chat_stream_output(rx, shutdown_rx, None, Self::map_stream_event).await
        })
    }
    /// Executes non-streaming completion generation (defaults to collecting
    /// [`Self::start_completion_stream`]).
    fn run_completion(
        &self,
        req: Self::CompletionReq,
        cancel: Arc<AtomicBool>,
        shutdown_rx: Option<watch::Receiver<bool>>,
    ) -> ChatBoxFuture<'_, Result<ChatCompletionOutput, ChatApiError>> {
        Box::pin(async move {
            let rx = self.start_completion_stream(req, cancel).await?;
            collect_chat_stream_output(rx, shutdown_rx, None, Self::map_stream_event).await
        })
    }
}

/// Implements the 4 executor-forwarding methods of [`ChatProtocolService`] for states whose
/// `self.executor` provides `generate_chat{,_stream}` and `generate_completion{,_stream}`.
#[macro_export]
#[doc(hidden)]
macro_rules! impl_chat_protocol_executor_forward {
    ($map_output:path) => {
        fn start_chat_stream(
            &self,
            req: Self::ChatReq,
            cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        ) -> $crate::chat_runtime::ChatBoxFuture<
            '_,
            Result<
                tokio::sync::mpsc::Receiver<Self::StreamItem>,
                $crate::chat_runtime::ChatApiError,
            >,
        > {
            self.executor.generate_chat_stream(req, cancel)
        }
        fn start_completion_stream(
            &self,
            req: Self::CompletionReq,
            cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        ) -> $crate::chat_runtime::ChatBoxFuture<
            '_,
            Result<
                tokio::sync::mpsc::Receiver<Self::StreamItem>,
                $crate::chat_runtime::ChatApiError,
            >,
        > {
            self.executor.generate_completion_stream(req, cancel)
        }
        fn run_chat(
            &self,
            req: Self::ChatReq,
            cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
            _shutdown_rx: Option<tokio::sync::watch::Receiver<bool>>,
        ) -> $crate::chat_runtime::ChatBoxFuture<
            '_,
            Result<$crate::chat_runtime::ChatCompletionOutput, $crate::chat_runtime::ChatApiError>,
        > {
            Box::pin(async move {
                Ok($map_output(
                    &self.executor.generate_chat(req, cancel).await?,
                ))
            })
        }
        fn run_completion(
            &self,
            req: Self::CompletionReq,
            cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
            _shutdown_rx: Option<tokio::sync::watch::Receiver<bool>>,
        ) -> $crate::chat_runtime::ChatBoxFuture<
            '_,
            Result<$crate::chat_runtime::ChatCompletionOutput, $crate::chat_runtime::ChatApiError>,
        > {
            Box::pin(async move {
                Ok($map_output(
                    &self.executor.generate_completion(req, cancel).await?,
                ))
            })
        }
    };
}

fn check_upfront_shutdown<S: ChatProtocolService>(state: &S) -> Result<(), ChatApiError> {
    if !S::POLICY.strict {
        state.check_not_shutting_down()?;
    }
    Ok(())
}

fn resolve_model<S: ChatProtocolService>(
    state: &S,
    requested: Option<String>,
) -> Result<String, ChatApiError> {
    if S::POLICY.strict {
        match requested
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            None => Ok(state.default_model_id().to_owned()),
            Some(id) if state.matches_model(id) => Ok(id.to_owned()),
            Some(id) => Err(ChatApiError::not_found(format!(
                "unknown {} model `{id}`",
                S::POLICY.label
            ))),
        }
    } else {
        Ok(requested.unwrap_or_else(|| state.default_model_id().to_owned()))
    }
}

fn parse_stops(p: &ProtocolPolicy, stop: Option<Value>) -> Result<Vec<String>, ChatApiError> {
    if p.strict {
        validate_stop_value(stop, p.max_stop_count, p.max_stop_bytes)
    } else {
        Ok(parse_stop_value(stop))
    }
}

fn parse_openai_tools_and_choice(
    p: &ProtocolPolicy,
    raw_tools: &[Value],
    raw_choice: Option<Value>,
) -> Result<(Vec<NormalizedToolDef>, ResolvedToolChoice), ChatApiError> {
    let tools = parse_openai_tools(
        raw_tools,
        p.strict,
        p.max_tools,
        p.msg_policy.validate_tool_name,
    )?;
    let choice = if p.parse_tool_choice {
        parse_openai_tool_choice(raw_choice, p.msg_policy.validate_tool_name)?
    } else {
        ResolvedToolChoice::Auto
    };
    Ok((tools, choice))
}

async fn run_guarded<S: ChatProtocolService, T>(
    shutdown_rx: &mut Option<watch::Receiver<bool>>,
    cancel: &Arc<AtomicBool>,
    guard: &mut RequestLifecycleGuard,
    fut: impl Future<Output = Result<T, ChatApiError>>,
) -> Result<T, ChatApiError> {
    let res = if S::POLICY.select_shutdown
        && let Some(srx) = shutdown_rx.as_mut()
    {
        tokio::select! {
            biased;
            () = tensa_server::wait_shutdown_rx(srx) => {
                cancel.store(true, Ordering::Release);
                return Err(ChatApiError::service_unavailable("server shutting down", 1));
            }
            res = fut => res,
        }
    } else {
        fut.await
    };
    res.inspect_err(|_| guard.mark_failed())
}

#[allow(clippy::too_many_arguments)]
async fn execute_endpoint<S: ChatProtocolService, Req>(
    state: &S,
    stream: bool,
    id: String,
    model: String,
    req: Req,
    run_non_stream: impl FnOnce(
        &S,
        Req,
        Arc<AtomicBool>,
        Option<watch::Receiver<bool>>,
    ) -> ChatBoxFuture<'_, Result<ChatCompletionOutput, ChatApiError>>,
    render_json: impl FnOnce(&str, &str, &ChatCompletionOutput) -> Value,
    start_stream: impl FnOnce(
        &S,
        Req,
        Arc<AtomicBool>,
    )
        -> ChatBoxFuture<'_, Result<mpsc::Receiver<S::StreamItem>, ChatApiError>>,
    render_sse: impl FnOnce(
        String,
        String,
        mpsc::Receiver<S::StreamItem>,
        Option<watch::Receiver<bool>>,
        RequestLifecycleGuard,
    ) -> Response,
) -> Result<Response, ChatApiError> {
    let p = S::POLICY;
    let cancel = Arc::new(AtomicBool::new(false));
    let counters = Arc::clone(state.metrics().counters());
    let mut guard = if p.track_incomplete {
        RequestLifecycleGuard::new_track_incomplete(Arc::clone(&cancel), counters)
    } else {
        RequestLifecycleGuard::new_cancel_on_drop(Arc::clone(&cancel), counters)
    };
    let mut shutdown_rx =
        (p.select_shutdown || p.strict).then(|| state.shutdown_signal().subscribe());
    if !stream {
        let stream_sd = (!p.select_shutdown).then(|| shutdown_rx.take()).flatten();
        let output = run_guarded::<S, _>(
            &mut shutdown_rx,
            &cancel,
            &mut guard,
            run_non_stream(state, req, Arc::clone(&cancel), stream_sd),
        )
        .await?;
        guard.mark_completed();
        return Ok(json_ok(render_json(&id, &model, &output)));
    }
    let rx = run_guarded::<S, _>(
        &mut shutdown_rx,
        &cancel,
        &mut guard,
        start_stream(state, req, Arc::clone(&cancel)),
    )
    .await?;
    Ok(render_sse(id, model, rx, shutdown_rx, guard))
}

/// Shared `POST /v1/chat/completions` handler for any [`ChatProtocolService`].
///
/// # Errors
///
/// Returns [`ChatApiError`] on invalid payloads, shutdown, overload, or inference failure.
pub async fn handle_chat_completions<S: ChatProtocolService>(
    state: &S,
    headers: HeaderMap,
    req: OpenAiChatRequest,
) -> Result<Response, ChatApiError> {
    let p = S::POLICY;
    check_upfront_shutdown(state)?;
    if p.reject_chat_n_gt_1 && req.n.is_some_and(|n| n != 1) {
        return Err(ChatApiError::bad_request("only `n = 1` is supported"));
    }
    let model = resolve_model(state, req.model)?;
    let messages = parse_openai_messages(&req.messages, &p.msg_policy)?;
    let (tools, tool_choice) = parse_openai_tools_and_choice(&p, &req.tools, req.tool_choice)?;
    let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
    let input = state.lower_chat(
        &headers,
        NormalizedChatRequest {
            model_id: model.clone(),
            keep_alive: keep_alive_from_headers(&headers),
            messages,
            tools,
            tool_choice,
            response_format: req.response_format,
            max_tokens: req.max_completion_tokens.or(req.max_tokens),
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            repetition_penalty: req.repetition_penalty,
            seed: req.seed,
            stop_sequences: parse_stops(&p, req.stop)?,
            enable_thinking: req.enable_thinking,
            reasoning_effort: req.reasoning_effort,
            thinking_budget: req.thinking_budget,
            chat_template_kwargs: req.chat_template_kwargs,
            ..NormalizedChatRequest::default()
        },
    )?;
    let (id, created) = (new_wire_id("chatcmpl", p.id_sep()), unix_timestamp());
    let usage_mode = if include_usage && p.chat_sse_separate_usage_when_requested {
        ChatSseUsageMode::SeparateUsageChunk
    } else {
        p.chat_sse_default_usage_mode
    };
    execute_endpoint(
        state,
        req.stream,
        id,
        model,
        input,
        S::run_chat,
        |id, m, out| {
            build_chat_completion_json(id, created, m, out, p.null_content_on_tool_calls, true)
        },
        S::start_chat_stream,
        |id, m, rx, sd, g| {
            build_chat_completion_sse(
                ChatSseConfig {
                    id,
                    model: m,
                    created,
                    emit_initial_role: p.strict,
                    usage_mode,
                    include_cached_details: true,
                    emit_done_on_error: p.strict,
                    keep_alive_secs: p.keep_alive_secs(),
                },
                rx,
                sd,
                Some(g),
                S::map_stream_event,
            )
        },
    )
    .await
}

/// Shared `POST /v1/completions` handler for any [`ChatProtocolService`].
///
/// # Errors
///
/// Returns [`ChatApiError`] on invalid payloads, shutdown, overload, or inference failure.
pub async fn handle_completions<S: ChatProtocolService>(
    state: &S,
    headers: HeaderMap,
    req: OpenAiCompletionRequest,
) -> Result<Response, ChatApiError> {
    let p = S::POLICY;
    check_upfront_shutdown(state)?;
    if p.reject_completion_n_gt_1 && req.n.is_some_and(|n| n != 1) {
        return Err(ChatApiError::bad_request("only `n = 1` is supported"));
    }
    let prompt = extract_completion_prompt(
        req.prompt,
        p.strict,
        p.strict.then_some(STRICT_MAX_COMPLETION_PROMPT_BYTES),
    )?;
    let model = resolve_model(state, req.model)?;
    let input = state.lower_completion(
        &headers,
        NormalizedCompletionRequest {
            model_id: model.clone(),
            keep_alive: keep_alive_from_headers(&headers),
            prompt,
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            seed: req.seed,
            stop_sequences: parse_stops(&p, req.stop)?,
        },
    )?;
    let (id, created) = (new_wire_id("cmpl", p.id_sep()), unix_timestamp());
    execute_endpoint(
        state,
        req.stream,
        id,
        model,
        input,
        S::run_completion,
        |id, m, out| {
            build_text_completion_json_with_details(
                id,
                created,
                m,
                out,
                p.completion_json_include_cached_details,
            )
        },
        S::start_completion_stream,
        |id, m, rx, sd, g| {
            build_text_completion_sse(
                TextCompletionSseConfig {
                    id,
                    model: m,
                    created,
                    include_final_usage: p.completion_sse_include_final_usage,
                    emit_done_on_error: p.strict,
                    keep_alive_secs: p.keep_alive_secs(),
                },
                rx,
                sd,
                Some(g),
                S::map_stream_event,
            )
        },
    )
    .await
}

/// Shared `POST /v1/responses` handler for any [`ChatProtocolService`].
///
/// # Errors
///
/// Returns [`ChatApiError`] on invalid payloads, shutdown, overload, or inference failure.
pub async fn handle_responses<S: ChatProtocolService>(
    state: &S,
    headers: HeaderMap,
    req: OpenAiResponsesRequest,
) -> Result<Response, ChatApiError> {
    let p = S::POLICY;
    check_upfront_shutdown(state)?;
    let model = resolve_model(state, req.model)?;
    let messages =
        parse_responses_messages(req.instructions.as_deref(), &req.input, &p.msg_policy)?;
    let (tools, tool_choice) = parse_openai_tools_and_choice(&p, &req.tools, req.tool_choice)?;
    let input = state.lower_chat(
        &headers,
        NormalizedChatRequest {
            model_id: model.clone(),
            keep_alive: keep_alive_from_headers(&headers),
            messages,
            tools,
            tool_choice,
            max_tokens: req.max_output_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            seed: req.seed,
            stop_sequences: parse_stops(&p, req.stop)?,
            reasoning_effort: req.reasoning.and_then(|r| r.effort),
            is_responses: true,
            ..NormalizedChatRequest::default()
        },
    )?;
    let (response_id, created) = (new_wire_id("resp", '_'), unix_timestamp());
    execute_endpoint(
        state,
        req.stream && p.strict,
        response_id,
        model,
        input,
        S::run_chat,
        |id, m, out| build_responses_json(id, m, created, out, None, &[], p.strict),
        S::start_chat_stream,
        |id, m, rx, sd, g| {
            build_responses_sse(
                id,
                m,
                created,
                p.keep_alive_secs(),
                rx,
                sd,
                Some(g),
                S::map_stream_event,
            )
        },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
fn normalize_anthropic<S: ChatProtocolService>(
    state: &S,
    headers: &HeaderMap,
    model: Option<String>,
    system: Option<Value>,
    raw_messages: &[Value],
    raw_tools: &[Value],
    raw_tool_choice: Option<Value>,
    thinking: Option<Value>,
) -> Result<NormalizedChatRequest, ChatApiError> {
    let p = S::POLICY;
    Ok(NormalizedChatRequest {
        model_id: resolve_model(state, model)?,
        keep_alive: keep_alive_from_headers(headers),
        messages: parse_anthropic_as_messages(system.as_ref(), raw_messages, &p.msg_policy)?,
        tools: parse_anthropic_tools(raw_tools, p.max_tools, p.msg_policy.validate_tool_name)?,
        tool_choice: if p.parse_tool_choice {
            parse_anthropic_tool_choice(raw_tool_choice, p.msg_policy.validate_tool_name)?
        } else {
            ResolvedToolChoice::Auto
        },
        anthropic_thinking: thinking,
        is_anthropic: true,
        ..NormalizedChatRequest::default()
    })
}

/// Shared `POST /v1/messages` (Anthropic Messages API) handler for any [`ChatProtocolService`].
///
/// # Errors
///
/// Returns [`ChatApiError`] on invalid payloads, shutdown, overload, or inference failure.
pub async fn handle_anthropic_messages<S: ChatProtocolService>(
    state: &S,
    headers: HeaderMap,
    req: AnthropicMessagesRequest,
) -> Result<Response, ChatApiError> {
    let p = S::POLICY;
    check_upfront_shutdown(state)?;
    let mut norm = normalize_anthropic(
        state,
        &headers,
        req.model,
        req.system,
        &req.messages,
        &req.tools,
        req.tool_choice,
        req.thinking,
    )?;
    norm.max_tokens = req.max_tokens;
    norm.temperature = req.temperature;
    norm.top_p = req.top_p;
    norm.top_k = req.top_k;
    norm.stop_sequences = if p.strict {
        validate_stop_spec(
            req.stop_sequences
                .filter(|v| !v.is_empty())
                .map(StopSpec::Multiple),
            p.max_stop_count,
            p.max_stop_bytes,
        )?
    } else {
        req.stop_sequences.unwrap_or_default()
    };
    let model = norm.model_id.clone();
    let input = state.lower_chat(&headers, norm)?;
    let msg_id = new_wire_id("msg", '_');
    execute_endpoint(
        state,
        req.stream,
        msg_id,
        model,
        input,
        S::run_chat,
        build_anthropic_message_json,
        S::start_chat_stream,
        |id, m, rx, sd, g| {
            build_anthropic_messages_sse(
                AnthropicSseConfig {
                    msg_id: id,
                    model_id: m,
                    keep_alive_secs: p.keep_alive_secs(),
                },
                rx,
                sd,
                Some(g),
                S::map_stream_event,
            )
        },
    )
    .await
}

/// Shared `POST /v1/messages/count_tokens` handler for any [`ChatProtocolService`].
///
/// # Errors
///
/// Returns [`ChatApiError`] on invalid payloads, shutdown, or tokenization failure.
pub async fn handle_anthropic_count_tokens<S: ChatProtocolService>(
    state: &S,
    headers: HeaderMap,
    req: AnthropicCountTokensRequest,
) -> Result<Response, ChatApiError> {
    check_upfront_shutdown(state)?;
    let norm = normalize_anthropic(
        state,
        &headers,
        req.model,
        req.system,
        &req.messages,
        &req.tools,
        req.tool_choice,
        req.thinking,
    )?;
    Ok(build_anthropic_count_tokens_response(
        state.count_tokens(norm).await?,
    ))
}
