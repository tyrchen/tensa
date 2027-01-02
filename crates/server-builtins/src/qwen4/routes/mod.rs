//! HTTP route handlers for OpenAI, Anthropic, `/v1/state/*`, health, and Prometheus metrics.

pub mod anthropic;
pub mod contexts;
pub mod conversations;
pub(crate) mod messages;
pub(crate) mod multimodal;
pub mod openai;
pub mod responses;
pub mod sandbox;
pub mod state;
pub(crate) mod stream;

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use axum::{
    Json,
    extract::State,
    http::{StatusCode, header},
    response::IntoResponse,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_qwen4::{
    core::{
        ChatMessage, ReasoningEffort, ResponseConstraint, SamplingParams, StateId, ToolDefinition,
        VERSION, VirtualModelAlias,
    },
    tokenizer::{
        EncodedChatPrompt, GuidanceMatcher, Qwen4Tokenizer, ToolParamSchemas,
        assistant_prefill_has_content, extract_tool_param_types,
    },
};
use tensa_runtime::ModelLease;
use tokio::{
    sync::{OwnedSemaphorePermit, mpsc, oneshot},
    task,
};

pub(crate) use self::{
    messages::ConvertedMessages,
    stream::{CollectedGeneration, ParseMode, Qwen4ChatEventSource, collect_qwen4_generation},
};
use super::{
    AppState, LazyGuidanceFactory,
    actor::{ActorCommand, ActorHandle, GenerateCommand, TokenEvent},
    metrics::ServerMetrics,
    middleware::ApiError,
};
pub(crate) use crate::chat_runtime::{ResolvedToolChoice, openai::StopSpec, unix_timestamp};

/// Maximum simultaneous MTP-burst tokens coalesced into a single SSE decode+frame pass.
pub(crate) const MAX_SSE_COALESCE_TOKENS: usize = 16;

/// Maximum tool definitions accepted per request.
pub(crate) const MAX_TOOLS: usize = 256;

/// Byte threshold above which tokenization is offloaded to Tokio's blocking pool.
pub(crate) const INLINE_TOKENIZE_BYTE_LIMIT: usize = 2048;

/// Shared sampling, streaming, and state-control fields flattened into Qwen4 OpenAI, Completions,
/// Anthropic, and Responses requests.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct Qwen4SamplingFields {
    #[serde(default)]
    pub(crate) temperature: Option<f32>,
    #[serde(default)]
    pub(crate) top_p: Option<f32>,
    #[serde(default)]
    pub(crate) top_k: Option<usize>,
    #[serde(default)]
    pub(crate) min_p: Option<f32>,
    #[serde(default)]
    pub(crate) repetition_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) presence_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) frequency_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) seed: Option<u64>,
    #[serde(default)]
    pub(crate) stream: bool,
    /// Private extension: continue directly from a `/v1/state/snapshot` or `/v1/state/fork`
    /// handle.
    #[serde(default)]
    pub(crate) state_id: Option<StateId>,
    /// Private extension: persist the post-generation hybrid state and return its new `state_id`.
    #[serde(default)]
    pub(crate) save_state: bool,
    /// Prefix-cache write policy (`"auto"` default, `"drop"` skips inserting ephemeral turns).
    #[serde(default, alias = "cacheMode")]
    pub(crate) cache: Option<String>,
}

impl Qwen4SamplingFields {
    /// Builds and validates [`SamplingParams`] from alias defaults and request overrides.
    pub(crate) fn build_sampling_params(
        &self,
        alias: &VirtualModelAlias,
        max_tokens: Option<usize>,
        stop_sequences: &[String],
    ) -> Result<SamplingParams, ApiError> {
        let mut params = SamplingParams::default();
        params.temperature = self.temperature.unwrap_or(alias.default_temperature);
        params.top_p = self.top_p.unwrap_or(alias.default_top_p);
        params.top_k = self.top_k.unwrap_or(0);
        params.min_p = self.min_p.unwrap_or(0.0);
        params.repetition_penalty = self.repetition_penalty.unwrap_or(1.0);
        params.presence_penalty = self.presence_penalty.unwrap_or(0.0);
        params.frequency_penalty = self.frequency_penalty.unwrap_or(0.0);
        params.seed = self.seed;
        params.max_tokens = max_tokens.unwrap_or(alias.default_max_tokens);
        params.stop_sequences = stop_sequences.to_vec();
        params
            .validate()
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
        Ok(params)
    }
}

/// OpenAI `stream_options` object preserving Qwen4's default-`true` `include_usage` semantics.
#[derive(Debug, Deserialize)]
pub(crate) struct Qwen4StreamOptions {
    #[serde(default)]
    pub(crate) include_usage: Option<bool>,
}

/// Extracts stop strings from an optional [`StopSpec`].
pub(crate) fn stop_spec_to_vec(stop: Option<StopSpec>) -> Vec<String> {
    match stop {
        Some(StopSpec::Single(s)) => vec![s],
        Some(StopSpec::Multiple(v)) => v,
        None => Vec::new(),
    }
}

/// Parses OpenAI `response_format`, Responses `text.format`, or Anthropic `output_config.format`
/// JSON objects into a unified [`ResponseConstraint`].
pub(crate) fn parse_constraint_value(
    raw: Option<Value>,
    prefix: &str,
    default_schema_name: &str,
    allow_regex_lark: bool,
) -> Result<Option<ResponseConstraint>, ApiError> {
    let Some(val) = raw else {
        return Ok(None);
    };
    let kind = val
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_request(format!("{prefix}.type is required")))?;
    match kind {
        "text" => Ok(None),
        "json_object" if allow_regex_lark => Ok(Some(ResponseConstraint::JsonObject)),
        "json_schema" => {
            if let Some(nested) = val.get("json_schema").and_then(Value::as_object) {
                let schema = nested.get("schema").cloned().ok_or_else(|| {
                    ApiError::bad_request(format!("{prefix}.json_schema.schema is required"))
                })?;
                let name = nested
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(default_schema_name)
                    .to_owned();
                Ok(Some(ResponseConstraint::JsonSchema { name, schema }))
            } else if let Some(schema) = val.get("schema").cloned() {
                let name = val
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(default_schema_name)
                    .to_owned();
                Ok(Some(ResponseConstraint::JsonSchema { name, schema }))
            } else {
                Err(ApiError::bad_request(format!(
                    "{prefix}.schema is required for `json_schema`"
                )))
            }
        }
        "regex" if allow_regex_lark => {
            let pattern = val
                .get("pattern")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| ApiError::bad_request(format!("{prefix}.pattern is required")))?;
            Ok(Some(ResponseConstraint::Regex { pattern }))
        }
        "lark" if allow_regex_lark => {
            let grammar = val
                .get("grammar")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| ApiError::bad_request(format!("{prefix}.grammar is required")))?;
            Ok(Some(ResponseConstraint::Lark { grammar }))
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported {prefix}.type `{other}`"
        ))),
    }
}

/// Dispatched chat/responses/Anthropic generation ready for SSE streaming or JSON collection.
pub(crate) struct DispatchedGeneration {
    pub(crate) rx: mpsc::UnboundedReceiver<TokenEvent>,
    pub(crate) guard: RequestGuard,
    pub(crate) tokenizer: Qwen4Tokenizer,
    pub(crate) prompt_tokens: usize,
    pub(crate) starts_in_thinking: bool,
    pub(crate) tool_schemas: ToolParamSchemas,
    pub(crate) timeout: Duration,
}

impl DispatchedGeneration {
    /// Attaches Qwen4's `system_fingerprint`, optional `choices[0].logprobs: null`, and
    /// `state_id` fields onto an OpenAI JSON response object.
    pub(crate) fn attach_openai_json_meta(
        resp: &mut Value,
        saved_state_id: Option<&StateId>,
        add_logprobs_null: bool,
    ) {
        if let Some(obj) = resp.as_object_mut() {
            obj.insert(
                "system_fingerprint".to_owned(),
                Value::String(system_fingerprint()),
            );
            if add_logprobs_null
                && let Some(choice) = obj
                    .get_mut("choices")
                    .and_then(Value::as_array_mut)
                    .and_then(|arr| arr.first_mut())
                    .and_then(Value::as_object_mut)
            {
                choice.insert("logprobs".to_owned(), Value::Null);
            }
            if let Some(sid) = saved_state_id {
                obj.insert("state_id".to_owned(), json!(sid.as_str()));
            }
        }
    }

    /// Converts this dispatched chat generation into a streaming [`Qwen4ChatEventSource`].
    pub(crate) fn into_chat_source(
        self,
        stop_sequences: Vec<String>,
        saved_state_id: Arc<std::sync::OnceLock<String>>,
        eof_error: Option<&'static str>,
    ) -> Qwen4ChatEventSource {
        Qwen4ChatEventSource::new(
            self.rx,
            self.guard,
            self.tokenizer,
            ParseMode::Chat {
                starts_in_thinking: self.starts_in_thinking,
                tool_schemas: self.tool_schemas,
            },
            stop_sequences,
            self.timeout,
            saved_state_id,
            eof_error,
        )
    }

    /// Collects a non-streaming generation within `self.timeout`.
    pub(crate) async fn collect(
        self,
        stop_sequences: Vec<String>,
        mode: ParseMode,
    ) -> Result<CollectedGeneration, ApiError> {
        tokio::time::timeout(
            self.timeout,
            collect_qwen4_generation(self.rx, self.guard, self.tokenizer, stop_sequences, mode),
        )
        .await
        .map_err(|_| ApiError::internal("generation request timed out"))?
    }

    /// Collects a non-streaming chat generation within `self.timeout`.
    pub(crate) async fn collect_chat(
        self,
        stop_sequences: Vec<String>,
    ) -> Result<CollectedGeneration, ApiError> {
        let mode = ParseMode::Chat {
            starts_in_thinking: self.starts_in_thinking,
            tool_schemas: self.tool_schemas.clone(),
        };
        self.collect(stop_sequences, mode).await
    }
}

/// Specification passed into [`dispatch_qwen4_chat`].
pub(crate) struct ChatDispatchSpec {
    pub(crate) keep_alive: Option<Duration>,
    pub(crate) has_raw_images: bool,
    pub(crate) tools: Vec<ToolDefinition>,
    pub(crate) tool_choice: ResolvedToolChoice,
    pub(crate) effort: ReasoningEffort,
    pub(crate) constraint: Option<ResponseConstraint>,
    pub(crate) params: SamplingParams,
    pub(crate) base_state_id: Option<StateId>,
    pub(crate) save_state: bool,
    pub(crate) requested_state_id: Option<StateId>,
    pub(crate) cache: Option<String>,
    pub(crate) max_tokens_field: &'static str,
}

/// Resolves a requested model alias from `state` or returns `404 Not Found`.
pub(crate) fn resolve_qwen4_alias(
    state: &AppState,
    model: &str,
) -> Result<VirtualModelAlias, ApiError> {
    state
        .config
        .load()
        .resolve_alias(model)
        .cloned()
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{model}`")))
}

/// Compiles an optional [`ResponseConstraint`] through [`LazyGuidanceFactory`].
pub(crate) fn compile_guidance_matcher(
    gf: Option<&LazyGuidanceFactory>,
    constraint: Option<&ResponseConstraint>,
) -> Result<Option<GuidanceMatcher>, ApiError> {
    let Some(c) = constraint else {
        return Ok(None);
    };
    let factory = gf
        .and_then(LazyGuidanceFactory::get_or_init)
        .ok_or_else(|| ApiError::bad_request("structured output guidance engine is unavailable"))?;
    factory
        .create_matcher(c)
        .map(Some)
        .map_err(|e| ApiError::bad_request(e.to_string()))
}

/// Acquires a bounded concurrency permit and returns `(cancel_flag, RequestGuard)`.
pub(crate) fn acquire_request_guard(
    state: &AppState,
) -> Result<(Arc<AtomicBool>, RequestGuard), ApiError> {
    let permit = state
        .concurrency
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::overloaded("server concurrency limit reached"))?;
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics), permit);
    Ok((cancel, guard))
}

/// Validates context budget and dispatches a prepared [`GenerateCommand`] to `actor`.
async fn send_generation(
    state: &AppState,
    actor: &ActorHandle,
    cmd: GenerateCommand,
    max_tokens_field: &str,
) -> Result<Duration, ApiError> {
    let cfg = state.config.load();
    if cmd.prompt_ids.len().saturating_add(cmd.params.max_tokens) > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "prompt ({}) + {max_tokens_field} ({}) exceeds max_context_tokens ({})",
            cmd.prompt_ids.len(),
            cmd.params.max_tokens,
            cfg.max_context_tokens
        )));
    }
    actor
        .send(ActorCommand::Generate(Box::new(cmd)))
        .await
        .map_err(ApiError::internal)?;
    Ok(Duration::from_secs(cfg.request_timeout_secs))
}

/// Acquires concurrency permit & model lease, prepares a raw text completion prompt, and enqueues
/// [`ActorCommand::Generate`].
pub(crate) async fn dispatch_qwen4_completion(
    state: &AppState,
    keep_alive: Option<Duration>,
    prompt: String,
    params: SamplingParams,
    sampling: &Qwen4SamplingFields,
) -> Result<DispatchedGeneration, ApiError> {
    let (cancel, mut guard) = acquire_request_guard(state)?;
    let tokenizer = state.tokenizer().await?;
    let prompt_ids = encode_raw_prompt(&tokenizer, prompt, "completion tokenization").await?;
    if prompt_ids.is_empty() {
        return Err(ApiError::bad_request("encoded prompt is empty"));
    }
    let cache_drop = parse_cache_drop(sampling.cache.as_deref())?;
    let (actor, lease) = state.acquire_actor(keep_alive).await?;
    guard.attach_lease(lease);
    let prompt_tokens = prompt_ids.len();
    let (tx, rx) = mpsc::unbounded_channel();
    let timeout = send_generation(
        state,
        &actor,
        GenerateCommand {
            prompt_ids,
            checkpoint_offsets: Vec::new(),
            image_spans: Vec::new(),
            images: Vec::new(),
            base_state_id: sampling.state_id.clone(),
            save_state: sampling.save_state,
            cache_drop,
            requested_state_id: None,
            params,
            matcher: None,
            matcher_activate_after: None,
            cancel,
            tx,
        },
        "max_tokens",
    )
    .await?;
    Ok(DispatchedGeneration {
        rx,
        guard,
        tokenizer,
        prompt_tokens,
        starts_in_thinking: false,
        tool_schemas: ToolParamSchemas::default(),
        timeout,
    })
}

/// Acquires concurrency permit & model lease, prepares plain or native-vision chat prompts with
/// tool-choice + guidance compilation, validates context budget, and enqueues
/// [`ActorCommand::Generate`].
pub(crate) async fn dispatch_qwen4_chat(
    state: &AppState,
    mut spec: ChatDispatchSpec,
    convert: impl FnOnce(bool) -> Result<ConvertedMessages, ApiError>,
) -> Result<DispatchedGeneration, ApiError> {
    let (cancel, mut guard) = acquire_request_guard(state)?;
    let cache_drop = parse_cache_drop(spec.cache.as_deref())?;
    let (actor, lease) = state.acquire_actor(spec.keep_alive).await?;
    guard.attach_lease(lease);
    let tokenizer = state.tokenizer().await?;
    let matcher_activate_after = (spec.constraint.is_some() && spec.effort.thinking_enabled())
        .then(|| tokenizer.token_id("</think>"))
        .flatten();

    let is_continuation = spec.base_state_id.is_some();
    let use_native_vision = spec.has_raw_images && actor.info().supports_vision && !is_continuation;
    let converted = convert(use_native_vision)?;
    let (
        prompt_ids,
        checkpoint_offsets,
        image_spans,
        images,
        matcher,
        starts_in_thinking,
        tool_schemas,
    ) = match converted {
        ConvertedMessages::Multimodal(mut mm_messages, attachments) => {
            let mut plain: Vec<ChatMessage> = mm_messages
                .iter()
                .map(tensa_qwen4::core::MultimodalChatMessage::to_plain_text_message)
                .collect();
            apply_tool_choice(&spec.tool_choice, &mut spec.tools, &mut plain, false)?;
            if plain.len() == mm_messages.len() + 1 {
                mm_messages.insert(0, plain[0].clone().into());
            } else if !plain.is_empty() && plain[0].role == "system" {
                mm_messages[0] = plain[0].clone().into();
            }
            let tool_schemas = extract_tool_param_types(&spec.tools);
            let starts = spec.effort.thinking_enabled() && !assistant_prefill_has_content(&plain);
            let p = multimodal::prepare_multimodal_prompt_and_guidance(
                &tokenizer,
                Some(&state.guidance),
                actor.info().vision_config.as_ref(),
                actor.info().image_token_id,
                mm_messages,
                attachments,
                spec.tools,
                spec.effort,
                true,
                spec.constraint,
            )
            .await?;
            (
                p.token_ids,
                p.checkpoint_offsets,
                p.image_spans,
                p.images,
                p.matcher,
                starts,
                tool_schemas,
            )
        }
        ConvertedMessages::Plain(mut chat_messages) => {
            apply_tool_choice(
                &spec.tool_choice,
                &mut spec.tools,
                &mut chat_messages,
                is_continuation,
            )?;
            let tool_schemas = extract_tool_param_types(&spec.tools);
            let starts =
                spec.effort.thinking_enabled() && !assistant_prefill_has_content(&chat_messages);
            let (enc, matcher) = prepare_prompt_and_guidance(
                &tokenizer,
                Some(&state.guidance),
                chat_messages,
                spec.tools,
                spec.effort,
                true,
                is_continuation,
                spec.constraint,
            )
            .await?;
            (
                enc.token_ids,
                enc.checkpoint_offsets,
                Vec::new(),
                Vec::new(),
                matcher,
                starts,
                tool_schemas,
            )
        }
    };

    let prompt_tokens = prompt_ids.len();
    let (tx, rx) = mpsc::unbounded_channel();
    let timeout = send_generation(
        state,
        &actor,
        GenerateCommand {
            prompt_ids,
            checkpoint_offsets,
            image_spans,
            images,
            base_state_id: spec.base_state_id,
            save_state: spec.save_state,
            cache_drop,
            requested_state_id: spec.requested_state_id,
            params: spec.params,
            matcher,
            matcher_activate_after,
            cancel,
            tx,
        },
        spec.max_tokens_field,
    )
    .await?;

    Ok(DispatchedGeneration {
        rx,
        guard,
        tokenizer,
        prompt_tokens,
        starts_in_thinking,
        tool_schemas,
        timeout,
    })
}

/// Encodes a raw text prompt inline (<= 2 KiB) or on Tokio's blocking pool.
pub(crate) async fn encode_raw_prompt(
    tokenizer: &Qwen4Tokenizer,
    prompt: String,
    task_label: &str,
) -> Result<Vec<u32>, ApiError> {
    if prompt.len() <= INLINE_TOKENIZE_BYTE_LIMIT {
        return tokenizer
            .encode(&prompt)
            .map_err(|e| ApiError::bad_request(e.to_string()));
    }
    let tok = tokenizer.clone();
    task::spawn_blocking(move || tok.encode(&prompt))
        .await
        .map_err(|e| ApiError::internal(format!("{task_label} failed: {e}")))?
        .map_err(|e| ApiError::bad_request(e.to_string()))
}

/// Sends a request/reply [`ActorCommand`] to `actor` and awaits its oneshot response.
pub(crate) async fn ask_actor<T>(
    actor: &ActorHandle,
    build: impl FnOnce(oneshot::Sender<T>) -> ActorCommand,
    drop_msg: &str,
) -> Result<T, ApiError> {
    let (reply_tx, reply_rx) = oneshot::channel();
    actor
        .send(build(reply_tx))
        .await
        .map_err(ApiError::internal)?;
    reply_rx.await.map_err(|_| ApiError::internal(drop_msg))
}

/// Validates an ASCII identifier matching `^[A-Za-z0-9_-]{1,64}$`.
pub(crate) fn validate_ascii_id(id: &str, label: &str) -> Result<(), ApiError> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(ApiError::bad_request(format!(
            "{label} must match ^[A-Za-z0-9_-]{{1,64}}$"
        )));
    }
    Ok(())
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

/// Validates the optional request `cache` directive (`"auto"` / `"drop"`).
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

/// Validates and applies `choice` against `tools` and `messages`.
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
                append_directive(
                    messages,
                    "Do not call any tools in this turn; respond in plain text only.",
                    true,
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
            append_directive(
                messages,
                "You must respond by calling one of the provided functions using the required \
                 tool call format.",
                is_continuation,
            );
            Ok(())
        }
        ResolvedToolChoice::Named(target) => {
            if !is_continuation {
                let matched = tools.iter().position(|t| {
                    t.function
                        .get("name")
                        .and_then(Value::as_str)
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
            append_directive(messages, &directive, is_continuation);
            Ok(())
        }
    }
}

fn append_directive(messages: &mut Vec<ChatMessage>, directive: &str, is_continuation: bool) {
    let target = if is_continuation {
        messages
            .last_mut()
            .filter(|m| m.role == "user" || m.role == "tool")
    } else {
        messages
            .first_mut()
            .filter(|m| m.role == "system" || m.role == "developer")
    };
    if let Some(msg) = target {
        if !msg.content.is_empty() {
            msg.content.push_str("\n\n");
        }
        msg.content.push_str(directive);
    } else {
        let msg = ChatMessage {
            role: if is_continuation { "user" } else { "system" }.to_owned(),
            content: directive.to_owned(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        };
        if is_continuation {
            messages.push(msg);
        } else {
            messages.insert(0, msg);
        }
    }
}

fn estimate_chat_bytes(messages: &[ChatMessage], tools: &[ToolDefinition]) -> usize {
    let msg_bytes: usize = messages
        .iter()
        .map(|m| m.content.len() + m.reasoning_content.as_ref().map_or(0, String::len))
        .sum();
    msg_bytes + tools.len().saturating_mul(256)
}

/// Tokenizes a chat conversation and optionally compiles an `llguidance` matcher, running
/// inline for tiny low-latency prompts (`<= 2 KiB` without grammar) and offloading heavier work
/// to `tokio::task::spawn_blocking`.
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
        return Ok((encode_sync(tokenizer, &messages, &tools)?, None));
    }

    let tok = tokenizer.clone();
    let gf = guidance.cloned();
    task::spawn_blocking(move || {
        let matcher = compile_guidance_matcher(gf.as_ref(), constraint.as_ref())?;
        Ok((encode_sync(&tok, &messages, &tools)?, matcher))
    })
    .await
    .map_err(|e| ApiError::internal(format!("prompt preparation task failed: {e}")))?
}

/// RAII guard held for the lifetime of an inference request or SSE stream.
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
/// model info.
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
