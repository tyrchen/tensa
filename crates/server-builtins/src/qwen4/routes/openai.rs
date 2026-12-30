//! OpenAI-compatible `/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`, and
//! `/v1/completions` handlers (SSE + JSON).

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use axum::{
    Json,
    extract::{Path, State},
    http::HeaderMap,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tensa_qwen4::{
    core::{
        ChatMessage, ChatToolCallMessage, ChatToolFunction, FinishReason, MAX_CHAT_MESSAGES,
        ReasoningEffort, ResponseConstraint, SamplingParams, StateId, ToolCall, ToolDefinition,
    },
    tokenizer::{
        IncrementalDecoder, StreamDelta, StreamEventParser, ToolParamSchemas,
        assistant_prefill_has_content, extract_tool_param_types,
    },
};
use tokio::{sync::mpsc, task};
use uuid::Uuid;

use crate::qwen4::{
    AppState,
    actor::{ActorCommand, GenerateCommand, TokenEvent},
    middleware::ApiError,
    parse_keep_alive_header,
    routes::{
        MAX_CONTENT_PARTS, MAX_TOOLS, RequestGuard, ResolvedToolChoice, apply_tool_choice,
        prepare_prompt_and_guidance, system_fingerprint, unix_timestamp,
        validate_and_normalize_openai_role,
    },
};

/// `GET /v1/models` returning all virtual model aliases mapped to the resident Qwen4 weights.
pub async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    let cfg = state.config.load();
    let created = unix_timestamp();
    let mut names: Vec<&String> = cfg.aliases.keys().collect();
    names.sort();

    let data: Vec<Value> = names
        .into_iter()
        .filter_map(|name| {
            let alias = cfg.aliases.get(name)?;
            Some(model_object_json(name, alias, created))
        })
        .collect();

    Json(json!({
        "object": "list",
        "data": data,
    }))
}

/// `GET /v1/models/{model_id}` retrieving one virtual model alias by ID.
pub async fn get_model(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&model_id)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{model_id}`")))?;
    Ok(Json(model_object_json(&model_id, alias, unix_timestamp())))
}

fn model_object_json(
    id: &str,
    alias: &tensa_qwen4::core::VirtualModelAlias,
    created: u64,
) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "qwen4-rs",
        "description": alias.description,
        "reasoning_effort": alias.reasoning_effort,
    })
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopSpec {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiImageUrlSpec {
    Url(String),
    Object {
        url: String,
        #[serde(default)]
        detail: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
struct OpenAiContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<OpenAiImageUrlSpec>,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolCall {
    #[serde(default)]
    id: Option<String>,
    function: OpenAiToolFunction,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolFunction {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Debug, Deserialize)]
struct OpenAiMessage {
    role: String,
    #[serde(default)]
    content: Option<OpenAiContent>,
    #[serde(default, alias = "reasoning")]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OpenAiToolCall>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiResponseFormat {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    json_schema: Option<OpenAiJsonSchemaSpec>,
    #[serde(default)]
    pattern: Option<String>,
    #[serde(default)]
    grammar: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiJsonSchemaSpec {
    #[serde(default)]
    name: String,
    schema: Value,
}

#[derive(Debug, Deserialize)]
struct OpenAiStreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiToolChoice {
    Mode(String),
    Named(OpenAiNamedToolChoice),
}

#[derive(Debug, Deserialize)]
struct OpenAiNamedToolChoice {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    function: Option<OpenAiNamedToolFunction>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiNamedToolFunction {
    name: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OpenAiChatRequest {
    model: String,
    messages: Vec<OpenAiMessage>,
    #[serde(default)]
    tools: Vec<ToolDefinition>,
    #[serde(default)]
    tool_choice: Option<OpenAiToolChoice>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    n: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<OpenAiStreamOptions>,
    #[serde(default)]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    response_format: Option<OpenAiResponseFormat>,
    /// Private extension: continue directly from a `/v1/state/snapshot` or `/v1/state/fork`
    /// handle.
    #[serde(default)]
    state_id: Option<StateId>,
    /// Private extension: persist the post-generation hybrid state and return its new `state_id`.
    #[serde(default)]
    save_state: bool,
    /// Prefix-cache write policy (`"auto"` default, `"drop"` skips inserting ephemeral turns).
    #[serde(default, alias = "cacheMode")]
    cache: Option<String>,
}

/// `POST /v1/chat/completions` handler (OpenAI streaming SSE + non-streaming JSON).
pub(crate) async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiChatRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    if req.messages.is_empty() || req.messages.len() > MAX_CHAT_MESSAGES {
        return Err(ApiError::bad_request(format!(
            "messages length must be 1..={MAX_CHAT_MESSAGES}"
        )));
    }
    if let Some(n) = req.n
        && n != 1
    {
        return Err(ApiError::bad_request(
            "only `n = 1` is supported; use `/v1/state/fork` for multi-branch sampling",
        ));
    }

    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{}`", req.model)))?;

    let tool_choice = parse_openai_tool_choice(req.tool_choice)?;
    let constraint = parse_response_format(req.response_format)?;
    // H2 / Owner Decision 3 (`clade:REV-57`): requests with `response_format` default to
    // `ReasoningEffort::Off` (constraint active from token 0) unless the caller explicitly
    // enabled thinking, in which case thinking runs freely until `</think>` and the grammar
    // activates on the very next token.
    let explicit_thinking_requested = req.enable_thinking == Some(true)
        || matches!(req.reasoning_effort, Some(e) if e != ReasoningEffort::Off);
    let effort = if constraint.is_some() && !explicit_thinking_requested {
        // Still validate conflicting explicit flags (`enable_thinking=false` + effort, etc.).
        let _ = resolve_effort(alias, req.reasoning_effort, req.enable_thinking)?;
        ReasoningEffort::Off
    } else {
        resolve_effort(alias, req.reasoning_effort, req.enable_thinking)?
    };
    let matcher_activate_after_thinking = constraint.is_some() && effort.thinking_enabled();

    let stop_sequences = match req.stop {
        Some(StopSpec::Single(s)) => vec![s],
        Some(StopSpec::Multiple(v)) => v,
        None => Vec::new(),
    };
    let mut params = SamplingParams::default();
    params.temperature = req.temperature.unwrap_or(alias.default_temperature);
    params.top_p = req.top_p.unwrap_or(alias.default_top_p);
    params.top_k = req.top_k.unwrap_or(0);
    params.min_p = req.min_p.unwrap_or(0.0);
    params.repetition_penalty = req.repetition_penalty.unwrap_or(1.0);
    params.presence_penalty = req.presence_penalty.unwrap_or(0.0);
    params.frequency_penalty = req.frequency_penalty.unwrap_or(0.0);
    params.seed = req.seed;
    params.max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(alias.default_max_tokens);
    params.stop_sequences.clone_from(&stop_sequences);
    params
        .validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    if req.tools.len() > MAX_TOOLS {
        return Err(ApiError::bad_request(format!(
            "tools length must be <= {MAX_TOOLS}"
        )));
    }
    let has_raw_images = req.messages.iter().any(|m| {
        matches!(
            m.content,
            Some(OpenAiContent::Parts(ref parts))
                if parts.iter().any(|p| matches!(p.kind.as_str(), "image_url" | "image"))
        )
    });

    // N2 (`clade:REV-57`): acquire concurrency permit BEFORE tokenization & image decoding so
    // burst traffic cannot exhaust CPU/RAM behind the semaphore gate.
    let permit = state
        .concurrency
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::overloaded("server concurrency limit reached"))?;
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard = RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics), permit);

    let cache_drop = super::parse_cache_drop(req.cache.as_deref())?;
    let (actor, lease) = state.acquire_actor(keep_alive).await?;
    guard.attach_lease(lease);
    let tokenizer = state.tokenizer().await?;
    let matcher_activate_after = matcher_activate_after_thinking
        .then(|| tokenizer.token_id("</think>"))
        .flatten();

    let mut tools = req.tools;
    let use_native_vision =
        has_raw_images && actor.info().supports_vision && req.state_id.is_none();
    let (
        prompt_ids,
        checkpoint_offsets,
        image_spans,
        prepared_images,
        matcher,
        starts_in_thinking,
        tool_schemas,
    ) = if use_native_vision {
        let (mut mm_messages, attachments) = convert_messages_multimodal(req.messages)?;
        let mut plain_for_tc: Vec<ChatMessage> = mm_messages
            .iter()
            .map(tensa_qwen4::core::MultimodalChatMessage::to_plain_text_message)
            .collect();
        apply_tool_choice(&tool_choice, &mut tools, &mut plain_for_tc, false)?;
        // If `apply_tool_choice` injected a leading system instruction, mirror it.
        if plain_for_tc.len() == mm_messages.len() + 1 {
            mm_messages.insert(0, plain_for_tc[0].clone().into());
        } else if !plain_for_tc.is_empty() && plain_for_tc[0].role == "system" {
            mm_messages[0] = plain_for_tc[0].clone().into();
        }
        let tool_schemas = extract_tool_param_types(&tools);
        let starts_in_thinking =
            effort.thinking_enabled() && !assistant_prefill_has_content(&plain_for_tc);
        let prep = super::multimodal::prepare_multimodal_prompt_and_guidance(
            &tokenizer,
            Some(&state.guidance),
            actor.info().vision_config.as_ref(),
            actor.info().image_token_id,
            mm_messages,
            attachments,
            tools,
            effort,
            true,
            constraint,
        )
        .await?;
        (
            prep.token_ids,
            prep.checkpoint_offsets,
            prep.image_spans,
            prep.images,
            prep.matcher,
            starts_in_thinking,
            tool_schemas,
        )
    } else {
        let mut chat_messages = convert_messages(req.messages)?;
        apply_tool_choice(
            &tool_choice,
            &mut tools,
            &mut chat_messages,
            req.state_id.is_some(),
        )?;
        let tool_schemas = extract_tool_param_types(&tools);
        let starts_in_thinking =
            effort.thinking_enabled() && !assistant_prefill_has_content(&chat_messages);
        let (encoded, matcher) = prepare_prompt_and_guidance(
            &tokenizer,
            Some(&state.guidance),
            chat_messages,
            tools,
            effort,
            true,
            req.state_id.is_some(),
            constraint,
        )
        .await?;
        (
            encoded.token_ids,
            encoded.checkpoint_offsets,
            Vec::new(),
            Vec::new(),
            matcher,
            starts_in_thinking,
            tool_schemas,
        )
    };

    // P7 (`clade:REV-57`): reject requests whose prompt + max_tokens exceeds max_context_tokens.
    let projected_tokens = prompt_ids.len().saturating_add(params.max_tokens);
    if projected_tokens > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "prompt ({}) + max_tokens ({}) exceeds max_context_tokens ({})",
            prompt_ids.len(),
            params.max_tokens,
            cfg.max_context_tokens
        )));
    }

    let (tx, rx) = mpsc::unbounded_channel();
    actor
        .send(ActorCommand::Generate(Box::new(GenerateCommand {
            prompt_ids,
            checkpoint_offsets,
            image_spans,
            images: prepared_images,
            base_state_id: req.state_id,
            save_state: req.save_state,
            cache_drop,
            requested_state_id: None,
            params,
            matcher,
            matcher_activate_after,
            cancel,
            tx,
        })))
        .await
        .map_err(ApiError::internal)?;

    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_timestamp();
    let model_name = req.model;
    let include_usage = req
        .stream_options
        .and_then(|o| o.include_usage)
        .unwrap_or(true);

    let timeout_dur = Duration::from_secs(cfg.request_timeout_secs);
    if req.stream {
        let sse = build_openai_sse(
            rx,
            guard,
            tokenizer,
            completion_id,
            created,
            model_name,
            starts_in_thinking,
            stop_sequences,
            tool_schemas,
            include_usage,
            timeout_dur,
        );
        Ok(sse.into_response())
    } else {
        let resp = tokio::time::timeout(
            timeout_dur,
            collect_openai_json(
                rx,
                guard,
                tokenizer,
                completion_id,
                created,
                model_name,
                starts_in_thinking,
                stop_sequences,
                tool_schemas,
            ),
        )
        .await
        .map_err(|_| ApiError::internal("generation request timed out"))??;
        Ok(Json(resp).into_response())
    }
}

/// Maximum simultaneous MTP-burst tokens coalesced into a single SSE decode+frame pass.
const MAX_SSE_COALESCE_TOKENS: usize = 16;

#[derive(Serialize)]
struct OpenAiContentDelta<'a> {
    content: &'a str,
}

#[derive(Serialize)]
struct OpenAiReasoningDelta<'a> {
    reasoning_content: &'a str,
}

#[allow(clippy::too_many_arguments)]
fn build_openai_sse(
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: tensa_qwen4::tokenizer::Qwen4Tokenizer,
    completion_id: String,
    created: u64,
    model_name: String,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
    include_usage: bool,
    request_timeout: Duration,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    struct SseState {
        rx: mpsc::UnboundedReceiver<TokenEvent>,
        guard: RequestGuard,
        deadline: tokio::time::Instant,
        decoder: IncrementalDecoder,
        parser: StreamEventParser,
        completion_id: String,
        created: u64,
        model_name: String,
        fingerprint: String,
        include_usage: bool,
        /// Pre-serialized static chunk prefix up to `"delta":` to avoid per-token `Value` trees.
        chunk_prefix: String,
        /// Reusable JSON serialization scratch buffer (0 intermediate allocs per token).
        json_buf: Vec<u8>,
        /// Reusable token burst buffer for coalescing Lightning MTP multi-token steps.
        token_batch: Vec<u32>,
        /// Terminal event (`Done`/`Error`) observed while draining a token burst.
        deferred_terminal: Option<TokenEvent>,
        sent_role: bool,
        tool_index: usize,
        pending: VecDeque<Event>,
        finished: bool,
    }

    let fingerprint = system_fingerprint();
    let escaped_id = serde_json::to_string(&completion_id).unwrap_or_else(|_| "\"\"".to_owned());
    let escaped_model = serde_json::to_string(&model_name).unwrap_or_else(|_| "\"\"".to_owned());
    let escaped_fp = serde_json::to_string(&fingerprint).unwrap_or_else(|_| "\"\"".to_owned());
    let chunk_prefix = format!(
        r#"{{"id":{escaped_id},"object":"chat.completion.chunk","created":{created},"model":{escaped_model},"system_fingerprint":{escaped_fp},"choices":[{{"index":0,"delta":"#
    );

    let initial = SseState {
        rx,
        guard,
        deadline: tokio::time::Instant::now() + request_timeout,
        decoder: IncrementalDecoder::new(tokenizer),
        parser: StreamEventParser::new(starts_in_thinking, stop_sequences)
            .with_tool_schemas(tool_schemas),
        completion_id,
        created,
        model_name,
        fingerprint,
        include_usage,
        chunk_prefix,
        json_buf: Vec::with_capacity(512),
        token_batch: Vec::with_capacity(MAX_SSE_COALESCE_TOKENS),
        deferred_terminal: None,
        sent_role: false,
        tool_index: 0,
        pending: VecDeque::with_capacity(8),
        finished: false,
    };

    let s = stream::unfold(initial, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok(ev), st));
            }
            if st.finished {
                return None;
            }
            if !st.sent_role {
                st.sent_role = true;
                st.json_buf.clear();
                st.json_buf.extend_from_slice(st.chunk_prefix.as_bytes());
                st.json_buf
                    .extend_from_slice(br#"{"role":"assistant"},"finish_reason":null}]}"#);
                let data = std::str::from_utf8(&st.json_buf).unwrap_or_default();
                return Some((Ok(Event::default().data(data)), st));
            }

            let ev = if let Some(deferred) = st.deferred_terminal.take() {
                deferred
            } else {
                match tokio::time::timeout_at(st.deadline, st.rx.recv()).await {
                    Ok(Some(ev)) => ev,
                    Ok(None) => {
                        st.finished = true;
                        return Some((Ok(Event::default().data("[DONE]")), st));
                    }
                    Err(_) => {
                        st.guard.cancel_now();
                        let err_chunk = json!({
                            "error": {
                                "type": "timeout_error",
                                "message": "streaming generation request timed out"
                            }
                        });
                        st.pending
                            .push_back(Event::default().data(err_chunk.to_string()));
                        st.pending.push_back(Event::default().data("[DONE]"));
                        st.finished = true;
                        continue;
                    }
                }
            };

            match ev {
                TokenEvent::Token(first_id) => {
                    st.token_batch.clear();
                    st.token_batch.push(first_id);
                    while st.token_batch.len() < MAX_SSE_COALESCE_TOKENS {
                        match st.rx.try_recv() {
                            Ok(TokenEvent::Token(id)) => st.token_batch.push(id),
                            Ok(other) => {
                                st.deferred_terminal = Some(other);
                                break;
                            }
                            Err(_) => break,
                        }
                    }
                    let chunk_str = st.decoder.push_batch(&st.token_batch).unwrap_or_default();
                    if !chunk_str.is_empty() {
                        let parsed = st.parser.push(&chunk_str);
                        push_openai_deltas(
                            &mut st.pending,
                            &st.chunk_prefix,
                            &mut st.json_buf,
                            &mut st.tool_index,
                            parsed.deltas,
                        );
                        if parsed.hit_stop_sequence {
                            st.guard.cancel_now();
                        }
                    }
                }
                TokenEvent::Done {
                    stats,
                    saved_state_id,
                } => {
                    let tail = st.decoder.finish().unwrap_or_default();
                    let p1 = st.parser.push(&tail);
                    let p2 = st.parser.finish();
                    push_openai_deltas(
                        &mut st.pending,
                        &st.chunk_prefix,
                        &mut st.json_buf,
                        &mut st.tool_index,
                        p1.deltas,
                    );
                    push_openai_deltas(
                        &mut st.pending,
                        &st.chunk_prefix,
                        &mut st.json_buf,
                        &mut st.tool_index,
                        p2.deltas,
                    );

                    let finish = if st.parser.matched_stop_sequence().is_some() {
                        FinishReason::StopSequence
                    } else if st.parser.saw_tool_call() {
                        FinishReason::ToolCalls
                    } else {
                        stats.finish_reason
                    };
                    let mut final_chunk = json!({
                        "id": st.completion_id,
                        "object": "chat.completion.chunk",
                        "created": st.created,
                        "model": st.model_name,
                        "system_fingerprint": st.fingerprint,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish.as_openai_str(),
                        }],
                    });
                    if st.include_usage
                        && let Some(obj) = final_chunk.as_object_mut()
                    {
                        obj.insert(
                            "usage".to_owned(),
                            json!({
                                "prompt_tokens": stats.prompt_tokens,
                                "completion_tokens": stats.generated_tokens,
                                "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                                "prompt_tokens_details": {
                                    "cached_tokens": stats.cached_prefix_tokens,
                                }
                            }),
                        );
                    }
                    if let Some(ref sid) = saved_state_id
                        && let Some(obj) = final_chunk.as_object_mut()
                    {
                        obj.insert("state_id".to_owned(), json!(sid.as_str()));
                    }
                    st.pending
                        .push_back(Event::default().data(final_chunk.to_string()));
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.finished = true;
                }
                TokenEvent::Error(err) => {
                    let api_err = ApiError::from(err);
                    let err_chunk = json!({
                        "error": { "type": api_err.kind, "message": api_err.message }
                    });
                    st.pending
                        .push_back(Event::default().data(err_chunk.to_string()));
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.finished = true;
                }
            }
        }
    });

    Sse::new(s).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

fn push_openai_deltas(
    pending: &mut VecDeque<Event>,
    chunk_prefix: &str,
    json_buf: &mut Vec<u8>,
    tool_index: &mut usize,
    deltas: Vec<StreamDelta>,
) {
    for d in deltas {
        json_buf.clear();
        json_buf.extend_from_slice(chunk_prefix.as_bytes());
        match d {
            StreamDelta::Thinking(t) => {
                let _ = serde_json::to_writer(
                    &mut *json_buf,
                    &OpenAiReasoningDelta {
                        reasoning_content: &t,
                    },
                );
            }
            StreamDelta::Text(t) => {
                let _ = serde_json::to_writer(&mut *json_buf, &OpenAiContentDelta { content: &t });
            }
            StreamDelta::ToolCall(tc) => {
                let idx = *tool_index;
                *tool_index += 1;
                let args_str =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                let delta_val = json!({
                    "tool_calls": [{
                        "index": idx,
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": args_str,
                        }
                    }]
                });
                let _ = serde_json::to_writer(&mut *json_buf, &delta_val);
            }
        }
        json_buf.extend_from_slice(br#","finish_reason":null}]}"#);
        if let Ok(s) = std::str::from_utf8(json_buf) {
            pending.push_back(Event::default().data(s));
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn collect_openai_json(
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: tensa_qwen4::tokenizer::Qwen4Tokenizer,
    completion_id: String,
    created: u64,
    model_name: String,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
) -> Result<Value, ApiError> {
    let has_stops = !stop_sequences.is_empty();
    let mut decoder = has_stops.then(|| IncrementalDecoder::new(tokenizer.clone()));
    let mut bulk_ids: Vec<u32> = if has_stops {
        Vec::new()
    } else {
        Vec::with_capacity(256)
    };
    let mut parser =
        StreamEventParser::new(starts_in_thinking, stop_sequences).with_tool_schemas(tool_schemas);
    let mut thinking = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    let mut apply = |deltas: Vec<StreamDelta>| {
        for d in deltas {
            match d {
                StreamDelta::Thinking(t) => thinking.push_str(&t),
                StreamDelta::Text(t) => content.push_str(&t),
                StreamDelta::ToolCall(tc) => tool_calls.push(tc),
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

                let finish = if parser.matched_stop_sequence().is_some() {
                    FinishReason::StopSequence
                } else if !tool_calls.is_empty() {
                    FinishReason::ToolCalls
                } else {
                    stats.finish_reason
                };
                let mut msg = json!({
                    "role": "assistant",
                    "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) },
                });
                if !thinking.is_empty()
                    && let Some(obj) = msg.as_object_mut()
                {
                    obj.insert("reasoning_content".to_owned(), Value::String(thinking));
                }
                if !tool_calls.is_empty()
                    && let Some(obj) = msg.as_object_mut()
                {
                    let formatted: Vec<Value> = tool_calls
                        .into_iter()
                        .map(|tc| {
                            let args_str = serde_json::to_string(&tc.arguments)
                                .unwrap_or_else(|_| "{}".to_owned());
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": args_str,
                                }
                            })
                        })
                        .collect();
                    obj.insert("tool_calls".to_owned(), Value::Array(formatted));
                }

                let mut resp = json!({
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "system_fingerprint": system_fingerprint(),
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish.as_openai_str(),
                    }],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": stats.cached_prefix_tokens,
                        }
                    }
                });
                if let Some(ref sid) = saved_state_id
                    && let Some(obj) = resp.as_object_mut()
                {
                    obj.insert("state_id".to_owned(), json!(sid.as_str()));
                }
                return Ok(resp);
            }
            TokenEvent::Error(err) => return Err(ApiError::from(err)),
        }
    }

    Err(ApiError::internal(
        "inference stream terminated unexpectedly",
    ))
}

fn resolve_effort(
    alias: &tensa_qwen4::core::VirtualModelAlias,
    requested_effort: Option<ReasoningEffort>,
    requested_thinking: Option<bool>,
) -> Result<ReasoningEffort, ApiError> {
    if !alias.allow_effort_override {
        return Ok(alias.reasoning_effort);
    }
    match (requested_thinking, requested_effort) {
        (Some(false), Some(e)) if e != ReasoningEffort::Off => Err(ApiError::bad_request(
            "conflicting enable_thinking=false and non-off reasoning_effort",
        )),
        (Some(false), _) => Ok(ReasoningEffort::Off),
        (Some(true), Some(ReasoningEffort::Off)) => Err(ApiError::bad_request(
            "conflicting enable_thinking=true and reasoning_effort=off",
        )),
        (Some(true), Some(e)) => Ok(e),
        (Some(true), None) => Ok(if alias.reasoning_effort == ReasoningEffort::Off {
            ReasoningEffort::High
        } else {
            alias.reasoning_effort
        }),
        (None, Some(e)) => Ok(e),
        (None, None) => Ok(alias.reasoning_effort),
    }
}

fn parse_response_format(
    fmt: Option<OpenAiResponseFormat>,
) -> Result<Option<ResponseConstraint>, ApiError> {
    let Some(f) = fmt else {
        return Ok(None);
    };
    match f.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(ResponseConstraint::JsonObject)),
        "json_schema" => {
            let spec = f
                .json_schema
                .ok_or_else(|| ApiError::bad_request("response_format.json_schema is required"))?;
            Ok(Some(ResponseConstraint::JsonSchema {
                name: spec.name,
                schema: spec.schema,
            }))
        }
        "regex" => {
            let pattern = f
                .pattern
                .ok_or_else(|| ApiError::bad_request("response_format.pattern is required"))?;
            Ok(Some(ResponseConstraint::Regex { pattern }))
        }
        "lark" => {
            let grammar = f
                .grammar
                .ok_or_else(|| ApiError::bad_request("response_format.grammar is required"))?;
            Ok(Some(ResponseConstraint::Lark { grammar }))
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported response_format.type `{other}`"
        ))),
    }
}

fn parse_openai_tool_choice(
    choice: Option<OpenAiToolChoice>,
) -> Result<ResolvedToolChoice, ApiError> {
    let Some(c) = choice else {
        return Ok(ResolvedToolChoice::Auto);
    };
    match c {
        OpenAiToolChoice::Mode(mode) => match mode.as_str() {
            "auto" => Ok(ResolvedToolChoice::Auto),
            "none" => Ok(ResolvedToolChoice::None),
            "required" => Ok(ResolvedToolChoice::Required),
            other => Err(ApiError::bad_request(format!(
                "unsupported tool_choice `{other}` (expected `auto`, `none`, `required`, or \
                 function object)"
            ))),
        },
        OpenAiToolChoice::Named(named) => {
            if named.kind != "function" {
                return Err(ApiError::bad_request(format!(
                    "unsupported tool_choice.type `{}` (expected `function`)",
                    named.kind
                )));
            }
            let name = named
                .function
                .map(|f| f.name)
                .or(named.name)
                .filter(|n| !n.is_empty())
                .ok_or_else(|| ApiError::bad_request("tool_choice.function.name is required"))?;
            Ok(ResolvedToolChoice::Named(name))
        }
    }
}

fn convert_messages_multimodal(
    raw: Vec<OpenAiMessage>,
) -> Result<
    (
        Vec<tensa_qwen4::core::MultimodalChatMessage>,
        Vec<tensa_qwen4::core::ImageAttachment>,
    ),
    ApiError,
> {
    use tensa_qwen4::core::{ImageDetail, MultimodalChatMessage, MultimodalPart};
    let mut out = Vec::with_capacity(raw.len());
    let mut attachments = Vec::new();
    for m in raw {
        let role = validate_and_normalize_openai_role(&m.role)?;
        let mut parts = Vec::new();
        match m.content {
            None => {}
            Some(OpenAiContent::Text(s)) => {
                if !s.is_empty() {
                    parts.push(MultimodalPart::Text { text: s });
                }
            }
            Some(OpenAiContent::Parts(raw_parts)) => {
                if raw_parts.len() > MAX_CONTENT_PARTS {
                    return Err(ApiError::bad_request(format!(
                        "message content parts length must be <= {MAX_CONTENT_PARTS}"
                    )));
                }
                for p in raw_parts {
                    match p.kind.as_str() {
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = p.text
                                && !t.is_empty()
                            {
                                parts.push(MultimodalPart::Text { text: t });
                            }
                        }
                        "image_url" | "image" => {
                            let spec = p.image_url.ok_or_else(|| {
                                ApiError::bad_request(
                                    "image_url content part requires an `image_url` field",
                                )
                            })?;
                            let (url, detail) = match spec {
                                OpenAiImageUrlSpec::Url(u) => (u, ImageDetail::Auto),
                                OpenAiImageUrlSpec::Object { url, detail } => {
                                    let d = match detail {
                                        Some(ref s) => s
                                            .parse::<ImageDetail>()
                                            .map_err(|e| ApiError::bad_request(e.to_string()))?,
                                        None => ImageDetail::Auto,
                                    };
                                    (url, d)
                                }
                            };
                            let att = super::multimodal::validate_image_url_or_data(&url, detail)?;
                            attachments.push(att);
                            parts.push(MultimodalPart::Image);
                        }
                        "input_audio" => {
                            parts.push(MultimodalPart::Text {
                                text: "[audio omitted]\n".to_owned(),
                            });
                        }
                        "file" | "document" => {
                            parts.push(MultimodalPart::Text {
                                text: "[file omitted]\n".to_owned(),
                            });
                        }
                        _ => {}
                    }
                }
            }
        }
        let mut tool_calls = Vec::with_capacity(m.tool_calls.len());
        for tc in m.tool_calls {
            let arguments = match tc.function.arguments {
                Value::String(s) => match serde_json::from_str::<Value>(&s) {
                    Ok(Value::Object(map)) => Value::Object(map),
                    Ok(other) => json!({ "value": other }),
                    Err(_) if s.trim().is_empty() => json!({}),
                    Err(_) => json!({ "raw": s }),
                },
                Value::Object(map) => Value::Object(map),
                _ => json!({}),
            };
            tool_calls.push(ChatToolCallMessage {
                id: tc.id,
                function: ChatToolFunction {
                    name: tc.function.name,
                    arguments,
                },
            });
        }
        out.push(MultimodalChatMessage {
            role,
            parts,
            reasoning_content: m.reasoning_content,
            tool_calls,
            tool_call_id: m.tool_call_id,
        });
    }
    Ok((out, attachments))
}

fn convert_messages(raw: Vec<OpenAiMessage>) -> Result<Vec<ChatMessage>, ApiError> {
    let mut out = Vec::with_capacity(raw.len());
    for m in raw {
        let role = validate_and_normalize_openai_role(&m.role)?;
        let content = match m.content {
            None => String::new(),
            Some(OpenAiContent::Text(s)) => s,
            Some(OpenAiContent::Parts(parts)) => {
                if parts.len() > MAX_CONTENT_PARTS {
                    return Err(ApiError::bad_request(format!(
                        "message content parts length must be <= {MAX_CONTENT_PARTS}"
                    )));
                }
                let mut joined = String::new();
                let mut after_placeholder = false;
                for p in parts {
                    match p.kind.as_str() {
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = p.text {
                                crate::qwen4::routes::push_text_part(
                                    &mut joined,
                                    &mut after_placeholder,
                                    &t,
                                );
                            }
                        }
                        "image_url" | "image" => {
                            crate::qwen4::routes::push_multimodal_placeholder(
                                &mut joined,
                                &mut after_placeholder,
                                "[image omitted]",
                            );
                        }
                        "input_audio" => {
                            crate::qwen4::routes::push_multimodal_placeholder(
                                &mut joined,
                                &mut after_placeholder,
                                "[audio omitted]",
                            );
                        }
                        "file" | "document" => {
                            crate::qwen4::routes::push_multimodal_placeholder(
                                &mut joined,
                                &mut after_placeholder,
                                "[file omitted]",
                            );
                        }
                        _ => {}
                    }
                }
                joined
            }
        };
        let mut tool_calls = Vec::with_capacity(m.tool_calls.len());
        for tc in m.tool_calls {
            let arguments = match tc.function.arguments {
                Value::String(s) => match serde_json::from_str::<Value>(&s) {
                    Ok(Value::Object(map)) => Value::Object(map),
                    Ok(other) => json!({ "value": other }),
                    Err(_) if s.trim().is_empty() => json!({}),
                    Err(_) => json!({ "raw": s }),
                },
                Value::Object(map) => Value::Object(map),
                _ => json!({}),
            };
            tool_calls.push(ChatToolCallMessage {
                id: tc.id,
                function: ChatToolFunction {
                    name: tc.function.name,
                    arguments,
                },
            });
        }
        out.push(ChatMessage {
            role,
            content,
            reasoning_content: m.reasoning_content,
            tool_calls,
            tool_call_id: m.tool_call_id,
        });
    }
    Ok(out)
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum CompletionPrompt {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub(crate) struct OpenAiCompletionRequest {
    model: String,
    prompt: CompletionPrompt,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    n: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    echo: bool,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<OpenAiStreamOptions>,
    #[serde(default)]
    state_id: Option<StateId>,
    #[serde(default)]
    save_state: bool,
    #[serde(default, alias = "cacheMode")]
    cache: Option<String>,
}

/// `POST /v1/completions` handler (legacy raw-prompt OpenAI completions, SSE + JSON).
pub(crate) async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiCompletionRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    if let Some(n) = req.n
        && n != 1
    {
        return Err(ApiError::bad_request(
            "only `n = 1` is supported; use `/v1/state/fork` for multi-branch sampling",
        ));
    }
    let prompt_text = match req.prompt {
        CompletionPrompt::Single(s) => s,
        CompletionPrompt::Multiple(mut v) if v.len() == 1 => v.remove(0),
        CompletionPrompt::Multiple(_) => {
            return Err(ApiError::bad_request(
                "batch prompt arrays with length != 1 are not supported; send concurrent requests \
                 instead",
            ));
        }
    };
    if prompt_text.is_empty() {
        return Err(ApiError::bad_request("prompt must be non-empty"));
    }

    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{}`", req.model)))?;

    let stop_sequences = match req.stop {
        Some(StopSpec::Single(s)) => vec![s],
        Some(StopSpec::Multiple(v)) => v,
        None => Vec::new(),
    };
    let mut params = SamplingParams::default();
    params.temperature = req.temperature.unwrap_or(alias.default_temperature);
    params.top_p = req.top_p.unwrap_or(alias.default_top_p);
    params.top_k = req.top_k.unwrap_or(0);
    params.min_p = req.min_p.unwrap_or(0.0);
    params.repetition_penalty = req.repetition_penalty.unwrap_or(1.0);
    params.presence_penalty = req.presence_penalty.unwrap_or(0.0);
    params.frequency_penalty = req.frequency_penalty.unwrap_or(0.0);
    params.seed = req.seed;
    params.max_tokens = req.max_tokens.unwrap_or(alias.default_max_tokens);
    params.stop_sequences.clone_from(&stop_sequences);
    params
        .validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let permit = state
        .concurrency
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::overloaded("server concurrency limit reached"))?;
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard = RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics), permit);

    let tokenizer = state.tokenizer().await?;
    let prompt_for_tok = prompt_text.clone();
    let token_ids = if prompt_for_tok.len() <= 2048 {
        tokenizer
            .encode(&prompt_for_tok)
            .map_err(|e| ApiError::bad_request(e.to_string()))?
    } else {
        let tok = tokenizer.clone();
        task::spawn_blocking(move || tok.encode(&prompt_for_tok))
            .await
            .map_err(|e| ApiError::internal(format!("completion tokenization failed: {e}")))?
            .map_err(|e| ApiError::bad_request(e.to_string()))?
    };
    if token_ids.is_empty() {
        return Err(ApiError::bad_request("encoded prompt is empty"));
    }
    if token_ids.len().saturating_add(params.max_tokens) > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "prompt ({}) + max_tokens ({}) exceeds max_context_tokens ({})",
            token_ids.len(),
            params.max_tokens,
            cfg.max_context_tokens
        )));
    }

    let cache_drop = super::parse_cache_drop(req.cache.as_deref())?;
    let (actor, lease) = state.acquire_actor(keep_alive).await?;
    guard.attach_lease(lease);

    let (tx, rx) = mpsc::unbounded_channel();
    actor
        .send(ActorCommand::Generate(Box::new(GenerateCommand {
            prompt_ids: token_ids,
            checkpoint_offsets: Vec::new(),
            image_spans: Vec::new(),
            images: Vec::new(),
            base_state_id: req.state_id,
            save_state: req.save_state,
            cache_drop,
            requested_state_id: None,
            params,
            matcher: None,
            matcher_activate_after: None,
            cancel,
            tx,
        })))
        .await
        .map_err(ApiError::internal)?;

    let completion_id = format!("cmpl-{}", Uuid::new_v4().simple());
    let created = unix_timestamp();
    let model_name = req.model;
    let echo_prefix = req.echo.then_some(prompt_text);
    let include_usage = req
        .stream_options
        .and_then(|o| o.include_usage)
        .unwrap_or(true);

    let timeout_dur = Duration::from_secs(cfg.request_timeout_secs);
    if req.stream {
        let sse = build_completion_sse(
            rx,
            guard,
            tokenizer,
            completion_id,
            created,
            model_name,
            stop_sequences,
            echo_prefix,
            include_usage,
            timeout_dur,
        );
        Ok(sse.into_response())
    } else {
        let resp = tokio::time::timeout(
            timeout_dur,
            collect_completion_json(
                rx,
                guard,
                tokenizer,
                completion_id,
                created,
                model_name,
                stop_sequences,
                echo_prefix,
            ),
        )
        .await
        .map_err(|_| ApiError::internal("generation request timed out"))??;
        Ok(Json(resp).into_response())
    }
}

#[allow(clippy::too_many_arguments)]
fn build_completion_sse(
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: tensa_qwen4::tokenizer::Qwen4Tokenizer,
    completion_id: String,
    created: u64,
    model_name: String,
    stop_sequences: Vec<String>,
    echo_prefix: Option<String>,
    include_usage: bool,
    request_timeout: Duration,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    struct CmplSseState {
        rx: mpsc::UnboundedReceiver<TokenEvent>,
        guard: RequestGuard,
        deadline: tokio::time::Instant,
        decoder: IncrementalDecoder,
        stop_filter: RawStopFilter,
        completion_id: String,
        created: u64,
        model_name: String,
        fingerprint: String,
        include_usage: bool,
        echo_prefix: Option<String>,
        token_batch: Vec<u32>,
        deferred_terminal: Option<TokenEvent>,
        pending: VecDeque<Event>,
        finished: bool,
    }

    let initial = CmplSseState {
        rx,
        guard,
        deadline: tokio::time::Instant::now() + request_timeout,
        decoder: IncrementalDecoder::new(tokenizer),
        stop_filter: RawStopFilter::new(stop_sequences),
        completion_id,
        created,
        model_name,
        fingerprint: system_fingerprint(),
        include_usage,
        echo_prefix,
        token_batch: Vec::with_capacity(MAX_SSE_COALESCE_TOKENS),
        deferred_terminal: None,
        pending: VecDeque::with_capacity(8),
        finished: false,
    };

    let s = stream::unfold(initial, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok(ev), st));
            }
            if st.finished {
                return None;
            }
            if let Some(prefix) = st.echo_prefix.take() {
                let chunk = json!({
                    "id": st.completion_id,
                    "object": "text_completion",
                    "created": st.created,
                    "model": st.model_name,
                    "system_fingerprint": st.fingerprint,
                    "choices": [{
                        "text": prefix,
                        "index": 0,
                        "logprobs": null,
                        "finish_reason": null,
                    }]
                });
                return Some((Ok(Event::default().data(chunk.to_string())), st));
            }

            let ev = if let Some(deferred) = st.deferred_terminal.take() {
                deferred
            } else {
                match tokio::time::timeout_at(st.deadline, st.rx.recv()).await {
                    Ok(Some(ev)) => ev,
                    Ok(None) => {
                        st.finished = true;
                        return Some((Ok(Event::default().data("[DONE]")), st));
                    }
                    Err(_) => {
                        st.guard.cancel_now();
                        let err_chunk = json!({
                            "error": {
                                "type": "timeout_error",
                                "message": "streaming completion request timed out"
                            }
                        });
                        st.pending
                            .push_back(Event::default().data(err_chunk.to_string()));
                        st.pending.push_back(Event::default().data("[DONE]"));
                        st.finished = true;
                        continue;
                    }
                }
            };

            match ev {
                TokenEvent::Token(first_id) => {
                    st.token_batch.clear();
                    st.token_batch.push(first_id);
                    while st.token_batch.len() < MAX_SSE_COALESCE_TOKENS {
                        match st.rx.try_recv() {
                            Ok(TokenEvent::Token(id)) => st.token_batch.push(id),
                            Ok(other) => {
                                st.deferred_terminal = Some(other);
                                break;
                            }
                            Err(_) => break,
                        }
                    }
                    let chunk_str = st.decoder.push_batch(&st.token_batch).unwrap_or_default();
                    if !chunk_str.is_empty() {
                        let (text, hit_stop) = st.stop_filter.push(&chunk_str);
                        if !text.is_empty() {
                            let chunk = json!({
                                "id": st.completion_id,
                                "object": "text_completion",
                                "created": st.created,
                                "model": st.model_name,
                                "system_fingerprint": st.fingerprint,
                                "choices": [{
                                    "text": text,
                                    "index": 0,
                                    "logprobs": null,
                                    "finish_reason": null,
                                }]
                            });
                            st.pending
                                .push_back(Event::default().data(chunk.to_string()));
                        }
                        if hit_stop {
                            st.guard.cancel_now();
                        }
                    }
                }
                TokenEvent::Done {
                    stats,
                    saved_state_id,
                } => {
                    let tail = st.decoder.finish().unwrap_or_default();
                    let (mut text, _) = st.stop_filter.push(&tail);
                    text.push_str(&st.stop_filter.finish());
                    if !text.is_empty() {
                        let chunk = json!({
                            "id": st.completion_id,
                            "object": "text_completion",
                            "created": st.created,
                            "model": st.model_name,
                            "system_fingerprint": st.fingerprint,
                            "choices": [{
                                "text": text,
                                "index": 0,
                                "logprobs": null,
                                "finish_reason": null,
                            }]
                        });
                        st.pending
                            .push_back(Event::default().data(chunk.to_string()));
                    }
                    let finish = if st.stop_filter.hit_stop() {
                        FinishReason::StopSequence
                    } else {
                        stats.finish_reason
                    };
                    let mut final_chunk = json!({
                        "id": st.completion_id,
                        "object": "text_completion",
                        "created": st.created,
                        "model": st.model_name,
                        "system_fingerprint": st.fingerprint,
                        "choices": [{
                            "text": "",
                            "index": 0,
                            "logprobs": null,
                            "finish_reason": finish.as_openai_str(),
                        }]
                    });
                    if st.include_usage
                        && let Some(obj) = final_chunk.as_object_mut()
                    {
                        obj.insert(
                            "usage".to_owned(),
                            json!({
                                "prompt_tokens": stats.prompt_tokens,
                                "completion_tokens": stats.generated_tokens,
                                "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                            }),
                        );
                    }
                    if let Some(ref sid) = saved_state_id
                        && let Some(obj) = final_chunk.as_object_mut()
                    {
                        obj.insert("state_id".to_owned(), json!(sid.as_str()));
                    }
                    st.pending
                        .push_back(Event::default().data(final_chunk.to_string()));
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.finished = true;
                }
                TokenEvent::Error(err) => {
                    let api_err = ApiError::from(err);
                    let err_chunk = json!({
                        "error": { "type": api_err.kind, "message": api_err.message }
                    });
                    st.pending
                        .push_back(Event::default().data(err_chunk.to_string()));
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.finished = true;
                }
            }
        }
    });

    Sse::new(s).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

#[allow(clippy::too_many_arguments)]
async fn collect_completion_json(
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: tensa_qwen4::tokenizer::Qwen4Tokenizer,
    completion_id: String,
    created: u64,
    model_name: String,
    stop_sequences: Vec<String>,
    echo_prefix: Option<String>,
) -> Result<Value, ApiError> {
    let has_stops = !stop_sequences.is_empty();
    let mut decoder = has_stops.then(|| IncrementalDecoder::new(tokenizer.clone()));
    let mut bulk_ids: Vec<u32> = if has_stops {
        Vec::new()
    } else {
        Vec::with_capacity(256)
    };
    let mut stop_filter = RawStopFilter::new(stop_sequences);
    let mut text = echo_prefix.unwrap_or_default();

    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token(id) => {
                if let Some(ref mut dec) = decoder {
                    let s = dec
                        .push(id)
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    let (emitted, hit_stop) = stop_filter.push(&s);
                    text.push_str(&emitted);
                    if hit_stop {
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
                    let (emitted, _) = stop_filter.push(&tail);
                    text.push_str(&emitted);
                } else if !bulk_ids.is_empty() {
                    let full = tokenizer
                        .decode(&bulk_ids, false)
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    let (emitted, _) = stop_filter.push(&full);
                    text.push_str(&emitted);
                }
                text.push_str(&stop_filter.finish());

                let finish = if stop_filter.hit_stop() {
                    FinishReason::StopSequence
                } else {
                    stats.finish_reason
                };
                let mut resp = json!({
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "system_fingerprint": system_fingerprint(),
                    "choices": [{
                        "text": text,
                        "index": 0,
                        "logprobs": null,
                        "finish_reason": finish.as_openai_str(),
                    }],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    }
                });
                if let Some(ref sid) = saved_state_id
                    && let Some(obj) = resp.as_object_mut()
                {
                    obj.insert("state_id".to_owned(), json!(sid.as_str()));
                }
                return Ok(resp);
            }
            TokenEvent::Error(err) => return Err(ApiError::from(err)),
        }
    }

    Err(ApiError::internal(
        "inference stream terminated unexpectedly",
    ))
}

/// Lightweight stop-sequence holdback filter for raw `/v1/completions` (preserves XML tags
/// verbatim without `<think>` / `<tool_call>` parsing).
struct RawStopFilter {
    stops: Vec<String>,
    buf: String,
    stopped: bool,
}

impl RawStopFilter {
    const fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            buf: String::new(),
            stopped: false,
        }
    }

    const fn hit_stop(&self) -> bool {
        self.stopped
    }

    fn push(&mut self, chunk: &str) -> (String, bool) {
        if self.stopped || chunk.is_empty() {
            return (String::new(), false);
        }
        if self.stops.is_empty() {
            return (chunk.to_owned(), false);
        }
        self.buf.push_str(chunk);
        if let Some(pos) = self.stops.iter().filter_map(|s| self.buf.find(s)).min() {
            let before = self.buf.get(..pos).unwrap_or_default().to_owned();
            self.buf.clear();
            self.stopped = true;
            return (before, true);
        }
        let max_keep = self
            .stops
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        if self.buf.len() <= max_keep {
            return (String::new(), false);
        }
        let mut emit_len = self.buf.len() - max_keep;
        while emit_len > 0 && !self.buf.is_char_boundary(emit_len) {
            emit_len -= 1;
        }
        if emit_len == 0 {
            return (String::new(), false);
        }
        let emitted = self.buf.get(..emit_len).unwrap_or_default().to_owned();
        self.buf.drain(..emit_len);
        (emitted, false)
    }

    fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        std::mem::take(&mut self.buf)
    }
}
