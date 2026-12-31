//! OpenAI Responses API (`POST /v1/responses`) compatible with Codex CLI, OpenAI Agents SDK,
//! and `openai` Python/TypeScript SDKs (streaming SSE + non-streaming JSON), delegating shared
//! schemas, envelopes, and collection helpers to [`crate::chat_runtime`].
#![forbid(unsafe_code)]

mod input;
mod sse;

use std::{
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use axum::{
    Json,
    extract::State,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_qwen4::{
    core::{
        ChatMessage, MAX_CHAT_MESSAGES, ReasoningEffort, ResponseConstraint, SamplingParams,
        StateId, ToolDefinition,
    },
    tokenizer::{assistant_prefill_has_content, extract_tool_param_types},
};
use tokio::sync::mpsc;

use self::{
    input::{ResponsesInput, convert_responses_input, convert_responses_input_multimodal},
    sse::{build_responses_sse, collect_responses_json},
};
use crate::{
    chat_runtime::{new_wire_id, openai::StopSpec},
    qwen4::{
        AppState,
        actor::{ActorCommand, GenerateCommand},
        middleware::ApiError,
        parse_keep_alive_header,
        routes::{
            MAX_TOOLS, RequestGuard, ResolvedToolChoice, apply_tool_choice, parse_cache_drop,
            prepare_prompt_and_guidance, unix_timestamp,
        },
    },
};

#[derive(Debug, Deserialize)]
struct ResponsesTool {
    #[serde(rename = "type", default = "default_function_kind")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    parameters: Option<Value>,
    #[serde(default)]
    function: Option<Value>,
    /// Nested tools inside OpenAI Responses API `namespace` tool groups (used by Codex CLI).
    #[serde(default)]
    tools: Vec<ResponsesTool>,
}

fn default_function_kind() -> String {
    "function".to_owned()
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesToolChoice {
    Mode(String),
    Named(ResponsesNamedToolChoice),
}

#[derive(Debug, Deserialize)]
struct ResponsesNamedToolChoice {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    function: Option<ResponsesNamedFunction>,
}

#[derive(Debug, Deserialize)]
struct ResponsesNamedFunction {
    name: String,
}

#[derive(Debug, Deserialize)]
struct ResponsesReasoning {
    #[serde(default)]
    effort: Option<ReasoningEffort>,
}

#[derive(Debug, Deserialize)]
struct ResponsesTextConfig {
    #[serde(default)]
    format: Option<ResponsesTextFormat>,
}

#[derive(Debug, Deserialize)]
struct ResponsesTextFormat {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    schema: Option<Value>,
    #[serde(default)]
    json_schema: Option<ResponsesNestedSchema>,
    #[serde(default)]
    pattern: Option<String>,
    #[serde(default)]
    grammar: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ResponsesNestedSchema {
    #[serde(default)]
    name: String,
    schema: Value,
}

#[derive(Debug, Deserialize)]
pub(crate) struct CreateResponseRequest {
    model: String,
    input: ResponsesInput,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    tools: Vec<ResponsesTool>,
    #[serde(default)]
    tool_choice: Option<ResponsesToolChoice>,
    #[serde(default)]
    reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    text: Option<ResponsesTextConfig>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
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
    stop: Option<StopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    /// When `true` (default, matching OpenAI Responses API spec), persists the post-generation
    /// hybrid GPU state under this response's `resp_*` ID so a follow-up request can pass
    /// `previous_response_id` with zero repeat prefill.
    #[serde(default = "default_true")]
    store: bool,
    /// Continue directly from a prior stored response (`resp_*`) or `/v1/state/*` handle.
    #[serde(default)]
    previous_response_id: Option<StateId>,
    /// Private extension alias for `previous_response_id`.
    #[serde(default)]
    state_id: Option<StateId>,
    /// Private extension alias for `store`.
    #[serde(default)]
    save_state: bool,
    /// Prefix-cache write policy (`"auto"` default, `"drop"` skips inserting ephemeral turns).
    #[serde(default, alias = "cacheMode")]
    cache: Option<String>,
}

/// `POST /v1/responses` handler (OpenAI Responses API SSE + JSON).
pub(crate) async fn create_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CreateResponseRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{}`", req.model)))?;

    let constraint = parse_text_format(req.text.and_then(|t| t.format))?;
    let requested_effort = req.reasoning.and_then(|r| r.effort);
    let explicit_thinking = matches!(requested_effort, Some(e) if e != ReasoningEffort::Off);
    let effort = if constraint.is_some() && !explicit_thinking {
        ReasoningEffort::Off
    } else if alias.allow_effort_override {
        requested_effort.unwrap_or(alias.reasoning_effort)
    } else {
        alias.reasoning_effort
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
    params.max_tokens = req.max_output_tokens.unwrap_or(alias.default_max_tokens);
    params.stop_sequences.clone_from(&stop_sequences);
    params
        .validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let base_state_id = req.previous_response_id.clone().or(req.state_id);
    let is_continuation = base_state_id.is_some();

    let mut tools = convert_responses_tools(req.tools)?;
    let tool_choice = parse_responses_tool_choice(req.tool_choice)?;
    let has_raw_images = req.input.has_raw_images();

    let permit = state
        .concurrency
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::overloaded("server concurrency limit reached"))?;
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard = RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics), permit);

    let cache_drop = parse_cache_drop(req.cache.as_deref())?;
    let (actor, lease) = state.acquire_actor(keep_alive).await?;
    guard.attach_lease(lease);
    let tokenizer = state.tokenizer().await?;
    let matcher_activate_after = matcher_activate_after_thinking
        .then(|| tokenizer.token_id("</think>"))
        .flatten();

    let use_native_vision = has_raw_images && actor.info().supports_vision && !is_continuation;
    let (
        prompt_ids,
        checkpoint_offsets,
        image_spans,
        prepared_images,
        matcher,
        starts_in_thinking,
        tool_schemas,
    ) = if use_native_vision {
        let (mut mm_messages, attachments) =
            convert_responses_input_multimodal(req.instructions, req.input)?;
        if mm_messages.is_empty() || mm_messages.len() > MAX_CHAT_MESSAGES {
            return Err(ApiError::bad_request(format!(
                "input must resolve to 1..={MAX_CHAT_MESSAGES} messages"
            )));
        }
        let mut plain_for_tc: Vec<ChatMessage> = mm_messages
            .iter()
            .map(tensa_qwen4::core::MultimodalChatMessage::to_plain_text_message)
            .collect();
        apply_tool_choice(&tool_choice, &mut tools, &mut plain_for_tc, false)?;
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
        let mut chat_messages =
            convert_responses_input(req.instructions, req.input, is_continuation)?;
        if chat_messages.is_empty() || chat_messages.len() > MAX_CHAT_MESSAGES {
            return Err(ApiError::bad_request(format!(
                "input must resolve to 1..={MAX_CHAT_MESSAGES} messages"
            )));
        }
        apply_tool_choice(
            &tool_choice,
            &mut tools,
            &mut chat_messages,
            is_continuation,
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
            is_continuation,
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

    if prompt_ids.len().saturating_add(params.max_tokens) > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "prompt ({}) + max_output_tokens ({}) exceeds max_context_tokens ({})",
            prompt_ids.len(),
            params.max_tokens,
            cfg.max_context_tokens
        )));
    }

    let response_id = new_wire_id("resp", '_');
    let should_save = req.store || req.save_state;
    let requested_state_id = if should_save {
        StateId::parse(response_id.clone()).ok()
    } else {
        None
    };

    let (tx, rx) = mpsc::unbounded_channel();
    actor
        .send(ActorCommand::Generate(Box::new(GenerateCommand {
            prompt_ids,
            checkpoint_offsets,
            image_spans,
            images: prepared_images,
            base_state_id,
            save_state: should_save,
            cache_drop,
            requested_state_id,
            params,
            matcher,
            matcher_activate_after,
            cancel,
            tx,
        })))
        .await
        .map_err(ApiError::internal)?;

    let created_at = unix_timestamp();
    let model_name = req.model;
    let previous_response_id = req.previous_response_id.map(|id| id.as_str().to_owned());

    let timeout_dur = Duration::from_secs(cfg.request_timeout_secs);
    if req.stream {
        let sse = build_responses_sse(
            rx,
            guard,
            tokenizer,
            response_id,
            created_at,
            model_name,
            previous_response_id,
            starts_in_thinking,
            stop_sequences,
            tool_schemas,
            timeout_dur,
        );
        Ok(sse.into_response())
    } else {
        let body = tokio::time::timeout(
            timeout_dur,
            collect_responses_json(
                rx,
                guard,
                tokenizer,
                response_id,
                created_at,
                model_name,
                previous_response_id,
                starts_in_thinking,
                stop_sequences,
                tool_schemas,
            ),
        )
        .await
        .map_err(|_| ApiError::internal("generation request timed out"))??;
        Ok(Json(body).into_response())
    }
}

fn push_responses_tool(t: ResponsesTool, out: &mut Vec<ToolDefinition>) -> Result<(), ApiError> {
    if out.len() >= MAX_TOOLS {
        return Ok(());
    }
    match t.kind.as_str() {
        "function" => {
            let func_obj = if let Some(nested) = t.function {
                nested
            } else {
                let name = t
                    .name
                    .filter(|n| !n.is_empty())
                    .ok_or_else(|| ApiError::bad_request("function tool requires `name`"))?;
                json!({
                    "name": name,
                    "description": t.description.unwrap_or_default(),
                    "parameters": t.parameters.unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
                })
            };
            out.push(ToolDefinition {
                kind: "function".to_owned(),
                function: func_obj,
            });
            Ok(())
        }
        "namespace" => {
            for child in t.tools {
                push_responses_tool(child, out)?;
                if out.len() >= MAX_TOOLS {
                    tracing::debug!(
                        max_tools = MAX_TOOLS,
                        "truncated nested namespace tools at MAX_TOOLS"
                    );
                    break;
                }
            }
            Ok(())
        }
        "web_search"
        | "web_search_preview"
        | "web_search_preview_2025_03_11"
        | "file_search"
        | "code_interpreter"
        | "computer_use_preview"
        | "mcp"
        | "custom" => {
            tracing::debug!(
                tool_type = %t.kind,
                "ignoring hosted/non-local OpenAI Responses tool type"
            );
            Ok(())
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported tool type `{other}` (only `function` and `namespace` tools are supported \
             locally)"
        ))),
    }
}

fn convert_responses_tools(raw: Vec<ResponsesTool>) -> Result<Vec<ToolDefinition>, ApiError> {
    if raw.len() > MAX_TOOLS {
        return Err(ApiError::bad_request(format!(
            "tools length must be <= {MAX_TOOLS}"
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    for t in raw {
        push_responses_tool(t, &mut out)?;
    }
    Ok(out)
}

fn parse_responses_tool_choice(
    choice: Option<ResponsesToolChoice>,
) -> Result<ResolvedToolChoice, ApiError> {
    let Some(c) = choice else {
        return Ok(ResolvedToolChoice::Auto);
    };
    match c {
        ResponsesToolChoice::Mode(mode) => match mode.as_str() {
            "auto" => Ok(ResolvedToolChoice::Auto),
            "none" => Ok(ResolvedToolChoice::None),
            "required" => Ok(ResolvedToolChoice::Required),
            other => Err(ApiError::bad_request(format!(
                "unsupported tool_choice `{other}`"
            ))),
        },
        ResponsesToolChoice::Named(named) => {
            if named.kind != "function" {
                return Err(ApiError::bad_request(format!(
                    "unsupported tool_choice.type `{}`",
                    named.kind
                )));
            }
            let name = named
                .name
                .or_else(|| named.function.map(|f| f.name))
                .filter(|n| !n.is_empty())
                .ok_or_else(|| ApiError::bad_request("tool_choice requires function `name`"))?;
            Ok(ResolvedToolChoice::Named(name))
        }
    }
}

fn parse_text_format(
    fmt: Option<ResponsesTextFormat>,
) -> Result<Option<ResponseConstraint>, ApiError> {
    let Some(f) = fmt else {
        return Ok(None);
    };
    match f.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(ResponseConstraint::JsonObject)),
        "json_schema" => {
            if let Some(nested) = f.json_schema {
                Ok(Some(ResponseConstraint::JsonSchema {
                    name: nested.name,
                    schema: nested.schema,
                }))
            } else if let Some(schema) = f.schema {
                Ok(Some(ResponseConstraint::JsonSchema {
                    name: f.name.unwrap_or_default(),
                    schema,
                }))
            } else {
                Err(ApiError::bad_request(
                    "text.format.schema is required for `json_schema`",
                ))
            }
        }
        "regex" => {
            let pattern = f
                .pattern
                .ok_or_else(|| ApiError::bad_request("text.format.pattern is required"))?;
            Ok(Some(ResponseConstraint::Regex { pattern }))
        }
        "lark" => {
            let grammar = f
                .grammar
                .ok_or_else(|| ApiError::bad_request("text.format.grammar is required"))?;
            Ok(Some(ResponseConstraint::Lark { grammar }))
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported text.format.type `{other}`"
        ))),
    }
}
