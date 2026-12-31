//! Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`) compatible
//! with Claude Code and Anthropic SDKs, delegating shared builders and token collection to
//! [`crate::chat_runtime`].
#![forbid(unsafe_code)]

mod messages;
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
    messages::{
        AnthropicMessage, AnthropicSystem, convert_anthropic_messages,
        convert_anthropic_messages_multimodal,
    },
    sse::build_anthropic_sse,
};
use crate::{
    chat_runtime::{
        anthropic::{
            build_anthropic_count_tokens_response, build_anthropic_message_json_with_options,
        },
        new_wire_id,
        openai::validate_message_count,
    },
    qwen4::{
        AppState,
        actor::{ActorCommand, GenerateCommand},
        middleware::ApiError,
        parse_keep_alive_header,
        routes::{
            MAX_TOOLS, RequestGuard, ResolvedToolChoice, apply_tool_choice,
            collect_parsed_generation, parse_cache_drop, prepare_prompt_and_guidance,
        },
    },
};

#[derive(Debug, Deserialize)]
struct AnthropicTool {
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    input_schema: Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    budget_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct AnthropicToolChoice {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicOutputConfig {
    #[serde(default)]
    format: Option<AnthropicOutputFormat>,
}

#[derive(Debug, Deserialize)]
struct AnthropicOutputFormat {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    schema: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicMessagesRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    tools: Vec<AnthropicTool>,
    #[serde(default)]
    tool_choice: Option<AnthropicToolChoice>,
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    output_config: Option<AnthropicOutputConfig>,
    /// Private extension: continue directly from a `/v1/state/snapshot` or `/v1/state/fork`
    /// handle.
    #[serde(default)]
    state_id: Option<StateId>,
    /// Private extension: save the post-generation hybrid state and return its handle.
    #[serde(default)]
    save_state: bool,
    /// Prefix-cache write policy (`"auto"` default, `"drop"` skips inserting ephemeral turns).
    #[serde(default, alias = "cacheMode")]
    cache: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicCountTokensRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    tools: Vec<AnthropicTool>,
    #[serde(default)]
    tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
}

/// `POST /v1/messages/count_tokens`: computes exact Qwen4 BPE + chat-template token count for
/// Claude Code and Anthropic SDK context-window accounting.
pub(crate) async fn count_tokens(
    State(state): State<AppState>,
    Json(req): Json<AnthropicCountTokensRequest>,
) -> Result<impl IntoResponse, ApiError> {
    validate_message_count(req.messages.len(), MAX_CHAT_MESSAGES)?;
    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{}`", req.model)))?;

    let effort = resolve_anthropic_effort(alias, req.thinking.as_ref())?;
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice)?;
    let mut chat_messages = convert_anthropic_messages(req.system, req.messages)?;
    let mut tools = convert_anthropic_tools(req.tools)?;
    apply_tool_choice(&tool_choice, &mut tools, &mut chat_messages, false)?;

    let tokenizer = state.tokenizer().await?;
    let (encoded, _) = prepare_prompt_and_guidance(
        &tokenizer,
        None,
        chat_messages,
        tools,
        effort,
        true,
        false,
        None,
    )
    .await?;

    Ok(build_anthropic_count_tokens_response(
        encoded.token_ids.len(),
    ))
}

/// `POST /v1/messages` handler (Anthropic SSE + non-streaming JSON).
pub(crate) async fn create_message(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    validate_message_count(req.messages.len(), MAX_CHAT_MESSAGES)?;

    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{}`", req.model)))?;

    let constraint = parse_anthropic_output_config(req.output_config)?;
    let explicit_thinking_enabled = matches!(
        req.thinking.as_ref().map(|t| t.kind.as_str()),
        Some("enabled" | "adaptive")
    );
    let effort = if constraint.is_some() && !explicit_thinking_enabled {
        let _ = resolve_anthropic_effort(alias, req.thinking.as_ref())?;
        ReasoningEffort::Off
    } else {
        resolve_anthropic_effort(alias, req.thinking.as_ref())?
    };
    let matcher_activate_after_thinking = constraint.is_some() && effort.thinking_enabled();

    let mut params = SamplingParams::default();
    params.temperature = req.temperature.unwrap_or(alias.default_temperature);
    params.top_p = req.top_p.unwrap_or(alias.default_top_p);
    params.top_k = req.top_k.unwrap_or(0);
    params.max_tokens = req.max_tokens;
    params.stop_sequences.clone_from(&req.stop_sequences);
    params
        .validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let tool_choice = parse_anthropic_tool_choice(req.tool_choice)?;
    let has_raw_images = req.messages.iter().any(AnthropicMessage::has_raw_images);

    // N2 (`clade:REV-57`): acquire concurrency permit BEFORE tokenization so burst traffic cannot
    // exhaust CPU/RAM behind the semaphore gate.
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

    let mut tools = convert_anthropic_tools(req.tools)?;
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
        let (mut mm_messages, attachments) =
            convert_anthropic_messages_multimodal(req.system, req.messages)?;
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
        let mut chat_messages = convert_anthropic_messages(req.system, req.messages)?;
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
    let input_tokens_est = prompt_ids.len();

    // P7 (`clade:REV-57`): reject requests whose prompt + max_tokens exceeds max_context_tokens.
    if input_tokens_est.saturating_add(params.max_tokens) > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "prompt ({input_tokens_est}) + max_tokens ({}) exceeds max_context_tokens ({})",
            params.max_tokens, cfg.max_context_tokens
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

    let msg_id = new_wire_id("msg", '_');
    let model_name = req.model;

    let timeout_dur = Duration::from_secs(cfg.request_timeout_secs);
    if req.stream {
        let sse = build_anthropic_sse(
            rx,
            guard,
            tokenizer,
            msg_id,
            model_name,
            input_tokens_est,
            starts_in_thinking,
            req.stop_sequences,
            tool_schemas,
            timeout_dur,
        );
        Ok(sse.into_response())
    } else {
        let collected = tokio::time::timeout(
            timeout_dur,
            collect_parsed_generation(
                rx,
                guard,
                tokenizer,
                starts_in_thinking,
                req.stop_sequences,
                tool_schemas,
            ),
        )
        .await
        .map_err(|_| ApiError::internal("generation request timed out"))??;
        let body = build_anthropic_message_json_with_options(
            &msg_id,
            &model_name,
            &collected.output,
            Some("qwen4_rs_local"),
            false,
            collected.saved_state_id.as_ref().map(StateId::as_str),
        );
        Ok(Json(body).into_response())
    }
}

fn resolve_anthropic_effort(
    alias: &tensa_qwen4::core::VirtualModelAlias,
    thinking: Option<&AnthropicThinkingConfig>,
) -> Result<ReasoningEffort, ApiError> {
    let Some(cfg) = thinking else {
        return Ok(alias.reasoning_effort);
    };
    let resolved = match cfg.kind.as_str() {
        "disabled" => ReasoningEffort::Off,
        "enabled" | "adaptive" => match cfg.budget_tokens {
            Some(b) if b <= 2048 => ReasoningEffort::Low,
            Some(b) if b <= 8192 => ReasoningEffort::High,
            Some(_) => ReasoningEffort::Xhigh,
            None => {
                if alias.reasoning_effort == ReasoningEffort::Off {
                    ReasoningEffort::High
                } else {
                    alias.reasoning_effort
                }
            }
        },
        other => {
            return Err(ApiError::bad_request(format!(
                "unsupported thinking.type `{other}` (expected `enabled`, `disabled`, or \
                 `adaptive`)"
            )));
        }
    };
    if alias.allow_effort_override {
        Ok(resolved)
    } else {
        Ok(alias.reasoning_effort)
    }
}

fn convert_anthropic_tools(raw: Vec<AnthropicTool>) -> Result<Vec<ToolDefinition>, ApiError> {
    if raw.len() > MAX_TOOLS {
        return Err(ApiError::bad_request(format!(
            "tools length must be <= {MAX_TOOLS}"
        )));
    }
    Ok(raw
        .into_iter()
        .map(|t| {
            let params = if t.input_schema.is_object() {
                t.input_schema
            } else {
                json!({ "type": "object", "properties": {} })
            };
            ToolDefinition {
                kind: "function".to_owned(),
                function: json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": params,
                }),
            }
        })
        .collect())
}

fn parse_anthropic_tool_choice(
    choice: Option<AnthropicToolChoice>,
) -> Result<ResolvedToolChoice, ApiError> {
    let Some(c) = choice else {
        return Ok(ResolvedToolChoice::Auto);
    };
    match c.kind.as_str() {
        "auto" => Ok(ResolvedToolChoice::Auto),
        "none" => Ok(ResolvedToolChoice::None),
        "any" => Ok(ResolvedToolChoice::Required),
        "tool" => {
            let name = c
                .name
                .filter(|n| !n.is_empty())
                .ok_or_else(|| ApiError::bad_request("tool_choice.name is required for `tool`"))?;
            Ok(ResolvedToolChoice::Named(name))
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported tool_choice.type `{other}` (expected `auto`, `any`, `none`, or `tool`)"
        ))),
    }
}

fn parse_anthropic_output_config(
    cfg: Option<AnthropicOutputConfig>,
) -> Result<Option<ResponseConstraint>, ApiError> {
    let Some(fmt) = cfg.and_then(|c| c.format) else {
        return Ok(None);
    };
    match fmt.kind.as_str() {
        "json_schema" => {
            let schema = fmt.schema.ok_or_else(|| {
                ApiError::bad_request("output_config.format.schema is required for `json_schema`")
            })?;
            Ok(Some(ResponseConstraint::JsonSchema {
                name: "anthropic_output".to_owned(),
                schema,
            }))
        }
        "text" => Ok(None),
        other => Err(ApiError::bad_request(format!(
            "unsupported output_config.format.type `{other}`"
        ))),
    }
}
