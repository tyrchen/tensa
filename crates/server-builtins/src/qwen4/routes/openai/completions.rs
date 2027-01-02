//! Legacy raw-prompt OpenAI `/v1/completions` handler (SSE + JSON) backed by
//! [`crate::chat_runtime`].
#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use axum::{
    Json,
    extract::State,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    chat_runtime::{
        new_wire_id,
        openai::{
            StopSpec, TextCompletionSseConfig, TextCompletionSseExtras,
            build_text_completion_json_with_details, build_text_completion_sse_with_extras,
            extract_completion_prompt,
        },
    },
    qwen4::{
        AppState,
        middleware::ApiError,
        parse_keep_alive_header,
        routes::{
            DispatchedGeneration, ParseMode, Qwen4ChatEventSource, Qwen4SamplingFields,
            Qwen4StreamOptions, dispatch_qwen4_completion, resolve_qwen4_alias, stop_spec_to_vec,
            system_fingerprint, unix_timestamp,
        },
    },
};

#[derive(Debug, Deserialize)]
pub(crate) struct OpenAiCompletionRequest {
    model: String,
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    n: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    echo: bool,
    #[serde(default)]
    stream_options: Option<Qwen4StreamOptions>,
    #[serde(flatten)]
    sampling: Qwen4SamplingFields,
}

/// `POST /v1/completions` handler (legacy raw-prompt OpenAI completions, SSE + JSON).
pub(crate) async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiCompletionRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    if req.n.is_some_and(|n| n != 1) {
        return Err(ApiError::bad_request(
            "only `n = 1` is supported; use `/v1/state/fork` for multi-branch sampling",
        ));
    }
    let prompt_text = extract_completion_prompt(req.prompt, true, None)?;
    if prompt_text.is_empty() {
        return Err(ApiError::bad_request("prompt must be non-empty"));
    }

    let alias = resolve_qwen4_alias(&state, &req.model)?;
    let stop_sequences = stop_spec_to_vec(req.stop);
    let params = req
        .sampling
        .build_sampling_params(&alias, req.max_tokens, &stop_sequences)?;

    let dispatched = dispatch_qwen4_completion(
        &state,
        keep_alive,
        prompt_text.clone(),
        params,
        &req.sampling,
    )
    .await?;

    let (completion_id, created) = (new_wire_id("cmpl", '-'), unix_timestamp());
    let echo_prefix = req.echo.then_some(prompt_text);
    let include_usage = req
        .stream_options
        .and_then(|o| o.include_usage)
        .unwrap_or(true);

    if req.sampling.stream {
        let saved_state_id = Arc::new(OnceLock::new());
        let src = Qwen4ChatEventSource::new(
            dispatched.rx,
            dispatched.guard,
            dispatched.tokenizer,
            ParseMode::Completion { echo_prefix: None },
            stop_sequences,
            dispatched.timeout,
            Arc::clone(&saved_state_id),
            None,
        );
        return Ok(build_text_completion_sse_with_extras(
            TextCompletionSseConfig {
                id: completion_id,
                model: req.model,
                created,
                include_final_usage: include_usage,
                emit_done_on_error: true,
                keep_alive_secs: Some(15),
            },
            TextCompletionSseExtras {
                system_fingerprint: Some(system_fingerprint()),
                echo_prefix,
                include_logprobs_null: true,
                include_cached_details: Some(false),
                saved_state_id: Some(saved_state_id),
            },
            src,
            None,
            None,
            Some,
        ));
    }

    let collected = dispatched
        .collect(stop_sequences, ParseMode::Completion { echo_prefix })
        .await?;

    let mut resp = build_text_completion_json_with_details(
        &completion_id,
        created,
        &req.model,
        &collected.output,
        false,
    );
    DispatchedGeneration::attach_openai_json_meta(
        &mut resp,
        collected.saved_state_id.as_ref(),
        true,
    );
    Ok(Json(resp).into_response())
}
