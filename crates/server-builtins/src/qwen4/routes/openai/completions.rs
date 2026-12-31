//! Legacy raw-prompt OpenAI `/v1/completions` handler (SSE + JSON) backed by
//! [`crate::chat_runtime::StopSequenceTracker`].
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use axum::{
    Json,
    extract::State,
    http::HeaderMap,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_qwen4::{
    core::{FinishReason, SamplingParams, StateId},
    tokenizer::IncrementalDecoder,
};
use tokio::{sync::mpsc, task};

use super::OpenAiStreamOptions;
use crate::{
    chat_runtime::{
        StopSequenceTracker, new_wire_id,
        openai::{StopSpec, sse_data_event, sse_done_event},
    },
    qwen4::{
        AppState,
        actor::{ActorCommand, GenerateCommand, TokenEvent},
        middleware::ApiError,
        parse_keep_alive_header,
        routes::{
            MAX_SSE_COALESCE_TOKENS, RequestGuard, drain_token_burst, parse_cache_drop,
            system_fingerprint, unix_timestamp,
        },
    },
};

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

    let cache_drop = parse_cache_drop(req.cache.as_deref())?;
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

    let completion_id = new_wire_id("cmpl", '-');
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

fn completion_chunk_json(
    id: &str,
    created: u64,
    model: &str,
    fingerprint: &str,
    text: &str,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "system_fingerprint": fingerprint,
        "choices": [{
            "text": text,
            "index": 0,
            "logprobs": null,
            "finish_reason": finish_reason,
        }]
    })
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
        stop_filter: StopSequenceTracker,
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
        stop_filter: StopSequenceTracker::new(stop_sequences),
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
                let chunk = completion_chunk_json(
                    &st.completion_id,
                    st.created,
                    &st.model_name,
                    &st.fingerprint,
                    &prefix,
                    None,
                );
                return Some((Ok(sse_data_event(&chunk)), st));
            }

            let ev = if let Some(deferred) = st.deferred_terminal.take() {
                deferred
            } else {
                match tokio::time::timeout_at(st.deadline, st.rx.recv()).await {
                    Ok(Some(ev)) => ev,
                    Ok(None) => {
                        st.finished = true;
                        return Some((Ok(sse_done_event()), st));
                    }
                    Err(_) => {
                        st.guard.cancel_now();
                        st.pending.push_back(sse_data_event(&json!({
                            "error": {
                                "type": "timeout_error",
                                "message": "streaming completion request timed out"
                            }
                        })));
                        st.pending.push_back(sse_done_event());
                        st.finished = true;
                        continue;
                    }
                }
            };

            match ev {
                TokenEvent::Token(first_id) => {
                    drain_token_burst(
                        first_id,
                        &mut st.rx,
                        &mut st.token_batch,
                        &mut st.deferred_terminal,
                    );
                    let chunk_str = st.decoder.push_batch(&st.token_batch).unwrap_or_default();
                    if !chunk_str.is_empty() {
                        let (text, hit_stop) = st.stop_filter.push(&chunk_str);
                        if !text.is_empty() {
                            let chunk = completion_chunk_json(
                                &st.completion_id,
                                st.created,
                                &st.model_name,
                                &st.fingerprint,
                                &text,
                                None,
                            );
                            st.pending.push_back(sse_data_event(&chunk));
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
                        let chunk = completion_chunk_json(
                            &st.completion_id,
                            st.created,
                            &st.model_name,
                            &st.fingerprint,
                            &text,
                            None,
                        );
                        st.pending.push_back(sse_data_event(&chunk));
                    }
                    let finish = if st.stop_filter.hit_stop() {
                        FinishReason::StopSequence
                    } else {
                        stats.finish_reason
                    };
                    let mut final_chunk = completion_chunk_json(
                        &st.completion_id,
                        st.created,
                        &st.model_name,
                        &st.fingerprint,
                        "",
                        Some(finish.as_openai_str()),
                    );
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
                    st.pending.push_back(sse_data_event(&final_chunk));
                    st.pending.push_back(sse_done_event());
                    st.finished = true;
                }
                TokenEvent::Error(err) => {
                    let api_err = ApiError::from(err);
                    st.pending.push_back(sse_data_event(&json!({
                        "error": { "type": api_err.kind, "message": api_err.message }
                    })));
                    st.pending.push_back(sse_done_event());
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
    let mut stop_filter = StopSequenceTracker::new(stop_sequences);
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
                let mut resp = completion_chunk_json(
                    &completion_id,
                    created,
                    &model_name,
                    &system_fingerprint(),
                    &text,
                    Some(finish.as_openai_str()),
                );
                if let Some(obj) = resp.as_object_mut() {
                    obj.insert(
                        "usage".to_owned(),
                        json!({
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.generated_tokens,
                            "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                        }),
                    );
                    if let Some(ref sid) = saved_state_id {
                        obj.insert("state_id".to_owned(), json!(sid.as_str()));
                    }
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
