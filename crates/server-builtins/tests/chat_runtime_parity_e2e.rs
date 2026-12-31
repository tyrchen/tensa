//! Orthogonal E2E parity tests for [`tensa_server_builtins::chat_runtime`]:
//! - OpenAI non-streaming + SSE streaming (`include_usage`, `[DONE]`, `OwnedIncrementalDecoder` +
//!   `StopSequenceTracker` across multi-byte UTF-8 CJK/emoji split across token boundaries).
//! - Anthropic `/v1/messages` non-streaming + SSE event lifecycle ordering (`message_start` ->
//!   `content_block_start` -> `content_block_delta` -> `content_block_stop` -> `message_delta` ->
//!   `message_stop`) + error envelope & `Retry-After` parity.
//! - `QueueGuard` drop safety on cancellation/error, `RequestLifecycleGuard` accounting, `SlotRng`
//!   deterministic reproducibility, `StopSequenceTracker` edge cases, prefix boundary selection,
//!   and `ChatMetricsCounters` Prometheus rendering.
#![cfg(any(
    feature = "nemotron",
    feature = "gemma4",
    feature = "train",
    feature = "inkling2",
    feature = "qwen4"
))]
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use axum::{
    body::to_bytes,
    http::{StatusCode, header},
    response::IntoResponse,
};
use serde_json::{Value, json};
use tensa_server_builtins::{
    chat_runtime::{
        ChatApiError, ChatCompletionOutput, ChatFinishReason, ChatMetricsCounters, ChatStreamDelta,
        ChatStreamEvent, ChatToolCall, ChatUsage, OwnedIncrementalDecoder, QueueGuard,
        RequestLifecycleGuard, SlotRng, StopSequenceTracker,
        anthropic::{
            AnthropicSseConfig, build_anthropic_message_json,
            build_anthropic_message_json_with_options, build_anthropic_messages_sse,
            format_anthropic_sse_event, resolve_anthropic_thinking,
        },
        openai::{
            ChatSseConfig, ChatSseUsageMode, SSE_DONE_FRAME, StopSpec, build_chat_completion_json,
            build_chat_completion_sse, build_responses_envelope, build_responses_json,
            build_responses_sse, build_text_completion_json,
            build_text_completion_json_with_details, format_sse_data, resolve_enable_thinking,
            validate_and_normalize_openai_role, validate_max_tokens, validate_message_count,
            validate_prompt_bytes, validate_sampling_bounds, validate_stop_spec,
        },
        prefix::{
            best_pool_prefix_match, lookup_better_prefix, model_geometry_root_seed,
            pick_snapshot_prefix_len, select_turn_snapshot_boundaries,
        },
    },
    prefix_cache::{PrefixCacheConfig, SharedPrefixCache},
};
use tokio::sync::mpsc;

/// Simulates a byte-level BPE tokenizer where individual token IDs map to raw UTF-8 bytes
/// (so a 3-byte CJK char or 4-byte emoji spans 3-4 consecutive tokens and produces `U+FFFD`
/// until the final continuation byte arrives).
fn decode_byte_tokens(ids: &[u32]) -> Result<String, &'static str> {
    let bytes: Vec<u8> = ids
        .iter()
        .map(|&t| u8::try_from(t).map_err(|_| "byte out of range"))
        .collect::<Result<_, _>>()?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

#[tokio::test]
async fn openai_non_streaming_and_sse_with_multibyte_utf8_stop_truncation() {
    // Stream raw UTF-8 bytes of "你好🚀世界<|STOP|>尾随垃圾" one byte/token at a time through
    // OwnedIncrementalDecoder + StopSequenceTracker, then into build_chat_completion_sse!
    let full_bytes = "你好🚀世界<|STOP|>尾随垃圾".as_bytes();
    let mut decoder = OwnedIncrementalDecoder::new();
    let mut tracker = StopSequenceTracker::new(vec!["<|STOP|>".to_owned()]);

    let (tx, rx) = mpsc::channel::<ChatStreamEvent>(64);
    let mut accumulated = String::new();
    let mut stopped = false;

    for &b in full_bytes {
        let piece = decoder
            .push(u32::from(b), decode_byte_tokens)
            .expect("decode byte token");
        assert!(
            !piece.contains('\u{FFFD}'),
            "incremental decoder must never emit U+FFFD: {piece:?}"
        );
        if !piece.is_empty() {
            let (visible, hit_stop) = tracker.push(&piece);
            if !visible.is_empty() {
                accumulated.push_str(&visible);
                tx.send(ChatStreamEvent::Delta(ChatStreamDelta::Text(visible)))
                    .await
                    .expect("send delta");
            }
            if hit_stop {
                stopped = true;
                break;
            }
        }
    }
    assert!(stopped, "expected stop sequence match");
    assert_eq!(tracker.matched_stop(), Some("<|STOP|>"));
    assert_eq!(accumulated, "你好🚀世界");
    assert!(
        tracker.finish().is_empty(),
        "finish() must stay empty after matched stop"
    );

    let output = ChatCompletionOutput {
        text: accumulated.clone(),
        reasoning: "思考中".to_owned(),
        tool_calls: Vec::new(),
        finish_reason: ChatFinishReason::StopSequence,
        matched_stop: tracker.matched_stop().map(str::to_owned),
        usage: ChatUsage {
            prompt_tokens: 32,
            completion_tokens: 15,
            cached_tokens: 16,
        },
    };

    // 1. Non-streaming JSON parity check
    let non_stream = build_chat_completion_json(
        "chatcmpl-test-1",
        1_700_000_000,
        "test-model",
        &output,
        true,
        true,
    );
    assert_eq!(non_stream["object"], "chat.completion");
    assert_eq!(non_stream["choices"][0]["message"]["content"], "你好🚀世界");
    assert_eq!(
        non_stream["choices"][0]["message"]["reasoning_content"],
        "思考中"
    );
    assert_eq!(non_stream["choices"][0]["finish_reason"], "stop");
    assert_eq!(non_stream["usage"]["total_tokens"], 47);
    assert_eq!(
        non_stream["usage"]["prompt_tokens_details"]["cached_tokens"],
        16
    );
    assert!(format_sse_data(&non_stream).starts_with("data: {"));
    assert_eq!(SSE_DONE_FRAME, "data: [DONE]\n\n");

    // 2. Streaming SSE parity check with SeparateUsageChunk (`include_usage: true`) + `[DONE]`
    tx.send(ChatStreamEvent::Done(output))
        .await
        .expect("send done");
    drop(tx);

    let resp = build_chat_completion_sse(
        ChatSseConfig {
            id: "chatcmpl-sse-1".to_owned(),
            model: "test-model".to_owned(),
            created: 1_700_000_000,
            emit_initial_role: true,
            usage_mode: ChatSseUsageMode::SeparateUsageChunk,
            include_cached_details: true,
            emit_done_on_error: true,
            keep_alive_secs: Some(15),
        },
        rx,
        None,
        None,
        Some,
    );
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = String::from_utf8(
        to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .expect("body")
            .to_vec(),
    )
    .expect("utf8");

    let data_frames: Vec<&str> = raw
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(data_frames.last().copied(), Some("[DONE]"));

    let mut reconstructed = String::new();
    let mut saw_role = false;
    let mut saw_usage_chunk = false;
    let mut saw_finish_stop = false;
    for frame in &data_frames[..data_frames.len() - 1] {
        let val: Value = serde_json::from_str(frame).expect("valid chunk json");
        if val["choices"][0]["delta"]["role"] == "assistant" {
            saw_role = true;
        }
        if let Some(c) = val["choices"][0]["delta"]["content"].as_str() {
            reconstructed.push_str(c);
        }
        if val["choices"][0]["finish_reason"] == "stop" {
            saw_finish_stop = true;
        }
        if val["choices"].as_array().is_some_and(Vec::is_empty) {
            saw_usage_chunk = true;
            assert_eq!(val["usage"]["prompt_tokens"], 32);
            assert_eq!(val["usage"]["completion_tokens"], 15);
            assert_eq!(val["usage"]["total_tokens"], 47);
            assert_eq!(val["usage"]["prompt_tokens_details"]["cached_tokens"], 16);
        }
    }
    assert!(saw_role, "missing initial role chunk");
    assert!(saw_finish_stop, "missing final finish_reason=stop chunk");
    assert!(saw_usage_chunk, "missing trailing include_usage chunk");
    assert_eq!(reconstructed, "你好🚀世界");
    assert!(!raw.contains("尾随垃圾"));
    assert!(!raw.contains("<|STOP|>"));
}

#[tokio::test]
async fn anthropic_non_streaming_sse_ordering_and_error_envelope_parity() {
    let output = ChatCompletionOutput {
        text: "Sunny 22°C".to_owned(),
        reasoning: "Checking forecast".to_owned(),
        tool_calls: vec![ChatToolCall {
            id: "toolu_weather_1".to_owned(),
            name: "get_weather".to_owned(),
            arguments: json!({"city": "Tokyo"}),
        }],
        finish_reason: ChatFinishReason::ToolCalls,
        matched_stop: None,
        usage: ChatUsage {
            prompt_tokens: 40,
            completion_tokens: 18,
            cached_tokens: 24,
        },
    };

    // 1. Non-streaming Anthropic /v1/messages JSON
    let msg = build_anthropic_message_json("msg_test_1", "claude-compat", &output);
    assert_eq!(msg["type"], "message");
    assert_eq!(msg["role"], "assistant");
    assert_eq!(msg["stop_reason"], "tool_use");
    assert_eq!(msg["usage"]["input_tokens"], 40);
    assert_eq!(msg["usage"]["output_tokens"], 18);
    assert_eq!(msg["usage"]["cache_read_input_tokens"], 24);
    let blocks = msg["content"].as_array().expect("content array");
    assert_eq!(blocks.len(), 3);
    assert_eq!(blocks[0]["type"], "thinking");
    assert_eq!(blocks[1]["type"], "text");
    assert_eq!(blocks[2]["type"], "tool_use");
    assert_eq!(blocks[2]["id"], "toolu_weather_1");

    // 2. Streaming Anthropic /v1/messages exact event ordering
    let (tx, rx) = mpsc::channel::<ChatStreamEvent>(16);
    tx.send(ChatStreamEvent::Delta(ChatStreamDelta::Reasoning(
        "Checking forecast".to_owned(),
    )))
    .await
    .expect("send reasoning");
    tx.send(ChatStreamEvent::Delta(ChatStreamDelta::Text(
        "Sunny ".to_owned(),
    )))
    .await
    .expect("send text 1");
    tx.send(ChatStreamEvent::Delta(ChatStreamDelta::Text(
        "22°C".to_owned(),
    )))
    .await
    .expect("send text 2");
    tx.send(ChatStreamEvent::Delta(ChatStreamDelta::ToolCall(
        ChatToolCall {
            id: "toolu_weather_1".to_owned(),
            name: "get_weather".to_owned(),
            arguments: json!({"city": "Tokyo"}),
        },
    )))
    .await
    .expect("send tool");
    tx.send(ChatStreamEvent::Done(output))
        .await
        .expect("send done");
    drop(tx);

    let resp = build_anthropic_messages_sse(
        AnthropicSseConfig {
            msg_id: "msg_sse_1".to_owned(),
            model_id: "claude-compat".to_owned(),
            keep_alive_secs: Some(15),
        },
        rx,
        None,
        None,
        Some,
    );
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = String::from_utf8(
        to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .expect("body")
            .to_vec(),
    )
    .expect("utf8");

    let event_names: Vec<&str> = raw
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(
        event_names,
        vec![
            "message_start",
            // block 0: thinking
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            // block 1: text (two deltas in one open block!)
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            // block 2: tool_use
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            // message close
            "message_delta",
            "message_stop",
        ]
    );

    // Verify pure formatter parity as well
    let formatted = format_anthropic_sse_event("message_stop", &json!({"type": "message_stop"}));
    assert_eq!(
        formatted,
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
    );

    // 3. Error envelope & Retry-After parity
    let err = ChatApiError::overloaded("queue full");
    let err_resp = err.into_response();
    assert_eq!(err_resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        err_resp
            .headers()
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    let err_json: Value = serde_json::from_slice(
        &to_bytes(err_resp.into_body(), 65536)
            .await
            .expect("err body"),
    )
    .expect("err json");
    assert_eq!(err_json["type"], "error");
    assert_eq!(err_json["error"]["type"], "overloaded_error");
    assert_eq!(err_json["error"]["code"], "overloaded_error");
    assert_eq!(err_json["error"]["message"], "queue full");

    // 4. Anthropic SSE in-band error closes active block before emitting `event: error`
    let (etx, erx) = mpsc::channel::<ChatStreamEvent>(4);
    etx.send(ChatStreamEvent::Delta(ChatStreamDelta::Text(
        "partial".to_owned(),
    )))
    .await
    .expect("send");
    etx.send(ChatStreamEvent::Error(ChatApiError::internal("gpu fault")))
        .await
        .expect("send err");
    drop(etx);
    let eresp = build_anthropic_messages_sse(
        AnthropicSseConfig {
            msg_id: "msg_err_1".to_owned(),
            model_id: "claude-compat".to_owned(),
            keep_alive_secs: None,
        },
        erx,
        None,
        None,
        Some,
    );
    let eraw = String::from_utf8(
        to_bytes(eresp.into_body(), 65536)
            .await
            .expect("body")
            .to_vec(),
    )
    .expect("utf8");
    let err_events: Vec<&str> = eraw
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(
        err_events,
        vec![
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "error",
        ]
    );
}

#[test]
fn queue_guard_slot_rng_stop_tracker_and_validators_edge_cases() {
    // 1. QueueGuard drop safety on cancellation/error + no counter overshoot
    let counter = Arc::new(AtomicUsize::new(0));
    {
        let g1 = QueueGuard::try_acquire(&counter, 2, "busy").expect("slot 1");
        let g2 = QueueGuard::try_acquire(&counter, 2, "busy").expect("slot 2");
        assert_eq!(counter.load(Ordering::Acquire), 2);
        let rejected = QueueGuard::try_acquire(&counter, 2, "busy").expect_err("slot 3 rejected");
        assert_eq!(rejected.status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(counter.load(Ordering::Acquire), 2);
        drop(g1);
        assert_eq!(counter.load(Ordering::Acquire), 1);
        let g3 = QueueGuard::try_acquire(&counter, 2, "busy").expect("reclaimed slot");
        assert_eq!(counter.load(Ordering::Acquire), 2);
        drop((g2, g3));
    }
    assert_eq!(counter.load(Ordering::Acquire), 0);

    // 2. RequestLifecycleGuard cancellation & completion accounting
    let metrics = ChatMetricsCounters::new();
    let cancel1 = Arc::new(AtomicBool::new(false));
    {
        let _dropped_early = RequestLifecycleGuard::new_track_incomplete(
            Arc::clone(&cancel1),
            Arc::clone(metrics.counters()),
        );
        assert_eq!(metrics.counters().snapshot().in_flight_requests, 1);
    }
    assert!(cancel1.load(Ordering::Acquire));
    assert_eq!(metrics.counters().snapshot().in_flight_requests, 0);
    assert_eq!(metrics.counters().snapshot().requests_cancelled_total, 1);

    let cancel2 = Arc::new(AtomicBool::new(false));
    {
        let mut ok_guard = RequestLifecycleGuard::new_track_incomplete(
            Arc::clone(&cancel2),
            Arc::clone(metrics.counters()),
        );
        ok_guard.mark_completed();
    }
    assert!(!cancel2.load(Ordering::Acquire));
    assert_eq!(metrics.counters().snapshot().requests_cancelled_total, 1);

    // 3. SlotRng deterministic reproducibility & valid [0.0, 1.0) bounds
    let mut r1 = SlotRng::new(Some(12345), 7);
    let mut r2 = SlotRng::new(Some(12345), 99);
    assert_eq!(r1.seed_u64(), r2.seed_u64());
    for _ in 0..64 {
        let a = r1.next_f32();
        let b = r2.next_f32();
        assert_eq!(a, b);
        assert!((0.0..1.0).contains(&a));
    }

    // 4. StopSequenceTracker: partial prefix flushed cleanly on EOS
    let mut t_eos = StopSequenceTracker::new(vec!["<|end|>".to_owned(), "STOP".to_owned()]);
    let (v1, hit1) = t_eos.push("hello <|en");
    assert!(!hit1);
    assert_eq!(v1, "hello ");
    assert_eq!(t_eos.matched_stop(), None);
    assert_eq!(t_eos.finish(), "<|en");

    // 5. StopSequenceTracker: match straddling 3 chunks including multi-byte UTF-8
    let mut t_straddle = StopSequenceTracker::new(vec!["完成！".to_owned()]);
    let (a, h_a) = t_straddle.push("结果：完");
    assert!(!h_a);
    assert_eq!(a, "结果：");
    let (b, h_b) = t_straddle.push("成");
    assert!(!h_b);
    assert!(b.is_empty());
    let (c, h_c) = t_straddle.push("！后续");
    assert!(h_c);
    assert!(c.is_empty());
    assert_eq!(t_straddle.matched_stop(), Some("完成！"));

    // 6. Boundary validators & thinking resolution
    assert!(validate_message_count(0, 10).is_err());
    assert!(validate_message_count(11, 10).is_err());
    assert!(validate_message_count(1, 10).is_ok());
    assert!(validate_prompt_bytes(1025, 1024).is_err());
    assert!(validate_max_tokens(0, 4096).is_err());
    assert!(validate_max_tokens(4097, 4096).is_err());
    assert!(validate_sampling_bounds(f32::NAN, 5.0, 0.9).is_err());
    assert!(validate_sampling_bounds(0.7, 5.0, 0.0).is_err());
    assert!(validate_stop_spec(Some(StopSpec::Single(String::new())), 8, 64).is_err());
    assert!(!resolve_enable_thinking(None, Some("none"), None, true).expect("off"));
    assert!(resolve_enable_thinking(None, Some("bogus"), None, true).is_err());
    assert!(!resolve_anthropic_thinking(Some("disabled"), true).expect("disabled"));
    assert!(resolve_anthropic_thinking(Some("unknown"), true).is_err());
}

#[tokio::test]
async fn prefix_helpers_responses_sse_and_prometheus_rendering() {
    // 1. Prefix boundary selection & SharedPrefixCache lookup helpers
    let mut prompt: Vec<u32> = (1..=300).collect();
    prompt[149] = 9999; // first turn boundary at len=150
    prompt[249] = 9999; // last turn boundary at len=250
    assert_eq!(pick_snapshot_prefix_len(&prompt, Some(9999), 16), Some(250));
    assert_eq!(pick_snapshot_prefix_len(&prompt, None, 16), Some(299));
    assert_eq!(
        select_turn_snapshot_boundaries(&prompt, 0, 9999, 128, 16, 256),
        vec![150, 250, 256]
    );

    let root = model_geometry_root_seed("test", "v=1000:h=256");
    let mut cache = SharedPrefixCache::new(root, PrefixCacheConfig::bounded(4, 1024, 16));
    assert!(cache.insert(prompt[..250].to_vec(), "snap-250", 128));
    assert!(lookup_better_prefix(&mut cache, &prompt, 250).is_none());
    let (matched_len, snap) =
        lookup_better_prefix(&mut cache, &prompt, 100).expect("better prefix");
    assert_eq!(matched_len, 250);
    assert_eq!(*snap, "snap-250");

    let pool = vec![(10usize, true), (40usize, false), (80usize, false)];
    assert_eq!(best_pool_prefix_match(&pool, |&v| v), Some((2, 80)));

    // 2. Responses API SSE correlates function_call call_id with response.completed
    let (tx, rx) = mpsc::channel::<ChatStreamEvent>(8);
    tx.send(ChatStreamEvent::Delta(ChatStreamDelta::ToolCall(
        ChatToolCall {
            id: String::new(),
            name: "lookup".to_owned(),
            arguments: json!({"q": "rust"}),
        },
    )))
    .await
    .expect("send tool");
    let done = ChatCompletionOutput {
        text: String::new(),
        reasoning: String::new(),
        tool_calls: vec![ChatToolCall {
            id: String::new(),
            name: "lookup".to_owned(),
            arguments: json!({"q": "rust"}),
        }],
        finish_reason: ChatFinishReason::ToolCalls,
        matched_stop: None,
        usage: ChatUsage {
            prompt_tokens: 10,
            completion_tokens: 5,
            cached_tokens: 4,
        },
    };
    let cmpl_json = build_text_completion_json("cmpl-1", 100, "m", &done);
    assert_eq!(cmpl_json["object"], "text_completion");
    let resp_json = build_responses_json("resp_1", "m", 100, &done, None, &[], false);
    assert_eq!(resp_json["object"], "response");

    tx.send(ChatStreamEvent::Done(done)).await.expect("done");
    drop(tx);

    let sse_resp = build_responses_sse(
        "resp_sse_1".to_owned(),
        "m".to_owned(),
        100,
        None,
        rx,
        None,
        None,
        Some,
    );
    let raw = String::from_utf8(
        to_bytes(sse_resp.into_body(), 1024 * 1024)
            .await
            .expect("body")
            .to_vec(),
    )
    .expect("utf8");
    let mut emitted_call_id = None;
    let mut completed_call_id = None;
    for line in raw.lines() {
        if let Some(data) = line.strip_prefix("data: ")
            && let Ok(val) = serde_json::from_str::<Value>(data)
        {
            if val["type"] == "response.output_item.done" {
                emitted_call_id = val["item"]["call_id"].as_str().map(str::to_owned);
            } else if val["type"] == "response.completed" {
                completed_call_id = val["response"]["output"]
                    .as_array()
                    .and_then(|arr| arr.iter().find(|it| it["type"] == "function_call"))
                    .and_then(|it| it["call_id"].as_str())
                    .map(str::to_owned);
            }
        }
    }
    assert!(emitted_call_id.is_some());
    assert_eq!(emitted_call_id, completed_call_id);

    // 3. Prometheus metrics rendering
    let metrics = ChatMetricsCounters::new();
    metrics.set_active_gpu_bytes(1024);
    metrics.record_prefix_cache_hit(128);
    metrics.record_speculative(8, 6);
    metrics.record_generation(200, 128, 50, 0.02, 0.25, false);
    let prom = metrics.render_prometheus("chat_test");
    assert!(prom.contains("chat_test_requests_total 1\n"));
    assert!(prom.contains("chat_test_prefix_cache_hit_tokens_total 128\n"));
    assert!(prom.contains("chat_test_speculative_draft_tokens_total 8\n"));
    assert!(prom.contains("chat_test_speculative_accepted_tokens_total 6\n"));
    assert!(prom.contains("chat_test_active_gpu_bytes 1024\n"));
}

#[tokio::test]
async fn inkling2_and_qwen4_shared_chat_runtime_parity() {
    // 1. Responses API Length -> `incomplete` JSON + `response.incomplete` SSE + `response.failed`
    let length_output = ChatCompletionOutput {
        text: "partial answer".to_owned(),
        reasoning: "step 1".to_owned(),
        tool_calls: Vec::new(),
        finish_reason: ChatFinishReason::Length,
        matched_stop: None,
        usage: ChatUsage {
            prompt_tokens: 20,
            completion_tokens: 10,
            cached_tokens: 8,
        },
    };
    let inc_json = build_responses_json("resp_inc_1", "m", 200, &length_output, None, &[], true);
    assert_eq!(inc_json["status"], "incomplete");
    assert_eq!(
        inc_json["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(
        inc_json["usage"]["input_tokens_details"]["cached_tokens"],
        8
    );

    let (tx, rx) = mpsc::channel::<ChatStreamEvent>(4);
    tx.send(ChatStreamEvent::Delta(ChatStreamDelta::Text(
        "partial answer".to_owned(),
    )))
    .await
    .expect("send text");
    tx.send(ChatStreamEvent::Done(length_output.clone()))
        .await
        .expect("send done");
    drop(tx);
    let sse_resp = build_responses_sse(
        "resp_inc_sse".to_owned(),
        "m".to_owned(),
        200,
        Some(15),
        rx,
        None,
        None,
        Some,
    );
    let sse_raw = String::from_utf8(
        to_bytes(sse_resp.into_body(), 1024 * 1024)
            .await
            .expect("body")
            .to_vec(),
    )
    .expect("utf8");
    assert!(sse_raw.contains("event: response.created"));
    assert!(sse_raw.contains("event: response.incomplete"));
    assert!(sse_raw.contains("\"max_output_tokens\""));

    let (etx, erx) = mpsc::channel::<ChatStreamEvent>(4);
    etx.send(ChatStreamEvent::Error(ChatApiError::internal("oom")))
        .await
        .expect("send err");
    drop(etx);
    let fail_resp = build_responses_sse(
        "resp_fail_sse".to_owned(),
        "m".to_owned(),
        201,
        None,
        erx,
        None,
        None,
        Some,
    );
    let fail_raw = String::from_utf8(
        to_bytes(fail_resp.into_body(), 1024 * 1024)
            .await
            .expect("body")
            .to_vec(),
    )
    .expect("utf8");
    assert!(fail_raw.contains("event: response.failed"));
    assert!(fail_raw.contains("\"status\":\"failed\""));

    // 2. Stateful Qwen4 Responses envelope + Anthropic thinking signature + state_id + toolu
    //    rewrite
    let env = build_responses_envelope(
        "resp_q4_1",
        300,
        "qwen4",
        "completed",
        None,
        Some("resp_q4_0"),
        &[json!({"type": "message", "role": "assistant"})],
        "hi",
        Some(json!({"input_tokens": 5, "output_tokens": 2, "total_tokens": 7})),
        Some("st_abc"),
        None,
    );
    assert_eq!(env["previous_response_id"], "resp_q4_0");
    assert_eq!(env["state_id"], "st_abc");
    assert_eq!(env["status"], "completed");

    let tc_output = ChatCompletionOutput {
        text: String::new(),
        reasoning: "think".to_owned(),
        tool_calls: vec![ChatToolCall {
            id: "call_42".to_owned(),
            name: "search".to_owned(),
            arguments: json!({"q": "tensa"}),
        }],
        finish_reason: ChatFinishReason::ToolCalls,
        matched_stop: None,
        usage: ChatUsage {
            prompt_tokens: 12,
            completion_tokens: 6,
            cached_tokens: 4,
        },
    };
    let anth_q4 = build_anthropic_message_json_with_options(
        "msg_q4",
        "qwen4",
        &tc_output,
        Some("qwen4_rs_local"),
        false,
        Some("st_xyz"),
    );
    assert_eq!(anth_q4["state_id"], "st_xyz");
    assert_eq!(anth_q4["content"][0]["signature"], "qwen4_rs_local");
    assert_eq!(anth_q4["content"][1]["id"], "toolu_42");

    // 3. Detailed text_completion usage + role normalization + StopSequenceTracker::hit_stop()
    let cmpl = build_text_completion_json_with_details("cmpl_1", 100, "m", &length_output, true);
    assert_eq!(cmpl["usage"]["prompt_tokens_details"]["cached_tokens"], 8);
    assert_eq!(
        validate_and_normalize_openai_role("developer").expect("developer->system"),
        "system"
    );
    assert!(validate_and_normalize_openai_role("bogus").is_err());

    let mut stop_tracker = StopSequenceTracker::new(vec!["END".to_owned()]);
    assert!(!stop_tracker.hit_stop());
    let (v, hit) = stop_tracker.push("hello END world");
    assert!(hit);
    assert!(stop_tracker.hit_stop());
    assert_eq!(v, "hello ");

    // 4. Shared ChatApiError 401/403/429 parity (used by qwen4 middleware & inkling2)
    let unauth = ChatApiError::unauthorized("missing key").into_response();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
    let forb = ChatApiError::forbidden("bad host").into_response();
    assert_eq!(forb.status(), StatusCode::FORBIDDEN);
    let rl = ChatApiError::rate_limited("slow down", 5).into_response();
    assert_eq!(rl.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        rl.headers()
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("5")
    );

    // 5. Compile-time type parity for inkling2 and qwen4 error aliases
    #[cfg(feature = "inkling2")]
    {
        let err: tensa_server_builtins::inkling2::Inkling2ApiError =
            ChatApiError::bad_request("ink");
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
    }
    #[cfg(feature = "qwen4")]
    {
        let actor_nf = tensa_server_builtins::qwen4::actor::ActorError::not_found("missing");
        let err: tensa_server_builtins::qwen4::middleware::ApiError = actor_nf.into();
        assert_eq!(err.status, StatusCode::NOT_FOUND);
        assert_eq!(err.kind, "not_found_error");
    }
}
